#!/usr/bin/env python
"""
FINAL FIGURES -- step 1 (per-cell AT8 load; used by steps 2 and 7)
Parameters used:  --radii 10 25 50 100  --raster-um 1  --grid-um 2  --tissue-dist 15  --min-tissue-cov 0.25
Command:  python Scripts/Final/01_tau_load_per_cell.py --project $PWD --radii 10 25 50 100 --n-jobs 4
Output:   Results/niche_tau/tau_load_per_cell.csv
"""
"""
15_tau_load_per_cell.py
=======================
Per-cell AT8 / tau-load features for niche analysis (input to 16_cellcharter_niches.py
and 17a/17b MISTy).

For every cell (all 8 sections) it computes:
  tau_frac_r{R}          AT8_total mask area fraction within a disk of radius R um around the
                         cell centroid, normalised by the TISSUE area inside the disk
                         (so cells at tissue edges are not penalised)
  at8body_frac_r{R}      same, for the AT8 cell-body mask
  at8body_density_r{R}   number of AT8+ cell bodies (polygon centroids) per mm^2 tissue within R
  tissue_cov_r{R}        fraction of the disk that is tissue (QC; low = edge cell)
  dist_to_AT8_um         distance from centroid to nearest AT8_total-positive pixel
  dist_to_AT8body_um     distance from centroid to nearest AT8 cell-body pixel
  AT8_ratio_soma         cell_AT8_overlap_ratio           (from 02a overlap CSV)
  AT8_ratio_donut        ratio_AT8_in_donut               (from 02a donut CSV)
  AT8_ratio_soma_donut   (cell AT8 area + donut AT8 area) / (cell area + donut area)  (recomputed)
  AT8_ratio_donut_GFAP   ratio_AT8_in_donut_GFAP          (from 02a donut CSV)

Method: AT8 polygons (Xenium morphology-pixel coords, x 0.2125 -> um, same convention as
02a_*.ipynb) are rasterised at 1 um with even-odd filling (holes from find_contours are
handled), block-averaged to a 2 um grid, and convolved with disk kernels (FFT).
Tissue = pixels within --tissue-dist um of any cell centroid (holes filled).

Usage (server):
  python 15_tau_load_per_cell.py --project /autofs/space/mindds_001/projects/spatial_psp_xenium5K \
      --radii 10 25 50 100 --n-jobs 4

Outputs: Results/niche_tau/tau_load_per_cell.csv  (+ QC maps, QC stats)
Env: numpy, pandas, scipy, geopandas, shapely>=2, scikit-image, anndata, matplotlib
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Section bookkeeping (identical to 02a / 02 scripts)
# ---------------------------------------------------------------------------
SAMPLE_TO_SECTION = {
    "0086158__Region_1": "d2034_BA20",
    "0086158__Region_2": "d1895_BA20",
    "0086161__Region_1": "d2423_BA20",
    "0086161__Region_2": "d1991_BA20",
    "0085587__Region_1": "d2034_Striatum",
    "0085587__Region_2": "d1895_Striatum",
    "0085915__Region_1": "d2423_Striatum",
    "0085915__Region_2": "d1991_Striatum",
}
SECTION_TO_ID = {
    "d2034_BA20": "d2034_BA20_86158R",
    "d1895_BA20": "d1895_BA20_86158L",
    "d2423_BA20": "d2423_BA20_86161R",
    "d1991_BA20": "d1991_BA20_86169L",
    "d2034_Striatum": "d2034_Striatum_85587R",
    "d1895_Striatum": "d1895_Striatum_85587L",
    "d2423_Striatum": "d2423_Striatum_85915R",
    "d1991_Striatum": "d1991_Striatum_85915L",
}
PIXEL_UM = 0.2125  # Xenium morphology pixel size


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default=os.environ.get(
        "PSP_PROJECT", "/autofs/space/mindds_001/projects/spatial_psp_xenium5K"))
    p.add_argument("--h5ad", default="Data/Processed_Data/xenium_psp_cell_annotated.h5ad")
    p.add_argument("--radii", type=float, nargs="+", default=[10, 25, 50, 100])
    p.add_argument("--raster-um", type=float, default=1.0, help="rasterisation resolution")
    p.add_argument("--grid-um", type=float, default=2.0, help="analysis grid (block-mean of raster)")
    p.add_argument("--tissue-dist", type=float, default=15.0,
                   help="pixels within this distance (um) of a cell centroid count as tissue")
    p.add_argument("--min-tissue-cov", type=float, default=0.25,
                   help="set tau_frac to NaN if tissue covers less than this fraction of the disk")
    p.add_argument("--sections", nargs="*", default=None, help="subset of Donor_Region ids")
    p.add_argument("--n-jobs", type=int, default=1, help="sections processed in parallel (RAM ~3-6 GB each)")
    p.add_argument("--outdir", default="Results/niche_tau")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def load_polygons_um(path):
    """Read a mask_outline_polygon.geojson and return list of (N,2) exterior coord arrays in um."""
    import geopandas as gpd
    gdf = gpd.read_file(path)
    rings = []
    for geom in gdf.geometry.values:
        if geom is None or geom.is_empty:
            continue
        parts = geom.geoms if geom.geom_type.startswith("Multi") else [geom]
        for g in parts:
            if g.geom_type != "Polygon":
                continue
            rings.append(np.asarray(g.exterior.coords) * PIXEL_UM)
            for hole in g.interiors:  # explicit holes (rare; find_contours emits separate rings)
                rings.append(np.asarray(hole.coords) * PIXEL_UM)
    return rings


def rasterise_evenodd(rings, x0, y0, res, shape):
    """Even-odd fill of rings onto a bool grid. Separate contours from skimage.find_contours
    never overlap except hole-inside-region, so XOR gives the correct filled mask."""
    from skimage.draw import polygon as draw_polygon
    arr = np.zeros(shape, dtype=bool)
    for r in rings:
        cols = (r[:, 0] - x0) / res
        rows = (r[:, 1] - y0) / res
        c0, c1 = int(max(np.floor(cols.min()), 0)), int(min(np.ceil(cols.max()) + 1, shape[1]))
        r0, r1 = int(max(np.floor(rows.min()), 0)), int(min(np.ceil(rows.max()) + 1, shape[0]))
        if c1 <= c0 or r1 <= r0:
            continue
        rr, cc = draw_polygon(rows - r0, cols - c0, shape=(r1 - r0, c1 - c0))
        if rr.size == 0:
            continue
        sub = arr[r0:r1, c0:c1]
        sub[rr, cc] ^= True
    return arr


def block_mean(arr, f):
    """Downsample bool/float array by integer factor f (area fraction)."""
    if f == 1:
        return arr.astype(np.float32)
    H, W = arr.shape
    H2, W2 = H // f, W // f
    a = arr[: H2 * f, : W2 * f].astype(np.float32)
    return a.reshape(H2, f, W2, f).mean(axis=(1, 3))


def disk_kernel(radius_px):
    r = int(np.ceil(radius_px))
    yy, xx = np.mgrid[-r: r + 1, -r: r + 1]
    return (xx ** 2 + yy ** 2 <= radius_px ** 2).astype(np.float32)


def ring_centroids_um(rings):
    out = []
    for r in rings:
        if len(r) >= 3:
            out.append(r.mean(axis=0))
    return np.asarray(out) if out else np.zeros((0, 2))


# ---------------------------------------------------------------------------
# Per-section worker
# ---------------------------------------------------------------------------
def process_section(section, cells, args):
    from scipy import ndimage
    from scipy.signal import fftconvolve
    from scipy.spatial import cKDTree

    t0 = time.time()
    sid = SECTION_TO_ID[section]
    poly_dir = os.path.join(args.project, "Data/MASK_polygons", sid)
    at8_rings = load_polygons_um(os.path.join(poly_dir, "AT8_total_mask.mask_outline_polygon.geojson"))
    body_rings = load_polygons_um(os.path.join(poly_dir, "AT8_cell_bodies.mask_outline_polygon.geojson"))
    print(f"[{section}] {len(cells)} cells | {len(at8_rings)} AT8 rings | {len(body_rings)} AT8-body rings", flush=True)

    xy = cells[["x_centroid", "y_centroid"]].to_numpy(float)
    rmax = max(args.radii)
    pad = rmax + args.tissue_dist + 10
    x0, y0 = xy[:, 0].min() - pad, xy[:, 1].min() - pad
    x1, y1 = xy[:, 0].max() + pad, xy[:, 1].max() + pad

    res, g = args.raster_um, args.grid_um
    f = int(round(g / res))
    H = int(np.ceil((y1 - y0) / g)) * f
    W = int(np.ceil((x1 - x0) / g)) * f

    at8 = block_mean(rasterise_evenodd(at8_rings, x0, y0, res, (H, W)), f)
    body = block_mean(rasterise_evenodd(body_rings, x0, y0, res, (H, W)), f)

    # tissue mask on analysis grid
    occ = np.zeros(at8.shape, dtype=bool)
    ci = np.clip(((xy[:, 0] - x0) / g).astype(int), 0, at8.shape[1] - 1)
    ri = np.clip(((xy[:, 1] - y0) / g).astype(int), 0, at8.shape[0] - 1)
    occ[ri, ci] = True
    tissue = ndimage.distance_transform_edt(~occ) * g <= args.tissue_dist
    tissue = ndimage.binary_fill_holes(tissue).astype(np.float32)

    frac_out_tissue = float((at8 * (1 - tissue)).sum() / max(at8.sum(), 1e-9))
    at8 *= tissue
    body *= tissue

    out = pd.DataFrame({"Donor_Region": section, "cell_id": cells["cell_id"].values})

    # distance to nearest AT8 pixel (positive = any coverage on 2 um grid)
    d_at8 = ndimage.distance_transform_edt(~(at8 > 0)) * g
    d_body = ndimage.distance_transform_edt(~(body > 0)) * g
    out["dist_to_AT8_um"] = d_at8[ri, ci]
    out["dist_to_AT8body_um"] = d_body[ri, ci]
    del d_at8, d_body

    body_xy = ring_centroids_um(body_rings)
    body_tree = cKDTree(body_xy) if len(body_xy) else None

    for R in args.radii:
        k = disk_kernel(R / g)
        den = fftconvolve(tissue, k, mode="same")
        num_at8 = fftconvolve(at8, k, mode="same")
        num_body = fftconvolve(body, k, mode="same")
        cov = den[ri, ci] / k.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            fa = np.clip(num_at8[ri, ci] / den[ri, ci], 0, 1)
            fb = np.clip(num_body[ri, ci] / den[ri, ci], 0, 1)
        bad = cov < args.min_tissue_cov
        fa[bad] = np.nan
        fb[bad] = np.nan
        tag = f"r{int(R)}"
        out[f"tau_frac_{tag}"] = fa
        out[f"at8body_frac_{tag}"] = fb
        out[f"tissue_cov_{tag}"] = cov
        if body_tree is not None:
            n_body = np.asarray(body_tree.query_ball_point(xy, R, return_length=True), dtype=float)
            area_mm2 = np.clip(den[ri, ci] * g * g / 1e6, 1e-9, None)
            dens = n_body / area_mm2
            dens[bad] = np.nan
            out[f"at8body_density_{tag}"] = dens
        else:
            out[f"at8body_density_{tag}"] = 0.0
        del den, num_at8, num_body

    # QC map
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        col = "tau_frac_r50" if "tau_frac_r50" in out else f"tau_frac_r{int(args.radii[0])}"
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        axes[0].imshow(at8, cmap="magma", origin="upper", vmax=np.nanpercentile(at8[at8 > 0], 95) if (at8 > 0).any() else 1)
        axes[0].set_title(f"{section}: AT8 coverage (2 um grid)")
        sc = axes[1].scatter(xy[:, 0], xy[:, 1], c=out[col].values, s=0.3, cmap="magma",
                             vmax=np.nanpercentile(out[col].values, 99))
        axes[1].invert_yaxis()
        axes[1].set_aspect("equal")
        axes[1].set_title(f"{section}: per-cell {col}")
        plt.colorbar(sc, ax=axes[1], shrink=0.6)
        for a in axes:
            a.set_xticks([]); a.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir_abs, "qc", f"{section}_tau_map.png"), dpi=150)
        plt.close(fig)
    except Exception as e:  # plotting never fails the run
        print(f"[{section}] QC plot failed: {e}")

    qc = {"section": section, "n_cells": len(cells), "n_at8_rings": len(at8_rings),
          "n_body_rings": len(body_rings), "at8_area_mm2": float(at8.sum() * g * g / 1e6),
          "tissue_area_mm2": float(tissue.sum() * g * g / 1e6),
          "frac_AT8_outside_tissue": frac_out_tissue, "seconds": time.time() - t0}
    print(f"[{section}] done in {qc['seconds']:.0f}s", flush=True)
    return out, qc


def _worker(payload):
    section, cells, args = payload
    return process_section(section, cells, args)


def main():
    args = parse_args()
    os.chdir(args.project)
    args.outdir_abs = os.path.abspath(args.outdir)
    os.makedirs(os.path.join(args.outdir_abs, "qc"), exist_ok=True)

    import anndata as ad
    obs = ad.read_h5ad(args.h5ad, backed="r").obs[
        ["cell_id", "Sample", "celltype", "x_centroid", "y_centroid", "cell_area"]].copy()
    obs["Donor_Region"] = obs["Sample"].astype(str).map(SAMPLE_TO_SECTION)
    assert obs["Donor_Region"].notna().all(), "unmapped Sample values: " + \
        str(obs.loc[obs["Donor_Region"].isna(), "Sample"].unique())
    obs["cell_id"] = obs["cell_id"].astype(str)

    sections = args.sections or list(SECTION_TO_ID)
    payloads = [(s, obs.loc[obs["Donor_Region"] == s].reset_index(drop=True), args) for s in sections]

    if args.n_jobs > 1:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            results = list(ex.map(_worker, payloads))
    else:
        results = [_worker(p) for p in payloads]

    tau = pd.concat([r[0] for r in results], ignore_index=True)
    qc = pd.DataFrame([r[1] for r in results])

    # ---- cell-intrinsic AT8 ratios from 02a outputs --------------------------------------
    mp = os.path.join(args.project, "Data/MASK_polygons")
    ov = pd.read_csv(os.path.join(mp, "All_samps_n369368.overlap_w_masks.csv"),
                     usecols=["cell_id", "Donor_Region", "cell_AT8_overlap_area", "cell_AT8_overlap_ratio"])
    dn = pd.read_csv(os.path.join(mp, "All_samps_n369368.donut_overlap_w_masks.csv"),
                     usecols=["cell_id", "Donor_Region", "area_donut", "area_AT8_in_donut",
                              "ratio_AT8_in_donut", "ratio_AT8_in_donut_GFAP"])
    for d in (ov, dn):
        d["cell_id"] = d["cell_id"].astype(str)
    intr = ov.merge(dn, on=["Donor_Region", "cell_id"], how="outer")
    intr = intr.merge(obs[["Donor_Region", "cell_id", "cell_area"]], on=["Donor_Region", "cell_id"], how="right")
    intr["AT8_ratio_soma"] = intr["cell_AT8_overlap_ratio"]
    intr["AT8_ratio_donut"] = intr["ratio_AT8_in_donut"]
    intr["AT8_ratio_soma_donut"] = (intr["cell_AT8_overlap_area"].fillna(0) + intr["area_AT8_in_donut"].fillna(0)) / \
        (intr["cell_area"] + intr["area_donut"].fillna(0))
    intr["AT8_ratio_donut_GFAP"] = intr["ratio_AT8_in_donut_GFAP"]
    tau = tau.merge(intr[["Donor_Region", "cell_id", "AT8_ratio_soma", "AT8_ratio_donut",
                          "AT8_ratio_soma_donut", "AT8_ratio_donut_GFAP"]],
                    on=["Donor_Region", "cell_id"], how="left")

    # ---- QC: smallest-radius field should track the cell's own AT8 overlap ----------------
    rmin = f"tau_frac_r{int(min(args.radii))}"
    rho = tau.groupby("Donor_Region").apply(
        lambda d: d[[rmin, "AT8_ratio_soma_donut"]].corr(method="spearman").iloc[0, 1])
    qc = qc.merge(rho.rename(f"spearman_{rmin}_vs_AT8_ratio_soma_donut"),
                  left_on="section", right_index=True, how="left")
    print(qc.to_string(index=False))
    print("Expect positive Spearman (>~0.3). ~0 suggests a coordinate mismatch between masks and cells.")

    tau.to_csv(os.path.join(args.outdir_abs, "tau_load_per_cell.csv"), index=False)
    qc.to_csv(os.path.join(args.outdir_abs, "qc", "tau_load_qc.csv"), index=False)
    print("wrote", os.path.join(args.outdir_abs, "tau_load_per_cell.csv"), tau.shape)


if __name__ == "__main__":
    main()
