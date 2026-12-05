#!/usr/bin/env python
"""
FINAL FIGURES -- step 7 (LIANA+). Feeds: main LIANA panel, Supp Fig 6 pages 6-8
Parameters used: --anchor c7 --region Striatum --radius 50 --contact 25 --excl 100 --at8-thr 0.2
  --bandwidth 50 --expr-prop 0.1 --min-cells 5 --n-perms 100 (bivariate); rank_aggregate n_perms = 1000;
  consensus resource; counts normalize_total + log1p
Commands (project root; needs steps 1, 2 (Results/niche_cellcharter/cell_niches.csv) and 6):
  python Scripts/Final/07_liana_spatial_c7_niche.py --project $PWD --anchor c7 --region Striatum --counts wholecell
  python Scripts/Final/07_liana_spatial_c7_niche.py --project $PWD --anchor c7 --region Striatum --counts nucleus
Output: Results/liana_c7_Striatum_wholecell/, Results/liana_c7_Striatum_nucleus/
"""
"""
19_liana_spatial_c7_niche.py
============================
LIANA+ ligand-receptor (L-R) analysis in cluster-7 (or AT8+) astrocyte niches vs matched
control-astrocyte niches, plus inputs for Differential NicheNet (20_differential_nichenet.R).

Anchors (per section)
  --anchor c7     : Ast_c7 astrocytes
  --anchor at8pos : astrocytes with AT8_ratio_soma_donut > --at8-thr (0.2, as in 04c)
  control anchors : Ast_other with AT8_ratio_soma_donut == 0 and > --excl um (100) from any anchor
Niche membership (cell centroid distance)
  anchor niche    : <= --radius um (50) from an anchor astrocyte
  control niche   : <= --radius um from a control astrocyte and > --excl um from any anchor
  contact groups  : microglia <= --contact um (25, as in script 08) from an anchor / control astrocyte

A) Cell-type L-R (li.mt.rank_aggregate, consensus resource), groups:
     Ast_anchor, Ast_ctrl, <celltype>@anchor, <celltype>@ctrl
   Compares Ast_anchor -> X@anchor with Ast_ctrl -> X@ctrl (and the reverse direction).
   Pooled over sections and per donor (consistency). -> A_*.csv
B) Spatial bivariate L-R (li.mt.bivariate, local cosine + global Moran's R, Gaussian kernel
   --bandwidth um), per section. Mean local score in anchor-niche vs control-niche cells,
   combined across sections/donors. -> B_*.csv
C) NicheNet inputs: % expressing per group and Wilcoxon DE Ast_anchor vs Ast_ctrl,
   MG_contact_anchor vs MG_contact_ctrl. -> nichenet_input/
   (built from the same counts, so nucleus-only runs give nucleus-only NicheNet inputs)

--counts wholecell : layers['counts'] of the annotated h5ad
--counts nucleus   : Data/Processed_Data/xenium_psp_nucleus_counts_<region>.h5ad (script 21)

Usage:
  python Scripts/19_liana_spatial_c7_niche.py --project $PWD --anchor c7 --region Striatum --counts wholecell
Output: Results/liana_<anchor>_<region>_<counts>/
Env: spatial_tx + `pip install liana`
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

SAMPLE_TO_SECTION = {
    "0086158__Region_1": "d2034_BA20", "0086158__Region_2": "d1895_BA20",
    "0086161__Region_1": "d2423_BA20", "0086161__Region_2": "d1991_BA20",
    "0085587__Region_1": "d2034_Striatum", "0085587__Region_2": "d1895_Striatum",
    "0085915__Region_1": "d2423_Striatum", "0085915__Region_2": "d1991_Striatum",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default=os.environ.get(
        "PSP_PROJECT", "/autofs/space/mindds_001/projects/spatial_psp_xenium5K"))
    p.add_argument("--h5ad", default="Data/Processed_Data/xenium_psp_cell_annotated.h5ad")
    p.add_argument("--cells", default="Results/niche_cellcharter/cell_niches.csv")
    p.add_argument("--tau-csv", default="Results/niche_tau/tau_load_per_cell.csv")
    p.add_argument("--anchor", default="c7", choices=["c7", "at8pos"])
    p.add_argument("--at8-thr", type=float, default=0.2)
    p.add_argument("--region", default="Striatum", choices=["Striatum", "BA20", "all"])
    p.add_argument("--counts", default="wholecell", choices=["wholecell", "nucleus"])
    p.add_argument("--radius", type=float, default=50)
    p.add_argument("--contact", type=float, default=25)
    p.add_argument("--excl", type=float, default=100)
    p.add_argument("--bandwidth", type=float, default=50)
    p.add_argument("--expr-prop", type=float, default=0.1)
    p.add_argument("--min-cells", type=int, default=5)
    p.add_argument("--n-perms", type=int, default=100)
    p.add_argument("--skip-bivariate", action="store_true")
    p.add_argument("--outdir", default=None)
    return p.parse_args()


# ----------------------------------------------------------------------------
def load(args):
    import anndata as ad
    import scanpy as sc
    a = ad.read_h5ad(args.h5ad)
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    a.obs["cell_id"] = a.obs["cell_id"].astype(str)
    a.obs["Donor_Region"] = a.obs["Sample"].astype(str).map(SAMPLE_TO_SECTION)
    a.obs["donor"] = a.obs["Donor_Region"].str.split("_").str[0]
    a.obs["brain_region"] = a.obs["Donor_Region"].str.split("_").str[1]
    key = (a.obs["Donor_Region"] + "|" + a.obs["cell_id"]).values
    if args.region != "all":
        keep = (a.obs["brain_region"] == args.region).values
        a, key = a[keep].copy(), key[keep]

    cells = pd.read_csv(args.cells, usecols=["Donor_Region", "cell_id", "ct_fine"])
    cells.index = cells["Donor_Region"] + "|" + cells["cell_id"].astype(str)
    a.obs["ct_fine"] = cells["ct_fine"].reindex(key).values
    tau = pd.read_csv(args.tau_csv, usecols=["Donor_Region", "cell_id", "AT8_ratio_soma_donut"])
    tau.index = tau["Donor_Region"] + "|" + tau["cell_id"].astype(str)
    a.obs["AT8"] = tau["AT8_ratio_soma_donut"].reindex(key).values

    if args.counts == "nucleus":
        f = f"Data/Processed_Data/xenium_psp_nucleus_counts_{args.region}.h5ad"
        nu = ad.read_h5ad(f)
        nu = nu[pd.Index(nu.obs_names).get_indexer(key)]
        assert (nu.obs_names == key).all(), "nucleus h5ad does not cover all cells; rerun script 21"
        assert (nu.var_names == a.var_names).all()
        X = nu.X.astype(np.float32)
        print("using nucleus-only counts:", f)
    else:
        X = a.layers["counts"].astype(np.float32)
    a = ad.AnnData(X=X, obs=a.obs.copy(), var=pd.DataFrame(index=a.var_names), obsm={"spatial": a.obsm["spatial"]})
    a.layers["counts"] = a.X.copy()
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    return a


def define_niches(a, args):
    from scipy.spatial import cKDTree
    o = a.obs
    is_ast = o["ct_fine"].isin(["Ast_c7", "Ast_other"]).values
    if args.anchor == "c7":
        anc = (o["ct_fine"] == "Ast_c7").values
    else:
        anc = is_ast & (o["AT8"].fillna(0).values > args.at8_thr)
    d_anc = np.full(a.n_obs, np.inf)
    d_ctl = np.full(a.n_obs, np.inf)
    ctl = np.zeros(a.n_obs, bool)
    xy = a.obsm["spatial"]
    for s in o["Donor_Region"].unique():
        m = (o["Donor_Region"] == s).values
        ia = np.where(m & anc)[0]
        if len(ia):
            dd, ii = cKDTree(xy[ia]).query(xy[m], k=2)
            self_hit = ia[ii[:, 0]] == np.where(m)[0]
            d_anc[m] = np.where(self_hit, dd[:, 1], dd[:, 0])
        cand = m & is_ast & ~anc & (o["ct_fine"] == "Ast_other").values & (o["AT8"].fillna(0).values == 0) \
            & (d_anc > args.excl)
        ctl |= cand
        ic = np.where(cand)[0]
        if len(ic):
            dd, ii = cKDTree(xy[ic]).query(xy[m], k=2)
            self_hit = ic[ii[:, 0]] == np.where(m)[0]
            d_ctl[m] = np.where(self_hit, dd[:, 1], dd[:, 0])
    o["is_anchor"], o["is_ctrl_anchor"] = anc, ctl
    o["d_anchor"], o["d_ctrl"] = d_anc, d_ctl
    niche = np.where(d_anc <= args.radius, "anchor",
                     np.where((d_ctl <= args.radius) & (d_anc > args.excl), "ctrl", "other"))
    niche[anc] = "anchor"
    niche[ctl] = "ctrl"
    o["niche"] = niche
    ct = o["ct_fine"].astype(str).replace({"Ast_c7": "Ast", "Ast_other": "Ast"})
    g = np.where(anc, "Ast_anchor", np.where(ctl, "Ast_ctrl", ct + "@" + pd.Series(niche, index=o.index)))
    g = pd.Series(g, index=o.index)
    g[(o["niche"] == "other").values & ~anc & ~ctl] = np.nan
    o["lr_group"] = g.values
    mg = (o["celltype"].astype(str) == "Microglia").values
    o["contact_group"] = np.where(mg & (d_anc <= args.contact), "MG_contact_anchor",
                                  np.where(mg & (d_ctl <= args.contact) & (d_anc > args.excl), "MG_contact_ctrl",
                                           np.where(anc, "Ast_anchor", np.where(ctl, "Ast_ctrl", ""))))
    summ = pd.crosstab(o["Donor_Region"], o["lr_group"].fillna("-"))
    print(summ.loc[:, [c for c in summ.columns if c.startswith(("Ast_", "Microglia", "Vascular"))]].to_string())
    print(pd.crosstab(o["Donor_Region"], o["contact_group"]).to_string())
    return summ


# ----------------------------------------------------------------------------
def run_rank_aggregate(a, args, outdir):
    import liana as li
    sub = a[a.obs["lr_group"].notna().values].copy()
    sub.obs["lr_group"] = sub.obs["lr_group"].astype("category")

    def one(ad_, tag):
        li.mt.rank_aggregate(ad_, groupby="lr_group", resource_name="consensus", expr_prop=args.expr_prop,
                             min_cells=args.min_cells, use_raw=False, verbose=False, n_perms=1000)
        r = ad_.uns["liana_res"].copy()
        r["subset"] = tag
        return r

    res = [one(sub.copy(), "pooled")]
    for d in sorted(sub.obs["donor"].unique()):
        sd = sub[sub.obs["donor"] == d].copy()
        if (sd.obs["lr_group"] == "Ast_anchor").sum() >= args.min_cells:
            res.append(one(sd, d))
    r = pd.concat(res, ignore_index=True)
    r.to_csv(os.path.join(outdir, "A_liana_rank_aggregate_all.csv.gz"), index=False)

    def side(r, src, tgt_suffix, direction):
        if direction == "from_ast":
            x = r[(r["source"] == src) & r["target"].str.endswith(tgt_suffix)].copy()
            x["partner"] = x["target"].str.replace(tgt_suffix, "", regex=False)
        else:
            x = r[(r["target"] == src) & r["source"].str.endswith(tgt_suffix)].copy()
            x["partner"] = x["source"].str.replace(tgt_suffix, "", regex=False)
        return x

    out = []
    for direction in ["from_ast", "to_ast"]:
        an = side(r, "Ast_anchor", "@anchor", direction)
        ct = side(r, "Ast_ctrl", "@ctrl", direction)
        k = ["subset", "partner", "ligand_complex", "receptor_complex"]
        cols = ["lr_means", "magnitude_rank", "specificity_rank", "cellphone_pvals"]
        m = an[k + cols].merge(ct[k + cols], on=k, how="outer", suffixes=("_anchor", "_ctrl"))
        m["direction"] = direction
        m["delta_lr_means"] = m["lr_means_anchor"].fillna(0) - m["lr_means_ctrl"].fillna(0)
        m["log2_ratio_lr_means"] = np.log2((m["lr_means_anchor"].fillna(0) + 1e-3) / (m["lr_means_ctrl"].fillna(0) + 1e-3))
        out.append(m)
    m = pd.concat(out)
    m.to_csv(os.path.join(outdir, "A_anchor_vs_ctrl_by_subset.csv.gz"), index=False)

    pooled = m[m["subset"] == "pooled"].set_index(["direction", "partner", "ligand_complex", "receptor_complex"])
    don = m[m["subset"] != "pooled"]
    cons = don.groupby(["direction", "partner", "ligand_complex", "receptor_complex"]).agg(
        n_donors=("subset", "nunique"), n_donors_up=("log2_ratio_lr_means", lambda v: int((v > 0).sum())),
        median_log2_ratio_donors=("log2_ratio_lr_means", "median"))
    summ = pooled.join(cons, how="left")
    summ["specific_anchor"] = (summ["specificity_rank_anchor"] < 0.05)
    summ = summ.sort_values(["specific_anchor", "log2_ratio_lr_means"], ascending=[False, False])
    summ.to_csv(os.path.join(outdir, "A_anchor_vs_ctrl_summary.csv"))
    top = summ[(summ["specific_anchor"]) & (summ["log2_ratio_lr_means"] > 0.5) &
               (summ["n_donors_up"].fillna(0) >= summ["n_donors"].fillna(0).clip(upper=3))]
    print("\nA) anchor-specific, higher than control, consistent across donors (top 30):")
    print(top.reset_index().head(30)[["direction", "partner", "ligand_complex", "receptor_complex",
                                      "lr_means_anchor", "lr_means_ctrl", "log2_ratio_lr_means",
                                      "n_donors_up", "n_donors"]].round(3).to_string(index=False))
    return summ


def run_bivariate(a, args, outdir):
    import liana as li
    rows, glob_rows = [], []
    for s in sorted(a.obs["Donor_Region"].unique()):
        t0 = time.time()
        ad_s = a[a.obs["Donor_Region"] == s].copy()
        if (ad_s.obs["niche"] == "anchor").sum() < 20:
            print(f"B) skip {s}: too few anchor-niche cells")
            continue
        li.ut.spatial_neighbors(ad_s, bandwidth=args.bandwidth, cutoff=0.1, kernel="gaussian", set_diag=True,
                                spatial_key="spatial")
        res = li.mt.bivariate(ad_s, resource_name="consensus", local_name="cosine", global_name="morans",
                              n_perms=args.n_perms, mask_negatives=False, add_categories=False, nz_prop=0.02,
                              use_raw=False, verbose=False)
        lr = res if res is not None else ad_s.obsm["local_scores"]
        X = lr.X.toarray() if hasattr(lr.X, "toarray") else np.asarray(lr.X)
        niche = ad_s.obs["niche"].values
        ma, mc = niche == "anchor", niche == "ctrl"
        df = pd.DataFrame({"Donor_Region": s, "interaction": lr.var_names,
                           "mean_anchor": X[ma].mean(0), "mean_ctrl": X[mc].mean(0),
                           "n_anchor": int(ma.sum()), "n_ctrl": int(mc.sum())})
        df["delta"] = df["mean_anchor"] - df["mean_ctrl"]
        rows.append(df)
        g = lr.var.copy()
        g["Donor_Region"] = s
        g["interaction"] = lr.var_names
        glob_rows.append(g)
        print(f"B) {s}: {lr.n_vars} interactions, anchor-niche {ma.sum()} / ctrl {mc.sum()} cells, "
              f"{time.time() - t0:.0f}s", flush=True)
    if not rows:
        return
    per = pd.concat(rows)
    per.to_csv(os.path.join(outdir, "B_bivariate_anchor_vs_ctrl_per_section.csv.gz"), index=False)
    pd.concat(glob_rows).to_csv(os.path.join(outdir, "B_bivariate_global_per_section.csv.gz"), index=False)
    per["donor"] = per["Donor_Region"].str.split("_").str[0]
    comb = per.groupby("interaction").agg(
        n_sections=("Donor_Region", "nunique"), median_delta=("delta", "median"),
        n_sections_up=("delta", lambda v: int((v > 0).sum())),
        mean_anchor=("mean_anchor", "mean"), mean_ctrl=("mean_ctrl", "mean"))
    comb["consistent_up"] = comb["n_sections_up"] == comb["n_sections"]
    comb = comb.sort_values(["consistent_up", "median_delta"], ascending=[False, False])
    comb.to_csv(os.path.join(outdir, "B_bivariate_anchor_vs_ctrl_summary.csv"))
    print("\nB) local L-R co-expression higher in anchor niche in every section (top 30):")
    print(comb[comb["consistent_up"]].head(30).round(4).to_string())


def export_nichenet(a, outdir):
    import scanpy as sc
    nd = os.path.join(outdir, "nichenet_input")
    os.makedirs(nd, exist_ok=True)
    groups = {"Ast_anchor": a.obs["is_anchor"].values, "Ast_ctrl": a.obs["is_ctrl_anchor"].values,
              "MG_contact_anchor": (a.obs["contact_group"] == "MG_contact_anchor").values,
              "MG_contact_ctrl": (a.obs["contact_group"] == "MG_contact_ctrl").values}
    for ct in ["Vascular", "Oligodendrocytes", "Neurons", "Microglia"]:
        groups[f"{ct}@anchor"] = (a.obs["lr_group"] == f"{ct}@anchor").values
    Xc = a.layers["counts"]
    pct = pd.DataFrame({g: np.asarray((Xc[m] > 0).mean(0)).ravel() if m.sum() else np.nan for g, m in groups.items()},
                       index=a.var_names)
    pct.loc["__n_cells__"] = [int(m.sum()) for m in groups.values()]
    pct.to_csv(os.path.join(nd, "pct_expressed_by_group.csv"))
    for g1, g0, tag in [("Ast_anchor", "Ast_ctrl", "sender_DE_Ast_anchor_vs_ctrl"),
                        ("MG_contact_anchor", "MG_contact_ctrl", "receiver_DE_MGcontact_anchor_vs_ctrl")]:
        m = groups[g1] | groups[g0]
        sub = a[m].copy()
        sub.obs["grp"] = np.where(groups[g1][m], g1, g0)
        sc.tl.rank_genes_groups(sub, "grp", groups=[g1], reference=g0, method="wilcoxon")
        sc.get.rank_genes_groups_df(sub, g1).to_csv(os.path.join(nd, f"{tag}.csv"), index=False)
    print("NicheNet inputs ->", nd)


def main():
    args = parse_args()
    os.chdir(args.project)
    outdir = args.outdir or f"Results/liana_{args.anchor}_{args.region}_{args.counts}"
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    a = load(args)
    summ = define_niches(a, args)
    summ.to_csv(os.path.join(outdir, "group_sizes.csv"))
    a.obs[["Donor_Region", "cell_id", "ct_fine", "AT8", "niche", "lr_group", "contact_group", "d_anchor",
           "d_ctrl"]].to_csv(os.path.join(outdir, "cell_groups.csv.gz"), index=False)
    export_nichenet(a, outdir)
    print(f"[{time.time() - t0:.0f}s] groups + NicheNet inputs done")
    run_rank_aggregate(a, args, outdir)
    print(f"[{time.time() - t0:.0f}s] rank_aggregate done")
    if not args.skip_bivariate:
        run_bivariate(a, args, outdir)
        print(f"[{time.time() - t0:.0f}s] bivariate done")
    print("done ->", os.path.abspath(outdir))


if __name__ == "__main__":
    main()
