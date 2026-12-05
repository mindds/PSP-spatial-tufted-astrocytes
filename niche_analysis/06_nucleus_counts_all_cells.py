#!/usr/bin/env python
"""
FINAL FIGURES -- step 6 (nucleus-only counts for the LIANA recheck)
Parameters used: --region Striatum; transcripts with qv >= 20 overlapping the nucleus
Command:  python Scripts/Final/06_nucleus_counts_all_cells.py --project $PWD --region Striatum
Output:   Data/Processed_Data/xenium_psp_nucleus_counts_Striatum.h5ad
"""
"""
21_nucleus_counts_all_cells.py
==============================
Nucleus-only transcript counts for ALL cells of the chosen sections (generalises script 10,
which did striatal microglia only). Needed to recheck cell-cell-interaction hits: with
whole-cell segmentation a microglia touching an astrocyte picks up astrocyte transcripts and
vice versa, which creates fake ligand-receptor co-expression.

Counts transcripts that are assigned to the cell, have qv >= 20 and overlap the nucleus
(Xenium `overlaps_nucleus == 1`). Gene order = var_names of the annotated h5ad.

Output: Data/Processed_Data/xenium_psp_nucleus_counts_<region>.h5ad
        X = raw nucleus counts (int, cells x genes); obs = Donor_Region, cell_id, counts_cell, counts_nucleus
        (+ gene QC: nuclear fraction per gene in .var)

Usage:
  python Scripts/21_nucleus_counts_all_cells.py --project $PWD --region Striatum
Env: spatial_tx (pandas, numpy, scipy, pyarrow, anndata)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import sparse

QV_MIN = 20
RAW = "Data/Xenium_raw"
SECTION_TO_RAW = {
    "d2034_BA20": f"{RAW}/output-XETG00392__0086158__Region_1__20251124__210618",
    "d1895_BA20": f"{RAW}/output-XETG00392__0086158__Region_2__20251124__210618",
    "d2423_BA20": f"{RAW}/output-XETG00392__0086161__Region_1__20251124__210618",
    "d1991_BA20": f"{RAW}/output-XETG00392__0086161__Region_2__20251124__210618",
    "d2034_Striatum": f"{RAW}/output-XETG00411__0085587__Region_1__20251120__195442",
    "d1895_Striatum": f"{RAW}/output-XETG00411__0085587__Region_2__20251120__195443",
    "d2423_Striatum": f"{RAW}/output-XETG00411__0085915__Region_1__20251120__195443",
    "d1991_Striatum": f"{RAW}/output-XETG00411__0085915__Region_2__20251120__195443",
}
SAMPLE_TO_SECTION = {
    "0086158__Region_1": "d2034_BA20", "0086158__Region_2": "d1895_BA20",
    "0086161__Region_1": "d2423_BA20", "0086161__Region_2": "d1991_BA20",
    "0085587__Region_1": "d2034_Striatum", "0085587__Region_2": "d1895_Striatum",
    "0085915__Region_1": "d2423_Striatum", "0085915__Region_2": "d1991_Striatum",
}


def as_str(s):
    if len(s) and isinstance(s.iloc[0], (bytes, bytearray)):
        return s.str.decode("utf-8")
    return s.astype(str)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", default="/autofs/space/mindds_001/projects/spatial_psp_xenium5K")
    p.add_argument("--h5ad", default="Data/Processed_Data/xenium_psp_cell_annotated.h5ad")
    p.add_argument("--region", default="Striatum", choices=["Striatum", "BA20", "all"])
    a = p.parse_args()
    os.chdir(a.project)
    import anndata as ad
    import pyarrow.parquet as pq

    src = ad.read_h5ad(a.h5ad, backed="r")
    genes = pd.Index(src.var_names.astype(str))
    obs = src.obs[["cell_id", "Sample"]].copy()
    obs["cell_id"] = obs["cell_id"].astype(str)
    obs["Donor_Region"] = obs["Sample"].astype(str).map(SAMPLE_TO_SECTION)
    if a.region != "all":
        obs = obs[obs["Donor_Region"].str.endswith(a.region)]
    obs = obs.reset_index(drop=True)
    n_cells, n_genes = len(obs), len(genes)
    print(f"{n_cells} cells, {n_genes} genes")

    nuc = sparse.csr_matrix((n_cells, n_genes), dtype=np.int32)
    tot_cell = np.zeros(n_cells, dtype=np.int64)
    g_cell = np.zeros(n_genes, dtype=np.int64)
    for s in sorted(obs["Donor_Region"].unique()):
        rows = np.flatnonzero(obs["Donor_Region"].values == s)
        cell_index = pd.Index(obs["cell_id"].values[rows])
        if not cell_index.is_unique:
            sys.exit(f"{s}: duplicated cell ids")
        pf = pq.ParquetFile(os.path.join(SECTION_TO_RAW[s], "transcripts.parquet"))
        need = ["cell_id", "feature_name", "overlaps_nucleus", "qv"]
        print(f"{s}: {len(rows)} cells, {pf.metadata.num_rows:,} transcripts", flush=True)
        n_c = n_n = 0
        for rg in range(pf.metadata.num_row_groups):
            df = pf.read_row_group(rg, columns=need).to_pandas()
            df = df[df["qv"] >= QV_MIN]
            ci = cell_index.get_indexer(as_str(df["cell_id"]))
            keep = ci >= 0
            df, ci = df[keep], ci[keep]
            if not len(df):
                continue
            gi = genes.get_indexer(as_str(df["feature_name"]))
            ok = gi >= 0
            ci, gi, on = ci[ok], gi[ok], df["overlaps_nucleus"].values[ok].astype(bool)
            r = rows[ci]
            np.add.at(tot_cell, r, 1)
            np.add.at(g_cell, gi, 1)
            nuc = nuc + sparse.coo_matrix((np.ones(on.sum(), dtype=np.int32), (r[on], gi[on])),
                                          shape=(n_cells, n_genes)).tocsr()
            n_c += len(r); n_n += int(on.sum())
        print(f"  assigned {n_c:,}; in nucleus {n_n:,} ({100 * n_n / max(n_c, 1):.1f}%)", flush=True)

    out = ad.AnnData(X=nuc.tocsr(), obs=obs[["Donor_Region", "cell_id"]].copy(), var=pd.DataFrame(index=genes))
    out.obs_names = (out.obs["Donor_Region"] + "|" + out.obs["cell_id"]).values
    out.obs["counts_cell"] = tot_cell
    out.obs["counts_nucleus"] = np.asarray(nuc.sum(1)).ravel()
    out.var["counts_cell"] = g_cell
    out.var["counts_nucleus"] = np.asarray(nuc.sum(0)).ravel()
    out.var["frac_nucleus"] = out.var["counts_nucleus"] / out.var["counts_cell"].replace(0, np.nan)
    f = f"Data/Processed_Data/xenium_psp_nucleus_counts_{a.region}.h5ad"
    out.write_h5ad(f)
    print(f"median counts/cell: whole {np.median(tot_cell):.0f}, nucleus {np.median(out.obs['counts_nucleus']):.0f}")
    print("wrote", f)


if __name__ == "__main__":
    main()
