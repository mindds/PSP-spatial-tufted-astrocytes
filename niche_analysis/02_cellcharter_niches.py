#!/usr/bin/env python
"""
FINAL FIGURES -- step 2 (CellCharter niches). Feeds: main niche dot plot, Supp Fig 6 pages 1-4
Parameters used (all three runs): --rep X_pca_harmony --n-pcs 30 --n-layers 3 --kmin 4 --kmax 20
  --max-runs 10 --seed 12345 --n-perm 2000 --cn-radius 50 --cn-k 10 --tau-col tau_frac_r50
  --ast-target 7 (RNA_snn_res.0.3 of the astrocyte subclustering) --accelerator gpu
Commands (project root; needs step 1):
  python Scripts/Final/02_cellcharter_niches.py --project $PWD --kmin 4 --kmax 20 --accelerator gpu
      -> Results/niche_cellcharter/                 cell + neighbours, all sections   (AutoK: K = 4)
  python Scripts/Final/02_cellcharter_niches.py --project $PWD --exclude-self --kmin 4 --kmax 20 --accelerator gpu
      -> Results/niche_cellcharter_noself/          neighbours only, all sections     (AutoK: K = 6)
  python Scripts/Final/02_cellcharter_niches.py --project $PWD --exclude-self --brain-region Striatum --kmin 4 --kmax 20 --accelerator gpu
      -> Results/niche_cellcharter_Striatum_noself/ neighbours only, striatum         (AutoK: K = 4)
Note: AutoK on GPU is not fully deterministic (stability for K = 4-7 is close). To reproduce the final
niches exactly keep the Results/ folders above; on a rerun, check run_info.txt for best_k
(4 / 6 / 4) and, if it differs, add --k 4 / --k 6 / --k 4.
"""
"""
16_cellcharter_niches.py
========================
Unsupervised spatial niches with CellCharter, plus a cellular-neighbourhood (CN) baseline,
then test which niches are pathological (enriched for AT8+ / cluster-7 astrocytes and tau load).

Steps
  1. Load annotated AnnData; add Donor_Region / donor / brain_region; attach astrocyte
     sub-clusters (RNA_snn_res.0.3 from xenium_psp_cell_annotated.Ast.csv) and tau-load
     features (15_tau_load_per_cell.py).
     Fine label `ct_fine`: celltype, with Astrocytes split into Ast_c7 / Ast_other.
  2. Spatial graph per section (Delaunay, long links removed) -> CellCharter neighbour
     aggregation of the batch-corrected embedding (default X_pca_harmony) -> GMM clustering with
     ClusterAutoK stability-based choice of K (or a fixed K).
     NOTE: niches are built from expression only; tau is NOT an input, so pathology tests below
     are not circular.
  3. CN baseline: k-means on ct_fine composition within --cn-radius um.
  4. Pathology association per niche (for CellCharter niches and CNs):
       * composition (niche x ct_fine), log2 obs/exp enrichment, pooled and per section
       * Ast_c7 enrichment among astrocytes: within-section label permutation null -> z,
         combined across sections by Stouffer
       * tau load: per-section log2(niche mean / section mean) of tau_frac_r50 and of the share of
         cells in the section's top-10% tau; consistency across sections
  5. Niche marker genes (subsampled Wilcoxon) and pseudobulk counts per
     (section, niche, celltype) for downstream DESeq2 / NicheNet / LIANA.

Usage (server, GPU optional):
  python 16_cellcharter_niches.py --project /autofs/space/mindds_001/projects/spatial_psp_xenium5K \
      --kmin 4 --kmax 20 --accelerator gpu
  # CPU: add --autok-subsample 120000 to fit AutoK on a stratified subsample (all cells are predicted)
  # fixed K after inspecting stability plot:  --k 11

Outputs: Results/niche_cellcharter/
Env: scanpy, squidpy, cellcharter (pip install cellcharter; needs torch), scikit-learn, matplotlib, seaborn
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default=os.environ.get(
        "PSP_PROJECT", "/autofs/space/mindds_001/projects/spatial_psp_xenium5K"))
    p.add_argument("--h5ad", default="Data/Processed_Data/xenium_psp_cell_annotated.h5ad")
    p.add_argument("--ast-csv", default="Data/Processed_Data/xenium_psp_cell_annotated.Ast.csv",
                   help="needs Donor_Region, cell_id, RNA_snn_res.0.3")
    p.add_argument("--ast-cluster-col", default="RNA_snn_res.0.3")
    p.add_argument("--ast-target", default="7", help="astrocyte cluster treated as pathological (Ast_c7)")
    p.add_argument("--tau-csv", default="Results/niche_tau/tau_load_per_cell.csv")
    p.add_argument("--tau-col", default="tau_frac_r50")
    p.add_argument("--rep", default="X_pca_harmony")
    p.add_argument("--n-pcs", type=int, default=30)
    p.add_argument("--n-layers", type=int, default=3, help="CellCharter neighbourhood hops")
    p.add_argument("--exclude-self", action="store_true",
                   help="drop each cell's own embedding (layer 0) from X_cellcharter, so niches are defined "
                        "by neighbours only and do not collapse onto cell types")
    p.add_argument("--kmin", type=int, default=4)
    p.add_argument("--kmax", type=int, default=20)
    p.add_argument("--k", type=int, default=None, help="fixed K (skip AutoK)")
    p.add_argument("--max-runs", type=int, default=10)
    p.add_argument("--autok-subsample", type=int, default=0,
                   help="fit AutoK on this many cells (stratified by section); 0 = all cells")
    p.add_argument("--accelerator", default="cpu", choices=["cpu", "gpu", "auto"])
    p.add_argument("--cn-radius", type=float, default=50.0)
    p.add_argument("--cn-k", type=int, default=10)
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--marker-subsample", type=int, default=60000)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--brain-region", default=None, choices=["BA20", "Striatum"],
                   help="run on one brain region only (writes to <outdir>_<region>)")
    p.add_argument("--outdir", default="Results/niche_cellcharter")
    return p.parse_args()


# ---------------------------------------------------------------------------
def load_data(args):
    import anndata as ad
    adata = ad.read_h5ad(args.h5ad)
    obs = adata.obs
    obs["cell_id"] = obs["cell_id"].astype(str)
    obs["Donor_Region"] = obs["Sample"].astype(str).map(SAMPLE_TO_SECTION)
    assert obs["Donor_Region"].notna().all(), "unmapped Sample values"
    obs["Donor_Region"] = pd.Categorical(obs["Donor_Region"])
    obs["donor"] = obs["Donor_Region"].astype(str).str.split("_").str[0]
    obs["brain_region"] = obs["Donor_Region"].astype(str).str.split("_").str[1]
    key = obs["Donor_Region"].astype(str) + "|" + obs["cell_id"]

    # astrocyte sub-clusters
    if os.path.exists(args.ast_csv):
        ast = pd.read_csv(args.ast_csv, usecols=["Donor_Region", "cell_id", args.ast_cluster_col])
        ast["key"] = ast["Donor_Region"].astype(str) + "|" + ast["cell_id"].astype(str)
        m = ast.drop_duplicates("key").set_index("key")[args.ast_cluster_col].astype(str)
        obs["ast_cluster"] = key.map(m).values
        print("astrocyte clusters matched:", obs["ast_cluster"].notna().sum())
    else:
        print(f"WARNING: {args.ast_csv} not found -> no Ast_c7 split")
        obs["ast_cluster"] = np.nan
    ct = obs["celltype"].astype(str).copy()
    is_ast = ct == "Astrocytes"
    ct[is_ast] = "Ast_other"
    ct[is_ast & (obs["ast_cluster"].astype(str) == args.ast_target)] = "Ast_c7"
    obs["ct_fine"] = pd.Categorical(ct)
    print(obs["ct_fine"].value_counts())

    # tau load
    if os.path.exists(args.tau_csv):
        tau = pd.read_csv(args.tau_csv)
        tau["key"] = tau["Donor_Region"].astype(str) + "|" + tau["cell_id"].astype(str)
        tau = tau.drop(columns=["Donor_Region", "cell_id"]).drop_duplicates("key").set_index("key")
        tau = tau.reindex(key.values)
        for c in tau.columns:
            obs[c] = tau[c].values
        print("tau features attached:", list(tau.columns))
    else:
        print(f"WARNING: {args.tau_csv} not found -> run 15_tau_load_per_cell.py first; tau tests skipped")
    adata.obs = obs
    if args.brain_region:
        adata = adata[adata.obs["brain_region"] == args.brain_region].copy()
        adata.obs["Donor_Region"] = adata.obs["Donor_Region"].cat.remove_unused_categories()
        print(f"subset to {args.brain_region}: {adata.n_obs} cells")
    if "spatial" not in adata.obsm:
        adata.obsm["spatial"] = obs[["x_centroid", "y_centroid"]].to_numpy()
    return adata


# ---------------------------------------------------------------------------
def build_cellcharter(adata, args, outdir):
    import squidpy as sq
    import cellcharter as cc

    X = adata.obsm[args.rep][:, : args.n_pcs].astype(np.float32)
    adata.obsm["X_rep"] = X
    sq.gr.spatial_neighbors(adata, library_key="Donor_Region", coord_type="generic",
                            delaunay=True, spatial_key="spatial")
    cc.gr.remove_long_links(adata)
    cc.gr.aggregate_neighbors(adata, n_layers=args.n_layers, use_rep="X_rep",
                              out_key="X_cellcharter", sample_key="Donor_Region")
    if args.exclude_self:  # cellcharter stacks [self, hop1, hop2, ...]; layer 0 = first n_pcs columns
        adata.obsm["X_cellcharter"] = np.ascontiguousarray(adata.obsm["X_cellcharter"][:, X.shape[1]:])
    Z = adata.obsm["X_cellcharter"]
    print("X_cellcharter:", Z.shape)

    trainer = dict(accelerator=args.accelerator, devices=1, enable_progress_bar=False)
    if args.k is not None:
        model = cc.tl.Cluster(n_clusters=args.k, random_state=args.seed, trainer_params=trainer)
        model.fit(adata, use_rep="X_cellcharter")
        labels = model.predict(adata, use_rep="X_cellcharter")
        best_k = args.k
    else:
        import anndata as ad
        fit_ad = adata
        if args.autok_subsample and args.autok_subsample < adata.n_obs:
            rng = np.random.default_rng(args.seed)
            frac = args.autok_subsample / adata.n_obs
            idx = np.concatenate([
                rng.choice(np.where(adata.obs["Donor_Region"].values == s)[0],
                           size=max(1, int(round(frac * n))), replace=False)
                for s, n in adata.obs["Donor_Region"].value_counts().items()])
            fit_ad = ad.AnnData(obs=adata.obs.iloc[idx][["Donor_Region"]].copy(),
                                obsm={"X_cellcharter": Z[idx]})
            print(f"AutoK fitted on {fit_ad.n_obs} cells")
        autok = cc.tl.ClusterAutoK(n_clusters=(args.kmin, args.kmax), max_runs=args.max_runs,
                                   model_params=dict(random_state=args.seed, trainer_params=trainer))
        autok.fit(fit_ad, use_rep="X_cellcharter")
        best_k = autok.best_k
        labels = autok.predict(adata, use_rep="X_cellcharter", k=best_k)
        try:
            import matplotlib.pyplot as plt
            cc.pl.autok_stability(autok)
            plt.savefig(os.path.join(outdir, "autok_stability.pdf"), bbox_inches="tight")
            plt.close("all")
        except Exception as e:
            print("autok plot failed:", e)
        try:
            np.savetxt(os.path.join(outdir, "autok_stability_raw.txt"), np.atleast_2d(np.asarray(autok.stability)))
        except Exception as e:
            print("could not save stability matrix:", e)
        # also keep neighbouring K's for robustness checks
        for k in sorted(set([best_k - 1, best_k + 1]) & set(range(args.kmin, args.kmax + 1))):
            try:
                adata.obs[f"niche_k{k}"] = pd.Categorical(
                    [f"N{int(v)}" for v in autok.predict(adata, use_rep="X_cellcharter", k=k)])
            except Exception as e:
                print(f"predict k={k} failed:", e)
    adata.obs["niche"] = pd.Categorical([f"N{int(v)}" for v in np.asarray(labels)])
    print("best K =", best_k)
    return best_k


def build_cn(adata, args):
    """Cellular neighbourhoods: k-means on ct_fine composition within radius (per section)."""
    from sklearn.neighbors import radius_neighbors_graph
    from sklearn.cluster import MiniBatchKMeans
    import scipy.sparse as sp

    onehot = pd.get_dummies(adata.obs["ct_fine"]).astype(np.float32)
    comp = np.zeros(onehot.shape, dtype=np.float32)
    for s in adata.obs["Donor_Region"].cat.categories:
        idx = np.where(adata.obs["Donor_Region"].values == s)[0]
        G = radius_neighbors_graph(adata.obsm["spatial"][idx], args.cn_radius, include_self=True)
        C = G @ onehot.values[idx]
        comp[idx] = C / np.clip(C.sum(1, keepdims=True), 1, None)
    adata.obsm["ct_comp"] = comp
    km = MiniBatchKMeans(n_clusters=args.cn_k, random_state=args.seed, n_init=10, batch_size=8192)
    adata.obs["cn"] = pd.Categorical([f"CN{v}" for v in km.fit_predict(comp)])
    pd.DataFrame(km.cluster_centers_, columns=onehot.columns,
                 index=[f"CN{i}" for i in range(args.cn_k)]).to_csv(
        os.path.join(args.outdir_abs, "cn_centroids_composition.csv"))


# ---------------------------------------------------------------------------
def composition_tables(obs, group, outdir):
    tab = pd.crosstab(obs[group], obs["ct_fine"])
    tab.to_csv(os.path.join(outdir, f"{group}_x_celltype_counts.csv"))
    exp = np.outer(tab.sum(1), tab.sum(0)) / tab.values.sum()
    enr = np.log2((tab + 0.5) / (exp + 0.5))
    enr.to_csv(os.path.join(outdir, f"{group}_x_celltype_log2enrichment.csv"))
    per = obs.groupby(["Donor_Region", group], observed=True)["ct_fine"].value_counts(normalize=True)
    per.rename("frac").reset_index().to_csv(os.path.join(outdir, f"{group}_x_celltype_frac_per_section.csv"),
                                             index=False)
    sec = pd.crosstab(obs["Donor_Region"], obs[group], normalize="index")
    sec.to_csv(os.path.join(outdir, f"{group}_frac_per_section.csv"))
    return tab, enr, sec


def c7_permutation(obs, group, n_perm, seed):
    """Among astrocytes in each section, is Ast_c7 over-represented in niche g?"""
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    levels = list(obs[group].cat.categories)
    rows = []
    for s, d in obs.groupby("Donor_Region", observed=True):
        d = d[d["ct_fine"].isin(["Ast_c7", "Ast_other"])]
        lab = (d["ct_fine"] == "Ast_c7").values
        if lab.sum() < 5:
            continue
        code = pd.Categorical(d[group], categories=levels).codes
        obs_n = np.bincount(code[lab], minlength=len(levels))
        null = np.empty((n_perm, len(levels)))
        for i in range(n_perm):
            null[i] = np.bincount(code[rng.permutation(lab)], minlength=len(levels))
        mu, sd = null.mean(0), null.std(0) + 1e-9
        p_hi = (1 + (null >= obs_n).sum(0)) / (n_perm + 1)
        p_lo = (1 + (null <= obs_n).sum(0)) / (n_perm + 1)
        n_ast = np.bincount(code, minlength=len(levels))
        for j, g in enumerate(levels):
            rows.append(dict(Donor_Region=s, niche=g, n_astro=int(n_ast[j]), n_c7=int(obs_n[j]),
                             expected_c7=mu[j], log2_oe=np.log2((obs_n[j] + 0.5) / (mu[j] + 0.5)),
                             z=(obs_n[j] - mu[j]) / sd[j], p_enriched=p_hi[j], p_depleted=p_lo[j],
                             n_c7_section=int(lab.sum())))
    per = pd.DataFrame(rows)
    if per.empty:
        return per, per
    per["w"] = np.sqrt(per["n_c7_section"])
    comb = per.groupby("niche")[per.columns].apply(lambda d: pd.Series({
        "stouffer_z": (d["w"] * d["z"]).sum() / np.sqrt((d["w"] ** 2).sum()),
        "n_sections": len(d),
        "n_sections_z_pos": int((d["z"] > 0).sum()),
        "n_donors_z_pos": d.loc[d["z"] > 0, "Donor_Region"].str.split("_").str[0].nunique(),
        "mean_log2_oe": d["log2_oe"].mean(),
        "total_c7": d["n_c7"].sum(), "total_astro": d["n_astro"].sum()}))
    comb["p_two_sided"] = 2 * norm.sf(np.abs(comb["stouffer_z"]))
    from statsmodels.stats.multitest import multipletests
    comb["fdr"] = multipletests(comb["p_two_sided"], method="fdr_bh")[1]
    return per, comb.sort_values("stouffer_z", ascending=False)


def tau_by_niche(obs, group, tau_col):
    from scipy.stats import wilcoxon
    if tau_col not in obs:
        return None, None
    rows = []
    for s, d in obs.groupby("Donor_Region", observed=True):
        v = d[tau_col]
        if v.notna().sum() == 0:
            continue
        thr = np.nanquantile(v, 0.9)
        sec_mean, sec_hi = np.nanmean(v), np.nanmean(v > thr)
        for g, dg in d.groupby(group, observed=True):
            if len(dg) < 20:
                continue
            m = np.nanmean(dg[tau_col])
            rows.append(dict(Donor_Region=s, niche=g, n=len(dg), mean_tau=m,
                             log2_ratio_mean=np.log2((m + 1e-4) / (sec_mean + 1e-4)),
                             frac_top10=np.nanmean(dg[tau_col] > thr),
                             log2_ratio_top10=np.log2((np.nanmean(dg[tau_col] > thr) + 1e-3) / (sec_hi + 1e-3))))
    per = pd.DataFrame(rows)

    def summ(d):
        out = {"n_sections": len(d), "median_log2_ratio_mean": d["log2_ratio_mean"].median(),
               "median_log2_ratio_top10": d["log2_ratio_top10"].median(),
               "n_sections_up": int((d["log2_ratio_mean"] > 0).sum()),
               "n_donors_up": d.loc[d["log2_ratio_mean"] > 0, "Donor_Region"].str.split("_").str[0].nunique()}
        try:
            out["wilcoxon_p"] = wilcoxon(d["log2_ratio_mean"]).pvalue if len(d) >= 5 else np.nan
        except ValueError:
            out["wilcoxon_p"] = np.nan
        return pd.Series(out)
    comb = per.groupby("niche")[per.columns].apply(summ).sort_values("median_log2_ratio_mean", ascending=False)
    return per, comb


def plots(adata, group, enr, c7_comb, tau_comb, outdir, tau_col):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    obs = adata.obs
    levels = list(obs[group].cat.categories)
    pal = dict(zip(levels, sns.color_palette("tab20", len(levels)) if len(levels) <= 20
                   else sns.color_palette("husl", len(levels))))

    # spatial maps
    secs = list(obs["Donor_Region"].cat.categories)
    ncol = 4
    nrow = int(np.ceil(len(secs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6 * ncol, 6 * nrow))
    for ax, s in zip(np.ravel(axes), secs):
        d = obs[obs["Donor_Region"] == s]
        ax.scatter(d["x_centroid"], d["y_centroid"], c=[pal[g] for g in d[group].astype(str)], s=0.2, linewidths=0)
        ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_title(s); ax.axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", color=pal[g], label=g) for g in levels]
    fig.legend(handles=handles, loc="center right", frameon=False, markerscale=2)
    fig.savefig(os.path.join(outdir, f"{group}_spatial_maps.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # zoomed maps: Ast_c7 on top of niches
    fig, axes = plt.subplots(nrow, ncol, figsize=(6 * ncol, 6 * nrow))
    for ax, s in zip(np.ravel(axes), secs):
        d = obs[obs["Donor_Region"] == s]
        ax.scatter(d["x_centroid"], d["y_centroid"], c=[pal[g] for g in d[group].astype(str)], s=0.2, linewidths=0, alpha=0.4)
        c7 = d[d["ct_fine"] == "Ast_c7"]
        ax.scatter(c7["x_centroid"], c7["y_centroid"], c="k", s=3, linewidths=0)
        ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_title(f"{s} (black = Ast_c7)"); ax.axis("off")
    fig.savefig(os.path.join(outdir, f"{group}_spatial_maps_with_Ast_c7.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # composition enrichment heatmap + pathology side bars
    order = levels
    side = pd.DataFrame(index=order)
    if c7_comb is not None and len(c7_comb):
        side["Ast_c7 z"] = c7_comb["stouffer_z"].reindex(order)
    if tau_comb is not None and len(tau_comb):
        side[f"{tau_col} log2"] = tau_comb["median_log2_ratio_mean"].reindex(order)
    fig, axes = plt.subplots(1, 2, figsize=(4 + 0.6 * enr.shape[1] + 2.5, 1 + 0.45 * len(order)),
                             gridspec_kw=dict(width_ratios=[enr.shape[1], max(side.shape[1], 1) * 1.2]))
    sns.heatmap(enr.reindex(order), cmap="RdBu_r", center=0, vmin=-3, vmax=3, ax=axes[0],
                cbar_kws=dict(label="log2 obs/exp"))
    axes[0].set_title(f"{group}: cell-type composition")
    if side.shape[1]:
        sns.heatmap(side, cmap="PuOr_r", center=0, annot=True, fmt=".2f", ax=axes[1], cbar=False)
        axes[1].set_title("pathology")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{group}_composition_pathology_heatmap.pdf"))
    plt.close(fig)


def markers_and_pseudobulk(adata, group, args, outdir):
    import scanpy as sc
    import scipy.sparse as sp
    rng = np.random.default_rng(args.seed)
    n = min(args.marker_subsample, adata.n_obs)
    idx = np.sort(rng.choice(adata.n_obs, n, replace=False))
    sub = adata[idx].copy()
    sc.tl.rank_genes_groups(sub, group, method="wilcoxon", pts=True)
    df = sc.get.rank_genes_groups_df(sub, None)
    df.groupby("group").head(100).to_csv(os.path.join(outdir, f"{group}_markers_top100.csv"), index=False)

    # pseudobulk counts per section x niche x celltype
    X = adata.layers["counts"] if "counts" in adata.layers else adata.X
    grp = (adata.obs["Donor_Region"].astype(str) + "__" + adata.obs[group].astype(str) + "__" +
           adata.obs["celltype"].astype(str))
    codes, uniq = pd.factorize(grp)
    M = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
    pb = M @ X
    import anndata as ad
    meta = pd.Series(uniq).str.split("__", expand=True)
    meta.columns = ["Donor_Region", group, "celltype"]
    meta["n_cells"] = np.bincount(codes)
    meta.index = uniq
    pb_ad = ad.AnnData(X=sp.csr_matrix(pb), obs=meta, var=pd.DataFrame(index=adata.var_names))
    pb_ad.write_h5ad(os.path.join(outdir, f"pseudobulk_section_{group}_celltype.h5ad"))


# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    os.chdir(args.project)
    if args.brain_region:
        args.outdir = f"{args.outdir}_{args.brain_region}"
    if args.exclude_self:
        args.outdir = f"{args.outdir}_noself"
    if args.k is not None:
        args.outdir = f"{args.outdir}_k{args.k}"
    args.outdir_abs = os.path.abspath(args.outdir)
    os.makedirs(args.outdir_abs, exist_ok=True)
    t0 = time.time()

    adata = load_data(args)
    best_k = build_cellcharter(adata, args, args.outdir_abs)
    print(f"[{time.time() - t0:.0f}s] CellCharter done")
    build_cn(adata, args)
    print(f"[{time.time() - t0:.0f}s] CN done")
    keep = ["Donor_Region", "cell_id", "donor", "brain_region", "celltype", "ct_fine", "ast_cluster",
            "x_centroid", "y_centroid", "niche", "cn"] + [c for c in adata.obs if c.startswith("niche_k")]
    adata.obs[keep].to_csv(os.path.join(args.outdir_abs, "cell_niches.csv"), index=False)

    summary = []
    for group in ["niche", "cn"]:
        od = os.path.join(args.outdir_abs, group)
        os.makedirs(od, exist_ok=True)
        obs = adata.obs
        _, enr, _ = composition_tables(obs, group, od)
        c7_per, c7_comb = c7_permutation(obs, group, args.n_perm, args.seed)
        if len(c7_per):
            c7_per.to_csv(os.path.join(od, f"{group}_Ast_c7_enrichment_per_section.csv"), index=False)
            c7_comb.to_csv(os.path.join(od, f"{group}_Ast_c7_enrichment_combined.csv"))
        tau_per, tau_comb = tau_by_niche(obs, group, args.tau_col)
        if tau_per is not None:
            tau_per.to_csv(os.path.join(od, f"{group}_{args.tau_col}_per_section.csv"), index=False)
            tau_comb.to_csv(os.path.join(od, f"{group}_{args.tau_col}_combined.csv"))
        plots(adata, group, enr, c7_comb if len(c7_per) else None, tau_comb, od, args.tau_col)
        markers_and_pseudobulk(adata, group, args, od)
        if len(c7_per) and tau_comb is not None:
            j = c7_comb[["stouffer_z", "fdr", "n_donors_z_pos"]].join(
                tau_comb[["median_log2_ratio_mean", "n_donors_up"]], how="outer")
            j["grouping"] = group
            summary.append(j)
        print(f"[{time.time() - t0:.0f}s] {group} tests done")

    if summary:
        s = pd.concat(summary)
        s["pathological_candidate"] = (s["stouffer_z"] > 2) & (s["fdr"] < 0.05) & \
            (s["median_log2_ratio_mean"] > 0) & (s["n_donors_up"] >= 3)
        s.to_csv(os.path.join(args.outdir_abs, "pathological_niche_summary.csv"))
        print(s.sort_values("stouffer_z", ascending=False).to_string())

    keep = ["Donor_Region", "cell_id", "donor", "brain_region", "celltype", "ct_fine", "ast_cluster",
            "x_centroid", "y_centroid", "niche", "cn"] + [c for c in adata.obs if c.startswith("niche_k")]
    adata.obs[keep].to_csv(os.path.join(args.outdir_abs, "cell_niches.csv"), index=False)
    np.save(os.path.join(args.outdir_abs, "X_cellcharter.npy"), adata.obsm["X_cellcharter"].astype(np.float32))
    with open(os.path.join(args.outdir_abs, "run_info.txt"), "w") as fh:
        fh.write(f"best_k={best_k}\n" + "\n".join(f"{k}={v}" for k, v in vars(args).items()) + "\n")
    print(f"done in {time.time() - t0:.0f}s ->", args.outdir_abs)


if __name__ == "__main__":
    main()
