#!/usr/bin/env python
"""
FINAL FIGURES -- step 8. Supp Fig 6 pages 6-8 (panels 1, 2 and 5 of the output PDF)
Parameters used: partners Microglia, Vascular, OPC, Oligodendrocytes; hit = specificity rank < 0.05,
  log2 ratio > 0.5, higher in >= 3 donors (or all testable); validated = hit with whole-cell AND nucleus counts;
  bounded ratio log2((c7 + 0.05) / (ctrl + 0.05)); heatmap scale +/-2
Command (needs step 7):
  python Scripts/Final/08_liana_c7_supp_figures.py --project $PWD --panel2 "APOE^TREM2:Microglia:from_ast" \
      "ICAM1^ITGAX_ITGB2:Microglia:from_ast" "CD14^TLR4:Microglia:to_ast" "TGFB3^ENG:Vascular:from_ast" \
      "EDN1^EDNRB:Vascular:to_ast" "PDGFC^PDGFRA:OPC:from_ast" "EGF^ERBB3:Oligodendrocytes:from_ast" \
      "MEGF10^ABCA1:Oligodendrocytes:to_ast"
Output: Figures/liana_c7_striatum_figures.pdf (pages 1, 2, 4 used; page 3 = distance placeholder, page 5 = scatter)
"""
"""
24_liana_c7_figures.py
======================
Manuscript figures for the LIANA+ analysis of cluster-7 (AT8-high, tufted) astrocyte niches,
focused on Microglia, Vascular, OPC and Oligodendrocytes. One PDF, one panel per page.

  1  Dot plot: L-R pairs (grouped by theme) x partner cell type, cluster-7 niche vs control niche,
     two blocks (cluster-7 astrocyte -> partner; partner -> cluster-7 astrocyte).
     colour = mean L-R expression (LIANA lr_means, whole-cell); size = specificity (-log10 rank);
     black ring = pair holds with nucleus-only counts (validated).
  2  Donor consistency: L-R expression in control vs cluster-7 niche, one line per donor,
     for the top validated pair per partner and direction.
  3  Local L-R co-expression vs distance from cluster-7 astrocytes (from script 25), per donor,
     with the AT8-negative control astrocyte profile as reference.
  5  Heatmap: all pairs that are hits with nucleus-only counts; log2(cluster-7 / control).
  6  Robustness: log2(cluster-7 / control) whole-cell vs nucleus-only, all tested pairs.

Ratios in panels 2, 5 and 6 use log2((anchor + 0.05) / (control + 0.05)) with undetected = 0,
which stays bounded when a pair is not detected in the control niche (the LIANA tables report
log2 ratios of 7-9 in that case).
Hit (as in scripts 19 / 22): specificity rank < 0.05 in the cluster-7 niche, log2 ratio > 0.5,
higher in >= 3 donors (or all donors tested if fewer). Validated: hit with whole-cell AND nucleus.

Usage:  python Scripts/24_liana_c7_figures.py --project $PWD
Output: Figures/liana_c7_striatum_figures.pdf
"""
import argparse
import os

import numpy as np
import pandas as pd

PARTNERS = ["Microglia", "Vascular", "OPC", "Oligodendrocytes"]
P_LABEL = {"Microglia": "Microglia", "Vascular": "Vascular", "OPC": "OPC", "Oligodendrocytes": "Oligodendro."}
P_COL = {"Microglia": "#2CA02C", "Vascular": "#D62728", "OPC": "#9467BD", "Oligodendrocytes": "#E6A800"}
DONOR_COL = {"d1895": "#1b9e77", "d1991": "#d95f02", "d2034": "#7570b3", "d2423": "#e7298a"}
THEMES = [
    ("Lipid / APOE", {"APOE", "CLU", "LPL", "PLTP", "MEGF10", "APOC1", "APOD", "LRPAP1"}),
    ("Inflammation / innate", {"ICAM1", "SELPLG", "CD14", "C3", "GAS6", "PROS1", "CCN1", "ANGPTL2", "S100A1",
                               "HSPA4", "LGALS9", "HLA-DRB1", "CX3CL1", "GRN", "TNFSF10", "IL16", "TNFSF13"}),
    ("Matrix / adhesion", {"TNC", "ADAM12", "THBS2", "LAMC1", "COL4A1", "COL4A2", "JAM2", "NCAM1", "CDH1", "ADAM9",
                           "ADAM10", "SPP1", "FN1", "VCAN", "BCAN", "PTPN6", "ST6GAL1"}),
    ("Growth factors", {"EGF", "TGFA", "PDGFB", "PDGFC", "PDGFA", "FGF1", "FGF2", "TGFB1", "TGFB3", "VEGFA",
                        "VEGFB", "IGF1", "BDNF", "FGFR3", "INHBB"}),
    ("Vasoactive / GPCR", {"EDN1", "ADM", "GNAI2", "CALM3", "NTS", "PENK", "SST"}),
    ("Notch / guidance", {"DLL1", "DLL4", "JAG1", "EFNB2", "SEMA4D", "SEMA4B", "NTN1", "RTN4"}),
]
EPS = 0.05


def theme(lig):
    g = str(lig).split("_")[0]
    for name, s in THEMES:
        if g in s:
            return name
    return "Other"


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.fontsize": 6.5,
    })
    return plt


def bratio(a, c):
    return np.log2((pd.Series(a).fillna(0).values + EPS) / (pd.Series(c).fillna(0).values + EPS))


def load(root):
    K = ["direction", "partner", "ligand_complex", "receptor_complex"]
    out = {}
    for c in ["wholecell", "nucleus"]:
        d = f"{root}_{c}"
        s = pd.read_csv(f"{d}/A_anchor_vs_ctrl_summary.csv")
        s["hit"] = (s["specificity_rank_anchor"] < 0.05) & (s["log2_ratio_lr_means"] > 0.5) & \
            (s["n_donors_up"].fillna(0) >= s["n_donors"].fillna(0).clip(upper=3))
        s["bratio"] = bratio(s["lr_means_anchor"], s["lr_means_ctrl"])
        b = pd.read_csv(f"{d}/A_anchor_vs_ctrl_by_subset.csv.gz")
        out[c] = (s, b)
    w, n = out["wholecell"][0], out["nucleus"][0]
    m = w.merge(n[K + ["hit", "bratio", "lr_means_anchor", "lr_means_ctrl", "n_donors_up"]], on=K, how="outer",
                suffixes=("_w", "_n"))
    m["hit_w"] = m["hit_w"].astype("boolean").fillna(False).astype(bool)
    m["hit_n"] = m["hit_n"].astype("boolean").fillna(False).astype(bool)
    m["validated"] = m["hit_w"] & m["hit_n"]
    m["theme"] = m["ligand_complex"].map(theme)
    m["lr"] = m["ligand_complex"].str.replace("_", "/") + " → " + m["receptor_complex"].str.replace("_", "/")
    m = m[m["partner"].isin(PARTNERS)].copy()
    return m, out["wholecell"][1], out["nucleus"][1]


# ------------------------------------------------------------------ panel 1
def panel1(plt, m, max_rows=28):
    import matplotlib as mpl
    from matplotlib.lines import Line2D
    keep = m[m["hit_w"] | m["hit_n"]]
    fig = plt.figure(figsize=(7.2, 9.0))
    vmax = np.nanquantile(pd.concat([keep["lr_means_anchor_w"], keep["lr_means_ctrl_w"]]), 0.97)
    norm = mpl.colors.Normalize(0, vmax)
    cmap = mpl.colormaps["viridis"]

    def sz(rank):
        v = -np.log10(np.clip(pd.Series(rank).fillna(1).values, 1e-3, 1))
        return 3 + v / 3 * 55

    blocks = [("from_ast", "Cluster-7 astrocyte → partner"), ("to_ast", "Partner → cluster-7 astrocyte")]
    x0s = [0.20, 0.66]
    for (direc, ttl), x0 in zip(blocks, x0s):
        k = keep[keep["direction"] == direc]
        rowinfo = k.groupby("lr").agg(theme=("theme", "first"), val=("validated", "max"),
                                      score=("bratio_n", "max")).reset_index()
        rowinfo = rowinfo.sort_values(["val", "score"], ascending=[False, False]).head(max_rows)
        th_order = [t for t, _ in THEMES] + ["Other"]
        rowinfo["t_ord"] = rowinfo["theme"].map({t: i for i, t in enumerate(th_order)})
        rowinfo = rowinfo.sort_values(["t_ord", "score"], ascending=[True, False]).reset_index(drop=True)
        nr = len(rowinfo)
        ax = fig.add_axes([x0, 0.12, 0.30, 0.80 * max(nr, 8) / max_rows])
        ax.set_position([x0, 0.92 - 0.80 * max(nr, 8) / max_rows, 0.30, 0.80 * max(nr, 8) / max_rows])
        y = {lr: nr - 1 - i for i, lr in enumerate(rowinfo["lr"])}
        for j, p in enumerate(PARTNERS):
            for side, (col_a, col_r, dx) in enumerate([("lr_means_ctrl_w", "specificity_rank_ctrl", -0.18),
                                                       ("lr_means_anchor_w", "specificity_rank_anchor", 0.18)]):
                sub = k[(k["partner"] == p) & k["lr"].isin(y)]
                for _, r in sub.iterrows():
                    if pd.isna(r[col_a]):
                        continue
                    ring = side == 1 and r["validated"]
                    ax.scatter(j + dx, y[r["lr"]], s=sz([r[col_r]])[0], c=[cmap(norm(r[col_a]))],
                               edgecolor="black" if ring else "0.6", linewidth=1.0 if ring else 0.3, zorder=3)
        for j in range(len(PARTNERS)):
            ax.axvspan(j - 0.42, j + 0.42, color="0.96", zorder=0)
        ax.set_xlim(-0.5, len(PARTNERS) - 0.5)
        ax.set_ylim(-0.7, nr - 0.3)
        ax.set_xticks([j + dx for j in range(len(PARTNERS)) for dx in (-0.18, 0.18)])
        ax.set_xticklabels(["ctrl", "c7"] * len(PARTNERS), fontsize=5.5)
        for j, p in enumerate(PARTNERS):
            ax.text(j, nr - 0.1, P_LABEL[p], ha="center", va="bottom", fontsize=6.5, color=P_COL[p], fontweight="bold")
        ax.set_yticks([y[lr] for lr in rowinfo["lr"]])
        ax.set_yticklabels(rowinfo["lr"], fontsize=6)
        prev = None
        for i, r in rowinfo.iterrows():
            if r["theme"] != prev:
                yy = y[r["lr"]]
                ax.axhline(yy + 0.5, color="0.75", lw=0.5, zorder=1)
                ax.text(-0.47, yy + 0.42, r["theme"], ha="left", va="top", fontsize=5.6, color="0.3",
                        style="italic", zorder=5,
                        bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.85))
                prev = r["theme"]
        ax.tick_params(axis="y", length=0)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.set_title(ttl, fontsize=8, pad=14, loc="left")
    cax = fig.add_axes([0.20, 0.045, 0.18, 0.012])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal")
    cb.set_label("mean L-R expression (LIANA lr_means)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    h = [Line2D([], [], marker="o", ls="", markersize=np.sqrt(sz([r])[0]), markerfacecolor="0.7",
                markeredgecolor="0.6", markeredgewidth=0.3, label=l) for r, l in [(1, "1"), (0.1, "0.1"), (0.01, "0.01"), (0.001, "≤0.001")]]
    h.append(Line2D([], [], marker="o", ls="", markersize=7, markerfacecolor="white", markeredgecolor="black",
                    markeredgewidth=1.0, label="holds with nucleus-only counts"))
    fig.legend(handles=h, title="specificity rank", loc="lower left", bbox_to_anchor=(0.45, 0.01), ncol=5,
               frameon=False, title_fontsize=6.5, columnspacing=1.0)
    fig.text(0.02, 0.985, "1  Ligand-receptor pairs in the cluster-7 astrocyte niche vs AT8-negative control astrocyte "
             "niche (striatum, whole-cell counts)", fontsize=8.5, fontweight="bold", va="top")
    return fig


# ------------------------------------------------------------------ panel 2
def pick_pairs(m, n_per=1):
    sel = []
    for p in PARTNERS:
        for d in ["from_ast", "to_ast"]:
            c = m[(m["partner"] == p) & (m["direction"] == d)]
            c = c[c["validated"]] if c["validated"].any() else c[c["hit_w"]]
            sel.append(c.sort_values("bratio_n", ascending=False).head(n_per))
    return pd.concat(sel)


def panel2(plt, m, bw, chosen=None):
    if chosen:  # "LIG^REC:Partner:from_ast|to_ast", complexes with "_" as in LIANA
        rows = []
        for c in chosen:
            lr, p, d = c.split(":")
            lig, rec = lr.split("^")
            q = m[(m["ligand_complex"] == lig) & (m["receptor_complex"] == rec) & (m["partner"] == p) &
                  (m["direction"] == d)]
            if len(q):
                rows.append(q.head(1))
            else:
                print("panel 2: not found:", c)
        sel = pd.concat(rows) if rows else pick_pairs(m)
    else:
        sel = pick_pairs(m)
    n = len(sel)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 2.1 * nrow + 0.6), squeeze=False)
    K = ["direction", "partner", "ligand_complex", "receptor_complex"]
    for ax, (_, r) in zip(axes.ravel(), sel.iterrows()):
        q = bw[(bw[K] == r[K].values).all(1) & (bw["subset"] != "pooled")]
        ymax = 0
        for _, d in q.iterrows():
            a, c = d["lr_means_anchor"], d["lr_means_ctrl"]
            yv = [0 if pd.isna(c) else c, 0 if pd.isna(a) else a]
            col = DONOR_COL.get(d["subset"], "grey")
            ax.plot([0, 1], yv, color=col, lw=1.2, alpha=0.9)
            for xi, (yy, na) in enumerate(zip(yv, [pd.isna(c), pd.isna(a)])):
                ax.scatter(xi, yy, s=16, facecolor="white" if na else col, edgecolor=col, lw=0.8, zorder=3)
            ymax = max(ymax, *yv)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["control\nniche", "cluster-7\nniche"])
        ax.set_xlim(-0.3, 1.3); ax.set_ylim(0, ymax * 1.15 + 1e-3)
        src = "c7 astro" if r["direction"] == "from_ast" else P_LABEL[r["partner"]]
        dst = P_LABEL[r["partner"]] if r["direction"] == "from_ast" else "c7 astro"
        ax.set_title(f"{r['lr']}\n{src} → {dst}", fontsize=7, color=P_COL[r["partner"]])
        ax.set_ylabel("mean L-R expression" if ax in axes[:, 0] else "")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker="o", lw=1.2, label=k) for k, c in DONOR_COL.items()]
    h.append(Line2D([], [], color="0.4", marker="o", markerfacecolor="white", lw=0, label="not detected (<10% cells)"))
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("2  Donor consistency of top validated pairs (whole-cell counts)", x=0.02, ha="left",
                 fontsize=8.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return fig


# ------------------------------------------------------------------ panel 3
def panel3(plt, root):
    fig = None
    f = f"{root}_wholecell/C_local_score_vs_distance.csv"
    if not os.path.exists(f):
        fig = plt.figure(figsize=(7.2, 2))
        fig.text(0.02, 0.6, "3  Local L-R co-expression vs distance from cluster-7 astrocytes", fontsize=8.5,
                 fontweight="bold")
        fig.text(0.02, 0.35, f"not available yet: run Scripts/25_liana_local_score_vs_distance.py (expects {f})",
                 fontsize=7)
        return fig
    d = pd.read_csv(f)
    nuc = f.replace("_wholecell", "_nucleus")
    dn = pd.read_csv(nuc) if os.path.exists(nuc) else None
    pairs = d[["pair", "receiver"]].drop_duplicates().values.tolist()
    ncol = 5
    nrow = int(np.ceil(len(pairs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 1.75 * nrow + 0.7), squeeze=False)
    for ax, (pr, rc) in zip(axes.ravel(), pairs):
        s = d[(d["pair"] == pr) & (d["receiver"] == rc) & (d["n_cells"] >= 5)]
        c7 = s[s["reference"] == "c7"]
        ct = s[s["reference"] == "ctrl"]
        for dn_, g in c7.groupby("donor"):
            ax.plot(g["dist_um"], g["mean_local"], color=DONOR_COL.get(dn_, "grey"), lw=0.7, alpha=0.7)
        ax.plot(c7.groupby("dist_um")["mean_local"].mean(), color="black", lw=1.6, label="around cluster-7 astro")
        ax.plot(ct.groupby("dist_um")["mean_local"].mean(), color="0.55", lw=1.2, ls="--", label="around AT8− astro")
        if dn is not None:
            sn = dn[(dn["pair"] == pr) & (dn["receiver"] == rc) & (dn["reference"] == "c7") & (dn["n_cells"] >= 5)]
            ax.plot(sn.groupby("dist_um")["mean_local"].mean(), color="black", lw=1.0, ls=":", label="cluster-7, nucleus-only")
        ax.set_title(f"{pr.replace('^', ' → ')}\nin {P_LABEL.get(rc, rc)}", fontsize=6.8, color=P_COL.get(rc, "k"))
        ax.set_xlabel("distance (µm)")
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    for ax in axes.ravel()[len(pairs):]:
        ax.axis("off")
    axes[0, 0].set_ylabel("local L-R score")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("3  Local L-R co-expression in receiving cells vs distance from the nearest astrocyte "
                 "(thin lines: donors)", x=0.02, ha="left", fontsize=8.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    return fig


# ------------------------------------------------------------------ panel 5
def panel5(plt, m):
    import matplotlib as mpl
    keep = m[m["hit_n"]].copy()
    keep["row"] = keep["lr"]
    cols = [(d, p) for d in ["from_ast", "to_ast"] for p in PARTNERS]
    rows = keep.groupby("row").agg(theme=("theme", "first"), score=("bratio_n", "max")).reset_index()
    th = {t: i for i, (t, _) in enumerate(THEMES)}
    rows["o"] = rows["theme"].map(th).fillna(len(THEMES))
    rows = rows.sort_values(["o", "score"], ascending=[True, False]).reset_index(drop=True)
    # insert a header row before each theme
    labels, kinds, src = [], [], []
    prev = None
    for _, rr in rows.iterrows():
        if rr["theme"] != prev:
            labels.append(rr["theme"]); kinds.append("h"); src.append(None); prev = rr["theme"]
        labels.append(rr["row"]); kinds.append("r"); src.append(rr["row"])
    M = np.full((len(labels), len(cols)), np.nan)
    star = np.zeros_like(M, dtype=bool)
    for i, lr in enumerate(src):
        if lr is None:
            continue
        for j, (d, p) in enumerate(cols):
            q = m[(m["lr"] == lr) & (m["direction"] == d) & (m["partner"] == p)]
            if len(q):
                M[i, j] = q["bratio_n"].iloc[0]
                star[i, j] = bool(q["hit_n"].iloc[0])
    h = 0.14 * len(labels) + 1.6
    fig, ax = plt.subplots(figsize=(5.2, h))
    cmap = mpl.colormaps["RdBu_r"].copy(); cmap.set_bad("0.93")
    Mm = np.ma.masked_invalid(M)
    im = ax.imshow(Mm, cmap=cmap, norm=mpl.colors.TwoSlopeNorm(vcenter=0, vmin=-2, vmax=2), aspect="auto")
    for i, k in enumerate(kinds):
        if k == "h":
            ax.add_patch(mpl.patches.Rectangle((-0.5, i - 0.5), len(cols), 1, facecolor="white", edgecolor="none", zorder=2))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if star[i, j]:
                ax.text(j, i, "*", ha="center", va="center", fontsize=7, color="black", zorder=3)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([P_LABEL[p] for _, p in cols], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6)
    for t, k in zip(ax.get_yticklabels(), kinds):
        if k == "h":
            t.set_fontstyle("italic"); t.set_fontweight("bold"); t.set_color("0.3")
    ax.tick_params(axis="y", length=0)
    ax.axvline(len(PARTNERS) - 0.5, color="black", lw=0.8, zorder=4)
    ax.text((len(PARTNERS) - 1) / 2, -1.2, "cluster-7 astro \u2192 partner", ha="center", fontsize=7)
    ax.text(len(PARTNERS) + (len(PARTNERS) - 1) / 2, -1.2, "partner \u2192 cluster-7 astro", ha="center", fontsize=7)
    cb = fig.colorbar(im, ax=ax, shrink=0.25, pad=0.02, aspect=12)
    cb.set_label("log2 (cluster-7 / control)\nnucleus-only counts", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    ax.set_title("5  All pairs that are hits with nucleus-only counts  (* = hit for that partner)",
                 fontsize=8.5, fontweight="bold", loc="left", pad=22)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ panel 6
def panel6(plt, m):
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    base = m.dropna(subset=["bratio_w", "bratio_n"])
    oth = base[~base["hit_w"] & ~base["hit_n"]]
    ax.scatter(oth["bratio_w"], oth["bratio_n"], s=4, color="0.8", lw=0, label="not a hit")
    for p in PARTNERS:
        v = base[(base["partner"] == p) & base["validated"]]
        wo = base[(base["partner"] == p) & base["hit_w"] & ~base["hit_n"]]
        ax.scatter(v["bratio_w"], v["bratio_n"], s=16, color=P_COL[p], edgecolor="black", lw=0.4,
                   label=f"{P_LABEL[p]}: holds with nucleus")
        ax.scatter(wo["bratio_w"], wo["bratio_n"], s=16, facecolor="white", edgecolor=P_COL[p], lw=0.8,
                   label=f"{P_LABEL[p]}: whole-cell only")
    lim = [min(base["bratio_w"].min(), base["bratio_n"].min()) - 0.2, max(base["bratio_w"].max(), base["bratio_n"].max()) + 0.2]
    ax.plot(lim, lim, color="0.5", lw=0.6, ls="--")
    ax.axhline(0, color="0.7", lw=0.5); ax.axvline(0, color="0.7", lw=0.5)
    ax.set_xlim(lim); ax.set_ylim(lim)
    lab = pd.concat([base[base["validated"]].nlargest(7, "bratio_n"),
                     base[base["hit_w"] & ~base["hit_n"]].nsmallest(3, "bratio_n")])
    lab = lab.sort_values("bratio_n", ascending=False)
    ys = np.linspace(0.92, 0.12, len(lab))
    for yt, (_, r) in zip(ys, lab.iterrows()):
        ax.annotate(f"{r['lr']} ({P_LABEL[r['partner']]})", xy=(r["bratio_w"], r["bratio_n"]), xycoords="data",
                    xytext=(1.03, yt), textcoords="axes fraction", fontsize=5.5, va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", lw=0.3, color="0.55", shrinkA=0, shrinkB=2))
    ax.set_xlabel("log2 (cluster-7 / control), whole-cell counts")
    ax.set_ylabel("log2 (cluster-7 / control), nucleus-only counts")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=5.5, frameon=False, loc="upper left", ncol=1)
    r = np.corrcoef(base["bratio_w"], base["bratio_n"])[0, 1]
    ax.set_title(f"6  Whole-cell vs nucleus-only (all tested pairs; r = {r:.2f})", fontsize=8.5,
                 fontweight="bold", loc="left")
    fig.subplots_adjust(left=0.1, right=0.62, top=0.92, bottom=0.11)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/autofs/space/mindds_001/projects/spatial_psp_xenium5K")
    ap.add_argument("--root", default="Results/liana_c7_Striatum")
    ap.add_argument("--out", default="Figures/liana_c7_striatum_figures.pdf")
    ap.add_argument("--preview-dir", default=None)
    ap.add_argument("--panel2", nargs="*", default=None,
                    help='pairs for panel 2, e.g. "APOE^TREM2:Microglia:from_ast" "EDN1^EDNRB:Vascular:to_ast"')
    a = ap.parse_args()
    os.chdir(a.project)
    plt = setup()
    from matplotlib.backends.backend_pdf import PdfPages
    m, bw, bn = load(a.root)
    print(f"pairs with the 4 partners: {len(m)}; whole-cell hits {int(m['hit_w'].sum())}, "
          f"nucleus hits {int(m['hit_n'].sum())}, validated {int(m['validated'].sum())}")
    m.to_csv(a.out.replace(".pdf", "_table.csv"), index=False)
    figs = [panel1(plt, m), panel2(plt, m, bw, a.panel2), panel3(plt, a.root), panel5(plt, m), panel6(plt, m)]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with PdfPages(a.out) as pdf:
        for i, f in enumerate(figs, 1):
            pdf.savefig(f)
            if a.preview_dir:
                f.savefig(os.path.join(a.preview_dir, f"liana_p{i}.png"), dpi=120)
            plt.close(f)
    print("wrote", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
