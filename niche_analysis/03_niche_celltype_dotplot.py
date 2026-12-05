#!/usr/bin/env python
"""
FINAL FIGURES -- step 3. Supp Fig 6 pages 1-4; main figure niche dot plot = page 4
Parameters used: --set main (runs: noself all sections K=6, noself striatum K=4, cell+neighbours all K=4)
  cell-type colour: log2(obs/exp) vs all cells, scale +/-3; cluster-7 colour: within-section mean log2(obs/exp)
  vs all astrocytes, scale +/-1.5; size: % of cell type in niche; ring: z > 2, FDR < 0.05, >= 3/4 donors
Command (needs step 2):  python Scripts/Final/03_niche_celltype_dotplot.py --project $PWD
Output: Figures/niche_celltype_enrichment_dotplots_main.pdf (page 1 bar chart, pages 2-4 dot plots)
        main figure: page 4 (= Figures/Final/niche_celltype_enrichment_dotplots_all sections.pdf)
"""
"""
23_niche_celltype_dotplot.py
============================
One multi-page PDF of cell-type enrichment dot plots for every niche run
(CellCharter niches and cell-type-composition neighbourhoods), with cluster-7 astrocytes
shown as a separate column.

Per page (one niche run):
  rows     niches, ordered by similarity of their enrichment profile; labelled with the
           enriched cell types
  columns  cell types (Ast_other = all non-cluster-7 astrocytes) | Ast_c7
  colour   log2(observed / expected) cell-type count in the niche (pooled over sections)
  size     % of that cell type's cells located in the niche (each column sums to 100%)
  Ast_c7   black ring = enriched among astrocytes (within-section label permutation,
           Stouffer z > 2, FDR < 0.05, z > 0 in >= 3 of 4 donors); z and number of donors with z > 0 printed
  right    niche size (% of all cells)

Usage:  python Scripts/23_niche_celltype_dotplot.py --project $PWD
Output: Figures/niche_celltype_enrichment_dotplots.pdf
"""
import argparse
import os

import numpy as np
import pandas as pd

CT_ORDER = ["Neurons", "Oligodendrocytes", "OPC", "Ast_other", "Microglia", "Vascular", "Unassigned"]
CT_LABEL = {"Neurons": "Neurons", "Oligodendrocytes": "Oligodendrocytes", "OPC": "OPC",
            "Ast_other": "Astrocytes (other)", "Microglia": "Microglia", "Vascular": "Vascular",
            "Unassigned": "Unassigned", "Ast_c7": "Astrocytes\ncluster 7"}
SHORT = {"Neurons": "Neu", "Oligodendrocytes": "Oligo", "OPC": "OPC", "Ast_other": "Ast",
         "Microglia": "MG", "Vascular": "Vasc", "Unassigned": "Unassigned"}

RUNS_MAIN = [  # (directory, grouping, title)
    ("niche_cellcharter_noself", "niche", "CellCharter niches, neighbours only, all sections"),
    ("niche_cellcharter_Striatum_noself", "niche", "CellCharter niches, neighbours only, striatum"),
    ("niche_cellcharter", "niche", "CellCharter niches, cell + neighbours, all sections"),
]
RUNS = [  # (directory, grouping, title)
    ("niche_cellcharter_noself", "niche", "CellCharter niches, neighbours only, all sections"),
    ("niche_cellcharter_noself_k12", "niche", "CellCharter niches, neighbours only, all sections (K = 12)"),
    ("niche_cellcharter_Striatum_noself", "niche", "CellCharter niches, neighbours only, striatum"),
    ("niche_cellcharter", "niche", "CellCharter niches, cell + neighbours, all sections"),
    ("niche_cellcharter_k16", "niche", "CellCharter niches, cell + neighbours, all sections (K = 16)"),
    ("niche_cellcharter", "cn", "Cell-type neighbourhoods (50 µm composition), all sections"),
    ("niche_cellcharter_Striatum_noself", "cn", "Cell-type neighbourhoods (50 µm composition), striatum"),
]


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    })
    return plt


def load_run(rundir, g):
    counts = pd.read_csv(os.path.join(rundir, g, f"{g}_x_celltype_counts.csv"), index_col=0)
    c7f = os.path.join(rundir, g, f"{g}_Ast_c7_enrichment_combined.csv")
    c7 = pd.read_csv(c7f, index_col=0) if os.path.exists(c7f) else None
    k = None
    rif = os.path.join(rundir, "run_info.txt")
    if os.path.exists(rif):
        k = open(rif).readline().strip().split("=")[-1]
    return counts, c7, k


def enrichment(counts):
    exp = np.outer(counts.sum(1), counts.sum(0)) / counts.values.sum()
    l2 = np.log2((counts + 0.5) / (exp + 0.5))
    share = counts / counts.sum(0) * 100
    return l2, share


def niche_num(name):
    import re
    m = re.search(r"(\d+)$", str(name))
    return (int(m.group(1)) if m else 10 ** 6, str(name))


def order_rows(l2):
    from scipy.cluster.hierarchy import leaves_list, linkage
    if len(l2) < 3:
        return list(l2.index)
    Z = linkage(l2.clip(-3, 3).values, method="average", metric="euclidean")
    return list(l2.index[leaves_list(Z)])


def row_label(name, l2row):
    up = l2row.drop(labels=["Ast_c7"], errors="ignore").sort_values(ascending=False)
    top = [SHORT[c] for c, v in up.items() if v > 0.5 and c in SHORT][:3]
    return f"{name}  " + ("/".join(top) if top else "mixed")


def page(plt, counts, c7, title, k, cmap, norm, norm7):
    from matplotlib.lines import Line2D
    cts = [c for c in CT_ORDER if c in counts.columns]
    has_c7 = "Ast_c7" in counts.columns
    l2, share = enrichment(counts)
    if has_c7:
        # cluster 7 vs all astrocytes, computed within each section and averaged over sections
        # (mean log2 obs/exp from the permutation test; same quantity the z-score is based on).
        # Pooling counts instead would let the section with most cluster-7 cells dominate.
        if c7 is not None and "mean_log2_oe" in c7:
            c7_l2 = c7["mean_log2_oe"].reindex(counts.index).fillna(0)
        else:
            ast = counts["Ast_c7"] + counts.get("Ast_other", 0)
            frac_all = counts["Ast_c7"].sum() / ast.sum()
            c7_l2 = np.log2(((counts["Ast_c7"] + 0.5) / (ast + 0.5 / frac_all)) / frac_all)
    rows = sorted(counts.index, key=niche_num)
    nr = len(rows)
    ncol = len(cts) + (1 if has_c7 else 0)

    h = max(4.0, 0.28 * nr + 1.9)
    W = 8.0
    fig = plt.figure(figsize=(W, h))
    left, bottom, top_ = 0.22, 1.05 / h, 1 - 0.6 / h
    hgt = top_ - bottom
    cw = 0.045
    w_ct = cw * len(cts)
    ax = fig.add_axes([left, bottom, w_ct, hgt])
    x7 = left + w_ct + 0.02
    ax7 = fig.add_axes([x7, bottom, cw, hgt]) if has_c7 else None
    axz = fig.add_axes([x7 + cw + 0.005, bottom, 0.11, hgt]) if has_c7 else None
    xb = (x7 + cw + 0.125) if has_c7 else (left + w_ct + 0.03)
    axb = fig.add_axes([xb, bottom, 0.09, hgt])
    xleg = xb + 0.09 + 0.035

    def size(v):
        return 4 + (np.clip(v, 0, 100) / 100) ** 0.75 * 260

    yy = np.arange(nr)[::-1]
    ymap = dict(zip(rows, yy))
    for j, ct in enumerate(cts):
        for r in rows:
            ax.scatter(j, ymap[r], s=size(share.loc[r, ct]), c=[cmap(norm(l2.loc[r, ct]))],
                       edgecolor="0.35", linewidth=0.3, zorder=3)
    ax.set_xlim(-0.6, len(cts) - 0.4)
    ax.set_ylim(-0.7, nr - 0.3)
    ax.set_xticks(range(len(cts)))
    ax.set_xticklabels([CT_LABEL[c] for c in cts], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(yy)
    ax.set_yticklabels([row_label(r, l2.loc[r]) for r in rows])
    ax.grid(color="0.92", lw=0.5, zorder=0)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

    if has_c7:
        for r in rows:
            sig = False
            if c7 is not None and r in c7.index:
                sig = (c7.loc[r, "stouffer_z"] > 2) and (c7.loc[r, "fdr"] < 0.05) and \
                    (c7.loc[r, "n_donors_z_pos"] >= 3)
            ax7.scatter(0, ymap[r], s=size(share.loc[r, "Ast_c7"]), c=[cmap(norm7(c7_l2.loc[r]))],
                        edgecolor="black" if sig else "0.35", linewidth=1.4 if sig else 0.3, zorder=3)
            if c7 is not None and r in c7.index:
                z = c7.loc[r, "stouffer_z"]
                nd = int(c7.loc[r, "n_donors_z_pos"])
                axz.text(0.02, ymap[r], f"z = {z:5.1f}  ({nd}/4)", va="center", ha="left", fontsize=7,
                         fontweight="bold" if sig else "normal", color="black" if sig else "0.4")
        ax7.set_xlim(-0.6, 0.6); ax7.set_ylim(ax.get_ylim())
        ax7.set_xticks([0]); ax7.set_xticklabels([CT_LABEL["Ast_c7"]], rotation=45, ha="right",
                                                 rotation_mode="anchor")
        ax7.set_yticks([]); ax7.grid(axis="y", color="0.92", lw=0.5, zorder=0)
        for s in ["top", "right", "left"]:
            ax7.spines[s].set_visible(False)
        axz.set_xlim(0, 1); axz.set_ylim(ax.get_ylim()); axz.axis("off")
        axz.text(0.02, nr - 0.25, "cluster 7 vs other\nastrocytes", fontsize=7, va="bottom", color="0.3")

    pct = counts.sum(1) / counts.values.sum() * 100
    axb.barh([ymap[r] for r in rows], [pct[r] for r in rows], height=0.6, color="0.65")
    axb.set_ylim(ax.get_ylim()); axb.set_yticks([])
    axb.set_xlabel("% of cells")
    for s in ["top", "right"]:
        axb.spines[s].set_visible(False)

    fig.text(0.02, 1 - 0.2 / h, title, fontsize=9, fontweight="bold", va="top")

    # legends (right): size key + c7 ring on top, colour bar below
    import matplotlib as mpl
    handles = [Line2D([], [], marker="o", ls="", markersize=np.sqrt(size(v)), markerfacecolor="0.8",
                      markeredgecolor="0.35", markeredgewidth=0.3, label=f"{v}%") for v in (10, 25, 50)]
    if has_c7:
        handles.append(Line2D([], [], marker="o", ls="", markersize=7, markerfacecolor="white",
                              markeredgecolor="black", markeredgewidth=1.4, label="c7 enriched\n(z > 2, FDR < 0.05,\n\u2265 3 of 4 donors)"))
    fig.legend(handles=handles, title="% of cell type\nin niche", loc="upper left",
               bbox_to_anchor=(xleg - 0.01, top_ + 0.02), frameon=False, fontsize=6.5, title_fontsize=6.5,
               labelspacing=1.0, handletextpad=0.6, alignment="left")
    cb_h = min(0.28, hgt * 0.3)

    def cbar(x, nrm, label):
        cax = fig.add_axes([x, bottom, 0.012, cb_h])
        cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=nrm)
        cb.set_label(label, fontsize=6.2, labelpad=2)
        cb.ax.tick_params(labelsize=6, width=0.5, length=2)
        cb.outline.set_linewidth(0.5)

    cbar(xleg, norm, "log2 (obs / exp)\ncell types vs all cells")
    if has_c7:
        cbar(xleg + 0.075, norm7, "log2 (obs / exp)\ncluster 7 vs astrocytes")
    return fig


def summary_page(plt, collected, cmap, norm):
    """Page 1: Ast_c7 enrichment across all runs (rows = niche, grouped by run)."""
    recs = []
    for title, counts, c7 in collected:
        if c7 is None or "Ast_c7" not in counts:
            continue
        l2, _ = enrichment(counts)
        for r in counts.index:
            if r not in c7.index:
                continue
            recs.append(dict(run=title, niche=row_label(r, l2.loc[r]), z=c7.loc[r, "stouffer_z"],
                             fdr=c7.loc[r, "fdr"], l2=l2.loc[r, "Ast_c7"], nd=int(c7.loc[r, "n_donors_z_pos"])))
    d = pd.DataFrame(recs)
    d["_k"] = d["niche"].str.split().str[0].map(lambda x: niche_num(x))
    d = d.sort_values(["run", "_k"])
    fig_h = 0.16 * len(d) + 0.32 * d["run"].nunique() + 1.3
    fig, ax = plt.subplots(figsize=(6.0, fig_h))
    y, yt, yl = 0, [], []
    for run in [t for t, _, _ in collected if t in set(d["run"])]:
        sub = d[d["run"] == run]
        ax.text(0.0, y + 0.1, run, fontsize=7.5, fontweight="bold", va="bottom", ha="left",
                transform=ax.get_yaxis_transform())
        y -= 0.9
        for _, r in sub.iterrows():
            sig = r["z"] > 2 and r["fdr"] < 0.05 and r["nd"] >= 3
            dep = r["z"] < -2 and r["fdr"] < 0.05 and r["nd"] <= 1
            ax.barh(y, r["z"], height=0.7, color="#B2182B" if sig else ("#2166AC" if dep else "0.75"), lw=0)
            yt.append(y); yl.append(f"{r['niche']}  ({r['nd']}/4)")
            y -= 1
        y -= 0.5
    ax.axvline(0, color="0.3", lw=0.6)
    for v in (-2, 2):
        ax.axvline(v, color="0.6", lw=0.5, ls="--")
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.5)
    ax.set_ylim(y + 0.3, 1.2)
    ax.set_xlabel("Cluster-7 enrichment among astrocytes (Stouffer z across sections)")
    for s_ in ["top", "right"]:
        ax.spines[s_].set_visible(False)
    ax.set_title("Cluster-7 astrocyte enrichment among astrocytes, per niche\n"
                 "red: enriched (z > 2, FDR < 0.05, \u2265 3/4 donors)\nblue: depleted (z < \u22122, FDR < 0.05, \u2264 1/4 donors)\n(n/4): donors with z > 0",
                 fontsize=8, loc="left")
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/autofs/space/mindds_001/projects/spatial_psp_xenium5K")
    ap.add_argument("--set", default="main", choices=["main", "all"],
                    help="main: 3 selected runs; all: every run (both start with the z-score bar page)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preview-dir", default=None, help="also write PNG previews of each page here")
    a = ap.parse_args()
    os.chdir(a.project)
    plt = setup_mpl()
    import matplotlib as mpl
    from matplotlib.backends.backend_pdf import PdfPages
    cmap = mpl.colormaps["RdBu_r"]
    norm = mpl.colors.TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
    norm7 = mpl.colors.TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=1.5)

    collected, figs = [], []
    runs = RUNS_MAIN if a.set == "main" else RUNS
    out = a.out or ("Figures/niche_celltype_enrichment_dotplots_main.pdf" if a.set == "main"
                    else "Figures/niche_celltype_enrichment_dotplots.pdf")
    for d, g, title in runs:
        rd = os.path.join("Results", d)
        if not os.path.exists(os.path.join(rd, g, f"{g}_x_celltype_counts.csv")):
            print("skip (missing):", rd, g)
            continue
        counts, c7, k = load_run(rd, g)
        t = title + (f" (K = {k})" if g == "niche" and "K =" not in title and k else "")
        collected.append((t, counts, c7))
        figs.append(page(plt, counts, c7, t, None, cmap, norm, norm7))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with PdfPages(out) as pdf:
        pages = [summary_page(plt, collected, cmap, norm)] + figs
        for i, f in enumerate(pages, 1):
            pdf.savefig(f)
            if a.preview_dir:
                f.savefig(os.path.join(a.preview_dir, f"page{i}.png"), dpi=110)
            plt.close(f)
    print("wrote", os.path.abspath(out), f"({len(pages)} pages)")


if __name__ == "__main__":
    main()
