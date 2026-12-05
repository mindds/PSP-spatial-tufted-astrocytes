#!/usr/bin/env python
"""
FINAL FIGURES -- step 9. Main figure LIANA panel (3 x 2.5 in)
Parameters used: --width 3 --height 2.5; pairs (Microglia partner): APOE->TREM2, APOE->SORL1, ICAM1->ITGAX/ITGB2,
  CD14->TLR4, PTPN6->EGFR, GNAI2->EDNRB (all validated with whole-cell and nucleus counts);
  colour = log2(c7/ctrl) (+0.05 pseudocount), RdBu_r clipped at +/-1.5; size = specificity rank
Command (needs step 7):  python Scripts/Final/09_liana_main_panel_dotplot.py --project $PWD
Output: Figures/liana_c7_microglia_main_panel.pdf (= Figures/Final/liana_c7_microgli.pdf)
"""
"""
27_liana_main_panel_dotplot.py
==============================
Main-figure panel (3 x 2.5 in): ligand-receptor pairs between tufted (cluster-7) astrocytes and
microglia, cluster-7 niche vs AT8-negative control-astrocyte niche (LIANA+, PSP striatum, 4 donors).

Shown: pairs that are hits with whole-cell AND nucleus-only counts (specificity rank < 0.05,
log2 ratio > 0.5, higher in >= 3 donors or all testable donors).
  colour = cluster-7 dot: log2(cluster-7 / control) of mean L-R expression (LIANA lr_means,
           whole-cell counts; +0.05 pseudocount, undetected = 0; red-blue scale clipped at +/-1.5);
           control dot: grey reference
  size   = specificity (-log10 specificity rank, capped at 0.001)
  right  = fold change cluster-7 / control niche and donors higher (whole-cell)
  open circle = pair not detected in that niche (< 10% of cells express ligand or receptor)

Usage:  python Scripts/27_liana_main_panel_dotplot.py --project $PWD
Output: Figures/liana_c7_microglia_main_panel.pdf
"""
import argparse
import os

import numpy as np
import pandas as pd

PAIRS = [  # (direction, ligand, receptor, label)
    ("from_ast", "APOE", "TREM2", "APOE → TREM2"),
    ("from_ast", "APOE", "SORL1", "APOE → SORL1"),
    ("from_ast", "ICAM1", "ITGAX_ITGB2", "ICAM1 → ITGAX/ITGB2"),
    ("to_ast", "CD14", "TLR4", "CD14 → TLR4"),
    ("to_ast", "PTPN6", "EGFR", "PTPN6 → EGFR"),
    ("to_ast", "GNAI2", "EDNRB", "GNAI2 → EDNRB"),
]
GROUP_LABEL = {"from_ast": "Tufted astrocyte → microglia", "to_ast": "Microglia → tufted astrocyte"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/autofs/space/mindds_001/projects/spatial_psp_xenium5K")
    ap.add_argument("--root", default="Results/liana_c7_Striatum")
    ap.add_argument("--out", default="Figures/liana_c7_microglia_main_panel.pdf")
    ap.add_argument("--width", type=float, default=3.0)
    ap.add_argument("--height", type=float, default=2.5)
    a = ap.parse_args()
    os.chdir(a.project)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.5, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 0,
    })

    w = pd.read_csv(f"{a.root}_wholecell/A_anchor_vs_ctrl_summary.csv")
    rows = []
    for d, lig, rec, lab in PAIRS:
        q = w[(w["direction"] == d) & (w["partner"] == "Microglia") & (w["ligand_complex"] == lig) &
              (w["receptor_complex"] == rec)]
        if not len(q):
            print("missing:", lig, rec); continue
        r = q.iloc[0]
        rows.append(dict(direction=d, label=lab, a=r["lr_means_anchor"], c=r["lr_means_ctrl"],
                         sa=r["specificity_rank_anchor"], sc=r["specificity_rank_ctrl"],
                         up=int(r["n_donors_up"]), nd=int(r["n_donors"])))
    df = pd.DataFrame(rows)

    cmap = matplotlib.colormaps["RdBu_r"]   # blue = lower, white = no change, red = higher in cluster-7 niche
    norm = matplotlib.colors.TwoSlopeNorm(vcenter=0, vmin=-1.5, vmax=1.5)
    df["l2fc"] = np.log2((df["a"].fillna(0) + 0.05) / (df["c"].fillna(0) + 0.05))

    def size(rank):
        v = -np.log10(np.clip(1.0 if pd.isna(rank) else rank, 1e-3, 1))
        return 6 + v / 3 * 70

    fig = plt.figure(figsize=(a.width, a.height))
    ax = fig.add_axes([0.41, 0.31, 0.22, 0.63])
    # y positions with a gap between the two directions
    y, ypos, yl, groups = 0, [], [], []
    for d in ["from_ast", "to_ast"]:
        sub = df[df["direction"] == d]
        groups.append((d, y))
        for _, r in sub.iterrows():
            ypos.append(y); yl.append(r["label"]); y -= 1
        y -= 0.7
    df["y"] = ypos
    for _, r in df.iterrows():
        for x, val, rank in [(0, r["c"], r["sc"]), (1, r["a"], r["sa"])]:
            if pd.isna(val):
                ax.scatter(x, r["y"], s=10, facecolor="white", edgecolor="0.55", linewidth=0.5, zorder=3)
            else:
                fc = "0.82" if x == 0 else cmap(norm(np.clip(r["l2fc"], -1.5, 1.5)))
                ax.scatter(x, r["y"], s=size(rank), c=[fc], edgecolor="0.3", linewidth=0.3, zorder=3)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(min(ypos) - 0.6, 0.9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Control", "Cluster 7"], rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Astrocyte niche", fontsize=6, labelpad=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(yl)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="0.92", lw=0.4, zorder=0)
    for d, y0 in groups:
        ax.annotate(GROUP_LABEL[d], xy=(0.02, y0 + 0.45), xycoords=("figure fraction", "data"),
                    fontsize=6, fontweight="bold", va="bottom", ha="left", annotation_clip=False)
    # fold change and donors
    for _, r in df.iterrows():
        fc = "n.d. in ctrl" if pd.isna(r["c"]) else f"\u00d7{(r['a'] / r['c']):.1f}"
        ax.text(1.55, r["y"], f"{fc}   {r['up']}/{r['nd']}", va="center", ha="left", fontsize=6)
    ax.text(1.55, 0.55, "c7/ctrl  donors\u2191", va="bottom", ha="left", fontsize=5.6, color="0.35")

    # legends: colour bar + size key (bottom)
    cax = fig.add_axes([0.06, 0.05, 0.25, 0.03])
    cb = matplotlib.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal")
    cb.set_label("log2 (cluster 7 / control)", fontsize=5.8, labelpad=1.5)
    cb.set_ticks([-1.5, 0, 1.5])
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(labelsize=5.5, width=0.4, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    h = [Line2D([], [], marker="o", ls="", markersize=np.sqrt(size(r)), markerfacecolor="0.75",
                markeredgecolor="0.3", markeredgewidth=0.3, label=l) for r, l in [(0.1, "0.1"), (0.01, "0.01"), (0.001, "≤0.001")]]
    h.append(Line2D([], [], marker="o", ls="", markersize=3.2, markerfacecolor="white", markeredgecolor="0.55",
                    markeredgewidth=0.5, label="n.d."))
    fig.legend(handles=h, title="Specificity rank", loc="lower left", bbox_to_anchor=(0.40, 0.0), ncol=4,
               frameon=False, fontsize=5.6, title_fontsize=5.8, handletextpad=0.2, columnspacing=0.7,
               borderaxespad=0.2)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=300)
    print("wrote", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
