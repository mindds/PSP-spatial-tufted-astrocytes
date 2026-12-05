#!/usr/bin/env bash
# =============================================================================
# Reproduce Figures/Final (PSP Xenium 5K: tufted-astrocyte niches, microglia, LIANA)
#
# PARAMETERS USED FOR THE FINAL FIGURES
#   General                : PSP striatum (4 donors: d1895, d1991, d2034, d2423); CellCharter also all 8 sections
#                            cluster-7 astrocytes = RNA_snn_res.0.3 == 7 (astrocyte subclustering, script 04a)
#   A. CellCharter         : AT8 load = AT8 area fraction within 10/25/50/100 um (IF mask polygons, 0.2125 um/px);
#                            X_pca_harmony (30 PCs), 3 hops, GMM, AutoK K = 4-20, 10 runs, seed 12345;
#                            final K: cell+neighbours all = 4, neighbours-only all = 6, neighbours-only striatum = 4;
#                            cluster-7 enrichment: within-section permutation (2,000), Stouffer, BH;
#                            colour +/-3 (cell types), +/-1.5 (cluster 7 vs astrocytes)
#   B. State vs distance   : Mancuso 2024 Supp Table 1, top 30 panel markers per state (log2FC >= 0.25,
#                            adj. P < 0.05), no genes excluded; Seurat AddModuleScore; nearest cluster-7
#                            astrocyte, 0-1000 um; window +/-25 um, 5 um steps; score ~ log10(distance + 1) + donor;
#                            BH across 8 states; IRM colour olive #999933
#   C. LIANA+              : anchors cluster-7 astrocytes; controls AT8-negative astrocytes > 100 um from cluster 7;
#                            niche radius 50 um, contact 25 um, consensus resource, expr_prop 0.1, min_cells 5;
#                            bivariate bandwidth 50 um; validated = hit with whole-cell AND nucleus-only counts
#                            (nucleus-only = transcripts qv >= 20 overlapping the nucleus)
#
# Run from the project root, one step at a time (CellCharter needs a GPU node).
# =============================================================================
set -euo pipefail
cd /space/mindds/1/projects/spatial_psp_xenium5K
ENV=/autofs/space/mindds_001/software/envs/spatial_tx
PY=$ENV/bin/python
RS=$ENV/bin/Rscript
F=Scripts/Final

# ---------------- A. CellCharter niches ----------------
# 1. per-cell AT8 load
$PY $F/01_tau_load_per_cell.py --project $PWD --radii 10 25 50 100 --n-jobs 4

# 2. CellCharter niches (three runs)
CUDA_VISIBLE_DEVICES=0 $PY $F/02_cellcharter_niches.py --project $PWD --kmin 4 --kmax 20 --accelerator gpu
CUDA_VISIBLE_DEVICES=0 $PY $F/02_cellcharter_niches.py --project $PWD --exclude-self --kmin 4 --kmax 20 --accelerator gpu
CUDA_VISIBLE_DEVICES=0 $PY $F/02_cellcharter_niches.py --project $PWD --exclude-self --brain-region Striatum --kmin 4 --kmax 20 --accelerator gpu
#    check best_k in Results/niche_cellcharter*/run_info.txt is 4 / 6 / 4; if not, rerun with --k

# 3. niche dot plots (Supp Fig 6 p1-4; main figure = page 4)
$PY $F/03_niche_celltype_dotplot.py --project $PWD

# ---------------- B. Microglial state scores vs distance ----------------
# 4. microglial module scores and distances (top-30 signatures, all genes)
$RS $F/04_microglia_state_scores_vs_distance_to_AT8_ast.R

# 5. module score vs distance figures (main: IRM only; Supp Fig 6 p5: all states)
ADJUST=none PAGES=IRM_only $RS $F/05_microglia_state_scores_vs_distance_plots.R
ADJUST=none                $RS $F/05_microglia_state_scores_vs_distance_plots.R

# ---------------- C. LIANA+ ----------------
# 6. nucleus-only counts (striatum)
$PY $F/06_nucleus_counts_all_cells.py --project $PWD --region Striatum

# 7. LIANA+ (whole-cell and nucleus-only; needs steps 1, 2 and 6)
$PY $F/07_liana_spatial_c7_niche.py --project $PWD --anchor c7 --region Striatum --counts wholecell
$PY $F/07_liana_spatial_c7_niche.py --project $PWD --anchor c7 --region Striatum --counts nucleus

# 8. LIANA supplementary panels (Supp Fig 6 p6-8 = pages 1, 2, 4 of the output)
$PY $F/08_liana_c7_supp_figures.py --project $PWD --panel2 "APOE^TREM2:Microglia:from_ast" \
    "ICAM1^ITGAX_ITGB2:Microglia:from_ast" "CD14^TLR4:Microglia:to_ast" "TGFB3^ENG:Vascular:from_ast" \
    "EDN1^EDNRB:Vascular:to_ast" "PDGFC^PDGFRA:OPC:from_ast" "EGF^ERBB3:Oligodendrocytes:from_ast" \
    "MEGF10^ABCA1:Oligodendrocytes:to_ast"

# 9. LIANA main panel (3 x 2.5 in)
$PY $F/09_liana_main_panel_dotplot.py --project $PWD

echo "Done. Copy/rename into Figures/Final as listed in Scripts/Final/README.md"
