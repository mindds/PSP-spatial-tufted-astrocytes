# Code for `Figures/Final`

**A. CellCharter niches (01–03) → B. microglial state scores vs distance (04–05) → C. LIANA+ (06–09)**.
Each script starts with a **FINAL FIGURES** header listing the parameters and the exact command used.
`run_final_figures.sh` runs them in this order and lists all parameters at the top. Run from the project root with
the `spatial_tx` environment (`/autofs/space/mindds_001/software/envs/spatial_tx`).

| # | Script |  Purpose |
|---|---|---|
| 01 | `01_tau_load_per_cell.py` |  per-cell AT8 load |
| 02 | `02_cellcharter_niches.py` | CellCharter niches (3 runs) and cluster-7 enrichment |
| 03 | `03_niche_celltype_dotplot.py` |  niche × cell-type dot plots |
| 04 | `04_microglia_state_scores_vs_distance_to_AT8_ast.R` |  microglial module scores and distances |
| 05 | `05_microglia_state_scores_vs_distance_plots.R` |  module score vs distance plots |
| 06 | `06_nucleus_counts_all_cells.py` |  nucleus-only counts |
| 07 | `07_liana_spatial_c7_niche.py` |  LIANA+ (whole-cell and nucleus-only) |
| 08 | `08_liana_c7_supp_figures.py` |  LIANA supplementary panels |
| 09 | `09_liana_main_panel_dotplot.py` | LIANA main panel (3 × 2.5 in) |


## Dependency order

```
A  01 ──► 02 ──► 03                         (AT8 load → CellCharter niches → niche dot plots)
B  04 ──► 05                                (module scores → distance plots)
C  06 ──┐
   01 ──┼─► 07 (wholecell + nucleus) ──► 08, 09
   02 ──┘   (07 uses Results/niche_cellcharter/cell_niches.csv from 02)
```

## Inputs

- `Data/Processed_Data/xenium_psp_cell_annotated.h5ad`: QC, clustering, cell-type annotation (scripts 01a/01d)
- `Data/Processed_Data/xenium_psp_cell_annotated.Ast.csv`: astrocyte subclusters, `RNA_snn_res.0.3` (04a)
- `Data/MASK_polygons/`: AT8 / GFAP IF masks as polygons and cell overlap tables (02, 02a)
- `Data/Xenium_raw/*/transcripts.parquet`: raw Xenium output (nucleus-only counts)
- `Data/Reference_Mancuso2024/Mancuso2024_SuppTable1_cell_state_DE.xlsx`
