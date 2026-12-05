# PSP-spatial-tufted-astrocytes

Analysis code for spatial transcriptomics of tufted astrocytes in progressive supranuclear palsy (PSP).

Data: 10x Xenium 5K sections of PSP brain tissue, paired with AT8 (phospho-tau) and GFAP immunofluorescence (IF) masks.

## Workflow

Notebooks and scripts are numbered in the order they should be run.

### 1. QC, clustering and cell-type annotation

| File | Env | Purpose |
|---|---|---|
| `01a_single_samp_QC_and_unsupervised_clustering.ipynb` | R (`seurat5`) | Load each Xenium sample, QC, and per-sample clustering |
| `01d_merged_samp_and_unsupervised_clustering.default_seg.PyEnv.ipynb` | Python (`cellcomm_py39`) | Merge samples, Harmony integration, clustering and annotation |

### 2. AT8 / GFAP IF masks

| File | Env | Purpose |
|---|---|---|
| `02_IF_mask_to_polygon.env_cellcomm_py39.py` | Python (`cellcomm_py39`) | Convert IF masks into polygons aligned to Xenium coordinates |
| `02a_IF_mask_overlap_w_cells.ipynb` | Python | Overlap between IF masks and cell segmentations |
| `02a_IF_mask_overlap_w_donut.ipynb` | Python | Overlap between IF masks and a ring (donut) around each cell |
| `02b_IF_masks_analysis.ipynb` | Python | AT8 overlap statistics; AT8+ rate and Fisher enrichment per cell type and region |

### 3. AT8+ cell enrichment

| File | Env | Purpose |
|---|---|---|
| `03_AT8-pos_cell_enrichment.ipynb` | Python | AT8+ cell ratio (overlap > 0.2) across cell types and brain regions |

### 4. Astrocytes

| File | Env | Purpose |
|---|---|---|
| `04a_Ast_PSP_subclustering.ipynb` | R (`seurat5`) | Astrocyte subclustering (`RNA_snn_res.0.3`) |
| `04b_Ast_label_transfer.ipynb` | R (`seurat5`) | Transfer astrocyte state labels from an AD reference |
| `04c_DEGs_ast_AT8_pos_vs_neg.ipynb` | R (`seurat5`) | Pseudobulk DEGs: AT8+ vs AT8− astrocytes |

### 5. Niche analysis of cluster-7 (AT8-high) astrocytes

| File | Env | Purpose |
|---|---|---|
| `05a_Ast_clust7_niche_analysis.ipynb` | Python | Niche composition around cluster-7 astrocytes; permutation test |
| `niche_analysis/` | Python + R (`spatial_tx`) | Final-figure pipeline: CellCharter niches, microglial state scores vs distance, LIANA+ cell–cell communication. See [`niche_analysis/README.md`](niche_analysis/README.md) |

## Helper files

- `HelpFunctions.R`: `ReadXenium5k()`, a modified Seurat `ReadXenium()` for Xenium 5K output (from [satijalab/seurat#9060](https://github.com/satijalab/seurat/issues/9060))
- `metrics.py`: segmentation QC metrics (from [Moldia/Xenium_benchmarking](https://github.com/Moldia/Xenium_benchmarking))

## Environments

- `seurat5`: R with Seurat v5, harmony, scCustomize
- `cellcomm_py39`: Python 3.9 with scanpy, harmonypy, spatialdata (0.2.5), spatialdata-io (0.1.5), geopandas
- `spatial_tx`: Python + R environment used by `niche_analysis/` (CellCharter, LIANA+, Seurat)

## Data

Raw and processed data are not included in this repository. Paths in the code point to the project directory on the lab server (`/autofs/space/mindds_001/projects/spatial_psp_xenium5K`).

## License

MIT. See [LICENSE](LICENSE).
