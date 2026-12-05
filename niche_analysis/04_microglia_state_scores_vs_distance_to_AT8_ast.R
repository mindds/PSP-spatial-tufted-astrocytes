## =====================================================================
## FINAL FIGURES -- step 4 (module scores). Feeds: main IRM panel, Supp Fig 6 p5
## Parameters used for the final figures (all are the script defaults below):
##   SIG_SET       = top30   (Mancuso 2024 Supp Table 1, sheet "all"; no genes excluded,
##                            i.e. EXCLUDE_GENES empty -> IRM keeps NAMPT and IRF1)
##   TOP_N = 30, MIN_LFC = 0.25, adj. P < 0.05, marker must be on the Xenium panel
##   REGION = Striatum, AT8_POS = 0.2, MAX_DIST = 1000 um, MIN_GENES = 10
##   genes scored: HM 30, CRM2 30, DAM 30, IRM 30, CRM1 15, tCRM 9, HLA 7, RM 5
## Command (project root):
##   Rscript Scripts/Final/04_microglia_state_scores_vs_distance_to_AT8_ast.R
## Output: Results/microglia_state_vs_AT8ast_distance/
##   microglia_state_scores_and_distance.csv.gz, Mancuso2024_signatures_used.csv
##   (= Figures/Final/Mancuso2024_signatures_used.csv)
## =====================================================================
## =====================================================================
## Microglial state signature scores as a function of distance to
## AT8+ ("tufted") astrocytes  -- Xenium 5K, PSP
##
## Signatures : Mancuso et al. 2024 Nat Neurosci, Supplementary Table 1
##              (DE between xenografted human microglia cell states)
## Scores     : Seurat::AddModuleScore on log-normalised raw counts,
##              microglia only
## Anchors    : (A) astrocytes with ratio_AT8_in_soma_plus_donut > 0.2
##              (B) astrocyte cluster 7 (RNA_snn_res.0.3 == 7, script 04a)
## Distance   : centroid-to-centroid distance from each microglia to the
##              nearest anchor astrocyte in the same section (<= 1000 um)
##
## Run from the project root:
##   Rscript Scripts/06_microglia_state_scores_vs_distance_to_AT8_ast.R
## =====================================================================
pkgs <- c("data.table", "Matrix", "Seurat", "RANN", "ggplot2", "patchwork", "readxl", "mgcv")
miss <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(miss)) stop("Missing R packages: ", paste(miss, collapse = ", "),
                       '\nInstall with: install.packages(c("', paste(miss, collapse = '","'), '"))')
suppressPackageStartupMessages({
  library(data.table); library(Matrix); library(Seurat)
  library(RANN); library(ggplot2); library(patchwork)
})
set.seed(42)

## ---------------- 0. parameters ----------------
proj     <- "."
fpath    <- file.path(proj, "Data/Processed_Data/xenium_psp_cell_annotated")
ref_xlsx <- file.path(proj, "Data/Reference_Mancuso2024/Mancuso2024_SuppTable1_cell_state_DE.xlsx")
## signature set:  SIG_SET=top30 (default) -> top 30 panel markers per state from Supp Table 1
##                 SIG_SET=fig1d           -> the top-10 markers shown in Mancuso Fig. 1d
SIG_SET  <- Sys.getenv("SIG_SET", "top30")
stopifnot(SIG_SET %in% c("top30", "fig1d"))
sfx      <- if (SIG_SET == "top30") "" else paste0("_", SIG_SET)
## optional: drop genes from the signatures before scoring, e.g. EXCLUDE_GENES=NAMPT,IRF1
## (results then go to <base>_<SIG_SET>_no<GENES>; use that name as SIG_SET for script 06b)
EXCL <- strsplit(Sys.getenv("EXCLUDE_GENES", ""), ",")[[1]]
if (length(EXCL)) sfx <- paste0("_", SIG_SET, "_no", paste(EXCL, collapse = "_"))
base_dir <- file.path(proj, "Results/microglia_state_vs_AT8ast_distance")   # shared cache lives here
out_dir  <- paste0(base_dir, sfx)
dir.create(base_dir, showWarnings = FALSE, recursive = TRUE)
fig_dir  <- file.path(proj, "Figures")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

REGION    <- "Striatum"   # analysis restricted to PSP striatum sections
AT8_POS   <- 0.2     # AT8 ratio threshold for anchor definition A
MAX_DIST  <- 1000    # um
TOP_N     <- 30      # top markers per state (by log2FC) present on the panel
MIN_LFC   <- 0.25
MIN_GENES <- 10      # states with fewer panel genes are flagged as unreliable

## ---------------- 1. reference signatures ----------------
ref   <- as.data.table(readxl::read_excel(ref_xlsx, sheet = "all"))
genes <- read.csv(file.path(fpath, "genes.csv"))[[1]]
short <- c("Homeostatic (HM)" = "HM", "Transitioning CRM" = "tCRM",
           "Cytokines response 1 (CRM-1)" = "CRM1", "Cytokines response 2 (CRM-2)" = "CRM2",
           "Ribosomal response (RM)" = "RM", "Disease associated (DAM)" = "DAM",
           "Antigen-presenting response (HLA)" = "HLA", "Interferon response (IRM)" = "IRM")
ref <- ref[cluster %in% names(short)]
ref[, state := short[cluster]]
ref[, on_panel := gene %in% genes]
if (SIG_SET == "top30") {
  sig_dt <- ref[avg_log2FC >= MIN_LFC & p_val_adj < 0.05 & on_panel][order(state, -avg_log2FC)]
  sig_dt <- sig_dt[, head(.SD, TOP_N), by = state]
  cov_dt <- ref[avg_log2FC >= MIN_LFC & p_val_adj < 0.05,
                .(n_ref_markers = .N, n_on_panel = sum(on_panel)), by = state]
} else {
  ## top-10 markers per state as displayed in Mancuso et al. 2024, Fig. 1d (heatmap)
  fig1d <- list(
    HM   = c("P2RY12","CX3CR1","P2RY13","MAF","LYVE1","CST3","LPAR6","SFMBT2","ABCG2","FCGRT"),
    tCRM = c("FOS","JUN","DUSP1","KLF2","HSPA1A","IER2","IER3","RHOB","JUNB","CH25H"),
    CRM1 = c("RGS16","SGK1","PHACTR1","EGR1","MCL1","NEAT1","KLF6","MIR142","CD69","OTUD1"),
    CRM2 = c("CCL4","CCL3","CCL2","IL1B","CCL4L2","NFKBIA","SOD2","CCL3L1","GPR84","GADD45B"),
    RM   = c("TPT1","RPS3A","RPL13","RPS23","RPS4X","RPL34","RPS8","RPS14","RPL30","RPS24"),
    DAM  = c("CD9","APOC1","SPP1","LGALS1","LGALS3","GPNMB","ASAH1","LIPA","PLA2G7","CTSD"),
    HLA  = c("HLA-DRA","HLA-DPA1","HLA-DRB5","HLA-DRB1","CD74","HLA-DPB1","HLA-DMA","HLA-DQA1","MS4A6A","HLA-DMB"),
    IRM  = c("CXCL10","CCL8","ISG15","IFI6","IFITM3","IFIT1","MX1","IFIT3","IFI44L","IFIT2"))
  f1 <- rbindlist(lapply(names(fig1d), function(s) data.table(state = s, gene = fig1d[[s]])))
  f1[, on_panel := gene %in% genes]
  cov_dt <- f1[, .(n_ref_markers = .N, n_on_panel = sum(on_panel)), by = state]
  sig_dt <- merge(f1[(on_panel)], ref[, .(state, gene, avg_log2FC, p_val_adj, pct.1, pct.2)],
                  by = c("state", "gene"), all.x = TRUE, sort = FALSE)
  MIN_GENES <- 4
}
if (length(EXCL)) { cat("\n[signatures] excluded:\n"); print(sig_dt[gene %in% EXCL, .(state, gene)]); sig_dt <- sig_dt[!gene %in% EXCL] }
sig    <- split(sig_dt$gene, sig_dt$state)
cov_dt[, n_used := lengths(sig)[state]]
cat("\n[signatures]", SIG_SET, ": reference markers and panel coverage\n"); print(cov_dt)
fwrite(sig_dt[, .(state, gene, avg_log2FC, p_val_adj, pct.1, pct.2)],
       file.path(out_dir, "Mancuso2024_signatures_used.csv"))
state_levels <- c("HM", "RM", "DAM", "HLA", "tCRM", "CRM1", "CRM2", "IRM")
state_levels <- state_levels[state_levels %in% names(sig)]

## ---------------- 2. metadata ----------------
meta <- fread(file.path(fpath, "cell_meta.csv"))
cells <- read.csv(file.path(fpath, "cell_ids.csv"))[[1]]   # ids contain "|": do not let fread guess sep
meta[, key := paste0(Donor_Region, "|", cell_id)]
stopifnot(identical(meta$key, cells))            # row order of counts.mtx

at8 <- fread(file.path(proj, "Data/Processed_Data/xenium_psp_cell_annotated.noise_removed_and_w_AT8_ratio.csv"))
at8[, key := paste0(Donor_Region, "|", cell_uid)]
meta[, at8_ratio := at8$ratio_AT8_in_soma_plus_donut[match(key, at8$key)]]
meta[, c("Donor", "Region") := tstrsplit(Donor_Region, "_")]
meta[, row_i := .I]
meta <- meta[!is.na(at8_ratio)]                  # drop cells in noisy regions (as in 04a / 05c)
meta <- meta[Region == REGION]                   # PSP striatum sections only

ast <- fread(file.path(proj, "Data/Processed_Data/xenium_psp_cell_annotated.Ast.csv"))
clust7_keys <- ast[RNA_snn_res.0.3 == 7, Donor_Cell]

meta[, anchor_AT8  := celltype == "Astrocytes" & at8_ratio > AT8_POS]
meta[, anchor_cl7  := key %in% clust7_keys]
cat("\n[anchors] per section\n")
print(meta[, .(n_microglia = sum(celltype == "Microglia"), n_ast = sum(celltype == "Astrocytes"),
               AT8pos_ast = sum(anchor_AT8), cluster7_ast = sum(anchor_cl7),
               both = sum(anchor_AT8 & anchor_cl7)), by = Donor_Region][order(Donor_Region)])

## ---------------- 3. distance to nearest anchor ----------------
mg <- meta[celltype == "Microglia"]
nearest <- function(flag) {
  out <- rep(NA_real_, nrow(mg))
  for (s in unique(mg$Donor_Region)) {
    a <- meta[Donor_Region == s & get(flag), .(x_centroid, y_centroid)]
    i <- which(mg$Donor_Region == s)
    if (nrow(a) == 0 || length(i) == 0) next
    out[i] <- nn2(as.matrix(a), as.matrix(mg[i, .(x_centroid, y_centroid)]), k = 1)$nn.dists[, 1]
  }
  out
}
mg[, dist_AT8 := nearest("anchor_AT8")]
mg[, dist_cl7 := nearest("anchor_cl7")]

## ---------------- 4. module scores from raw counts ----------------
cache <- file.path(base_dir, sprintf("%s_microglia_counts.rds", REGION))
if (file.exists(cache)) {
  cnt <- readRDS(cache); stopifnot(identical(rownames(cnt), mg$key))
  cat("\n[counts] loaded cached microglia counts:", cache, "\n")
} else {
  cat("\n[counts] reading counts.mtx (large) ...\n")
  trip <- fread(file.path(fpath, "counts.mtx"), skip = 3, col.names = c("i", "j", "x"))
  trip <- trip[i %in% mg$row_i]
  cnt  <- sparseMatrix(i = match(trip$i, mg$row_i), j = trip$j, x = trip$x,
                       dims = c(nrow(mg), length(genes)), dimnames = list(mg$key, genes))
  rm(trip); gc()
  saveRDS(cnt, cache)
}
obj <- CreateSeuratObject(counts = t(cnt), min.cells = 0, min.features = 0)
obj <- NormalizeData(obj, verbose = FALSE)
obj <- AddModuleScore(obj, features = sig[state_levels], name = "MS_", seed = 1)
sc  <- as.data.table(obj@meta.data[, paste0("MS_", seq_along(state_levels))])
setnames(sc, state_levels)
mg <- cbind(mg, sc)
mg[, nCount := obj$nCount_RNA]

keep_cols <- c("key", "Donor", "Region", "Donor_Region", "x_centroid", "y_centroid", "nCount",
               "at8_ratio", "dist_AT8", "dist_cl7", state_levels)
fwrite(mg[, ..keep_cols], file.path(out_dir, "microglia_state_scores_and_distance.csv.gz"))

## ---------------- 5. long table, z-score within section ----------------
long <- melt(mg[, ..keep_cols], measure.vars = state_levels, variable.name = "state", value.name = "score")
long[, z := as.numeric(scale(score)), by = .(Donor_Region, state)]
long <- melt(long, measure.vars = c("dist_AT8", "dist_cl7"), variable.name = "anchor", value.name = "dist")
long[, anchor := factor(anchor, levels = c("dist_AT8", "dist_cl7"),
                        labels = c(sprintf("AT8 ratio > %.1f astrocytes", AT8_POS), "Cluster 7 astrocytes"))]
long <- long[!is.na(dist) & dist <= MAX_DIST]
n_lab <- cov_dt[match(state_levels, state), sprintf("%s (%d genes%s)", state, n_used,
                                                    ifelse(n_used < MIN_GENES, ", low coverage", ""))]
long[, state_lab := factor(n_lab[match(state, state_levels)], levels = n_lab)]

## ---------------- 6. statistics ----------------
## slope of z-scored signature on log10 distance, adjusted for section (fixed effect)
stat <- long[, {
  fit <- if (uniqueN(Donor_Region) > 1) lm(z ~ log10(dist + 1) + Donor_Region) else lm(z ~ log10(dist + 1))
  co  <- coef(summary(fit))[2, ]
  .(n_cells = .N, n_sections = uniqueN(Donor_Region),
    slope_per_log10um = co[["Estimate"]], se = co[["Std. Error"]], p = co[["Pr(>|t|)"]],
    spearman_rho = cor(z, dist, method = "spearman"),
    mean_z_within_50um = mean(z[dist <= 50]), mean_z_beyond_200um = mean(z[dist > 200]))
}, by = .(anchor, Region, state)]
stat[, padj := p.adjust(p, "BH")]
fwrite(stat, file.path(out_dir, "state_score_vs_distance_stats.csv"))
cat("\n[stats] negative slope = signature higher near anchor astrocytes\n")
print(stat[order(anchor, Region, state)], digits = 3)

## per-section slopes (simple lm), to see donor consistency
per_sec <- long[, {
  if (.N >= 50) { co <- coef(summary(lm(z ~ log10(dist + 1))))[2, ]
    .(n_cells = .N, slope = co[[1]], p = co[[4]]) } else .(n_cells = .N, slope = NA_real_, p = NA_real_)
}, by = .(anchor, Region, Donor_Region, state)]
fwrite(per_sec, file.path(out_dir, "state_score_vs_distance_per_section_slopes.csv"))

## ---------------- 7. figures ----------------
## thin coloured lines = individual donors; thick black line + band = pooled GAM fit with 95% CI
donor_cols <- c(d1895 = "#2C6FB7", d1991 = "#C0392B", d2034 = "#2E8B57", d2423 = "#8E5BB5")
mk_plot <- function(d, xmax, title) {
  ggplot(d[dist <= xmax], aes(dist, z)) +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "grey60", linewidth = 0.3) +
    geom_smooth(aes(colour = Donor), method = "gam", formula = y ~ s(x, bs = "cs", k = 6),
                se = FALSE, linewidth = 0.35) +
    geom_smooth(method = "gam", formula = y ~ s(x, bs = "cs", k = 8), colour = "black", fill = "grey40",
                linewidth = 1, alpha = 0.25) +
    facet_wrap(~state_lab, nrow = 2, scales = "free_y") +
    scale_colour_manual(values = donor_cols) +
    scale_x_continuous(expand = c(0, 0)) +
    labs(x = "Distance from microglia to nearest anchor astrocyte (µm)",
         y = "Signature score (z-score within section)", title = title) +
    theme_classic(base_size = 10) +
    theme(strip.background = element_blank(), strip.text = element_text(face = "bold"),
          legend.position = "top", plot.title = element_text(size = 11, face = "bold"),
          panel.spacing.x = unit(1, "lines"), plot.margin = margin(6, 14, 6, 6))
}
for (a in levels(long$anchor)) {
  d   <- long[anchor == a]
  tag <- ifelse(grepl("Cluster", a), "cluster7_ast", "AT8pos_ast")
  p1  <- mk_plot(d, MAX_DIST, sprintf("PSP %s: microglial state signatures vs distance to %s (0–%d µm)",
                                      tolower(REGION), a, MAX_DIST))
  p2  <- mk_plot(d, 200, "Zoom: 0–200 µm") + theme(legend.position = "none")
  p   <- p1 / p2
  f   <- file.path(fig_dir, sprintf("PSP_%s_Microglia_state_scores_vs_distance_to_%s%s", REGION, tag, sfx))
  ggsave(paste0(f, ".pdf"), p, width = 11, height = 10, device = cairo_pdf)
  ggsave(paste0(f, ".png"), p, width = 11, height = 10, dpi = 130)
}
cat("\nDone.\n")
