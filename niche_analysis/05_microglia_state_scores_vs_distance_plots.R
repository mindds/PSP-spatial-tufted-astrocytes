## =====================================================================
## FINAL FIGURES -- step 5. Main figure: IRM vs distance; Supp Fig 6 page 5: all states
## Parameters used for the final figures:
##   ADJUST    = none        (unadjusted model: score ~ log10(distance + 1) + Donor)
##   MAX_DIST  = 1000 um     distance range
##   window    = +/-25 um, 5 um steps; MIN_CELLS = 5 per donor/window; MIN_DONORS = 3
##   BH across the 8 states; IRM colour = olive #999933
##   PLOT_R = 500 and RADII 100/250/500/1000 only affect the count-adjusted tables (not plotted)
## Commands (project root; needs step 4):
##   ADJUST=none PAGES=IRM_only Rscript Scripts/Final/05_microglia_state_scores_vs_distance_plots.R
##     -> Figures/PSP_Striatum_Microglia_state_scores_vs_distance_to_cluster7_ast.unadjusted_top30_allgenes.IRM_only.pdf
##        (main figure; Figures/Final/..._IRM.pdf)
##   ADJUST=none Rscript Scripts/Final/05_microglia_state_scores_vs_distance_plots.R
##     -> ...unadjusted_top30_allgenes.pdf  (page 1 = Supp Fig 6 page 5)
## =====================================================================
## =====================================================================
## Microglial state scores vs distance to the nearest cluster 7 (AT8-high)
## astrocyte, ADJUSTED (ADJUST=count, default; ADJUST=none = unadjusted) for the number of cluster 7 astrocytes around each
## microglia. PSP striatum. Count-adjusted version of script 06b.
##
## Gene sets: Mancuso et al. 2024 top-30 panel markers per state, all genes kept
##            (IRM includes NAMPT and IRF1) = output of script 06 with SIG_SET=top30.
##
## Models per state (microglia with a cluster 7 astrocyte within MAX_DIST um):
##   unadjusted : score ~ log10(nearest distance + 1) + Donor
##   adjusted   : score ~ log10(nearest distance + 1) + log2(count within R + 1) + Donor,  R in RADII
## BH correction across the 8 states, separately for each model / radius.
## Cells are treated as independent (as in 06b); per-donor slopes are written too.
##
## Figures (sliding window along distance, as in 06b): the plotted score is the
## count-adjusted partial score, score - b_count * (log2(count within PLOT_R + 1) - mean),
## with b_count from the adjusted model, so the count effect is removed and the distance
## effect is kept. Per donor window means, averaged across donors; band = SEM across donors
## after removing each donor's baseline; line style = BH-adjusted p of the distance term in the
## adjusted model at PLOT_R. Single-state plots also show the unadjusted curve (thin dashed).
##   one PDF, 4 pages: 1. all states  2. IRM only  3. HM only  4. CRM2 only (no PNG)
##
## Run from the project root:
##   Rscript Scripts/06d_microglia_state_scores_vs_distance_count_adjusted.R
##   MAX_DIST=1000 PLOT_R=500 ADJUST=count Rscript Scripts/06d_...R      (defaults shown)
## Outputs:
##   Results/microglia_state_vs_AT8ast_distance/state_score_vs_distance_count_adjusted_models.csv
##   Results/microglia_state_vs_AT8ast_distance/state_score_vs_distance_count_adjusted_per_donor.csv
##   Figures/PSP_Striatum_Microglia_state_scores_vs_distance_to_cluster7_ast.{countadj_R<PLOT_R>|unadjusted_top30_allgenes}.pdf
## =====================================================================
suppressPackageStartupMessages({ library(data.table); library(ggplot2) })

MAX_DIST   <- as.numeric(Sys.getenv("MAX_DIST", "1000"))
ADJUST     <- Sys.getenv("ADJUST", "count")                    # "count" (adjusted curves) or "none" (unadjusted)
stopifnot(ADJUST %in% c("count", "none"))
PLOT_R     <- as.numeric(Sys.getenv("PLOT_R", "500"))        # radius used for the adjusted curves
RADII      <- sort(unique(c(100, 250, 500, 1000, PLOT_R)))
RADII      <- RADII[RADII <= max(MAX_DIST, PLOT_R)]
MIN_CELLS  <- 5      # per donor and window, otherwise that donor is left out
MIN_DONORS <- 3      # windows supported by fewer donors are not drawn
res_dir    <- "Results/microglia_state_vs_AT8ast_distance"   # top-30 gene sets, no genes removed
fig_dir    <- "Figures"
dist_tag   <- if (MAX_DIST == 1000) "" else sprintf(".0-%dum", MAX_DIST)

## ---------------- data ----------------
mg  <- as.data.table(read.csv(gzfile(file.path(res_dir, "microglia_state_scores_and_distance.csv.gz"))))
sig <- fread(file.path(res_dir, "Mancuso2024_signatures_used.csv"))
states <- c("HM", "tCRM", "CRM1", "CRM2", "RM", "DAM", "HLA", "IRM")
cols   <- setNames(c("#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#000000", "#999933"), states)   # IRM = olive
states <- states[states %in% names(mg)]; cols <- cols[states]
n_gene <- sig[, .N, by = state][match(states, state), N]
state_labs <- setNames(sprintf("%s (%d)", states, n_gene), states)
cat("Genes per state:", paste(state_labs, collapse = ", "), "\n")
if ("IRM" %in% sig$state) cat("IRM includes NAMPT:", "NAMPT" %in% sig[state == "IRM", gene],
                              " IRF1:", "IRF1" %in% sig[state == "IRM", gene], "\n")

## ---------------- number of cluster 7 astrocytes around each microglia ----------------
ast <- fread("Data/Processed_Data/xenium_psp_cell_annotated.Ast.csv",
             select = c("Donor_Region", "x_centroid", "y_centroid", "RNA_snn_res.0.3"))
c7  <- ast[RNA_snn_res.0.3 == 7]
for (r in RADII) mg[, paste0("n", r) := 0L]
for (s in unique(mg$Donor_Region)) {
  a <- as.matrix(c7[Donor_Region == s, .(x_centroid, y_centroid)]); i <- which(mg$Donor_Region == s)
  if (!nrow(a) || !length(i)) next
  m <- as.matrix(mg[i, .(x_centroid, y_centroid)])
  d <- sqrt(outer(m[, 1], a[, 1], "-")^2 + outer(m[, 2], a[, 2], "-")^2)
  stopifnot(isTRUE(all.equal(apply(d, 1, min), mg$dist_cl7[i], tolerance = 1e-4)))   # same nearest distance as script 06
  for (r in RADII) set(mg, i, paste0("n", r), as.integer(rowSums(d <= r)))
}
mg <- mg[!is.na(dist_cl7) & dist_cl7 <= MAX_DIST]
mg[, `:=`(ld = log10(dist_cl7 + 1), Donor = factor(Donor))]
cat(sprintf("Microglia within %d um of a cluster 7 astrocyte: %d (donors: %s)\n", MAX_DIST, nrow(mg),
            paste(levels(mg$Donor), collapse = ", ")))
print(rbindlist(lapply(RADII, function(r) { x <- mg[[paste0("n", r)]]
  data.table(radius_um = r, median = median(x), q75 = quantile(x, .75), max = max(x), pct_2plus = round(100 * mean(x >= 2), 1),
             spearman_log2count_vs_logdist = round(cor(log2(x + 1), mg$ld, method = "spearman"), 2)) })))

## ---------------- models ----------------
co <- function(fit, term) { s <- coef(summary(fit)); if (term %in% rownames(s)) s[term, c(1, 2, 4)] else rep(NA_real_, 3) }
res <- list()
for (st in states) {
  y <- mg[[st]]
  b <- co(lm(y ~ ld + Donor, mg), "ld")
  res[[length(res) + 1]] <- data.table(state = st, model = "unadjusted", radius_um = NA_real_, n_cells = nrow(mg),
                                       dist_slope = b[1], dist_se = b[2], dist_p = b[3],
                                       count_slope = NA_real_, count_se = NA_real_, count_p = NA_real_)
  for (r in RADII) {
    lc <- log2(mg[[paste0("n", r)]] + 1)
    f  <- lm(y ~ ld + lc + Donor, data = cbind(mg, lc = lc))
    bd <- co(f, "ld"); bc <- co(f, "lc")
    res[[length(res) + 1]] <- data.table(state = st, model = "adjusted", radius_um = r, n_cells = nrow(mg),
                                         dist_slope = bd[1], dist_se = bd[2], dist_p = bd[3],
                                         count_slope = bc[1], count_se = bc[2], count_p = bc[3])
  }
}
res <- rbindlist(res)
res[, dist_padj := p.adjust(dist_p, "BH"), by = .(model, radius_um)]
res[, count_padj := p.adjust(count_p, "BH"), by = .(model, radius_um)]
fwrite(res, file.path(res_dir, sprintf("state_score_vs_distance_count_adjusted_models%s.csv", dist_tag)))
cat("\ndist_slope: change per 10-fold increase in nearest distance (negative = higher near cluster 7).\n")
cat("count_slope: change per doubling of cluster 7 astrocytes within the radius (positive = higher with more).\n")
print(res[order(state, model, radius_um), .(state, model, radius_um, dist_slope, dist_padj, count_slope, count_padj)], digits = 3)

## per donor, adjusted model at PLOT_R
pdn <- rbindlist(lapply(states, function(st) rbindlist(lapply(levels(mg$Donor), function(dn) {
  dd <- mg[Donor == dn]
  yy <- dd[[st]]; ld <- dd$ld; lc <- log2(dd[[paste0("n", PLOT_R)]] + 1)
  s <- coef(summary(lm(yy ~ ld + lc)))
  data.table(state = st, Donor = dn, n_cells = nrow(dd), dist_slope = s["ld", 1], dist_p = s["ld", 4],
             count_slope = if ("lc" %in% rownames(s)) s["lc", 1] else NA_real_,
             count_p = if ("lc" %in% rownames(s)) s["lc", 4] else NA_real_)
}))))
fwrite(pdn, file.path(res_dir, sprintf("state_score_vs_distance_count_adjusted_per_donor%s.csv", dist_tag)))

## ---------------- count-adjusted partial scores ----------------
lcR <- log2(mg[[paste0("n", PLOT_R)]] + 1)
adj <- copy(mg[, c("Donor", "dist_cl7", states), with = FALSE])
for (st in states) {
  bc <- res[state == st & model == "adjusted" & radius_um == PLOT_R, count_slope]
  set(adj, j = st, value = mg[[st]] - bc * (lcR - mean(lcR)))
}

STEP     <- if (MAX_DIST <= 200) 2 else 5
HALF_WIN <- if (MAX_DIST <= 200) 10 else 25
centres  <- seq(0, MAX_DIST, STEP)
roll <- function(dt) {
  d <- melt(dt, id.vars = c("Donor", "dist_cl7"), variable.name = "state", value.name = "score")
  setnames(d, "dist_cl7", "dist")
  d[, centred := score - mean(score), by = .(Donor, state)]
  r <- rbindlist(lapply(centres, function(cc) {
    w <- d[dist >= cc - HALF_WIN & dist <= cc + HALF_WIN,
           .(score = mean(score), centred = mean(centred), n = .N), by = .(state, Donor)][n >= MIN_CELLS]
    w[, .(x = cc, score = mean(score), se = sd(centred) / sqrt(.N), n_donors = .N, n_cells = sum(n)), by = state]
  }))[n_donors >= MIN_DONORS]
  setorder(r, state, x)
  r[, seg := cumsum(c(TRUE, diff(x) > STEP)), by = state]
  r
}
r_adj <- roll(adj)
r_raw <- roll(mg[, c("Donor", "dist_cl7", states), with = FALSE])

st_adj <- res[model == "adjusted" & radius_um == PLOT_R]
st_raw <- res[model == "unadjusted"]
sig_lab <- function(p) factor(ifelse(p < 0.05, "padj<0.05", "ns"), levels = c("padj<0.05", "ns"))
r_adj[, sig := sig_lab(st_adj$dist_padj[match(state, st_adj$state)])]
r_raw[, sig := sig_lab(st_raw$dist_padj[match(state, st_raw$state)])]
r_adj[, state := factor(state, levels = states)]
r_raw[, state := factor(state, levels = states)]
fwrite(r_adj, file.path(res_dir, sprintf("state_score_sliding_window_cluster7_ast_countadj_R%d%s.csv", PLOT_R, dist_tag)))

fmt <- function(x) formatC(x, format = "g", digits = 2)
make_plot <- function(show) {
  adjusted <- ADJUST == "count"
  ra <- (if (adjusted) r_adj else r_raw)[state %in% show]; rr <- r_raw[state %in% show]
  single <- length(show) == 1
  lt_name <- if (adjusted) "Distance term FDR\n(count-adjusted)" else "Log-model FDR"
  p <- ggplot(ra, aes(x, score, colour = state, fill = state, group = interaction(state, seg)))
  if (single && adjusted) p <- p + geom_line(data = rr, aes(x, score, group = interaction(state, seg)), inherit.aes = FALSE,
                                 colour = cols[show], linewidth = 0.5, linetype = "22", alpha = 0.8)
  p <- p +
    geom_ribbon(aes(ymin = score - se, ymax = score + se), alpha = 0.2, colour = NA) +
    geom_line(aes(linetype = sig, linewidth = sig)) +
    scale_colour_manual(values = cols, limits = show, labels = state_labs[show], name = "Mancuso Micro\n(genes scored)", drop = FALSE) +
    scale_fill_manual(values = cols, limits = show, labels = state_labs[show], name = "Mancuso Micro\n(genes scored)", drop = FALSE) +
    scale_linetype_manual(values = c("padj<0.05" = "solid", "ns" = "dashed"), name = lt_name, drop = FALSE) +
    scale_linewidth_manual(values = c("padj<0.05" = 1.3, "ns" = 0.6), name = lt_name, drop = FALSE) +
    scale_x_continuous(limits = c(0, MAX_DIST), breaks = seq(0, MAX_DIST, MAX_DIST / 4)) +
    labs(x = expression("Distance to cluster 7 astrocyte (" * mu * "m)"),
         y = if (adjusted) sprintf("Module score\n(adjusted for no. of cluster 7 within %d µm)", PLOT_R) else "Module score") +
    guides(colour = guide_legend(order = 1, override.aes = list(linewidth = 0.8, fill = NA)), fill = "none",
           linetype = guide_legend(order = 2, keywidth = unit(2.2, "lines")),
           linewidth = guide_legend(order = 2, keywidth = unit(2.2, "lines"))) +
    theme_classic(base_size = 13) +
    theme(plot.subtitle = element_text(size = 8.5), axis.text = element_text(colour = "black"),
          legend.key.height = unit(0.9, "lines"), legend.title = element_text(size = 11), legend.text = element_text(size = 10),
          legend.spacing.y = unit(0.3, "lines"))
  if (single && !adjusted) {
    u <- st_raw[state == show]
    p <- p + labs(subtitle = sprintf("%s: log-model padj = %s (BH across %d states), slope = %.3f per 10-fold distance",
                                     show, fmt(u$dist_padj), length(states), u$dist_slope))
  } else if (!adjusted) {
    p <- p + labs(subtitle = sprintf("score ~ log10(distance) + donor; BH across %d states", length(states)))
  } else if (single) {
    a <- st_adj[state == show]; u <- st_raw[state == show]
    p <- p + labs(subtitle = paste0(
      sprintf("%s, adjusted for count within %d um: distance slope = %.3f per 10-fold, padj = %s; count slope = %.3f per doubling, padj = %s\n",
              show, PLOT_R, a$dist_slope, fmt(a$dist_padj), a$count_slope, fmt(a$count_padj)),
      sprintf("unadjusted (thin dashed line): distance slope = %.3f, padj = %s  (BH across %d states)",
              u$dist_slope, fmt(u$dist_padj), length(states))))
  } else {
    p <- p + labs(subtitle = sprintf("Distance term adjusted for log2(no. of cluster 7 astrocytes within %d um + 1) and donor; BH across %d states",
                                     PLOT_R, length(states)))
  }
  p
}

sets <- list(all_states = states, IRM_only = "IRM", HM_only = "HM", CRM2_only = "CRM2")
PAGES <- strsplit(Sys.getenv("PAGES", paste(names(sets), collapse = ",")), ",")[[1]]   # e.g. PAGES=IRM_only
stopifnot(all(PAGES %in% names(sets)))
sets <- sets[PAGES]
tag <- if (ADJUST == "count") sprintf("countadj_R%d", PLOT_R) else "unadjusted_top30_allgenes"
if (length(PAGES) < 4) tag <- paste0(tag, ".", paste(PAGES, collapse = "_"))
f <- file.path(fig_dir, sprintf("PSP_Striatum_Microglia_state_scores_vs_distance_to_cluster7_ast.%s%s.pdf", tag, dist_tag))
cairo_pdf(f, width = 7.4, height = 4.6, onefile = TRUE)
for (nm in names(sets)) {
  show <- intersect(sets[[nm]], states)
  if (length(show)) print(make_plot(show))
}
invisible(dev.off())
cat("wrote", f, sprintf("(%d page(s): %s)\n", length(PAGES), paste(PAGES, collapse = ", ")))
cat("Done.\n")
