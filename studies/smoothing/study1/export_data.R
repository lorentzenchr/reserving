# Export the triangles shipped with the R package ChainLadder as long CSV files.
#
# Usage:   Rscript studies/smoothing/study1/export_data.R
# Input:   the R package ChainLadder (the recorded results used version 0.2.21).
#          If it is not installed, it is installed from CRAN into data/rlib next
#          to this script, never into the R library of the user.
# Output:  data/<triangle>.csv next to this script (not in git; the data come
#          from a GPL package), read by realdata.py. Columns: origin_idx,
#          dev_idx, origin_label, dev_label, value.
# Runtime: seconds (minutes if ChainLadder has to be installed).
arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
here <- dirname(normalizePath(sub("^--file=", "", arg[1])))
out <- file.path(here, "data")
lib <- file.path(out, "rlib")
dir.create(out, showWarnings = FALSE)
if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
if (!requireNamespace("ChainLadder", quietly = TRUE)) {
  dir.create(lib, showWarnings = FALSE)
  .libPaths(c(lib, .libPaths()))
  install.packages("ChainLadder", lib = lib, repos = "https://cloud.r-project.org")
}
suppressPackageStartupMessages(library(ChainLadder))
cat("ChainLadder", as.character(packageVersion("ChainLadder")), "\n")
tris <- list(
  RAA = RAA, GenIns = GenIns, Mortgage = Mortgage, MW2008 = MW2008,
  MW2014 = MW2014, ABC = ABC, UKMotor = UKMotor, M3IR5 = M3IR5,
  MCLpaid = MCLpaid, MCLincurred = MCLincurred,
  USAApaid = USAApaid, USAAincurred = USAAincurred,
  qpaid = qpaid, qincurred = qincurred
)
for (nm in names(liab)) tris[[paste0("liab_", nm)]] <- liab[[nm]]
for (nm in names(auto)) tris[[paste0("auto_", nm)]] <- auto[[nm]]
for (nm in names(AutoBI)) tris[[paste0("AutoBI_", nm)]] <- AutoBI[[nm]]
for (nm in names(MedMal)) tris[[paste0("MedMal_", nm)]] <- MedMal[[nm]]
for (nm in names(tris)) {
  m <- as.matrix(tris[[nm]])
  cat(sprintf("%-28s %2d x %2d  origins %s..%s  devs %s..%s  min %.4g  decreasing rows %d\n",
      nm, nrow(m), ncol(m), rownames(m)[1], rownames(m)[nrow(m)],
      colnames(m)[1], colnames(m)[ncol(m)], min(m, na.rm = TRUE),
      sum(apply(m, 1, function(r) any(diff(r[!is.na(r)]) < 0)))))
  df <- expand.grid(origin_idx = seq_len(nrow(m)), dev_idx = seq_len(ncol(m)))
  df$origin_label <- rownames(m)[df$origin_idx]
  df$dev_label <- colnames(m)[df$dev_idx]
  df$value <- as.vector(m)
  df <- df[!is.na(df$value), ]
  write.csv(df, file.path(out, paste0(nm, ".csv")), row.names = FALSE)
}
