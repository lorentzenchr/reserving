# Portfolios of individual claims from the simulators SynthETIC and SPLICE,
# aggregated to origin years and quarterly lags: paid and incurred, as full
# rectangles of 15 origin years x 60 lags.
#
# Usage:   Rscript studies/smoothing/study2/splice_gen.R [--smoke] [cores]
# Input:   the R packages SynthETIC and SPLICE (the recorded results used
#          versions 1.1.2 of both). If they are missing, they are installed
#          from CRAN into data/rlib next to this script, never into the R
#          library of the user.
# Output:  data/splice/splice_<paid|inc>_c2_n<claims>_s<seed>.csv next to this
#          script (not in git), read by splice_eval.py: 48 portfolios with 90
#          claims per quarter (seeds 1-48) and 24 with 300 (seeds 101-124),
#          complexity 2. With --smoke: the first 12 portfolios with 90 claims,
#          in data/splice_smoke.
# Runtime: about 10 minutes with 4 cores; --smoke: about a minute. The
#          installation from source takes a few minutes once.
args <- commandArgs(trailingOnly = TRUE)
smoke <- "--smoke" %in% args
cores <- suppressWarnings(as.integer(setdiff(args, "--smoke")[1]))
if (is.na(cores)) cores <- 4L
file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
here <- dirname(normalizePath(sub("^--file=", "", file_arg[1])))
lib <- file.path(here, "data", "rlib")
out <- file.path(here, "data", if (smoke) "splice_smoke" else "splice")
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
dir.create(out, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(lib, .libPaths()))
missing <- setdiff(c("SynthETIC", "SPLICE"), rownames(installed.packages()))
if (length(missing) > 0) {
  install.packages(missing, lib = lib, repos = "https://cloud.r-project.org")
}
suppressPackageStartupMessages({library(SynthETIC); library(SPLICE); library(parallel)})
cat("SynthETIC", as.character(packageVersion("SynthETIC")),
    "SPLICE", as.character(packageVersion("SPLICE")), "\n")
n_years <- 15
n_periods <- 4 * n_years

gen <- function(job) {
  seed <- job$seed; n_claims <- job$n_claims; complexity <- job$complexity
  d <- suppressMessages(generate_data(n_claims_per_period = n_claims, n_periods = n_periods,
                                      complexity = complexity, random_seed = seed, verbose = FALSE))
  cl <- d$claim_dataset
  oy_of <- ceiling(cl$occurrence_period / 4)
  names(oy_of) <- cl$claim_no
  agg <- function(claim_no, time, amount) {
    oy <- oy_of[as.character(claim_no)]
    lag <- ceiling(time) - 4 * (oy - 1)
    beyond <- tapply(ifelse(lag > n_periods, amount, 0), factor(oy, levels = 1:n_years), sum)
    keep <- lag <= n_periods
    m <- matrix(0, n_years, n_periods)
    s <- aggregate(amount[keep], list(oy = oy[keep], lag = lag[keep]), sum)
    m[cbind(s$oy, s$lag)] <- s$x
    list(full = t(apply(m, 1, cumsum)), beyond = as.numeric(beyond))
  }
  pay <- d$payment_dataset
  paid <- agg(pay$claim_no, pay$payment_time, pay$payment_inflated)
  inc <- d$incurred_dataset
  inc <- inc[order(inc$claim_no, inc$txn_time), ]
  first <- !duplicated(inc$claim_no)
  delta <- inc$incurred - c(0, head(inc$incurred, -1))
  delta[first] <- inc$incurred[first]
  incd <- agg(inc$claim_no, inc$txn_time, delta)
  tag <- sprintf("c%d_n%d_s%03d", complexity, n_claims, seed)
  write.table(paid$full, file.path(out, paste0("splice_paid_", tag, ".csv")), sep = ",", row.names = FALSE, col.names = FALSE)
  write.table(incd$full, file.path(out, paste0("splice_inc_", tag, ".csv")), sep = ",", row.names = FALSE, col.names = FALSE)
  sprintf("%s paid beyond lag %d: %.4f%%, incurred beyond: %.4f%%", tag, n_periods,
          100 * sum(paid$beyond) / sum(paid$full[, n_periods]), 100 * sum(incd$beyond) / sum(incd$full[, n_periods]))
}
jobs <- c(lapply(1:48, function(s) list(seed = s, n_claims = 90, complexity = 2)),
          lapply(101:124, function(s) list(seed = s, n_claims = 300, complexity = 2)))
if (smoke) jobs <- jobs[1:12]
res <- mclapply(jobs, gen, mc.cores = cores, mc.preschedule = FALSE)
cat(unlist(res), sep = "\n")
