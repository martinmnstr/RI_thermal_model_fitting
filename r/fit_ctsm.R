# Fit an RC network with ctsmTMB from a JSON spec written by rcfit/rbridge.py.
# Standalone: Rscript r/fit_ctsm.R <spec.json>
# Spec: states, system (formula strings), obs (name/state/sd), inputs,
#       params (init/lower/upper), x0, p0, data (csv path), out (json path).

suppressPackageStartupMessages({
  library(ctsmTMB)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
spec <- fromJSON(args[1], simplifyVector = TRUE)
data <- read.csv(spec$data)

model <- newModel()
for (eq in spec$system) model$addSystem(as.formula(eq))
for (i in seq_len(nrow(spec$obs))) {
  o <- spec$obs[i, ]
  model$addObs(as.formula(paste(o$name, "~", o$state)))
  model$setVariance(as.formula(paste0(o$name, " ~ ", o$sd, "^2")))
}
do.call(model$addInput, as.list(spec$inputs))
pars <- lapply(spec$params, function(p) c(initial = p$init, lower = p$lower, upper = p$upper))
do.call(model$setParameter, pars)
n <- length(spec$states)
model$setInitialState(list(spec$x0, spec$p0 * diag(n)))

t0 <- Sys.time()
fit <- model$estimate(data, method = "lkf", silent = TRUE, trace = 0)
secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

result <- list(
  params = as.list(fit$par.fixed),
  sd = as.list(fit$sd.fixed),
  nll = fit$nll,
  convergence = fit$convergence,
  seconds = secs,
  package_version = as.character(packageVersion("ctsmTMB"))
)
write_json(result, spec$out, auto_unbox = TRUE, digits = NA)
