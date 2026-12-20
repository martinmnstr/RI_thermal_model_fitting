# Install R baseline packages. Run on the server: Rscript r/install.R
# Step 0 checks whether both install and fit a toy model, then we pick one.

options(repos = c(CRAN = "https://cloud.r-project.org"))
install.packages(c("jsonlite", "arrow"))

# ctsmr: original CTSM-R (needs gfortran), not on CRAN
install.packages("ctsmr", repos = c(ctsmr = "https://ctsm.info/repo/dev", getOption("repos")))

# ctsmTMB: maintained successor (TMB based)
install.packages("ctsmTMB", repos = c("https://phillipbvetter.r-universe.dev", getOption("repos")))
