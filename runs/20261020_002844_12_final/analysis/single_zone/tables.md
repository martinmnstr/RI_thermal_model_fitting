# Single-zone baselines vs multi-zone (20261020_002844_12_final, 71 buildings)

Median RMSE [K] over buildings. house = vs the house-mean temperature (multi-zone: mean of its room forecasts); room = mean over rooms of the per-room RMSE (single-zone: the house forecast used for every room); delta = per room, last measured room temperature + forecast change of the house mean. sel_lr = Bacher forward selection with nll + LR test (alpha 0.05); sel_val = kstep_w + validation kstep_w (>= 1%). Windows: test, late, next (pooled = mean over the windows per building).


## test, house, all (n=71)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.123 | 0.235 | 0.350 | 0.389 |
| sel_val | 0.104 | 0.239 | 0.341 | 0.373 |
| sel_lr | 0.094 | 0.234 | 0.370 | 0.423 |
| Ti kstep_w | 0.119 | 0.251 | 0.440 | 0.451 |
| Ti nll | 0.105 | 0.255 | 0.530 | 0.475 |
| TiTe kstep_w | 0.114 | 0.253 | 0.405 | 0.430 |
| TiTh kstep_w | 0.113 | 0.254 | 0.385 | 0.476 |
| TiTeTh kstep_w | 0.117 | 0.251 | 0.370 | 0.430 |
| TiTh nll | 0.097 | 0.245 | 0.443 | 0.541 |
| TiTeTh nll | 0.096 | 0.242 | 0.417 | 0.504 |

## test, house, vent0 (n=36)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.264 | 0.446 | 0.529 | 0.541 |
| sel_val | 0.234 | 0.435 | 0.521 | 0.525 |
| sel_lr | 0.210 | 0.428 | 0.498 | 0.532 |
| Ti kstep_w | 0.382 | 0.488 | 0.576 | 0.594 |
| Ti nll | 0.224 | 0.481 | 0.707 | 0.684 |
| TiTe kstep_w | 0.254 | 0.456 | 0.541 | 0.570 |
| TiTh kstep_w | 0.238 | 0.440 | 0.513 | 0.580 |
| TiTeTh kstep_w | 0.245 | 0.444 | 0.518 | 0.557 |
| TiTh nll | 0.223 | 0.433 | 0.571 | 0.706 |
| TiTeTh nll | 0.217 | 0.431 | 0.523 | 0.608 |

## test, house, vent1 (n=35)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.045 | 0.127 | 0.233 | 0.289 |
| sel_val | 0.039 | 0.129 | 0.259 | 0.282 |
| sel_lr | 0.030 | 0.125 | 0.302 | 0.342 |
| Ti kstep_w | 0.058 | 0.146 | 0.316 | 0.378 |
| Ti nll | 0.052 | 0.149 | 0.395 | 0.364 |
| TiTe kstep_w | 0.058 | 0.144 | 0.302 | 0.363 |
| TiTh kstep_w | 0.052 | 0.134 | 0.283 | 0.366 |
| TiTeTh kstep_w | 0.047 | 0.130 | 0.267 | 0.326 |
| TiTh nll | 0.032 | 0.128 | 0.336 | 0.469 |
| TiTeTh nll | 0.032 | 0.128 | 0.315 | 0.404 |

## test, room, all (n=71)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.203 | 0.403 | 0.577 | 0.622 |
| sel_val | 0.979 | 1.006 | 1.037 | 1.038 |
| sel_lr | 0.981 | 1.008 | 1.039 | 1.075 |
| Ti kstep_w | 0.986 | 1.027 | 1.076 | 1.070 |
| Ti nll | 0.985 | 1.027 | 1.089 | 1.115 |
| TiTe kstep_w | 0.986 | 1.019 | 1.065 | 1.060 |
| TiTh kstep_w | 0.979 | 1.015 | 1.049 | 1.055 |
| TiTeTh kstep_w | 0.978 | 1.009 | 1.060 | 1.074 |
| TiTh nll | 0.981 | 1.015 | 1.064 | 1.113 |
| TiTeTh nll | 0.981 | 1.010 | 1.050 | 1.077 |

## test, room, vent0 (n=36)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.499 | 0.813 | 0.930 | 0.953 |
| sel_val | 1.045 | 1.097 | 1.163 | 1.171 |
| sel_lr | 1.040 | 1.094 | 1.145 | 1.176 |
| Ti kstep_w | 1.106 | 1.138 | 1.176 | 1.200 |
| Ti nll | 1.045 | 1.123 | 1.284 | 1.252 |
| TiTe kstep_w | 1.091 | 1.132 | 1.165 | 1.196 |
| TiTh kstep_w | 1.045 | 1.104 | 1.147 | 1.213 |
| TiTeTh kstep_w | 1.044 | 1.103 | 1.147 | 1.175 |
| TiTh nll | 1.042 | 1.112 | 1.183 | 1.291 |
| TiTeTh nll | 1.042 | 1.106 | 1.160 | 1.219 |

## test, room, vent1 (n=35)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.089 | 0.225 | 0.364 | 0.406 |
| sel_val | 0.846 | 0.854 | 0.902 | 0.908 |
| sel_lr | 0.846 | 0.858 | 0.918 | 0.944 |
| Ti kstep_w | 0.849 | 0.872 | 0.960 | 0.952 |
| Ti nll | 0.847 | 0.870 | 0.998 | 0.947 |
| TiTe kstep_w | 0.848 | 0.870 | 0.943 | 0.939 |
| TiTh kstep_w | 0.846 | 0.855 | 0.897 | 0.935 |
| TiTeTh kstep_w | 0.846 | 0.854 | 0.910 | 0.921 |
| TiTh nll | 0.846 | 0.866 | 0.964 | 1.043 |
| TiTeTh nll | 0.846 | 0.859 | 0.931 | 1.021 |

## test, delta, all (n=71)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.203 | 0.403 | 0.577 | 0.622 |
| sel_val | 0.197 | 0.448 | 0.862 | 0.729 |
| sel_lr | 0.195 | 0.447 | 0.868 | 0.709 |
| Ti kstep_w | 0.208 | 0.454 | 0.882 | 0.768 |
| Ti nll | 0.199 | 0.452 | 0.904 | 0.711 |
| TiTe kstep_w | 0.205 | 0.460 | 0.876 | 0.735 |
| TiTh kstep_w | 0.206 | 0.448 | 0.862 | 0.789 |
| TiTeTh kstep_w | 0.196 | 0.477 | 0.871 | 0.789 |
| TiTh nll | 0.196 | 0.452 | 0.882 | 0.805 |
| TiTeTh nll | 0.196 | 0.450 | 0.882 | 0.782 |

## test, delta, vent0 (n=36)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.499 | 0.813 | 0.930 | 0.953 |
| sel_val | 0.447 | 0.935 | 1.259 | 1.141 |
| sel_lr | 0.441 | 0.932 | 1.245 | 1.135 |
| Ti kstep_w | 0.536 | 0.953 | 1.298 | 1.181 |
| Ti nll | 0.442 | 0.938 | 1.338 | 1.211 |
| TiTe kstep_w | 0.470 | 0.942 | 1.269 | 1.154 |
| TiTh kstep_w | 0.454 | 0.934 | 1.256 | 1.185 |
| TiTeTh kstep_w | 0.447 | 0.933 | 1.247 | 1.161 |
| TiTh nll | 0.442 | 0.929 | 1.282 | 1.263 |
| TiTeTh nll | 0.441 | 0.928 | 1.257 | 1.202 |

## test, delta, vent1 (n=35)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.089 | 0.225 | 0.364 | 0.406 |
| sel_val | 0.080 | 0.261 | 0.687 | 0.474 |
| sel_lr | 0.080 | 0.259 | 0.697 | 0.508 |
| Ti kstep_w | 0.089 | 0.266 | 0.716 | 0.509 |
| Ti nll | 0.085 | 0.266 | 0.745 | 0.508 |
| TiTe kstep_w | 0.091 | 0.272 | 0.700 | 0.513 |
| TiTh kstep_w | 0.085 | 0.262 | 0.692 | 0.540 |
| TiTeTh kstep_w | 0.083 | 0.260 | 0.692 | 0.487 |
| TiTh nll | 0.080 | 0.260 | 0.714 | 0.580 |
| TiTeTh nll | 0.080 | 0.260 | 0.704 | 0.561 |

## pooled, house, all (n=71)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.148 | 0.264 | 0.382 | 0.439 |
| sel_val | 0.119 | 0.270 | 0.396 | 0.487 |
| sel_lr | 0.092 | 0.234 | 0.396 | 0.460 |
| Ti kstep_w | 0.116 | 0.261 | 0.482 | 0.633 |
| Ti nll | 0.104 | 0.257 | 0.555 | 0.724 |
| TiTe kstep_w | 0.113 | 0.259 | 0.442 | 0.608 |
| TiTh kstep_w | 0.110 | 0.266 | 0.398 | 0.517 |
| TiTeTh kstep_w | 0.130 | 0.257 | 0.408 | 0.537 |
| TiTh nll | 0.096 | 0.251 | 0.432 | 0.571 |
| TiTeTh nll | 0.096 | 0.245 | 0.408 | 0.536 |

## pooled, house, vent0 (n=36)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.273 | 0.420 | 0.535 | 0.559 |
| sel_val | 0.242 | 0.463 | 0.584 | 0.624 |
| sel_lr | 0.204 | 0.417 | 0.516 | 0.552 |
| Ti kstep_w | 0.361 | 0.478 | 0.638 | 0.810 |
| Ti nll | 0.219 | 0.463 | 0.737 | 0.948 |
| TiTe kstep_w | 0.253 | 0.454 | 0.587 | 0.706 |
| TiTh kstep_w | 0.233 | 0.425 | 0.516 | 0.619 |
| TiTeTh kstep_w | 0.240 | 0.438 | 0.524 | 0.591 |
| TiTh nll | 0.216 | 0.422 | 0.558 | 0.690 |
| TiTeTh nll | 0.214 | 0.414 | 0.534 | 0.616 |

## pooled, house, vent1 (n=35)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.047 | 0.130 | 0.258 | 0.321 |
| sel_val | 0.040 | 0.127 | 0.288 | 0.355 |
| sel_lr | 0.031 | 0.125 | 0.302 | 0.365 |
| Ti kstep_w | 0.058 | 0.146 | 0.356 | 0.520 |
| Ti nll | 0.052 | 0.154 | 0.451 | 0.577 |
| TiTe kstep_w | 0.058 | 0.147 | 0.354 | 0.560 |
| TiTh kstep_w | 0.052 | 0.135 | 0.295 | 0.422 |
| TiTeTh kstep_w | 0.049 | 0.132 | 0.312 | 0.440 |
| TiTh nll | 0.033 | 0.130 | 0.330 | 0.468 |
| TiTeTh nll | 0.033 | 0.127 | 0.334 | 0.493 |

## pooled, room, all (n=71)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.237 | 0.439 | 0.599 | 0.678 |
| sel_val | 0.978 | 1.041 | 1.110 | 1.142 |
| sel_lr | 0.978 | 1.002 | 1.046 | 1.094 |
| Ti kstep_w | 0.987 | 1.019 | 1.104 | 1.196 |
| Ti nll | 0.982 | 1.018 | 1.132 | 1.238 |
| TiTe kstep_w | 0.988 | 1.020 | 1.100 | 1.181 |
| TiTh kstep_w | 0.972 | 1.003 | 1.043 | 1.083 |
| TiTeTh kstep_w | 0.975 | 1.003 | 1.047 | 1.086 |
| TiTh nll | 0.978 | 1.005 | 1.056 | 1.145 |
| TiTeTh nll | 0.978 | 1.006 | 1.045 | 1.069 |

## pooled, room, vent0 (n=36)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.486 | 0.777 | 0.913 | 0.943 |
| sel_val | 1.043 | 1.115 | 1.192 | 1.217 |
| sel_lr | 1.040 | 1.097 | 1.133 | 1.166 |
| Ti kstep_w | 1.106 | 1.142 | 1.195 | 1.279 |
| Ti nll | 1.044 | 1.114 | 1.313 | 1.410 |
| TiTe kstep_w | 1.064 | 1.115 | 1.179 | 1.239 |
| TiTh kstep_w | 1.044 | 1.101 | 1.152 | 1.171 |
| TiTeTh kstep_w | 1.043 | 1.100 | 1.147 | 1.174 |
| TiTh nll | 1.042 | 1.107 | 1.153 | 1.247 |
| TiTeTh nll | 1.042 | 1.103 | 1.160 | 1.208 |

## pooled, room, vent1 (n=35)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.091 | 0.233 | 0.385 | 0.444 |
| sel_val | 0.853 | 0.864 | 0.918 | 0.943 |
| sel_lr | 0.848 | 0.864 | 0.928 | 0.941 |
| Ti kstep_w | 0.849 | 0.867 | 0.981 | 1.031 |
| Ti nll | 0.849 | 0.865 | 1.034 | 1.093 |
| TiTe kstep_w | 0.849 | 0.867 | 0.949 | 1.038 |
| TiTh kstep_w | 0.849 | 0.865 | 0.918 | 0.947 |
| TiTeTh kstep_w | 0.849 | 0.866 | 0.936 | 0.985 |
| TiTh nll | 0.849 | 0.865 | 0.957 | 1.024 |
| TiTeTh nll | 0.849 | 0.863 | 0.933 | 1.025 |

## pooled, delta, all (n=71)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.237 | 0.439 | 0.599 | 0.678 |
| sel_val | 0.196 | 0.494 | 0.913 | 0.797 |
| sel_lr | 0.192 | 0.441 | 0.897 | 0.758 |
| Ti kstep_w | 0.205 | 0.451 | 0.909 | 0.878 |
| Ti nll | 0.197 | 0.451 | 0.948 | 0.922 |
| TiTe kstep_w | 0.202 | 0.452 | 0.902 | 0.856 |
| TiTh kstep_w | 0.203 | 0.446 | 0.875 | 0.807 |
| TiTeTh kstep_w | 0.194 | 0.521 | 0.876 | 0.797 |
| TiTh nll | 0.194 | 0.446 | 0.879 | 0.816 |
| TiTeTh nll | 0.194 | 0.447 | 0.892 | 0.813 |

## pooled, delta, vent0 (n=36)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.486 | 0.777 | 0.913 | 0.943 |
| sel_val | 0.444 | 0.924 | 1.326 | 1.218 |
| sel_lr | 0.422 | 0.899 | 1.235 | 1.108 |
| Ti kstep_w | 0.518 | 0.912 | 1.293 | 1.297 |
| Ti nll | 0.424 | 0.903 | 1.344 | 1.357 |
| TiTe kstep_w | 0.448 | 0.905 | 1.254 | 1.189 |
| TiTh kstep_w | 0.434 | 0.903 | 1.227 | 1.178 |
| TiTeTh kstep_w | 0.437 | 0.899 | 1.224 | 1.162 |
| TiTh nll | 0.422 | 0.895 | 1.242 | 1.205 |
| TiTeTh nll | 0.423 | 0.894 | 1.241 | 1.185 |

## pooled, delta, vent1 (n=35)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| multi-zone | 0.091 | 0.233 | 0.385 | 0.444 |
| sel_val | 0.078 | 0.259 | 0.720 | 0.495 |
| sel_lr | 0.078 | 0.255 | 0.719 | 0.520 |
| Ti kstep_w | 0.089 | 0.269 | 0.741 | 0.663 |
| Ti nll | 0.085 | 0.270 | 0.774 | 0.688 |
| TiTe kstep_w | 0.091 | 0.275 | 0.733 | 0.669 |
| TiTh kstep_w | 0.084 | 0.260 | 0.705 | 0.578 |
| TiTeTh kstep_w | 0.083 | 0.261 | 0.711 | 0.614 |
| TiTh nll | 0.079 | 0.258 | 0.742 | 0.608 |
| TiTeTh nll | 0.078 | 0.256 | 0.733 | 0.598 |

## Single-zone / multi-zone, house-mean RMSE ratio on test (median per building; > 1: multi-zone better)

|  | 15 min | 1 h | 6 h | 24 h |
| --- | --- | --- | --- | --- |
| sel_val | 0.905 | 1.01 | 1.01 | 1 |
| sel_val (n better than MZ, 24 h) | nan | nan | nan | 32 |
| sel_lr | 0.713 | 0.987 | 1.04 | 1.05 |
| sel_lr (n better than MZ, 24 h) | nan | nan | nan | 33 |
| Ti kstep_w | 1.32 | 1.13 | 1.27 | 1.22 |
| Ti kstep_w (n better than MZ, 24 h) | nan | nan | nan | 8 |

## Selected model (lr), count by vent

|  | 0 | 1 |
| --- | --- | --- |
| TiTeThTs | 1 | 0 |
| TiTeThTsAe | 4 | 0 |
| TiThTs | 2 | 4 |
| TiTmTeTh | 0 | 1 |
| TiTmTeThTs | 4 | 11 |
| TiTmTeThTsAe | 16 | 1 |
| TiTmTeThTsAeRia | 0 | 3 |
| TiTmTeThTsRia | 0 | 6 |
| TiTmTeTsAe | 1 | 0 |
| TiTmTh | 0 | 2 |
| TiTmThTs | 8 | 5 |
| TiTmTs | 0 | 2 |

## Selected model (val), count by vent

|  | 0 | 1 |
| --- | --- | --- |
| TiTeTh | 1 | 0 |
| TiTeThAe | 0 | 1 |
| TiTeThTs | 1 | 0 |
| TiTeThTsRia | 0 | 1 |
| TiTeTs | 1 | 0 |
| TiTeTsAeRia | 1 | 0 |
| TiTeTsRia | 1 | 0 |
| TiTh | 3 | 4 |
| TiThTs | 4 | 2 |
| TiTm | 2 | 0 |
| TiTmTeThAe | 1 | 0 |
| TiTmTeThAeRia | 1 | 0 |
| TiTmTeThTs | 0 | 1 |
| TiTmTeThTsAe | 0 | 1 |
| TiTmTeThTsRia | 1 | 2 |
| TiTmTeTs | 1 | 1 |
| TiTmTeTsAe | 0 | 1 |
| TiTmTeTsAeRia | 0 | 3 |
| TiTmTh | 3 | 7 |
| TiTmThTs | 4 | 8 |
| TiTmTs | 10 | 1 |
| TiTs | 1 | 2 |

## Same pick by LR and val: 5 of 71

LR steps: 346, median p 1.7e-10, share p < 0.05: 0.80


## Fit cost per model (median s for both starts, L-BFGS iterations)

|  | ('seconds', 'kstep_w') | ('seconds', 'nll') | ('n_iter', 'kstep_w') | ('n_iter', 'nll') | ('n_params', 'kstep_w') | ('n_params', 'nll') |
| --- | --- | --- | --- | --- | --- | --- |
| Ti | 0.734 | 0.529 | 25 | 38 | 5 | 5 |
| TiTe | 7.62 | 5.27 | 67 | 57 | 8 | 8 |
| TiTh | 5.8 | 5.88 | 55 | 53 | 8 | 8 |
| TiTm | 6.06 | 5.07 | 60 | 58 | 8 | 8 |
| TiTs | 5.14 | 4.96 | 55 | 180 | 8 | 8 |
| TiTeTh | 14.9 | 12.5 | 121 | 111 | 11 | 11 |
| TiTmTe | 9.62 | 8.17 | 78 | 75 | 11 | 11 |
| TiTeThTs | 17.5 | 21.6 | 127 | 189 | 14 | 14 |
| TiTeThTsAe | 16.2 | 16.4 | 117 | 178 | 15 | 15 |
| TiTeThTsAeRia | 17.8 | 18.5 | 148 | 131 | 16 | 16 |
| TiTmTeThTsAeRia | 23.7 | 26 | 156 | 198 | 19 | 19 |
| TiTeAe | 4.02 | nan | 4 | nan | 9 | nan |
| TiTeRia | 10.6 | nan | 120 | nan | 9 | nan |
| TiTeThAe | 12 | nan | 116 | nan | 12 | nan |
| TiTeThAeRia | 18.9 | nan | 156 | nan | 13 | nan |
| TiTeThRia | 9.73 | nan | 77 | nan | 12 | nan |
| TiTeThTsRia | 20.7 | 19.1 | 148 | 101 | 15 | 15 |
| TiTeTs | 13.1 | 16.2 | 118 | 144 | 11 | 11 |
| TiTeTsAe | 12.2 | 6.35 | 74 | 1 | 12 | 12 |
| TiTeTsAeRia | 20 | nan | 72 | nan | 13 | nan |
| TiTeTsRia | 10.4 | 6.8 | 72 | 29 | 12 | 12 |
| TiThTs | 12.1 | 15.9 | 102 | 175 | 11 | 11 |
| TiTmTeTh | 18.5 | 19.2 | 147 | 200 | 14 | 14 |
| TiTmTeThAe | 17.4 | 14.1 | 178 | 30.5 | 15 | 15 |
| TiTmTeThAeRia | 27.6 | 22.8 | 180 | 200 | 16 | 16 |
| TiTmTeThRia | 19.3 | 18 | 175 | 122 | 15 | 15 |
| TiTmTeThTs | 24.6 | 27.7 | 142 | 200 | 17 | 17 |
| TiTmTeThTsAe | 20.6 | 22 | 68 | 127 | 18 | 18 |
| TiTmTeThTsRia | 22 | 24.1 | 107 | 132 | 18 | 18 |
| TiTmTeTs | 15.5 | 22.6 | 116 | 198 | 14 | 14 |
| TiTmTeTsAe | 17.7 | 12.9 | 85 | 110 | 15 | 15 |
| TiTmTeTsAeRia | 15.3 | 15.3 | 92 | 151 | 16 | 16 |
| TiTmTeTsRia | 16.6 | 22.6 | 102 | 92 | 15 | 15 |
| TiTmTh | 9.28 | 12.6 | 84 | 106 | 11 | 11 |
| TiTmThTs | 13.5 | 18.1 | 110 | 180 | 14 | 14 |
| TiTmTs | 13.3 | 15.9 | 130 | 156 | 11 | 11 |

## Cost per building (median)

|  | median |
| --- | --- |
| single-zone all fits [s] | 468 |
| n single-zone fits | 33 |
| multi-zone final fit [s] | 14.5 |
| multi-zone tree [s] | 2.05e+03 |
| multi-zone n_params | 52 |
