# Leprince example houses, test window (last 14 days)

RMSE [K] by horizon (steps of 15 min); sigma_train: one-step residual std on the training data; cp_dmax_rel: cumulated-periodogram distance / 95 % bound (> 1 not white).

|  | n_states | n_params | rmse_1 | rmse_4 | rmse_24 | rmse_96 | sigma_train | cp_dmax_rel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ('blg_1', 'search_aug') | 3 | 15 | 0.261 | 0.579 | 1.22 | 1.54 | 0.421 | 1.97 |
| ('blg_1', 'Ti (nll)') | 1 | 5 | 0.309 | 0.899 | 3.35 | 5.21 | 0.448 | 2.45 |
| ('blg_1', 'ladder + LR test') | 4 | 14 | 0.258 | 0.622 | 1.3 | 1.77 | 0.415 | 0.693 |
| ('blg_1', 'ladder + validation kstep_w') | 3 | 11 | 0.272 | 0.651 | 1.34 | 1.6 | 0.425 | 2.27 |
| ('blg_1', 'search_plain') | 3 | 13 | 0.27 | 0.635 | 1.39 | 1.79 | 0.425 | 1.6 |
| ('blg_2', 'search_aug') | 2 | 13 | 0.128 | 0.261 | 0.516 | 0.657 | 0.092 | 7.42 |
| ('blg_2', 'Ti (nll)') | 1 | 5 | 0.129 | 0.265 | 0.585 | 0.896 | 0.093 | 7.46 |
| ('blg_2', 'ladder + LR test') | 4 | 14 | 0.136 | 0.261 | 0.539 | 0.697 | 0.086 | 1.25 |
| ('blg_2', 'ladder + validation kstep_w') | 2 | 8 | 0.128 | 0.26 | 0.521 | 0.665 | 0.093 | 7.71 |
| ('blg_2', 'search_plain') | 2 | 9 | 0.128 | 0.26 | 0.524 | 0.672 | 0.093 | 7.7 |
| ('blg_3', 'search_aug') | 2 | 12 | 0.131 | 0.331 | 0.741 | 1.05 | 0.123 | 4.62 |
| ('blg_3', 'Ti (nll)') | 1 | 5 | 0.117 | 0.291 | 1.06 | 2.3 | 0.135 | 5.14 |
| ('blg_3', 'ladder + LR test') | 5 | 17 | 0.095 | 0.213 | 0.497 | 0.868 | 0.113 | 1.08 |
| ('blg_3', 'ladder + validation kstep_w') | 4 | 14 | 0.099 | 0.216 | 0.418 | 0.486 | 0.119 | 3.83 |
| ('blg_3', 'search_plain') | 4 | 14 | 0.102 | 0.243 | 0.532 | 0.784 | 0.12 | 3.8 |
