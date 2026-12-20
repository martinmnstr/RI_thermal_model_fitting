# Augmentation elements, run 20261020_002844_12_final (scripts/explore_12_augment.py)

71 buildings (71 with base). Refits of the run-12 final structures (trees fin_a..d): kstep_w, chunk 672, warmup 192, stride 8, max_iter 200, wide bounds, init = tree params + element defaults. In-model variants fit the elements with the model; post-hoc `*+ridge` = ridge correction of the h-step error from the latest innovations + time of day (R3 blocks time + innov, per building, lambda on train/val, refit on train+val) on top of base or of the in-model variant with the lowest validation loss (`best`). RMSE [K] per building = mean over the test windows (test, late, next) of the mean over rooms; 15min = one-step forecasts. cond holds the room temperature of the forecast origin. Element 'used' in a room: rms heat flow > 50 W on the training window.

## Median RMSE [K] over buildings, by vent (0 natural, 1 mechanical)

|  | 15min | 1h | 6h | 24h | n |
| --- | --- | --- | --- | --- | --- |
| (0, 'base') | 0.494 | 0.789 | 0.926 | 0.944 | 36 |
| (0, 'rw_osc') | 0.476 | 0.762 | 0.867 | 0.874 | 36 |
| (0, 'four') | 0.486 | 0.765 | 0.863 | 0.876 | 36 |
| (0, 'cond') | 0.484 | 0.77 | 0.88 | 0.913 | 36 |
| (0, 'ou_osc') | 0.477 | 0.777 | 0.887 | 0.896 | 36 |
| (0, 'rh_tset') | 0.504 | 0.768 | 0.91 | 0.925 | 36 |
| (0, 'four_cond') | 0.488 | 0.766 | 0.884 | 0.88 | 36 |
| (0, 'rw_osc_cond') | 0.47 | 0.749 | 0.839 | 0.85 | 36 |
| (0, 'base+ridge') | 0.403 | 0.769 | 0.91 | 0.903 | 36 |
| (0, 'best+ridge') | 0.396 | 0.743 | 0.84 | 0.847 | 36 |
| (1, 'base') | 0.0917 | 0.233 | 0.388 | 0.443 | 35 |
| (1, 'rw_osc') | 0.091 | 0.231 | 0.393 | 0.37 | 35 |
| (1, 'four') | 0.0785 | 0.206 | 0.338 | 0.365 | 35 |
| (1, 'cond') | 0.0842 | 0.213 | 0.353 | 0.398 | 35 |
| (1, 'ou_osc') | 0.0783 | 0.218 | 0.368 | 0.409 | 35 |
| (1, 'rh_tset') | 0.0913 | 0.219 | 0.371 | 0.377 | 35 |
| (1, 'four_cond') | 0.0801 | 0.206 | 0.334 | 0.398 | 35 |
| (1, 'rw_osc_cond') | 0.0805 | 0.204 | 0.353 | 0.356 | 35 |
| (1, 'base+ridge') | 0.0585 | 0.217 | 0.374 | 0.393 | 35 |
| (1, 'best+ridge') | 0.0563 | 0.194 | 0.341 | 0.36 | 35 |


## Median of RMSE / base RMSE (paired per building)

|  | 15min | 1h | 6h | 24h |
| --- | --- | --- | --- | --- |
| (0, 'base') | 1 | 1 | 1 | 1 |
| (0, 'rw_osc') | 0.979 | 0.987 | 0.964 | 0.939 |
| (0, 'four') | 0.986 | 0.982 | 0.963 | 0.938 |
| (0, 'cond') | 0.985 | 0.983 | 0.967 | 0.966 |
| (0, 'ou_osc') | 0.983 | 0.986 | 0.973 | 0.968 |
| (0, 'rh_tset') | 0.999 | 0.989 | 0.977 | 0.98 |
| (0, 'four_cond') | 0.987 | 0.979 | 0.961 | 0.94 |
| (0, 'rw_osc_cond') | 0.98 | 0.97 | 0.943 | 0.924 |
| (0, 'base+ridge') | 0.833 | 0.985 | 0.998 | 0.978 |
| (0, 'best+ridge') | 0.817 | 0.955 | 0.949 | 0.918 |
| (1, 'base') | 1 | 1 | 1 | 1 |
| (1, 'rw_osc') | 0.981 | 0.986 | 0.959 | 0.884 |
| (1, 'four') | 0.959 | 0.952 | 0.89 | 0.86 |
| (1, 'cond') | 0.957 | 0.946 | 0.923 | 0.904 |
| (1, 'ou_osc') | 0.92 | 0.964 | 0.981 | 0.933 |
| (1, 'rh_tset') | 0.992 | 0.982 | 0.929 | 0.907 |
| (1, 'four_cond') | 0.955 | 0.949 | 0.877 | 0.86 |
| (1, 'rw_osc_cond') | 0.93 | 0.945 | 0.879 | 0.815 |
| (1, 'base+ridge') | 0.706 | 0.919 | 0.998 | 0.94 |
| (1, 'best+ridge') | 0.644 | 0.877 | 0.902 | 0.81 |


## Fraction of buildings improved over base (ratio < 1)

|  | 15min | 1h | 6h | 24h |
| --- | --- | --- | --- | --- |
| (0, 'base') | 0 | 0 | 0 | 0 |
| (0, 'rw_osc') | 0.722 | 0.778 | 0.778 | 0.889 |
| (0, 'four') | 0.694 | 0.861 | 0.833 | 0.833 |
| (0, 'cond') | 0.694 | 0.833 | 0.778 | 0.806 |
| (0, 'ou_osc') | 0.889 | 0.778 | 0.778 | 0.833 |
| (0, 'rh_tset') | 0.528 | 0.611 | 0.694 | 0.667 |
| (0, 'four_cond') | 0.75 | 0.833 | 0.833 | 0.778 |
| (0, 'rw_osc_cond') | 0.75 | 0.778 | 0.889 | 0.861 |
| (0, 'base+ridge') | 1 | 0.889 | 0.583 | 0.972 |
| (0, 'best+ridge') | 1 | 0.889 | 0.889 | 0.889 |
| (1, 'base') | 0 | 0 | 0 | 0 |
| (1, 'rw_osc') | 0.571 | 0.6 | 0.629 | 0.771 |
| (1, 'four') | 0.714 | 0.857 | 0.943 | 0.886 |
| (1, 'cond') | 0.771 | 0.771 | 0.829 | 0.743 |
| (1, 'ou_osc') | 0.829 | 0.8 | 0.543 | 0.657 |
| (1, 'rh_tset') | 0.6 | 0.714 | 0.829 | 0.829 |
| (1, 'four_cond') | 0.829 | 0.886 | 0.829 | 0.829 |
| (1, 'rw_osc_cond') | 0.686 | 0.743 | 0.8 | 0.857 |
| (1, 'base+ridge') | 0.971 | 0.857 | 0.543 | 0.943 |
| (1, 'best+ridge') | 1 | 0.914 | 0.886 | 0.943 |


## Fit cost per in-model variant (medians; sec_ratio = seconds / base seconds)

|  | seconds | sec_ratio | n_iter | n_params | n_states | n_at_bound | converged | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 25.5 | 1 | 193 | 52 | 11 | 2 | 0.521 | 71 |
| rw_osc | 115 | 4.36 | 200 | 71 | 20 | 5 | 0.141 | 71 |
| four | 36.2 | 1.24 | 200 | 75 | 11 | 1 | 0.0282 | 71 |
| cond | 58.9 | 2.21 | 200 | 81 | 11 | 2 | 0 | 71 |
| ou_osc | 131 | 4.85 | 200 | 72 | 20 | 4 | 0.0845 | 71 |
| rh_tset | 32.3 | 1.08 | 200 | 64 | 11 | 1 | 0.0563 | 71 |
| four_cond | 51.8 | 1.89 | 200 | 104 | 11 | 1 | 0 | 71 |
| rw_osc_cond | 154 | 5.76 | 200 | 100 | 20 | 3 | 0 | 71 |


## best+ridge: in-model variant picked by validation loss

|  | n_buildings |
| --- | --- |
| four_cond | 31 |
| rw_osc_cond | 14 |
| cond | 10 |
| four | 6 |
| rh_tset | 3 |
| rw_osc | 3 |
| ou_osc | 3 |
| base | 1 |


## Element usage over rooms (rms heat flow on the training window)

|  | rooms | used | median_kW | p90_kW | median_heat_rms_kW |
| --- | --- | --- | --- | --- | --- |
| ('four', 'four') | 416 | 0.889 | 0.356 | 4 | 0.718 |
| ('four', 'four_cond') | 416 | 0.904 | 0.389 | 3.44 | 0.718 |
| ('cond', 'cond') | 416 | 0.894 | 0.352 | 3.59 | 0.718 |
| ('cond', 'four_cond') | 416 | 0.779 | 0.254 | 2.1 | 0.718 |
| ('cond', 'rw_osc_cond') | 416 | 0.892 | 0.437 | 5.4 | 0.718 |
| ('rh', 'rh_tset') | 416 | 0.522 | 0.0543 | 2.16 | 0.718 |
| ('tset', 'rh_tset') | 416 | 0.627 | 0.112 | 2.86 | 0.718 |
| ('rw', 'rw_osc') | 416 | 0.757 | 0.195 | 2.73 | 0.718 |
| ('rw', 'rw_osc_cond') | 416 | 0.808 | 0.329 | 3.5 | 0.718 |
| ('ou', 'ou_osc') | 416 | 0.195 | 5.27e-05 | 0.197 | 0.718 |
| ('osc', 'ou_osc') | 416 | 0.603 | 0.103 | 4.07 | 0.718 |
| ('osc', 'rw_osc') | 416 | 0.589 | 0.0986 | 3.67 | 0.718 |
| ('osc', 'rw_osc_cond') | 416 | 0.594 | 0.0914 | 1.43 | 0.718 |


## Per room name and vent: fraction of rooms where the element is used (single-element variants; osc from rw_osc), cond conductance and four amplitude (medians)

|  | four | cond | osc | rh | tset | cond_H_mean_W_K | cond_H_max_W_K | four_amp24_kW | four_peak_h | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (0, 'bath') | 0.944 | 0.972 | 0.75 | 0.556 | 0.722 | 10.3 | 59.6 | 0.213 | 14.8 | 36 |
| (0, 'child1') | 0.972 | 0.917 | 0.556 | 0.611 | 0.528 | 24.8 | 93.4 | 0.541 | 11.9 | 36 |
| (0, 'child2') | 0.889 | 0.861 | 0.278 | 0.528 | 0.639 | 22.7 | 69.9 | 0.501 | 11.2 | 36 |
| (0, 'dining') | 0.867 | 0.867 | 0.8 | 0.933 | 0.733 | 28 | 168 | 1.02 | 17.5 | 15 |
| (0, 'kitchen') | 1 | 1 | 1 | 0.875 | 0.875 | 57 | 159 | 3.32 | 15.8 | 8 |
| (0, 'living') | 1 | 1 | 0.611 | 0.778 | 0.833 | 25.7 | 98 | 0.42 | 17.2 | 36 |
| (0, 'sleep') | 0.972 | 0.972 | 0.75 | 0.306 | 0.667 | 12.7 | 52.4 | 0.207 | 3.88 | 36 |
| (1, 'bath') | 0.829 | 0.857 | 0.657 | 0.343 | 0.686 | 8.39 | 26.5 | 0.196 | 18 | 35 |
| (1, 'child1') | 0.771 | 0.8 | 0.4 | 0.314 | 0.457 | 7.74 | 22.1 | 0.203 | 10.8 | 35 |
| (1, 'child2') | 0.829 | 0.829 | 0.371 | 0.371 | 0.429 | 7.04 | 29.7 | 0.184 | 10.8 | 35 |
| (1, 'dining') | 0.76 | 0.84 | 0.72 | 0.52 | 0.72 | 19.7 | 50.8 | 0.366 | 17.2 | 25 |
| (1, 'kitchen') | 0.769 | 0.846 | 0.692 | 0.692 | 0.692 | 19.5 | 100 | 0.542 | 18 | 13 |
| (1, 'living') | 0.857 | 0.886 | 0.629 | 0.4 | 0.686 | 16.5 | 49 | 0.301 | 17.8 | 35 |
| (1, 'sleep') | 0.943 | 0.886 | 0.571 | 0.686 | 0.429 | 17.4 | 50.3 | 0.375 | 8 | 35 |
