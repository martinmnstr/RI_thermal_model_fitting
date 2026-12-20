# Unknown-input approaches, aug24, test window

Median of per-building ratios to the plain reference (refits: plain refit of the same source; trees: plain run-12 tree). UA: steady-state envelope conductance incl. daily mean G [W/K], Aw: solar aperture [m2]. cost = (search + refit) / plain search compute. Natural / mechanical in the second table. Order: Disturbance states rw + osc, Disturbance states ou + osc, Daily heat q^d, Daily conductance G^d, q^d + G^d, rw + osc + G^d, Neural element (MLP), Ridge corrector, GRU corrector, q^d + G^p + UA prior, True window + gains, Their hour-of-day profiles, Plain refit (check vs run-12 tree), Plain + prior, G^d, G^p, q^d, q^d + G^d + prior, q^d + G^p, q^d + G^p + prior, States rw + osc, States + G^d, States + G^d + prior, States + q^d, States + q^d + G^d, All five as moves, rw + osc from the start, rw + osc + G^d from the start, plain + prior, q^d + G^d moves + prior, q^d + G^p moves + prior, q^d + G^d moves, q^d + G^p moves, 12 weeks, plain (12w), 12 weeks + q^d + G^p + prior (12w+), Plain tree.

|  | n | kstep_w | 15 min | 1 h | 6 h | 24 h | cost | UA | Aw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ('after the search', 'Disturbance states rw + osc') | 24 | nan | 0.997 | 0.994 | 0.978 | 0.957 | 1.08 | nan | nan |
| ('after the search', 'Disturbance states ou + osc') | 24 | nan | 0.975 | 0.976 | 0.963 | 0.982 | 1.1 | nan | nan |
| ('after the search', 'Daily heat q^d') | 24 | nan | 0.985 | 0.975 | 0.948 | 0.947 | 1.02 | nan | nan |
| ('after the search', 'Daily conductance G^d') | 24 | nan | 0.975 | 0.971 | 0.943 | 0.951 | 1.04 | nan | nan |
| ('after the search', 'q^d + G^d') | 24 | nan | 0.983 | 0.965 | 0.936 | 0.932 | 1.05 | 87.6 | 22.2 |
| ('after the search', 'rw + osc + G^d') | 24 | nan | 0.988 | 0.98 | 0.952 | 0.941 | 1.13 | nan | nan |
| ('after the search', 'Neural element (MLP)') | 24 | nan | 0.999 | 0.995 | 0.992 | 0.988 | 1.03 | nan | nan |
| ('post-hoc', 'Ridge corrector') | 24 | nan | 0.758 | 0.973 | 0.994 | 0.97 | nan | nan | nan |
| ('post-hoc', 'GRU corrector') | 24 | nan | 0.679 | 0.922 | 0.975 | 0.975 | 1.01 | nan | nan |
| ('after the search', 'q^d + G^p + UA prior') | 12 | nan | 0.982 | 0.976 | 0.974 | 0.962 | 1.05 | nan | nan |
| ('oracle', 'True window + gains') | 24 | nan | 0.785 | 0.675 | 0.672 | 0.717 | 1.02 | nan | nan |
| ('oracle', 'Their hour-of-day profiles') | 24 | nan | 1.01 | 0.994 | 0.973 | 0.967 | 1.02 | nan | nan |
| ('check', 'Plain refit (check vs run-12 tree)') | 24 | nan | 1 | 1 | 1 | 1 | 1.03 | 26.2 | 74.9 |
| ('after the search', 'Plain + prior') | 24 | nan | 1.01 | 1 | 1.02 | 1.01 | 1.02 | 128 | 10.3 |
| ('after the search', 'G^d') | 24 | nan | 0.975 | 0.971 | 0.943 | 0.951 | 1.06 | 113 | 17.3 |
| ('after the search', 'G^p') | 24 | nan | 0.985 | 0.977 | 0.966 | 0.967 | 1.06 | 119 | 19 |
| ('after the search', 'q^d') | 24 | nan | 0.985 | 0.975 | 0.948 | 0.947 | 1.04 | 31.1 | 23.1 |
| ('after the search', 'q^d + G^d + prior') | 24 | nan | 0.99 | 0.972 | 0.95 | 0.942 | 1.04 | 291 | 8.58 |
| ('after the search', 'q^d + G^p') | 24 | nan | 0.982 | 0.972 | 0.936 | 0.948 | 1.06 | 67.7 | 24.4 |
| ('after the search', 'q^d + G^p + prior') | 24 | nan | 0.981 | 0.979 | 0.95 | 0.949 | 1.04 | 215 | 8.62 |
| ('after the search', 'States rw + osc') | 24 | nan | 0.997 | 0.994 | 0.978 | 0.957 | 1.15 | 11.2 | 64.2 |
| ('after the search', 'States + G^d') | 24 | nan | 0.988 | 0.98 | 0.952 | 0.941 | 1.18 | 157 | 22.7 |
| ('after the search', 'States + G^d + prior') | 24 | nan | 0.991 | 0.984 | 0.948 | 0.934 | 1.12 | 408 | 9.01 |
| ('after the search', 'States + q^d') | 24 | nan | 0.987 | 0.978 | 0.942 | 0.919 | 1.13 | 34 | 31.4 |
| ('after the search', 'States + q^d + G^d') | 24 | nan | 0.985 | 0.963 | 0.923 | 0.9 | 1.15 | 150 | 22.8 |
| ('in the search', 'All five as moves') | 24 | 0.838 | 0.942 | 0.962 | 0.911 | 0.897 | 3.76 | 94.7 | 38.6 |
| ('in the search', 'rw + osc from the start') | 24 | 0.923 | 0.908 | 0.972 | 0.944 | 0.908 | 2.17 | 29 | 54.5 |
| ('in the search', 'rw + osc + G^d from the start') | 24 | 0.906 | 0.961 | 0.972 | 0.939 | 0.932 | 2.53 | 382 | 43.9 |
| ('in the search', 'plain + prior') | 24 | 0.984 | 0.97 | 0.992 | 0.998 | 0.99 | 1.41 | 125 | 9.25 |
| ('in the search', 'q^d + G^d moves + prior') | 24 | 0.84 | 0.887 | 0.95 | 0.916 | 0.91 | 2.97 | 204 | 9.47 |
| ('in the search', 'q^d + G^p moves + prior') | 24 | 0.874 | 0.885 | 0.964 | 0.928 | 0.915 | 3.12 | 168 | 10.7 |
| ('in the search', 'q^d + G^d moves') | 24 | 0.843 | 0.966 | 0.963 | 0.931 | 0.924 | 1.74 | 137 | 31.2 |
| ('in the search', 'q^d + G^p moves') | 24 | 0.877 | 0.985 | 0.977 | 0.929 | 0.919 | 2.3 | 85.6 | 32.1 |
| ('12 weeks', '12 weeks, plain (12w)') | 24 | 0.954 | 0.825 | 0.955 | 0.997 | 0.992 | 9.81 | 15.7 | 8.22 |
| ('12 weeks', '12 weeks + q^d + G^p + prior (12w+)') | 24 | 0.871 | 0.853 | 0.936 | 0.939 | 0.929 | 11.6 | 180 | 5.7 |
| ('reference', 'Plain tree') | 24 | 1 | 1 | 1 | 1 | 1 | 1 | 38.7 | 18.1 |

|  | 15 min mech | 15 min nat | 24 h mech | 24 h nat | UA mech | UA nat |
| --- | --- | --- | --- | --- | --- | --- |
| ('after the search', 'Disturbance states rw + osc') | 0.909 | 1 | 0.878 | 0.982 | nan | nan |
| ('after the search', 'Disturbance states ou + osc') | 0.876 | 0.989 | 0.86 | 0.985 | nan | nan |
| ('after the search', 'Daily heat q^d') | 0.926 | 1 | 0.83 | 0.967 | nan | nan |
| ('after the search', 'Daily conductance G^d') | 0.918 | 0.996 | 0.861 | 0.973 | nan | nan |
| ('after the search', 'q^d + G^d') | 0.886 | 0.991 | 0.822 | 0.954 | 76.7 | 127 |
| ('after the search', 'rw + osc + G^d') | 0.898 | 0.996 | 0.827 | 0.963 | nan | nan |
| ('after the search', 'Neural element (MLP)') | 0.983 | 1.01 | 0.948 | 1.01 | nan | nan |
| ('after the search', 'q^d + G^p + UA prior') | 0.963 | 0.982 | 0.936 | 0.981 | nan | nan |
| ('after the search', 'Plain + prior') | 1.02 | 1 | 1.02 | 1 | 113 | 160 |
| ('after the search', 'G^d') | 0.918 | 0.996 | 0.861 | 0.973 | 101 | 124 |
| ('after the search', 'G^p') | 0.97 | 0.995 | 0.915 | 0.976 | 61.5 | 159 |
| ('after the search', 'q^d') | 0.926 | 1 | 0.83 | 0.967 | 30.2 | 31.5 |
| ('after the search', 'q^d + G^d + prior') | 0.966 | 0.991 | 0.828 | 0.958 | 311 | 288 |
| ('after the search', 'q^d + G^p') | 0.915 | 0.995 | 0.836 | 0.971 | 53.2 | 104 |
| ('after the search', 'q^d + G^p + prior') | 0.931 | 0.984 | 0.844 | 0.97 | 194 | 215 |
| ('after the search', 'States rw + osc') | 0.909 | 1 | 0.878 | 0.982 | 16.4 | 11.2 |
| ('after the search', 'States + G^d') | 0.898 | 0.996 | 0.827 | 0.963 | 114 | 208 |
| ('after the search', 'States + G^d + prior') | 0.952 | 0.992 | 0.833 | 0.967 | 359 | 467 |
| ('after the search', 'States + q^d') | 0.935 | 0.99 | 0.814 | 0.944 | 28.5 | 36 |
| ('after the search', 'States + q^d + G^d') | 0.9 | 0.998 | 0.796 | 0.938 | 102 | 236 |
| ('post-hoc', 'Ridge corrector') | 0.655 | 0.834 | 0.942 | 0.979 | nan | nan |
| ('post-hoc', 'GRU corrector') | 0.647 | 0.773 | 0.959 | 0.981 | nan | nan |
| ('oracle', 'True window + gains') | 0.832 | 0.746 | 0.743 | 0.705 | nan | nan |
| ('oracle', 'Their hour-of-day profiles') | 1.03 | 1 | 0.93 | 0.974 | nan | nan |
| ('check', 'Plain refit (check vs run-12 tree)') | 1 | 1 | 1 | 1 | 20.4 | 35.5 |
| ('in the search', 'All five as moves') | 0.863 | 0.986 | 0.804 | 0.942 | 69.1 | 150 |
| ('in the search', 'rw + osc from the start') | 0.866 | 0.973 | 0.809 | 0.968 | 21.3 | 342 |
| ('in the search', 'rw + osc + G^d from the start') | 0.925 | 0.97 | 0.824 | 0.963 | 307 | 496 |
| ('in the search', 'plain + prior') | 0.953 | 0.985 | 0.989 | 0.99 | 114 | 194 |
| ('in the search', 'q^d + G^d moves + prior') | 0.854 | 0.958 | 0.852 | 0.961 | 115 | 253 |
| ('in the search', 'q^d + G^p moves + prior') | 0.805 | 0.911 | 0.843 | 0.952 | 120 | 212 |
| ('in the search', 'q^d + G^d moves') | 0.918 | 0.986 | 0.808 | 0.956 | 113 | 152 |
| ('in the search', 'q^d + G^p moves') | 0.971 | 0.985 | 0.801 | 0.971 | 79.7 | 148 |
| ('12 weeks', '12 weeks, plain (12w)') | 0.781 | 0.874 | 1.01 | 0.992 | 15.7 | 18.9 |
| ('12 weeks', '12 weeks + q^d + G^p + prior (12w+)') | 0.779 | 0.897 | 0.902 | 0.969 | 108 | 198 |
| ('reference', 'Plain tree') | 1 | 1 | 1 | 1 | 38.5 | 44.5 |
