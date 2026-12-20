# 25b verify search (runs 12 + 13)

trees: 960, by vent {0: 482, 1: 478},
real houses 2, run 12 / 13: {'13': 888, '12': 72}

## Levels: test window, median over buildings (K; sqrtkw = sqrt(test kstep_w))
|  | n | test_15min | test_1h | test_6h | test_24h | test_sqrtkw |
| --- | --- | --- | --- | --- | --- | --- |
| mech | 478.000 | 0.079 | 0.193 | 0.330 | 0.358 | 0.287 |
| nat | 482.000 | 0.561 | 0.902 | 1.015 | 1.022 | 0.973 |

simulated only (958)
|  | n | test_15min | test_1h | test_6h | test_24h | test_sqrtkw |
| --- | --- | --- | --- | --- | --- | --- |
| mech | 476.000 | 0.079 | 0.194 | 0.330 | 0.358 | 0.287 |
| nat | 482.000 | 0.561 | 0.902 | 1.015 | 1.022 | 0.973 |

## Final / start, median of per-building ratios (test window)
|  | 15min | 1h | 6h | 24h | kw | sqrtkw | share_worse_24h | share_worse_kw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mech | 0.844 | 0.826 | 0.756 | 0.803 | 0.667 | 0.817 | 0.067 | 0.044 |
| nat | 0.883 | 0.962 | 0.937 | 0.963 | 0.886 | 0.941 | 0.141 | 0.039 |

ratio of medians (alternative definition), 24 h: mech 0.781, nat 0.960

## Structure signatures
- type signature F W E M O S (hidden-node motif counts + solar on hidden): 287 distinct, 160 unique (occur once), largest class 43 trees (F3 W0 E0 M0 O0 S0), top 10 cover 32%
  - mech: 244 distinct, 150 unique of 478
  - nat: 117 distinct, 62 unique of 482
- room-level hidden nodes (kind + attached rooms): 810 distinct, 741 unique (occur once), largest class 21 trees (), top 10 cover 8%
  - mech: 471 distinct, 464 unique of 478
  - nat: 356 distinct, 302 unique of 482
- exact graph with room names (edges, solar, heat entry): 944 distinct, 934 unique (occur once), largest class 6 trees (E[amb-bath,amb-child1,amb-child2,amb-dining,amb-kitchen,amb-), top 10 cover 3%
  - mech: 478 distinct, 478 unique of 478
  - nat: 466 distinct, 456 unique of 482
- type signature + room count: 420 distinct, 261 unique
- coarse (floors, walls only): 33 distinct; top 5: {'4F1W': 109, '4F0W': 94, '3F0W': 93, '3F1W': 86, '5F1W': 72}
- trees sharing an exact graph: 26, their length: {0: 13, 1: 7, 2: 4, 5: 2}

Top 10 type signatures:
|  | trees |
| --- | --- |
| F3 W0 E0 M0 O0 S0 | 43 |
| F2 W0 E0 M0 O0 S0 | 42 |
| F2 W1 E0 M0 O0 S0 | 36 |
| F3 W1 E0 M0 O0 S0 | 34 |
| F4 W1 E0 M0 O0 S0 | 30 |
| F4 W0 E0 M0 O0 S0 | 29 |
| F1 W1 E0 M0 O0 S0 | 27 |
| F1 W0 E0 M0 O0 S0 | 24 |
| F0 W0 E0 M0 O0 S0 | 21 |
| F5 W1 E0 M0 O0 S0 | 18 |

## Todo-list numbers
- first accepted move floor: 0.702 of 960 (of trees with >= 1 step: 0.718)
- trees with a floor node: 908 of 960, median 3
- mech: length median 8 (IQR 5-10, max 16); rho params vs 24h +0.18; rho rooms vs length -0.15
- nat: length median 4 (IQR 3-6, max 12); rho params vs 24h +0.11; rho rooms vs length -0.19
- pooled: rho params vs 24h -0.15, rooms vs length -0.12, length vs core-h 0.92; median core-h 0.71
- end worse than start at 24 h: 100 of 960
- stop reason: {'threshold': 960}

## Per forward step k (all trees still searching at k)
floor_acc = share of accepted moves that are floors; floor_offered = trees with a floor move in the candidate set; at_hidden_cap = parent at rooms + 3 hidden nodes (no floor / wall moves)
|  | trees | stop | floor_acc | floor_offered | at_hidden_cap | all_floors_taken | n_cand | off_floor | off_wall | off_edge |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 960.00 | 0.02 | 0.72 | 1.00 | 0.00 | 0.00 | 27.00 | 5.94 | 17.87 | 3.98 |
| 2 | 939.00 | 0.04 | 0.74 | 1.00 | 0.00 | 0.00 | 34.00 | 5.21 | 18.75 | 9.06 |
| 3 | 899.00 | 0.09 | 0.68 | 1.00 | 0.00 | 0.00 | 42.00 | 4.45 | 19.58 | 15.85 |
| 4 | 815.00 | 0.13 | 0.57 | 1.00 | 0.00 | 0.00 | 51.00 | 3.73 | 17.39 | 26.10 |
| 5 | 710.00 | 0.16 | 0.46 | 1.00 | 0.00 | 0.00 | 61.00 | 3.14 | 18.31 | 33.35 |
| 6 | 598.00 | 0.20 | 0.36 | 0.98 | 0.00 | 0.02 | 62.00 | 2.65 | 19.19 | 40.40 |
| 7 | 480.00 | 0.22 | 0.37 | 0.96 | 0.00 | 0.04 | 74.00 | 2.34 | 18.84 | 49.40 |
| 8 | 376.00 | 0.19 | 0.25 | 0.93 | 0.00 | 0.07 | 86.00 | 2.02 | 19.66 | 55.97 |
| 9 | 303.00 | 0.29 | 0.24 | 0.86 | 0.05 | 0.09 | 86.00 | 1.73 | 20.49 | 61.98 |
| 10 | 215.00 | 0.27 | 0.20 | 0.74 | 0.16 | 0.10 | 87.00 | 1.52 | 20.81 | 68.37 |
| 11 | 156.00 | 0.36 | 0.22 | 0.70 | 0.23 | 0.07 | 99.00 | 1.42 | 21.79 | 73.60 |
| 12 | 100.00 | 0.38 | 0.16 | 0.56 | 0.36 | 0.08 | 102.00 | 1.14 | 23.03 | 79.03 |
| 13 | 62.00 | 0.42 | 0.03 | 0.34 | 0.56 | 0.10 | 107.00 | 0.81 | 23.52 | 88.24 |
| 14 | 36.00 | 0.39 | 0.05 | 0.36 | 0.58 | 0.06 | 106.00 | 0.83 | 23.60 | 89.61 |
| 15 | 22.00 | 0.55 | 0.00 | 0.23 | 0.68 | 0.09 | 106.50 | 0.45 | 25.57 | 91.95 |
| 16 | 10.00 | 0.70 | 0.00 | 0.20 | 0.80 | 0.00 | 110.00 | 0.40 | 25.50 | 100.90 |

- mech: final trees at the hidden cap 0.18
- nat: final trees at the hidden cap 0.02

## Selection: near ties and correlates
- accepted steps (n 5724): best vs 2nd-best validation loss closer than 0.5 %: 0.39, than 1 % (the acceptance threshold): 0.59
  - k 1: share < 1 %: 0.45, median gap 0.011
  - k 2: share < 1 %: 0.54, median gap 0.009
  - k 3: share < 1 %: 0.52, median gap 0.009
  - k 5: share < 1 %: 0.65, median gap 0.006
  - k 8: share < 1 %: 0.68, median gap 0.006
Spearman within ventilation (958 simulated; age code 1 = 2020, 3 = 1980; mass light->heavy)
|  | rooms | age | mass_c | size | setback | glazing | bse | start_24h | start_kw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ('mech', 'length') | -0.15 | +0.25 | +0.11 | +0.00 | +0.41 | +0.11 | +0.03 | +0.09 | -0.05 |
| ('mech', 'n_params') | +0.58 | +0.28 | +0.05 | +0.07 | +0.35 | +0.06 | +0.07 | +0.27 | +0.23 |
| ('mech', 'added_params') | -0.40 | +0.35 | +0.05 | +0.06 | +0.33 | +0.05 | -0.01 | -0.07 | -0.26 |
| ('mech', 'hidden') | -0.13 | +0.27 | +0.16 | +0.01 | +0.35 | +0.09 | +0.01 | +0.05 | -0.09 |
| ('mech', 'floors') | -0.08 | +0.17 | +0.21 | -0.04 | +0.45 | +0.09 | +0.01 | +0.10 | -0.06 |
| ('mech', 'test_24h') | +0.44 | +0.09 | -0.01 | -0.26 | +0.23 | +0.00 | +0.15 | +0.81 | +0.82 |
| ('mech', 'test_kw') | +0.56 | +0.02 | -0.04 | -0.21 | +0.08 | -0.01 | +0.12 | +0.73 | +0.86 |
| ('mech', 'worse') | +0.15 | +0.01 | -0.07 | -0.05 | -0.08 | -0.02 | +0.08 | +0.07 | +0.11 |
| ('nat', 'length') | -0.19 | +0.33 | -0.12 | +0.08 | +0.38 | +0.05 | +0.03 | -0.11 | -0.15 |
| ('nat', 'n_params') | +0.80 | +0.21 | +0.01 | +0.19 | +0.28 | +0.05 | +0.07 | +0.14 | +0.10 |
| ('nat', 'added_params') | -0.36 | +0.27 | -0.04 | +0.10 | +0.30 | +0.07 | -0.00 | -0.13 | -0.15 |
| ('nat', 'hidden') | -0.17 | +0.35 | -0.10 | +0.08 | +0.38 | +0.03 | +0.03 | -0.11 | -0.15 |
| ('nat', 'floors') | -0.12 | +0.24 | -0.07 | +0.05 | +0.39 | +0.01 | +0.02 | -0.03 | -0.07 |
| ('nat', 'test_24h') | +0.24 | -0.10 | -0.01 | -0.22 | +0.04 | -0.03 | +0.10 | +0.98 | +0.97 |
| ('nat', 'test_kw') | +0.23 | -0.13 | +0.01 | -0.18 | -0.01 | -0.01 | +0.09 | +0.96 | +0.99 |
| ('nat', 'worse') | +0.02 | -0.12 | +0.03 | -0.06 | -0.04 | +0.00 | +0.08 | +0.17 | +0.20 |

median (worse, cap_reached: share) by ventilation x setback:
|  | length | hidden | floors | added_params | test_24h | worse | cap_reached | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (0, 0) | 3.00 | 3.00 | 2.00 | 4.00 | 1.00 | 0.16 | 0.00 | 153.00 |
| (0, 1) | 5.00 | 4.00 | 3.00 | 8.00 | 1.04 | 0.13 | 0.03 | 329.00 |
| (1, 0) | 5.00 | 4.00 | 3.00 | 6.00 | 0.31 | 0.10 | 0.08 | 130.00 |
| (1, 1) | 9.00 | 7.00 | 4.00 | 14.00 | 0.38 | 0.05 | 0.22 | 346.00 |

median (worse, cap_reached: share) by ventilation x age:
|  | length | hidden | floors | added_params | test_24h | worse | cap_reached | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (0, 1) | 3.00 | 3.00 | 2.00 | 4.00 | 1.06 | 0.21 | 0.01 | 163.00 |
| (0, 2) | 5.00 | 4.00 | 3.00 | 7.00 | 1.01 | 0.10 | 0.02 | 156.00 |
| (0, 3) | 5.00 | 5.00 | 3.00 | 8.00 | 0.98 | 0.11 | 0.04 | 163.00 |
| (1, 1) | 7.00 | 5.00 | 3.00 | 7.00 | 0.36 | 0.06 | 0.07 | 160.00 |
| (1, 2) | 8.00 | 6.00 | 4.00 | 13.50 | 0.34 | 0.07 | 0.19 | 152.00 |
| (1, 3) | 8.50 | 7.00 | 4.00 | 15.50 | 0.37 | 0.07 | 0.28 | 164.00 |

median (worse, cap_reached: share) by ventilation x loc:
|  | length | hidden | floors | added_params | test_24h | worse | cap_reached | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (0, 'Bolz') | 4.00 | 3.00 | 3.00 | 5.00 | 1.09 | 0.11 | 0.01 | 99.00 |
| (0, 'Hoki') | 4.00 | 4.00 | 3.00 | 5.00 | 1.06 | 0.18 | 0.04 | 96.00 |
| (0, 'Kope') | 4.00 | 4.00 | 3.00 | 7.00 | 0.99 | 0.11 | 0.01 | 95.00 |
| (0, 'Pari') | 4.00 | 4.00 | 3.00 | 6.50 | 0.77 | 0.07 | 0.03 | 94.00 |
| (0, 'Wars') | 5.00 | 4.50 | 3.00 | 8.00 | 1.23 | 0.23 | 0.02 | 98.00 |
| (1, 'Bolz') | 8.00 | 6.00 | 4.00 | 12.00 | 0.36 | 0.09 | 0.17 | 99.00 |
| (1, 'Hoki') | 8.00 | 6.00 | 4.00 | 14.00 | 0.33 | 0.03 | 0.25 | 95.00 |
| (1, 'Kope') | 7.00 | 6.00 | 4.00 | 12.00 | 0.37 | 0.09 | 0.16 | 93.00 |
| (1, 'Pari') | 7.00 | 6.00 | 3.00 | 10.50 | 0.32 | 0.03 | 0.12 | 92.00 |
| (1, 'Wars') | 9.00 | 6.00 | 4.00 | 12.00 | 0.40 | 0.09 | 0.21 | 97.00 |

- mech: worse 0.07; rho length vs val gain +0.64, vs test kstep_w gain +0.43; rho val gain vs test kstep_w gain +0.75
  - worse vs not: median length 6 / 8, start 24 h 0.496 / 0.455, val gain 0.247 / 0.383
  - length 0 or 1: 0.01; worse among them 0.20
- nat: worse 0.14; rho length vs val gain +0.78, vs test kstep_w gain +0.67; rho val gain vs test kstep_w gain +0.81
  - worse vs not: median length 2 / 4, start 24 h 1.199 / 1.044, val gain 0.096 / 0.150
  - length 0 or 1: 0.12; worse among them 0.21

## f06 checks
- mech: rho params vs 15min +0.05, 24h +0.18, kstep_w +0.15; added params vs 24h -0.26, vs kstep_w -0.42; rho 24h vs kstep_w +0.92, 15min vs 24h +0.66
  - 5 rooms (n 172): params median 50 [35-61], start 35; rho params vs 24h +0.01, 24h 0.31
  - 6 rooms (n 148): params median 58 [39-74], start 45; rho params vs 24h -0.12, 24h 0.34
  - 7 rooms (n 158): params median 62 [46-82], start 56; rho params vs 24h -0.14, 24h 0.43
- nat: rho params vs 15min +0.09, 24h +0.11, kstep_w +0.08; added params vs 24h -0.21, vs kstep_w -0.23; rho 24h vs kstep_w +0.98, 15min vs 24h +0.89
  - 5 rooms (n 197): params median 44 [32-60], start 35; rho params vs 24h -0.19, 24h 0.95
  - 6 rooms (n 133): params median 51 [42-68], start 45; rho params vs 24h -0.19, 24h 1.04
  - 7 rooms (n 152): params median 60 [49-73], start 56; rho params vs 24h -0.04, 24h 1.13
- trees with >= 75 parameters: 12; rooms {7: 12}, vent {1: 12}, at hidden cap 0.58, setback 0.92, length median 12, mass {'lig': 5, 'hea': 4, 'mid': 3}, loc {'Bolz': 4, 'Kope': 4, 'Hoki': 3, 'Wars': 1}
  - all trees > 70 params: rooms {7: 32, 6: 8}
- trees per 5-parameter bin from 30: [16, 62, 113, 170, 180, 180, 133, 66, 28, 10, 2, 0]
