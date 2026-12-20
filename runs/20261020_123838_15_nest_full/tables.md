# NEST/UMAR vs Di Natale et al. 2022 (20261020_123838_15_nest_full)

Validation: the paper's 3-day sequences (last 20% per season), per room {'274': {'cooling': 617, 'heating': 1276}, '272': {'cooling': 617, 'heating': 1164}}. Training: all rows before 2021-01-08 08:00:00 (heating) / 2021-07-15 00:30:00 (cooling). hist = filter over all past data, warm3h = filter over the 12 warm-start steps only (the PCNN's information).


## Room 274, MAE [K], hist, pooled

|  | 1 h | 6 h | 12 h | 24 h | 48 h | 72 h |
| --- | --- | --- | --- | --- | --- | --- |
| nbr aug | 0.22 | 0.52 | 0.60 | 0.67 | 0.78 | 0.84 |
| nbr274 aug | 0.21 | 0.50 | 0.57 | 0.64 | 0.77 | 0.85 |
| 1-zone TiTe+nbr kstep_w | 0.17 | 0.48 | 0.60 | 0.67 | 0.83 | 0.87 |
| 1-zone Ti+nbr (2R1C) kstep_w | 0.21 | 0.65 | 0.81 | 0.91 | 0.95 | 0.89 |
| nbr274 plain | 0.17 | 0.50 | 0.61 | 0.70 | 0.84 | 0.93 |
| 1-zone TiTe kstep_w | 0.21 | 0.60 | 0.74 | 0.89 | 1.15 | 1.37 |
| 1-zone Ti kstep_w | 0.21 | 0.71 | 0.95 | 0.94 | 1.33 | 1.58 |
| 1-zone Ti+nbr (2R1C) nll | 0.20 | 0.74 | 1.05 | 1.31 | 1.73 | 1.86 |
| paper RC 2R1C (Tab. 2) | 0.19 | 0.58 | 0.78 | 0.93 | 1.30 | 1.48 |
| paper PCNN best seed (Tab. 2) | 0.31 | 0.55 | 0.66 | 0.77 | 0.88 | 0.88 |
| paper PCNN 6-seed mean (Fig. 9) | 0.43 | 0.60 | 0.73 | 0.82 | 0.91 | 0.90 |
| paper LSTM 5-seed mean (Fig. 11) | 0.52 | 0.76 | 0.85 | 0.90 | 0.89 | 0.85 |

## Room 274, MAE [K], warm3h, pooled

|  | 1 h | 6 h | 12 h | 24 h | 48 h | 72 h |
| --- | --- | --- | --- | --- | --- | --- |
| nbr aug | 0.25 | 0.61 | 0.70 | 0.71 | 0.79 | 0.82 |
| 1-zone TiTe+nbr kstep_w | 0.18 | 0.48 | 0.61 | 0.68 | 0.84 | 0.87 |
| nbr274 aug | 0.31 | 0.72 | 0.77 | 0.80 | 0.85 | 0.87 |
| nbr274 plain | 0.17 | 0.55 | 0.68 | 0.73 | 0.83 | 0.89 |
| 1-zone Ti+nbr (2R1C) kstep_w | 0.21 | 0.65 | 0.81 | 0.91 | 0.95 | 0.89 |
| 1-zone TiTe kstep_w | 0.19 | 0.69 | 0.87 | 0.97 | 1.25 | 1.43 |
| 1-zone Ti kstep_w | 0.21 | 0.71 | 0.95 | 0.94 | 1.33 | 1.58 |
| 1-zone Ti+nbr (2R1C) nll | 0.20 | 0.74 | 1.05 | 1.31 | 1.73 | 1.86 |
| paper RC 2R1C (Tab. 2) | 0.19 | 0.58 | 0.78 | 0.93 | 1.30 | 1.48 |
| paper PCNN best seed (Tab. 2) | 0.31 | 0.55 | 0.66 | 0.77 | 0.88 | 0.88 |
| paper PCNN 6-seed mean (Fig. 9) | 0.43 | 0.60 | 0.73 | 0.82 | 0.91 | 0.90 |
| paper LSTM 5-seed mean (Fig. 11) | 0.52 | 0.76 | 0.85 | 0.90 | 0.89 | 0.85 |

## Room 272, MAE [K], hist, pooled

|  | 1 h | 6 h | 12 h | 24 h | 48 h | 72 h |
| --- | --- | --- | --- | --- | --- | --- |
| nbr aug | 0.24 | 0.65 | 0.82 | 0.95 | 1.05 | 1.07 |
| 1-zone TiTe+nbr kstep_w | 0.24 | 0.64 | 0.80 | 0.89 | 1.04 | 1.15 |
| 1-zone Ti+nbr (2R1C) kstep_w | 0.29 | 0.84 | 1.04 | 1.14 | 1.20 | 1.28 |
| 1-zone TiTe kstep_w | 0.30 | 0.82 | 1.02 | 1.16 | 1.31 | 1.42 |
| 1-zone Ti kstep_w | 0.30 | 0.99 | 1.30 | 1.08 | 1.31 | 1.48 |
| 1-zone Ti+nbr (2R1C) nll | 0.28 | 0.92 | 1.20 | 1.37 | 1.53 | 1.58 |
| paper PCNN other bedroom, 5-seed mean (Fig. 10) | 0.53 | 0.78 | 0.91 | 1.01 | 1.16 | 1.31 |

## Room 272, MAE [K], warm3h, pooled

|  | 1 h | 6 h | 12 h | 24 h | 48 h | 72 h |
| --- | --- | --- | --- | --- | --- | --- |
| 1-zone TiTe+nbr kstep_w | 0.25 | 0.65 | 0.81 | 0.90 | 1.04 | 1.15 |
| nbr aug | 0.26 | 0.80 | 1.01 | 1.08 | 1.11 | 1.16 |
| 1-zone Ti+nbr (2R1C) kstep_w | 0.29 | 0.84 | 1.04 | 1.14 | 1.20 | 1.28 |
| 1-zone Ti kstep_w | 0.30 | 0.99 | 1.30 | 1.08 | 1.31 | 1.48 |
| 1-zone Ti+nbr (2R1C) nll | 0.28 | 0.92 | 1.20 | 1.37 | 1.53 | 1.58 |
| 1-zone TiTe kstep_w | 0.29 | 1.04 | 1.36 | 1.42 | 1.66 | 1.73 |
| paper PCNN other bedroom, 5-seed mean (Fig. 10) | 0.53 | 0.78 | 0.91 | 1.01 | 1.16 | 1.31 |

## Room 274, MAE [K], hist, heating

|  | 1 h | 6 h | 12 h | 24 h | 48 h | 72 h |
| --- | --- | --- | --- | --- | --- | --- |
| nbr274 aug | 0.24 | 0.57 | 0.65 | 0.74 | 0.90 | 1.01 |
| nbr aug | 0.27 | 0.60 | 0.68 | 0.77 | 0.93 | 1.01 |
| 1-zone TiTe+nbr kstep_w | 0.20 | 0.56 | 0.70 | 0.80 | 0.99 | 1.03 |
| 1-zone Ti+nbr (2R1C) kstep_w | 0.24 | 0.71 | 0.91 | 1.08 | 1.15 | 1.08 |
| nbr274 plain | 0.19 | 0.58 | 0.70 | 0.82 | 1.02 | 1.14 |
| 1-zone TiTe kstep_w | 0.23 | 0.63 | 0.79 | 0.95 | 1.27 | 1.54 |
| 1-zone Ti kstep_w | 0.23 | 0.75 | 0.99 | 1.07 | 1.53 | 1.86 |
| 1-zone Ti+nbr (2R1C) nll | 0.23 | 0.82 | 1.22 | 1.67 | 2.28 | 2.47 |

## Room 274, MAE [K], hist, cooling

|  | 1 h | 6 h | 12 h | 24 h | 48 h | 72 h |
| --- | --- | --- | --- | --- | --- | --- |
| nbr aug | 0.14 | 0.35 | 0.41 | 0.44 | 0.49 | 0.49 |
| nbr274 plain | 0.11 | 0.34 | 0.42 | 0.45 | 0.48 | 0.50 |
| 1-zone Ti+nbr (2R1C) kstep_w | 0.16 | 0.54 | 0.61 | 0.55 | 0.55 | 0.51 |
| nbr274 aug | 0.15 | 0.36 | 0.40 | 0.45 | 0.50 | 0.51 |
| 1-zone TiTe+nbr kstep_w | 0.11 | 0.31 | 0.39 | 0.42 | 0.52 | 0.54 |
| 1-zone Ti+nbr (2R1C) nll | 0.15 | 0.56 | 0.70 | 0.57 | 0.60 | 0.59 |
| 1-zone Ti kstep_w | 0.16 | 0.63 | 0.87 | 0.66 | 0.91 | 1.00 |
| 1-zone TiTe kstep_w | 0.18 | 0.55 | 0.65 | 0.77 | 0.91 | 1.02 |

## Room 272, MAE [K], hist, heating

|  | 1 h | 6 h | 12 h | 24 h | 48 h | 72 h |
| --- | --- | --- | --- | --- | --- | --- |
| nbr aug | 0.30 | 0.82 | 1.04 | 1.20 | 1.32 | 1.34 |
| 1-zone TiTe+nbr kstep_w | 0.30 | 0.82 | 1.03 | 1.14 | 1.36 | 1.52 |
| 1-zone TiTe kstep_w | 0.36 | 0.94 | 1.19 | 1.32 | 1.47 | 1.56 |
| 1-zone Ti+nbr (2R1C) kstep_w | 0.36 | 0.99 | 1.27 | 1.45 | 1.55 | 1.67 |
| 1-zone Ti kstep_w | 0.37 | 1.10 | 1.42 | 1.26 | 1.47 | 1.69 |
| 1-zone Ti+nbr (2R1C) nll | 0.34 | 1.04 | 1.40 | 1.70 | 1.87 | 1.94 |

## Room 272, MAE [K], hist, cooling

|  | 1 h | 6 h | 12 h | 24 h | 48 h | 72 h |
| --- | --- | --- | --- | --- | --- | --- |
| 1-zone TiTe+nbr kstep_w | 0.12 | 0.31 | 0.37 | 0.42 | 0.44 | 0.45 |
| 1-zone Ti+nbr (2R1C) kstep_w | 0.16 | 0.55 | 0.60 | 0.53 | 0.55 | 0.54 |
| nbr aug | 0.13 | 0.34 | 0.43 | 0.48 | 0.53 | 0.56 |
| 1-zone Ti+nbr (2R1C) nll | 0.18 | 0.69 | 0.81 | 0.75 | 0.88 | 0.90 |
| 1-zone Ti kstep_w | 0.18 | 0.76 | 1.09 | 0.75 | 0.99 | 1.08 |
| 1-zone TiTe kstep_w | 0.19 | 0.58 | 0.71 | 0.84 | 1.01 | 1.17 |

## RMSE [K], hist, pooled

|  | 274 1 h | 274 6 h | 274 12 h | 274 24 h | 274 48 h | 274 72 h | 272 1 h | 272 6 h | 272 12 h | 272 24 h | 272 48 h | 272 72 h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1-zone TiTe+nbr kstep_w | 0.26 | 0.67 | 0.83 | 1.00 | 1.22 | 1.25 | 0.40 | 0.96 | 1.24 | 1.42 | 1.64 | 1.86 |
| 1-zone Ti+nbr (2R1C) kstep_w | 0.31 | 0.90 | 1.12 | 1.27 | 1.34 | 1.27 | 0.48 | 1.23 | 1.54 | 1.70 | 1.83 | 1.97 |
| nbr aug | 0.42 | 0.77 | 0.90 | 1.05 | 1.22 | 1.32 | 0.39 | 0.96 | 1.22 | 1.40 | 1.55 | 1.65 |
| nbr274 aug | 0.32 | 0.73 | 0.85 | 1.01 | 1.21 | 1.32 | nan | nan | nan | nan | nan | nan |
| nbr274 plain | 0.26 | 0.73 | 0.92 | 1.10 | 1.32 | 1.45 | nan | nan | nan | nan | nan | nan |
| 1-zone TiTe kstep_w | 0.32 | 0.86 | 1.06 | 1.29 | 1.65 | 1.93 | 0.48 | 1.17 | 1.43 | 1.57 | 1.71 | 1.89 |
| 1-zone Ti kstep_w | 0.32 | 1.00 | 1.27 | 1.32 | 1.89 | 2.36 | 0.50 | 1.40 | 1.81 | 1.60 | 1.81 | 2.06 |
| 1-zone Ti+nbr (2R1C) nll | 0.31 | 0.98 | 1.35 | 1.78 | 2.43 | 2.66 | 0.46 | 1.26 | 1.62 | 1.84 | 2.14 | 2.16 |

## Normalised validation MSE x 1e3 (proxy of the paper's Tab. 1/4/5; paper: PCNN mean 1.78, LSTM mean 2.10, PCNN other bedroom 2.46)

|  | 272 | 274 |
| --- | --- | --- |
| 1-zone Ti kstep_w | 5.10 | 7.14 |
| 1-zone Ti+nbr (2R1C) kstep_w | 4.31 | 3.60 |
| 1-zone Ti+nbr (2R1C) nll | 5.40 | 10.33 |
| 1-zone TiTe kstep_w | 3.91 | 5.19 |
| 1-zone TiTe+nbr kstep_w | 3.35 | 2.73 |
| nbr aug | 2.99 | 2.91 |
| nbr274 aug | nan | 2.81 |
| nbr274 plain | nan | 3.30 |

## Cost (one CPU thread; ms/forecast: warm3h incl. discretisation, 12-step filter, 288 steps)

|  | states | params | flops/step | flops/forecast | ms/forecast | fit core-h |
| --- | --- | --- | --- | --- | --- | --- |
| nbr274 aug | 2 | 9 | 24 | 7.2e+03 | 6.31 | 0.174 |
| nbr274 plain | 3 | 12 | 42 | 1.26e+04 | 6.41 | 0.824 |
| nbr aug | 5 | 30 | 150 | 4.5e+04 | 9.94 | 7.8 |
| 1-zone Ti kstep_w | 1 | 5 | 8 | 2.4e+03 | 3.85 | 0.00962 |
| 1-zone TiTe kstep_w | 2 | 8 | 20 | 6e+03 | 6.13 | 0.0825 |
| 1-zone Ti+nbr (2R1C) kstep_w | 1 | 6 | 10 | 3e+03 | 4.04 | 0.00932 |
| 1-zone Ti+nbr (2R1C) nll | 1 | 6 | 10 | 3e+03 | 3.9 | 0.00714 |
| 1-zone TiTe+nbr kstep_w | 2 | 9 | 24 | 7.2e+03 | 6.67 | 0.042 |
| PCNN (paper sizes, our module) | 2.05e+03 | 3.52e+06 | 7.04e+06 | 2.11e+09 | 5.87e+03 | nan |

## Structures

- nbr274 aug: 1 zones, 1 hidden | edges: z0-h0, h0-amb | solar: z0 | augment: nbr@z0
- nbr274 plain: 1 zones, 2 hidden | edges: z0-h0, h0-h1, h1-amb | solar: z0 | augment: nbr@z0
- nbr aug: 2 zones, 3 hidden | edges: z0-h0, z1-h1, h1-amb, z0-z1, z1-h2 | solar: z0, z1 | heat: z0->z0, z1->h2 | augment: nbr@z0,nbr@z1,four@z0,cond@z0

Search window ['2019-10-01', '2020-10-01'], fit kwargs {'chunk': 672, 'warmup': 192, 'max_iter': 60, 'bounds': 'wide', 'kstep_stride': 16, 'loss': 'kstep_w'}.
