# Residual structure, plain refits, aug24, test window

Median over rooms. p24 / p12 / p8_6: share of the error variance at 24 h / 12 h / 8 + 6 h (+-1 bin); slow: periods longer than ~27 h; r2_hour: variance explained by a mean hour-of-day profile; ac_1d: autocorrelation at one day; acf_out: share of lags 15 min - 3 days outside the 95 % white-noise band; cp_dmax_rel: largest distance of the cumulated periodogram from the white-noise line / 95 % KS bound (> 1: not white). vent 0 natural, 1 mechanical.

|  | rooms | p24 | p12 | p8_6 | slow | r2_hour | ac_1d | acf_out | cp_dmax_rel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ('15 min', 0) | 72 | 0.008 | 0.017 | 0.023 | 0.023 | 0.049 | 0.066 | 0.13 | 6.7 |
| ('15 min', 1) | 72 | 0.034 | 0.037 | 0.039 | 0.069 | 0.148 | 0.243 | 0.694 | 14.2 |
| ('24 h', 0) | 72 | 0.036 | 0.044 | 0.032 | 0.168 | 0.116 | 0.159 | 0.634 | 17.5 |
| ('24 h', 1) | 72 | 0.071 | 0.044 | 0.034 | 0.49 | 0.147 | 0.353 | 0.851 | 23 |
