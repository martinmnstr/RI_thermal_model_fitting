// Research Internship final report (TUM template: IEEEtran conference, two columns), built with the
// charged-ieee Typst template. Figures: docs/report/figures, drawn by scripts/figures_report.py in the
// style of scripts/report_style.py. Run ids per figure and table in // comments.
// Build (repo root): typst compile --root docs docs/report/main.typ docs/report/main.pdf
// Without editing marks (todo / comment / verify / reply hidden, to judge true length and flow):
//   typst compile --root docs --input edits=hide docs/report/main.typ docs/report/main_clean.pdf
// In an editor without CLI inputs (Tinymist / web app): set the default of `show-edits` below to "hide".
// Needs typst >= 0.14 and the font TeX Gyre Termes (Times, as IEEEtran): Linux `sudo apt install
// fonts-texgyre`, Windows: install the otf files from CTAN. Math stays in Typst's built-in New Computer
// Modern Math, like the LaTeX template (no Times math package there).

#import "@preview/charged-ieee:0.1.4": ieee

// Editing marks: shown by default; `--input edits=hide` (or "hide" as default here) drops them all.
#let show-edits = sys.inputs.at("edits", default: "show") != "hide"
// Placeholder bullets (grey) and editorial comments (orange); defined first, the abstract uses them.
#let todo(body) = if show-edits {
  block(inset: (left: 6pt), stroke: (left: 1.5pt + luma(180)), text(fill: luma(80), size: 8.5pt, body))
}
#let comment(body) = if show-edits { text(fill: rgb("#E37222"), size: 8pt, weight: "regular")[\[#body\]] }
// Statements and numbers to confirm against the runs on the server (red); remove once checked.
#let verify(body) = if show-edits {
  text(fill: rgb("#C4071B"), size: 8pt, weight: "regular")[\[check on server: #body\]]
}
// Answers to a verify / todo, checked on the server (blue); remove together with the question.
#let reply(body) = if show-edits { text(fill: rgb("#0065BD"), size: 8pt, weight: "regular")[\[reply: #body\]] }
#let best(body) = table.cell(fill: rgb("#BFD9EF"), body) // lowest value in a table column
// ratio cell shaded by value (white at >= 1, full at <= 0.65); b: bold (best in the column)
#let heat(v, b: false) = {
  let t = calc.clamp((1.0 - v) / 0.35, 0.0, 1.0)
  let n = int(calc.round(v * 100))
  let s = str(int(n / 100)) + "." + (if calc.rem(n, 100) < 10 { "0" } else { "" }) + str(calc.rem(n, 100))
  table.cell(fill: color.mix((white, (1 - t) * 100%), (rgb("#64A0C8"), t * 100%)), if b { strong(s) } else { s })
}

// Header and footer of the TUM template (fancyhdr); set before the template so it keeps them.
#set page(
  // Rule as the block's bottom border, text settings fixed: the header takes the paragraph styles of
  // the place where a page starts (after #pagebreak: first-line indent), which shifted the old v + line.
  header: block(width: 100%, inset: (bottom: 2pt), stroke: (bottom: 0.4pt), {
    set par(first-line-indent: 0pt, justify: false)
    set text(10pt)
    [*Research Internship Final Report* #h(1fr) *Technical University of Munich*]
  }),
  footer: context align(center, counter(page).display()),
)

#show: ieee.with(
  title: [Automatic RC Model Fitting for Buildings],
  authors: (
    (name: "Martin Münster", department: [Supervisor: Prof. Dr. Christoph Goebel]),
  ),
  abstract: [Energy management systems need per-room and long-horizon thermal models, created cheaply and at scale. Structure selection is often manual, costly or only tested for one-step likelihood on small datasets. A greedy search that builds multi-zone RC structures, fitted with a Kalman filter, employs a weighted multi-step criterion to automatically generate a thermal model. Augmenting models with data-driven elements can capture unknown inputs. The search is run on 960 buildings and on samples of two datasets from other studies, and achieves a median test RMSE of 0.07 K at 15 min and 0.33 K at 24 h (mechanical ventilation). Model error can be linked to data parameters, external influences and selection of training data. The proposed method beats a published physically consistent neural network with fewer parameters. The study shows that automated multi-zone model fitting for long horizons can work at scale and that human behaviour drives the remaining error.],
  paper-size: "a4",
)
#set list(marker: ([•], [–]))  // IEEEtran markers; Typst's default ‣ is not in Termes (fell back to Libertinus)

// Reference without its supplement ("IV.B" instead of "Section IV.B"), for table columns and "Tables III and IV".
#let nref(label) = ref(label, supplement: none)
// Text that continues a sentence after a display equation ("with ...", "where ..."): the template indents
// every paragraph (first-line-indent all: true), which would mark it as a new paragraph.
#let cont(body) = par(first-line-indent: 0pt, body)

// Figures at the top of a column; wide: across both columns (the figure script draws them at
// column width 8.82 cm or text width 18.07 cm, so width 100 % keeps the font sizes).
#let fig(name, caption, wide: false) = figure(
  image("figures/" + name + ".svg", width: 100%),
  caption: caption,
  placement: top,
  scope: if wide { "parent" } else { "column" },
)

= Introduction

Buildings play a significant role in energy consumption and thus in global carbon emissions. Hence, they are central to the transition towards a more sustainable energy system. Due to the comparatively slow turnover of the building stock, not only must more efficient buildings be built, but existing buildings must also be retrofitted and adopt more efficient practices like demand response @Gokhale2022 @DiNatale2022. For all of these measures, thermal models of buildings are needed in control schemes and to identify the biggest levers @Li2021 @Wang2019.

If the model is to be used for model predictive control (MPC), multi-step forecasts are required. In slow thermal processes in particular, predicting for longer horizons is essential. Multi-zone models are especially important for more fine-grained control and building energy management systems. Depending on the use case, models should be more accurate or more computationally efficient. However, to use models at scale, model creation should be cheap and effortless.

So far, automated structure selection exists only for single-zone models with a one-step likelihood criterion @Bacher2011 @Leprince2022, but not for multi-zone or multi-step criteria. An evaluation over many buildings and seasons is missing.

This report contributes three major points spanning model generation, result analysis and model augmentation:
#set enum(numbering: "(i)")
+ A greedy search generates multi-zone resistance-capacitance (RC) models without manual steps. A weighted multi-step criterion keeps most of the short-horizon accuracy of one-step criteria and is better day-ahead. Additionally, data from other studies is used for a comparison, where the search beats the physically consistent neural network (PCNN) from @DiNatale2022 with fewer parameters.
+ Large-scale evaluation on 960 buildings of the ThermBuild dataset varied over multiple building parameters shows how error and model size correlate with the building parameters, while ventilation type sets most of the error. Structure is hard to link to physicality and varies widely, with the exception of underfloor heating. Choosing training data that covers a broad range of system states is more important than its length, results do not necessarily transfer between seasons. Refitting found models on longer data is cheap and improves performance.
+ Remaining errors can be linked to weather and human behaviour; periodic residuals can be shown. Augmenting models with data-driven elements can lower the long-horizon error, while error correctors improve the short-horizon error. Human behaviour remains the main unexplained error.

Thus, this study shows that generating RC models at scale is feasible. Per-room and long-horizon predictions can be achieved with the right tuning of the algorithm, making them usable for MPC.

= Literature review <lit>
// Copied from the research proposal (State of the Art), owner 2026-12-14; references mapped to refs.bib, typos fixed, otherwise unchanged.
RC models offer the capability of combining prior physical system knowledge with data-driven parameter estimation @Li2021. The model structure can be directly mapped to building physics, a window can be represented as thermal resistance (1R0C), whereas a wall also includes a capacitance (2R1C). Hence, a fitted model can be used to derive physical building properties @Li2021. RC models can be represented in state-space format, which allows fast computation and continuous-time simulation @Li2021. Often the full building structure is unknown or a small model complexity is desired, motivating lumped parameter models which simplify the structure into the most prominent features @Li2021. Although researched extensively, the optimal model structure is unknown and hard to compare between studies due to differences in datasets @Li2021 @Serasinghe2024.

Different methods have been tried for fitting models to data, ranging from direct search methods to statistical and stochastic approaches. Similarly, no consensus has been reached on the best approach, as it largely depends on the specific problem at hand @Serasinghe2024. However, genetic algorithms and maximum likelihood estimation are used most prominently @Serasinghe2024. Often a Kalman filter is used for estimation @Serasinghe2024 @Madsen1995. The continuous-time stochastic modelling (CTSM) framework developed by Madsen is widely adopted to fit state-space models to discrete measurements with a maximum likelihood estimation @Madsen1995 and is available as an implementation in R @Juhl2016. Often choices in model, algorithm and initialisation are arbitrary or inherited from prior work @Serasinghe2024.

For automated model selection, Bacher and Madsen proposed a hierarchical algorithm starting from a simple 1R1C model, utilising a likelihood ratio test to determine whether adding complexity is warranted @Bacher2011. Human evaluation is still required to check the physical feasibility of the estimated parameters @Bacher2011. Leprince et al. extended this approach to larger datasets of Dutch residential buildings, thus creating the first large-scale evaluation of RC models fitted to real-world buildings @Leprince2022 @Leprince2023. As an alternative to this forward selection approach, model creation can also be done backwards by pruning a complex model as long as no accuracy is lost @Wang2019.

One problem specific to building thermal models is data availability and quality. Studies either use simulated data or (highly controlled) real-world data spanning at most a few months @Reynders2014. This prevents models from learning the full system dynamics due to seasonal differences @Reynders2014. Additionally, thermal systems are rarely fully excited in real-world settings, which would be required to make all dynamics identifiable @Wang2019 @Serasinghe2024. Hence, fitted models tend to be data-rich but information-poor @Serasinghe2024. Key input variables are zone and outdoor temperature, solar radiation and internal gains (e.g. heating power) @Wang2019. Especially the internal gains are often not well described in real-world data, as they are multifaceted (humans, appliances, etc.) and hard to measure. Nonetheless, they can be approximated by electricity demand or periodic profiles @Wang2019. Wind and humidity are generally not significant @Wang2019. To combat the data deficiency, recent studies have published a framework for standardised and simplified data synthesis @Krug2025 and a dataset of 958 simulated data traces based on two real-world data traces of multi-zone buildings @Raisch2026.

More recently, the use of neural networks (NNs) has entered the realm of building models @Wang2019. Generally speaking, these models tend to outperform RC models but lack physical interpretability and overfit easily when excitation is limited @Wang2019. Efforts have been made to combine the strong prediction capability of NNs with the constraints imposed by physical models by either incorporating a physics-based term into the loss function @Gokhale2022 or running both models in parallel @DiNatale2022. Both methods performed better than purely data-driven NNs, especially on unseen data, and required less training to achieve the same performance @Gokhale2022 @DiNatale2022. Still, NN models are subject to limitations in modelling and require more computation.

Evaluation of model performance is often done via mean errors @Wang2019. Additionally, residuals can be calculated, which should be white noise if the model captures all dynamics in the data @Bacher2011 @Leprince2022. Depending on the use case, these analyses can be done for one-step or multi-step predictions @Wang2019.


= Methodology

== Data
Public data on thermal processes in buildings is sparse. This study is centred on the ThermBuild dataset @Raisch2026 @ThermBuild2026. It combines measurements from two real single-family houses (the TwinHouses, 15 months) with 958 TRNSYS simulations of this house type over three years each, in which the building and its boundary conditions are varied as shown in @tab-grid. Data is reported at a resolution of 15 min. ThermBuild is longer and broader than the data of previous studies (one building over six days in @Bacher2011, 225 houses over two to four months @Leprince2023) and provides controlled variance in building parameters and boundary conditions.

Furthermore, the dataset is multi-zone: every building has five to seven rooms, each with its own air temperature. In fitting, only signals available in a real-world setting are used, namely the room air temperatures as outputs, and the outdoor temperature, the global horizontal irradiance and the heating power as inputs. Internal gains and window openings are only used to assess their influence on model performance (@res-aug). As the heat delivered to each room is not measured directly, the total heat of the underfloor-heating circuit is split between the rooms in proportion to the valve opening times and the difference between supply and room return temperature.

#figure(
  table(
    columns: (auto, 1fr),
    align: left,
    stroke: none,
    inset: (x: 4pt, y: 2.5pt),
    table.hline(stroke: 0.6pt),
    table.header([Parameter], [Values]),
    table.hline(stroke: 0.4pt),
    [Building age class], [1980, 2000, 2020],
    [Thermal mass], [light, medium, heavy],
    [Floor area], [80, 100, 120~% of 140 m²],
    [Ventilation], [natural (482 buildings), mechanical (476)],
    [Solar-protection glazing], [off, on],
    [Location/Climate], [Holzkirchen (DE), Bolzano (IT), Paris (FR), Warsaw (PL), Copenhagen (DK)],
    table.hline(stroke: 0.6pt),
    [Rooms (zones)], [5 (369), 6 (281), 7 (308)],
    [Heat supply], [compact heat pump; heat pump with buffer storage, hot water and solar thermal],
    [Night setback], [off, on],
    [Orientation], [0° to 315° in steps of 45°],
    [Occupancy], [profile per building (gains, windows)],
    [Set point], [21 ± 2.5 °C, bedrooms −2 K, bath +1.5 K],
    table.hline(stroke: 0.6pt),
  ),
  caption: [Parameters varied as a grid (upper) and randomised (lower) in the 958 simulated ThermBuild buildings @Raisch2026.],
  placement: top,
) <tab-grid>

Each series is split into consecutive, non-overlapping windows (@tab-split). Training data is used to fit the models, whereas the two weeks directly after are used for validation, i.e. to select candidate structures and to stop the search (@meth-search). The test windows are used for reporting. Training lengths of 4 weeks (all 960 buildings) and 12 weeks (432 buildings, 24 per age, mass and ventilation class) are used, both ending on the same day, so validation and test windows are the same for both. Additionally, the influence of training length was studied with lengths from 2 to 52 weeks for fixed structures and from 4 to 49 weeks for the search (@res-seasons), settling on 4 and 12 weeks for the larger runs. For a comparison with published models, the public NEST/UMAR data with the split of @DiNatale2022 and the three public example houses of @Leprince2022 are used.

#figure(
  table(
    columns: (auto, auto, auto, 1fr),
    align: left,
    stroke: none,
    inset: (x: 4pt, y: 2.5pt),
    table.hline(stroke: 0.6pt),
    table.header([Window], [Period], [Weeks], [Use]),
    table.hline(stroke: 0.4pt),
    [training], [13 Nov / 18 Sep – 10 Dec], [4 / 12], [parameter fit],
    [validation], [11 – 24 Dec], [2], [selection, stopping],
    [test], [25 Dec – 21 Jan], [4], [reporting],
    [late], [19 Feb – 18 Mar], [4], [reporting],
    [next], [25 Dec – 21 Jan, year 2], [4], [reporting],
    table.hline(stroke: 0.3pt),
    [season refit], [ending 12 Feb / 13 May / \ 12 Aug / 10 Dec], [4 / 12], [refit (@res-seasons)],
    [season test], [from 27 Feb / 27 May / \ 26 Aug / 25 Dec, a year later], [4], [reporting],
    table.hline(stroke: 0.6pt),
  ),
  caption: [Split of the data. Season windows: winter / spring / summer / autumn.],
  placement: top,
) <tab-split>

== Multi-zone RC model and Kalman filter <meth-model>
RC models combine prior physical knowledge with data-driven parameter estimation, a grey-box approach @Li2021. A model is a network of nodes $i$ with a heat capacity $C_i$ and a temperature potential $T_i$. Edges between nodes are thermal resistances $R_(i j)$. Room nodes are observed, further hidden nodes can be used for masses such as walls or floors. The ambient is a node with the temperature $T_a$. Energy enters a node as solar gain $A_(w,i) I_s$, with the effective aperture $A_(w,i)$ and the irradiance $I_s$, or as heating power $Phi_i$:
$ C_i (dif T_i) / (dif t) = sum_(j in cal(N)(i)) (T_j - T_i) / R_(i j) + A_(w,i) I_s + Phi_i, $ <eq-rc>
#cont[with $cal(N)(i)$ as neighbours of node $i$ @Bacher2011. As the real construction is usually unknown and small models are wanted, lumped networks only keep the most prominent thermal paths @Li2021 @Serasinghe2024.]

Stacking @eq-rc for all nodes gives a linear time-invariant (LTI) system with the state $x$ (node temperatures) and the input $u = (T_a, I_s, Phi_1, ..., Phi_Z)$. Following the continuous-time stochastic modelling of @Madsen1995 and @Kristensen2004, a diffusion term accounts for model error and unmodelled inputs. The room temperatures are observed at the sampling times $t_k$ with measurement noise @Bacher2011:
$
  dif x & = (A x + B u) dif t + G dif omega, \
    y_k & = H x(t_k) + e_k, quad e_k tilde.op cal(N)(0, sigma_e^2 I),
$ <eq-sde>
#cont[with $omega$ a standard Wiener process, $G = "diag"(sigma_i)$ and $H$ selecting the room nodes. The simulated data contains no sensor noise, so with the likelihood criterion the fitted $sigma_e$ runs to its lower bound. Both noise terms are kept to stay with the approach of @Madsen1995.]

The inputs are held constant over a sampling step of 15 min. The discrete-time transition and noise covariance matrices follow from matrix exponentials @VanLoan1978. A Kalman filter then gives the one-step predictions, their errors (the innovations $epsilon_k$ with covariance $S_k$) and the filtered states $hat(x)_(k|k)$ @Kalman1960 @Sarkka2013. For speed, the training series is cut into windows of seven days, each preceded by two days of warm-up that are not scored. All windows are filtered as one batch. The PyTorch implementation, with gradients by automatic differentiation, was validated against ctsmTMB @Vetter2025, which implements the methods of CTSM-R @Juhl2016, the R version of the CTSM software used in @Bacher2011 @Leprince2022; parameters and likelihood agree to about $10^(-4)$ on synthetic single-zone and two-zone models.

== Training criteria and process <meth-loss>
The loss scores a model and determines its parameters. It therefore decides what the model is good at and should be as close as possible to the intended use. The CTSM framework estimates all parameters $theta$ by maximum likelihood @Madsen1995 @Kristensen2004. With the innovations of the Kalman filter, the negative log-likelihood is
$ "nll"(theta) = 1 / 2 sum_k (ln det(2 pi S_k) + epsilon_k^top S_k^(-1) epsilon_k), $ <eq-nll>
#cont[which scores one-step (15 min) predictions. For several rooms, $epsilon_k$ is the vector of all room innovations and @eq-nll is their joint likelihood.]

One use of thermal models is MPC, which needs forecasts over many steps. For a multi-step loss, the model is run open-loop on the measured inputs, which gives the forecasts $hat(y)_(t+h|t)$ for the horizons $h = 1, ..., H$. With $"MSE"_h$ as the mean squared $h$-step error over origins and rooms, two criteria following the prediction-error framework of @Ljung1999 are compared: an unweighted and a horizon-weighted one:
$ "kstep" = 1 / H sum_(h=1)^H "MSE"_h, quad "kstep"_w = (sum_(h=1)^H w_h "MSE"_h) / (sum_(h=1)^H w_h), $ <eq-kstep>
#cont[with $w_h = 1 \/ h$ and $H = 96$ (24 h). In this way, every doubling of the horizon has about the same total weight. Within a run, training and validation use the same criterion.]

All losses are minimised with L-BFGS @Liu1989 with gradients from automatic differentiation. Fits stop after 100 iterations in the search and after 200 for fixed structures. Start values come from a daily energy signature of the training window: per room, a least-squares fit of the daily mean heating power on the indoor-outdoor temperature difference and the irradiance gives a conductance to ambient and a solar aperture, which fixed rules spread over the network.

== Structure search <meth-search>
The structure is found by a greedy search over RC networks. It generalises the forward selection of @Bacher2011, which Leprince et al. @Leprince2022 automated for single-zone models. Unlike in @Bacher2011 @Leprince2022, the tree of models is not predefined; instead a set of moves generates the candidates from the current network. This gives the search more flexibility (at a higher computational cost) and handles any number of rooms without changes to the algorithm.

*Start models.* A model starts with one node per room. Every room has its heating input, a solar aperture and a resistance to ambient. In the _independent_ start the rooms are not connected with each other, in the _full_ start every pair of rooms is connected by a resistance.

*Moves.* A forward step applies one of the following moves:
- edge: a new resistance between two unconnected nodes,
- wall: an existing edge is split by a new mass node,
- floor: a new mass node between a room and its heating input,
- solar: solar gain into a hidden node.
A new mass hanging off a single room as a fifth move was rarely chosen (5~% of accepted moves) and therefore dropped. The number of hidden nodes is limited to the number of rooms plus three.

*One step.* All candidates of a step are fitted on the training window, each starting from the parameters of the current model (warm start). The candidate with the smallest loss on the validation weeks is accepted as the new model if it improves the validation loss of the current model by at least 1~%, otherwise the search ends. The accepted candidate is refitted from signature start values, the fit with the lower training loss is kept. For likelihood fits, the literature instead accepts a larger model with a likelihood-ratio (LR) test @Wilks1938 @Bacher2011; this rule is compared in @res-criterion.

*Pruning.* The full start includes resistances which may not be needed, and the cost of the search grows with the number of elements. Two pruning rules were compared. _Greedy backward elimination_ generates candidates by removing one resistance, the removal with the smallest validation loss is accepted as long as the validation loss does not rise. _Parameter-based pruning_ removes all resistances with $R > 1000 "K/kW"$ at once, as long as every node keeps an edge, refits the model once and keeps the pruned model if the validation loss rises by at most 1~%. All runs use the full start with parameter-based pruning after the first fit and after every third accepted forward step.

*Successive halving.* To save compute, the candidates of a step are fitted by a single round of successive halving @Jamieson2016. Every candidate gets 20 L-BFGS iterations, only the best 30~% (at least three) by training loss continue for up to 100 further iterations.

The runs and the settings they share are summarised in Tables #nref(<tab-runs>) and #nref(<tab-alternatives>).

#figure(
  table(
    columns: (auto, auto, 1fr, auto, auto),
    align: left,
    stroke: none,
    inset: (x: 4pt, y: 2.5pt),
    table.hline(stroke: 0.6pt),
    table.header([Run], [Training window], [Unknown inputs], [Buildings], [Section]),
    table.hline(stroke: 0.4pt),
    [4w], [4 weeks, 13 Nov -- 10 Dec], [none], [960], [#nref(<res-search>)--#nref(<res-aug>)],
    [12w], [12 weeks, 18 Sep -- 10 Dec], [none], [432], [#nref(<res-seasons>), #nref(<res-aug>)],
    [12w+],
    [12 weeks, 18 Sep -- 10 Dec],
    [$q^"d"$ + $G^"p"$ moves (@meth-aug), UA / solar prior @eq-prior],
    [432],
    [#nref(<res-aug>)],
    table.hline(stroke: 0.6pt),
  ),
  caption: [Differences of the search runs compared in the Results.],
  placement: top,
  scope: "parent",
) <tab-runs>

#figure(
  table(
    columns: (auto, 1fr, 1.4fr, auto),
    align: left,
    stroke: none,
    inset: (x: 4pt, y: 2.5pt),
    table.hline(stroke: 0.6pt),
    table.header([Choice], [All runs], [Alternatives compared], [Section]),
    table.hline(stroke: 0.4pt),
    [Training criterion], [$"kstep"_w$], [nll, kstep], [#nref(<res-criterion>)],
    [Selection and stopping],
    [validation $"kstep"_w$, gain of at least 1~%],
    [likelihood-ratio test; validation nll; validation kstep],
    [#nref(<res-criterion>)],
    [Start and pruning],
    [full start, parameter-based pruning],
    [independent start; full start with greedy backward elimination],
    [#nref(<res-search>)],
    [Candidate fitting],
    [successive halving (20 iterations, best 30~%)],
    [all candidates to 100 iterations; 10-iteration screen; ranking without fitting],
    [#nref(<res-search>)],
    [Training window], [4 or 12 weeks], [26 to 49 weeks], [#nref(<res-seasons>)],
    [Unknown inputs],
    [none, or $q^"d"$ and $G^"p"$ moves with UA / solar prior (12w+)],
    [$q^"rw"$, $q^"ou"$, $q^"osc"$ states; $G^"d"$; elements after the search; post-hoc ridge / GRU],
    [#nref(<res-aug>)],
    table.hline(stroke: 0.6pt),
  ),
  caption: [Search settings shared by the runs from @tab-runs and the alternatives they were compared with.],
  placement: top,
  scope: "parent",
) <tab-alternatives>


== Unknown-input elements <meth-aug>
External influences such as the behaviour of the inhabitants are one of the main problems of grey-box models, which are restricted to their physical structure and available measurements. Here the corresponding signals (internal gains, airing) are deliberately not used as model inputs. To capture part of their effect, the RC model is extended by elements that need no additional measurement:
- _disturbance states_: an additional heat input to a room that the filter estimates as a random walk ($q^"rw"$), a mean-reverting Ornstein--Uhlenbeck process ($q^"ou"$) or a stochastic oscillator with periods of 24 h and 12 h ($q^"osc"$); the RC model then becomes a latent force model @Alvarez2009 @Hartikainen2010, and the estimator generalises the augmented-state filter of offset-free control @Pannocchia2003;
- _daily heat profile_: a learned daily profile of additional heat per room, $q^"d"_z (t) = sum_(k=1)^2 a_(k z) sin(2 pi k t \/ 24) + b_(k z) cos(2 pi k t \/ 24)$, with $t$ the hour of the day;
- _daily ventilation conductance_: an additional conductance to ambient with a daily profile, $G^"d"_z (t) = G_0 "softplus"(c_(0 z) + f_z (t))$ with $f_z$ a Fourier series as in $q^"d"$, which adds the heat flow $G^"d"_z (t)(T_a - T_z)$ (e.g. airing or ventilation);
- _peak ventilation conductance_ $G^"p"$: as $G^"d"$, but zero outside daily peaks ($c_(0 z)$ fixed).
- _neural element_: one small MLP per house (two hidden layers of 16 tanh units) that maps clock, outdoor temperature and irradiance to an additional heat gain per room, fitted jointly with the RC parameters.

An element is either added to all rooms of a found structure and refitted, or offered to the search as a further move ("add element to room $z$") that competes with the physical moves under the same criterion.

To keep the elements from absorbing physical effects such as envelope losses and solar gains, a weak prior on the steady-state conductance $"UA"(theta)$ of the network can be added to the loss,
$ lambda ((ln "UA"(theta) - ln "UA"_"ref") / sigma)^2, quad sigma = 0.7, quad lambda = 0.02 " K"^2, $ <eq-prior>
#cont[where $"UA"_"ref"$ is the conductance of the energy signature (@meth-loss) fitted to the whole house. In addition, the solar aperture of every node is bounded to 3 m².]

In a different approach, a second model corrects the forecasts of a fitted RC model. It is trained per building on the $h$-step errors of the RC model and predicts them from the recent errors and the time of day; its prediction is subtracted from the forecast. Two correctors are compared:
- ridge regression on the latest innovation, its means over 1 to 4 h and harmonics of the time of day, and
- a gated recurrent unit (GRU) network (1 layer, 16 units) over the last 4 h of the errors of all rooms at the four evaluation horizons of @meth-eval.
Both are tuned on the validation weeks and refitted on training and validation data.

== Evaluation protocol <meth-eval>
Forecasts are evaluated on the test windows of @tab-split by the root mean squared error of the $h$-step forecast, $"RMSE"_h$, at 15 min, 1 h, 6 h and 24 h, with a forecast origin at every time step, and by $"kstep"_w$ @eq-kstep. The score of a building is the mean of the room RMSEs and absolute errors are reported as medians over buildings. Two methods are compared on the same buildings by the relative RMSE, the per-building ratio of the RMSE of a model to that of a reference, values below one indicating better performance. The median ratio is reported with a bootstrap 95~% confidence interval (CI).

Errors are reported separately for buildings with natural and mechanical ventilation (written natural / mechanical) if the two groups differ, as a pooled median would describe neither correctly. The 24 h RMSE is mostly used to indicate long horizon performance. Additionally, the 15 min RMSE is used for comparability to other studies.

Besides the test window, the late window shows the effect of the season drifting away from the training data and the next window the transfer to the following winter. The transfer between seasons is studied separately by refitting a final structure on 4 weeks of each season and scoring it on a test window in every season (@res-seasons).

The simulated buildings log signals that a real building does not have: the internal gains per room and the window airing. Two oracle analyses use them to locate the remaining forecast error. In error regression, the $h$-step forecast error of each room is regressed (ordinary least squares with a constant) on the mean of a signal group over the forecast horizon: window airing, internal gains, or the weather inputs ($T_a - T$, irradiance, wind). $R^2$ is the share of the error variance that a linear function of the group explains. Groups are fitted separately and overlap, so their shares do not add up. For the oracle refit, a fixed structure is refitted with a logged signal as an additional input: the true signal, or its mean hour-of-day profile from the training weeks. The first bounds what knowing the signal could gain, the second what a fixed daily schedule could gain. The weather inputs are exact in this setup, so error that follows the weather does not point to a missing input but to a wrong model response to a known input. The oracle signals are not available in real buildings; the analyses only locate error sources and bound what the elements of @meth-aug can reach.


= Results

== Training criterion <res-criterion>
The search criterion is perhaps the most important decision influencing the fitting. Given the goal to achieve low errors for horizons up to 24 h without much degradation on short horizons, the three loss functions of @meth-loss were compared. A fixed single-zone and a fixed multi-zone model were fitted to 90 simulated buildings on a 4-week window. @fig-kstep-horizon shows the performance of the criteria compared to the ultimately chosen weighted $"kstep"_w$ for horizons of 15 min, 1 h, 6 h and 24 h. As expected, the nll criterion produces the best results for short horizons, as only those are considered in the loss, and gets worse for horizons longer than an hour. Compared to kstep, $"kstep"_w$ performs equally at longer horizons and considerably better at short horizons. It manages to keep most of the short-horizon accuracy of nll, showing that the models can be fitted both to fast effects and longer lasting influences. Arguably the latter are more valuable and more stable when it comes to applying models to the real world.

#fig(
  "f03_kstep_horizon",
  [Median RMSE and 25--75~% range of fixed models trained with nll and kstep, relative to the same model trained with $"kstep"_w$ on the same building, over the forecast horizon; 90 simulated buildings, 4 training weeks, test window. (a) Single-zone 2R2C, scored on the house-mean temperature; (b) one node per room (5--7), all rooms coupled, scored on the rooms.],
) <fig-kstep-horizon> // run 22k block A

In the searches, the criteria showed similar differences as in @fig-kstep-horizon. Nonetheless, an improvement of $"kstep"_w$ did not always correspond to improvements over all horizons. In 10~% of the trees, the search ended with a higher 24 h error than its start model. Interestingly, nll with the LR test for selection produced larger models, without a significant increase in performance compared to nll on validation. Perhaps this looks different when using data with measurement noise.

$"kstep"_w$ is therefore used to train and select all models of the following sections: it trades a little short-horizon accuracy for day-ahead accuracy. @res-aug shows that short horizons can be recovered post-hoc.

== Search and structures <res-search>
Using grey-box models carries the promise of embedding and discovering physical structures in the model. The three main runs (4w, 12w and 12w+) cover the full dataset or an equally spread subset, hence allowing an analysis of how models are formed and how consistent they are (@tab-runs). @tab-levels reports achieved error levels for different horizon lengths. The most prominent finding is the influence of ventilation type. Models for buildings with mechanical ventilation achieve lower errors than those for natural ventilation, showing a clear split in error distributions (e.g. @fig-complexity_vs_error). Natural ventilation in the ThermBuild dataset is simulated as discrete window openings by modelled occupants, a process which does not translate well to RC networks.

#figure(
  table(
    columns: (auto, auto, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, right, right, right, right, right, right),
    stroke: none,
    inset: (x: 3pt, y: 2.5pt),
    table.hline(stroke: 0.6pt),
    table.header(
      table.cell(rowspan: 2, align: left + bottom)[Run],
      table.cell(rowspan: 2, align: right + bottom)[$n$],
      table.cell(colspan: 5, align: center)[RMSE (K)],
      [15 min], [1 h], [6 h], [24 h], [$sqrt("kstep"_w)$],
    ),
    table.hline(stroke: 0.4pt),
    table.cell(colspan: 7)[_Mechanical ventilation_],
    [4w, all], [478], [0.079], [0.193], [0.330], [0.358], [0.287],
    [4w], [216], [0.079], [0.196], [0.329], [0.356], [0.291],
    [12w], [216], best[0.067], best[0.177], [0.328], [0.362], [0.286],
    [12w+], [216], [0.068], best[0.177], best[0.304], best[0.330], best[0.266],
    table.hline(stroke: 0.4pt),
    table.cell(colspan: 7)[_Natural ventilation_],
    [4w, all], [482], [0.561], [0.902], [1.01], [1.02], [0.973],
    [4w], [216], [0.527], [0.850], [0.939], [0.956], [0.901],
    [12w], [216], best[0.496], [0.824], [0.943], [0.960], [0.879],
    [12w+], [216], [0.497], best[0.817], best[0.918], best[0.927], best[0.860],
    table.hline(stroke: 0.6pt),
  ),
  caption: [Test RMSE of the search runs (@tab-runs), median over buildings. "4w, all": all 960 buildings; other rows: the 432 buildings of 12w and 12w+. Shaded: lowest of these three per column.],
  placement: top,
) <tab-levels>

#fig(
  "f06_complexity_vs_error",
  wide: true,
  [24 h test RMSE over the number of parameters, by ventilation type and room count, run 4w; right: distribution per ventilation type. One tree above 2.6 K is not shown.],
) <fig-complexity_vs_error> // runs 12 + 13, all trees

The search reduces the 24 h RMSE to 0.96 / 0.80 of the start model, while half of the gain is already achieved after the first two steps and 90~% after four (@fig-structure_discovery). The median tree length is 4 / 8 steps and not driven by room count. It appears that the start model (fully connected with parameter-based pruning) is already well suited for multi-zone buildings. The search only discovers new elements of smaller influence, although an improvement is apparent. If the data used for fitting includes harder-to-explain effects, like natural ventilation, trees stop earlier and end about three times worse, as the RC model cannot explain the most dominant element in the error. @fig-complexity_vs_error shows the spread of model error over the number of parameters used, a proxy for model size and complexity. As the error is only weakly correlated with the number of parameters (ρ = +0.11 / +0.18) and lies within narrow bands (per ventilation type), this indicates that the algorithm fits the model up to a certain error, independent of the required model size. Within a ventilation type, night setback leads to 1.5--1.8 times longer trees (ρ = +0.41 / +0.38). The nightly setback acts as a step input, exciting the model and showing more dynamics. Older buildings add more envelope and ambient elements (ρ = +0.25--0.35).

#fig(
  "f04_structure_discovery",
  [Structure search from 4w. (a) Move accepted at forward step $k$ with the number of trees still searching. (b) Test RMSE relative to the start model ($k = 0$) along the search path at 24 h and 15 min, median over the trees still searching.],
) <fig-structure_discovery> // runs 12 + 13, all trees

Although many building parameters were varied, every simulated building is based on one of the two real houses. If the search discovered physical structure, the structures found for different buildings should be similar. However, the search is sensitive to small changes in the data and hence unstable in discovering real physical structures. Often multiple candidates are near ties in selection. @fig-two_lengths shows this with two discovered models for the same building, which match in accuracy and size but not in structure. However, one finding on physicality can be reported. The floor move is the first accepted move in 70~% of the trees and 95~% of models have at least one floor node (@fig-structure_discovery). This corresponds well with the buildings using underfloor heating, a heating method which is rather slow and uses the thermal mass of the floor. Adding this thermal mass to the models and letting heat flow through it is the biggest driver of model performance.

#fig(
  "f13_two_lengths",
  wide: true,
  [Discovered structures of one building (ThermBuild Use0397, 5 rooms, mechanical ventilation) from 4w and 12w.],
) <fig-two_lengths> // run 23 w12_plain vs run 12 / 13 fin_*

In the development of the search algorithm, several settings were tried. The fitting in each step was limited to 100 iterations, as they picked the same winner as 300 iterations in 70~% of the steps, and otherwise the picked candidate was only 0.9~% worse. In general, settings were chosen such that compute is reduced as much as possible without impacting performance (@tab-ablation). Successive halving and parameter-based pruning both reduce the required compute per step, whereas the full start reduces the overall tree length. All three reach about the same 24 h RMSE as their alternative. Preliminary ranking of candidates based on previous errors, structure and steps was tried to reduce the number of candidates per round, but showed too much regret (a worse candidate picked) at the settings tried. The refit of a found candidate from signature start values is kept in about 15~% of the steps, showing that initialisation matters in fitting and warm-starting the models is not always the best approach.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, left, right, right, right),
    stroke: none,
    inset: (x: 3pt, y: 2.5pt),
    table.hline(stroke: 0.6pt),
    table.header([Chosen], [Alternative], [24 h RMSE], [Steps], [Cost]),
    table.hline(stroke: 0.4pt),
    [Successive halving], [all candidates fitted], [0.99], [10 / 9], [2.4],
    [Full start], [independent start], [1.02], [15 / 9], [1.5],
    [Parameter-based pruning], [greedy elimination], [0.97], [10 / 8], [1.4],
    table.hline(stroke: 0.6pt),
  ),
  caption: [Design choices of the search compared with an alternative in full 4w searches on the same 18 buildings. 24 h test RMSE and cost (L-BFGS iterations) as ratio alternative / chosen; steps: tree length (alt. / chosen).],
  placement: top,
) <tab-ablation>

== Training data and seasons <res-seasons>

When generating building models, one of the biggest problems is the lack of data. Often only short periods of data are available. Secondly, the compute grows with the length of the training window. The ThermBuild dataset offers the luxury of up to three years of data. As a first step, three small fixed structures were fitted to 12 buildings on 2 to 52 weeks of data. More data did not lower the error and no consistent trend could be seen. In the next step, searches were performed on 4 to 49 weeks (24 buildings), all reaching about the same 24 h error. Longer windows give larger trees that perform better only at short horizons. Following this analysis, 4 weeks were picked for the initial run on the full dataset. The second run uses 12 weeks, and thereby allows a more in-depth analysis of the training window's influence.

@fig-final_protocol shows a comparison between the 4w and 12w runs on three different test windows (together with the augmented run 12w+, @res-aug). In mechanically ventilated buildings, the advantage of the 12w trees shrinks with the horizon, from 13~% at 15 min to none at 6 h and a 3--4~% loss at 24 h (dashed lines in (a) and (c)). Across the board, a big improvement can be seen for the late test window (late February instead of late December). This motivates looking not only at the length of training data, but also at where the training window sits in time: the seasonality. While the length does not matter if the test period sits roughly in the same season, either directly after the training data or one year later, it has significant influence if the test is shifted by eight weeks. As mentioned in @lit, training data must excite the dynamics a model is to reproduce. In buildings, this excitation depends on the season, above all on whether the heating runs.

#fig(
  "f12_final_protocol",
  wide: true,
  [Test RMSE of 12w and of 12w+ ($q^"d"$ + $G^"p"$ moves, UA / solar prior), relative to 4w on the same building, by horizon and test window (@tab-split). 432 simulated buildings, 216 per ventilation type; median and bootstrap 95~% CI.],
) <fig-final_protocol> // runs/20261202_064521_25k_w12_432 (runs 23 + 26), scripts/analyse_23_final.py

To better understand the influence of seasons, the structures found in 4w and 12w were refitted on 4 or 12 weeks of each season (see @tab-split). These models were then tested on all four seasons. @fig-season_matrix shows the mechanically ventilated buildings. The naturally ventilated ones show the same pattern on top of a higher error floor from window airing, which no training window can remove (@res-aug). The change from 4 or 12 weeks to one year (@fig-season_matrix (a), (c)) is noticeable, but not proportional to the added compute. The difference between (b) and (c) indicates the share of improvement carried by a better model from the search, as opposed to only refitting the found model. Similarly, the superior performance of the autumn model on the diagonal can be attributed to the model structure originating from autumn data. The four test seasons fall into two groups by heating regime (@tab-heating): winter and autumn, with the heating on 62--80~% of the time, and spring and summer, with 10~%. Models trained in winter or autumn work on the winter and autumn tests (0.34--0.58 K) and fail on spring and summer (1.04--1.37 K). Models trained in summer do the opposite (0.68--0.70 K vs 2.0--3.2 K). Training in spring, the only four weeks with both regimes, generalises best across all seasons (0.50--0.67 K). Good season-independent model performance corresponds with a heating share of roughly 40--55~%, i.e. with windows that contain both regimes. Neither higher nor lower shares generalise as well. Also, it can be seen that the 4w models refitted with 12 weeks of data perform better across seasons than their 4 week counterparts (17~% lower error outside the training season, median) even if the heating share is the same, while the in-season performance stays on par. Refitted on a full year, the models reach the same or better performance than the in-season results.

#fig(
  "f07e_season_matrix_mech",
  [Median 24 h test RMSE of fixed structures, refitted on data of one season and tested in every season 54 weeks after the training window ends (windows in @tab-split). (a) 4w structures refitted on 4 weeks and one year; (b) 4w structures refitted on 12 weeks; (c) 12w structures refitted on 12 weeks and one year. 108 mechanically ventilated simulated buildings, trained with $"kstep"_w$.],
  wide: true,
) <fig-season_matrix> // runs/20261202_065537_25k_season_struct, scripts/figures_report.py f07e (owner 2026-12-03: mechanical in the text, natural f07f in the appendix; f07d pooled, f07c relative: fallbacks)

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, right, right, right),
    stroke: none,
    inset: (x: 4pt, y: 2pt),
    table.hline(stroke: 0.6pt),
    table.header([Season], [4 week refit], [12 week refit], [season test]),
    table.hline(stroke: 0.4pt),
    [winter], [77~%], [76~%], [62~%],
    [spring], [40~%], [50~%], [10~%],
    [summer], [0~%], [1~%], [10~%],
    [autumn], [71~%], [54~%], [80~%],
    table.hline(stroke: 0.6pt),
  ),
  caption: [Share of time with the heating on (heat input above 50 W) in the season windows of @fig-season_matrix (@tab-split). Median over the 216 buildings.],
  placement: top,
) <tab-heating> // runs/20261202_191506_25k_heating, scripts/analyse_25k_heating.py

In conclusion, the data in the training window is more important than the amount of data. It should cover all operating regimes the model must perform in, above all periods with and without heating. Using longer training windows in the search improves performance slightly. Refitting a final model on a longer window does bring noticeable gains at a fraction of the search cost.

== Remaining error, unknown inputs and augmentation <res-aug>

Looking at where models fail and how that correlates with conditions helps to better understand the models and iterate on them. Residuals can give clues to periodic effects, which often occur in time-series prediction. Following @Bacher2011 @Leprince2022, @fig-residual_whiteness shows the autocorrelation and the cumulated periodogram of the forecast errors of the plain models at 15 min (the one-step residuals) and at 24 h. The residuals clearly leave the 95~% white noise bounds in all cases, which is expected given the multi-step criterion and the unmeasured influences in the data. However, the autocorrelation recurs at 24 h and 48 h (24 h error: 0.16 / 0.35 at a lag of one day). This recurrence points to effects with a daily rhythm that the inputs do not explain, which could be linked to daily cycles of occupancy profiles and heating. The 24 h error in particular shows a slow drift: its cumulated periodogram rises steeply at low frequencies, and in mechanically ventilated buildings half of its variance lies at periods longer than a day.

#fig(
  "f16b_residual_whiteness",
  [Autocorrelation (left) and cumulated periodogram (right) of the forecast errors of the plain models at 15 min and 24 h, 95~% bounds for white noise in grey. 24 buildings of 4w (12 per ventilation type), test window.],
) <fig-residual_whiteness> // runs/20261214_085815_28_residuals, scripts/figures_report.py f16b

The simulated buildings log signals for window airing and internal gains, which the models never see as inputs. Error regression and oracle refits (@meth-eval) use them on 24 buildings of the 4w run (12 per ventilation type), refitting the found structures on their training weeks. @fig-error_shares shows the error regression by forecast horizon. In naturally ventilated buildings, window airing explains most of the error ($R^2$ 0.35 at 15 min, 0.69 at 1 h, 0.07 at 24 h), which supports the influence of the ventilation type found in the search (@res-search). The share peaks at 1 h. In mechanically ventilated buildings, internal gains explain most of the short-term error ($R^2$ 0.31 at 15 min, 0.35 at 1 h), while the weather share grows with the horizon and passes the gains at 24 h (0.15). At 24 h, however, no group explains more than 0.15, so most of the long-horizon error follows none of the logged signals. Since the weather inputs are exact, error that follows them is a response to the weather that the model gets wrong. In mechanically ventilated buildings, this error grows by 0.02--0.07 K per K of outdoor temperature, but with a sign that differs between the rooms of a building, so it does not point to too little or too much heat loss overall.

#fig(
  "f15b_error_signals",
  [Share of the variance in the $h$-step forecast error explained by true window airing, internal gains and weather inputs. The weather bar is the group fitted jointly, split in proportion to the $R^2$ of each signal alone. Median over buildings (12 per ventilation type), refitted 4w structures, test window.],
) <fig-error_shares> // runs/20261123_084017_25g_error_shares_test, scripts/figures_report.py f15b

With the true signals as additional inputs, the 24 h RMSE drops to 0.71 / 0.74 of the plain refit (see first section in @tab-aug). Fixed hour-of-day profiles from the training weeks only achieve 0.97 / 0.93. Window airing and occupancy are irregular, so a fixed daily schedule captures little of them. All in all, the analysis confirms the influence of human behaviour (window airing and occupancy) on model performance. Furthermore, the model's response to the weather inputs leaves room for improvement.

Black-box or machine learning (ML)-inspired approaches have become more popular and can outperform RC models @DiNatale2022 @Gokhale2022. This motivates adding data-driven elements to the RC models to compensate for the dynamics that the model does not pick up. Based on the residual analysis and the error sources, multiple approaches were compared that work on the drift and the periodic errors (see @meth-aug). The main results are given in @tab-aug. The approaches augment the models in three different ways:
- refitting models from the plain search with augmentation elements added to each zone (after),
- offering augmentation elements as moves in the search (search) and
- applying post-hoc error correction (post-hoc).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right),
    stroke: none,
    inset: (x: 3pt, y: 2pt),
    table.hline(stroke: 0.6pt),
    table.header(
      table.cell(rowspan: 2, align: bottom)[Approach],
      table.cell(rowspan: 2, align: bottom)[When],
      table.cell(colspan: 2)[15 min],
      table.cell(colspan: 2)[24 h],
      [nat.],
      [mech.],
      [nat.],
      [mech.],
    ),
    table.hline(stroke: 0.4pt),
    [true window + gains], [oracle], heat(0.75), heat(0.83), heat(0.71), heat(0.74),
    [their daily profiles], [oracle], heat(1.00), heat(1.03), heat(0.97), heat(0.93),
    table.hline(stroke: 0.3pt),
    [rw + osc states], [after], heat(1.00), heat(0.91), heat(0.98), heat(0.88),
    [$q^"d"$], [after], heat(1.00), heat(0.93), heat(0.97), heat(0.83),
    [$G^"d"$], [after], heat(1.00), heat(0.92), heat(0.97), heat(0.86),
    [$G^"p"$], [after], heat(0.99), heat(0.97), heat(0.98), heat(0.92),
    [neural element (MLP)], [after], heat(1.01), heat(0.98), heat(1.01), heat(0.95),
    table.hline(stroke: 0.3pt),
    [$q^"d"$ + $G^"d"$], [after], heat(0.99), heat(0.89), heat(0.95), heat(0.82),
    [$q^"d"$ + $G^"p"$], [after], heat(0.99), heat(0.91), heat(0.97), heat(0.84),
    [rw + osc + $q^"d"$], [after], heat(0.99), heat(0.93), heat(0.94, b: true), heat(0.81),
    [rw + osc + $G^"d"$], [after], heat(1.00), heat(0.90), heat(0.96), heat(0.83),
    [rw + osc + $q^"d"$ + $G^"d"$], [after], heat(1.00), heat(0.90), heat(0.94, b: true), heat(0.80, b: true),
    [$q^"d"$ + $G^"d"$ + prior], [after], heat(0.99), heat(0.97), heat(0.96), heat(0.83),
    table.hline(stroke: 0.3pt),
    [all five elements], [search], heat(0.99), heat(0.86), heat(0.94, b: true), heat(0.80, b: true),
    [$q^"d"$ + $G^"d"$], [search], heat(0.99), heat(0.92), heat(0.96), heat(0.81),
    [$q^"d"$ + $G^"p"$], [search], heat(0.99), heat(0.97), heat(0.97), heat(0.80, b: true),
    [$q^"d"$ + $G^"p"$ + prior], [search], heat(0.91), heat(0.80), heat(0.95), heat(0.84),
    table.hline(stroke: 0.3pt),
    [ridge corrector], [post-hoc], heat(0.83), heat(0.66), heat(0.98), heat(0.94),
    [GRU corrector], [post-hoc], heat(0.77, b: true), heat(0.65, b: true), heat(0.98), heat(0.96),
    table.hline(stroke: 0.6pt),
  ),
  caption: [Test RMSE of augmented models relative to the plain model. Median over 24 buildings from run 4w (12 per ventilation type) on the test window. Oracle: true signals or their daily profiles as inputs (@meth-eval). Elements are added to all rooms of the plain structure and refitted (after), or offered to the search as moves (search). Post-hoc: error correctors on the plain model (@meth-aug). Bold: best per column.],
  placement: top,
) <tab-aug> // runs/20261203_190934_25l_aug_compare, scripts/analyse_25l_aug_compare.py (refits after the search: run 28 grid)

Overall, the augmentations bring the most benefit in mechanically ventilated buildings and at long horizons. The second section of @tab-aug shows the performance of individual elements, improving performance by up to 9~% at 15 min (states) and 17~% at 24 h ($q^"d"$), more than the hour-of-day profiles of the true signals could, perhaps because the profile is part of the model and the physical parameters are re-estimated with it, instead of subtracting a daily curve. The neural element (a multilayer perceptron, MLP) brings the least (at most 5~%) and was therefore not pursued further.

Heat and conductance profiles perform best at 24 h, while the states prevail at 15 min, although the differences are small. Of the single states, the random walk (rw) carries most of the gain, osc adds less, but together they work better than either alone. The Ornstein--Uhlenbeck (ou) state fits to a relatively fast time constant (median 1 h) and brings no improvement. Combining elements brings an improvement of another 3~%, a combination of states and profiles appears to be best. The residuals confirm this: in mechanically ventilated buildings, augmentation (states + $q^"d"$ + $G^"d"$) more than halves the autocorrelation of the 24 h error at a lag of one day (0.35 to 0.15). Still, they are far from white, showing that a slow drift remains. // runs/20261215_122136_28_residuals_aug

Including the augmentations in the search brings some improvement at 15 min, while the long horizon stays the same (fourth section in @tab-aug). Here, offering all five options (where profiles are picked most often) gives about the same accuracy as only offering the profiles, at twice the cost. Including the prior decreases performance slightly at 24 h, but improves it at 15 min when used in the search. Moreover, the model is more realistic this way (plain refit + prior: UA 26 → 128 W/K, solar aperture 75 → 10 m², accuracy within 2~%).

Using error correctors in addition to the model pays off at short horizons, especially the GRU, a common method for time-series forecasting (see last section of @tab-aug). In mechanically ventilated buildings they even outperform the oracle runs at 15 min, as they use the latest forecast errors, which the oracle refit does not.

Following the results on augmentation elements, a final larger run combining the 12-week window with $q^"d"$ + $G^"p"$ moves and the prior was conducted (12w+). As seen in @tab-levels and @fig-final_protocol, this gives the lowest long-horizon errors of all runs over all test windows and on-par performance at shorter horizons. The element $q^"d"$ is used in 91--99~% of the trees, $G^"p"$ in 50--72~%. Without additional sensors, the elements recover a large part of the daily error in mechanically ventilated buildings; window airing remains the main gap in naturally ventilated ones.


== Comparison with published models <res-baselines>
As mentioned in @lit, studies on thermal building models are hard to compare, as they use different and often incompatible datasets. Hence, results frequently lack context or a baseline. To close this gap, the proposed approach is compared with the model ladder of @Bacher2011 on the ThermBuild data and on the example houses of @Leprince2022, and with the PCNN of @DiNatale2022 on its data.

The search proposed in this report differs from the ladder used by @Bacher2011 in its degrees of freedom and in how much physics is built in. Naturally, a model selected with the LR test performs worse at 24 h than one selected by $"kstep"_w$. LR tends to select bigger models. Averaging the room forecasts of a multi-zone model gives a slightly worse house-mean forecast than training on the house mean directly. However, if temperatures per room are required, multi-zone models outperform the mean-temperature alternatives. Hence, multi-zone search allows per-room forecasts, but does not necessarily improve a house forecast.

A comparison between the ladder of @Bacher2011 and the search on the three public example houses of @Leprince2022 can be seen in @tab-leprince (real homes, one room temperature, heat input from the boiler set-point, 6--10 weeks in Nov 2021 -- Jan 2022). The last 14 days are used as test window, the 7 days before for validation and the rest (23 / 51 / 51 days) for training.

The sample is small, but it is in line with the findings on criterion, model size and augmentation. With the same criterion, the ladder is better at 24 h; at 15 min and with the LR test, both perform similarly. Partly, this can be explained by the search not offering the hidden node move (which did not pay off for ThermBuild) and the ladder fitting for more iterations. Still, it seems that the limited set from the ladder is sufficient and restricting the search to this helps the discovery process. The advantage of the search is that no sequence of models has to be handcrafted, which matters more for multi-zone models, where the number of possible structures grows quickly.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    stroke: none,
    inset: (x: 3pt, y: 2pt),
    table.hline(stroke: 0.6pt),
    table.header(
      table.cell(rowspan: 2, align: bottom)[Approach],
      table.cell(colspan: 2)[House 1],
      table.cell(colspan: 2)[House 2],
      table.cell(colspan: 2)[House 3],
      [15 min], [24 h], [15 min], [24 h], [15 min], [24 h],
    ),
    table.hline(stroke: 0.4pt),
    [1R1C, nll], [0.309], [5.21], [0.129], [0.90], [0.117], [2.30],
    [ladder + LR test], [*0.258*], [1.77], [0.136], [0.70], [*0.095*], [0.87],
    [ladder + $"kstep"_w$], [0.272], [1.61], [*0.128*], [*0.66*], [0.099], [*0.49*],
    [search], [0.270], [1.79], [*0.128*], [0.67], [0.102], [0.78],
    [search + $q^"d"$ + $G^"d"$], [0.261], [*1.54*], [*0.128*], [*0.66*], [0.131], [1.05],
    table.hline(stroke: 0.6pt),
  ),
  caption: [Comparison of test RMSE (K) on the three single-zone public example houses of @Leprince2022 for different model generation approaches.],
  placement: top,
) <tab-leprince> // runs/20261214_085141_29_leprince, scripts/explore_29_leprince.py

Di Natale et al. @DiNatale2022 provide data for a two-zone building, while using a physically consistent neural network (PCNN) for modelling. @fig-natale compares their results with two models the search produced for their data, one for only one zone and one using both zones and augmentation elements. Firstly, it can be seen that their RC baseline does not provide a fair comparison, as it is trained on one-step errors only and is fairly small. Secondly, both search models outperform the PCNNs at every horizon length, while using orders of magnitude fewer parameters. Hence, RC models, if fitted and selected properly, can perform as well as or better than more modern ML approaches.

#fig(
  "f10_nest",
  [Comparison of the search with @DiNatale2022 on NEST/UMAR bedroom 274 using the same data split and validation; mean absolute error (MAE) over the forecast horizon, as reported in @DiNatale2022.],
) <fig-natale> // run 15_nest_full


= Discussion
The aim of this research was to extend known automated RC model generation approaches, and to analyse more extensively which factors in the data and methodology affect model performance. The fitting criterion has a strong impact on model performance: $"kstep"_w$ achieves a good compromise between short- and long-term predictions. Defining this criterion is crucial for finding a model suited to the problem at hand, as the comparison with @DiNatale2022 has shown.

The new multi-zone search works well where per-room forecasts are needed. Compared to the ladder introduced by @Bacher2011, it performs slightly worse for single zones, but requires less manual design in the process.

The season, and with it the excitation of the system, was directly linked to model performance. This motivates capturing data over a full cycle of seasons or in transitional seasons such as spring. Refitting found models with more or other data can already improve the performance noticeably while keeping training costs low. Remaining errors in the models were linked to specific signal traces in the data, like human behaviour or weather.

The residuals of the found models are not white noise, which can partly be explained by the multi-step criterion and certain signals that could not be captured. However, periodic errors in particular can be captured by augmenting the models; short-term effects are captured well with error correctors. In the search, augmentation elements absorb physical effects previously covered by RC elements. Using a prior restricts this and only drops accuracy slightly. The biggest source of error, natural ventilation, could not be captured by any element. Discrete and random human action remains hard to include in models.

The dataset central to this study is mostly simulation-based, however it was shown that models generated for other datasets show similar effects and can compete with the models of the respective studies. The floor move is specific to the underfloor heating of the ThermBuild dataset; other heating systems and heating signals might require an adaptation of the method. Also, the per-room heat input for this dataset was calculated from total heating, valves and temperature differences, which is only an approximation of the true heat input.

It could not be shown that the search discovers structures that can be linked to physical structure directly, like adjacent walls. The structure of the generated models appears to be mostly dependent on small factors in the data, often multiple options rank similarly in validation which makes the structure discovery unstable. Also, the fitted UA and solar aperture do not match the expected values, although this can be influenced with a prior. Overall, the spread of results is quite large in accuracy, tree length and complexity. Spending more compute per building might reduce this spread if the models converge. Also, trials with less complex data and buildings might be interesting when it comes to structure discovery.

Computationally, the search is more expensive than the ladder of @Bacher2011, at 0.7 h on one core for the 4w trees; more training data increases this significantly and especially long trees use a lot of compute. However, compared to ML approaches, fast inference and the option of refitting make a case for RC models.

= Conclusion
This report shows that automated multi-zone search with the $"kstep"_w$ criterion works on all 960 buildings of the dataset without manual steps. The final setup (12w+: 12 training weeks, $q^"d"$ + $G^"p"$ moves and the prior) achieves a median one-step (15 min) RMSE of 0.07 K and a 24 h RMSE of 0.33 K in mechanically ventilated buildings. It shows that producing thermal building models at scale is feasible.

On this dataset, accuracy is mostly influenced by ventilation type and therefore human behaviour. Likewise, model size and structure vary with small changes in the data. Therefore, no canonical structures or clear connection between model and physical building apart from underfloor heating could be identified. However, accuracy is reproducible and remaining errors can be linked to specific signals from the data. The selection of training data is also highly influential, especially if a model is to function throughout a year. A variety of system excitations is more important than data length. Computational costs stay lower than for competing ML approaches, but scale with model size. Using less data in search and refitting found models afterwards shows promising results if tuned correctly.

Considerable parts of the error stem from signals an RC model cannot reproduce; augmenting the models with data-driven elements improves performance. Daily elements in the search can improve model performance by up to 20~% at 24 h, while post-hoc error correctors improve 15 min error by up to 35~%.

Multi-zone RC models and the automatic fitting thereof can be recommended as an approach for generating comparatively cheap, but still accurate building models. Tuning the data and the search criterion to the problem at hand is of central importance for model performance. Additionally, augmenting RC models is a good way to improve model performance in the regime of unknown influences: states and daily profiles for longer horizons and post-hoc error correctors like GRU for short horizon performance.

Future studies could move from this broad view of a large dataset to a closer look at single trees and explore what happens with longer training and iteration. As this study limited the search due to computational restrictions, physicality and structure of models could emerge for larger and more complex models. Likewise, further exploring how data can be shaped in a way most efficient for training while still covering all seasons could be a promising direction. Further investigation into augmentation and especially the balance between physicality and performance could point towards better ways to capture remaining residuals.

#heading(numbering: none)[Code availability]
The code is available at #link("https://github.com/martinmnstr/RI_thermal_model_fitting")[`github.com/martinmnstr/RI_thermal_model_fitting`].

#heading(numbering: none)[Use of AI tools]
To produce this work, AI services from Anthropic were used for implementing code, orchestrating training runs, drawing figures, analysing results, and reviewing and proposing text. Outputs were reviewed and corrected.

// References and Appendix unnumbered, as in the template (the template styles the bibliography).
#bibliography("refs.bib")
