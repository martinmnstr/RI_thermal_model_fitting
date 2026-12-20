# %% [markdown]
# Report of scripts/explore_22_absorb.py (notes/22_augment_deep_dive.md): tables and
# figures in <run>/analysis/. Medians over buildings of per-building room means.
#   people  = R^2 of the fast part (flow minus centred 24 h mean) of an element heat flow
#             on the oracle ihs + win * (Ta - T)
#   phys    = same on the real-life regressors Ta - T, Ps, Ph (what physics could explain)
#   corr_*  = correlation with the oracle (house level: summed over rooms)
# Physics: steady-state UA and capacity relative to the plain refit of the same source.

# %%
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from explore_10_residuals import md  # noqa: E402

ORDER = ["base", "four", "cond", "four_cond", "four_condp", "four_cond_frz", "four_cond_l2a",
         "four_cond_l2b", "xw_sol", "xw_inf", "xw_all", "pg", "pg_xw", "pg_xw_fc", "ig", "ig_four", "ig_fc",
         "ig_sol_fc", "ig_all_fc", "rw_osc", "rw_osc_frz", "rw_osc_cond", "ou_osc", "rh_tset"]  # fmt: skip
E17_ONLY = {"four_condp", "four_cond_frz", "four_cond_l2a", "four_cond_l2b", "rw_osc_frz"}


def load(run: Path) -> list[dict]:
    out = []
    for f in sorted((run / "cache").glob("*.json")):
        x = json.loads(f.read_text())
        if "error" not in x:
            out.append(x)
    return out


def keep(x: dict) -> bool:
    """e12 fits for the run-12 variants, e17 only for the variants it adds (and its base,
    kept for the physics reference of those)."""
    return x["src"] in ("ideas", "tree") or (x["src"] == "e12") != (x["variant"] in E17_ONLY)


def tables(recs: list[dict]) -> dict[str, pd.DataFrame]:
    bld = lambda x: (x["src"], x["building"])  # noqa: E731
    base = {bld(x): x for x in recs if x["variant"] in ("base", "12:plain")}
    rows, prow, erow = [], [], []
    for x in recs:
        if not keep(x):
            continue
        v, vent = x["variant"], x["vent"]
        b = base.get(("e17" if x["src"] == "ideas" else x["src"], x["building"]))
        for win in ("train", "test"):
            fl = x["flows"][win]
            allr = pd.DataFrame(fl["all"]).mean(numeric_only=True)
            h = fl["house"]
            row = {"variant": v, "vent": vent, "building": x["building"], "win": win,
                   "corr_ihs_house": h["corr_ihs"], "corr_wflow_house": h["corr_wflow"],
                   "q_mean/ihs_mean": h["q_mean_kW"] / h["ihs_mean_kW"],
                   "q_fast/ihs_fast": h["q_fast_rms_kW"] / h["ihs_fast_rms_kW"],
                   "q_mean_kW": h["q_mean_kW"], "ihs_mean_kW": h["ihs_mean_kW"],
                   "people": allr["r2_people"], "phys": allr["r2_phys"],
                   "corr_ihs_room": allr["corr_ihs"], "corr_wflow_room": allr["corr_wflow"],
                   "corr_dT_room": allr["corr_dT"], "corr_Ps_room": allr["corr_Ps"],
                   "corr_Ph_room": allr["corr_Ph"], "prof_corr_ihs": h["prof_corr_ihs"],
                   "prof_corr_win": h["prof_corr_win"],
                   "prof_corr_win_cond": h["prof_corr_win_cond"]}  # fmt: skip
            for kind in ("four", "cond", "condp", "rw", "osc"):
                if kind in fl:
                    kr = pd.DataFrame(fl[kind]).mean(numeric_only=True)
                    for k in ("q_mean_kW", "q_fast_rms_kW", "corr_ihs", "corr_wflow", "corr_dT",
                              "r2_people", "r2_phys"):  # fmt: skip
                        row[f"{kind}:{k}"] = kr[k]
            rows.append(row)
        ph = x["physics"]
        prow.append(
            {
                "variant": v,
                "vent": vent,
                "building": x["building"],
                "UA_bal": x["UA_bal"],
                "UA_tot/UA_bal": ph["UA_ss_tot"] / x["UA_bal"],
                **ph,
                **{f"bud_{k}": v for k, v in x["budget"].items()},
                **(
                    {
                        f"{k}_rel": ph[k] / b["physics"][k]
                        for k in ("UA_ss", "UA_ss_tot", "C_tot", "tau_house")
                    }
                    if b
                    else {}
                ),
            }
        )
        sc = x["scores"]
        prow[-1]["rmse24"] = float(np.mean([s["96"] for s in sc.values()]))
        prow[-1]["rmse24_rel"] = prow[-1]["rmse24"] / float(np.mean([s["96"] for s in b["scores"].values()])) if b else np.nan  # fmt: skip
        for e in x["err"]:
            erow.append({"variant": v, "vent": vent, "building": x["building"], **e})
    return {"flows": pd.DataFrame(rows), "phys": pd.DataFrame(prow), "err": pd.DataFrame(erow)}


def sort(df: pd.DataFrame) -> pd.DataFrame:
    key = df.index.get_level_values("variant").map(lambda v: ORDER.index(v) if v in ORDER else 99)
    return df.iloc[np.lexsort([key, df.index.get_level_values("vent")])]


def med(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    g = df.groupby(["vent", "variant"])
    out = g[cols].median()
    out.insert(0, "n", g["building"].nunique())
    return sort(out)


def report(run: Path) -> None:
    recs = load(run)
    T = tables(recs)
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    F, P, E = T["flows"], T["phys"], T["err"]
    F.to_csv(out / "flows.csv", index=False)
    P.to_csv(out / "physics.csv", index=False)
    E.to_csv(out / "errors.csv", index=False)
    md_ = [f"# What the elements absorb (run {run.name}, scripts/explore_22_absorb.py)\n",
           f"{len(recs)} cached fits, buildings of aug24, medians over buildings (vent 0 = "
           "natural, 1 = mechanical). Window train = fit window; test = first test window.\n"]  # fmt: skip

    def table(title: str, df: pd.DataFrame, note: str = "") -> None:
        md_.append(f"\n## {title}\n\n{note}\n\n{md(df)}\n")

    Fn = F[F["variant"] != "base"]
    for win in ("train", "test"):
        table(f"House-level element heat flow vs oracle ({win} window)",
              med(Fn[Fn["win"] == win], ["corr_ihs_house", "corr_wflow_house", "q_mean/ihs_mean",
                                          "q_fast/ihs_fast", "people", "phys"]),
              "corr_ihs_house: correlation of the fast part of the summed element heat flow with "
              "the summed internal gains; q_mean/ihs_mean: mean element flow over mean internal "
              "gain (negative = net heat removal, i.e. a loss path); q_fast/ihs_fast: rms ratio "
              "of the fast parts; people / phys: room-level R^2 of the fast element flow on the "
              "oracle / on (Ta - T, Ps, Ph).")  # fmt: skip
    kinds = [k for k in ("four", "cond", "condp", "rw", "osc")]
    cols = [f"{k}:{m}" for k in kinds for m in ("q_mean_kW", "corr_ihs", "corr_wflow", "r2_people", "r2_phys")]  # fmt: skip
    cols = [c for c in cols if c in F]
    Ft = F[(F["win"] == "train") & (F["variant"] != "base")]
    for k in kinds:
        sub = Ft[Ft[f"{k}:q_mean_kW"].notna()] if f"{k}:q_mean_kW" in Ft else Ft.iloc[:0]
        if len(sub):
            c = [f"{k}:{m}" for m in ("q_mean_kW", "q_fast_rms_kW", "corr_ihs", "corr_wflow",
                                      "corr_dT", "r2_people", "r2_phys")]  # fmt: skip
            table(f"Per element: {k} (train window, room means)", med(sub, c))
    table("Physics relative to the plain refit of the same buildings (median ratio)",
          med(P[P["variant"] != "base"], ["UA_ss", "UA_ss_tot", "UA_bal", "UA_tot/UA_bal", "UA_ss_rel",
                                           "UA_ss_tot_rel", "C_tot_rel", "Aw_sum", "tau_house_rel",
                                           "H_mean", "rmse24_rel"]),
          "UA_ss: steady-state heat loss coefficient of the RC network [W/K], UA_ss_tot adds the "
          "daily mean conductance of cond / condp; C_tot: total capacity; tau_house = C_tot / "
          "UA_ss_tot; H_mean: summed daily mean cond conductance [W/K]; rmse24_rel: 24 h test "
          "RMSE ratio to the base refit (mean over windows).")  # fmt: skip
    bud = [
        "bud_Ph",
        "bud_solar",
        "bud_loss_amb",
        "bud_cond",
        "bud_four",
        "bud_store",
        "bud_hid_share_C",
    ]
    table("Energy budget of the fitted model on the training window (mean kW, house)",
          med(P, bud), "Ph: heating input; solar: Aw Ps; loss_amb: through the edges to ambient; "
          "cond: cond / condp flow (negative = loss); store: sum C dT/dt (all masses); "
          "hid_share_C: share of the capacity in hidden masses. Heat in = Ph + solar (+ ihs "
          "and four).")  # fmt: skip
    pb = P[P["variant"] == "base"]
    table("Plain refit (reference values)", med(pb, ["UA_ss", "UA_bal", "C_tot", "tau_house"]),
          "UA_bal: energy-balance reference (daily means of Ph + ihs = UA dT - Ag Ps, training "
          "window, storage ignored).")  # fmt: skip
    for win in ("train",):
        table(
            "Daily profile of the summed element flow vs the oracle profile (correlation over "
            "96 slots)",
            med(
                Fn[Fn["win"] == win],
                [
                    "prof_corr_ihs",
                    "prof_corr_win",
                    "prof_corr_win_cond",
                    "corr_dT_room",
                    "corr_Ps_room",
                    "corr_Ph_room",
                ],
            ),
        )
    cr = []
    for f in sorted((run / "cache").glob("e12__*__base.json")):
        x = json.loads(f.read_text())
        cr.append(
            {"vent": x["vent"], "variant": "clock ceiling", "building": x["building"], **x["ceil"]}
        )
    table("Share of the oracle signals (summed over rooms) a clock-only model explains on the "
          "test window (R^2)", med(pd.DataFrame(cr), [c for c in cr[0] if c not in ("vent", "variant", "building")]),
          "slot: 96-slot hour-of-day profile fitted on the training window; wk: weekday x hour "
          "profile (168 cells); persist24: the value one day earlier.")  # fmt: skip
    Ee = E[
        E["variant"].isin(
            [
                "base",
                "four",
                "cond",
                "four_cond",
                "four_condp",
                "rw_osc",
                "rw_osc_cond",
                "four_cond_frz",
            ]
        )
    ]
    Ee = Ee.assign(r2_known=np.nan)
    for h, lab in ((1, "15 min"), (4, "1 h"), (24, "6 h"), (96, "24 h")):
        table(f"Share of the forecast error explained by the oracle, horizon {lab} (test windows)",
              med(Ee[Ee["h"] == h], ["r2_people", "r2_weather", "r2_heat", "r2_all", "r2_dT", "r2_Ps",
                                     "r2_Ps_clock", "r2_wind", "r2_windT", "r2_Ph1", "r2_clock",
                                     "corr_ihs", "corr_wflow"]
                  + (["ac1"] if h == 1 else [])),
              "R^2 of the per-room error on horizon means of: people (ihs, window flow), "
              "weather (Ta - T, Ps, wind), heat (own and others' Ph), all.")  # fmt: skip
    (out / "tables.md").write_text("\n".join(md_))

    # figure: people-R^2 vs physical drift per variant
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    m = F[(F["win"] == "train") & (F["variant"] != "base")].groupby(["vent", "variant"])
    mp = P[P["variant"] != "base"].groupby(["vent", "variant"])["UA_ss_tot_rel"].median()
    mc = m["corr_ihs_house"].median()
    for v, a in zip((0, 1), ax, strict=True):
        for name in mc.loc[v].index:
            a.scatter(mp.loc[(v, name)], mc.loc[(v, name)])
            a.annotate(name, (mp.loc[(v, name)], mc.loc[(v, name)]), fontsize=7)
        a.set_xscale("log")
        a.axvline(1, color="k", lw=0.5)
        a.set_xlabel("UA_ss_tot / plain")
        a.set_ylabel("corr(element flow, ihs), house")
        a.set_title(f"vent {v}")
    fig.tight_layout()
    fig.savefig(out / "absorb_scatter.png", dpi=120)
    print("\n".join(md_))
