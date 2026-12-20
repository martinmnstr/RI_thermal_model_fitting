# %% [markdown]
# Training length and structural stability (notes/22_augment_deep_dive.md, compute plan):
# accuracy (kstep_w and 15 min / 1 h / 6 h / 24 h, ratio to the 4-week plain tree of run 12) and
# structure of plain trees searched on 4 / 12 / 26 / 41 / 45 / 49 weeks of training data, ending
# on the same day, plus trees with the prior and four + condp on a year (run 22f).
# Stability = Jaccard index of the structure signature (zone-zone and zone-ambient edges by
# name, zone with floor node) of the trees of the same building; hidden nodes are not compared
# (their numbering is arbitrary). Also: number of structural steps, tree length, wall time.
# Run: python scripts/analyse_22_year.py <out dir> <run dir>...   (22d, 22e, 22f)

# %%
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analyse_22_struct as st  # noqa: E402
import explore_10_residuals as r10  # noqa: E402

from rcfit.models import AMB, network_from_dict  # noqa: E402

LABELS = {"12:plain": "4w", "22e:w12_plain": "12w", "22e:w26_plain": "26w",
          "22d:year41_plain": "41w", "22d:year45_plain": "45w", "22d:year_plain": "49w",
          "22f:year_plain_prior": "49w+prior", "22f:year_fc_prior": "49w+prior+four/condp"}  # fmt: skip


def signature(d: dict) -> frozenset:
    net = network_from_dict(d["network"])
    out = set()
    for a, b in net.edges:
        if a < net.n_zones and (b == AMB or b < net.n_zones):
            out.add(net.edge_name((a, b)))
    out |= {f"floor_{net.node(i)}" for i in range(net.n_zones) if net.heat_node(i) != i}
    return frozenset(out)


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / max(len(a | b), 1)


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path("runs/20261020_002844_12_final"), *map(Path, sys.argv[2:])]
    sig, meta = {}, []
    for run in runs:
        num = run.name.split("_")[2] if run.name[:2] == "20" else run.name
        for f in sorted((run / "trees").glob("B_*.json")):
            d = json.loads(f.read_text())
            if not d.get("done"):
                continue
            name = "plain" if d["name"].startswith("fin_") else d["name"]
            lab = LABELS.get(f"{num}:{name}")
            if lab is None:
                continue
            b = Path(d["path"]).stem
            sig[(lab, b)] = signature(d)
            meta.append({"group": lab, "building": b, "steps": len(d["steps"]),
                         "minutes": d.get("seconds_total", np.nan) / 60,
                         "vent": int(re.search(r"vent(\d)", d["path"]).group(1))})  # fmt: skip
    md = ["# Training length and structural stability\n"]
    M = pd.DataFrame(meta)
    g = M.groupby("group")
    t = g[["steps", "minutes"]].median()
    t.insert(0, "n", g.size())
    md.append("\n## Tree length and wall time (medians)\n\n" + r10.md(t) + "\n")
    labs = [lab for lab in LABELS.values() if lab in set(M["group"])]
    jac = pd.DataFrame(index=labs, columns=labs, dtype=float)
    for a in labs:
        for b in labs:
            vals = [jaccard(sig[(a, bl)], sig[(b, bl)]) for bl in M["building"].unique()
                    if (a, bl) in sig and (b, bl) in sig]  # fmt: skip
            jac.loc[a, b] = np.mean(vals) if vals else np.nan
    md.append(
        "\n## Structure Jaccard index between training lengths (mean over buildings)\n\n"
        + r10.md(jac)
        + "\n"
    )
    (out / "tables.md").write_text("\n".join(md))
    print("\n".join(md))
    # accuracy and shape: reuse analyse_22_struct on the same runs
    sys.argv = ["analyse_22_struct", str(out / "struct"), *[str(r) for r in runs[1:]]]
    st.main()


if __name__ == "__main__":
    main()
