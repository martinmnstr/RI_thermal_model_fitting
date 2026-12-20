"""PyTorch vs ctsmTMB on synthetic data. Server only (needs R + ctsmTMB).

Run: uv run python scripts/compare_ctsm.py [configs/02_compare_ctsm.yaml]
Both fit the exact likelihood (same discretization, same initial state), so parameter
estimates and NLL at the optimum should agree closely.
"""

import json
import sys

from rcfit.fit import fit_ml, nll
from rcfit.rbridge import ctsm_available, fit_ctsm
from rcfit.runs import load_config, make_run_dir
from rcfit.simulate import synthetic_building


def main(cfg_path: str) -> None:
    cfg = load_config(cfg_path)
    if not ctsm_available():
        sys.exit("ctsmTMB not available: set RCFIT_RSCRIPT or install it (r/install.R)")
    run_dir = make_run_dir(cfg)
    dt, seed = cfg["dt"], cfg["seed"]
    results, lines = (
        {},
        ["| model | param | true | torch | ctsmTMB | rel. diff |", "|---" * 6 + "|"],
    )
    for name, spec in cfg["models"].items():
        net, true, u, y = synthetic_building(spec, cfg["n_days"], dt, seed)
        init = {k: cfg["init_scale"] * v for k, v in true.items()}
        torch_fit = fit_ml(net, y, u, init, dt=dt)
        r_fit = fit_ctsm(net, y, u, init, dt, run_dir / f"ctsm_{name}")
        results[name] = {
            "true": true,
            "torch": {
                "params": torch_fit.params,
                "nll": torch_fit.nll,
                "seconds": torch_fit.seconds,
            },
            "ctsm": r_fit,
            # NLL of the ctsmTMB estimate evaluated by our filter: checks the likelihoods match
            "torch_nll_at_ctsm_params": nll(net, r_fit["params"], y, u, dt),
        }
        for k in net.params:
            a, b = torch_fit.params[k], r_fit["params"][k]
            lines.append(
                f"| {name} | {k} | {true[k]:.4g} | {a:.4g} | {b:.4g} | {abs(a - b) / abs(b):.1e} |"
            )
        lines.append(
            f"| {name} | **nll** | | {torch_fit.nll:.2f} | {r_fit['nll']:.2f} "
            f"(ours at ctsm params: {results[name]['torch_nll_at_ctsm_params']:.2f}) | |"
        )
        lines.append(f"| {name} | seconds | | {torch_fit.seconds:.1f} | {r_fit['seconds']:.1f} | |")
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=1))
    (run_dir / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"results in {run_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/02_compare_ctsm.yaml")
