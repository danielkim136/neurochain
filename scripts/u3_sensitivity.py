"""Rerun the U3 selection under 1/f noise and worse NEF; write JSON, figure, netlist.

Run with ``make u3-sensitivity``. For every pair of 1/f corner (0, 100, 300,
1000, 3000 Hz) and NEF (4, 6, 10) it repeats U3's crossing measurement on
MEArec and its scoring and selection on Nason and both NoMAD sessions, then
writes ``results/u3_sensitivity.json``, ``figures/u3_sensitivity.png`` and
``spice/u3_flicker.cir`` (the headline amplifier with a 1 kHz corner, the
netlist the ngspice cross-check runs).

A rerun reuses the cases already in ``results/u3_sensitivity.json`` only when
the U3 settings and the analysis code (a SHA-256 over the package, see
``code_fingerprint``) are unchanged; each case is seeded on its own, so this is
exact. ``make u3-sensitivity ARGS=--fresh`` recomputes every case.

Needs the MEArec recording (``make mearec``), the Nason files and the NoMAD
files.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict

from neurochain.analysis.u3 import U3Config, nason_set, nomad_set
from neurochain.analysis.u3_sensitivity import (
    code_fingerprint,
    compute_sensitivity,
    flicker_netlist,
    matches_u3,
)
from neurochain.analysis.u3_sensitivity_plots import plot_sensitivity
from neurochain.data import nomad
from neurochain.data.mearec import load_mearec
from neurochain.paths import figures_dir, repo_root, results_dir


def report(summary: dict) -> None:
    """Print where each claim holds and where it fails."""
    print(f"unstressed case reproduces results/u3_metrics.json: {summary['matches_u3']}")
    scan = summary["scan"]
    print(
        f"headline chain (ridge, Nason) misses R² {scan['target_r2']:.4f} from a "
        f"{scan['fails_at_corner_hz']} Hz corner at NEF 4, or from NEF {scan['fails_at_nef']} "
        "with no 1/f"
    )
    for name, info in summary["flips"].items():
        if name == "corners_hz":
            continue
        print(f"{name}: U3 winner {info['base_winner']}")
        for row in info["lines"]:
            print(
                f"  NEF {row['nef']:>2g} below {row['nef_below_ua']:>2g} µA, corner "
                f"{row['corner_scaling']}: winner changes at {row['winner_changes_at_hz']} Hz; "
                f"headline fails at {row['headline_fails_at_hz']} Hz; "
                f"saving {row['saving_min']:.1f}x to {row['saving_max']:.1f}x"
            )


def main() -> None:
    """Run the sweep and write its outputs."""
    base = U3Config()
    sets = [nason_set(), *[nomad_set(s, base.nomad_rebin) for s in nomad.load_sessions()]]
    path = results_dir() / "u3_sensitivity.json"
    reuse = None
    if path.is_file() and "--fresh" not in sys.argv:
        previous = json.loads(path.read_text())
        same_code = previous.get("code_sha256") == code_fingerprint()
        settings = json.loads(json.dumps({k: v for k, v in asdict(base).items() if k != "stress"}))
        stored = {k: v for k, v in previous["config"]["base"].items() if k != "stress"}
        if same_code and stored == settings:
            reuse = previous["cases"]  # each case is seeded on its own: reuse is exact
            print(f"reusing {len(reuse)} cases from {path} (--fresh recomputes them)")
        else:
            print("code or settings changed since the stored run: recomputing every case")
    summary = compute_sensitivity(load_mearec(), sets, reuse=reuse)
    u3_metrics = json.loads((results_dir() / "u3_metrics.json").read_text())
    summary["matches_u3"] = matches_u3(summary, u3_metrics)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {path}")
    print(f"wrote {plot_sensitivity(summary, figures_dir() / 'u3_sensitivity.png')}")
    netlist = repo_root() / "spice" / "u3_flicker.cir"
    netlist.write_text(flicker_netlist())
    print(f"wrote {netlist}")
    report(summary)


if __name__ == "__main__":
    main()
