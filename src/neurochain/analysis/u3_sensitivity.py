"""Does U3's headline survive a worse amplifier than U3 assumed?

U3's winner on Nason is the SBP chain at 0.25 µA, 8 bits, 2 kS/s (0.48 µW per
channel, about 40 times less than the reference chain). Its amplifier model has
two optimistic assumptions:

* **No 1/f noise.** In the winner's 300 Hz to 1 kHz band a corner ``f_c``
  adds ``f_c·ln(f2/f1)/Δf`` of white-noise power: about 17 % at 100 Hz and
  170 % at 1 kHz.
* **NEF 4 at every current.** Harrison and Charles measured 4.0 at 16 µA;
  holding it at 250 nA is an extrapolation.

This module reruns the whole U3 selection (crossing measurement on MEArec,
degradation, decoding, winner) for every pair of corner and NEF in a grid, on
Nason and both NoMAD sessions (:class:`~neurochain.analysis.u3.AmplifierStress`).
The 1/f corner goes to every amplifier below the reference current. The worse
NEF goes either to the same amplifiers or only to those below 1 µA: the two
limits bracket what "NEF 4 is an extrapolation at low current" can mean. It
records whether the winner, its R² and the saving survive, and the corner at
which each one first fails.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from neurochain.analysis import u2
from neurochain.analysis.u3 import (
    AmplifierStress,
    DecodingSet,
    U3Config,
    background_psd,
    measure_crossings,
    narrowband_frontend,
    score_grid,
    select,
)
from neurochain.data.mearec import MearecRecording
from neurochain.frontend import spice
from neurochain.power import SBP_FS_HZ, ChainConfig, PowerModel

HEADLINE = ChainConfig("sbp", 0.25e-6, 8, SBP_FS_HZ)
"""U3's winner on Nason, the chain U7 builds."""

HEADLINE_DATASET = "nason"
"""The dataset the headline was chosen on (NoMAD has no SBP)."""


@dataclass(frozen=True)
class SensitivityConfig:
    """The grid of amplifier assumptions to rerun U3 under.

    Attributes:
        corners_hz: 1/f corners, applied at every current below the reference.
        nefs: NEFs of the low-current amplifiers.
        nef_limits_a: For each, the worse NEF applies below that current. NEF 4
            is run once, since then the limit changes nothing.
        base: The U3 analysis to rerun; its ``stress`` is replaced per case.
    """

    corners_hz: tuple[float, ...] = (0.0, 100.0, 300.0, 1000.0, 3000.0)
    nefs: tuple[float, ...] = (4.0, 6.0, 10.0)
    nef_limits_a: tuple[float, ...] = (10.0e-6, 1.0e-6)
    base: U3Config = U3Config()  # noqa: RUF009 - frozen dataclass, safe as a default


def _winner_row(row: dict[str, Any], name: str) -> dict[str, Any]:
    keys = ("label", "feature", "i_total_ua", "bits", "fs_hz", "total_uw", "sbp_noise_ratio")
    return {**{k: row[k] for k in keys}, "r2": row["r2"][name]["mean"]}


def case_summary(
    rows: list[dict[str, Any]], datasets: dict[str, dict[str, Any]], tolerance: float
) -> dict[str, dict[str, Any]]:
    """Condense one rerun to what the headline depends on, per dataset.

    For each dataset: the reference chain's R², the R² a winner must reach,
    the winner, the saving (reference µW over winner µW), and the headline
    chain's R² and whether it still reaches the target.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, info in datasets.items():
        base = rows[info["baseline"]]
        best = rows[info["winner"]]
        target = (1.0 - tolerance) * info["baseline_r2"]
        headline = next((r for r in rows if r["label"] == HEADLINE.label), None)
        entry: dict[str, Any] = {
            "baseline_uw": base["total_uw"],
            "baseline_r2": info["baseline_r2"],
            "target_r2": target,
            "winner": _winner_row(best, name),
            "saving": base["total_uw"] / best["total_uw"],
        }
        if headline is not None and name in headline["r2"]:
            entry["headline"] = {
                "r2": headline["r2"][name]["mean"],
                "sd": headline["r2"][name]["sd"],
                "meets_target": headline["r2"][name]["mean"] >= target,
                "sbp_noise_ratio": headline["sbp_noise_ratio"],
            }
        out[name] = entry
    return out


def run_case(
    recording: MearecRecording,
    sets: list[DecodingSet],
    config: U3Config,
    detection: u2.U2Config,
    background: tuple[Any, Any],
) -> dict[str, dict[str, Any]]:
    """Rerun U3's crossing measurement, scoring and selection under one stress."""
    crossings = measure_crossings(recording, config, detection)
    rows, _ = score_grid(config, crossings, background, sets)
    return case_summary(rows, select(rows, sets, config.tolerance), config.tolerance)


def headline_noise(stress: AmplifierStress, config: U3Config) -> dict[str, float]:
    """Return the headline amplifier's own noise, 300 Hz to 1 kHz, in µV RMS.

    Input-referred, ideal source, amplifier only: the number the hand estimate
    ``f_c·ln(f2/f1)/Δf`` speaks to.
    """
    frontend = narrowband_frontend(HEADLINE.i_total_a, config.power, stress).without_electrode()
    return {"amplifier_uv": frontend.band_noise(300.0, 1000.0).lna_v * 1e6}


def flicker_netlist(corner_hz: float = 1000.0) -> str:
    """Return the ngspice netlist of the headline amplifier with a 1/f corner.

    Ideal source, amplifier noise only, integrated over 300 Hz to 1 kHz: the
    case ``tests/test_frontend.py`` checks against the analytic model.
    ``make u3-sensitivity`` writes it to ``spice/u3_flicker.cir``.
    """
    stress = AmplifierStress(flicker_corner_hz=corner_hz)
    frontend = narrowband_frontend(HEADLINE.i_total_a, PowerModel(), stress).without_electrode()
    return spice.frontend_netlist(frontend, sources="lna", noise_band_hz=(300.0, 1000.0))


def _key(case: dict[str, Any]) -> tuple[float, float, float]:
    """Identify a case by NEF, the current below which it applies (µA), and corner."""
    return (case["nef"], case.get("nef_below_ua", 10.0), case["flicker_corner_hz"])


def flips(cases: list[dict[str, Any]], corners: tuple[float, ...]) -> dict[str, Any]:
    """Find, per dataset and amplifier, the first corner at which each claim fails.

    Claims: the U3 winner is still the winner; the headline chain still reaches
    the target R² (Nason only). ``None`` means it held over the whole sweep.
    Each line of cases is one NEF applied below one current, swept over corner.
    """
    base = next(c for c in cases if c["nef"] == 4.0 and c["flicker_corner_hz"] == 0.0)
    lines = sorted({_key(c)[:2] for c in cases})
    out: dict[str, Any] = {}
    for name, info in base["datasets"].items():
        rows = []
        for nef, below in lines:
            line = sorted(
                (c for c in cases if _key(c)[:2] == (nef, below)), key=lambda c: _key(c)[2]
            )
            changed = [
                c["flicker_corner_hz"]
                for c in line
                if c["datasets"][name]["winner"]["label"] != info["winner"]["label"]
            ]
            failed = [
                c["flicker_corner_hz"]
                for c in line
                if "headline" in c["datasets"][name]
                and not c["datasets"][name]["headline"]["meets_target"]
            ]
            savings = [c["datasets"][name]["saving"] for c in line]
            rows.append(
                {
                    "nef": nef,
                    "nef_below_ua": below,
                    "winner_changes_at_hz": changed[0] if changed else None,
                    "headline_fails_at_hz": failed[0] if failed else None,
                    "saving_min": min(savings),
                    "saving_max": max(savings),
                }
            )
        out[name] = {"base_winner": info["winner"]["label"], "lines": rows}
    out["corners_hz"] = list(corners)
    return out


def compute_sensitivity(
    recording: MearecRecording,
    sets: list[DecodingSet],
    config: SensitivityConfig | None = None,
    detection: u2.U2Config | None = None,
    *,
    reuse: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Rerun U3 for every corner and NEF and return a JSON-serialisable summary.

    Args:
        recording: MEArec recording for the crossing bridge.
        sets: Decoding datasets (Nason and both NoMAD sessions).
        config: The grid.
        detection: U2's detection and scoring settings.
        reuse: Cases from an earlier run with the same ``config.base``. Each
            case is seeded on its own, so a reused case is identical to a
            recomputed one; only missing cases are computed.
    """
    config = config or SensitivityConfig()
    detection = detection or u2.U2Config()
    background = background_psd(recording, config.base.reference_noise_uv)
    done = {_key(c): c for c in reuse or []}
    cases = []
    for below in config.nef_limits_a:
        for nef in config.nefs:
            if nef == config.base.power.nef and below != config.nef_limits_a[0]:
                continue  # NEF 4 is the same whatever the limit
            for corner in config.corners_hz:
                stress = AmplifierStress(
                    nef=None if nef == config.base.power.nef else nef,
                    flicker_corner_hz=corner,
                    nef_below_a=below,
                )
                key = (nef, round(below * 1e6, 9), corner)
                if key in done:
                    cases.append({**done[key], "nef_below_ua": key[1]})
                    continue
                case_config = replace(config.base, stress=stress)
                cases.append(
                    {
                        "nef": nef,
                        "nef_below_ua": key[1],
                        "flicker_corner_hz": corner,
                        "headline_amplifier": headline_noise(stress, config.base),
                        "datasets": run_case(recording, sets, case_config, detection, background),
                    }
                )
    return {
        "config": asdict(config),
        "headline": HEADLINE.label,
        "headline_dataset": HEADLINE_DATASET,
        "cases": cases,
        "flips": flips(cases, config.corners_hz),
    }


def matches_u3(summary: dict[str, Any], u3_metrics: dict[str, Any]) -> bool:
    """Return whether the unstressed case reproduces ``results/u3_metrics.json``.

    Same winner and the same winner R² on every dataset: the rerun is the U3
    analysis and nothing else.
    """
    base = next(c for c in summary["cases"] if c["nef"] == 4.0 and c["flicker_corner_hz"] == 0.0)
    rows = u3_metrics["configurations"]
    for name, info in u3_metrics["datasets"].items():
        committed = rows[info["winner"]]
        rerun = base["datasets"][name]["winner"]
        if committed["label"] != rerun["label"]:
            return False
        if abs(committed["r2"][name]["mean"] - rerun["r2"]) > 1e-9:
            return False
    return True
