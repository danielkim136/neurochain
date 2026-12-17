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
degradation, decoding, winner) for a grid of amplifier assumptions
(:class:`~neurochain.analysis.u3.AmplifierStress`), on Nason and both NoMAD
sessions:

* the 1/f corner either fixed at every current below the reference, or quoted
  at 0.25 µA and scaled with current (input transistors of one fixed size);
* the worse NEF either for every amplifier below 10 µA or only below 1 µA.

It also scans the headline chain alone on a fine grid of corner and NEF to
place the point where it stops matching, and scores it with U4's Wiener filter
and paired trial-resampling interval, so the verdict is not tied to U3's ridge
readout. ``NEF`` here is the white-noise parameter of
:class:`~neurochain.frontend.lna.Lna`; a datasheet NEF integrates the 1/f part
as well.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from neurochain.analysis import u2
from neurochain.analysis.u3 import (
    REFERENCE,
    AmplifierStress,
    DecodingSet,
    Degradation,
    U3Config,
    background_psd,
    decode,
    degradation_of,
    features_for,
    grid,
    measure_crossings,
    narrowband_frontend,
    score_grid,
    score_row,
    select,
)
from neurochain.data.mearec import MearecRecording
from neurochain.decode.evaluate import bootstrap_r2_difference, held_out_predictions, r2_score
from neurochain.frontend import spice
from neurochain.paths import repo_root
from neurochain.power import SBP_FS_HZ, ChainConfig, PowerModel

if TYPE_CHECKING:
    from neurochain.analysis.u4 import U4Config

HEADLINE = ChainConfig("sbp", 0.25e-6, 8, SBP_FS_HZ)
"""U3's winner on Nason, the chain U7 builds."""

HEADLINE_DATASET = "nason"
"""The dataset the headline was chosen on (NoMAD has no SBP)."""

FEATURES = ("sbp", "crossings", "both")


@dataclass(frozen=True)
class SensitivityConfig:
    """The grid of amplifier assumptions to rerun U3 under.

    Attributes:
        corners_hz: 1/f corners.
        nefs: White-noise NEFs of the low-current amplifiers.
        nef_limits_a: For each, the worse NEF applies below that current. NEF 4
            is run once, since then the limit changes nothing.
        scaled_corner_at_a: For the NEF 4 line, also run the corners quoted at
            this current and scaled with current (fixed transistor size).
        scan_corners_hz: Fine corner scan of the headline chain alone, NEF 4.
        scan_nefs: Fine NEF scan of the headline chain alone, no 1/f.
        max_workers: Worker processes for scoring the grid.
        base: The U3 analysis to rerun; its ``stress`` is replaced per case.
    """

    corners_hz: tuple[float, ...] = (0.0, 100.0, 300.0, 1000.0, 3000.0)
    nefs: tuple[float, ...] = (4.0, 6.0, 10.0)
    nef_limits_a: tuple[float, ...] = (10.0e-6, 1.0e-6)
    scaled_corner_at_a: float = 0.25e-6
    scan_corners_hz: tuple[float, ...] = tuple(float(f) for f in range(0, 310, 10))
    scan_nefs: tuple[float, ...] = tuple(round(4.0 + 0.05 * k, 2) for k in range(41))
    max_workers: int = 8
    base: U3Config = U3Config()  # noqa: RUF009 - frozen dataclass, safe as a default


def code_fingerprint() -> str:
    """Return a SHA-256 over the analysis code a case's numbers depend on.

    Every module of the package except plotting, the site and the README
    helpers. Cached cases are reused only when it matches.
    """
    digest = hashlib.sha256()
    package = repo_root() / "src" / "neurochain"
    skip = ("_plots.py", "showcase.py", "viz.py", "repro.py")
    for path in sorted(package.rglob("*.py")):
        if path.name.endswith(skip):
            continue
        digest.update(str(path.relative_to(package)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _winner_row(row: dict[str, Any], name: str) -> dict[str, Any]:
    keys = ("label", "feature", "i_total_ua", "bits", "fs_hz", "total_uw", "sbp_noise_ratio")
    return {**{k: row[k] for k in keys}, "r2": row["r2"][name]["mean"]}


def case_summary(
    rows: list[dict[str, Any]], datasets: dict[str, dict[str, Any]], tolerance: float
) -> dict[str, dict[str, Any]]:
    """Condense one rerun to what the headline depends on, per dataset.

    For each dataset: the reference chain's R², the R² a winner must reach,
    the winner, the saving (reference µW over winner µW), the cheapest match
    of each feature (``None`` if no chain of that feature matches), and the
    headline chain's R² and whether it still reaches the target.
    """
    out: dict[str, dict[str, Any]] = {}
    headline = next((r for r in rows if r["label"] == HEADLINE.label), None)
    for name, info in datasets.items():
        base = rows[info["baseline"]]
        best = rows[info["winner"]]
        target = (1.0 - tolerance) * info["baseline_r2"]
        by_feature: dict[str, Any] = {}
        for feature in FEATURES:
            matches = [
                r
                for r in rows
                if r["feature"] == feature and name in r["r2"] and r["r2"][name]["mean"] >= target
            ]
            cheapest = min(matches, key=lambda r: r["total_uw"], default=None)
            by_feature[feature] = None if cheapest is None else _winner_row(cheapest, name)
        entry: dict[str, Any] = {
            "baseline_uw": base["total_uw"],
            "baseline_r2": info["baseline_r2"],
            "target_r2": target,
            "winner": _winner_row(best, name),
            "saving": base["total_uw"] / best["total_uw"],
            "cheapest_by_feature": by_feature,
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
    max_workers: int = 1,
) -> dict[str, dict[str, Any]]:
    """Rerun U3's crossing measurement, scoring and selection under one stress."""
    crossings = measure_crossings(recording, config, detection)
    rows, _ = score_grid(config, crossings, background, sets, max_workers=max_workers)
    return case_summary(rows, select(rows, sets, config.tolerance), config.tolerance)


def headline_noise(stress: AmplifierStress, config: U3Config) -> dict[str, float]:
    """Return the headline amplifier's own noise, 300 Hz to 1 kHz, in µV RMS.

    Input-referred, ideal source, amplifier only: the number the hand estimate
    ``f_c·ln(f2/f1)/Δf`` speaks to.
    """
    frontend = narrowband_frontend(HEADLINE.i_total_a, config.power, stress).without_electrode()
    return {"amplifier_uv": frontend.band_noise(300.0, 1000.0).lna_v * 1e6}


def _position(config: U3Config, chain: ChainConfig) -> int:
    return next(i for i, c in enumerate(grid(config)) if c.label == chain.label)


def headline_ridge(
    config: U3Config, stress: AmplifierStress, background: tuple[Any, Any], data: DecodingSet
) -> dict[str, float]:
    """Score the headline chain alone with U3's ridge readout, exactly as the grid does.

    Same random stream as its row in the full rerun (``data`` must be the
    first dataset U3 scores, Nason), so the R² equals that row's.
    """
    row = score_row(
        replace(config, stress=stress), {}, background, [data], _position(config, HEADLINE)
    )
    return dict(row["r2"][data.name])


def headline_wiener(
    config: U3Config,
    stress: AmplifierStress,
    background: tuple[Any, Any],
    data: DecodingSet,
    decoders: U4Config | None = None,
) -> dict[str, Any]:
    """Score the headline chain against the conventional chain with U4's Wiener filter.

    U4's folds, the first noise draw (as U4 does), and the paired
    trial-resampling interval on the difference in R². The match rule is U3's:
    at least 95 % of the conventional chain's R² with the same decoder.
    """
    # Imported here: U4 pulls in torch, which the grid's worker processes do not need.
    from neurochain.analysis.u4 import U4Config, decoder_factory

    decoders = decoders or U4Config()
    make = decoder_factory("wiener", data, decoders)

    def predict(features: Any) -> Any:
        return held_out_predictions(
            make, features, data.targets, data.groups, n_folds=decoders.n_folds
        )

    reference_rng = np.random.default_rng([config.seed, _position(config, REFERENCE)])
    conventional = features_for(data, REFERENCE, Degradation(), reference_rng)
    degradation = degradation_of(HEADLINE, {}, background, config.power, stress)
    rng = np.random.default_rng([config.seed, _position(config, HEADLINE)])
    chain = features_for(data, HEADLINE, degradation, rng)
    reference = predict(conventional)
    ours = predict(chain)
    ref_r2 = r2_score(data.targets, reference)
    our_r2 = r2_score(data.targets, ours)
    difference, low, high = bootstrap_r2_difference(
        data.targets, ours, reference, data.groups, n_boot=decoders.n_boot, seed=decoders.seed
    )
    return {
        "r2": our_r2,
        "conventional_r2": ref_r2,
        "share": our_r2 / ref_r2,
        "meets_target": our_r2 >= (1.0 - config.tolerance) * ref_r2,
        "difference": difference,
        "low": low,
        "high": high,
    }


def scan_headline(
    config: SensitivityConfig, background: tuple[Any, Any], data: DecodingSet
) -> dict[str, Any]:
    """Place the corner and the NEF at which the headline chain stops matching.

    Returns the fine scans and, for each, the first value that misses the
    target R² (computed from the conventional chain's U3 R² on ``data``).
    """
    base = config.base
    reference = features_for(
        data,
        REFERENCE,
        Degradation(),
        np.random.default_rng([base.seed, _position(base, REFERENCE)]),
    )
    assert reference is not None  # every dataset has crossings
    conventional = decode(data, reference)  # the recorded features, as U3 scores them
    target = (1.0 - base.tolerance) * conventional
    corners = [
        {
            "corner_hz": f,
            **headline_ridge(base, AmplifierStress(flicker_corner_hz=f), background, data),
        }
        for f in config.scan_corners_hz
    ]
    nefs = [
        {
            "nef": n,
            **headline_ridge(
                base, AmplifierStress(nef=None if n == base.power.nef else n), background, data
            ),
        }
        for n in config.scan_nefs
    ]

    def first_miss(points: list[dict[str, Any]], key: str) -> float | None:
        return next((p[key] for p in points if p["mean"] < target), None)

    return {
        "target_r2": target,
        "corners": corners,
        "nefs": nefs,
        "fails_at_corner_hz": first_miss(corners, "corner_hz"),
        "fails_at_nef": first_miss(nefs, "nef"),
    }


def flicker_netlist(corner_hz: float = 1000.0) -> str:
    """Return the ngspice netlist of the headline amplifier with a 1/f corner.

    Ideal source, amplifier noise only, integrated over 300 Hz to 1 kHz: the
    case ``tests/test_frontend.py`` checks against the analytic model.
    ``make u3-sensitivity`` writes it to ``spice/u3_flicker.cir``.
    """
    stress = AmplifierStress(flicker_corner_hz=corner_hz)
    frontend = narrowband_frontend(HEADLINE.i_total_a, PowerModel(), stress).without_electrode()
    return spice.frontend_netlist(frontend, sources="lna", noise_band_hz=(300.0, 1000.0))


def _key(case: dict[str, Any]) -> tuple[float, float, str, float]:
    """Identify a case: NEF, current (µA) below which it applies, corner scaling, corner."""
    return (
        case["nef"],
        case.get("nef_below_ua", 10.0),
        case.get("corner_scaling", "fixed"),
        case["flicker_corner_hz"],
    )


def flips(cases: list[dict[str, Any]], corners: tuple[float, ...]) -> dict[str, Any]:
    """Find, per dataset and amplifier line, the first corner at which each claim fails.

    Claims: the U3 winner is still the winner; the headline chain still reaches
    the target R² (Nason only). ``None`` means it held over the whole sweep.
    A line is one NEF, applied below one current, with one corner scaling,
    swept over corner.
    """
    base = next(c for c in cases if c["nef"] == 4.0 and c["flicker_corner_hz"] == 0.0)
    lines = sorted({_key(c)[:3] for c in cases})
    out: dict[str, Any] = {}
    for name, info in base["datasets"].items():
        rows = []
        for nef, below, scaling in lines:
            line = sorted(
                (c for c in cases if _key(c)[:3] == (nef, below, scaling)), key=lambda c: _key(c)[3]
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
                    "corner_scaling": scaling,
                    "winner_changes_at_hz": changed[0] if changed else None,
                    "headline_fails_at_hz": failed[0] if failed else None,
                    "saving_min": min(savings),
                    "saving_max": max(savings),
                }
            )
        out[name] = {"base_winner": info["winner"]["label"], "lines": rows}
    out["corners_hz"] = list(corners)
    return out


def _stresses(config: SensitivityConfig) -> list[tuple[dict[str, Any], AmplifierStress]]:
    """Every case of the grid: its identifying fields and its stress."""
    base_nef = config.base.power.nef
    out = []
    for below in config.nef_limits_a:
        for nef in config.nefs:
            if nef == base_nef and below != config.nef_limits_a[0]:
                continue  # NEF 4 is the same whatever the limit
            for corner in config.corners_hz:
                fields = {"nef": nef, "nef_below_ua": round(below * 1e6, 9),
                          "corner_scaling": "fixed", "flicker_corner_hz": corner}  # fmt: skip
                stress = AmplifierStress(
                    nef=None if nef == base_nef else nef,
                    flicker_corner_hz=corner,
                    nef_below_a=below,
                )
                out.append((fields, stress))
    for corner in config.corners_hz:
        if corner == 0.0:
            continue  # a zero corner scales to zero: the fixed case already covers it
        fields = {"nef": base_nef, "nef_below_ua": round(config.nef_limits_a[0] * 1e6, 9),
                  "corner_scaling": f"at {config.scaled_corner_at_a * 1e6:g} µA",
                  "flicker_corner_hz": corner}  # fmt: skip
        stress = AmplifierStress(flicker_corner_hz=corner, corner_at_a=config.scaled_corner_at_a)
        out.append((fields, stress))
    return out


def compute_sensitivity(
    recording: MearecRecording,
    sets: list[DecodingSet],
    config: SensitivityConfig | None = None,
    detection: u2.U2Config | None = None,
    *,
    reuse: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Rerun U3 for every amplifier assumption and return a JSON-serialisable summary.

    Args:
        recording: MEArec recording for the crossing bridge.
        sets: Decoding datasets, Nason first, then both NoMAD sessions.
        config: The grid.
        detection: U2's detection and scoring settings.
        reuse: Cases from an earlier run with the same settings and the same
            :func:`code_fingerprint`. Each case is seeded on its own, so a
            reused case is identical to a recomputed one; only missing cases
            are computed.
    """
    config = config or SensitivityConfig()
    detection = detection or u2.U2Config()
    background = background_psd(recording, config.base.reference_noise_uv)
    nason = next(d for d in sets if d.name == HEADLINE_DATASET)
    done = {_key(c): c for c in reuse or []}
    wiener: dict[tuple[float | None, float, float | None], dict[str, Any]] = {}
    cases = []
    for fields, stress in _stresses(config):
        key = (
            fields["nef"],
            fields["nef_below_ua"],
            fields["corner_scaling"],
            fields["flicker_corner_hz"],
        )
        if key in done:
            cases.append(done[key])
            continue
        case_config = replace(config.base, stress=stress)
        datasets = run_case(recording, sets, case_config, detection, background, config.max_workers)
        # The headline chain at 0.25 µA sees the same amplifier whatever the NEF limit.
        headline_key = (stress.nef, stress.flicker_corner_hz, stress.corner_at_a)
        if headline_key not in wiener:
            wiener[headline_key] = headline_wiener(config.base, stress, background, nason)
        datasets[HEADLINE_DATASET]["headline"]["wiener"] = wiener[headline_key]
        cases.append(
            {
                **fields,
                "headline_amplifier": headline_noise(stress, config.base),
                "datasets": datasets,
            }
        )
    return {
        "config": asdict(config),
        "code_sha256": code_fingerprint(),
        "headline": HEADLINE.label,
        "headline_dataset": HEADLINE_DATASET,
        "cases": cases,
        "scan": scan_headline(config, background, nason),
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
