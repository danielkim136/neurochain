"""The U3 sensitivity analysis: 1/f noise and worse NEF for the cheap chains.

The offline tests check the machinery on small hand-made cases. The tests on
``results/u3_sensitivity.json`` lock what ``docs/U3_design.md`` section 7 says
about where the headline holds and where it fails; rerun ``make u3-sensitivity``
and update both if the analysis changes.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from neurochain.analysis.u3 import (
    REFERENCE,
    AmplifierStress,
    U3Config,
    amplifier_noise,
    narrowband_frontend,
)
from neurochain.analysis.u3_sensitivity import (
    HEADLINE,
    flicker_netlist,
    flips,
    headline_noise,
)
from neurochain.analysis.u3_sensitivity_plots import headline_text, plot_sensitivity
from neurochain.paths import repo_root, results_dir
from neurochain.power import PowerModel

RESULTS = results_dir() / "u3_sensitivity.json"
HAVE_RESULTS = RESULTS.is_file()


def _case(nef: float, corner: float, winner: str, uw: float, r2: float, meets: bool) -> dict:
    data = {
        "baseline_uw": 19.6,
        "baseline_r2": 0.46,
        "target_r2": 0.437,
        "winner": {"label": winner, "total_uw": uw, "r2": r2},
        "saving": 19.6 / uw,
        "headline": {"r2": r2, "sd": 0.0, "meets_target": meets, "sbp_noise_ratio": 1.2},
    }
    return {"nef": nef, "flicker_corner_hz": corner, "datasets": {"nason": data}}


CASES = [
    _case(4.0, 0.0, "A", 0.48, 0.444, True),
    _case(4.0, 1000.0, "A", 0.48, 0.440, True),
    _case(4.0, 3000.0, "B", 0.66, 0.430, False),
    _case(10.0, 0.0, "B", 0.66, 0.43, False),
    _case(10.0, 1000.0, "B", 0.66, 0.42, False),
    _case(10.0, 3000.0, "C", 1.2, 0.41, False),
]


def test_stress_spares_the_reference_chain() -> None:
    stress = AmplifierStress(nef=10.0, flicker_corner_hz=1000.0)
    model = PowerModel()
    assert amplifier_noise(REFERENCE.i_total_a, model, stress) == (4.0, 0.0)
    assert amplifier_noise(20e-6, model, stress) == (4.0, 0.0)
    assert amplifier_noise(0.25e-6, model, stress) == (10.0, 1000.0)
    assert amplifier_noise(0.25e-6, model, AmplifierStress(flicker_corner_hz=100.0)) == (4.0, 100.0)
    assert amplifier_noise(0.25e-6, model) == (4.0, 0.0)
    assert AmplifierStress().is_baseline and not stress.is_baseline
    # No stress gives exactly U3's amplifier (the one U5, U6 and U7 use).
    assert narrowband_frontend(0.25e-6, model, AmplifierStress()) == narrowband_frontend(
        0.25e-6, model
    )


def test_headline_amplifier_noise_follows_the_hand_estimate() -> None:
    config = U3Config()
    white = headline_noise(AmplifierStress(), config)["amplifier_uv"] ** 2
    for corner in (100.0, 1000.0):
        noisy = headline_noise(AmplifierStress(flicker_corner_hz=corner), config)
        hand = corner * np.log(1000.0 / 300.0) / 700.0
        assert noisy["amplifier_uv"] ** 2 / white - 1.0 == pytest.approx(hand, rel=0.06)
    worse = headline_noise(AmplifierStress(nef=10.0), config)["amplifier_uv"] ** 2
    # The OTA's share scales as NEF squared; the feedback resistor's thermal
    # noise, which a 300 Hz corner puts in the band, does not.
    assert 5.5 < worse / white < (10.0 / 4.0) ** 2


def test_flips_finds_the_first_failing_corner() -> None:
    result = flips(CASES, (0.0, 1000.0, 3000.0))
    nason = result["nason"]
    assert nason["base_winner"] == "A"
    nef4, nef10 = nason["lines"]
    assert nef4 == {
        "nef": 4.0,
        "nef_below_ua": 10.0,
        "winner_changes_at_hz": 3000.0,
        "headline_fails_at_hz": 3000.0,
        "saving_min": pytest.approx(19.6 / 0.66),
        "saving_max": pytest.approx(19.6 / 0.48),
    }
    assert nef10["headline_fails_at_hz"] == 0.0 and nef10["winner_changes_at_hz"] == 0.0


def test_stress_can_spare_the_microampere_amplifiers() -> None:
    model = PowerModel()
    stress = AmplifierStress(nef=10.0, flicker_corner_hz=300.0, nef_below_a=1e-6)
    assert amplifier_noise(0.5e-6, model, stress) == (10.0, 300.0)
    assert amplifier_noise(1e-6, model, stress) == (4.0, 300.0)  # 1/f still applies
    assert amplifier_noise(10e-6, model, stress) == (4.0, 0.0)


def test_figure_and_headline_from_a_small_summary(tmp_path: Path) -> None:
    summary = {"cases": CASES, "flips": flips(CASES, (0.0, 1000.0, 3000.0)),
               "headline_dataset": "nason"}  # fmt: skip
    assert headline_text(summary).endswith("reaches 3000 Hz, or the NEF is 10 or worse")
    path = plot_sensitivity(summary, tmp_path / "s.png")
    assert path.stat().st_size > 20_000


def test_committed_flicker_netlist_matches_the_generator() -> None:
    path = repo_root() / "spice" / "u3_flicker.cir"
    assert path.read_text() == flicker_netlist(), "spice/u3_flicker.cir is stale"
    assert "Rflk" in flicker_netlist() and "kf=" in flicker_netlist()


# ------------------------------------------------- the committed sweep (docs/U3_design.md §7)


@pytest.fixture(scope="module")
def committed() -> dict[str, Any]:
    if not HAVE_RESULTS:
        pytest.skip("results/u3_sensitivity.json not present")
    return dict(json.loads(RESULTS.read_text()))


def test_sweep_is_complete_and_starts_from_u3(committed: dict[str, Any]) -> None:
    assert committed["matches_u3"]
    pairs = {(c["nef"], c["flicker_corner_hz"]) for c in committed["cases"]}
    assert pairs == {(n, f) for n in (4.0, 6.0, 10.0) for f in (0.0, 100.0, 300.0, 1000.0, 3000.0)}
    assert committed["headline"] == HEADLINE.label
    for case in committed["cases"]:
        assert set(case["datasets"]) == {"nason", "nomad_session1", "nomad_session2"}


def _at(committed: dict[str, Any], nef: float, corner: float, below: float = 10.0) -> dict:
    return next(
        c
        for c in committed["cases"]
        if (c["nef"], c.get("nef_below_ua", 10.0), c["flicker_corner_hz"]) == (nef, below, corner)
    )


def test_headline_holds_only_with_nef_4_and_a_low_corner(committed: dict[str, Any]) -> None:
    # The claim in docs/U3_design.md section 7: the 0.48 µW chain still matches
    # the conventional chain with NEF 4 and a corner up to 100 Hz, and not beyond.
    meets = {
        (c["nef"], c["flicker_corner_hz"]): c["datasets"]["nason"]["headline"]["meets_target"]
        for c in committed["cases"]
    }
    assert {k for k, v in meets.items() if v} == {(4.0, 0.0), (4.0, 100.0)}
    lines = committed["flips"]["nason"]["lines"]
    assert all(
        row["headline_fails_at_hz"] == (300.0 if row["nef"] == 4.0 else 0.0) for row in lines
    )
    # At 100 Hz it is a near thing: within one noise-draw SD of the threshold.
    near = _at(committed, 4.0, 100.0)["datasets"]["nason"]
    assert 0 < near["headline"]["r2"] - near["target_r2"] < near["headline"]["sd"]


def test_saving_on_nason_depends_on_where_the_worse_nef_starts(committed: dict[str, Any]) -> None:
    lines = {(r["nef"], r["nef_below_ua"]): r for r in committed["flips"]["nason"]["lines"]}
    assert lines[(4.0, 10.0)]["saving_max"] == pytest.approx(40.6, abs=0.05)
    # Worse NEF only below 1 µA: a 1 µA SBP chain still gives at least 10x.
    assert min(lines[(n, 1.0)]["saving_min"] for n in (6.0, 10.0)) >= 10.0
    assert _at(committed, 10.0, 0.0, 1.0)["datasets"]["nason"]["winner"]["label"] == (
        "sbp, 1 µA, 8 b, 2 kS/s"
    )
    # Worse NEF for every amplifier below 10 µA: down to about 2x.
    assert lines[(10.0, 10.0)]["saving_min"] < 2.5
    # The winner on Nason is SBP in every case but the harshest few.
    features = [c["datasets"]["nason"]["winner"]["feature"] for c in committed["cases"]]
    assert features.count("sbp") >= len(features) - 3


def test_nomad_winners_move_but_stay_cheaper(committed: dict[str, Any]) -> None:
    for name in ("nomad_session1", "nomad_session2"):
        lines = {(r["nef"], r["nef_below_ua"]): r for r in committed["flips"][name]["lines"]}
        assert lines[(4.0, 10.0)]["saving_min"] >= 2.0
        # Its winners use 1 µA or more, so a worse sub-microampere NEF changes nothing.
        for nef in (6.0, 10.0):
            for corner in (0.0, 100.0, 300.0, 1000.0, 3000.0):
                assert (
                    _at(committed, nef, corner, 1.0)["datasets"][name]["winner"]
                    == _at(committed, 4.0, corner)["datasets"][name]["winner"]
                )
