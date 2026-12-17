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
    background_psd,
    narrowband_frontend,
    nason_set,
    wideband_frontend,
)
from neurochain.analysis.u3_sensitivity import (
    HEADLINE,
    flicker_netlist,
    flips,
    headline_noise,
    headline_ridge,
)
from neurochain.analysis.u3_sensitivity_plots import headline_text, plot_sensitivity
from neurochain.data import nason
from neurochain.data.mearec import DEFAULT_FILE, load_mearec, mearec_dir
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
        "corner_scaling": "fixed",
        "winner_changes_at_hz": 3000.0,
        "headline_fails_at_hz": 3000.0,
        "saving_min": pytest.approx(19.6 / 0.66),
        "saving_max": pytest.approx(19.6 / 0.48),
    }
    assert nef10["headline_fails_at_hz"] == 0.0 and nef10["winner_changes_at_hz"] == 0.0


def test_scaled_corner_follows_current() -> None:
    model = PowerModel()
    stress = AmplifierStress(flicker_corner_hz=1000.0, corner_at_a=0.25e-6)
    assert amplifier_noise(0.25e-6, model, stress) == (4.0, 1000.0)
    assert amplifier_noise(1e-6, model, stress) == (4.0, pytest.approx(4000.0))
    assert amplifier_noise(10e-6, model, stress) == (4.0, 0.0)  # the reference is spared


def test_stress_can_spare_the_microampere_amplifiers() -> None:
    model = PowerModel()
    stress = AmplifierStress(nef=10.0, flicker_corner_hz=300.0, nef_below_a=1e-6)
    assert amplifier_noise(0.5e-6, model, stress) == (10.0, 300.0)
    assert amplifier_noise(1e-6, model, stress) == (4.0, 300.0)  # 1/f still applies
    assert amplifier_noise(10e-6, model, stress) == (4.0, 0.0)


def test_figure_and_headline_from_a_small_summary(tmp_path: Path) -> None:
    wiener = {"r2": 0.47, "conventional_r2": 0.48, "share": 0.98, "meets_target": True,
              "difference": -0.01, "low": -0.03, "high": 0.01}  # fmt: skip
    cases = [dict(c) for c in CASES]
    for c in cases:
        c["datasets"]["nason"]["headline"]["wiener"] = wiener
    scan = {"target_r2": 0.437, "fails_at_corner_hz": 150.0, "fails_at_nef": 4.45,
            "corners": [{"corner_hz": f} for f in (0.0, 100.0, 150.0, 200.0)]}  # fmt: skip
    summary = {"cases": cases, "flips": flips(cases, (0.0, 1000.0, 3000.0)),
               "headline_dataset": "nason", "scan": scan}  # fmt: skip
    assert headline_text(summary) == (
        "The 0.48 µW chain stops matching at a 1/f corner between 100 and 150 Hz "
        "or a white-noise NEF of 4.45"
    )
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
    corners = (0.0, 100.0, 300.0, 1000.0, 3000.0)
    fixed = {
        (c["nef"], c["nef_below_ua"], c["flicker_corner_hz"])
        for c in committed["cases"]
        if c["corner_scaling"] == "fixed"
    }
    assert fixed == {(4.0, 10.0, f) for f in corners} | {
        (n, b, f) for n in (6.0, 10.0) for b in (1.0, 10.0) for f in corners
    }
    scaled = [c for c in committed["cases"] if c["corner_scaling"] != "fixed"]
    assert sorted(c["flicker_corner_hz"] for c in scaled) == [100.0, 300.0, 1000.0, 3000.0]
    assert all(c["nef"] == 4.0 for c in scaled)
    assert committed["headline"] == HEADLINE.label
    for case in committed["cases"]:
        assert set(case["datasets"]) == {"nason", "nomad_session1", "nomad_session2"}


def _at(
    committed: dict[str, Any],
    nef: float,
    corner: float,
    below: float = 10.0,
    scaling: str = "fixed",
) -> dict:
    return next(
        c
        for c in committed["cases"]
        if (c["nef"], c["nef_below_ua"], c["corner_scaling"], c["flicker_corner_hz"])
        == (nef, below, scaling, corner)
    )


def test_headline_holds_only_with_nef_4_and_a_low_corner(committed: dict[str, Any]) -> None:
    # docs/U3_design.md section 7.4: with U3's ridge readout the 0.48 µW chain
    # matches with NEF 4 and a corner up to 100 Hz on the coarse grid ...
    meets = {
        (c["nef"], c["flicker_corner_hz"]): c["datasets"]["nason"]["headline"]["meets_target"]
        for c in committed["cases"]
        if c["corner_scaling"] == "fixed"
    }
    assert {k for k, v in meets.items() if v} == {(4.0, 0.0), (4.0, 100.0)}
    # ... and the fine scan puts the first miss at 140 Hz or a white-noise NEF of 4.4.
    scan = committed["scan"]
    assert (scan["fails_at_corner_hz"], scan["fails_at_nef"]) == (140.0, 4.4)
    # At 100 Hz the margin is far inside the paired interval of the difference.
    near = _at(committed, 4.0, 100.0)["datasets"]["nason"]
    margin = near["headline"]["r2"] - near["target_r2"]
    wiener = near["headline"]["wiener"]
    assert 0 < margin < (wiener["high"] - wiener["low"]) / 10


def test_wiener_filter_moves_the_flip(committed: dict[str, Any]) -> None:
    # A better-tuned linear decoder still matches at 300 Hz, not at 1 kHz or NEF 6.
    def share(nef: float, corner: float) -> dict:
        return dict(_at(committed, nef, corner)["datasets"]["nason"]["headline"]["wiener"])

    assert share(4.0, 300.0)["meets_target"] and share(4.0, 300.0)["high"] > 0
    assert not share(4.0, 1000.0)["meets_target"] and share(4.0, 1000.0)["high"] < 0
    assert not share(6.0, 0.0)["meets_target"] and share(6.0, 0.0)["high"] < 0


def test_saving_on_nason_depends_on_where_the_worse_nef_starts(committed: dict[str, Any]) -> None:
    lines = {
        (r["nef"], r["nef_below_ua"], r["corner_scaling"]): r
        for r in committed["flips"]["nason"]["lines"]
    }
    assert lines[(4.0, 10.0, "fixed")]["saving_max"] == pytest.approx(40.6, abs=0.05)
    # Worse NEF only below 1 µA: a 1 µA SBP chain still gives at least 10x.
    assert min(lines[(n, 1.0, "fixed")]["saving_min"] for n in (6.0, 10.0)) >= 10.0
    assert _at(committed, 10.0, 0.0, 1.0)["datasets"]["nason"]["winner"]["label"] == (
        "sbp, 1 µA, 8 b, 2 kS/s"
    )
    # Worse NEF for every amplifier below 10 µA: down to about 2x.
    assert lines[(10.0, 10.0, "fixed")]["saving_min"] < 2.5


def test_a_corner_quoted_at_250_na_hurts_the_replacements(committed: dict[str, Any]) -> None:
    # Review finding 1: scaled from 0.25 µA, the corner grows with current, so
    # at 1 kHz no SBP chain below 10 µA matches and the saving falls to 8x.
    nason = _at(committed, 4.0, 1000.0, scaling="at 0.25 µA")["datasets"]["nason"]
    assert nason["winner"]["label"] == "both, 1 µA, 8 b, 30 kS/s"
    assert nason["cheapest_by_feature"]["sbp"]["i_total_ua"] == 10.0
    assert nason["saving"] == pytest.approx(8.0, abs=0.05)
    at_3k = _at(committed, 4.0, 3000.0, scaling="at 0.25 µA")["datasets"]["nason"]
    assert at_3k["saving"] < 1.2


def test_sbp_alone_is_never_dearer_than_crossings_alone(committed: dict[str, Any]) -> None:
    # The "Holds" bullet of docs/U3_design.md section 7.5, case by case.
    for case in committed["cases"]:
        cheapest = case["datasets"]["nason"]["cheapest_by_feature"]
        assert cheapest["sbp"]["total_uw"] <= cheapest["crossings"]["total_uw"]


def test_nomad_winners_move_but_stay_cheaper(committed: dict[str, Any]) -> None:
    steps = {"nomad_session1": [2.0, 5.0], "nomad_session2": [1.0, 2.0, 5.0]}
    for name, currents in steps.items():
        lines = {
            (r["nef"], r["nef_below_ua"], r["corner_scaling"]): r
            for r in committed["flips"][name]["lines"]
        }
        assert lines[(4.0, 10.0, "fixed")]["saving_min"] >= 2.0
        assert lines[(10.0, 10.0, "fixed")]["saving_max"] < 1.2  # the harsh bound
        path = [
            _at(committed, 4.0, f)["datasets"][name]["winner"]["i_total_ua"]
            for f in (0.0, 100.0, 300.0, 1000.0, 3000.0)
        ]
        assert sorted(set(path)) == currents
        # Its winners use 1 µA or more, so a worse sub-microampere NEF changes nothing.
        for nef in (6.0, 10.0):
            for corner in (0.0, 100.0, 300.0, 1000.0, 3000.0):
                assert (
                    _at(committed, nef, corner, 1.0)["datasets"][name]["winner"]
                    == _at(committed, 4.0, corner)["datasets"][name]["winner"]
                )


def test_measured_nef_includes_the_flicker_noise() -> None:
    # Review finding 6: the sweep's NEF sets the white noise only. The NEF a
    # datasheet would quote integrates the 1/f part as well.
    model = PowerModel()

    def measured(corner: float = 0.0, nef: float | None = None) -> float:
        stress = AmplifierStress(nef=nef, flicker_corner_hz=corner)
        return narrowband_frontend(HEADLINE.i_total_a, model, stress).nef()

    assert measured() == pytest.approx(3.525, abs=1e-3)
    assert measured(1000.0) == pytest.approx(5.50, abs=0.01)
    # Both flips of the fine scan sit at the same measured NEF, about 3.85:
    # last pass and first miss bracket it whichever way the noise is added.
    assert measured(130.0) < 3.85 < measured(140.0)
    assert measured(nef=4.35) < 3.85 < measured(nef=4.4)
    wide = wideband_frontend(2e-6, model, AmplifierStress(flicker_corner_hz=1000.0))
    assert wide.nef() == pytest.approx(5.30, abs=0.01)


HAVE_MEAREC = (mearec_dir() / DEFAULT_FILE).is_file()
HAVE_NASON = (nason.nason_dir() / nason.ONLINE_FILE).is_file()


@pytest.mark.data
@pytest.mark.skipif(not (HAVE_MEAREC and HAVE_NASON), reason="MEArec or Nason data absent")
def test_committed_headline_is_not_stale(committed: dict[str, Any]) -> None:
    """Recompute the headline R² of four cases from the current code (review finding 7)."""
    config = U3Config()
    background = background_psd(load_mearec(), config.reference_noise_uv)
    data = nason_set()
    for nef, corner in ((4.0, 0.0), (4.0, 100.0), (4.0, 300.0), (6.0, 0.0)):
        stress = AmplifierStress(nef=None if nef == 4.0 else nef, flicker_corner_hz=corner)
        stored = _at(committed, nef, corner)["datasets"]["nason"]["headline"]["r2"]
        assert headline_ridge(config, stress, background, data)["mean"] == pytest.approx(
            stored, abs=1e-9
        )
