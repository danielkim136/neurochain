"""Figure for the U3 sensitivity analysis: the headline under 1/f noise and worse NEF."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter

from neurochain import viz

NEF_COLORS = {4.0: viz.SERIES[0], 6.0: viz.SERIES[1], 10.0: viz.SERIES[2]}
LIMIT_STYLE = {10.0: "-", 1.0: "--"}
DATASET_TITLES = {
    "nason": "Nason: power of the cheapest match",
    "nomad_session1": "NoMAD session 1: cheapest match (crossings only)",
    "nomad_session2": "NoMAD session 2: cheapest match (crossings only)",
}


def _line(cases: list[dict[str, Any]], nef: float, below: float) -> list[dict[str, Any]]:
    return sorted(
        (c for c in cases if c["nef"] == nef and c.get("nef_below_ua", 10.0) == below),
        key=lambda c: c["flicker_corner_hz"],
    )


def _lines(cases: list[dict[str, Any]]) -> list[tuple[float, float]]:
    return sorted(
        {(c["nef"], c.get("nef_below_ua", 10.0)) for c in cases}, key=lambda k: (k[0], -k[1])
    )


def _corner_axis(ax: Axes, corners: list[float]) -> None:
    ax.set_xticks(range(len(corners)), [f"{c:g}" if c else "none" for c in corners])
    ax.set_xlabel("Amplifier 1/f corner $f_c$ (Hz)")


def headline_text(summary: dict[str, Any]) -> str:
    """Return a finding-first headline written from the results."""
    lines = summary["flips"][summary["headline_dataset"]]["lines"]
    nef4 = next(row for row in lines if row["nef"] == 4.0)
    first = nef4["headline_fails_at_hz"]
    if first is None and all(row["headline_fails_at_hz"] is None for row in lines):
        return (
            "The 0.48 µW chain still matches the conventional chain at every corner and NEF tried"
        )
    if first is None:
        return "At NEF 4 the 0.48 µW chain survives every corner; a worse NEF breaks it"
    broken = sorted(
        {r["nef"] for r in lines if r["nef"] > 4.0 and r["headline_fails_at_hz"] == 0.0}
    )
    worse = f", or the NEF is {broken[0]:g} or worse" if broken else ""
    return f"The 0.48 µW chain stops matching once the 1/f corner reaches {first:g} Hz{worse}"


def plot_sensitivity(summary: dict[str, Any], path: Path) -> Path:
    """Draw the headline chain's R², and each dataset's cheapest match, against corner and NEF."""
    cases = summary["cases"]
    corners = summary["flips"]["corners_hz"]
    name = summary["headline_dataset"]
    lines = _lines(cases)
    x = np.arange(len(corners))
    base = next(c for c in cases if c["nef"] == 4.0 and c["flicker_corner_hz"] == 0.0)
    with viz.figure_style():
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(12.0, 9.0),
            gridspec_kw={"left": 0.07, "right": 0.985, "top": 0.88, "bottom": 0.16,
                         "wspace": 0.22, "hspace": 0.42},
        )  # fmt: skip
        ax = axes[0, 0]
        ref = base["datasets"][name]
        ax.axhline(ref["baseline_r2"], color=viz.INK_SECONDARY, linewidth=1.0)
        ax.axhline(ref["target_r2"], color=viz.INK_SECONDARY, linewidth=1.0, linestyle=":")
        ax.text(x[-1], ref["baseline_r2"], "conventional chain", fontsize=8, va="bottom",
                ha="right", color=viz.INK_SECONDARY)  # fmt: skip
        ax.text(x[-1], ref["target_r2"], "match threshold (95 %)", fontsize=8, va="top",
                ha="right", color=viz.INK_SECONDARY)  # fmt: skip
        for nef in sorted({n for n, _ in lines}):
            line = _line(cases, nef, 10.0)
            r2 = [c["datasets"][name]["headline"]["r2"] for c in line]
            sd = [c["datasets"][name]["headline"]["sd"] for c in line]
            ax.errorbar(x, r2, yerr=sd, marker="o", color=NEF_COLORS.get(nef, viz.INK),
                        label=f"NEF {nef:g}", capsize=2)  # fmt: skip
        _corner_axis(ax, corners)
        ax.set_ylabel("Held-out R², finger velocity")
        ax.legend(loc="lower left", fontsize=8.5)
        viz.panel_label(ax, "Nason: R² of the 0.25 µA SBP chain (0.48 µW)")

        for ax, dataset in zip(axes.flat[1:], DATASET_TITLES, strict=True):
            if dataset not in base["datasets"]:
                ax.set_visible(False)
                continue
            # NEF 4 last and on top: other lines can lie exactly on it.
            curves = {}
            for nef, below in sorted(lines, key=lambda k: k[0] == 4.0):
                line = _line(cases, nef, below)
                uw = [c["datasets"][dataset]["winner"]["total_uw"] for c in line]
                curves[(nef, below)] = uw
                label = f"NEF {nef:g}" + ("" if nef == 4.0 else f" below {below:g} µA")
                ax.plot(x, uw, marker="o", color=NEF_COLORS.get(nef, viz.INK),
                        linestyle=LIMIT_STYLE.get(below, ":"), label=label,
                        zorder=3 if nef == 4.0 else 2)  # fmt: skip
            hidden = [k for k in curves if k[0] != 4.0 and curves[k] == curves.get((4.0, 10.0))]
            if hidden:
                ax.text(x[-1], 0.33, "NEF 6 and 10 below 1 µA lie on NEF 4:\nevery winner here "
                        "uses 1 µA or more", ha="right", va="bottom", fontsize=8,
                        color=viz.INK_SECONDARY)  # fmt: skip
            conventional = base["datasets"][dataset]["baseline_uw"]
            ax.axhline(conventional, color=viz.INK_SECONDARY, linewidth=1.0)
            ax.text(x[-1], conventional * 1.05, "conventional chain", fontsize=8, va="bottom",
                    ha="right", color=viz.INK_SECONDARY)  # fmt: skip
            ax.set_yscale("log")
            ax.set_ylim(0.3, 30.0)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            _corner_axis(ax, corners)
            ax.set_ylabel("µW per channel")
            viz.panel_label(ax, DATASET_TITLES[dataset])
        axes[0, 1].legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=8, ncols=2)

        viz.add_headline(
            fig,
            headline_text(summary),
            "U3 rerun for each case: crossings measured on MEArec with the worse amplifier, SBP noise "
            "from the model, same decoders, cheapest chain within 5 % of the conventional one.",
        )
        viz.add_provenance(
            fig,
            dataset="Nason online finger task (96 ch, SBP and crossings, 50 ms bins); NoMAD sessions "
            "1 and 2 (192 ch, crossings only, 60 ms bins); MEArec Neuronexus-32, seed 0, for the bridge.",
            split="held-out contiguous blocks of trials within each session, 5 folds (U3's ridge "
            "readout); R² is the mean of 3 noise draws, error bars their SD.",
            units="R² of decoded velocity; µW per channel; corner in Hz, the same at every current "
            "below 10 µA. The 10 µA reference keeps NEF 4 and no 1/f; dashed: worse NEF only below 1 µA.",
        )
        return viz.save_figure(fig, path)
