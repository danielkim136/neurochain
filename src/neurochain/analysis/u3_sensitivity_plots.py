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


def _key(case: dict[str, Any]) -> tuple[float, float, str]:
    return (case["nef"], case.get("nef_below_ua", 10.0), case.get("corner_scaling", "fixed"))


def _line(cases: list[dict[str, Any]], key: tuple[float, float, str]) -> list[dict[str, Any]]:
    line = [c for c in cases if _key(c) == key]
    if key[2] != "fixed":  # a zero corner is the same case under either scaling
        line += [
            c for c in cases if _key(c) == (key[0], key[1], "fixed") and not c["flicker_corner_hz"]
        ]
    return sorted(line, key=lambda c: c["flicker_corner_hz"])


def _lines(cases: list[dict[str, Any]]) -> list[tuple[float, float, str]]:
    return sorted({_key(c) for c in cases}, key=lambda k: (k[0], -k[1], k[2] != "fixed"))


def _corner_axis(ax: Axes, corners: list[float]) -> None:
    ax.set_xticks(range(len(corners)), [f"{c:g}" if c else "none" for c in corners])
    ax.set_xlabel("Amplifier 1/f corner $f_c$ (Hz)")


def _label(key: tuple[float, float, str]) -> str:
    nef, below, scaling = key
    text = f"NEF {nef:g}" + ("" if nef == 4.0 else f" below {below:g} µA")
    return text + ("" if scaling == "fixed" else f", corner scaled from {scaling[3:]}")


def headline_text(summary: dict[str, Any]) -> str:
    """Return a finding-first headline written from the fine scans."""
    scan = summary["scan"]
    corner, nef = scan["fails_at_corner_hz"], scan["fails_at_nef"]
    if corner is None and nef is None:
        return "The 0.48 µW chain matches the conventional chain over the whole scan"
    corners = [p["corner_hz"] for p in scan["corners"]]
    last_ok = max((c for c in corners if corner is None or c < corner), default=0.0)
    parts = []
    if corner is not None:
        parts.append(f"a 1/f corner between {last_ok:g} and {corner:g} Hz")
    if nef is not None:
        parts.append(f"a white-noise NEF of {nef:g}")
    return "The 0.48 µW chain stops matching at " + " or ".join(parts)


def plot_sensitivity(summary: dict[str, Any], path: Path) -> Path:
    """Draw the headline chain's accuracy, and each dataset's cheapest match, against corner."""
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
            figsize=(12.0, 9.4),
            gridspec_kw={"left": 0.07, "right": 0.985, "top": 0.88, "bottom": 0.17,
                         "wspace": 0.22, "hspace": 0.42},
        )  # fmt: skip
        ax = axes[0, 0]
        ax.axhline(0.95, color=viz.INK_SECONDARY, linewidth=1.0, linestyle=":")
        ax.text(x[-1], 0.95, "match threshold (95 %)", fontsize=8, va="bottom", ha="right",
                color=viz.INK_SECONDARY)  # fmt: skip
        for nef in sorted({k[0] for k in lines}):
            line = _line(cases, (nef, 10.0, "fixed"))
            head = [c["datasets"][name]["headline"] for c in line]
            ref = line[0]["datasets"][name]["baseline_r2"]
            color = NEF_COLORS.get(nef, viz.INK)
            ax.plot(x, [h["r2"] / ref for h in head], marker="o", color=color,
                    label=f"NEF {nef:g}, U3 ridge readout")  # fmt: skip
            wiener = [h["wiener"] for h in head]
            ax.errorbar(x, [w["share"] for w in wiener],
                        yerr=[[(w["difference"] - w["low"]) / w["conventional_r2"] for w in wiener],
                              [(w["high"] - w["difference"]) / w["conventional_r2"] for w in wiener]],
                        marker="s", markerfacecolor=viz.SURFACE, color=color, linestyle="--",
                        capsize=2, label=f"NEF {nef:g}, Wiener filter")  # fmt: skip
        _corner_axis(ax, corners)
        ax.set_ylabel("share of the conventional chain's R²")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.legend(loc="lower left", fontsize=7.5, ncols=2)
        viz.panel_label(ax, "Nason: the 0.25 µA SBP chain (0.48 µW)")

        for ax, dataset in zip(axes.flat[1:], DATASET_TITLES, strict=True):
            if dataset not in base["datasets"]:
                ax.set_visible(False)
                continue
            curves = {}
            for key in sorted(lines, key=lambda k: k[0] == 4.0 and k[2] == "fixed"):
                line = _line(cases, key)
                uw = [c["datasets"][dataset]["winner"]["total_uw"] for c in line]
                curves[key] = uw
                style = LIMIT_STYLE.get(key[1], ":") if key[2] == "fixed" else ":"
                ax.plot(x, uw, marker="o" if key[2] == "fixed" else "^",
                        color=NEF_COLORS.get(key[0], viz.INK), linestyle=style, label=_label(key),
                        zorder=3 if key == (4.0, 10.0, "fixed") else 2)  # fmt: skip
            nef4 = curves.get((4.0, 10.0, "fixed"))
            hidden = [k for k in curves if k[0] != 4.0 and k[2] == "fixed" and curves[k] == nef4]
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
        axes[0, 1].legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=7.5, ncols=2)

        viz.add_headline(
            fig,
            headline_text(summary),
            "U3 rerun for each case: crossings measured on MEArec with the worse amplifier, SBP noise "
            "from the model, cheapest chain within 5 % of the conventional one.",
        )
        viz.add_provenance(
            fig,
            dataset="Nason online finger task (96 ch, SBP and crossings, 50 ms bins); NoMAD sessions "
            "1 and 2 (192 ch, crossings only, 60 ms bins); MEArec Neuronexus-32, seed 0, for the bridge.",
            split="held-out contiguous blocks of trials, 5 folds. Ridge: U3's readout, mean of 3 noise "
            "draws. Wiener: U4's filter, first draw, bars = 95 % paired trial-resampling interval.",
            units="share of R²; µW per channel; 1/f corner in Hz below 10 µA (triangles: quoted at "
            "0.25 µA, scaled with current); white-noise NEF; 10 µA keeps NEF 4, no 1/f; "
            "dashed: worse NEF below 1 µA only.",
        )
        return viz.save_figure(fig, path)
