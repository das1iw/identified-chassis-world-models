"""Regenerate the revised vector figures from the archived figure inputs."""

from pathlib import Path
from statistics import median
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent
sys.path[:0] = [str(ARCHIVE / "figures_v17"), str(ARCHIVE / "figures_v18")]

import make_result_figures as results
from make_figures import read, training
import make_figures as previous

from chassis_figure import chassis_figure
from figure_overview.make_overview import draw_overview


BLUE, DARK, GREY, GRID = "#235582", "#202830", "#636b73", "#e0e4e7"


def lap_completion(data):
    cells = data["transfer"]
    cohorts = [[c for c in cells if c["unseen"] == unseen] for unseen in (False, True)]
    models = [
        ("identified", "Identified", BLUE, ""),
        ("datasheet", "Datasheet (standard ranges)", "white", ""),
        ("wide", "Datasheet (wide ranges)", "#a8bac8", "///"),
        ("default", "Default", "#d9dce0", ""),
    ]
    fig, ax = plt.subplots(figsize=(3.49, 2.62))
    fig.subplots_adjust(left=0.18, right=0.98, top=0.77, bottom=0.13)
    width = 0.185
    for j, (model, label, color, hatch) in enumerate(models):
        counts = [results.counts(group, model) for group in cohorts]
        x = np.arange(len(cohorts)) + (j - 1.5) * width
        rates = [k / n for k, n in counts]
        ax.bar(x, rates, width=width * 0.88, facecolor=color, edgecolor=DARK,
               linewidth=0.65, hatch=hatch, label=label, zorder=3)
        for center, (k, n), rate in zip(x, counts, rates):
            ax.annotate(f"{k}/{n}", (center, rate), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    ax.set(ylim=(0, 1.13), yticks=np.linspace(0, 1, 5),
           xticks=[0, 1], ylabel="Runs with a flying lap")
    ax.set_xticklabels(["Development", "Unseen circuits"])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.025), ncol=2,
              fontsize=7.4, handlelength=1.6, columnspacing=0.8)
    return fig


def peak_braking_force(data):
    swap = data["gt3_swap"]
    speed = np.linspace(20, 70, 101)
    fig, ax = plt.subplots(figsize=(3.49, 1.95))
    fig.subplots_adjust(left=0.16, right=0.96, bottom=0.23, top=0.94)
    for base, exchanged, label, color, style in [
        ("D", "ID", "Datasheet capacity", GREY, "--"),
        ("I", "DGL", "Identified capacity", BLUE, "-"),
    ]:
        force = results.front_capacity(swap[base]["front_axle"], speed)
        np.testing.assert_allclose(
            force, results.front_capacity(swap[exchanged]["front_axle"], speed),
            rtol=0, atol=1e-10,
        )
        ax.plot(speed, force, color=color, ls=style, lw=1.35, label=label)
    ax.set(xlim=(20, 70), ylim=(8, 15), yticks=[8, 10, 12, 14],
           xlabel="Vehicle speed (m/s)", ylabel="Braking force (kN)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(loc="upper left", fontsize=8, handlelength=2)
    return fig


def corkscrew(data):
    profile = data["crest_profile"]
    s = np.asarray(profile["s"])
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(3.49, 3.61))
    fig.subplots_adjust(left=0.17, right=0.96, top=0.87, bottom=0.115, hspace=0.18)
    axes[0].plot(s, profile["z"], color=DARK, lw=1.2)
    axes[0].annotate("Brow", (2459, np.interp(2459, s, profile["z"])),
                     xytext=(5, 3), textcoords="offset points", va="bottom")
    for key, color, style, label in [
        ("flat", GREY, "--", "Flat map"),
        ("height", BLUE, "-", "Elevated map"),
    ]:
        for i, run in enumerate(data[key]):
            axes[1].plot(run["distance_m"], run["speed_kmh"], color=color, ls=style,
                         lw=0.95, label=label if i == 0 else None)
            axes[2].plot(run["distance_m"], run["load_over_weight"], color=color, ls=style,
                         lw=0.95)
    capacity = np.cos(np.arctan(profile["grade"])) + 24**2 * np.asarray(profile["kv"]) / 9.80665
    axes[2].plot(s, capacity.clip(0.03, 1.6), color=DARK, ls=":", lw=1.35,
                 label="Capacity factor")
    for ax, label in zip(axes, ["Elevation (m)", "Speed (km/h)", "Load ratio"]):
        ax.set(ylabel=label, xlim=(2340, 2560))
        ax.axvline(2459, color="#a6aab1", lw=0.7, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.55)
        ax.yaxis.set_label_coords(-0.16, 0.5)
    axes[0].set_yticks([25, 30, 35, 40])
    axes[1].set_yticks([0, 50, 100, 150])
    axes[2].set_yticks([0, 1, 2, 3])
    axes[2].set_xlabel("Distance along the racing line (m)")
    flat_and_height, labels = axes[1].get_legend_handles_labels()
    capacity_handle = axes[2].get_legend_handles_labels()[0]
    fig.legend(flat_and_height + capacity_handle, labels + ["Capacity factor"],
               loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=3, fontsize=7.5,
               handlelength=1.65, columnspacing=0.9)
    return fig


def main():
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8.5,
                         "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    previous.RUST = GREY
    previous.STYLES[1] = (GREY, "--")
    measures = read(ARCHIVE / "figures_v18" / "result_inputs.json")
    telemetry = read(ARCHIVE / "figures_v17" / "figure_data.json")
    figures = {
        "overview": draw_overview(),
        "vehicle": chassis_figure(),
        "training": training(telemetry),
        "lap_completion": lap_completion(measures),
        "braking_capacity": peak_braking_force(measures),
        "corkscrew": corkscrew(telemetry),
    }
    for name, fig in figures.items():
        fig.savefig(HERE / "images" / (name + ".pdf"), dpi=400,
                    metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
