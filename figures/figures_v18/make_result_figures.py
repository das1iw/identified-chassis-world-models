"""Create the three results figures for the racing manuscript.

Run 'python make_result_figures.py' beside result_inputs.json to redraw the
vector PDFs and PNG previews when the external Corkscrew inputs are available.
That scene requires a crest_profile entry in ../figures_v17/figure_data.json and
laguna_approach.jpg and laguna_descent.jpg beside this script; none of these is
included in the portable release. Passing both --results <experiments/results>
and --ac-data <ac270> refreshes the portable inputs and re-extracts the crops
from the original captures, but does not add crest_profile. The top-level
figures/regenerate_figures.py wrapper instead supplies the elevation profile
from external simulator data and draws the Corkscrew analysis without the
photographic panels.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
INK = "#19272e"
SLATE = "#526068"
GRID = "#cdd6d9"
BLUE = "#006997"
RUST = "#a64710"
HEAT = LinearSegmentedColormap.from_list("completion", ["#f4f6f5", "#a9cdc7", "#266965"])
MODELS = ("default", "datasheet", "wide", "identified")
CAR_NAMES = {"gt3": "GT3", "tatuus2": "Tatuus", "miata": "Miata"}
TRACK_NAMES = {
    "monza": "Monza",
    "laguna": "Laguna Seca",
    "silverstone": "Silverstone",
    "imola": "Imola",
    "spa": "Spa",
    "mugello": "Mugello",
}
PARAM_FILES = {
    "I": "cwm286/C2LFm286_params.json",
    "D": "cwm344/datasheet/D_gt3.json",
    "DGL": "cwm349/params/DGL_gt3.json",
    "ID": "cwm349/params/ID_gt3.json",
}
FRONT_KEYS = ("Fz0_fl", "Fz0_fr", "kv2_fl", "kv2_fr", "mu0_f", "lamx_f", "e_f")
SCENES = (
    (
        "laguna_approach",
        "gt3_laguna_s401_004_141118.png",
        "234658a3876462b05056dbeb30c49c69bf749cdf834bc6b3eeb8ed8a36bd57ad",
        2430,
        "A",
        "Approach to the left turn",
    ),
    (
        "laguna_descent",
        "gt3_laguna_s401_014_141249.png",
        "8e5d32eab7b0bbc7cfc7682a933bd580a780fd504b7af19b1a06e3b205b2a22e",
        2480,
        "B",
        "Right-hand descent",
    ),
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "axes.edgecolor": SLATE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "legend.frameon": False,
    }
)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def refresh(results, ac):
    """Read frozen scores. A null time means no eligible flying lap."""
    narrow = load(results / "wm4_344/score_v1.json")
    wide = load(results / "wm4_348/score_v1.json")["W1"]
    transfer = []
    for cell, both in wide["per_cell"].items():
        car, track = cell.split("_")
        sheet = narrow["H1"]["per_cell"][cell]
        default = narrow["H2"]["per_cell"][cell]
        if sheet["I"] != both["I"]:
            raise ValueError(f"Identified reference differs between studies for {cell}")
        seed0 = 601 if default["new_U"] else 501
        laps = {
            "default": default["U"],
            "datasheet": sheet["D"],
            "wide": both["W"],
            "identified": both["I"],
        }
        if len({len(v) for v in laps.values()}) != 1:
            raise ValueError(f"Incomplete seed alignment for {cell}")
        transfer.append(
            {
                "car": car,
                "track": track,
                "unseen": default["new_U"],
                "seeds": list(range(seed0, seed0 + len(both["I"]))),
                "median_laps_s": laps,
            }
        )

    exchange = load(results / "wm4_349/score_v1.json")
    swap = {}
    for arm, path in PARAM_FILES.items():
        params = load(ac / path)
        selected = {k: params[k] for k in FRONT_KEYS}
        completed = {
            track: [
                exchange["runs"][arm][f"gt3_{track}_s{s}"]["lapped"] for s in range(501, 506)
            ]
            for track in ("monza", "laguna")
        }
        swap[arm] = {
            "parameter_file": path,
            "front_axle": selected,
            "completion_seeds_501_to_505": completed,
        }
    return {"transfer": transfer, "gt3_swap": swap}


def paired_differences(cell):
    laps = cell["median_laps_s"]
    return [
        100 * (w - i) / i
        for w, i in zip(laps["wide"], laps["identified"])
        if w is not None and i is not None
    ]


def counts(cells, model):
    values = [t for c in cells for t in c["median_laps_s"][model]]
    return sum(t is not None for t in values), len(values)


def model_transfer(data):
    """Align completion counts and conditional pace by car/circuit."""
    fig = plt.figure(figsize=(7.15, 3.24))
    names = fig.add_axes([0.005, 0.145, 0.205, 0.715])
    rates = fig.add_axes([0.213, 0.145, 0.347, 0.715])
    pace = fig.add_axes([0.635, 0.145, 0.352, 0.715])
    for ax in (names, rates, pace):
        ax.set_ylim(12.65, -0.65)
    names.set_xlim(0, 1)
    names.axis("off")
    rates.set_xlim(-0.5, 3.5)
    rates.axis("off")
    pace.set(xlim=(-2, 8.3), xticks=[-2, 0, 2, 4, 6, 8], yticks=[])
    pace.spines["left"].set_visible(False)
    pace.grid(axis="x", color=GRID, linewidth=0.46, zorder=0)
    pace.axvline(0, color=INK, lw=0.88, zorder=1)
    pace.text(
        0,
        -0.82,
        "Positive values mean a slower datasheet lap",
        va="bottom",
        transform=pace.get_yaxis_transform(),
        fontsize=7.2,
        color=SLATE,
    )
    pace.set_xlabel("Wide datasheet relative to identified (%)", fontsize=8, labelpad=2)

    fig.text(0.005, 0.985, "(a) Target lap completion", va="top", weight="bold", fontsize=9.5)
    fig.text(
        0.635, 0.985, "(b) Paired lap-time difference", va="top", weight="bold", fontsize=9.5
    )
    headings = ("Default", "Datasheet\nstandard", "Datasheet\nwide", "Identified")
    for j, title in enumerate(headings):
        rates.text(j, -0.83, title, ha="center", va="bottom", fontsize=7.3, linespacing=1.03)

    cells = data["transfer"]
    blocks = [
        ("Development", [c for c in cells if not c["unseen"]]),
        ("Unseen circuits", [c for c in cells if c["unseen"]]),
    ]
    position = 0.0
    for title, group in blocks:
        names.text(0, position, title, va="center", fontsize=8.2, weight="bold")
        for j, model in enumerate(MODELS):
            k, n = counts(group, model)
            rates.text(
                j, position, f"{k}/{n}", ha="center", va="center", fontsize=7.5, weight="bold"
            )
        position += 0.92
        for index, cell in enumerate(group):
            if index % 2 == 0:
                pace.axhspan(position - 0.45, position + 0.45, color="#f0f4f4", lw=0, zorder=-2)
            label = f"{CAR_NAMES[cell['car']]} · {TRACK_NAMES[cell['track']]}"
            names.text(0.035, position, label, va="center", fontsize=7.5)
            for j, model in enumerate(MODELS):
                k, n = counts([cell], model)
                rates.add_patch(
                    Rectangle(
                        (j - 0.49, position - 0.43), 0.98, 0.86, fc=HEAT(k / n), ec="none"
                    )
                )
                rates.text(
                    j,
                    position,
                    f"{k}/{n}",
                    ha="center",
                    va="center",
                    fontsize=7.4,
                    color="white" if k / n >= 0.68 else INK,
                )
            ds = paired_differences(cell)
            # Offsets only separate marks; the order follows the paired seeds.
            offsets = np.linspace(-0.21, 0.21, len(ds)) if len(ds) > 1 else [0]
            for delta, offset in zip(ds, offsets):
                pace.plot(
                    delta,
                    position + offset,
                    "o",
                    ms=3.9,
                    mfc=BLUE,
                    mec="white",
                    mew=0.4,
                    zorder=3,
                )
            position += 0.95
        position += 0.45
    total_y = 12.15
    names.text(0, total_y, "All combinations", va="center", fontsize=8.1, weight="bold")
    for j, m in enumerate(MODELS):
        k, n = counts(cells, m)
        rates.text(
            j, total_y, f"{k}/{n}", ha="center", va="center", fontsize=7.6, weight="bold"
        )
    all_pairs = [v for c in cells for v in paired_differences(c)]
    mid = median(all_pairs)
    pace.plot(mid, total_y, marker="D", ms=4.7, color=RUST, zorder=4)
    pace.text(
        mid + 0.37, total_y, f"Median  +{mid:.1f}%", va="center", fontsize=7.3, color=RUST
    )
    return fig


def front_capacity(params, speed):
    """Peak pure-longitudinal force at unit road grip, zero load transfer, in kN."""
    total = np.zeros_like(speed, dtype=float)
    for wheel in ("fl", "fr"):
        load_n = np.maximum(50, params["Fz0_" + wheel] + params["kv2_" + wheel] * speed**2)
        mu = params["mu0_f"] * np.maximum(0.05, load_n / 3500.0) ** params["e_f"]
        total += params["lamx_f"] * mu * load_n
    return total / 1000


def capacity_swap(data):
    """Show which predicted force curve each group of controllers trained with."""
    swap = data["gt3_swap"]
    fig = plt.figure(figsize=(3.49, 3.10))
    fig.text(
        0.017,
        0.987,
        "(a) Modeled front-axle braking capacity",
        va="top",
        weight="bold",
        fontsize=8.8,
    )
    ax = fig.add_axes([0.155, 0.585, 0.80, 0.30])
    v = np.linspace(20, 70, 101)
    for arm, other, label, col, style in [
        ("D", "ID", "Datasheet", RUST, "--"),
        ("I", "DGL", "Identified", BLUE, "-"),
    ]:
        cap = front_capacity(swap[arm]["front_axle"], v)
        if not np.allclose(
            cap, front_capacity(swap[other]["front_axle"], v), rtol=0, atol=1e-10
        ):
            raise ValueError("The exchanged capacity does not match its donor.")
        ax.plot(v, cap, color=col, ls=style, label=label, lw=1.4)
    ax.set(
        xlim=(20, 70),
        xticks=[20, 30, 40, 50, 60, 70],
        ylim=(8.5, 14.7),
        yticks=[9, 11, 13],
        ylabel="Force (kN)",
        xlabel="Vehicle speed (m/s)",
    )
    ax.xaxis.labelpad = 1.3
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.legend(loc="upper left", fontsize=7.4, handlelength=1.6, borderaxespad=0.1)
    fig.text(0.017, 0.429, "(b) Runs with a flying lap", weight="bold", fontsize=8.8)
    tab = fig.add_axes([0.015, 0.025, 0.97, 0.34], xlim=(0, 3.4), ylim=(0, 2.3))
    tab.axis("off")
    tab.text(
        2.10,
        2.25,
        "Friction and vertical-load parameters",
        ha="center",
        va="center",
        fontsize=7.2,
    )
    tab.text(0.02, 1.8, "Rest of car", va="center", fontsize=7.4)
    for x, l, col in [(1.53, "Datasheet", RUST), (2.72, "Identified", BLUE)]:
        tab.text(x, 1.8, l, ha="center", va="center", weight="bold", fontsize=7.7, color=col)
    for y, base, arms in [(1.1, "Datasheet", ("D", "DGL")), (0.35, "Identified", ("ID", "I"))]:
        tab.text(0.02, y, base, va="center", fontsize=7.8)
        for x, arm in zip((1.53, 2.72), arms):
            flags = swap[arm]["completion_seeds_501_to_505"]
            successes = sum(sum(row) for row in flags.values())
            n = sum(len(row) for row in flags.values())
            tab.add_patch(
                Rectangle((x - 0.56, y - 0.35), 1.12, 0.70, fc=HEAT(successes / n), ec="none")
            )
            tab.text(
                x,
                y,
                f"{successes}/{n}",
                va="center",
                ha="center",
                fontsize=9.1,
                weight="bold",
                color="white" if successes / n >= 0.68 else INK,
            )
    return fig


def extract_scenes(ac):
    for name, source, digest, *_ in SCENES:
        path = ac / "cwm323/shots/gt3_laguna_s401" / source
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source image for {name}")
        with Image.open(path) as im:
            im.crop((11, 45, 1291, 765)).convert("RGB").save(
                HERE / (name + ".jpg"), quality=93, subsampling=0
            )


def corkscrew_scene():
    data = load(HERE.parent / "figures_v17/figure_data.json")
    fig = plt.figure(figsize=(7.15, 3.05))
    for (name, _, _, distance, tag, label), bottom in zip(SCENES, [0.536, 0.035]):
        photo = fig.add_axes([0.004, bottom, 0.342, 0.451])
        with Image.open(HERE / (name + ".jpg")) as im:
            photo.imshow(np.asarray(im), interpolation="none")
        photo.axis("off")
        photo.text(
            0.012,
            0.017,
            f"{tag}   {label}  ·  {distance/1000:.2f} km",
            transform=photo.transAxes,
            color="white",
            fontsize=7.8,
            va="bottom",
            bbox=dict(facecolor="#16232b", edgecolor="none", pad=2.6, alpha=0.93),
        )

    axes = [
        fig.add_axes([0.468, y, 0.52, height])
        for y, height in ((0.697, 0.214), (0.429, 0.195), (0.142, 0.213))
    ]
    profile = data["crest_profile"]
    s = np.asarray(profile["s"])
    axes[0].plot(s, profile["z"], color=INK, lw=1.3)
    for _, _, _, distance, tag, _ in SCENES:
        z = np.interp(distance, s, profile["z"])
        axes[0].plot(distance, z, marker="o", color=INK, ms=3.2)
        axes[0].annotate(
            tag,
            (distance, z),
            xytext=(4, 1),
            textcoords="offset points",
            weight="bold",
            fontsize=8,
            color=INK,
        )
    axes[0].text(
        2462,
        0.94,
        "Brow",
        transform=axes[0].get_xaxis_transform(),
        fontsize=7.2,
        va="top",
        color=SLATE,
    )
    for key, color, style in (("flat", RUST, "--"), ("height", BLUE, "-")):
        for run in data[key]:
            axes[1].plot(run["distance_m"], run["speed_kmh"], color=color, ls=style, lw=0.95)
            axes[2].plot(
                run["distance_m"], run["load_over_weight"], color=color, ls=style, lw=0.88
            )
    factor = np.cos(np.arctan(profile["grade"])) + 24**2 * np.asarray(profile["kv"]) / 9.80665
    axes[2].plot(s, factor.clip(0.03, 1.6), color=INK, ls=":", lw=1.5)
    for i, (ax, label) in enumerate(
        zip(axes, ("Elevation\n(m)", "Speed\n(km/h)", "Load ratio\nor factor"))
    ):
        ax.set(xlim=(2340, 2560), xticks=[2350, 2400, 2450, 2500, 2550], ylabel=label)
        ax.grid(axis="y", color=GRID, linewidth=0.46)
        ax.axvline(2459, color=SLATE, lw=0.65, alpha=0.65, zorder=0)
        ax.tick_params(axis="x", labelbottom=i == 2, bottom=i == 2, pad=2)
        ax.yaxis.set_label_coords(-0.134, 0.5)
    axes[-1].set_xlabel("Distance along the racing line (m)", labelpad=1.8)
    axes[0].set_yticks([25, 30, 35, 40])
    axes[1].set_yticks([0, 50, 100, 150])
    axes[2].set_yticks([0, 1, 2, 3])
    handles = [
        Line2D([], [], color=color, ls=style, lw=1.4, label=label)
        for color, style, label in (
            (RUST, "--", "Flat map"),
            (BLUE, "-", "Height map"),
            (INK, ":", "Capacity factor"),
        )
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.716, 1.012),
        ncol=3,
        fontsize=7.6,
        columnspacing=1.25,
        handlelength=1.7,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--ac-data", type=Path)
    args = parser.parse_args()
    if bool(args.results) != bool(args.ac_data):
        parser.error("Specify both data directories when refreshing the plotted inputs.")
    inputs = HERE / "result_inputs.json"
    if args.results:
        data = refresh(args.results, args.ac_data)
        extract_scenes(args.ac_data)
        inputs.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    data = load(inputs)
    for name, fig in [
        ("model_transfer", model_transfer(data)),
        ("capacity_swap", capacity_swap(data)),
        ("corkscrew_scene", corkscrew_scene()),
    ]:
        fig.savefig(
            HERE / (name + ".pdf"), metadata={"Creator": "Matplotlib", "CreationDate": None}
        )
        fig.savefig(HERE / (name + ".png"), dpi=210)
        plt.close(fig)


if __name__ == "__main__":
    main()
