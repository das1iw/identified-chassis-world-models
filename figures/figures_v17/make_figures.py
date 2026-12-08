"""Redraw the five manuscript figures: python make_figures.py

Requires numpy and matplotlib. figure_data.json contains the plotted records.
To recreate it from the original study, supply both --results (the repository's
experiments/results directory) and --ac-data (the ac270 recording directory).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.transforms import Affine2D
import numpy as np

HERE = Path(__file__).resolve().parent
CARS = {"gt3": "BMW Z4 GT3", "miata": "Mazda Miata", "tatuus2": "Tatuus FA01"}
TRACKS = {
    "monza": "Monza",
    "silverstone": "Silverstone",
    "imola": "Imola",
    "laguna": "Laguna Seca",
}
INK, GREY, GRID = "#202a32", "#58656e", "#d8dfe3"
BLUE, RUST, GREEN, VIOLET = "#006997", "#ad490e", "#217662", "#72558c"
STYLES = [(BLUE, "-"), (RUST, "--"), (GREEN, "-."), (VIOLET, ":")]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.edgecolor": GREY,
        "axes.linewidth": 0.6,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
    }
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def crest_passes(folder):
    """The first three qualifying passes in file/time order, as in Fig. 5 of v16."""
    passes = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as d:
            distance = d["lap_dist"]
            use = np.flatnonzero((distance > 2340) & (distance < 2560))
            for idx in np.split(use, np.flatnonzero(np.diff(use) > 5) + 1):
                if len(idx) <= 30 or d["vx"][idx[0]] <= 15:
                    continue
                load = sum(d["load_" + w][idx] for w in ("fl", "fr", "rl", "rr"))
                passes.append(
                    {
                        "source": path.name,
                        "first_index": int(idx[0]),
                        "distance_m": distance[idx].tolist(),
                        "speed_kmh": (3.6 * np.hypot(d["vx"][idx], d["vy"][idx])).tolist(),
                        "load_over_weight": (load / (1343 * 9.80665)).tolist(),
                    }
                )
                if len(passes) == 3:
                    return passes
    raise ValueError(f"Fewer than three qualifying passes in {folder}")


def export_records(results, ac):
    params = read(ac / "cwm286/C2LFm286_params.json")
    trainings = {}
    base = results / "wm4_323"
    for car in CARS:
        trainings[car] = {}
        for circuit in TRACKS:
            key = f"{car}_{circuit}"
            model = read(base / f"model_lap_matrix_{key}_s401.json")
            ai = min(read(base / f"ai_autopilot_{key}_v1.json")["ai_laps_s"][1:])
            laps = read(base / f"audit_matrix_{key}_s401.json")["summary"]["lap_times_s"]
            assert model[-1]["file"] == "final.pt" and laps
            trainings[car][circuit] = {
                "ai_s": ai,
                "target_best_s": min(laps),
                "checkpoints": [[row["wall_s"], row["nominal_lap"]] for row in model],
            }
    unseen = read(results / "wm4_332/score_v1.json")["part_B"]["runs"]
    assert len(unseen) == 30 and sum(r["lapped"] for r in unseen) == 29
    with np.load(ac / "cwm323/height_laguna_v1.npz") as heights:
        mask = (heights["s"] > 2340) & (heights["s"] < 2560)
        profile = {k: heights[k][mask].tolist() for k in ("s", "z", "grade", "kv")}
    return {
        "gt3": {k: params[k] for k in ("C_f", "C_r", "fall_r")},
        "training": trainings,
        "new_pairs": unseen,
        "crest_profile": profile,
        "flat": crest_passes(ac / "cwm323/npz_gt3_laguna"),
        "height": crest_passes(ac / "cwm323/npz_gt3_laguna3d"),
    }


def arrow(ax, start, end, color=INK, scale=9, **kwargs):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=scale,
            lw=1.0,
            color=color,
            shrinkA=0,
            shrinkB=0,
            **kwargs,
        )
    )


def frame(ax, x, y, w, h, heading, detail, color, fill):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.01,rounding_size=0.05",
            lw=0.85,
            ec=color,
            fc=fill,
        )
    )
    ax.text(x + 0.12, y + h - 0.13, heading, weight="bold", color=color, va="top", fontsize=8.9)
    ax.text(x + 0.12, y + h - 0.42, detail, va="top", linespacing=1.35, fontsize=8.2)


def overview(_):
    fig = plt.figure(figsize=(7.15, 2.22))
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96], xlim=(0, 10), ylim=(0, 3))
    ax.axis("off")
    for x, txt in [
        (0.02, "Model inputs"),
        (3.56, "Training on one GPU"),
        (7.16, "Driving in Assetto Corsa"),
    ]:
        ax.text(x, 2.84, txt, va="center", weight="bold", fontsize=10)
    frame(
        ax,
        0.03,
        1.45,
        2.82,
        1.08,
        "Vehicle recordings",
        "Fit tire, load, brake and\ndrivetrain parameters.",
        BLUE,
        "#f2f8fa",
    )
    frame(
        ax,
        0.03,
        0.09,
        2.82,
        1.08,
        "Circuit geometry",
        "Import the racing line,\nborders and elevation.",
        BLUE,
        "#f2f8fa",
    )
    frame(
        ax,
        3.57,
        1.45,
        2.80,
        1.08,
        "Chassis world model",
        "Advance 8,192 copies of\nthe car on the circuit.",
        GREEN,
        "#f1f7f4",
    )
    frame(
        ax,
        3.57,
        0.09,
        2.80,
        1.08,
        "Policy optimization",
        "Update a neural controller\nfrom simulated driving.",
        GREEN,
        "#f1f7f4",
    )
    frame(
        ax,
        7.17,
        1.45,
        2.79,
        1.08,
        "Target simulator",
        "Return vehicle motion and\ntrack-relative telemetry.",
        RUST,
        "#fbf5ef",
    )
    frame(
        ax,
        7.17,
        0.09,
        2.79,
        1.08,
        "Fixed controller",
        "Read telemetry and send\ncommands at 25 Hz.",
        RUST,
        "#fbf5ef",
    )
    arrow(ax, (2.88, 1.96), (3.49, 1.96))
    ax.plot([2.88, 3.13, 3.13], [0.63, 0.63, 1.88], color=INK, lw=0.9)
    ax.plot([3.13, 3.13], [1.88, 1.96], color=INK, lw=0.9)
    for x in [4.1, 7.7]:
        arrow(ax, (x, 1.43), (x, 1.19), scale=7)
        arrow(ax, (x + 1.72, 1.19), (x + 1.72, 1.43), scale=7)
    arrow(ax, (6.41, 0.63), (7.10, 0.63))
    ax.text(6.76, 0.78, "deploy", ha="center", fontsize=7)
    return fig


def vehicle(data):
    fig = plt.figure(figsize=(3.49, 2.2))
    ax = fig.add_axes(
        [0.005, 0.05, 0.40, 0.78], xlim=(-1.28, 1.25), ylim=(-1.45, 1.75), aspect="equal"
    )
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (-0.61, -1.2),
            1.22,
            2.38,
            boxstyle="round,pad=.02,rounding_size=.20",
            fc="#eef4f5",
            ec=GREY,
            lw=0.8,
        )
    )
    for y in [-0.83, 0.81]:
        ax.plot([-0.73, 0.73], [y, y], color=GREY, lw=1)
        for x in [-0.72, 0.72]:
            rect = Rectangle((x - 0.12, y - 0.24), 0.24, 0.48, color=INK, zorder=2)
            rect.set_transform(
                Affine2D().rotate_deg_around(x, y, 12 if y > 0 else 0) + ax.transData
            )
            ax.add_patch(rect)
    ax.plot(0, 0.02, "o", ms=3, color=INK)
    arrow(ax, (0, 0.02), (0, 0.70), BLUE, 7)
    arrow(ax, (0, 0.02), (-0.57, 0.02), BLUE, 7)
    ax.text(0.08, 0.51, r"$v_x$", fontsize=8, color=BLUE)
    ax.text(-0.58, -0.24, r"$v_y$", fontsize=8, color=BLUE)
    arrow(ax, (-0.18, -0.45), (0.34, -0.36), GREY, 7, connectionstyle="arc3,rad=.68")
    ax.text(0.37, -0.49, r"$r$", fontsize=8)
    arrow(ax, (-0.72, 0.81), (-0.88, 1.56), RUST, 8)
    arrow(ax, (-0.72, 0.81), (-1.19, 0.71), RUST, 8)
    ax.text(-0.71, 1.32, r"$F_x$", fontsize=8, color=RUST)
    ax.text(-1.26, 0.34, r"$F_y$", fontsize=8, color=RUST)
    fig.text(0.02, 0.95, "(a) Vehicle", weight="bold", fontsize=8.5)
    fig.text(0.52, 0.95, "(b) GT3 tire forces", weight="bold", fontsize=8.5)
    bx = fig.add_axes([0.57, 0.24, 0.40, 0.61])
    n = np.linspace(0, 5, 501)
    for key, fall, label, color, ls in [
        ("C_f", 1, "Front", BLUE, "-"),
        ("C_r", 1, "Rear, base law", GREY, ":"),
        ("C_r", data["gt3"]["fall_r"], "Rear, corrected", RUST, "--"),
    ]:
        shape = data["gt3"][key]
        base = np.sin(shape * np.arctan(np.tan(np.pi / (2 * shape)) * n))
        force = np.where(n > 1, 1 - fall * (1 - base), base)
        bx.plot(n, force, color=color, ls=ls, lw=1.25, label=label)
    bx.axvline(1, color=GREY, ls=":", lw=0.6, zorder=0)
    bx.set(
        xlim=(0, 5),
        ylim=(0, 1.08),
        xticks=[0, 1, 3, 5],
        yticks=[0, 0.5, 1],
        xlabel="Combined slip, $n$",
        ylabel="Force / peak force",
    )
    bx.legend(fontsize=6.8, loc="lower right", borderpad=0, handlelength=1.4)
    return fig


def training(data):
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.58), sharex=True, sharey=True)
    for ax, (car, name) in zip(axes, CARS.items()):
        for (tag, _), (color, style) in zip(TRACKS.items(), STYLES):
            rec = data["training"][car][tag]
            wall, lap = np.array(rec["checkpoints"], dtype=float).T
            gap = 100 * (lap / rec["ai_s"] - 1)
            ax.plot(wall / 60, gap, ls=style, color=color, lw=1.2)
            ax.plot(
                wall[-1] / 60,
                100 * (rec["target_best_s"] / rec["ai_s"] - 1),
                marker="o",
                ms=4.7,
                mfc=color,
                mec="white",
                mew=0.45,
            )
        ax.set_title(name, fontsize=9, weight="bold", pad=4)
        ax.axhline(0, color=INK, lw=0.75, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set(xlim=(0, 65), xticks=[0, 20, 40, 60], yticks=[-5, 0, 10, 20, 30], ylim=(-7, 30))
    axes[0].set_ylabel("Lap-time gap (%)")
    fig.text(0.54, 0.135, "Elapsed training time on a shared GPU (min)", ha="center")
    handles = [
        Line2D([], [], color=c, ls=ls, lw=1.4, label=trk)
        for trk, (c, ls) in zip(TRACKS.values(), STYLES)
    ]
    handles.append(
        Line2D(
            [], [], color=INK, marker="o", ls="", ms=4, label="Target lap at final checkpoint"
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        fontsize=7.3,
        handlelength=1.55,
        columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.088, right=0.989, bottom=0.30, top=0.90, wspace=0.14)
    return fig


def new_pairs(data):
    fig, ax = plt.subplots(figsize=(3.48, 2.95))
    runs = data["new_pairs"]
    cells = list(dict.fromkeys((r["car"], r["track"]) for r in runs))
    labels = {"gt3": "GT3", "miata": "Miata", "tatuus2": "Tatuus", "bmw1m": "BMW 1M"}
    ax.axvline(4, ls="--", lw=0.8, color=RUST)
    for i, (c, t) in enumerate(cells):
        rs = sorted(
            (r for r in runs if (r["car"], r["track"]) == (c, t)), key=lambda r: r["name"]
        )
        for j, r in enumerate(rs):
            if r["lapped"]:
                ax.plot(
                    r["gap_pct"],
                    i + (j - 1) * 0.22,
                    marker=["o", "s", "^"][j],
                    ms=3.7,
                    color=BLUE,
                    ls="none",
                    markeredgewidth=0.4,
                )
        if any(not r["lapped"] for r in rs):
            ax.text(2.38, i, "1 no lap", va="center", color=RUST, fontsize=7)
    ax.set_yticks(range(len(cells)))
    ax.set_yticklabels([f"{labels[c]}  ·  {t.title()}" for c, t in cells], fontsize=7.4)
    ax.set(
        ylim=(len(cells) - 0.45, -0.55),
        xlim=(-0.10, 4.65),
        xticks=[0, 1, 2, 3, 4],
        xlabel="Best lap above built-in driver (%)",
    )
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(
        handles=[
            Line2D(
                [], [], marker=m, ls="", color=BLUE, markersize=3.8, label="Seed " + str(seed)
            )
            for m, seed in zip("os^", [601, 602, 603])
        ],
        loc="lower left",
        bbox_to_anchor=(-0.05, 1.005),
        ncol=3,
        fontsize=7,
        handlelength=0.7,
        handletextpad=0.3,
        columnspacing=0.8,
        borderpad=0,
    )
    fig.subplots_adjust(left=0.38, bottom=0.165, right=0.975, top=0.91)
    return fig


def crest(data):
    fig, axs = plt.subplots(3, 1, figsize=(3.5, 3.62), sharex=True)
    p = data["crest_profile"]
    s = np.array(p["s"])
    axs[0].plot(s, p["z"], color=INK, lw=1.4)
    for key, col, ls in [("flat", RUST, "--"), ("height", BLUE, "-")]:
        for t in data[key]:
            axs[1].plot(t["distance_m"], t["speed_kmh"], color=col, ls=ls, lw=0.95)
            axs[2].plot(t["distance_m"], t["load_over_weight"], color=col, ls=ls, lw=0.88)
    factor = np.cos(np.arctan(p["grade"])) + 24**2 * np.array(p["kv"]) / 9.80665
    axs[2].plot(s, factor.clip(0.03, 1.6), color=INK, ls=":", lw=1.7)
    for a, lab in zip(axs, ["Elevation\n(m)", "Speed\n(km/h)", "Load ratio\nor factor"]):
        a.set_ylabel(lab)
        a.grid(axis="y", lw=0.5, color=GRID)
        a.axvline(2459, color=GREY, lw=0.65, alpha=0.55, zorder=0)
    axs[0].text(
        2463, 0.83, "Brow", transform=axs[0].get_xaxis_transform(), fontsize=7.4, color=GREY
    )
    axs[-1].set(
        xlim=(2340, 2560),
        xlabel="Distance along the racing line (m)",
        xticks=[2350, 2400, 2450, 2500, 2550],
    )
    handles = [
        Line2D([], [], color=RUST, ls="--", label="Flat map"),
        Line2D([], [], color=BLUE, label="Height map"),
        Line2D([], [], color=INK, ls=":", label="Capacity factor"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        fontsize=7.1,
        columnspacing=0.9,
        handlelength=1.5,
    )
    fig.subplots_adjust(left=0.205, right=0.975, bottom=0.13, top=0.875, hspace=0.25)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--ac-data", type=Path)
    args = parser.parse_args()
    if bool(args.results) != bool(args.ac_data):
        parser.error("Provide both data roots to refresh the figure inputs.")
    path = HERE / "figure_data.json"
    if args.results:
        rows = export_records(args.results, args.ac_data)
        path.write_text(
            json.dumps(rows, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8"
        )
    data = read(path)
    for name, draw in [
        ("overview", overview),
        ("vehicle", vehicle),
        ("training", training),
        ("new_pairs", new_pairs),
        ("crest", crest),
    ]:
        fig = draw(data)
        fig.savefig(
            HERE / f"{name}.pdf", metadata={"Creator": "Matplotlib", "CreationDate": None}
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
