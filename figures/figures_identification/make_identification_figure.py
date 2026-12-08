"""Plot the recorded validation checkpoints for the adopted Miata, Tatuus and BMW 1M fits.

Run without arguments to use the bundled data. To re-extract the data from
the original history.json files, pass --ac-data TRFC_data/ac270.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
HISTORIES = (
    ("Tatuus FA01", "cwm323/tatuus_joint_v3"),
    ("BMW 1M", "cwm332/bmw1m_joint"),
    ("Mazda Miata, initial fit", "cwm323/joint_v1"),
    ("Mazda Miata, second fit", "cwm323/joint_v2"),
)


def extract(ac_data):
    fits = []
    for name, folder in HISTORIES:
        source = Path(folder) / "history.json"
        history = json.loads((ac_data / source).read_text(encoding="utf8"))
        args = history["args"]
        if args["H"] != 25 or len(args["val"]) != 1:
            raise ValueError(f"Unexpected validation horizon or number of recordings: {name}")
        checkpoints = []
        for row in history["hist"]:
            if row["val"]["nonfinite"] != 0:
                raise ValueError(
                    f"Nonfinite validation forecasts at iteration {row['it']}: {name}"
                )
            checkpoints.append([row["it"], row["val"]["pos"]["median"]])
        # The joint identifier fixes up to 1024 validation windows before training.
        fits.append(
            dict(
                name=name,
                source=source.as_posix(),
                validation_recording=Path(args["val"][0].replace("\\", "/")).name,
                validation_windows=min(history["n_val"], 1024),
                checkpoints=checkpoints,
            )
        )
    return fits


def draw(fits):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "text.color": "#19272e",
            "axes.labelcolor": "#19272e",
            "xtick.color": "#435760",
            "ytick.color": "#435760",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.35))
    fig.subplots_adjust(
        left=0.115, right=0.97, top=0.875, bottom=0.190, hspace=0.75, wspace=0.29
    )
    fig.text(
        0.02, 0.51, "Median 1 s position error (cm)", ha="center", va="center", rotation=90
    )
    fig.text(0.545, 0.100, "Parameter-fitting iteration", ha="center")
    fig.text(
        0.03,
        0.027,
        "Validation windows are fixed within each panel. The two Miata fits use different validation recordings.",
        fontsize=7.9,
        color="#435760",
    )
    for index, (ax, fit) in enumerate(zip(axes.flat, fits)):
        its, pos_m = zip(*fit["checkpoints"])
        cm = [100 * v for v in pos_m]
        ax.text(0, 1.28, fit["name"], transform=ax.transAxes, fontsize=10, weight="bold")
        ax.text(
            0,
            1.065,
            f"{cm[0]:.1f} to {cm[-1]:.1f} cm",
            transform=ax.transAxes,
            color="#435760",
            fontsize=8,
        )
        ax.grid(axis="y", color="#d4dddf", linewidth=0.55)
        ax.plot(its, cm, color="#006997", marker="o", ms=3.7, lw=1.45, zorder=3)
        ax.set_xticks(range(0, its[-1] + 1, 100 if its[-1] == 400 else 25))
        ax.set_xlim(-0.025 * its[-1], 1.025 * its[-1])
        if index < 2:
            ax.set_ylim(0, 55)
            ax.set_yticks([0, 10, 20, 30, 40, 50])
        else:
            ax.set_ylim(10, 19)
            ax.set_yticks([10, 12, 14, 16, 18])
        ax.tick_params(length=3, width=0.6, labelsize=8)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ac-data", type=Path)
    args = parser.parse_args()
    inputs = HERE / "identification_checkpoints.json"
    if args.ac_data:
        fits = extract(args.ac_data)
        inputs.write_text(json.dumps(fits, indent=2, allow_nan=False) + "\n", encoding="utf8")
    fits = json.loads(inputs.read_text(encoding="utf8"))
    fig = draw(fits)
    fig.savefig(
        HERE / "identification_error.pdf",
        metadata={"Creator": "Matplotlib", "CreationDate": None},
    )
    fig.savefig(HERE / "identification_error.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
