"""Regenerate the paper's data figures from the bundled inputs into figures/regenerated/ (CPU, about a minute).

The figure functions are the paper's (paper/make_figures.py, figures_v17/, figures_v18/, figures_identification/),
unchanged. Inputs: figures_v17/figure_data.json, figures_v18/result_inputs.json,
figures_identification/identification_checkpoints.json.

Fig. 5 (Corkscrew) also needs the Laguna Seca elevation profile, which is derived from the simulator and not included.
Build it first with `python -m cwm.track` (see cwm/README.md, "Circuit geometry and elevation"); without it the figure
is skipped. Fig. 1 (overview), the pre-deployment check figure and the tire-temperature figure are not regenerated:
their numbers are in cwm2_checks/.

    python figures/regenerate_figures.py
"""
import sys
import types
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "regenerated"
LAGUNA = HERE.parent / "cwm" / "maps" / "height_ks_laguna_seca.npz"
# Load paper/make_figures.py under a distinct module name so that its `import make_figures` resolves to figures_v17.
# Append the paper directory for its chassis_figure import; the paper module prepends figures_v17 and figures_v18 itself.
sys.path.append(str(HERE / "paper"))
sys.path.insert(0, str(HERE / "figures_identification"))

# paper/make_figures.py imports the overview drawing at module level; that script is not part of the release.
stub = types.ModuleType("figure_overview.make_overview")
stub.draw_overview = None
sys.modules.setdefault("figure_overview", types.ModuleType("figure_overview"))
sys.modules["figure_overview.make_overview"] = stub

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("paper_make_figures", HERE / "paper" / "make_figures.py")
paper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(paper)
import make_identification_figure as ident  # noqa: E402


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8.5,
                         "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    paper.previous.RUST = paper.GREY
    paper.previous.STYLES[1] = (paper.GREY, "--")
    measures = paper.read(HERE / "figures_v18" / "result_inputs.json")
    telemetry = paper.read(HERE / "figures_v17" / "figure_data.json")
    import json
    figures = {
        "training": paper.training(telemetry),
        "lap_completion": paper.lap_completion(measures),
        "braking_capacity": paper.peak_braking_force(measures),
        "identification_error": ident.draw(json.loads((HERE / "figures_identification" / "identification_checkpoints.json").read_text())),
    }
    if LAGUNA.exists():
        with np.load(LAGUNA) as h:
            m = (h["s"] > 2340) & (h["s"] < 2560)
            telemetry["crest_profile"] = {k: h[k][m].tolist() for k in ("s", "z", "grade", "kv")}
        figures["corkscrew"] = paper.corkscrew(telemetry)
    else:
        print("skipped corkscrew: build", LAGUNA.relative_to(HERE.parent), "first")
    for name, fig in figures.items():
        fig.savefig(OUT / (name + ".pdf"), dpi=400, metadata={"CreationDate": None})
        plt.close(fig)
        print("wrote", (OUT / (name + ".pdf")).relative_to(HERE.parent))


if __name__ == "__main__":
    main()
