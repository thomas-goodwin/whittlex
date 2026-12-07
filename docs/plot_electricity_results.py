"""Plot completed forecast scores by horizon in the paper's three-panel layout."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


STYLES = {
    "artfima": ("C0", "-", "o"), "arfima": ("C1", "--", "^"), "arma": ("C2", ":", "s"),
    "sartfima": ("C3", "-.", "D"), "sarma": ("C4", "--", "v"), "nhits": ("black", "-", "x"),
}
METRICS = (("negative_lpds", "Negative LPDS"), ("rmse", "RMSE"), ("crps", "CRPS"))
APPLICATIONS = {"gefcom": "New England (GEFCom)", "vic_elec": "Victoria"}


def read_scores(directory):
    scores = {}
    for path in sorted(directory.rglob("scores.csv")):
        with path.with_name("run.json").open() as stream:
            settings = json.load(stream)
        key = (settings["dataset"], settings.get("p"), settings.get("q"), settings["model"])
        if key in scores:
            raise ValueError(f"More than one score table for {key}. Plot each batch separately.")
        rows = pd.read_csv(path).sort_values("horizon")
        if rows["horizon"].tolist() != settings["horizons"]:
            raise ValueError(f"Unexpected horizons in {path}")
        scores[key] = rows
    return scores


def plot_scores(scores, dataset, p, q, output):
    models = ["artfima", "arfima", "arma"]
    if dataset == "vic_elec":
        models.extend(["sartfima", "sarma"])
    models.append("nhits")
    tables = {
        model: scores.get((dataset, None, None, model) if model == "nhits" else (dataset, p, q, model))
        for model in models
    }
    horizons = next(rows["horizon"].tolist() for rows in tables.values() if rows is not None)
    if any(rows["horizon"].tolist() != horizons for rows in tables.values() if rows is not None):
        raise ValueError(f"Model runs for {dataset} use different forecast horizons")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    fig.subplots_adjust(left=.078, right=.987, top=.77, bottom=.26, wspace=.32)
    fig.suptitle(f"{APPLICATIONS[dataset]} · p = {p}, q = {q}", x=.078, y=.95, ha="left",
                 fontsize=17, fontweight="bold")
    for index, ((metric, title), axis) in enumerate(zip(METRICS, axes)):
        for model_index, (model, rows) in enumerate(tables.items()):
            if rows is None or metric not in rows:
                continue
            color, line, marker = STYLES[model]
            axis.plot(
                rows["horizon"], rows[metric], color=color, linestyle=line, marker=marker,
                markevery=((model_index + index) % 3, 3) if len(horizons) > 3 else 1,
                label=model.upper(),
            )
        axis.set(title=title, xlabel="Forecast horizon (h)",
                 xticks=(1, 5, 10, 15) if horizons == list(range(1, 16)) else horizons)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.28)
        axis.set_axisbelow(True)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .07),
               ncol=len(labels), frameon=False)
    missing = [model.upper() for model, rows in tables.items() if rows is None]
    if missing:
        fig.text(.078, .027, "Models without scores: " + ", ".join(missing), fontsize=9)
    figure = output / f"{dataset}_p{p}_q{q}.png"
    fig.savefig(figure, dpi=180, facecolor="white")
    plt.close(fig)
    print(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    scores = read_scores(args.results)
    if not scores:
        parser.error(f"no completed scores found under {args.results}")
    output = args.output or args.results / "figures"
    output.mkdir(parents=True, exist_ok=True)
    panels = {(dataset, p, q) for dataset, p, q, model in scores if model != "nhits"}
    for dataset, _, _, model in scores:
        if model == "nhits" and not any(panel[0] == dataset for panel in panels):
            panels.update((dataset, 2, q) for q in ((1,) if dataset == "gefcom" else (0, 1)))
    for dataset, p, q in sorted(panels):
        plot_scores(scores, dataset, p, q, output)


if __name__ == "__main__":
    main()
