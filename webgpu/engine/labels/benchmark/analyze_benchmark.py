"""Turns one benchmark output folder into tables and plots.

    python analyze_benchmark.py <folder with summary.csv>

Writes to <folder>/analysis: by_path.csv, overview.tex, repeatability.csv, ablation.csv, scaling.csv,
stress.csv and two plots. Repetitions are averaged, except for worst cases, which take the maximum.
Rates over a whole path list are means of the per-path values, so every path counts the same however
long it is.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

WORST = ["first_frame_ms", "worst_frame_ms", "cpu_total_ms_max", "residual_px_max", "still_residual_px_max", "leader_px_max"]
SUM_OVER_PATHS = ["frames_over_16_7ms", "frames_over_33_3ms", "still_churn_events"]
LABELS = {
    "naive": "Naive",
    "online_temporal": "OnlineTemporal",
    "hybrid_miqp": "Hybrid (MIQP)",
    "hybrid_bands": "Hybrid (bands)",
    "hybrid_miqp_fixedstrip": "Hybrid (MIQP, strip)",
}
OVERVIEW = [
    ("cpu_total_ms_mean", "CPU mean (ms)", "{:.2f}"),
    ("cpu_total_ms_p95", "CPU p95 (ms)", "{:.2f}"),
    ("worst_frame_ms", "Worst frame (ms)", "{:.1f}"),
    ("frames_over_16_7ms", "Frames over 16.7 ms", "{:.0f}"),
    ("time_limit_rate", "Time-limited frames", "{:.1%}"),
    ("placed_mean", "Labels placed", "{:.1f}"),
    ("boundary_mean", "Displaced", "{:.1f}"),
    ("jumps_per_1k", "Jumps / 1k frames", "{:.0f}"),
    ("row_changes_per_1k", "Row changes / 1k", "{:.1f}"),
    ("mode_switches_per_1k", "Mode switches / 1k", "{:.0f}"),
    ("appeared_per_label", "Appearances / label / 1k", "{:.1f}"),
    ("leader_px_mean", "Leader length (px)", "{:.0f}"),
    ("leader_crossings_mean", "Leader crossings", "{:.1f}"),
    ("still_churn_events", "Still-camera events", "{:.0f}"),
]


def by_path(summary):
    numeric = summary.select_dtypes("number").columns.drop("repetition")
    rules = {c: ("max" if c in WORST else "mean") for c in numeric}
    table = summary.groupby(["path", "config"], sort=False).agg(rules).reset_index()
    table["appeared_per_label"] = table["appeared_per_1k"] / table["placed_mean"].clip(lower=1.0)
    return table


def input_labels(folder, summary):
    # Only in the per-frame files: the labels of the tile frontier, before any filtering.
    means = {}

    for _, row in summary.iterrows():
        stem = f"{row['path']}__{row['config']}__r{row['repetition']}"
        name = f"{row['batch']}__{stem}.csv" if "batch" in summary.columns else f"{stem}.csv"
        frames = pd.read_csv(folder / name, usecols=["time_s", "input_labels"])
        means[(row["path"], row["config"])] = frames.loc[frames["time_s"] >= 0.0, "input_labels"].mean()

    return pd.Series(means, name="input_labels_mean").rename_axis(["path", "config"]).reset_index()


def repeatability(summary):
    # Within a batch: the tile store grows between batches, so runs across batches need not match.
    keys = ["batch", "path", "config"] if "batch" in summary.columns else ["path", "config"]
    groups = summary.groupby(keys, sort=False)["layout_hash"].nunique().reset_index(name="layouts")
    groups["identical"] = groups["layouts"] == 1
    return groups


def overview_table(table):
    configs = [c for c in LABELS if c in set(table["config"])]
    rules = {column: "mean" for column, _, _ in OVERVIEW}
    rules.update({c: "max" for c in WORST if c in rules})
    rules.update({c: "sum" for c in SUM_OVER_PATHS if c in rules})
    merged = table.groupby("config").agg(rules).loc[configs]

    lines = [r"\begin{tabular}{@{}l" + "r" * len(configs) + "@{}}", r"\toprule", " & ".join(["Metric"] + [LABELS[c] for c in configs]) + r" \\", r"\midrule"]

    for column, name, fmt in OVERVIEW:
        lines.append(" & ".join([name] + [fmt.format(merged.loc[c, column]).replace("%", r"\%") for c in configs]) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}"]
    return merged, "\n".join(lines) + "\n"


def bar_plot(table, column, title, file, log=False):
    paths = list(dict.fromkeys(table["path"]))
    configs = [c for c in LABELS if c in set(table["config"])]
    width = 0.8 / len(configs)
    figure, axes = plt.subplots(figsize=(10, 3.6))

    for i, config in enumerate(configs):
        rows = table[table["config"] == config].set_index("path").reindex(paths)
        axes.bar([p + i * width for p in range(len(paths))], rows[column], width, label=LABELS[config])

    axes.set_xticks([p + 0.4 - width / 2 for p in range(len(paths))], paths, rotation=15)
    axes.set_ylabel(title)
    axes.legend(frameon=False, ncol=len(configs), fontsize=8)

    if log:
        axes.set_yscale("log")

    figure.tight_layout()
    figure.savefig(file, dpi=200)
    plt.close(figure)


ABLATION_METRICS = [
    "jumps_per_1k",
    "mode_switches_per_1k",
    "row_changes_per_1k",
    "forced_row_changes_per_1k",
    "appeared_per_1k",
    "residual_px_mean",
    "placed_mean",
    "boundary_mean",
    "occluded_mean",
    "occluded_in_place_mean",
    "occluded_displaced_mean",
    "occluded_dropped_mean",
    "overlap_pairs_mean",
    "leader_px_mean",
    "leader_crossings_mean",
    "still_churn_events",
]
GROUP_METRICS = [
    "place_ms_mean",
    "place_ms_p99",
    "worst_frame_ms",
    "solve_ms_mean",
    "solve_ms_max",
    "cpu_total_ms_p95",
    "frames_over_16_7ms",
    "time_limit_rate",
    "candidates_mean",
    "placed_mean",
    "boundary_mean",
    "jumps_per_1k",
    "row_changes_per_1k",
    "forced_row_changes_per_1k",
]


def against_baseline(summary, batch):
    rows = summary[summary["batch"] == batch]
    baseline = rows[rows["config"] == "hybrid_bands"].set_index("path")
    table = []

    for _, row in rows[rows["config"] != "hybrid_bands"].iterrows():
        entry = {"path": row["path"], "config": row["config"]}

        for metric in [m for m in ABLATION_METRICS if m in rows.columns]:
            entry[metric] = row[metric]
            entry[metric + "_baseline"] = baseline.loc[row["path"], metric]

        table.append(entry)

    return pd.DataFrame(table)


def group_table(summary, group):
    rows = summary[summary["group"] == group]
    rules = {c: ("max" if c in WORST else "mean") for c in GROUP_METRICS}
    return rows.groupby(["path", "config"], sort=False).agg(rules).reset_index()


def main():
    folder = Path(sys.argv[1])
    out = folder / "analysis"
    out.mkdir(exist_ok=True)

    summary = pd.read_csv(folder / "summary.csv", dtype={"input_hash": str, "layout_hash": str})
    meta_file = folder / "meta.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}

    if meta.get("assertions"):
        print("warning: this run had assertions enabled, timings are pessimistic")

    if meta.get("debug_build"):
        print("warning: debug build, timings are not meaningful")

    if meta.get("warmup_timeouts"):
        print(f"warning: {meta['warmup_timeouts']} warm-up timeouts, the label input may be incomplete")

    # Stress and scaling enable all categories, so their labels differ on purpose.
    same_input = summary[~summary["group"].isin(["stress", "scaling"])] if "group" in summary.columns else summary
    mixed = same_input.groupby("path")["input_hash"].nunique()

    if (mixed > 1).any():
        print("warning: configurations saw different labels on", list(mixed[mixed > 1].index))

    table = by_path(summary).merge(input_labels(folder, summary), on=["path", "config"])
    table.to_csv(out / "by_path.csv", index=False)

    identical = repeatability(summary)
    identical.to_csv(out / "repeatability.csv", index=False)

    merged, tex = overview_table(table)
    (out / "overview.tex").write_text(tex)

    bar_plot(table, "worst_frame_ms", "Worst frame (ms)", out / "worst_frame.png", log=True)
    bar_plot(table, "jumps_per_1k", "Jumps per 1000 moving frames", out / "jumps.png")

    if "batch" in summary.columns:
        for batch in ("ablation", "lookahead"):
            if batch in set(summary["batch"]):
                against_baseline(summary, batch).to_csv(out / f"{batch}.csv", index=False)

        group_table(summary, "scaling").to_csv(out / "scaling.csv", index=False)
        group_table(summary, "stress").to_csv(out / "stress.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(merged.T.round(2).to_string())
    print()
    print(identical.groupby("config", sort=False)["identical"].agg(["sum", "count"]).to_string())


if __name__ == "__main__":
    main()
