import base64
import html
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from experiments import RESULTS, VIDEO_DATA
from simulation import ROOT, POLICIES

FIGURES = ROOT / "figures"
COLORS = dict(zip(POLICIES, ["#e1bd73", "#9aaeda", "#93baad"]))
BG, INK, MUTED = "#101725", "#f0ede5", "#b4c0d0"
MODEL_COLORS = {"Logistic regression": "#e1bd73", "XGBoost": "#9aaeda", "Training prevalence": "#93baad"}
EVENT_LABELS = {"mobilized": "Mass mobilization", "collapsed": "Government breakdown"}
FIGURE_TITLES = {}


def save(figure, name, title):
    FIGURE_TITLES[name] = title
    figure.savefig(FIGURES / f"{name}.png", dpi=210)
    figure.savefig(FIGURES / f"{name}.svg")
    plt.close(figure)


def chart(title, ylabel, xlabel=None):
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    axis.set(title=title, ylabel=ylabel, xlabel=xlabel)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=.16)
    axis.set_axisbelow(True)
    return figure, axis


def scientific_figures(runs, summary, trajectories, contrasts, sensitivity):
    days = int(trajectories.day.max())
    for variable, title, label in [
        ("protest", "Daily protest participation", "Share protesting"),
        ("stability", "Institutional stability", "Stability (0–1)"),
    ]:
        figure, axis = chart(title, label, "Simulation day")
        for policy, sample in trajectories.groupby("policy"):
            axis.fill_between(sample.day, sample[f"{variable}_p10"], sample[f"{variable}_p90"], color=COLORS[policy], alpha=.13)
            axis.plot(sample.day, sample[f"{variable}_mean"], label=policy, color=COLORS[policy], lw=2)
        axis.axvline(8, color=MUTED, lw=.8, ls=":")
        axis.text(8.7, .95, "Policy begins", color=MUTED, fontsize=9)
        axis.set(xlim=(0, days), ylim=(0, 1))
        if variable == "protest":
            axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(frameon=False, loc="upper right", title="Mean and middle 80% of runs")
        save(figure, variable, title)

    for event, title in [("mobilization", f"Mass mobilization by day {days}"), ("collapse", f"Government breakdown by day {days}")]:
        figure, axis = chart(title, "Share of runs (95% Wilson interval)")
        for index, row in enumerate(summary.to_dict("records")):
            rate = row[f"{event}_rate"]
            low, high = row[f"{event}_low"], row[f"{event}_high"]
            axis.errorbar(index, rate, yerr=[[max(0, rate - low)], [max(0, high - rate)]],
                          fmt="o", ms=8, capsize=4, color=COLORS[row["policy"]])
            axis.annotate(f'{row[f"{event}_events"]}/{row["runs"]}', (index, high), xytext=(0, 8),
                          textcoords="offset points", ha="center")
        axis.set(xticks=range(3), xticklabels=summary.policy, xlim=(-.5, 2.5), ylim=(0, min(1.13, max(.15, summary[f"{event}_high"].max() + .10))))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        save(figure, event, title)

    title = "When the first events are confirmed"
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    figure.suptitle(title)
    for axis, field, label in zip(axes, ["mobilization_day", "collapse_day"], ["Mass mobilization", "Government breakdown"]):
        for policy, sample in runs.groupby("policy"):
            confirmations = sample[field].value_counts().reindex(range(days + 1), fill_value=0)
            axis.step(confirmations.index, confirmations.cumsum() / len(sample), where="post",
                      color=COLORS[policy], lw=2, label=policy)
        for checkpoint in (30, 60, 90, 180):
            if checkpoint < days:
                axis.axvline(checkpoint, color=MUTED, alpha=.25, lw=.8, ls=":")
        axis.set(xlabel="Simulation day", title=label, xlim=(0, days))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Share of runs with an event")
    axes[1].legend(frameon=False, loc="lower right")
    save(figure, "event_timing", title)

    title = "Distribution of peak participation"
    figure, axis = chart(title, "Runs per bin", "Highest daily share protesting")
    for policy, sample in runs.groupby("policy"):
        axis.hist(sample.peak_protest, bins=np.linspace(0, 1, 21), histtype="step", lw=2, color=COLORS[policy], label=policy)
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.legend(frameon=False)
    save(figure, "peak", title)

    title = "Matched differences between scenarios"
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True, layout="constrained")
    figure.suptitle(title)
    for axis, measure, label in zip(axes, ["mobilized", "collapsed", "mean_peak"], ["Mobilization", "Breakdown", "Peak participation"]):
        measure = "peak_protest" if measure == "mean_peak" else measure
        data = contrasts.loc[contrasts.measure.eq(measure)].reset_index(drop=True)
        for index, row in enumerate(data.itertuples()):
            axis.plot([row.low * 100, row.high * 100], [index, index], color=COLORS[row.first], lw=2)
            axis.scatter(row.mean_difference * 100, index, color=COLORS[row.first], zorder=3)
        axis.set(yticks=range(3), yticklabels=[f"{a} − {b}" for a, b in zip(data["first"], data.second)],
                 title=label, xlabel="Percentage-point difference")
        axis.axvline(0, color=MUTED, ls=":", lw=1)
    axes[0].invert_yaxis()
    save(figure, "matched", title)

    title = "Sensitivity to alternative assumptions"
    figure, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True, layout="constrained")
    figure.suptitle(title)
    variants = sensitivity.specification.unique().tolist()
    for axis, measure, label in zip(axes, ["mobilization_rate", "collapse_rate"], ["Mass mobilization", "Government breakdown"]):
        for offset, (policy, color) in zip([-.17, 0, .17], COLORS.items()):
            sample = sensitivity.loc[sensitivity.policy.eq(policy)].set_index("specification").loc[variants]
            axis.scatter(sample[measure], np.arange(len(variants)) + offset, color=color, label=policy)
        axis.set(yticks=range(len(variants)), yticklabels=variants, xlabel="Share of 100 matched runs", title=label, xlim=(0, min(1.05, max(.48, sensitivity[measure].max() + .06))))
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="x", alpha=.16)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, loc="best")
    save(figure, "sensitivity", title)


def learning_figures():
    if not (RESULTS / "ml_evaluation.csv").exists():
        return
    evaluation = pd.read_csv(RESULTS / "ml_evaluation.csv")
    intervals = pd.read_csv(RESULTS / "ml_intervals.csv")
    calibration = pd.read_csv(RESULTS / "ml_calibration.csv")
    importance = pd.read_csv(RESULTS / "ml_importance.csv")
    outcome_names = evaluation.outcome.unique()
    title = "Held-out performance by outcome"
    figure, axes = plt.subplots(len(outcome_names), 4, figsize=(12, 2.6 * len(outcome_names)), squeeze=False, layout="constrained")
    figure.suptitle(title)
    for row, outcome in zip(axes, outcome_names):
        for axis, (metric, label) in zip(row, [("roc_auc", "ROC-AUC ↑"), ("average_precision", "Average precision ↑"), ("brier", "Brier ↓"), ("log_loss", "Log loss ↓")]):
            for index, (model, color) in enumerate(MODEL_COLORS.items()):
                point = evaluation.loc[evaluation.outcome.eq(outcome) & evaluation.model.eq(model), metric].iloc[0]
                bounds = intervals.loc[intervals.outcome.eq(outcome) & intervals.model.eq(model) & intervals.metric.eq(metric)].iloc[0]
                axis.plot([bounds.low, bounds.high], [index, index], color=color, lw=2)
                axis.scatter(point, index, color=color, s=22)
            axis.set(yticks=range(3), yticklabels=list(MODEL_COLORS) if metric == "roc_auc" else [""] * 3,
                     xlabel=label, title=EVENT_LABELS[outcome] if metric == "roc_auc" else "")
            axis.invert_yaxis()
    save(figure, "ml_performance", title)

    title = "Probability calibration on held-out configurations"
    figure, axes = plt.subplots(1, len(outcome_names), figsize=(5 * len(outcome_names), 4.5), squeeze=False, layout="constrained")
    figure.suptitle(title)
    for axis, outcome in zip(axes[0], outcome_names):
        axis.plot([0, 1], [0, 1], ls=":", color=MUTED, lw=1)
        for model, sample in calibration.loc[calibration.outcome.eq(outcome)].groupby("model"):
            axis.plot(sample.mean_probability, sample.observed_rate, color=MODEL_COLORS[model], alpha=.6)
            axis.scatter(sample.mean_probability, sample.observed_rate, s=10 + np.sqrt(sample["count"]) * 5, label=model, color=MODEL_COLORS[model])
        axis.set(title=EVENT_LABELS[outcome], xlabel="Mean predicted probability", ylabel="Observed fraction", xlim=(0, 1), ylim=(0, 1))
        axis.legend(frameon=False, fontsize=8)
    save(figure, "calibration", title)

    title = "Predictive importance on held-out configurations"
    figure, axes = plt.subplots(1, len(outcome_names), figsize=(5.6 * len(outcome_names), 5), squeeze=False, layout="constrained")
    figure.suptitle(title)
    for axis, outcome in zip(axes[0], outcome_names):
        sample = importance.loc[importance.outcome.eq(outcome)]
        families = sample.groupby("feature_family").mean_brier_increase.max().nlargest(6).sort_values().index
        for offset, (model, color) in zip([-.14, .14], list(MODEL_COLORS.items())[:2]):
            points = sample.loc[sample.model.eq(model)].set_index("feature_family").loc[families]
            axis.errorbar(points.mean_brier_increase, np.arange(len(points)) + offset, xerr=points.repeat_sd,
                          fmt="o", color=color, ms=4, capsize=2, label=model)
        axis.axvline(0, color=MUTED, ls=":", lw=1)
        axis.set(title=EVENT_LABELS[outcome], yticks=range(len(families)), yticklabels=families, xlabel="Brier increase after shuffling")
        axis.legend(frameon=False, fontsize=8, loc="lower right")
    save(figure, "importance", title)


def make_report():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "grid.color": MUTED, "font.size": 10, "svg.fonttype": "path",
    })
    runs = pd.read_csv(RESULTS / "runs.csv")
    summary, trajectories, contrasts, sensitivity = [
        pd.read_csv(RESULTS / f"{name}.csv") for name in
        ["scenario_summary", "trajectory_summary", "matched_comparisons", "sensitivity_summary"]
    ]
    scientific_figures(runs, summary, trajectories, contrasts, sensitivity)
    learning_figures()
    findings = (ROOT / "FINDINGS.md").read_text(encoding="utf-8") if trajectories.day.max() == 365 else ""
    findings_html = "".join(f"<h2>{html.escape(line[3:])}</h2>" if line.startswith("## ") else
                            f"<p>{html.escape(line)}</p>" for line in findings.splitlines()
                            if line.strip() and not line.startswith("# "))
    days = int(trajectories.day.max())
    checkpoints = pd.read_csv(RESULTS / "checkpoint_summary.csv")
    checkpoint_display = checkpoints[["day", "policy", "mobilization_events", "collapse_events", "mean_final"]].copy()
    checkpoint_display.columns = ["Day", "Scenario", "Mobilizations / 300", "Breakdowns / 300", "Mean protest"]
    checkpoint_display["Mean protest"] = checkpoint_display["Mean protest"].map("{:.1%}".format)
    display = summary[["policy", "mobilization_events", "collapse_events", "mean_peak", "mean_final"]].copy()
    display.columns = ["Scenario", "Mobilization events / 300", "Breakdowns / 300", "Mean peak", "Mean final"]
    for column in ["Mean peak", "Mean final"]:
        display[column] = display[column].map("{:.1%}".format)
    figures = []
    for name, title in FIGURE_TITLES.items():
        pixels = base64.b64encode((FIGURES / f"{name}.png").read_bytes()).decode()
        figures.append(f'<figure><img alt="{html.escape(title)}" src="data:image/png;base64,{pixels}"></figure>')
    status = json.loads((RESULTS / "ml_status.json").read_text())
    payload = {"schema_version": 1, "horizon": days,
               "checkpoints": checkpoints.replace({np.nan: None}).to_dict("records"),
               "boundary_diagnostics": pd.read_csv(RESULTS / "boundary_diagnostics.csv").replace({np.nan: None}).to_dict("records"), "scenarios": summary.replace({np.nan: None}).to_dict("records"),
               "trajectory_percentiles": trajectories.to_dict("records"),
               "matched_comparisons": contrasts.replace({np.nan: None}).to_dict("records"),
               "sensitivity": sensitivity.to_dict("records"), "ml_status": status}
    if (RESULTS / "ml_evaluation.csv").exists():
        payload["ml_evaluation"] = pd.read_csv(RESULTS / "ml_evaluation.csv").to_dict("records")
    (VIDEO_DATA / "aggregate.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (ROOT / "RESULTS_REPORT.html").write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>POLYNODE | The Political Revolution Experiment</title>
<style>body{{background:{BG};color:{INK};font:17px/1.6 system-ui;margin:32px auto;padding:0 20px;max-width:950px}}
h1{{line-height:1.13;font-size:clamp(2rem,6vw,4rem);max-width:14em}}h2{{margin:1.7em 0 .4em}}header small{{color:#e1bd73}}
table{{border-collapse:collapse;font-size:.95rem;width:100%}}td,th{{text-align:left;padding:.45rem;border-bottom:1px solid #39465e}}
figure{{margin:24px 0}}img{{display:block;width:100%;height:auto}}.table{{overflow:auto}}</style>
<header><small>POLYNODE · RESEARCH REPORT</small><h1>The Political Revolution Experiment</h1>
<p>900 main simulations · 300 matched configurations · 1,000 citizens · {days} days</p></header>
<div class="table">{display.to_html(index=False, border=0)}</div>
<h2>Checkpoints</h2><div class="table">{checkpoint_display.to_html(index=False, border=0)}</div>
{findings_html}
<h2>Figures</h2>{''.join(figures)}
</html>""", encoding="utf-8")
    print(f"Saved {len(FIGURE_TITLES)} scientific figures, the offline report and aggregate JSON.")


if __name__ == "__main__":
    make_report()
