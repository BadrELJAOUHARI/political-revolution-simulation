from itertools import combinations

import numpy as np
import pandas as pd

from experiments import RESULTS
from simulation import POLICIES


def wilson_interval(events, total):
    proportion = events / total
    critical = 1.959963984540054
    scale = 1 + critical**2 / total
    center = (proportion + critical**2 / (2 * total)) / scale
    margin = critical * np.sqrt((proportion * (1 - proportion) + critical**2 / (4 * total)) / total) / scale
    return max(0, center - margin), min(1, center + margin)


def bootstrap_mean(values, draws):
    return np.quantile(values[draws].mean(axis=1), [.025, .975])


def scenario_summary(runs, draws, days):
    rows = []
    for policy in POLICIES:
        sample = runs.loc[runs.policy.eq(policy)].sort_values("configuration_id")
        row = dict(policy=policy, runs=len(sample), mean_peak=sample.peak_protest.mean(),
                   median_peak=sample.peak_protest.median(), mean_final=sample.final_protest.mean(),
                   median_final=sample.final_protest.median(), final_stability=sample.final_stability.mean(),
                   final_cohesion=sample.final_cohesion.mean())
        row["peak_low"], row["peak_high"] = bootstrap_mean(sample.peak_protest.to_numpy(), draws)
        for event, indicator in [("mobilization", "mobilized"), ("collapse", "collapsed")]:
            count = int(sample[indicator].sum())
            row[f"{event}_events"] = count
            row[f"{event}_rate"] = count / len(sample)
            row[f"{event}_low"], row[f"{event}_high"] = wilson_interval(count, len(sample))
            row[f"{event}_median_day_among_events"] = sample[f"{event}_day"].dropna().median() if count else np.nan
            row[f"{event}_restricted_mean_event_free_days"] = sample[f"{event}_day"].fillna(days).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def matched_comparisons(runs, draws):
    paired = runs.pivot(index="configuration_id", columns="policy")
    rows = []
    for first_policy, second_policy in combinations(POLICIES, 2):
        for measure in ["mobilized", "collapsed", "peak_protest", "final_protest", "final_stability", "final_cohesion"]:
            differences = (paired[measure][first_policy].astype(float) - paired[measure][second_policy].astype(float)).to_numpy()
            low, high = bootstrap_mean(differences, draws)
            row = dict(first=first_policy, second=second_policy, measure=measure, pairs=len(differences),
                       mean_difference=differences.mean(), low=low, high=high,
                       first_higher=int((differences > 1e-12).sum()), second_higher=int((differences < -1e-12).sum()))
            row["equal"] = len(differences) - row["first_higher"] - row["second_higher"]
            if measure in ("mobilized", "collapsed") and row["equal"] == len(differences):
                row["zero_discordance_wilson_upper"] = wilson_interval(0, len(differences))[1]
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_sensitivity():
    sensitivity = pd.read_csv(RESULTS / "sensitivity_runs.csv")
    summary = sensitivity.groupby(["specification", "policy"], sort=False).agg(
        runs=("configuration_id", "size"), mobilization_rate=("mobilized", "mean"),
        collapse_rate=("collapsed", "mean"), mean_peak=("peak_protest", "mean"),
        mean_final=("final_protest", "mean"), mean_final_stability=("final_stability", "mean")
    ).reset_index()
    variables = ["mobilization_rate", "collapse_rate", "mean_peak", "mean_final", "mean_final_stability"]
    baseline = summary.loc[summary.specification.eq("Baseline subset")].set_index("policy")
    for variable in variables:
        summary[f"change_{variable}"] = summary[variable] - summary.policy.map(baseline[variable])
    summary.to_csv(RESULTS / "sensitivity_summary.csv", index=False)


def checkpoint_results(runs, daily, draws, days):
    run_keys = ["configuration_id", "policy"]
    checkpoints = sorted({day for day in [30, 60, 90, 180, 365, days] if day <= days})
    summaries, contrasts, boundaries = [], [], []
    for day in checkpoints:
        observed = daily.loc[daily.day.le(day)]
        current = daily.loc[daily.day.eq(day)].set_index(run_keys)
        snapshot = runs.set_index(run_keys).copy()
        snapshot["peak_protest"] = observed.groupby(run_keys).protest.max()
        for field in ["protest", "stability", "cohesion"]:
            snapshot[f"final_{field}"] = current[field]
        for event, indicator in [("mobilization", "mobilized"), ("collapse", "collapsed")]:
            event_days = snapshot[f"{event}_day"]
            snapshot[indicator] = event_days.le(day)
            snapshot[f"{event}_day"] = event_days.where(snapshot[indicator])
        snapshot = snapshot.reset_index()
        summaries.append(scenario_summary(snapshot, draws, day).assign(day=day))
        contrasts.append(matched_comparisons(snapshot, draws).assign(day=day))
        recent = observed.loc[observed.day.gt(day - 30)]
        for policy in POLICIES:
            policy_runs = snapshot.loc[snapshot.policy.eq(policy)]
            for group, sample in [("All runs", policy_runs), ("No breakdown yet", policy_runs.loc[~policy_runs.collapsed])]:
                selected = recent.loc[recent.policy.eq(policy) & recent.configuration_id.isin(sample.configuration_id)]
                for field in ["protest", "stability", "cohesion"]:
                    by_run = selected.groupby("configuration_id")[field]
                    today = current.loc[[(key, policy) for key in sample.configuration_id], field]
                    minimum, maximum = by_run.min(), by_run.max()
                    boundaries.append(dict(day=day, policy=policy, population=group, measure=field, runs=len(sample),
                        exact_zero=int(today.eq(0).sum()), exact_one=int(today.eq(1).sum()),
                        near_zero=int(today.le(.01).sum()), near_one=int(today.ge(.99).sum()),
                        persistent_zero=int(maximum.eq(0).sum()), persistent_one=int(minimum.eq(1).sum()),
                        persistent_near_zero=int(maximum.le(.01).sum()), persistent_near_one=int(minimum.ge(.99).sum()),
                        mean_absolute_daily_change=by_run.diff().abs().mean()))
    before_breakdown = daily.merge(runs[run_keys + ["collapse_day"]], on=run_keys, validate="many_to_one")
    before_breakdown = before_breakdown.loc[before_breakdown.day.gt(0) &
                                           (before_breakdown.collapse_day.isna() | before_breakdown.day.lt(before_breakdown.collapse_day))]
    pre_event = []
    for policy, sample in before_breakdown.groupby("policy"):
        for field in ["protest", "stability", "cohesion"]:
            extremes = sample.groupby("configuration_id")[field].agg(["min", "max"])
            pre_event.append(dict(policy=policy, measure=field, runs=len(extremes),
                                  ever_zero=int(extremes["min"].eq(0).sum()), ever_one=int(extremes["max"].eq(1).sum()),
                                  ever_near_zero=int(extremes["min"].le(.01).sum()), ever_near_one=int(extremes["max"].ge(.99).sum())))
    pd.DataFrame(pre_event).to_csv(RESULTS / "pre_breakdown_bounds.csv", index=False)
    pd.concat(summaries).to_csv(RESULTS / "checkpoint_summary.csv", index=False)
    pd.concat(contrasts).to_csv(RESULTS / "checkpoint_matched.csv", index=False)
    pd.DataFrame(boundaries).to_csv(RESULTS / "boundary_diagnostics.csv", index=False)


def analyze():
    runs = pd.read_csv(RESULTS / "runs.csv")
    daily = pd.read_csv(RESULTS / "daily.csv.gz")
    draws = np.random.default_rng(20261203).integers(300, size=(2500, 300))
    days = int(daily.day.max())
    checkpoint_results(runs, daily, draws, days)
    scenario_summary(runs, draws, days).to_csv(RESULTS / "scenario_summary.csv", index=False)
    matched_comparisons(runs, draws).to_csv(RESULTS / "matched_comparisons.csv", index=False)
    trajectory = daily.groupby(["policy", "day"])[["protest", "stability", "cohesion"]]
    mean = trajectory.mean().add_suffix("_mean")
    lower = trajectory.quantile(.10).add_suffix("_p10")
    upper = trajectory.quantile(.90).add_suffix("_p90")
    pd.concat([mean, lower, upper], axis=1).reset_index().to_csv(RESULTS / "trajectory_summary.csv", index=False)
    initial = runs.drop_duplicates("configuration_id").filter(regex="^initial_(mean|sd)_|^(mean|sd)_weight_")
    initial.describe(percentiles=[.10, .50, .90]).T.rename_axis("quantity").to_csv(RESULTS / "population_summary.csv")
    summarize_sensitivity()
    print("Saved scenario, matched, trajectory and sensitivity summaries.")


if __name__ == "__main__":
    analyze()
