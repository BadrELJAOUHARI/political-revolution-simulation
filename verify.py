import json

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from experiments import RESULTS, VIDEO_DATA
from simulation import DAILY_FIELDS, POLICIES, ROOT, outcomes


DAYS = json.loads((RESULTS / "main_manifest.json").read_text())["days_per_run"]


def verify_numbers():
    runs = pd.read_csv(RESULTS / "runs.csv")
    daily = pd.read_csv(RESULTS / "daily.csv.gz")
    index = ["configuration_id", "policy"]
    assert len(runs) == 900 and runs.groupby("policy").size().eq(300).all()
    assert not runs.duplicated(index).any()
    assert len(daily) == 900 * (DAYS + 1) and not daily.duplicated([*index, "day"]).any()
    assert daily[DAILY_FIELDS].ge(0).all().all() and daily[DAILY_FIELDS].le(1).all().all()
    for key, records in daily.groupby(index):
        assert records.day.tolist() == list(range(DAYS + 1))
    before_policy = daily.loc[daily.day.lt(8)]
    assert before_policy.groupby(["configuration_id", "day"])[DAILY_FIELDS].nunique().eq(1).all().all()

    lookup = runs.set_index(index)
    for key, records in daily.groupby(index):
        matched = lookup.loc[key]
        for event, exact_day in outcomes(records[DAILY_FIELDS]).items():
            assert pd.isna(matched[event]) if exact_day is None else matched[event] == exact_day
        assert np.isclose(matched.peak_protest, records.protest.max())
        assert np.isclose(matched.final_protest, records.protest.iloc[-1])
    summary = pd.read_csv(RESULTS / "scenario_summary.csv").set_index("policy")
    for policy, sample in runs.groupby("policy"):
        assert summary.loc[policy, "mobilization_events"] == sample.mobilized.sum()
        assert summary.loc[policy, "collapse_events"] == sample.collapsed.sum()

    sensitivity = pd.read_csv(RESULTS / "sensitivity_runs.csv")
    assert len(sensitivity) == 3000 and sensitivity.groupby(["specification", "policy"]).size().eq(100).all()
    for _, sample in sensitivity.groupby("specification"):
        assert set(sample.configuration_id) == set(range(100))
    split = pd.read_csv(RESULTS / "ml_split.csv").set_index("configuration_id")
    assert split.index.is_unique and split.split.value_counts().to_dict() == {"train": 225, "test": 75}
    if (RESULTS / "ml_predictions.csv").exists():
        predictions = pd.read_csv(RESULTS / "ml_predictions.csv")
        assert split.loc[predictions.configuration_id].split.eq("test").all()
        assert predictions.probability.between(0, 1).all()
        for outcome, records in predictions.groupby("outcome"):
            matching_runs = lookup.loc[list(zip(records.configuration_id, records.policy))]
            np.testing.assert_array_equal(records.observed, matching_runs[outcome].astype(int))
        metrics = pd.read_csv(RESULTS / "ml_evaluation.csv")
        assert metrics[["tn", "fp", "fn", "tp"]].sum(axis=1).eq(225).all()
    return daily


def verify_exports(daily):
    playback = json.loads((VIDEO_DATA / "playback.json").read_text(encoding="utf-8"))
    aggregate = json.loads((VIDEO_DATA / "aggregate.json").read_text(encoding="utf-8"))
    assert sum(row["runs"] for row in aggregate["scenarios"]) == 900
    assert len(aggregate["trajectory_percentiles"]) == 3 * (DAYS + 1)
    assert playback["citizen_ids"] == list(range(1000)) and len(playback["coordinates"]) == 1000
    assert len(playback["edges"]) == playback["configuration"]["ring_degree"] * 500
    assert all(0 <= first < second < 1000 for first, second in playback["edges"])
    with np.load(RESULTS / "playback_citizens.npz") as people:
        np.testing.assert_allclose(people["weights"].sum(axis=1), 1)
        for policy in POLICIES:
            scenario = playback["scenarios"][policy]
            snapshot = np.array([list(row) for row in scenario["protest_states"]])
            assert snapshot.shape == (DAYS + 1, 1000) and set(np.unique(snapshot)) <= {"0", "1"}
            assert people[policy].shape == (DAYS + 1, 1000, 5)
            np.testing.assert_array_equal(snapshot == "1", people[f"{policy}_protest"])
            np.testing.assert_allclose(snapshot.astype(int).mean(axis=1), scenario["daily"]["protest"])
            selected = daily.loc[daily.configuration_id.eq(0) & daily.policy.eq(policy)]
            for variable in DAILY_FIELDS:
                np.testing.assert_allclose(selected[variable], scenario["daily"][variable])
            assert outcomes(selected[DAILY_FIELDS]) == scenario["events"]
    figures = ROOT / "figures"
    expected_figures = 11 if (RESULTS / "ml_evaluation.csv").exists() else 8
    assert len(list(figures.glob("*.svg"))) == len(list(figures.glob("*.png"))) == expected_figures
    assert (ROOT / "RESULTS_REPORT.html").read_text(encoding="utf-8").count("data:image/png;base64,") == expected_figures


def verify_dashboard():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    for page in ["Playback", "Results", "Machine learning", "Sensitivity", "Methodology", "Overview"]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, (page, str(app.exception))
        if page == "Playback":
            app.slider[0].set_value(DAYS).run()
            assert not app.exception and any(f"Day {DAYS}" in entry.value for entry in app.markdown)
            app.checkbox[0].check().run()
            assert not app.exception and len(app.get("plotly_chart")) == 3
            app.button[1].click().run()
            assert app.slider[0].value == 0
            app.button[0].click().run()
            assert app.button[0].label == "Pause"
            app.run()
            assert app.slider[0].value >= 1
            app.button[0].click().run()
            assert app.button[0].label == "Play"


if __name__ == "__main__":
    verify_exports(verify_numbers())
    verify_dashboard()
    report = {"status": "passed", "main_runs": 900, "horizon": DAYS, "trajectory_rows": 900 * (DAYS + 1),
              "checks": ["all event days recomputed", "matched states before policy", "counts and endpoints",
                         "holdout and prediction rows", "full playback arrays and JSON", "figures and offline HTML",
                         "Streamlit six views, matched panel, slider, restart, play and pause callbacks"]}
    (RESULTS / "verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
