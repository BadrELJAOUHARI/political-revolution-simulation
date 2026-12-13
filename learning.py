import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, log_loss, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from experiments import RESULTS

FEATURE_FAMILIES = {
    "Economic pressure": ["design_pressure", "initial_mean_pressure"],
    "Freedom restrictions": ["design_restrictions", "initial_mean_restrictions"],
    "Perceived corruption": ["design_corruption", "initial_mean_corruption"],
    "Institutional trust": ["design_trust", "initial_mean_trust"],
    "Fear": ["design_fear", "initial_mean_fear"],
    "Grievance weights": ["weight_concentration", "mean_weight_pressure", "mean_weight_restrictions",
                          "mean_weight_corruption", "mean_weight_trust"],
    "Initial institutions": ["initial_stability", "initial_cohesion"],
    "Initial protest": ["initial_protest_probability", "initial_protest"],
    "Network": ["ring_degree", "rewiring"],
    "Social influence": ["social_strength"],
    "Assigned policy": ["policy"],
}
FEATURES = [column for family in FEATURE_FAMILIES.values() for column in family]
METRICS = ["roc_auc", "average_precision", "brier", "log_loss"]


def metrics(truth, probability):
    variable = len(np.unique(truth)) == 2
    return {
        "roc_auc": roc_auc_score(truth, probability) if variable else np.nan,
        "average_precision": average_precision_score(truth, probability) if variable else np.nan,
        "brier": brier_score_loss(truth, probability),
        "log_loss": log_loss(truth, probability, labels=[0, 1]),
    }


def models():
    numeric = [column for column in FEATURES if column != "policy"]
    policy = ("policy", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["policy"])
    return {
        "Logistic regression": make_pipeline(
            ColumnTransformer([("numeric", StandardScaler(), numeric), policy]), LogisticRegression(max_iter=1000)),
        "XGBoost": make_pipeline(
            ColumnTransformer([("numeric", "passthrough", numeric), policy]),
            XGBClassifier(n_estimators=120, max_depth=3, learning_rate=.05, subsample=.9,
                          colsample_bytree=.9, n_jobs=2, random_state=20261204, eval_metric="logloss")),
    }


def importance(model, features, truth, groups, rng):
    baseline = brier_score_loss(truth, model.predict_proba(features)[:, 1])
    blocks = np.array(list(pd.Series(groups).groupby(groups, sort=False).indices.values()))
    for family, columns in FEATURE_FAMILIES.items():
        scores = []
        for _ in range(12):
            shuffled = features.copy()
            if family == "Assigned policy":
                source_rows = np.concatenate([rng.permutation(block) for block in blocks])
            else:
                source_rows = blocks[rng.permutation(len(blocks))].ravel()
            shuffled.loc[blocks.ravel(), columns] = features.iloc[source_rows][columns].to_numpy()
            scores.append(brier_score_loss(truth, model.predict_proba(shuffled)[:, 1]) - baseline)
        yield dict(feature_family=family, mean_brier_increase=np.mean(scores), repeat_sd=np.std(scores, ddof=1))


def evaluate():
    runs = pd.read_csv(RESULTS / "runs.csv").sort_values(["configuration_id", "policy"]).reset_index(drop=True)
    groups = runs.configuration_id.to_numpy()
    features = runs[FEATURES]
    train_rows, test_rows = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=20261204).split(features, groups=groups))
    train_groups, test_groups = groups[train_rows], groups[test_rows]
    assert not set(train_groups) & set(test_groups)
    pd.DataFrame({"configuration_id": sorted(set(groups)),
                  "split": ["test" if group in test_groups else "train" for group in sorted(set(groups))]}).to_csv(RESULTS / "ml_split.csv", index=False)
    test_features = features.iloc[test_rows].reset_index(drop=True)
    blocks = np.array(list(pd.Series(test_groups).groupby(test_groups, sort=False).indices.values()))
    rng = np.random.default_rng(20261204)
    samples = blocks[rng.integers(len(blocks), size=(500, len(blocks)))].reshape(500, -1)
    report = {name: [] for name in ["evaluation", "intervals", "paired", "calibration", "importance", "cv", "predictions"]}
    outcome_status = {}
    for outcome in ["mobilized", "collapsed"]:
        train_truth = runs[outcome].iloc[train_rows].astype(int).to_numpy()
        test_truth = runs[outcome].iloc[test_rows].astype(int).to_numpy()
        train_support = [len(set(train_groups[train_truth == label])) for label in [0, 1]]
        test_support = [len(set(test_groups[test_truth == label])) for label in [0, 1]]
        status = dict(train_runs=len(train_rows), test_runs=len(test_rows), train_events=int(train_truth.sum()),
                      test_events=int(test_truth.sum()), train_class_configurations=train_support, test_class_configurations=test_support)
        outcome_status[outcome] = status
        if min(train_support) < 20 or min(test_support) < 5:
            status["status"] = "Skipped: insufficient independent configurations in at least one class."
            continue
        status["status"] = "Evaluated"
        folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261204).split(
            features.iloc[train_rows], train_truth, train_groups))
        bootstrap_scores = {}
        predictions = {"Training prevalence": np.full(len(test_rows), train_truth.mean())}
        for name, model in models().items():
            for fold_number, (fit_rows, validation_rows) in enumerate(folds, start=1):
                assert not set(train_groups[fit_rows]) & set(train_groups[validation_rows])
                if len(np.unique(train_truth[fit_rows])) < 2 or len(np.unique(train_truth[validation_rows])) < 2:
                    continue
                fitted = clone(model).fit(features.iloc[train_rows[fit_rows]], train_truth[fit_rows])
                probability = fitted.predict_proba(features.iloc[train_rows[validation_rows]])[:, 1]
                report["cv"].append(dict(outcome=outcome, model=name, fold=fold_number, **metrics(train_truth[validation_rows], probability)))
            model.fit(features.iloc[train_rows], train_truth)
            predictions[name] = model.predict_proba(test_features)[:, 1]
            for row in importance(model, test_features, test_truth, test_groups, rng):
                report["importance"].append(dict(outcome=outcome, model=name, **row))

        for name, probabilities in predictions.items():
            tn, fp, fn, tp = confusion_matrix(test_truth, probabilities >= .5, labels=[0, 1]).ravel()
            report["evaluation"].append(dict(outcome=outcome, model=name, tn=tn, fp=fp, fn=fn, tp=tp, **metrics(test_truth, probabilities)))
            for row, probability in zip(test_rows, probabilities):
                report["predictions"].append(dict(outcome=outcome, model=name, configuration_id=groups[row],
                    policy=runs.policy.iloc[row], observed=int(runs[outcome].iloc[row]), probability=probability))
            bins = np.minimum((probabilities * 5).astype(int), 4)
            for bin_number in range(5):
                in_bin = bins == bin_number
                if in_bin.any():
                    report["calibration"].append(dict(outcome=outcome, model=name, bin=bin_number,
                        count=in_bin.sum(), mean_probability=probabilities[in_bin].mean(), observed_rate=test_truth[in_bin].mean()))
            bootstrap_scores[name] = pd.DataFrame([metrics(test_truth[sample], probabilities[sample]) for sample in samples])
            for metric in METRICS:
                finite = bootstrap_scores[name][metric].dropna()
                low, high = finite.quantile([.025, .975])
                report["intervals"].append(dict(outcome=outcome, model=name, metric=metric, low=low, high=high, valid_draws=len(finite)))
        differences = bootstrap_scores["XGBoost"] - bootstrap_scores["Logistic regression"]
        for metric in METRICS:
            finite = differences[metric].dropna()
            low, high = finite.quantile([.025, .975])
            observed = metrics(test_truth, predictions["XGBoost"])[metric] - metrics(test_truth, predictions["Logistic regression"])[metric]
            report["paired"].append(dict(outcome=outcome, metric=metric, xgboost_minus_logistic=observed,
                                         low=low, high=high, valid_draws=len(finite)))
    for name, rows in report.items():
        path = RESULTS / f"ml_{name}.csv"
        if rows:
            pd.DataFrame(rows).to_csv(path, index=False)
        elif path.exists():
            path.unlink()
    (RESULTS / "ml_status.json").write_text(json.dumps(outcome_status, indent=2))
    print({name: row["status"] for name, row in outcome_status.items()})


if __name__ == "__main__":
    evaluate()
