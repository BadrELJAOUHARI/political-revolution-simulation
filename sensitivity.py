import json

import numpy as np
import pandas as pd

from experiments import RESULTS, fingerprint, run_summary
from simulation import DAILY_FIELDS, POLICIES, WEIGHTS, generate_population, simulate

VARIANTS = {
    "Weights 40/20/25/15": ("weights", (.40, .20, .25, .15)),
    "More heterogeneous weights": ("weight_concentration", 1 / 3),
    "Weaker social influence": ("social_strength", .75),
    "Greater fear sensitivity": ("fear_strength", 3.5),
    "Fewer rewired links": ("rewiring", .25),
    "Half policy intensity": ("policy_strength", .5),
    "Lower institutional protest load": ("load", .75),
    "Lenient event definitions": ("thresholds", (.30, .30, .40)),
    "Strict event definitions": ("thresholds", (.40, .24, .34)),
}


def run_sensitivity():
    cache = RESULTS / "sensitivity_manifest.json"
    output = RESULTS / "sensitivity_runs.csv"
    days = json.loads((RESULTS / "main_manifest.json").read_text())["days_per_run"]
    signature = fingerprint(days)
    if cache.exists() and output.exists() and json.loads(cache.read_text())["signature"] == signature:
        print("Using sensitivity cache.")
        return
    main = pd.read_csv(RESULTS / "runs.csv")
    daily = pd.read_csv(RESULTS / "daily.csv.gz")
    main = main.loc[main.configuration_id < 100]
    daily = daily.loc[daily.configuration_id < 100]
    trajectories = {key: frame.sort_values("day")[DAILY_FIELDS].to_numpy()
                    for key, frame in daily.groupby(["configuration_id", "policy"])}
    outcome_columns = list(run_summary(np.zeros((days + 1, len(DAILY_FIELDS)))))
    rows = main[["configuration_id", "policy", *outcome_columns]].assign(specification="Baseline subset").to_dict("records")
    configurations = main.drop_duplicates("configuration_id").to_dict("records")
    for specification, (parameter, value) in VARIANTS.items():
        for configuration in configurations:
            alternative = configuration.copy()
            configuration_id = configuration["configuration_id"]
            weights, options = WEIGHTS, {}
            if parameter in ["weight_concentration", "social_strength", "rewiring"]:
                alternative[parameter] *= value
            elif parameter == "weights":
                weights = value
            elif parameter != "thresholds":
                options[parameter] = value
            if parameter != "thresholds":
                population = generate_population(alternative, weights)
            for policy in POLICIES:
                if parameter == "thresholds":
                    summary = run_summary(trajectories[configuration_id, policy], value)
                else:
                    summary = run_summary(simulate(alternative, population, policy, days=days, **options))
                rows.append(dict(specification=specification, configuration_id=configuration_id, policy=policy, **summary))
        print(f"Finished {specification}.", flush=True)
    table = pd.DataFrame(rows)
    assert len(table) == 3000 and not table.duplicated(["specification", "configuration_id", "policy"]).any()
    table.to_csv(output, index=False)
    cache.write_text(json.dumps({"signature": signature, "additional_runs": 2100, "reclassified": 600,
                                 "baseline_reused": 300, "variants": VARIANTS}, indent=2))


if __name__ == "__main__":
    run_sensitivity()
