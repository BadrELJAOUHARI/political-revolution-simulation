"""Run a small matched demonstration in memory."""
import argparse

import pandas as pd

from experiments import run_summary, sample_configurations
from simulation import DEFAULT_DAYS, POLICIES, generate_population, simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configurations", type=int, default=1, choices=range(1, 21), metavar="N",
                        help="Number of matched starting configurations (1–20)")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    args = parser.parse_args()
    if args.days < 5:
        parser.error("--days must be at least 5")
    rows = []
    for configuration in list(sample_configurations())[:args.configurations]:
        population = generate_population(configuration)
        for policy in POLICIES:
            daily = simulate(configuration, population, policy, days=args.days)
            rows.append({"configuration": configuration["configuration_id"],
                         "scenario": policy, **run_summary(daily)})
    print(f"Demonstration: {len(rows)} runs, {args.days} days per run.")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()