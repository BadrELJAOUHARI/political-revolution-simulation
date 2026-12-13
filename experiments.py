import argparse
import hashlib
import json
from importlib.metadata import version

import networkx as nx
import numpy as np
import pandas as pd

from simulation import (ROOT, DEFAULT_DAYS, POLICIES, ATTRIBUTES, DAILY_FIELDS, POPULATION, WEIGHTS, THRESHOLDS,
                        generate_population, initial_features, outcomes, simulate, policy_attributes,
                        grievance, social_exposure, next_protest, first_streak)

RESULTS = ROOT / "results"
VIDEO_DATA = ROOT / "video_data"
DESIGN_SEED = 20261202
PLAYBACK_ID = 0


def sample_configurations():
    design = np.random.default_rng(DESIGN_SEED)
    for configuration_id in range(300):
        means = design.uniform([.30, .26, .30, .22, .18], [.78, .72, .76, .72, .63])
        yield {
            "configuration_id": configuration_id,
            **dict(zip((f"design_{name}" for name in ATTRIBUTES), means)),
            "weight_concentration": design.uniform(12, 60),
            "ring_degree": int(design.choice([4, 6, 8])),
            "rewiring": design.uniform(.02, .20),
            "initial_protest_probability": design.uniform(.01, .12),
            "initial_stability": design.uniform(.48, .85),
            "initial_cohesion": design.uniform(.47, .84),
            "social_strength": design.uniform(1.5, 5),
            **{name: int(design.integers(2**32)) for name in ["population_seed", "graph_seed", "daily_seed"]},
        }


def verify_pilot(configurations):
    graph = nx.Graph([(0, 1), (0, 2)])
    graph.add_node(3)
    adjacency = nx.to_scipy_sparse_array(graph, nodelist=range(4), dtype=float)
    degrees = np.asarray(adjacency.sum(axis=1))
    protest = np.array([False, True, False, False])
    np.testing.assert_array_equal(social_exposure(adjacency, degrees, protest), [.5, 0, 0, 0])
    # Agent 0 joins from agent 1's old state even though agent 1 leaves on that day.
    next_state = next_protest(adjacency, degrees, protest, np.zeros(4), np.zeros(4), 20, 0, np.full(4, .5))
    np.testing.assert_array_equal(next_state, [True, False, False, False])
    assert first_streak([True, True, True, False, True, True, True], 3) == 6
    trial = np.array([[.9, .1, .1]] + [[.35, .26, .36]] * 5)
    assert outcomes(trial) == {"mobilization_day": 3, "collapse_day": 5}
    trial[:, 2] = .37
    assert outcomes(trial)["collapse_day"] is None
    trial[:, 0] = 1
    trial[:, 1] = .8
    assert outcomes(trial)["collapse_day"] is None

    for configuration in configurations:
        population = generate_population(configuration)
        attributes, weights, initial, network, _ = population
        assert attributes.shape == (1000, 5) and weights.shape == (1000, 4)
        assert sorted(network) == list(range(1000)) and initial.dtype == bool
        assert np.all((attributes >= 0) & (attributes <= 1)) and (weights >= 0).all()
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        np.testing.assert_array_equal(generate_population(configuration)[0], attributes)
        baseline = simulate(configuration, population, "Status quo", days=60)
        np.testing.assert_array_equal(baseline, simulate(configuration, population, "Status quo", days=60))
        for policy, offsets in POLICIES.items():
            np.testing.assert_allclose(policy_attributes(attributes, policy, 8),
                                       np.clip(attributes + np.array(offsets) / 7, 0, 1))
            detail, states, history = simulate(configuration, population, policy, playback=True, days=60)
            np.testing.assert_array_equal(detail[:8], baseline[:8])
            np.testing.assert_array_equal(states.mean(axis=1), detail[:, 0])
            np.testing.assert_array_equal(states[0], initial)
            np.testing.assert_allclose(grievance(history[-1], weights).mean(), detail[-1, 3])
            assert states.dtype == bool and (detail >= 0).all() and (detail <= 1).all()
            assert (history >= 0).all() and (history <= 1).all()
            np.testing.assert_allclose(history[-1], np.clip(attributes + np.array(offsets), 0, 1))
    return {"status": "passed", "matched_configurations": len(configurations), "pilot_runs": 3 * len(configurations),
            "checks": ["population dimensions and bounds", "weights and seed reproducibility", "known graph and synchronous update",
                       "policy dose and day-0 through day-7 matching", "event thresholds and streaks", "trajectory-state agreement"]}


def run_summary(daily, thresholds=THRESHOLDS):
    events = outcomes(daily, thresholds)
    return {
        "peak_protest": daily[:, 0].max(), "final_protest": daily[-1, 0],
        "final_stability": daily[-1, 1], "final_cohesion": daily[-1, 2],
        "mobilized": events["mobilization_day"] is not None, "collapsed": events["collapse_day"] is not None, **events,
    }


def save_playback(configuration, population, scenarios, days):
    graph = population[3]
    positions = nx.spring_layout(graph, seed=configuration["graph_seed"], iterations=35, method="force")
    order = range(POPULATION)
    payload = {
        "schema_version": 1, "configuration": configuration, "horizon": days,
        "citizen_ids": list(order), "coordinates": [positions[i].round(5).tolist() for i in order],
        "edges": sorted([sorted(edge) for edge in graph.edges]),
        "attribute_fields": ATTRIBUTES, "weight_order": ATTRIBUTES[:4], "weights": population[1].tolist(),
        "decision_parameters": {"intercept": -4.3, "grievance": 5.3, "fear": 2.8, "persistence": .85},
        "event_thresholds": dict(zip(["mobilization_protest", "collapse_stability", "collapse_cohesion"], THRESHOLDS)),
        "scenarios": {},
    }
    for policy, (daily, states, _) in scenarios.items():
        payload["scenarios"][policy] = {
            "protest_states": ["".join(row.astype(np.uint8).astype(str)) for row in states],
            "daily": pd.DataFrame(daily, columns=DAILY_FIELDS).to_dict("list"),
            "events": outcomes(daily),
        }
    # Keep the animation payload small; preserve full precision states in a separate playback archive.
    np.savez_compressed(RESULTS / "playback_citizens.npz", weights=population[1],
                        initial_attributes=population[0], **{name: detail[2] for name, detail in scenarios.items()},
                        **{f"{name}_protest": detail[1] for name, detail in scenarios.items()})
    (VIDEO_DATA / "playback.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def fingerprint(days):
    digest = hashlib.sha256(str(days).encode())
    for name in ["METHODOLOGY.md", "simulation.py", "experiments.py", "sensitivity.py"]:
        digest.update((ROOT / name).read_bytes())
    for name in ["numpy", "pandas", "scipy", "networkx"]:
        digest.update(version(name).encode())
    return digest.hexdigest()


def run_experiments(force=False, pilot_only=False, days=DEFAULT_DAYS):
    RESULTS.mkdir(exist_ok=True)
    VIDEO_DATA.mkdir(exist_ok=True)
    configurations = list(sample_configurations())
    pilot = verify_pilot(configurations[:3])
    (RESULTS / "pilot_verification.json").write_text(json.dumps(pilot, indent=2))
    print("Pilot passed.", flush=True)
    if pilot_only:
        return
    cache = RESULTS / "main_manifest.json"
    files = [RESULTS / name for name in ["runs.csv", "daily.csv.gz", "playback_citizens.npz"]]
    files.append(VIDEO_DATA / "playback.json")
    signature = fingerprint(days)
    if not force and cache.exists() and json.loads(cache.read_text())["signature"] == signature and all(p.exists() for p in files):
        print("Using verified design cache for 900 main runs.")
        return

    run_rows, trajectory_frames = [], []
    for configuration in configurations:
        population = generate_population(configuration)
        features = initial_features(population)
        playback = configuration["configuration_id"] == PLAYBACK_ID
        details = {}
        for policy in POLICIES:
            result = simulate(configuration, population, policy, playback=playback, days=days)
            daily = result[0] if playback else result
            run_rows.append({**configuration, **features, "policy": policy, **run_summary(daily)})
            frame = pd.DataFrame(daily, columns=DAILY_FIELDS)
            trajectory_frames.append(frame.assign(configuration_id=configuration["configuration_id"], policy=policy, day=range(days + 1)))
            if playback:
                details[policy] = result
        if playback:
            save_playback(configuration, population, details, days)
    runs = pd.DataFrame(run_rows)
    daily = pd.concat(trajectory_frames, ignore_index=True)
    assert len(runs) == 900 and len(daily) == 900 * (days + 1)
    runs.to_csv(RESULTS / "runs.csv", index=False)
    daily.to_csv(RESULTS / "daily.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    cache.write_text(json.dumps({"signature": signature, "runs": len(runs), "days_per_run": days,
                                 "design_seed": DESIGN_SEED, "playback_id": PLAYBACK_ID}, indent=2))
    print(f"Completed {len(runs)} main runs.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    arguments = parser.parse_args()
    if arguments.days < 5:
        parser.error("--days must be at least 5")
    run_experiments(arguments.force, arguments.pilot_only, arguments.days)
