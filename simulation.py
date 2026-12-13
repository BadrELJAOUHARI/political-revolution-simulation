from pathlib import Path

import networkx as nx
import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
POPULATION = 1000
DEFAULT_DAYS = 365
POLICIES = {
    "Concessions": [-.11, -.10, -.06, .10, -.04],
    "Repression": [.02, .11, .04, -.09, .26],
    "Status quo": [0, 0, 0, 0, 0],
}
ATTRIBUTES = ["pressure", "restrictions", "corruption", "trust", "fear"]
WEIGHTS = (.35, .25, .25, .15)
THRESHOLDS = (.35, .27, .37)
DAILY_FIELDS = ["protest", "stability", "cohesion", "mean_grievance", "mean_trust", "mean_fear"]


def generate_population(configuration, weights=WEIGHTS):
    population_rng = np.random.default_rng(configuration["population_seed"])
    means = np.array([configuration[f"design_{name}"] for name in ATTRIBUTES])
    attributes = population_rng.beta(12 * means, 12 * (1 - means), size=(POPULATION, 5))
    citizen_weights = population_rng.dirichlet(np.array(weights) * configuration["weight_concentration"], POPULATION)
    initial_protest = population_rng.random(POPULATION) < configuration["initial_protest_probability"]
    graph = nx.watts_strogatz_graph(
        POPULATION, configuration["ring_degree"], configuration["rewiring"], seed=configuration["graph_seed"]
    )
    adjacency = nx.to_scipy_sparse_array(graph, nodelist=range(POPULATION), dtype=float, format="csr")
    return attributes, citizen_weights, initial_protest, graph, adjacency


def policy_attributes(initial_attributes, policy, day, strength=1):
    progress = np.clip((day - 7) / 7, 0, 1)
    return np.clip(initial_attributes + progress * strength * np.array(POLICIES[policy]), 0, 1)


def grievance(attributes, weights):
    grievance_inputs = attributes[:, :4].copy()
    grievance_inputs[:, 3] = 1 - grievance_inputs[:, 3]
    return (weights * grievance_inputs).sum(axis=1)


def social_exposure(adjacency, degrees, previous_protest):
    protesting_neighbors = adjacency @ previous_protest
    return np.divide(protesting_neighbors, degrees, out=np.zeros_like(degrees), where=degrees > 0)


def next_protest(adjacency, degrees, previous_protest, grievances, fears, social_strength, fear_strength, draws):
    exposure = social_exposure(adjacency, degrees, previous_protest)
    log_odds = -4.3 + 5.3 * grievances + social_strength * exposure - fear_strength * fears + .85 * previous_protest
    return draws < expit(log_odds)


def first_streak(condition, length):
    streak = 0
    for day, qualifies in enumerate(condition[1:], start=1):
        streak = streak + 1 if qualifies else 0
        if streak == length:
            return day
    return None


def outcomes(daily, thresholds=THRESHOLDS):
    mobilization, stability, cohesion = thresholds
    daily = np.asarray(daily)
    return {
        "mobilization_day": first_streak(daily[:, 0] >= mobilization, 3),
        "collapse_day": first_streak((daily[:, 1] < stability) & (daily[:, 2] < cohesion), 5),
    }


def simulate(configuration, population, policy, *, fear_strength=2.8, policy_strength=1, load=1, playback=False, days=DEFAULT_DAYS):
    initial_attributes, weights, initial_protest, _, adjacency = population
    degrees = np.asarray(adjacency.sum(axis=1), dtype=float)
    daily_rng = np.random.default_rng(configuration["daily_seed"])
    daily = np.empty((days + 1, len(DAILY_FIELDS)))
    protest = initial_protest.copy()
    stability, cohesion = configuration["initial_stability"], configuration["initial_cohesion"]
    if playback:
        attributes_by_day = np.empty((days + 1, POPULATION, 5))
        protest_by_day = np.empty((days + 1, POPULATION), dtype=bool)

    for day in range(days + 1):
        attributes = policy_attributes(initial_attributes, policy, day, policy_strength)
        grievances = grievance(attributes, weights)
        trust, fear = attributes[:, 3], attributes[:, 4]
        if day:
            protest = next_protest(adjacency, degrees, protest, grievances, fear,
                                   configuration["social_strength"], fear_strength, daily_rng.random(POPULATION))
            participation = protest.mean()
            next_stability = stability + .035 * (trust.mean() - stability) + .015 * (cohesion - .5) - load * .036 * participation
            next_cohesion = cohesion + .025 * (.35 + .55 * trust.mean() - cohesion) - load * .038 * participation
            stability, cohesion = np.clip([next_stability, next_cohesion], 0, 1)
        daily[day] = protest.mean(), stability, cohesion, grievances.mean(), trust.mean(), fear.mean()
        if playback:
            attributes_by_day[day] = attributes
            protest_by_day[day] = protest
    if playback:
        return daily, protest_by_day, attributes_by_day
    return daily


def initial_features(population):
    attributes, weights, initial_protest, _, _ = population
    stats = {}
    for name, values in zip(ATTRIBUTES, attributes.T):
        stats[f"initial_mean_{name}"] = values.mean()
        stats[f"initial_sd_{name}"] = values.std()
    for name, values in zip(ATTRIBUTES[:4], weights.T):
        stats[f"mean_weight_{name}"] = values.mean()
        stats[f"sd_weight_{name}"] = values.std()
    stats["initial_protest"] = initial_protest.mean()
    return stats
