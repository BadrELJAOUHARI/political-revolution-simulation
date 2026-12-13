# Model and experiment design

This protocol was written before the pilot and main experiment. It describes a synthetic society. All parameters are hypothetical and no historical or individual records enter the model.

## Citizens and network

Each configuration has 1,000 citizens. Independently sample each population mean from the ranges below, then draw individual attributes from Beta(12 × mean, 12 × (1 − mean)). The Beta distribution generates values between zero and one. A mean and concentration control the center and spread. The five individual draws are independent conditional on the configuration. Trust is reversed only for the grievance calculation.

| Population mean | Uniform range |
|---|---|
| Economic pressure | 0.30–0.78 |
| Freedom restrictions | 0.26–0.72 |
| Perceived corruption | 0.30–0.76 |
| Institutional trust | 0.22–0.72 |
| Fear | 0.18–0.63 |

A Dirichlet draw assigns each citizen four nonnegative weights summing to one. Its center is [0.35, 0.25, 0.25, 0.15], with concentration sampled uniformly from 12 to 60. Higher concentration makes citizens' weights more alike. Grievance is the weighted sum of pressure, restrictions, corruption and (1 − trust).

Use a Watts–Strogatz graph with ring degree sampled uniformly from {4, 6, 8}, and rewiring probability uniform from 0.02 to 0.20. Six is the center of the degree design. Rewiring creates long links while preserving the number of edges. Exposure is the count of protesting neighbors divided by degree, with zero exposure for isolates. The graph is fixed. Playback uses a seeded spring layout computed once for the designated configuration, solely for display. See [Watts and Strogatz](https://doi.org/10.1038/30918).

## Daily update and scenarios

Day 0 starts from the generated citizens. Initial protest probability is uniform from 0.01 to 0.12 across configurations. Initial stability is uniform from 0.48 to 0.85 and cohesion from 0.47 to 0.84. Social influence strength is uniform from 1.5 to 5.0. All listed design draws are independent.

Each day use the previous day's protest states to compute exposure, then compute log odds −4.3 + 5.3 × grievance + social strength × exposure − 2.8 × fear + 0.85 × previous participation. The sigmoid converts log odds into a probability. One independent uniform draw per citizen and day turns that probability into participation. This lets people join or leave. All people update together. The same uniforms are used across matched policies, and results can still differ because probabilities differ.

A fixed policy ramp applies to day 8 through day 14 with fractions 1/7 through 1, then holds. Each change is an offset to the initial attributes, clipped to [0,1]. It is not a daily cumulative change. The government's assigned scenario affects no other rule directly.

| Scenario | Pressure | Restrictions | Corruption | Trust | Fear |
|---|---:|---:|---:|---:|---:|
| Concessions | −0.11 | −0.10 | −0.06 | +0.10 | −0.04 |
| Repression | +0.02 | +0.11 | +0.04 | −0.09 | +0.26 |
| Status quo | 0 | 0 | 0 | 0 | 0 |

These are stylized countervailing assumptions about grievance, fear and legitimacy. They describe no actionable interventions or real-country strategy.

Let B, C, P and T denote institutional stability, cohesion, mean protest and mean trust. After updating participation, update both institutional variables using their previous values and today's P and T. Synchronous, clipped changes are:

- B increases by 0.035 × (T − B) + 0.015 × (C − 0.5) − 0.036 × P.
- C increases by 0.025 × (0.35 + 0.55 × T − C) − 0.038 × P.

These are two abstract stocks. Recovery toward trust-related levels competes with protest load. The model continues its equations after the first breakdown signal, so subsequent days describe the simulator state under a fixed rule, with no modeled succession.

Mass mobilization is ≥35% participation for three consecutive days. Breakdown requires stability <0.27 AND cohesion <0.37 for five consecutive days. Event day is the day the streak is confirmed, using days 1 through the configured horizon. Day 0 is an initial condition. Follow-up ends at the configured horizon, with right-censoring for events absent by then. Neither criterion is a political law.

## Pilot, main comparisons and sensitivity

Use NumPy design seed 20261202 to sample 300 independent configurations. Each records population, graph and daily-draw seeds. Evaluate all three policies on each initial configuration using common random numbers. The main horizon is 365 days plus the day-0 snapshot. Compare cumulative events and current states at days 30, 60, 90, 180 and 365. At each checkpoint, censor later events and recompute peak participation through that day. Verify the entire 60-day prefix against the archived run. Retain the first sampled configuration (ID 0, selected before outcomes) for all playback exports.

Report descriptive means and medians and event counts. Trajectory bands show the middle 80% of runs at each day. Bootstrap whole configurations (2,500 resamples, 95% percentile intervals) for mean differences and mean peak participation. For single-scenario event proportions use Wilson 95% intervals, including at zero or 100%. For each binary matched contrast with no discordance, report the percentile interval as degenerate and give the omitted uncertainty bound from the Wilson interval on discordance. Day summaries among events only are conditional on occurrence. Also report restricted mean event-free days through each checkpoint, using that checkpoint day for censored runs. Intervals describe Monte Carlo sampling under this design. They neither cover misspecification nor correct for multiple comparisons.

Use the first 100 configurations for one-at-a-time sensitivity checks. Compare each variant with the same 100 baseline configurations. Run seven dynamics variants (2,100 additional simulations): grievance weights [0.40, 0.20, 0.25, 0.15], Dirichlet concentration ÷3, social coefficient ×0.75, fear coefficient ×1.25, rewiring ×0.25, policy offsets ×0.5, and institutional protest loads ×0.75. Reclassify saved baseline trajectories with two sets of event rules (600 reclassifications, zero additional dynamic runs). Lenient rules are participation ≥0.30 for 3 days and stability <0.30 with cohesion <0.40 for 5 days. Strict rules are ≥0.40 for 3 days and <0.24 with <0.34 for 5 days. These are isolated perturbations, so interactions and wider parameter ranges remain open.

## Long-horizon diagnostic

At each checkpoint, report the shares of runs at exact 0 and 1 and within one percentage point of either bound for participation, stability and cohesion. Count runs spending all of their final 30 snapshots near or exactly at a bound and show the final 30-day mean absolute daily change. Compare bounds for all runs and runs that have yet to break down. Persistent zero stability or cohesion can be a consequence of clipping combined with fixed policy and continued post-breakdown dynamics. Keep the original rules so the horizon comparison isolates follow-up length.

## Prediction and model evaluation

Use only the sampled initial conditions, assigned scenario and realized day-0 attribute means, weight means and protest fraction. Exclude seeds and identifiers from features. Separate outcomes are event indicators by the configured endpoint. The original 60-day model comparison is archived. Hold out 25% of configurations with a fixed seed. Use stratified grouped five-fold cross-validation within training to describe performance. Fix logistic regression with scaled numerical features and XGBoost with 120 depth-3 trees, learning rate 0.05, subsample and feature fractions 0.90. Both use a training-only preprocessing pipeline and a fixed 0.50 decision cutoff. Include a training prevalence reference. Skip either outcome if training has fewer than 20 distinct configurations supporting either class or held-out data has fewer than 5. Skip individual folds with only one class.

Compare ROC area (ranking), average precision (step-weighted precision–recall area), Brier score (mean squared probability error), log loss (penalizes overconfident errors), and confusion counts. Compare five equal-width probability bins and report their counts. Bootstrap whole test configurations for 95% intervals and paired differences, conditional on the already fitted models. Report valid replicate counts when a bootstrap sample has one outcome class. For feature importance, measure the increase in held-out Brier loss after 12 shuffles. Shuffle initial features between intact configurations and shuffle policy within each matched trio. Because multiple inputs represent the same underlying conditions, related initial features are shuffled together. This gives descriptive predictive reliance with repeat variation, not causal importance. Learning estimates simulator behavior conditional on this fictional design.

Verification tests implementation against its stated rules. Sensitivity checks changes under other stated rules. Empirical validation would compare the model against independent real observations and is outside this project. See [grouped cross-validation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) and [XGBoost's original paper](https://doi.org/10.1145/2939672.2939785).
