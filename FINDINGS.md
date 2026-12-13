# Findings at 365 days

The 900 main runs use the same 300 matched configurations, 1,000 citizens, policy rules and event definitions as the original release. All 54,900 daily rows through day 60 match the archived experiment exactly.

## Protest spread mostly early, while breakdown continued

By day 60, mass mobilization had occurred in 61 concessions, 58 repression and 78 status quo runs, out of 300 each. By day 365 those counts were 61, 58 and 85. Breakdown increased from 52, 70 and 108 by day 60 to 60, 104 and 148 by day 365. The additional 82 breakdowns across the three scenarios contrast with seven additional mobilizations. Mean day-365 participation was 17.1%, 16.2% and 28.3%, respectively.

At day 365, concessions and repression still had similar mean peak participation (25.33% and 25.18%). Their matched breakdown difference widened from 6.0 percentage points at day 60 to 14.7 points at day 365, with a paired 95% bootstrap interval of 11.0 to 19.0 points fewer breakdowns under concessions. Across all scenarios, 117 runs reached breakdown without mass mobilization by day 365, and nine mobilized without breaking down. These are first-event counts under separate model criteria.

## The longer runs reveal a floor effect

On day 365, none of the 900 protest shares were within one percentage point of 0% or 100%. The mean absolute daily change in participation over the final 30 snapshots was about 0.8 percentage points per scenario. In contrast, stability stayed at exactly zero for all final 30 snapshots in 40 concessions runs, 58 repression runs and 90 status quo runs. The corresponding cohesion counts were 35, 35 and 68. No run reached exactly zero stability or cohesion before its first confirmed breakdown.

The fixed policy offsets and clipped institutional stocks can keep the stocks at the floor after breakdown. Because the simulator continues with the same equations after this event, the flat trajectories describe its construction and have no modeled successor government or recovery process. The equations were retained for a direct, reproducible comparison. First-event times are more informative here than post-breakdown stock levels.

## What the classifiers learned from initial conditions

On the same 75 held-out configurations (225 runs), there were 55 mobilizations and 93 breakdowns by day 365. Logistic regression versus XGBoost ROC-AUC was 0.9996 versus 0.9853 for mobilization and 0.9850 versus 0.9678 for breakdown. Brier scores were 0.019 versus 0.047 and 0.053 versus 0.086, respectively. The paired 95% bootstrap intervals for XGBoost minus logistic Brier scores were 0.011 to 0.045 and 0.011 to 0.054. The classification targets change with the horizon even though the partition and day-zero features are the same. These are predictions of simulator events.

## Sensitivity at day 365

All nine alternatives retained the ordering for breakdown: concessions, repression, then status quo from lowest to highest. In the 100-configuration baseline subset these rates were 18%, 36% and 49%. Weaker social influence lowered them to 11%, 28% and 35%. Greater fear sensitivity lowered them to 13%, 18% and 31%. Halving the assumed policy effects raised concessions and repression to 33% and 40%, while status quo remained 49%. The sweep includes 2,100 additional simulations and 600 reclassifications. The ranking is conditional on the alternatives tested.

## Limits

The simulations use fixed networks and hypothetical inputs without empirical validation. Extending the horizon extends both the policy exposure and observation periods. Scenario contrasts measure behavior under those rules. The intervals reflect sampling under the design, with neither real-world forecast uncertainty nor uncertainty over the assumptions.