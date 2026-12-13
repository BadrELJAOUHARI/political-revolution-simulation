# Political revolution simulation

**Can a government crush protests and still collapse?**

This theoretical agent-based experiment follows protest participation and institutional breakdown in a fictional society. It accompanies **POLYNODE Reels 002 and 003** and publishes the simulation, the 365-day results, and the dashboard used to explore them.

![Three matched runs start with the same network and diverge in protest participation over the year.](media/matched-playback.gif)

*Saved playback of configuration 0. Gold nodes are citizens participating that day. Node positions are a network layout.*

## Project videos

| Part 1 · How the simulation works | Part 2 · What the experiment found |
| --- | --- |
| ![Fictional society from Reel 002](media/fictional-society.gif) | ![Tree ensemble and logistic regression from Reel 003](media/learning-preview.gif) |
| POLYNODE Reel 002 · Publication URL pending | POLYNODE Reel 003 · Publication URL pending |

## Research questions

- When does a protest spread beyond early participants?
- How often do sustained mobilization and institutional breakdown occur together?
- How do outcomes change when the same starting society follows a different scenario?
- How well can day-zero information predict simulator events, and how sensitive are the findings to the model's assumptions?

## Matched experimental design

```mermaid
flowchart LR
    A["300 starting configurations<br/>1,000 citizens each"] --> B["Concessions"]
    A --> C["Repression"]
    A --> D["Status quo"]
    B --> E["900 runs<br/>365 days per run"]
    C --> E
    D --> E
```

Each starting configuration supplies the same citizens, network, initial institutional state and daily random draws to all three scenarios. Pairing outcomes within a configuration controls differences in starting conditions and random shocks inside the model. The first seven days are identical across each trio. All random seeds are recorded. The design seed is `20261202`.

The loop in [experiments.py](experiments.py) generates each population once, then reuses it across policies.

```python
for configuration in configurations:
    population = generate_population(configuration)
    features = initial_features(population)
    playback = configuration["configuration_id"] == PLAYBACK_ID
    details = {}
    for policy in POLICIES:
        result = simulate(configuration, population, policy, playback=playback, days=days)
```

## From individuals to collective behavior

An agent-based model updates each citizen separately and measures the outcomes that emerge from their interactions. Each configuration independently samples population means from the ranges below. Individual attributes are then drawn from $\operatorname{Beta}(12m,12(1-m))$, conditional on the corresponding sampled mean $m$. The Beta distribution keeps the draws between zero and one.

| Attribute | Range of population means |
|---|---:|
| Economic pressure | 0.30–0.78 |
| Freedom restrictions | 0.26–0.72 |
| Perceived corruption | 0.30–0.76 |
| Institutional trust | 0.22–0.72 |
| Fear | 0.18–0.63 |

For citizen $i$, with pressure $E$, restrictions $R$, perceived corruption $K$ and institutional trust $T$, grievance is

$$
G_i=w_{i,E}E_i+w_{i,R}R_i+w_{i,K}K_i+w_{i,T}(1-T_i).
$$

A Dirichlet draw gives each citizen a different set of four nonnegative weights summing to one. The center is 35% pressure, 25% restrictions, 25% corruption, and 15% lack of trust. Each configuration samples a concentration between 12 and 60. Higher concentration places individual weights closer to the center.

```python
grievance_inputs = attributes[:, :4].copy()
grievance_inputs[:, 3] = 1 - grievance_inputs[:, 3]
return (weights * grievance_inputs).sum(axis=1)
```

### Network and daily participation

The simulation uses a fixed Watts–Strogatz small-world graph. Each configuration samples a ring degree from 4, 6 or 8 and a rewiring probability from 0.02 to 0.20. The network preview above shows the actual saved graph. Day-zero participation is a Bernoulli draw per citizen, with the configuration's initial probability sampled uniformly from 0.01 to 0.12.

Exposure $X_{i,t-1}$ is the fraction of a citizen's neighbors who participated the previous day, or zero for an isolate. Let $F$ be fear, $I$ prior participation, and $s$ the configuration's social influence coefficient, sampled uniformly from 1.5 to 5. The baseline rule is

$$
z_{i,t}=-4.3+5.3G_{i,t}+sX_{i,t-1}-2.8F_{i,t}+0.85I_{i,t-1},
\qquad p_{i,t}=\frac{1}{1+\exp(-z_{i,t})}.
$$

![The logistic curve maps log odds to participation probability, crossing 0.5 at zero.](media/logistic.png)

Citizens draw a uniform random number and participate if it falls below $p_{i,t}$. Everyone uses the same previous-day snapshot, so update order cannot determine who joins.

### Scenario assumptions and institutional dynamics

| Scenario | Pressure | Restrictions | Corruption | Trust | Fear |
|---|---:|---:|---:|---:|---:|
| Concessions | −0.11 | −0.10 | −0.06 | +0.10 | −0.04 |
| Repression | +0.02 | +0.11 | +0.04 | −0.09 | +0.26 |
| Status quo | 0 | 0 | 0 | 0 | 0 |

Offsets ramp from one-seventh on day 8 to full strength on day 14. They apply to the initial attributes and are clipped to $[0,1]$. These values specify hypothetical changes in the simulator.

Institutional stability $B$ and cohesion $C$ are abstract stocks initialized independently from $U(0.48,0.85)$ and $U(0.47,0.84)$. Using today's mean protest share $P$ and institutional trust $T$, both stocks update from their previous values and are then clipped to $[0,1]$.

$$
\Delta B=0.035(T-B)+0.015(C-0.5)-0.036P,\qquad
\Delta C=0.025(0.35+0.55T-C)-0.038P.
$$

| Event | Confirmation criterion |
|---|---|
| Mass mobilization | Participation at or above 35% for three consecutive days |
| Institutional breakdown | Stability below 0.27 **and** cohesion below 0.37 for five consecutive days |

The event date is the last day of the qualifying streak. Streaks start no earlier than day 1. Runs with no event by day 365 are right-censored. Breakdown means the model crossed its joint stock thresholds. Government overthrow, replacement and succession are outside the model. See the [complete protocol](METHODOLOGY.md).

## Main findings

Each row aggregates 300 runs. Mean peak participation is the average of each run's highest daily share.

| Scenario | Mass mobilization | Institutional breakdown | Mean peak protest participation |
|---|---:|---:|---:|
| Concessions | 61 / 300 (20.3%) | 60 / 300 (20.0%) | 25.3% |
| Repression | 58 / 300 (19.3%) | 104 / 300 (34.7%) | 25.2% |
| Status quo | 85 / 300 (28.3%) | 148 / 300 (49.3%) | 32.1% |

- Concessions and repression produced similar average peaks. The paired breakdown gap was 14.7 percentage points at day 365, with a 95% bootstrap interval of 11.0–19.0 points.
- After day 60, **7** more runs reached mass mobilization and **82** more reached breakdown.
- **117 of 312 breakdown runs (37.5%)** never reached the mobilization threshold. These runs could still have protesters.

![Breakdown frequencies with Wilson intervals over the 365-day experiment](figures/collapse.png)

![Empirical distributions of peak protest participation by scenario](figures/peak.png)

Monte Carlo repetition shows how outcomes vary across initial conditions. Event proportions use **95% Wilson intervals**. Mean peaks and matched differences use **2,500 bootstrap draws of entire configurations**. Trajectory bands show the middle 80% of runs at each day. These intervals describe variation under the simulated design. They do not measure uncertainty about how real governments respond.

[Protest trajectories](figures/protest.png) · [Institutional stability](figures/stability.png) · [Mobilization frequencies](figures/mobilization.png) · [Event timing](figures/event_timing.png) · [Matched contrasts](figures/matched.png) · [Detailed findings](FINDINGS.md)

## Predicting simulator events

Two binary targets record whether mobilization or breakdown occurs by day 365. The models use assigned policy and baseline information only, including sampled initial conditions, realized citizen attribute and weight means, network parameters and day-zero protest share. Identifiers, seeds and post-start measurements are excluded.

The split holds out **75 complete configurations (225 runs)**. Five-fold grouped cross-validation uses only the other 225 configurations. Keeping matched trios in the same partition prevents one policy version of a test society from appearing in training. Each model fits its own preprocessing on training data. Logistic regression uses an additive log-odds score. XGBoost combines 120 boosted, depth-three trees. Hyperparameters were fixed.

```python
model.fit(features.iloc[train_rows], train_truth)
predictions[name] = model.predict_proba(test_features)[:, 1]
```

| Held-out outcome | Logistic ROC-AUC | XGBoost ROC-AUC | Logistic Brier | XGBoost Brier |
|---|---:|---:|---:|---:|
| Mass mobilization | 0.9996 | 0.9853 | 0.019 | 0.047 |
| Institutional breakdown | 0.9850 | 0.9678 | 0.053 | 0.086 |

ROC-AUC measures the ranking of event versus non-event runs. The Brier score averages squared probability errors, so lower is better. Calibration compares mean predicted probability with the observed event rate in each bin. Logistic regression led on both measures for both targets. A roughly additive signal and a modest number of independent training configurations are plausible explanations that this experiment did not test.

![Held-out model scores for the two binary targets](figures/ml_performance.png)

[Probability calibration](figures/calibration.png) · [Full evaluation and confusion counts](results/ml_evaluation.csv) · [Paired uncertainty intervals](results/ml_paired.csv)

### Grouped permutation importance

Shuffle one input family in the held-out set and recalculate Brier loss with the fitted model. The importance is the mean over 12 shuffles,

$$
\Delta_{\mathrm{Brier}}=\frac{1}{12}\sum_{r=1}^{12}\mathrm{Brier}_{\mathrm{shuffled},r}-\mathrm{Brier}_{\mathrm{original}}.
$$

Related baseline inputs move jointly between matched configurations. Policy labels shuffle within matched trios. In logistic regression, the top increases for mobilization were **fear (0.1533)**, **social influence (0.1247)** and **economic pressure (0.1053)**. For breakdown, **institutional trust (0.1753)** ranked first. Permutation measures predictive reliance in a fitted model. Grievance weights are inputs to the simulator, and the two quantities answer different questions.

![Held-out Brier loss increases after grouped feature shuffles](figures/importance.png)

## Sensitivity analysis

Seven one-at-a-time alternatives reran the first 100 configurations under all three scenarios (**2,100 additional simulations**). Two alternatives reapplied event definitions to those saved baseline trajectories (**600 reclassifications**). Each comparison uses the same 100 starting configurations.

| Alternative | Change from baseline |
|---|---|
| Grievance weights | Center of 40/20/25/15 |
| Weight heterogeneity | Dirichlet concentration divided by 3 |
| Social influence | Social coefficient multiplied by 0.75 |
| Fear sensitivity | Fear coefficient 3.5 instead of 2.8 |
| Network rewiring | Rewiring probability multiplied by 0.25 |
| Policy intensity | Attribute offsets halved |
| Institutional protest load | Protest-load terms multiplied by 0.75 |
| Lenient events | Participation ≥0.30. Stability <0.30 and cohesion <0.40 |
| Strict events | Participation ≥0.40. Stability <0.24 and cohesion <0.34 |

Both threshold alternatives retain the three- and five-day streak requirements. Breakdown was least frequent under concessions and most frequent under status quo in all nine alternatives. The rates moved substantially. Greater fear sensitivity, for example, changed the three rates from 18% / 36% / 49% in the matched baseline subset to 13% / 18% / 31%.

![Sensitivity comparisons based on 2,100 runs and 600 trajectory reclassifications](figures/sensitivity.png)

## Limitations

- Parameters and outcome thresholds were chosen for a theoretical experiment. There is no empirical calibration or validation against historical cases.
- Networks are fixed. Institutional dynamics track two simplified stocks with bounded values. After breakdown the same equations continue without a successor government, and stability or cohesion can remain at zero.
- In each scenario, 46 mobilizations were confirmed before day 8. No breakdown was confirmed before the intervention ramp. See the [daily records and boundary diagnostics](DATA.md).
- Prediction performance measures held-out synthetic runs from the same model family. The scenario comparisons give no real-world policy recommendation.
- The sensitivity checks vary one assumption at a time in a subset. Interactions and broader parameter ranges could yield different patterns.

## Run locally

Use **Python 3.12**. The saved results and dashboard verification were produced with Python 3.12.14. Git is used for cloning.

```sh
git clone https://github.com/BadrELJAOUHARI/political-revolution-simulation.git
cd political-revolution-simulation
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` below, including during installation.

**Linux and macOS**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Examples, dashboard and verification**

```sh
python demo.py
python demo.py --configurations 4 --days 30
python experiments.py --pilot-only
python -m streamlit run app.py --server.address 127.0.0.1
python verify.py
```

The first command follows one starting configuration for 365 days across three policies. The second runs a short 12-run demonstration. Both print summaries without writing files. In the dashboard, open **Playback** and enable **Show all three matched scenarios side by side** to see the three same-start trajectories. The saved results are available immediately. The [offline report](RESULTS_REPORT.html) can also be opened locally in a browser.

**Reproduce the full results**

```sh
python experiments.py --days 365 --force
python sensitivity.py
python analysis.py
python learning.py
python report.py
python verify.py
```

Run these commands in a separate clone if you want to keep the checked-in snapshots for comparison. The first command recomputes 900 main runs. To recompute sensitivity instead of reusing its verified cache, remove **only** `results/sensitivity_manifest.json` in that clone before running `sensitivity.py`. Tables are written to `results/`, PNG and SVG plots to `figures/`, and animation exports to `video_data/`. Restart Streamlit to refresh cached outputs after regeneration.

## Repository layout

```text
simulation.py                 Citizen, network and institutional updates
experiments.py                Matched design, pilot checks and main runs
sensitivity.py                Seven model variants and two reclassifications
analysis.py                   Trajectories, intervals and matched contrasts
learning.py                   Grouped evaluation, calibration and importance
report.py                     Figures, offline HTML and aggregate exports
app.py                        Interactive Streamlit dashboard
demo.py                       Small in-memory runs
verify.py                     Dataset, playback and dashboard checks
results/                      Saved 365-day synthetic data and model metrics
figures/                      Scientific figures (PNG and SVG)
video_data/                   Matched playback and aggregate JSON
media/                        Lightweight animated previews
```

See the [data dictionary](DATA.md) for variable names, units and joins. The project uses Python, NumPy, pandas, SciPy, NetworkX, scikit-learn, XGBoost, Matplotlib, Streamlit and Plotly.

## Citation and license

El Jaouhari, Badr. *Political Revolution Simulation*. POLYNODE Studio. [GitHub repository](https://github.com/BadrELJAOUHARI/political-revolution-simulation). Cite the commit corresponding to the version you used.

A reuse license has yet to be selected. The short POLYNODE excerpts are silent. All experiment records are generated by the simulator.