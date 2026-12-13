import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
BG, GOLD, SLATE = "#101725", "#e1bd73", "#778eaf"

st.set_page_config(page_title="Political Revolution Experiment | POLYNODE", layout="wide")
st.title("The Political Revolution Experiment")
horizon = json.loads((RESULTS / "main_manifest.json").read_text())["days_per_run"] if (RESULTS / "main_manifest.json").is_file() else 0
st.caption(f"POLYNODE Studio · Fictional society · 1,000 citizens · {horizon} simulated days")


@st.cache_data(ttl=30)
def read_table(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


@st.cache_data(ttl=30)
def load_population():
    playback = json.loads((ROOT / "video_data/playback.json").read_text(encoding="utf-8"))
    coordinates = np.array(playback["coordinates"])
    edges = np.full((len(playback["edges"]), 3, 2), np.nan)
    edges[:, :2, :] = coordinates[np.array(playback["edges"])]
    return playback, coordinates, edges.reshape(-1, 2)


def show_figures(names):
    for name in names:
        path = FIGURES / f"{name}.png"
        if path.is_file():
            st.image(str(path))


def set_day(day):
    st.session_state.day = day
    st.session_state.pop("next_playback_day", None)


def toggle_play():
    st.session_state.playing = not st.session_state.playing
    st.session_state.pop("next_playback_day", None)
    if st.session_state.playing and st.session_state.day == horizon:
        set_day(0)


def playback_page():
    playback, coordinates, edges = load_population()
    configuration = playback["configuration"]
    st.caption(f"Matched configuration {configuration['configuration_id']} · "
               f"Population seed {configuration['population_seed']} · Graph seed {configuration['graph_seed']} · "
               f"Daily seed {configuration['daily_seed']}")
    policies = list(playback["scenarios"])
    policy = st.radio("Government scenario", policies, horizontal=True)
    compare = st.checkbox("Show all three matched scenarios side by side")
    show_edges = st.checkbox("Show network links", value=True)
    st.session_state.setdefault("playing", False)
    st.session_state.setdefault("day", 0)

    @st.fragment(run_every=.40 if st.session_state.playing else None)
    def playback_frame():
        if "next_playback_day" in st.session_state:
            st.session_state.day = st.session_state.pop("next_playback_day")
        controls = st.columns(2)
        if controls[0].button("Pause" if st.session_state.playing else "Play", on_click=toggle_play):
            st.rerun()
        controls[1].button("Restart", on_click=set_day, args=(0,))
        day = st.slider("Simulated day", 0, playback["horizon"], key="day", on_change=lambda: st.session_state.pop("next_playback_day", None))
        st.caption("Gold indicates protesting. Slate indicates not protesting. Positions are a fixed network layout.")
        selected_policies = policies if compare else [policy]
        columns = st.columns(len(selected_policies))
        for column, selected in zip(columns, selected_policies):
            scenario = playback["scenarios"][selected]
            daily = scenario["daily"]
            with column:
                st.subheader(selected)
                st.write(f"Day {day} · Protest {daily['protest'][day]:.1%} · "
                         f"Stability {daily['stability'][day]:.2f} · Cohesion {daily['cohesion'][day]:.2f}")
                figure = go.Figure()
                if show_edges:
                    figure.add_trace(go.Scattergl(x=edges[:, 0], y=edges[:, 1], mode="lines",
                                                  line=dict(color="rgba(125,149,179,.16)", width=.55), hoverinfo="skip"))
                state = np.array(list(scenario["protest_states"][day])) == "1"
                figure.add_trace(go.Scattergl(x=coordinates[:, 0], y=coordinates[:, 1], mode="markers",
                    marker=dict(color=np.where(state, GOLD, SLATE), size=5, opacity=.9),
                    customdata=np.column_stack([playback["citizen_ids"], np.where(state, "Protesting", "Not protesting")]),
                    hovertemplate="Citizen %{customdata[0]}<br>%{customdata[1]}<extra></extra>"))
                figure.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, margin=dict(l=4, r=4, b=4, t=4),
                                     height=390, showlegend=False, uirevision="fixed",
                                     xaxis=dict(visible=False, range=[-1.08, 1.08]),
                                     yaxis=dict(visible=False, range=[-1.08, 1.08], scaleanchor="x"))
                st.plotly_chart(figure, width="stretch", key=f"network-{selected}")
                for label, event in scenario["events"].items():
                    name = "Mass mobilization" if label == "mobilization_day" else "Breakdown"
                    if event is not None and event <= day:
                        st.write(f"{name} confirmed on day {event}.")
                    elif day == playback["horizon"]:
                        st.write(f"{name} absent by day {day}.")
                    else:
                        st.caption(f"{name} pending through day {day}.")
        if st.session_state.playing:
            if day < playback["horizon"]:
                # Widget callbacks and the next fragment pass apply the stored playback step.
                st.session_state.next_playback_day = day + 1
            else:
                st.session_state.playing = False
                st.rerun()

    playback_frame()


if not (RESULTS / "scenario_summary.csv").exists():
    st.error("Generate the experiment outputs with the commands in README.md.")
    st.stop()

page = st.sidebar.radio("Research view", ["Overview", "Playback", "Results", "Machine learning", "Sensitivity", "Methodology"])
if page == "Overview":
    summary = read_table("scenario_summary")
    st.subheader(f"{summary.runs.sum():,} completed main simulations")
    st.write("300 matched configurations, evaluated under three policies.")
    st.write("Mass mobilization: ≥35% protesting for three days. Breakdown: stability <0.27 and cohesion <0.37 for five days.")
    st.dataframe(summary[["policy", "runs", "mobilization_events", "collapse_events", "mean_peak", "mean_final"]], hide_index=True)
    if horizon == 365:
        st.markdown((ROOT / "FINDINGS.md").read_text(encoding="utf-8"))
elif page == "Playback":
    playback_page()
elif page == "Results":
    st.subheader("Short- and long-term checkpoints")
    checkpoints = read_table("checkpoint_summary")
    checkpoint_columns = ["day", "policy", "mobilization_events", "collapse_events", "mean_peak", "mean_final"]
    st.dataframe(checkpoints[checkpoint_columns], hide_index=True,
                 column_config={"mean_peak": st.column_config.NumberColumn("Mean peak", format="percent"),
                                "mean_final": st.column_config.NumberColumn("Mean at checkpoint", format="percent")})
    st.download_button("Download checkpoint summary with intervals", checkpoints.to_csv(index=False),
                       "checkpoint_summary.csv", "text/csv")
    with st.expander("Boundary saturation diagnostics"):
        st.dataframe(read_table("boundary_diagnostics"), hide_index=True)
    st.dataframe(read_table("scenario_summary"), hide_index=True)
    show_figures(["protest", "mobilization", "collapse", "event_timing", "peak", "stability", "matched"])
    configuration_id = st.number_input("Matched configuration to inspect", 0, 299, 0)
    runs = read_table("runs")
    st.dataframe(runs.loc[runs.configuration_id.eq(configuration_id)], hide_index=True)
    daily = pd.read_csv(RESULTS / "daily.csv.gz")
    selected = daily.loc[daily.configuration_id.eq(configuration_id)]
    for variable in ["protest", "stability", "cohesion"]:
        st.write(variable.capitalize())
        st.line_chart(selected.pivot(index="day", columns="policy", values=variable)[["Concessions", "Repression", "Status quo"]],
                      color=["#e1bd73", "#9aaeda", "#93baad"])
elif page == "Machine learning":
    st.caption(f"Predicting events by day {horizon} from initial conditions.")
    status = json.loads((RESULTS / "ml_status.json").read_text())
    for name, result in status.items():
        st.write(f"{name.capitalize()} · {result['status']} {result['test_events']} events in {result['test_runs']} test runs.")
    if (RESULTS / "ml_evaluation.csv").exists():
        st.dataframe(read_table("ml_evaluation"), hide_index=True)
        st.dataframe(read_table("ml_paired"), hide_index=True)
        show_figures(["ml_performance", "calibration", "importance"])
elif page == "Sensitivity":
    st.write("2,100 additional runs and 600 reclassifications, compared with the same first 100 baseline configurations.")
    show_figures(["sensitivity"])
    st.dataframe(read_table("sensitivity_summary"), hide_index=True)
else:
    st.markdown((ROOT / "METHODOLOGY.md").read_text(encoding="utf-8"))
