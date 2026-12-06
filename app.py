"""Interactive Streamlit Dashboard for ResQAgent (BTAM531 Intelligent AI Agent)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import streamlit as st

from agent import (
    AmbulanceStatus,
    CityEnvironment,
    IncidentSeverity,
    IncidentStatus,
    ResQAgent,
    compare_algorithms,
)

st.set_page_config(
    page_title="ResQAgent — Intelligent Emergency Dispatch AI",
    page_icon="🚑",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] { font-size: 1.45rem !important; }
    [data-testid="stMetricLabel"] { font-size: 0.85rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

SEVERITY_COLORS = {
    IncidentSeverity.CRITICAL: "#DC2626",
    IncidentSeverity.SEVERE: "#EA580C",
    IncidentSeverity.URGENT: "#D97706",
    IncidentSeverity.MODERATE: "#2563EB",
    IncidentSeverity.MINOR: "#6B7280",
}

STATUS_COLORS = {
    AmbulanceStatus.IDLE: "#16A34A",
    AmbulanceStatus.EN_ROUTE_TO_INCIDENT: "#E11D48",
    AmbulanceStatus.AT_SCENE: "#D97706",
    AmbulanceStatus.TRANSPORTING_TO_HOSPITAL: "#7C3AED",
    AmbulanceStatus.REPOSITIONING: "#0284C7",
}


def init_state(seed: int = 42, enable_repo: bool = True) -> None:
    env = CityEnvironment(seed=seed)
    agent = ResQAgent(env, enable_repositioning=enable_repo)
    st.session_state.env = env
    st.session_state.agent = agent
    st.session_state.seed = seed


if "env" not in st.session_state:
    init_state()


def draw_city_map(env: CityEnvironment, highlight_path: list[str] | None = None) -> plt.Figure:
    """Render the metropolitan road graph, traffic, hospitals, ambulances, and incidents."""
    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=150)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    # 1. Draw road segments colored by traffic / block status
    for edge in env.edges:
        n1, n2 = env.nodes[edge.u], env.nodes[edge.v]
        if edge.is_blocked:
            ax.plot(
                [n1.x, n2.x],
                [n1.y, n2.y],
                color="#EF4444",
                linestyle="--",
                linewidth=2.4,
                alpha=0.85,
                zorder=1,
            )
            mx, my = (n1.x + n2.x) / 2, (n1.y + n2.y) / 2
            ax.text(
                mx,
                my,
                "✕",
                color="#FCA5A5",
                fontsize=11,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=6,
            )
        else:
            if edge.traffic_factor >= 2.1:
                color, lw = "#F97316", 2.6
            elif edge.traffic_factor >= 1.5:
                color, lw = "#FACC15", 2.0
            else:
                color, lw = "#334155", 1.5
            ax.plot([n1.x, n2.x], [n1.y, n2.y], color=color, linewidth=lw, alpha=0.85, zorder=1)

    # 2. Draw active ambulance planned paths
    for amb in env.ambulances.values():
        if len(amb.planned_path) >= 2:
            xs = [env.nodes[nid].x for nid in amb.planned_path]
            ys = [env.nodes[nid].y for nid in amb.planned_path]
            ax.plot(
                xs,
                ys,
                color=STATUS_COLORS[amb.status],
                linewidth=3.4,
                linestyle="-.",
                alpha=0.9,
                zorder=3,
            )

    # Optional benchmark highlight path
    if highlight_path and len(highlight_path) >= 2:
        xs = [env.nodes[nid].x for nid in highlight_path]
        ys = [env.nodes[nid].y for nid in highlight_path]
        ax.plot(xs, ys, color="#38BDF8", linewidth=4.2, alpha=0.95, zorder=3)

    # 3. Draw city intersection nodes
    hospital_nodes = {h.node_id: h for h in env.hospitals.values()}
    for nid, node in env.nodes.items():
        if nid in hospital_nodes:
            ax.scatter(
                node.x,
                node.y,
                s=220,
                marker="P",
                color="#06B6D4",
                edgecolors="#ECFEFF",
                linewidths=1.3,
                zorder=4,
            )
        else:
            ax.scatter(
                node.x,
                node.y,
                s=85,
                color="#94A3B8",
                edgecolors="#1E293B",
                linewidths=1.0,
                zorder=4,
            )
        ax.text(
            node.x,
            node.y - 0.34,
            f"{nid}: {node.name}",
            color="#CBD5E1",
            fontsize=6.8,
            ha="center",
            va="top",
            zorder=5,
        )

    # 4. Draw active/waiting incidents
    for inc in env.incidents.values():
        if inc.status == IncidentStatus.RESOLVED:
            continue
        node = env.nodes[inc.node_id]
        c = SEVERITY_COLORS[inc.severity]
        ax.scatter(
            node.x + 0.18,
            node.y + 0.20,
            s=230,
            marker="*",
            color=c,
            edgecolors="#FFFFFF",
            linewidths=1.0,
            zorder=7,
        )
        ax.text(
            node.x + 0.25,
            node.y + 0.32,
            f"{inc.incident_id} ({inc.severity.name[:4]})",
            color="#FEF2F2",
            fontsize=7.2,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor=c, edgecolor="none", alpha=0.88),
            zorder=8,
        )

    # 5. Draw ambulances
    node_offset_count: dict[str, int] = {}
    for amb in env.ambulances.values():
        node = env.nodes[amb.current_node]
        idx = node_offset_count.get(amb.current_node, 0)
        node_offset_count[amb.current_node] = idx + 1
        dx = -0.22 + (idx * 0.22)
        dy = 0.22
        c = STATUS_COLORS[amb.status]
        ax.scatter(
            node.x + dx,
            node.y + dy,
            s=155,
            marker="^",
            color=c,
            edgecolors="#FFFFFF",
            linewidths=1.1,
            zorder=9,
        )
        ax.text(
            node.x + dx,
            node.y + dy + 0.20,
            amb.unit_id.replace("AMB-", "A"),
            color="#F8FAFC",
            fontsize=7.2,
            fontweight="bold",
            ha="center",
            zorder=10,
        )

    legend_handles = [
        mpatches.Patch(color="#16A34A", label="Ambulance (Idle)"),
        mpatches.Patch(color="#E11D48", label="Ambulance (En Route)"),
        mpatches.Patch(color="#7C3AED", label="Ambulance (Transporting)"),
        mpatches.Patch(color="#0284C7", label="Ambulance (Staging)"),
        mpatches.Patch(color="#06B6D4", label="Hospital ER (+)"),
        mpatches.Patch(color="#DC2626", label="Active Incident (*)"),
        mpatches.Patch(color="#F97316", label="Heavy Traffic / Blocked (--)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        ncol=2,
        fontsize=7.2,
        frameon=True,
        facecolor="#1E293B",
        edgecolor="#334155",
        labelcolor="#E2E8F0",
    )

    ax.set_xlim(0.4, 11.1)
    ax.set_ylim(0.2, 11.1)
    ax.set_title(
        f"MetroGrid City Emergency Network — Simulation Tick {env.tick} (1 tick = 1 min)",
        color="#F8FAFC",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#1E293B")
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
env: CityEnvironment = st.session_state.env
agent: ResQAgent = st.session_state.agent

with st.sidebar:
    st.title("🚑 ResQAgent Control")
    st.caption("BTAM531 — Utility-Based & Heuristic AI Dispatch Agent")

    with st.expander("⚙️ Simulation Settings", expanded=False):
        seed_val = st.number_input("Random Seed", min_value=1, max_value=9999, value=st.session_state.seed)
        repo_toggle = st.checkbox("Proactive Hotspot Staging", value=agent.enable_repositioning)
        agent.enable_repositioning = repo_toggle
        dyn_traffic = st.checkbox("Dynamic Traffic Fluctuations", value=True)
        if st.button("🔄 Reset Simulation", use_container_width=True):
            init_state(seed=int(seed_val), enable_repo=repo_toggle)
            st.rerun()

    if "dyn_traffic" not in locals():
        dyn_traffic = True

    st.subheader("🚨 Report New Emergency")
    node_options = {f"{nid} — {n.name} ({n.zone})": nid for nid, n in env.nodes.items()}
    sel_node_label = st.selectbox("Incident Location", list(node_options.keys()))
    sel_type = st.selectbox("Emergency Type", list(CityEnvironment.EMERGENCY_TYPES))
    sel_sev_label = st.selectbox(
        "Clinical Severity",
        [
            "5 - CRITICAL (Life-Threatening)",
            "4 - SEVERE",
            "3 - URGENT",
            "2 - MODERATE",
            "1 - MINOR",
        ],
    )
    sel_sev = IncidentSeverity(int(sel_sev_label.split(" ")[0]))

    if st.button("⚡ Trigger Incident & Run Agent", type="primary", use_container_width=True):
        env.create_incident(
            node_id=node_options[sel_node_label],
            emergency_type=sel_type,
            severity=sel_sev,
        )
        agent.run_agent_cycle()
        st.rerun()

    st.divider()
    st.subheader("⏱️ Step Simulation")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("▶ Step +1 Tick", use_container_width=True):
            agent.step(dynamic_traffic=dyn_traffic, auto_incident_prob=0.0)
            st.rerun()
    with col_s2:
        if st.button("⏩ Run +5 Ticks", use_container_width=True):
            for _ in range(5):
                agent.step(dynamic_traffic=dyn_traffic, auto_incident_prob=0.25)
            st.rerun()

    st.divider()
    st.subheader("🚧 Road Hazard Injection")
    edge_labels = {
        f"{e.u}<->{e.v}: {e.road_name} ({'BLOCKED' if e.is_blocked else f'{e.traffic_factor:.1f}x'})": (
            e.u,
            e.v,
            e.is_blocked,
        )
        for e in env.edges
    }
    sel_edge_label = st.selectbox("Select Road Segment", list(edge_labels.keys()))
    eu, ev, currently_blocked = edge_labels[sel_edge_label]
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        btn_label = "✅ Unblock" if currently_blocked else "⛔ Block Road"
        if st.button(btn_label, use_container_width=True):
            env.set_road_block(eu, ev, blocked=not currently_blocked)
            agent.run_agent_cycle()
            st.rerun()
    with col_r2:
        if st.button("🚦 Spike Traffic", use_container_width=True):
            env.set_traffic_factor(eu, ev, 2.8)
            agent.run_agent_cycle()
            st.rerun()

    st.divider()
    st.subheader("🧪 Demo Presets")
    if st.button("🔥 Rush Hour Surge (3 Emergencies)", use_container_width=True):
        env.create_incident("N03", "Cardiac", IncidentSeverity.CRITICAL)
        env.create_incident("N14", "Trauma", IncidentSeverity.SEVERE)
        env.create_incident("N18", "Stroke", IncidentSeverity.URGENT)
        agent.run_agent_cycle()
        st.rerun()

    if st.button("🌉 Bridge Collapse Reroute Demo", use_container_width=True):
        env.create_incident("N11", "Cardiac", IncidentSeverity.CRITICAL)
        agent.run_agent_cycle()
        env.set_road_block("N03", "N11", blocked=True)
        env.set_road_block("N09", "N11", blocked=True)
        agent.run_agent_cycle()
        st.rerun()

# ---------------------------------------------------------------------------
# Header & Top KPI Metrics
# ---------------------------------------------------------------------------
st.title("🚑 ResQAgent: Intelligent Emergency & Ambulance Dispatch AI")
st.caption(
    "Closed-loop Rational Agent combining **A\\* Heuristic Routing**, **Multi-Attribute Utility Triage**, "
    "**Dynamic Obstacle Re-routing**, and **Adaptive Hotspot Staging**."
)

metrics = env.get_metrics_summary()
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Sim Tick", f"{int(metrics['tick'])}m")
k2.metric("Resolved", f"{int(metrics['resolved_incidents'])}/{int(metrics['total_incidents'])}")
k3.metric("Avg ETA", f"{metrics['avg_response_min']:.1f}m")
k4.metric("SLA Hit", f"{metrics['sla_compliance_pct']:.0f}%")
k5.metric("Fleet Load", f"{metrics['fleet_utilization_pct']:.0f}%")
k6.metric("Reroutes", f"{int(metrics['total_reroutes'])}")

tab_map, tab_ops, tab_bench, tab_learn = st.tabs(
    [
        "🗺️ Live Dispatch Map & XAI Trace",
        "🏥 Fleet, Hospitals & Triage Queue",
        "🧭 Search Algorithm Benchmark",
        "📈 Adaptive Learning & Logs",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Live Map & Explainable Decision Trace
# ---------------------------------------------------------------------------
with tab_map:
    col_map, col_xai = st.columns([1.45, 1.0], gap="medium")
    with col_map:
        fig = draw_city_map(env)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_xai:
        st.subheader("🧠 Explainable AI Decision Trace")
        if not agent.decision_history:
            st.info(
                "No agent decisions yet. Use **Report New Emergency** or **Rush Hour Surge** "
                "in the sidebar to watch the Perceive → Reason → Act cycle in action."
            )
        else:
            # Prefer displaying the most recent DISPATCH/REROUTE with utility table if available
            priority_decisions = [
                d for d in agent.decision_history if d.action_type in ("DISPATCH", "REROUTE")
            ]
            latest = priority_decisions[-1] if priority_decisions else agent.decision_history[-1]
            badge_map = {
                "DISPATCH": "🟢 DISPATCH",
                "REROUTE": "🟠 DYNAMIC REROUTE",
                "REPOSITION": "🔵 PROACTIVE STAGING",
                "WAIT": "🟡 QUEUED",
            }
            st.markdown(f"**Featured Decision (Tick {latest.tick}):** `{badge_map.get(latest.action_type, latest.action_type)}`")
            st.success(latest.summary)
            for step_line in latest.reasoning_steps:
                st.markdown(f"- {step_line}")

            if latest.candidates:
                st.markdown("##### Candidate Utility Comparison (Top 5)")
                cand_df = pd.DataFrame(
                    [
                        {
                            "Unit": c.call_sign.split(" ")[0],
                            "Type": c.unit_type,
                            "Hospital": c.hospital_id,
                            "Scene ETA (m)": c.eta_to_scene_min,
                            "Time": c.time_score,
                            "Cap": c.capability_score,
                            "Hosp": c.hospital_score,
                            "Cov": c.coverage_score,
                            "Utility": c.total_utility,
                        }
                        for c in latest.candidates
                    ]
                )
                st.dataframe(cand_df, hide_index=True, use_container_width=True)

            if len(agent.decision_history) > 1:
                with st.expander("Recent Decision History", expanded=False):
                    for d in reversed(agent.decision_history[-8:]):
                        st.markdown(f"- **[Tick {d.tick}] `{d.action_type}`**: {d.summary}")

# ---------------------------------------------------------------------------
# Tab 2: Fleet, Hospitals & Incidents
# ---------------------------------------------------------------------------
with tab_ops:
    c_amb, c_hosp = st.columns(2)
    with c_amb:
        st.subheader("🚑 Ambulance Fleet Status")
        amb_rows = [
            {
                "ID": a.unit_id,
                "Call Sign": a.call_sign,
                "Tier": a.unit_type.value,
                "Node": f"{a.current_node} ({env.nodes[a.current_node].name})",
                "Status": a.status.value,
                "Incident": a.assigned_incident_id or "—",
                "Path": " → ".join(a.planned_path) if a.planned_path else "—",
                "Reroutes": a.reroutes_count,
            }
            for a in env.ambulances.values()
        ]
        st.dataframe(pd.DataFrame(amb_rows), hide_index=True, use_container_width=True)

    with c_hosp:
        st.subheader("🏥 Hospital ER Capacity & Specialties")
        hosp_rows = [
            {
                "ID": h.hospital_id,
                "Hospital": h.name,
                "Node": h.node_id,
                "Beds Free": f"{h.available_beds} / {h.total_beds}",
                "Occupancy": f"{h.occupancy_rate * 100:.0f}%",
                "Specialties": ", ".join(h.specialties),
            }
            for h in env.hospitals.values()
        ]
        st.dataframe(pd.DataFrame(hosp_rows), hide_index=True, use_container_width=True)

    st.subheader("📋 Emergency Incident Triage Log")
    if not env.incidents:
        st.info("No emergency incidents recorded yet.")
    else:
        inc_rows = [
            {
                "ID": i.incident_id,
                "Node": f"{i.node_id} ({env.nodes[i.node_id].name})",
                "Type": i.emergency_type,
                "Severity": f"{int(i.severity)} - {i.severity.name}",
                "Status": i.status.value,
                "Unit": i.assigned_ambulance_id or "—",
                "Hospital": i.assigned_hospital_id or "—",
                "SLA (m)": i.sla_target_min,
                "Response (m)": (
                    i.arrived_scene_tick - i.reported_tick
                    if i.arrived_scene_tick is not None
                    else "En Route"
                ),
            }
            for i in reversed(list(env.incidents.values()))
        ]
        st.dataframe(pd.DataFrame(inc_rows), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 3: Search Algorithm Benchmark
# ---------------------------------------------------------------------------
with tab_bench:
    st.subheader("🧭 Pathfinding Benchmark: A* Search vs Dijkstra vs Greedy Best-First")
    st.write(
        "Compare informed heuristic search (**A\\***) against uninformed (**Dijkstra**) and "
        "purely heuristic (**Greedy Best-First**) on the current live traffic & roadblock graph."
    )
    b1, b2 = st.columns(2)
    node_keys = list(node_options.keys())
    with b1:
        origin_label = st.selectbox("Origin Node", node_keys, index=16, key="bench_orig")
    with b2:
        dest_label = st.selectbox("Destination Node", node_keys, index=13, key="bench_dest")

    orig_id = node_options[origin_label]
    dest_id = node_options[dest_label]
    bench_results = compare_algorithms(env, orig_id, dest_id)

    bench_df = pd.DataFrame(
        [
            {
                "Algorithm": r.algorithm,
                "Path Found": r.found,
                "Travel Time (min)": r.total_time_min if r.found else None,
                "Distance (km)": r.total_distance_km if r.found else None,
                "Nodes Expanded": r.nodes_expanded,
                "Compute Time (ms)": r.computation_ms,
                "Route": " → ".join(r.path) if r.found else "No Path",
            }
            for r in bench_results
        ]
    )
    st.dataframe(bench_df, hide_index=True, use_container_width=True)

    c_chart, c_map2 = st.columns([1.0, 1.3])
    with c_chart:
        fig_b, ax_b = plt.subplots(figsize=(5.5, 4.0), dpi=140)
        algos = [r.algorithm for r in bench_results]
        expanded = [r.nodes_expanded for r in bench_results]
        times = [r.total_time_min if r.found else 0.0 for r in bench_results]
        bars = ax_b.bar(algos, expanded, color=["#10B981", "#6366F1", "#F59E0B"])
        ax_b.set_ylabel("Nodes Expanded (Lower = Faster Search)")
        ax_b.set_title("Search Efficiency Comparison")
        for bar, t_val in zip(bars, times):
            ax_b.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{int(bar.get_height())} nodes\n({t_val:.2f}m)",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax_b.set_ylim(0, max(expanded + [5]) * 1.28)
        plt.tight_layout()
        st.pyplot(fig_b, use_container_width=True)
        plt.close(fig_b)

    with c_map2:
        astar_path = bench_results[0].path if bench_results[0].found else None
        fig_m2 = draw_city_map(env, highlight_path=astar_path)
        st.pyplot(fig_m2, use_container_width=True)
        plt.close(fig_m2)

# ---------------------------------------------------------------------------
# Tab 4: Adaptive Learning & Analytics
# ---------------------------------------------------------------------------
with tab_learn:
    l_col1, l_col2 = st.columns(2)
    with l_col1:
        st.subheader("🔥 Learned Incident Hotspot Risk Scores")
        top_hotspots = agent.learner.get_top_hotspots(env, top_k=8)
        hs_df = pd.DataFrame(top_hotspots, columns=["Node ID", "Location", "Learned Risk"])
        st.dataframe(hs_df, hide_index=True, use_container_width=True)

        rec = agent.learner.recommend_repositioning(env)
        if rec:
            st.info(
                f"**Proactive Staging Recommendation:** Move `{rec.call_sign}` from "
                f"`{rec.from_node}` → `{rec.to_node_name}` ({rec.to_node}), ETA {rec.travel_time_min} min. "
                f"_{rec.reason}_"
            )
        else:
            st.success("All high-risk zones currently have an idle unit within target response coverage.")

    with l_col2:
        st.subheader("📊 Simulation KPI Trajectory")
        if agent.kpi_history:
            kpi_df = pd.DataFrame(agent.kpi_history).set_index("tick")
            st.line_chart(kpi_df[["avg_response_min", "sla_compliance_pct", "fleet_utilization_pct"]])
        else:
            st.info("Advance the simulation by at least 1 tick to view KPI trends.")

    st.subheader("📜 Chronological Environment & Agent Event Log")
    if env.event_log:
        st.code("\n".join(reversed(env.event_log[-30:])), language="text")
    else:
        st.caption("No events logged yet.")
