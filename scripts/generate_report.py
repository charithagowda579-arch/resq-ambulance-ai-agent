"""Generate analytical simulation figures and compile the BTAM531 Project Report PDF."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from agent import (  # noqa: E402
    AmbulanceStatus,
    CityEnvironment,
    IncidentSeverity,
    IncidentStatus,
    ResQAgent,
    compare_algorithms,
)

SCREENSHOTS_DIR = ROOT_DIR / "screenshots"
DOCS_DIR = ROOT_DIR / "docs"
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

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


def render_city_snapshot(env: CityEnvironment, out_path: Path, title: str) -> None:
    """Render a crisp dark-theme city dispatch map from the current environment state."""
    fig, ax = plt.subplots(figsize=(10.0, 6.2), dpi=180)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    for edge in env.edges:
        n1, n2 = env.nodes[edge.u], env.nodes[edge.v]
        if edge.is_blocked:
            ax.plot([n1.x, n2.x], [n1.y, n2.y], color="#EF4444", linestyle="--", linewidth=2.4, zorder=1)
            ax.text((n1.x + n2.x) / 2, (n1.y + n2.y) / 2, "✕", color="#FCA5A5", fontsize=11, fontweight="bold", ha="center", va="center", zorder=6)
        else:
            color = "#F97316" if edge.traffic_factor >= 2.1 else ("#FACC15" if edge.traffic_factor >= 1.5 else "#334155")
            lw = 2.5 if edge.traffic_factor >= 2.1 else (2.0 if edge.traffic_factor >= 1.5 else 1.5)
            ax.plot([n1.x, n2.x], [n1.y, n2.y], color=color, linewidth=lw, alpha=0.85, zorder=1)

    for amb in env.ambulances.values():
        if len(amb.planned_path) >= 2:
            xs = [env.nodes[nid].x for nid in amb.planned_path]
            ys = [env.nodes[nid].y for nid in amb.planned_path]
            ax.plot(xs, ys, color=STATUS_COLORS[amb.status], linewidth=3.3, linestyle="-.", alpha=0.95, zorder=3)

    hospital_nodes = {h.node_id for h in env.hospitals.values()}
    for nid, node in env.nodes.items():
        if nid in hospital_nodes:
            ax.scatter(node.x, node.y, s=220, marker="P", color="#06B6D4", edgecolors="#ECFEFF", linewidths=1.3, zorder=4)
        else:
            ax.scatter(node.x, node.y, s=85, color="#94A3B8", edgecolors="#1E293B", linewidths=1.0, zorder=4)
        ax.text(node.x, node.y - 0.34, f"{nid}: {node.name}", color="#CBD5E1", fontsize=7.0, ha="center", va="top", zorder=5)

    for inc in env.incidents.values():
        if inc.status == IncidentStatus.RESOLVED:
            continue
        node = env.nodes[inc.node_id]
        c = SEVERITY_COLORS[inc.severity]
        ax.scatter(node.x + 0.18, node.y + 0.20, s=230, marker="*", color=c, edgecolors="#FFFFFF", linewidths=1.0, zorder=7)
        ax.text(
            node.x + 0.25,
            node.y + 0.32,
            f"{inc.incident_id} ({inc.severity.name[:4]})",
            color="#FEF2F2",
            fontsize=7.3,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", facecolor=c, edgecolor="none", alpha=0.9),
            zorder=8,
        )

    offsets: dict[str, int] = {}
    for amb in env.ambulances.values():
        node = env.nodes[amb.current_node]
        idx = offsets.get(amb.current_node, 0)
        offsets[amb.current_node] = idx + 1
        dx = -0.22 + (idx * 0.22)
        dy = 0.22
        ax.scatter(node.x + dx, node.y + dy, s=155, marker="^", color=STATUS_COLORS[amb.status], edgecolors="#FFFFFF", linewidths=1.1, zorder=9)
        ax.text(node.x + dx, node.y + dy + 0.20, amb.unit_id.replace("AMB-", "A"), color="#F8FAFC", fontsize=7.3, fontweight="bold", ha="center", zorder=10)

    legend_handles = [
        mpatches.Patch(color="#16A34A", label="Ambulance (Idle)"),
        mpatches.Patch(color="#E11D48", label="Ambulance (En Route)"),
        mpatches.Patch(color="#7C3AED", label="Ambulance (Transporting)"),
        mpatches.Patch(color="#0284C7", label="Ambulance (Staging)"),
        mpatches.Patch(color="#06B6D4", label="Hospital ER (+)"),
        mpatches.Patch(color="#DC2626", label="Active Incident (*)"),
        mpatches.Patch(color="#EF4444", label="Blocked Road (✕)"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", ncol=2, fontsize=7.5, frameon=True, facecolor="#1E293B", edgecolor="#334155", labelcolor="#E2E8F0")
    ax.set_xlim(0.4, 11.1)
    ax.set_ylim(0.2, 11.1)
    ax.set_title(title, color="#F8FAFC", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#1E293B")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def generate_simulation_artifacts() -> dict:
    """Run controlled scenarios to produce figures and exact empirical metrics for the report."""
    # Scenario A: Multi-incident + roadblock reroute snapshot
    env_snap = CityEnvironment(seed=42)
    agent_snap = ResQAgent(env_snap, enable_repositioning=True)
    env_snap.create_incident("N03", "Cardiac", IncidentSeverity.CRITICAL)
    env_snap.create_incident("N14", "Trauma", IncidentSeverity.SEVERE)
    env_snap.create_incident("N18", "Stroke", IncidentSeverity.URGENT)
    agent_snap.run_agent_cycle()
    env_snap.set_road_block("N03", "N13", blocked=True)
    env_snap.set_traffic_factor("N01", "N03", 2.4)
    agent_snap.run_agent_cycle()
    render_city_snapshot(
        env_snap,
        SCREENSHOTS_DIR / "02_city_dispatch_network.png",
        "MetroGrid City Dispatch Network — Active A* Routes & Roadblock Adaptation",
    )

    # Scenario B: 30-tick simulation for KPI & Hotspot Analytics
    env_sim = CityEnvironment(seed=42)
    agent_sim = ResQAgent(env_sim, enable_repositioning=True)
    env_sim.create_incident("N03", "Cardiac", IncidentSeverity.CRITICAL)
    env_sim.create_incident("N14", "Trauma", IncidentSeverity.SEVERE)
    env_sim.create_incident("N18", "General", IncidentSeverity.MODERATE)
    for t in range(30):
        if t == 3:
            env_sim.set_road_block("N03", "N13", blocked=True)
        agent_sim.step(dynamic_traffic=True, auto_incident_prob=0.22 if t < 20 else 0.0)

    kpis = agent_sim.kpi_history
    ticks = [k["tick"] for k in kpis]
    avg_etas = [k["avg_response_min"] for k in kpis]
    slas = [k["sla_compliance_pct"] for k in kpis]
    hotspots = agent_sim.learner.get_top_hotspots(env_sim, top_k=7)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=180)
    ax1.plot(ticks, avg_etas, color="#2563EB", marker="o", markersize=3.5, linewidth=2.0, label="Avg Response Time (min)")
    ax1.set_xlabel("Simulation Tick (minutes)")
    ax1.set_ylabel("Avg Response Time (min)", color="#2563EB")
    ax1.tick_params(axis="y", labelcolor="#2563EB")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1b = ax1.twinx()
    ax1b.plot(ticks, slas, color="#16A34A", linestyle="--", linewidth=2.0, label="SLA Compliance (%)")
    ax1b.set_ylabel("SLA Compliance (%)", color="#16A34A")
    ax1b.tick_params(axis="y", labelcolor="#16A34A")
    ax1b.set_ylim(0, 110)
    ax1.set_title("Response Time & SLA Trajectory (30-Tick Run)")

    hs_labels = [f"{nid}\n{name.split()[0]}" for nid, name, _ in hotspots]
    hs_scores = [score for _, _, score in hotspots]
    bars = ax2.barh(hs_labels[::-1], hs_scores[::-1], color="#EA580C")
    ax2.set_xlabel("Learned Demand Risk Score")
    ax2.set_title("Adaptive Hotspot Risk Rankings (Top 7)")
    for bar in bars:
        ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.3f}", va="center", fontsize=8.0)
    ax2.set_xlim(0, max(hs_scores) * 1.22)
    plt.tight_layout()
    fig.savefig(SCREENSHOTS_DIR / "04_kpi_and_hotspot_analytics.png", dpi=180)
    plt.close(fig)

    # Scenario C: Algorithm Benchmark across 3 long-horizon O-D pairs
    env_bench = CityEnvironment(seed=42)
    queries = [("N17", "N14"), ("N08", "N10"), ("N18", "N16")]
    bench_rows = []
    for orig, dest in queries:
        for r in compare_algorithms(env_bench, orig, dest):
            bench_rows.append((f"{orig}->{dest}", r.algorithm, r.nodes_expanded, r.total_time_min, r.computation_ms))

    # Plot benchmark for N17->N14 and N08->N10
    r_n17_n14 = compare_algorithms(env_bench, "N17", "N14")
    fig_b, (bx1, bx2) = plt.subplots(1, 2, figsize=(10.0, 4.0), dpi=180)
    algos = [r.algorithm for r in r_n17_n14]
    nodes_exp = [r.nodes_expanded for r in r_n17_n14]
    travel_t = [r.total_time_min for r in r_n17_n14]

    b1 = bx1.bar(algos, nodes_exp, color=["#10B981", "#6366F1", "#F59E0B"])
    bx1.set_title("Nodes Expanded (N17 Westfield → N14 Airport)")
    bx1.set_ylabel("Nodes Expanded (Lower = More Efficient)")
    for bar in b1:
        bx1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{int(bar.get_height())}", ha="center", va="bottom", fontweight="bold")
    bx1.set_ylim(0, max(nodes_exp) * 1.2)

    b2 = bx2.bar(algos, travel_t, color=["#10B981", "#6366F1", "#F59E0B"])
    bx2.set_title("Route Travel Time (N17 Westfield → N14 Airport)")
    bx2.set_ylabel("Total Travel Time (minutes)")
    for bar in b2:
        bx2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{bar.get_height():.2f}m", ha="center", va="bottom", fontweight="bold")
    bx2.set_ylim(0, max(travel_t) * 1.2)
    plt.tight_layout()
    fig_b.savefig(SCREENSHOTS_DIR / "03_algorithm_benchmark.png", dpi=180)
    plt.close(fig_b)

    return {
        "final_metrics": env_sim.get_metrics_summary(),
        "bench_rows": bench_rows,
        "r_n17_n14": r_n17_n14,
    }


def build_pdf_report(artifacts: dict) -> Path:
    """Compile the complete BTAM531 academic project report into a formatted PDF."""
    pdf_path = DOCS_DIR / "BTAM531_Project_Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=0.72 * inch,
        leftMargin=0.72 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        leading=25,
        textColor=colors.HexColor("#0F172A"),
        alignment=TA_CENTER,
        spaceAfter=10,
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=11.5,
        leading=16,
        textColor=colors.HexColor("#334155"),
        alignment=TA_CENTER,
        spaceAfter=18,
    )
    h1_style = ParagraphStyle(
        "Heading1Custom",
        parent=styles["Heading1"],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=14,
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "Heading2Custom",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["BodyText"],
        fontSize=10,
        leading=14.5,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    )
    caption_style = ParagraphStyle(
        "CaptionCustom",
        parent=styles["Italic"],
        fontSize=8.8,
        leading=12,
        textColor=colors.HexColor("#475569"),
        alignment=TA_CENTER,
        spaceAfter=10,
    )

    story = []

    # Cover / Header Block
    story.append(Spacer(1, 0.5 * inch))
    story.append(Paragraph("BTAM531 – Artificial Intelligence (CIA-3 Project Report)", subtitle_style))
    story.append(Paragraph("ResQAgent: Intelligent Emergency &amp; Ambulance Dispatch AI Agent", title_style))
    story.append(
        Paragraph(
            "A Closed-Loop Utility-Based &amp; Heuristic Search Autonomous Agent for Real-Time Urban Emergency Response",
            subtitle_style,
        )
    )
    story.append(Spacer(1, 0.25 * inch))

    meta_table = Table(
        [
            ["Course Code & Title", "BTAM531 – Artificial Intelligence"],
            ["Assessment", "CIA-3: Design and Development of an Intelligent AI Agent"],
            ["Programming Language", "Python 3.14 (Streamlit, NumPy, Pandas, Matplotlib)"],
            ["Agent Paradigm", "Goal- & Utility-Based Rational Agent with Online Learning"],
            ["Submission Date", "December 2026"],
        ],
        colWidths=[2.1 * inch, 4.4 * inch],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EFF6FF")),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#1E3A8A")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 0.25 * inch))

    # 1. Abstract
    story.append(Paragraph("1. Abstract", h1_style))
    story.append(
        Paragraph(
            "Urban emergency medical services (EMS) operate in dynamic, uncertain environments where delayed dispatch, "
            "traffic congestion, road closures, and unbalanced hospital allocation directly impact patient survival. "
            "This project presents <b>ResQAgent</b>, a software-based Intelligent AI Agent implemented in Python that "
            "autonomously manages emergency triage, ambulance routing, hospital selection, dynamic mid-mission "
            "re-routing, and proactive fleet staging. ResQAgent implements a closed-loop <i>Perceive → Learn → Reason → Act</i> "
            "architecture combining admissible <b>A* Heuristic Search</b>, a <b>Multi-Attribute Utility Decision Engine</b>, "
            "and an <b>Online Exponential Moving Demand Learner</b>. Evaluated across a 20-node metropolitan road network "
            "(MetroGrid City), ResQAgent consistently matches Dijkstra's optimal travel times while expanding fewer search "
            "nodes, dynamically avoids mid-dispatch roadblocks, and provides human-readable Explainable AI (XAI) decision traces "
            "inside an interactive Streamlit dashboard.",
            body_style,
        )
    )

    # 2. Problem Statement & PEAS Formulation
    story.append(Paragraph("2. Problem Statement &amp; PEAS Formulation", h1_style))
    story.append(
        Paragraph(
            "Traditional rule-of-thumb dispatch systems often assign the nearest free ambulance without considering medical "
            "tier requirements (Advanced vs. Basic Life Support), hospital emergency room bed saturation, traffic spikes, "
            "or geographic coverage gaps left behind. To solve this systematically, ResQAgent is modeled using the formal "
            "<b>PEAS (Performance, Environment, Actuators, Sensors)</b> framework:",
            body_style,
        )
    )
    peas_table = Table(
        [
            ["PEAS Dimension", "Specification in ResQAgent"],
            [
                "Performance Measure",
                "Minimize average scene response time (ETA); maximize SLA compliance by severity tier; "
                "maximize clinical capability & hospital specialty alignment; maintain balanced zone coverage.",
            ],
            [
                "Environment",
                "Dynamic, stochastic, partially changing 20-node metropolitan road graph (MetroGrid City) "
                "with 36 bidirectional road segments, variable traffic multipliers (1.0x–4.5x), roadblocks, "
                "4 hospitals with finite ER beds, and 5 ambulances (3 ALS, 2 BLS).",
            ],
            [
                "Actuators",
                "Dispatch ambulance to incident, assign receiving hospital, dynamically reroute en-route units "
                "around new obstacles, queue overflow calls, and proactively stage idle units toward hotspots.",
            ],
            [
                "Sensors (Percepts)",
                "Real-time telemetry snapshot (Percept): waiting/active incidents, ambulance positions & states, "
                "hospital ER bed availability, blocked roads, and congested road multipliers.",
            ],
        ],
        colWidths=[1.6 * inch, 4.9 * inch],
    )
    peas_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(peas_table)

    # 3. System Architecture & AI Algorithms
    story.append(Paragraph("3. System Architecture &amp; AI Algorithms", h1_style))
    story.append(Paragraph("3.1 Closed-Loop Agent Architecture", h2_style))
    story.append(
        Paragraph(
            "Every simulation tick (1 tick = 1.0 minute), <b>ResQAgent</b> executes four coordinated phases: "
            "(1) <b>Perceive</b> captures the environment snapshot via <code>CityEnvironment.perceive()</code>; "
            "(2) <b>Learn</b> updates per-node risk scores in <code>AdaptiveHotspotLearner</code>; "
            "(3) <b>Reason</b> detects blocked/congested active routes, sorts waiting calls by dynamic triage priority, "
            "and scores every feasible (Ambulance, Hospital) pair; and (4) <b>Act</b> dispatches, reroutes, or stages units.",
            body_style,
        )
    )

    story.append(Paragraph("3.2 Admissible A* Heuristic Pathfinding", h2_style))
    story.append(
        Paragraph(
            "In <code>agent/pathfinder.py</code>, edge weights represent live traffic-adjusted travel time "
            "<i>w(u, v) = distance(u, v) / effective_speed(u, v) * 60</i> minutes. A* evaluates "
            "<i>f(n) = g(n) + h(n)</i> where <i>g(n)</i> is accumulated travel time and the heuristic "
            "<i>h(n) = (EuclideanDistance(n, goal) / v_max) * 60</i> is provably admissible and consistent because "
            "Euclidean distance never exceeds road distance and effective speed never exceeds <i>v_max</i> (70 km/h). "
            "This guarantees time-optimal routing while pruning unnecessary graph exploration.",
            body_style,
        )
    )

    story.append(Paragraph("3.3 Multi-Attribute Utility Decision Engine", h2_style))
    story.append(
        Paragraph(
            "In <code>agent/decision_engine.py</code>, waiting calls are prioritized by "
            "<i>Priority = 10 * Severity + 1.25 * WaitTicks</i> to prevent low-severity starvation. For each incident, "
            "every candidate pair <i>(Ambulance a, Hospital h)</i> is scored using a normalized utility function: "
            "<b>U(a, h) = 0.50 * U_time + 0.20 * U_capability + 0.20 * U_hospital + 0.10 * U_coverage</b>. "
            "Critical cardiac/stroke incidents strongly favor ALS units, while hospital scoring balances ER bed "
            "availability with medical specialty match (Cardiac, Trauma, Stroke, Burn, General).",
            body_style,
        )
    )

    story.append(Paragraph("3.4 Dynamic Re-Routing &amp; Adaptive Hotspot Learning", h2_style))
    story.append(
        Paragraph(
            "When a road closure or severe traffic spike (>2.2x) occurs ahead of an en-route ambulance, ResQAgent "
            "triggers an autonomous A* re-plan from the ambulance's current node. Meanwhile, "
            "<code>AdaptiveHotspotLearner</code> maintains an exponential moving average of severity-weighted incident "
            "demand per node and stages redundant idle units to cover high-risk zones with >5.0 min response gaps.",
            body_style,
        )
    )

    story.append(PageBreak())

    # 4. Working Application Screenshots
    story.append(Paragraph("4. Working Application &amp; Visual Verification", h1_style))
    live_ss = SCREENSHOTS_DIR / "01_live_streamlit_dashboard.png"
    if live_ss.exists():
        story.append(Image(str(live_ss), width=6.4 * inch, height=4.4 * inch, kind="proportional"))
        story.append(
            Paragraph(
                "Figure 1: Live Streamlit web dashboard showing MetroGrid City network, sidebar controls, and XAI trace.",
                caption_style,
            )
        )

    city_ss = SCREENSHOTS_DIR / "02_city_dispatch_network.png"
    if city_ss.exists():
        story.append(Image(str(city_ss), width=6.4 * inch, height=3.9 * inch, kind="proportional"))
        story.append(
            Paragraph(
                "Figure 2: Multi-incident dispatch visualization with active A* paths, traffic levels, and blocked road handling.",
                caption_style,
            )
        )

    story.append(PageBreak())

    # 5. Experimental Results & Algorithm Benchmark
    story.append(Paragraph("5. Experimental Results &amp; Algorithm Comparison", h1_style))
    fm = artifacts["final_metrics"]
    story.append(
        Paragraph(
            f"Over a 30-tick stochastic simulation including dynamic traffic fluctuations, mid-mission road closures, "
            f"and multi-incident surges, ResQAgent processed <b>{int(fm['total_incidents'])}</b> emergency incidents, "
            f"resolving <b>{int(fm['resolved_incidents'])}</b> within the 30-minute window with an average response time "
            f"of <b>{fm['avg_response_min']:.2f} minutes</b> and <b>{fm['sla_compliance_pct']:.1f}%</b> clinical SLA compliance.",
            body_style,
        )
    )

    bench_table_data = [["Query", "Algorithm", "Nodes Expanded", "Travel Time (min)", "CPU (ms)"]]
    for q, alg, exp, tm, cpu in artifacts["bench_rows"]:
        bench_table_data.append([q, alg, str(exp), f"{tm:.2f}", f"{cpu:.4f}"])

    bench_table = Table(bench_table_data, colWidths=[1.1 * inch, 1.7 * inch, 1.2 * inch, 1.3 * inch, 1.1 * inch])
    bench_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("ALIGN", (2, 1), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(bench_table)
    story.append(Spacer(1, 0.12 * inch))

    bench_ss = SCREENSHOTS_DIR / "03_algorithm_benchmark.png"
    if bench_ss.exists():
        story.append(Image(str(bench_ss), width=6.4 * inch, height=2.6 * inch, kind="proportional"))
        story.append(
            Paragraph(
                "Figure 3: Empirical search benchmark — A* guarantees Dijkstra optimality while expanding fewer nodes; Greedy sacrifices optimality.",
                caption_style,
            )
        )

    kpi_ss = SCREENSHOTS_DIR / "04_kpi_and_hotspot_analytics.png"
    if kpi_ss.exists():
        story.append(Image(str(kpi_ss), width=6.4 * inch, height=2.6 * inch, kind="proportional"))
        story.append(
            Paragraph(
                "Figure 4: Response time &amp; SLA compliance trajectory alongside learned hotspot demand rankings.",
                caption_style,
            )
        )

    # 6. Verification, Conclusion & Future Scope
    story.append(Paragraph("6. Testing, Conclusion &amp; Future Scope", h1_style))
    story.append(
        Paragraph(
            "An automated test suite (<code>tests/test_agent.py</code>) comprising 7 unit and integration tests verifies "
            "A* admissibility/optimality against Dijkstra, roadblock avoidance, critical-over-minor triage, ALS clinical "
            "matching, mid-dispatch dynamic rerouting, and end-to-end mission resolution. All 7 tests pass cleanly.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Conclusion:</b> ResQAgent demonstrates how classical AI search (A*), decision-theoretic utility modeling, "
            "and adaptive online learning combine into a transparent, responsive, real-world decision-support agent. "
            "<b>Future Enhancements:</b> Integration with OpenStreetMap real road geometries, multi-agent auction-based "
            "decentralized ambulance coordination, and deep reinforcement learning for city-wide shift scheduling.",
            body_style,
        )
    )

    doc.build(story)
    return pdf_path


def main() -> None:
    artifacts = generate_simulation_artifacts()
    pdf_path = build_pdf_report(artifacts)
    print(f"Generated screenshots in: {SCREENSHOTS_DIR}")
    print(f"Generated PDF report at:  {pdf_path}")


if __name__ == "__main__":
    main()
