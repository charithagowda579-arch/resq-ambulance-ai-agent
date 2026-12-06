# BTAM531 – Artificial Intelligence (CIA-3 Project Report)

## ResQAgent: Intelligent Emergency & Ambulance Dispatch AI Agent

- **Course Code:** BTAM531 – Artificial Intelligence
- **Assessment Type:** CIA-3 Practical / Software Development Assignment
- **Language & Stack:** Python 3.14, Streamlit, Matplotlib, Pandas, NumPy, ReportLab
- **Formatted PDF Report:** [BTAM531_Project_Report.pdf](BTAM531_Project_Report.pdf)

---

## 1. Abstract

Urban emergency medical services (EMS) operate in dynamic, uncertain environments where delayed dispatch, traffic congestion, road closures, and unbalanced hospital allocation directly impact patient survival. **ResQAgent** is a software-based Intelligent AI Agent implemented in Python that autonomously manages emergency triage, ambulance routing, hospital selection, dynamic mid-mission re-routing, and proactive fleet staging. It implements a closed-loop **Perceive → Learn → Reason → Act** architecture combining admissible **A\* Heuristic Search**, a **Multi-Attribute Utility Decision Engine**, and an **Online Adaptive Hotspot Learner**.

---

## 2. Problem Statement & PEAS Formulation

| PEAS Dimension | Specification in ResQAgent |
| :--- | :--- |
| **Performance Measure** | Minimize average scene response time (ETA); maximize SLA compliance by severity tier; maximize ALS/BLS clinical match & hospital specialty alignment; maintain balanced zone coverage. |
| **Environment** | Dynamic, stochastic 20-node metropolitan road graph (`MetroGrid City`) with 36 bidirectional road segments, traffic multipliers (`1.0x–4.5x`), roadblocks, 4 hospitals with finite ER beds, and 5 ambulances (3 ALS, 2 BLS). |
| **Actuators** | Dispatch ambulance to incident, assign target hospital, dynamically reroute en-route units around new obstacles, queue overflow incidents, and stage idle units toward predicted hotspots. |
| **Sensors (Percepts)** | Real-time `Percept` snapshot: waiting/active incidents, ambulance locations & states, hospital ER bed availability, blocked roads, and congested road multipliers. |

---

## 3. System Architecture & AI Algorithms

1. **Closed-Loop Agent Cycle (`agent/dispatcher.py`)**:
   - **Perceive:** Reads live graph state, incidents, fleet status, and hospital capacities.
   - **Learn:** Updates per-node demand risk estimates online from observed emergencies.
   - **Reason:** Detects blocked or severely congested active routes; triages waiting calls; evaluates candidate `(Ambulance, Hospital)` pairs.
   - **Act:** Dispatches optimal unit/hospital, triggers A\* rerouting around obstacles, or proactively repositions redundant idle units.

2. **Admissible A\* Heuristic Search (`agent/pathfinder.py`)**:
   - Evaluates $f(n) = g(n) + h(n)$ where $g(n)$ is traffic-weighted travel time in minutes and:
     $$h(n) = \frac{\text{EuclideanDistance}(n, \text{goal})}{v_{\max}} \times 60$$
   - Provably admissible and consistent because straight-line distance never exceeds road distance and effective speed never exceeds $v_{\max}$ (70 km/h).
   - Benchmarked side-by-side against **Dijkstra (UCS)** and **Greedy Best-First Search**.

3. **Multi-Attribute Utility Decision Engine (`agent/decision_engine.py`)**:
   - Prioritizes waiting calls via $\text{Priority} = 10 \times \text{Severity} + 1.25 \times \text{WaitTicks}$ to prevent starvation.
   - Scores every feasible `(Ambulance, Hospital)` pair:
     $$U(a, h) = 0.50\,U_{\text{time}} + 0.20\,U_{\text{capability}} + 0.20\,U_{\text{hospital}} + 0.10\,U_{\text{coverage}}$$

4. **Adaptive Hotspot Learning (`agent/learning.py`)**:
   - Tracks exponential moving average of severity-weighted incident demand per city node and recommends proactive staging when high-risk zones face >5.0 min coverage gaps.

---

## 4. Working Application Screenshots

![Live Streamlit Dashboard](../screenshots/01_live_streamlit_dashboard.png)
*Figure 1: Live Streamlit web dashboard showing MetroGrid City network, sidebar controls, and XAI trace.*

![Multi-Incident Dispatch & Rerouting](../screenshots/02_city_dispatch_network.png)
*Figure 2: Multi-incident dispatch visualization showing A\* route adaptation around a blocked road (`N03 <-> N13`) and heavy traffic.*

![Search Algorithm Benchmark](../screenshots/03_algorithm_benchmark.png)
*Figure 3: Empirical search benchmark comparing A\*, Dijkstra, and Greedy Best-First Search.*

![KPI and Hotspot Analytics](../screenshots/04_kpi_and_hotspot_analytics.png)
*Figure 4: Response time & SLA compliance trajectory alongside learned hotspot demand rankings.*

---

## 5. Verification

All 7 unit and integration tests in `tests/test_agent.py` pass:
- `test_astar_matches_dijkstra_optimality_and_expands_fewer_or_equal_nodes`
- `test_blocked_road_is_avoided_by_astar`
- `test_triage_prioritizes_critical_over_minor`
- `test_als_preferred_for_critical_cardiac_incident`
- `test_dynamic_reroute_on_mid_dispatch_roadblock`
- `test_full_end_to_end_mission_resolution`
- `test_compare_algorithms_returns_all_three`
