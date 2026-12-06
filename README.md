# 🚑 ResQAgent — Intelligent Emergency & Ambulance Dispatch AI Agent

> **BTAM531 – Artificial Intelligence (CIA-3 Project)**  
> A closed-loop **Utility-Based & Heuristic Search Intelligent Agent** built in Python with an interactive **Streamlit** dashboard, **Explainable AI (XAI)** decision traces, dynamic obstacle re-routing, and online hotspot learning.
>
> 🌐 **Live Web Application:** https://smart-ambulance-dispatch-ai-bnbpjbappuipezrnrush2ar.streamlit.app/

---

## ✨ Key AI Features

1. **PEAS-Modeled Closed-Loop Agent (`Perceive → Learn → Reason → Act`)**
   - Continuously perceives a 20-node metropolitan road graph (`MetroGrid City`) with live traffic congestion, road closures, 5 ambulances (ALS & BLS), and 4 hospitals with finite ER beds.
2. **Admissible A\* Heuristic Pathfinding + Algorithm Benchmark**
   - Uses Euclidean travel-time heuristic $h(n) = \frac{d(n,\text{goal})}{v_{\max}} \times 60$ to guarantee time-optimal routing while expanding fewer nodes than Dijkstra.
   - Includes a live benchmark comparing **A\*** vs **Dijkstra (UCS)** vs **Greedy Best-First Search**.
3. **Multi-Attribute Utility Triage Engine (with Explainable AI)**
   - Prioritizes waiting calls using severity + wait-time escalation (starvation prevention).
   - Evaluates every `(Ambulance, Hospital)` pair across **Response Time (50%)**, **ALS/BLS Capability Match (20%)**, **Hospital Bed & Specialty Match (20%)**, and **Zone Coverage Retention (10%)**, displaying full utility breakdowns in the UI.
4. **Autonomous Dynamic Re-Routing**
   - Detects mid-mission road closures or severe traffic spikes ahead of en-route units and automatically re-plans detour routes using A\*.
5. **Adaptive Hotspot Learning & Proactive Staging**
   - Learns severity-weighted incident risk per node online via exponential moving updates and stages redundant idle units toward uncovered hotspots.

---

## 📁 Project Structure

```text
btam531-ai-agent/
├── app.py                              # Interactive Streamlit web dashboard
├── run_cli_demo.py                     # Headless CLI simulation & benchmark demo
├── requirements.txt                    # Python dependencies
├── agent/
│   ├── models.py                       # Core domain dataclasses & enums
│   ├── environment.py                  # 20-node MetroGrid City simulation & physics
│   ├── pathfinder.py                   # A*, Dijkstra, and Greedy Best-First Search
│   ├── decision_engine.py              # Multi-attribute utility triage & scoring
│   ├── learning.py                     # Online hotspot learner & proactive staging
│   └── dispatcher.py                   # Main ResQAgent (Perceive->Learn->Reason->Act)
├── tests/
│   └── test_agent.py                   # Automated unit & integration test suite
├── scripts/
│   └── generate_report.py              # Generates figures & compiles PDF report
├── docs/
│   ├── BTAM531_Project_Report.pdf      # Complete formal academic project report
│   └── BTAM531_Project_Report.md       # Markdown version of the project report
└── screenshots/                        # Application & simulation screenshots
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive Web Dashboard
```bash
streamlit run app.py
```

### 3. Run the CLI Simulation & Benchmark
```bash
python run_cli_demo.py
```

### 4. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

### 5. Regenerate Report & Analytical Figures
```bash
python scripts/generate_report.py
```

---

## 📸 Screenshots

| Live Streamlit Dashboard | Dynamic Reroute Adaptation |
| :---: | :---: |
| ![Live Dashboard](screenshots/01_live_streamlit_dashboard.png) | ![City Dispatch Network](screenshots/02_city_dispatch_network.png) |

| Search Algorithm Benchmark | KPI & Hotspot Analytics |
| :---: | :---: |
| ![Algorithm Benchmark](screenshots/03_algorithm_benchmark.png) | ![KPI & Hotspots](screenshots/04_kpi_and_hotspot_analytics.png) |

---

## 🎓 Viva Talking Points

- **Why is ResQAgent an Intelligent Agent (not a simple script)?**  
  It maintains a formal `Percept -> Reason -> Act -> Learn` loop, optimizes a multi-objective utility function under conflicting constraints (ETA vs ALS tier vs ER capacity vs coverage), and autonomously adapts plans when roads close mid-mission.
- **Why is the A\* heuristic admissible?**  
  $h(n) = \frac{\text{EuclideanDistance}(n,\text{goal})}{v_{\max}} \times 60$ never overestimates actual travel time because straight-line distance $\le$ road length and $v_{\text{effective}} \le v_{\max}$.
- **How does it prevent low-severity incident starvation?**  
  Triage priority combines clinical severity with waiting duration ($\text{Priority} = 10 \times \text{Severity} + 1.25 \times \text{WaitTicks}$).
