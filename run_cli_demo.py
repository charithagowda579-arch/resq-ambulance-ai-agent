"""Command-line demonstration and benchmark runner for ResQAgent."""

from __future__ import annotations

from agent import CityEnvironment, IncidentSeverity, ResQAgent, compare_algorithms


def main() -> None:
    print("=" * 72)
    print("ResQAgent - Intelligent Emergency & Ambulance Dispatch AI Agent (BTAM531)")
    print("=" * 72)

    env = CityEnvironment(seed=42)
    agent = ResQAgent(env, enable_repositioning=True)

    # Inject a multi-incident emergency scenario
    env.create_incident(node_id="N03", emergency_type="Cardiac", severity=IncidentSeverity.CRITICAL)
    env.create_incident(node_id="N14", emergency_type="Trauma", severity=IncidentSeverity.SEVERE)
    env.create_incident(node_id="N18", emergency_type="General", severity=IncidentSeverity.MODERATE)

    # Simulate a road closure mid-simulation to trigger autonomous A* rerouting
    for tick in range(18):
        if tick == 2:
            print("\n[SCENARIO EVENT] Blocking N03 <-> N13 (East Market Rd) due to roadwork!")
            env.set_road_block("N03", "N13", blocked=True)

        decisions = agent.step(dynamic_traffic=True, auto_incident_prob=0.18 if tick < 10 else 0.0)
        for d in decisions:
            print(f"\n[Tick {d.tick:02d}] [{d.action_type}] {d.summary}")
            for step in d.reasoning_steps:
                print(f"   {step}")

    print("\n" + "=" * 72)
    print("FINAL SIMULATION METRICS")
    print("=" * 72)
    for k, v in env.get_metrics_summary().items():
        print(f"  {k:24s}: {v}")

    print("\n" + "=" * 72)
    print("SEARCH ALGORITHM BENCHMARK (N17 Westfield -> N14 Airport Expressway)")
    print("=" * 72)
    results = compare_algorithms(env, "N17", "N14")
    for r in results:
        print(
            f"  {r.algorithm:18s} | Found={r.found} | Time={r.total_time_min:5.2f} min | "
            f"Dist={r.total_distance_km:5.2f} km | Nodes Expanded={r.nodes_expanded:2d} | "
            f"CPU={r.computation_ms:.4f} ms"
        )


if __name__ == "__main__":
    main()
