"""Unit and integration tests for ResQAgent."""

from __future__ import annotations

import unittest

from agent import (
    AmbulanceStatus,
    AmbulanceType,
    CityEnvironment,
    IncidentSeverity,
    IncidentStatus,
    ResQAgent,
    SearchAlgorithm,
    compare_algorithms,
    find_route,
)


class TestResQAgent(unittest.TestCase):
    def test_astar_matches_dijkstra_optimality_and_expands_fewer_or_equal_nodes(self) -> None:
        env = CityEnvironment(seed=7)
        astar = find_route(env, "N17", "N14", SearchAlgorithm.ASTAR)
        dijkstra = find_route(env, "N17", "N14", SearchAlgorithm.DIJKSTRA)

        self.assertTrue(astar.found)
        self.assertTrue(dijkstra.found)
        self.assertAlmostEqual(astar.total_time_min, dijkstra.total_time_min, places=2)
        self.assertLessEqual(astar.nodes_expanded, dijkstra.nodes_expanded)

    def test_blocked_road_is_avoided_by_astar(self) -> None:
        env = CityEnvironment(seed=42)
        direct = find_route(env, "N03", "N13", SearchAlgorithm.ASTAR)
        self.assertEqual(direct.path, ["N03", "N13"])

        env.set_road_block("N03", "N13", blocked=True)
        detour = find_route(env, "N03", "N13", SearchAlgorithm.ASTAR)
        self.assertTrue(detour.found)
        self.assertNotEqual(detour.path, ["N03", "N13"])
        self.assertGreater(len(detour.path), 2)

    def test_triage_prioritizes_critical_over_minor(self) -> None:
        env = CityEnvironment(seed=42)
        agent = ResQAgent(env, enable_repositioning=False)

        # Make only 1 ambulance idle so triage selection matters
        for uid, amb in env.ambulances.items():
            if uid != "AMB-1":
                amb.status = AmbulanceStatus.AT_SCENE

        minor_inc = env.create_incident("N04", "General", IncidentSeverity.MINOR)
        crit_inc = env.create_incident("N03", "Cardiac", IncidentSeverity.CRITICAL)

        decisions = agent.run_agent_cycle()
        dispatches = [d for d in decisions if d.action_type == "DISPATCH"]
        self.assertEqual(len(dispatches), 1)
        self.assertEqual(dispatches[0].incident_id, crit_inc.incident_id)
        self.assertEqual(minor_inc.status, IncidentStatus.WAITING)

    def test_als_preferred_for_critical_cardiac_incident(self) -> None:
        env = CityEnvironment(seed=42)
        agent = ResQAgent(env, enable_repositioning=False)

        # Place an ALS and a BLS unit at the exact same node
        env.ambulances["AMB-1"].current_node = "N01"  # ALS
        env.ambulances["AMB-3"].current_node = "N01"  # BLS
        # Move others away
        env.ambulances["AMB-2"].current_node = "N08"
        env.ambulances["AMB-4"].current_node = "N14"
        env.ambulances["AMB-5"].current_node = "N18"

        inc = env.create_incident("N01", "Cardiac", IncidentSeverity.CRITICAL)
        decisions = agent.run_agent_cycle()
        dispatches = [d for d in decisions if d.incident_id == inc.incident_id]
        self.assertEqual(len(dispatches), 1)
        chosen_amb = env.ambulances[dispatches[0].selected_ambulance_id]
        self.assertEqual(chosen_amb.unit_type, AmbulanceType.ALS)

    def test_dynamic_reroute_on_mid_dispatch_roadblock(self) -> None:
        env = CityEnvironment(seed=42)
        agent = ResQAgent(env, enable_repositioning=False)

        # Keep only AMB-1 at N01 idle
        for uid, amb in env.ambulances.items():
            if uid != "AMB-1":
                amb.status = AmbulanceStatus.AT_SCENE

        env.create_incident("N14", "Trauma", IncidentSeverity.SEVERE)
        agent.run_agent_cycle()
        amb = env.ambulances["AMB-1"]
        self.assertGreaterEqual(len(amb.planned_path), 3)

        # Block the next segment on AMB-1's planned path
        u, v = amb.planned_path[0], amb.planned_path[1]
        env.set_road_block(u, v, blocked=True)
        reroutes = agent.run_agent_cycle()

        self.assertTrue(any(d.action_type == "REROUTE" for d in reroutes))
        self.assertGreaterEqual(amb.reroutes_count, 1)

    def test_full_end_to_end_mission_resolution(self) -> None:
        env = CityEnvironment(seed=10)
        agent = ResQAgent(env, enable_repositioning=True)
        inc = env.create_incident("N03", "Cardiac", IncidentSeverity.CRITICAL)

        for _ in range(25):
            agent.step(dynamic_traffic=True, auto_incident_prob=0.0)
            if inc.status == IncidentStatus.RESOLVED:
                break

        self.assertEqual(inc.status, IncidentStatus.RESOLVED)
        self.assertIsNotNone(inc.arrived_scene_tick)
        self.assertIsNotNone(inc.resolved_tick)
        self.assertGreater(agent.learner.node_demand["N03"], env.nodes["N03"].base_risk)

    def test_compare_algorithms_returns_all_three(self) -> None:
        env = CityEnvironment(seed=1)
        results = compare_algorithms(env, "N01", "N14")
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r.found for r in results))


if __name__ == "__main__":
    unittest.main()
