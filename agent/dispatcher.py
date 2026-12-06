"""ResQAgent: Main Intelligent Emergency & Ambulance Dispatch AI Agent."""

from __future__ import annotations

from typing import List

from agent.decision_engine import UtilityDecisionEngine
from agent.environment import CityEnvironment
from agent.learning import AdaptiveHotspotLearner
from agent.models import (
    Ambulance,
    AmbulanceStatus,
    DispatchDecision,
    IncidentStatus,
    Percept,
)
from agent.pathfinder import SearchAlgorithm, find_route


class ResQAgent:
    """
    Closed-loop Intelligent AI Agent implementing the Perceive -> Reason -> Act -> Learn cycle:
    - Perceive: Reads traffic, road closures, ambulance states, hospital ER beds, and incidents.
    - Reason: Triages waiting incidents, detects blocked/degraded active routes, evaluates
      (Ambulance, Hospital) utilities via A* search.
    - Act: Dispatches optimal ambulance & hospital, dynamically reroutes en-route units around
      new obstacles, and proactively repositions idle units.
    - Learn: Updates spatial demand risk estimates online from observed emergencies.
    """

    def __init__(self, env: CityEnvironment, enable_repositioning: bool = True) -> None:
        self.env = env
        self.enable_repositioning = enable_repositioning
        self.decision_engine = UtilityDecisionEngine()
        self.learner = AdaptiveHotspotLearner(env)
        self.decision_history: List[DispatchDecision] = []
        self.kpi_history: List[dict] = []

    def step(self, dynamic_traffic: bool = True, auto_incident_prob: float = 0.0) -> List[DispatchDecision]:
        """
        Execute one full simulation cycle:
        1. Optionally spawn stochastic incidents
        2. Perceive environment state
        3. Learn/update hotspot demand model
        4. Reason & Act (dynamic rerouting -> triage & dispatch -> proactive repositioning)
        5. Advance environment physics by 1 tick and record KPIs
        """
        if auto_incident_prob > 0.0 and self.env.rng.random() < auto_incident_prob:
            self.env.create_incident()

        decisions = self.run_agent_cycle()
        self.env.step_physics(dynamic_traffic=dynamic_traffic)
        self.prepare_hospital_transport_routes()
        self.kpi_history.append(self.env.get_metrics_summary())
        return decisions

    def run_agent_cycle(self) -> List[DispatchDecision]:
        """Run Perceive -> Learn -> Reason -> Act at the current tick without advancing clock."""
        self.prepare_hospital_transport_routes()
        percept = self.env.perceive()
        self.learner.update_from_environment(self.env)

        tick_decisions: List[DispatchDecision] = []

        # Phase 1: Closed-loop dynamic re-routing for ambulances facing blocked/congested paths
        reroute_decisions = self._check_and_reroute_active_units(percept)
        tick_decisions.extend(reroute_decisions)

        # Phase 2: Triage & utility-based dispatch for waiting incidents
        dispatch_decisions = self._triage_and_dispatch(percept)
        tick_decisions.extend(dispatch_decisions)

        # Phase 3: Proactive repositioning of idle units when no waiting incidents remain
        if self.enable_repositioning and not self.env.perceive().waiting_incidents:
            repo_decision = self._consider_repositioning()
            if repo_decision is not None:
                tick_decisions.append(repo_decision)

        self.decision_history.extend(tick_decisions)
        return tick_decisions

    def _check_and_reroute_active_units(self, percept: Percept) -> List[DispatchDecision]:
        """Detect blocked segments or severe congestion on active routes and replan with A*."""
        decisions: List[DispatchDecision] = []
        for amb in percept.busy_ambulances:
            if amb.status not in (
                AmbulanceStatus.EN_ROUTE_TO_INCIDENT,
                AmbulanceStatus.TRANSPORTING_TO_HOSPITAL,
                AmbulanceStatus.REPOSITIONING,
            ):
                continue
            if len(amb.planned_path) < 2:
                continue

            target_node = amb.planned_path[-1]
            blocked_seg = self._find_blocked_segment(amb.planned_path)
            severe_congestion = self._has_severe_congestion_ahead(amb.planned_path)

            if blocked_seg is None and not severe_congestion:
                continue

            new_route = find_route(self.env, amb.current_node, target_node, SearchAlgorithm.ASTAR)
            if not new_route.found:
                continue

            # Only reroute for congestion if the alternative path actually saves time
            current_eta = self._remaining_path_time(amb.planned_path)
            if blocked_seg is None and new_route.total_time_min >= current_eta - 0.8:
                continue

            old_path_str = " -> ".join(amb.planned_path)
            amb.planned_path = new_route.path
            amb.segment_progress_min = 0.0
            amb.reroutes_count += 1

            trigger = (
                f"Blocked road {blocked_seg[0]}->{blocked_seg[1]}"
                if blocked_seg
                else "Severe traffic congestion ahead"
            )
            reasoning = [
                f"PERCEIVE: {amb.call_sign} at {amb.current_node} encountered {trigger} on path [{old_path_str}].",
                f"REASON: Ran A* search from {amb.current_node} to {target_node} avoiding obstacles.",
                f"ACT: Updated route to [{' -> '.join(new_route.path)}] (new ETA: {new_route.total_time_min} min, "
                f"{new_route.nodes_expanded} nodes expanded).",
            ]
            decision = DispatchDecision(
                tick=percept.tick,
                action_type="REROUTE",
                summary=f"Rerouted {amb.call_sign} to {target_node} ({trigger}).",
                incident_id=amb.assigned_incident_id,
                selected_ambulance_id=amb.unit_id,
                selected_hospital_id=amb.target_hospital_id,
                reasoning_steps=reasoning,
            )
            decisions.append(decision)
            self.env.event_log.append(f"[Tick {percept.tick}] {decision.summary}")

        return decisions

    def _triage_and_dispatch(self, percept: Percept) -> List[DispatchDecision]:
        """Prioritize waiting incidents and assign best (Ambulance, Hospital) pairs."""
        decisions: List[DispatchDecision] = []
        if not percept.waiting_incidents:
            return decisions

        prioritized = self.decision_engine.prioritize_incidents(
            percept.waiting_incidents, percept.tick
        )
        # Both IDLE and non-critical REPOSITIONING units can respond to emergencies
        available_ambulances = [
            a
            for a in self.env.ambulances.values()
            if a.status in (AmbulanceStatus.IDLE, AmbulanceStatus.REPOSITIONING)
        ]

        for incident in prioritized:
            if not available_ambulances:
                decisions.append(
                    DispatchDecision(
                        tick=percept.tick,
                        action_type="WAIT",
                        summary=f"Queued {incident.incident_id} ({incident.severity.name}): no idle ambulances.",
                        incident_id=incident.incident_id,
                        reasoning_steps=[
                            f"PERCEIVE: {incident.incident_id} ({incident.severity.name} {incident.emergency_type}) "
                            f"waiting at {incident.node_id}.",
                            "REASON: 0 idle ambulances currently available in fleet.",
                            "ACT: Hold incident in priority triage queue until a unit completes transport.",
                        ],
                    )
                )
                continue

            candidates = self.decision_engine.evaluate_candidates(
                self.env, incident, available_ambulances, percept.hospitals
            )
            if not candidates:
                continue

            best = candidates[0]
            chosen_amb = self.env.ambulances[best.ambulance_id]
            available_ambulances = [a for a in available_ambulances if a.unit_id != chosen_amb.unit_id]

            # Update ambulance and incident state
            chosen_amb.status = AmbulanceStatus.EN_ROUTE_TO_INCIDENT
            chosen_amb.assigned_incident_id = incident.incident_id
            chosen_amb.target_hospital_id = best.hospital_id
            chosen_amb.planned_path = list(best.route_to_scene)
            chosen_amb.segment_progress_min = 0.0
            chosen_amb.total_dispatches += 1

            incident.status = IncidentStatus.DISPATCHED
            incident.assigned_ambulance_id = chosen_amb.unit_id
            incident.assigned_hospital_id = best.hospital_id
            incident.dispatched_tick = percept.tick

            inc_node_name = self.env.nodes[incident.node_id].name
            reasoning = [
                f"PERCEIVE: {incident.severity.name} {incident.emergency_type} emergency ({incident.incident_id}) "
                f"at {inc_node_name} ({incident.node_id}); {len(candidates)} candidate (Unit, Hospital) pairs evaluated.",
                f"REASON: Top utility = {best.total_utility:.4f} -> {best.call_sign} ({best.unit_type}, "
                f"scene ETA {best.eta_to_scene_min} min) + {best.hospital_name} (transport {best.eta_to_hospital_min} min).",
                f"UTILITY BREAKDOWN: Time={best.time_score:.2f}, Capability={best.capability_score:.2f}, "
                f"Hospital={best.hospital_score:.2f}, Coverage={best.coverage_score:.2f}.",
                f"ACT: Dispatched {best.call_sign} via A* path [{' -> '.join(best.route_to_scene)}].",
            ]
            decision = DispatchDecision(
                tick=percept.tick,
                action_type="DISPATCH",
                summary=(
                    f"Dispatched {best.call_sign} to {incident.incident_id} ({inc_node_name}) -> "
                    f"{best.hospital_name} (ETA {best.eta_to_scene_min}m)."
                ),
                incident_id=incident.incident_id,
                selected_ambulance_id=best.ambulance_id,
                selected_hospital_id=best.hospital_id,
                utility_score=best.total_utility,
                candidates=candidates[:5],
                reasoning_steps=reasoning,
            )
            decisions.append(decision)
            self.env.event_log.append(f"[Tick {percept.tick}] {decision.summary}")

            # Pre-assign transport path when it leaves scene (refreshed at scene if needed)
            self._ensure_transport_path_ready(chosen_amb)

        return decisions

    def _consider_repositioning(self) -> DispatchDecision | None:
        """Ask the adaptive hotspot learner if an idle ambulance should stage proactively."""
        rec = self.learner.recommend_repositioning(self.env)
        if rec is None:
            return None

        amb = self.env.ambulances[rec.ambulance_id]
        amb.status = AmbulanceStatus.REPOSITIONING
        amb.planned_path = list(rec.route)
        amb.segment_progress_min = 0.0

        decision = DispatchDecision(
            tick=self.env.tick,
            action_type="REPOSITION",
            summary=f"Staging {rec.call_sign} from {rec.from_node} -> {rec.to_node_name} ({rec.to_node}).",
            selected_ambulance_id=rec.ambulance_id,
            reasoning_steps=[
                f"PERCEIVE & LEARN: Adaptive risk model flagged {rec.to_node_name} ({rec.to_node}) "
                f"with predicted risk {rec.predicted_risk:.2f}.",
                f"REASON: {rec.reason}",
                f"ACT: Staging {rec.call_sign} along [{' -> '.join(rec.route)}] (ETA {rec.travel_time_min} min).",
            ],
        )
        self.env.event_log.append(f"[Tick {self.env.tick}] {decision.summary}")
        return decision

    def prepare_hospital_transport_routes(self) -> None:
        """Refresh hospital A* route whenever an ambulance transitions to transporting."""
        for amb in self.env.ambulances.values():
            if (
                amb.status == AmbulanceStatus.TRANSPORTING_TO_HOSPITAL
                and not amb.planned_path
                and amb.target_hospital_id
            ):
                hosp = self.env.hospitals[amb.target_hospital_id]
                route = find_route(self.env, amb.current_node, hosp.node_id, SearchAlgorithm.ASTAR)
                if route.found:
                    amb.planned_path = route.path

    def _ensure_transport_path_ready(self, amb: Ambulance) -> None:
        """Helper hook; actual hospital route is computed dynamically on departure."""
        _ = amb

    def _find_blocked_segment(self, path: List[str]) -> tuple[str, str] | None:
        for i in range(len(path) - 1):
            edge = self.env.get_edge(path[i], path[i + 1])
            if edge is None or edge.is_blocked:
                return (path[i], path[i + 1])
        return None

    def _has_severe_congestion_ahead(self, path: List[str]) -> bool:
        for i in range(len(path) - 1):
            edge = self.env.get_edge(path[i], path[i + 1])
            if edge is not None and edge.traffic_factor >= 2.2:
                return True
        return False

    def _remaining_path_time(self, path: List[str]) -> float:
        total = 0.0
        for i in range(len(path) - 1):
            edge = self.env.get_edge(path[i], path[i + 1])
            if edge is None or edge.is_blocked:
                return float("inf")
            total += edge.travel_time_min
        return total
