"""Multi-attribute Utility-Based Decision Engine for triage and ambulance dispatch."""

from __future__ import annotations

from typing import List, Tuple

from agent.environment import CityEnvironment
from agent.models import (
    Ambulance,
    AmbulanceStatus,
    AmbulanceType,
    DecisionCandidate,
    Hospital,
    Incident,
    IncidentSeverity,
)
from agent.pathfinder import SearchAlgorithm, find_route


class UtilityDecisionEngine:
    """
    Rational utility-based agent reasoning module.

    1. Prioritizes waiting incidents by clinical urgency + age-based escalation
       (prevents low-severity starvation while guaranteeing critical priority).
    2. Evaluates all feasible (Idle Ambulance, Receiving Hospital) pairs via A* routes.
    3. Computes an explainable weighted utility score across:
       - Response & Transport Time Utility (50%)
       - Ambulance Capability Match: ALS vs BLS (20%)
       - Hospital Bed Availability & Specialty Match (20%)
       - Geographic Fleet Coverage Retention (10%)
    """

    def prioritize_incidents(
        self, incidents: List[Incident], current_tick: int
    ) -> List[Incident]:
        """Sort waiting incidents by dynamic triage priority score (descending)."""

        def priority_key(inc: Incident) -> Tuple[float, int]:
            wait_ticks = max(0, current_tick - inc.reported_tick)
            # Severity dominates, while prolonged wait gradually escalates priority
            score = (int(inc.severity) * 10.0) + (wait_ticks * 1.25)
            return (score, -inc.reported_tick)

        return sorted(incidents, key=priority_key, reverse=True)

    def evaluate_candidates(
        self,
        env: CityEnvironment,
        incident: Incident,
        idle_ambulances: List[Ambulance],
        hospitals: List[Hospital],
    ) -> List[DecisionCandidate]:
        """Evaluate every (Ambulance, Hospital) pair and return sorted candidates."""
        candidates: List[DecisionCandidate] = []
        if not idle_ambulances or not hospitals:
            return candidates

        # Precompute hospital routes from the incident scene once (avoids redundant A* calls)
        hosp_routes = {}
        for hosp in hospitals:
            route = find_route(env, incident.node_id, hosp.node_id, SearchAlgorithm.ASTAR)
            if route.found:
                hosp_routes[hosp.hospital_id] = route

        for amb in idle_ambulances:
            scene_route = find_route(env, amb.current_node, incident.node_id, SearchAlgorithm.ASTAR)
            if not scene_route.found:
                continue

            coverage_score = self._compute_coverage_score(env, amb, idle_ambulances)
            capability_score = self._compute_capability_score(amb, incident)

            for hosp in hospitals:
                hosp_route = hosp_routes.get(hosp.hospital_id)
                if hosp_route is None:
                    continue

                eta_scene = scene_route.total_time_min
                eta_hosp = hosp_route.total_time_min
                total_mission = round(eta_scene + eta_hosp, 2)

                # Time utility decays smoothly with ETA; scene response weighted higher than transport
                weighted_time = (0.72 * eta_scene) + (0.28 * eta_hosp)
                time_score = max(0.0, 1.0 - (weighted_time / 30.0))

                hospital_score = self._compute_hospital_score(hosp, incident)

                total_utility = (
                    0.50 * time_score
                    + 0.20 * capability_score
                    + 0.20 * hospital_score
                    + 0.10 * coverage_score
                )

                candidates.append(
                    DecisionCandidate(
                        ambulance_id=amb.unit_id,
                        call_sign=amb.call_sign,
                        unit_type=amb.unit_type.value,
                        hospital_id=hosp.hospital_id,
                        hospital_name=hosp.name,
                        eta_to_scene_min=eta_scene,
                        eta_to_hospital_min=eta_hosp,
                        total_mission_min=total_mission,
                        route_to_scene=scene_route.path,
                        route_to_hospital=hosp_route.path,
                        time_score=round(time_score, 4),
                        capability_score=round(capability_score, 4),
                        hospital_score=round(hospital_score, 4),
                        coverage_score=round(coverage_score, 4),
                        total_utility=round(total_utility, 4),
                    )
                )

        candidates.sort(key=lambda c: c.total_utility, reverse=True)
        return candidates

    @staticmethod
    def _compute_capability_score(amb: Ambulance, incident: Incident) -> float:
        """Score ALS vs BLS alignment with clinical severity."""
        needs_als = incident.severity >= IncidentSeverity.SEVERE or incident.emergency_type in (
            "Cardiac",
            "Stroke",
        )
        if needs_als:
            return 1.0 if amb.unit_type == AmbulanceType.ALS else 0.35
        # For minor/moderate calls, preserving ALS units gives a small bonus to BLS
        return 1.0 if amb.unit_type == AmbulanceType.BLS else 0.78

    @staticmethod
    def _compute_hospital_score(hosp: Hospital, incident: Incident) -> float:
        """Score hospital based on ER bed capacity and medical specialty match."""
        if hosp.available_beds <= 0:
            bed_factor = 0.05  # Heavy penalty if ER is full (emergency diversion fallback)
        else:
            bed_factor = min(1.0, hosp.available_beds / max(1, hosp.total_beds * 0.6))
        specialty_bonus = 1.0 if hosp.supports(incident.emergency_type) else 0.45
        return 0.55 * bed_factor + 0.45 * specialty_bonus

    @staticmethod
    def _compute_coverage_score(
        env: CityEnvironment, candidate: Ambulance, idle_ambulances: List[Ambulance]
    ) -> float:
        """
        Favor dispatching an ambulance whose zone retains backup coverage nearby,
        preserving resilience for subsequent emergencies.
        """
        candidate_zone = env.nodes[candidate.current_node].zone
        others_in_zone = sum(
            1
            for a in idle_ambulances
            if a.unit_id != candidate.unit_id
            and a.status == AmbulanceStatus.IDLE
            and env.nodes[a.current_node].zone == candidate_zone
        )
        if others_in_zone >= 1:
            return 1.0
        # Slight bonus if >2 total idle units remain in the city
        return 0.70 if len(idle_ambulances) > 2 else 0.45
