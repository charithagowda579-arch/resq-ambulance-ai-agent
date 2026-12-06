"""Adaptive hotspot learning and proactive idle-unit staging module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from agent.environment import CityEnvironment
from agent.models import Ambulance, AmbulanceStatus, IncidentSeverity
from agent.pathfinder import SearchAlgorithm, find_route


@dataclass
class RepositionRecommendation:
    """Suggested proactive movement for an idle ambulance toward a predicted hotspot."""

    ambulance_id: str
    call_sign: str
    from_node: str
    to_node: str
    to_node_name: str
    predicted_risk: float
    travel_time_min: float
    route: List[str]
    reason: str


class AdaptiveHotspotLearner:
    """
    Online temporal-difference / exponential moving average learner over zone demand.

    Maintains learned Q-like risk estimates per node from observed incidents
    (weighted by severity) blended with structural urban prior risk, and recommends
    proactive idle ambulance staging when coverage gaps emerge.
    """

    def __init__(self, env: CityEnvironment, alpha: float = 0.25, decay: float = 0.96) -> None:
        self.alpha = alpha
        self.decay = decay
        self.node_demand: Dict[str, float] = {
            nid: node.base_risk for nid, node in env.nodes.items()
        }
        self.observed_incident_ids: set[str] = set()
        self.history_ticks: List[int] = []

    def update_from_environment(self, env: CityEnvironment) -> None:
        """Apply exponential decay and reinforce nodes where new incidents occurred."""
        for nid in self.node_demand:
            prior = env.nodes[nid].base_risk
            # Slowly decay transient surges back toward structural baseline
            self.node_demand[nid] = (self.decay * self.node_demand[nid]) + (
                (1.0 - self.decay) * prior
            )

        for inc in env.incidents.values():
            if inc.incident_id not in self.observed_incident_ids:
                self.observed_incident_ids.add(inc.incident_id)
                severity_signal = 0.35 + 0.15 * int(inc.severity)
                curr = self.node_demand.get(inc.node_id, 0.2)
                self.node_demand[inc.node_id] = round(
                    curr + self.alpha * (severity_signal - curr), 4
                )

    def get_top_hotspots(self, env: CityEnvironment, top_k: int = 5) -> List[Tuple[str, str, float]]:
        """Return the top-k highest-risk city nodes as (node_id, node_name, risk_score)."""
        ranked = sorted(self.node_demand.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(nid, env.nodes[nid].name, round(score, 3)) for nid, score in ranked]

    def recommend_repositioning(
        self, env: CityEnvironment, min_travel_gain_risk: float = 0.28
    ) -> Optional[RepositionRecommendation]:
        """
        Identify an uncovered high-risk zone and recommend moving the most redundant
        idle ambulance to stage near that hotspot.
        """
        idle_units = [a for a in env.ambulances.values() if a.status == AmbulanceStatus.IDLE]
        if len(idle_units) < 2:
            return None

        # Nodes already being staged to by REPOSITIONING units count as covered
        staging_targets = {
            a.planned_path[-1]
            for a in env.ambulances.values()
            if a.status == AmbulanceStatus.REPOSITIONING and a.planned_path
        }

        # Find highest-demand node that has no idle or inbound-staging unit within 4.5 minutes
        hotspots = sorted(self.node_demand.items(), key=lambda kv: kv[1], reverse=True)
        uncovered_target: Optional[Tuple[str, float]] = None

        for nid, risk in hotspots:
            if risk < min_travel_gain_risk or nid in staging_targets:
                continue
            min_idle_eta = min(
                find_route(env, a.current_node, nid, SearchAlgorithm.ASTAR).total_time_min
                for a in idle_units
            )
            min_staging_eta = min(
                (
                    find_route(env, target, nid, SearchAlgorithm.ASTAR).total_time_min
                    for target in staging_targets
                ),
                default=float("inf"),
            )
            if min(min_idle_eta, min_staging_eta) > 5.0:
                uncovered_target = (nid, risk)
                break

        if uncovered_target is None:
            return None

        target_nid, target_risk = uncovered_target
        # Choose an idle ambulance in a zone with >=2 idle units, or closest idle unit not already staging
        zone_counts: Dict[str, int] = {}
        for a in idle_units:
            z = env.nodes[a.current_node].zone
            zone_counts[z] = zone_counts.get(z, 0) + 1

        best_amb: Optional[Ambulance] = None
        best_route = None
        best_score = -1.0

        for amb in idle_units:
            if amb.current_node == target_nid:
                continue
            origin_zone_count = zone_counts.get(env.nodes[amb.current_node].zone, 0)
            origin_risk = self.node_demand.get(amb.current_node, 0.2)
            # Do not abandon an equally risky or riskier node unless the zone has redundant units
            if origin_zone_count <= 1 and origin_risk >= target_risk - 0.08:
                continue
            route = find_route(env, amb.current_node, target_nid, SearchAlgorithm.ASTAR)
            if not route.found or route.total_time_min > 12.0:
                continue
            redundancy_bonus = 1.0 if origin_zone_count > 1 else 0.4
            score = redundancy_bonus / max(1.0, route.total_time_min)
            if score > best_score:
                best_score = score
                best_amb = amb
                best_route = route

        if best_amb is None or best_route is None:
            return None

        return RepositionRecommendation(
            ambulance_id=best_amb.unit_id,
            call_sign=best_amb.call_sign,
            from_node=best_amb.current_node,
            to_node=target_nid,
            to_node_name=env.nodes[target_nid].name,
            predicted_risk=round(target_risk, 3),
            travel_time_min=best_route.total_time_min,
            route=best_route.path,
            reason=(
                f"Zone {env.nodes[target_nid].zone} ({env.nodes[target_nid].name}) has high learned "
                f"risk ({target_risk:.2f}) with >4.5 min coverage gap."
            ),
        )
