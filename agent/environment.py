"""Dynamic city road network environment for emergency dispatch simulation."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

from agent.models import (
    Ambulance,
    AmbulanceStatus,
    AmbulanceType,
    CityEdge,
    CityNode,
    Hospital,
    Incident,
    IncidentSeverity,
    IncidentStatus,
    Percept,
)


def _euclidean_km(a: CityNode, b: CityNode) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


class CityEnvironment:
    """
    Simulated metropolitan road network with dynamic traffic, road closures,
    hospitals, ambulances, and stochastic emergency incidents.

    Time unit: 1 simulation tick = 1.0 minute.
    """

    EMERGENCY_TYPES = ("Cardiac", "Trauma", "Stroke", "Burn", "General")

    def __init__(self, seed: int = 42, tick_minutes: float = 1.0) -> None:
        self.rng = random.Random(seed)
        self.tick_minutes = tick_minutes
        self.tick: int = 0
        self.nodes: Dict[str, CityNode] = {}
        self.adjacency: Dict[str, Dict[str, CityEdge]] = {}
        self.edges: List[CityEdge] = []
        self.hospitals: Dict[str, Hospital] = {}
        self.ambulances: Dict[str, Ambulance] = {}
        self.incidents: Dict[str, Incident] = {}
        self._incident_seq: int = 1
        self.event_log: List[str] = []

        self._build_metro_network()
        self._init_hospitals()
        self._init_ambulances()

    def _build_metro_network(self) -> None:
        """Create a 20-node metropolitan road graph spanning 5 urban zones."""
        raw_nodes = [
            CityNode("N01", "Central Plaza", 5.0, 5.0, "Central", 0.35),
            CityNode("N02", "Civic Center", 5.2, 6.6, "Central", 0.30),
            CityNode("N03", "Metro Rail Hub", 6.5, 5.1, "Central", 0.40),
            CityNode("N04", "Old Town Square", 3.6, 5.3, "Central", 0.25),
            CityNode("N05", "Northgate Mall", 4.8, 8.7, "North", 0.30),
            CityNode("N06", "University Campus", 2.9, 8.2, "North", 0.22),
            CityNode("N07", "Tech Park North", 7.1, 8.5, "North", 0.28),
            CityNode("N08", "Highland Reservoir", 5.3, 10.1, "North", 0.12),
            CityNode("N09", "Harbor Bridge", 4.9, 3.1, "South", 0.36),
            CityNode("N10", "Southport Docks", 5.4, 1.2, "South", 0.24),
            CityNode("N11", "Industrial Zone S", 7.4, 2.0, "South", 0.32),
            CityNode("N12", "Bayview Heights", 2.7, 2.2, "South", 0.18),
            CityNode("N13", "Eastside Market", 8.2, 5.4, "East", 0.34),
            CityNode("N14", "Airport Expressway", 10.1, 4.6, "East", 0.26),
            CityNode("N15", "Sunrise Suburb", 9.4, 7.2, "East", 0.16),
            CityNode("N16", "Eastern Ring Rd", 8.8, 3.2, "East", 0.22),
            CityNode("N17", "Westfield Junction", 1.8, 5.0, "West", 0.30),
            CityNode("N18", "Greenbelt Park", 1.4, 7.1, "West", 0.15),
            CityNode("N19", "Westgate Stadium", 1.9, 3.4, "West", 0.28),
            CityNode("N20", "Riverside Drive", 3.4, 6.9, "West", 0.20),
        ]
        for node in raw_nodes:
            self.nodes[node.node_id] = node
            self.adjacency[node.node_id] = {}

        road_defs = [
            ("N01", "N02", 50.0, "Central Ave"),
            ("N01", "N03", 50.0, "Station Blvd"),
            ("N01", "N04", 45.0, "Heritage St"),
            ("N01", "N09", 55.0, "Southbound Arterial"),
            ("N02", "N05", 55.0, "North Civic Pkwy"),
            ("N02", "N07", 60.0, "Tech Corridor"),
            ("N02", "N20", 45.0, "Riverside Link"),
            ("N03", "N07", 55.0, "Express Link NE"),
            ("N03", "N13", 55.0, "East Market Rd"),
            ("N03", "N11", 60.0, "Freight Connector"),
            ("N04", "N17", 50.0, "Westbound Ave"),
            ("N04", "N19", 45.0, "Stadium Rd"),
            ("N04", "N20", 45.0, "Canal St"),
            ("N05", "N06", 50.0, "Campus Pkwy"),
            ("N05", "N07", 55.0, "Northern Loop"),
            ("N05", "N08", 60.0, "Highland Hwy"),
            ("N06", "N18", 55.0, "Parkway West"),
            ("N06", "N20", 50.0, "Academic Rd"),
            ("N07", "N08", 60.0, "Summit Bypass"),
            ("N07", "N15", 60.0, "Sunrise Hwy"),
            ("N09", "N10", 55.0, "Harbor Causeway"),
            ("N09", "N11", 55.0, "Dockland Hwy"),
            ("N09", "N12", 50.0, "Bayview Pkwy"),
            ("N09", "N19", 50.0, "Southwest Arterial"),
            ("N10", "N11", 55.0, "Port Perimeter"),
            ("N10", "N12", 50.0, "Coastal Drive"),
            ("N11", "N16", 65.0, "Outer Ring SE"),
            ("N12", "N19", 50.0, "West Bay Rd"),
            ("N13", "N14", 70.0, "Airport Expressway"),
            ("N13", "N15", 55.0, "East Hills Rd"),
            ("N13", "N16", 60.0, "Ring Connector E"),
            ("N14", "N15", 65.0, "Perimeter East"),
            ("N14", "N16", 65.0, "Logistics Hwy"),
            ("N17", "N18", 50.0, "Greenbelt Blvd"),
            ("N17", "N19", 50.0, "West Ring Rd"),
            ("N18", "N20", 45.0, "Park View Ln"),
        ]

        for u, v, speed, name in road_defs:
            dist = round(_euclidean_km(self.nodes[u], self.nodes[v]) * 1.15, 2)
            edge_uv = CityEdge(u=u, v=v, distance_km=dist, speed_limit_kmh=speed, road_name=name)
            edge_vu = CityEdge(u=v, v=u, distance_km=dist, speed_limit_kmh=speed, road_name=name)
            self.adjacency[u][v] = edge_uv
            self.adjacency[v][u] = edge_vu
            self.edges.append(edge_uv)

    def _init_hospitals(self) -> None:
        hospitals = [
            Hospital(
                "H1",
                "Metro General Trauma Center",
                "N02",
                total_beds=14,
                available_beds=10,
                specialties=("Cardiac", "Trauma", "Stroke", "Burn", "General"),
            ),
            Hospital(
                "H2",
                "Northside Heart & Neuro Institute",
                "N07",
                total_beds=10,
                available_beds=8,
                specialties=("Cardiac", "Stroke", "General"),
            ),
            Hospital(
                "H3",
                "Southport Emergency Hospital",
                "N10",
                total_beds=10,
                available_beds=8,
                specialties=("Trauma", "Burn", "General"),
            ),
            Hospital(
                "H4",
                "Westfield Community Medical",
                "N17",
                total_beds=8,
                available_beds=6,
                specialties=("Trauma", "General", "Cardiac"),
            ),
        ]
        for h in hospitals:
            self.hospitals[h.hospital_id] = h

    def _init_ambulances(self) -> None:
        units = [
            Ambulance("AMB-1", "Rescue-Alpha (ALS)", AmbulanceType.ALS, "N01", "N01"),
            Ambulance("AMB-2", "Rescue-Bravo (ALS)", AmbulanceType.ALS, "N05", "N05"),
            Ambulance("AMB-3", "Rescue-Charlie (BLS)", AmbulanceType.BLS, "N09", "N09"),
            Ambulance("AMB-4", "Rescue-Delta (ALS)", AmbulanceType.ALS, "N13", "N13"),
            Ambulance("AMB-5", "Rescue-Echo (BLS)", AmbulanceType.BLS, "N17", "N17"),
        ]
        for u in units:
            self.ambulances[u.unit_id] = u

    @property
    def max_speed_kmh(self) -> float:
        """Maximum road speed limit in the network (used for admissible A* heuristic)."""
        return max((e.speed_limit_kmh for e in self.edges), default=70.0)

    def get_edge(self, u: str, v: str) -> Optional[CityEdge]:
        return self.adjacency.get(u, {}).get(v)

    def set_road_block(self, u: str, v: str, blocked: bool = True) -> bool:
        """Block or unblock a bidirectional road segment."""
        e1 = self.get_edge(u, v)
        e2 = self.get_edge(v, u)
        if not e1 or not e2:
            return False
        e1.is_blocked = blocked
        e2.is_blocked = blocked
        action = "BLOCKED" if blocked else "CLEARED"
        self.event_log.append(f"[Tick {self.tick}] Road {e1.road_name} ({u}<->{v}) {action}.")
        return True

    def set_traffic_factor(self, u: str, v: str, factor: float) -> bool:
        """Adjust traffic congestion multiplier (>= 1.0) on a road segment."""
        e1 = self.get_edge(u, v)
        e2 = self.get_edge(v, u)
        if not e1 or not e2:
            return False
        clamped = max(1.0, min(4.5, round(factor, 2)))
        e1.traffic_factor = clamped
        e2.traffic_factor = clamped
        return True

    def fluctuate_traffic(self, intensity: float = 0.35) -> None:
        """Stochastically update traffic congestion across random road segments."""
        for edge in self.edges:
            if edge.is_blocked:
                continue
            if self.rng.random() < intensity:
                delta = self.rng.uniform(-0.35, 0.55)
                new_factor = max(1.0, min(3.2, edge.traffic_factor + delta))
                self.set_traffic_factor(edge.u, edge.v, new_factor)

    def create_incident(
        self,
        node_id: Optional[str] = None,
        emergency_type: Optional[str] = None,
        severity: Optional[IncidentSeverity] = None,
    ) -> Incident:
        """Register a new emergency incident at a given or weighted-random node."""
        if node_id is None or node_id not in self.nodes:
            node_ids = list(self.nodes.keys())
            weights = [self.nodes[nid].base_risk for nid in node_ids]
            node_id = self.rng.choices(node_ids, weights=weights, k=1)[0]

        if emergency_type is None or emergency_type not in self.EMERGENCY_TYPES:
            emergency_type = self.rng.choices(
                self.EMERGENCY_TYPES, weights=[0.25, 0.28, 0.15, 0.10, 0.22], k=1
            )[0]

        if severity is None:
            severity = self.rng.choices(
                [
                    IncidentSeverity.CRITICAL,
                    IncidentSeverity.SEVERE,
                    IncidentSeverity.URGENT,
                    IncidentSeverity.MODERATE,
                    IncidentSeverity.MINOR,
                ],
                weights=[0.20, 0.25, 0.25, 0.20, 0.10],
                k=1,
            )[0]

        inc_id = f"INC-{self._incident_seq:03d}"
        self._incident_seq += 1
        incident = Incident(
            incident_id=inc_id,
            node_id=node_id,
            emergency_type=emergency_type,
            severity=IncidentSeverity(severity),
            reported_tick=self.tick,
        )
        self.incidents[inc_id] = incident
        node_name = self.nodes[node_id].name
        self.event_log.append(
            f"[Tick {self.tick}] New {incident.severity.name} {emergency_type} emergency "
            f"{inc_id} reported at {node_name} ({node_id})."
        )
        return incident

    def perceive(self) -> Percept:
        """Build a structured Percept snapshot of the current world state."""
        waiting = [i for i in self.incidents.values() if i.status == IncidentStatus.WAITING]
        active = [
            i
            for i in self.incidents.values()
            if i.status in (IncidentStatus.DISPATCHED, IncidentStatus.IN_TRANSIT)
        ]
        idle = [a for a in self.ambulances.values() if a.status == AmbulanceStatus.IDLE]
        busy = [a for a in self.ambulances.values() if a.status != AmbulanceStatus.IDLE]
        blocked = [(e.u, e.v, e.road_name) for e in self.edges if e.is_blocked]
        congested = [
            (e.u, e.v, e.traffic_factor) for e in self.edges if not e.is_blocked and e.traffic_factor >= 1.8
        ]
        return Percept(
            tick=self.tick,
            waiting_incidents=waiting,
            active_incidents=active,
            idle_ambulances=idle,
            busy_ambulances=busy,
            hospitals=list(self.hospitals.values()),
            blocked_roads=blocked,
            congested_roads=congested,
        )

    def step_physics(self, dynamic_traffic: bool = True) -> List[str]:
        """
        Advance simulation by 1 tick (1 minute): move ambulances along planned paths,
        process scene stabilization, hospital arrival, and bed releases.
        """
        self.tick += 1
        updates: List[str] = []

        if dynamic_traffic and self.tick % 2 == 0:
            self.fluctuate_traffic(intensity=0.25)

        # Occasional bed release at busy hospitals to simulate ER turnover
        for hosp in self.hospitals.values():
            if hosp.available_beds < hosp.total_beds and self.rng.random() < 0.15:
                hosp.available_beds += 1

        for amb in self.ambulances.values():
            if amb.status in (
                AmbulanceStatus.EN_ROUTE_TO_INCIDENT,
                AmbulanceStatus.TRANSPORTING_TO_HOSPITAL,
                AmbulanceStatus.REPOSITIONING,
            ):
                msg = self._advance_ambulance(amb)
                if msg:
                    updates.append(msg)
            elif amb.status == AmbulanceStatus.AT_SCENE:
                amb.scene_ticks_remaining -= 1
                if amb.scene_ticks_remaining <= 0:
                    amb.status = AmbulanceStatus.TRANSPORTING_TO_HOSPITAL
                    inc = self.incidents.get(amb.assigned_incident_id or "")
                    if inc:
                        inc.status = IncidentStatus.IN_TRANSIT
                    updates.append(
                        f"[Tick {self.tick}] {amb.call_sign} stabilized patient for "
                        f"{amb.assigned_incident_id}; departing for {amb.target_hospital_id}."
                    )

        self.event_log.extend(updates)
        return updates

    def _advance_ambulance(self, amb: Ambulance) -> Optional[str]:
        """Move an ambulance along its planned_path for `tick_minutes`."""
        if len(amb.planned_path) < 2:
            return self._handle_arrival(amb)

        remaining_budget = self.tick_minutes
        while len(amb.planned_path) >= 2 and remaining_budget > 0:
            u, v = amb.planned_path[0], amb.planned_path[1]
            edge = self.get_edge(u, v)
            if edge is None or edge.is_blocked:
                # Blocked mid-route: wait for agent's next percept->reroute cycle
                return (
                    f"[Tick {self.tick}] {amb.call_sign} halted at {u}: road {u}->{v} is blocked!"
                )

            seg_time = edge.travel_time_min
            needed = max(0.0, seg_time - amb.segment_progress_min)
            if remaining_budget >= needed:
                remaining_budget -= needed
                amb.current_node = v
                amb.planned_path.pop(0)
                amb.segment_progress_min = 0.0
            else:
                amb.segment_progress_min += remaining_budget
                remaining_budget = 0.0

        if len(amb.planned_path) <= 1:
            return self._handle_arrival(amb)
        return None

    def _handle_arrival(self, amb: Ambulance) -> Optional[str]:
        """Handle state transition when an ambulance reaches its destination node."""
        if amb.status == AmbulanceStatus.EN_ROUTE_TO_INCIDENT:
            inc = self.incidents.get(amb.assigned_incident_id or "")
            amb.status = AmbulanceStatus.AT_SCENE
            amb.scene_ticks_remaining = 1
            amb.planned_path = []
            if inc:
                inc.arrived_scene_tick = self.tick
            return f"[Tick {self.tick}] {amb.call_sign} arrived at scene {amb.current_node} ({amb.assigned_incident_id})."

        if amb.status == AmbulanceStatus.TRANSPORTING_TO_HOSPITAL:
            inc = self.incidents.get(amb.assigned_incident_id or "")
            hosp = self.hospitals.get(amb.target_hospital_id or "")
            if inc:
                inc.status = IncidentStatus.RESOLVED
                inc.resolved_tick = self.tick
            if hosp and hosp.available_beds > 0:
                hosp.available_beds -= 1
            resolved_id = amb.assigned_incident_id
            hosp_name = hosp.name if hosp else (amb.target_hospital_id or "Hospital")
            amb.status = AmbulanceStatus.IDLE
            amb.assigned_incident_id = None
            amb.target_hospital_id = None
            amb.planned_path = []
            amb.segment_progress_min = 0.0
            return f"[Tick {self.tick}] {amb.call_sign} delivered {resolved_id} to {hosp_name}; unit now IDLE."

        if amb.status == AmbulanceStatus.REPOSITIONING:
            amb.status = AmbulanceStatus.IDLE
            amb.planned_path = []
            amb.segment_progress_min = 0.0
            return f"[Tick {self.tick}] {amb.call_sign} finished repositioning to {amb.current_node}."

        return None

    def get_metrics_summary(self) -> Dict[str, float]:
        """Compute KPIs for evaluation and live dashboard display."""
        dispatched = [i for i in self.incidents.values() if i.arrived_scene_tick is not None]
        resolved = [i for i in self.incidents.values() if i.status == IncidentStatus.RESOLVED]
        response_times = [
            float(i.arrived_scene_tick - i.reported_tick)
            for i in dispatched
            if i.arrived_scene_tick is not None
        ]
        sla_hits = [
            1.0
            for i in dispatched
            if i.arrived_scene_tick is not None
            and (i.arrived_scene_tick - i.reported_tick) <= i.sla_target_min
        ]
        avg_resp = sum(response_times) / len(response_times) if response_times else 0.0
        sla_pct = (sum(sla_hits) / len(dispatched) * 100.0) if dispatched else 100.0
        busy_units = sum(1 for a in self.ambulances.values() if a.status != AmbulanceStatus.IDLE)
        total_reroutes = sum(a.reroutes_count for a in self.ambulances.values())

        return {
            "tick": float(self.tick),
            "total_incidents": float(len(self.incidents)),
            "resolved_incidents": float(len(resolved)),
            "avg_response_min": round(avg_resp, 2),
            "sla_compliance_pct": round(sla_pct, 1),
            "fleet_utilization_pct": round((busy_units / len(self.ambulances)) * 100.0, 1),
            "total_reroutes": float(total_reroutes),
        }
