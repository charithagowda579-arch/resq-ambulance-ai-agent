"""Core domain data models for the ResQAgent Emergency Dispatch AI system."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Dict, List, Optional, Tuple


class AmbulanceType(str, Enum):
    """Capability tier of an ambulance unit."""

    ALS = "ALS"  # Advanced Life Support (Cardiac, Trauma, Critical)
    BLS = "BLS"  # Basic Life Support (Standard & Moderate emergencies)


class AmbulanceStatus(str, Enum):
    """Operational state of an ambulance in the environment."""

    IDLE = "IDLE"
    EN_ROUTE_TO_INCIDENT = "EN_ROUTE_TO_INCIDENT"
    AT_SCENE = "AT_SCENE"
    TRANSPORTING_TO_HOSPITAL = "TRANSPORTING_TO_HOSPITAL"
    REPOSITIONING = "REPOSITIONING"


class IncidentSeverity(IntEnum):
    """Medical triage severity level (1 = Minor, 5 = Life-Threatening)."""

    MINOR = 1
    MODERATE = 2
    URGENT = 3
    SEVERE = 4
    CRITICAL = 5


class IncidentStatus(str, Enum):
    """Lifecycle state of an emergency incident."""

    WAITING = "WAITING"
    DISPATCHED = "DISPATCHED"
    IN_TRANSIT = "IN_TRANSIT"
    RESOLVED = "RESOLVED"


@dataclass(frozen=True)
class CityNode:
    """Intersection or landmark node in the city road network."""

    node_id: str
    name: str
    x: float  # km coordinate East-West
    y: float  # km coordinate North-South
    zone: str
    base_risk: float = 0.2  # Prior incident likelihood weight


@dataclass
class CityEdge:
    """Bidirectional road segment connecting two city nodes."""

    u: str
    v: str
    distance_km: float
    speed_limit_kmh: float
    traffic_factor: float = 1.0  # >= 1.0; higher means heavier congestion
    is_blocked: bool = False
    road_name: str = ""

    @property
    def effective_speed_kmh(self) -> float:
        """Return effective speed adjusted for current traffic congestion."""
        if self.is_blocked:
            return 0.0
        return max(5.0, self.speed_limit_kmh / max(1.0, self.traffic_factor))

    @property
    def travel_time_min(self) -> float:
        """Return current travel time across this segment in minutes."""
        if self.is_blocked:
            return float("inf")
        return (self.distance_km / self.effective_speed_kmh) * 60.0


@dataclass
class Hospital:
    """Emergency receiving hospital with specialty capabilities and ER capacity."""

    hospital_id: str
    name: str
    node_id: str
    total_beds: int
    available_beds: int
    specialties: Tuple[str, ...] = ("General", "Trauma", "Cardiac")

    @property
    def occupancy_rate(self) -> float:
        """Return fraction of ER beds currently occupied."""
        if self.total_beds <= 0:
            return 1.0
        return 1.0 - (self.available_beds / self.total_beds)

    def supports(self, emergency_type: str) -> bool:
        """Check whether the hospital has a matching specialty unit."""
        return emergency_type in self.specialties


@dataclass
class Ambulance:
    """Autonomous mobile medical unit controlled by the dispatch agent."""

    unit_id: str
    call_sign: str
    unit_type: AmbulanceType
    current_node: str
    home_node: str
    status: AmbulanceStatus = AmbulanceStatus.IDLE
    assigned_incident_id: Optional[str] = None
    target_hospital_id: Optional[str] = None
    planned_path: List[str] = field(default_factory=list)
    segment_progress_min: float = 0.0
    scene_ticks_remaining: int = 0
    total_dispatches: int = 0
    reroutes_count: int = 0


@dataclass
class Incident:
    """Emergency call event requiring triage, ambulance dispatch, and hospital transport."""

    incident_id: str
    node_id: str
    emergency_type: str  # Cardiac, Trauma, Stroke, Burn, General
    severity: IncidentSeverity
    reported_tick: int
    status: IncidentStatus = IncidentStatus.WAITING
    assigned_ambulance_id: Optional[str] = None
    assigned_hospital_id: Optional[str] = None
    dispatched_tick: Optional[int] = None
    arrived_scene_tick: Optional[int] = None
    resolved_tick: Optional[int] = None

    @property
    def sla_target_min(self) -> float:
        """Target clinical response window in minutes based on severity."""
        return {
            IncidentSeverity.CRITICAL: 6.0,
            IncidentSeverity.SEVERE: 8.0,
            IncidentSeverity.URGENT: 11.0,
            IncidentSeverity.MODERATE: 15.0,
            IncidentSeverity.MINOR: 20.0,
        }[self.severity]


@dataclass
class RouteResult:
    """Output of a graph search pathfinding algorithm."""

    algorithm: str
    path: List[str]
    total_time_min: float
    total_distance_km: float
    nodes_expanded: int
    computation_ms: float
    found: bool


@dataclass
class DecisionCandidate:
    """Evaluated (Ambulance, Hospital) option with explainable utility breakdown."""

    ambulance_id: str
    call_sign: str
    unit_type: str
    hospital_id: str
    hospital_name: str
    eta_to_scene_min: float
    eta_to_hospital_min: float
    total_mission_min: float
    route_to_scene: List[str]
    route_to_hospital: List[str]
    time_score: float
    capability_score: float
    hospital_score: float
    coverage_score: float
    total_utility: float


@dataclass
class DispatchDecision:
    """Final agent decision record with reasoning trace for explainability."""

    tick: int
    action_type: str  # DISPATCH, REROUTE, REPOSITION, WAIT
    summary: str
    incident_id: Optional[str] = None
    selected_ambulance_id: Optional[str] = None
    selected_hospital_id: Optional[str] = None
    utility_score: Optional[float] = None
    candidates: List[DecisionCandidate] = field(default_factory=list)
    reasoning_steps: List[str] = field(default_factory=list)


@dataclass
class Percept:
    """Snapshot of the environment observed by the agent at a given simulation tick."""

    tick: int
    waiting_incidents: List[Incident]
    active_incidents: List[Incident]
    idle_ambulances: List[Ambulance]
    busy_ambulances: List[Ambulance]
    hospitals: List[Hospital]
    blocked_roads: List[Tuple[str, str, str]]
    congested_roads: List[Tuple[str, str, float]]
