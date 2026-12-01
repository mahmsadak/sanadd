"""Core data models for RESQ AI disaster assessment and emergency response."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class CameraIntrinsics:
    focal_length_mm: float
    sensor_width_mm: float
    sensor_height_mm: float
    image_width_px: int
    image_height_px: int
    cx_px: Optional[float] = None
    cy_px: Optional[float] = None

    def __post_init__(self) -> None:
        if self.cx_px is None:
            self.cx_px = self.image_width_px / 2.0
        if self.cy_px is None:
            self.cy_px = self.image_height_px / 2.0


@dataclass
class UAVTelemetry:
    uav_id: str
    lat: float
    lon: float
    altitude_agl_m: float
    yaw_deg: float       # Heading clockwise from North (0=N, 90=E)
    pitch_deg: float     # Gimbal pitch relative to horizontal (-90=nadir, 0=horizon)
    roll_deg: float      # Gimbal roll
    gnss_hdop: float
    timestamp: str


@dataclass
class DetectionRecord:
    id: str
    frame_index: int
    timestamp: str
    object_class: str          # person, vehicle, building, road, bridge, flood_zone, landslide
    damage_level: str          # intact, minor, major, destroyed, critical_risk
    confidence: float
    bbox_px: List[float]       # [x_min, y_min, x_max, y_max]
    source_sensor: str         # UAV-RGB, Cartosat-3-Optical, EOS-04-SAR, Hyperspectral-VNIR
    sector_id: str
    # Ground-truth reference (for accuracy benchmark evaluation vs 10m MPE target)
    true_lat: Optional[float] = None
    true_lon: Optional[float] = None
    # Computed georeferenced coordinates
    est_lat: Optional[float] = None
    est_lon: Optional[float] = None
    positional_error_m: Optional[float] = None
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RoadNode:
    id: str
    name: str
    lat: float
    lon: float
    node_type: str  # intersection, hospital, shelter, depot, helipad, sector_hub


@dataclass
class RoadEdge:
    id: str
    source: str
    target: str
    name: str
    distance_km: float
    status: str         # clear, congested, partially_blocked, flooded, collapsed
    passable: bool
    speed_kmh: float
    hazard_note: str = ""


@dataclass
class CriticalFacility:
    id: str
    name: str
    facility_type: str  # hospital, shelter, helipad, water_plant, power_substation, command_base
    lat: float
    lon: float
    capacity: int
    status: str         # operational, stressed, damaged, offline
    node_id: str


@dataclass
class ResponseResource:
    id: str
    name: str
    resource_type: str  # rescue_team, ambulance, rescue_boat, excavator, medical_kit, uav_relay, helicopter
    base_node_id: str
    base_name: str
    lat: float
    lon: float
    quantity: int
    available: int
    speed_kmh: float
    capabilities: List[str] = field(default_factory=list)


@dataclass
class SectorZone:
    id: str
    name: str
    center_lat: float
    center_lon: float
    radius_m: float
    population_exposed: int
    vulnerable_ratio: float  # elderly/children/medical dependency ratio
    node_id: str
    hazard_type: str
    sar_flood_pct: float
    hyperspectral_index: float  # moisture/debris anomaly 0..1


@dataclass
class AgentMessage:
    step: int
    sender: str
    recipient: str
    message_type: str
    summary: str
    payload: Dict[str, Any]
    timestamp: str


@dataclass
class AgentOutput:
    agent_id: str
    agent_name: str
    role: str
    status: str
    execution_ms: float
    headline: str
    key_findings: List[str]
    metrics: Dict[str, Any]
    reasoning: str
    recommendations: List[str] = field(default_factory=list)
