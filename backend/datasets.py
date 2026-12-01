"""Multimodal, multisource, multi-temporal ISRO/DMSP disaster scenarios for RESQ AI."""

from __future__ import annotations

import copy
import math
import random
from typing import Any, Dict, List

from backend.georef import enu_to_wgs84, world_to_pixel
from backend.models import (
    CameraIntrinsics,
    CriticalFacility,
    DetectionRecord,
    ResponseResource,
    RoadEdge,
    RoadNode,
    SectorZone,
    UAVTelemetry,
)


def _make_uav_detection(
    det_id: str,
    frame_idx: int,
    timestamp: str,
    obj_class: str,
    damage_level: str,
    confidence: float,
    east_m: float,
    north_m: float,
    box_w_px: float,
    box_h_px: float,
    uav: UAVTelemetry,
    intrinsics: CameraIntrinsics,
    sector_id: str,
    description: str,
    rng: random.Random,
) -> DetectionRecord:
    """Place a ground-truth target in ENU, project into UAV pixel space with realistic detector jitter."""
    true_lat, true_lon = enu_to_wgs84(east_m, north_m, uav.lat, uav.lon)
    px = world_to_pixel(true_lat, true_lon, uav, intrinsics)
    if px is None:
        u_px, v_px = intrinsics.image_width_px * 0.5, intrinsics.image_height_px * 0.5
    else:
        # Inject realistic detector localization + gimbal micro-jitter (~2-4 px)
        u_px = max(30.0, min(intrinsics.image_width_px - 30.0, px[0] + rng.uniform(-3.5, 3.5)))
        v_px = max(40.0, min(intrinsics.image_height_px - 20.0, px[1] + rng.uniform(-3.5, 3.5)))

    if obj_class in {"person", "vehicle", "building"}:
        # Ground-contact footpoint is bottom-center (cx, y2)
        x1 = max(4.0, u_px - box_w_px / 2.0)
        x2 = min(float(intrinsics.image_width_px - 4), u_px + box_w_px / 2.0)
        y2 = min(float(intrinsics.image_height_px - 4), v_px)
        y1 = max(4.0, y2 - box_h_px)
    else:
        x1 = max(4.0, u_px - box_w_px / 2.0)
        x2 = min(float(intrinsics.image_width_px - 4), u_px + box_w_px / 2.0)
        y1 = max(4.0, v_px - box_h_px / 2.0)
        y2 = min(float(intrinsics.image_height_px - 4), v_px + box_h_px / 2.0)

    return DetectionRecord(
        id=det_id,
        frame_index=frame_idx,
        timestamp=timestamp,
        object_class=obj_class,
        damage_level=damage_level,
        confidence=round(confidence, 3),
        bbox_px=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        source_sensor="UAV-RGB",
        sector_id=sector_id,
        true_lat=round(true_lat, 6),
        true_lon=round(true_lon, 6),
        description=description,
    )


def _build_cyclone_puri() -> Dict[str, Any]:
    rng = random.Random(42)
    uav = UAVTelemetry(
        uav_id="UAV-GARUDA-01",
        lat=19.8095,
        lon=85.8260,
        altitude_agl_m=155.0,
        yaw_deg=35.0,
        pitch_deg=-60.0,
        roll_deg=0.4,
        gnss_hdop=0.9,
        timestamp="2026-11-18T08:14:22Z",
    )
    intrinsics = CameraIntrinsics(
        focal_length_mm=8.8,
        sensor_width_mm=13.2,
        sensor_height_mm=7.425,
        image_width_px=960,
        image_height_px=540,
    )

    # UAV detections inside camera swath (~300m around UAV lookpoint)
    uav_specs = [
        ("DET-U01", 0, "2026-11-18T08:14:22Z", "person", "critical_risk", 0.94, 48, 92, 18, 28, "SEC-A", "3 stranded civilians waving on flooded masonry roof"),
        ("DET-U02", 2, "2026-11-18T08:14:23Z", "person", "critical_risk", 0.91, 53, 96, 16, 26, "SEC-A", "Elderly resident & child awaiting boat extraction on terrace"),
        ("DET-U03", 4, "2026-11-18T08:14:24Z", "building", "destroyed", 0.93, 45, 88, 72, 54, "SEC-A", "Coastal clinic annex roof partially collapsed & inundated"),
        ("DET-U04", 6, "2026-11-18T08:14:25Z", "vehicle", "major", 0.89, 15, 72, 34, 24, "SEC-A", "Submerged passenger van blocking Sea Beach approach lane"),
        ("DET-U05", 8, "2026-11-18T08:14:26Z", "road", "destroyed", 0.96, 78, 120, 96, 48, "SEC-A", "Washed-out coastal culvert (1.4m surge scour)"),
        ("DET-U06", 11, "2026-11-18T08:14:28Z", "person", "critical_risk", 0.92, 96, 134, 18, 26, "SEC-A", "2 fishermen stranded near breached seawall embankment"),
        ("DET-U07", 14, "2026-11-18T08:14:30Z", "building", "major", 0.88, 110, 148, 68, 52, "SEC-A", "Fishery cold-storage shed wall failure, debris spill"),
        ("DET-U08", 17, "2026-11-18T08:14:32Z", "vehicle", "intact", 0.87, -12, 62, 30, 22, "SEC-A", "Stranded ambulance halted before floodwater edge"),
        ("DET-U09", 20, "2026-11-18T08:14:34Z", "building", "minor", 0.85, -24, 108, 62, 46, "SEC-A", "Multi-storey school shelter intact above floodline"),
        ("DET-U10", 22, "2026-11-18T08:14:35Z", "flood_zone", "critical_risk", 0.95, 62, 105, 135, 88, "SEC-A", "Deep stagnant storm-surge pocket (~1.6m depth)"),
    ]
    detections: List[DetectionRecord] = [
        _make_uav_detection(*spec[:10], uav, intrinsics, spec[10], spec[11], rng)
        for spec in uav_specs
    ]

    # Wider-area ISRO Satellite detections (Cartosat-3, EOS-04 SAR, Hyperspectral) across other sectors
    sat_specs = [
        ("DET-S01", 0, "2026-11-18T07:50:00Z", "flood_zone", "critical_risk", 0.97, [180, 110, 390, 260], "EOS-04-SAR", "SEC-B", 19.8185, 85.8390, "SAR low-backscatter flood sheet covering Chakratirtha low-lying ward"),
        ("DET-S02", 0, "2026-11-18T07:52:00Z", "bridge", "major", 0.91, [480, 210, 595, 290], "Cartosat-3-Optical", "SEC-B", 19.8210, 85.8335, "Mangala river bridge approach embankment eroded"),
        ("DET-S03", 0, "2026-11-18T07:54:00Z", "building", "major", 0.86, [610, 140, 700, 220], "Hyperspectral-VNIR", "SEC-C", 19.8160, 85.8180, "Substation yard moisture anomaly & fallen 33kV feeder pylon"),
        ("DET-S04", 0, "2026-11-18T07:56:00Z", "road", "minor", 0.90, [290, 340, 460, 410], "Cartosat-3-Optical", "SEC-D", 19.8270, 85.8220, "Grand Road northern arterial clear with scattered tree debris"),
    ]
    for s in sat_specs:
        detections.append(
            DetectionRecord(
                id=s[0],
                frame_index=s[1],
                timestamp=s[2],
                object_class=s[3],
                damage_level=s[4],
                confidence=s[5],
                bbox_px=s[6],
                source_sensor=s[7],
                sector_id=s[8],
                true_lat=s[9],
                true_lon=s[10],
                est_lat=s[9],
                est_lon=s[10],
                positional_error_m=round(rng.uniform(4.2, 7.8), 2),
                description=s[11],
            )
        )

    sectors = [
        SectorZone("SEC-A", "Sector A: Sea Beach & Swargadwar Ward", 19.8104, 85.8266, 450, 4200, 0.34, "N-SECA", "Storm Surge & Building Collapse", 72.0, 0.86),
        SectorZone("SEC-B", "Sector B: Chakratirtha Coastal Belt", 19.8185, 85.8390, 520, 3600, 0.31, "N-SECB", "Deep SAR-Verified Inundation", 84.0, 0.91),
        SectorZone("SEC-C", "Sector C: Baliapanda Substation & Slum", 19.8160, 85.8180, 400, 2900, 0.28, "N-SECC", "Power Outage & Waterlogging", 41.0, 0.64),
        SectorZone("SEC-D", "Sector D: Grand Road & Town Hub", 19.8270, 85.8220, 480, 5100, 0.22, "N-SECD", "Minor Debris & Wind Damage", 12.0, 0.27),
    ]

    nodes = [
        RoadNode("N-BASE", "NDRF Staging Base (Puri Helipad)", 19.8340, 85.8140, "depot"),
        RoadNode("N-HOSP", "District Headquarters Hospital", 19.8240, 85.8275, "hospital"),
        RoadNode("N-SHEL", "Cyclone Shelter Complex North", 19.8305, 85.8320, "shelter"),
        RoadNode("N-JUNC1", "Hospital Square Junction", 19.8215, 85.8250, "intersection"),
        RoadNode("N-JUNC2", "Marine Drive East Fork", 19.8145, 85.8325, "intersection"),
        RoadNode("N-SECA", "Sector A Hub (Swargadwar)", 19.8104, 85.8266, "sector_hub"),
        RoadNode("N-SECB", "Sector B Hub (Chakratirtha)", 19.8185, 85.8390, "sector_hub"),
        RoadNode("N-SECC", "Sector C Hub (Baliapanda)", 19.8160, 85.8180, "sector_hub"),
        RoadNode("N-SECD", "Sector D Hub (Grand Road)", 19.8270, 85.8220, "sector_hub"),
    ]

    edges = [
        RoadEdge("E-1", "N-BASE", "N-SECD", "NH-316 Bypass", 1.2, "clear", True, 42.0, "Cleared by municipal crew"),
        RoadEdge("E-2", "N-SECD", "N-HOSP", "Grand Road", 0.8, "clear", True, 34.0, "Minor branches on shoulder"),
        RoadEdge("E-3", "N-SECD", "N-JUNC1", "Station Feeder Rd", 0.7, "clear", True, 32.0, ""),
        RoadEdge("E-4", "N-HOSP", "N-SHEL", "VIP Road North", 0.9, "clear", True, 38.0, ""),
        RoadEdge("E-5", "N-HOSP", "N-JUNC1", "Medical College Ln", 0.4, "clear", True, 28.0, ""),
        RoadEdge("E-6", "N-JUNC1", "N-SECC", "Baliapanda Link Rd", 1.0, "congested", True, 20.0, "Knee-deep water on edges"),
        RoadEdge("E-7", "N-JUNC1", "N-SECA", "Swargadwar Main Rd", 1.3, "partially_blocked", True, 15.0, "Single-lane passable around fallen poles"),
        RoadEdge("E-8", "N-SECC", "N-SECA", "Beachfront West Ave", 1.1, "flooded", False, 0.0, "1.4m storm surge scour — impassable for trucks"),
        RoadEdge("E-9", "N-HOSP", "N-JUNC2", "CT Road South", 1.2, "congested", True, 18.0, "Shallow water, heavy vehicle passable"),
        RoadEdge("E-10", "N-JUNC2", "N-SECA", "Marine Drive Coastal", 0.85, "collapsed", False, 0.0, "Culvert washed out (DET-U05)"),
        RoadEdge("E-11", "N-JUNC2", "N-SECB", "Chakratirtha Lane", 0.9, "flooded", False, 0.0, "1.6m SAR flood zone — boat/amphibious only"),
        RoadEdge("E-12", "N-SHEL", "N-SECB", "Penthakota High Ridge", 1.6, "partially_blocked", True, 16.0, "Elevated ridge passable for 4x4 & boat trailers"),
    ]

    facilities = [
        CriticalFacility("FAC-1", "District HQ Hospital", "hospital", 19.8240, 85.8275, 420, "stressed", "N-HOSP"),
        CriticalFacility("FAC-2", "Cyclone Shelter Complex North", "shelter", 19.8305, 85.8320, 1800, "operational", "N-SHEL"),
        CriticalFacility("FAC-3", "Puri Helipad & NDRF Base", "helipad", 19.8340, 85.8140, 6, "operational", "N-BASE"),
        CriticalFacility("FAC-4", "Baliapanda 33kV Substation", "power_substation", 19.8160, 85.8180, 1, "offline", "N-SECC"),
    ]

    resources = [
        ResponseResource("RES-1", "NDRF Swift-Water Boat Unit Alpha", "rescue_boat", "N-BASE", "NDRF Staging Base", 19.8340, 85.8140, 4, 4, 24.0, ["flood_extraction", "medical_evac"]),
        ResponseResource("RES-2", "NDRF Urban Search & Rescue Team 1", "rescue_team", "N-BASE", "NDRF Staging Base", 19.8340, 85.8140, 3, 3, 28.0, ["structural_breach", "debris_clearance"]),
        ResponseResource("RES-3", "ALS Trauma Ambulance Fleet", "ambulance", "N-HOSP", "District HQ Hospital", 19.8240, 85.8275, 5, 5, 36.0, ["trauma_care", "patient_transport"]),
        ResponseResource("RES-4", "Heavy Excavator & Crane Rig", "excavator", "N-BASE", "NDRF Staging Base", 19.8340, 85.8140, 2, 2, 18.0, ["road_clearance", "culvert_repair"]),
        ResponseResource("RES-5", "Power & Mobile Microgrid Crew", "medical_kit", "N-SHEL", "Cyclone Shelter North", 19.8305, 85.8320, 3, 3, 30.0, ["emergency_power", "relief_packs"]),
    ]

    return {
        "id": "cyclone_puri",
        "title": "Cyclone Dana — Coastal Urban Flooding",
        "region": "Puri–Konark Corridor, Odisha (ISRO DMSP Sector)",
        "disaster_type": "Tropical Cyclone & Storm Surge",
        "satellites": ["Cartosat-3 (0.28m Optical)", "EOS-04 / RISAT-1A (C-Band SAR)", "Hyperspectral VNIR-SWIR"],
        "uav": uav,
        "intrinsics": intrinsics,
        "detections": detections,
        "sectors": sectors,
        "nodes": nodes,
        "edges": edges,
        "facilities": facilities,
        "resources": resources,
        "cloud_cover_pct": 78,
        "sar_penetration": "100% Cloud-Free C-Band Backscatter",
    }


def _build_landslide_chamoli() -> Dict[str, Any]:
    rng = random.Random(108)
    uav = UAVTelemetry(
        uav_id="UAV-HIMADRI-04",
        lat=30.5482,
        lon=79.5612,
        altitude_agl_m=170.0,
        yaw_deg=52.0,
        pitch_deg=-56.0,
        roll_deg=-0.6,
        gnss_hdop=1.1,
        timestamp="2026-11-24T11:05:10Z",
    )
    intrinsics = CameraIntrinsics(
        focal_length_mm=8.8,
        sensor_width_mm=13.2,
        sensor_height_mm=7.425,
        image_width_px=960,
        image_height_px=540,
    )

    uav_specs = [
        ("DET-U11", 0, "2026-11-24T11:05:10Z", "vehicle", "critical_risk", 0.93, 62, 74, 38, 26, "SEC-A", "Stranded passenger bus trapped between two debris cones"),
        ("DET-U12", 3, "2026-11-24T11:05:12Z", "person", "critical_risk", 0.91, 56, 78, 18, 28, "SEC-A", "7 passengers gathered on uphill retaining ledge"),
        ("DET-U13", 6, "2026-11-24T11:05:14Z", "landslide", "destroyed", 0.96, 95, 110, 140, 82, "SEC-A", "Active boulder & mudslide burying 110m of NH-7"),
        ("DET-U14", 10, "2026-11-24T11:05:16Z", "building", "destroyed", 0.90, 115, 92, 66, 50, "SEC-A", "Hillside guesthouse lower floor sheared by debris flow"),
        ("DET-U15", 13, "2026-11-24T11:05:18Z", "person", "critical_risk", 0.89, 108, 96, 16, 26, "SEC-A", "2 injured hikers signaling near damaged terrace"),
        ("DET-U16", 17, "2026-11-24T11:05:20Z", "bridge", "major", 0.92, 18, 52, 84, 40, "SEC-A", "Steel Bailey bridge abutment cracked by torrent"),
        ("DET-U17", 20, "2026-11-24T11:05:22Z", "building", "minor", 0.86, -15, 86, 58, 44, "SEC-A", "Primary health outpost intact on stable spur"),
        ("DET-U18", 23, "2026-11-24T11:05:24Z", "vehicle", "intact", 0.88, -22, 64, 30, 22, "SEC-A", "BRO bulldozer staged short of slide toe"),
    ]
    detections = [
        _make_uav_detection(*spec[:10], uav, intrinsics, spec[10], spec[11], rng)
        for spec in uav_specs
    ]
    sat_specs = [
        ("DET-S11", 0, "2026-11-24T10:30:00Z", "landslide", "major", 0.94, [210, 130, 380, 265], "Cartosat-3-Optical", "SEC-B", 30.5560, 79.5740, "Secondary slope failure threatening upper village track"),
        ("DET-S12", 0, "2026-11-24T10:32:00Z", "flood_zone", "major", 0.92, [450, 190, 620, 300], "EOS-04-SAR", "SEC-C", 30.5430, 79.5715, "Temporary river damming & rising upstream backwater"),
    ]
    for s in sat_specs:
        detections.append(
            DetectionRecord(
                id=s[0], frame_index=s[1], timestamp=s[2], object_class=s[3],
                damage_level=s[4], confidence=s[5], bbox_px=s[6], source_sensor=s[7],
                sector_id=s[8], true_lat=s[9], true_lon=s[10], est_lat=s[9], est_lon=s[10],
                positional_error_m=round(rng.uniform(4.8, 8.2), 2), description=s[11],
            )
        )

    sectors = [
        SectorZone("SEC-A", "Sector A: NH-7 Helang Slide Corridor", 30.5495, 79.5625, 420, 950, 0.36, "N-SECA", "Active Debris Slide & Trapped Bus", 22.0, 0.92),
        SectorZone("SEC-B", "Sector B: Upper Tapovan Ridge", 30.5560, 79.5740, 480, 1450, 0.30, "N-SECB", "Slope Saturation & Track Cut", 15.0, 0.79),
        SectorZone("SEC-C", "Sector C: Alaknanda Gorge Impoundment", 30.5430, 79.5715, 450, 680, 0.25, "N-SECC", "River Damming Flood Risk", 68.0, 0.84),
        SectorZone("SEC-D", "Sector D: Joshimath Valley Staging", 30.5540, 79.5520, 500, 3200, 0.20, "N-SECD", "Minor Tremor & Runoff", 8.0, 0.24),
    ]

    nodes = [
        RoadNode("N-BASE", "ITBP & SDRF Base (Army Helipad)", 30.5585, 79.5490, "depot"),
        RoadNode("N-HOSP", "CHC Joshimath Trauma Unit", 30.5535, 79.5550, "hospital"),
        RoadNode("N-SHEL", "Relief Camp Ground", 30.5570, 79.5590, "shelter"),
        RoadNode("N-JUNC1", "Marwari Bridge Fork", 30.5505, 79.5565, "intersection"),
        RoadNode("N-SECA", "Sector A (Helang Slide Toe)", 30.5495, 79.5625, "sector_hub"),
        RoadNode("N-SECB", "Sector B (Upper Tapovan)", 30.5560, 79.5740, "sector_hub"),
        RoadNode("N-SECC", "Sector C (Gorge Impoundment)", 30.5430, 79.5715, "sector_hub"),
        RoadNode("N-SECD", "Sector D (Town Spur)", 30.5540, 79.5520, "sector_hub"),
    ]

    edges = [
        RoadEdge("E-1", "N-BASE", "N-SECD", "Cantonment Rd", 0.9, "clear", True, 35.0, ""),
        RoadEdge("E-2", "N-SECD", "N-HOSP", "Hospital Spur", 0.6, "clear", True, 32.0, ""),
        RoadEdge("E-3", "N-HOSP", "N-SHEL", "Upper Ridge Rd", 0.8, "clear", True, 30.0, ""),
        RoadEdge("E-4", "N-HOSP", "N-JUNC1", "NH-7 Descent", 0.7, "congested", True, 22.0, "Convoy staging"),
        RoadEdge("E-5", "N-JUNC1", "N-SECA", "NH-7 Slide Approach", 1.1, "partially_blocked", True, 14.0, "Passable up to slide toe for excavators/4x4"),
        RoadEdge("E-6", "N-SECA", "N-SECC", "Lower Gorge Road", 1.4, "collapsed", False, 0.0, "Buried under 110m boulder slide (DET-U13)"),
        RoadEdge("E-7", "N-SHEL", "N-SECB", "Old Mule & 4x4 Track", 1.9, "partially_blocked", True, 12.0, "Single-track mountain bypass open"),
        RoadEdge("E-8", "N-SECB", "N-SECC", "Tapovan Dam Service Rd", 1.6, "congested", True, 16.0, "Accessible from upper ridge"),
    ]

    facilities = [
        CriticalFacility("FAC-1", "CHC Joshimath Trauma Unit", "hospital", 30.5535, 79.5550, 120, "operational", "N-HOSP"),
        CriticalFacility("FAC-2", "Relief Camp Ground", "shelter", 30.5570, 79.5590, 900, "operational", "N-SHEL"),
        CriticalFacility("FAC-3", "Army / SDRF Helipad", "helipad", 30.5585, 79.5490, 4, "operational", "N-BASE"),
    ]

    resources = [
        ResponseResource("RES-1", "Mountain Rescue & Rope Team", "rescue_team", "N-BASE", "ITBP/SDRF Base", 30.5585, 79.5490, 3, 3, 22.0, ["landslide_extraction", "rope_rigging"]),
        ResponseResource("RES-2", "BRO Heavy Rock-Breaker & Dozer", "excavator", "N-BASE", "ITBP/SDRF Base", 30.5585, 79.5490, 2, 2, 15.0, ["debris_clearance", "slope_cut"]),
        ResponseResource("RES-3", "4x4 Mountain Ambulance", "ambulance", "N-HOSP", "CHC Joshimath", 30.5535, 79.5550, 3, 3, 28.0, ["trauma_care", "mountain_evac"]),
        ResponseResource("RES-4", "Mi-17 Light Utility Helicopter", "helicopter", "N-BASE", "Army Helipad", 30.5585, 79.5490, 1, 1, 140.0, ["air_evac", "sling_load"]),
    ]

    return {
        "id": "landslide_chamoli",
        "title": "Himalayan Cloudburst & Landslide",
        "region": "Joshimath–Chamoli Sector, Uttarakhand (ISRO DMSP)",
        "disaster_type": "Cloudburst Debris Flow & Slope Failure",
        "satellites": ["Cartosat-3 (0.28m Optical)", "EOS-04 SAR Coherence", "Hyperspectral Soil-Moisture"],
        "uav": uav,
        "intrinsics": intrinsics,
        "detections": detections,
        "sectors": sectors,
        "nodes": nodes,
        "edges": edges,
        "facilities": facilities,
        "resources": resources,
        "cloud_cover_pct": 64,
        "sar_penetration": "SAR Interferometric Slope-Shift Lock",
    }


def _build_quake_bhuj() -> Dict[str, Any]:
    rng = random.Random(303)
    uav = UAVTelemetry(
        uav_id="UAV-DRONA-07",
        lat=23.2392,
        lon=69.6635,
        altitude_agl_m=135.0,
        yaw_deg=22.0,
        pitch_deg=-64.0,
        roll_deg=0.2,
        gnss_hdop=0.8,
        timestamp="2026-11-28T06:41:05Z",
    )
    intrinsics = CameraIntrinsics(
        focal_length_mm=8.8,
        sensor_width_mm=13.2,
        sensor_height_mm=7.425,
        image_width_px=960,
        image_height_px=540,
    )

    uav_specs = [
        ("DET-U21", 0, "2026-11-28T06:41:05Z", "building", "destroyed", 0.96, 38, 72, 82, 58, "SEC-A", "Pancake collapse of 4-storey residential block"),
        ("DET-U22", 3, "2026-11-28T06:41:07Z", "person", "critical_risk", 0.93, 46, 68, 18, 26, "SEC-A", "4 survivors trapped/injured on collapsed stairwell slab"),
        ("DET-U23", 6, "2026-11-28T06:41:09Z", "vehicle", "destroyed", 0.91, 20, 58, 34, 24, "SEC-A", "Crushed cars under fallen masonry facade"),
        ("DET-U24", 9, "2026-11-28T06:41:11Z", "road", "collapsed", 0.94, 58, 86, 110, 44, "SEC-A", "Rubble mound completely blocking Market Cross Rd"),
        ("DET-U25", 13, "2026-11-28T06:41:13Z", "person", "critical_risk", 0.90, 74, 96, 18, 26, "SEC-A", "2 civilians assisting injured person beside clinic"),
        ("DET-U26", 17, "2026-11-28T06:41:15Z", "building", "major", 0.89, 86, 102, 70, 50, "SEC-A", "Severe shear cracks on commercial warehouse"),
        ("DET-U27", 21, "2026-11-28T06:41:17Z", "building", "intact", 0.92, -16, 80, 66, 48, "SEC-A", "Seismic-retrofitted community hall intact"),
    ]
    detections = [
        _make_uav_detection(*spec[:10], uav, intrinsics, spec[10], spec[11], rng)
        for spec in uav_specs
    ]
    sat_specs = [
        ("DET-S21", 0, "2026-11-28T06:15:00Z", "building", "destroyed", 0.94, [240, 150, 390, 260], "EOS-04-SAR", "SEC-B", 23.2465, 69.6755, "SAR coherence drop indicating dense rubble zone in Old Walled City"),
        ("DET-S22", 0, "2026-11-28T06:18:00Z", "building", "major", 0.88, [520, 180, 670, 290], "Hyperspectral-VNIR", "SEC-C", 23.2375, 69.6780, "Elevated dust/thermal anomaly near industrial gas depot"),
    ]
    for s in sat_specs:
        detections.append(
            DetectionRecord(
                id=s[0], frame_index=s[1], timestamp=s[2], object_class=s[3],
                damage_level=s[4], confidence=s[5], bbox_px=s[6], source_sensor=s[7],
                sector_id=s[8], true_lat=s[9], true_lon=s[10], est_lat=s[9], est_lon=s[10],
                positional_error_m=round(rng.uniform(3.8, 7.1), 2), description=s[11],
            )
        )

    sectors = [
        SectorZone("SEC-A", "Sector A: Jubilee Colony & Market", 23.2400, 69.6645, 440, 5400, 0.35, "N-SECA", "Multi-Storey Collapse & Survivors", 0.0, 0.89),
        SectorZone("SEC-B", "Sector B: Old Walled Quarter", 23.2465, 69.6755, 500, 6200, 0.33, "N-SECB", "Unreinforced Masonry Collapse", 0.0, 0.82),
        SectorZone("SEC-C", "Sector C: GIDC Industrial Depot", 23.2375, 69.6780, 460, 1800, 0.24, "N-SECC", "Thermal Anomaly & Pipe Rupture", 0.0, 0.74),
        SectorZone("SEC-D", "Sector D: Ring Road & Airport Spine", 23.2510, 69.6610, 550, 2600, 0.19, "N-SECD", "Minor Facade Cracking", 0.0, 0.18),
    ]

    nodes = [
        RoadNode("N-BASE", "SDRF & Airfield Staging Base", 23.2560, 69.6550, "depot"),
        RoadNode("N-HOSP", "GK General Seismic-Safe Hospital", 23.2485, 69.6630, "hospital"),
        RoadNode("N-SHEL", "Open Stadium Relief Camp", 23.2435, 69.6565, "shelter"),
        RoadNode("N-JUNC1", "Station Circle", 23.2440, 69.6680, "intersection"),
        RoadNode("N-SECA", "Sector A (Jubilee Market)", 23.2400, 69.6645, "sector_hub"),
        RoadNode("N-SECB", "Sector B (Old Walled City)", 23.2465, 69.6755, "sector_hub"),
        RoadNode("N-SECC", "Sector C (GIDC Depot)", 23.2375, 69.6780, "sector_hub"),
        RoadNode("N-SECD", "Sector D (Ring Road North)", 23.2510, 69.6610, "sector_hub"),
    ]

    edges = [
        RoadEdge("E-1", "N-BASE", "N-SECD", "Airport Ring Rd", 0.8, "clear", True, 48.0, ""),
        RoadEdge("E-2", "N-SECD", "N-HOSP", "Hospital Spine", 0.7, "clear", True, 44.0, ""),
        RoadEdge("E-3", "N-HOSP", "N-SHEL", "Stadium Boulevard", 0.9, "clear", True, 40.0, ""),
        RoadEdge("E-4", "N-SHEL", "N-SECA", "West College Rd", 0.95, "partially_blocked", True, 20.0, "Clearance corridor opened by traffic police"),
        RoadEdge("E-5", "N-HOSP", "N-JUNC1", "Station Road", 0.8, "congested", True, 24.0, "Heavy emergency traffic"),
        RoadEdge("E-6", "N-JUNC1", "N-SECA", "Market Cross Rd", 0.75, "collapsed", False, 0.0, "Impassable rubble mound (DET-U24)"),
        RoadEdge("E-7", "N-JUNC1", "N-SECB", "Walled Gate Lane", 1.0, "partially_blocked", True, 14.0, "Narrow rubble lane, light rescue vehicles only"),
        RoadEdge("E-8", "N-SECB", "N-SECC", "East Bypass", 1.1, "clear", True, 34.0, "Wide industrial road clear"),
    ]

    facilities = [
        CriticalFacility("FAC-1", "GK General Hospital", "hospital", 23.2485, 69.6630, 550, "operational", "N-HOSP"),
        CriticalFacility("FAC-2", "Open Stadium Relief Camp", "shelter", 23.2435, 69.6565, 3200, "operational", "N-SHEL"),
        CriticalFacility("FAC-3", "Bhuj Airfield Staging Base", "helipad", 23.2560, 69.6550, 8, "operational", "N-BASE"),
    ]

    resources = [
        ResponseResource("RES-1", "NDRF Canine & Concrete-Breach Squad", "rescue_team", "N-BASE", "Airfield Base", 23.2560, 69.6550, 4, 4, 30.0, ["usar_canine", "concrete_cutting"]),
        ResponseResource("RES-2", "Heavy Hydraulic Crane & Loader", "excavator", "N-BASE", "Airfield Base", 23.2560, 69.6550, 3, 3, 20.0, ["rubble_lifting", "road_opening"]),
        ResponseResource("RES-3", "Trauma ICU Ambulance Fleet", "ambulance", "N-HOSP", "GK General Hospital", 23.2485, 69.6630, 6, 6, 38.0, ["trauma_care", "crush_syndrome"]),
        ResponseResource("RES-4", "Hazmat & Thermal Suppression Unit", "medical_kit", "N-SECD", "Ring Road Hub", 23.2510, 69.6610, 2, 2, 32.0, ["gas_leak", "fire_suppression"]),
    ]

    return {
        "id": "quake_bhuj",
        "title": "Urban Seismic Structural Collapse",
        "region": "Bhuj–Anjar Sector, Gujarat (ISRO DMSP)",
        "disaster_type": "M6.4 Shallow Crustal Earthquake",
        "satellites": ["Cartosat-3 Pre/Post Change", "EOS-04 InSAR Damage Proxy", "Hyperspectral Thermal/Dust"],
        "uav": uav,
        "intrinsics": intrinsics,
        "detections": detections,
        "sectors": sectors,
        "nodes": nodes,
        "edges": edges,
        "facilities": facilities,
        "resources": resources,
        "cloud_cover_pct": 12,
        "sar_penetration": "Interferometric Coherence Damage Proxy",
    }


SCENARIO_BUILDERS = {
    "cyclone_puri": _build_cyclone_puri,
    "landslide_chamoli": _build_landslide_chamoli,
    "quake_bhuj": _build_quake_bhuj,
}


def list_scenarios() -> List[Dict[str, Any]]:
    summaries = []
    for key, builder in SCENARIO_BUILDERS.items():
        s = builder()
        summaries.append(
            {
                "id": s["id"],
                "title": s["title"],
                "region": s["region"],
                "disaster_type": s["disaster_type"],
                "satellites": s["satellites"],
                "cloud_cover_pct": s["cloud_cover_pct"],
            }
        )
    return summaries


def load_scenario(scenario_id: str) -> Dict[str, Any]:
    if scenario_id not in SCENARIO_BUILDERS:
        scenario_id = "cyclone_puri"
    return copy.deepcopy(SCENARIO_BUILDERS[scenario_id]())
