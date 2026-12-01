"""GeoJSON and CSV exporters for georeferenced detection records."""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List


def detections_to_geojson(result: Dict[str, Any]) -> str:
    """Export georeferenced detections, camera footprint, and priority sectors as GeoJSON."""
    features: List[Dict[str, Any]] = []

    for det in result.get("detections", []):
        lat = det.get("est_lat") if det.get("est_lat") is not None else det.get("true_lat")
        lon = det.get("est_lon") if det.get("est_lon") is not None else det.get("true_lon")
        if lat is None or lon is None:
            continue
        features.append(
            {
                "type": "Feature",
                "id": det["id"],
                "geometry": {
                    "type": "Point",
                    "coordinates": [lon, lat],
                },
                "properties": {
                    "record_type": "detection",
                    "object_class": det["object_class"],
                    "damage_level": det["damage_level"],
                    "confidence": det["confidence"],
                    "bbox_px": det["bbox_px"],
                    "source_sensor": det["source_sensor"],
                    "sector_id": det["sector_id"],
                    "timestamp": det["timestamp"],
                    "frame_index": det["frame_index"],
                    "positional_error_m": det.get("positional_error_m"),
                    "description": det.get("description", ""),
                },
            }
        )

    footprint = result.get("georeferencing", {}).get("camera_footprint", [])
    if len(footprint) >= 3:
        ring = [[pt[1], pt[0]] for pt in footprint]
        ring.append(ring[0])
        features.append(
            {
                "type": "Feature",
                "id": "UAV-FOOTPRINT",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {
                    "record_type": "uav_footprint",
                    "mean_positional_error_m": result["georeferencing"]["mean_positional_error_m"],
                    "meets_10m_target": result["georeferencing"]["meets_target"],
                },
            }
        )

    fc = {
        "type": "FeatureCollection",
        "name": f"resq_ai_{result.get('scenario_id', 'export')}",
        "features": features,
    }
    return json.dumps(fc, indent=2)


def detections_to_csv(result: Dict[str, Any]) -> str:
    """Export georeferenced detection records in CSV format."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "timestamp",
            "frame_index",
            "source_sensor",
            "sector_id",
            "object_class",
            "damage_level",
            "confidence",
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
            "est_lat",
            "est_lon",
            "true_lat",
            "true_lon",
            "positional_error_m",
            "description",
        ]
    )
    for det in result.get("detections", []):
        bbox = det.get("bbox_px", [0, 0, 0, 0])
        writer.writerow(
            [
                det["id"],
                det["timestamp"],
                det["frame_index"],
                det["source_sensor"],
                det["sector_id"],
                det["object_class"],
                det["damage_level"],
                det["confidence"],
                bbox[0],
                bbox[1],
                bbox[2],
                bbox[3],
                det.get("est_lat"),
                det.get("est_lon"),
                det.get("true_lat"),
                det.get("true_lon"),
                det.get("positional_error_m"),
                det.get("description", ""),
            ]
        )
    return buf.getvalue()
