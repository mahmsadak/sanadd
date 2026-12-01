"""Geospatial road-network reasoning and accessible emergency route planner."""

from __future__ import annotations

import heapq
from typing import Any, Dict, List, Optional, Tuple

from backend.georef import haversine_m
from backend.models import CriticalFacility, RoadEdge, RoadNode


def build_adjacency(edges: List[RoadEdge], blocked_edge_ids: Optional[set[str]] = None) -> Dict[str, List[Tuple[str, RoadEdge]]]:
    """Build undirected road graph excluding impassable or dynamically blocked edges."""
    blocked = blocked_edge_ids or set()
    adj: Dict[str, List[Tuple[str, RoadEdge]]] = {}
    for edge in edges:
        if not edge.passable or edge.id in blocked or edge.speed_kmh <= 0:
            continue
        adj.setdefault(edge.source, []).append((edge.target, edge))
        adj.setdefault(edge.target, []).append((edge.source, edge))
    return adj


def shortest_accessible_route(
    start_node_id: str,
    end_node_id: str,
    nodes: List[RoadNode],
    edges: List[RoadEdge],
    unit_speed_kmh: float = 30.0,
    blocked_edge_ids: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Compute fastest accessible road path via Dijkstra weighted by road condition & unit speed."""
    node_map = {n.id: n for n in nodes}
    if start_node_id not in node_map or end_node_id not in node_map:
        return {"reachable": False, "reason": "Unknown start or target node"}

    if start_node_id == end_node_id:
        n = node_map[start_node_id]
        return {
            "reachable": True,
            "mode": "ground",
            "path_node_ids": [start_node_id],
            "path_coords": [[n.lat, n.lon]],
            "edge_ids": [],
            "road_names": [],
            "distance_km": 0.0,
            "eta_min": 0.0,
            "status_summary": "Already staged at sector",
        }

    adj = build_adjacency(edges, blocked_edge_ids)
    # Heap items: (eta_minutes, current_node, path_nodes, path_edges, total_km)
    pq: List[Tuple[float, str, List[str], List[RoadEdge], float]] = [
        (0.0, start_node_id, [start_node_id], [], 0.0)
    ]
    best_time: Dict[str, float] = {start_node_id: 0.0}

    while pq:
        eta_min, curr, path_nodes, path_edges, dist_km = heapq.heappop(pq)
        if curr == end_node_id:
            coords = [[node_map[nid].lat, node_map[nid].lon] for nid in path_nodes]
            statuses = [e.status for e in path_edges]
            summary = "All clear"
            if "partially_blocked" in statuses:
                summary = "Caution: single-lane debris bypass"
            elif "congested" in statuses:
                summary = "Moderate congestion along corridor"
            return {
                "reachable": True,
                "mode": "ground",
                "path_node_ids": path_nodes,
                "path_coords": coords,
                "edge_ids": [e.id for e in path_edges],
                "road_names": [e.name for e in path_edges],
                "edge_statuses": statuses,
                "distance_km": round(dist_km, 2),
                "eta_min": round(eta_min, 1),
                "status_summary": summary,
            }

        if eta_min > best_time.get(curr, float("inf")):
            continue

        for nxt, edge in adj.get(curr, []):
            eff_speed = max(5.0, min(edge.speed_kmh, unit_speed_kmh))
            seg_min = (edge.distance_km / eff_speed) * 60.0
            new_eta = eta_min + seg_min
            if new_eta < best_time.get(nxt, float("inf")):
                best_time[nxt] = new_eta
                heapq.heappush(
                    pq,
                    (new_eta, nxt, path_nodes + [nxt], path_edges + [edge], dist_km + edge.distance_km),
                )

    # Fallback direct air / swift-water corridor if ground road is completely severed
    s_node, e_node = node_map[start_node_id], node_map[end_node_id]
    air_km = round(haversine_m(s_node.lat, s_node.lon, e_node.lat, e_node.lon) / 1000.0, 2)
    return {
        "reachable": False,
        "mode": "air_or_amphibious_fallback",
        "path_node_ids": [start_node_id, end_node_id],
        "path_coords": [[s_node.lat, s_node.lon], [e_node.lat, e_node.lon]],
        "edge_ids": [],
        "road_names": ["Direct Aerial / Boat Corridor (Ground Severed)"],
        "edge_statuses": ["severed_ground"],
        "distance_km": air_km,
        "eta_min": round((air_km / max(20.0, unit_speed_kmh)) * 60.0, 1),
        "status_summary": "Ground route cut off — requires boat/helicopter dispatch",
    }


def nearest_operational_hospital(
    sector_node_id: str,
    nodes: List[RoadNode],
    edges: List[RoadEdge],
    facilities: List[CriticalFacility],
    blocked_edge_ids: Optional[set[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Find the closest reachable hospital or shelter for medical evacuation."""
    hospitals = [f for f in facilities if f.facility_type in {"hospital", "shelter"} and f.status != "offline"]
    best: Optional[Dict[str, Any]] = None
    for fac in hospitals:
        route = shortest_accessible_route(
            sector_node_id, fac.node_id, nodes, edges, unit_speed_kmh=34.0, blocked_edge_ids=blocked_edge_ids
        )
        score = route["eta_min"] + (0.0 if fac.facility_type == "hospital" else 8.0) + (0.0 if route["reachable"] else 40.0)
        if best is None or score < best["_rank"]:
            best = {
                "facility_id": fac.id,
                "facility_name": fac.name,
                "facility_type": fac.facility_type,
                "status": fac.status,
                "distance_km": route["distance_km"],
                "eta_min": route["eta_min"],
                "reachable_by_road": route["reachable"],
                "_rank": score,
            }
    if best:
        best.pop("_rank", None)
    return best
