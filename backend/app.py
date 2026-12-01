"""Starlette ASGI application for RESQ AI platform."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, Optional, Set

from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from backend.agents import run_agentic_pipeline
from backend.datasets import list_scenarios, load_scenario
from backend.exporters import detections_to_csv, detections_to_geojson
from backend.georef import pixel_to_world
from backend.vision import (
    analyze_uploaded_image,
    render_satellite_layer,
    render_uav_annotated_frame,
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def _parse_blocked_edges(raw: Optional[str]) -> Set[str]:
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def _run_from_params(params: Dict[str, Any]) -> Dict[str, Any]:
    scenario_id = str(params.get("scenario_id", "cyclone_puri"))
    scenario = load_scenario(scenario_id)
    blocked = set(params.get("blocked_edge_ids", []))
    alt_raw = params.get("altitude_agl_m")
    alt_override = float(alt_raw) if alt_raw is not None else None

    return run_agentic_pipeline(
        scenario,
        blocked_edge_ids=blocked,
        gnss_bias_east_m=float(params.get("gnss_bias_east_m", 0.0)),
        gnss_bias_north_m=float(params.get("gnss_bias_north_m", 0.0)),
        pitch_bias_deg=float(params.get("pitch_bias_deg", 0.0)),
        yaw_bias_deg=float(params.get("yaw_bias_deg", 0.0)),
        altitude_override_m=alt_override,
    )


async def api_health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "RESQ AI", "agents": 5})


async def api_scenarios(request: Request) -> JSONResponse:
    return JSONResponse({"scenarios": list_scenarios()})


async def api_assess(request: Request) -> JSONResponse:
    if request.method == "POST":
        body = await request.json()
        result = _run_from_params(body)
    else:
        q = request.query_params
        params = {
            "scenario_id": q.get("scenario_id", "cyclone_puri"),
            "blocked_edge_ids": list(_parse_blocked_edges(q.get("blocked"))),
            "gnss_bias_east_m": float(q.get("gnss_east", 0.0)),
            "gnss_bias_north_m": float(q.get("gnss_north", 0.0)),
            "pitch_bias_deg": float(q.get("pitch_bias", 0.0)),
            "yaw_bias_deg": float(q.get("yaw_bias", 0.0)),
            "altitude_agl_m": float(q["altitude"]) if "altitude" in q else None,
        }
        result = _run_from_params(params)
    return JSONResponse(result)


async def api_uav_frame(request: Request) -> Response:
    scenario_id = request.path_params["scenario_id"]
    frame_idx = int(request.query_params.get("frame", "0"))
    scenario = load_scenario(scenario_id)
    img_bytes = render_uav_annotated_frame(scenario, frame_idx=frame_idx, total_frames=24)
    return Response(content=img_bytes, media_type="image/jpeg")


async def api_satellite_layer(request: Request) -> Response:
    scenario_id = request.path_params["scenario_id"]
    layer = request.query_params.get("layer", "post")
    if layer not in {"pre", "post", "sar", "hyperspectral"}:
        layer = "post"
    scenario = load_scenario(scenario_id)
    img_bytes = render_satellite_layer(scenario, layer=layer)
    return Response(content=img_bytes, media_type="image/png")


async def api_analyze_upload(request: Request) -> JSONResponse:
    form = await request.form()
    post_file = form.get("image")
    if post_file is None:
        return JSONResponse({"error": "Missing 'image' file upload."}, status_code=400)

    scenario_id = str(form.get("scenario_id", "cyclone_puri"))
    sensor_mode = str(form.get("sensor_mode", "UAV-RGB"))
    post_bytes = await post_file.read()

    pre_file = form.get("pre_image")
    pre_bytes = await pre_file.read() if pre_file is not None else None

    cv_result = analyze_uploaded_image(post_bytes, pre_image_bytes=pre_bytes, sensor_mode=sensor_mode)

    # Georeference uploaded image detections using scenario UAV telemetry & intrinsics
    scenario = load_scenario(scenario_id)
    uav = scenario["uav"]
    intrinsics = scenario["intrinsics"]
    for det in cv_result["detections"]:
        x1, y1, x2, y2 = det["bbox_px"]
        u_foot = 0.5 * (x1 + x2)
        v_foot = y2 if det["object_class"] in {"person", "vehicle", "building"} else 0.5 * (y1 + y2)
        proj = pixel_to_world(u_foot, v_foot, uav, intrinsics)
        if proj is not None:
            det["est_lat"] = round(proj[0], 6)
            det["est_lon"] = round(proj[1], 6)

    encoded_img = base64.b64encode(cv_result.pop("image_bytes")).decode("ascii")
    cv_result["annotated_image_data_url"] = f"data:image/png;base64,{encoded_img}"
    return JSONResponse(cv_result)


async def api_export_geojson(request: Request) -> Response:
    q = request.query_params
    params = {
        "scenario_id": q.get("scenario_id", "cyclone_puri"),
        "blocked_edge_ids": list(_parse_blocked_edges(q.get("blocked"))),
        "gnss_bias_east_m": float(q.get("gnss_east", 0.0)),
        "gnss_bias_north_m": float(q.get("gnss_north", 0.0)),
        "pitch_bias_deg": float(q.get("pitch_bias", 0.0)),
        "yaw_bias_deg": float(q.get("yaw_bias", 0.0)),
        "altitude_agl_m": float(q["altitude"]) if "altitude" in q else None,
    }
    result = _run_from_params(params)
    payload = detections_to_geojson(result)
    return Response(
        content=payload,
        media_type="application/geo+json",
        headers={"Content-Disposition": f'attachment; filename="resq_ai_{params["scenario_id"]}.geojson"'},
    )


async def api_export_csv(request: Request) -> Response:
    q = request.query_params
    params = {
        "scenario_id": q.get("scenario_id", "cyclone_puri"),
        "blocked_edge_ids": list(_parse_blocked_edges(q.get("blocked"))),
        "gnss_bias_east_m": float(q.get("gnss_east", 0.0)),
        "gnss_bias_north_m": float(q.get("gnss_north", 0.0)),
        "pitch_bias_deg": float(q.get("pitch_bias", 0.0)),
        "yaw_bias_deg": float(q.get("yaw_bias", 0.0)),
        "altitude_agl_m": float(q["altitude"]) if "altitude" in q else None,
    }
    result = _run_from_params(params)
    payload = detections_to_csv(result)
    return Response(
        content=payload,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="resq_ai_{params["scenario_id"]}.csv"'},
    )


routes = [
    Route("/api/health", api_health, methods=["GET"]),
    Route("/api/scenarios", api_scenarios, methods=["GET"]),
    Route("/api/assess", api_assess, methods=["GET", "POST"]),
    Route("/api/uav-frame/{scenario_id}", api_uav_frame, methods=["GET"]),
    Route("/api/satellite/{scenario_id}", api_satellite_layer, methods=["GET"]),
    Route("/api/analyze-upload", api_analyze_upload, methods=["POST"]),
    Route("/api/export/geojson", api_export_geojson, methods=["GET"]),
    Route("/api/export/csv", api_export_csv, methods=["GET"]),
    Mount("/", app=StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend"),
]

app = Starlette(debug=False, routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
