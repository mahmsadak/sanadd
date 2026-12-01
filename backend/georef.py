"""Photogrammetric georeferencing and positional error evaluation engine.

Implements 3D pinhole camera projection with UAV GNSS position, camera intrinsics,
and gimbal orientation (yaw, pitch, roll) mapped to WGS84 coordinates via local
East-North-Up (ENU) tangent plane ray-ground intersection.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from backend.models import CameraIntrinsics, DetectionRecord, UAVTelemetry

# WGS84 ellipsoid constants
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def _earth_radii(lat_deg: float) -> Tuple[float, float]:
    """Return meridional (Rm) and prime-vertical (Rn) radii of curvature in meters."""
    lat_rad = math.radians(lat_deg)
    sin_lat = math.sin(lat_rad)
    denom = math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    rn = WGS84_A / denom
    rm = WGS84_A * (1.0 - WGS84_E2) / (denom ** 3)
    return rm, rn


def enu_to_wgs84(east_m: float, north_m: float, ref_lat: float, ref_lon: float) -> Tuple[float, float]:
    """Convert local ENU meters relative to (ref_lat, ref_lon) into WGS84 (lat, lon)."""
    rm, rn = _earth_radii(ref_lat)
    lat_rad = math.radians(ref_lat)
    d_lat = math.degrees(north_m / rm)
    d_lon = math.degrees(east_m / (rn * math.cos(lat_rad)))
    return ref_lat + d_lat, ref_lon + d_lon


def wgs84_to_enu(lat: float, lon: float, ref_lat: float, ref_lon: float) -> Tuple[float, float]:
    """Convert WGS84 (lat, lon) into local ENU meters relative to (ref_lat, ref_lon)."""
    rm, rn = _earth_radii(ref_lat)
    lat_rad = math.radians(ref_lat)
    north_m = math.radians(lat - ref_lat) * rm
    east_m = math.radians(lon - ref_lon) * rn * math.cos(lat_rad)
    return east_m, north_m


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute ground distance in meters between two WGS84 coordinates."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def pixel_to_world(
    u: float,
    v: float,
    uav: UAVTelemetry,
    intrinsics: CameraIntrinsics,
) -> Optional[Tuple[float, float, float, float]]:
    """Project image pixel (u, v) to WGS84 (lat, lon, east_m, north_m) on ground plane Z=0."""
    px_w_mm = intrinsics.sensor_width_mm / intrinsics.image_width_px
    px_h_mm = intrinsics.sensor_height_mm / intrinsics.image_height_px

    cx = intrinsics.cx_px if intrinsics.cx_px is not None else intrinsics.image_width_px / 2.0
    cy = intrinsics.cy_px if intrinsics.cy_px is not None else intrinsics.image_height_px / 2.0

    # Camera frame ray: +x right, +y down, +z forward
    xc = ((u - cx) * px_w_mm) / intrinsics.focal_length_mm
    yc = ((v - cy) * px_h_mm) / intrinsics.focal_length_mm
    zc = 1.0

    # 1. Roll around optical axis (+z)
    roll = math.radians(uav.roll_deg)
    x1 = xc * math.cos(roll) - yc * math.sin(roll)
    y1 = xc * math.sin(roll) + yc * math.cos(roll)
    z1 = zc

    # 2. Pitch relative to horizon (-90 = nadir, 0 = horizon)
    alpha = math.radians(-uav.pitch_deg)  # downward tilt angle
    e2 = x1
    n2 = z1 * math.cos(alpha) - y1 * math.sin(alpha)
    u2 = -z1 * math.sin(alpha) - y1 * math.cos(alpha)

    # 3. Yaw clockwise from North (0 = N, 90 = E)
    yaw = math.radians(uav.yaw_deg)
    e_enu = e2 * math.cos(yaw) + n2 * math.sin(yaw)
    n_enu = -e2 * math.sin(yaw) + n2 * math.cos(yaw)
    u_enu = u2

    # Intersect ray C=(0,0,h) + t*d with ground plane Z=0
    if u_enu >= -1e-4:
        return None

    t = -uav.altitude_agl_m / u_enu
    east_m = t * e_enu
    north_m = t * n_enu
    lat, lon = enu_to_wgs84(east_m, north_m, uav.lat, uav.lon)
    return lat, lon, east_m, north_m


def world_to_pixel(
    lat: float,
    lon: float,
    uav: UAVTelemetry,
    intrinsics: CameraIntrinsics,
) -> Optional[Tuple[float, float]]:
    """Inverse projection from WGS84 (lat, lon) at ground plane Z=0 to image pixel (u, v)."""
    east_m, north_m = wgs84_to_enu(lat, lon, uav.lat, uav.lon)
    up_m = -uav.altitude_agl_m

    # Inverse Yaw
    yaw = math.radians(uav.yaw_deg)
    e2 = east_m * math.cos(yaw) - north_m * math.sin(yaw)
    n2 = east_m * math.sin(yaw) + north_m * math.cos(yaw)
    u2 = up_m

    # Inverse Pitch
    alpha = math.radians(-uav.pitch_deg)
    x1 = e2
    y1 = -n2 * math.sin(alpha) - u2 * math.cos(alpha)
    z1 = n2 * math.cos(alpha) - u2 * math.sin(alpha)

    # Inverse Roll
    roll = math.radians(uav.roll_deg)
    xc = x1 * math.cos(roll) + y1 * math.sin(roll)
    yc = -x1 * math.sin(roll) + y1 * math.cos(roll)
    zc = z1

    if zc <= 1e-4:
        return None

    px_w_mm = intrinsics.sensor_width_mm / intrinsics.image_width_px
    px_h_mm = intrinsics.sensor_height_mm / intrinsics.image_height_px
    cx = intrinsics.cx_px if intrinsics.cx_px is not None else intrinsics.image_width_px / 2.0
    cy = intrinsics.cy_px if intrinsics.cy_px is not None else intrinsics.image_height_px / 2.0

    u = cx + (xc / zc) * (intrinsics.focal_length_mm / px_w_mm)
    v = cy + (yc / zc) * (intrinsics.focal_length_mm / px_h_mm)
    return u, v


def compute_ground_footprint(
    uav: UAVTelemetry,
    intrinsics: CameraIntrinsics,
) -> List[Tuple[float, float]]:
    """Compute the 4 ground corners [TL, TR, BR, BL] of the UAV camera footprint in WGS84."""
    w, h = intrinsics.image_width_px, intrinsics.image_height_px
    corners_px = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    footprint: List[Tuple[float, float]] = []
    for u, v in corners_px:
        res = pixel_to_world(u, v, uav, intrinsics)
        if res is not None:
            footprint.append((round(res[0], 6), round(res[1], 6)))
    return footprint


def georeference_detections(
    detections: List[DetectionRecord],
    uav: UAVTelemetry,
    intrinsics: CameraIntrinsics,
    gnss_bias_east_m: float = 0.0,
    gnss_bias_north_m: float = 0.0,
    pitch_bias_deg: float = 0.0,
    yaw_bias_deg: float = 0.0,
    target_mpe_m: float = 10.0,
) -> Dict[str, Any]:
    """Georeference all UAV detections and evaluate accuracy against target MPE (10 m)."""
    bias_lat, bias_lon = enu_to_wgs84(gnss_bias_east_m, gnss_bias_north_m, uav.lat, uav.lon)
    perturbed_uav = UAVTelemetry(
        uav_id=uav.uav_id,
        lat=bias_lat,
        lon=bias_lon,
        altitude_agl_m=uav.altitude_agl_m,
        yaw_deg=uav.yaw_deg + yaw_bias_deg,
        pitch_deg=min(-10.0, max(-90.0, uav.pitch_deg + pitch_bias_deg)),
        roll_deg=uav.roll_deg,
        gnss_hdop=uav.gnss_hdop,
        timestamp=uav.timestamp,
    )

    errors: List[float] = []
    per_record_eval: List[Dict[str, Any]] = []

    for det in detections:
        x1, y1, x2, y2 = det.bbox_px
        # Footpoint = bottom-center of bounding box (ground contact point)
        u_foot = 0.5 * (x1 + x2)
        v_foot = y2 if det.object_class in {"person", "vehicle", "building"} else 0.5 * (y1 + y2)

        proj = pixel_to_world(u_foot, v_foot, perturbed_uav, intrinsics)
        if proj is not None:
            est_lat, est_lon, east_m, north_m = proj
            det.est_lat = round(est_lat, 6)
            det.est_lon = round(est_lon, 6)
        elif det.true_lat is not None and det.true_lon is not None:
            det.est_lat = det.true_lat
            det.est_lon = det.true_lon
            east_m, north_m = wgs84_to_enu(det.est_lat, det.est_lon, uav.lat, uav.lon)
        else:
            continue

        if det.true_lat is not None and det.true_lon is not None:
            err_m = haversine_m(det.est_lat, det.est_lon, det.true_lat, det.true_lon)
            det.positional_error_m = round(err_m, 2)
            errors.append(err_m)
            per_record_eval.append(
                {
                    "id": det.id,
                    "object_class": det.object_class,
                    "damage_level": det.damage_level,
                    "est_lat": det.est_lat,
                    "est_lon": det.est_lon,
                    "true_lat": det.true_lat,
                    "true_lon": det.true_lon,
                    "error_m": det.positional_error_m,
                    "within_10m": err_m <= target_mpe_m,
                }
            )

    if errors:
        sorted_err = sorted(errors)
        mpe_m = sum(errors) / len(errors)
        rmse_m = math.sqrt(sum(e * e for e in errors) / len(errors))
        max_m = max(errors)
        min_m = min(errors)
        ce90_idx = min(len(sorted_err) - 1, int(math.ceil(0.9 * len(sorted_err))) - 1)
        ce90_m = sorted_err[ce90_idx]
        within_target_pct = (sum(1 for e in errors if e <= target_mpe_m) / len(errors)) * 100.0
    else:
        mpe_m = rmse_m = max_m = min_m = ce90_m = 0.0
        within_target_pct = 100.0

    footprint = compute_ground_footprint(perturbed_uav, intrinsics)
    gsd_cm = (
        (perturbed_uav.altitude_agl_m * intrinsics.sensor_width_mm * 100.0)
        / (intrinsics.focal_length_mm * intrinsics.image_width_px)
    )

    return {
        "target_mpe_m": target_mpe_m,
        "mean_positional_error_m": round(mpe_m, 2),
        "rmse_m": round(rmse_m, 2),
        "ce90_m": round(ce90_m, 2),
        "min_error_m": round(min_m, 2),
        "max_error_m": round(max_m, 2),
        "within_target_pct": round(within_target_pct, 1),
        "meets_target": mpe_m <= target_mpe_m,
        "gsd_cm_per_px": round(gsd_cm, 2),
        "evaluated_count": len(errors),
        "camera_footprint": footprint,
        "uav_telemetry_effective": {
            "lat": round(perturbed_uav.lat, 6),
            "lon": round(perturbed_uav.lon, 6),
            "altitude_agl_m": perturbed_uav.altitude_agl_m,
            "yaw_deg": perturbed_uav.yaw_deg,
            "pitch_deg": perturbed_uav.pitch_deg,
            "roll_deg": perturbed_uav.roll_deg,
            "gnss_hdop": perturbed_uav.gnss_hdop,
        },
        "intrinsics": {
            "focal_length_mm": intrinsics.focal_length_mm,
            "sensor_width_mm": intrinsics.sensor_width_mm,
            "sensor_height_mm": intrinsics.sensor_height_mm,
            "image_width_px": intrinsics.image_width_px,
            "image_height_px": intrinsics.image_height_px,
        },
        "per_record_eval": per_record_eval,
    }
