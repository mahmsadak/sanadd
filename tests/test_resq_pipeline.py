"""Automated test suite for RESQ AI pipeline, georeferencing, routing, agents, and API."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import unittest
from typing import Dict, List, Tuple

from PIL import Image

from backend.agents import run_agentic_pipeline
from backend.app import app
from backend.datasets import list_scenarios, load_scenario
from backend.exporters import detections_to_csv, detections_to_geojson
from backend.georef import georeference_detections, haversine_m, pixel_to_world, world_to_pixel
from backend.spatial import shortest_accessible_route
from backend.vision import analyze_uploaded_image, render_satellite_layer, render_uav_annotated_frame


async def _call_asgi(
    method: str,
    path: str,
    query_string: str = "",
    body: bytes = b"",
    headers: Dict[str, str] | None = None,
) -> Tuple[int, Dict[str, str], bytes]:
    raw_headers: List[Tuple[bytes, bytes]] = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string.encode("ascii"),
        "headers": raw_headers,
        "server": ("127.0.0.1", 8000),
        "client": ("127.0.0.1", 50000),
    }
    sent_body = False
    resp_status = 500
    resp_headers: Dict[str, str] = {}
    resp_chunks: List[bytes] = []

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal resp_status, resp_headers
        if message["type"] == "http.response.start":
            resp_status = message["status"]
            resp_headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            resp_chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return resp_status, resp_headers, b"".join(resp_chunks)


def call_api(method: str, path: str, query_string: str = "", body: bytes = b"", headers: Dict[str, str] | None = None):
    return asyncio.run(_call_asgi(method, path, query_string=query_string, body=body, headers=headers))


class TestResqPipeline(unittest.TestCase):
    def test_photogrammetry_roundtrip_accuracy(self) -> None:
        scenario = load_scenario("cyclone_puri")
        uav = scenario["uav"]
        intr = scenario["intrinsics"]
        px = world_to_pixel(uav.lat + 0.0007, uav.lon + 0.0005, uav, intr)
        self.assertIsNotNone(px)
        world = pixel_to_world(px[0], px[1], uav, intr)
        self.assertIsNotNone(world)
        err = haversine_m(uav.lat + 0.0007, uav.lon + 0.0005, world[0], world[1])
        self.assertLess(err, 0.05)

    def test_georeferencing_meets_10m_target_and_reacts_to_bias(self) -> None:
        for sc in list_scenarios():
            scenario = load_scenario(sc["id"])
            uav_dets = [d for d in scenario["detections"] if d.source_sensor == "UAV-RGB"]
            nominal = georeference_detections(uav_dets, scenario["uav"], scenario["intrinsics"])
            self.assertTrue(nominal["meets_target"], f"{sc['id']} MPE={nominal['mean_positional_error_m']}")
            self.assertLessEqual(nominal["mean_positional_error_m"], 10.0)

        cyclone = load_scenario("cyclone_puri")
        uav_dets = [d for d in cyclone["detections"] if d.source_sensor == "UAV-RGB"]
        biased = georeference_detections(
            uav_dets, cyclone["uav"], cyclone["intrinsics"], gnss_bias_east_m=14.0
        )
        self.assertFalse(biased["meets_target"])
        self.assertGreater(biased["mean_positional_error_m"], 10.0)

    def test_five_agents_and_dynamic_road_blockage(self) -> None:
        scenario = load_scenario("cyclone_puri")
        res = run_agentic_pipeline(scenario)
        self.assertEqual(len(res["agents"]), 5)
        self.assertEqual(len(res["agent_messages"]), 5)
        self.assertGreaterEqual(len(res["ranked_sectors"]), 4)
        self.assertGreaterEqual(len(res["dispatch_plan"]), 3)

        scenario2 = load_scenario("cyclone_puri")
        route_open = shortest_accessible_route("N-BASE", "N-SECA", scenario2["nodes"], scenario2["edges"])
        self.assertTrue(route_open["reachable"])

        route_cut = shortest_accessible_route(
            "N-BASE", "N-SECA", scenario2["nodes"], scenario2["edges"], blocked_edge_ids={"E-7"}
        )
        self.assertFalse(route_cut["reachable"])
        self.assertEqual(route_cut["mode"], "air_or_amphibious_fallback")

    def test_vision_and_exporters(self) -> None:
        scenario = load_scenario("landslide_chamoli")
        frame_jpg = render_uav_annotated_frame(scenario, frame_idx=3)
        self.assertGreater(len(frame_jpg), 5000)

        sar_png = render_satellite_layer(scenario, layer="sar")
        self.assertGreater(len(sar_png), 5000)

        post_img = Image.new("RGB", (320, 240), (35, 95, 165))
        pre_img = Image.new("RGB", (320, 240), (70, 120, 75))
        b_post, b_pre = io.BytesIO(), io.BytesIO()
        post_img.save(b_post, format="PNG")
        pre_img.save(b_pre, format="PNG")

        cv_out = analyze_uploaded_image(b_post.getvalue(), pre_image_bytes=b_pre.getvalue())
        self.assertGreater(cv_out["summary"]["total_detections"], 0)
        self.assertTrue(cv_out["summary"]["multi_temporal_diff_used"])

        res = run_agentic_pipeline(scenario)
        gj = json.loads(detections_to_geojson(res))
        self.assertEqual(gj["type"], "FeatureCollection")
        self.assertGreater(len(gj["features"]), 5)

        csv_text = detections_to_csv(res)
        rows = list(csv.reader(io.StringIO(csv_text)))
        self.assertEqual(rows[0][0], "id")
        self.assertGreater(len(rows), 5)

    def test_api_endpoints(self) -> None:
        st, _, body = call_api("GET", "/api/health")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body)["agents"], 5)

        st, _, html = call_api("GET", "/")
        self.assertEqual(st, 200)
        self.assertIn(b"RESQ AI", html)

        st, _, sc_body = call_api("GET", "/api/scenarios")
        self.assertEqual(st, 200)
        self.assertEqual(len(json.loads(sc_body)["scenarios"]), 3)

        payload = json.dumps({"scenario_id": "quake_bhuj"}).encode("utf-8")
        st, _, assess_body = call_api(
            "POST",
            "/api/assess",
            body=payload,
            headers={"content-type": "application/json", "content-length": str(len(payload))},
        )
        self.assertEqual(st, 200)
        data = json.loads(assess_body)
        self.assertEqual(len(data["agents"]), 5)
        self.assertTrue(data["georeferencing"]["meets_target"])

        st, _, jpg = call_api("GET", "/api/uav-frame/quake_bhuj", query_string="frame=2")
        self.assertEqual(st, 200)
        self.assertGreater(len(jpg), 5000)

        st, _, png = call_api("GET", "/api/satellite/quake_bhuj", query_string="layer=sar")
        self.assertEqual(st, 200)
        self.assertGreater(len(png), 5000)

        st, _, gj_raw = call_api("GET", "/api/export/geojson", query_string="scenario_id=quake_bhuj")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(gj_raw)["type"], "FeatureCollection")

        st, _, csv_raw = call_api("GET", "/api/export/csv", query_string="scenario_id=quake_bhuj")
        self.assertEqual(st, 200)
        self.assertIn(b"object_class", csv_raw)

        # Multipart upload endpoint test
        img = Image.new("RGB", (200, 150), (30, 80, 150))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        boundary = "----ResqBoundary123"
        mp_body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="scenario_id"\r\n\r\n'
            "cyclone_puri\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="image"; filename="drone.png"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode("utf-8") + buf.getvalue() + f"\r\n--{boundary}--\r\n".encode("utf-8")
        st, _, up_body = call_api(
            "POST",
            "/api/analyze-upload",
            body=mp_body,
            headers={
                "content-type": f"multipart/form-data; boundary={boundary}",
                "content-length": str(len(mp_body)),
            },
        )
        self.assertEqual(st, 200)
        self.assertIn("annotated_image_data_url", json.loads(up_body))


if __name__ == "__main__":
    unittest.main()
