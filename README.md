# RESQ AI — Agentic AI-Powered Disaster Assessment & Emergency Response

Built for the **PROMPTWARS × TECHSPARK** Disaster Response Challenge and aligned with **ISRO's Disaster Management Support Programme (DMSP)**.

## Key Capabilities

1. **Multimodal, Multisource & Multi-Temporal Data Fusion**
   - Combines UAV aerial imagery/video streams, high-resolution optical satellite imagery (Cartosat-3), cloud-penetrating C-Band SAR (EOS-04 / RISAT-1A), Hyperspectral VNIR-SWIR indices, road networks, population exposure, critical facilities, and response inventories.
   - Includes 3 realistic ISRO DMSP disaster scenarios (`cyclone_puri`, `landslide_chamoli`, `quake_bhuj`) plus custom image upload inference.
2. **Computer Vision Object & Damage Detection (`backend/vision.py`)**
   - Detects `person`, `vehicle`, `building`, `road`, `bridge`, `flood_zone`, and `landslide` targets with severity grading (`critical_risk`, `destroyed`, `major`, `minor`, `intact`).
   - Supports real NumPy/Pillow image segmentation & optional pre/post multi-temporal change differencing on uploaded images.
   - Generates annotated 24-frame UAV streams with GNSS/gimbal HUD and Edge-GPU (Jetson Orin NX / TensorRT FP16) throughput telemetry.
3. **Photogrammetric Georeferencing & 10m MPE Evaluation (`backend/georef.py`)**
   - Projects bounding-box ground footpoints through calibrated camera intrinsics, gimbal yaw/pitch/roll, and UAV GNSS coordinates into WGS84 via local ENU ray-ground intersection.
   - Evaluates Mean Positional Error (MPE), RMSE, CE90, and Ground Sample Distance (GSD) against the **10.0 m target**.
4. **Geospatial Network Reasoning (`backend/spatial.py`)**
   - Evaluates passable, congested, partially blocked, flooded, and collapsed road links via weighted Dijkstra routing, hospital proximity checks, and aerial/boat fallback corridors.
5. **Five Specialized AI Agents (`backend/agents.py`)**
   - **Image Interpretation Agent**
   - **Damage Analysis Agent**
   - **Spatial Reasoning Agent**
   - **Prioritisation Agent**
   - **Emergency Response Planning Agent**
6. **Interactive Tactical Web Platform & Exports (`frontend/`, `backend/exporters.py`)**
   - Offline-ready Tactical GIS Vector Map + Online Satellite Map (Leaflet), UAV Video Player, Georeferencing Calibration Lab, 5-Agent Message Bus Console, Dynamic Road-Blockage Simulator, and **GeoJSON / CSV** exports.

## Running Locally

```bash
python run.py
```

Open `http://127.0.0.1:8000` in your browser.

## Running Tests

```bash
python -m unittest discover -s tests -v
```
