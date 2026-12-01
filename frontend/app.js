/**
 * RESQ AI — Frontend Tactical Command Controller
 */

const state = {
  scenarios: [],
  scenarioId: "cyclone_puri",
  data: null,
  mapMode: "vector", // "vector" | "leaflet"
  leafletMap: null,
  leafletLayerGroup: null,
  blockedEdges: new Set(),
  calib: {
    altitude: null,
    gnssEast: 0,
    gnssNorth: 0,
    pitchBias: 0,
    yawBias: 0,
  },
  uavFrame: 0,
  uavPlaying: false,
  uavTimer: null,
  satLayer: "post",
  mapView: { zoom: 1.0, panX: 0, panY: 0, dragging: false, lastX: 0, lastY: 0 },
  hitTargets: [],
  routeAnimOffset: 0,
};

const $ = (id) => document.getElementById(id);

function buildAssessQuery() {
  const params = new URLSearchParams();
  params.set("scenario_id", state.scenarioId);
  if (state.blockedEdges.size > 0) {
    params.set("blocked", Array.from(state.blockedEdges).join(","));
  }
  if (state.calib.altitude !== null) params.set("altitude", state.calib.altitude);
  params.set("gnss_east", state.calib.gnssEast);
  params.set("gnss_north", state.calib.gnssNorth);
  params.set("pitch_bias", state.calib.pitchBias);
  params.set("yaw_bias", state.calib.yawBias);
  return params.toString();
}

async function fetchScenarios() {
  const res = await fetch("/api/scenarios");
  const json = await res.json();
  state.scenarios = json.scenarios || [];
  const sel = $("scenarioSelect");
  sel.innerHTML = "";
  for (const sc of state.scenarios) {
    const opt = document.createElement("option");
    opt.value = sc.id;
    opt.textContent = `${sc.title} — ${sc.region}`;
    sel.appendChild(opt);
  }
  sel.value = state.scenarioId;
}

async function runAssessment(resetCalibFromScenario = false) {
  const btn = $("btnRunAgents");
  btn.textContent = "Running Agents...";
  btn.disabled = true;

  try {
    const payload = {
      scenario_id: state.scenarioId,
      blocked_edge_ids: Array.from(state.blockedEdges),
      gnss_bias_east_m: state.calib.gnssEast,
      gnss_bias_north_m: state.calib.gnssNorth,
      pitch_bias_deg: state.calib.pitchBias,
      yaw_bias_deg: state.calib.yawBias,
    };
    if (!resetCalibFromScenario && state.calib.altitude !== null) {
      payload.altitude_agl_m = state.calib.altitude;
    }

    const res = await fetch("/api/assess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.data = await res.json();

    if (resetCalibFromScenario) {
      const alt = state.data.georeferencing.uav_telemetry_effective.altitude_agl_m;
      state.calib.altitude = alt;
      $("sldAlt").value = alt;
      $("valAlt").textContent = `${alt} m`;
    }

    renderAll();
  } finally {
    btn.textContent = "Run 5-Agent Pipeline";
    btn.disabled = false;
  }
}

function renderAll() {
  if (!state.data) return;
  renderKpis();
  renderOverviewLists();
  renderTacticalMap();
  if (state.mapMode === "leaflet") renderLeafletMap();
  renderVisionTab();
  renderGeorefLab();
  renderAgentsTab();
  renderPlanningTab();
}

function renderKpis() {
  const d = state.data;
  const g = d.georeferencing;
  $("kpiMpe").textContent = `${g.mean_positional_error_m.toFixed(2)} m`;
  const mpeBadge = $("kpiMpeBadge");
  mpeBadge.textContent = g.meets_target ? "PASS <= 10m" : "EXCEEDS 10m";
  mpeBadge.className = `pill ${g.meets_target ? "pill-pass" : "pill-crit"}`;
  $("kpiMpeSub").textContent = `RMSE ${g.rmse_m} m | CE90 ${g.ce90_m} m | GSD ${g.gsd_cm_per_px} cm/px`;

  const criticalCount = d.detections.filter(
    (x) => x.object_class === "person" || x.damage_level === "critical_risk" || x.damage_level === "destroyed"
  ).length;
  const personsCount = d.detections.filter((x) => x.object_class === "person").length;
  $("kpiCritical").textContent = `${criticalCount}`;
  $("kpiCriticalSub").textContent = `${personsCount} human life-risk targets | ${d.detections.length} total`;

  const passable = d.edges.filter((e) => e.effective_passable).length;
  const severed = d.edges.length - passable;
  $("kpiRoads").textContent = `${passable}/${d.edges.length} Open`;
  const rb = $("kpiRoadsBadge");
  rb.textContent = severed > 0 ? `${severed} SEVERED` : "ALL OPEN";
  rb.className = `pill ${severed > 0 ? "pill-warn" : "pill-pass"}`;
  $("kpiRoadsSub").textContent = `${d.ranked_sectors.filter((s) => !s.reachable_by_road).length} sector(s) road-isolated`;

  const missions = d.dispatch_plan;
  const avgEta = missions.length
    ? (missions.reduce((a, b) => a + b.eta_min, 0) / missions.length).toFixed(1)
    : "0.0";
  $("kpiMissions").textContent = `${missions.length} Active`;
  $("kpiEtaBadge").textContent = `AVG ${avgEta}m ETA`;
  $("kpiMissionsSub").textContent = `Pipeline completed in ${d.pipeline_ms} ms`;
  $("pipelineTimingBadge").textContent = `5 Agents • ${d.pipeline_ms} ms`;
}

function tierPillClass(tier) {
  if (tier === "CRITICAL") return "pill-crit";
  if (tier === "HIGH" || tier === "ELEVATED") return "pill-warn";
  return "pill-cyan";
}

function renderOverviewLists() {
  const d = state.data;

  $("overviewSectorList").innerHTML = d.ranked_sectors
    .map(
      (s) => `
      <div class="item-card">
        <div class="item-card-top">
          <span class="item-title">#${s.rank} ${s.sector_name}</span>
          <span class="pill ${tierPillClass(s.priority_tier)}">${s.priority_tier} ${s.priority_score}</span>
        </div>
        <div class="item-meta">${s.rationale}</div>
      </div>`
    )
    .join("");

  $("overviewDispatchList").innerHTML = d.dispatch_plan
    .slice(0, 4)
    .map(
      (m) => `
      <div class="item-card">
        <div class="item-card-top">
          <span class="item-title">${m.mission_id}: ${m.units_deployed}x ${m.resource_name}</span>
          <span class="pill pill-cyan">${m.eta_min} min</span>
        </div>
        <div class="item-meta">${m.origin_name} &rarr; ${m.sector_id} (${m.effective_mode.replaceAll("_", " ")})</div>
      </div>`
    )
    .join("");

  $("overviewAgentsStrip").innerHTML = d.agents
    .map(
      (a, idx) => `
      <div class="agent-mini-card">
        <h3>Agent ${idx + 1}: ${a.agent_name.replace(" Agent", "")}</h3>
        <p>${a.headline}</p>
      </div>`
    )
    .join("");
}

/* =========================================================================
   TACTICAL GIS VECTOR CANVAS MAP (100% OFFLINE-RELIABLE) + LEAFLET ONLINE
   ========================================================================= */
function getGeoBounds() {
  const d = state.data;
  const lats = [];
  const lons = [];
  for (const n of d.nodes) { lats.push(n.lat); lons.push(n.lon); }
  for (const s of d.ranked_sectors) { lats.push(s.center_lat); lons.push(s.center_lon); }
  for (const det of d.detections) {
    if (det.est_lat != null) { lats.push(det.est_lat); lons.push(det.est_lon); }
  }
  const minLat = Math.min(...lats) - 0.004;
  const maxLat = Math.max(...lats) + 0.004;
  const minLon = Math.min(...lons) - 0.004;
  const maxLon = Math.max(...lons) + 0.004;
  return { minLat, maxLat, minLon, maxLon };
}

function renderTacticalMap() {
  if (!state.data) return;
  const canvas = $("tacticalMapCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const d = state.data;
  const bounds = getGeoBounds();

  const cosLat = Math.cos(((bounds.minLat + bounds.maxLat) / 2) * (Math.PI / 180));
  const spanLon = (bounds.maxLon - bounds.minLon) * cosLat;
  const spanLat = bounds.maxLat - bounds.minLat;
  const pad = 42;
  const baseScale = Math.min((W - pad * 2) / spanLon, (H - pad * 2) / spanLat);
  const scale = baseScale * state.mapView.zoom;

  const midLon = (bounds.minLon + bounds.maxLon) / 2;
  const midLat = (bounds.minLat + bounds.maxLat) / 2;

  const project = (lat, lon) => {
    const x = W / 2 + state.mapView.panX + (lon - midLon) * cosLat * scale;
    const y = H / 2 + state.mapView.panY - (lat - midLat) * scale;
    return [x, y];
  };

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#060b14";
  ctx.fillRect(0, 0, W, H);

  // Graticule grid
  ctx.strokeStyle = "rgba(56, 189, 248, 0.09)";
  ctx.lineWidth = 1;
  ctx.font = "10px monospace";
  ctx.fillStyle = "rgba(141, 162, 192, 0.6)";
  for (let i = 0; i <= 6; i++) {
    const lat = bounds.minLat + (spanLat * i) / 6;
    const [, gy] = project(lat, midLon);
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke();
    ctx.fillText(`${lat.toFixed(4)}°N`, 6, gy - 3);

    const lon = bounds.minLon + ((bounds.maxLon - bounds.minLon) * i) / 6;
    const [gx] = project(midLat, lon);
    ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke();
    ctx.fillText(`${lon.toFixed(4)}°E`, gx + 3, H - 6);
  }

  state.hitTargets = [];

  // 1. Priority Sectors
  if ($("lyrSectors").checked) {
    for (const s of d.ranked_sectors) {
      const [sx, sy] = project(s.center_lat, s.center_lon);
      const rPx = Math.max(26, 44 * state.mapView.zoom);
      const col = s.priority_tier === "CRITICAL" ? "255, 71, 87" : s.priority_tier === "HIGH" ? "245, 158, 11" : "56, 189, 248";
      ctx.fillStyle = `rgba(${col}, 0.14)`;
      ctx.strokeStyle = `rgba(${col}, 0.72)`;
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(sx, sy, rPx, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#e6f1ff";
      ctx.font = "bold 11px sans-serif";
      ctx.fillText(`#${s.rank} ${s.sector_id} (${s.priority_score})`, sx - 36, sy - rPx - 5);
    }
  }

  // 2. UAV Camera Footprint Polygon
  const fp = d.georeferencing.camera_footprint;
  if ($("lyrFootprint").checked && fp && fp.length >= 3) {
    ctx.save();
    ctx.fillStyle = "rgba(0, 229, 255, 0.10)";
    ctx.strokeStyle = "#00e5ff";
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    fp.forEach(([lat, lon], idx) => {
      const [x, y] = project(lat, lon);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // 3. Road Network Edges
  const nodeMap = Object.fromEntries(d.nodes.map((n) => [n.id, n]));
  if ($("lyrRoads").checked) {
    for (const e of d.edges) {
      const a = nodeMap[e.source];
      const b = nodeMap[e.target];
      if (!a || !b) continue;
      const [ax, ay] = project(a.lat, a.lon);
      const [bx, by] = project(b.lat, b.lon);

      ctx.save();
      if (!e.effective_passable) {
        ctx.strokeStyle = "#ff4757";
        ctx.setLineDash([6, 4]);
        ctx.lineWidth = 2.6;
      } else if (e.status === "partially_blocked" || e.status === "congested") {
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2.6;
      } else {
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2.4;
      }
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      ctx.restore();

      // Road label midpoint
      const mx = (ax + bx) / 2;
      const my = (ay + by) / 2;
      state.hitTargets.push({
        x: mx, y: my, r: 10,
        title: `${e.name} (${e.effective_passable ? e.status : "SEVERED"})`,
        body: `${e.distance_km} km | ${e.hazard_note || "Nominal surface"}`,
      });
    }
  }

  // 4. Active Dispatch Routes
  if ($("lyrRoutes").checked) {
    for (const m of d.dispatch_plan) {
      const coords = m.route?.path_coords || [];
      if (coords.length < 2) continue;
      ctx.save();
      ctx.strokeStyle = m.effective_mode === "ground" ? "#2ed573" : "#c084fc";
      ctx.lineWidth = 3.2;
      ctx.setLineDash([8, 6]);
      ctx.lineDashOffset = -state.routeAnimOffset;
      ctx.beginPath();
      coords.forEach(([lat, lon], idx) => {
        const [x, y] = project(lat, lon);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }
  }

  // 5. Critical Facilities & Staging Bases
  for (const fac of d.facilities) {
    const [fx, fy] = project(fac.lat, fac.lon);
    ctx.fillStyle = fac.facility_type === "hospital" ? "#2ed573" : fac.facility_type === "helipad" ? "#00e5ff" : "#f59e0b";
    ctx.strokeStyle = "#070b14";
    ctx.lineWidth = 2;
    ctx.fillRect(fx - 6, fy - 6, 12, 12);
    ctx.strokeRect(fx - 6, fy - 6, 12, 12);
    ctx.fillStyle = "#cfe3ff";
    ctx.font = "11px sans-serif";
    ctx.fillText(fac.name, fx + 9, fy + 4);
    state.hitTargets.push({
      x: fx, y: fy, r: 10,
      title: `${fac.name} [${fac.facility_type.toUpperCase()}]`,
      body: `Status: ${fac.status} | Capacity: ${fac.capacity}`,
    });
  }

  // 6. Georeferenced Detections
  if ($("lyrDetections").checked) {
    const classCol = {
      person: "#ff4757",
      building: "#f59e0b",
      vehicle: "#2ed573",
      road: "#ff6348",
      bridge: "#ffc312",
      flood_zone: "#38bdf8",
      landslide: "#d68910",
    };
    for (const det of d.detections) {
      const lat = det.est_lat ?? det.true_lat;
      const lon = det.est_lon ?? det.true_lon;
      if (lat == null || lon == null) continue;
      const [dx, dy] = project(lat, lon);
      ctx.fillStyle = classCol[det.object_class] || "#00e5ff";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(dx, dy, det.object_class === "person" ? 5.5 : 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      state.hitTargets.push({
        x: dx, y: dy, r: 9,
        title: `${det.id} • ${det.object_class.toUpperCase()} (${det.damage_level})`,
        body: `${det.description}<br>Sensor: ${det.source_sensor} | Lat: ${lat.toFixed(5)}, Lon: ${lon.toFixed(5)} | Err: ${det.positional_error_m ?? "-"} m`,
      });
    }
  }

  // UAV marker
  const uav = d.georeferencing.uav_telemetry_effective;
  const [ux, uy] = project(uav.lat, uav.lon);
  ctx.fillStyle = "#00e5ff";
  ctx.beginPath();
  ctx.moveTo(ux, uy - 8); ctx.lineTo(ux + 7, uy + 6); ctx.lineTo(ux - 7, uy + 6); ctx.closePath();
  ctx.fill();
  state.hitTargets.push({
    x: ux, y: uy, r: 10,
    title: `UAV Position (${uav.altitude_agl_m}m AGL)`,
    body: `Lat ${uav.lat.toFixed(5)}, Lon ${uav.lon.toFixed(5)} | Yaw ${uav.yaw_deg}° Pitch ${uav.pitch_deg}°`,
  });
}

function renderLeafletMap() {
  if (typeof window.L === "undefined") {
    $("mapSubtitle").textContent = "Leaflet CDN unavailable offline — switch back to Tactical GIS (Offline-Ready)";
    return;
  }
  const d = state.data;
  if (!state.leafletMap) {
    state.leafletMap = L.map("leafletMapDiv");
    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
      attribution: "Esri World Imagery",
      maxZoom: 19,
    }).addTo(state.leafletMap);
    state.leafletLayerGroup = L.layerGroup().addTo(state.leafletMap);
  }
  const grp = state.leafletLayerGroup;
  grp.clearLayers();

  const boundsPts = [];
  for (const s of d.ranked_sectors) {
    boundsPts.push([s.center_lat, s.center_lon]);
    const col = s.priority_tier === "CRITICAL" ? "#ff4757" : "#f59e0b";
    L.circle([s.center_lat, s.center_lon], { radius: s.radius_m * 0.55, color: col, fillOpacity: 0.16 })
      .bindPopup(`<b>#${s.rank} ${s.sector_name}</b><br>Score: ${s.priority_score}/100`)
      .addTo(grp);
  }

  const nodeMap = Object.fromEntries(d.nodes.map((n) => [n.id, n]));
  for (const e of d.edges) {
    const a = nodeMap[e.source], b = nodeMap[e.target];
    if (!a || !b) continue;
    L.polyline([[a.lat, a.lon], [b.lat, b.lon]], {
      color: e.effective_passable ? "#38bdf8" : "#ff4757",
      weight: 3,
      dashArray: e.effective_passable ? null : "6 5",
    }).bindPopup(`${e.name} (${e.effective_passable ? e.status : "SEVERED"})`).addTo(grp);
  }

  for (const m of d.dispatch_plan) {
    if ((m.route?.path_coords || []).length >= 2) {
      L.polyline(m.route.path_coords, { color: "#2ed573", weight: 4, dashArray: "8 6" })
        .bindPopup(`${m.mission_id}: ${m.resource_name} (${m.eta_min} min)`)
        .addTo(grp);
    }
  }

  for (const det of d.detections) {
    const lat = det.est_lat ?? det.true_lat;
    const lon = det.est_lon ?? det.true_lon;
    if (lat == null) continue;
    L.circleMarker([lat, lon], {
      radius: 6,
      color: "#ffffff",
      fillColor: det.object_class === "person" ? "#ff4757" : "#f59e0b",
      fillOpacity: 0.9,
      weight: 1.5,
    }).bindPopup(`<b>${det.id} (${det.object_class})</b><br>${det.description}<br>Err: ${det.positional_error_m ?? "-"}m`).addTo(grp);
  }

  if (boundsPts.length) {
    state.leafletMap.fitBounds(boundsPts, { padding: [30, 30] });
  }
  setTimeout(() => state.leafletMap.invalidateSize(), 100);
}

/* =========================================================================
   TAB 2: DRONE & SATELLITE MULTIMODAL VISION
   ========================================================================= */
function updateUavFrame() {
  $("uavFrameImg").src = `/api/uav-frame/${state.scenarioId}?frame=${state.uavFrame}`;
  $("uavScrubber").value = state.uavFrame;
  $("frameLabel").textContent = `Frame ${String(state.uavFrame + 1).padStart(2, "0")} / 24`;
}

function updateSatelliteView() {
  $("satLayerImg").src = `/api/satellite/${state.scenarioId}?layer=${state.satLayer}`;
  const d = state.data;
  $("satMetaNote").innerHTML = `<span>Sensors: <strong>${d.satellites.join(" • ")}</strong></span><span>SAR Note: <strong>${d.sar_penetration}</strong></span>`;
}

function renderVisionTab() {
  updateUavFrame();
  updateSatelliteView();
  const dets = state.data.detections;
  $("detCountLabel").textContent = `${dets.length} records`;
  $("detectionsTableBody").innerHTML = dets
    .map((d) => {
      const lat = d.est_lat ?? d.true_lat;
      const lon = d.est_lon ?? d.true_lon;
      return `
      <tr>
        <td class="mono-tag">${d.id}</td>
        <td>${d.source_sensor}</td>
        <td><strong>${d.object_class}</strong></td>
        <td><span class="pill ${d.damage_level === "critical_risk" || d.damage_level === "destroyed" ? "pill-crit" : "pill-warn"}">${d.damage_level}</span></td>
        <td class="mono-tag">${Math.round(d.confidence * 100)}%</td>
        <td class="mono-tag">[${d.bbox_px.join(", ")}]</td>
        <td class="mono-tag">${lat != null ? `${lat.toFixed(5)}, ${lon.toFixed(5)}` : "--"}</td>
        <td class="mono-tag">${d.positional_error_m != null ? `${d.positional_error_m} m` : "--"}</td>
        <td>${d.description}</td>
      </tr>`;
    })
    .join("");
}

/* =========================================================================
   TAB 3: GEOREFERENCING & <=10m ACCURACY LAB
   ========================================================================= */
function renderGeorefLab() {
  const g = state.data.georeferencing;
  const passBadge = $("georefPassBadge");
  passBadge.textContent = g.meets_target
    ? `PASS: MPE ${g.mean_positional_error_m.toFixed(2)}m <= 10.0m`
    : `FAIL: MPE ${g.mean_positional_error_m.toFixed(2)}m > 10.0m`;
  passBadge.className = `pill ${g.meets_target ? "pill-pass" : "pill-crit"}`;

  $("georefMetricsGrid").innerHTML = `
    <div class="mini-stat"><span>Mean Positional Error</span><strong>${g.mean_positional_error_m} m</strong></div>
    <div class="mini-stat"><span>RMSE</span><strong>${g.rmse_m} m</strong></div>
    <div class="mini-stat"><span>CE90 (90th Pct)</span><strong>${g.ce90_m} m</strong></div>
    <div class="mini-stat"><span>Within 10m Target</span><strong>${g.within_target_pct}%</strong></div>
    <div class="mini-stat"><span>Ground Sample Dist</span><strong>${g.gsd_cm_per_px} cm/px</strong></div>
    <div class="mini-stat"><span>Max Residual</span><strong>${g.max_error_m} m</strong></div>
  `;

  const intr = g.intrinsics;
  const uav = g.uav_telemetry_effective;
  $("intrinsicsReadout").innerHTML = `
    <span>Focal: <strong>${intr.focal_length_mm} mm</strong> | Sensor: <strong>${intr.sensor_width_mm}x${intr.sensor_height_mm} mm</strong></span>
    <span>Gimbal: <strong>Yaw ${uav.yaw_deg.toFixed(1)}° / Pitch ${uav.pitch_deg.toFixed(1)}° / Roll ${uav.roll_deg.toFixed(1)}°</strong></span>
  `;

  // Draw Scatter / Target Error Ring
  const canvas = $("georefScatterCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#060b14";
  ctx.fillRect(0, 0, W, H);

  const cx = W / 2, cy = H / 2;
  const maxRangeM = Math.max(15, g.max_error_m * 1.25);
  const pxPerM = (Math.min(W, H) * 0.42) / maxRangeM;

  // Concentric rings (5m, 10m target, 15m)
  [5, 10, 15].forEach((rM) => {
    const rPx = rM * pxPerM;
    if (rPx < Math.min(W, H) * 0.49) {
      ctx.strokeStyle = rM === 10 ? "#2ed573" : "rgba(141, 162, 192, 0.25)";
      ctx.lineWidth = rM === 10 ? 2 : 1;
      ctx.setLineDash(rM === 10 ? [6, 4] : []);
      ctx.beginPath(); ctx.arc(cx, cy, rPx, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = rM === 10 ? "#2ed573" : "#8da2c0";
      ctx.font = "11px monospace";
      ctx.fillText(`${rM}m${rM === 10 ? " TARGET" : ""}`, cx + rPx + 4, cy - 4);
    }
  });
  ctx.setLineDash([]);

  // Axes
  ctx.strokeStyle = "rgba(56, 189, 248, 0.2)";
  ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(W, cy); ctx.moveTo(cx, 0); ctx.lineTo(cx, H); ctx.stroke();

  // Plot each detection residual offset in local meters
  const cosLat = Math.cos((uav.lat * Math.PI) / 180);
  for (const rec of g.per_record_eval) {
    const dNorth = (rec.est_lat - rec.true_lat) * 111320;
    const dEast = (rec.est_lon - rec.true_lon) * 111320 * cosLat;
    const px = cx + dEast * pxPerM;
    const py = cy - dNorth * pxPerM;

    ctx.strokeStyle = rec.within_10m ? "rgba(0, 229, 255, 0.4)" : "rgba(255, 71, 87, 0.55)";
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(px, py); ctx.stroke();

    ctx.fillStyle = rec.within_10m ? "#00e5ff" : "#ff4757";
    ctx.beginPath(); ctx.arc(px, py, 5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#e6f1ff";
    ctx.font = "10px monospace";
    ctx.fillText(rec.id, px + 7, py + 3);
  }

  $("georefTableBody").innerHTML = g.per_record_eval
    .map(
      (r) => `
      <tr>
        <td class="mono-tag">${r.id}</td>
        <td>${r.object_class}</td>
        <td>${r.damage_level}</td>
        <td class="mono-tag">${r.true_lat.toFixed(6)}, ${r.true_lon.toFixed(6)}</td>
        <td class="mono-tag">${r.est_lat.toFixed(6)}, ${r.est_lon.toFixed(6)}</td>
        <td class="mono-tag"><strong>${r.error_m} m</strong></td>
        <td><span class="pill ${r.within_10m ? "pill-pass" : "pill-crit"}">${r.within_10m ? "PASS" : "FAIL"}</span></td>
      </tr>`
    )
    .join("");
}

/* =========================================================================
   TAB 4: FIVE SPECIALIZED AI AGENTS CONSOLE
   ========================================================================= */
function renderAgentsTab() {
  const d = state.data;
  $("agentsFullCards").innerHTML = d.agents
    .map(
      (a, i) => `
      <article class="agent-full-card">
        <div class="item-card-top">
          <span class="item-title">Agent ${i + 1}: ${a.agent_name}</span>
          <span class="pill pill-pass">${a.execution_ms} ms</span>
        </div>
        <div class="item-meta">${a.role}</div>
        <p style="margin:8px 0 6px;font-weight:600">${a.headline}</p>
        <ul>${a.key_findings.map((f) => `<li>${f}</li>`).join("")}</ul>
        <div class="agent-reasoning"><strong>Reasoning:</strong> ${a.reasoning}</div>
      </article>`
    )
    .join("");

  $("agentMessageLog").innerHTML = d.agent_messages
    .map(
      (m) => `
      <div class="msg-row">
        <span class="mono-tag">STEP ${m.step}</span>
        <strong>${m.sender}</strong>
        <span style="color:var(--amber)">&rarr; ${m.recipient}</span>
        <span><code style="color:var(--cyan)">[${m.message_type}]</code> ${m.summary}</span>
      </div>`
    )
    .join("");
}

/* =========================================================================
   TAB 5: EMERGENCY PLANNING & ROAD BLOCKAGE SIMULATOR
   ========================================================================= */
function renderPlanningTab() {
  const d = state.data;

  $("roadSimulatorList").innerHTML = d.edges
    .map((e) => {
      const canToggle = e.passable; // originally passable roads can be simulated blocked/restored
      const isSimBlocked = state.blockedEdges.has(e.id);
      return `
      <div class="road-sim-row">
        <div>
          <div class="item-title">${e.name} <span class="mono-tag">(${e.distance_km} km)</span></div>
          <div class="item-meta">${e.hazard_note || "Nominal structural integrity"} • Status: <strong>${e.effective_passable ? e.status : "SEVERED"}</strong></div>
        </div>
        ${
          canToggle
            ? `<button class="btn btn-sm ${isSimBlocked ? "btn-primary" : "btn-secondary"} road-toggle-btn" data-edge="${e.id}">
                ${isSimBlocked ? "Restore Road" : "Simulate Collapse"}
               </button>`
            : `<span class="pill pill-crit">DISASTER SEVERED</span>`
        }
      </div>`;
    })
    .join("");

  document.querySelectorAll(".road-toggle-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const eid = btn.dataset.edge;
      if (state.blockedEdges.has(eid)) state.blockedEdges.delete(eid);
      else state.blockedEdges.add(eid);
      runAssessment(false);
    });
  });

  $("priorityBreakdownList").innerHTML = d.ranked_sectors
    .map((s) => {
      const b = s.score_breakdown;
      return `
      <div class="item-card">
        <div class="item-card-top">
          <span class="item-title">#${s.rank} ${s.sector_name}</span>
          <span class="pill ${tierPillClass(s.priority_tier)}">${s.priority_score} / 100</span>
        </div>
        <div class="score-bar-track" title="Red: Life Safety | Amber: Hazard | Blue: Population | Purple: Isolation">
          <div class="seg-life" style="width:${b.life_safety}%"></div>
          <div class="seg-hazard" style="width:${b.structural_hazard}%"></div>
          <div class="seg-pop" style="width:${b.population_vulnerability}%"></div>
          <div class="seg-iso" style="width:${b.isolation_urgency}%"></div>
        </div>
        <div class="item-meta">
          Life: ${b.life_safety} • Hazard: ${b.structural_hazard} • Pop: ${b.population_vulnerability} • Isolation: ${b.isolation_urgency}
          ${s.nearest_hospital ? ` • MedEvac: ${s.nearest_hospital.facility_name} (${s.nearest_hospital.eta_min} min)` : ""}
        </div>
      </div>`;
    })
    .join("");

  $("dispatchTableBody").innerHTML = d.dispatch_plan
    .map(
      (m) => `
      <tr>
        <td class="mono-tag">${m.mission_id}</td>
        <td><span class="pill ${tierPillClass(m.priority_tier)}">#${m.priority_rank} ${m.priority_tier}</span></td>
        <td>${m.sector_name}</td>
        <td><strong>${m.units_deployed}x ${m.resource_name}</strong></td>
        <td>${m.origin_name}</td>
        <td>${(m.route?.road_names || []).join(" &rarr; ")}</td>
        <td class="mono-tag">${m.distance_km} km / ${m.eta_min} min</td>
        <td>${m.explainable_rationale}</td>
      </tr>`
    )
    .join("");
}

/* =========================================================================
   EVENT WIRING & ANIMATION LOOP
   ========================================================================= */
function wireEvents() {
  // Tab switching
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "overview" && state.mapMode === "leaflet" && state.leafletMap) {
        setTimeout(() => state.leafletMap.invalidateSize(), 100);
      }
    });
  });

  $("scenarioSelect").addEventListener("change", (e) => {
    state.scenarioId = e.target.value;
    state.blockedEdges.clear();
    state.calib = { altitude: null, gnssEast: 0, gnssNorth: 0, pitchBias: 0, yawBias: 0 };
    $("sldGnssE").value = 0; $("valGnssE").textContent = "0.0 m";
    $("sldGnssN").value = 0; $("valGnssN").textContent = "0.0 m";
    $("sldPitchBias").value = 0; $("valPitchBias").textContent = "0.0°";
    $("sldYawBias").value = 0; $("valYawBias").textContent = "0.0°";
    state.mapView = { zoom: 1.0, panX: 0, panY: 0, dragging: false, lastX: 0, lastY: 0 };
    runAssessment(true);
  });

  $("btnRunAgents").addEventListener("click", () => runAssessment(false));
  $("btnRerunAgentsTab").addEventListener("click", () => runAssessment(false));

  $("btnExportGeoJSON").addEventListener("click", () => {
    window.location.href = `/api/export/geojson?${buildAssessQuery()}`;
  });
  $("btnExportCSV").addEventListener("click", () => {
    window.location.href = `/api/export/csv?${buildAssessQuery()}`;
  });

  // Map mode toggle
  $("btnMapModeVector").addEventListener("click", () => {
    state.mapMode = "vector";
    $("btnMapModeVector").classList.add("active");
    $("btnMapModeLeaflet").classList.remove("active");
    $("tacticalMapCanvas").classList.remove("hidden");
    $("leafletMapDiv").classList.add("hidden");
    renderTacticalMap();
  });
  $("btnMapModeLeaflet").addEventListener("click", () => {
    state.mapMode = "leaflet";
    $("btnMapModeLeaflet").classList.add("active");
    $("btnMapModeVector").classList.remove("active");
    $("tacticalMapCanvas").classList.add("hidden");
    $("leafletMapDiv").classList.remove("hidden");
    renderLeafletMap();
  });
  $("btnMapReset").addEventListener("click", () => {
    state.mapView = { zoom: 1.0, panX: 0, panY: 0, dragging: false, lastX: 0, lastY: 0 };
    renderTacticalMap();
  });

  ["lyrFootprint", "lyrSectors", "lyrRoads", "lyrDetections", "lyrRoutes"].forEach((id) => {
    $(id).addEventListener("change", renderTacticalMap);
  });

  // Canvas map pan/zoom & tooltip
  const mapCanvas = $("tacticalMapCanvas");
  mapCanvas.addEventListener("mousedown", (e) => {
    state.mapView.dragging = true;
    state.mapView.lastX = e.clientX;
    state.mapView.lastY = e.clientY;
  });
  window.addEventListener("mouseup", () => { state.mapView.dragging = false; });
  mapCanvas.addEventListener("mousemove", (e) => {
    const rect = mapCanvas.getBoundingClientRect();
    const scaleX = mapCanvas.width / rect.width;
    const scaleY = mapCanvas.height / rect.height;
    if (state.mapView.dragging) {
      state.mapView.panX += (e.clientX - state.mapView.lastX) * scaleX;
      state.mapView.panY += (e.clientY - state.mapView.lastY) * scaleY;
      state.mapView.lastX = e.clientX;
      state.mapView.lastY = e.clientY;
      renderTacticalMap();
      return;
    }
    const mx = (e.clientX - rect.left) * scaleX;
    const my = (e.clientY - rect.top) * scaleY;
    const hit = state.hitTargets.find((t) => Math.hypot(t.x - mx, t.y - my) <= t.r);
    const tip = $("mapTooltip");
    if (hit) {
      tip.innerHTML = `<strong>${hit.title}</strong><div style="margin-top:3px;color:#8da2c0">${hit.body}</div>`;
      tip.style.left = `${Math.min(rect.width - 270, e.clientX - rect.left + 12)}px`;
      tip.style.top = `${Math.max(8, e.clientY - rect.top - 12)}px`;
      tip.classList.remove("hidden");
    } else {
      tip.classList.add("hidden");
    }
  });
  mapCanvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    state.mapView.zoom = Math.max(0.6, Math.min(4.0, state.mapView.zoom * factor));
    renderTacticalMap();
  }, { passive: false });

  // UAV Video Player
  $("btnPlayPause").addEventListener("click", () => {
    state.uavPlaying = !state.uavPlaying;
    $("btnPlayPause").textContent = state.uavPlaying ? "Pause Stream" : "Play Stream";
    if (state.uavPlaying) {
      state.uavTimer = setInterval(() => {
        state.uavFrame = (state.uavFrame + 1) % 24;
        updateUavFrame();
      }, 280);
    } else {
      clearInterval(state.uavTimer);
    }
  });
  $("uavScrubber").addEventListener("input", (e) => {
    state.uavFrame = Number(e.target.value);
    updateUavFrame();
  });

  // Satellite Tabs
  document.querySelectorAll(".sat-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".sat-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.satLayer = b.dataset.layer;
      updateSatelliteView();
    });
  });

  // Custom Image Upload Form
  $("uploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const postFile = $("uploadPost").files[0];
    if (!postFile) return;
    const fd = new FormData();
    fd.append("image", postFile);
    const preFile = $("uploadPre").files[0];
    if (preFile) fd.append("pre_image", preFile);
    fd.append("sensor_mode", $("uploadSensor").value);
    fd.append("scenario_id", state.scenarioId);

    const res = await fetch("/api/analyze-upload", { method: "POST", body: fd });
    const json = await res.json();
    $("uploadResultsArea").classList.remove("hidden");
    $("uploadAnnotatedImg").src = json.annotated_image_data_url;
    const s = json.summary;
    $("uploadSummaryBox").innerHTML = `
      <strong>Detections:</strong> ${s.total_detections} |
      <strong>Flood Signature:</strong> ${s.flood_coverage_pct}% |
      <strong>Structural Debris:</strong> ${s.structural_debris_pct}% |
      <strong>Multi-Temporal Diff:</strong> ${s.multi_temporal_diff_used ? "Yes" : "No"} |
      <strong>CPU Latency:</strong> ${s.cpu_inference_ms} ms (Projected Edge GPU: ${s.edge_gpu_projected_fps} FPS)
    `;
    $("uploadDetBody").innerHTML = json.detections
      .map(
        (det) => `
        <tr>
          <td class="mono-tag">${det.id}</td>
          <td>${det.object_class}</td>
          <td>${det.damage_level}</td>
          <td class="mono-tag">${Math.round(det.confidence * 100)}%</td>
          <td class="mono-tag">${det.est_lat != null ? `${det.est_lat.toFixed(5)}, ${det.est_lon.toFixed(5)}` : "--"}</td>
        </tr>`
      )
      .join("");
  });

  // Georeferencing sliders
  const bindSlider = (sldId, valId, key, suffix) => {
    $(sldId).addEventListener("input", (e) => {
      const v = Number(e.target.value);
      state.calib[key] = v;
      $(valId).textContent = `${v}${suffix}`;
    });
    $(sldId).addEventListener("change", () => runAssessment(false));
  };
  bindSlider("sldAlt", "valAlt", "altitude", " m");
  bindSlider("sldGnssE", "valGnssE", "gnssEast", " m");
  bindSlider("sldGnssN", "valGnssN", "gnssNorth", " m");
  bindSlider("sldPitchBias", "valPitchBias", "pitchBias", "°");
  bindSlider("sldYawBias", "valYawBias", "yawBias", "°");

  $("btnResetCalib").addEventListener("click", () => {
    state.calib = { altitude: null, gnssEast: 0, gnssNorth: 0, pitchBias: 0, yawBias: 0 };
    $("sldGnssE").value = 0; $("valGnssE").textContent = "0.0 m";
    $("sldGnssN").value = 0; $("valGnssN").textContent = "0.0 m";
    $("sldPitchBias").value = 0; $("valPitchBias").textContent = "0.0°";
    $("sldYawBias").value = 0; $("valYawBias").textContent = "0.0°";
    runAssessment(true);
  });

  $("btnClearBlocked").addEventListener("click", () => {
    state.blockedEdges.clear();
    runAssessment(false);
  });

  // Subtle route pulse animation on vector map
  setInterval(() => {
    if (state.data && state.mapMode === "vector" && $("tab-overview").classList.contains("active")) {
      state.routeAnimOffset = (state.routeAnimOffset + 1.5) % 28;
      renderTacticalMap();
    }
  }, 120);
}

async function boot() {
  wireEvents();
  await fetchScenarios();
  await runAssessment(true);
}

boot();
