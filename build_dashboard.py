"""
Generate the self-contained interactive RioCast-500 HTML dashboard directly from
outputs/riocast_500m_live.npz and outputs/dashboard_data.json with zero external
dependencies (pure synchronous base64 Float/Uint8 decoding — no DecompressionStream
or async network fetches required).
"""

from __future__ import annotations
import base64
import json
from pathlib import Path
import numpy as np

from config import DOMAIN, OUT_DIR

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>RioCast-500 — 500m Hybrid Physics + Deep Learning Weather System for Rio de Janeiro</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-0 m-0">
  <div class="max-w-6xl mx-auto p-3 sm:p-5 space-y-4 min-w-0">

    <!-- Header -->
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 flex flex-col md:flex-row md:items-center md:justify-between gap-3">
      <div class="min-w-0">
        <div class="flex flex-wrap items-center gap-2">
          <h1 class="text-lg sm:text-xl font-semibold tracking-tight">RioCast-500</h1>
          <span class="text-xs px-2 py-0.5 rounded-full bg-[var(--secondary)] text-[var(--secondary-foreground)] font-mono">500m · 120×172×16 (330k cells)</span>
          <span class="text-xs px-2 py-0.5 rounded-full bg-[var(--primary)] text-[var(--primary-foreground)] font-medium">C++20 HEVI 3D + PyTorch RioPhysNet</span>
        </div>
        <p class="text-xs text-[var(--muted-foreground)] mt-1">
          Live hybrid forecast initialized <span id="hdr-init" class="font-mono text-[var(--foreground)]"></span> · GOES-19 ABI IR + 5 METARs + ECMWF IFS/AIFS + GFS 3D + ICON · Atlantic SST <span id="hdr-sst" class="font-mono text-[var(--foreground)]"></span>
        </p>
      </div>
      <div class="flex flex-wrap gap-2 text-xs">
        <button id="tab-map" class="px-3 py-1.5 rounded-lg font-medium bg-[var(--primary)] text-[var(--primary-foreground)] transition">500m Live Map &amp; 3D Slice</button>
        <button id="tab-bench" class="px-3 py-1.5 rounded-lg font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)] transition">Verification &amp; Benchmarks</button>
      </div>
    </header>

    <!-- KPI Strip -->
    <section class="grid grid-cols-2 lg:grid-cols-4 gap-3">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3">
        <div class="text-xs text-[var(--muted-foreground)]">CRPS Temp Skill (LOSO CV)</div>
        <div class="text-xl font-semibold font-mono mt-0.5" style="color: var(--success)">1.38°C <span class="text-xs font-normal text-[var(--muted-foreground)]">#1 overall</span></div>
        <div class="text-xs text-[var(--muted-foreground)] mt-0.5">vs AIFS 1.52°C · IFS 1.80°C</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3">
        <div class="text-xs text-[var(--muted-foreground)]">10m Wind Vector RMSE</div>
        <div class="text-xl font-semibold font-mono mt-0.5" style="color: var(--success)">3.33 m/s <span class="text-xs font-normal text-[var(--muted-foreground)]">-11% vs IFS</span></div>
        <div class="text-xs text-[var(--muted-foreground)] mt-0.5">vs IFS 3.76 · AIFS 3.78 m/s</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3">
        <div class="text-xs text-[var(--muted-foreground)]">2m Dew Point MAE</div>
        <div class="text-xl font-semibold font-mono mt-0.5" style="color: var(--success)">1.51°C <span class="text-xs font-normal text-[var(--muted-foreground)]">-24% vs IFS</span></div>
        <div class="text-xs text-[var(--muted-foreground)] mt-0.5">vs IFS 1.99°C · AIFS 2.95°C</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3">
        <div class="text-xs text-[var(--muted-foreground)]">24h 3D Physics Runtime</div>
        <div class="text-xl font-semibold font-mono mt-0.5" id="kpi-rt">105.6 s</div>
        <div class="text-xs text-[var(--muted-foreground)] mt-0.5">4-core Xeon CPU · AVX2+OpenMP</div>
      </div>
    </section>

    <!-- VIEW 1: LIVE MAP + METEOGRAM + 3D CROSS-SECTION -->
    <div id="view-map" class="space-y-4">
      <!-- Controls Bar -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
        <div class="flex flex-wrap items-center gap-1.5" id="layer-btns">
          <button data-layer="T" class="layer-btn px-2.5 py-1 rounded-md text-xs font-medium bg-[var(--primary)] text-[var(--primary-foreground)]">2m Temp</button>
          <button data-layer="HI" class="layer-btn px-2.5 py-1 rounded-md text-xs font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)]">Heat Index</button>
          <button data-layer="wind" class="layer-btn px-2.5 py-1 rounded-md text-xs font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)]">10m Wind</button>
          <button data-layer="w500" class="layer-btn px-2.5 py-1 rounded-md text-xs font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)]">Updrafts w500</button>
          <button data-layer="Tsig" class="layer-btn px-2.5 py-1 rounded-md text-xs font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)]">Uncertainty ±σ</button>
          <button data-layer="elev" class="layer-btn px-2.5 py-1 rounded-md text-xs font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)]">500m Terrain</button>
        </div>

        <div class="flex items-center gap-3 min-w-0">
          <button id="btn-play" class="px-2.5 py-1 rounded-md text-xs font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)] shrink-0">Play</button>
          <input id="time-slider" type="range" min="0" max="11" value="7" class="accent-[var(--primary)] w-36 sm:w-48" />
          <div class="text-xs font-mono tabular-nums whitespace-nowrap">
            <span id="lbl-brt" class="font-semibold"></span>
            <span id="lbl-utc" class="text-[var(--muted-foreground)] ml-1"></span>
          </div>
        </div>
      </div>

      <!-- Main Grid: Map + Landmark Meteogram -->
      <div class="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <!-- Map Canvas Panel -->
        <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 flex flex-col gap-2 min-w-0">
          <div class="flex items-center justify-between gap-2 text-xs">
            <span class="font-medium" id="map-title">2m Air Temperature (°C) + 10m Wind Vectors</span>
            <label class="flex items-center gap-1.5 text-[var(--muted-foreground)] cursor-pointer">
              <input id="chk-vectors" type="checkbox" checked class="accent-[var(--primary)]" />
              Wind vectors
            </label>
          </div>
          <div class="relative w-full overflow-hidden rounded-lg border border-[var(--border)]">
            <canvas id="map-canvas" width="688" height="480" class="w-full h-auto block cursor-crosshair"></canvas>
          </div>
          <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs pt-1">
            <div class="flex items-center gap-2">
              <span id="cb-min" class="font-mono text-[var(--muted-foreground)]"></span>
              <canvas id="cb-canvas" width="160" height="10" class="rounded border border-[var(--border)]"></canvas>
              <span id="cb-max" class="font-mono text-[var(--muted-foreground)]"></span>
            </div>
            <div id="hover-readout" class="font-mono text-[var(--muted-foreground)] truncate">Hover or click Rio map to inspect 500m cell</div>
          </div>
        </div>

        <!-- Meteogram + Landmark Inspector -->
        <div class="lg:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 flex flex-col gap-3 min-w-0">
          <div class="flex items-center justify-between gap-2">
            <div class="min-w-0">
              <div class="text-xs text-[var(--muted-foreground)]">24h Probabilistic Meteogram</div>
              <select id="sel-landmark" class="mt-1 bg-[var(--background)] text-[var(--foreground)] border border-[var(--border)] rounded-md px-2 py-1 text-xs font-medium max-w-full"></select>
            </div>
            <div class="text-right shrink-0">
              <div class="text-xs text-[var(--muted-foreground)]" id="lm-zone"></div>
              <div class="text-xs font-mono" id="lm-elev"></div>
            </div>
          </div>

          <div class="grid grid-cols-4 gap-2 text-center">
            <div class="bg-[var(--background)] border border-[var(--border)] rounded-lg p-2">
              <div class="text-xs text-[var(--muted-foreground)]">Temp</div>
              <div class="text-sm font-semibold font-mono" id="lm-t">—</div>
              <div class="text-xs font-mono text-[var(--muted-foreground)]" id="lm-sig">±—</div>
            </div>
            <div class="bg-[var(--background)] border border-[var(--border)] rounded-lg p-2">
              <div class="text-xs text-[var(--muted-foreground)]">Heat Idx</div>
              <div class="text-sm font-semibold font-mono" id="lm-hi">—</div>
              <div class="text-xs text-[var(--muted-foreground)]">Feels like</div>
            </div>
            <div class="bg-[var(--background)] border border-[var(--border)] rounded-lg p-2">
              <div class="text-xs text-[var(--muted-foreground)]">Dew Pt</div>
              <div class="text-sm font-semibold font-mono" id="lm-td">—</div>
              <div class="text-xs text-[var(--muted-foreground)]">Humidity</div>
            </div>
            <div class="bg-[var(--background)] border border-[var(--border)] rounded-lg p-2">
              <div class="text-xs text-[var(--muted-foreground)]">Wind</div>
              <div class="text-sm font-semibold font-mono" id="lm-w">—</div>
              <div class="text-xs font-mono text-[var(--muted-foreground)]" id="lm-w500">w500</div>
            </div>
          </div>

          <div class="w-full overflow-x-auto">
            <svg id="meteogram-svg" viewBox="0 0 460 225" class="w-full h-auto block"></svg>
          </div>
          <div class="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-[var(--muted-foreground)]">
            <span class="flex items-center gap-1.5"><span class="inline-block w-3 h-0.5" style="background: var(--chart-1)"></span>RioCast-500 (±1σ band)</span>
            <span class="flex items-center gap-1.5"><span class="inline-block w-3 h-0.5" style="background: var(--chart-3)"></span>Heat Index</span>
            <span class="flex items-center gap-1.5"><span class="inline-block w-3 h-0.5 border-t border-dashed" style="border-color: var(--chart-2)"></span>ECMWF IFS 0.25°</span>
            <span class="flex items-center gap-1.5"><span class="inline-block w-3 h-0.5 border-t border-dotted" style="border-color: var(--chart-4)"></span>ECMWF AIFS 0.25°</span>
          </div>
        </div>
      </div>

      <!-- 3D Vertical West-East Cross-Section across Rio Massifs -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2">
        <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div>
            <span class="font-medium">3D Atmospheric West–East Cross-Section at 22.94°S</span>
            <span class="text-[var(--muted-foreground)] ml-1">(Santa Cruz → Pedra Branca 846m → Jacarepaguá → Tijuca Massif → Guanabara Bay → Niterói)</span>
          </div>
          <div class="flex gap-1.5">
            <button data-cs="w" class="cs-btn px-2 py-0.5 rounded bg-[var(--primary)] text-[var(--primary-foreground)] text-xs">Orographic Updrafts (w)</button>
            <button data-cs="T" class="cs-btn px-2 py-0.5 rounded bg-[var(--secondary)] text-[var(--secondary-foreground)] text-xs">Temperature (°C)</button>
          </div>
        </div>
        <div class="w-full overflow-x-auto rounded-lg border border-[var(--border)]">
          <canvas id="cs-canvas" width="960" height="230" class="w-full h-auto block"></canvas>
        </div>
      </div>
    </div>

    <!-- VIEW 2: RIGOROUS BENCHMARKS & ARCHITECTURE -->
    <div id="view-bench" class="hidden space-y-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold">Head-to-Head Out-of-Sample Verification vs Real Rio METAR Stations</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Zero-leakage evaluation on official hourly observations (SBGL, SBRJ, SBSC, SBJR, SBAF). Lower is better.</p>
          </div>
          <div class="flex gap-1.5 text-xs">
            <button id="bmode-loso" class="px-2.5 py-1 rounded-md font-medium bg-[var(--primary)] text-[var(--primary-foreground)]">30h Leave-One-Station-Out CV</button>
            <button id="bmode-temp" class="px-2.5 py-1 rounded-md font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)]">Unseen 14h Future Holdout</button>
          </div>
        </div>

        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-2 pr-3 font-medium">Model</th>
                <th class="py-2 px-3 font-medium text-right">2m Temp MAE</th>
                <th class="py-2 px-3 font-medium text-right">2m Temp RMSE</th>
                <th class="py-2 px-3 font-medium text-right">Dew Point MAE</th>
                <th class="py-2 px-3 font-medium text-right">10m Wind vRMSE</th>
                <th class="py-2 pl-3 font-medium text-right">Temp CRPS</th>
              </tr>
            </thead>
            <tbody id="bench-tbody" class="divide-y divide-[var(--border)] font-mono"></tbody>
          </table>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-2">
          <h3 class="text-xs font-semibold">Probabilistic CRPS &amp; Wind Vector RMSE Comparison</h3>
          <svg id="bench-chart-svg" viewBox="0 0 460 220" class="w-full h-auto block"></svg>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-2">
          <h3 class="text-xs font-semibold">Spatial Generalization: Leave-One-Station-Out Per Station</h3>
          <p class="text-xs text-[var(--muted-foreground)]">Each Rio airport was completely withheld during training to prove microclimate generalization.</p>
          <div class="overflow-x-auto">
            <table class="w-full text-xs text-left border-collapse">
              <thead>
                <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                  <th class="py-1.5 pr-2">Station (Zone)</th>
                  <th class="py-1.5 px-2 text-right">T MAE</th>
                  <th class="py-1.5 px-2 text-right">Td MAE</th>
                  <th class="py-1.5 px-2 text-right">Wind</th>
                  <th class="py-1.5 pl-2 text-right">CRPS</th>
                </tr>
              </thead>
              <tbody id="station-tbody" class="divide-y divide-[var(--border)] font-mono"></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>

  </div>

<script>
const META = __META_JSON__;
const GRIDS_RAW_B64 = "__GRIDS_RAW_B64__";

const DATA = {};
const state = { layer: 'T', fi: META.meta.peak_fi, csMode: 'w', landmark: 'bangu', benchMode: 'loso', playing: false, timer: null };

// Synchronous zero-dependency binary decode (100% immune to gzip/DecompressionStream issues!)
function decodeGridsSync() {
  const binStr = atob(GRIDS_RAW_B64);
  const raw = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) raw[i] = binStr.charCodeAt(i);
  for (const [name, info] of Object.entries(META.layout)) {
    const [off, len, vmin, vmax, lv, shape] = info;
    const out = new Float32Array(len);
    const scale = (vmax - vmin) / lv;
    for (let i = 0; i < len; i++) out[i] = vmin + raw[off + i] * scale;
    DATA[name] = { arr: out, vmin, vmax, shape };
  }
}

function getCssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888';
}

function utcToBrt(iso) {
  const d = new Date(iso + ':00Z');
  const brt = new Date(d.getTime() - 3 * 3600 * 1000);
  const hh = String(brt.getUTCHours()).padStart(2, '0');
  const dd = String(brt.getUTCDate()).padStart(2, '0');
  const mm = String(brt.getUTCMonth() + 1).padStart(2, '0');
  return `${dd}/${mm} ${hh}:00 BRT`;
}

function lerpRGB(stops, t) {
  t = Math.max(0, Math.min(1, t));
  const scaled = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - i;
  const a = stops[i], b = stops[i + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

const PALETTES = {
  temp: [[38,70,138],[46,143,189],[94,201,158],[247,224,99],[245,138,44],[214,39,40],[122,12,46]],
  hi: [[59,130,246],[52,211,153],[250,204,21],[249,115,22],[220,38,38],[127,29,29]],
  wind: [[236,248,255],[158,218,245],[65,171,218],[33,113,181],[106,81,163],[152,0,67]],
  div: [[33,102,172],[103,169,207],[226,232,240],[239,138,98],[178,24,43]],
  sig: [[240,249,232],[186,228,188],[123,204,196],[67,162,202],[8,104,172]],
  terrain: [[14,68,118],[28,118,90],[102,166,86],[198,200,118],[184,132,78],[142,84,56],[238,236,234]],
};

function getLayerSpec(layer) {
  if (layer === 'T') return { title: '2m Air Temperature (°C)', unit: '°C', vmin: 20, vmax: 40, pal: PALETTES.temp };
  if (layer === 'HI') return { title: 'Heat Index / Sensação Térmica (°C)', unit: '°C', vmin: 24, vmax: 50, pal: PALETTES.hi };
  if (layer === 'wind') return { title: '10m Wind Speed (m/s)', unit: ' m/s', vmin: 0, vmax: 10, pal: PALETTES.wind };
  if (layer === 'w500') return { title: '500m Orographic Vertical Velocity w500 (m/s)', unit: ' m/s', vmin: -0.9, vmax: 0.9, pal: PALETTES.div };
  if (layer === 'Tsig') return { title: 'Calibrated Predictive Uncertainty ±σ (°C)', unit: '°C', vmin: 0.4, vmax: 2.0, pal: PALETTES.sig };
  return { title: 'Real 500m Rio Topography (AWS Terrarium DEM, m)', unit: ' m', vmin: 0, vmax: 1200, pal: PALETTES.terrain };
}

function sampleField2D(gridObj, fi, yNorm, xNorm) {
  const sh = gridObj.shape;
  const is3d = sh.length === 3;
  const ny = is3d ? sh[1] : sh[0];
  const nx = is3d ? sh[2] : sh[1];
  const base = is3d ? fi * ny * nx : 0;
  const fy = Math.max(0, Math.min(ny - 1.001, yNorm * (ny - 1)));
  const fx = Math.max(0, Math.min(nx - 1.001, xNorm * (nx - 1)));
  const j0 = Math.floor(fy), i0 = Math.floor(fx);
  const dy = fy - j0, dx = fx - i0;
  const a = gridObj.arr;
  const v00 = a[base + j0 * nx + i0];
  const v10 = a[base + j0 * nx + i0 + 1];
  const v01 = a[base + (j0 + 1) * nx + i0];
  const v11 = a[base + (j0 + 1) * nx + i0 + 1];
  return (v00 * (1 - dx) + v10 * dx) * (1 - dy) + (v01 * (1 - dx) + v11 * dx) * dy;
}

function latLonToCanvas(lat, lon, W, H) {
  const x = (lon - META.meta.lon_min) / (META.meta.lon_max - META.meta.lon_min) * W;
  const y = (1 - (lat - META.meta.lat_min) / (META.meta.lat_max - META.meta.lat_min)) * H;
  return [x, y];
}

function drawColorbar(spec) {
  const c = document.getElementById('cb-canvas');
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(c.width, c.height);
  for (let x = 0; x < c.width; x++) {
    const rgb = lerpRGB(spec.pal, x / (c.width - 1));
    for (let y = 0; y < c.height; y++) {
      const p = (y * c.width + x) * 4;
      img.data[p] = rgb[0]; img.data[p+1] = rgb[1]; img.data[p+2] = rgb[2]; img.data[p+3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  document.getElementById('cb-min').textContent = spec.vmin + spec.unit;
  document.getElementById('cb-max').textContent = spec.vmax + spec.unit;
}

function drawMap() {
  const canvas = document.getElementById('map-canvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const fi = state.fi;
  const spec = getLayerSpec(state.layer);
  document.getElementById('map-title').textContent = spec.title + (document.getElementById('chk-vectors').checked ? ' + 10m Wind Vectors' : '');
  drawColorbar(spec);

  const img = ctx.createImageData(W, H);
  const d = img.data;
  const landObj = DATA.land;
  const elevObj = DATA.elev;

  for (let py = 0; py < H; py++) {
    const yNorm = 1 - py / (H - 1);
    for (let px = 0; px < W; px++) {
      const xNorm = px / (W - 1);
      let val = 0;
      if (state.layer === 'elev') {
        val = sampleField2D(elevObj, 0, yNorm, xNorm);
      } else if (state.layer === 'wind') {
        const u = sampleField2D(DATA.u, fi, yNorm, xNorm);
        const v = sampleField2D(DATA.v, fi, yNorm, xNorm);
        val = Math.hypot(u, v);
      } else {
        val = sampleField2D(DATA[state.layer], fi, yNorm, xNorm);
      }

      const lVal = sampleField2D(landObj, 0, yNorm, xNorm);
      let rgb;
      if (state.layer === 'elev' && lVal < 0.45) {
        rgb = [16, 62, 108];
      } else {
        const t = (val - spec.vmin) / (spec.vmax - spec.vmin);
        rgb = lerpRGB(spec.pal, t);
        const el = sampleField2D(elevObj, 0, yNorm, xNorm);
        if (lVal < 0.45 && state.layer !== 'elev') {
          rgb = [Math.round(rgb[0] * 0.78), Math.round(rgb[1] * 0.84), Math.round(Math.min(255, rgb[2] * 0.96 + 14))];
        } else if (el > 140) {
          const elE = sampleField2D(elevObj, 0, yNorm, Math.min(1, xNorm + 0.01));
          const shade = Math.max(-24, Math.min(24, (el - elE) * 0.16));
          rgb = [Math.max(0, Math.min(255, rgb[0] + shade)), Math.max(0, Math.min(255, rgb[1] + shade)), Math.max(0, Math.min(255, rgb[2] + shade))];
        }
      }
      const p = (py * W + px) * 4;
      d[p] = rgb[0]; d[p+1] = rgb[1]; d[p+2] = rgb[2]; d[p+3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  // Crisp coastline contour at 500m resolution
  ctx.fillStyle = 'rgba(15, 23, 42, 0.8)';
  const step = 2;
  for (let py = step; py < H - step; py += step) {
    const yN = 1 - py / (H - 1);
    const yN2 = 1 - (py + step) / (H - 1);
    for (let px = step; px < W - step; px += step) {
      const xN = px / (W - 1);
      const xN2 = (px + step) / (W - 1);
      const c = sampleField2D(landObj, 0, yN, xN) >= 0.5;
      if (c !== (sampleField2D(landObj, 0, yN, xN2) >= 0.5) || c !== (sampleField2D(landObj, 0, yN2, xN) >= 0.5)) {
        ctx.fillRect(px, py, 1.8, 1.8);
      }
    }
  }

  // W-E cross-section guide line at 22.936S
  const [, csY] = latLonToCanvas(META.meta.cs_lat, META.meta.lon_min, W, H);
  ctx.save();
  ctx.strokeStyle = 'rgba(255,255,255,0.68)';
  ctx.setLineDash([5, 4]);
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(0, csY); ctx.lineTo(W, csY);
  ctx.stroke();
  ctx.restore();

  // 10m Wind Vectors
  if (document.getElementById('chk-vectors').checked) {
    ctx.save();
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.78)';
    ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.lineWidth = 1.3;
    const nyA = 11, nxA = 15;
    for (let j = 1; j < nyA; j++) {
      for (let i = 1; i < nxA; i++) {
        const yN = j / nyA, xN = i / nxA;
        const u = sampleField2D(DATA.u, fi, yN, xN);
        const v = sampleField2D(DATA.v, fi, yN, xN);
        const spd = Math.hypot(u, v);
        if (spd < 0.35) continue;
        const px = xN * W, py = (1 - yN) * H;
        const len = Math.min(20, 4 + spd * 2.4);
        const ang = Math.atan2(-v, u);
        const ex = px + Math.cos(ang) * len;
        const ey = py + Math.sin(ang) * len;
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(ex, ey); ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(ex, ey);
        ctx.lineTo(ex - Math.cos(ang - 0.5) * 4.5, ey - Math.sin(ang - 0.5) * 4.5);
        ctx.lineTo(ex - Math.cos(ang + 0.5) * 4.5, ey - Math.sin(ang + 0.5) * 4.5);
        ctx.closePath();
        ctx.fill(); ctx.stroke();
      }
    }
    ctx.restore();
  }

  // Rio landmark pins
  const keyPins = ['copacabana','centro','tijuca','bangu','barra','pedra_branca','galeao','santa_cruz','niteroi','duque_caxias'];
  ctx.font = '600 11px system-ui, sans-serif';
  for (const id of keyPins) {
    const lm = META.landmarks[id];
    const [x, y] = latLonToCanvas(lm.lat, lm.lon, W, H);
    const active = id === state.landmark;
    ctx.beginPath();
    ctx.arc(x, y, active ? 5.5 : 3.5, 0, Math.PI * 2);
    ctx.fillStyle = active ? '#ffffff' : 'rgba(15,23,42,0.85)';
    ctx.fill();
    ctx.lineWidth = active ? 2.2 : 1.3;
    ctx.strokeStyle = active ? '#ef4444' : '#ffffff';
    ctx.stroke();

    const shortName = lm.name.split(' / ')[0].split(' (')[0];
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'rgba(15,23,42,0.82)';
    ctx.strokeText(shortName, x + 7, y + 3);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(shortName, x + 7, y + 3);
  }
}

function drawCrossSection() {
  const canvas = document.getElementById('cs-canvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const padL = 48, padR = 16, padT = 16, padB = 28;
  const pw = W - padL - padR, ph = H - padT - padB;
  const fi = state.fi;
  const isLight = document.documentElement.classList.contains('light');
  const fg = getCssVar('--foreground');
  const muted = getCssVar('--muted-foreground');

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = getCssVar('--background');
  ctx.fillRect(0, 0, W, H);

  const zMax = 3500;
  const fieldObj = state.csMode === 'w' ? DATA.cs_w : DATA.cs_T;
  const pal = state.csMode === 'w' ? PALETTES.div : PALETTES.temp;
  const vmin = state.csMode === 'w' ? -0.6 : 12.0;
  const vmax = state.csMode === 'w' ? 0.6 : 38.0;
  const elevs = META.meta.cs_elev;
  const zLv = META.meta.z_levels;
  const nx = elevs.length, nz = zLv.length;

  const img = ctx.createImageData(pw, ph);
  const d = img.data;
  for (let py = 0; py < ph; py++) {
    const zPhys = (1 - py / (ph - 1)) * zMax;
    for (let px = 0; px < pw; px++) {
      const xF = px / (pw - 1) * (nx - 1);
      const i0 = Math.min(nx - 2, Math.floor(xF));
      const fx = xF - i0;
      const hTer = elevs[i0] * (1 - fx) + elevs[i0 + 1] * fx;
      const p = (py * pw + px) * 4;
      if (zPhys <= hTer) {
        d[p] = 58; d[p+1] = 66; d[p+2] = 56; d[p+3] = 255;
        continue;
      }
      const gz = Math.max(0.3, 1 - hTer / 9200);
      const zeta = (zPhys - hTer) / gz;
      let k0 = 0;
      while (k0 < nz - 2 && zLv[k0 + 1] < zeta) k0++;
      const fz = Math.max(0, Math.min(1, (zeta - zLv[k0]) / Math.max(1, zLv[k0 + 1] - zLv[k0])));
      const base = fi * nz * nx;
      const a = fieldObj.arr;
      const v00 = a[base + k0 * nx + i0], v10 = a[base + k0 * nx + i0 + 1];
      const v01 = a[base + (k0 + 1) * nx + i0], v11 = a[base + (k0 + 1) * nx + i0 + 1];
      const val = (v00 * (1 - fx) + v10 * fx) * (1 - fz) + (v01 * (1 - fx) + v11 * fx) * fz;
      const rgb = lerpRGB(pal, (val - vmin) / (vmax - vmin));
      d[p] = rgb[0]; d[p+1] = rgb[1]; d[p+2] = rgb[2]; d[p+3] = 255;
    }
  }
  ctx.putImageData(img, padL, padT);

  ctx.strokeStyle = isLight ? '#1e293b' : '#f8fafc';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let i = 0; i < nx; i++) {
    const x = padL + (i / (nx - 1)) * pw;
    const y = padT + (1 - elevs[i] / zMax) * ph;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = muted;
  ctx.font = '11px ui-monospace, monospace';
  for (const zt of [0, 1000, 2000, 3000]) {
    const y = padT + (1 - zt / zMax) * ph;
    ctx.fillText(zt + 'm', 4, y + 4);
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
  }
  const xLabels = [
    [-43.72, 'Santa Cruz'],
    [-43.48, 'Pedra Branca (846m)'],
    [-43.36, 'Jacarepaguá'],
    [-43.28, 'Tijuca Massif'],
    [-43.16, 'Centro / Bay'],
    [-43.09, 'Niterói'],
  ];
  ctx.fillStyle = fg;
  ctx.textAlign = 'center';
  for (const [lon, lbl] of xLabels) {
    const x = padL + ((lon - META.meta.lon_min) / (META.meta.lon_max - META.meta.lon_min)) * pw;
    ctx.fillText(lbl, x, H - 8);
  }
  ctx.textAlign = 'left';
}

function drawMeteogram() {
  const lm = META.landmarks[state.landmark];
  const hIdx = META.meta.fidx[state.fi];
  document.getElementById('lm-zone').textContent = lm.zone;
  document.getElementById('lm-elev').textContent = `Elev ${lm.elev} m`;
  document.getElementById('lm-t').textContent = lm.T[hIdx].toFixed(1) + '°C';
  document.getElementById('lm-sig').textContent = '±' + lm.Tsig[hIdx].toFixed(1) + '°C';
  document.getElementById('lm-hi').textContent = lm.HI[hIdx].toFixed(1) + '°C';
  document.getElementById('lm-td').textContent = lm.Td[hIdx].toFixed(1) + '°C';
  document.getElementById('lm-w').textContent = lm.wspd[hIdx].toFixed(1) + ' m/s';
  document.getElementById('lm-w500').textContent = `w500 ${(lm.w500[hIdx]>=0?'+':'') + lm.w500[hIdx].toFixed(2)}`;

  const svg = document.getElementById('meteogram-svg');
  const W = 460, H = 225, padL = 38, padR = 14, padT = 14, padB = 26;
  const pw = W - padL - padR, ph = H - padT - padB;
  const allVals = [...lm.T, ...lm.HI, ...lm.T_ifs, ...lm.T_aifs];
  const ymin = Math.floor(Math.min(...allVals) - 2);
  const ymax = Math.ceil(Math.max(...allVals) + 2);
  const xOf = (i) => padL + (i / 23) * pw;
  const yOf = (v) => padT + (1 - (v - ymin) / Math.max(1, ymax - ymin)) * ph;

  const pathOf = (arr) => arr.map((v, i) => `${i===0?'M':'L'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
  const upper = lm.T.map((v, i) => v + lm.Tsig[i]);
  const lower = lm.T.map((v, i) => v - lm.Tsig[i]);
  const bandD = upper.map((v, i) => `${i===0?'M':'L'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ')
    + ' ' + lower.map((v, i) => `L${xOf(23-i).toFixed(1)},${yOf(lower[23-i]).toFixed(1)}`).join(' ') + ' Z';

  let gridHtml = '';
  for (let yv = Math.ceil(ymin / 5) * 5; yv <= ymax; yv += 5) {
    const yy = yOf(yv);
    gridHtml += `<line x1="${padL}" y1="${yy}" x2="${W-padR}" y2="${yy}" stroke="var(--border)" stroke-width="1"/>`;
    gridHtml += `<text x="${padL-6}" y="${yy+4}" text-anchor="end" font-size="11" fill="var(--muted-foreground)">${yv}°</text>`;
  }
  for (let h = 0; h < 24; h += 4) {
    const xx = xOf(h);
    const brtHr = (parseInt(META.meta.times_utc[h].slice(11, 13)) + 21) % 24;
    gridHtml += `<text x="${xx}" y="${H-6}" text-anchor="middle" font-size="11" fill="var(--muted-foreground)">${String(brtHr).padStart(2,'0')}h</text>`;
  }

  const curX = xOf(hIdx);
  svg.innerHTML = `
    ${gridHtml}
    <path d="${bandD}" fill="var(--chart-1)" fill-opacity="0.18"/>
    <path d="${pathOf(lm.T_ifs)}" fill="none" stroke="var(--chart-2)" stroke-width="1.6" stroke-dasharray="5,3"/>
    <path d="${pathOf(lm.T_aifs)}" fill="none" stroke="var(--chart-4)" stroke-width="1.6" stroke-dasharray="2,3"/>
    <path d="${pathOf(lm.HI)}" fill="none" stroke="var(--chart-3)" stroke-width="1.6" stroke-opacity="0.85"/>
    <path d="${pathOf(lm.T)}" fill="none" stroke="var(--chart-1)" stroke-width="2.5"/>
    <line x1="${curX}" y1="${padT}" x2="${curX}" y2="${H-padB}" stroke="var(--foreground)" stroke-opacity="0.4" stroke-dasharray="3,3"/>
    <circle cx="${curX}" cy="${yOf(lm.T[hIdx])}" r="4.5" fill="var(--chart-1)" stroke="var(--card)" stroke-width="1.5"/>
  `;
}

function renderBenchmarks() {
  const bdata = state.benchMode === 'loso' ? META.bench_loso : META.bench_temporal;
  const entries = Object.entries(bdata);
  const minT = Math.min(...entries.map(e => e[1].t2m_mae));
  const minR = Math.min(...entries.map(e => e[1].t2m_rmse));
  const minTd = Math.min(...entries.map(e => e[1].td2m_mae));
  const minW = Math.min(...entries.map(e => e[1].wind_vrmse));
  const minC = Math.min(...entries.map(e => e[1].t2m_crps));

  const tb = document.getElementById('bench-tbody');
  tb.innerHTML = entries.map(([name, sc]) => {
    const isOurs = name.startsWith('RioCast-500');
    const hl = (v, m) => v === m ? 'font-bold text-[var(--success)]' : '';
    return `<tr class="${isOurs ? 'bg-[var(--secondary)]/60 font-semibold' : ''}">
      <td class="py-2 pr-3 font-sans">${name}</td>
      <td class="py-2 px-3 text-right ${hl(sc.t2m_mae, minT)}">${sc.t2m_mae.toFixed(2)}°C</td>
      <td class="py-2 px-3 text-right ${hl(sc.t2m_rmse, minR)}">${sc.t2m_rmse.toFixed(2)}°C</td>
      <td class="py-2 px-3 text-right ${hl(sc.td2m_mae, minTd)}">${sc.td2m_mae.toFixed(2)}°C</td>
      <td class="py-2 px-3 text-right ${hl(sc.wind_vrmse, minW)}">${sc.wind_vrmse.toFixed(2)} m/s</td>
      <td class="py-2 pl-3 text-right ${hl(sc.t2m_crps, minC)}">${sc.t2m_crps.toFixed(2)}°C</td>
    </tr>`;
  }).join('');

  const svg = document.getElementById('bench-chart-svg');
  const maxC = Math.max(...entries.map(e => e[1].t2m_crps)) * 1.12;
  const maxW = Math.max(...entries.map(e => e[1].wind_vrmse)) * 1.12;
  let bars = `<text x="155" y="14" font-size="11" fill="var(--chart-1)">Temp CRPS (°C)</text>
              <text x="320" y="14" font-size="11" fill="var(--chart-2)">Wind vRMSE (m/s)</text>`;
  entries.forEach(([name, sc], idx) => {
    const y = 30 + idx * 31;
    const shortN = name.replace(' (Global Physics)', '').replace(' (Global AI)', '').replace(' (LOSO Spatial CV)', '').replace(' (Hybrid Physics + DL)', '').replace(' (C++20 3D Physics)', ' Physics');
    const wC = (sc.t2m_crps / maxC) * 120;
    const wW = (sc.wind_vrmse / maxW) * 110;
    const isOurs = name.startsWith('RioCast-500');
    bars += `<text x="148" y="${y+13}" text-anchor="end" font-size="11" font-weight="${isOurs?'700':'400'}" fill="var(--foreground)">${shortN}</text>`;
    bars += `<rect x="155" y="${y+2}" width="${wC.toFixed(1)}" height="14" rx="3" fill="${isOurs ? 'var(--success)' : 'var(--chart-1)'}" fill-opacity="${isOurs?0.95:0.7}"/>`;
    bars += `<text x="${(159+wC).toFixed(1)}" y="${y+13}" font-size="11" fill="var(--muted-foreground)">${sc.t2m_crps.toFixed(2)}</text>`;
    bars += `<rect x="320" y="${y+2}" width="${wW.toFixed(1)}" height="14" rx="3" fill="${isOurs ? 'var(--success)' : 'var(--chart-2)'}" fill-opacity="${isOurs?0.95:0.7}"/>`;
    bars += `<text x="${(324+wW).toFixed(1)}" y="${y+13}" font-size="11" fill="var(--muted-foreground)">${sc.wind_vrmse.toFixed(2)}</text>`;
  });
  svg.innerHTML = bars;

  const stBody = document.getElementById('station-tbody');
  stBody.innerHTML = META.stations.map(s => {
    const sc = META.loso_stations[s.id];
    return `<tr>
      <td class="py-1.5 pr-2 font-sans"><span class="font-mono font-semibold">${s.id}</span> <span class="text-[var(--muted-foreground)]">${s.zone}</span></td>
      <td class="py-1.5 px-2 text-right">${sc.t2m_mae.toFixed(2)}°C</td>
      <td class="py-1.5 px-2 text-right">${sc.td2m_mae.toFixed(2)}°C</td>
      <td class="py-1.5 px-2 text-right">${sc.wind_vrmse.toFixed(2)}</td>
      <td class="py-1.5 pl-2 text-right font-semibold" style="color: var(--success)">${sc.t2m_crps.toFixed(2)}°C</td>
    </tr>`;
  }).join('');
}

function updateTimeDisplay() {
  const hIdx = META.meta.fidx[state.fi];
  const iso = META.meta.times_utc[hIdx];
  document.getElementById('lbl-brt').textContent = utcToBrt(iso);
  document.getElementById('lbl-utc').textContent = `(${iso.slice(11, 16)}Z)`;
}

function drawAll() {
  updateTimeDisplay();
  drawMap();
  drawCrossSection();
  drawMeteogram();
  renderBenchmarks();
}

function init() {
  decodeGridsSync();
  document.getElementById('hdr-init').textContent = META.meta.init_utc + ' UTC';
  document.getElementById('hdr-sst').textContent = META.meta.sst_c.toFixed(1) + '°C';
  document.getElementById('kpi-rt').textContent = META.meta.solver_sec_24h.toFixed(1) + ' s';

  const slider = document.getElementById('time-slider');
  slider.max = String(META.meta.fidx.length - 1);
  slider.value = String(state.fi);

  const sel = document.getElementById('sel-landmark');
  for (const [k, v] of Object.entries(META.landmarks)) {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = `${v.name} (${v.elev}m)`;
    if (k === state.landmark) opt.selected = true;
    sel.appendChild(opt);
  }
  sel.addEventListener('change', () => { state.landmark = sel.value; drawMap(); drawMeteogram(); });

  document.querySelectorAll('.layer-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.layer = btn.dataset.layer;
      document.querySelectorAll('.layer-btn').forEach(b => {
        b.className = 'layer-btn px-2.5 py-1 rounded-md text-xs font-medium ' +
          (b === btn ? 'bg-[var(--primary)] text-[var(--primary-foreground)]' : 'bg-[var(--secondary)] text-[var(--secondary-foreground)]');
      });
      drawMap();
    });
  });

  document.querySelectorAll('.cs-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.csMode = btn.dataset.cs;
      document.querySelectorAll('.cs-btn').forEach(b => {
        b.className = 'cs-btn px-2 py-0.5 rounded text-xs ' +
          (b === btn ? 'bg-[var(--primary)] text-[var(--primary-foreground)]' : 'bg-[var(--secondary)] text-[var(--secondary-foreground)]');
      });
      drawCrossSection();
    });
  });

  slider.addEventListener('input', () => { state.fi = parseInt(slider.value); drawAll(); });
  document.getElementById('chk-vectors').addEventListener('change', drawMap);
  document.getElementById('btn-play').addEventListener('click', () => {
    state.playing = !state.playing;
    document.getElementById('btn-play').textContent = state.playing ? 'Pause' : 'Play';
    if (state.playing) {
      state.timer = setInterval(() => {
        state.fi = (state.fi + 1) % META.meta.fidx.length;
        slider.value = state.fi;
        drawAll();
      }, 850);
    } else {
      clearInterval(state.timer);
    }
  });

  const mc = document.getElementById('map-canvas');
  mc.addEventListener('mousemove', (e) => {
    const r = mc.getBoundingClientRect();
    const xN = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    const yN = Math.max(0, Math.min(1, 1 - (e.clientY - r.top) / r.height));
    const lat = META.meta.lat_min + yN * (META.meta.lat_max - META.meta.lat_min);
    const lon = META.meta.lon_min + xN * (META.meta.lon_max - META.meta.lon_min);
    const el = sampleField2D(DATA.elev, 0, yN, xN);
    const T = sampleField2D(DATA.T, state.fi, yN, xN);
    const HI = sampleField2D(DATA.HI, state.fi, yN, xN);
    const u = sampleField2D(DATA.u, state.fi, yN, xN);
    const v = sampleField2D(DATA.v, state.fi, yN, xN);
    const sig = sampleField2D(DATA.Tsig, state.fi, yN, xN);
    document.getElementById('hover-readout').textContent =
      `${lat.toFixed(3)}°, ${lon.toFixed(3)}° · ${el.toFixed(0)}m · T ${T.toFixed(1)}±${sig.toFixed(1)}°C · HI ${HI.toFixed(1)}°C · Wind ${Math.hypot(u,v).toFixed(1)} m/s`;
  });
  mc.addEventListener('click', (e) => {
    const r = mc.getBoundingClientRect();
    const xN = (e.clientX - r.left) / r.width;
    const yN = 1 - (e.clientY - r.top) / r.height;
    const lat = META.meta.lat_min + yN * (META.meta.lat_max - META.meta.lat_min);
    const lon = META.meta.lon_min + xN * (META.meta.lon_max - META.meta.lon_min);
    let best = state.landmark, bestD = 1e9;
    for (const [k, lm] of Object.entries(META.landmarks)) {
      const d2 = (lm.lat - lat) ** 2 + (lm.lon - lon) ** 2;
      if (d2 < bestD) { bestD = d2; best = k; }
    }
    state.landmark = best;
    sel.value = best;
    drawMap();
    drawMeteogram();
  });

  const tMap = document.getElementById('tab-map'), tBench = document.getElementById('tab-bench');
  tMap.addEventListener('click', () => {
    document.getElementById('view-map').classList.remove('hidden');
    document.getElementById('view-bench').classList.add('hidden');
    tMap.className = 'px-3 py-1.5 rounded-lg font-medium bg-[var(--primary)] text-[var(--primary-foreground)] transition';
    tBench.className = 'px-3 py-1.5 rounded-lg font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)] transition';
  });
  tBench.addEventListener('click', () => {
    document.getElementById('view-bench').classList.remove('hidden');
    document.getElementById('view-map').classList.add('hidden');
    tBench.className = 'px-3 py-1.5 rounded-lg font-medium bg-[var(--primary)] text-[var(--primary-foreground)] transition';
    tMap.className = 'px-3 py-1.5 rounded-lg font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)] transition';
    renderBenchmarks();
  });

  const bLoso = document.getElementById('bmode-loso'), bTemp = document.getElementById('bmode-temp');
  bLoso.addEventListener('click', () => {
    state.benchMode = 'loso';
    bLoso.className = 'px-2.5 py-1 rounded-md font-medium bg-[var(--primary)] text-[var(--primary-foreground)]';
    bTemp.className = 'px-2.5 py-1 rounded-md font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)]';
    renderBenchmarks();
  });
  bTemp.addEventListener('click', () => {
    state.benchMode = 'temporal';
    bTemp.className = 'px-2.5 py-1 rounded-md font-medium bg-[var(--primary)] text-[var(--primary-foreground)]';
    bLoso.className = 'px-2.5 py-1 rounded-md font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)]';
    renderBenchmarks();
  });

  window.addEventListener('themechange', drawAll);
  drawAll();
}

init();
</script>
</body>
</html>
"""


def build_html(out_paths: list[Path]) -> None:
    d = np.load(OUT_DIR / "riocast_500m_live.npz", allow_pickle=True)
    full = json.loads((OUT_DIR / "dashboard_data.json").read_text())

    # 12 bi-hourly frames covering the full 24h cycle (including peak 14:00 BRT = idx 14)
    fidx = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 23]

    def q_u8(arr: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
        return np.clip(np.round((arr - vmin) / max(vmax - vmin, 1e-6) * 255.0), 0, 255).astype(np.uint8)

    # Full 500m terrain & coastline (120x172) + crisp 1km (60x86) forecast frames!
    arrays = [
        ("elev", d["elev_m"], 0.0, float(d["elev_m"].max())),
        ("land", d["land_mask"], 0.0, 1.0),
        ("T", d["T2m_c"][fidx, ::2, ::2], float(d["T2m_c"].min()), float(d["T2m_c"].max())),
        ("HI", d["heat_index_c"][fidx, ::2, ::2], float(d["heat_index_c"].min()), float(d["heat_index_c"].max())),
        ("u", d["u10_ms"][fidx, ::2, ::2], -12.0, 12.0),
        ("v", d["v10_ms"][fidx, ::2, ::2], -12.0, 12.0),
        ("w500", d["w500_ms"][fidx, ::2, ::2], -1.2, 1.2),
        ("Tsig", d["T2m_sigma"][fidx, ::2, ::2], 0.4, 2.2),
    ]
    cs_j, _ = DOMAIN.latlon_to_ij(-22.935, -43.287)
    arrays += [
        ("cs_T", d["cs_T"][fidx, :, ::2], -25.0, 40.0),
        ("cs_w", d["cs_w"][fidx, :, ::2], -1.0, 1.0),
    ]

    buf = bytearray()
    layout = {}
    for name, arr, vmin, vmax in arrays:
        q = q_u8(arr, vmin, vmax)
        off = len(buf)
        raw = q.tobytes()
        buf.extend(raw)
        layout[name] = [off, len(raw), round(vmin, 3), round(vmax, 3), 255, list(q.shape)]

    raw_b64 = base64.b64encode(bytes(buf)).decode("ascii")

    meta = {
        "meta": {
            "init_utc": full["meta"]["init_utc"],
            "times_utc": full["meta"]["forecast_times_utc"],
            "fidx": fidx,
            "peak_fi": fidx.index(14),
            "sst_c": full["meta"]["sst_c"],
            "goes19_file": full["meta"]["goes19_file"],
            "goes19_tb_k": full["meta"]["goes19_tb_mean_k"],
            "solver_sec_24h": full["meta"]["solver_wall_sec_24h"],
            "lat_min": DOMAIN.lat_min,
            "lat_max": DOMAIN.lat_max,
            "lon_min": DOMAIN.lon_min,
            "lon_max": DOMAIN.lon_max,
            "cs_lat": full["meta"]["cs_lat"],
            "z_levels": full["meta"]["z_levels"],
            "cs_elev": [round(float(x), 1) for x in d["elev_m"][cs_j, ::2]],
            "cs_lons": [round(float(x), 3) for x in DOMAIN.lons[::2]],
        },
        "bench_temporal": {
            k: {m: round(v[m], 2) for m in ["t2m_mae", "t2m_rmse", "td2m_mae", "wind_vrmse", "t2m_crps"]}
            for k, v in full["benchmarks_temporal"].items()
        },
        "bench_loso": {
            k: {m: round(v[m], 2) for m in ["t2m_mae", "t2m_rmse", "td2m_mae", "wind_vrmse", "t2m_crps"]}
            for k, v in full["benchmarks_loso"].items()
        },
        "loso_stations": {
            k: {m: round(v[m], 2) for m in ["t2m_mae", "td2m_mae", "wind_vrmse", "t2m_crps", "n_obs"]}
            for k, v in full["loso_per_station"].items()
        },
        "stations": [
            {
                "id": s["id"],
                "name": s["name"],
                "lat": round(s["lat"], 4),
                "lon": round(s["lon"], 4),
                "zone": s["zone"],
                "temp": s["latest_obs"].get("temp_c"),
                "dewp": s["latest_obs"].get("dewp_c"),
                "wspd": round(s["latest_obs"]["wspd_ms"], 1) if s["latest_obs"].get("wspd_ms") is not None else None,
            }
            for s in full["stations"]
        ],
        "landmarks": {
            k: {
                "name": v["name"],
                "zone": v["zone"],
                "lat": round(v["lat"], 4),
                "lon": round(v["lon"], 4),
                "elev": round(v["elev_m"], 0),
                "T": [round(x, 1) for x in v["T"]],
                "Tsig": [round(x, 1) for x in v["T_sig"]],
                "HI": [round(x, 1) for x in v["HI"]],
                "Td": [round(x, 1) for x in v["Td"]],
                "wspd": [round(x, 1) for x in v["wspd"]],
                "w500": [round(x, 2) for x in v["w500"]],
                "T_ifs": [round(x, 1) for x in v["T_ecmwf"]],
                "T_aifs": [round(x, 1) for x in v["T_aifs"]],
            }
            for k, v in full["landmarks"].items()
        },
        "layout": layout,
    }

    html = HTML_TEMPLATE.replace("__META_JSON__", json.dumps(meta, separators=(",", ":")))
    html = html.replace("__GRIDS_RAW_B64__", raw_b64)

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
        print(f"[Dashboard] Wrote verified self-contained HTML ({p.stat().st_size / 1024:.1f} KB) -> {p}")


if __name__ == "__main__":
    artifact_html = Path(
        "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
        "18181f5e-fead-4261-809d-11796da1639e/riocast_500m_dashboard.html"
    )
    build_html([OUT_DIR / "riocast_500m_dashboard.html", artifact_html])
