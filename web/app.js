// ============================================================================
// DriftMaster WebAssembly — Three.js Renderer + Rust driftmaster-core WASM
// ============================================================================

import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.165.0/build/three.module.js";

const ARCHETYPE_NAMES = [
  "Alpine Pass",
  "Glacier Basin",
  "Highland Ridge",
  "Foothill Canyon",
  "Meadow Valley",
];

// ----------------------------------------------------------------------------
// 1. Load Rust WebAssembly Module (driftmaster-core @ 300 Hz)
// ----------------------------------------------------------------------------
const loaderStatus = document.getElementById("loader-status");
const loadingOverlay = document.getElementById("loading-overlay");

async function loadWasm() {
  const url = "./pkg/driftmaster_wasm.wasm";
  try {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
    let result;
    if (WebAssembly.instantiateStreaming) {
      try {
        result = await WebAssembly.instantiateStreaming(resp.clone(), {});
      } catch {
        const bytes = await resp.arrayBuffer();
        result = await WebAssembly.instantiate(bytes, {});
      }
    } else {
      const bytes = await resp.arrayBuffer();
      result = await WebAssembly.instantiate(bytes, {});
    }
    return result.instance.exports;
  } catch (err) {
    loaderStatus.textContent = `WASM load error: ${err.message} (serve via HTTP, e.g. python3 -m http.server)`;
    throw err;
  }
}

const wasm = await loadWasm();
const memory = wasm.memory;

// Start in 1:8 Traxxas Summit on scaled Classic RC circuit (press [T] for 1:1 WRC, [P] for AI Pilot)
let presetId = 1;
let trackSeed = 0;
let lowGear = false;
let tLock = false;
let autopilotOn = false;
let camMode = "chase"; // "chase" | "hood"

wasm.sim_init(presetId, trackSeed);

function getStateView() {
  return new Float32Array(memory.buffer, wasm.sim_state_ptr(), wasm.sim_state_len());
}
function getSetupView() {
  return new Float32Array(memory.buffer, wasm.sim_setup_ptr(), wasm.sim_setup_len());
}

// ----------------------------------------------------------------------------
// 2. Three.js Scene, Alpine Daylight, Procedural Textures
// ----------------------------------------------------------------------------
const viewport = document.getElementById("viewport");
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x88bde8);
scene.fog = new THREE.Fog(0xa8cce8, 120, 750);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
viewport.appendChild(renderer.domElement);

const camera = new THREE.PerspectiveCamera(65, window.innerWidth / window.innerHeight, 0.05, 1600);

const hemiLight = new THREE.HemisphereLight(0xd8ecff, 0x3b4a33, 0.92);
scene.add(hemiLight);

const sunLight = new THREE.DirectionalLight(0xfff6e5, 2.2);
sunLight.position.set(60, 95, 50);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(2048, 2048);
sunLight.shadow.bias = -0.0005;
scene.add(sunLight);
scene.add(sunLight.target);

function makeRoadDetailTexture() {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#dcdcdc";
  ctx.fillRect(0, 0, 256, 256);
  // Subtle aggregate grain
  for (let i = 0; i < 4200; i++) {
    const v = 195 + ((i * 97) % 50);
    ctx.fillStyle = `rgb(${v},${v},${v})`;
    ctx.fillRect((i * 73) % 256, (i * 137) % 256, 2, 2);
  }
  // Crisp white edge lines & dashed centerline
  ctx.fillStyle = "rgba(255,255,255,0.65)";
  ctx.fillRect(6, 0, 5, 256);
  ctx.fillRect(245, 0, 5, 256);
  ctx.fillStyle = "rgba(255,255,255,0.38)";
  ctx.fillRect(126, 20, 4, 96);
  ctx.fillRect(126, 148, 4, 96);

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

function makeCheckerTexture() {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 64;
  const ctx = c.getContext("2d");
  const sq = 16;
  for (let y = 0; y < 4; y++) {
    for (let x = 0; x < 16; x++) {
      ctx.fillStyle = (x + y) % 2 === 0 ? "#f4f6f8" : "#15181d";
      ctx.fillRect(x * sq, y * sq, sq, sq);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const roadDetailTex = makeRoadDetailTexture();
const checkerTex = makeCheckerTexture();

// ----------------------------------------------------------------------------
// 3. Build Track Meshes Directly From Rust WASM Memory
// ----------------------------------------------------------------------------
const trackGroup = new THREE.Group();
scene.add(trackGroup);

function buildWasmGeometry(kind, withUv) {
  const posLen = wasm.mesh_pos_len(kind);
  const idxLen = wasm.mesh_idx_len(kind);
  const pos = new Float32Array(memory.buffer, wasm.mesh_pos_ptr(kind), posLen).slice();
  const norm = new Float32Array(memory.buffer, wasm.mesh_norm_ptr(kind), posLen).slice();
  const col = new Float32Array(memory.buffer, wasm.mesh_col_ptr(kind), posLen).slice();
  const idx = new Uint32Array(memory.buffer, wasm.mesh_idx_ptr(kind), idxLen).slice();

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(norm, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  if (withUv) {
    const uvLen = wasm.mesh_uv_len(kind);
    const uv = new Float32Array(memory.buffer, wasm.mesh_uv_ptr(kind), uvLen).slice();
    geo.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  }
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  return geo;
}

function rebuildTrackScene() {
  while (trackGroup.children.length > 0) {
    const obj = trackGroup.children.pop();
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material && obj.material !== roadMat && obj.material !== curbMat && obj.material !== terrainMat) {
      obj.material.dispose();
    }
  }

  const roadMesh = new THREE.Mesh(buildWasmGeometry(0, true), roadMat);
  roadMesh.receiveShadow = true;
  trackGroup.add(roadMesh);

  const curbMesh = new THREE.Mesh(buildWasmGeometry(1, false), curbMat);
  curbMesh.castShadow = true;
  curbMesh.receiveShadow = true;
  trackGroup.add(curbMesh);

  const terrMesh = new THREE.Mesh(buildWasmGeometry(2, false), terrainMat);
  terrMesh.receiveShadow = true;
  trackGroup.add(terrMesh);

  // Start/Finish checkered line + overhead gantry arch scaled to track
  const st = getStateView();
  const ts = st[29];
  const sx = st[44], sy = st[45], sz = st[46], syaw = st[47], sw = st[48];

  const stripGeo = new THREE.PlaneGeometry(sw * 0.96, 3.0 * ts);
  stripGeo.rotateX(-Math.PI / 2);
  const strip = new THREE.Mesh(
    stripGeo,
    new THREE.MeshStandardMaterial({ map: checkerTex, roughness: 0.85, side: THREE.DoubleSide })
  );
  strip.position.set(sx, sy + Math.max(0.01, 0.03 * ts), sz);
  strip.rotation.y = syaw;
  trackGroup.add(strip);

  // Sleek Start/Finish Gantry Arch
  const gantry = new THREE.Group();
  const pillarMat = new THREE.MeshStandardMaterial({ color: 0x202732, metalness: 0.4, roughness: 0.5 });
  const bannerMat = new THREE.MeshStandardMaterial({ color: 0xd92626, roughness: 0.4 });
  const postH = 6.2 * ts;
  const postR = 0.28 * ts;
  const halfSpan = sw * 0.5 + 1.3 * ts;
  for (const side of [-1, 1]) {
    const post = new THREE.Mesh(new THREE.BoxGeometry(postR * 2, postH, postR * 2), pillarMat);
    post.position.set(side * halfSpan, postH * 0.5, 0);
    post.castShadow = true;
    gantry.add(post);
  }
  const beam = new THREE.Mesh(new THREE.BoxGeometry(halfSpan * 2 + postR * 2, 1.15 * ts, 0.65 * ts), bannerMat);
  beam.position.set(0, postH, 0);
  beam.castShadow = true;
  gantry.add(beam);
  gantry.position.set(sx, sy, sz);
  gantry.rotation.y = syaw;
  trackGroup.add(gantry);

  // Adjust fog & shadow frustum cleanly to 1:8 RC vs 1:1 WRC scale
  scene.fog.near = 140 * ts;
  scene.fog.far = 920 * ts;
  const sSpan = Math.max(12, 52 * ts);
  sunLight.shadow.camera.left = -sSpan;
  sunLight.shadow.camera.right = sSpan;
  sunLight.shadow.camera.top = sSpan;
  sunLight.shadow.camera.bottom = -sSpan;
  sunLight.shadow.camera.near = 1;
  sunLight.shadow.camera.far = Math.max(80, 260 * ts);
  sunLight.shadow.camera.updateProjectionMatrix();

  updateTrackHeaderLabel();
}

const roadMat = new THREE.MeshStandardMaterial({
  map: roadDetailTex,
  vertexColors: true,
  roughness: 0.82,
  metalness: 0.04,
  side: THREE.DoubleSide,
});

const curbMat = new THREE.MeshStandardMaterial({
  vertexColors: true,
  roughness: 0.55,
  side: THREE.DoubleSide,
});

const terrainMat = new THREE.MeshStandardMaterial({
  vertexColors: true,
  roughness: 0.96,
  metalness: 0.02,
  side: THREE.DoubleSide,
});

// ----------------------------------------------------------------------------
// 4. Stylized 3D Vehicle Mesh (1:8 Traxxas Summit & 1:1 WRC Rallycross)
// ----------------------------------------------------------------------------
const carRoot = new THREE.Group();
scene.add(carRoot);
const chassisGroup = new THREE.Group();
carRoot.add(chassisGroup);
const wheelGroups = [0, 1, 2, 3].map(() => {
  const g = new THREE.Group();
  carRoot.add(g);
  return g;
});

function rebuildVehicleVisual() {
  chassisGroup.clear();
  wheelGroups.forEach((g) => g.clear());

  const st = getStateView();
  const isRc = st[24] > 0.5;
  const hx = st[39], hy = st[40], hz = st[41];
  const r = st[50 + 5];

  const redBody = new THREE.MeshStandardMaterial({ color: isRc ? 0xe02622 : 0x1e5ce0, roughness: 0.32, metalness: 0.25 });
  const darkTrim = new THREE.MeshStandardMaterial({ color: 0x1b2028, roughness: 0.65, metalness: 0.35 });
  const glassMat = new THREE.MeshStandardMaterial({ color: 0x101c2b, roughness: 0.15, metalness: 0.65 });
  const lightMat = new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0xc8eeff, emissiveIntensity: 1.8 });
  const tailMat = new THREE.MeshStandardMaterial({ color: 0xff2222, emissive: 0xff1e1e, emissiveIntensity: 1.4 });

  if (isRc) {
    // 1:8 Traxxas Summit monster-trail body + ExoCage + roof LED bar + Jetson TX2 module
    const lower = new THREE.Mesh(new THREE.BoxGeometry(hx * 1.45, hy * 1.3, hz * 1.88), darkTrim);
    lower.position.y = hy * 0.25;
    lower.castShadow = true;
    chassisGroup.add(lower);

    const body = new THREE.Mesh(new THREE.BoxGeometry(hx * 1.75, hy * 1.45, hz * 1.78), redBody);
    body.position.set(0, hy * 1.15, 0.01);
    body.castShadow = true;
    chassisGroup.add(body);

    const cab = new THREE.Mesh(new THREE.BoxGeometry(hx * 1.42, hy * 1.35, hz * 0.82), redBody);
    cab.position.set(0, hy * 2.25, -hz * 0.08);
    cab.castShadow = true;
    chassisGroup.add(cab);

    const windshield = new THREE.Mesh(new THREE.BoxGeometry(hx * 1.28, hy * 0.95, hz * 0.58), glassMat);
    windshield.position.set(0, hy * 2.30, -hz * 0.02);
    chassisGroup.add(windshield);

    // Roof LED bar + Jetson TX2 camera pod
    const ledBar = new THREE.Mesh(new THREE.BoxGeometry(hx * 1.15, hy * 0.26, hy * 0.24), lightMat);
    ledBar.position.set(0, hy * 3.02, hz * 0.28);
    chassisGroup.add(ledBar);

    // Rear wing / ExoCage rails
    const wing = new THREE.Mesh(new THREE.BoxGeometry(hx * 1.65, hy * 0.20, hz * 0.26), darkTrim);
    wing.position.set(0, hy * 2.75, -hz * 0.78);
    wing.castShadow = true;
    chassisGroup.add(wing);

    // Headlights & tail lights
    for (const s of [-1, 1]) {
      const hl = new THREE.Mesh(new THREE.BoxGeometry(hx * 0.36, hy * 0.34, 0.015), lightMat);
      hl.position.set(s * hx * 0.52, hy * 1.28, hz * 0.90);
      chassisGroup.add(hl);
      const tl = new THREE.Mesh(new THREE.BoxGeometry(hx * 0.36, hy * 0.28, 0.015), tailMat);
      tl.position.set(s * hx * 0.52, hy * 1.25, -hz * 0.89);
      chassisGroup.add(tl);
    }
  } else {
    // 1:1 WRC Rallycross Hatchback
    const lower = new THREE.Mesh(new THREE.BoxGeometry(hx * 1.98, hy * 2.1, hz * 2.02), redBody);
    lower.position.y = hy * 0.85;
    lower.castShadow = true;
    chassisGroup.add(lower);

    const cabin = new THREE.Mesh(new THREE.BoxGeometry(hx * 1.56, hy * 1.85, hz * 0.96), glassMat);
    cabin.position.set(0, hy * 2.45, -hz * 0.10);
    cabin.castShadow = true;
    chassisGroup.add(cabin);

    const roof = new THREE.Mesh(new THREE.BoxGeometry(hx * 1.50, hy * 0.22, hz * 0.74), redBody);
    roof.position.set(0, hy * 3.42, -hz * 0.14);
    chassisGroup.add(roof);

    const wing = new THREE.Mesh(new THREE.BoxGeometry(hx * 1.85, hy * 0.24, hz * 0.24), darkTrim);
    wing.position.set(0, hy * 3.25, -hz * 0.90);
    wing.castShadow = true;
    chassisGroup.add(wing);

    for (const s of [-1, 1]) {
      const hl = new THREE.Mesh(new THREE.BoxGeometry(hx * 0.38, hy * 0.35, 0.05), lightMat);
      hl.position.set(s * hx * 0.62, hy * 1.15, hz * 1.02);
      chassisGroup.add(hl);
      const tl = new THREE.Mesh(new THREE.BoxGeometry(hx * 0.38, hy * 0.30, 0.05), tailMat);
      tl.position.set(s * hx * 0.62, hy * 1.20, -hz * 1.02);
      chassisGroup.add(tl);
    }
  }

  // Wheels (7.1" x 3.8" wide Canyon ATs for Summit, 0.33 m tarmac/gravel rally tires for WRC)
  const tireW = isRc ? 0.096 : 0.265;
  const tireMat = new THREE.MeshStandardMaterial({ color: 0x17191d, roughness: 0.90 });
  const rimMat = new THREE.MeshStandardMaterial({ color: isRc ? 0x9aa4b0 : 0xf2c94c, metalness: 0.65, roughness: 0.28 });
  const spokeMat = new THREE.MeshStandardMaterial({ color: 0x262c34, metalness: 0.5, roughness: 0.4 });

  for (let wi = 0; wi < 4; wi++) {
    const tireGeo = new THREE.CylinderGeometry(r, r, tireW, 20);
    tireGeo.rotateZ(Math.PI / 2);
    const tire = new THREE.Mesh(tireGeo, tireMat);
    tire.castShadow = true;
    wheelGroups[wi].add(tire);

    const rimGeo = new THREE.CylinderGeometry(r * 0.56, r * 0.56, tireW * 1.02, 12);
    rimGeo.rotateZ(Math.PI / 2);
    wheelGroups[wi].add(new THREE.Mesh(rimGeo, rimMat));

    // Visual spoke cross so wheel spin is unmistakably visible!
    const spoke = new THREE.Mesh(new THREE.BoxGeometry(tireW * 1.05, r * 1.05, r * 0.16), spokeMat);
    wheelGroups[wi].add(spoke);
  }
}

// ----------------------------------------------------------------------------
// 5. Persistent Surface-Aware Ground Tire Skid Marks (Single Ring Buffer)
// ----------------------------------------------------------------------------
const MAX_SKID_QUADS = 3000;
const skidPos = new Float32Array(MAX_SKID_QUADS * 4 * 3);
const skidNorm = new Float32Array(MAX_SKID_QUADS * 4 * 3);
const skidCol = new Float32Array(MAX_SKID_QUADS * 4 * 4);
const skidIdx = new Uint32Array(MAX_SKID_QUADS * 6);
for (let q = 0; q < MAX_SKID_QUADS; q++) {
  const b = q * 4;
  skidIdx[q * 6] = b;
  skidIdx[q * 6 + 1] = b + 2;
  skidIdx[q * 6 + 2] = b + 1;
  skidIdx[q * 6 + 3] = b + 1;
  skidIdx[q * 6 + 4] = b + 2;
  skidIdx[q * 6 + 5] = b + 3;
}
const skidGeo = new THREE.BufferGeometry();
skidGeo.setAttribute("position", new THREE.BufferAttribute(skidPos, 3));
skidGeo.setAttribute("normal", new THREE.BufferAttribute(skidNorm, 3));
skidGeo.setAttribute("color", new THREE.BufferAttribute(skidCol, 4));
skidGeo.setIndex(new THREE.BufferAttribute(skidIdx, 1));
const skidMesh = new THREE.Mesh(
  skidGeo,
  new THREE.MeshBasicMaterial({
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
  })
);
skidMesh.frustumCulled = false;
scene.add(skidMesh);

// ----------------------------------------------------------------------------
// 5b. Live Tesla FSD 3D AR Predicted Road Corridor (RoadVisionNet CNN Output)
// ----------------------------------------------------------------------------
const MAX_FSD_PTS = 32;
const fsdCenterPos = new Float32Array(MAX_FSD_PTS * 3);
const fsdLeftPos = new Float32Array(MAX_FSD_PTS * 3);
const fsdRightPos = new Float32Array(MAX_FSD_PTS * 3);
const fsdCenterCol = new Float32Array(MAX_FSD_PTS * 3);

function makeFsdLine(posArr, colArr, fallbackHex) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
  if (colArr) geo.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
  geo.setDrawRange(0, 0);
  const mat = new THREE.LineBasicMaterial({
    color: colArr ? 0xffffff : fallbackHex,
    vertexColors: !!colArr,
    transparent: true,
    opacity: colArr ? 0.95 : 0.72,
    depthTest: true,
  });
  const line = new THREE.Line(geo, mat);
  line.frustumCulled = false;
  scene.add(line);
  return line;
}

const fsdCenterLine = makeFsdLine(fsdCenterPos, fsdCenterCol, 0x28e5ff);
const fsdLeftLine = makeFsdLine(fsdLeftPos, null, 0x38f2a8);
const fsdRightLine = makeFsdLine(fsdRightPos, null, 0x38f2a8);

function updateFsdArOverlay(st) {
  if (!autopilotOn) {
    fsdCenterLine.geometry.setDrawRange(0, 0);
    fsdLeftLine.geometry.setDrawRange(0, 0);
    fsdRightLine.geometry.setDrawRange(0, 0);
    return;
  }
  const len = wasm.fsd_road_len();
  const n = Math.min(MAX_FSD_PTS, Math.floor(len / 5));
  if (n < 2) {
    fsdCenterLine.geometry.setDrawRange(0, 0);
    fsdLeftLine.geometry.setDrawRange(0, 0);
    fsdRightLine.geometry.setDrawRange(0, 0);
    return;
  }
  const buf = new Float32Array(memory.buffer, wasm.fsd_road_ptr(), len);

  const fwd = new THREE.Vector3(0, 0, 1).applyQuaternion(carRoot.quaternion);
  fwd.y = 0;
  if (fwd.lengthSq() > 1e-4) fwd.normalize();
  else fwd.set(0, 0, 1);
  // +X is left in our right-handed Y-up, Z-forward frame: Y x fwd = (fwd.z, 0, -fwd.x)
  const lx = fwd.z;
  const lz = -fwd.x;

  // Ground reference directly beneath the car
  let groundY = st[1] - st[27];
  let gSum = 0, gCnt = 0;
  for (let wi = 0; wi < 4; wi++) {
    const b = 50 + wi * 19;
    if (st[b + 10] > 0.5) {
      gSum += st[b + 14];
      gCnt++;
    }
  }
  if (gCnt > 0) groundY = gSum / gCnt;

  for (let i = 0; i < n; i++) {
    const z = buf[i * 5];
    const x = buf[i * 5 + 1];
    const y = buf[i * 5 + 2];
    const w = buf[i * 5 + 3];
    const surf = Math.round(buf[i * 5 + 4]);

    const cx = st[0] + fwd.x * z + lx * x;
    const cy = groundY + y + 0.22;
    const cz = st[2] + fwd.z * z + lz * x;
    const hw = w * 0.5;

    fsdCenterPos[i * 3] = cx;
    fsdCenterPos[i * 3 + 1] = cy + 0.06;
    fsdCenterPos[i * 3 + 2] = cz;

    fsdLeftPos[i * 3] = cx + lx * hw;
    fsdLeftPos[i * 3 + 1] = cy;
    fsdLeftPos[i * 3 + 2] = cz + lz * hw;

    fsdRightPos[i * 3] = cx - lx * hw;
    fsdRightPos[i * 3 + 1] = cy;
    fsdRightPos[i * 3 + 2] = cz - lz * hw;

    if (surf === 0) {
      fsdCenterCol[i * 3] = 0.16; fsdCenterCol[i * 3 + 1] = 0.90; fsdCenterCol[i * 3 + 2] = 1.00;
    } else if (surf === 1) {
      fsdCenterCol[i * 3] = 1.00; fsdCenterCol[i * 3 + 1] = 0.68; fsdCenterCol[i * 3 + 2] = 0.22;
    } else {
      fsdCenterCol[i * 3] = 0.72; fsdCenterCol[i * 3 + 1] = 0.94; fsdCenterCol[i * 3 + 2] = 1.00;
    }
  }

  fsdCenterLine.geometry.attributes.position.needsUpdate = true;
  fsdCenterLine.geometry.attributes.color.needsUpdate = true;
  fsdLeftLine.geometry.attributes.position.needsUpdate = true;
  fsdRightLine.geometry.attributes.position.needsUpdate = true;
  fsdCenterLine.geometry.setDrawRange(0, n);
  fsdLeftLine.geometry.setDrawRange(0, n);
  fsdRightLine.geometry.setDrawRange(0, n);
}

let skidCursor = 0;
let prevSkid = [null, null, null, null];

function clearSkidMarks() {
  skidPos.fill(-10000);
  skidCol.fill(0);
  skidCursor = 0;
  prevSkid = [null, null, null, null];
  skidGeo.attributes.position.needsUpdate = true;
  skidGeo.attributes.color.needsUpdate = true;
}

function pushSkidQuad(a, b) {
  const v = skidCursor * 4;
  const p = v * 3;
  const c = v * 4;
  skidPos.set([a.l.x, a.l.y, a.l.z, a.r.x, a.r.y, a.r.z, b.l.x, b.l.y, b.l.z, b.r.x, b.r.y, b.r.z], p);
  skidNorm.set([a.n.x, a.n.y, a.n.z, a.n.x, a.n.y, a.n.z, b.n.x, b.n.y, b.n.z, b.n.x, b.n.y, b.n.z], p);
  skidCol.set([...a.col, ...a.col, ...b.col, ...b.col], c);
  skidCursor = (skidCursor + 1) % MAX_SKID_QUADS;
  skidGeo.attributes.position.needsUpdate = true;
  skidGeo.attributes.normal.needsUpdate = true;
  skidGeo.attributes.color.needsUpdate = true;
}

const _tmpV1 = new THREE.Vector3();
const _tmpV2 = new THREE.Vector3();
const _tmpSide = new THREE.Vector3();

function updateSkidMarks(st) {
  const isRc = st[24] > 0.5;
  const speed = st[7] / 3.6;
  const baseHalfW = isRc ? 0.052 : 0.145;
  const lift = isRc ? 0.008 : 0.022;
  const minStep = isRc ? 0.045 : 0.18;
  const maxJump = isRc ? 0.90 : 3.5;

  for (let wi = 0; wi < 4; wi++) {
    const base = 50 + wi * 19;
    const grounded = st[base + 10] > 0.5;
    const load = st[base + 9];
    if (!grounded || load < 1.0) {
      prevSkid[wi] = null;
      continue;
    }

    const n = new THREE.Vector3(st[base + 16], st[base + 17], st[base + 18]);
    const center = new THREE.Vector3(st[base + 13], st[base + 14], st[base + 15]).addScaledVector(n, lift);
    const slipRatio = Math.abs(st[base + 11]);
    const slipAngle = Math.abs(st[base + 12]);
    const slip = Math.min(3.0, slipAngle * 2.15 + slipRatio * 1.45);
    const loadRef = wi < 2 ? st[130] : st[131];
    const loadMul = Math.min(1.35, Math.max(0.25, load / Math.max(1.0, loadRef)));
    const surf = Math.round(st[126 + wi]);

    let rgb = [0.03, 0.03, 0.04];
    let alpha = 0.0;
    if (speed > (isRc ? 0.25 : 0.5) || slipRatio > 0.35) {
      if (surf === 0) {
        const t = Math.min(1.0, Math.max(0.0, (slip - 0.14) / 0.65));
        alpha = Math.min(0.86, Math.pow(t, 0.85) * 0.84 * loadMul);
      } else if (surf === 1) {
        const t = Math.min(1.0, slip / 0.75);
        rgb = [0.28 - 0.09 * t, 0.18 - 0.06 * t, 0.09 - 0.03 * t];
        alpha = Math.min(0.80, (0.22 + 0.56 * t) * loadMul);
      } else {
        const t = Math.min(1.0, slip / 0.75);
        rgb = [0.46 - 0.10 * t, 0.55 - 0.10 * t, 0.68 - 0.08 * t];
        alpha = Math.min(0.78, (0.30 + 0.46 * t) * loadMul);
      }
    }

    const halfW = baseHalfW * (1.0 + 0.28 * Math.min(1.0, slip / 1.4));
    const col = [rgb[0], rgb[1], rgb[2], alpha];

    if (alpha < 0.035) {
      if (prevSkid[wi]) {
        const prev = prevSkid[wi];
        _tmpV1.subVectors(center, prev.c);
        const dist = _tmpV1.length();
        if (dist >= minStep * 0.5 && dist < maxJump) {
          _tmpV1.addScaledVector(n, -_tmpV1.dot(n)).normalize();
          _tmpSide.crossVectors(n, _tmpV1).normalize();
          if (_tmpSide.lengthSq() > 0.1) {
            pushSkidQuad(prev, {
              l: center.clone().addScaledVector(_tmpSide, halfW),
              r: center.clone().addScaledVector(_tmpSide, -halfW),
              c: center,
              n,
              col: [rgb[0], rgb[1], rgb[2], 0.0],
            });
          }
        }
        prevSkid[wi] = null;
      }
      continue;
    }

    const prev = prevSkid[wi];
    if (!prev) {
      _tmpV2.set(0, 0, 1).applyQuaternion(carRoot.quaternion);
      _tmpV2.addScaledVector(n, -_tmpV2.dot(n)).normalize();
      _tmpSide.crossVectors(n, _tmpV2).normalize();
      if (_tmpSide.lengthSq() > 0.1) {
        prevSkid[wi] = {
          l: center.clone().addScaledVector(_tmpSide, halfW),
          r: center.clone().addScaledVector(_tmpSide, -halfW),
          c: center,
          n,
          col: [rgb[0], rgb[1], rgb[2], 0.0],
        };
      }
    } else {
      _tmpV1.subVectors(center, prev.c);
      const dist = _tmpV1.length();
      if (dist > maxJump) {
        prevSkid[wi] = null;
        continue;
      }
      if (dist < minStep) continue;
      _tmpV1.addScaledVector(n, -_tmpV1.dot(n)).normalize();
      _tmpSide.crossVectors(n, _tmpV1).normalize();
      if (_tmpSide.lengthSq() < 0.1) continue;
      const curr = {
        l: center.clone().addScaledVector(_tmpSide, halfW),
        r: center.clone().addScaledVector(_tmpSide, -halfW),
        c: center,
        n,
        col,
      };
      pushSkidQuad(prev, curr);
      prevSkid[wi] = curr;
    }
  }
}

// ----------------------------------------------------------------------------
// 6. Lightweight WebAudio Engine / Brushless Synth ([U] mute)
// ----------------------------------------------------------------------------
let audioCtx = null;
let osc1 = null;
let osc2 = null;
let gainNode = null;
let audioMuted = false;

function ensureAudio() {
  if (audioCtx || audioMuted) return;
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) return;
  audioCtx = new AC();
  osc1 = audioCtx.createOscillator();
  osc2 = audioCtx.createOscillator();
  const filter = audioCtx.createBiquadFilter();
  filter.type = "lowpass";
  filter.frequency.value = 1100;
  gainNode = audioCtx.createGain();
  gainNode.gain.value = 0.0;
  osc1.type = "sawtooth";
  osc2.type = "triangle";
  osc1.connect(filter);
  osc2.connect(filter);
  filter.connect(gainNode);
  gainNode.connect(audioCtx.destination);
  osc1.start();
  osc2.start();
}

function updateAudio(st) {
  if (!audioCtx || !gainNode) return;
  if (audioMuted) {
    gainNode.gain.setTargetAtTime(0.0, audioCtx.currentTime, 0.04);
    return;
  }
  const isRc = st[24] > 0.5;
  const rpm = st[9];
  const thr = st[22];
  const now = audioCtx.currentTime;
  if (isRc) {
    const f = 140 + (rpm / 53500) * 1450;
    osc1.frequency.setTargetAtTime(f, now, 0.025);
    osc2.frequency.setTargetAtTime(f * 2.02, now, 0.025);
    const vol = Math.min(0.075, 0.008 + (rpm / 53500) * 0.035 + thr * 0.028);
    gainNode.gain.setTargetAtTime(vol, now, 0.03);
  } else {
    const f = 48 + (rpm / 7200) * 210;
    osc1.frequency.setTargetAtTime(f, now, 0.03);
    osc2.frequency.setTargetAtTime(f * 1.5, now, 0.03);
    gainNode.gain.setTargetAtTime(0.035 + thr * 0.055, now, 0.03);
  }
}

// ----------------------------------------------------------------------------
// 7. Live Interactive Vehicle Setup Editor ([TAB])
// ----------------------------------------------------------------------------
const editorPanel = document.getElementById("editor-panel");
const editorSliders = document.getElementById("editor-sliders");
const editorSummary = document.getElementById("editor-summary");
let editorOpen = false;

const SLIDER_SPECS = [
  { key: 0, label: "CG Height",    minRc: -45, maxRc: 45, stepRc: 1,   minWrc: -250, maxWrc: 250, stepWrc: 5,  toUi: (v) => v * 1000, fromUi: (v) => v / 1000, fmt: (v) => `${v >= 0 ? "+" : ""}${Math.round(v)} mm` },
  { key: 1, label: "Weight F/R",   minRc: 35,  maxRc: 65, stepRc: 1,   minWrc: 35,   maxWrc: 65,  stepWrc: 1,  toUi: (v) => v,        fromUi: (v) => v,        fmt: (v) => `${Math.round(v)}% F / ${Math.round(100 - v)}% R` },
  { key: 2, label: "Roll Center",  minRc: 0,   maxRc: 85, stepRc: 5,   minWrc: 0,    maxWrc: 85,  stepWrc: 5,  toUi: (v) => v,        fromUi: (v) => v,        fmt: (v) => `${Math.round(v)}% CG` },
  { key: 3, label: "Clearance",    minRc: -36, maxRc: 50, stepRc: 2,   minWrc: -140, maxWrc: 200, stepWrc: 10, toUi: (v) => v * 1000, fromUi: (v) => v / 1000, fmt: (v) => `${v >= 0 ? "+" : ""}${Math.round(v)} mm` },
  { key: 4, label: "Suspension",   minRc: 40,  maxRc: 220, stepRc: 5,  minWrc: 40,   maxWrc: 220, stepWrc: 5,  toUi: (v) => v * 100,  fromUi: (v) => v / 100,  fmt: (v) => `${Math.round(v)}%` },
  { key: 5, label: "Anti-Roll Bar",minRc: 0,   maxRc: 250, stepRc: 10, minWrc: 0,    maxWrc: 250, stepWrc: 10, toUi: (v) => v * 100,  fromUi: (v) => v / 100,  fmt: (v) => `${Math.round(v)}%` },
  { key: 6, label: "Power F/R",    minRc: 0,   maxRc: 100, stepRc: 5,  minWrc: 0,    maxWrc: 100, stepWrc: 5,  toUi: (v) => v,        fromUi: (v) => v,        fmt: (v) => `${Math.round(v)}/${Math.round(100 - v)} ${v <= 1 ? "RWD" : v >= 99 ? "FWD" : "4WD"}` },
  { key: 7, label: "Motor Power",  minRc: 40,  maxRc: 180, stepRc: 5,  minWrc: 40,   maxWrc: 180, stepWrc: 5,  toUi: (v) => v * 100,  fromUi: (v) => v / 100,  fmt: (v) => `${Math.round(v)}%` },
  { key: 8, label: "Tyre Grip",    minRc: 50,  maxRc: 150, stepRc: 5,  minWrc: 50,   maxWrc: 150, stepWrc: 5,  toUi: (v) => v * 100,  fromUi: (v) => v / 100,  fmt: (v) => `${Math.round(v)}%` },
  { key: 9, label: "Brake Bias",   minRc: 30,  maxRc: 80,  stepRc: 5,  minWrc: 30,   maxWrc: 80,  stepWrc: 5,  toUi: (v) => v,        fromUi: (v) => v,        fmt: (v) => `${Math.round(v)}% F` },
];

const sliderInputs = [];
const sliderValEls = [];

function buildEditorSliders() {
  editorSliders.innerHTML = "";
  sliderInputs.length = 0;
  sliderValEls.length = 0;
  const setup = getSetupView();
  const isRc = presetId === 1;

  for (const spec of SLIDER_SPECS) {
    const row = document.createElement("div");
    row.className = "slider-row";

    const top = document.createElement("div");
    top.className = "slider-top";
    const lbl = document.createElement("span");
    lbl.textContent = spec.label;
    const valEl = document.createElement("span");
    valEl.className = "slider-val";
    top.append(lbl, valEl);

    const input = document.createElement("input");
    input.type = "range";
    input.min = isRc ? spec.minRc : spec.minWrc;
    input.max = isRc ? spec.maxRc : spec.maxWrc;
    input.step = isRc ? spec.stepRc : spec.stepWrc;
    const uiVal = spec.toUi(setup[spec.key]);
    input.value = uiVal;
    valEl.textContent = spec.fmt(uiVal);

    input.addEventListener("input", () => {
      valEl.textContent = spec.fmt(parseFloat(input.value));
      pushSetupToWasm();
    });

    row.append(top, input);
    editorSliders.appendChild(row);
    sliderInputs.push(input);
    sliderValEls.push(valEl);
  }
}

function pushSetupToWasm() {
  const vals = SLIDER_SPECS.map((spec, i) => spec.fromUi(parseFloat(sliderInputs[i].value)));
  wasm.sim_apply_setup(...vals);
}

function toggleEditor() {
  editorOpen = !editorOpen;
  editorPanel.classList.toggle("hidden", !editorOpen);
}

// ----------------------------------------------------------------------------
// 8. Controls, UI Buttons & Gamepad Support
// ----------------------------------------------------------------------------
const keys = new Set();

const btnPilot = document.getElementById("btn-pilot");
const aiPanel = document.getElementById("ai-panel");
const aiLockBadge = document.getElementById("ai-lock-badge");
const aiSpdEl = document.getElementById("ai-spd");
const aiOffEl = document.getElementById("ai-off");
const aiSurfEl = document.getElementById("ai-surf");
const aiCamCanvas = document.getElementById("ai-cam-canvas");
const aiCamCtx = aiCamCanvas.getContext("2d");
const aiImgData = aiCamCtx.createImageData(160, 90);
let lastPilotFrameCount = -1;

function syncPilotUi() {
  btnPilot.textContent = autopilotOn ? "AI Pilot: ON [P]" : "AI Pilot: OFF [P]";
  btnPilot.classList.toggle("active", autopilotOn);
  aiPanel.classList.toggle("hidden", !autopilotOn);
  document.getElementById("badge-engine").textContent = autopilotOn
    ? "CNN+PPO AI"
    : "RUST 300Hz";
}

function toggleAutopilot() {
  autopilotOn = !autopilotOn;
  const rebuilt = wasm.sim_set_autopilot(autopilotOn ? 1 : 0);
  if (rebuilt) {
    presetId = 0;
    lowGear = false;
    tLock = false;
    clearSkidMarks();
    rebuildTrackScene();
    rebuildVehicleVisual();
    buildEditorSliders();
  }
  lastPilotFrameCount = -1;
  syncPilotUi();
}

function switchVehicle() {
  presetId = presetId === 1 ? 0 : 1;
  lowGear = false;
  tLock = false;
  if (presetId === 1 && autopilotOn) {
    autopilotOn = false;
    syncPilotUi();
  }
  wasm.sim_set_vehicle(presetId);
  clearSkidMarks();
  rebuildTrackScene();
  rebuildVehicleVisual();
  buildEditorSliders();
}

function switchTrack(seed) {
  trackSeed = seed;
  wasm.sim_set_track(trackSeed);
  clearSkidMarks();
  rebuildTrackScene();
}

function updateTrackHeaderLabel() {
  const st = getStateView();
  const isRc = st[24] > 0.5;
  const len = Math.round(st[30]);
  const dAlt = st[31].toFixed(isRc ? 1 : 0);
  const arch = ARCHETYPE_NAMES[Math.round(st[49])] || "Alpine Pass";
  document.getElementById("lbl-vehicle").textContent = isRc
    ? "1:8 Traxxas Summit (Brushless)"
    : "1:1 WRC Rallycross 2.0T";
  document.getElementById("lbl-track").textContent =
    trackSeed === 0
      ? isRc ? `Classic [1:8 RC ${len}m]` : `Classic (${len}m)`
      : `#${trackSeed} ${arch} (${len}m, Δ${dAlt}m)`;
}

window.addEventListener("keydown", (e) => {
  ensureAudio();
  if (e.code === "Tab") {
    e.preventDefault();
    toggleEditor();
    return;
  }
  if (e.repeat) return;
  keys.add(e.code);
  if (e.code === "KeyR") {
    wasm.sim_reset();
    prevSkid = [null, null, null, null];
  } else if (e.code === "KeyC") {
    camMode = camMode === "chase" ? "hood" : "chase";
  } else if (e.code === "KeyP") {
    toggleAutopilot();
  } else if (e.code === "KeyT") {
    switchVehicle();
  } else if (e.code === "KeyN") {
    switchTrack((trackSeed + 1) || 1);
  } else if (e.code === "KeyM") {
    switchTrack(0);
  } else if (e.code === "KeyG" && presetId === 1) {
    lowGear = !lowGear;
    wasm.sim_set_summit_flags(lowGear ? 1 : 0, tLock ? 1 : 0);
  } else if (e.code === "KeyL" && presetId === 1) {
    tLock = !tLock;
    wasm.sim_set_summit_flags(lowGear ? 1 : 0, tLock ? 1 : 0);
  } else if (e.code === "KeyU") {
    audioMuted = !audioMuted;
  }
});

window.addEventListener("keyup", (e) => keys.delete(e.code));

btnPilot.addEventListener("click", () => { ensureAudio(); toggleAutopilot(); });
document.getElementById("btn-vehicle").addEventListener("click", () => { ensureAudio(); switchVehicle(); });
document.getElementById("btn-track").addEventListener("click", () => { ensureAudio(); switchTrack((trackSeed + 1) || 1); });
document.getElementById("btn-classic").addEventListener("click", () => { ensureAudio(); switchTrack(0); });
document.getElementById("btn-cam").addEventListener("click", () => { camMode = camMode === "chase" ? "hood" : "chase"; });
document.getElementById("btn-editor").addEventListener("click", toggleEditor);
document.getElementById("btn-reset-setup").addEventListener("click", () => {
  wasm.sim_reset_setup();
  buildEditorSliders();
});

function readControls() {
  let throttle = keys.has("KeyW") || keys.has("ArrowUp") ? 1 : 0;
  let brake = keys.has("KeyS") || keys.has("ArrowDown") ? 1 : 0;
  let steer = 0;
  if (keys.has("KeyA") || keys.has("ArrowLeft")) steer += 1;
  if (keys.has("KeyD") || keys.has("ArrowRight")) steer -= 1;
  let handbrake = keys.has("Space") ? 1 : 0;

  // Merge HTML5 Gamepad (Xbox layout)
  const pads = navigator.getGamepads ? navigator.getGamepads() : [];
  for (const pad of pads) {
    if (!pad) continue;
    const sx = pad.axes[0] || 0;
    if (Math.abs(sx) > 0.08) {
      const s = -Math.sign(sx) * ((Math.abs(sx) - 0.08) / 0.92);
      if (Math.abs(s) > Math.abs(steer)) steer = s;
    }
    const rt = pad.buttons[7]?.value || 0;
    const lt = pad.buttons[6]?.value || 0;
    if (rt > throttle) throttle = rt;
    if (lt > brake) brake = lt;
    if (pad.buttons[0]?.pressed || pad.buttons[5]?.pressed) handbrake = 1;
  }
  wasm.sim_set_controls(throttle, brake, steer, handbrake);
}

// ----------------------------------------------------------------------------
// 9. HUD & G-G Friction Circle Rendering
// ----------------------------------------------------------------------------
const ggCanvas = document.getElementById("gg-canvas");
const ggCtx = ggCanvas.getContext("2d");
const ggTrail = [];

function drawGG(latG, lonG) {
  ggTrail.push([latG, lonG]);
  if (ggTrail.length > 36) ggTrail.shift();

  const w = ggCanvas.width, h = ggCanvas.height;
  const cx = w / 2, cy = h / 2, scale = w * 0.30;
  ggCtx.clearRect(0, 0, w, h);

  ggCtx.strokeStyle = "rgba(110, 185, 240, 0.25)";
  ggCtx.lineWidth = 1;
  for (const g of [0.5, 1.0, 1.5]) {
    ggCtx.beginPath();
    ggCtx.arc(cx, cy, g * scale, 0, Math.PI * 2);
    ggCtx.stroke();
  }
  ggCtx.beginPath();
  ggCtx.moveTo(cx, 6); ggCtx.lineTo(cx, h - 6);
  ggCtx.moveTo(6, cy); ggCtx.lineTo(w - 6, cy);
  ggCtx.stroke();

  for (let i = 0; i < ggTrail.length; i++) {
    const [gx, gz] = ggTrail[i];
    const alpha = ((i + 1) / ggTrail.length) * 0.7;
    ggCtx.fillStyle = `rgba(72, 200, 255, ${alpha})`;
    ggCtx.beginPath();
    ggCtx.arc(cx - gx * scale, cy - gz * scale, 2.2, 0, Math.PI * 2);
    ggCtx.fill();
  }

  ggCtx.fillStyle = "#ff5a5f";
  ggCtx.beginPath();
  ggCtx.arc(cx - latG * scale, cy - lonG * scale, 4.5, 0, Math.PI * 2);
  ggCtx.fill();
}

const elSpeed = document.getElementById("val-speed");
const elGear = document.getElementById("val-gear");
const elRpm = document.getElementById("val-rpm");
const elBarRpm = document.getElementById("bar-rpm");
const elSurf = document.getElementById("pill-surface");
const elAx = document.getElementById("val-ax");
const elAy = document.getElementById("val-ay");
const elAz = document.getElementById("val-az");
const elGy = document.getElementById("val-gy");
const elSlip = document.getElementById("val-slip");
const elLblExtra = document.getElementById("lbl-extra");
const elValExtra = document.getElementById("val-extra");
const elLatG = document.getElementById("val-latg");
const elLonG = document.getElementById("val-long");
const sbars = [0, 1, 2, 3].map((i) => document.getElementById(`sbar-${i}`));

function fmtSigned(v, dec = 2) {
  return `${v >= 0 ? "+" : ""}${v.toFixed(dec)}`;
}

function updateHud(st) {
  const isRc = st[24] > 0.5;
  elSpeed.textContent = Math.round(st[7]);
  const g = Math.round(st[8]);
  elGear.textContent = isRc
    ? (g === -1 ? "R" : g === 1 ? "LO" : "HI")
    : (g === -1 ? "R" : g === 0 ? "N" : String(g));
  const rpm = st[9];
  elRpm.textContent = `${Math.round(rpm).toLocaleString()} RPM`;
  const maxRpm = isRc ? 53500 : 7200;
  elBarRpm.style.width = `${Math.min(100, (rpm / maxRpm) * 100)}%`;

  const surfId = Math.round(st[12]);
  if (surfId === 0) {
    elSurf.textContent = "ASPHALT";
    elSurf.className = "surface-pill asphalt";
  } else if (surfId === 1) {
    elSurf.textContent = "GRAVEL";
    elSurf.className = "surface-pill gravel";
  } else {
    elSurf.textContent = "SNOW / ICE";
    elSurf.className = "surface-pill snow";
  }

  elAx.textContent = fmtSigned(st[15]);
  elAy.textContent = fmtSigned(st[16]);
  elAz.textContent = fmtSigned(st[17]);
  elGy.textContent = fmtSigned(st[19]);
  elSlip.textContent = `${fmtSigned(st[11], 1)}°`;

  if (isRc) {
    elLblExtra.textContent = "T-Lock";
    elValExtra.textContent = st[25] > 0.5 ? "LOCKED" : "OPEN";
  } else {
    elLblExtra.textContent = "Boost";
    elValExtra.textContent = `${st[10].toFixed(2)} bar`;
  }

  elLatG.textContent = `Lat ${st[13].toFixed(2)}G`;
  elLonG.textContent = `Lon ${st[14].toFixed(2)}G`;
  drawGG(st[13], st[14]);

  for (let wi = 0; wi < 4; wi++) {
    const base = 50 + wi * 19;
    const compFrac = Math.min(1, Math.max(0, st[base + 4] / Math.max(0.01, st[base + 3])));
    sbars[wi].style.width = `${Math.round(compFrac * 100)}%`;
  }

  if (editorOpen) {
    editorSummary.textContent = `CG: ${(st[27] * 100).toFixed(1)} cm | Clearance: ${(st[28] * 100).toFixed(1)} cm`;
  }

  // Update AI Vision PiP canvas + sensor-only diagnostics when AI Pilot is active
  if (autopilotOn) {
    const valid = st[133] > 0.5;
    const drifting = st[142] > 0.5;
    const hb = st[143] > 0.5;
    aiLockBadge.textContent = !valid ? "LOST" : hb ? "HB-DRIFT" : drifting ? "DRIFT" : "LOCK";
    aiSpdEl.textContent = `${Math.round(st[135])} / ${Math.round(st[137])} km/h`;
    aiOffEl.textContent = `${fmtSigned(st[138], 1)}m / ${fmtSigned(st[139], 3)}`;
    const sn = (id) => (id === 0 ? "ASP" : id === 1 ? "GRV" : "SNOW");
    aiSurfEl.textContent = `${sn(Math.round(st[140]))} → ${sn(Math.round(st[141]))}`;

    const fc = Math.round(st[144]);
    if (fc !== lastPilotFrameCount) {
      lastPilotFrameCount = fc;
      const rgbLen = wasm.cam_rgb_len();
      if (rgbLen === 160 * 90 * 3) {
        const rgb = new Uint8Array(memory.buffer, wasm.cam_rgb_ptr(), rgbLen);
        const dst = aiImgData.data;
        for (let i = 0, j = 0; i < rgbLen; i += 3, j += 4) {
          dst[j] = rgb[i];
          dst[j + 1] = rgb[i + 1];
          dst[j + 2] = rgb[i + 2];
          dst[j + 3] = 255;
        }
        aiCamCtx.putImageData(aiImgData, 0, 0);
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 10. Main Render & Physics Loop
// ----------------------------------------------------------------------------
rebuildTrackScene();
rebuildVehicleVisual();
buildEditorSliders();
loadingOverlay.classList.add("done");

const chasePosSmooth = new THREE.Vector3();
let camInit = false;
let lastTime = performance.now();

function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (now - lastTime) / 1000);
  lastTime = now;

  readControls();
  wasm.sim_step(dt);

  const st = getStateView();
  carRoot.position.set(st[0], st[1], st[2]);
  carRoot.quaternion.set(st[3], st[4], st[5], st[6]);

  for (let wi = 0; wi < 4; wi++) {
    const base = 50 + wi * 19;
    const wg = wheelGroups[wi];
    wg.position.set(st[base], st[base + 1] - (st[base + 3] - st[base + 4]), st[base + 2]);
    const isLeft = wi === 0 || wi === 2;
    const camberZ = isLeft ? -st[base + 8] : st[base + 8];
    wg.rotation.order = "YZX";
    wg.rotation.set(st[base + 7], st[base + 6], camberZ);
  }

  // Keep directional sun shadow centered on car
  const ts = st[29];
  sunLight.position.set(st[0] + 45 * ts, st[1] + 80 * ts, st[2] + 35 * ts);
  sunLight.target.position.set(st[0], st[1], st[2]);
  sunLight.target.updateMatrixWorld();

  // Camera tracking (Chase Orbit vs Windshield-Top / ExoCage Hood Cam)
  if (camMode === "chase") {
    const fwd = new THREE.Vector3(0, 0, 1).applyQuaternion(carRoot.quaternion);
    fwd.y = 0;
    if (fwd.lengthSq() > 1e-4) fwd.normalize();
    else fwd.set(0, 0, 1);
    const back = st[32], up = st[33], lookUp = st[34];
    const desired = new THREE.Vector3(
      st[0] - fwd.x * back,
      st[1] + up,
      st[2] - fwd.z * back
    );
    if (!camInit) {
      chasePosSmooth.copy(desired);
      camInit = true;
    } else {
      chasePosSmooth.lerp(desired, 1 - Math.exp(-dt * 9.5));
    }
    camera.fov = 62;
    camera.updateProjectionMatrix();
    camera.position.copy(chasePosSmooth);
    camera.lookAt(st[0], st[1] + lookUp, st[2]);
  } else {
    const mountLocal = new THREE.Vector3(st[35], st[36], st[37]);
    const pitchDrop = 14.0 * Math.tan((st[38] * Math.PI) / 180);
    const lookLocal = new THREE.Vector3(st[35], st[36] - pitchDrop, st[37] + 14.0);
    camera.fov = 82;
    camera.updateProjectionMatrix();
    camera.position.copy(mountLocal).applyMatrix4(carRoot.matrixWorld);
    camera.lookAt(lookLocal.applyMatrix4(carRoot.matrixWorld));
    camInit = false;
  }

  updateSkidMarks(st);
  updateFsdArOverlay(st);
  updateHud(st);
  updateAudio(st);
  renderer.render(scene, camera);
}

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

requestAnimationFrame(animate);
