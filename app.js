import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { createModel, siteKey, rateGbps } from "./model.js?v=trees";
import { loadCampus, loadCity } from "./data.js?v=trees";

// Ground fog: with THREE.FogExp2 the fog thins with height instead of only growing with distance, so streets
// sink into a white layer while roofs stand above it (camera-distance fog whitened the whole city from above).
// fogDensity carries the layer: integer part = thickness H (m), fraction = opacity at ground level.
// Plain THREE.Fog (rain haze) is unchanged.
THREE.ShaderChunk.fog_pars_vertex += "\n#ifdef USE_FOG\n\tvarying float vFogH;\n#endif";
THREE.ShaderChunk.fog_vertex += "\n#ifdef USE_FOG\n\tvFogH = ( inverse( viewMatrix ) * mvPosition ).y;\n#endif";
THREE.ShaderChunk.fog_pars_fragment += "\n#ifdef USE_FOG\n\tvarying float vFogH;\n#endif";
THREE.ShaderChunk.fog_fragment = THREE.ShaderChunk.fog_fragment.replace(
  "float fogFactor = 1.0 - exp( - fogDensity * fogDensity * vFogDepth * vFogDepth );",
  "float fogFactor = fract( fogDensity ) * exp( - max( vFogH, 0.0 ) / max( floor( fogDensity ), 1.0 ) )"
  + " * ( 1.0 - exp( - vFogDepth / ( 0.6 * max( cameraPosition.y, 60.0 ) ) ) );");

const MODE = new URLSearchParams(location.search).get("mode") === "city" ? "city" : "campus";
const CITY = MODE === "city";

const $ = (s) => document.querySelector(s);
const MOUNT = { roof: "Roof", facade: "Wall", pole: "Pole" };
const MOUNT_COLOR = { roof: 0xe07a2f, facade: 0x2f6fb5, pole: 0x5b6577 };
const PANEL_CM = { 8: "7 × 14 cm", 16: "14 × 14 cm", 32: "14 × 28 cm", 64: "28 × 28 cm" };
// banded scales (easier to read than a gradient): lower edge of each band
const BANDS = {
  rate: { title: "Data rate", unit: "Gbit/s", edges: [0, 4, 6, 8], labels: ["2 – 4", "4 – 6", "6 – 8", "8 and more"] },   // SNR > 0 dB over 2 GHz is already 2 Gbit/s
  snr: { title: "SNR", unit: "dB", edges: [0, 5, 10, 20], labels: ["0 – 5", "5 – 10", "10 – 20", "20 and more"] },
};
const BLUES = ["#b7d3f6", "#6da7ec", "#2a78d6", "#184f95"];
const LAYERS = ["rate", "snr", "served", "added", "target", "off"];
const NOLINK = "#d67864", NOLINK_A = 115, NOLINK_GREY = "#bdb8ae";   // grey where colours mean sources
// sources: base station, then RIS 1..7 in fixed order (validated palette); RIS 8+ share a neutral grey
const SRC = ["#eb6834", "#2a78d6", "#1baf7a", "#6250d6", "#e87ba4", "#008300", "#eda100", "#e34948"];
const srcColor = (k) => (k < 0 ? SRC[0] : k < 7 ? SRC[k + 1] : "#8c96a6");
const PASS = "#1f8a4c", FAIL = "#c0392b", PALE = "#cfd6e0";
const MAST_MAX = 15;          // m
const FINE = CITY ? 1 : 4;   // campus: 4 m cells shown at 1 m; city: its cells as they are (linear filtering)
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
// Smooth style: SNR drawn on the GPU as one blue gradient (no fill where there is no link) with contour lines
const SMOOTH_LO = "#a9cdf5", SMOOTH_HI = "#123f80", SMOOTH_TOP = 24;   // ramp from 0 dB to 24 dB
const V_MIN = -20, V_SPAN = 60;                                         // value texture: SNR -20...40 dB in 8 bits
const SMOOTH_FLOOR = -8;                                                // "no path" drawn as -8 dB: a clean edge, no deep cliff
const snrOfRate = (r) => 10 * Math.log10(2 ** (r / 2) - 1);            // Shannon over 2 GHz, inverted

// scene coords: x east, y north, z up  ->  three: (x, z, -y)
const V = (x, y, z) => new THREE.Vector3(x, z, -y);

const state = { ris: [], sel: -1, placing: 0, aiming: -1, bss: [], selBs: -1, placingBs: false, layer: "rate", style: "bands", weather: "off", cell: "measured", trees: false, target: 4, raw: false, compare: false, probe: null, ev: null, exact: false, nextId: 1 };
let model, M, D, SITES, view, renderer, scene, camera, controls, covRaw, covFine, covMesh, sitesMesh, hoverMesh, zonesGroup, probePin, pathGroup;
const risObjs = new Map();
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
let buildingMeshes = [];
let treesGroup = null;
let atmo = null;
const bsObjs = new Map();
let smoothMesh = null, terrainMesh = null, smoothVal = null, smoothCol = null, smoothSrc = null;
const FIELD_STYLES = ["smooth", "terrain", "waves"];
const isField = () => FIELD_STYLES.includes(state.style);           // weather look: lights, fog, rain streaks

init().catch((e) => { console.error(e); $("#loading p").textContent = `Could not load the ${CITY ? "city" : "campus"} data. Run ${CITY ? "tools/build_city.py" : "build_data.py"}, then serve.py.`; });

async function init() {
  $("#loading p").textContent = CITY ? "Loading the city model…" : "Loading campus…";
  const get = (p, t) => fetch(p).then((r) => { if (!r.ok) throw new Error(p); return t === "json" ? r.json() : r.arrayBuffer(); });
  D = await (CITY ? loadCity : loadCampus)(get);
  M = D.spec;
  SITES = D.sites;
  model = createModel(M);
  build3D();
  buildUI();
  state.exact = await fetch("api/health").then((r) => r.ok && r.json()).then((j) => !!(j && j.exact)).catch(() => false);
  // Without serve.py (the static build, tools/build_static.py) the cached traces come from exported JSON.
  const exactSrc = state.exact ? (CITY ? "api/exact?mode=city" : "api/exact") : (CITY ? "exact_city.json" : "exact.json");
  const cached = await fetch(exactSrc).then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
  for (const [k, v] of Object.entries(cached)) model.addExact(k.split(",").map(Number), CITY ? { ...v, pa: v.pa ?? -Infinity } : campusExact(v));
  const restored = location.hash.startsWith("#demo") ? 0 : restore();
  recompute();
  if (restored) toast(`Restored ${restored} item${restored > 1 ? "s" : ""} from your last session`);
  $("#loading").classList.add("done");
  setTimeout(() => { $("#loading").hidden = true; }, 600);
  animate();
  if (location.hash.startsWith("#demo")) demo();
}

// #demo[:layer][:raw][:mast][:trees][:wx-heavy][:top][:smooth|:terrain|:waves]: place two RIS at the study's end-of-link sites and probe the courtyard (used for screenshots)
function demo() {
  const bsOnly = location.hash.includes(":bsonly");          // slides: the base station alone, no RIS, no probe, no zones
  if (!bsOnly) {
    for (const [p, n] of [[[316, -17, 20], 16], [[271, -107, 15], 64], [[256, -22, 20], 32]]) {
      state.placing = n;
      if (CITY) placeRisAt(p, "roof");
      else placeRis(SITES.findIndex((s) => siteKey(s.p) === siteKey(p)));
    }
    setProbe(325, -18);
  } else if (!CITY) { $("#t-zones").checked = false; zonesGroup.visible = false; }
  const layer = location.hash.split(":")[1];                 // e.g. #demo:served
  if (location.hash.includes(":area")) scene.add(studyArea(layer === "off"));   // over a map: border only
  if (location.hash.includes(":raw")) { state.raw = true; $("#t-raw").checked = true; }
  if (location.hash.includes(":mast")) { setMast(state.ris[1], 8); recompute(); }
  if (location.hash.includes(":trees")) { setTrees(true); recompute(); }
  const wx = Object.keys(WEATHER).find((k) => location.hash.includes(`:wx-${k}`));   // e.g. #demo:rate:wx-heavy
  if (wx) { setWeather(wx); recompute(); }
  const st = FIELD_STYLES.find((k) => location.hash.includes(`:${k}`));   // e.g. #demo:rate:terrain
  if (st) { setStyle(st); drawCoverage(); }
  if (location.hash.includes(":top")) { camera.position.set(controls.target.x + 1, controls.target.y + (CITY ? 900 : 380), controls.target.z + 30); controls.update(); }
  if (LAYERS.includes(layer)) setLayer(layer);
  drawCoverage();
}

// the computed area (the study grid) as a tinted ground patch with a border, for slides (#demo:off:bsonly:area)
function studyArea(fill) {
  const g = new THREE.Group(), a = [M.gx[0] - 2, M.gy[0] - 2], b = [M.gx.at(-1) + 2, M.gy.at(-1) + 2];
  const w = b[0] - a[0], h = b[1] - a[1], cx = (a[0] + b[0]) / 2, cy = (a[1] + b[1]) / 2, col = 0xe07a2f;
  const tint = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.16, depthWrite: false }));
  tint.rotation.x = -Math.PI / 2;
  tint.position.copy(V(cx, cy, 0.5));
  if (fill) g.add(tint);
  const mat = new THREE.MeshBasicMaterial({ color: 0x13203a });          // dark border: reads over both the ground and the map
  for (const [x, y, sx, sy] of [[cx, a[1], w, 1.6], [cx, b[1], w, 1.6], [a[0], cy, 1.6, h], [b[0], cy, 1.6, h]]) {
    const e = new THREE.Mesh(new THREE.BoxGeometry(sx, 0.4, sy), mat);
    e.position.copy(V(x, y, 0.7));
    e.renderOrder = 5;                       // after the coverage overlay (renderOrder 2), or it hides the border
    g.add(e);
  }
  return g;
}

// ------------------------------------------------------------------ 3D
function build3D() {
  view = $("#view");
  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  view.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0xe8e5de);
  scene.fog = CITY ? new THREE.Fog(0xe8e5de, 1200, 3200) : new THREE.Fog(0xe8e5de, 520, 1100);
  camera = new THREE.PerspectiveCamera(42, innerWidth / innerHeight, 1, CITY ? 7000 : 3000);
  const c = [(M.gx[0] + M.gx.at(-1)) / 2, (M.gy[0] + M.gy.at(-1)) / 2];
  camera.position.copy(CITY ? V(c[0] + 420, c[1] - 640, 560) : V(c[0] + 170, c[1] - 250, 230));
  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(V(c[0], c[1], 0));
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.47;
  controls.minDistance = 40;
  controls.maxDistance = CITY ? 2600 : 700;
  controls.screenSpacePanning = false;
  // OrbitControls scales each step by |deltaY| / (100 * devicePixelRatio): a macOS trackpad sends many small deltas
  // and Retina halves them, so zooming crawled. Tune the speed per event: trackpad-sized deltas get a much larger
  // factor than mouse-wheel notches; both undo the Retina division.
  const ZOOM_BASE = CITY ? 4 : 2.8, dpr = Math.max(1, Math.floor(devicePixelRatio || 1));
  controls.zoomSpeed = ZOOM_BASE;
  view.addEventListener("wheel", (e) => {          // on the parent, capture phase: runs before OrbitControls
    const trackpad = e.deltaMode === 0 && Math.abs(e.deltaY) < 40;
    controls.zoomSpeed = ZOOM_BASE * dpr * (trackpad ? 1.9 : 0.8);
  }, { capture: true, passive: true });
  controls.zoomToCursor = true;               // zoom towards the point under the cursor
  controls.update();

  const hemi = new THREE.HemisphereLight(0xffffff, 0xcfc8b8, 1.1);
  scene.add(hemi);
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.copy(V(c[0] + 140, c[1] - 120, 260));
  sun.target.position.copy(V(c[0], c[1], 0));
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  const sh = CITY ? 700 : 220;
  if (CITY) sun.shadow.mapSize.set(4096, 4096);
  Object.assign(sun.shadow.camera, { left: -sh, right: sh, top: sh, bottom: -sh, near: 10, far: 1400 });
  sun.shadow.bias = -0.0005;
  scene.add(sun, sun.target);

  // rain: streaks in a box that follows the view and scales with zoom (drawn only in rain)
  const RAIN_MAX = 16000, rp = new Float32Array(RAIN_MAX * 6), rs = new Float32Array(RAIN_MAX);
  for (let k = 0; k < RAIN_MAX; k++) {
    const x = Math.random() * 2 - 1, y = Math.random(), z = Math.random() * 2 - 1;
    rp.set([x, y, z, x - 0.004, y + 0.035, z], k * 6);
    rs[k] = 0.8 + Math.random() * 0.4;
  }
  const rg = new THREE.BufferGeometry();
  rg.setAttribute("position", new THREE.BufferAttribute(rp, 3));
  const rain = new THREE.LineSegments(rg, new THREE.LineBasicMaterial({ color: 0x5d6f86, transparent: true, opacity: 0.4, depthWrite: false }));
  rain.frustumCulled = false;
  rain.matrixAutoUpdate = false;            // placed by animateRain (follows the view, sheared towards the screen)
  rain.visible = false;
  scene.add(rain);
  atmo = { hemi, sun, rain, rs, fog: [scene.fog.near, scene.fog.far], distFog: scene.fog, groundFog: new THREE.FogExp2(0xffffff, 0), still: matchMedia("(prefers-reduced-motion: reduce)").matches };

  // ground
  const [x0, x1, y0, y1] = D.view;
  const base = new THREE.Mesh(new THREE.PlaneGeometry(CITY ? 6000 : 2000, CITY ? 6000 : 2000), new THREE.MeshLambertMaterial({ color: 0xeceae3 }));
  base.rotation.x = -Math.PI / 2;
  base.position.copy(V((x0 + x1) / 2, (y0 + y1) / 2, -0.05));
  base.receiveShadow = true;
  base.name = "ground";
  scene.add(base);
  const GROUND = { wood: [0xbad49e, 0.02], grass: [0xd3e6bd, 0.04], parking: [0xd3d1cc, 0.06], path: [0xf3f0e8, 0.08], road: [0xa9bdd1, 0.1] };
  for (const [cat, [col, h]] of Object.entries(GROUND)) {
    const g = D.meshes[cat];
    if (!g || !g.v.length) continue;
    const geo = meshGeo(g, h);
    const m = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ color: col }));
    m.receiveShadow = true;
    m.name = "ground";
    scene.add(m);
  }

  // buildings
  // buildings, split into 150 m tiles so picking and culling only touch what is under the cursor
  for (const [key, col] of [["university", 0xf2b544], ["other", 0xdcd8d0]]) {
    const mat = new THREE.MeshLambertMaterial({ color: col });
    for (const part of tiles(D.meshes[key], 150)) {
      const geo = meshGeo(part);
      const g2 = geo.index ? geo.toNonIndexed() : geo;
      g2.computeVertexNormals();
      g2.computeBoundingSphere();
      const m = new THREE.Mesh(g2, mat);
      m.castShadow = m.receiveShadow = true;
      m.name = "building";
      scene.add(m);
      buildingMeshes.push(m);
    }
  }

  // trees: crowns (and trunks) from OpenStreetMap, shown when foliage loss is on
  const T = M.trees?.drawn;
  if (T && T.length) {
    const nt = T.length / 5, mtx = new THREE.Matrix4(), q = new THREE.Quaternion();
    const crowns = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 1), new THREE.MeshLambertMaterial({ color: 0x6f9a5a, flatShading: true }), nt);
    const trunks = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.18, 0.25, 1, 6), new THREE.MeshLambertMaterial({ color: 0x7a5c44 }), nt);
    for (let k = 0; k < nt; k++) {
      const [x, y, r, zb, zt] = T.slice(k * 5, k * 5 + 5);
      crowns.setMatrixAt(k, mtx.compose(V(x, y, (zb + zt) / 2), q, new THREE.Vector3(r, (zt - zb) / 2, r)));
      trunks.setMatrixAt(k, mtx.compose(V(x, y, zb / 2 + 0.5), q, new THREE.Vector3(1, zb + 1, 1)));
    }
    crowns.castShadow = trunks.castShadow = true;
    treesGroup = new THREE.Group();
    treesGroup.add(crowns, trunks);
    treesGroup.visible = false;
    scene.add(treesGroup);
  }

  // coverage overlay
  const nx = M.gx.length, ny = M.gy.length, step = M.gx[1] - M.gx[0];
  // two textures: the raw 4 m cells (sharp) and a 1 m interpolated version (smooth)
  const tex = (w, h, filter) => {
    const t = new THREE.DataTexture(new Uint8Array(w * h * 4), w, h, THREE.RGBAFormat);
    t.magFilter = t.minFilter = filter;
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  };
  covRaw = tex(nx, ny, THREE.NearestFilter);
  covFine = tex(nx * FINE, ny * FINE, THREE.LinearFilter);
  const covTex = covFine;
  covMesh = new THREE.Mesh(new THREE.PlaneGeometry(nx * step, ny * step),
    new THREE.MeshBasicMaterial({ map: covTex, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, fog: false }));   // data stays readable in rain
  covMesh.rotation.x = -Math.PI / 2;
  covMesh.position.copy(V((M.gx[0] + M.gx.at(-1)) / 2, (M.gy[0] + M.gy.at(-1)) / 2, 0.3));
  covMesh.renderOrder = 2;
  scene.add(covMesh);

  // field styles (smooth, terrain, waves): value + colour + source textures at grid resolution, interpolated by
  // the GPU, contours by fwidth. One flat mesh (smooth, waves) and one displaced mesh (terrain) share them.
  const tex8 = (fmt, n, filter = THREE.LinearFilter) => {
    const t = new THREE.DataTexture(new Uint8Array(nx * ny * n), nx, ny, fmt);
    t.magFilter = t.minFilter = filter;
    return t;
  };
  smoothVal = tex8(THREE.RedFormat, 1);
  smoothVal.generateMipmaps = true;                 // terrain heights read a blurred level, colours the full one
  smoothVal.minFilter = THREE.LinearMipmapLinearFilter;
  smoothCol = tex8(THREE.RGBAFormat, 4);
  smoothSrc = tex8(THREE.RedFormat, 1, THREE.NearestFilter);
  const uniforms = {
    val: { value: smoothVal }, col: { value: smoothCol }, srcTex: { value: smoothSrc }, mode: { value: 0 },
    levels: { value: new THREE.Vector4() }, nlev: { value: 0 },
    lo: { value: new THREE.Vector3(...rgb(SMOOTH_LO).map((v) => v / 255)) }, hi: { value: new THREE.Vector3(...rgb(SMOOTH_HI).map((v) => v / 255)) },
    waves: { value: 0 }, time: { value: 0 }, srcPos: { value: Array.from({ length: 9 }, () => new THREE.Vector2()) },
    waveGap: { value: CITY ? 70 : 28 }, waveSpeed: { value: CITY ? 90 : 36 }, lift: { value: CITY ? 70 : 32 },
  };
  const frag = (terrain) => `
    uniform sampler2D val, col, srcTex; uniform int mode, nlev, waves; uniform vec4 levels; uniform vec3 lo, hi;
    uniform float time, waveGap, waveSpeed; uniform vec2 srcPos[9];
    varying vec2 vUv; varying vec3 vWorld;
    void main() {
      float v = texture2D(val, vUv).r * ${V_SPAN.toFixed(1)} + ${V_MIN.toFixed(1)};
      vec4 c = texture2D(col, vUv);
      float t = clamp(v / ${SMOOTH_TOP.toFixed(1)}, 0.0, 1.0);
      vec3 base = mode == 0 ? mix(lo, hi, pow(t, 0.8)) : c.rgb;
      float mask = mode == 0 ? 1.0 : c.a;
      float a = smoothstep(-3.0, 1.5, v) * mix(0.42, 0.82, t) * mask;     // fades out at the edge of coverage
      ${terrain ? `
      if (v < -1.0) discard;
      vec3 nrm = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
      base *= 0.62 + 0.5 * max(dot(nrm, normalize(vec3(0.45, 0.8, 0.35))), 0.0);   // light from the upper left
      a = max(a, 0.55 * mask * step(0.0, v));` : ""}
      if (waves == 1 && v > 0.0) {
        // rings travelling out from the source of the best link at this spot, brighter where the signal is stronger
        int k = int(texture2D(srcTex, vUv).r * 255.0 + 0.5);
        float d = distance(vWorld.xz, srcPos[k]);
        float f = fract((d - time * waveSpeed) / waveGap);
        float ring = smoothstep(0.0, 0.06, f) * (1.0 - smoothstep(0.06, 0.32, f));
        base = mix(base, vec3(1.0), ring * (0.35 + 0.5 * t) * mask);
        a = max(a, ring * (0.35 + 0.5 * t) * mask);
      }
      float fw = max(fwidth(v), 1e-3), line = 0.0;
      for (int i = 0; i < 4; i++) {
        if (i >= nlev) break;
        float w = i == 0 ? 1.4 : 0.7;                                     // first level = edge of coverage, bolder
        line = max(line, (1.0 - smoothstep(w - 0.6, w + 0.6, abs(v - levels[i]) / fw)) * (i == 0 ? 0.85 : 0.5));
      }
      gl_FragColor = vec4(mix(base, vec3(0.075, 0.125, 0.227), line), max(a, line));
    }`;
  const fieldMat = (terrain) => new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, polygonOffset: !terrain, polygonOffsetFactor: -4, side: THREE.DoubleSide, uniforms,
    vertexShader: `
      uniform sampler2D val; uniform float lift; varying vec2 vUv; varying vec3 vWorld;
      void main() {
        vUv = uv;
        vec3 p = position;
        ${terrain ? `p.z += lift * clamp((textureLod(val, uv, ${CITY ? "2.5" : "0.8"}).r * ${V_SPAN.toFixed(1)} + ${V_MIN.toFixed(1)}) / 30.0, 0.0, 1.0);` : ""}
        vec4 w = modelMatrix * vec4(p, 1.0);
        vWorld = w.xyz;
        gl_Position = projectionMatrix * viewMatrix * w;
      }`,
    fragmentShader: frag(terrain),
  });
  smoothMesh = new THREE.Mesh(covMesh.geometry, fieldMat(false));
  const seg = (n) => Math.min(n - 1, 400);
  terrainMesh = new THREE.Mesh(new THREE.PlaneGeometry(nx * step, ny * step, seg(nx), seg(ny)), fieldMat(true));
  for (const m of [smoothMesh, terrainMesh]) {
    m.rotation.copy(covMesh.rotation);
    m.position.copy(covMesh.position);
    m.renderOrder = 2;
    m.visible = false;
    scene.add(m);
  }

  // base station
  const bs = new THREE.Group();
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.35, 5, 10), new THREE.MeshLambertMaterial({ color: 0x13203a }));
  mast.position.y = -2.5;
  const head = new THREE.Mesh(new THREE.ConeGeometry(2.2, 4, 4), new THREE.MeshLambertMaterial({ color: 0xe07a2f }));
  head.position.y = 1;
  bs.add(mast, head, label("BS · building 11", "#13203A", "#fff"));
  bs.children[2].position.y = 7;
  bs.position.copy(V(...M.bs));
  scene.add(bs);

  // study zones
  zonesGroup = new THREE.Group();
  for (const [name, pts] of Object.entries(M.zones)) {
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]), pad = 6;
    const a = [Math.min(...xs) - pad, Math.min(...ys) - pad], b = [Math.max(...xs) + pad, Math.max(...ys) + pad];
    const loop = [[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]], [a[0], a[1]]].map((p) => V(p[0], p[1], 0.6));
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(loop),
      new THREE.LineDashedMaterial({ color: name === "A" ? 0xe07a2f : 0x13203a, dashSize: 2.5, gapSize: 1.6 }));
    line.computeLineDistances();
    const l = label(`Zone ${name}`, name === "A" ? "#E07A2F" : "#13203A", "#fff");
    l.position.copy(V((a[0] + b[0]) / 2, b[1] + 3, 3));
    zonesGroup.add(line, l);
  }
  scene.add(zonesGroup);

  // mounting spots
  const sg = new THREE.SphereGeometry(1, 12, 8);
  sitesMesh = new THREE.InstancedMesh(sg, new THREE.MeshLambertMaterial({ transparent: true, opacity: 0.9 }), Math.max(1, SITES.length));
  sitesMesh.count = SITES.length;
  const mtx = new THREE.Matrix4(), col = new THREE.Color();
  SITES.forEach((s, i) => {
    mtx.makeScale(0.9, 0.9, 0.9).setPosition(V(...s.p));
    sitesMesh.setMatrixAt(i, mtx);
    sitesMesh.setColorAt(i, col.setHex(MOUNT_COLOR[s.m]));
  });
  sitesMesh.visible = false;
  scene.add(sitesMesh);
  hoverMesh = new THREE.Mesh(new THREE.SphereGeometry(2.2, 20, 14), new THREE.MeshBasicMaterial({ color: 0x13203a, transparent: true, opacity: 0.25, depthTest: false }));
  hoverMesh.visible = false;
  hoverMesh.renderOrder = 5;
  scene.add(hoverMesh);

  // probe pin
  probePin = new THREE.Group();
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.25, 0.25, 8, 8), new THREE.MeshBasicMaterial({ color: 0x13203a }));
  stem.position.y = 4;
  const ball = new THREE.Mesh(new THREE.SphereGeometry(1.3, 16, 12), new THREE.MeshBasicMaterial({ color: 0x13203a }));
  ball.position.y = 8.5;
  const ring = new THREE.Mesh(new THREE.RingGeometry(2.2, 3, 32), new THREE.MeshBasicMaterial({ color: 0x13203a, transparent: true, opacity: 0.5, side: THREE.DoubleSide, depthWrite: false }));
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.4;
  probePin.add(stem, ball, ring);
  probePin.visible = false;
  scene.add(probePin);
  pathGroup = new THREE.Group();
  scene.add(pathGroup);

  addEventListener("resize", () => {
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  });
  renderer.domElement.addEventListener("pointermove", onMove);
  renderer.domElement.addEventListener("pointerdown", (e) => { downAt = [e.clientX, e.clientY]; startDrag(e); });
  renderer.domElement.addEventListener("pointerup", onUp);
  renderer.domElement.addEventListener("pointercancel", cancelDrag);
  renderer.domElement.addEventListener("pointerleave", () => { $("#tip").hidden = true; hoverMesh.visible = false; });
}

function meshGeo(g, flatZ) {
  const v = g.v, out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i += 3) { out[i] = v[i]; out[i + 1] = flatZ ?? v[i + 2]; out[i + 2] = -v[i + 1]; }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(out, 3));
  if (g.i) geo.setIndex(Array.from(g.i));
  if (flatZ != null) geo.computeVertexNormals();
  return geo;
}

// split a triangle soup (or indexed mesh) into square tiles by triangle centroid
function tiles(g, size) {
  const v = g.v, idx = g.i, nt = idx ? idx.length / 3 : v.length / 9, out = new Map();
  for (let t = 0; t < nt; t++) {
    const k = [0, 1, 2].map((c) => (idx ? idx[t * 3 + c] : t * 3 + c));
    const cx = (v[k[0] * 3] + v[k[1] * 3] + v[k[2] * 3]) / 3, cy = (v[k[0] * 3 + 1] + v[k[1] * 3 + 1] + v[k[2] * 3 + 1]) / 3;
    const key = `${Math.floor(cx / size)},${Math.floor(cy / size)}`;
    if (!out.has(key)) out.set(key, []);
    const a = out.get(key);
    for (const q of k) a.push(v[q * 3], v[q * 3 + 1], v[q * 3 + 2]);
  }
  return [...out.values()].map((a) => ({ v: Float32Array.from(a) }));
}

function label(text, bg, fg) {
  const c = document.createElement("canvas"), ctx = c.getContext("2d"), dpr = 2, font = 600 * 1;
  ctx.font = `${font} ${26 * dpr}px Inter, system-ui, sans-serif`;
  const w = ctx.measureText(text).width + 28 * dpr, h = 44 * dpr;
  c.width = w; c.height = h;
  ctx.font = `600 ${26 * dpr}px Inter, system-ui, sans-serif`;
  ctx.fillStyle = bg;
  ctx.beginPath(); ctx.roundRect(0, 0, w, h, h / 2); ctx.fill();
  ctx.fillStyle = fg; ctx.textBaseline = "middle"; ctx.fillText(text, 14 * dpr, h / 2 + 1);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, sizeAttenuation: false, depthTest: false, transparent: true, fog: false }));
  const s = 0.024;
  sp.scale.set((s * w) / h, s, 1);
  sp.renderOrder = 10;
  return sp;
}

// ------------------------------------------------------------------ RIS objects
function risObject(ris, k) {
  const g = new THREE.Group();
  const side = 3 * Math.sqrt(ris.panels / 16);
  const col = srcColor(k);
  const panel = new THREE.Mesh(new THREE.BoxGeometry(side, side, 0.35), new THREE.MeshLambertMaterial({ color: col, fog: false }));   // what you placed stays visible in fog
  const grid = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(side, side, 4, 4)), new THREE.LineBasicMaterial({ color: 0xb9c6da }));
  grid.position.z = 0.19;
  const face = new THREE.Group();
  face.add(panel, grid);
  const glow = new THREE.Mesh(new THREE.SphereGeometry(side * 0.95, 20, 14), new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.0, depthWrite: false }));
  const tag = label(`${k + 1}`, col, "#fff");
  tag.position.y = side * 0.5 + 4;
  const beam = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), V(...M.bs).sub(V(...ris.site))]),
    new THREE.LineDashedMaterial({ color: 0xe07a2f, dashSize: 3, gapSize: 2, transparent: true, opacity: 0.55, fog: false }));
  beam.computeLineDistances();
  g.add(face, glow, tag, beam);
  if (ris.mast > 0) {
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.25, 0.25, ris.mast, 8), new THREE.MeshLambertMaterial({ color: 0x13203a }));
    pole.position.y = -ris.mast / 2 - side * 0.3;
    g.add(pole);
  }
  g.position.copy(V(...ris.site));
  g.userData = { face, glow, tag, beam, k };
  return g;
}

function bsObject(site, text) {
  const g = new THREE.Group();
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.35, 5, 10), new THREE.MeshLambertMaterial({ color: 0x13203a, fog: false }));
  mast.position.y = -2.5;
  const head = new THREE.Mesh(new THREE.ConeGeometry(2.2, 4, 4), new THREE.MeshLambertMaterial({ color: 0xe07a2f, fog: false }));
  head.position.y = 1;
  const tag = label(text, "#13203A", "#fff");
  tag.position.y = 7;
  g.add(mast, head, tag);
  g.position.copy(V(...site));
  g.userData = { head };
  return g;
}
function syncBsObjects() {
  for (const o of bsObjs.values()) scene.remove(o);
  bsObjs.clear();
  state.bss.forEach((b, k) => { const o = bsObject(b.site, `BS ${k + 2}`); o.userData.k = k; scene.add(o); bsObjs.set(b.id, o); });
}

function syncRisObjects() {
  syncBsObjects();
  for (const o of risObjs.values()) scene.remove(o);
  risObjs.clear();
  state.ris.forEach((ris, k) => {
    const o = risObject(ris, k);
    const n = state.ev.res[k].nrm;
    o.userData.face.lookAt(o.position.clone().add(V(n[0], n[1], n[2])));
    o.userData.glow.material.opacity = k === state.sel ? 0.18 : 0;
    o.userData.beam.visible = k === state.sel;
    scene.add(o);
    risObjs.set(ris.id, o);
  });
}

// ------------------------------------------------------------------ evaluation and drawing
// ------------------------------------------------------------------ session (kept in this browser only)
const STORE = `ris-planner-v1${CITY ? "-city" : ""}`;
function save() {
  try {
    localStorage.setItem(STORE, JSON.stringify({
      ris: state.ris.map((r) => ({ base: r.base, mast: r.mast, panels: r.panels, aim: r.aim, mount: r.mount })),
      bss: state.bss.map((b) => ({ site: b.site, mount: b.mount })),
      layer: state.layer, style: state.style, weather: state.weather, cell: state.cell, trees: state.trees, target: state.target, raw: state.raw, zones: $("#t-zones").checked, sites: $("#t-sites").checked, probe: state.probe,
      cam: [...camera.position.toArray(), ...controls.target.toArray()],
    }));
  } catch { /* private mode or storage blocked: the session just is not kept */ }
}
function restore() {
  let s;
  try { s = JSON.parse(localStorage.getItem(STORE) || "null"); } catch { return 0; }
  if (!s) return 0;
  for (const r of s.ris || []) {
    const base = r.base || r.site, mast = Number.isFinite(r.mast) ? r.mast : 0;      // older sessions saved only "site"
    if (![8, 16, 32, 64].includes(r.panels) || !Array.isArray(base) || !base.every(Number.isFinite)) continue;
    if (CITY) { state.ris.push(newRis(base, r.mount || "roof", undefined, r.panels, mast, r.aim || null)); continue; }
    const site = SITES.find((q) => siteKey(q.p) === siteKey(base));   // re-read gains from the data
    if (site) state.ris.push(newRis(site.p, site.m, site.pa, r.panels, mast, r.aim || null));
  }
  for (const b of s.bss || []) {
    if (Array.isArray(b.site) && b.site.length === 3 && b.site.every(Number.isFinite) && insideGrid(b.site) && MOUNT[b.mount])
      state.bss.push({ id: state.nextId++, site: b.site, mount: b.mount, trace: null });
  }
  if (Number.isFinite(s.target) && s.target >= 2 && s.target <= 12) { state.target = s.target; $("#t-target").value = s.target; $("#t-val").textContent = `${s.target.toFixed(1)} Gbit/s`; }
  if (LAYERS.includes(s.layer)) setLayer(s.layer);
  if (WEATHER[s.weather]) setWeather(s.weather);
  if (CELL[s.cell]) setCell(s.cell);
  if (FIELD_STYLES.includes(s.style)) setStyle(s.style);
  if (s.trees === true) setTrees(true);
  if (typeof s.raw === "boolean") { state.raw = s.raw; $("#t-raw").checked = s.raw; }
  if (typeof s.zones === "boolean" && !CITY) { $("#t-zones").checked = s.zones; zonesGroup.visible = s.zones; }
  if (typeof s.sites === "boolean") { $("#t-sites").checked = s.sites; sitesMesh.visible = s.sites; }
  if (Array.isArray(s.cam) && s.cam.length === 6 && s.cam.every(Number.isFinite)) {
    camera.position.fromArray(s.cam.slice(0, 3)); controls.target.fromArray(s.cam.slice(3)); controls.update();
  }
  if (Array.isArray(s.probe)) { state.probe = s.probe; probePin.position.copy(V(s.probe[0], s.probe[1], 0)); probePin.visible = true; $("#probe").hidden = false; }
  return state.ris.length + state.bss.length;
}

function recompute() {
  model.setExtraBs(state.bss.map((b) => b.site));
  state.ev = model.evaluate(state.ris);
  save();
  drawCoverage();
  syncRisObjects();
  renderList();
  renderStats();
  if (state.probe) renderProbe();
}

function bandIndex(v, edges) {
  let b = 0;
  for (let i = 1; i < edges.length; i++) if (v >= edges[i]) b = i;
  return b;
}

function drawCoverage() {
  const { nx, ny, outdoor, bsSnr, K } = model;
  const compare = state.compare, ev = state.ev, L = state.layer;
  const blues = BLUES.map(rgb), nolink = [...rgb(NOLINK), NOLINK_A], pale = [...rgb(PALE), 150];
  const srcCols = [-1, ...state.ris.map((_, k) => k)].map((k) => rgb(srcColor(k)));
  const pass = [...rgb(PASS), 170], fail = [...rgb(FAIL), 120], none = [0, 0, 0, 0], nolinkGrey = [...rgb(NOLINK_GREY), 120];

  // colour of one sample: s = best SNR, src = -1 for the BS or the RIS index, bsOn = BS alone covers it
  function paint(s, src, bsOn) {
    if (L === "off") return none;
    const on = s > K.snr_min;
    if (L === "target") return on && rateGbps(s, K.bw) >= state.target ? pass : fail;
    if (!on) return L === "served" || L === "added" ? nolinkGrey : nolink;
    if (L === "served") return [...srcCols[src + 1], 205];
    if (L === "added") return !compare && !bsOn ? [...srcCols[src + 1], 225] : pale;
    const B = BANDS[L], v = L === "rate" ? rateGbps(s, K.bw) : s;
    return [...blues[bandIndex(v, B.edges)], 215];
  }

  // legend numbers always come from the raw 4 m cells
  const count = { served: new Map(), added: new Map(), pass: 0, out: 0 };
  const snr = compare ? bsSnr : ev.total, via = ev.via;
  const dr = covRaw.image.data;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const c = i * ny + j, o = (j * nx + i) * 4;
    if (!outdoor[c]) { dr.set(none, o); continue; }
    const s = snr[c], src = compare ? -1 : via[c], on = s > K.snr_min, bsOn = bsSnr[c] > K.snr_min;
    count.out++;
    if (on && rateGbps(s, K.bw) >= state.target) count.pass++;
    if (on) count.served.set(src, (count.served.get(src) || 0) + 1);
    if (on && !compare && !bsOn) count.added.set(src, (count.added.get(src) || 0) + 1);
    dr.set(paint(s, src, bsOn), o);
  }
  covRaw.needsUpdate = true;
  const smooth = isField() && L !== "off";
  covMesh.visible = !smooth;
  smoothMesh.visible = smooth && state.style !== "terrain";
  terrainMesh.visible = smooth && state.style === "terrain";
  if (smooth) { drawSmooth(snr, via, compare); drawLegend(count); return; }

  if (!state.raw && FINE === 1) {
    // city: cells drawn as they are, softened only by linear texture filtering
    covFine.image.data.set(dr);
    covFine.needsUpdate = true;
  } else if (!state.raw) {
    // 1 m display: interpolate every source's SNR between the 4 outdoor neighbours, then take the best;
    // "no path" counts as -20 dB so a shadow edge fades over one cell instead of a hard step
    const FLOOR = -20, W = nx * FINE, H = ny * FINE, df = covFine.image.data;
    const maps = compare ? [bsSnr] : [bsSnr, ...ev.res.map((r) => globalMap(r, nx, ny))];
    const val = new Float64Array(maps.length);
    for (let J = 0; J < H; J++) for (let I = 0; I < W; I++) {
      const u = Math.min(Math.max((I + 0.5) / FINE - 0.5, 0), nx - 1), v = Math.min(Math.max((J + 0.5) / FINE - 0.5, 0), ny - 1);
      const i0 = Math.min(Math.floor(u), nx - 2), j0 = Math.min(Math.floor(v), ny - 2), fu = u - i0, fv = v - j0;
      let wsum = 0;
      val.fill(0);
      for (const [di, dj, w] of [[0, 0, (1 - fu) * (1 - fv)], [1, 0, fu * (1 - fv)], [0, 1, (1 - fu) * fv], [1, 1, fu * fv]]) {
        const c = (i0 + di) * ny + (j0 + dj);
        if (!outdoor[c] || w === 0) continue;
        wsum += w;
        for (let m = 0; m < maps.length; m++) val[m] += w * Math.max(maps[m][c], FLOOR);
      }
      const o = (J * W + I) * 4;
      if (wsum < 0.3) { df.set(none, o); continue; }
      let best = -1, s = -Infinity;
      for (let m = 0; m < maps.length; m++) { const x = val[m] / wsum; if (x > s) { s = x; best = m - 1; } }
      df.set(paint(s, best, val[0] / wsum > K.snr_min), o);
    }
    covFine.needsUpdate = true;
  }
  if (covMesh.material.map !== (state.raw ? covRaw : covFine)) {
    covMesh.material.map = state.raw ? covRaw : covFine;
    covMesh.material.needsUpdate = true;
  }
  drawLegend(count);
}

// smooth style: per cell a value (SNR, or the target margin) and a colour/mask; indoor cells borrow their
// neighbours' values so the GPU interpolation draws no false contours along walls (buildings hide them anyway)
function drawSmooth(snr, via, compare) {
  const { nx, ny, outdoor, bsSnr, K } = model, L = state.layer, n = nx * ny;
  const v = new Float32Array(n).fill(NaN), col = new Uint8Array(n * 4), srcI = new Uint8Array(n);
  const cols = [-1, ...state.ris.map((_, k) => k)].map((k) => rgb(srcColor(k)));
  const pass = rgb(PASS);
  for (let c = 0; c < n; c++) {
    if (!outdoor[c]) continue;
    const s = snr[c], on = s > K.snr_min, src = compare ? -1 : via[c];
    v[c] = Math.max(s, SMOOTH_FLOOR);
    srcI[c] = Math.min(src + 1, 8);
    let rgbA = null, m = 0;
    if (L === "served") { rgbA = cols[src + 1]; m = on ? 255 : 0; }
    else if (L === "added") { rgbA = cols[src + 1]; m = on && !compare && !(bsSnr[c] > K.snr_min) ? 255 : 0; }
    else if (L === "target") { rgbA = pass; m = on && rateGbps(s, K.bw) >= state.target ? 255 : 0; }
    if (rgbA) col.set([...rgbA, m], c * 4);
  }
  // city radio map: soften Monte Carlo noise so contours run smoothly: close isolated "no path" holes inside
  // coverage (5+ of 8 neighbours have a path), then a 3 x 3 mean over outdoor cells
  if (FINE === 1) {
    const h = Float32Array.from(v);
    for (let i = 1; i < nx - 1; i++) for (let j = 1; j < ny - 1; j++) {
      const c = i * ny + j;
      if (h[c] !== SMOOTH_FLOOR) continue;
      let sum = 0, k = 0;
      for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) { const x = h[c + di * ny + dj]; if (x > SMOOTH_FLOOR) { sum += x; k++; } }
      if (k >= 5) v[c] = sum / k;
    }
    const w = Float32Array.from(v);
    for (let i = 1; i < nx - 1; i++) for (let j = 1; j < ny - 1; j++) {
      const c = i * ny + j;
      if (Number.isNaN(w[c])) continue;
      let sum = 0, k = 0;
      for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) { const x = w[c + di * ny + dj]; if (!Number.isNaN(x)) { sum += x; k++; } }
      v[c] = sum / k;
    }
  }
  for (let pass2 = 0; pass2 < 3; pass2++) {          // grow values into buildings, 3 cells deep
    const w = Float32Array.from(v);
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      const c = i * ny + j;
      if (!Number.isNaN(w[c])) continue;
      let sum = 0, k = 0, from = -1;
      for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const ii = i + di, jj = j + dj;
        if (ii < 0 || jj < 0 || ii >= nx || jj >= ny) continue;
        const x = w[ii * ny + jj];
        if (!Number.isNaN(x)) { sum += x; k++; from = ii * ny + jj; }
      }
      if (k) { v[c] = sum / k; col.copyWithin(c * 4, from * 4, from * 4 + 4); srcI[c] = srcI[from]; }
    }
  }
  const tv = smoothVal.image.data, tc = smoothCol.image.data, ts = smoothSrc.image.data;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const c = i * ny + j, o = j * nx + i, x = Number.isNaN(v[c]) ? V_MIN : v[c];
    tv[o] = Math.round(Math.min(Math.max((x - V_MIN) / V_SPAN, 0), 1) * 255);
    tc.set(col.subarray(c * 4, c * 4 + 4), o * 4);
    ts[o] = srcI[c];
  }
  smoothSrc.needsUpdate = true;
  const filter = state.raw ? THREE.NearestFilter : THREE.LinearFilter;
  for (const t of [smoothVal, smoothCol]) { t.magFilter = filter; if (t !== smoothVal) t.minFilter = filter; t.needsUpdate = true; }
  const U = smoothMesh.material.uniforms;
  const lv = L === "rate" ? [0, ...BANDS.rate.edges.slice(1).map(snrOfRate)] : L === "snr" ? BANDS.snr.edges
    : L === "target" ? [snrOfRate(state.target)] : [0];
  U.mode.value = L === "rate" || L === "snr" ? 0 : 1;
  U.levels.value.set(...[...lv, 0, 0, 0].slice(0, 4));
  U.nlev.value = Math.min(lv.length, 4);
  U.waves.value = state.style === "waves" ? 1 : 0;
  [M.bs, ...state.ris.slice(0, 8).map((r) => r.site)].forEach((p, k) => { const w = V(...p); U.srcPos.value[k].set(w.x, w.z); });
}

// a RIS result lives on its own window of cells; spread it onto the whole grid for drawing
function globalMap(r, nx, ny) {
  const g = new Float32Array(nx * ny).fill(-Infinity), w = r.w;
  for (let li = 0; li < w.ni; li++) for (let lj = 0; lj < w.nj; lj++) g[(w.i0 + li) * ny + (w.j0 + lj)] = r.snr[li * w.nj + lj];
  return g;
}

function drawLegend(count) {
  const L = state.layer, K = model.K, m2 = (n) => `${fmt(n * K.cell_m2)} m²`;
  $("#leg-wrap").hidden = L === "off";
  const item = (col, text, val = "") => `<li><i style="background:${col}"></i><span>${text}</span><b>${val}</b></li>`;
  const smooth = isField();
  const noLink = smooth ? "" : item(L === "served" || L === "added" ? `rgba(${rgb(NOLINK_GREY)},.6)` : `rgba(${rgb(NOLINK)},.55)`, "No link (SNR below 0 dB)");
  let title = "", body = "";
  if (isField() && BANDS[L]) {
    const B = BANDS[L], ticks = L === "rate" ? B.edges.slice(1).map((r) => [snrOfRate(r), r]) : B.edges.slice(1).map((e) => [e, e]);
    const lab = (x, t) => `<span style="left:${(100 * x) / SMOOTH_TOP}%">${t}</span>`;
    title = `${B.title}, ${B.unit}`;
    body = `<div class="sm-ramp" style="background:linear-gradient(90deg, ${SMOOTH_LO}66, ${SMOOTH_HI}d0)"></div>`
      + `<div class="sm-ticks">${lab(0, L === "rate" ? "2" : "0")}${ticks.map(([x, t]) => lab(x, t)).join("")}</div>`
      + `<ul class="leg-items"><li><i class="ln bold"></i><span>Edge of coverage (SNR 0 dB)</span><b></b></li>`
      + `<li><i class="ln"></i><span>Contours at ${ticks.map((t) => t[1]).join(" / ")} ${B.unit}</span><b></b></li></ul>`
      + `<p class="leg-sum">No colour = no link. Darker blue = stronger signal.${state.style === "terrain" ? " Height = signal strength (flat at 0 dB, full from 30 dB)." : state.style === "waves" ? " Rings travel out from the source of the best link." : ""}</p>`;
    $("#leg-title").textContent = title;
    $("#leg-body").innerHTML = body;
    $("#leg-wrap").hidden = false;
    return;
  }
  if (BANDS[L]) {
    const B = BANDS[L];
    title = `${B.title}, ${B.unit}`;
    body = `<ul class="leg-items">${B.labels.map((t, i) => item(BLUES[i], t)).reverse().join("")}${noLink}</ul>`;
  } else if (L === "served") {
    title = "Best link comes from";
    const rows = [-1, ...state.ris.map((_, k) => k)].map((k) => item(srcColor(k), k < 0 ? (state.bss.length ? "Base stations" : "Base station") : `RIS ${k + 1}`, m2(count.served.get(k) || 0)));
    body = `<ul class="leg-items">${rows.join("")}${noLink}</ul>`;
  } else if (L === "added") {
    title = "Area the RIS bring online";
    const tot = [...count.added.values()].reduce((a, b) => a + b, 0);
    const rows = state.ris.map((_, k) => item(srcColor(k), `RIS ${k + 1}`, m2(count.added.get(k) || 0)));
    body = `<ul class="leg-items">${rows.join("")}${smooth ? "" : item(PALE, "Already covered by the base station")}${noLink}</ul>`
      + `<p class="leg-sum">${state.ris.length ? `Added: <b>${m2(tot)}</b>` : "Add a RIS to see the area it brings online"}</p>`;
  } else if (L === "target") {
    title = `Target: at least ${state.target.toFixed(1)} Gbit/s`;
    const share = count.out ? (100 * count.pass) / count.out : 0;
    body = `<ul class="leg-items">${item(PASS, "Meets the target")}${smooth ? `<li><i class="ln bold"></i><span>Where the rate reaches the target</span><b></b></li>` : item(`rgba(${rgb(FAIL)},.5)`, "Below the target or no link")}</ul>`
      + `<p class="leg-sum"><b>${share.toFixed(1)} %</b> of the outdoor area meets the target. Any link (SNR above 0 dB) already gives 2 Gbit/s.</p>`;
  }
  $("#leg-title").textContent = title;
  $("#leg-body").innerHTML = body;
}

function setStyle(v) {
  state.style = v;
  document.querySelectorAll("#style button").forEach((x) => { x.classList.toggle("on", x.dataset.v === v); x.setAttribute("aria-checked", x.dataset.v === v); });
  // smooth: quieter greens and blues on the ground so the coverage is the one colour that stands out
  scene.traverse((o) => {
    if (o.name !== "ground" || !o.material?.color) return;
    const m = o.material;
    m.userData.c0 ??= m.color.clone();
    m.color.copy(m.userData.c0);
    if (v !== "bands") { const g = m.color.r * 0.3 + m.color.g * 0.59 + m.color.b * 0.11; m.color.lerp(new THREE.Color(g, g, g), 0.6); }
  });
}

function setLayer(v) {
  state.layer = v;
  document.querySelectorAll("#layer button").forEach((x) => { x.classList.toggle("on", x.dataset.v === v); x.setAttribute("aria-checked", x.dataset.v === v); });
  $("#target-row").hidden = v !== "target";
}

// ------------------------------------------------------------------ UI
function buildUI() {
  document.querySelectorAll("#mode button").forEach((b) => {
    b.classList.toggle("on", b.dataset.m === MODE);
    b.addEventListener("click", () => { if (b.dataset.m !== MODE) { save(); location.search = b.dataset.m === "city" ? "?mode=city" : ""; } });
  });
  if (CITY) {
    $("#sites-row").hidden = true;
    $("#zones-row").hidden = true;
    zonesGroup.visible = false;
    $("#empty-text").textContent = `No RIS yet. The map shows what the base station on building 11 covers on its own, 1.2 × 1.2 km at ${cellM()} m.`;
    $("#brand-sub").textContent = `City · 1.2 km · ${cellM()} m radio map`;
    $("#raw-label").textContent = `Show raw ${cellM()} m cells`;
  }
  // the panel sits 10 px under the header, whatever height the header ends up with (fonts, mode switch)
  const placeSide = () => {
    const top = Math.round($(".brand").getBoundingClientRect().bottom + 10);
    Object.assign($("#side").style, { top: `${top}px`, maxHeight: `calc(100% - ${top + 16}px)` });
  };
  placeSide();
  addEventListener("resize", placeSide);
  document.fonts?.ready.then(placeSide);
  document.querySelectorAll(".size").forEach((b) => b.addEventListener("click", () => startPlacing(+b.dataset.n)));
  $("#add-bs").addEventListener("click", startPlacingBs);
  $("#banner-cancel").addEventListener("click", stopModes);
  document.querySelectorAll("#layer button").forEach((b) => b.addEventListener("click", () => { setLayer(b.dataset.v); drawCoverage(); save(); }));
  document.querySelectorAll("#style button").forEach((b) => b.addEventListener("click", () => { setStyle(b.dataset.v); drawCoverage(); save(); }));
  $("#weather").addEventListener("change", (e) => { setWeather(e.target.value); recompute(); });
  setWeather("off");
  $("#cell").addEventListener("change", (e) => { setCell(e.target.value); recompute(); });
  setCell("measured");
  $("#trees-row").hidden = !model.hasTrees;
  $("#t-trees").addEventListener("change", (e) => { setTrees(e.target.checked); recompute(); });
  $("#t-target").addEventListener("input", (e) => {
    state.target = +e.target.value;
    $("#t-val").textContent = `${state.target.toFixed(1)} Gbit/s`;
    drawCoverage();
    save();
  });
  $("#t-zones").addEventListener("change", (e) => { zonesGroup.visible = e.target.checked; save(); });
  $("#t-raw").addEventListener("change", (e) => { state.raw = e.target.checked; drawCoverage(); save(); });
  $("#t-sites").addEventListener("change", () => { sitesMesh.visible = $("#t-sites").checked || !!state.placing; save(); });
  controls.addEventListener("end", save);
  addEventListener("pagehide", save);
  $("#t-compare").addEventListener("change", (e) => { state.compare = e.target.checked; drawCoverage(); renderStats(); });
  $("#clear").addEventListener("click", () => { state.ris = []; state.bss = []; state.sel = -1; recompute(); toast("All RIS and extra base stations removed"); });
  $("#probe-close").addEventListener("click", () => { state.probe = null; probePin.visible = false; $("#probe").hidden = true; pathGroup.clear(); save(); });
  addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return;
    if (e.key === "Escape") { if (drag) cancelDrag(); else stopModes(); }
    if (e.target.tagName === "SELECT") return;
    const li = "123456".indexOf(e.key);
    if (li >= 0 && !e.metaKey && !e.ctrlKey && !e.altKey) { setLayer(LAYERS[li]); drawCoverage(); save(); }
    if ((e.key === "b" || e.key === "B") && !e.repeat) { state.compare = true; $("#t-compare").checked = true; drawCoverage(); renderStats(); }
    if ((e.key === "Delete" || e.key === "Backspace") && state.sel >= 0) removeRis(state.sel);
  });
  addEventListener("keyup", (e) => {
    if (e.key === "b" || e.key === "B") { state.compare = false; $("#t-compare").checked = false; drawCoverage(); renderStats(); }
  });
}

function startPlacing(n) {
  state.aiming = -1;
  state.placing = state.placing === n ? 0 : n;
  document.querySelectorAll(".size").forEach((b) => b.classList.toggle("on", +b.dataset.n === state.placing));
  sitesMesh.visible = (!!state.placing || $("#t-sites").checked) && !CITY;
  view.classList.toggle("placing", !!state.placing);
  $("#banner").hidden = !state.placing;
  $("#banner-text").innerHTML = CITY
    ? `Click any <b>roof or wall</b> to place a <b>${n}-panel</b> RIS, or the ground for a 10 m pole`
    : `Click a highlighted spot to place a <b>${n}-panel</b> RIS &nbsp;<span style="opacity:.7">● roof &nbsp;● wall &nbsp;● pole</span>`;
  $("#hintbar").style.opacity = state.placing ? 0 : 1;
}

function startPlacingBs() {
  const on = !state.placingBs;
  stopModes();
  state.placingBs = on;
  $("#add-bs").classList.toggle("on", on);
  view.classList.toggle("placing", on);
  $("#banner").hidden = !on;
  $("#banner-text").innerHTML = "Click any <b>roof or wall</b> to place a <b>base station</b> (3 m mast on roofs), or the ground for a 10 m pole";
  $("#hintbar").style.opacity = on ? 0 : 1;
}
// a base station mounting point: like a RIS, but a 3 m mast on roofs
function bsSite(hit) {
  const f = freeSite(hit);
  if (f.mount === "roof") f.site[2] = Math.round((f.site[2] + 2) * 10) / 10;
  return f;
}
function placeBsAt(f) {
  if (state.bss.some((b) => siteKey(b.site) === siteKey(f.site))) { toast("There is already a base station here"); return; }
  state.bss.push({ id: state.nextId++, site: f.site, mount: f.mount, trace: null });
  state.selBs = state.bss.length - 1;
  stopModes();
  recompute();
  const k = state.bss.length - 1, st = model.extraStats()[k];
  toast(`Base station ${k + 2} placed: ${fmt(st.coveredM2)} m² in its reach, ${fmt(st.addedM2)} m² new (quick estimate)`);
}
function removeBs(k) {
  state.bss.splice(k, 1);
  state.selBs = -1;
  recompute();
}

function startAiming(k) {
  state.placing = 0;
  document.querySelectorAll(".size").forEach((b) => b.classList.remove("on"));
  state.aiming = state.aiming === k ? -1 : k;
  view.classList.toggle("placing", state.aiming >= 0);
  $("#banner").hidden = state.aiming < 0;
  $("#banner-text").innerHTML = `Click the ground where <b>RIS ${k + 1}</b> should aim`;
  renderList();
}

function stopModes() {
  state.placing = 0;
  state.placingBs = false;
  $("#add-bs")?.classList.remove("on");
  state.aiming = -1;
  document.querySelectorAll(".size").forEach((b) => b.classList.remove("on"));
  sitesMesh.visible = $("#t-sites").checked;
  hoverMesh.visible = false;
  view.classList.remove("placing");
  $("#banner").hidden = true;
  $("#hintbar").style.opacity = 1;
  renderList();
}

function placeRis(idx) {
  const s = SITES[idx];
  placeRisAt(s.p, s.m, s.pa);
}

// campus traces: a full-grid dB list, plus the traced BS -> RIS gain when the server sent it
function campusExact(v) {
  if (Array.isArray(v)) return v;
  if (Array.isArray(v.db) && v.pa === undefined) return v.db;
  return { pa: v.pa ?? -Infinity, i0: 0, j0: 0, ni: M.gx.length, nj: M.gy.length, db: v.db };
}

// a RIS hangs at its mounting point (base) plus an optional mast; the study's ray-traced Pa only holds without a mast
function newRis(base, mount, studyPa, panels, mast = 0, aim = null) {
  const r = { id: state.nextId++, base, mount, studyPa, panels, mast: 0, aim, trace: null };
  setMast(r, mast);
  return r;
}
function setMast(r, m) {
  r.mast = Math.max(0, Math.min(MAST_MAX, Math.round(m)));
  r.site = [r.base[0], r.base[1], Math.round((r.base[2] + r.mast) * 10) / 10];
  r.pa = r.mast === 0 ? r.studyPa : undefined;
}

function placeRisAt(site, mount, pa) {
  if (state.ris.some((r) => siteKey(r.site) === siteKey(site))) { toast("There is already a RIS at this spot"); return; }
  state.ris.push(newRis(site, mount, pa, state.placing));
  state.sel = state.ris.length - 1;
  stopModes();
  recompute();
  const k = state.sel, gain = state.ev.gainM2[k];
  if (!(state.ev.res[k].pa > -Infinity)) toast(`RIS ${k + 1}: the base station cannot see this spot, so it reflects nothing. Try a higher spot`);
  else toast(gain > 0 ? `RIS ${k + 1} brings ${fmt(gain)} m² of shadow online` : `RIS ${k + 1} placed. No new coverage here: try a bigger RIS or another spot`);
}

// city: a mounting point from a hit on a building (roof or wall) or on the ground (10 m pole)
function freeSite(hit) {
  const p = hit.point, r1 = (v) => Math.round(v * 10) / 10;
  if (hit.object.name === "building") {
    const n = hit.face.normal, ns = [n.x, -n.z, n.y];
    const roof = ns[2] > 0.7;
    const site = roof ? [p.x, -p.z, p.y + 1] : [p.x + ns[0] * 0.6, -p.z + ns[1] * 0.6, p.y];
    return { site: site.map(r1), mount: roof ? "roof" : "facade" };
  }
  return { site: [r1(p.x), r1(-p.z), 10], mount: "pole" };
}

function insideGrid(s) {
  return s[0] >= M.gx[0] && s[0] <= M.gx.at(-1) && s[1] >= M.gy[0] && s[1] <= M.gy.at(-1);
}

function removeRis(k) {
  state.ris.splice(k, 1);
  state.sel = -1;
  recompute();
}

function renderList() {
  const ul = $("#ris-list");
  $("#empty").hidden = state.ris.length > 0;
  $("#clear").hidden = state.ris.length + state.bss.length < 2;
  ul.innerHTML = "";
  $("#empty").hidden = state.ris.length + state.bss.length > 0;
  const est = model.extraStats();
  state.bss.forEach((b, k) => {
    const li = document.createElement("li");
    li.className = "ris" + (k === state.selBs ? " sel open" : "");
    const st = est[k] || { coveredM2: 0, addedM2: 0, exact: false }, tr = b.trace;
    const dist = Math.hypot(b.site[0] - M.bs[0], b.site[1] - M.bs[1], b.site[2] - M.bs[2]);
    li.innerHTML = `
      <div class="ris-top">
        <span class="badge bs" style="background:${srcColor(-1)}">BS${k + 2}</span>
        <div class="grow">
          <div class="ris-name">Base station ${k + 2}</div>
          <div class="ris-sub"><span class="tag ${st.exact ? "exact" : "est"}" title="${st.exact ? "Full Sionna RT ray tracing, reflections included" : "Instant estimate: direct line of sight only, no reflections"}">${st.exact ? "ray-traced" : "quick estimate"}</span> ${MOUNT[b.mount]} · ${b.site[2]} m high · ${Math.round(dist)} m to BS 1</div>
        </div>
        <div class="ris-gain">+${fmt(st.addedM2)} m²<small>new coverage</small></div>
      </div>
      <div class="ris-ctl">
        ${st.exact ? "" : `<button class="chip-btn trace" ${state.exact && !tr ? "" : "disabled"} title="${state.exact ? "Replace the quick estimate with full Sionna RT ray tracing from this base station" : "Start the app with serve.py to enable ray tracing"}">${tr ? (tr.state === "error" ? "Retry ray-trace" : "Ray-tracing…") : `Ray-trace · ${CITY ? "15 s" : "2 min"}`}</button>`}
        <button class="chip-btn del" title="Remove">Remove</button>
      </div>
      ${tr && tr.state !== "done" && tr.state !== "error" ? `<div class="progress"><i style="width:${Math.max(4, tr.progress * 100)}%"></i></div>` : ""}`;
    li.querySelector(".ris-top").addEventListener("click", () => { state.selBs = state.selBs === k ? -1 : k; renderList(); });
    li.querySelector(".ris-top").addEventListener("dblclick", () => flyTo(b.site));
    const tb = li.querySelector(".trace");
    if (tb) tb.addEventListener("click", () => runTrace(b));
    li.querySelector(".del").addEventListener("click", () => removeBs(k));
    ul.appendChild(li);
  });
  state.ris.forEach((r, k) => {
    const li = document.createElement("li");
    li.className = "ris" + (k === state.sel ? " sel open" : "");   // only the selected card shows its controls
    const exact = model.isExact(r.site);
    const dist = Math.hypot(r.site[0] - M.bs[0], r.site[1] - M.bs[1], r.site[2] - M.bs[2]);
    const g = state.ev.gainM2[k];
    const tr = r.trace;
    li.innerHTML = `
      <div class="ris-top">
        <span class="badge" style="background:${srcColor(k)}">${k + 1}</span>
        <div class="grow">
          <div class="ris-name">${r.panels} panels <span class="tag ${exact ? "exact" : "est"}" title="${exact ? "Full Sionna RT ray tracing, reflections included" : "Instant estimate: direct line of sight only, no reflections"}">${exact ? "ray-traced" : "quick estimate"}</span></div>
          <div class="ris-sub">${MOUNT[r.mount]}${r.mast ? ` + ${r.mast} m mast` : ""} · ${r.site[2]} m high · ${Math.round(dist)} m to BS</div>
        </div>
        <div class="ris-gain">${g > 0 ? "+" + fmt(g) : "0"} m²<small>shadow covered</small></div>
      </div>
      <div class="ris-ctl">
        <div class="mini-seg" aria-label="Size">${[8, 16, 32, 64].map((n) => `<button data-n="${n}" class="${n === r.panels ? "on" : ""}">${n}</button>`).join("")}</div>
        <div class="mast" title="Raise the panel on a mast above its mounting point (0 to ${MAST_MAX} m)">
          <span>Mast</span><button class="m-dn" aria-label="Lower" ${r.mast <= 0 ? "disabled" : ""}>−</button><b>${r.mast} m</b><button class="m-up" aria-label="Raise" ${r.mast >= MAST_MAX ? "disabled" : ""}>+</button>
        </div>
        <button class="chip-btn aim ${state.aiming === k ? "on" : ""}" title="Auto: the panel turns to cover the most shadow. Or click to pick a spot on the ground.">${r.aim ? "Aimed" : state.aiming === k ? "Pick spot…" : "Auto aim"}</button>
        ${exact ? "" : `<button class="chip-btn trace" ${state.exact && !tr ? "" : "disabled"} title="${state.exact ? `Replace the quick estimate with full Sionna RT ray tracing from this RIS: reflections off walls and ground included. About ${CITY ? "15 s" : "2 min"}, you can keep working.` : "Start the app with serve.py to enable ray tracing"}">${tr ? (tr.state === "error" ? "Retry ray-trace" : "Ray-tracing…") : `Ray-trace · ${CITY ? "15 s" : "2 min"}`}</button>`}
        <button class="chip-btn del" title="Remove (Delete)">Remove</button>
      </div>
      ${tr && tr.state !== "done" && tr.state !== "error" ? `<div class="progress"><i style="width:${Math.max(4, tr.progress * 100)}%"></i></div>` : ""}`;
    li.querySelector(".ris-top").addEventListener("click", () => { state.sel = state.sel === k ? -1 : k; syncRisObjects(); renderList(); });
    li.querySelector(".ris-top").addEventListener("dblclick", () => flyTo(r.site));
    li.querySelectorAll(".mini-seg button").forEach((b) => b.addEventListener("click", () => { r.panels = +b.dataset.n; state.sel = k; recompute(); }));
    for (const [cls, d] of [[".m-up", 1], [".m-dn", -1]]) li.querySelector(cls).addEventListener("click", () => {
      if (r.trace) { toast("Wait for the ray-trace of this RIS to finish"); return; }
      setMast(r, r.mast + d);
      state.sel = k;
      recompute();
    });
    li.querySelector(".aim").addEventListener("click", () => {
      if (r.aim) { r.aim = null; recompute(); toast(`RIS ${k + 1}: back to auto aim`); } else startAiming(k);
    });
    const tb = li.querySelector(".trace");
    if (tb) tb.addEventListener("click", () => runTrace(r));
    li.querySelector(".del").addEventListener("click", () => removeRis(k));
    ul.appendChild(li);
  });
}

function renderStats() {
  const st = state.ev.stats;
  const cov = state.compare ? st.covBs : st.cov;
  animateNum($("#s-cov"), cov * 100, 1);
  const d = (st.cov - st.covBs) * 100;
  const bsw = state.bss.length ? `${state.bss.length + 1} base stations` : "base station";
  $("#s-delta").innerHTML = state.compare ? `${bsw} only (release B to compare)`
    : state.ris.length ? `<b>+${d.toFixed(1)} pts</b> vs ${bsw} alone (${(st.covBs * 100).toFixed(1)} %)` : `${bsw} only`;
  $("#s-bar-bs").style.width = `${st.covBs * 100}%`;
  $("#s-bar-ris").style.width = `${(state.compare ? st.covBs : st.cov) * 100}%`;
  animateNum($("#s-res"), state.compare ? 0 : st.rescuedM2, 0);
  const rates = state.compare ? null : st.medianRate;
  $("#s-rate").textContent = (rates ?? medianBs()).toFixed(1);
  const cp = state.ev.campus;
  $("#s-campus").hidden = !CITY || !cp;
  if (CITY && cp) $("#s-campus").innerHTML = `Campus area: <b>${((state.compare ? cp.covBs : cp.cov) * 100).toFixed(1)} %</b>${state.ris.length && !state.compare ? ` (BS alone ${(cp.covBs * 100).toFixed(1)} %)` : ""}`;
}

let _mbs;
function medianBs() {
  if (_mbs == null) {
    const r = [];
    for (let i = 0; i < model.n; i++) if (model.outdoor[i] && model.bsSnr[i] > 0) r.push(rateGbps(model.bsSnr[i], model.K.bw));
    r.sort((a, b) => a - b);
    _mbs = r[r.length >> 1];
  }
  return _mbs;
}

function animateNum(el, to, dec) {
  const from = parseFloat(el.dataset.v ?? to), t0 = performance.now(), dur = 450;
  el.dataset.v = to;
  const step = (t) => {
    const f = Math.min(1, (t - t0) / dur), e = 1 - (1 - f) ** 3, v = from + (to - from) * e;
    el.textContent = dec ? v.toFixed(dec) : fmt(v);
    if (f < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

const fmt = (v) => Math.round(v).toLocaleString("en-US").replace(/,/g, " ");
const cellM = () => M.gx[1] - M.gx[0];
// 140 GHz, vertical polarisation, sea level. Gas: ITU-R P.676 (line-by-line); rain: ITU-R P.838.
// Rain cases use air saturated at 15 °C (12.8 g/m³): 1.75 dB/km of gas. Fog: ITU-R P.840, K_l = 7.0 (dB/km)/(g/m³) at 10 °C,
// in air saturated at 10 °C (9.4 g/m³): 1.28 dB/km of gas.
const WEATHER = {
  off: { db: 0, note: "No atmospheric loss, as in the paper." },
  clear: { db: 0.92, note: "Clear air: 0.9 dB/km of oxygen and water vapour (ITU-R P.676, 7.5 g/m³, 15 °C)." },
  fog: { db: 0.35 + 1.28, note: "Fog, 0.05 g/m³ (visibility ~300 m): 0.35 dB/km water droplets (ITU-R P.840) + 1.3 dB/km saturated air at 10 °C = 1.6 dB/km." },
  densefog: { db: 3.53 + 1.28, note: "Dense fog, 0.5 g/m³ (visibility ~50 m): 3.5 dB/km water droplets (ITU-R P.840) + 1.3 dB/km saturated air at 10 °C = 4.8 dB/km." },
  light: { db: 2.84 + 1.75, note: "Drizzle, 2.5 mm/h: 2.8 dB/km rain (ITU-R P.838) + 1.75 dB/km humid air = 4.6 dB/km." },
  rain: { db: 7.00 + 1.75, note: "Rain, 10 mm/h: 7.0 dB/km rain (ITU-R P.838) + 1.75 dB/km humid air = 8.8 dB/km." },
  heavy: { db: 12.70 + 1.75, note: "Heavy rain, 25 mm/h: 12.7 dB/km rain (ITU-R P.838) + 1.75 dB/km humid air = 14.5 dB/km." },
  storm: { db: 19.94 + 1.75, note: "Downpour, 50 mm/h: 19.9 dB/km rain (ITU-R P.838) + 1.75 dB/km humid air = 21.7 dB/km." },
};
// how each case looks: rain streaks, light (x base), fog distance (x base), sky
const WEATHER_LOOK = {
  off: { drops: 0, light: 1, sky: 0xe8e5de }, clear: { drops: 0, light: 1, sky: 0xe8e5de },
  // haze: fog start/end as multiples of the camera distance, so it reads at any zoom, from above too
  // ground: fog layer [thickness m, opacity at ground]; thinner and lighter for 0.05 g/m³, deeper for 0.5 g/m³
  fog: { drops: 0, light: 0.88, ground: [8, 0.5], sky: 0xe6e8ea },
  densefog: { drops: 0, light: 0.78, ground: [18, 0.82], sky: 0xeceeef },
  light: { drops: 1500, light: 0.88, haze: [1.6, 6], sky: 0xdfdedb, alpha: 0.25 },
  rain: { drops: 4000, light: 0.78, haze: [1.3, 5], sky: 0xd5d7d8, alpha: 0.3 },
  heavy: { drops: 7000, light: 0.68, haze: [1.0, 4], sky: 0xcacdd1, alpha: 0.34 },
  storm: { drops: 11000, light: 0.6, haze: [0.8, 3.2], sky: 0xbfc4c9, alpha: 0.38 },
};
function lookWeather(v) {
  const L = { ...WEATHER_LOOK[v] };
  scene.background.setHex(L.sky);
  atmo.haze = L.haze || null;
  scene.fog = L.ground ? atmo.groundFog : atmo.distFog;
  scene.fog.color.setHex(L.sky);
  if (L.ground) atmo.groundFog.density = L.ground[0] + L.ground[1];   // see the ground-fog shader at the top
  if (!atmo.haze) { atmo.distFog.near = atmo.fog[0]; atmo.distFog.far = atmo.fog[1]; }
  atmo.hemi.intensity = 1.1 * L.light;
  atmo.sun.intensity = 1.6 * L.light * L.light;      // the sun fades faster than the sky light
  atmo.rain.visible = L.drops > 0;
  atmo.rain.geometry.setDrawRange(0, L.drops * 2);
  atmo.alpha = L.alpha || 0;
}
const _v1 = new THREE.Vector3(), _v2 = new THREE.Vector3();
const RAIN_SIDE = new THREE.Color(0x5d6f86), RAIN_TOP = new THREE.Color(0xf5f8fc);
function animateRain(dt) {
  const r = atmo.rain;
  if (atmo.haze) {
    const dc = camera.position.distanceTo(controls.target);
    atmo.distFog.near = dc * atmo.haze[0];
    atmo.distFog.far = dc * atmo.haze[1];
  }
  if (!r.visible) return;
  // box around the view target, sized by zoom; seen from above, vertical streaks would shrink to dots,
  // so the streaks lean towards the bottom of the screen the more the camera looks down
  const d = camera.position.distanceTo(controls.target), t = controls.target;
  const look = camera.getWorldDirection(_v1), down = Math.max(0, -look.y);
  const up = _v2.set(0, 1, 0).applyQuaternion(camera.quaternion).setY(0);
  if (up.lengthSq() > 1e-6) up.normalize();
  const sx = d * 0.9, sy = d * 0.8, k = 1.6 * down * down;
  r.matrix.set(sx, k * up.x * sy, 0, t.x, 0, sy, 0, t.y, 0, k * up.z * sy, sx, t.z, 0, 0, 0, 1);
  r.matrixWorldNeedsUpdate = true;
  // dark streaks read against the sky, light ones against the map seen from above
  r.material.color.copy(RAIN_SIDE).lerp(RAIN_TOP, down);
  r.material.opacity = Math.min(0.85, atmo.alpha * (1 + 0.9 * down));
  if (atmo.still) return;
  const p = r.geometry.attributes.position.array, n = r.geometry.drawRange.count / 2, fall = 1.3 * Math.min(dt, 0.05);
  for (let k = 0; k < n; k++) {
    const o = k * 6;
    let y = p[o + 1] - fall * atmo.rs[k];
    if (y < 0) y += 1;
    p[o + 1] = y; p[o + 4] = y + 0.035;
  }
  r.geometry.attributes.position.needsUpdate = true;
}
// RIS cell reflection at 140 GHz (Kutsela et al., IMNE 2026); variants of the placement study (variants/run.sh)
const CELL = {
  measured: { db: -5.13, note: "AAO cell, full-wave (FDTD) model: |r| = 0.70 lit, 0.415 dark, 167° apart, −5.1 dB on every RIS link." },
  lit: { db: -3.10, note: "Lit-state cell: both states |r| = 0.70, 180° apart, −3.1 dB on every RIS link." },
  lossless: { db: 0, note: "Lossless cells: an upper bound on what the panel can deliver." },
};
function setCell(v) {
  state.cell = v;
  model.setCellLoss(CELL[v].db);
  $("#cell").value = v;
  condNote();
}
function setWeather(v) {
  state.weather = v;
  lookWeather(v);
  model.setWeather(WEATHER[v].db);
  $("#weather").value = v;
  condNote();
}
// one short line under the conditions: where the numbers come from (full detail in the tooltips)
function condNote() {
  const parts = [state.cell !== "measured" && CELL[state.cell].note, state.weather !== "off" && WEATHER[state.weather].note,
    state.trees && `Trees: ${(D.spec.trees?.drawn.length || 0) / 5} OSM crowns, ~1.8 dB per metre of crown on each hop (sizes assumed).`].filter(Boolean);
  $("#wx-note").hidden = !parts.length;
  $("#wx-note").textContent = parts.join(" ");
}
function setTrees(on) {
  state.trees = on && model.hasTrees;
  model.setTrees(state.trees);
  $("#t-trees").checked = state.trees;
  if (treesGroup) treesGroup.visible = state.trees;
  condNote();
}
const fmtM = (d) => (d >= 1000 ? `${(d / 1000).toFixed(2)} km` : `${Math.round(d)} m`);

// ------------------------------------------------------------------ probe
function setProbe(x, y) {
  state.probe = [x, y];
  probePin.position.copy(V(x, y, 0));
  probePin.visible = true;
  renderProbe();
  $("#probe").hidden = false;
  save();
}

function renderProbe() {
  const [x, y] = state.probe, p = model.probe(x, y, state.ris, state.ev);
  const covered = p.covered && !p.indoor && !p.outside;
  $("#p-where").textContent = p.outside ? "Outside the studied area" : p.indoor ? "Inside a building" : `Spot ${Math.round(x)} m E, ${Math.round(y)} m N`;
  $("#p-dot").classList.toggle("no", !covered);
  $("#p-state").textContent = p.outside || p.indoor ? "Not evaluated" : covered ? "Covered" : "No link";
  $("#p-rate").innerHTML = covered ? `${p.rate.toFixed(2)} <small style="font-size:12px">Gbit/s</small>` : "–";
  $("#p-snr").innerHTML = p.snr > -200 ? `${p.snr.toFixed(1)} <small style="font-size:12px">dB</small>` : "–";
  const max = Math.max(30, ...p.links.map((l) => l.snr));
  $("#p-links").innerHTML = p.links.map((l) => {
    const ok = l.snr > -200, best = covered && l === p.best;
    const w = ok ? Math.max(2, Math.min(100, ((l.snr + 30) / (max + 30)) * 100)) : 0;
    const col = srcColor(l.kind === "bs" ? -1 : l.k);
    const dist = l.kind === "bs" ? `${fmtM(l.dist)} away${l.bs != null && !l.exact ? " · quick estimate" : ""}` : `${fmtM(l.dist)} away · BS → RIS ${fmtM(l.hop1)}`;
    return `<li class="${best ? "best" : ""} ${ok ? "" : "none"}"><span class="lname"><i style="background:${col}"></i>${l.name}</span>
      <span class="lval">${ok ? `${l.snr.toFixed(1)} dB` : "blocked"}</span>
      <span class="ldist">${dist}</span>
      <span class="lbar"><i style="width:${w}%;background:${col}"></i></span></li>`;
  }).join("");
  const est = p.links.some((l) => l.kind === "ris" && !l.exact);
  $("#p-note").textContent = `Base station: ${CITY ? `Sionna radio map with diffraction, ${cellM()} m cells` : "ray-traced, nearest 4 m cell"}.${est ? " RIS links from a quick estimate: direct line of sight only, no reflections." : ""} Covered = SNR above 0 dB; rate = Shannon over 2 GHz.${state.weather === "off" ? "" : ` Weather: ${(Math.round(WEATHER[state.weather].db * 10) / 10).toFixed(1)} dB/km over each link.`}${state.trees ? " Trees: foliage loss on the straight line of each hop." : ""} The line shows the best link${p.best.kind === "bs" ? " (straight for clarity; the traced path may reflect)" : ""}.`;
  drawPath(x, y, covered ? p.best : null);
  placeProbeCard();
}

// E: the path of the best link to the checked spot (BS -> spot, or BS -> RIS -> spot)
function drawPath(x, y, best) {
  pathGroup.clear();
  if (!best) return;
  const spot = V(x, y, model.M.ue_h), bs = V(...M.bs);
  const seg = (a, b, col, dashed) => {
    const tube = new THREE.Mesh(new THREE.TubeGeometry(new THREE.LineCurve3(a, b), 1, 0.35, 6),
      new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: dashed ? 0.45 : 0.9, depthTest: false }));
    tube.renderOrder = 6;
    pathGroup.add(tube);
  };
  if (best.kind === "bs") seg(best.bs != null ? V(...state.bss[best.bs].site) : bs, spot, srcColor(-1), true);   // may bend via reflections
  else { const r = V(...state.ris[best.k].site); seg(bs, r, srcColor(-1), false); seg(r, spot, srcColor(best.k), false); }
}

function placeProbeCard() {
  if (!state.probe || $("#probe").hidden) return;
  const p = V(state.probe[0], state.probe[1], 9).project(camera);
  const el = $("#probe"), w = el.offsetWidth, h = el.offsetHeight;
  let x = (p.x * 0.5 + 0.5) * innerWidth + 24, y = (-p.y * 0.5 + 0.5) * innerHeight - h / 2;
  if (x + w > innerWidth - 320) x = (p.x * 0.5 + 0.5) * innerWidth - w - 24;
  x = Math.max(372, Math.min(x, innerWidth - w - 16));
  y = Math.max(16, Math.min(y, innerHeight - h - 16));
  el.style.left = `${x}px`;
  el.style.top = `${y}px`;
}

// ------------------------------------------------------------------ ray tracing on request
async function runTrace(r) {
  r.trace = { state: "queued", progress: 0 };
  const t0 = performance.now();
  renderList();
  const expect = CITY ? 40000 : 125000;
  toast(`Ray-tracing started: about ${CITY ? "15 s" : "2 min"}. You can keep working meanwhile`);
  try {
    const isBs = state.bss.includes(r);
    let body = { site: r.site };
    if (CITY && isBs) {
      const w = model.bsWindow(r.site);
      body = { site: r.site, mode: "city", win: w.ni ? [w.i0, w.j0, w.ni, w.nj] : [0, 0, 1, 1] };
    } else if (CITY) {   // trace the widest window this spot could ever need (64 panels, Pa 6 dB above the estimate)
      const pa = model.paOf(r), w = model.windowOf({ site: r.site, panels: 64 }, (pa > -Infinity ? pa : model.paEstimate(r.site)) + 6);
      body = { site: r.site, mode: "city", win: w.ni ? [w.i0, w.j0, w.ni, w.nj] : [0, 0, 1, 1] };
    }
    const { id } = await fetch("api/trace", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then((x) => x.json());
    for (;;) {
      await new Promise((ok) => setTimeout(ok, 1000));
      const j = await fetch(`api/trace/${id}`).then((x) => x.json());
      r.trace = { state: j.state, progress: Math.max(j.progress, Math.min(0.95, (performance.now() - t0) / expect)) };
      if (j.state === "done") {
        model.addExact(r.site, CITY ? { pa: j.pa ?? -Infinity, i0: j.i0, j0: j.j0, ni: j.ni, nj: j.nj, db: j.db } : campusExact(j));
        r.trace = null;
        recompute();
        const k = state.ris.indexOf(r), kb = state.bss.indexOf(r);
        if (k >= 0) toast(`RIS ${k + 1}: ray tracing done, map updated with reflections`);
        if (kb >= 0) toast(`Base station ${kb + 2}: ray tracing done, map updated with reflections`);
        return;
      }
      if (j.state === "error") throw new Error(j.error);
      if (state.ris.includes(r) || state.bss.includes(r)) renderList(); else return;
    }
  } catch (e) {
    r.trace = { state: "error" };
    renderList();
    toast("Ray tracing failed: " + e.message);
  }
}

// ------------------------------------------------------------------ pointer
let downAt = null;
function pick(e) {
  const rect = renderer.domElement.getBoundingClientRect();
  mouse.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  ray.setFromCamera(mouse, camera);
}

const GROUND_PLANE = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
// first hit: a building tile or the ground plane
function sceneHit() {
  const b = ray.intersectObjects(buildingMeshes, false)[0];
  const g = ray.ray.intersectPlane(GROUND_PLANE, new THREE.Vector3());
  if (b && (!g || b.distance <= ray.ray.origin.distanceTo(g))) return b;
  return g ? { point: g, object: { name: "ground" } } : null;
}
function groundHit() {
  const h = sceneHit();
  return h && h.object.name === "ground" ? [h.point.x, -h.point.z] : null;
}

function bsUnderCursor() {
  const groups = [...bsObjs.values()];
  let o = ray.intersectObjects(groups, true)[0]?.object;
  while (o && !groups.includes(o)) o = o.parent;
  return o ? o.userData.k : undefined;
}
function risUnderCursor() {
  const objs = [...risObjs.values()];
  const h = ray.intersectObjects(objs.map((o) => o.userData.face), true)[0];
  return h ? objs.find((q) => q.userData.face === h.object.parent || q.userData.face === h.object)?.userData.k : undefined;
}

// drag a RIS: press on its panel and move. City: any roof or wall, the ground gives a 10 m pole;
// campus: snaps to the study's mounting spots. Coverage is re-evaluated while dragging (throttled).
let drag = null;
function startDrag(e) {
  if (e.button !== 0 || state.placing || state.aiming >= 0) return;
  pick(e);
  const kb = bsUnderCursor();
  if (kb != null) {
    drag = { kind: "bs", k: kb, live: false, site: null, cand: null };
    controls.enabled = false;
    renderer.domElement.setPointerCapture(e.pointerId);
    return;
  }
  const k = risUnderCursor();
  if (k == null) return;
  const r = state.ris[k];
  drag = { kind: "ris", k, live: false, site: null, orig: { base: r.base, mount: r.mount, studyPa: r.studyPa, trace: r.trace }, timer: null, pending: false };
  controls.enabled = false;
  renderer.domElement.setPointerCapture(e.pointerId);
}
function dragCandidate() {
  if (CITY) {
    const h = sceneHit();
    if (!h) return null;
    const f = freeSite(h);
    return insideGrid(f.site) ? { base: f.site, mount: f.mount, pa: undefined } : null;
  }
  const h = ray.intersectObject(sitesMesh, false)[0];
  return h ? { base: SITES[h.instanceId].p, mount: SITES[h.instanceId].m, pa: SITES[h.instanceId].pa } : null;
}
function setBase(r, c) {
  r.base = c.base; r.mount = c.mount; r.studyPa = c.pa; r.trace = c.trace ?? null;
  setMast(r, r.mast);
}
function dragEval() {
  model.setExtraBs(state.bss.map((b) => b.site));
  state.ev = model.evaluate(state.ris);
  drawCoverage();
  syncRisObjects();
  renderStats();
  if (state.probe) renderProbe();
}
function moveDrag(e) {
  if (!drag.live) {
    if (Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) < 5) return;
    drag.live = true;
    if (drag.kind === "ris") state.sel = drag.k;
    view.classList.add("dragging");
    if (!CITY) sitesMesh.visible = true;
  }
  if (drag.kind === "bs") { moveBsDrag(e); return; }
  const tip = $("#tip"), c = dragCandidate();
  const taken = c && state.ris.some((r, j) => j !== drag.k && siteKey(r.base) === siteKey(c.base));
  tip.innerHTML = !c ? `<span class="dim">${CITY ? "Outside the mapped 1.2 km area" : "Move onto a coloured mounting spot"}</span>`
    : taken ? `<span class="dim">Another RIS is already here</span>`
    : `<b>RIS ${drag.k + 1}</b> → ${MOUNT[c.mount]} · ${c.base[2]} m high <span class="dim">· release to place, Esc to cancel</span>`;
  tip.style.left = `${e.clientX}px`; tip.style.top = `${e.clientY}px`;
  tip.hidden = false;
  if (!c || taken || (drag.site && siteKey(drag.site) === siteKey(c.base))) return;
  drag.site = c.base;
  setBase(state.ris[drag.k], c);
  if (drag.timer) { drag.pending = true; return; }
  dragEval();
  drag.timer = setTimeout(function tick() {
    if (!drag) return;
    drag.timer = null;
    if (drag.pending) { drag.pending = false; dragEval(); drag.timer = setTimeout(tick, 120); }
  }, 120);
}
// a base station moves with the cursor; its coverage is computed once, on release (a line-of-sight sweep)
function moveBsDrag(e) {
  const tip = $("#tip"), h = sceneHit(), c = h && bsSite(h);
  const ok = c && insideGrid(c.site) && !state.bss.some((b, j) => j !== drag.k && siteKey(b.site) === siteKey(c.site));
  tip.innerHTML = !c || !insideGrid(c.site) ? `<span class="dim">Outside the mapped area</span>`
    : !ok ? `<span class="dim">Another base station is already here</span>`
    : `<b>BS ${drag.k + 2}</b> → ${MOUNT[c.mount]} · ${c.site[2]} m high <span class="dim">· release to place, Esc to cancel</span>`;
  tip.style.left = `${e.clientX}px`; tip.style.top = `${e.clientY}px`;
  tip.hidden = false;
  if (!ok) return;
  drag.cand = c;
  bsObjs.get(state.bss[drag.k].id)?.position.copy(V(...c.site));
}
function endDrag(cancelled) {
  const d = drag;
  drag = null;
  clearTimeout(d.timer);
  controls.enabled = true;
  view.classList.remove("dragging");
  sitesMesh.visible = $("#t-sites").checked;
  $("#tip").hidden = true;
  if (d.kind === "bs") {
    const b = state.bss[d.k];
    if (!cancelled && d.cand) { b.site = d.cand.site; b.mount = d.cand.mount; b.trace = null; }
    recompute();
    if (cancelled) toast(`Move cancelled: base station ${d.k + 2} is back where it was`);
    else if (d.cand) { const st = model.extraStats()[d.k]; toast(`Base station ${d.k + 2} moved: ${fmt(st.addedM2)} m² new coverage (quick estimate)`); }
    return;
  }
  if (cancelled) setBase(state.ris[d.k], { base: d.orig.base, mount: d.orig.mount, pa: d.orig.studyPa, trace: d.orig.trace });
  recompute();
  if (cancelled) toast(`Move cancelled: RIS ${d.k + 1} is back where it was`);
  else if (d.site) {
    const k = d.k, g = state.ev.gainM2[k];
    toast(!(state.ev.res[k].pa > -Infinity) ? `RIS ${k + 1} moved, but the base station cannot see this spot`
      : `RIS ${k + 1} moved: ${g > 0 ? `${fmt(g)} m² of shadow online` : "no new coverage here"}`);
  }
}
function cancelDrag() { if (drag?.live) endDrag(true); }

function onMove(e) {
  pick(e);
  if (drag) { moveDrag(e); return; }
  const tip = $("#tip");
  if (state.placingBs) {
    const h = sceneHit();
    if (h) {
      const f = bsSite(h), inside = insideGrid(f.site);
      hoverMesh.position.copy(V(...f.site));
      hoverMesh.visible = true;
      tip.innerHTML = inside ? `<b>Base station</b> · ${MOUNT[f.mount]} · ${f.site[2].toFixed(0)} m high` : `<span class="dim">Outside the mapped area</span>`;
      tip.style.left = `${e.clientX}px`; tip.style.top = `${e.clientY}px`;
      tip.hidden = false;
    }
    return;
  }
  if (CITY && state.placing) {
    const h = sceneHit();
    if (h) {
      const f = freeSite(h), inside = insideGrid(f.site);
      const pa = model.paEstimate(f.site);
      hoverMesh.position.copy(V(...f.site));
      hoverMesh.visible = true;
      tip.innerHTML = inside
        ? `<b>${MOUNT[f.mount]}</b> · ${f.site[2].toFixed(0)} m high <span class="dim">· ${pa > -Infinity ? `BS in sight (≈${pa.toFixed(0)} dB)` : "BS not in sight: this spot would reflect nothing"}</span>`
        : `<span class="dim">Outside the mapped 1.2 km area</span>`;
      tip.style.left = `${e.clientX}px`; tip.style.top = `${e.clientY}px`;
      tip.hidden = false;
      return;
    }
  }
  if (state.placing || (sitesMesh.visible && state.aiming < 0)) {
    const h = ray.intersectObject(sitesMesh, false)[0];
    if (h && sitesMesh.visible) {
      const s = SITES[h.instanceId];
      hoverMesh.position.copy(V(...s.p));
      hoverMesh.visible = !!state.placing;
      const q = s.pa > -95 ? "strong" : s.pa > -110 ? "fair" : "weak";
      tip.innerHTML = `<b>${MOUNT[s.m]}</b> · ${s.p[2]} m high <span class="dim">· BS link ${q} (${s.pa.toFixed(0)} dB)</span>${state.placing ? "" : '<br><span class="dim">Pick a size on the left to place a RIS</span>'}`;
      tip.style.left = `${e.clientX}px`; tip.style.top = `${e.clientY}px`;
      tip.hidden = false;
      view.classList.add("hover");
      return;
    }
  }
  const kb = bsUnderCursor();
  if (kb != null) {
    tip.innerHTML = `<b>Base station ${kb + 2}</b> <span class="dim">· drag to move</span>`;
    tip.style.left = `${e.clientX}px`; tip.style.top = `${e.clientY}px`;
    tip.hidden = false;
    view.classList.add("hover");
    return;
  }
  // hovering a RIS
  const objs = [...risObjs.values()].map((o) => o.userData.face);
  const h = ray.intersectObjects(objs, true)[0];
  if (h) {
    const k = [...risObjs.values()].find((o) => o.userData.face === h.object.parent || o.userData.face === h.object)?.userData.k;
    if (k != null) {
      const r = state.ris[k];
      tip.innerHTML = `<b>RIS ${k + 1}</b> · ${r.panels} panels <span class="dim">· click to select, drag to move</span>`;
      tip.style.left = `${e.clientX}px`; tip.style.top = `${e.clientY}px`;
      tip.hidden = false;
      view.classList.add("hover");
      return;
    }
  }
  hoverMesh.visible = false;
  view.classList.remove("hover");
  const g = !state.placing && groundHit();
  if (g) {
    const p = model.probe(g[0], g[1], state.ris, state.ev);
    if (!p.outside && !p.indoor) {
      const src = `${p.best.kind === "bs" ? (p.best.bs != null ? `base station ${p.best.bs + 2}` : "base station") : `RIS ${p.best.k + 1}`}, ${fmtM(p.best.dist)} away`;
      tip.innerHTML = p.covered
        ? `<span class="val">${p.rate.toFixed(1)} Gbit/s</span> <span class="dim">· ${p.snr.toFixed(1)} dB · via</span> <span style="color:${srcColor(p.best.kind === "bs" ? -1 : p.best.k)};filter:brightness(1.4)">●</span> ${src}<br><span class="dim">Click to pin this spot</span>`
        : `<span class="val">No link</span> <span class="dim">· SNR below 0 dB · ${fmtM(p.links[0].dist)} from the BS · click to see why</span>`;
      tip.style.left = `${e.clientX}px`; tip.style.top = `${e.clientY}px`;
      tip.hidden = false;
      return;
    }
  }
  tip.hidden = true;
}

function onUp(e) {
  if (drag) {
    const live = drag.live;
    if (live) { endDrag(false); downAt = null; return; }
    drag = null;                                     // a plain click on a RIS: select it below
    controls.enabled = true;
  }
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5 || e.button !== 0) return;
  pick(e);
  if (state.placingBs) {
    const h = sceneHit();
    if (!h) return;
    const f = bsSite(h);
    if (!insideGrid(f.site)) { toast("This spot is outside the mapped area"); return; }
    placeBsAt(f);
    return;
  }
  if (state.placing && CITY) {
    const h = sceneHit();
    if (!h) return;
    const f = freeSite(h);
    if (!insideGrid(f.site)) { toast("This spot is outside the mapped 1.2 km area"); return; }
    placeRisAt(f.site, f.mount);
    return;
  }
  if (state.placing) {
    const h = ray.intersectObject(sitesMesh, false)[0];
    if (h) placeRis(h.instanceId);
    else toast("Click one of the coloured dots: those are the spots where a panel can be mounted");
    return;
  }
  if (state.aiming >= 0) {
    const g = groundHit();
    if (g) {
      const k = state.aiming;
      state.ris[k].aim = g;
      state.sel = k;
      stopModes();
      recompute();
      toast(`RIS ${k + 1} now aims at the picked spot`);
    }
    return;
  }
  const objs = [...risObjs.values()];
  const h = ray.intersectObjects(objs.map((o) => o.userData.face), true)[0];
  if (h) {
    const o = objs.find((q) => q.userData.face === h.object.parent || q.userData.face === h.object);
    state.sel = o.userData.k === state.sel ? -1 : o.userData.k;
    syncRisObjects();
    renderList();
    return;
  }
  const g = groundHit();
  if (g) { setProbe(g[0], g[1]); $("#hintbar").style.opacity = 0; }
}

// ------------------------------------------------------------------ camera
let fly = null;
function flyTo(site) {
  const to = V(site[0], site[1], 0), off = camera.position.clone().sub(controls.target).setLength(160);
  fly = { t0: performance.now(), a: controls.target.clone(), b: to, ca: camera.position.clone(), cb: to.clone().add(off) };
}

function toast(msg) {
  const t = document.createElement("div");
  t.className = "toast";
  t.textContent = msg;
  $("#toasts").appendChild(t);
  setTimeout(() => { t.style.transition = "opacity .4s"; t.style.opacity = 0; setTimeout(() => t.remove(), 400); }, 3200);
}

let lastT = 0;
function animate(t) {
  requestAnimationFrame(animate);
  animateRain(((t || 0) - lastT) / 1000);
  if (state.style === "waves" && !atmo.still) smoothMesh.material.uniforms.time.value = (t || 0) / 1000;
  lastT = t || 0;
  if (fly) {
    const f = Math.min(1, (performance.now() - fly.t0) / 900), e = 1 - (1 - f) ** 3;
    controls.target.lerpVectors(fly.a, fly.b, e);
    camera.position.lerpVectors(fly.ca, fly.cb, e);
    if (f === 1) fly = null;
  }
  controls.update();
  if (probePin.visible) probePin.children[2].scale.setScalar(1 + 0.15 * Math.sin((t || 0) / 300));
  placeProbeCard();
  renderer.render(scene, camera);
}
