// RIS Planner physics: the cascade model of the study, evaluated in the browser.
//
// SNR via a RIS = EIRP + PG - N0, PG = (N_cells * panels)^2 * g_cell^2 * eta * cos(th_i) * cos(th_r) * Pa * Pb
//   Pa: BS -> site gain. Ray-traced (study sites, or a "ray-trace" run), otherwise line of sight + free space.
//   Pb: site -> spot gain. Ray-traced when a trace exists, otherwise line of sight + free space ("quick estimate").
// A spot uses its best link: the BS directly or one RIS (the BS serves RIS links in turn).
// Extra base stations (setExtraBs): their coverage is merged into bsSnr ("base stations"), so every layer and stat
//   treats them as base coverage; RIS keep reflecting the main BS. Gain = trace when one exists, else line of sight
//   + free space over the range where SNR can reach 0 dB.
// Cell (setCellLoss): reflection loss of the RIS cell in dB, added to every RIS link (placement study variants)
// Weather (setWeather): gas + rain loss in dB/km times the straight-line length of each hop
//   (BS -> spot; BS -> RIS + RIS -> spot). Reflected paths are a little longer, so this is slightly optimistic.
// Trees (setTrees): Weissberger foliage loss on the crown depth the straight hop crosses (crown raster,
//   tools/build_trees.py; the BS -> cell loss of the city is precomputed there with the same march).
//
// Spec (campus or city):
//   gx, gy        grid cell centres (east, north); cell index = i * ny + j
//   outdoor       Uint8Array, 1 = outside buildings
//   bsDb          Float32Array, BS -> cell gain in dB (-Infinity = no path)
//   occ           { tris: Float32Array xyz } (exact triangle test) or { dsm: {x0,y0,step,nx,ny,h: Float32Array} } (height raster)
//   bs, ue_h, zones, k (link budget constants), campus box [x0,x1,y0,y1] (optional)
//   exact         { "x,y,z": full-grid dB list | { i0, j0, ni, nj, db, pa } }
//   trees         { raster: {x0,y0,step,nx,ny,zmax,zb,zt}, loss: {f_ghz,ds,cap_db} } (optional), bsFoliage (optional, dB per cell)

const AZ = Array.from({ length: 12 }, (_, k) => (k * Math.PI) / 6);
const MAX_RANGE = 700;       // m: no RIS of up to 64 panels reaches SNR 0 dB beyond this

export const siteKey = (s) => `${(+s[0]).toFixed(1)},${(+s[1]).toFixed(1)},${(+s[2]).toFixed(1)}`;
export const rateGbps = (snr, bw) => (snr > -200 ? (bw * Math.log2(1 + 10 ** (snr / 10))) / 1e9 : 0);

function unit(x, y, z) {
  const n = Math.hypot(x, y, z) || 1e-12;
  return [x / n, y / n, z / n];
}

function triangleOccluder(flat) {
  const nt = flat.length / 9;
  const T = new Float64Array(nt * 9), B = new Float64Array(nt * 6);
  for (let t = 0; t < nt; t++) {
    const o = t * 9, a = flat;
    const v0 = [a[o], a[o + 1], a[o + 2]], v1 = [a[o + 3], a[o + 4], a[o + 5]], v2 = [a[o + 6], a[o + 7], a[o + 8]];
    T.set([...v0, v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2], v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]], o);
    B.set([Math.min(v0[0], v1[0], v2[0]), Math.min(v0[1], v1[1], v2[1]), Math.min(v0[2], v1[2], v2[2]),
      Math.max(v0[0], v1[0], v2[0]), Math.max(v0[1], v1[1], v2[1]), Math.max(v0[2], v1[2], v2[2])], t * 6);
  }
  // true if the segment a -> b crosses a triangle (ends within 5 cm are ignored)
  return function blocked(ax, ay, az, bx, by, bz) {
    const dx = bx - ax, dy = by - ay, dz = bz - az, L = Math.hypot(dx, dy, dz);
    const ux = dx / L, uy = dy / L, uz = dz / L;
    const x0 = Math.min(ax, bx), x1 = Math.max(ax, bx), y0 = Math.min(ay, by), y1 = Math.max(ay, by), z0 = Math.min(az, bz), z1 = Math.max(az, bz);
    for (let t = 0; t < nt; t++) {
      const q = t * 6;
      if (B[q + 3] < x0 || B[q] > x1 || B[q + 4] < y0 || B[q + 1] > y1 || B[q + 5] < z0 || B[q + 2] > z1) continue;
      const o = t * 9;
      const e1x = T[o + 3], e1y = T[o + 4], e1z = T[o + 5], e2x = T[o + 6], e2y = T[o + 7], e2z = T[o + 8];
      const hx = uy * e2z - uz * e2y, hy = uz * e2x - ux * e2z, hz = ux * e2y - uy * e2x;
      const det = e1x * hx + e1y * hy + e1z * hz;
      if (Math.abs(det) < 1e-12) continue;
      const f = 1 / det, sx = ax - T[o], sy = ay - T[o + 1], sz = az - T[o + 2];
      const u = f * (sx * hx + sy * hy + sz * hz);
      if (u < 0 || u > 1) continue;
      const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
      const v = f * (ux * qx + uy * qy + uz * qz);
      if (v < 0 || u + v > 1) continue;
      const d = f * (e2x * qx + e2y * qy + e2z * qz);
      if (d > 0.05 && d < L - 0.05) return true;
    }
    return false;
  };
}

// buildings as a height raster (2 m): blocked where a building is higher than the segment.
// The first and last 2.5 m are skipped so a panel on a roof edge does not block itself.
function rasterOccluder(D) {
  const { x0, y0, step, nx, ny, h } = D, ds = step / 2;
  return function blocked(ax, ay, az, bx, by, bz) {
    const L2 = Math.hypot(bx - ax, by - ay), n = Math.ceil(L2 / ds);
    for (let s = 1; s < n; s++) {
      const f = s / n, along = f * L2;
      if (along < 2.5 || L2 - along < 2.5) continue;
      const i = Math.floor((ax + f * (bx - ax) - x0) / step), j = Math.floor((ay + f * (by - ay) - y0) / step);
      if (i < 0 || j < 0 || i >= nx || j >= ny) continue;
      if (h[i * ny + j] > az + f * (bz - az) + 0.05) return true;
    }
    return false;
  };
}

export function createModel(spec) {
  const K = spec.k, gx = spec.gx, gy = spec.gy, nx = gx.length, ny = gy.length, n = nx * ny, step = gx[1] - gx[0];
  const px = new Float64Array(n), py = new Float64Array(n);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) { px[i * ny + j] = gx[i]; py[i * ny + j] = gy[j]; }
  const pz = spec.ue_h, outdoor = spec.outdoor;
  const bsSnr0 = Float32Array.from(spec.bsDb, (v) => v + K.snr_offset);
  const bsSnr = Float32Array.from(bsSnr0);      // with weather; updated in place by setWeather
  let alpha = 0;                                 // weather loss, dB per metre
  let treesOn = false, bsFol = null;
  const dist = (a, x, y, z) => Math.hypot(x - a[0], y - a[1], z - a[2]);
  const fixedDb0 = 20 * Math.log10(K.n_el) + 20 * Math.log10(K.g_cell) + 10 * Math.log10(K.eta) + K.snr_offset;
  let fixedDb = fixedDb0;                        // + cell reflection loss (setCellLoss), 0 dB = lossless cells
  const fsplC = K.lam / (4 * Math.PI);
  const zoneCentres = Object.values(spec.zones).map((z) => [
    z.reduce((a, p) => a + p[0], 0) / z.length, z.reduce((a, p) => a + p[1], 0) / z.length, spec.ue_h]);
  const blocked = spec.occ.dsm ? rasterOccluder(spec.occ.dsm) : triangleOccluder(spec.occ.tris);
  const inCampus = new Uint8Array(n);
  if (spec.campus) { const [a, b, c, d] = spec.campus; for (let k = 0; k < n; k++) inCampus[k] = px[k] >= a && px[k] <= b && py[k] >= c && py[k] <= d; }
  const exact = spec.exact || {};

  const freeSpaceDb = (d) => 20 * Math.log10(fsplC / Math.max(d, 1));
  function paEstimate(s) {
    const b = spec.bs;
    return blocked(b[0], b[1], b[2], s[0], s[1], s[2]) ? -Infinity : freeSpaceDb(Math.hypot(s[0] - b[0], s[1] - b[1], s[2] - b[2]));
  }
  const exactOf = (s) => exact[siteKey(s)];
  const isExact = (s) => !!exactOf(s);
  // Pa of a placed RIS: trace > study value > line-of-sight estimate
  // foliage loss (dB) on the straight segment a -> b; must match foliage_depth() in tools/build_trees.py
  function foliageDb(ax, ay, az, bx, by, bz) {
    const T = spec.trees;
    if (!T) return 0;
    const R = T.raster, dx = bx - ax, dy = by - ay, dz = bz - az, L = Math.hypot(dx, dy, dz);
    let t0 = 0, t1 = 1;                              // only the part below the highest crown
    if (dz < -1e-9) t0 = Math.min(Math.max((R.zmax - az) / dz, 0), 1);
    else if (dz > 1e-9) t1 = Math.min(Math.max((R.zmax - az) / dz, 0), 1);
    else if (az > R.zmax) return 0;
    const span = Math.max(t1 - t0, 0), N = Math.ceil((span * L) / T.loss.ds);
    if (!N) return 0;
    let hits = 0;
    for (let k = 0; k < N; k++) {
      const t = t0 + ((k + 0.5) / N) * span, z = az + t * dz;
      const i = Math.floor(ax + t * dx - R.x0), j = Math.floor(ay + t * dy - R.y0);
      if (i < 0 || j < 0 || i >= R.nx || j >= R.ny) continue;
      const c = i * R.ny + j;
      if (z > R.zb[c] && z < R.zt[c]) hits++;
    }
    const d = (hits * span * L) / N, a = T.loss.f_ghz ** 0.284;
    return d > 0 ? Math.min(d < 14 ? 0.45 * a * d : 1.33 * a * d ** 0.588, T.loss.cap_db) : 0;
  }
  const paFoliage = (s) => (treesOn ? foliageDb(spec.bs[0], spec.bs[1], spec.bs[2], s[0], s[1], s[2]) : 0);

  function paOf(ris) {
    const e = exactOf(ris.site);
    if (e && e.pa != null) return e.pa;
    return ris.pa != null ? ris.pa : paEstimate(ris.site);
  }

  // cells a RIS can possibly reach: link budget at best angles, free space
  function windowOf(ris, pa) {
    const need = -(fixedDb + 20 * Math.log10(ris.panels) + pa - K.snr_min);   // Pb must exceed this
    const r = Math.min(MAX_RANGE, fsplC * 10 ** (-need / 20));
    const s = ris.site;
    const i0 = Math.max(0, Math.floor((s[0] - r - gx[0]) / step)), i1 = Math.min(nx - 1, Math.ceil((s[0] + r - gx[0]) / step));
    const j0 = Math.max(0, Math.floor((s[1] - r - gy[0]) / step)), j1 = Math.min(ny - 1, Math.ceil((s[1] + r - gy[0]) / step));
    if (!(r > 0) || i1 < i0 || j1 < j0) return { i0: 0, j0: 0, ni: 0, nj: 0 };
    return { i0, j0, ni: i1 - i0 + 1, nj: j1 - j0 + 1 };
  }

  // site -> cell gain in dB over a window (local index li * nj + lj)
  const pbCache = new Map();
  function pbWindow(site, w, need = -Infinity) {
    const key = `${siteKey(site)}|${w.i0},${w.j0},${w.ni},${w.nj}|${treesOn ? need.toFixed(2) : "-"}`;
    if (pbCache.has(key)) return pbCache.get(key);
    const r = pbRaw(site, w);
    if (treesOn) {
      r.db = Float32Array.from(r.db);
      for (let li = 0; li < w.ni; li++) for (let lj = 0; lj < w.nj; lj++) {
        const l = li * w.nj + lj;
        if (!(r.db[l] >= need)) continue;          // cannot reach SNR 0 dB anyway: skip the march
        const c = (w.i0 + li) * ny + (w.j0 + lj);
        r.db[l] -= foliageDb(site[0], site[1], site[2], px[c], py[c], pz);
      }
    }
    if (pbCache.size > 64) pbCache.clear();
    pbCache.set(key, r);
    return r;
  }
  function pbRaw(site, w) {
    const e = exactOf(site);
    const out = new Float32Array(w.ni * w.nj).fill(-Infinity);
    if (e) {
      for (let li = 0; li < w.ni; li++) for (let lj = 0; lj < w.nj; lj++) {
        const i = w.i0 + li, j = w.j0 + lj;
        let v = null;
        if (Array.isArray(e)) v = e[i * ny + j];
        else if (i >= e.i0 && j >= e.j0 && i < e.i0 + e.ni && j < e.j0 + e.nj) v = e.db[(i - e.i0) * e.nj + (j - e.j0)];
        out[li * w.nj + lj] = v == null ? -Infinity : v;
      }
      return { db: out, exact: true };
    }
    for (let li = 0; li < w.ni; li++) for (let lj = 0; lj < w.nj; lj++) {
      const c = (w.i0 + li) * ny + (w.j0 + lj);
      if (!outdoor[c]) continue;
      if (!blocked(site[0], site[1], site[2], px[c], py[c], pz)) out[li * w.nj + lj] = freeSpaceDb(Math.hypot(px[c] - site[0], py[c] - site[1], pz - site[2]));
    }
    return { db: out, exact: false };
  }
  function addExact(site, data) {
    exact[siteKey(site)] = data;
    ebCache.delete(siteKey(site));
    for (const k of pbCache.keys()) if (k.startsWith(siteKey(site) + "|")) pbCache.delete(k);
  }

  function normalFor(site, target) {
    const b = unit(spec.bs[0] - site[0], spec.bs[1] - site[1], spec.bs[2] - site[2]);
    const t = unit(target[0] - site[0], target[1] - site[1], target[2] - site[2]);
    return unit(b[0] + t[0], b[1] + t[1], b[2] + t[2]);
  }

  // SNR of one RIS over its window for a given panel normal
  function risSnr(ris, pa, w, pb, nrm, out) {
    const s = ris.site, b = unit(spec.bs[0] - s[0], spec.bs[1] - s[1], spec.bs[2] - s[2]);
    const cosI = b[0] * nrm[0] + b[1] * nrm[1] + b[2] * nrm[2];
    const base = fixedDb + 20 * Math.log10(ris.panels) + pa + 10 * Math.log10(Math.max(cosI, 1e-9)) - alpha * dist(spec.bs, s[0], s[1], s[2]);
    for (let li = 0; li < w.ni; li++) for (let lj = 0; lj < w.nj; lj++) {
      const l = li * w.nj + lj, g = pb[l];
      if (g === -Infinity || cosI <= 0) { out[l] = -Infinity; continue; }
      const c = (w.i0 + li) * ny + (w.j0 + lj);
      const r = unit(px[c] - s[0], py[c] - s[1], pz - s[2]);
      const cosR = r[0] * nrm[0] + r[1] * nrm[1] + r[2] * nrm[2];
      out[l] = cosR > 0 ? base + g + 10 * Math.log10(cosR) - (alpha && alpha * dist(s, px[c], py[c], pz)) : -Infinity;
    }
    return out;
  }

  // orientation as in the study: normal = bisector of the BS direction and one of 12 ground
  // targets 30 m away or a zone centre; keep the one that adds the most coverage over `others`
  function orient(ris, others) {
    const pa = paOf(ris) - paFoliage(ris.site);
    const w = windowOf(ris, pa);
    const need = -(fixedDb + 20 * Math.log10(ris.panels) + pa - K.snr_min);
    const pb = pbWindow(ris.site, w, need).db;
    const m = w.ni * w.nj;
    if (ris.aim) {
      const nrm = normalFor(ris.site, [ris.aim[0], ris.aim[1], pz]);
      return { nrm, w, pa, snr: risSnr(ris, pa, w, pb, nrm, new Float32Array(m)) };
    }
    const s = ris.site;
    const targets = AZ.map((a) => [s[0] + 30 * Math.cos(a), s[1] + 30 * Math.sin(a), pz]).concat(zoneCentres);
    let best = null, bestScore = -1;
    const tmp = new Float32Array(m);
    for (const tg of targets) {
      const nrm = normalFor(s, tg);
      risSnr(ris, pa, w, pb, nrm, tmp);
      let score = 0;
      for (let li = 0; li < w.ni; li++) for (let lj = 0; lj < w.nj; lj++) {
        const c = (w.i0 + li) * ny + (w.j0 + lj);
        if (outdoor[c] && tmp[li * w.nj + lj] > K.snr_min && others(c) <= K.snr_min) score++;
      }
      if (score > bestScore) { bestScore = score; best = { nrm, w, pa, snr: Float32Array.from(tmp) }; }
    }
    return best;
  }
  const at = (r, c) => {          // value of one RIS result at global cell c
    const i = Math.floor(c / ny) - r.w.i0, j = (c % ny) - r.w.j0;
    return i >= 0 && j >= 0 && i < r.w.ni && j < r.w.nj ? r.snr[i * r.w.nj + j] : -Infinity;
  };

  // full evaluation: orient each RIS against the BS and the other RIS, then best link per cell
  function evaluate(list) {
    const res = list.map(() => null);
    for (let pass = 0; pass < 2; pass++) {
      list.forEach((ris, k) => {
        const others = (c) => { let v = bsSnr[c]; res.forEach((r, j) => { if (r && j !== k) { const x = at(r, c); if (x > v) v = x; } }); return v; };
        res[k] = orient(ris, others);
      });
      if (list.length < 2) break;
    }
    const total = Float32Array.from(bsSnr), via = new Int16Array(n).fill(-1);
    res.forEach((r, k) => {
      for (let li = 0; li < r.w.ni; li++) for (let lj = 0; lj < r.w.nj; lj++) {
        const c = (r.w.i0 + li) * ny + (r.w.j0 + lj), v = r.snr[li * r.w.nj + lj];
        if (v > total[c]) { total[c] = v; via[c] = k; }
      }
    });
    const gain = list.map(() => 0);
    const acc = (sel) => {
      let out = 0, cov = 0, covBs = 0, rescued = 0;
      const rates = [];
      for (let c = 0; c < n; c++) {
        if (!outdoor[c] || (sel && !sel[c])) continue;
        out++;
        const ok = total[c] > K.snr_min, okBs = bsSnr[c] > K.snr_min;
        if (ok) { cov++; rates.push(rateGbps(total[c], K.bw)); }
        if (okBs) covBs++;
        if (ok && !okBs) { rescued++; if (!sel && via[c] >= 0) gain[via[c]]++; }
      }
      rates.sort((a, b) => a - b);
      return { cov: cov / Math.max(out, 1), covBs: covBs / Math.max(out, 1), rescuedM2: rescued * K.cell_m2,
        medianRate: rates.length ? rates[rates.length >> 1] : 0 };
    };
    const stats = acc(null);
    return { total, via, res, gainM2: gain.map((g) => g * K.cell_m2), stats, campus: spec.campus ? acc(inCampus) : null };
  }

  function nearestCell(x, y) {
    const i = Math.round((x - gx[0]) / step), j = Math.round((y - gy[0]) / step);
    if (i < 0 || j < 0 || i >= nx || j >= ny) return -1;
    return i * ny + j;
  }

  // one arbitrary spot: BS from the nearest cell, each RIS computed at the spot itself
  function probe(x, y, list, ev) {
    const c = nearestCell(x, y);
    const B = spec.bs;
    const mainSnr = c < 0 ? -Infinity : bsSnr0[c] - (alpha && alpha * dist(B, px[c], py[c], pz)) - (treesOn && bsFol ? bsFol[c] : 0);
    const links = [{ name: extra.length ? "Base station 1" : "Base station", snr: mainSnr, kind: "bs", dist: Math.hypot(x - B[0], y - B[1], pz - B[2]) }];
    extra.forEach((e, k) => links.push({ name: `Base station ${k + 2}`, snr: c >= 0 ? ebSnrAt(k, c) : -Infinity, kind: "bs", bs: k,
      exact: e.exact, dist: Math.hypot(x - e.site[0], y - e.site[1], pz - e.site[2]) }));
    list.forEach((ris, k) => {
      const r = ev.res[k], nrm = r.nrm, s = ris.site, ex = exactOf(s);
      let snr = -Infinity;
      const b = unit(spec.bs[0] - s[0], spec.bs[1] - s[1], spec.bs[2] - s[2]);
      const d = unit(x - s[0], y - s[1], pz - s[2]);
      const cosI = b[0] * nrm[0] + b[1] * nrm[1] + b[2] * nrm[2], cosR = d[0] * nrm[0] + d[1] * nrm[1] + d[2] * nrm[2];
      if (cosI > 0 && cosR > 0 && r.pa > -Infinity) {
        let pb;
        if (ex) {
          let v = null;
          if (c >= 0 && Array.isArray(ex)) v = ex[c];
          else if (c >= 0) { const i = Math.floor(c / ny) - ex.i0, j = (c % ny) - ex.j0; if (i >= 0 && j >= 0 && i < ex.ni && j < ex.nj) v = ex.db[i * ex.nj + j]; }
          pb = v == null ? -Infinity : v;
        } else pb = blocked(s[0], s[1], s[2], x, y, pz) ? -Infinity : freeSpaceDb(Math.hypot(x - s[0], y - s[1], pz - s[2]));
        if (treesOn && pb > -Infinity) pb -= foliageDb(s[0], s[1], s[2], x, y, pz);
        snr = fixedDb + 20 * Math.log10(ris.panels) + r.pa + pb + 10 * Math.log10(cosI * cosR)
          - alpha * (dist(B, s[0], s[1], s[2]) + dist(s, x, y, pz));
      }
      links.push({ name: `RIS ${k + 1}`, snr, kind: "ris", k, exact: !!ex, dist: Math.hypot(x - s[0], y - s[1], pz - s[2]),
        hop1: Math.hypot(s[0] - B[0], s[1] - B[1], s[2] - B[2]) });
    });
    const best = links.reduce((a, b) => (b.snr > a.snr ? b : a));
    return { links, best, snr: best.snr, covered: best.snr > K.snr_min, rate: rateGbps(best.snr, K.bw),
      indoor: c >= 0 && !outdoor[c], outside: c < 0 };
  }

  // ---- extra base stations
  const ebCache = new Map();                   // siteKey -> { w, g (gain dB over the window), exact, fol }
  const bsRange = Math.min(MAX_RANGE, fsplC * 10 ** ((K.snr_offset - K.snr_min) / 20) * 1.05);
  let extra = [];
  function ebGain(site) {
    const key = siteKey(site);
    if (ebCache.has(key)) return ebCache.get(key);
    const i0 = Math.max(0, Math.floor((site[0] - bsRange - gx[0]) / step)), i1 = Math.min(nx - 1, Math.ceil((site[0] + bsRange - gx[0]) / step));
    const j0 = Math.max(0, Math.floor((site[1] - bsRange - gy[0]) / step)), j1 = Math.min(ny - 1, Math.ceil((site[1] + bsRange - gy[0]) / step));
    const w = i1 < i0 || j1 < j0 ? { i0: 0, j0: 0, ni: 0, nj: 0 } : { i0, j0, ni: i1 - i0 + 1, nj: j1 - j0 + 1 };
    let g;
    const e = exactOf(site);
    if (e) g = pbRaw(site, w).db;
    else {
      // line of sight + free space; on a fine grid every second cell is traced and its 2 x 2 block shares it
      g = new Float32Array(w.ni * w.nj).fill(-Infinity);
      const st = step < 2 ? 2 : 1;
      for (let li = 0; li < w.ni; li += st) for (let lj = 0; lj < w.nj; lj += st) {
        const c = (w.i0 + li) * ny + (w.j0 + lj);
        const d = Math.hypot(px[c] - site[0], py[c] - site[1], pz - site[2]);
        if (d > bsRange || blocked(site[0], site[1], site[2], px[c], py[c], pz)) continue;
        const v = freeSpaceDb(d);
        for (let a = 0; a < st && li + a < w.ni; a++) for (let b = 0; b < st && lj + b < w.nj; b++) g[(li + a) * w.nj + lj + b] = v;
      }
      for (let l = 0; l < g.length; l++) if (!outdoor[(w.i0 + Math.floor(l / w.nj)) * ny + w.j0 + (l % w.nj)]) g[l] = -Infinity;
    }
    const r = { w, g, exact: !!e, fol: null };
    if (ebCache.size > 32) ebCache.clear();
    ebCache.set(key, r);
    return r;
  }
  // SNR of extra BS k at global cell c (weather and trees included), -Infinity outside its window
  function ebSnrAt(k, c) {
    const x = extra[k], w = x.w, i = Math.floor(c / ny) - w.i0, j = (c % ny) - w.j0;
    if (i < 0 || j < 0 || i >= w.ni || j >= w.nj) return -Infinity;
    const l = i * w.nj + j, s = x.site;
    return x.g[l] + K.snr_offset - (alpha && alpha * dist(s, px[c], py[c], pz)) - (treesOn && x.fol ? x.fol[l] : 0);
  }
  function setExtraBs(sites) {
    const keys = sites.map(siteKey).join(";");
    if (keys === extra.keys && extra.every((x) => ebCache.get(siteKey(x.site)) === x.src)) return;   // a new trace drops the cache entry
    extra = sites.map((s) => { const r = ebGain(s); return { site: s, w: r.w, g: r.g, exact: r.exact, src: r, fol: r.fol }; });
    extra.keys = keys;
    refreshBs();
  }

  function refreshBs() {
    const B = spec.bs;
    if (treesOn && !bsFol) {
      bsFol = spec.bsFoliage || new Float32Array(n);
      if (!spec.bsFoliage) for (let c = 0; c < n; c++) if (outdoor[c] && bsSnr0[c] > -Infinity) bsFol[c] = foliageDb(B[0], B[1], B[2], px[c], py[c], pz);
    }
    for (let c = 0; c < n; c++) bsSnr[c] = bsSnr0[c] - (alpha && alpha * dist(B, px[c], py[c], pz)) - (treesOn ? bsFol[c] : 0);
    extra.forEach((x, k) => {
      const w = x.w, s = x.site;
      if (treesOn && !x.src.fol) {                    // foliage once per site, only where the cell could be covered
        x.src.fol = new Float32Array(w.ni * w.nj);
        for (let l = 0; l < x.g.length; l++) {
          if (!(x.g[l] + K.snr_offset > K.snr_min)) continue;
          const c = (w.i0 + Math.floor(l / w.nj)) * ny + w.j0 + (l % w.nj);
          x.src.fol[l] = foliageDb(s[0], s[1], s[2], px[c], py[c], pz);
        }
      }
      x.fol = x.src.fol;
      x.covered = 0; x.added = 0;                     // outdoor cells it covers, and those the main BS does not
      for (let li = 0; li < w.ni; li++) for (let lj = 0; lj < w.nj; lj++) {
        const c = (w.i0 + li) * ny + (w.j0 + lj), v = ebSnrAt(k, c);
        if (outdoor[c] && v > K.snr_min) {
          x.covered++;
          if (!(bsSnr0[c] - (alpha && alpha * dist(B, px[c], py[c], pz)) - (treesOn ? bsFol[c] : 0) > K.snr_min)) x.added++;
        }
        if (v > bsSnr[c]) bsSnr[c] = v;
      }
    });
  }
  function setWeather(dbPerKm) { alpha = dbPerKm / 1000; refreshBs(); }
  function setTrees(on) { treesOn = !!on && !!spec.trees; pbCache.clear(); refreshBs(); }
  function setCellLoss(db) { fixedDb = fixedDb0 + db; pbCache.clear(); }

  return { n, nx, ny, px, py, outdoor, bsSnr, K, M: spec, evaluate, probe, addExact, isExact, paOf, paEstimate, setWeather, setTrees, setCellLoss, setExtraBs, bsRange, bsWindow: (s) => ebGain(s).w,
    extraStats: () => extra.map((x) => ({ coveredM2: x.covered * K.cell_m2, addedM2: x.added * K.cell_m2, exact: x.exact })), foliageDb, hasTrees: !!spec.trees,
    windowOf, blocked, nearestCell, inCampus };
}
