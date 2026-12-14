// Loads one of the two datasets into a model spec plus the meshes to draw.
//   get(path, "json" | "bin") -> Promise<object | ArrayBuffer>   (fetch in the browser, fs in tests)

// trees (tools/build_trees.py): crown raster for foliage loss + crowns to draw; optional
async function loadTrees(get) {
  try {
    const [T, bin] = await Promise.all([get("data/trees.json", "json"), get("data/trees.bin", "bin")]);
    const R = T.raster, u = new Uint8Array(bin), n = R.nx * R.ny;
    const zb = Float32Array.from(u.subarray(0, n), (v) => v * R.scale), zt = Float32Array.from(u.subarray(n), (v) => v * R.scale);
    return { raster: { ...R, zb, zt }, loss: T.loss, drawn: T.trees };
  } catch { return null; }
}

export async function loadCampus(get) {
  const [S, M, trees] = await Promise.all([get("data/scene.json", "json"), get("data/model.json", "json"), loadTrees(get)]);
  const spec = {
    gx: M.gx, gy: M.gy, outdoor: Uint8Array.from(M.outdoor),
    bsDb: Float32Array.from(M.bs_db, (v) => (v == null ? -Infinity : v)),
    occ: { tris: S.occluders.v }, bs: M.bs, ue_h: M.ue_h, zones: M.zones, k: M.k, exact: M.exact,
    campus: [M.gx[0] - 2, M.gx.at(-1) + 2, M.gy[0] - 2, M.gy.at(-1) + 2], trees,
  };
  const indexed = (g) => ({ v: Float32Array.from(g.v), i: Uint32Array.from(g.i) });
  const meshes = { university: indexed(S.university), other: indexed(S.other) };
  for (const [k, g] of Object.entries(S.ground)) if (g.v.length) meshes[k] = indexed(g);
  return { spec, meshes, sites: M.sites, view: S.view, mode: "campus" };
}

export async function loadCity(get) {
  const C = await get("data/city/city.json", "json");
  const bin = (f) => get(`data/city/${f}`, "bin");
  const [bs, out, dsm, trees, fol] = await Promise.all([bin("bs.bin"), bin("outdoor.bin"), bin("dsm.bin"), loadTrees(get),
    bin("bs_foliage.bin").catch(() => null)]);
  const g = C.grid;
  const gx = Array.from({ length: g.nx }, (_, i) => g.x0 + i * g.step);
  const gy = Array.from({ length: g.ny }, (_, j) => g.y0 + j * g.step);
  const raw = new Int16Array(bs);
  const D = C.dsm;
  const spec = {
    gx, gy, outdoor: new Uint8Array(out), bsDb: Float32Array.from(raw, (v) => (v === -32768 ? -Infinity : v / 10)),
    occ: { dsm: { ...D, h: Float32Array.from(new Uint16Array(dsm), (v) => v * D.scale) } },
    bs: C.bs, ue_h: C.ue_h, zones: C.zones, k: C.k, exact: {}, campus: C.campus,
    trees, bsFoliage: trees && fol ? Float32Array.from(new Uint8Array(fol), (v) => v / 4) : null,
  };
  const meshes = {};
  await Promise.all(Object.entries(C.meshes).map(async ([k, m]) => { meshes[k] = { v: new Float32Array(await bin(m.file)) }; }));
  return { spec, meshes, sites: [], view: C.extent, mode: "city", method: C.method };
}
