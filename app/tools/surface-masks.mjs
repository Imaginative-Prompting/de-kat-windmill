import { unlinkSync } from "node:fs";
import { join } from "node:path";

// Shared depth-tested named region masks, including octagon flats and projected object bounds.
export async function surfaceMasks(page,regions,out,id) {
  const regionFiles = {};
  const flats = await page.evaluate((regions) => {
    const W = window.__windmill, out = {};
    for (const [name, spec] of Object.entries(regions ?? {})) {
      if (typeof spec !== "object" || !spec.byFlat) continue;
      // The octagon's flats from the material's own faces: the 8-fold mean of their horizontal normals' bearings.
      const pats = spec.material.split("|"); let S = 0, C = 0;
      const V = W.view.camera.position.constructor, a = new V(), b = new V(), c = new V(), n = new V();
      W.view.scene.traverse((o) => {
        if (!o.isMesh || !pats.some((x) => (o.material?.name ?? "").includes(x))) return;
        const P = o.geometry.attributes.position, I = o.geometry.index, cnt = I ? I.count : P.count;
        for (let t = 0; t + 2 < cnt; t += 3) {
          a.fromBufferAttribute(P, I ? I.getX(t) : t).applyMatrix4(o.matrixWorld); b.fromBufferAttribute(P, I ? I.getX(t + 1) : t + 1).applyMatrix4(o.matrixWorld); c.fromBufferAttribute(P, I ? I.getX(t + 2) : t + 2).applyMatrix4(o.matrixWorld);
          n.subVectors(b, a).cross(c.clone().sub(a)); const w = Math.hypot(n.x, n.z); if (w < 1e-9) continue;
          const beta = Math.atan2(n.x, -n.z); S += w * Math.sin(8 * beta); C += w * Math.cos(8 * beta);
        }
      });
      const t0 = Math.atan2(S, C) / 8, axis = W.mill.parts.get("upright-shaft").getWorldPosition(new V());
      out[name] = { t0, cx: axis.x, cz: axis.z };
    }
    return out;
  }, regions);
  const COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
  const jobs = [];
  for (const [name, spec] of Object.entries(regions ?? {})) {
    if (typeof spec === "object" && spec.byFlat) {
      const f = flats[name];
      for (let k = 0; k < 8; k++) {
        const deg = ((((f.t0 * 180) / Math.PI + k * 45) % 360) + 360) % 360;
        jobs.push({ name: `${name}-${COMPASS[Math.round(deg / 22.5) % 16]}`, spec: { ...spec, flat: { k, ...f } }, bearing: +deg.toFixed(1), keepIfEmpty: false });
      }
    } else jobs.push({ name, spec, keepIfEmpty: true });
  }
  const regionOpts = {};
  for (const { name, spec: material, bearing, keepIfEmpty } of jobs) {
    await page.evaluate((material) => {
      const W = window.__windmill, scene = W.view.scene, black = W.makeFlat(0x000000), white = W.makeFlat(0xffffff);
      const kept = [];
      if (material === "@outdoors") {
        // The library's own mask of what the room's exposure scales (debug 3) and the sky, white.
        const was = W.libraryDebug.value;
        W.libraryDebug.value = 3; W.skyMask.value = 1;
        scene.traverse((o) => { if (o.isPoints || /light-shafts/.test(o.name)) { kept.push([o, o.material, o.visible]); o.visible = false; } });
        window.__regionRestore = () => { W.libraryDebug.value = was; W.skyMask.value = 0; for (const [o, m, v] of kept) { o.material = m; o.visible = v; } };
        return;
      }
      if (material === "@glass") {
        // The panes (mill.glass) white where one is the visible surface, all else black (depth-tested); batching off so
        // the panes are their own meshes.
        W.batches?.()?.enable(false);
        const glass = new Set(W.mill.glass ?? []);
        scene.traverse((o) => {
          if (o.isPoints || /light-shafts/.test(o.name)) { kept.push([o, o.material, o.visible]); o.visible = false; }
          else if (o.isMesh) { kept.push([o, o.material, o.visible]); o.material = glass.has(o) ? white : black; }
        });
        kept.push([scene, scene.background, null]);
        scene.background = null;
        window.__regionRestore = () => { for (const [o, m, v] of kept) { if (o === scene) scene.background = m; else { o.material = m; o.visible = v; } } W.batches?.()?.enable(true); };
        return;
      }
      // A named region (an object): its material, maybe only one octagon flat of it or the pixels under a node as this
      // camera sees it; or a node's own pixels.
      let paint = white, pats = typeof material === "string" ? material.split("|") : (material.material ?? "").split("|").filter(Boolean), node = null;
      if (typeof material === "object") {
        const nameOf = (o) => o.name.replace(/^obj/, "obj:");
        const find = (id) => { let hit = null; scene.traverse((o) => { if (!hit && (o.name === id || nameOf(o) === id || o.name === id.replace(":", ""))) hit = o; }); return hit; };
        // A node's own pixels: batching off, so the node draws itself (a sign batched with the others otherwise).
        if (material.object) { W.batches?.()?.enable(false); node = find(material.object); }
        let cond = null; const uniforms = {};
        if (material.flat) {
          Object.assign(uniforms, { uC: { value: [material.flat.cx, material.flat.cz] }, uT0: { value: material.flat.t0 }, uK: { value: material.flat.k } });
          cond = "abs(mod(floor((atan(vWp.x - uC.x, -(vWp.z - uC.y)) - uT0) / 0.78539816 + 0.5), 8.0) - uK) < 0.5";
        }
        if (material.underInView) {
          // The node as this camera sees it (its meshes' boxes projected): the column under it, its own width plus
          // widthPx (at 1920x1080), below its lowest point, in the drawing buffer's pixels (GL: y up).
          const n = find(material.underInView), R = W.view.renderer, V = W.view.camera.position.constructor, size = R.getDrawingBufferSize(new V());
          let x0 = Infinity, x1 = -Infinity, low = Infinity;
          n.updateWorldMatrix(true, true);
          n.traverse((o) => {
            if (!o.isMesh) return;
            o.geometry.computeBoundingBox(); const bb = o.geometry.boundingBox;
            for (const x of [bb.min.x, bb.max.x]) for (const y of [bb.min.y, bb.max.y]) for (const z of [bb.min.z, bb.max.z]) {
              const q = new V(x, y, z).applyMatrix4(o.matrixWorld).project(W.view.camera);
              x0 = Math.min(x0, (q.x * 0.5 + 0.5) * size.x); x1 = Math.max(x1, (q.x * 0.5 + 0.5) * size.x); low = Math.min(low, (q.y * 0.5 + 0.5) * size.y);
            }
          });
          const half = ((material.widthPx ?? 0) / 2) * (size.x / 1920);
          Object.assign(uniforms, { uCol: { value: [x0 - half, x1 + half, low] } });
          cond = (cond ? `(${cond}) && ` : "") + "gl_FragCoord.x >= uCol.x && gl_FragCoord.x <= uCol.y && gl_FragCoord.y <= uCol.z";
        }
        if (cond) {
          paint = W.makeFlat(0xffffff);
          paint.onBeforeCompile = (sh) => {
            Object.assign(sh.uniforms, uniforms);
            sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vWp;").replace("#include <project_vertex>", "#include <project_vertex>\nvWp = (modelMatrix * vec4(transformed, 1.0)).xyz;");
            sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec3 vWp; uniform vec2 uC; uniform float uT0; uniform float uK; uniform vec3 uCol;")
              .replace("#include <dithering_fragment>", `#include <dithering_fragment>\nif (!(${cond})) gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);`);
          };
          paint.customProgramCacheKey = () => `region:${cond}`;
        }
      }
      const under = (o) => { for (let x = o; x; x = x.parent) if (x === node) return true; return false; };
      // The dust and the light shafts (light in the air, drawn over the surfaces) out of the mask, so it is the surfaces.
      scene.traverse((o) => {
        if (o.isPoints || /light-shafts/.test(o.name)) { kept.push([o, o.material, o.visible]); o.visible = false; }
        else if (o.isMesh) {
          kept.push([o, o.material, o.visible]);
          // A mesh with several materials (a multi-material batch) is painted group by group.
          const pick = (m) => {
            if (typeof material === "object" && material.sampler) {
              return m?.u?.[material.sampler]?.value?.isTexture && m.defines?.[material.define] !== undefined ? paint : black;
            }
            const matches = pats.some((name) => (m?.name ?? "").includes(name));
            return (node ? under(o) && (!pats.length || matches) : matches) ? paint : black;
          };
          o.material = Array.isArray(o.material) ? o.material.map(pick) : pick(o.material);
        }
      });
      kept.push([scene, scene.background, null]);
      scene.background = null;
      window.__regionRestore = () => { for (const [o, m, v] of kept) { if (o === scene) scene.background = m; else { o.material = m; o.visible = v; } } if (typeof material === "object" && material.object) W.batches?.()?.enable(true); };
    }, material);
    // Compile the swapped-in materials now: WebKit draws nothing with a program still compiling, and a mask once came
    // out empty (2065's sails, a skinned batch's new variant).
    await page.evaluate(() => { const W = window.__windmill; W.view.renderer.compile(W.view.scene, W.view.camera); });
    await page.waitForTimeout(500);
    const maskFile = join(out, `${id}-mask-${name}.png`), shot = await page.screenshot({ path: maskFile });
    await page.evaluate(() => window.__regionRestore());
    // A flat that doesn't show in this view isn't a region of it.
    const lit = await page.evaluate(async (b64) => { const bm = await createImageBitmap(await (await fetch(`data:image/png;base64,${b64}`)).blob()); const c = new OffscreenCanvas(bm.width, bm.height), g = c.getContext("2d"); g.drawImage(bm, 0, 0); const d = g.getImageData(0, 0, bm.width, bm.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] > 200) n++; return n; }, shot.toString("base64"));
    if (!lit && !keepIfEmpty) { unlinkSync(maskFile); continue; }
    regionFiles[name] = maskFile;
    if (typeof material === "object" && (material.turning === "keep" || bearing !== undefined)) regionOpts[name] = { ...(material.turning === "keep" ? { turning: "keep" } : {}), ...(bearing !== undefined ? { flatBearingDeg: bearing } : {}) };
  }
  return {regionFiles,regionOpts};
}
