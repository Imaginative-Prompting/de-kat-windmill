// Executes in the app's held page. The first pass records decoded diffuse RGB
// into a floating linear target. The second labels each depth-tested surface.
export function materialAlbedos(cameraId) {
  const W = window.__windmill;
  const { scene, camera, renderer } = W.view;
  const { width, height } = renderer.domElement;
  const previousTarget = renderer.getRenderTarget();
  // The signed roof build predates floatTarget(). Its mirror exposes the same
  // WebGLRenderTarget class. 1015 is THREE.FloatType in that pinned release.
  const target = W.floatTarget?.(width, height) ??
    new (W.mirror().target.constructor)(width, height, { type: 1015 });
  target.texture.colorSpace = "srgb-linear";

  const keys = ["exterior-projected/thatch-body", "ext-reed-thatch/mossy",
    "exterior-projected/stage-skirt", "exterior-projected/stage-deck"];
  const palettes = [0x000000, 0xff0000, 0x00ff00, 0xffff00, 0x0000ff];
  const labels = new Map();
  function label(material) {
    const pick = material.userData.library;
    const color = palettes[keys.indexOf(pick?.material + "/" + pick?.variant) + 1];
    const key = color + "/" + material.side;
    if (!labels.has(key)) {
      const flat = W.makeFlat(color);
      flat.side = material.side;
      labels.set(key, flat);
    }
    return labels.get(key);
  }
  function renderPixels() {
    renderer.setRenderTarget(target);
    renderer.clear();
    renderer.render(scene, camera);
    const pixels = new Float32Array(width * height * 4);
    renderer.readRenderTargetPixels(target, 0, 0, width, height, pixels);
    return pixels;
  }

  const original = [];
  const debug = W.libraryDebug.value, background = scene.background;
  const scratch = W.makeFlat(0);
  const clearColor = renderer.getClearColor(scratch.color.clone());
  const alpha = renderer.getClearAlpha();
  try {
    scene.background = null;
    renderer.setClearColor(0, 0);
    scene.traverse(object => {
      if (object.isPoints || object.isLine || object.isSprite || /light-shafts/.test(object.name)) {
        original.push([object, object.material, object.visible]);
        object.visible = false;
      } else if (object.isMesh) {
        original.push([object, object.material, object.visible]);
      }
    });
    W.libraryDebug.value = 2;
    const linear = renderPixels();
    for (const [object, material] of original) {
      if (object.isMesh && object.visible) object.material = Array.isArray(material) ? material.map(label) : label(material);
    }
    W.libraryDebug.value = 0;
    const ids = renderPixels();
    const patches = {
      "2052-t25": [["west-wire-over-straw", 1, [.22, .035, .78, .22]], ["west-boards", 3, [.46, .47, .55, .50]]],
      "st-2046-thatch": [["north-green-net", 1, [.30, .22, .80, .43]], ["north-bare-reed", 1, [.46, .008, .86, .04]],
        ["north-boards", 3, [.36, .652, .42, .679]]],
      "st-2051-cap": [["upper-bare-reed", 1, [.10, .59, .38, .76]], ["cap-roll", 2, [0, 0, 1, 1]]],
    };
    const regions = keys.map((name, i) => [name, i + 1, [0, 0, 1, 1]]).concat(patches[cameraId] ?? []);
    const means = {};
    for (const [name, id, box] of regions) {
      const sums = [0, 0, 0];
      let count = 0;
      const [x0, y0, x1, y1] = box.map((v, i) => Math.round(v * (i % 2 ? height : width)));
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const i = 4 * ((height - y - 1) * width + x);
          const code = Number(ids[i] > .5) + 2 * Number(ids[i + 1] > .5) + 4 * Number(ids[i + 2] > .5);
          if (code !== id) continue;
          for (let c = 0; c < 3; c++) sums[c] += linear[i + c];
          count++;
        }
      }
      if (count < 16) continue;
      const mean = sums.map(sum => +(sum / count).toFixed(6));
      if (!mean.every(v => Number.isFinite(v) && v >= 0 && v <= 1.001) || Math.max(...mean) < 1e-5) {
        throw Error("Invalid diffuse readback in " + cameraId + " " + name + ": " + mean);
      }
      means[name] = { pixels: count, mean_linear_rgb: mean };
    }
    if (!Object.keys(means).length) throw Error("Missing material IDs in " + cameraId);
    return { width, height, means };
  } finally {
    for (const [object, material, visible] of original) {
      object.material = material;
      object.visible = visible;
    }
    scene.background = background;
    W.libraryDebug.value = debug;
    renderer.setRenderTarget(previousTarget);
    renderer.setClearColor(clearColor, alpha);
    target.dispose();
    labels.forEach(material => material.dispose());
    scratch.dispose();
  }
}
