// Called inside the fully loaded canonical app. Swap the selected static drawables on a frozen frame.
export function staticDraws(W,spec) {
  const ids = {live:new Set(spec.eligible.live),bake:new Set(spec.eligible.bake)}, draws=[];
  W.view.scene.traverseVisible(obj => {
    if (!obj.isMesh || obj.isSkinnedMesh || !obj.layers.isEnabled(0) || !obj.material?.userData.library) return;
    const members=obj.userData.members??[obj];
    if (members.every(({userData:u})=>ids.live.has(u.meshIndex) ||
      (u.area===spec.area && ids.bake.has(u.copyIndex)))) draws.push(obj);
  });
  if (draws.length!==spec.staticDraws) throw new Error("Static draw inventory changed: "+draws.length+" vs "+spec.staticDraws);
  return draws;
}

export async function installRadianceTrial(W, spec, encoding) {
  const { projectedRadiance } = await import("/__opening/render.mjs");
  const bytes = new Map(), faces = {};
  for (const [pass, items] of Object.entries(spec.faces)) {
    faces[pass] = await Promise.all(items.map(async ({versions, ...face}) => {
      if (!versions) return face;
      const member = versions[encoding].file;
      const r = await fetch("/__opening/faces/" + member);
      if (!r.ok) throw new Error("Missing captured face " + member);
      bytes.set(member, await r.arrayBuffer());
      return {...face, member};
    }));
  }
  const material = await projectedRadiance(faces, name => bytes.get(name));
  const swaps=staticDraws(W,spec).map(obj=>({obj,live:obj.material,opening:material(obj.material.side)}));
  let mode=false, applied=false;
  function apply(on) {
    if(applied===on)return;
    for (const {obj, live, opening} of swaps) obj.material = on ? opening : live;
    applied=on;
  }
  const renderer=W.view.renderer,render=renderer.render;
  renderer.render=function(scene,camera) {
    const reflected=!!this.getRenderTarget();
    apply(mode===true || mode===(reflected?"mirror":"main"));
    return render.call(this,scene,camera);
  };
  return {staticDraws:swaps.length,set(next) {
    mode=next;
    if(typeof next==="boolean")apply(next);
  }};
}
