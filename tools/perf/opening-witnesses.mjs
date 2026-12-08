// Self-contained for WebKit page.evaluate and the fixed-pose CPU control.
export function openingWitnesses(w=window.__windmill) {
  const id=w.tour.track.id;
  // Revisit the opening planner's 33 rail positions and its forward, level and downward rays.
  // A target inside another bake's volume is enough to prepare that entire area before reveal.
  const witnesses = {};
  const baked = w.baked?.();
  for (let k = 0; baked && k <= 32; k++) {
    const p = w.tour.designedPose(id, k / 32), eye = p.position;
    const vec = (x,y,z) => eye.clone().set(x,y,z);
    const dirs = [["designed", vec(0,0,-1).applyQuaternion(p.quaternion)]];
    for (let yaw = 0; yaw < 360; yaw += 45) for (const pitch of [0,-25]) {
      const a = yaw * Math.PI / 180, b = pitch * Math.PI / 180;
      dirs.push([[yaw,pitch], vec(Math.sin(a)*Math.cos(b), Math.sin(b), -Math.cos(a)*Math.cos(b))]);
    }
    for (const [dir, ray] of dirs) {
      ray.normalize();
      const hit = w.probe.hit(eye, ray, 30, true);
      const target = eye.clone().addScaledVector(ray, Number.isFinite(hit) ? hit : 30);
      const area = baked.areaFor(eye, target, w.indoorsAt(eye));
      if (!area) continue;
      const key = area.id;
      if (!witnesses[key]) witnesses[key] = {count:0, trackFraction:k/32, dir, eye:eye.toArray(),
        target:target.toArray(), targetInside:area.bounds.containsPoint(target), eyeInside:area.bounds.containsPoint(eye)};
      witnesses[key].count++;
    }
  }
  return witnesses;
}
