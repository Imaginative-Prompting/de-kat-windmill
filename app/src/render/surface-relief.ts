// Sample the registered height / cavity / roughness tile on the same chart as its
// source. Its full-resolution library normal supplies detail finer than this map.
export interface SurfaceAtlas {
  grid: [number, number];
  surfaces: Record<string, { cell: number; depth_mm: number }>;
  phone: string;
  desktop: string;
}

export const reliefDeclarations = `
#ifdef LIB_RELIEF
  uniform sampler2D tReliefAtlas;
  uniform vec4 uReliefRect;
  uniform float uReliefDepth;
  uniform float uReliefReady;
  vec3 sampleRelief(vec2 p, vec2 dx, vec2 dy) {
    // Half-cell padding would waste resolution. Each tile has a 1/16 border
    // on either side; cap the footprint before a mip can average two tiles.
    vec2 grad = vec2(length(dx),length(dy));
    float scale = min(1.0,0.035 / max(max(grad.x,grad.y),1e-6));
    return textureGrad(tReliefAtlas,uReliefRect.xy+uReliefRect.zw*fract(p),
      uReliefRect.zw*dx*scale,uReliefRect.zw*dy*scale).rgb;
  }
#endif`;

export const reliefMapping = `
#ifdef LIB_RELIEF
  #ifdef LIB_GRAIN_UV
    vec2 reliefUv = vLibGrain;
  #elif defined(LIB_RELIEF_PARTNER) || !defined(LIB_UV)
    vec3 axis = abs(vObjNormal);
    vec2 reliefUv = axis.x > max(axis.y,axis.z) ? vObjPos.zy : (axis.y > axis.z ? vObjPos.xz : vObjPos.xy);
    reliefUv *= uDetailTile;
  #else
    vec2 reliefUv = vLibUv;
  #endif
  vec2 rx = dFdx(reliefUv), ry = dFdy(reliefUv);
  float resolved = 1.0-smoothstep(0.012,0.045,max(length(rx),length(ry)));
  float reliefAmount = uReliefReady * resolved;
  vec3 relief = vec3(0.5,1.0,0.8);
  vec3 px = dFdx(-vViewPosition), py = dFdy(-vViewPosition);
  vec3 geoN = normalize(cross(px,py));
  vec3 tx = cross(py,geoN), ty = cross(geoN,px);
  float areaPx = max(dot(px,tx),1e-10);
  if (reliefAmount > 0.001) {
    relief = sampleRelief(reliefUv,rx,ry);
    vec3 viewRay = normalize(vViewPosition);
    vec2 slope = (rx*dot(tx,viewRay)+ry*dot(ty,viewRay)) / areaPx;
    vec2 shift = slope / max(0.3,abs(dot(viewRay,geoN))) * ((relief.r-0.5)*uReliefDepth);
    shift *= min(1.0,0.023/max(length(shift),0.0001));
    relief = sampleRelief(reliefUv+shift,rx,ry);
    // Parallax on a repeating material also moves its registered colour and
    // normal. A photographic atlas keeps its UV0; its UV2 partner supplies relief.
    #if defined(LIB_UV) && !defined(LIB_PROJECTED) && !defined(LIB_ALPHA)
      libParallaxUv += shift*reliefAmount;
    #endif
  }
#endif`;

export const reliefNormals = `
#ifdef LIB_RELIEF
  // Bump gradients in metres per metre. Interpolate with the existing high-res
  // tangent normal, retaining its pores and the shape of worn tool marks.
  float reliefH = relief.r*uReliefDepth*reliefAmount;
  normal = normalize(normal-(dFdx(reliefH)*tx+dFdy(reliefH)*ty)/areaPx);
#endif`;
