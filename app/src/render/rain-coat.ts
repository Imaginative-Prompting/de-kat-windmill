import model from "../../../blender/dimensions.json" with { type: "json" };

// The stage builder leaves 8 mm at the weeg and 52 mm at the outer curb.
const innerRadius = model.dims["octagon.weeg_corner_r"].value + 0.008;
const outerRadius = model.dims["stage.outer_corner_r"].value - 0.052;
export const deckPlanks = {
  azimuth: model.dims["octagon.rotation_deg"].value * Math.PI / 180,
  innerFlat: innerRadius * Math.cos(Math.PI / 8),
  pitch: (outerRadius - innerRadius) * Math.cos(Math.PI / 8) / 10,
};

export interface RainCoat {
  plankGrain: boolean;
  plankSizeM?: [number, number];
  clearcoat: number;
  clearcoatRoughness: number;
  clearcoatIor: number;
}

interface Shader {
  vertexShader: string;
  uniforms: Record<string, { value: unknown }>;
  fragmentShader: string;
}

/** Rainwater on planed timber. The physical board surface supplies the film
 * normal; only the timber underneath it keeps the high-frequency pores. */
export function applyRainCoat(shader: Shader, coat: Partial<RainCoat>) {
  const waterIor = coat.clearcoatIor ?? 1.333;
  const timberIor = 1.5;
  shader.uniforms.clearcoat = { value: coat.clearcoat };
  shader.uniforms.clearcoatRoughness = { value: coat.clearcoatRoughness ?? 0.075 };
  shader.uniforms.uRainF0 = { value: ((waterIor - 1) / (waterIor + 1)) ** 2 };
  shader.uniforms.uSubmergedWoodF0 = { value: ((timberIor - waterIor) / (timberIor + waterIor)) ** 2 };

  if (coat.plankGrain) {
    // The stage exports 2 metres per grain repeat. Both the bevels and the
    // planed face use this chart; the primary UV remains available to dry finishes.
    const tile = coat.plankSizeM;
    const address = tile ? `
      float bay = mod(floor((atan(-vWPos.z, vWPos.x) - ${deckPlanks.azimuth}) / ${Math.PI/4} + 0.5), 8.0);
      float angle = ${deckPlanks.azimuth} + bay * ${Math.PI/4};
      float apothem = dot(vec2(vWPos.x, -vWPos.z), vec2(cos(angle), sin(angle)));
      float plank = clamp(floor((apothem - ${deckPlanks.innerFlat}) / ${deckPlanks.pitch}), 0.0, 9.0);
      // Cubing permutes the residues modulo 83. Each of the 80 planks gets
      // a distinct longitudinal offset, constant across its face and bevels.
      float p = mod(37.0 * (bay * 10.0 + plank) + 17.0, 83.0);
      float offset = mod(mod(p*p, 83.0)*p, 83.0)/83.0;
      vLibUv = uv2 * vec2(${(2/tile[0]).toFixed(8)}, ${(2/tile[1]).toFixed(8)}) + vec2(offset, 0.0);` : "vLibUv = uv2;";
    shader.vertexShader = shader.vertexShader.replace("#include <project_vertex>", `#ifdef LIB_GRAIN_UV
      { ${address} }
      #endif
      #include <project_vertex>`);
  }
  shader.fragmentShader = shader.fragmentShader
    .replace("#include <common>", "#include <common>\nuniform float uRainF0, uSubmergedWoodF0;")
    .replace("#include <lights_physical_fragment>", `#include <lights_physical_fragment>
      material.clearcoatF0 = vec3(uRainF0);
      // Replace the covered fraction's air/wood interface with water/wood.
      // At oblique angles the outer water surface already supplies the reflection.
      material.specularColor = mix(material.specularColor, vec3(uSubmergedWoodF0), material.clearcoat);
      material.specularColorBlended = mix(material.specularColor, diffuseColor.rgb, metalnessFactor);
      material.specularF90 *= 1.0 - material.clearcoat;
      // Variations in the planed grain slightly interrupt the water film.
      material.clearcoatRoughness = clamp(material.clearcoatRoughness + (orm.g - 0.45) * 0.18, 0.045, 0.12);`)
    .replace("radiance *= mix( 1.0, clamp( bakedLum / envLum, 0.0, 1.0 ), libBaked );", `
      float skyVisibility = mix(1.0, clamp(bakedLum / envLum, 0.0, 1.0), libBaked);
      radiance *= skyVisibility;
      // Diffuse shade under an eave still reflects open sky where the reflected
      // ray clears the tower. Bound the tower by its tapered envelope (gallery
      // radius 4.1 m, curb 2.55 m). Minimise r(ray)^2 - r(tower)^2 on the ray.
      vec3 ray = inverseTransformDirection(reflect(-geometryViewDir, geometryClearcoatNormal), viewMatrix);
      float radius = max(2.55, 4.10 - 0.17 * (vWPos.y - 7.1));
      float slope = -0.17 * ray.y;
      float a = dot(ray.xz, ray.xz) - slope * slope;
      float b = dot(vWPos.xz, ray.xz) - radius * slope;
      float end = clamp((16.05 - vWPos.y) / max(ray.y, 0.0001), 0.0, 25.0);
      float t = a > 0.0001 ? clamp(-b / a, 0.0, end) : (a * end + 2.0 * b < 0.0 ? end : 0.0);
      float clearance = length(vWPos.xz + t * ray.xz) - (radius + t * slope);
      clearcoatRadiance *= mix(skyVisibility, 1.0, smoothstep(-0.15, 0.15, clearance));
      clearcoatSpecularDirect *= 1.0 - libBaked;`);
}
