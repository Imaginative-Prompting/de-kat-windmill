// The level of the shed's tarred boards and tiled roof, from the videos: linear gains on those projected albedos, held in
// shed-calibration.json, which the bake reads too (blender/bake/shed_calibration.py). They travel as material defines, so
// whatever builds a material from the library's defines draws the same surface.
import calibration from "./shed-calibration.json" with { type: "json" };

export type ShedGains = { tar: number[]; roof: number[] };
const vec3 = (v: number[]) => `vec3(${v.map((x) => x.toFixed(4)).join(",")})`;

/** The defines an `exterior-projected` variant takes. The drying shed wears one material for its tar, its roof and the
 * chalk on its racks, so there only the dark texels (the tar) take the gain. */
export const shedDefinesWith = (gains: ShedGains) => (variant: string): Record<string, string> =>
  variant === "shed-walls" ? { LIB_ALBEDO_GAIN: vec3(gains.tar) }
  : variant === "drying-shed" ? { LIB_ALBEDO_GAIN: vec3(gains.tar), LIB_ALBEDO_GAIN_DARK: "" }
  : variant === "shed-roof" ? { LIB_ALBEDO_GAIN: vec3(gains.roof) }
  : {};
export const shedDefines = shedDefinesWith(calibration);

// The tar's texels lie under 0.02 linear, the drying shed's tiles and chalk over 0.06.
export const albedoGainFragment = `
          #ifdef LIB_ALBEDO_GAIN
            #ifdef LIB_ALBEDO_GAIN_DARK
              diffuseColor.rgb *= mix(LIB_ALBEDO_GAIN, vec3(1.0), smoothstep(0.02, 0.06, dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722))));
            #else
              diffuseColor.rgb *= LIB_ALBEDO_GAIN;
            #endif
          #endif`;
