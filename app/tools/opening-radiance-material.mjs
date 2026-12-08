// Reproject the outgoing radiance onto its original static geometry. Each view uses its own
// capture eye, projection and crop. Dynamic geometry keeps the canonical material.
import { LinearFilter, Matrix3, Matrix4, NoColorSpace, ShaderMaterial, SRGBColorSpace, Texture, Vector3, Vector4 } from "three";

export async function projectedRadiance(faces, read) {
  const uniforms = { reflected: { value: false } };
  const declarations = [], functions = [];
  for (const [group, sides] of Object.entries(faces)) {
    if (!["main", "mirror"].includes(group) || (sides.length && sides.length !== 6)) {
      throw new Error("Invalid opening radiance faces");
    }
    uniforms[group + "Eye"] = { value: new Vector3().fromArray(sides[0]?.eye ?? [0, 0, 0]) };
    const axes = [0, 2, 4].flatMap(i => [3,7,11].map(k => sides[i]?.matrix[k] ?? 0));
    uniforms[group+"Axes"] = {value: new Matrix3().set(...axes)};
    declarations.push("uniform vec3 " + group + "Eye; uniform mat3 " + group + "Axes;");
    const tests = [];
    for (const [i, face] of sides.entries()) {
      if (!face.member) continue;
      const [x, y, width, height] = face.rect;
      if (width <= 0 || height <= 0 || x < 0 || y < 0 || x + width > face.size || y + height > face.size) {
        throw new Error("Invalid opening radiance crop");
      }
      const name = group + i;
      const bitmap = await createImageBitmap(new Blob([read(face.member)], { type: "image/webp" }), {
        colorSpaceConversion: "none", imageOrientation: "flipY", premultiplyAlpha: "none"
      });
      if (bitmap.width !== width || bitmap.height !== height) throw new Error("Opening radiance dimensions differ");
      const map = new Texture(bitmap);
      // The main canvas receives display values directly. The reflection goes through an sRGB render target.
      map.colorSpace = group === "mirror" ? SRGBColorSpace : NoColorSpace;
      map.generateMipmaps = false;
      map.minFilter = map.magFilter = LinearFilter;
      map.needsUpdate = true;
      uniforms[name] = { value: map };
      uniforms[name + "VP"] = { value: new Matrix4().fromArray(face.matrix) };
      uniforms[name + "Crop"] = { value: new Vector4(x / face.size, y / face.size, width / face.size, height / face.size) };
      declarations.push("uniform sampler2D " + name + "; uniform mat4 " + name + "VP; uniform vec4 " + name + "Crop;");
      tests.push(`if (side == ${i}) {
        vec4 p = ${name}VP * vec4(world, 1.0);
        vec2 uv = (p.xy / p.w * 0.5 + 0.5 - ${name}Crop.xy) / ${name}Crop.zw;
        return texture2D(${name}, uv).rgb;
      }`);
    }
    functions.push(`vec3 ${group}Colour(vec3 world) {
      vec3 d = ${group}Axes * (world - ${group}Eye);
      vec3 a = abs(d);
      int side = (a.x >= a.y && a.x >= a.z) ? (d.x >= 0.0 ? 0 : 1) :
        (a.y >= a.z ? (d.y >= 0.0 ? 2 : 3) : (d.z >= 0.0 ? 4 : 5));
      ${tests.join("\n")}
      return vec3(0.0);
    }`);
  }
  const variants = new Map();
  return function material(side) {
    if (variants.has(side)) return variants.get(side);
    const m = new ShaderMaterial({
      name: "Static opening radiance", side, uniforms, toneMapped: false,
      vertexShader: `varying vec3 point;
        void main() {
          point = (modelMatrix * vec4(position, 1.0)).xyz;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: `varying vec3 point;
        uniform bool reflected;
        ${declarations.join("\n")}
        ${functions.join("\n")}
        void main() { gl_FragColor = vec4(reflected ? mirrorColour(point) : mainColour(point), 1.0); }`
    });
    m.onBeforeRender = renderer => {
      uniforms.reflected.value = renderer.getRenderTarget() !== null;
      m.uniformsNeedUpdate = true;
    };
    variants.set(side, m);
    return m;
  };
}
