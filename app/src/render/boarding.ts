// One tile runs 0.48 m along the plank and spans four different paint samples.
// UV1 remains the baked lightmap. Read the board pitch once from the real asset,
// including when the model lane changes its number of courses.
import { Vector3 } from "three";
import type { Mesh } from "three";

export function boardCourses(mesh: Mesh): [number, number] {
  const vertex = new Vector3();
  const position = mesh.geometry.attributes.position;
  const levels = new Set<number>();
  for (let i = 0; i < position.count; i++) {
    vertex.fromBufferAttribute(position, i).applyMatrix4(mesh.matrixWorld);
    levels.add(Math.round(vertex.y * 1000));
  }
  const heights = [...levels].sort((a, b) => a - b);
  // Two vertices bound each open lap. Their 4 mm reveal plus the clear
  // face height is the pitch. Window cutouts may add intermediate levels.
  const gaps = heights.slice(1).map((z, i) => z - heights[i]);
  const reveals = gaps.filter((gap) => gap >= 2 && gap <= 6).sort((a, b) => a - b);
  const faces = gaps.filter((gap) => gap > 120 && gap < 300).sort((a, b) => a - b);
  const reveal = reveals[Math.floor(reveals.length / 2)] ?? 4;
  const pitch = (faces[Math.floor(faces.length / 2)] ?? 202) + reveal;
  const span = heights[heights.length - 1] - heights[0] + reveal;
  const count = Math.max(1, Math.round(span / pitch));
  return [(heights[heights.length - 1] + reveal / 2) / 1000, span / (count * 1000)];
}

const coordinates = `
  vec2 faceNormalXZ = vWNormal.xz;
  if (dot(faceNormalXZ,faceNormalXZ)<0.12) faceNormalXZ=vWPos.xz;
  vec2 acrossBoard=normalize(vec2(-faceNormalXZ.y,faceNormalXZ.x));
  vLibUv=vec2(dot(vWPos.xz,acrossBoard)/0.48,(uBoardCourses.x-vWPos.y)/(4.0*uBoardCourses.y));`;

// N and W swatches are from the flat painted faces, outside the undercut.
// The source is linear reflectance. Never fit a diffuse gain to a dark bake.
const paint = `
  float westBoard=smoothstep(0.55,0.91,-normalize(vWPos.xz).x);
  vec3 boardTint=mix(vec3(0.77,0.99,1.00),vec3(1.08,1.05,1.03),westBoard);
  diffuseColor.rgb=min(vec3(0.80),diffuseColor.rgb*boardTint);`;

const fields = `
  vec2 boardNormalXY=vec2(0.0);
  if (max(uHasOrm,uHasOrmPrev)>0.5) {
    boardNormalXY=2.0*orm.rg-1.0;
    float heightMm=2.0*orm.b;
    float cavity=mix(0.90,1.0,smoothstep(0.45,1.5,heightMm));
    // Four millimetres of dark undercut, with the cast shadow softening below
    // the 14 mm overhang. Integrate the hard contact line across one pixel.
    float boardDown=fract(4.0*vLibUv.y)*uBoardCourses.y;
    float aaBoard=min(0.004,0.5*fwidth(vWPos.y));
    float lap=mix(0.37,0.58,smoothstep(0.004-aaBoard,0.005+aaBoard,boardDown));
    lap=mix(lap,1.0,smoothstep(0.005,0.022,boardDown));
    float bevel=1.0-smoothstep(0.001,0.007,uBoardCourses.y-boardDown);
    orm=vec4(cavity*lap,orm.a,0.0,1.0);
    diffuseColor.rgb=min(vec3(0.8),diffuseColor.rgb*(1.0+0.035*bevel));
  }`;

const normals = `
  vec3 dxBoard=dFdx(-vViewPosition), dyBoard=dFdy(-vViewPosition);
  vec3 bx=cross(dyBoard,normal), by=cross(normal,dxBoard);
  vec2 ux=dFdx(vLibUv), uy=dFdy(vLibUv);
  vec3 tangentBoard=bx*ux.x+by*uy.x, bitangentBoard=bx*ux.y+by*uy.y;
  tangentBoard*=inversesqrt(max(dot(tangentBoard,tangentBoard),1e-14));
  bitangentBoard*=inversesqrt(max(dot(bitangentBoard,bitangentBoard),1e-14));
  normal=normalize(tangentBoard*boardNormalXY.x + bitangentBoard*boardNormalXY.y
                 + normal*sqrt(max(0.001,1.0-dot(boardNormalXY,boardNormalXY))));`;

// Both baked and live copies reach the library's compile hook. Keep the shader
// additions confined to this material and reuse its base and ORM samplers.
export function applyBoardShader(shader: {vertexShader: string; fragmentShader: string}) {
  const header = "#include <common>";
  const courses = header + "\nuniform vec2 uBoardCourses;";
  shader.vertexShader = shader.vertexShader.replace(header, courses)
    .replace("#include <project_vertex>", coordinates + "\n#include <project_vertex>");
  shader.fragmentShader = shader.fragmentShader.replace(header, courses)
    .replace("diffuseColor.rgb = libBase.rgb;", "diffuseColor.rgb = libBase.rgb;\n" + paint)
    .replace("float libHasOrm =", fields + "\nfloat libHasOrm =")
    .replace("vec4(1.0, 0.5, uMetal, 1.0)", "vec4(0.5,0.5,0.75,0.49)")
    .replace("#include <normal_fragment_maps>", "#include <normal_fragment_maps>\n" + normals);
}
