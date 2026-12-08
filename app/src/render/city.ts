// The surroundings of De Kat from open data (release 14; design note, 7 Dec: the city in the distance from
// OpenStreetMap): the Zaan and its ditches, polder fields and roads to the horizon, every building within
// 1.5 km with its real roof height and the larger ones to 6 km, the trees the laser survey saw, the other windmills
// (facing the same wind as De Kat), the bridges and the tall landmarks. Data: tools/city/build_city.py.
//
// Draws (a phone's budget is ~20): ground 1, houses 8 (near and far, a quarter each), odd outlines 1, trees 1,
// mills 3 (still, turning with the wind, sails), bridges and landmarks 1. The river is the model's own water material on
// a plane that now reaches the horizon (main.ts; library-shader.ts discards it where the map says land).
// Nothing here moves with the clock but the mills' sails (De Kat's own rotor angle), so a stepped capture can't flicker.

import {
  Box3, BufferAttribute, BufferGeometry, CanvasTexture, Color, DoubleSide, Float32BufferAttribute, Group,
  InstancedBufferAttribute, InstancedBufferGeometry, LinearFilter, LinearMipmapLinearFilter, Matrix4, Mesh,
  MeshStandardMaterial, NoColorSpace, SRGBColorSpace, ShapeUtils, Texture, Vector2, Vector3,
} from "three";
import type { Material, Object3D, WebGLProgramParametersWithUniforms } from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { fetchBytes, fetchJson } from "../model/fetch.ts";
import { chunkRects, decodeCity, hash01, MIRROR_R, ROOF_FLAT } from "./city-data.ts";
import type { CityHead, Poly, Rects, Trees } from "./city-data.ts";
import { bridgesAndLandmarks, millShape, sails } from "./city-shapes.ts";
import type { MillSail } from "./city-shapes.ts";
import { CITY_WATER_GLSL, libraryCity, libraryHaze, libraryOutdoorGain } from "./library.ts";
import { REFLECT_LAYER } from "./mirror.ts";
import { withWhiteBalance } from "./white-balance.ts";

/** What the sky and time of day set (look only: never the simulation). */
export const cityLook = {
  /** 0 day … 1 night: how much the windows and lamps show. */
  night: { value: 0 },
  /** The share of windows lit. */
  lit: { value: 0.32 },
  /** 0 winter (bare trees, dull grass) … 1 summer. */
  season: { value: 0 },
  /** 0 dry … 1 wet: darker ground and roofs. */
  wet: { value: 0 },
};
const heading = { value: 0 }, rotor = { value: 0 };

const lin = (hex: number) => { const c = new Color(hex); return new Vector3(c.r, c.g, c.b); };
const WALLS = [0x805044, 0x71564a, 0x56423a, 0xc4bcaa, 0x35584a, 0x2a2826, 0x8c8e8e, 0xc4c4c0, 0x546880, 0xa8a096, 0x6c4c43, 0x96aaaf].map(lin);

// The air between the eye and the city: the app's own haze (library-shader.ts), then the room's exposure when the city
// is seen out of a window, then (withWhiteBalance) the eye's balance, as every other outdoor surface takes them.
const AIR_PARS = /* glsl */ `
  uniform float uHazeDensity; uniform vec3 uHazeColor; uniform float uHazeStart; uniform float uHazeFarFrom; uniform float uHazeFarScale; uniform float uOutdoorGain;
  varying vec3 vCityW;`;
const AIR = /* glsl */ `
  {
    float d = length( vCityW - cameraPosition );
    float eff = min( d, uHazeFarFrom ) + max( d - uHazeFarFrom, 0.0 ) * uHazeFarScale;
    outgoingLight = mix( uHazeColor, outgoingLight, exp( - uHazeDensity * max( eff - uHazeStart, 0.0 ) ) );
    if ( uOutdoorGain > 1.0 ) outgoingLight = min( outgoingLight * uOutdoorGain, max( outgoingLight, vec3( 1.28 ) ) );
  }
  #include <opaque_fragment>`;

const NOISE = /* glsl */ `
  float cHash( vec2 p ) { return fract( sin( dot( p, vec2( 127.1, 311.7 ) ) ) * 43758.5453 ); }
  float cNoise( vec2 p ) { vec2 i = floor( p ), f = fract( p ); f = f * f * ( 3.0 - 2.0 * f );
    return mix( mix( cHash( i ), cHash( i + vec2( 1, 0 ) ), f.x ), mix( cHash( i + vec2( 0, 1 ) ), cHash( i + vec2( 1, 1 ) ), f.x ), f.y ); }`;

interface Patch { key: string; pars?: string; vert?: string; normal?: string; fragPars?: string; frag?: [string, string][]; uniforms?: Record<string, { value: unknown }> }

/** A standard material with the city's air, plus a shape of its own. */
function cityMaterial(p: Patch, opts: ConstructorParameters<typeof MeshStandardMaterial>[0] = {}): MeshStandardMaterial {
  const m = new MeshStandardMaterial({ roughness: 0.92, metalness: 0, fog: false, ...opts }); // the air is AIR, not three's fog
  m.onBeforeCompile = (sh: WebGLProgramParametersWithUniforms) => {
    Object.assign(sh.uniforms, {
      uHazeDensity: libraryHaze.density, uHazeColor: libraryHaze.color, uHazeStart: libraryHaze.start,
      uHazeFarFrom: libraryHaze.farFrom, uHazeFarScale: libraryHaze.farScale, uOutdoorGain: libraryOutdoorGain,
    }, p.uniforms ?? {});
    let v = sh.vertexShader.replace("#include <common>", `#include <common>\nvarying vec3 vCityW;\n${p.pars ?? ""}`);
    if (p.normal) v = v.replace("#include <beginnormal_vertex>", p.normal);
    if (p.vert) v = v.replace("#include <begin_vertex>", p.vert);
    v = v.replace("#include <project_vertex>", `#include <project_vertex>\n vCityW = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;`);
    sh.vertexShader = v;
    let f = sh.fragmentShader.replace("#include <common>", `#include <common>\n${AIR_PARS}\n${p.fragPars ?? ""}`);
    for (const [at, put] of p.frag ?? []) f = f.replace(at, put);
    sh.fragmentShader = f.replace("#include <opaque_fragment>", AIR);
  };
  m.customProgramCacheKey = () => `city:${p.key}`;
  return withWhiteBalance(m);
}

// ------------------------------------------------------------------------------------------------------------- houses

const HOUSE_FRAG_PARS = /* glsl */ `
  uniform vec3 uWalls[12]; uniform float uNight; uniform float uLit; uniform float uWet;
  varying vec4 vWall;  // metres along the wall from its middle, height over the ground, the wall's length, eave height
                       // (painted parts: their colour)
  varying vec4 vHouse; // face (-1 painted, 0-3 walls, 4-5 gables, 6-7 roof, 8 flat top), style, seed, roof rise
  ${NOISE}
  float cStep( float edge, float x, float w ) { return clamp( ( x - edge ) / w + 0.5, 0.0, 1.0 ); }
  vec3 houseEmit = vec3( 0.0 ); float houseRough = 0.92;`;

const HOUSE_COLOUR = /* glsl */ `
  if ( vHouse.x < -0.5 ) {
    diffuseColor.rgb = vWall.rgb; // a bridge, a silo, a chimney: painted, no front to draw
  } else {
    int face = int( vHouse.x + 0.5 ), st = int( vHouse.y + 0.5 );
    int pal = st & 63;
    bool red = ( st & 64 ) != 0, flatRoof = ( st & 128 ) != 0;
    float seed = vHouse.z;
    float u = vWall.x, h = vWall.y, len = vWall.z, eave = vWall.w;
    float fu = max( fwidth( u ), 1e-4 ), fh = max( fwidth( h ), 1e-4 );
    float near = clamp( 1.5 - max( fu, fh ) * 3.0, 0.0, 1.0 );
    bool wood = pal == 4 || pal == 5, shed = pal >= 6 && pal <= 8;
    // A long front reads as several houses: each stretch its own colour, windows and roof, a downpipe between. A long
    // wooden barn is one building under one roof (IMG_2068).
    float segSeed = seed, joint = 0.0;
    if ( ( face < 2 || face == 6 || face == 7 ) && len > 9.5 && !wood && !shed && !flatRoof && pal != 11 && pal != 9 ) {
      float w = 5.0 + 2.6 * fract( seed * 9.17 ), x = ( u + len * 0.5 ) / w;
      segSeed = cHash( vec2( floor( x ) + 1.0, seed * 91.0 ) );
      joint = 1.0 - cStep( 0.07, min( fract( x ), 1.0 - fract( x ) ) * w, fu );
      if ( pal <= 3 && face < 2 ) {
        float k = fract( segSeed * 5.3 );
        pal = k < 0.34 ? 0 : k < 0.6 ? 1 : k < 0.76 ? 2 : k < 0.88 ? 3 : 4;
        wood = pal == 4;
      }
    }
    // Painted woodwork, weathered: never the bright outline of a drawing.
    vec3 trim = vec3( 0.26, 0.25, 0.22 );
    vec3 col = uWalls[ pal ] * ( 0.82 + 0.34 * fract( segSeed * 7.31 ) );
    if ( face < 6 ) {
      if ( wood ) col *= 1.0 - 0.3 * step( 0.82, fract( h / 0.21 ) ) * clamp( 1.4 - fh * 14.0, 0.0, 1.0 );
      else if ( pal <= 2 || pal == 10 ) col *= 1.0 + ( cHash( floor( vec2( u / 0.22 + step( 0.5, fract( h / 0.13 ) ) * 0.5, h / 0.065 ) ) ) - 0.5 ) * 0.4 * clamp( 1.0 - fh * 16.0, 0.0, 1.0 );
      if ( shed ) col *= 1.0 - 0.1 * step( 0.6, fract( u / 0.9 ) ) * near;
      col *= 0.86 + 0.28 * cNoise( vec2( u, h ) * 0.7 + seed * 40.0 );
      col *= mix( 0.64, 1.0, smoothstep( 0.0, 1.5, h ) ); // grime and the ground's shade at the foot
      if ( face < 4 ) col *= mix( 1.0, 0.72, smoothstep( eave - 0.55, eave - 0.05, h ) ); // under the eaves
      col = mix( col, vec3( 0.03 ), joint * near * 0.7 );
      if ( face < 4 && pal != 11 ) {
        float floorH = pal == 9 ? 2.9 : 2.55 + 0.35 * fract( segSeed * 17.0 );
        float bays = max( 1.0, floor( ( len - 0.5 ) / ( shed ? 4.4 : 1.9 + 0.9 * fract( segSeed * 4.4 ) ) ) ), bw = len / bays;
        float x = u + len * 0.5, bay = floor( x / bw ), lx = ( fract( x / bw ) - 0.5 ) * bw;
        float fl = floor( h / floorH ), ly = h - fl * floorH;
        float pick = cHash( vec2( bay * 3.0 + fl, seed * 31.0 + float( face ) ) );
        float ww = shed ? 0.8 : min( 0.38 + 0.24 * fract( segSeed * 3.7 ), bw * 0.34 );
        float y0 = 0.78 + 0.28 * fract( segSeed * 11.1 ), y1 = y0 + 1.05 + 0.35 * fract( segSeed * 13.3 );
        float room = step( fl * floorH + y1 + 0.1, eave ) * step( 0.8, len );
        if ( shed ) room *= step( fl, 0.5 ) * step( 0.62, pick );
        else if ( pal != 9 ) room *= step( 0.13, pick ); // not every bay has its window
        bool door = !shed && pal != 9 && face < 2 && fl < 0.5 && cHash( vec2( bay, seed * 71.0 ) ) < 0.2 && eave > 2.2;
        if ( door ) { ww = 0.5; y0 = 0.0; y1 = 2.15; room = 1.0; }
        float open = ( cStep( -ww, lx, fu ) - cStep( ww, lx, fu ) ) * ( cStep( y0, ly, fh ) - cStep( y1, ly, fh ) ) * room;
        float pane = ( cStep( -ww + 0.09, lx, fu ) - cStep( ww - 0.09, lx, fu ) ) * ( cStep( y0 + 0.09, ly, fh ) - cStep( y1 - 0.09, ly, fh ) ) * room;
        pane *= 1.0 - ( 1.0 - cStep( 0.035, abs( lx ), fu ) ) * near; // the glazing bar
        float cover = clamp( 2.0 * ww / bw, 0.0, 1.0 ) * ( ( y1 - y0 ) / floorH ) * step( floorH * 0.75, eave ) * ( shed ? 0.2 : 0.85 );
        float glass = clamp( mix( cover * 0.74, pane, near ), 0.0, 1.0 ), frame = clamp( mix( cover * 0.26, open - pane, near ), 0.0, 1.0 );
        if ( door && near > 0.5 ) {
          float k = fract( segSeed * 23.0 );
          vec3 paintDoor = k < 0.4 ? vec3( 0.02, 0.08, 0.05 ) : k < 0.6 ? vec3( 0.14, 0.02, 0.016 ) : k < 0.8 ? vec3( 0.012 ) : vec3( 0.28, 0.27, 0.23 );
          col = mix( col, paintDoor, open );
        } else {
          col = mix( col, trim, frame );
          // Glass takes the sky: a dark room behind, the sky's light on the pane, more at a glancing view.
          col = mix( col, vec3( 0.012, 0.015, 0.018 ), glass );
          float glance = pow( 1.0 - abs( dot( normalize( vViewPosition ), normal ) ), 3.0 );
          float each = cHash( vec2( bay + seed * 5.0, fl + float( face ) * 3.0 ) );
          houseEmit = uHazeColor * glass * ( 0.015 + 0.075 * each * each + 0.26 * glance ) * ( 1.0 - uNight );
          houseRough = mix( houseRough, 0.12, glass * near );
          float on = step( cHash( vec2( bay + seed * 97.0, fl * 7.0 + float( face ) * 13.0 + seed * 11.0 ) ), uLit );
          vec3 lamp = mix( vec3( 1.0, 0.54, 0.2 ), vec3( 1.0, 0.78, 0.5 ), cHash( vec2( bay, seed * 53.0 + fl ) ) );
          houseEmit += lamp * uNight * 2.6 * mix( cover * 0.74 * uLit, pane * on, near );
        }
        // The wooden houses' corner boards and eave boards.
        if ( wood ) col = mix( col, trim * 1.25, max( cStep( len * 0.5 - 0.14, abs( u ), fu ), cStep( eave - 0.17, h, fh ) ) * near );
      } else if ( pal == 11 ) {
        col = mix( col, vec3( 0.4 ), step( 0.9, fract( u / 1.1 ) ) * near );
        houseRough = 0.15;
      }
      if ( face >= 4 ) {
        // Barge boards up the gable's edges, and an attic window.
        float edge = eave + vHouse.w * ( 1.0 - abs( u ) / max( len * 0.5, 0.1 ) ) - h;
        col = mix( col, wood ? trim * 1.25 : trim, ( 1.0 - cStep( wood ? 0.2 : 0.11, edge, fh ) ) * clamp( near + 0.25, 0.0, 1.0 ) );
        float aw = ( 1.0 - cStep( 0.36, abs( u ), fu ) ) * ( cStep( eave + 0.35, h, fh ) - cStep( eave + 1.15, h, fh ) ) * step( 1.9, vHouse.w ) * near;
        col = mix( col, vec3( 0.02, 0.025, 0.03 ), aw );
        houseEmit = uHazeColor * aw * 0.05 * ( 1.0 - uNight ) + vec3( 1.0, 0.6, 0.25 ) * uNight * 2.0 * aw * step( cHash( vec2( seed * 17.0, 3.0 ) ), uLit );
      }
    } else {
      float k = fract( segSeed * 7.7 );
      vec3 tile = red ? ( fract( segSeed * 2.9 ) < 0.2 ? vec3( 0.18, 0.074, 0.05 ) : mix( vec3( 0.14, 0.062, 0.048 ), vec3( 0.088, 0.048, 0.041 ), k ) )
        : mix( vec3( 0.028, 0.031, 0.038 ), vec3( 0.085, 0.082, 0.08 ), k );
      col = flatRoof ? vec3( 0.085, 0.085, 0.09 ) * ( shed ? 1.9 : 1.0 ) : tile;
      col *= 0.82 + 0.36 * fract( seed * 3.17 );
      col *= 0.78 + 0.44 * cNoise( vec2( u, h ) * 0.9 + seed * 11.0 );
      if ( !flatRoof ) {
        col *= 1.0 - 0.3 * step( 0.78, fract( h / 0.34 ) ) * clamp( 1.4 - fh * 9.0, 0.0, 1.0 );
        col = mix( col, vec3( 0.02 ), joint * near * 0.5 );
        col = mix( col, col * 0.45, ( 1.0 - cStep( 0.22, h, fh ) ) * near ); // the gutter
      }
      if ( pal == 11 ) { col = vec3( 0.3, 0.36, 0.38 ); houseRough = 0.12; }
      houseRough = min( houseRough, mix( 0.82, 0.25, uWet ) );
      col *= 1.0 - 0.3 * uWet;
    }
    diffuseColor.rgb = col;
  }`;

function housePatch(key: string, pars: string, vert: string, normal?: string): Patch {
  return {
    key, pars, vert, normal,
    uniforms: { uWalls: { value: WALLS }, uNight: cityLook.night, uLit: cityLook.lit, uWet: cityLook.wet },
    fragPars: HOUSE_FRAG_PARS,
    frag: [
      ["#include <color_fragment>", ""],
      // After the normal is known (the panes' glance uses it) and before the material is set up from these.
      ["#include <roughnessmap_fragment>", "float roughnessFactor = 0.92;"],
      ["#include <emissivemap_fragment>", `#include <emissivemap_fragment>\n${HOUSE_COLOUR}\n roughnessFactor = houseRough;\n totalEmissiveRadiance += houseEmit;`],
    ],
  };
}

/** One house's template: four walls, two gables, two roof slopes; each vertex is (side x, side z, level, face). */
export function houseTemplate(): { t: Float32Array; index: number[] } {
  const quads: [number, number, number, number][][] = [
    [[-1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [-1, 1, 1, 0]],
    [[1, -1, 0, 1], [-1, -1, 0, 1], [-1, -1, 1, 1], [1, -1, 1, 1]],
    [[1, 1, 0, 2], [1, -1, 0, 2], [1, -1, 1, 2], [1, 1, 1, 2]],
    [[-1, -1, 0, 3], [-1, 1, 0, 3], [-1, 1, 1, 3], [-1, -1, 1, 3]],
    [[1, 1, 1, 4], [1, -1, 1, 4], [1, 0, 2, 4]],
    [[-1, -1, 1, 5], [-1, 1, 1, 5], [-1, 0, 2, 5]],
    [[-1, 1, 1, 6], [1, 1, 1, 6], [1, 0, 2, 6], [-1, 0, 2, 6]],
    [[1, -1, 1, 7], [-1, -1, 1, 7], [-1, 0, 2, 7], [1, 0, 2, 7]],
  ];
  const t: number[] = [], index: number[] = [];
  for (const q of quads) {
    const base = t.length / 4;
    for (const v of q) t.push(...v);
    index.push(base, base + 1, base + 2);
    if (q.length === 4) index.push(base, base + 2, base + 3);
  }
  return { t: new Float32Array(t), index };
}

const HOUSE_PARS = /* glsl */ `
  attribute vec4 aT; attribute vec4 aPlace; attribute vec4 aDim; attribute vec2 aKind;
  varying vec4 vWall; varying vec4 vHouse;`;
const HOUSE_NORMAL = /* glsl */ `
  float hFace = aT.w;
  float hw = aDim.y - fract( aKind.y * 13.7 ) * 0.12, hl = aDim.x - fract( aKind.y * 5.3 ) * 0.1;  // never two walls in one plane
  vec3 objectNormal = hFace < 0.5 ? vec3( 0, 0, 1 ) : hFace < 1.5 ? vec3( 0, 0, -1 )
    : hFace < 2.5 || ( hFace > 3.5 && hFace < 4.5 ) ? vec3( 1, 0, 0 ) : hFace < 5.5 ? vec3( -1, 0, 0 )
    : normalize( vec3( 0.0, hw, ( hFace < 6.5 ? 1.0 : -1.0 ) * aDim.w ) );
  float cr = cos( aPlace.w ), sr = sin( aPlace.w );
  objectNormal = vec3( objectNormal.x * cr + objectNormal.z * sr, objectNormal.y, - objectNormal.x * sr + objectNormal.z * cr );`;
const HOUSE_VERT = /* glsl */ `
  float lvl = aT.z;
  vec3 local = vec3( aT.x * hl, lvl < 0.5 ? 0.0 : lvl < 1.5 ? aDim.z : aDim.z + aDim.w, aT.y * hw );
  float slopeLen = length( vec2( hw, aDim.w ) );
  if ( hFace > 5.5 ) {  // the roof overhangs its walls
    local.x += aT.x * 0.2;
    if ( lvl < 1.5 ) { local.z += aT.y * 0.28; local.y -= 0.28 * aDim.w / max( hw, 0.5 ); }
    local.y += 0.04;
  }
  vec3 transformed = vec3( local.x * cr + local.z * sr, local.y, - local.x * sr + local.z * cr ) + aPlace.xyz;
  {
    bool endWall = hFace > 1.5 && hFace < 5.5;
    float along = endWall ? ( ( hFace > 1.5 && hFace < 2.5 ) || ( hFace > 3.5 && hFace < 4.5 ) ? - local.z : local.z ) : local.x;
    float wlen = endWall ? 2.0 * hw : 2.0 * hl;
    vWall = vec4( along, hFace > 5.5 ? ( lvl < 1.5 ? 0.0 : slopeLen ) : local.y, wlen, aDim.z );
    vHouse = vec4( hFace, aKind.x, aKind.y, aDim.w );
  }`;

function houseMesh(r: Rects, ids: number[], material: Material, y: number): Mesh {
  const { t, index } = houseTemplate();
  const g = new InstancedBufferGeometry();
  g.setAttribute("position", new BufferAttribute(new Float32Array((t.length / 4) * 3), 3));
  g.setAttribute("normal", new BufferAttribute(new Float32Array((t.length / 4) * 3), 3));
  g.setAttribute("aT", new BufferAttribute(t, 4));
  g.setIndex(index);
  const n = ids.length;
  const place = new Float32Array(n * 4), dim = new Float32Array(n * 4), kind = new Float32Array(n * 2);
  ids.forEach((i, k) => {
    place.set([r.e[i], y, -r.n[i], r.angle[i]], k * 4);
    dim.set([r.hl[i], r.hw[i], r.eave[i], r.rise[i]], k * 4);
    kind.set([r.style[i], hash01(i, 5)], k * 2);
  });
  g.setAttribute("aPlace", new InstancedBufferAttribute(place, 4));
  g.setAttribute("aDim", new InstancedBufferAttribute(dim, 4));
  g.setAttribute("aKind", new InstancedBufferAttribute(kind, 2));
  g.instanceCount = n;
  const mesh = new Mesh(g, material);
  mesh.frustumCulled = false; // the whole city, all round the mill
  return mesh;
}

const fract = (x: number) => x - Math.floor(x);

/** Painted geometry in the structures' layout: aHouse.x -1 says "no front", aWall carries the colour (linear). */
function paintedGeometry(position: ArrayLike<number>, normal: ArrayLike<number>, colour: ArrayLike<number>): BufferGeometry {
  const n = position.length / 3;
  const wall = new Float32Array(n * 4), house = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    wall.set([colour[i * 3], colour[i * 3 + 1], colour[i * 3 + 2]], i * 4);
    house[i * 4] = -1;
  }
  const g = new BufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute(position, 3));
  g.setAttribute("normal", new Float32BufferAttribute(normal, 3));
  g.setAttribute("aWall", new BufferAttribute(wall, 4));
  g.setAttribute("aHouse", new BufferAttribute(house, 4));
  return g;
}

/** The chimneys of the houses in `ids`: a brick stack at one end of the ridge on most pitched roofs. */
export function chimneyGeometry(r: Rects, ids: number[], y: number): BufferGeometry | null {
  const pos: number[] = [], nor: number[] = [], col: number[] = [];
  for (const i of ids) {
    const seed = hash01(i, 5), pal = r.style[i] & 63;
    if (!(r.rise[i] > 1) || (pal >= 6 && pal <= 8) || fract(seed * 3.1) >= 0.8) continue;
    const end = fract(seed * 7.7) < 0.5 ? -1 : 1;
    const at = end * Math.max(r.hl[i] - fract(seed * 5.3) * 0.1 - 0.75, 0);
    const c = Math.cos(r.angle[i]), s = Math.sin(r.angle[i]);
    const y0 = y + r.eave[i] + r.rise[i] - 0.6, y1 = y0 + 1.3;
    const shade = 0.7 + 0.6 * fract(seed * 3.3);
    const brick = [0.11 * shade, 0.05 * shade, 0.034 * shade], soot = [0.03 * shade, 0.03 * shade, 0.03 * shade];
    const world = (lx: number, ly: number, lz: number) => [r.e[i] + lx * c + lz * s, ly, -r.n[i] - lx * s + lz * c];
    const face = (corners: number[][], n: number[], paint: number[]) => {
      for (const k of [0, 1, 2, 0, 2, 3]) { pos.push(...corners[k]); nor.push(...n); col.push(...paint); }
    };
    const quad = (a: [number, number], b: [number, number], n: [number, number]) => face(
      [world(at + a[0], y0, a[1]), world(at + b[0], y0, b[1]), world(at + b[0], y1, b[1]), world(at + a[0], y1, a[1])],
      [n[0] * c + n[1] * s, 0, -n[0] * s + n[1] * c], brick);
    quad([-0.3, 0.24], [0.3, 0.24], [0, 1]);
    quad([0.3, -0.24], [-0.3, -0.24], [0, -1]);
    quad([0.3, 0.24], [0.3, -0.24], [1, 0]);
    quad([-0.3, -0.24], [-0.3, 0.24], [-1, 0]);
    face([world(at - 0.3, y1, 0.24), world(at + 0.3, y1, 0.24), world(at + 0.3, y1, -0.24), world(at - 0.3, y1, -0.24)], [0, 1, 0], soot);
  }
  return pos.length ? paintedGeometry(pos, nor, col) : null;
}

/** Everything that isn't a plain house, as one shape: the outline buildings (with their fronts), the bridges and tall
 * landmarks, and the chimneys (painted). */
function structureGeometry(polys: Poly[], bridges: CityHead["bridges"], landmarks: CityHead["landmarks"], chimneys: BufferGeometry | null, y: number): BufferGeometry | null {
  const parts: BufferGeometry[] = [];
  if (polys.length) parts.push(outlineGeometry(polys, y));
  if (bridges.length || landmarks.length) {
    const g = bridgesAndLandmarks(bridges, landmarks, y);
    parts.push(paintedGeometry(g.attributes.position.array, g.attributes.normal.array, g.attributes.color.array));
  }
  if (chimneys) parts.push(chimneys);
  return parts.length ? mergeGeometries(parts)! : null;
}

/** The buildings whose plan isn't a rectangle (factories, halls, blocks): their outlines extruded, flat-roofed. */
export function outlineGeometry(polys: Poly[], y: number): BufferGeometry {
  const pos: number[] = [], nor: number[] = [], wall: number[] = [], house: number[] = [];
  polys.forEach((p, i) => {
    const seed = hash01(i, 9), h = p.height, n = p.pts.length;
    const put = (x: number, py: number, z: number, nx: number, ny: number, nz: number, u: number, v: number, len: number, face: number) => {
      pos.push(x, py, z); nor.push(nx, ny, nz); wall.push(u, v, len, h); house.push(face, p.style | ROOF_FLAT, seed, 0);
    };
    for (let k = 0; k < n; k++) {
      const [e0, n0] = p.pts[k], [e1, n1] = p.pts[(k + 1) % n];
      const dx = e1 - e0, dz = -(n1 - n0), len = Math.hypot(dx, dz);
      if (len < 0.2) continue;
      const nx = -dz / len, nz = dx / len; // outward for a counter-clockwise (east, north) outline
      const a = [e0, y, -n0], b = [e1, y, -n1];
      const quad: [number[], number, number][] = [[a, -len / 2, 0], [b, len / 2, 0], [b, len / 2, h], [a, -len / 2, h]];
      for (const j of [0, 1, 2, 0, 2, 3]) {
        const [v, u, up] = quad[j];
        put(v[0], y + up, v[2], nx, 0, nz, u, up, len, 0);
      }
    }
    const flat = p.pts.map(([e, nn]) => new Vector2(e, nn));
    for (const tri of ShapeUtils.triangulateShape(flat, [])) {
      const [a, b, c] = tri;
      // Counter-clockwise in (east, north) is counter-clockwise seen from above.
      const area = (flat[b].x - flat[a].x) * (flat[c].y - flat[a].y) - (flat[c].x - flat[a].x) * (flat[b].y - flat[a].y);
      for (const k of area >= 0 ? [a, b, c] : [a, c, b]) put(flat[k].x, y + h, -flat[k].y, 0, 1, 0, flat[k].x, flat[k].y, 1, 8);
    }
  });
  const g = new BufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new Float32BufferAttribute(nor, 3));
  g.setAttribute("aWall", new Float32BufferAttribute(wall, 4));
  g.setAttribute("aHouse", new Float32BufferAttribute(house, 4));
  return g;
}

// ------------------------------------------------------------------------------------------------------------- ground

/** A level disc out to 34 km at height y, its rings close together near the mill (the ground, and the river). */
export function groundGeometry(y: number): BufferGeometry {
  const radii = [0, 25, 55, 90, 130, 180, 240, 330, 470, 650, 900, 1250, 1700, 2400, 3300, 4600, 6400, 9000, 13000, 20000, 34000];
  const seg = 144;
  const pos: number[] = [0, y, 0], index: number[] = [];
  for (let k = 1; k < radii.length; k++) for (let s = 0; s < seg; s++) {
    const a = (s / seg) * Math.PI * 2;
    pos.push(Math.cos(a) * radii[k], y, -Math.sin(a) * radii[k]);
  }
  for (let s = 0; s < seg; s++) index.push(0, 1 + s, 1 + ((s + 1) % seg));
  for (let k = 1; k < radii.length - 1; k++) {
    const a = 1 + (k - 1) * seg, b = 1 + k * seg;
    for (let s = 0; s < seg; s++) {
      const t = (s + 1) % seg;
      index.push(a + s, b + s, b + t, a + s, b + t, a + t);
    }
  }
  const g = new BufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new Float32BufferAttribute(pos.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
  g.setIndex(index);
  g.computeBoundingSphere();
  return g;
}

const GROUND_COLOUR = /* glsl */ `
  {
    vec2 en = vec2( vCityW.x, - vCityW.z );
    vec3 map = cityMap( en );
    float farness = cityFarness( en );
    if ( cityIsWater( map.r, farness ) ) discard; // the river's and the near ditches' pixels are the water's
    gDitch = map.r * farness;
    float px = max( fwidth( en.x ), fwidth( en.y ) );
    // Polder parcels: long narrow fields between their ditches, each its own green or straw.
    vec2 p = mat2( 0.94, -0.34, 0.34, 0.94 ) * en;
    // Their edges wander a few metres and fade into each other: ruled, they read as a seam where a view runs along one.
    p.x += ( cNoise( en / 11.0 ) - 0.5 ) * 7.0 + ( cNoise( en / 3.1 ) - 0.5 ) * 2.0;
    float row = floor( p.x / 34.0 ), across = smoothstep( 0.0, 0.14, p.x / 34.0 - row );
    float k = mix( cHash( vec2( row - 1.0, floor( p.y / 190.0 + cHash( vec2( row - 1.0, 7.0 ) ) ) ) ),
                   cHash( vec2( row, floor( p.y / 190.0 + cHash( vec2( row, 7.0 ) ) ) ) ), across );
    vec3 winter = mix( vec3( 0.07, 0.07, 0.027 ), vec3( 0.17, 0.125, 0.055 ), k );
    vec3 summer = mix( vec3( 0.045, 0.105, 0.018 ), vec3( 0.11, 0.16, 0.04 ), k );
    vec3 col = mix( winter, summer, uSeason );
    col *= 0.82 + 0.36 * mix( 0.5, cNoise( en * 0.9 ), clamp( 1.5 - px * 1.6, 0.0, 1.0 ) );
    col *= 0.86 + 0.28 * cNoise( en / 17.0 );
    // The winter field up close: tufts of straw among the green.
    float straw = smoothstep( 0.35, 0.65, cNoise( en / 2.6 ) * 0.6 + cNoise( en / 9.0 ) * 0.4 );
    col *= mix( vec3( 1.0 ), mix( vec3( 0.72, 0.76, 0.74 ), vec3( 1.34, 1.14, 0.92 ), straw ), ( 1.0 - uSeason ) * clamp( 1.6 - px * 0.8, 0.0, 1.0 ) );
    float built = clamp( map.g * 2.0, 0.0, 1.0 ), road = clamp( map.g * 2.0 - 1.0, 0.0, 1.0 );
    col = mix( col, vec3( 0.12, 0.105, 0.09 ) * ( 0.75 + 0.5 * cNoise( en / 5.0 ) ), built );
    col = mix( col, vec3( 0.052, 0.052, 0.056 ), road );
    // The blue channel holds both: woodland at full, and below that the shade at the foot of buildings and trees (the
    // sky they hide from the ground, build_city.py).
    float wood = smoothstep( 0.78, 0.98, map.b ), shade = clamp( map.b / 0.75, 0.0, 1.0 ) * ( 1.0 - wood );
    col = mix( col, mix( vec3( 0.05, 0.038, 0.024 ), vec3( 0.025, 0.06, 0.015 ), uSeason ) * ( 0.6 + 0.8 * cNoise( en / 6.0 ) ), wood );
    col *= 1.0 - 0.5 * shade;
    // Wet banks along the water, close by.
    col *= 1.0 - 0.55 * smoothstep( 0.03, 0.45, map.r ) * ( 1.0 - farness );
    diffuseColor.rgb = col * ( 1.0 - 0.35 * uWet );
  }`;

/** A far ditch, painted: peat water that mirrors the horizon's light at a grazing view. */
const GROUND_DITCH = /* glsl */ `
  {
    float cosV = clamp( normalize( cameraPosition - vCityW ).y, 0.0, 1.0 );
    float fres = 0.02 + 0.98 * pow( 1.0 - cosV, 5.0 );
    outgoingLight = mix( outgoingLight, mix( vec3( 0.03, 0.027, 0.02 ), uHazeColor * 0.8, fres ), gDitch );
  }
  #include <opaque_fragment>`;

// -------------------------------------------------------------------------------------------------------------- trees

/** Four bare winter trees (and their summer crowns) drawn once: two rows of four. */
function treeAtlas(summer: boolean): CanvasTexture {
  const S = 256, c = document.createElement("canvas");
  c.width = S * 4; c.height = S;
  const g = c.getContext("2d")!;
  for (let v = 0; v < 4; v++) {
    let n = 0;
    const rnd = () => hash01(n++, 100 + v);
    const x0 = v * S + S / 2;
    g.lineCap = "round";
    const branch = (x: number, y: number, ang: number, len: number, w: number, depth: number) => {
      const x1 = x + Math.sin(ang) * len, y1 = y - Math.cos(ang) * len;
      g.strokeStyle = depth > 4 ? "#3b322b" : depth > 2 ? "#4a4038" : "#574c42";
      g.lineWidth = w;
      g.beginPath(); g.moveTo(x, y); g.lineTo(x1, y1); g.stroke();
      if (summer && depth <= 3) {
        for (let k = 0; k < 7; k++) {
          g.fillStyle = ["#3c5a28", "#4a6a2e", "#587a34", "#33502a"][Math.floor(rnd() * 4)];
          g.beginPath(); g.arc(x1 + (rnd() - 0.5) * 30, y1 + (rnd() - 0.5) * 26, 5 + rnd() * 7, 0, Math.PI * 2); g.fill();
        }
      }
      if (depth <= 0) return;
      const kids = depth > 4 ? 3 : 2 + (rnd() < 0.5 ? 1 : 0);
      for (let k = 0; k < kids; k++) {
        const spread = (k - (kids - 1) / 2) * (0.55 + rnd() * 0.35) + (rnd() - 0.5) * 0.5;
        const a = Math.max(-1.45, Math.min(1.45, ang * 0.65 + spread));
        branch(x + (x1 - x) * (0.75 + 0.25 * rnd()), y + (y1 - y) * (0.75 + 0.25 * rnd()), a, len * (0.68 + rnd() * 0.14), Math.max(1.1, w * 0.6), depth - 1);
      }
    };
    g.save();
    g.beginPath(); g.rect(v * S, 0, S, S); g.clip();
    branch(x0, S, (rnd() - 0.5) * 0.15, S * (0.27 + 0.05 * rnd()), 11, 6);
    g.restore();
  }
  const t = new CanvasTexture(c);
  t.colorSpace = SRGBColorSpace;
  t.minFilter = LinearMipmapLinearFilter;
  t.magFilter = LinearFilter;
  t.anisotropy = 4;
  return t;
}

/** The trees within `radius` of the mill, as cards cut from `atlas`; `share` reuses another set's material. */
function treeMesh(trees: Trees, y: number, phone: boolean, atlas: Texture, radius = Infinity, share?: Material): Mesh {
  const g = new InstancedBufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute([-0.5, 0, 0, 0.5, 0, 0, 0.5, 1, 0, -0.5, 1, 0], 3));
  g.setAttribute("normal", new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  g.setAttribute("uv", new Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  const keep: number[] = [];
  for (let i = 0; i < trees.count; i++) {
    const d = Math.hypot(trees.e[i], trees.n[i]);
    if (d <= radius && (!phone || d < 700 || hash01(i, 21) < 0.5)) keep.push(i);
  }
  const at = new Float32Array(keep.length * 4);
  keep.forEach((i, k) => at.set([trees.e[i], y, -trees.n[i], trees.h[i]], k * 4));
  g.setAttribute("aTree", new InstancedBufferAttribute(at, 4));
  g.instanceCount = keep.length;
  const material = share ?? cityMaterial({
    key: "tree",
    pars: "attribute vec4 aTree; varying vec2 vTreeUv; varying float vTreeSeed;",
    normal: /* glsl */ `
      vec2 toEye = normalize( cameraPosition.xz - aTree.xz );
      // Lit like a round crown: up and a little towards the viewer, never a flat card.
      vec3 objectNormal = normalize( vec3( toEye.x * 0.55 + ( uv.x - 0.5 ) * toEye.y, 0.75, toEye.y * 0.55 - ( uv.x - 0.5 ) * toEye.x ) );`,
    vert: /* glsl */ `
      float seed = fract( sin( dot( aTree.xz, vec2( 12.9898, 78.233 ) ) ) * 43758.5453 );
      vec3 right = vec3( toEye.y, 0.0, - toEye.x );
      float th = max( aTree.w, 3.0 ) * 1.06, tw = th * ( 0.72 + 0.3 * seed );
      vec3 transformed = aTree.xyz + right * position.x * tw + vec3( 0.0, position.y * th, 0.0 );
      vTreeUv = vec2( ( floor( seed * 3.999 ) + uv.x ) / 4.0, uv.y );
      vTreeSeed = seed;`,
    uniforms: { tTrees: { value: atlas }, uWet: cityLook.wet },
    fragPars: "uniform sampler2D tTrees; uniform float uWet; varying vec2 vTreeUv; varying float vTreeSeed;",
    frag: [["#include <color_fragment>", /* glsl */ `
      {
        vec4 t = texture2D( tTrees, vTreeUv );
        // Thin branches fade out in the smaller mips: give their coverage back with distance.
        vec2 ts = vTreeUv * vec2( 1024.0, 256.0 );
        float mip = max( 0.0, 0.5 * log2( max( dot( dFdx( ts ), dFdx( ts ) ), dot( dFdy( ts ), dFdy( ts ) ) ) ) );
        diffuseColor.a = clamp( t.a * ( 1.0 + mip * 0.45 ), 0.0, 1.0 );
        diffuseColor.rgb = t.rgb / max( t.a, 0.02 ) * ( 0.75 + 0.5 * vTreeSeed );
        diffuseColor.rgb *= mix( 0.55, 1.0, smoothstep( 0.05, 0.75, vTreeUv.y ) ); // a crown shades its own foot
      }`]],
  }, { side: DoubleSide, alphaTest: 0.34, alphaToCoverage: true });
  const mesh = new Mesh(g, material);
  mesh.frustumCulled = false;
  return mesh;
}

// -------------------------------------------------------------------------------------------------------------- mills

const ROT = /* glsl */ `
  uniform float uHeading;
  vec3 millTurn( vec3 v ) { float c = cos( uHeading ), s = sin( uHeading ); return vec3( v.x * c + v.z * s, v.y, - v.x * s + v.z * c ); }`;

function tagged(g: BufferGeometry, name: string, values: number[]): BufferGeometry {
  const n = g.attributes.position.count, k = values.length;
  const a = new Float32Array(n * k);
  for (let i = 0; i < n; i++) a.set(values, i * k);
  g.setAttribute(name, new BufferAttribute(a, k));
  return g;
}

/** Thatch, boards and paint are never one flat tone: a grain fixed to the shape (it turns with a cap or a sail). */
const GRAIN: Pick<Patch, "fragPars" | "frag"> = {
  fragPars: `varying vec3 vObj; varying float vGrain; ${NOISE}`,
  frag: [["#include <color_fragment>", `#include <color_fragment>
    float grain = 0.7 + 0.6 * ( 0.6 * cNoise( vec2( vObj.x + vObj.z, vObj.y * 3.5 ) * 2.1 ) + 0.4 * cNoise( vec2( vObj.x - vObj.z, vObj.y ) * 0.55 ) );
    grain *= mix( 0.66, 1.0, smoothstep( -0.5, 3.5, vObj.y ) ); // the ground's shade at the foot
    diffuseColor.rgb *= mix( 1.0, grain, vGrain );`]],
};

/** Every mill as one mesh: aPart 0 the still body, 1 what turns to the wind, 2 the sails. `keep` leaves mills out
 * without changing how any other one turns. */
function millMesh(head: CityHead, y: number, keep: (m: CityHead["mills"][number]) => boolean = () => true): Mesh | null {
  const parts: BufferGeometry[] = [];
  const part = (g: BufferGeometry, at: number[], kind: number, hub: number[] = [0, 0], spin: number[] = [0, 0]) => {
    tagged(g, "aMill", at);
    tagged(g, "aPart", [kind]);
    tagged(g, "aHub", hub);
    tagged(g, "aSpin", spin);
    parts.push(g);
  };
  head.mills.forEach((m, i) => {
    if (!keep(m)) return;
    const shape = millShape(m);
    const at = [m.e, y, -m.n];
    if (shape.fixed) part(shape.fixed, at, 0);
    if (shape.turning) part(shape.turning, at, 1);
    // Standing, a miller leaves the sails square (+) or crossed (x); turning, each goes its own pace beside De Kat's.
    if (shape.hub) part(sails(shape.span, (m.sail ?? "dark") as MillSail), at, 2, [shape.hub.x, shape.hub.y],
      [0.82 + 0.36 * hash01(i, 31), hash01(i, 32) < 0.5 ? 0 : Math.PI / 4]);
  });
  if (!parts.length) return null;
  const mesh = new Mesh(mergeGeometries(parts)!, cityMaterial({
    key: "mills",
    pars: `attribute vec3 aMill; attribute float aPart; attribute vec2 aHub; attribute vec2 aSpin; uniform float uRotor;
      varying vec3 vObj; varying float vGrain; ${ROT}
      vec3 millSpin( vec3 v ) { float a = uRotor * aSpin.x + aSpin.y, c = cos( a ), s = sin( a ); return vec3( v.x, v.y * c - v.z * s, v.y * s + v.z * c ); }`,
    uniforms: { uHeading: heading, uRotor: rotor },
    normal: "vec3 objectNormal = aPart > 1.5 ? millTurn( millSpin( normal ) ) : aPart > 0.5 ? millTurn( normal ) : normal;",
    vert: `vec3 transformed = aMill + ( aPart > 1.5 ? millTurn( vec3( aHub, 0.0 ) + millSpin( position ) ) : aPart > 0.5 ? millTurn( position ) : position );
      vObj = position; vGrain = aPart > 1.5 ? 0.0 : 1.0;`,
    ...GRAIN,
  }, { vertexColors: true, side: DoubleSide }));
  mesh.frustumCulled = false;
  return mesh;
}

// -------------------------------------------------------------------------------------------------------------- river

/**
 * The model's river (part:water, a 224 m square) made to reach the horizon, in place: the same mesh and material, a
 * disc at the same level, its texture mapping the original's carried on (fitted from the square's own vertices, so the
 * ripples near the mill don't move). The water's shader leaves out what the city's maps call land (library-shader.ts).
 * `near` is the square's own box; restore() puts it back (a city that failed to load).
 */
export function reachHorizon(water: Object3D): { waterY: number; near: Box3; restore(): void } {
  water.updateWorldMatrix(true, true);
  const near = new Box3().setFromObject(water);
  const meshes: Mesh[] = [];
  water.traverse((o) => { if ((o as Mesh).isMesh) meshes.push(o as Mesh); });
  const before = meshes.map((m) => ({ m, geometry: m.geometry }));
  meshes.forEach((m, k) => {
    const old = m.geometry;
    const pos = old.attributes.position, uv = old.attributes.uv;
    const disc = groundGeometry(near.max.y);
    if (k > 0) disc.setIndex([]); // one disc is the whole river
    const p = disc.attributes.position;
    const v = new Vector3();
    if (uv) {
      const fit = fitUv(pos.count, (i) => { v.fromBufferAttribute(pos, i).applyMatrix4(m.matrixWorld); return [v.x, v.z, uv.getX(i), uv.getY(i)]; });
      const out = new Float32Array(p.count * 2);
      for (let i = 0; i < p.count; i++) out.set(fit(p.getX(i), p.getZ(i)), i * 2);
      disc.setAttribute("uv", new BufferAttribute(out, 2));
    }
    // World to the mesh's own frame (the shipped mesh is quantised: its node holds an offset and a scale).
    disc.applyMatrix4(new Matrix4().copy(m.matrixWorld).invert());
    disc.computeBoundingBox();
    disc.computeBoundingSphere();
    m.geometry = disc;
  });
  return { waterY: near.max.y, near, restore: () => { for (const b of before) b.m.geometry = b.geometry; } };
}

/** The affine map (x, z) -> (u, v) that a flat UV-mapped sheet was made with, by least squares over its vertices. */
export function fitUv(count: number, vertex: (i: number) => number[]): (x: number, z: number) => [number, number] {
  let mx = 0, mz = 0, mu = 0, mv = 0;
  for (let i = 0; i < count; i++) { const [x, z, u, v] = vertex(i); mx += x / count; mz += z / count; mu += u / count; mv += v / count; }
  let xx = 0, xz = 0, zz = 0, xu = 0, zu = 0, xv = 0, zv = 0;
  for (let i = 0; i < count; i++) {
    const [x, z, u, v] = vertex(i);
    const a = x - mx, b = z - mz;
    xx += a * a; xz += a * b; zz += b * b;
    xu += a * (u - mu); zu += b * (u - mu); xv += a * (v - mv); zv += b * (v - mv);
  }
  const det = xx * zz - xz * xz;
  if (!(det > 1e-6)) throw new Error("city: the water's vertices don't span a plane");
  const ux = (xu * zz - zu * xz) / det, uz = (zu * xx - xu * xz) / det;
  const vx = (xv * zz - zv * xz) / det, vz = (zv * xx - xv * xz) / det;
  return (x, z) => [mu + ux * (x - mx) + uz * (z - mz), mv + vx * (x - mx) + vz * (z - mz)];
}

// --------------------------------------------------------------------------------------------------------------- city

async function mapTexture(url: string): Promise<Texture> {
  const bytes = await fetchBytes(url);
  const bitmap = await createImageBitmap(new Blob([bytes], { type: "image/png" }), { imageOrientation: "flipY", premultiplyAlpha: "none", colorSpaceConversion: "none" });
  const t = new Texture(bitmap);
  t.flipY = false;
  t.colorSpace = NoColorSpace;
  t.minFilter = LinearMipmapLinearFilter;
  t.magFilter = LinearFilter;
  t.anisotropy = 8;
  t.needsUpdate = true;
  return t;
}

/**
 * The city's meshes, five draws: the ground (with its ditches), every house, the trees, the other mills, and the rest
 * (outline buildings, bridges, landmarks, chimneys). The water mirrors copies of what stands near, which only its
 * camera draws: a reflection from further off is a few pixels. A phone's copies keep to MIRROR_R and it draws chimneys
 * only there.
 */
export function cityMeshes(head: CityHead, data: { rects: Rects; polys: Poly[]; trees: Trees }, opts: { phone: boolean; waterY: number; atlas: Texture }): Group {
  const { rects, polys, trees } = data;
  const y = opts.waterY;
  const group = new Group();
  group.name = "city";
  const add = (mesh: Mesh, name: string, mirrored: boolean) => {
    mesh.name = name;
    if (mirrored) mesh.layers.enable(REFLECT_LAYER);
    group.add(mesh);
  };
  const mirrorOnly = (mesh: Mesh, name: string) => {
    mesh.name = name;
    mesh.layers.set(REFLECT_LAYER);
    group.add(mesh);
  };
  const solid = (geometry: BufferGeometry, material: Material) => {
    const mesh = new Mesh(geometry, material);
    mesh.frustumCulled = false;
    return mesh;
  };
  const close = (e: number, n: number, r: number) => Math.hypot(e, n) <= r;

  const ground = new Mesh(groundGeometry(y), cityMaterial({
    key: "ground",
    uniforms: { tCityNear: libraryCity.near, tCityFar: libraryCity.far, uCityHalf: libraryCity.half, uSeason: cityLook.season, uWet: cityLook.wet },
    fragPars: `${CITY_WATER_GLSL} uniform float uSeason; uniform float uWet; float gDitch = 0.0; ${NOISE}`,
    frag: [["#include <color_fragment>", GROUND_COLOUR], ["#include <opaque_fragment>", GROUND_DITCH]],
  }));
  ground.frustumCulled = false;
  ground.name = "city-ground";
  group.add(ground);

  const chunks = chunkRects(rects, opts.phone);
  const house = cityMaterial(housePatch("house", HOUSE_PARS, HOUSE_VERT, HOUSE_NORMAL));
  add(houseMesh(rects, [...chunks.inner, ...chunks.near, ...chunks.far], house, y), "city-houses", false);
  mirrorOnly(houseMesh(rects, opts.phone ? chunks.inner : [...chunks.inner, ...chunks.near], house, y), "city-mirror-houses");

  const woods = treeMesh(trees, y, opts.phone, opts.atlas);
  add(woods, "city-trees", !opts.phone);

  const mills = millMesh(head, y);
  if (mills) add(mills, "city-mills", !opts.phone);

  const structure = cityMaterial(housePatch(
    "structure", "attribute vec4 aWall; attribute vec4 aHouse; varying vec4 vWall; varying vec4 vHouse;",
    "#include <begin_vertex>\n vWall = aWall; vHouse = aHouse;",
  ));
  const chimneys = chimneyGeometry(rects, opts.phone ? chunks.inner : [...chunks.inner, ...chunks.near], y);
  const rest = structureGeometry(polys, head.bridges, head.landmarks, chimneys, y);
  if (rest) add(solid(rest, structure), "city-structures", !opts.phone);

  if (opts.phone) {
    mirrorOnly(treeMesh(trees, y, opts.phone, opts.atlas, MIRROR_R, woods.material as Material), "city-mirror-trees");
    const neighbours = millMesh(head, y, (m) => close(m.e, m.n, MIRROR_R * 1.5));
    if (neighbours) mirrorOnly(neighbours, "city-mirror-mills");
    const by = structureGeometry(
      polys.filter((p) => close(p.pts[0][0], p.pts[0][1], MIRROR_R)),
      head.bridges.filter((b) => b.pts.some(([e, n]) => close(e, n, MIRROR_R * 1.5))),
      head.landmarks.filter((l) => close(l.e, l.n, MIRROR_R)),
      chimneyGeometry(rects, chunks.inner, y), y,
    );
    if (by) mirrorOnly(solid(by, structure), "city-mirror-structures");
  }
  return group;
}

const instances = (group: Group, name: string): number => ((group.getObjectByName(name) as Mesh).geometry as InstancedBufferGeometry).instanceCount;

export interface City {
  readonly group: Group;
  readonly head: CityHead;
  readonly counts: { houses: number; outlines: number; trees: number; mills: number; draws: number };
  /** De Kat's cap yaw and sail angle (rad), so every mill faces and turns with the same wind. */
  wind(capYaw: number, sailAngle: number): void;
}

export async function loadCity(opts: { phone: boolean; waterY: number; season?: "summer" | "winter" }): Promise<City> {
  const head = await fetchJson<CityHead>("city/city.json");
  const [bytes, near, far] = await Promise.all([fetchBytes(head.bin.url), mapTexture(head.ground.near.url), mapTexture(head.ground.far.url)]);
  const { rects, polys, trees } = decodeCity(head, bytes);
  const summer = opts.season === "summer";
  cityLook.season.value = summer ? 1 : 0;

  // The river's material reads the same maps, so land and water are exact complements (no two surfaces in one place).
  libraryCity.near.value = near;
  libraryCity.far.value = far;
  libraryCity.half.value.set(head.ground.near.half, head.ground.far.half);
  libraryCity.on.value = 1;

  const group = cityMeshes(head, { rects, polys, trees }, { phone: opts.phone, waterY: opts.waterY, atlas: treeAtlas(summer) });

  return {
    group, head,
    counts: {
      houses: instances(group, "city-houses"), outlines: polys.length, trees: instances(group, "city-trees"), mills: head.mills.length,
      draws: group.children.filter((c) => c.layers.isEnabled(0)).length,
    },
    wind(capYaw: number, sailAngle: number) { heading.value = capYaw; rotor.value = sailAngle; },
  };
}
