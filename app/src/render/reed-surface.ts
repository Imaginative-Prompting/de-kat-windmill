// A square of exposed, obliquely cut Phragmites stems. Dimensions are estimates from
// the stage close-ups in IMG_2046. R/G are the tangent normal, B is height, A is cavity AO.
import { DataTexture, LinearFilter, LinearMipmapLinearFilter, RepeatWrapping } from "three";
import calibration from "./reed-calibration.json" with { type: "json" };

export const REED_TILE_M = 0.192;
let tile: DataTexture | undefined;
export function reedSurface(): DataTexture {
  if (tile) return tile;
  const size = 256,
    height = new Float32Array(size * size),
    cavity = new Float32Array(height.length);
  let seed = 2046;
  const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const index = (x: number, y: number) => (x & 255) + size * (y & 255);
  // Rows interlock. A stem has a concave bore, a lip and an exposed segment
  // tapering into the neighbouring ends, instead of a sinusoidal grain.
  for (let row = 0; row < 20; row++)
    for (let col = 0; col < 35; col++) {
      const x0 = ((col + 0.5 * (row % 2) + random() * 0.7) * size) / 35;
      const y0 = ((row + random() * 0.85) * size) / 20;
      const rx = 1.8 + random() * 3.0,
        ry = rx * (0.68 + random() * 0.45);
      const length = ry * (1.5 + random() * 4.5),
        lean = (random() - 0.5) * 0.55;
      const lift = 0.28 + random() * 0.72;
      for (let dy = -Math.ceil(ry); dy <= length + ry; dy++) {
        for (let dx = -Math.ceil(rx + Math.abs(lean * dy)); dx <= rx + Math.abs(lean * dy); dx++) {
          const lateral = (dx - lean * dy) / rx,
            radius = Math.hypot(lateral, dy / ry);
          const shaft = dy > 0 ? Math.sqrt(Math.max(0, 1 - lateral * lateral)) * Math.max(0, 1 - dy / length) : 0;
          const lip = Math.max(0, 1 - Math.abs(radius - 0.78) / 0.32);
          const wall = radius < 0.78 ? 0.22 : 1;
          const i = index(Math.round(x0) + dx, Math.round(y0) + dy);
          height[i] = Math.max(height[i], lift * Math.max(lip, shaft * wall));
          if (radius < 0.66) cavity[i] = Math.max(cavity[i], 1 - radius / 0.66);
        }
      }
    }
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const i = index(x, y),
        h = height[i];
      const nx = (height[index(x - 1, y)] - height[index(x + 1, y)]) * 1.8;
      const ny = (height[index(x, y - 1)] - height[index(x, y + 1)]) * 1.8;
      const length = Math.hypot(nx, ny, 1);
      data.set(
        [
          127.5 + (127.5 * nx) / length,
          127.5 + (127.5 * ny) / length,
          255 * h,
          255 * (0.68 + 0.32 * Math.sqrt(h)) * (1 - 0.38 * cavity[i]),
        ],
        i * 4,
      );
    }
  tile = new DataTexture(data, size, size);
  tile.name = "reed cut ends / normal-xy height ao";
  tile.wrapS = tile.wrapT = RepeatWrapping;
  tile.minFilter = LinearMipmapLinearFilter;
  tile.magFilter = LinearFilter;
  tile.generateMipmaps = true;
  tile.needsUpdate = true;
  return tile;
}

// The tower thatch's level and hue, from the photographs: linear gains on its reed albedo, the bare reed above and the
// netted band below. They live in reed-calibration.json, which the bake reads too (blender/bake/reed_calibration.py).
export type ReedGains = { bare: number[]; net: number[]; west: number[] };
const vec3 = (v: number[]) => `vec3(${v.map((x) => x.toFixed(4)).join(",")})`;

// The reed's four photo crops are stacked in one atlas (bound net, west bare, tan straw, north dry), each repeated by
// hand every few tenths of a metre. Two things keep that from reading as a grid of light seams across the water (the photo
// IMG_2066: an even, irregular mottle): the filter stays inside its own crop at whatever mip it reads, and once a pixel
// is wider than a few stems the repeat gives way to the crop's mean, mottled by noise that never repeats.
export const reedPars = `
  vec3 reedCrop(sampler2D atlas, float strip, vec3 mean, vec2 at, vec2 span, vec2 dx, vec2 dy, float far) {
    vec2 tile = fract(at/span), tx = dx/span, ty = dy/span;
    float edge = clamp(max(length(tx),length(ty)), 0.002, 0.5); // the filter's reach, in tiles: past it is another photo
    vec3 seen = textureGrad(atlas, vec2(tile.x,(strip+clamp(tile.y,edge,1.0-edge))*0.25), tx*vec2(1.0,0.25), ty*vec2(1.0,0.25)).rgb;
    return mix(seen, mean, far);
  }
  float reedHash(vec2 p) {
    vec3 q = fract(vec3(p.xyx)*0.1031);
    q += dot(q, q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
  }
  // Value noise about zero (+-0.5), closing on itself after around cells so the tower has no seam.
  float reedNoise(vec2 p, float around) {
    vec2 i = floor(p), f = fract(p);
    f = f*f*(3.0-2.0*f);
    float l = mod(i.x,around), r = mod(i.x+1.0,around);
    return mix(mix(reedHash(vec2(l,i.y)),reedHash(vec2(r,i.y)),f.x), mix(reedHash(vec2(l,i.y+1.0)),reedHash(vec2(r,i.y+1.0)),f.x), f.y)-0.5;
  }
`;

// The bands, weave and straw are laid by where the thatch STOOD (vLibRest), so they go with it when the exploded view
// lifts it away; only the near detail's fade asks where it is now (vWPos).
// Width and pitch estimated against the known skirt height at st-2046-thatch.
// Keep the area of subpixel strands as the camera pulls back.
export const reedFragmentWith = (tower: ReedGains) => `
#ifdef LIB_REED
  vec2 reedUv = vLibUv * (1.6 / 0.192);
  float net = 0.0, onBand = 0.0, warmFace = 0.0;
  #ifdef LIB_REED_TOWER
    // Cyclic physical coordinates on the octagon. Use derivatives of position
    // for angular gradients so the back seam takes the same mip as its neighbours.
    float turn = atan(vLibRest.z,vLibRest.x) / 6.2831853;
    vec2 radial = vLibRest.xz;
    vec2 angular = vec2(-radial.y, radial.x) / (6.2831853 * max(dot(radial,radial),0.01));
    vec2 dTurn = vec2(dot(angular,dFdx(radial)),dot(angular,dFdy(radial)));
    // On the revised mesh V runs monotonically around the bullnose. Its
    // lowest point and the inward tuck have different arc coordinates even
    // where they share the same world height.
    float layY = vLibRest.y;
    #ifdef LIB_REED_ROLL
      layY = vLibGrain.y;
    #endif
    reedUv = vec2(turn * 144.0, layY / 0.192);
    vec2 gradX = vec2(dTurn.x * 144.0, dFdx(reedUv.y));
    vec2 gradY = vec2(dTurn.y * 144.0, dFdy(reedUv.y));
    // The west doorway (2052 f549) has light straw showing behind open wire;
    // the N/NE flat (2046 f12) carries the visibly greener net fabric.
    warmFace = smoothstep(0.58,0.91,dot(normalize(radial),normalize(vec2(-0.96,-0.28))));
    float seam = 9.60 + 0.018*sin(turn*125.6637) + 0.008*sin(turn*263.8938);
    onBand = 1.0-smoothstep(seam-0.009,seam+0.009,vLibRest.y);
    #ifndef LIB_REED_ROLL
      onBand *= smoothstep(8.175,8.195,vLibRest.y);
    #endif
    vec2 netUv = vec2(turn * 2064.0 + 0.16*sin(vLibRest.y*4.0+turn*138.23),
                      (layY-8.18) / 0.0135 + 0.28*sin(turn*150.796));
    vec2 footprint = max(vec2(0.001),vec2(2064.0*(abs(dTurn.x)+abs(dTurn.y)), fwidth(netUv.y)));
    vec2 dist = abs(fract(netUv+0.5)-0.5);
    vec2 widths = vec2(0.085,0.075);
    vec2 threads = clamp((widths*0.5+footprint*0.5-dist)/footprint,0.0,1.0);
    threads = mix(threads,widths,smoothstep(vec2(0.3),vec2(0.95),footprint));
    net = onBand * (threads.x + threads.y*(1.0-threads.x));
  #else
    vec2 gradX = dFdx(reedUv), gradY = dFdy(reedUv);
  #endif
  // Exposed stems show more of their shaft than the tightly bound sheared
  // ends. A common local lean within each handful keeps their tips together.
  float bare = 1.0-onBand;
  float phi = 0.41*reedUv.x + 0.74*reedUv.y;
  float along = 1.0-0.62*bare;
  vec2 stemUv = vec2(reedUv.x+bare*(0.15*reedUv.y+0.085*sin(phi)),along*reedUv.y);
  mat2 stemChart = mat2(1.0+bare*0.035*cos(phi),0.0,bare*(0.15+0.063*cos(phi)),along);
  vec2 stemDx=stemChart*gradX, stemDy=stemChart*gradY;
  vec4 reed = textureGrad(tReedSurface,stemUv,stemDx,stemDy);
  float reedNear = 1.0-smoothstep(3.5,8.0,length(vWPos-cameraPosition));
  // Parallax over the exposed ends, max 3 mm normal relief. Use the camera
  // ray's movement in tile units via the screen-to-surface derivatives.
  vec3 eyeDir = normalize(vViewPosition);
  vec3 nView = normalize(cross(dFdx(-vViewPosition),dFdy(-vViewPosition)));
  vec3 sx = cross(dFdy(-vViewPosition),nView), sy = cross(nView,dFdx(-vViewPosition));
  float determinant = dot(dFdx(-vViewPosition),sx);
  vec2 slope = (gradX*dot(sx,eyeDir) + gradY*dot(sy,eyeDir)) / max(determinant,1e-7);
  float reedDepth = (reed.b-0.45)*0.003;
  #ifdef LIB_REED_ROLL
    // The net occupies the outer face; the reed bed sits 8 mm behind it on
    // the belly. Recess its photo and normal together on the same view ray.
    reedDepth -= 0.008 * onBand * (1.0-smoothstep(8.365,8.425,vLibRest.y));
  #endif
  vec2 offset = clamp(slope / max(0.32,abs(dot(nView,eyeDir))),vec2(-18.0),vec2(18.0)) * reedDepth*reedNear;
  if (reedNear > 0.001) reed = textureGrad(tReedSurface,stemUv+stemChart*offset,stemDx,stemDy);
  float reedStraw = 0.0; // how much of the netted band here is the dry straw by the west door, not green net
  // The green dyed net catches sky light above the dull cut ends.
  if (uReedPhotoReady > 0.5) {
    // Metric crops, unmirrored. Vertical source coordinates increase down the
    // photograph; the world coordinate increases up the dressed face.
    vec2 metres = (reedUv+offset)*vec2(0.192,-0.192);
    vec2 dx = gradX*vec2(0.192,-0.192), dy = gradY*vec2(0.192,-0.192);
    float pixel = sqrt(length(dx)*length(dy)); // metres of thatch to a pixel
    float far = smoothstep(0.010,0.030,pixel);
    // Apply the albedo calibration in linear light. Each median and contrast
    // was compared in the same source and rendered region on the stage.
    vec3 observed;
    if (onBand < 0.999) {
      vec3 west=reedCrop(tReedPhoto,1.0,vec3(0.097,0.064,0.050),metres,vec2(0.72,0.54),dx,dy,far);
      west=max(vec3(0.001),(west-vec3(0.095,0.060,0.047))*1.22+vec3(0.095,0.060,0.047))*vec3(2.12,1.97,1.64);
      observed=west;
      #ifndef LIB_REED_TOWER
        // Shaded, weathered cap reed. The dark blue painted panels below the
        // roll are outside this material's colour sample in st-2051-cap.
        observed *= vec3(0.41,0.47,0.60);
      #endif
      #ifdef LIB_REED_TOWER
        float north=smoothstep(0.52,0.91,dot(normalize(vLibRest.xz),normalize(vec2(-0.23,-0.97))));
        if(north>0.001) {
          // Adjacent dressed handfuls overlap in courses roughly 30 cm tall.
          // Shift the small photo repeat continuously along the direction of
          // lay so a distinctive tip does not repeat in a vertical column.
          vec2 lay=metres+vec2(0.12*metres.y+0.021*sin(11.0*metres.y+2.7*metres.x),
                               0.016*sin(7.6*metres.x+1.8*metres.y));
          vec3 dry=reedCrop(tReedPhoto,3.0,vec3(0.096,0.080,0.057),lay,vec2(0.36,0.14),dx,dy,far);
          dry=max(vec3(0.001),(dry-vec3(0.095,0.079,0.052))*1.20+vec3(0.095,0.079,0.052))*vec3(2.12,1.91,1.66);
          observed=mix(west,dry,north);
        }
      #endif
    } else { observed=vec3(0); }
    if(onBand>0.001){
      // The west door's lower straw is open wire. The upper wrap on the
      // same flat and the N/NE skirt have much denser green net fabric.
      float byDoor=warmFace*(1.0-smoothstep(0.05,0.68,vLibRest.z))*(1.0-smoothstep(8.82,9.32,vLibRest.y));
      float fray=1.0-smoothstep(8.28,8.48,vLibRest.y);
      float dryEnds=byDoor;
      reedStraw=dryEnds;
      vec3 bound=reedCrop(tReedPhoto,0.0,vec3(0.113,0.170,0.105),metres,vec2(0.58,0.46),dx,dy,far);
      bound=max(vec3(0.001),(bound-vec3(0.10,0.16,0.09))*1.13+vec3(0.10,0.16,0.09))*vec3(1.58,1.53,1.32);
      float westWrap=smoothstep(0.68,0.94,-normalize(vLibRest.xz).x);
      bound*=mix(vec3(1.0),${vec3(tower.west)},westWrap);
      if(dryEnds>0.001){
        vec3 tan=reedCrop(tReedPhoto,2.0,vec3(0.360,0.296,0.205),metres,vec2(0.48,0.24),dx,dy,far);
        tan=max(vec3(0.001),(tan-vec3(0.27,0.22,0.14))*1.35+vec3(0.27,0.22,0.14))*vec3(1.44,1.18,0.96)*(1.0+0.34*fray);
        bound=mix(bound,tan,dryEnds);
      }
      observed=mix(observed,bound,onBand);
    }
    if (far > 0.001) {
      // Stem ends, handfuls and patches, 5, 11 and 46 cm across (553, 251 and 60 round the tower's 27.6 m), each only
      // while a pixel can still resolve it.
      vec2 at = reedUv*0.192;
      float grain = reedNoise(vec2(at.x*(553.0/27.648),at.y/0.08)+41.0,553.0)*(1.0-smoothstep(0.018,0.034,pixel));
      float handful = reedNoise(vec2(at.x*(251.0/27.648),at.y/0.17),251.0)*(1.0-smoothstep(0.08,0.16,pixel));
      float patches = reedNoise(vec2(at.x*(60.0/27.648),at.y/0.55)+17.0,60.0)*(1.0-smoothstep(0.32,0.64,pixel));
      observed *= 1.0+far*(0.32*grain+0.27*handful+0.18*patches);
    }
    diffuseColor.rgb=observed;
  }
  diffuseColor.rgb *= mix(1.0,0.91+0.24*reed.b,reedNear);
  diffuseColor.rgb *= mix(1.0,0.89+0.32*reed.b,bare*reedNear);
  diffuseColor.rgb = mix(diffuseColor.rgb,vec3(0.080,0.140,0.090),net*mix(0.95,0.24,uReedPhotoReady));
  #ifdef LIB_REED_TOWER
    // (the straw under open wire is reed, not net: the net's colour correction would turn it maroon)
    diffuseColor.rgb *= mix(${vec3(tower.bare)},${vec3(tower.net)},onBand*(1.0-reedStraw));
  #endif
#endif`;
export const reedFragment = reedFragmentWith(calibration.tower);

export const reedNormals = `
#ifdef LIB_REED
  vec3 reedT = sx*stemDx.x + sy*stemDy.x, reedB = sx*stemDx.y + sy*stemDy.y;
  float reedInv = inversesqrt(max(1e-10,max(dot(reedT,reedT),dot(reedB,reedB))));
  vec2 reedXY = (reed.rg*2.0-1.0)*(0.50+0.18*reedNear)*(1.0-net);
  normal = normalize(normal + (reedT*reedXY.x + reedB*reedXY.y)*reedInv);
#endif`;
