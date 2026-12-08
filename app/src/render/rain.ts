// Rain (release 14): streaks in a box of air that travels with the eye, each falling along the wind. One instanced draw.
// A streak's place is a function of its seed and the clock alone, so a capture that holds the clock holds the rain.
// None falls inside the mill (the boxes the caller gives), so it is seen through a window and not in the room. Kept out of
// the water's mirror (no REFLECT_LAYER).

import { Box3, DoubleSide, Float32BufferAttribute, InstancedBufferAttribute, InstancedBufferGeometry, Mesh, NormalBlending, ShaderMaterial, Vector3 } from "three";
import { hash01 } from "./city-data.ts";

const SIZE = new Vector3(36, 24, 36);
const FALL = 8.5; // m/s, a raindrop's own speed
const ROOFS = 4;

export class Rain {
  readonly mesh: Mesh;
  private readonly uniforms = {
    uOffset: { value: new Vector3() },
    uVelocity: { value: new Vector3(0, -FALL, 0) },
    uColor: { value: new Vector3(0.5, 0.55, 0.62) },
    uAmount: { value: 0 },
    uBoxMin: { value: Array.from({ length: ROOFS }, () => new Vector3(1, 1, 1)) },
    uBoxMax: { value: Array.from({ length: ROOFS }, () => new Vector3()) },
  };

  constructor(count: number) {
    const g = new InstancedBufferGeometry();
    // A strip: x across the streak (−1, 1), y along it (0 the head, 1 the tail).
    g.setAttribute("position", new Float32BufferAttribute([-1, 0, 0, 1, 0, 0, 1, 1, 0, -1, 1, 0], 3));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    const seed = new Float32Array(count * 4);
    for (let i = 0; i < count; i++) seed.set([hash01(i, 61), hash01(i, 62), hash01(i, 63), hash01(i, 64)], i * 4);
    g.setAttribute("aSeed", new InstancedBufferAttribute(seed, 4));
    g.instanceCount = count;
    const material = new ShaderMaterial({
      uniforms: this.uniforms,
      vertexShader: /* glsl */ `
        attribute vec4 aSeed;
        uniform vec3 uOffset; uniform vec3 uVelocity; uniform float uAmount;
        uniform vec3 uBoxMin[ ${ROOFS} ]; uniform vec3 uBoxMax[ ${ROOFS} ];
        varying float vAlong; varying float vAcross; varying float vFade;
        void main() {
          vec3 size = vec3( ${SIZE.x.toFixed(1)}, ${SIZE.y.toFixed(1)}, ${SIZE.z.toFixed(1)} );
          // The drop's place in an endless rain, brought into the box round the eye.
          vec3 head = mod( aSeed.xyz * size + uOffset - cameraPosition + 0.5 * size, size ) - 0.5 * size + cameraPosition;
          vec3 along = - normalize( uVelocity );
          float len = 0.28 + 0.34 * aSeed.w;
          vec3 at = head + along * len * position.y;
          vec3 toEye = cameraPosition - at;
          float dist = length( toEye );
          vec3 side = normalize( cross( along, toEye ) );
          // At least about a pixel wide, thinner in light as it is widened.
          float width = max( 0.0022, dist * 0.00045 );
          at += side * position.x * width;
          vAlong = position.y;
          vAcross = position.x;
          vFade = smoothstep( 1.6, 3.5, dist ) * ( 1.0 - smoothstep( 12.0, 18.0, dist ) ) * min( 1.0, 0.0045 / width );
          gl_Position = projectionMatrix * viewMatrix * vec4( at, 1.0 );
          bool inside = false;
          for ( int i = 0; i < ${ROOFS}; i ++ ) inside = inside || ( all( greaterThan( head, uBoxMin[ i ] ) ) && all( lessThan( head, uBoxMax[ i ] ) ) );
          // Gone: under the water, inside the mill, or more drops than this rain has.
          if ( inside || head.y < -0.5 || fract( aSeed.w * 7.13 ) > uAmount ) gl_Position = vec4( 2.0, 2.0, 2.0, 1.0 );
        }`,
      fragmentShader: /* glsl */ `
        uniform vec3 uColor;
        varying float vAlong; varying float vAcross; varying float vFade;
        void main() {
          float a = vFade * 0.55 * ( 1.0 - vAcross * vAcross ) * smoothstep( 0.0, 0.2, vAlong ) * ( 1.0 - vAlong * 0.75 );
          gl_FragColor = vec4( uColor, a );
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
      transparent: true,
      depthWrite: false,
      blending: NormalBlending,
      side: DoubleSide,
      fog: false,
    });
    this.mesh = new Mesh(g, material);
    this.mesh.name = "rain";
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 5;
    this.mesh.visible = false;
  }

  /** Where no rain falls: up to four boxes (the mill's rooms), from their floors to their roofs. */
  shelter(boxes: Box3[]): void {
    for (let i = 0; i < ROOFS; i++) {
      const b = boxes[i];
      this.uniforms.uBoxMin.value[i].copy(b ? b.min : new Vector3(1, 1, 1));
      this.uniforms.uBoxMax.value[i].copy(b ? b.max : new Vector3());
    }
  }

  /** amount 0..1; light: the colour a drop catches (linear, the sky's). */
  set(amount: number, light: readonly number[]): void {
    this.uniforms.uAmount.value = amount;
    this.uniforms.uColor.value.set(light[0] * 1.5, light[1] * 1.5, light[2] * 1.5);
    this.mesh.visible = amount > 0;
  }

  private last = Number.NaN;

  /** The clock (s) and the wind it blows towards (m/s: east, north). The drops' travel is summed step by step, so a gust
   * slants them without moving them; a jump of the clock starts the sum again from the clock. */
  step(time: number, east: number, north: number): void {
    const v = this.uniforms.uVelocity.value.set(east * 0.55, -FALL, -north * 0.55);
    const dt = time - this.last;
    this.last = time;
    const o = this.uniforms.uOffset.value;
    if (!(dt >= 0 && dt < 0.5)) o.copy(v).multiplyScalar(time);
    else o.addScaledVector(v, dt);
    o.set(o.x % SIZE.x, o.y % SIZE.y, o.z % SIZE.z);
  }
}
