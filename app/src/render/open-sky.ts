// The sky for every choice but "Filmed" (release 14): the clear sky from atmosphere.ts's table, a cloud layer from one
// small noise texture, the sun's disc, the moon with its phase, stars, and the weather's deck and fog. One draw, a few
// texture reads, no ray marching. Tone-mapped like everything else on screen; into the water's mirror and the
// environment map it goes as light. Nothing here is random from frame to frame: stars and clouds hold still unless the
// clouds' drift (uDrift) moves.

import {
  BackSide, ClampToEdgeWrapping, DataTexture, DataUtils, HalfFloatType, LinearFilter, LinearMipmapLinearFilter, Mesh,
  PMREMGenerator, RGBAFormat, RepeatWrapping, Scene, ShaderMaterial, SphereGeometry, UnsignedByteType, Vector2, Vector3,
} from "three";
import type { PerspectiveCamera, WebGLRenderTarget, WebGLRenderer } from "three";
import { SKY_H, SKY_W } from "./atmosphere.ts";
import { cloudNoise, NOISE_SIZE } from "./cloud-noise.ts";
import type { Look } from "./look.ts";
import { fitDome } from "./sky.ts";
import { whiteBalance } from "./white-balance.ts";

const VERTEX = /* glsl */ `
  varying vec3 vDir;
  void main() {
    vDir = position;
    gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
  }`;

const FRAGMENT = /* glsl */ `
  uniform sampler2D tSky; uniform sampler2D tNoise;
  uniform vec3 uSunDir, uMoonDir, uDisc, uCloudLit, uCloudShade, uDeckTop, uDeckLow, uNightSky, uGlow, uHorizon, uGround, uWhiteBalance;
  uniform float uCover, uDeck, uDark, uFog, uStars, uGain, uFlash, uEnv;
  uniform vec2 uDrift;
  varying vec3 vDir;

  float skyHash( vec3 p ) { p = fract( p * 0.3183099 + vec3( 0.71, 0.113, 0.419 ) ); p *= 17.0; return fract( p.x * p.y * p.z * ( p.x + p.y + p.z ) ); }

  vec3 clearSky( vec3 d ) {
    float el = asin( clamp( d.y, -1.0, 1.0 ) );
    float t = sign( el ) * sqrt( min( 1.0, abs( el ) / 1.5707963 ) );
    float a = acos( clamp( dot( normalize( d.xz + vec2( 1e-5, 0.0 ) ), normalize( uSunDir.xz + vec2( 1e-5, 0.0 ) ) ), -1.0, 1.0 ) );
    vec2 uv = vec2( sqrt( a / 3.14159265 ), t * 0.5 + 0.5 );
    uv = ( uv * ( vec2( ${SKY_W}.0, ${SKY_H}.0 ) - 1.0 ) + 0.5 ) / vec2( ${SKY_W}.0, ${SKY_H}.0 );
    return texture2D( tSky, uv ).rgb;
  }

  float cloudField( vec2 q ) { return texture2D( tNoise, q * 0.42 ).r * 0.7 + texture2D( tNoise, q * 1.55 + vec2( 0.37, 0.11 ) ).g * 0.3; }

  void main() {
    vec3 d = normalize( vDir );
    float h = max( d.y, 0.0 );
    vec3 col = clearSky( vec3( d.x, h, d.z ) );
    col += uNightSky * ( 1.0 + 0.9 * ( 1.0 - h ) ) + uGlow * pow( 1.0 - h, 7.0 );
    float night = uStars * ( 1.0 - uEnv );
    float sunAngle = acos( clamp( dot( d, uSunDir ), -1.0, 1.0 ) );

    // Stars: one to a cell of the directions, a few cells lit.
    if ( night > 0.0 ) {
      vec3 s = d * 250.0, cell = floor( s );
      float pick = skyHash( cell );
      if ( pick > 0.988 ) {
        vec3 at = cell + 0.25 + 0.5 * vec3( skyHash( cell + 1.3 ), skyHash( cell + 2.1 ), skyHash( cell + 4.7 ) );
        float bright = ( pick - 0.988 ) / 0.012;
        col += vec3( 0.85, 0.9, 1.0 ) * night * smoothstep( 0.42, 0.05, length( s - at ) ) * ( 0.12 + 1.3 * bright * bright * bright ) * smoothstep( 0.02, 0.22, h );
      }
    }
    // The moon, drawn twice its true size so a phone can show its phase.
    if ( uEnv < 0.5 && dot( d, uMoonDir ) > 0.999 && uMoonDir.y > -0.02 ) {
      vec3 u = normalize( cross( uMoonDir, vec3( 0.0, 1.0, 0.0 ) ) ), v = cross( u, uMoonDir );
      vec2 m = vec2( dot( d, u ), dot( d, v ) ) / 0.0092;
      float r2 = dot( m, m );
      if ( r2 < 1.0 ) {
        vec3 n = u * m.x + v * m.y - uMoonDir * sqrt( 1.0 - r2 );
        float lit = smoothstep( -0.04, 0.22, dot( n, uSunDir ) );
        float seas = 1.0 - 0.28 * smoothstep( 0.45, 0.75, texture2D( tNoise, m * 0.17 + 0.5 ).r );
        vec3 moon = vec3( 0.95, 0.96, 1.0 ) * ( 0.012 + 0.9 * lit * seas );
        float day = clamp( dot( col, vec3( 0.333 ) ) * 3.0, 0.0, 1.0 );
        col = mix( col, mix( moon, col + moon * 0.35, day ), smoothstep( 1.0, 0.86, r2 ) );
      }
    }
    // The sun and its near glow.
    if ( uEnv < 0.5 ) col += uDisc * ( ( 1.0 - smoothstep( 0.0048, 0.0062, sunAngle ) ) + 0.012 * exp( - sunAngle * 22.0 ) );

    // The cloud layer: a flat sheet overhead, its field thresholded by how much of the sky it covers; its sunward edges lit.
    vec2 q = d.xz / ( h + 0.09 ) * 0.17 + uDrift;
    float n = cloudField( q ), toSun = cloudField( q + normalize( uSunDir.xz + vec2( 1e-5, 0.0 ) ) * 0.05 );
    float edge = 1.0 - uCover;
    float dens = smoothstep( edge - 0.06, edge + 0.2, n ) * smoothstep( 0.0, 0.06, h );
    float lit = clamp( 0.55 + ( n - toSun ) * 3.2 - dens * 0.35, 0.0, 1.0 );
    vec3 cloud = mix( uCloudShade, uCloudLit, lit ) + uDisc * 0.006 * pow( max( dot( d, uSunDir ), 0.0 ), 14.0 ) * ( 1.0 - dens );
    vec3 deck = mix( uDeckLow, uDeckTop, smoothstep( 0.0, 0.55, h ) ) * ( 1.0 + ( n - 0.5 ) * ( 0.2 + 0.55 * uDark ) );
    cloud = mix( cloud, deck, uDeck );
    col = mix( col, cloud, mix( dens * 0.94, 1.0, uDeck ) ); // under a full deck none of the sky behind shows

    // Lightning inside the deck.
    col += vec3( 0.62, 0.7, 0.9 ) * uFlash * ( 0.08 + 0.9 * smoothstep( 0.35, 0.9, texture2D( tNoise, q * 0.2 + vec2( uFlash * 0.07, 0.3 ) ).r ) ) * smoothstep( 0.0, 0.2, h );

    // The air: the horizon is what the haze over the land fades to, and fog takes the dome nearly up to the zenith.
    col = mix( col, uHorizon, clamp( exp( - h * 34.0 ) * 0.9 + uFog * ( 1.0 - 0.4 * smoothstep( 0.05, 0.75, h ) ), 0.0, 1.0 ) );
    if ( d.y < 0.0 ) col = mix( uHorizon, mix( uHorizon * 0.7, uGround, uEnv ), smoothstep( 0.0, -0.08 - 0.22 * ( 1.0 - uEnv ), d.y ) );

    col *= uWhiteBalance;
    // Seen from a room (uGain > 1): brighter, easing into a ceiling so a window never clips flat (sky.ts's rule).
    if ( uGain > 1.0 ) {
      vec3 room = max( vec3( 0.92 ) - col, vec3( 1e-4 ) );
      col += room * ( 1.0 - exp( - col * ( uGain - 1.0 ) / room ) );
    }
    gl_FragColor = vec4( col, 1.0 );
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;

export class OpenSky {
  readonly mesh: Mesh;
  /** As the filmed sky's (sky.ts, fitDome). */
  grow = 1;
  /** Lightning, 0..1 (main.ts, from the clock). */
  readonly flash = { value: 0 };
  /** The clouds' drift (noise units): the caller moves it with the wind. */
  readonly drift = { value: new Vector2() };
  private readonly table = new Uint16Array(SKY_W * SKY_H * 4);
  private readonly tableTexture: DataTexture;
  private readonly material: ShaderMaterial;
  private envTarget: WebGLRenderTarget | null = null;
  private pmrem: PMREMGenerator | null = null;
  private readonly envScene = new Scene();
  private readonly env = { value: 0 };

  constructor(gain: { value: number }) {
    this.tableTexture = new DataTexture(this.table, SKY_W, SKY_H, RGBAFormat, HalfFloatType);
    this.tableTexture.minFilter = this.tableTexture.magFilter = LinearFilter;
    this.tableTexture.wrapS = this.tableTexture.wrapT = ClampToEdgeWrapping;
    const noise = new DataTexture(cloudNoise(), NOISE_SIZE, NOISE_SIZE, RGBAFormat, UnsignedByteType);
    noise.wrapS = noise.wrapT = RepeatWrapping;
    noise.magFilter = LinearFilter;
    noise.minFilter = LinearMipmapLinearFilter;
    noise.generateMipmaps = true;
    noise.anisotropy = 4;
    noise.needsUpdate = true;
    const v = () => ({ value: new Vector3() }), f = () => ({ value: 0 });
    this.material = new ShaderMaterial({
      uniforms: {
        tSky: { value: this.tableTexture }, tNoise: { value: noise },
        uSunDir: v(), uMoonDir: v(), uDisc: v(), uCloudLit: v(), uCloudShade: v(), uDeckTop: v(), uDeckLow: v(), uNightSky: v(), uGlow: v(),
        uHorizon: v(), uGround: v(), uWhiteBalance: whiteBalance,
        uCover: f(), uDeck: f(), uDark: f(), uFog: f(), uStars: f(), uGain: gain, uFlash: this.flash, uEnv: this.env, uDrift: this.drift,
      },
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      side: BackSide,
      depthWrite: false,
      fog: false,
    });
    this.mesh = new Mesh(new SphereGeometry(400, 48, 24), this.material);
    this.mesh.name = "sky-open";
    this.mesh.renderOrder = -1;
    this.mesh.frustumCulled = false;
    this.mesh.visible = false;
    const round = new Mesh(new SphereGeometry(10, 48, 24), this.material);
    round.frustumCulled = false;
    this.envScene.add(round);
  }

  set(look: Look): void {
    const t = look.table;
    for (let i = 0; i < SKY_W * SKY_H; i++) {
      for (let k = 0; k < 3; k++) this.table[i * 4 + k] = DataUtils.toHalfFloat(Math.min(60000, t[i * 3 + k]));
      this.table[i * 4 + 3] = DataUtils.toHalfFloat(1);
    }
    this.tableTexture.needsUpdate = true;
    const u = this.material.uniforms;
    const put = (name: string, c: readonly number[]) => (u[name].value as Vector3).set(c[0], c[1], c[2]);
    put("uSunDir", look.sunDir); put("uMoonDir", look.moonDir); put("uDisc", look.discColor);
    put("uCloudLit", look.cloudLit); put("uCloudShade", look.cloudShade); put("uDeckTop", look.deckTop); put("uDeckLow", look.deckLow);
    put("uNightSky", look.nightSky); put("uGlow", look.glow); put("uHorizon", look.horizon);
    // The land under the environment map: a winter field in that light.
    put("uGround", [look.ambient[0] * 0.03, look.ambient[1] * 0.027, look.ambient[2] * 0.017]);
    u.uCover.value = look.weather.cover;
    u.uDeck.value = look.deck;
    u.uDark.value = look.weather.dark;
    u.uFog.value = look.weather.fog;
    u.uStars.value = look.stars;
  }

  /** This sky as the scene's image light. Call after set(); the texture stays good until the next call. */
  environment(renderer: WebGLRenderer) {
    this.pmrem ??= new PMREMGenerator(renderer);
    const previous = this.envTarget;
    const balance = whiteBalance.value.clone(), gain = this.material.uniforms.uGain;
    const held = gain.value as number;
    this.env.value = 1;
    whiteBalance.value.set(1, 1, 1); // the materials take the balance themselves
    gain.value = 1;
    this.envTarget = this.pmrem.fromScene(this.envScene, 0, 0.5, 40);
    this.env.value = 0;
    whiteBalance.value.copy(balance);
    gain.value = held;
    previous?.dispose();
    return this.envTarget.texture;
  }

  follow(camera: PerspectiveCamera): void {
    fitDome(this.mesh, camera, 400, this.grow);
  }
}
