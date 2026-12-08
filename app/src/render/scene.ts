// Renderer, scene, light. WebGL (not WebGPU) for now: three's WebGLRenderer is the proven path on iPhone Safari, and the
// headless WebKit and Chrome for Testing our checks run in render it the same way the phone does. WebGPU comes back on the
// table for phase 4-6 (dust and grinding on the GPU), once it's measured on a phone.

import {
  Color, DirectionalLight, Fog, HemisphereLight, NeutralToneMapping, PerspectiveCamera, PMREMGenerator, Scene, SRGBColorSpace,
  WebGLRenderer,
} from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

export interface View {
  renderer: WebGLRenderer;
  scene: Scene;
  camera: PerspectiveCamera;
  sun: DirectionalLight;
  hemi: HemisphereLight;
  resize(): void;
}

export function createView(canvas: HTMLCanvasElement, roomEnvironment = true): View {
  const renderer = new WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = NeutralToneMapping;
  renderer.toneMappingExposure = 1.05;
  const scene = new Scene();
  const sky = new Color(0xc9d2d8);
  scene.background = sky;
  scene.fog = new Fog(sky, 120, 420);
  if (roomEnvironment) {
    const pmrem = new PMREMGenerator(renderer);
    const room = new RoomEnvironment();
    scene.environment = pmrem.fromScene(room, 0.04).texture;
    scene.environmentIntensity = 0.55;
    room.dispose();
    pmrem.dispose();
  }
  const hemi = new HemisphereLight(0xeef3f7, 0x8a8a80, 1.1);
  scene.add(hemi);
  const sun = new DirectionalLight(0xfff4e6, 1.6);
  sun.position.set(-40, 60, 30);
  scene.add(sun);
  const camera = new PerspectiveCamera(60, 1, 0.05, 500);
  const resize = () => {
    const w = canvas.clientWidth || window.innerWidth;
    const h = canvas.clientHeight || window.innerHeight;
    // At most 2 px per point (a phone's 3x costs more than it shows); ?dpr=n (1–4) overrides it for the film's 4K captures.
    const dprAsk = Number(new URLSearchParams(location.search).get("dpr"));
    renderer.setPixelRatio(dprAsk >= 1 && dprAsk <= 4 ? dprAsk : Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(1, h);
    camera.updateProjectionMatrix();
  };
  resize();
  return { renderer, scene, camera, sun, hemi, resize };
}
