// The grey mill's materials: plain greys by kind, so wood, iron, stone and thatch read apart without colour.
import { DoubleSide, MeshStandardMaterial } from "three";
import { withWhiteBalance } from "./white-balance.ts";

// Drawn in the scene, so they take the eye's white balance (white-balance.ts) like everything else.
const mat = (color: number, roughness: number, metalness = 0, extra: Partial<MeshStandardMaterial> = {}) =>
  withWhiteBalance(Object.assign(new MeshStandardMaterial({ color, roughness, metalness }), extra));

export const M = {
  timber: mat(0xb9b4ac, 0.85),
  timberDark: mat(0x8d8881, 0.85),
  cog: mat(0xd2cdc4, 0.8),
  iron: mat(0x5d6064, 0.55, 0.6),
  stone: mat(0x9a9a98, 0.95),
  stoneDark: mat(0x7d7d7b, 0.95),
  thatch: mat(0x9f978a, 1.0, 0, { side: DoubleSide }),
  boards: mat(0x8f938f, 0.9, 0, { side: DoubleSide }),
  floor: mat(0xa8a39b, 0.9, 0, { side: DoubleSide }),
  roof: mat(0x8a8580, 0.9, 0, { side: DoubleSide }),
  ground: mat(0x9aa196, 1.0),
  water: mat(0x6f7f8a, 0.25, 0.1),
  cloth: mat(0xc9c3b8, 0.95, 0, { side: DoubleSide, transparent: true, opacity: 0.55, depthWrite: false }),
  glass: mat(0xcfd8dc, 0.1, 0, { transparent: true, opacity: 0.18, depthWrite: false, side: DoubleSide }),
  rail: mat(0xd8d8d8, 0.8),
};
