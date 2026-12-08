import { openPacket as openScene } from "../src/opening/scene.mjs";
import { projectedRadiance } from "./opening-radiance-material.mjs";
export { projectedRadiance };
export const openPacket = (canvas,bytes) => openScene(canvas,bytes,{projectedRadiance});
