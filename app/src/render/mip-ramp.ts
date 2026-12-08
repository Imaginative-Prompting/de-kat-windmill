// A sharper copy of a map already on screen comes in by its mip level, not at once: it is bound at the old copy's
// sharpness, then its minimum LOD falls to the full map's over the given time. (WebGL texture parameters are per
// context, and three.js never sets this one.) Used by the opening view as the app's maps arrive, and by the app as its
// own replace the opening's on loan.
import type { Texture, WebGLRenderer } from "three";

export function mipRamps(renderer: WebGLRenderer) {
  const ramps = new Map<Texture, { handle: WebGLTexture; level: number; elapsed: number; seconds: number }>();
  const set = (changes: Iterable<[WebGLTexture, number]>) => {
    const gl = renderer.getContext() as WebGL2RenderingContext;
    const before = gl.getParameter(gl.TEXTURE_BINDING_2D) as WebGLTexture | null;
    for (const [handle, lod] of changes) {
      gl.bindTexture(gl.TEXTURE_2D, handle);
      gl.texParameterf(gl.TEXTURE_2D, gl.TEXTURE_MIN_LOD, lod);
    }
    gl.bindTexture(gl.TEXTURE_2D, before); // as three.js left it
  };
  return {
    /** `sharper` (already uploaded) takes the place of a map `width` texels across. */
    add(sharper: Texture, width: number, seconds: number): void {
      const handle = (renderer.properties.get(sharper) as { __webglTexture?: WebGLTexture }).__webglTexture;
      const level = Math.log2((sharper.image as { width: number }).width / width);
      if (!handle || !(level > 0) || ramps.has(sharper)) return;
      ramps.set(sharper, { handle, level, elapsed: 0, seconds });
      set([[handle, level]]);
    },
    /** Once a frame, with the seconds since the last. A stall advances it by one 30 Hz step, so detail never jumps. */
    step(dt: number): void {
      if (!ramps.size) return;
      const changes: [WebGLTexture, number][] = [];
      for (const [texture, ramp] of ramps) {
        ramp.elapsed += Math.min(dt, 1 / 30);
        const t = Math.min(1, ramp.elapsed / ramp.seconds);
        changes.push([ramp.handle, ramp.level * (1 - t)]);
        if (t >= 1) ramps.delete(texture);
      }
      set(changes);
    },
    get busy(): boolean { return ramps.size > 0; },
  };
}
