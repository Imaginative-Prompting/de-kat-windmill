// Installed only in diagnostic WebKit pages. A separate fenced run drains prior work,
// then waits for each upload to complete. Its timings are kept out of the release clock.
export function observeUploads(fenced) {
  const names = ["bufferData", "bufferSubData", "texImage2D", "texImage3D", "texSubImage2D", "texSubImage3D",
    "compressedTexImage2D", "compressedTexImage3D", "compressedTexSubImage2D", "compressedTexSubImage3D",
    "texStorage2D", "texStorage3D", "generateMipmap"];
  const events = [];
  const proto = WebGL2RenderingContext.prototype;
  for (const name of names) {
    const original = proto[name];
    if (!original) continue;
    proto[name] = function (...args) {
      if (window.__millOpening || !this.canvas.classList?.contains("opening-view")) return original.apply(this, args);
      if (fenced) this.finish();
      const start = performance.now();
      const result = original.apply(this, args);
      const submit = performance.now();
      if (fenced) this.finish();
      events.push({ name, start, submit, end: performance.now() });
      return result;
    };
  }
  window.__openingUploadEvents = events;
}
