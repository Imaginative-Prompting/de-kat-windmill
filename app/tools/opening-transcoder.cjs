const { readFileSync } = require("node:fs");
const { resolve, join } = require("node:path");
const Module = require("node:module");

async function transcoder(dist) {
  // The shipped Emscripten bundle also exports a CommonJS factory. Its .js lives in a type=module project.
  const source = resolve(dist,"basis/basis_transcoder.js");
  const loader = new Module(source);
  loader.filename = source;
  loader._compile(readFileSync(source,"utf8"),source);
  const basis = await loader.exports({wasmBinary:readFileSync(join(dist,"basis/basis_transcoder.wasm"))});
  basis.initializeBasis();
  return basis;
}

module.exports = { transcoder };
