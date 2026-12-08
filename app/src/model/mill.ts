// The mill as the app sees it: the scene graph plus its `part:` and `anchor:` nodes, from the GLB or the stand-in.
// GLTFLoader strips ':' from node names (PropertyBinding.sanitizeNodeName) and keeps the original in userData.name, so
// names are always read from userData.name first.

import { Box3, Group, Object3D, Vector3 } from "three";
import { indexMill, type Mill } from "./mill-index.ts";
export * from "./mill-index.ts";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { buildStandin } from "./standin.ts";
import { LoadError, fetchBytes, fetchJson, mb } from "./fetch.ts";
import type { FetchProgress } from "./fetch.ts";

export function standinMill(): Mill {
  return indexMill(buildStandin(), "standin");
}

export interface LoadHooks {
  onProgress?: (p: FetchProgress) => void;
  onRetry?: (err: LoadError) => void;
}

/** Loads a GLB (retried, with progress). Rejects with a LoadError that names the URL and why. */
export async function loadGlbMill(url: string, hooks: LoadHooks = {}): Promise<Mill> {
  const loader = new GLTFLoader();
  loader.setMeshoptDecoder(MeshoptDecoder);
  const bytes = await fetchBytes(url, { onProgress: hooks.onProgress, onRetry: hooks.onRetry });
  let sha256: string | undefined;
  try {
    const d = await crypto.subtle.digest("SHA-256", bytes);
    sha256 = [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
  } catch { /* no subtle crypto (an insecure origin): the tracks get fitted at load */ }
  let gltf;
  try {
    gltf = await loader.parseAsync(bytes, "");
  } catch (e) {
    throw new LoadError(url, 1, 1, 200, `downloaded ${mb(bytes.byteLength)} but couldn't read it as glTF: ${e instanceof Error ? e.message : String(e)}`);
  }
  const root = new Group();
  root.name = "mill-glb";
  root.add(gltf.scene);
  return { ...indexMill(root, "glb", url), sha256 };
}

/**
 * The model to show: `?model=standin` forces the stand-in, `?model=<file>.glb` picks a file; otherwise mill-grey.glb if
 * the asset step copied one in (it lists them in models/index.json), else the stand-in.
 */
export async function loadMill(hooks: LoadHooks = {}): Promise<Mill> {
  const want = new URLSearchParams(location.search).get("model");
  if (want === "standin") return standinMill();
  const file = want ? want.replace(/[^a-z0-9._-]/gi, "") : "mill-grey.glb";
  // The list of models: if it can't be read after retries, that's a load failure too (never a silent stand-in).
  const index = await fetchJson<{ models?: string[] }>("models/index.json", { onRetry: hooks.onRetry });
  if (!(index.models ?? []).includes(file)) {
    const m = standinMill();
    m.report.unshift(`no models/${file}: using the stand-in`);
    return m;
  }
  return loadGlbMill(`models/${file}`, hooks);
}

/** Which runner pair is open and which is in the Red Room: the runner frames' `room` extra, else north open. */
export function runnerRooms(mill: Mill): { open: "n" | "s"; red: "n" | "s" } {
  const n = mill.parts.get("runner-frame-n")?.userData?.room, s = mill.parts.get("runner-frame-s")?.userData?.room;
  if (n === "red-room" || s === "open") return { open: "s", red: "n" };
  return { open: "n", red: "s" };
}

export function worldPos(o: Object3D, out = new Vector3()): Vector3 {
  return o.getWorldPosition(out);
}

export function bounds(o: Object3D): Box3 {
  return new Box3().setFromObject(o);
}
