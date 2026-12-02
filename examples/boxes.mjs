// trimkit.wasm from Node, no Python: which of two boxes a query box overlaps.
// node examples/boxes.mjs build/docker/wasm/trimkit.wasm
import { readFileSync } from "node:fs";
import { WASI } from "node:wasi";

const wasi = new WASI({ version: "preview1" });
const { instance } = await WebAssembly.instantiate(readFileSync(process.argv[2]), wasi.getImportObject());
wasi.initialize(instance);
const trimkit = instance.exports;

// a float64 array in the module's memory: its bytes, and a descriptor of
// 7 uint32s [data, bytes, dtype 9 (float64) | ndim << 8, shape[4]]
function float64(values, shape) {
  const data = trimkit.trimkit_alloc(8 * values.length);
  const descriptor = trimkit.trimkit_alloc(28);
  new Float64Array(trimkit.memory.buffer, data, values.length).set(values);
  const words = [data, 8 * values.length, 9 | (shape.length << 8), ...shape, 0, 0, 0];
  new Uint32Array(trimkit.memory.buffer, descriptor, 7).set(words.slice(0, 7));
  return descriptor;
}

// the answer's descriptors, or the reason a call refused
function reply(status) {
  const answer = new Uint32Array(trimkit.memory.buffer, trimkit.trimkit_reply(), 7 * Math.max(status, 1));
  if (status < 0) {
    throw new Error(new TextDecoder().decode(new Uint8Array(trimkit.memory.buffer, answer[0], answer[1])));
  }
  return answer;
}

// two 2D boxes as (min x, min y, max x, max y), built into a tree once
const tree = reply(trimkit.trimkit_boxes_new(float64([0, 0, 1, 1, 2, 2, 3, 3], [2, 4])));
const handle = new Uint32Array(trimkit.memory.buffer, tree[0], 1)[0];
// every box the query touches: (n,) int64
const [hits, , , count] = reply(trimkit.trimkit_boxes_intersection(handle, float64([0.5, 0.5, 2.5, 2.5], [4])));
console.log(new BigInt64Array(trimkit.memory.buffer, hits, count));
trimkit.trimkit_drop(handle);
