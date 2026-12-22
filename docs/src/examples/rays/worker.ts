// examples/rays.ts in a worker, off the page's thread: a frame for each request, its pixels handed back
import { Vector3 } from "three";
import { render, setup } from "../../generated/rays.ts";

onmessage = ({ data: { width, height, seconds, eye } }) => {
  const pixels = new Uint8ClampedArray(4 * width * height);
  const stats = render(pixels, width, height, seconds, new Vector3(...eye));
  postMessage({ pixels, ...stats }, { transfer: [pixels.buffer] });
};
// ready once the example has loaded trimkit.wasm and built its shapes' BVHs
setup().then(() => postMessage("ready"));
