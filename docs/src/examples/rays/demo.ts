// The rays page's canvas: examples/rays.ts's `render` in a worker for every frame, the camera orbiting as it is
// dragged
const [WIDTH, HEIGHT] = [640, 360];
export interface Stats {
  ms: number;
  rays: number;
  hits: number;
}

export async function mount(canvas: HTMLCanvasElement, report: (stats: Stats) => void) {
  const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  await new Promise((ready, failed) => ((worker.onmessage = ready), (worker.onerror = (e) => failed(e.message))));
  let azimuth = 0,
    from: number | undefined,
    paused = false;
  canvas.addEventListener("pointerdown", (e) => ((from = e.clientX), canvas.setPointerCapture(e.pointerId)));
  canvas.addEventListener(
    "pointermove",
    (e) => from !== undefined && ((azimuth -= (e.clientX - from) / 150), (from = e.clientX)),
  );
  canvas.addEventListener("pointerup", () => (from = undefined));
  ((canvas.width = WIDTH), (canvas.height = HEIGHT));
  const context = canvas.getContext("2d")!,
    born = performance.now();
  // ask for a frame where the shapes are now, draw it when it comes, and ask again on the next animation frame
  const ask = () => {
    if (paused) return void requestAnimationFrame(ask);
    const eye = [7.5 * Math.sin(azimuth), -7.5 * Math.cos(azimuth), 6];
    worker.postMessage({ width: WIDTH, height: HEIGHT, seconds: 1 + (performance.now() - born) / 1000, eye });
  };
  worker.onmessage = ({ data: { pixels, ms, hits } }) => {
    context.putImageData(new ImageData(pixels, WIDTH, HEIGHT), 0, 0);
    report({ ms, rays: WIDTH * HEIGHT, hits });
    requestAnimationFrame(ask);
  };
  ask();
  return (pause: boolean) => void (paused = pause);
}
