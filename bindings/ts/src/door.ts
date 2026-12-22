// trimkit.wasm's C door (src/door.cpp), and the conversions between the
// arrays a TypeScript caller has and the ones the door reads: what every
// function of index.ts and exchange.ts calls.

/** Points, flat: each point's coordinates in a row, as three.js's `BufferAttribute.array` holds them. */
export type Coordinates = Float64Array | Float32Array | ArrayLike<number>;
/** Indices, flat, as three.js's `BufferGeometry.index.array` holds them. */
export type Indices = Uint32Array | Uint16Array | Int32Array | ArrayLike<number>;
/**
 * 4x4 matrices, column-major as three.js's `Matrix4.elements` and nalgebra hold them: 16 numbers
 * each, flat, as `InstancedMesh.instanceMatrix.array` is, or three.js Matrix4s.
 */
export type Matrices = ArrayLike<number> | ArrayLike<{ readonly elements: ArrayLike<number> }>;

/** A triangle mesh: its vertices, and three of their indices for each face. */
export interface Mesh {
  vertices: Coordinates;
  faces: Indices;
}

/** Where each instance of a query is: `index[i]` is the mesh instance i places, by matrix i. */
export interface Instances {
  matrices: Matrices;
  index: Indices;
}

/** Why a call failed, said as the Python package says it. */
export class TrimkitError extends Error {
  /** What kind of failure: an argument refused, memory exhausted, or anything else. */
  readonly kind: "InvalidArgument" | "OutOfMemory" | "Failed";
  constructor(status: number, message: string) {
    super(message);
    this.name = "TrimkitError";
    this.kind = status === -1 ? "InvalidArgument" : status === -2 ? "OutOfMemory" : "Failed";
  }
}

// an array as the door reads one: its bytes, shape and dtype, by the door's number
export interface DoorArray {
  bytes: ArrayBufferView;
  shape: number[];
  dtype: number;
}
// an answer's array, copied out of the module's memory
export interface Answer {
  bytes: ArrayBuffer;
  shape: number[];
  dtype: number;
}
type Argument = DoorArray | DoorArray[] | number | null | undefined;

export const INT8 = 0,
  UINT8 = 1,
  INT16 = 2,
  UINT16 = 3,
  INT32 = 4,
  UINT32 = 5,
  FLOAT32 = 6;
const INT64 = 7,
  FLOAT64 = 9;
export const BOOL = 10;

export const array = (bytes: ArrayBufferView, shape: number[], dtype: number): DoorArray => ({ bytes, shape, dtype });

export const float64 = (values: Coordinates, columns: number): DoorArray => {
  const data = values instanceof Float64Array ? values : Float64Array.from(values);
  return array(data, columns === 1 ? [data.length] : [data.length / columns, columns], FLOAT64);
};

// any of a caller's indices as the door's int64: each one's low and high words
export const int64 = (values: Indices, columns: number): DoorArray => {
  const typed = values instanceof Uint32Array || values instanceof Uint16Array || values instanceof Int32Array;
  const words = new Int32Array(2 * values.length);
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    if (!typed && !Number.isSafeInteger(value)) throw new TrimkitError(-1, `${value} is not an index`);
    words[2 * i] = value;
    words[2 * i + 1] = Math.floor(value / 2 ** 32);
  }
  return array(words, columns === 1 ? [values.length] : [values.length / columns, columns], INT64);
};

// matrices as the door's (k, 4, 4) rows
export const matrices = (given: Matrices): DoorArray => {
  const objects = given.length > 0 && typeof given[0] !== "number";
  const count = objects ? given.length : given.length / 16;
  const rows = new Float64Array(16 * count);
  for (let k = 0; k < count; k++) {
    const elements = objects ? (given[k] as { elements: ArrayLike<number> }).elements : null;
    for (let r = 0; r < 4; r++)
      for (let c = 0; c < 4; c++)
        rows[16 * k + 4 * r + c] = elements ? elements[4 * c + r] : (given as ArrayLike<number>)[16 * k + 4 * c + r];
  }
  return array(rows, [count, 4, 4], FLOAT64);
};

export const meshes = (given: Mesh[]): DoorArray[] => given.flatMap((m) => [float64(m.vertices, 3), int64(m.faces, 3)]);

export const instances = (given?: Instances): [DoorArray | null, DoorArray | null] =>
  given ? [matrices(given.matrices), int64(given.index, 1)] : [null, null];

// an answer as numbers: float64 as they are, int64 as their low words, which hold every index
export const floats = (answer: Answer) => new Float64Array(answer.bytes);
export const indices = (answer: Answer) => new Uint32Array(lowWords(answer));
export const signed = (answer: Answer) => new Int32Array(lowWords(answer));
const lowWords = (answer: Answer) => new Int32Array(answer.bytes).filter((_, i) => i % 2 === 0);

// the module, once loaded
let door: { exports: Record<string, any>; memory: WebAssembly.Memory } | undefined;
let loading: Promise<void> | undefined;

/**
 * Load trimkit.wasm, which every other function needs: once, however often it is called. With no
 * argument, the copy shipped beside this file, fetched in a browser or bundle and read from disk in Node.
 */
export function load(source?: URL | string | BufferSource): Promise<void> {
  return (loading ??= instantiate(source ?? new URL("./trimkit.wasm", import.meta.url)));
}

async function instantiate(source: URL | string | BufferSource): Promise<void> {
  let bytes: BufferSource;
  if (typeof source !== "string" && !(source instanceof URL)) bytes = source;
  else if (new URL(source).protocol === "file:") {
    // Node's fetch reads no files: its own fs, by a name no bundler follows
    const node = globalThis as { process?: { getBuiltinModule?(id: string): any } };
    bytes = await node.process!.getBuiltinModule!("node:fs/promises").readFile(new URL(source));
  } else bytes = await (await fetch(source)).arrayBuffer();
  const module = await WebAssembly.compile(bytes);
  // what any page can give of WASI: a clock, an empty environment, written bytes counted, and no files
  let memory: WebAssembly.Memory | undefined;
  const view = () => new DataView(memory!.buffer);
  const wasi: Record<string, Function> = {
    clock_time_get: (_id: number, _precision: bigint, at: number) => (
      view().setBigUint64(at, BigInt(Math.round(performance.now() * 1e6)), true),
      0
    ),
    environ_sizes_get: (count: number, size: number) => (
      view().setUint32(count, 0, true),
      view().setUint32(size, 0, true),
      0
    ),
    environ_get: () => 0,
    fd_write: (_fd: number, vectors: number, count: number, written: number) => {
      let total = 0;
      for (let i = 0; i < count; i++) total += view().getUint32(vectors + 8 * i + 4, true);
      return (view().setUint32(written, total, true), 0);
    },
    proc_exit: (code: number) => {
      throw new TrimkitError(-3, `trimkit.wasm exited with ${code}`);
    },
  };
  const EBADF = 8;
  for (const { module: from, name } of WebAssembly.Module.imports(module))
    if (from === "wasi_snapshot_preview1") wasi[name] ??= () => EBADF;
  const instance = await WebAssembly.instantiate(module, { wasi_snapshot_preview1: wasi });
  memory = instance.exports.memory as WebAssembly.Memory;
  (instance.exports._initialize as Function)();
  door = { exports: instance.exports, memory };
}

/** One door export called with `args`: its answer's arrays, copied out of the module's memory. */
export function call(name: string, ...args: Argument[]): Answer[] {
  if (door === undefined) throw new TrimkitError(-3, "trimkit.wasm isn't loaded: `await load()` first");
  const { exports, memory } = door;
  const held: number[] = [];
  const write = (source: Uint8Array) => {
    const at = exports.trimkit_alloc(Math.max(source.length, 1));
    if (at === 0) throw new TrimkitError(-2, `memory can't hold ${source.length} more bytes`);
    held.push(at);
    new Uint8Array(memory.buffer).set(source, at);
    return at;
  };
  // each array's descriptor, 7 words: data, byte length, dtype | ndim << 8, shape[4]
  const describe = (a: DoorArray) => {
    const bytes = new Uint8Array(a.bytes.buffer, a.bytes.byteOffset, a.bytes.byteLength);
    const words = new Uint32Array(7);
    words.set([bytes.length ? write(bytes) : 0, bytes.length, a.dtype | (a.shape.length << 8), ...a.shape]);
    return new Uint8Array(words.buffer);
  };
  const pass = (a: Argument) => {
    if (a === null || a === undefined || typeof a === "number") return a ?? 0;
    const list = Array.isArray(a) ? a : [a];
    return list.length ? write(new Uint8Array(list.flatMap((d) => [...describe(d)]))) : 0;
  };
  let status: number;
  try {
    status = exports[name](...args.map(pass));
  } finally {
    for (const at of held) exports.trimkit_free(at);
  }
  // on failure one array, the reason, else as many as it answered with
  const count = status < 0 ? 1 : status;
  const words = new Uint32Array(memory.buffer, exports.trimkit_reply(), 7 * count);
  const answers = Array.from({ length: count }, (_, i) => {
    const [data, length, kind] = words.subarray(7 * i, 7 * i + 3);
    const shape = Array.from(words.subarray(7 * i + 3, 7 * i + 3 + ((kind >> 8) & 0xff)));
    return { bytes: memory.buffer.slice(data, data + length), shape, dtype: kind & 0xff };
  });
  if (status < 0) throw new TrimkitError(status, new TextDecoder().decode(answers[0].bytes));
  return answers;
}

// objects the door holds, dropped by `drop`, `using`, or when collected
const collected = new FinalizationRegistry((handle: number) => door?.exports.trimkit_drop(handle));

/** An object of trimkit.wasm's: freed by `drop()`, at the end of a `using` block, or when collected. */
export class DoorObject {
  #handle: number;
  constructor(answers: Answer[]) {
    this.#handle = new Uint32Array(answers[0].bytes)[0];
    collected.register(this, this.#handle, this);
  }
  /** Its handle, for the door's calls. */
  protected get handle(): number {
    if (this.#handle === 0) throw new TrimkitError(-1, `this ${this.constructor.name} was dropped`);
    return this.#handle;
  }
  /** How many meshes a scene holds, or boxes a tree. */
  get length(): number {
    return new Uint32Array(call("trimkit_size", this.handle)[0].bytes)[0];
  }
  /** Free it now. */
  drop(): void {
    if (this.#handle !== 0) {
      collected.unregister(this);
      call("trimkit_drop", this.#handle);
      this.#handle = 0;
    }
  }
  [Symbol.dispose](): void {
    this.drop();
  }
}
