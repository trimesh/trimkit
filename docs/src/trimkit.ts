// trimkit.wasm from TypeScript: the same arrays and objects as Python's
// trimkit, written into the module's memory as src/wasm.cpp's header says.

// prettier-ignore
const DTYPES = [
  "int8",
  "uint8",
  "int16",
  "uint16",
  "int32",
  "uint32",
  "float32",
  "int64",
  "uint64",
  "float64",
  "bool",
] as const;
// prettier-ignore
const TYPED = [
  Int8Array,
  Uint8Array,
  Int16Array,
  Uint16Array,
  Int32Array,
  Uint32Array,
  Float32Array,
  BigInt64Array,
  BigUint64Array,
  Float64Array,
  Uint8Array,
];

export type Dtype = (typeof DTYPES)[number];
export type Typed =
  | Int8Array
  | Uint8Array
  | Int16Array
  | Uint16Array
  | Int32Array
  | Uint32Array
  | Float32Array
  | BigInt64Array
  | BigUint64Array
  | Float64Array;
// an array as numpy holds one: its values, shape and dtype (bool is bytes)
export interface NDArray {
  data: Typed;
  shape: number[];
  dtype: Dtype;
}
type Argument = NDArray | NDArray[] | number | null;

export class TrimkitError extends Error {
  status: number;
  constructor(status: number, reason: string) {
    super(reason);
    this.status = status;
  }
}

// an array of `data` and `shape`, its dtype the typed array's, or `bool`
export const array = (data: Typed, shape: number[], dtype?: Dtype): NDArray => ({
  data,
  shape,
  dtype: dtype ?? DTYPES[TYPED.findIndex((t) => data instanceof t)],
});

export class Trimkit {
  private readonly exports: Record<string, any>;
  private constructor(exports: Record<string, any>) {
    this.exports = exports;
  }

  // an instance of the module: from a URL, or its bytes
  static async load(module: URL | string | BufferSource): Promise<Trimkit> {
    const bytes =
      module instanceof URL || typeof module === "string" ? await (await fetch(module)).arrayBuffer() : module;
    let memory: WebAssembly.Memory | undefined;
    const view = () => new DataView(memory!.buffer);
    // what a page can give of wasip1: a clock, an empty environment, and no files
    const EBADF = 8;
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
        throw new TrimkitError(-3, `exited with ${code}`);
      },
    };
    for (const name of ["fd_close", "fd_fdstat_get", "fd_prestat_get", "fd_prestat_dir_name", "fd_read", "fd_seek"])
      wasi[name] = () => EBADF;
    const { instance } = await WebAssembly.instantiate(bytes, { wasi_snapshot_preview1: wasi });
    memory = instance.exports.memory as WebAssembly.Memory;
    (instance.exports._initialize as Function)();
    return new Trimkit(instance.exports);
  }

  // one export called with `args`, its answer's arrays copied out of memory
  call(name: string, ...args: Argument[]): NDArray[] {
    const held: number[] = [];
    const bytes = () => new Uint8Array((this.exports.memory as WebAssembly.Memory).buffer);
    const write = (source: Uint8Array) => {
      const at = this.exports.trimkit_alloc(Math.max(source.length, 1));
      if (at === 0) throw new TrimkitError(-2, "out of memory");
      held.push(at);
      bytes().set(source, at);
      return at;
    };
    const describe = (a: NDArray) => {
      const values = new Uint8Array(a.data.buffer, a.data.byteOffset, a.data.byteLength);
      const words = new Uint32Array(7);
      words.set([values.length ? write(values) : 0, values.length, DTYPES.indexOf(a.dtype) | (a.shape.length << 8)]);
      words.set(a.shape, 3);
      return new Uint8Array(words.buffer);
    };
    const pass = (a: Argument) => {
      if (a === null || typeof a === "number") return a ?? 0;
      const list = Array.isArray(a) ? a : [a];
      const descriptors = list.map(describe);
      return list.length ? write(new Uint8Array(descriptors.flatMap((d) => [...d]))) : 0;
    };
    let status: number;
    try {
      status = this.exports[name](...args.map(pass));
    } finally {
      for (const at of held) this.exports.trimkit_free(at);
    }
    // on failure one array, the reason, else as many as it answered with
    const replies = this.reply(status < 0 ? 1 : status);
    if (status < 0) throw new TrimkitError(status, new TextDecoder().decode(replies[0].data));
    return replies;
  }

  private reply(count: number): NDArray[] {
    const buffer = (this.exports.memory as WebAssembly.Memory).buffer;
    const words = new Uint32Array(buffer, this.exports.trimkit_reply(), 7 * count);
    return Array.from({ length: count }, (_, i) => {
      const [data, length, kind] = words.subarray(7 * i, 7 * i + 3);
      const dtype = kind & 0xff;
      const shape = Array.from(words.subarray(7 * i + 3, 7 * i + 3 + ((kind >> 8) & 0xff)));
      return { data: new TYPED[dtype](buffer.slice(data, data + length)), shape, dtype: DTYPES[dtype] };
    });
  }
}

// Python's CollisionScene: meshes as (vertices, faces), each convex or not
export class CollisionScene {
  readonly trimkit: Trimkit;
  readonly handle: number;

  // `convex` says which meshes bound a convex solid: true for every one, as Python's `convex=True`
  constructor(
    trimkit: Trimkit,
    meshes: { vertices: Float64Array; faces: BigInt64Array }[],
    convex?: boolean | boolean[],
  ) {
    this.trimkit = trimkit;
    const pairs = meshes.flatMap((m) => [
      array(m.vertices, [m.vertices.length / 3, 3]),
      array(m.faces, [m.faces.length / 3, 3]),
    ]);
    const every = typeof convex === "boolean" ? meshes.map(() => convex) : convex;
    const mask = every && array(Uint8Array.from(every, Number), [every.length], "bool");
    this.handle = trimkit.call("trimkit_collision_scene_new", pairs, meshes.length, mask ?? null)[0].data[0] as number;
  }

  // the pairs within `margin`, and with `distance` their distances, witness
  // points (k, 2, 3) and normals (k, 3), from the first instance to the second
  collides(
    matrices: Float64Array,
    index: BigInt64Array | null,
    pairs: BigInt64Array | null,
    margin: number,
    distance: boolean,
  ) {
    const answer = this.trimkit.call(
      "trimkit_collision_scene_collides",
      this.handle,
      array(matrices, [matrices.length / 16, 4, 4]),
      index && array(index, [index.length]),
      pairs && array(pairs, [pairs.length / 2, 2]),
      margin,
      Number(distance),
      1,
    );
    const [found, , distances, points, normals] = answer.map((a) => a.data);
    return {
      pairs: found as BigInt64Array,
      distances: distances as Float64Array,
      points: points as Float64Array,
      normals: normals as Float64Array,
    };
  }

  drop() {
    this.trimkit.call("trimkit_drop", this.handle);
  }
}

// Python's RayScene: meshes as (vertices, faces), each built into its BVH once
export class RayScene {
  readonly trimkit: Trimkit;
  readonly handle: number;

  constructor(trimkit: Trimkit, meshes: { vertices: Float64Array; faces: BigInt64Array }[]) {
    this.trimkit = trimkit;
    const pairs = meshes.flatMap((m) => [
      array(m.vertices, [m.vertices.length / 3, 3]),
      array(m.faces, [m.faces.length / 3, 3]),
    ]);
    this.handle = trimkit.call("trimkit_ray_scene_new", pairs, meshes.length)[0].data[0] as number;
  }

  // where rays from `origins` along `directions` cross the instances, nearest first and at most
  // `maximumHits` a ray (0 for all): each crossing's ray, instance, face and distance. An origin or a
  // direction of 3 values is every ray's
  intersect(
    origins: Float64Array,
    directions: Float64Array,
    matrices: Float64Array,
    index: BigInt64Array,
    maximumHits = 0,
  ) {
    const rows = (v: Float64Array) => array(v, v.length === 3 ? [3] : [v.length / 3, 3]);
    const answer = this.trimkit.call(
      "trimkit_ray_scene_intersect",
      this.handle,
      rows(origins),
      rows(directions),
      array(matrices, [matrices.length / 16, 4, 4]),
      array(index, [index.length]),
      maximumHits,
    );
    const [rays, instances, faces, distances] = answer.map((a) => a.data);
    return {
      rays: rays as BigInt64Array,
      instances: instances as BigInt64Array,
      faces: faces as BigInt64Array,
      distances: distances as Float64Array,
    };
  }

  drop() {
    this.trimkit.call("trimkit_drop", this.handle);
  }
}
