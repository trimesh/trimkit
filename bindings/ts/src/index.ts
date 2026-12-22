// @trimesh/trimkit: trimkit in browsers, bundlers and Node, as one WebAssembly
// module. Every name is the Python package's, in camelCase; arrays are flat
// TypedArrays, as three.js holds them, and matrices column-major, as
// three.js's Matrix4 is.
import {
  type Answer,
  type Coordinates,
  type Indices,
  type Instances,
  type Mesh,
  BOOL,
  DoorObject,
  array,
  call,
  float64,
  floats,
  indices,
  instances,
  int64,
  meshes,
  signed,
} from "./door.ts";

export {
  type Coordinates,
  type Indices,
  type Instances,
  type Matrices,
  type Mesh,
  TrimkitError,
  load,
} from "./door.ts";
export * as exchange from "./exchange.ts";

/** A triangle mesh trimkit made. */
export interface MeshArrays {
  vertices: Float64Array;
  faces: Uint32Array;
}

/** trimkit's version, which is the Python package's. */
export const version = (): string => new TextDecoder().decode(call("trimkit_version")[0].bytes);

// rays' origins or directions: one row each, or 3 numbers for every ray
const rays = (values: Coordinates) => {
  const rows = float64(values, 3);
  return values.length === 3 ? { ...rows, shape: [3] } : rows;
};

const meshArrays = (answers: Answer[], at = 0): MeshArrays => ({
  vertices: floats(answers[at]),
  faces: indices(answers[at + 1]),
});

/** Where rays crossed a RayScene: one entry per crossing, nearest first for each ray. */
export interface RayHits {
  rays: Uint32Array;
  instances: Uint32Array;
  faces: Uint32Array;
  /** How far along its ray, in its direction's lengths. */
  distances: Float64Array;
}

/** Meshes, each built once into a double precision BVH, that rays are cast against. Every query places its own instances. */
export class RayScene extends DoorObject {
  constructor(given: Mesh[]) {
    super(call("trimkit_ray_scene_new", meshes(given), given.length));
  }

  /** The box each instance is culled by, as a query with these instances places it, as a Boxes tree. */
  boxes(placed?: Instances): Boxes {
    return new Boxes(floats(call("trimkit_ray_scene_boxes", this.handle, ...instances(placed))[0]), 3);
  }

  /** Where each ray crosses the surface, from either side, nearest first, at most `maximumHits` a ray (every one by default). */
  intersect(
    origins: Coordinates,
    directions: Coordinates,
    options: { instances?: Instances; maximumHits?: number } = {},
  ): RayHits {
    const [ray, instance, face, distance] = call(
      "trimkit_ray_scene_intersect",
      this.handle,
      rays(origins),
      rays(directions),
      ...instances(options.instances),
      options.maximumHits ?? 0,
    );
    return { rays: indices(ray), instances: indices(instance), faces: indices(face), distances: floats(distance) };
  }

  /** Whether each ray hits anything, 1 or 0, stopping at the first triangle found. */
  intersectAny(origins: Coordinates, directions: Coordinates, placed?: Instances): Uint8Array {
    const answer = call(
      "trimkit_ray_scene_intersect_any",
      this.handle,
      rays(origins),
      rays(directions),
      ...instances(placed),
    );
    return new Uint8Array(answer[0].bytes);
  }
}

/** Axis-aligned boxes of 2 or 3 dimensions, each its lowest corner then its highest, built into a BVH for overlap and nearest queries. */
export class Boxes extends DoorObject {
  readonly dimensions: 2 | 3;
  constructor(boxes: Coordinates, dimensions: 2 | 3 = 3) {
    const values = float64(boxes, 2 * dimensions);
    super(call("trimkit_boxes_new", { ...values, shape: [values.shape[0], 2, dimensions] }));
    this.dimensions = dimensions;
  }

  /** The box around every box: +Infinity then -Infinity with none. */
  bounds(): Float64Array {
    return floats(call("trimkit_boxes_bounds", this.handle)[0]);
  }

  /** Every box, with exactly the values given. */
  boxes(): Float64Array {
    return floats(call("trimkit_boxes_boxes", this.handle)[0]);
  }

  #queries(query: Coordinates, many: boolean) {
    const values = float64(query, 2 * this.dimensions);
    return { ...values, shape: many ? [values.shape[0], 2, this.dimensions] : [2, this.dimensions] };
  }

  /** Every box overlapping one query box, touching included, in order. */
  intersection(query: Coordinates): Uint32Array {
    return indices(call("trimkit_boxes_intersection", this.handle, this.#queries(query, false))[0]);
  }

  /** Every box overlapping each query box: [query, box] rows. */
  intersectionMany(queries: Coordinates): Uint32Array {
    return indices(call("trimkit_boxes_intersection", this.handle, this.#queries(queries, true))[0]);
  }

  /** The `maximumHits` boxes nearest a query box, nearest first, and each one's distance from it. */
  nearest(query: Coordinates, maximumHits = 1): { boxes: Uint32Array; distances: Float64Array } {
    const [found, distances] = call("trimkit_boxes_nearest", this.handle, this.#queries(query, false), maximumHits);
    return { boxes: indices(found), distances: floats(distances) };
  }

  /** The `maximumHits` boxes nearest each query box: [query, box] rows, and each one's distance. */
  nearestMany(queries: Coordinates, maximumHits = 1): { hits: Uint32Array; distances: Float64Array } {
    const [found, distances] = call("trimkit_boxes_nearest", this.handle, this.#queries(queries, true), maximumHits);
    return { hits: indices(found), distances: floats(distances) };
  }
}

/** What a collision or distance query found: one row per pair of instances, or per contact of a pair. */
export interface CollisionResult {
  /** Each row's pair of instances, first then second. */
  pairs: Uint32Array;
  /** The face of each instance's mesh each row is at, -1 for a convex solid; when the query measured. */
  faces?: Int32Array;
  /** Each row's signed distance, negative by how deep the pair overlaps. */
  distances?: Float64Array;
  /** The witness point on each instance of each row: 6 numbers a row. */
  points?: Float64Array;
  /** The unit normal of each row, from the first instance to the second. */
  normals?: Float64Array;
}

const measured = ([pairs, faces, distances, points, normals]: Answer[]): Required<CollisionResult> => ({
  pairs: indices(pairs),
  faces: signed(faces),
  distances: floats(distances),
  points: floats(points),
  normals: floats(normals),
});

/** Meshes to place and query against each other. A scene never changes: each query names its own instances. */
export class CollisionScene extends DoorObject {
  /** `convex` says which meshes bound a convex solid, so are queried as their hulls: true for every one. */
  constructor(given: Mesh[], options: { convex?: boolean | ArrayLike<boolean> } = {}) {
    const { convex } = options;
    const flags = typeof convex === "boolean" ? given.map(() => convex) : convex;
    const mask = flags ? array(Uint8Array.from(flags, Number), [flags.length], BOOL) : null;
    super(call("trimkit_collision_scene_new", meshes(given), given.length, mask));
  }

  /** The box each instance is culled by, as a query with these instances places it, as a Boxes tree. */
  boxes(placed?: Instances): Boxes {
    return new Boxes(floats(call("trimkit_collision_scene_boxes", this.handle, ...instances(placed))[0]), 3);
  }

  /** The pairs of instances that touch, or come within `margin`, and with `returnDistance` where. */
  collides(
    options: {
      instances?: Instances;
      pairs?: Indices;
      margin?: number;
      returnDistance?: boolean;
      maximumContacts?: number;
    } = {},
  ): CollisionResult {
    const answers = call(
      "trimkit_collision_scene_collides",
      this.handle,
      ...instances(options.instances),
      options.pairs && int64(options.pairs, 2),
      options.margin ?? 0,
      Number(options.returnDistance ?? false),
      options.maximumContacts ?? 1,
    );
    return options.returnDistance ? measured(answers) : { pairs: indices(answers[0]) };
  }

  /** The signed distance between each pair of instances, every pair by default, and where: pairs farther apart than `upperBound` stop early. */
  distances(options: { instances?: Instances; pairs?: Indices; upperBound?: number } = {}): Required<CollisionResult> {
    return measured(
      call(
        "trimkit_collision_scene_distances",
        this.handle,
        ...instances(options.instances),
        options.pairs && int64(options.pairs, 2),
        options.upperBound ?? Infinity,
      ),
    );
  }
}

/** How `triangulate` fills a polygon. */
export const TriangulateEngine = { EARCUT: 0, CDT: 1 } as const;
export type TriangulateEngine = (typeof TriangulateEngine)[keyof typeof TriangulateEngine];

/** Triangulate a polygon with holes: every ring's vertices stacked in order, the exterior then each interior, and counter-clockwise triangles of them. */
export function triangulate(
  exterior: Coordinates,
  interiors: Coordinates[] = [],
  options: { engine?: TriangulateEngine } = {},
): MeshArrays {
  const holes = interiors.map((ring) => float64(ring, 2));
  const answers = call("trimkit_triangulate", float64(exterior, 2), holes, holes.length, options.engine ?? 0);
  return meshArrays(answers);
}

/** Decompose a closed triangle mesh into approximately convex hulls, as V-HACD does. */
export function decompose(
  mesh: Mesh,
  options: { maximumHulls?: number; maximumVertices?: number; resolution?: number; maximumError?: number } = {},
): MeshArrays[] {
  const answers = call(
    "trimkit_decompose",
    ...meshes([mesh]),
    options.maximumHulls ?? 64,
    options.maximumVertices ?? 64,
    options.resolution ?? 400_000,
    options.maximumError ?? 1,
  );
  return Array.from({ length: answers.length / 2 }, (_, h) => meshArrays(answers, 2 * h));
}

/** Collapse edges by quadric error until at most `faceCount` faces remain, stopping before the surface moves farther than `maximumError`. */
export function simplify(
  mesh: Mesh,
  faceCount: number,
  options: { maximumError?: number; lockBorder?: boolean } = {},
): MeshArrays & { vertexSources: Uint32Array } {
  const answers = call(
    "trimkit_simplify",
    ...meshes([mesh]),
    faceCount,
    options.maximumError ?? Infinity,
    Number(options.lockBorder ?? false),
  );
  return { ...meshArrays(answers), vertexSources: indices(answers[2]) };
}

/** Cut a mesh into charts and pack them into a UV atlas: each new vertex's input vertex, the faces, and each one's UV. */
export function parametrize(mesh: Mesh): { vertexSources: Uint32Array; faces: Uint32Array; uv: Float64Array } {
  const [sources, faces, uv] = call("trimkit_parametrize", ...meshes([mesh]));
  return { vertexSources: indices(sources), faces: indices(faces), uv: floats(uv) };
}

/** Voxels, as `contour` takes them: rows of indices or runs along Z, each with an optional weight, or a dense volume. */
export type Voxels =
  | { rows: Indices; weights?: Coordinates }
  | { runs: Indices; weights?: Coordinates }
  | { occupancy: ArrayLike<boolean | number>; shape: [number, number, number] }
  | { field: Coordinates; shape: [number, number, number] };

/** The closed surface around voxels, where their values cross `threshold`, and which voxel each vertex is from. */
export function contour(voxels: Voxels, threshold = 0.5): MeshArrays & { vertexSources: Uint32Array } {
  const weights = "weights" in voxels && voxels.weights ? float64(voxels.weights, 1) : null;
  const given =
    "rows" in voxels
      ? int64(voxels.rows, 3)
      : "runs" in voxels
        ? int64(voxels.runs, 4)
        : "occupancy" in voxels
          ? array(Uint8Array.from(voxels.occupancy, Number), voxels.shape, BOOL)
          : { ...float64(voxels.field, 1), shape: voxels.shape };
  const answers = call("trimkit_contour", given, weights, threshold);
  return { ...meshArrays(answers), vertexSources: indices(answers[2]) };
}
