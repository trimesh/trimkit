// docs/record_ur10.py's ur10.json, decoded: the scene and Python's plan as data
import { Matrix4, Vector3 } from "three";

// a plan as the demo plays it: every link's pose (row-major) at each of 101
// waypoints, where the fingers go, how clear each waypoint is, and how it was found
export interface Plan {
  poses: Float32Array;
  path: Float32Array;
  clearance: Float32Array;
  stats: { ms: number; evaluations: number; rounds: number; pairs: number; checked: number | null };
}

// the json as written
export interface Raw {
  links: string[];
  // each joint down the chain: parent and child links, which angle turns it (-1 for none), origin, axis
  chain: [number, number, number, number[], number[]][];
  hulls: { vertices: number[]; faces: number[] }[];
  mesh_link: number[];
  moved: number[][];
  pairs: number[][];
  joint_link: number[];
  limits: number[][];
  tool: number;
  block: number;
  start: number[];
  goal: number[];
  grip: number[];
  clearance: number;
  smoothing: number;
  bend: number[];
  weights: number[];
  checks: number[];
  plan: { poses: string; path: number[]; clearance: number[]; stats: Plan["stats"] };
  reference: { angles: number[][]; poses: number[] };
  output: string;
}

// the json with its arrays typed and its transforms as three.js matrices
export function decode(raw: Raw) {
  return {
    ...raw,
    chain: raw.chain.map(([parent, child, joint, origin, axis]) => ({
      parent,
      child,
      joint,
      origin: new Matrix4().fromArray(origin).transpose(),
      axis: new Vector3(...axis),
    })),
    hulls: raw.hulls.map((h) => ({
      vertices: Float64Array.from(h.vertices),
      faces: BigInt64Array.from(h.faces, BigInt),
    })),
    grip: new Matrix4().fromArray(raw.grip).transpose(),
    plan: {
      ...raw.plan,
      poses: new Float32Array(Uint8Array.from(atob(raw.plan.poses), (c) => c.charCodeAt(0)).buffer),
      path: Float32Array.from(raw.plan.path),
      clearance: Float32Array.from(raw.plan.clearance),
    } as Plan,
  };
}
export type Recording = ReturnType<typeof decode>;
