// Mesh compression for glTF (draco and meshopt), and SVG path data: the
// Python package's trimkit.exchange.
import {
  type Coordinates,
  type Indices,
  FLOAT32,
  INT16,
  INT32,
  INT8,
  UINT16,
  UINT32,
  UINT8,
  array,
  call,
  float64,
  floats,
  indices,
  int64,
  signed,
} from "./door.ts";

/** What a draco attribute holds. */
export const DracoKind = { POSITION: 0, NORMAL: 1, TEXCOORD: 2, COLOR: 3, GENERIC: 4 } as const;
export type DracoKind = (typeof DracoKind)[keyof typeof DracoKind];

/** A draco attribute's values, of a glTF component type. */
export type DracoValues = Int8Array | Uint8Array | Int16Array | Uint16Array | Int32Array | Uint32Array | Float32Array;
// each glTF component type, by the door's number for it
const COMPONENTS = [Int8Array, Uint8Array, Int16Array, Uint16Array, Int32Array, Uint32Array, Float32Array];
const CODES = [INT8, UINT8, INT16, UINT16, INT32, UINT32, FLOAT32];

/** One attribute of a draco primitive: `width` values for each vertex. */
export interface DracoAttribute {
  kind: DracoKind;
  values: DracoValues;
  width: number;
}

/**
 * Compress a glTF triangle primitive, keeping vertex order, each attribute quantized to
 * `quantizationBits` (0 is lossless), or by default POSITION 14, NORMAL 10, TEXCOORD 12 and COLOR 10.
 */
export function dracoEncode(
  faces: Indices,
  attributes: DracoAttribute[],
  options: { quantizationBits?: number } = {},
): Uint8Array {
  const given = attributes.map(({ values, width }) => {
    const code = CODES[COMPONENTS.findIndex((typed) => values instanceof typed)];
    return array(values, width === 1 ? [values.length] : [values.length / width, width], code);
  });
  const kinds = int64(
    attributes.map((a) => a.kind),
    1,
  );
  const bits = options.quantizationBits ?? -1;
  return new Uint8Array(call("trimkit_draco_encode", int64(faces, 3), given, given.length, kinds, bits)[0].bytes);
}

/** A draco buffer decoded: its triangles, and each attribute with its unique id. */
export function dracoDecode(buffer: Uint8Array): {
  faces: Uint32Array;
  attributes: { id: number; values: DracoValues; width: number }[];
} {
  const [faces, ids, ...values] = call("trimkit_draco_decode", array(buffer, [buffer.length], UINT8));
  return {
    faces: indices(faces),
    attributes: values.map((answer, i) => ({
      id: signed(ids)[i],
      values: new COMPONENTS[CODES.indexOf(answer.dtype)](answer.bytes),
      width: answer.shape[1] ?? 1,
    })),
  };
}

/** How a meshopt bufferView is encoded: the extension's `mode`. */
export const MeshoptMode = { ATTRIBUTES: 0, TRIANGLES: 1, INDICES: 2 } as const;
export type MeshoptMode = (typeof MeshoptMode)[keyof typeof MeshoptMode];
/** What a meshopt bufferView's bytes are filtered by: the extension's `filter`. */
export const MeshoptFilter = { NONE: 0, OCTAHEDRAL: 1, QUATERNION: 2, EXPONENTIAL: 3, COLOR: 4 } as const;
export type MeshoptFilter = (typeof MeshoptFilter)[keyof typeof MeshoptFilter];

/**
 * Compress a glTF bufferView of elements of `stride` bytes. What the codec
 * can't hold throws: `INDICES` with a jump of 2^30 or more between neighbours,
 * and `TRIANGLES` with an index of 2^32 - 1.
 */
export function meshoptEncode(view: Uint8Array, stride: number, mode: MeshoptMode): Uint8Array {
  return new Uint8Array(
    call("trimkit_meshopt_encode", array(view, [view.length / stride, stride], UINT8), mode)[0].bytes,
  );
}

/** Decompress a glTF meshopt bufferView of `count` elements of `stride` bytes. */
export function meshoptDecode(
  buffer: Uint8Array,
  count: number,
  stride: number,
  mode: MeshoptMode,
  filter: MeshoptFilter = MeshoptFilter.NONE,
): Uint8Array {
  const answer = call("trimkit_meshopt_decode", array(buffer, [buffer.length], UINT8), count, stride, mode, filter);
  return new Uint8Array(answer[0].bytes);
}

/** What drew an SVG segment: its `kinds` entry. */
export const SvgKind = { LINE: 0, QUADRATIC: 1, CUBIC: 2, ARC: 3, CONIC: 4 } as const;
export type SvgKind = (typeof SvgKind)[keyof typeof SvgKind];

/**
 * SVG path data as vertices and segments, a column of each segment's fields: its kind, the four
 * vertices it is drawn by (-1 for none), and two numbers more its kind needs.
 */
export interface SvgPath {
  vertices: Float64Array;
  kinds: Uint8Array;
  points: Int32Array;
  kindData: Float64Array;
}

/** Parse SVG path data, keeping everything before an error, as an SVG renderer does. */
export function svgParse(path: string): SvgPath {
  const text = new TextEncoder().encode(path);
  const [vertices, kinds, points, kindData] = call("trimkit_svg_parse", array(text, [text.length], UINT8));
  return {
    vertices: floats(vertices),
    kinds: new Uint8Array(kinds.bytes),
    points: signed(points),
    kindData: floats(kindData),
  };
}

/** Write a path back as SVG path data with `digits` significant digits, 1 to 17: the inverse of `svgParse`. */
export function svgString(path: { vertices: Coordinates } & Omit<SvgPath, "vertices">, digits = 8): string {
  const answer = call(
    "trimkit_svg_string",
    float64(path.vertices, 2),
    array(path.kinds, [path.kinds.length], UINT8),
    int64(path.points, 4),
    float64(path.kindData, 2),
    digits,
  );
  return new TextDecoder().decode(answer[0].bytes);
}
