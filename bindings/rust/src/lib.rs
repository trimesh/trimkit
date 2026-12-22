//! trimkit: thin bindings to stable, fast geometry code. Rays and boxes
//! (tinybvh), collisions and distances (coal), convex decomposition (V-HACD),
//! simplification and glTF compression (meshoptimizer, draco), UV atlases
//! (xatlas), polygon triangulation (earcut, CDT), marching cubes and SVG path
//! parsing, compiled into this crate and run on every core.
//!
//! Points, vectors and matrices are nalgebra's, re-exported as [`nalgebra`]
//! at the version these types are, and faces are `[usize; 3]`. Every function
//! checks its arguments as the Python package does and says what was wrong in
//! an [`Error`]. Answers are plain owned values: `Vec`s, of structs where a
//! row has several fields.
//!
//! ```no_run
//! use trimkit::nalgebra::{Point3, Vector3};
//! use trimkit::{Mesh, RayScene};
//!
//! let triangle = Mesh {
//!     vertices: vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0), Point3::new(0.0, 1.0, 0.0)],
//!     faces: vec![[0, 1, 2]],
//! };
//! let scene = RayScene::new([&triangle])?;
//! let hits = scene.intersect(&[Point3::new(0.2, 0.2, 1.0)], &[Vector3::new(0.0, 0.0, -1.0)], None, None)?;
//! assert_eq!((hits[0].face, hits[0].distance), (0, 1.0));
//! # Ok::<(), trimkit::Error>(())
//! ```
//!
//! Every object is `Send` and `Sync`: a scene never changes after it is built,
//! so threads may share one, and each query names its own instances.

use std::borrow::Cow;
use std::fmt;

pub use nalgebra;
use nalgebra::{Matrix4, Point, Point2, Point3, Vector3};

// the door's exports, declared from src/door.cpp when the crate is assembled:
// every one, which this crate need not all call
#[allow(dead_code)]
mod ffi {
    include!("ffi.rs");
}

/// trimkit's version, which is the Python package's.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

// -- The door: every call goes through it, and none of it is public ------------

// One array as the door reads it (src/door.cpp, DoorArrayDescriptor)
#[repr(C)]
#[derive(Clone, Copy)]
struct Descriptor {
    data: usize,
    byte_length: usize,
    dtype: u8,
    ndim: u8,
    zero: u16,
    shape: [usize; 4],
}
const _: () = assert!(size_of::<Descriptor>() == if size_of::<usize>() == 4 { 28 } else { 56 });

// A type an array may hold, by the door's number for it (DoorDtype): any bits
// are a valid one, but for bool's, which are checked
trait Element: Copy {
    const DTYPE: u8;
}
macro_rules! elements {
    ($($t:ty = $code:expr),*) => { $(impl Element for $t { const DTYPE: u8 = $code; })* };
}
elements!(i8 = 0, u8 = 1, i16 = 2, u16 = 3, i32 = 4, u32 = 5, f32 = 6, i64 = 7, u64 = 8, f64 = 9, bool = 10);
// a handle: as wide as an address
impl Element for usize {
    const DTYPE: u8 = if size_of::<usize>() == 8 { 8 } else { 5 };
}

/// A value that is f64s in a row, as nalgebra lays out its points and vectors.
///
/// # Safety
///
/// Implemented only for types that are exactly that.
unsafe trait Coordinates: Copy {}
// SAFETY: a Point<f64, D> is D f64s (repr(C) of an array)
unsafe impl<const D: usize> Coordinates for Point<f64, D> {}
// SAFETY: a Vector3<f64> is 3 f64s
unsafe impl Coordinates for Vector3<f64> {}
// SAFETY: N of them in a row
unsafe impl<T: Coordinates, const N: usize> Coordinates for [T; N] {}

// values as the f64s they are
fn floats<T: Coordinates>(values: &[T]) -> &[f64] {
    // SAFETY: Coordinates are f64s in a row
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values) / size_of::<f64>()) }
}

// indices as the door's int64s: the same bytes on 64-bit targets, where one
// past i64::MAX reads as negative and is refused, copied on others
fn int64(values: &[usize]) -> Cow<'_, [i64]> {
    if size_of::<usize>() == 8 {
        // SAFETY: usize and i64 have one size and alignment here
        Cow::Borrowed(unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) })
    } else {
        Cow::Owned(values.iter().map(|&v| v as i64).collect())
    }
}

fn describe<T: Element>(values: &[T], shape: &[usize]) -> Descriptor {
    let mut extents = [0; 4];
    extents[..shape.len()].copy_from_slice(shape);
    Descriptor {
        data: values.as_ptr() as usize,
        byte_length: size_of_val(values),
        dtype: T::DTYPE,
        ndim: shape.len() as u8,
        zero: 0,
        shape: extents,
    }
}

fn pointer(descriptor: Option<&Descriptor>) -> *const Descriptor {
    descriptor.map_or(std::ptr::null(), |d| d)
}

fn narrow<T: TryFrom<U>, U>(value: U, name: &str) -> Result<T> {
    T::try_from(value).map_err(|_| Error { kind: ErrorKind::InvalidArgument, message: format!("{name} is too large") })
}

/// What kind of failure an [`Error`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// An argument was refused: Python's ValueError or TypeError.
    InvalidArgument,
    /// The answer needs more memory than there is: Python's MemoryError.
    OutOfMemory,
    /// Anything else, such as a draco buffer that crashed its sandbox.
    Failed,
}

/// Why a call failed, said as the Python package says it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

// An operation's answer: its arrays, which the door keeps only until this
// thread's next call, so each is copied out before another
struct Reply {
    descriptors: Vec<Descriptor>,
}

fn answer(status: i32) -> Result<Reply> {
    let count = if status < 0 { 1 } else { status as usize };
    // SAFETY: the door's reply is `count` descriptors, as its status says
    let descriptors = unsafe { std::slice::from_raw_parts(ffi::trimkit_reply(), count) };
    let reply = Reply { descriptors: descriptors.to_vec() };
    if status < 0 {
        let kind = match status {
            -1 => ErrorKind::InvalidArgument,
            -2 => ErrorKind::OutOfMemory,
            _ => ErrorKind::Failed,
        };
        return Err(Error { kind, message: reply.text(0) });
    }
    Ok(reply)
}

impl Reply {
    // array `i`, read where the door wrote it
    fn slice<T: Element>(&self, i: usize) -> &[T] {
        let d = &self.descriptors[i];
        assert_eq!(d.dtype, T::DTYPE, "the door's dtype");
        if d.byte_length == 0 {
            return &[];
        }
        assert!(d.data.is_multiple_of(align_of::<T>()), "the door's alignment");
        if T::DTYPE == <bool as Element>::DTYPE {
            // SAFETY: the door's array, alive until this thread's next call
            let bytes = unsafe { std::slice::from_raw_parts(d.data as *const u8, d.byte_length) };
            assert!(bytes.iter().all(|&b| b <= 1), "the door's bools");
        }
        // SAFETY: the door's array of Ts, alive until this thread's next call
        unsafe { std::slice::from_raw_parts(d.data as *const T, d.byte_length / size_of::<T>()) }
    }

    // array `i`'s rows of float64 as Ts
    fn rows<T: Coordinates>(&self, i: usize) -> Vec<T> {
        let values = self.slice::<f64>(i);
        let width = size_of::<T>() / size_of::<f64>();
        assert!(values.len().is_multiple_of(width), "the door's shape");
        // SAFETY: f64s viewed as the Coordinates they are rows of
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<T>(), values.len() / width) }.to_vec()
    }

    // array `i`'s int64 indices
    fn indices(&self, i: usize) -> Vec<usize> {
        self.slice::<i64>(i).iter().map(|&v| v as usize).collect()
    }

    // array `i`'s rows of N int64 indices
    fn index_rows<const N: usize>(&self, i: usize) -> Vec<[usize; N]> {
        self.slice::<i64>(i).as_chunks::<N>().0.iter().map(|row| row.map(|v| v as usize)).collect()
    }

    // arrays `i` and `i + 1`: a mesh's vertices and faces
    fn mesh(&self, i: usize) -> Mesh {
        Mesh { vertices: self.rows(i), faces: self.index_rows(i + 1) }
    }

    fn text(&self, i: usize) -> String {
        String::from_utf8_lossy(self.slice::<u8>(i)).into_owned()
    }

    fn handle(&self) -> Handle {
        Handle(self.slice::<usize>(0)[0])
    }
}

// An object of the door's, freed when dropped. Never dropped while a call
// uses it: a call borrows the object that holds it
struct Handle(usize);

impl Handle {
    fn size(&self) -> usize {
        // SAFETY: a live handle
        let reply = answer(unsafe { ffi::trimkit_size(self.0) }).expect("a live handle");
        reply.slice::<u32>(0)[0] as usize
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: a live handle, dropped once
        unsafe { ffi::trimkit_drop(self.0) };
    }
}

// `call` with meshes as the door reads them: a (vertices, faces) descriptor
// pair each, in a row, and how many
fn with_meshes<'a>(
    meshes: impl IntoIterator<Item = &'a Mesh>,
    call: impl FnOnce(*const Descriptor, u32) -> i32,
) -> Result<Reply> {
    let meshes: Vec<&Mesh> = meshes.into_iter().collect();
    let faces: Vec<Cow<'_, [i64]>> = meshes.iter().map(|m| int64(m.faces.as_flattened())).collect();
    let descriptors: Vec<Descriptor> = (meshes.iter().zip(&faces))
        .flat_map(|(m, f)| [describe(floats(&m.vertices), &[m.vertices.len(), 3]), describe(f, &[m.faces.len(), 3])])
        .collect();
    let count = narrow(meshes.len(), "the number of meshes")?;
    answer(call(pointer(descriptors.first()), count))
}

// `call` with a query's instances as the door reads them, (k, 4, 4) row-major
// matrices and the int64 mesh each places, or none for each mesh once
fn with_instances(
    instances: Option<&[MeshInstance]>,
    call: impl FnOnce(*const Descriptor, *const Descriptor) -> i32,
) -> Result<Reply> {
    let Some(instances) = instances else {
        return answer(call(std::ptr::null(), std::ptr::null()));
    };
    let mut matrices = Vec::with_capacity(16 * instances.len());
    for instance in instances {
        matrices.extend_from_slice(instance.matrix.transpose().as_slice());
    }
    let meshes: Vec<i64> = instances.iter().map(|i| i.mesh as i64).collect();
    let descriptors = [describe(&matrices, &[instances.len(), 4, 4]), describe(&meshes, &[instances.len()])];
    answer(call(&descriptors[0], &descriptors[1]))
}

// pairs of instances, or every pair with None
fn pair_values(pairs: Option<&[[usize; 2]]>) -> Option<Cow<'_, [i64]>> {
    pairs.map(|p| int64(p.as_flattened()))
}

// -- Meshes and instances ------------------------------------------------------

/// A triangle mesh: vertices, and faces of three vertex indices.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub vertices: Vec<Point3<f64>>,
    pub faces: Vec<[usize; 3]>,
}

/// A mesh placed in a query: which mesh of the scene, moved by `matrix`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshInstance {
    pub mesh: usize,
    pub matrix: Matrix4<f64>,
}

/// A mesh some function made, and for each of its vertices, what it came
/// from: what [`simplify`] and [`contour`] answer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SourcedMesh {
    pub mesh: Mesh,
    /// The input vertex each vertex is ([`simplify`]), or the input voxel
    /// it is beside ([`contour`]: its row, or its index into the volume).
    pub vertex_sources: Vec<usize>,
}

// -- RayScene ------------------------------------------------------------------

/// Meshes, each built once into a double precision BVH, and the only thing
/// rays are cast against. Every query places its own instances, or each mesh
/// once as it is with None.
pub struct RayScene {
    handle: Handle,
}

/// Where a ray crosses a [`RayScene`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    /// Which ray.
    pub ray: usize,
    /// Which instance it crossed.
    pub instance: usize,
    /// Which face of that instance's mesh.
    pub face: usize,
    /// How far along the ray, in its direction's lengths.
    pub distance: f64,
}

// rays' origins or directions: one row each, or one for every ray
fn ray_rows<T: Coordinates>(values: &[T]) -> Descriptor {
    let values = floats(values);
    if values.len() == 3 { describe(values, &[3]) } else { describe(values, &[values.len() / 3, 3]) }
}

impl RayScene {
    /// Build each mesh's BVH.
    pub fn new<'a>(meshes: impl IntoIterator<Item = &'a Mesh>) -> Result<Self> {
        // SAFETY: `count` descriptor pairs of live arrays
        let reply = with_meshes(meshes, |meshes, count| unsafe { ffi::trimkit_ray_scene_new(meshes, count) })?;
        Ok(Self { handle: reply.handle() })
    }

    /// How many meshes it holds.
    pub fn len(&self) -> usize {
        self.handle.size()
    }

    /// Whether it holds no meshes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The box each instance is culled by, as a query with these instances
    /// places it, as a [`Boxes`] tree.
    pub fn boxes(&self, instances: Option<&[MeshInstance]>) -> Result<Boxes<3>> {
        let reply = with_instances(instances, |matrices, meshes| {
            // SAFETY: a live handle and descriptors of live arrays
            unsafe { ffi::trimkit_ray_scene_boxes(self.handle.0, matrices, meshes) }
        })?;
        Boxes::new(&reply.rows(0))
    }

    /// Where each ray crosses the scene's surface, from either side, nearest
    /// first, at most `maximum_hits` crossings a ray (every one with None).
    /// `origins` and `directions` have one row per ray, or one for every ray.
    pub fn intersect(
        &self,
        origins: &[Point3<f64>],
        directions: &[Vector3<f64>],
        instances: Option<&[MeshInstance]>,
        maximum_hits: Option<u32>,
    ) -> Result<Vec<RayHit>> {
        let (origins, directions) = (ray_rows(origins), ray_rows(directions));
        let reply = with_instances(instances, |matrices, meshes| {
            // SAFETY: a live handle and descriptors of live arrays
            unsafe {
                ffi::trimkit_ray_scene_intersect(
                    self.handle.0,
                    &origins,
                    &directions,
                    matrices,
                    meshes,
                    maximum_hits.unwrap_or(0),
                )
            }
        })?;
        let (rays, instances) = (reply.slice::<i64>(0), reply.slice::<i64>(1));
        let (faces, distances) = (reply.slice::<i64>(2), reply.slice::<f64>(3));
        let hit = |k: usize| RayHit {
            ray: rays[k] as usize,
            instance: instances[k] as usize,
            face: faces[k] as usize,
            distance: distances[k],
        };
        Ok((0..rays.len()).map(hit).collect())
    }

    /// Whether each ray hits anything, stopping at the first triangle found.
    pub fn intersect_any(
        &self,
        origins: &[Point3<f64>],
        directions: &[Vector3<f64>],
        instances: Option<&[MeshInstance]>,
    ) -> Result<Vec<bool>> {
        let (origins, directions) = (ray_rows(origins), ray_rows(directions));
        let reply = with_instances(instances, |matrices, meshes| {
            // SAFETY: a live handle and descriptors of live arrays
            unsafe { ffi::trimkit_ray_scene_intersect_any(self.handle.0, &origins, &directions, matrices, meshes) }
        })?;
        Ok(reply.slice::<bool>(0).to_vec())
    }
}

impl fmt::Debug for RayScene {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RayScene").field("meshes", &self.len()).finish()
    }
}

// -- Boxes ---------------------------------------------------------------------

/// Axis-aligned boxes of `D` dimensions, 2 or 3, built into a BVH for overlap
/// and nearest queries. Each box is its two corners, lowest then highest.
pub struct Boxes<const D: usize> {
    handle: Handle,
}

/// A box near a query, as [`Boxes::nearest`] and [`Boxes::nearest_many`]
/// find it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NearestBox {
    /// Which query it is near: always 0 for [`Boxes::nearest`].
    pub query: usize,
    /// Which box.
    pub index: usize,
    /// How far it is from the query: 0 where they overlap.
    pub distance: f64,
}

impl<const D: usize> Boxes<D> {
    /// Build the boxes into a tree.
    pub fn new(boxes: &[[Point<f64, D>; 2]]) -> Result<Self> {
        const { assert!(D == 2 || D == 3, "boxes of 2 or 3 dimensions") };
        let descriptor = describe(floats(boxes), &[boxes.len(), 2, D]);
        // SAFETY: a descriptor of a live array
        let reply = answer(unsafe { ffi::trimkit_boxes_new(&descriptor) })?;
        Ok(Self { handle: reply.handle() })
    }

    /// How many boxes it holds.
    pub fn len(&self) -> usize {
        self.handle.size()
    }

    /// Whether it holds no boxes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The box around every box: +inf then -inf with none.
    pub fn bounds(&self) -> [Point<f64, D>; 2] {
        // SAFETY: a live handle
        let reply = answer(unsafe { ffi::trimkit_boxes_bounds(self.handle.0) }).expect("a live tree");
        reply.rows(0)[0]
    }

    /// Every box, with exactly the values given.
    pub fn boxes(&self) -> Vec<[Point<f64, D>; 2]> {
        // SAFETY: a live handle
        answer(unsafe { ffi::trimkit_boxes_boxes(self.handle.0) }).expect("a live tree").rows(0)
    }

    // one query, (2, D), or many, (n, 2, D)
    fn queries(queries: &[[Point<f64, D>; 2]], one: bool) -> Descriptor {
        let values = floats(queries);
        if one { describe(values, &[2, D]) } else { describe(values, &[queries.len(), 2, D]) }
    }

    fn intersection_reply(&self, queries: &[[Point<f64, D>; 2]], one: bool) -> Result<Reply> {
        let descriptor = Self::queries(queries, one);
        // SAFETY: a live handle and a descriptor of a live array
        answer(unsafe { ffi::trimkit_boxes_intersection(self.handle.0, &descriptor) })
    }

    /// Every box overlapping `query`, touching included, in order.
    pub fn intersection(&self, query: &[Point<f64, D>; 2]) -> Result<Vec<usize>> {
        Ok(self.intersection_reply(std::slice::from_ref(query), true)?.indices(0))
    }

    /// Every box overlapping each query: `[query, box]` rows, by query then
    /// box.
    pub fn intersection_many(&self, queries: &[[Point<f64, D>; 2]]) -> Result<Vec<[usize; 2]>> {
        Ok(self.intersection_reply(queries, false)?.index_rows(0))
    }

    fn nearest_reply(&self, queries: &[[Point<f64, D>; 2]], one: bool, maximum_hits: u32) -> Result<Vec<NearestBox>> {
        let descriptor = Self::queries(queries, one);
        // SAFETY: a live handle and a descriptor of a live array
        let reply = answer(unsafe { ffi::trimkit_boxes_nearest(self.handle.0, &descriptor, maximum_hits) })?;
        let found: Vec<[usize; 2]> =
            if one { reply.indices(0).into_iter().map(|b| [0, b]).collect() } else { reply.index_rows(0) };
        let distances = reply.slice::<f64>(1);
        Ok((found.into_iter().zip(distances))
            .map(|([query, index], &distance)| NearestBox { query, index, distance })
            .collect())
    }

    /// The `maximum_hits` boxes nearest `query`, nearest first.
    pub fn nearest(&self, query: &[Point<f64, D>; 2], maximum_hits: u32) -> Result<Vec<NearestBox>> {
        self.nearest_reply(std::slice::from_ref(query), true, maximum_hits)
    }

    /// The `maximum_hits` boxes nearest each query, by query then distance.
    pub fn nearest_many(&self, queries: &[[Point<f64, D>; 2]], maximum_hits: u32) -> Result<Vec<NearestBox>> {
        self.nearest_reply(queries, false, maximum_hits)
    }
}

impl<const D: usize> fmt::Debug for Boxes<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Boxes").field("dimensions", &D).field("boxes", &self.len()).finish()
    }
}

// -- CollisionScene ------------------------------------------------------------

/// Which meshes of a [`CollisionScene`] bound a convex solid, so are queried
/// as their convex hulls.
#[derive(Clone, Copy, Debug, Default)]
pub enum ConvexMeshes<'a> {
    /// None: every mesh as its triangles.
    #[default]
    Never,
    /// Every one.
    All,
    /// Each mesh by its flag.
    Each(&'a [bool]),
}

/// Meshes to place and query against each other. A scene never changes: each
/// query names its own instances, or each mesh once as it is with None.
pub struct CollisionScene {
    handle: Handle,
}

/// Where a pair of instances is closest, or touches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollisionContact {
    /// The pair of instances, first then second.
    pub pair: [usize; 2],
    /// The face of each instance's mesh it is at: None for a convex solid,
    /// and for both of a pair farther apart than
    /// [`CollisionScene::distances`]'s `upper_bound`.
    pub faces: [Option<usize>; 2],
    /// The signed distance between them, negative by how deep they overlap:
    /// infinite past `upper_bound`.
    pub distance: f64,
    /// The witness point on each instance: NaN past `upper_bound`.
    pub points: [Point3<f64>; 2],
    /// The unit normal from the first instance to the second: NaN past
    /// `upper_bound`, and where two surfaces touch.
    pub normal: Vector3<f64>,
}

impl Reply {
    // a measuring query's five columns, as contacts
    fn contacts(&self) -> Vec<CollisionContact> {
        let (faces, distances) = (self.slice::<i64>(1), self.slice::<f64>(2));
        let (points, normals) = (self.rows::<[Point3<f64>; 2]>(3), self.rows::<Vector3<f64>>(4));
        let face = |f: i64| usize::try_from(f).ok();
        (self.index_rows(0).into_iter().enumerate())
            .map(|(k, pair)| CollisionContact {
                pair,
                faces: [face(faces[2 * k]), face(faces[2 * k + 1])],
                distance: distances[k],
                points: points[k],
                normal: normals[k],
            })
            .collect()
    }
}

impl CollisionScene {
    /// Build each mesh for collisions.
    pub fn new<'a>(meshes: impl IntoIterator<Item = &'a Mesh>, convex: ConvexMeshes<'_>) -> Result<Self> {
        let meshes: Vec<&Mesh> = meshes.into_iter().collect();
        let flags = match convex {
            ConvexMeshes::Never => None,
            ConvexMeshes::All => Some(Cow::Owned(vec![true; meshes.len()])),
            ConvexMeshes::Each(each) => Some(Cow::Borrowed(each)),
        };
        let mask = flags.as_ref().map(|f| describe(f, &[f.len()]));
        let reply = with_meshes(meshes, |meshes, count| {
            // SAFETY: `count` descriptor pairs of live arrays, and a descriptor of one
            unsafe { ffi::trimkit_collision_scene_new(meshes, count, pointer(mask.as_ref())) }
        })?;
        Ok(Self { handle: reply.handle() })
    }

    /// How many meshes it holds.
    pub fn len(&self) -> usize {
        self.handle.size()
    }

    /// Whether it holds no meshes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The box each instance is culled by, as a query with these instances
    /// places it, as a [`Boxes`] tree.
    pub fn boxes(&self, instances: Option<&[MeshInstance]>) -> Result<Boxes<3>> {
        let reply = with_instances(instances, |matrices, meshes| {
            // SAFETY: a live handle and descriptors of live arrays
            unsafe { ffi::trimkit_collision_scene_boxes(self.handle.0, matrices, meshes) }
        })?;
        Boxes::new(&reply.rows(0))
    }

    // `collides`, measuring at most `maximum_contacts` contacts a pair if any
    fn collides_reply(
        &self,
        instances: Option<&[MeshInstance]>,
        pairs: Option<&[[usize; 2]]>,
        margin: f64,
        maximum_contacts: Option<u32>,
    ) -> Result<Reply> {
        let pairs = pair_values(pairs);
        let pairs = pairs.as_ref().map(|p| describe(p, &[p.len() / 2, 2]));
        let contacts = narrow(maximum_contacts.unwrap_or(1), "maximum_contacts")?;
        with_instances(instances, |matrices, meshes| {
            // SAFETY: a live handle and descriptors of live arrays
            unsafe {
                ffi::trimkit_collision_scene_collides(
                    self.handle.0,
                    matrices,
                    meshes,
                    pointer(pairs.as_ref()),
                    margin,
                    i32::from(maximum_contacts.is_some()),
                    contacts,
                )
            }
        })
    }

    /// The pairs of instances that touch, or come within `margin` of each
    /// other: of `pairs`, or of every pair with None.
    pub fn collides(
        &self,
        instances: Option<&[MeshInstance]>,
        pairs: Option<&[[usize; 2]]>,
        margin: f64,
    ) -> Result<Vec<[usize; 2]>> {
        Ok(self.collides_reply(instances, pairs, margin, None)?.index_rows(0))
    }

    /// Where the pairs of instances that touch, or come within `margin`, do:
    /// at most `maximum_contacts` contacts a pair. Python's `collides` with
    /// `return_distance=True`.
    pub fn contacts(
        &self,
        instances: Option<&[MeshInstance]>,
        pairs: Option<&[[usize; 2]]>,
        margin: f64,
        maximum_contacts: u32,
    ) -> Result<Vec<CollisionContact>> {
        Ok(self.collides_reply(instances, pairs, margin, Some(maximum_contacts))?.contacts())
    }

    /// The signed distance between each pair of instances, every pair with
    /// None, and where: one contact a pair, in order. Pairs farther apart than
    /// `upper_bound` (None for no limit) stop early, as infinitely far.
    pub fn distances(
        &self,
        instances: Option<&[MeshInstance]>,
        pairs: Option<&[[usize; 2]]>,
        upper_bound: Option<f64>,
    ) -> Result<Vec<CollisionContact>> {
        let pairs = pair_values(pairs);
        let pairs = pairs.as_ref().map(|p| describe(p, &[p.len() / 2, 2]));
        let reply = with_instances(instances, |matrices, meshes| {
            // SAFETY: a live handle and descriptors of live arrays
            unsafe {
                ffi::trimkit_collision_scene_distances(
                    self.handle.0,
                    matrices,
                    meshes,
                    pointer(pairs.as_ref()),
                    upper_bound.unwrap_or(f64::INFINITY),
                )
            }
        })?;
        Ok(reply.contacts())
    }
}

impl fmt::Debug for CollisionScene {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CollisionScene").field("meshes", &self.len()).finish()
    }
}

// -- triangulate ---------------------------------------------------------------

/// How [`triangulate`] fills a polygon.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TriangulateEngine {
    /// mapbox/earcut.hpp's ear clipping: fastest on convex rings, and never
    /// refuses a ring.
    #[default]
    Earcut = 0,
    /// CDT's constrained Delaunay triangulation: tiles exactly with any
    /// holes, and refuses rings whose edges cross.
    Cdt = 1,
}

/// What [`triangulate`] answers: every ring's vertices stacked in order, the
/// exterior then each interior, and counter-clockwise triangles of them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Triangulation {
    pub vertices: Vec<Point2<f64>>,
    pub faces: Vec<[usize; 3]>,
}

/// Triangulate a polygon with holes.
pub fn triangulate(
    exterior: &[Point2<f64>],
    interiors: &[&[Point2<f64>]],
    engine: TriangulateEngine,
) -> Result<Triangulation> {
    let outer = describe(floats(exterior), &[exterior.len(), 2]);
    let holes: Vec<Descriptor> = interiors.iter().map(|h| describe(floats(h), &[h.len(), 2])).collect();
    let count = narrow(holes.len(), "the number of interiors")?;
    // SAFETY: descriptors of live arrays
    let reply = answer(unsafe { ffi::trimkit_triangulate(&outer, pointer(holes.first()), count, engine as i32) })?;
    Ok(Triangulation { vertices: reply.rows(0), faces: reply.index_rows(1) })
}

// -- Mesh operations -----------------------------------------------------------

/// How [`decompose`] divides a mesh, as V-HACD takes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecomposeOptions {
    /// The most hulls to answer with.
    pub maximum_hulls: u32,
    /// The most vertices each hull may have.
    pub maximum_vertices: u32,
    /// How many voxels the mesh is filled with.
    pub resolution: u32,
    /// How far, in percent of the mesh's volume, a hull may stray from it.
    pub maximum_error: f64,
}

impl Default for DecomposeOptions {
    fn default() -> Self {
        Self { maximum_hulls: 64, maximum_vertices: 64, resolution: 400_000, maximum_error: 1.0 }
    }
}

/// Decompose a closed triangle mesh into approximately convex hulls.
pub fn decompose(mesh: &Mesh, options: &DecomposeOptions) -> Result<Vec<Mesh>> {
    let hulls = narrow(options.maximum_hulls, "maximum_hulls")?;
    let hull_vertices = narrow(options.maximum_vertices, "maximum_vertices")?;
    let resolution = narrow(options.resolution, "resolution")?;
    let reply = with_meshes([mesh], |mesh, _| {
        // SAFETY: a descriptor pair of live arrays
        unsafe { ffi::trimkit_decompose(mesh, mesh.add(1), hulls, hull_vertices, resolution, options.maximum_error) }
    })?;
    Ok((0..reply.descriptors.len() / 2).map(|h| reply.mesh(2 * h)).collect())
}

/// Collapse edges by quadric error until at most `face_count` faces remain,
/// stopping before the surface moves farther than `maximum_error` (None for
/// no limit), and keeping the mesh's border where it is with `lock_border`.
pub fn simplify(mesh: &Mesh, face_count: u32, maximum_error: Option<f64>, lock_border: bool) -> Result<SourcedMesh> {
    let maximum_error = maximum_error.unwrap_or(f64::INFINITY);
    let reply = with_meshes([mesh], |mesh, _| {
        // SAFETY: a descriptor pair of live arrays
        unsafe { ffi::trimkit_simplify(mesh, mesh.add(1), face_count, maximum_error, i32::from(lock_border)) }
    })?;
    Ok(SourcedMesh { mesh: reply.mesh(0), vertex_sources: reply.indices(2) })
}

/// What [`parametrize`] answers: a mesh cut into charts along seams, so each
/// of its vertices is an input vertex (`vertex_sources`), with its place in
/// the atlas (`uv`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UvAtlas {
    pub vertex_sources: Vec<usize>,
    pub faces: Vec<[usize; 3]>,
    pub uv: Vec<Point2<f64>>,
}

/// Cut a mesh into charts and pack them into a UV atlas.
pub fn parametrize(mesh: &Mesh) -> Result<UvAtlas> {
    // SAFETY: a descriptor pair of live arrays
    let reply = with_meshes([mesh], |mesh, _| unsafe { ffi::trimkit_parametrize(mesh, mesh.add(1)) })?;
    Ok(UvAtlas { vertex_sources: reply.indices(0), faces: reply.index_rows(1), uv: reply.rows(2) })
}

/// Voxels, as [`contour`] takes them.
#[derive(Clone, Copy, Debug)]
pub enum Voxels<'a> {
    /// Filled voxels by their integer coordinates, each with an optional
    /// weight.
    Rows { rows: &'a [[i64; 3]], weights: Option<&'a [f64]> },
    /// Runs of filled voxels: a start, and how many voxels along Z it
    /// continues for; each with an optional weight.
    Runs { runs: &'a [[i64; 4]], weights: Option<&'a [f64]> },
    /// A dense volume of `shape`, C order: whether each voxel is filled.
    Occupancy { filled: &'a [bool], shape: [usize; 3] },
    /// A dense volume of `shape`, C order: each voxel's value.
    Field { values: &'a [f64], shape: [usize; 3] },
}

/// The closed surface around voxels, where their values cross `threshold`
/// (0.5 for filled voxels), in index space.
pub fn contour(voxels: Voxels<'_>, threshold: f64) -> Result<SourcedMesh> {
    let (voxels, weights) = match voxels {
        Voxels::Rows { rows, weights } => (describe(rows.as_flattened(), &[rows.len(), 3]), weights),
        Voxels::Runs { runs, weights } => (describe(runs.as_flattened(), &[runs.len(), 4]), weights),
        Voxels::Occupancy { filled, shape } => (describe(filled, &shape), None),
        Voxels::Field { values, shape } => (describe(values, &shape), None),
    };
    let weights = weights.map(|w| describe(w, &[w.len()]));
    // SAFETY: descriptors of live arrays
    let reply = answer(unsafe { ffi::trimkit_contour(&voxels, pointer(weights.as_ref()), threshold) })?;
    Ok(SourcedMesh { mesh: reply.mesh(0), vertex_sources: reply.indices(2) })
}

// -- exchange ------------------------------------------------------------------

/// Mesh compression for glTF (draco and meshopt), and SVG path data.
pub mod exchange {
    use super::*;

    /// What a draco attribute holds.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum DracoKind {
        Position = 0,
        Normal = 1,
        Texcoord = 2,
        Color = 3,
        Generic = 4,
    }

    macro_rules! draco_values {
        ($($variant:ident($t:ty)),*) => {
            /// A draco attribute's values, of the type draco stores them as:
            /// one of glTF's component types to encode, and any to decode.
            #[derive(Clone, Debug, PartialEq)]
            pub enum DracoValues { $($variant(Vec<$t>)),* }

            impl DracoValues {
                // `width` values a row
                fn describe(&self, width: usize) -> Descriptor {
                    match self { $(Self::$variant(values) => {
                        let rows = values.len() / width.max(1);
                        let shape: &[usize] = if width == 1 { &[rows] } else { &[rows, width] };
                        describe(values, shape)
                    })* }
                }

                fn read(reply: &Reply, i: usize) -> Self {
                    match reply.descriptors[i].dtype {
                        $(dtype if dtype == <$t as Element>::DTYPE => Self::$variant(reply.slice(i).to_vec()),)*
                        dtype => panic!("draco's values of dtype {dtype}"),
                    }
                }
            }
        };
    }
    draco_values!(
        I8(i8),
        U8(u8),
        I16(i16),
        U16(u16),
        I32(i32),
        U32(u32),
        F32(f32),
        I64(i64),
        U64(u64),
        F64(f64),
        Bool(bool)
    );

    /// One attribute for [`draco_encode`]: `width` values for each vertex.
    #[derive(Clone, Debug, PartialEq)]
    pub struct DracoAttribute {
        pub kind: DracoKind,
        pub width: usize,
        pub values: DracoValues,
    }

    /// Compress a glTF triangle primitive, keeping vertex order, quantizing
    /// each attribute to `quantization_bits` (0 is lossless), or each kind's
    /// default with None.
    pub fn draco_encode(
        faces: &[[usize; 3]],
        attributes: &[DracoAttribute],
        quantization_bits: Option<u32>,
    ) -> Result<Vec<u8>> {
        let face_values = int64(faces.as_flattened());
        let faces = describe(&face_values, &[faces.len(), 3]);
        let kind_values: Vec<i64> = attributes.iter().map(|a| a.kind as i64).collect();
        let kinds = describe(&kind_values, &[kind_values.len()]);
        let values: Vec<Descriptor> = attributes.iter().map(|a| a.values.describe(a.width)).collect();
        let count = narrow(values.len(), "the number of attributes")?;
        let bits = quantization_bits.map_or(Ok(-1), |bits| narrow(bits, "quantization_bits"))?;
        // SAFETY: descriptors of live arrays
        let reply = answer(unsafe { ffi::trimkit_draco_encode(&faces, pointer(values.first()), count, &kinds, bits) })?;
        Ok(reply.slice::<u8>(0).to_vec())
    }

    /// One draco attribute decoded: its unique id, which the glTF
    /// extension's `attributes` maps each name to, and `width` values for
    /// each vertex.
    #[derive(Clone, Debug, PartialEq)]
    pub struct DracoDecodedAttribute {
        pub id: u32,
        pub width: usize,
        pub values: DracoValues,
    }

    /// A draco buffer decoded: its triangles, and each attribute.
    #[derive(Clone, Debug, PartialEq)]
    pub struct DracoMesh {
        pub faces: Vec<[usize; 3]>,
        pub attributes: Vec<DracoDecodedAttribute>,
    }

    /// Decompress one glTF draco buffer. Draco runs in trimkit's sandbox.
    pub fn draco_decode(buffer: &[u8]) -> Result<DracoMesh> {
        let descriptor = describe(buffer, &[buffer.len()]);
        // SAFETY: a descriptor of a live array
        let reply = answer(unsafe { ffi::trimkit_draco_decode(&descriptor) })?;
        let attributes = (reply.slice::<i64>(1).iter().enumerate())
            .map(|(k, &id)| DracoDecodedAttribute {
                id: id as u32,
                width: match reply.descriptors[k + 2] {
                    Descriptor { ndim: 2, shape, .. } => shape[1],
                    _ => 1,
                },
                values: DracoValues::read(&reply, k + 2),
            })
            .collect();
        Ok(DracoMesh { faces: reply.index_rows(0), attributes })
    }

    /// How a meshopt bufferView is encoded: the extension's `mode`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum MeshoptMode {
        Attributes = 0,
        Triangles = 1,
        Indices = 2,
    }

    /// What a meshopt bufferView's bytes are filtered by: the extension's
    /// `filter`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum MeshoptFilter {
        #[default]
        None = 0,
        Octahedral = 1,
        Quaternion = 2,
        Exponential = 3,
        Color = 4,
    }

    /// Compress a glTF bufferView of elements of `stride` bytes.
    pub fn meshopt_encode(view: &[u8], stride: usize, mode: MeshoptMode) -> Result<Vec<u8>> {
        let descriptor = describe(view, &[view.len() / stride.max(1), stride]);
        // SAFETY: a descriptor of a live array
        let reply = answer(unsafe { ffi::trimkit_meshopt_encode(&descriptor, mode as u32) })?;
        Ok(reply.slice::<u8>(0).to_vec())
    }

    /// Decompress a glTF meshopt bufferView of `count` elements of `stride`
    /// bytes.
    pub fn meshopt_decode(
        buffer: &[u8],
        count: usize,
        stride: usize,
        mode: MeshoptMode,
        filter: MeshoptFilter,
    ) -> Result<Vec<u8>> {
        let descriptor = describe(buffer, &[buffer.len()]);
        let (count, stride) = (narrow(count, "count")?, narrow(stride, "stride")?);
        // SAFETY: a descriptor of a live array
        let reply =
            answer(unsafe { ffi::trimkit_meshopt_decode(&descriptor, count, stride, mode as u32, filter as u32) })?;
        Ok(reply.slice::<u8>(0).to_vec())
    }

    /// One piece of an SVG path, by the indices of the vertices it is drawn
    /// with.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum SvgSegment {
        /// A straight line.
        Line { start: usize, end: usize },
        /// A quadratic Bezier curve.
        Quadratic { start: usize, control: usize, end: usize },
        /// A cubic Bezier curve.
        Cubic { start: usize, controls: [usize; 2], end: usize },
        /// A circular arc of at most 120 degrees, through the vertex halfway
        /// along it, about `center`.
        Arc { start: usize, middle: usize, end: usize, center: Point2<f64> },
        /// An elliptical arc of at most 120 degrees: exactly a rational
        /// quadratic Bezier curve, its control vertex of `weight`.
        Conic { start: usize, control: usize, end: usize, weight: f64 },
    }

    /// SVG path data as vertices, and the segments drawn with them.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct SvgPath {
        pub vertices: Vec<Point2<f64>>,
        pub segments: Vec<SvgSegment>,
    }

    /// Parse SVG path data, keeping everything before an error, as an SVG
    /// renderer does.
    pub fn svg_parse(path: &str) -> Result<SvgPath> {
        let descriptor = describe(path.as_bytes(), &[path.len()]);
        // SAFETY: a descriptor of a live array
        let reply = answer(unsafe { ffi::trimkit_svg_parse(&descriptor) })?;
        // the door's columns: each segment's kind, four vertices (-1 for none) and two values
        let (kinds, points, data) = (reply.slice::<u8>(1), reply.slice::<i64>(2), reply.slice::<f64>(3));
        let segment = |s: usize| {
            let [start, a, b, end] = std::array::from_fn(|k| points[4 * s + k] as usize);
            let [x, y] = [data[2 * s], data[2 * s + 1]];
            match kinds[s] {
                0 => SvgSegment::Line { start, end },
                1 => SvgSegment::Quadratic { start, control: a, end },
                2 => SvgSegment::Cubic { start, controls: [a, b], end },
                3 => SvgSegment::Arc { start, middle: a, end, center: Point2::new(x, y) },
                4 => SvgSegment::Conic { start, control: a, end, weight: x },
                kind => panic!("an SVG segment of kind {kind}"),
            }
        };
        Ok(SvgPath { vertices: reply.rows(0), segments: (0..kinds.len()).map(segment).collect() })
    }

    /// Write a path back as SVG path data with `digits` significant digits, 1
    /// to 17: the inverse of [`svg_parse`].
    pub fn svg_string(path: &SvgPath, digits: u32) -> Result<String> {
        // the door's columns, -1 for no vertex
        let (mut kinds, mut points, mut data) = (Vec::<u8>::new(), Vec::<i64>::new(), Vec::<f64>::new());
        for segment in &path.segments {
            let at = |v: usize| v as i64;
            let (kind, row, values) = match *segment {
                SvgSegment::Line { start, end } => (0, [at(start), -1, -1, at(end)], [0.0, 0.0]),
                SvgSegment::Quadratic { start, control, end } => (1, [at(start), at(control), -1, at(end)], [0.0; 2]),
                SvgSegment::Cubic { start, controls: [a, b], end } => (2, [at(start), at(a), at(b), at(end)], [0.0; 2]),
                SvgSegment::Arc { start, middle, end, center } => {
                    (3, [at(start), at(middle), -1, at(end)], [center.x, center.y])
                }
                SvgSegment::Conic { start, control, end, weight } => {
                    (4, [at(start), at(control), -1, at(end)], [weight, 0.0])
                }
            };
            kinds.push(kind);
            points.extend(row);
            data.extend(values);
        }
        let count = path.segments.len();
        let vertices = describe(floats(&path.vertices), &[path.vertices.len(), 2]);
        let (kinds, points, data) =
            (describe(&kinds, &[count]), describe(&points, &[count, 4]), describe(&data, &[count, 2]));
        let digits = narrow(digits, "digits")?;
        // SAFETY: descriptors of live arrays
        let reply = answer(unsafe { ffi::trimkit_svg_string(&vertices, &kinds, &points, &data, digits) })?;
        Ok(reply.text(0))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_door_is_this_version() {
        // SAFETY: no arguments
        let reply = super::answer(unsafe { super::ffi::trimkit_version() }).unwrap();
        assert_eq!(reply.text(0), super::VERSION);
    }
}
