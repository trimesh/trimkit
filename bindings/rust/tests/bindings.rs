// What the Rust crate adds to the door: nalgebra's columns sent as the door's
// rows, usize indices as int64, each answer's columns as Rust's types, and the
// door's refusals as Errors. What the door answers is held to the Python
// package by check/wasm/test_wasm.py.

use trimkit::exchange::{self, DracoAttribute, DracoKind, DracoValues, SvgSegment};
use trimkit::nalgebra::{Matrix4, Point2, Point3, Vector3};
use trimkit::{
    Boxes, CollisionScene, ConvexMeshes, ErrorKind, Mesh, MeshInstance, RayScene, TriangulateEngine, Voxels,
};

fn tetrahedron() -> Mesh {
    Mesh {
        vertices: vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
            Point3::new(0.0, 0.0, 1.0),
        ],
        faces: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    }
}

#[test]
fn an_instance_is_placed_by_nalgebras_matrix() {
    let scene = RayScene::new([&tetrahedron()]).unwrap();
    assert_eq!(scene.len(), 1);
    // one instance, moved 5 along x: a translation is in nalgebra's last column
    let moved = [MeshInstance { mesh: 0, matrix: Matrix4::new_translation(&Vector3::new(5.0, 0.0, 0.0)) }];
    let down = [Vector3::new(0.0, 0.0, -1.0)];
    let hits = scene.intersect(&[Point3::new(5.2, 0.2, 2.0)], &down, Some(&moved), None).unwrap();
    assert_eq!(hits.iter().map(|h| (h.ray, h.instance)).collect::<Vec<_>>(), [(0, 0), (0, 0)]);
    assert!((hits[0].distance - 1.4).abs() < 1e-12 && (hits[1].distance - 2.0).abs() < 1e-12);
    assert_eq!(scene.intersect_any(&[Point3::new(0.2, 0.2, 2.0)], &down, Some(&moved)).unwrap(), [false]);
    let bounds = scene.boxes(Some(&moved)).unwrap().bounds();
    assert_eq!(bounds, [Point3::new(5.0, 0.0, 0.0), Point3::new(6.0, 1.0, 1.0)]);
}

#[test]
fn a_refusal_is_an_error_with_pythons_reason() {
    let mesh = Mesh { faces: vec![[0, 1, 4]], ..tetrahedron() };
    let error = RayScene::new([&mesh]).err().unwrap();
    assert_eq!(error.kind, ErrorKind::InvalidArgument);
    assert_eq!(error.message, "meshes[0][1] index a vertex out of range at row 0");
    // an index past i64::MAX, which the door reads as negative
    let mesh = Mesh { faces: vec![[0, 1, usize::MAX]], ..tetrahedron() };
    assert_eq!(RayScene::new([&mesh]).err().unwrap().kind, ErrorKind::InvalidArgument);
}

#[test]
fn threads_share_one_scene() {
    let scene = CollisionScene::new([&tetrahedron()], ConvexMeshes::All).unwrap();
    std::thread::scope(|scope| {
        for thread in 0..8 {
            let scene = &scene;
            scope.spawn(move || {
                for round in 0..50 {
                    let apart = 0.5 + f64::from(thread * 50 + round) / 100.0;
                    let placed = [Matrix4::identity(), Matrix4::new_translation(&Vector3::new(apart, 0.0, 0.0))]
                        .map(|matrix| MeshInstance { mesh: 0, matrix });
                    let pairs = scene.collides(Some(&placed), None, 0.0).unwrap();
                    assert_eq!(pairs.len(), usize::from(apart <= 1.0));
                    let contacts = scene.contacts(Some(&placed), None, 0.0, 1).unwrap();
                    assert_eq!(contacts.len(), pairs.len());
                    if apart < 1.0 {
                        // two convex solids: no faces, and a depth
                        assert_eq!((contacts[0].pair, contacts[0].faces), ([0, 1], [None, None]));
                        assert!(contacts[0].distance < 0.0);
                    }
                }
            });
        }
    });
}

#[test]
fn a_pair_past_the_upper_bound_is_infinitely_far() {
    let scene = CollisionScene::new([&tetrahedron()], ConvexMeshes::Never).unwrap();
    let placed = [Matrix4::identity(), Matrix4::new_translation(&Vector3::new(9.0, 0.0, 0.0))]
        .map(|matrix| MeshInstance { mesh: 0, matrix });
    let [near] = scene.distances(Some(&placed), None, None).unwrap()[..] else { panic!("one pair") };
    assert!((near.distance - 8.0).abs() < 1e-12 && near.faces.iter().all(Option::is_some));
    let [far] = scene.distances(Some(&placed), Some(&[[0, 1]]), Some(1.0)).unwrap()[..] else { panic!("one pair") };
    assert_eq!((far.distance, far.faces), (f64::INFINITY, [None, None]));
    assert!(far.normal.x.is_nan());
}

#[test]
fn boxes_come_back_as_given() {
    let given = [
        [Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 1.0, 1.0)],
        [Point3::new(2.0, 2.0, 2.0), Point3::new(3.0, 3.0, 3.0)],
    ];
    let tree = Boxes::new(&given).unwrap();
    assert_eq!(tree.boxes(), given);
    assert_eq!(tree.intersection_many(&given).unwrap(), [[0, 0], [1, 1]]);
    let nearest = tree.nearest_many(&given[..1], 2).unwrap();
    assert_eq!(nearest.iter().map(|n| [n.query, n.index]).collect::<Vec<_>>(), [[0, 0], [0, 1]]);
    assert_eq!(nearest[0].distance, 0.0);
    let empty = Boxes::<2>::new(&[]).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.bounds()[0].x, f64::INFINITY);
}

#[test]
fn a_polygon_with_a_hole_is_triangulated() {
    let square = [Point2::new(0.0, 0.0), Point2::new(4.0, 0.0), Point2::new(4.0, 4.0), Point2::new(0.0, 4.0)];
    let hole = [Point2::new(1.0, 1.0), Point2::new(1.0, 3.0), Point2::new(3.0, 3.0), Point2::new(3.0, 1.0)];
    let trimkit::Triangulation { vertices, faces } =
        trimkit::triangulate(&square, &[&hole], TriangulateEngine::Cdt).unwrap();
    assert_eq!(vertices.len(), 8);
    let area: f64 =
        faces.iter().map(|&[a, b, c]| (vertices[b] - vertices[a]).perp(&(vertices[c] - vertices[a])) / 2.0).sum();
    assert_eq!(area, 12.0);
}

#[test]
fn a_voxel_is_a_closed_surface() {
    let surface = trimkit::contour(Voxels::Occupancy { filled: &[true], shape: [1, 1, 1] }, 0.5).unwrap();
    let rows = trimkit::contour(Voxels::Rows { rows: &[[0, 0, 0]], weights: None }, 0.5).unwrap();
    assert_eq!(surface.mesh.faces.len(), rows.mesh.faces.len());
    assert!(!surface.mesh.faces.is_empty());
    assert_eq!(surface.vertex_sources, vec![0; surface.mesh.vertices.len()]);
}

#[test]
fn a_mesh_is_simplified_and_parametrized() {
    let mesh = tetrahedron();
    let simplified = trimkit::simplify(&mesh, 4, None, false).unwrap();
    assert_eq!(simplified.mesh.faces.len(), 4);
    assert!(simplified.vertex_sources.iter().all(|&s| s < 4));
    let atlas = trimkit::parametrize(&mesh).unwrap();
    assert_eq!(atlas.faces.len(), 4);
    assert_eq!(atlas.uv.len(), atlas.vertex_sources.len());
    let hulls = trimkit::decompose(&mesh, &trimkit::DecomposeOptions::default()).unwrap();
    assert!(!hulls.is_empty());
    // a hull is a mesh, as a scene takes one
    assert_eq!(RayScene::new(&hulls).unwrap().len(), hulls.len());
}

#[test]
fn draco_gives_back_what_it_was_given() {
    let mesh = tetrahedron();
    let positions: Vec<f32> = mesh.vertices.iter().flat_map(|p| [p.x as f32, p.y as f32, p.z as f32]).collect();
    let position = DracoAttribute { kind: DracoKind::Position, width: 3, values: DracoValues::F32(positions.clone()) };
    let buffer = exchange::draco_encode(&mesh.faces, &[position], Some(0)).unwrap();
    let decoded = exchange::draco_decode(&buffer).unwrap();
    assert_eq!(decoded.faces, mesh.faces);
    assert_eq!((decoded.attributes[0].width, &decoded.attributes[0].values), (3, &DracoValues::F32(positions)));
}

#[test]
fn meshopt_gives_back_what_it_was_given() {
    let view: Vec<u8> = (0..64u8).collect();
    let buffer = exchange::meshopt_encode(&view, 8, exchange::MeshoptMode::Attributes).unwrap();
    let decoded =
        exchange::meshopt_decode(&buffer, 8, 8, exchange::MeshoptMode::Attributes, exchange::MeshoptFilter::None)
            .unwrap();
    assert_eq!(decoded, view);
}

#[test]
fn svg_gives_back_what_it_was_given() {
    let path = exchange::svg_parse("M 0 0 L 1 0 Q 2 0 2 1 A 1 1 0 0 1 4 1").unwrap();
    assert_eq!(path.segments[0], SvgSegment::Line { start: 0, end: 1 });
    assert_eq!(path.segments[1], SvgSegment::Quadratic { start: 1, control: 2, end: 3 });
    // the same vertices and segments, but an arc's center, which parsing finds, within rounding
    let again = exchange::svg_parse(&exchange::svg_string(&path, 17).unwrap()).unwrap();
    assert_eq!((&again.vertices, again.segments.len()), (&path.vertices, path.segments.len()));
    for (first, second) in path.segments.iter().zip(&again.segments) {
        match (first, second) {
            (SvgSegment::Arc { center, .. }, SvgSegment::Arc { center: again, .. }) => {
                assert!((center - again).norm() < 1e-12)
            }
            _ => assert_eq!(first, second),
        }
    }
}
