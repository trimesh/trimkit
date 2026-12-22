// rays.py's field of 64 spinning shapes, in Rust: three BVHs and one
// `intersect` call, each hit shaded by its face's normal into rays.ppm.
// cargo run --release --example rays
use std::time::Instant;
use trimkit::nalgebra::{Matrix4, Point3, Rotation3, Unit, Vector3};
use trimkit::{Mesh, MeshInstance, RayScene, Voxels};

const SIDE: usize = 8;
const WIDTH: usize = 960;
const HEIGHT: usize = 540;
// each mesh's color: bone, and the tori hot
const COLORS: [[f64; 3]; 3] = [[216.0, 208.0, 194.0], [224.0, 40.0, 122.0], [216.0, 208.0, 194.0]];

// a shape about a metre across from its signed distance, by marching cubes
fn shape(distance: impl Fn(Vector3<f64>) -> f64) -> trimkit::Result<Mesh> {
    const N: usize = 32;
    let at = |i: f64| (i + 0.5) / N as f64 - 0.5;
    let sample = |i: usize| -distance([i / N / N, i / N % N, i % N].map(|c| at(c as f64)).into());
    let values: Vec<f64> = (0..N * N * N).map(sample).collect();
    let field = Voxels::Field { values: &values, shape: [N; 3] };
    let mut surface = trimkit::contour(field, 0.0)?.mesh;
    surface.vertices.iter_mut().for_each(|v| *v = v.map(at));
    Ok(surface)
}

fn main() -> trimkit::Result<()> {
    // a sphere, a torus and a cube, each BVH built once
    let shapes = [
        shape(|p| p.norm() - 0.38)?,
        shape(|p| Vector3::new(p.xy().norm() - 0.3, p.z, 0.0).norm() - 0.12)?,
        shape(|p| p.abs().max() - 0.275)?,
    ];
    let scene = RayScene::new(&shapes)?;

    // the field: 8 x 8 shapes a metre apart, each turned about its own axis at its own rate
    let instances: Vec<MeshInstance> = (0..SIDE * SIDE)
        .map(|i| {
            let axis = Unit::new_normalize(Vector3::new((i as f64).sin(), (i as f64).cos(), 0.5));
            let turn = Rotation3::from_axis_angle(&axis, 0.5 + 0.3 * (i % 5) as f64);
            let place = Vector3::new((i % SIDE) as f64 - 3.5, (i / SIDE) as f64 - 3.5, 0.0);
            MeshInstance { mesh: i % 3, matrix: Matrix4::new_translation(&place) * turn.to_homogeneous() }
        })
        .collect();

    // a pinhole camera looking at the origin, z up, 40 degrees tall: one ray per pixel
    let eye = Point3::new(0.0, -7.5, 6.0);
    let forward = -eye.coords.normalize();
    let right = forward.cross(&Vector3::z()).normalize();
    let up = right.cross(&forward);
    let scale = 20f64.to_radians().tan() / HEIGHT as f64;
    let directions: Vec<Vector3<f64>> = (0..WIDTH * HEIGHT)
        .map(|p| {
            let [x, y] = [p % WIDTH, p / WIDTH].map(|c| 2.0 * c as f64 + 1.0);
            forward + scale * ((x - WIDTH as f64) * right + (HEIGHT as f64 - y) * up)
        })
        .collect();

    let tic = Instant::now();
    let hits = scene.intersect(&[eye], &directions, Some(&instances), Some(1))?;
    let seconds = tic.elapsed().as_secs_f64();

    // each hit face's normal, turned by its instance, lit from up and to the left
    let light = Vector3::new(-1.0, -1.0, 2.0).normalize();
    let mut image = [13u8, 12, 11].repeat(WIDTH * HEIGHT);
    for hit in &hits {
        let MeshInstance { mesh, matrix } = instances[hit.instance];
        let [a, b, c] = shapes[mesh].faces[hit.face].map(|v| shapes[mesh].vertices[v]);
        let normal = matrix.fixed_view::<3, 3>(0, 0) * (b - a).cross(&(c - a)).normalize();
        let lit = 0.25 + 0.75 * normal.dot(&light).clamp(0.0, 1.0);
        image[3 * hit.ray..3 * hit.ray + 3].copy_from_slice(&COLORS[mesh].map(|c| (c * lit) as u8));
    }
    let header = format!("P6\n{WIDTH} {HEIGHT}\n255\n");
    std::fs::write("rays.ppm", [header.as_bytes(), &image].concat()).expect("rays.ppm written");
    let (rays, faces) = (directions.len(), shapes.iter().map(|s| s.faces.len()).sum::<usize>());
    let (ms, rate) = (seconds * 1e3, rays as f64 / seconds / 1e6);
    println!("{rays} rays against {} instances of {faces} faces in {ms:.1} ms: {rate:.1} M rays/s", instances.len());
    Ok(())
}
