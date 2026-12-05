//! Planar faces with many loops (`SmBrep::CreateFacesWithCurves`, through
//! `SmApiCreatePlanarFaces` and the linear sweep's caps): a rectangle with N circular
//! holes on a grid, swept, has the two cap faces with N + 1 loops each, N hole walls and
//! four rectangle walls; loops given innermost first and out of order land in the right
//! faces. The face search the faces' creation uses must not change any of it.
//!
//! Added by Alp Lab AB, 2026-12-05 (the search is also checked against the full scan in
//! `topology::brep::p8`'s unit tests).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)] // test helpers

use std::f64::consts::PI;

use solidcore::curve::curve::Curve;
use solidcore::geom::attribute::{AttributeStore, ObjectKey};
use solidcore::mass::integrator::properties::{brep_volume, face_area, PropertyAttributes};
use solidcore::math::{Point3, Vec3};
use solidcore::primitive::api_curves::{create_circle, create_line_segment};
use solidcore::primitive::api_trim_ops::create_planar_faces;
use solidcore::sweep::api_brep::create_linear_sweep;
use solidcore::topology::face::p2 as fp2;
use solidcore::topology::integrity::check;
use solidcore::{Brep, Kernel};

/// The closed rectangle `[x0, x1] x [y0, y1]` in z = 0 as line segments.
fn rectangle(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Curve> {
    let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
    (0..4)
        .map(|i| {
            let (ax, ay) = corners[i];
            let (bx, by) = corners[(i + 1) % 4];
            Curve::from(
                create_line_segment(Point3::new(ax, ay, 0.0), Point3::new(bx, by, 0.0)).unwrap(),
            )
        })
        .collect()
}

fn circle(x: f64, y: f64, r: f64) -> Curve {
    Curve::from(create_circle(Point3::new(x, y, 0.0), r).unwrap())
}

/// The centres of `n` cells (10 units square) of a grid `side` cells across, `side`
/// being at least 1.
fn cells(n: usize) -> (Vec<(f64, f64)>, usize) {
    let side = (1..=n.max(1)).find(|s| s * s >= n).unwrap_or(1);
    let centres = (0..n)
        .map(|i| {
            (
                10.0 * (i % side) as f64 + 5.0,
                10.0 * (i / side) as f64 + 5.0,
            )
        })
        .collect();
    (centres, side)
}

/// A rectangle with `n` circular holes of radius 2 on a grid: the curves and the side of
/// the rectangle in 10-unit cells.
fn holed_plate(n: usize) -> (Vec<Curve>, usize) {
    let (centres, side) = cells(n);
    let extent = 10.0 * side as f64;
    let mut curves = rectangle(0.0, 0.0, extent, extent);
    curves.extend(centres.iter().map(|&(x, y)| circle(x, y, 2.0)));
    (curves, side)
}

fn loop_counts(b: &Brep) -> Vec<usize> {
    let mut counts: Vec<usize> = b
        .face_list()
        .iter()
        .map(|&f| fp2::loops(b, f, false, None).unwrap().len())
        .collect();
    counts.sort_unstable();
    counts
}

fn volume(k: &Kernel, b: &mut Brep) -> f64 {
    let store = AttributeStore::default();
    let attrs = PropertyAttributes {
        store: &store,
        key_of: &|_| ObjectKey(0),
    };
    brep_volume(k, b, 1e-6, &attrs).unwrap()
}

#[test]
fn a_swept_plate_with_holes_has_its_caps_and_hole_walls() {
    for n in [0, 1, 7, 64] {
        let mut k = Kernel::default();
        let (curves, side) = holed_plate(n);
        let refs: Vec<Option<&Curve>> = curves.iter().map(Some).collect();
        let mut b = create_linear_sweep(&mut k, &refs, Vec3::new(0.0, 0.0, 1.0), 2.0, true)
            .unwrap_or_else(|e| panic!("{n} holes: {e:?}"));
        check(&b).unwrap_or_else(|e| panic!("{n} holes: {e:?}"));

        // four rectangle walls and a wall per hole with one loop; two caps with a loop
        // for the rectangle and one per hole
        let mut expected = vec![1; 4 + n];
        expected.extend([n + 1, n + 1]);
        expected.sort_unstable();
        assert_eq!(loop_counts(&b), expected, "{n} holes");

        // the walls' areas tell the rectangle's from the holes', and the caps' the
        // holes taken out of them
        let extent = 10.0 * side as f64;
        let (mut rect_walls, mut hole_walls, mut caps) = (0, 0, 0);
        for f in b.face_list().to_vec() {
            let area = face_area(&k, &mut b, f, 1e-9).unwrap();
            let loops = fp2::loops(&b, f, false, None).unwrap().len();
            if loops == n + 1 && (area - (extent * extent - n as f64 * 4.0 * PI)).abs() < 1e-6 {
                caps += 1;
            } else if (area - 2.0 * extent).abs() < 1e-6 {
                rect_walls += 1;
            } else if (area - 2.0 * 2.0 * PI * 2.0).abs() < 1e-6 {
                hole_walls += 1;
            } else {
                panic!("{n} holes: a face of area {area} with {loops} loops");
            }
        }
        assert_eq!((caps, rect_walls, hole_walls), (2, 4, n), "{n} holes");

        let expected_volume = 2.0 * (extent * extent - n as f64 * 4.0 * PI);
        let v = volume(&k, &mut b).abs();
        assert!(
            (v - expected_volume).abs() < 1e-4 * expected_volume,
            "{n} holes: volume {v} vs {expected_volume}"
        );
    }
}

#[test]
fn planar_faces_of_loops_given_innermost_first_nest_correctly() {
    // a rectangle, a hole in it, a square in the hole, a hole in the square and a
    // square in that, given out of order
    let mut curves = rectangle(-1.0, -1.0, 1.0, 1.0);
    curves.push(circle(0.0, 0.0, 8.0));
    curves.extend(rectangle(-10.0, -10.0, 10.0, 10.0));
    curves.extend(rectangle(-5.0, -5.0, 5.0, 5.0));
    curves.push(circle(0.0, 0.0, 2.0));
    let mut k = Kernel::default();
    let mut b = create_planar_faces(&mut k, &curves).unwrap();
    // (no `check`: after `create_planar_faces` deletes a face, upstream's integrity check
    // reports "cached face shell" NotFound for the deleted face, in the unmodified
    // v1.0.1 as well: an upstream quirk to report separately)
    assert_eq!(loop_counts(&b), [1, 2, 2]);
    let mut areas: Vec<f64> = b
        .face_list()
        .to_vec()
        .into_iter()
        .map(|f| face_area(&k, &mut b, f, 1e-9).unwrap())
        .collect();
    areas.sort_by(f64::total_cmp);
    let expected = [4.0, 100.0 - 4.0 * PI, 400.0 - 64.0 * PI];
    for (a, e) in areas.iter().zip(expected) {
        assert!((a - e).abs() < 1e-6, "{areas:?} vs {expected:?}");
    }
}

#[test]
fn islands_in_holes_land_in_their_holes_faces() {
    for n in [1, 7, 16] {
        let (centres, side) = cells(n);
        let extent = 10.0 * side as f64;
        // the islands first, then the holes, then the rectangle
        let mut curves: Vec<Curve> = centres.iter().map(|&(x, y)| circle(x, y, 2.0)).collect();
        curves.extend(centres.iter().map(|&(x, y)| circle(x, y, 4.0)));
        curves.extend(rectangle(0.0, 0.0, extent, extent));
        let mut k = Kernel::default();
        let mut b = create_planar_faces(&mut k, &curves).unwrap();
        // (no `check`: the same upstream integrity quirk as in the test above)

        let mut expected = vec![1; n];
        expected.push(n + 1);
        assert_eq!(loop_counts(&b), expected, "{n} islands");

        let mut areas: Vec<f64> = b
            .face_list()
            .to_vec()
            .into_iter()
            .map(|f| face_area(&k, &mut b, f, 1e-9).unwrap())
            .collect();
        areas.sort_by(f64::total_cmp);
        let plate = extent * extent - n as f64 * 16.0 * PI;
        for island in areas.iter().take(n) {
            assert!((island - 4.0 * PI).abs() < 1e-6, "{n} islands: {areas:?}");
        }
        assert!(
            (areas[n] - plate).abs() < 1e-6,
            "{n} islands: {areas:?} (plate {plate})"
        );
    }
}
