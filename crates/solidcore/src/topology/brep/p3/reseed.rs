//! The reseeding of a store's `SmTopology` records before an edit that notifies
//! under identities of its own (`kernel_named_edit`, the heal path's arena state).
//!
//! Not upstream. Every such edit starts from a default record for each live object of
//! the B-rep (and for the B-rep itself) and nothing else, whatever the store held. Doing
//! that from scratch visits every object and every record per edit; the scoped reseed
//! visits only what changed since the previous one, and leaves exactly the same map.
//!
//! Why it is the same map. A reseed ends by noting, in the store, the B-rep value (its
//! scope tag), how many slots and removals each of its arenas had then, and that the
//! store then held default records for exactly the live objects. From then on the store
//! notes every key it hands out for writing or adds ([`topo::NotifyRecords`]), and drops
//! the note for any change it cannot follow. The next reseed of the same value then
//! needs to look at only:
//!
//! - the noted keys (a record may differ from the default, or be new, or be foreign to
//!   the B-rep): each is reset if it is still the key of a live object, else removed;
//! - the slots removed since (arenas log them, and only `remove` empties a slot, for
//!   good): their keys are removed;
//! - the slots appended since: each live one gets a default record.
//!
//! Every other key was a live object's key with a default record at the mark, is still
//! live (a slot empties only through the log) and was not written. The B-rep's own
//! record is reset too. A value that is not the marked one, an arena that shrank (a
//! rollback gives the B-rep a new scope tag, so this is a guard only), or a store that
//! lost its note, is reseeded in full. Debug builds check the scoped result against the
//! full key set.

use std::sync::Arc;

use super::{entities, is_live, kind_entity, slot_counts, KINDS};
use crate::error::EntityRef;
use crate::geom::attribute::ObjectKey;
use crate::geom::object::ObjectRef;
use crate::kernel::fast_path_stats::{self, Counter};
use crate::topology::topology::{self as topo, ScopeMark};
use crate::topology::Brep;

/// How a store names the objects of a B-rep.
pub(super) struct Scheme<'a> {
    /// What tells this naming from another in a store's mark.
    pub(super) domain: u64,
    /// The key of the B-rep's own record.
    pub(super) brep_key: ObjectKey,
    /// The key of each object.
    pub(super) key_of: &'a dyn Fn(EntityRef) -> ObjectRef,
    /// The object a key names (the inverse of `key_of`, `None` for any other key).
    pub(super) decode: &'a dyn Fn(ObjectKey) -> Option<EntityRef>,
}

/// The number of removals each arena of `b` has logged.
fn removal_counts(b: &Brep) -> [usize; KINDS] {
    [
        b.regions().removed_count(),
        b.shells().removed_count(),
        b.faceuses().removed_count(),
        b.faces().removed_count(),
        b.loopuses().removed_count(),
        b.loops().removed_count(),
        b.edgeuses().removed_count(),
        b.edges().removed_count(),
        b.vertexuses().removed_count(),
        b.vertices().removed_count(),
    ]
}

/// The indices of the objects of kind `kind` removed after the first `mark` removals.
fn removed_since(b: &Brep, kind: usize, mark: usize) -> &[u32] {
    match kind {
        0 => b.regions().removed_since(mark),
        1 => b.shells().removed_since(mark),
        2 => b.faceuses().removed_since(mark),
        3 => b.faces().removed_since(mark),
        4 => b.loopuses().removed_since(mark),
        5 => b.loops().removed_since(mark),
        6 => b.edgeuses().removed_since(mark),
        7 => b.edges().removed_since(mark),
        8 => b.vertexuses().removed_since(mark),
        _ => b.vertices().removed_since(mark),
    }
}

/// The keys a reseed of `b` leaves, ascending: the B-rep's and each live object's.
fn full_keys(b: &Brep, scheme: &Scheme<'_>) -> Vec<ObjectKey> {
    // The B-rep first: kernel keys (kind 0) and `entities` (by kind, then slot) come
    // out ascending, so the sort is skipped, as it gives the same vector either way.
    let mut keys: Vec<ObjectKey> = std::iter::once(scheme.brep_key)
        .chain(entities(b).map(|e| (scheme.key_of)(e).key))
        .collect();
    if !keys.is_sorted() {
        keys.sort_unstable();
    }
    keys.dedup();
    keys
}

/// Leaves `records` with a default record for every object of `b` and for the B-rep,
/// whatever it held before (`scoped`: visiting only what changed since the last reseed
/// of this value, when the store remembers it).
pub(super) fn reseed(
    records: &mut topo::NotifyRecords,
    b: &mut Brep,
    scheme: &Scheme<'_>,
    scoped: bool,
) {
    if !scoped {
        full(records, b, scheme);
        return;
    }
    let instance = b.scope_tag();
    let slots = slot_counts(b);
    let removed = removal_counts(b);
    let usable = records.scope_mark().is_some_and(|m| {
        m.domain == scheme.domain
            && Arc::ptr_eq(&m.instance, &instance)
            && m.slots.iter().zip(&slots).all(|(then, now)| then <= now)
            && m.removed
                .iter()
                .zip(&removed)
                .all(|(then, now)| then <= now)
    });
    if usable {
        incremental(records, b, scheme, &slots);
        #[cfg(debug_assertions)]
        cross_check(records, b, scheme);
    } else {
        full(records, b, scheme);
    }
    records.set_scope(ScopeMark {
        domain: scheme.domain,
        instance,
        slots,
        removed,
    });
}

/// Every record visited: a default record per object, the rest dropped.
fn full(records: &mut topo::NotifyRecords, b: &Brep, scheme: &Scheme<'_>) {
    let keys = full_keys(b, scheme);
    let before = records.len();
    // (both ascending: `retain` visits the records in key order)
    let mut next = 0;
    records.retain(|key, record| {
        while keys.get(next).is_some_and(|k| k < key) {
            next += 1;
        }
        let keep = keys.get(next) == Some(key);
        *record = topo::Topology::default();
        keep
    });
    if records.len() != keys.len() {
        for &key in &keys {
            records.or_default(key);
        }
    }
    fast_path_stats::add(Counter::RecordsVisited, before.saturating_add(keys.len()));
}

/// The scoped reseed (see the module comment): `slots` are `b`'s slot counts now.
fn incremental(
    records: &mut topo::NotifyRecords,
    b: &Brep,
    scheme: &Scheme<'_>,
    slots: &[usize; KINDS],
) {
    let (map, mark, dirty) = records.reseed_access();
    let Some(mark) = mark else {
        return;
    };
    let live = |key: ObjectKey| {
        key == scheme.brep_key
            || (scheme.decode)(key)
                .is_some_and(|e| b.is_live_entity(e) && (scheme.key_of)(e).key == key)
    };
    let mut visited = dirty.len();
    for key in dirty {
        if live(key) {
            map.insert(key, topo::Topology::default());
        } else {
            map.remove(&key);
        }
    }
    for kind in 0..KINDS {
        for &index in removed_since(b, kind, mark.removed.get(kind).copied().unwrap_or(0)) {
            visited = visited.saturating_add(1);
            map.remove(&(scheme.key_of)(kind_entity(kind, index)).key);
        }
        let from = mark.slots.get(kind).copied().unwrap_or(0);
        let to = slots.get(kind).copied().unwrap_or(0);
        for index in (from..to).map_while(|i| u32::try_from(i).ok()) {
            visited = visited.saturating_add(1);
            let key = (scheme.key_of)(kind_entity(kind, index)).key;
            if is_live(b, kind, index) {
                map.insert(key, topo::Topology::default());
            } else {
                map.remove(&key);
            }
        }
    }
    map.insert(scheme.brep_key, topo::Topology::default());
    fast_path_stats::add(Counter::RecordsVisited, visited.saturating_add(1));
}

/// Debug builds: the scoped reseed left exactly what the full one does.
#[cfg(debug_assertions)]
fn cross_check(records: &topo::NotifyRecords, b: &Brep, scheme: &Scheme<'_>) {
    let keys = full_keys(b, scheme);
    debug_assert!(
        records.len() == keys.len()
            && records.keys().eq(keys.iter())
            && records.values().all(|r| *r == topo::Topology::default()),
        "the scoped reseed of the notify records differs from the full one"
    );
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use crate::curve::curve::Curve;
    use crate::kernel::{fast_path_stats, Kernel};
    use crate::math::{Point3, Vec3};
    use crate::primitive::api_curves::{create_circle, create_line_segment};
    use crate::sweep::api_brep::create_linear_sweep;
    use crate::topology::loopuse;
    use crate::topology::Brep;

    /// A rectangle with `n` circular holes of radius 2 on a grid of 10-unit cells.
    fn holed_plate(n: usize) -> Vec<Curve> {
        let side = (1..=n.max(1)).find(|s| s * s >= n).unwrap_or(1);
        let extent = 10.0 * side as f64;
        let line = |a: [f64; 2], b: [f64; 2]| {
            Curve::from(
                create_line_segment(Point3::new(a[0], a[1], 0.0), Point3::new(b[0], b[1], 0.0))
                    .unwrap(),
            )
        };
        let mut curves = vec![
            line([0.0, 0.0], [extent, 0.0]),
            line([extent, 0.0], [extent, extent]),
            line([extent, extent], [0.0, extent]),
            line([0.0, extent], [0.0, 0.0]),
        ];
        curves.extend((0..n).map(|i| {
            let (x, y) = (
                10.0 * (i % side) as f64 + 5.0,
                10.0 * (i / side) as f64 + 5.0,
            );
            Curve::from(create_circle(Point3::new(x, y, 0.0), 2.0).unwrap())
        }));
        curves
    }

    /// The kernel and B-rep of the sweep of the plate with `n` holes (it stitches its
    /// side walls and caps), and the records the notify records' reseeds visited.
    fn sweep(n: usize, scoped: bool) -> (Kernel, Brep, usize) {
        let mut k = Kernel::default();
        k.fixes.disable_scoped_records = !scoped;
        let curves = holed_plate(n);
        let refs: Vec<Option<&Curve>> = curves.iter().map(Some).collect();
        fast_path_stats::reset();
        let b = create_linear_sweep(&mut k, &refs, Vec3::new(0.0, 0.0, 1.0), 2.0, true).unwrap();
        (k, b, fast_path_stats::read().records_visited)
    }

    /// The topology of `b` with every arena id, and its attributes, as text.
    fn print(b: &Brep) -> String {
        let mut s = String::new();
        for &f in b.face_list() {
            write!(s, "face {f:?}").unwrap();
            for l in crate::topology::face::p2::loops(b, f, false, None).unwrap() {
                write!(s, " {l:?}{:?}", loopuse::loop_edges(b, l).unwrap()).unwrap();
            }
            s.push('\n');
        }
        for &e in b.edge_list() {
            let edge = b.edge(e).unwrap();
            writeln!(s, "edge {e:?} {:?} {:?}", edge.vertices, edge.interval).unwrap();
        }
        for &v in b.vertex_list() {
            let vertex = b.vertex(v).unwrap();
            writeln!(s, "vertex {v:?} {:?}", vertex.point).unwrap();
        }
        write!(s, "{:?}", b.attribute_store()).unwrap();
        s
    }

    #[test]
    fn a_sweep_is_the_same_with_the_scoped_records_as_without() {
        for n in [0, 1, 7, 64] {
            let (on_k, on_b, _) = sweep(n, true);
            let (off_k, off_b, _) = sweep(n, false);
            assert_eq!(print(&on_b), print(&off_b), "{n} holes");
            assert_eq!(on_k.notify_records, off_k.notify_records, "{n} holes");
            assert_eq!(on_k.notify_records.len(), off_k.notify_records.len());
        }
    }

    #[test]
    fn the_records_a_sweep_visits_grow_with_the_holes_not_their_square() {
        let (_, _, small) = sweep(16, true);
        let (_, _, large) = sweep(64, true);
        let (_, _, unscoped) = sweep(64, false);
        assert!(small > 0, "a sweep reseeded nothing");
        // four times the holes: about four times the records, not sixteen
        assert!(
            large < 6 * small,
            "{large} records for 64 holes, {small} for 16"
        );
        assert!(
            large < unscoped,
            "{large} records with the scoped reseed, {unscoped} without"
        );
    }
}
