//! Observation only. Texture identities survive for one recording of a HostList
//! because Named holds strong references until clear. No pointers leave the graph.
use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

const LIMIT: usize = 4096;
#[derive(Default)]
pub(super) struct Trace {
    events: Vec<(usize, bool)>,
    overflow: bool,
    trees: bool,
}

pub(super) fn new() -> Option<Box<Mutex<Trace>>> {
    static ON: OnceLock<bool> = OnceLock::new();
    ON.get_or_init(|| std::env::var("LARP_TEXTURE_GRAPH").as_deref() == Ok("1"))
        .then(Box::default)
}

#[derive(Default)]
struct State {
    writer: Option<usize>,
    readers: Vec<usize>,
}

#[derive(Default)]
struct Graph {
    edges: Vec<(usize, usize)>,
    counts: [usize; 3],
    boundaries: usize,
}

fn build(events: &[(usize, bool)]) -> Graph {
    let mut out = Graph::default();
    let mut resources = HashMap::<usize, State>::new();
    for (node, &(id, write)) in events.iter().enumerate() {
        if id == 0 {
            // Opaque ordering point. Only replay within each span.
            resources.clear();
            out.boundaries += 1;
            continue;
        }
        let state = resources.entry(id).or_default();
        if let Some(from) = state.writer {
            out.edges.push((from, node));
            out.counts[if write { 2 } else { 0 }] += 1;
        }
        if write {
            out.counts[1] += state.readers.len();
            out.edges.extend(state.readers.drain(..).map(|r| (r, node)));
            state.writer = Some(node);
        } else {
            state.readers.push(node);
        }
    }
    out
}

impl Graph {
    fn check(&self, order: &[usize]) -> bool {
        let mut rank = vec![usize::MAX; order.len()];
        for (i, &node) in order.iter().enumerate() {
            if node >= rank.len() || rank[node] != usize::MAX {
                return false;
            }
            rank[node] = i;
        }
        self.edges
            .iter()
            .all(|&(a, b)| a < rank.len() && b < rank.len() && rank[a] < rank[b])
    }
}

#[derive(Default)]
struct Totals {
    lists: usize,
    edges: [usize; 3],
    nodes: usize,
    cuts: usize,
    skipped: usize,
    invalid: usize,
}

impl Trace {
    pub(super) fn event(&mut self, id: usize, write: bool) {
        // Only sample lists containing the foliage phase. Keeping other accesses on
        // the same list preserves dependencies around the phase boundary.
        self.trees |= crate::cardzones::scope()
            .is_some_and(|s| s.contains("g-buffer, trees") || s.starts_with("phase 76:"));
        if self.events.len() < LIMIT {
            self.events.push((id, write));
        } else {
            self.overflow = true;
        }
    }
    pub(super) fn finish(&mut self) {
        if self.trees {
            static TOTAL: OnceLock<Mutex<Totals>> = OnceLock::new();
            let graph = (!self.overflow).then(|| build(&self.events));
            let valid = graph
                .as_ref()
                .is_some_and(|g| g.check(&(0..self.events.len()).collect::<Vec<_>>()));
            let mut t = TOTAL
                .get_or_init(Default::default)
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            t.lists += 1;
            if let Some(graph) = graph {
                t.nodes += self.events.len() - graph.boundaries;
                t.cuts += graph.boundaries;
                t.invalid += usize::from(!valid);
                for (n, count) in t.edges.iter_mut().zip(graph.counts) {
                    *n += count;
                }
            } else {
                t.skipped += 1;
            }
            if t.lists.is_power_of_two() || !valid && !self.overflow {
                tracing::info!(
                    lists = t.lists,
                    nodes = t.nodes,
                    raw = t.edges[0],
                    war = t.edges[1],
                    waw = t.edges[2],
                    boundaries = t.cuts,
                    overflow = t.skipped,
                    invalid = t.invalid,
                    "texture graph: lists containing trees"
                );
            }
        }
        self.events.clear();
        self.trees = false;
        self.overflow = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_readers_precede_next_write_and_list_boundaries_cut_history() {
        let g = build(&[
            (1, true),
            (1, false),
            (1, false),
            (2, true),
            (1, true),
            (0, false),
            (1, false),
        ]);
        assert_eq!(g.counts, [2, 2, 1]);
        assert!(g.check(&[0, 1, 2, 3, 4, 5, 6]));
        assert!(!g.check(&[0, 1, 4, 3, 2, 5, 6]));
        assert!(!g.check(&[1, 0, 2, 3, 4, 5, 6]));
        assert!(!g.check(&[0, 1, 2, 2, 4, 5, 6]));
    }
}
