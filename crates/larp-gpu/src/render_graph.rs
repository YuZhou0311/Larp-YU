//! Resource lifetime for native passes. A checked-out page is exclusive to
//! its recording. HostList::hold releases it on discard or GPU retirement.
//! The frame number and submission order are deliberately not involved.
use std::sync::Mutex;

pub(crate) struct Pool<T>(Mutex<Vec<T>>);

impl<T: Send + 'static> Pool<T> {
    pub(crate) const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    pub(crate) fn acquire<E>(
        &'static self,
        matches: impl Fn(&T) -> bool,
        create: impl FnOnce() -> Result<T, E>,
    ) -> Result<Lease<T>, E> {
        let found = {
            let mut idle = self.0.lock().unwrap_or_else(|e| e.into_inner());
            idle.iter().rposition(matches).map(|i| idle.swap_remove(i))
        };
        // Never call the driver with the pool locked.
        Ok(Lease {
            pool: self,
            page: Some(match found {
                Some(p) => p,
                None => create()?,
            }),
        })
    }
}

pub(crate) struct Lease<T: 'static> {
    pool: &'static Pool<T>,
    page: Option<T>,
}

impl<T> Lease<T> {
    pub(crate) fn get(&mut self) -> &mut T {
        self.page.as_mut().unwrap()
    }
}

impl<T> Drop for Lease<T> {
    fn drop(&mut self) {
        let page = self.page.take().unwrap();
        let mut idle = self.pool.0.lock().unwrap_or_else(|e| e.into_inner());
        let evicted = (idle.len() >= 2).then(|| idle.remove(0));
        idle.push(page);
        drop(idle);
        drop(evicted);
    }
}

#[cfg(test)]
mod lifetime_tests {
    use super::*;

    #[test]
    fn outstanding_recordings_survive_wrap_resize_and_out_of_order_retirement() {
        static P: Pool<(usize, usize)> = Pool::new();
        let take = |key, id| {
            P.acquire(|p| p.0 == key, || Ok::<_, ()>((key, id)))
                .unwrap()
        };
        let mut live: Vec<_> = (0..70).map(|i| take(1, i)).collect();
        drop(live.remove(34));
        assert!(P.acquire(|p| p.0 == 2, || Err(())).is_err());
        let mut other = take(2, 71);
        let mut next = take(1, 72);
        assert_eq!(*next.get(), (1, 34));
        assert_eq!(*other.get(), (2, 71));
        for (i, v) in live.iter_mut().enumerate() {
            assert_eq!(v.get().1, i + usize::from(i >= 34));
        }
        drop(live);
        assert_eq!(P.0.lock().unwrap().len(), 2);
    }
}

use crate::barriers::*;
use crate::host::HostList;
use std::sync::OnceLock;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_RENDER_GRAPH").as_deref() == Ok("1"))
}

// The title resources are imported/exported by dlss::dispatch outside this
// scope. NGX stays opaque. Only the private, single-subresource committed
// textures with a known producer and exclusive lease can be reordered here.
const MAX: usize = 6;
#[derive(Clone, Copy, PartialEq, Debug)]
enum Op {
    Guides,
    Ngx,
    Sharpen,
}

#[derive(Clone, Copy, Debug)]
struct Node {
    op: Op,
    reads: u8,
    writes: u8,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Change {
    id: usize,
    write: bool,
    before: u32,
    after: u32,
}

impl Change {
    fn lower(self, t: &ID3D12Resource) -> Texture {
        let (mut access, mut layout) = (
            [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
        );
        if !self.write {
            access.reverse();
            layout.reverse();
        }
        texture(t, [0; 6], [self.before, self.after], access, layout)
    }
}

#[derive(Debug)]
struct Step {
    node: Node,
    deps: u32,
    barriers: Vec<Change>,
}

fn each(mask: u8) -> impl Iterator<Item = usize> {
    (0..MAX).filter(move |i| mask & (1 << i) != 0)
}

// Build RAW, WAW and WAR dependencies, then lower the scheduled uses into
// enhanced barriers. Imported pages have SRV layout, but uninitialised data.
// A page must be readable again at export (including failed NGX evaluations).
fn compile(nodes: &[Node], count: usize) -> Option<Vec<Step>> {
    if count > MAX || nodes.len() > 32 {
        return None;
    }
    let mut writer = [0u32; MAX];
    let mut readers = [0u32; MAX];
    let mut deps = [0u32; 32];
    for (i, &Node { reads, writes, .. }) in nodes.iter().enumerate() {
        if reads & writes != 0 || (reads | writes) >> count != 0 {
            return None;
        }
        for id in each(reads) {
            if writer[id] == 0 {
                return None;
            }
            deps[i] |= writer[id];
            readers[id] |= 1 << i;
        }
        for id in each(writes) {
            deps[i] |= writer[id] | readers[id];
            writer[id] = 1 << i;
            readers[id] = 0;
        }
    }
    let mut done = 0u32;
    let mut writable = 0u8;
    let mut sync = [SYNC_ALL_SHADING; MAX];
    let mut steps = Vec::with_capacity(nodes.len());
    while steps.len() < nodes.len() {
        let i = (0..nodes.len()).find(|&j| done & (1 << j) == 0 && deps[j] & !done == 0)?;
        let node = nodes[i];
        let mut barriers = Vec::new();
        let after = if node.op == Op::Ngx {
            SYNC_ALL
        } else {
            SYNC_COMPUTE_SHADING
        };
        for id in each(node.reads | node.writes) {
            let bit = 1 << id;
            let write = node.writes & bit != 0;
            // This backend handles full overwrites alternating with reads.
            // Reject adjacent UAV writers; they need a UAV->UAV dependency.
            if write && writable & bit != 0 {
                return None;
            }
            if write || writable & bit != 0 {
                barriers.push(Change {
                    id,
                    write,
                    before: sync[id],
                    after,
                });
                sync[id] = after;
            } else {
                sync[id] |= after;
            }
        }
        writable = (writable & !node.reads) | node.writes;
        steps.push(Step {
            node,
            deps: deps[i],
            barriers,
        });
        done |= 1 << i;
    }
    if writable != 0 {
        return None;
    }
    // Independent all-pairs check of conflicts including transitive edges.
    let mut closure = [0u32; 32];
    for (j, b) in steps.iter().enumerate() {
        closure[j] = b.deps;
        for (i, a) in steps[..j].iter().enumerate().rev() {
            if closure[j] & (1 << i) != 0 {
                closure[j] |= closure[i];
            }
            let conflict =
                (a.node.reads | a.node.writes) & b.node.writes | a.node.writes & b.node.reads;
            if conflict != 0 && closure[j] & (1 << i) == 0 {
                return None;
            }
        }
    }
    Some(steps)
}

fn post(guides: usize, nis: bool) -> &'static [Step] {
    static PLANS: [OnceLock<Vec<Step>>; 12] = [const { OnceLock::new() }; 12];
    PLANS[guides * 2 + usize::from(nis)].get_or_init(|| {
        let mut nodes = Vec::with_capacity(3);
        let mask = (1 << guides) - 1;
        let scratch = u8::from(nis) << guides;
        if guides > 0 {
            nodes.push(Node {
                op: Op::Guides,
                reads: 0,
                writes: mask,
            });
        }
        nodes.push(Node {
            op: Op::Ngx,
            reads: mask,
            writes: scratch,
        });
        if nis {
            nodes.push(Node {
                op: Op::Sharpen,
                reads: scratch,
                writes: 0,
            });
        }
        let steps =
            compile(&nodes, guides + usize::from(nis)).expect("static post pass declarations");
        tracing::info!(
            guides,
            nis,
            batches = steps.iter().filter(|s| !s.barriers.is_empty()).count(),
            "render graph: compiled native passes"
        );
        steps
    })
}

/// Execute the compiled island on the actual title list. The callback owns
/// NGX evaluation, retries and temporal history. Even if it fails, drain the
/// layout changes of the consumer, without sampling the failed output.
pub(crate) fn run(
    list: &HostList,
    state: &mut crate::draw::State,
    guides: Option<&crate::rr::Guides>,
    mut nis: Option<crate::sharpen::Prepared>,
    out: *mut std::ffi::c_void,
    hdr: bool,
    evaluate: impl FnOnce(&mut crate::draw::State) -> bool,
) -> bool {
    let mut textures = [None; MAX];
    let mut count = 0;
    let dispatch = guides.and_then(|g| {
        let d = g.convert.as_ref()?;
        for t in [
            Some(&g.albedo),
            Some(&g.specular),
            Some(&g.normals),
            g.hit.as_ref(),
            g.reactive.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            textures[count] = Some(t);
            count += 1;
        }
        Some(d)
    });
    let graph = enabled();
    if !graph {
        if let Some(d) = dispatch {
            let mut around = [[srv_to_uav_around(textures[0].unwrap())[0]; MAX]; 2];
            for (i, t) in textures[..count].iter().enumerate() {
                [around[0][i], around[1][i]] = srv_to_uav_around(t.unwrap());
            }
            record_textures(&list.list, &around[0][..count]);
            d.encode(list);
            record_textures(&list.list, &around[1][..count]);
        }
        let ok = evaluate(state);
        match (ok, nis) {
            (true, Some(p)) => p.sharpen(list, state, out),
            (true, None) => crate::sharpen::note_dlss(hdr),
            (false, Some(p)) => p.abort(list),
            _ => {}
        }
        return ok;
    }
    let scratch = nis.as_ref().map(|p| p.scratch.clone());
    textures[count] = scratch.as_ref();
    let mut ok = false;
    let mut eval = Some(evaluate);
    for step in post(count, scratch.is_some()) {
        if let Some(c) = step.barriers.first() {
            let mut batch = [c.lower(textures[c.id].unwrap()); MAX];
            for (b, &c) in batch.iter_mut().zip(&step.barriers).skip(1) {
                *b = c.lower(textures[c.id].unwrap());
            }
            record_textures(&list.list, &batch[..step.barriers.len()]);
        }
        match step.node.op {
            Op::Guides => dispatch.unwrap().encode(list),
            Op::Ngx => ok = eval.take().unwrap()(state),
            Op::Sharpen if ok => nis.take().unwrap().sharpen(list, state, out),
            Op::Sharpen => {}
        }
    }
    if ok && scratch.is_none() {
        crate::sharpen::note_dlss(hdr);
    }
    ok
}

#[cfg(test)]
mod graph_tests {
    use super::*;
    #[test]
    fn every_native_variant_exports_readable_textures_even_without_ngx_output() {
        for n in 0..=5 {
            for nis in [false, true] {
                let plan = post(n, nis);
                let mut mask = 0u8;
                for step in plan {
                    for b in &step.barriers {
                        assert_eq!(mask & (1 << b.id) == 0, b.write);
                        mask ^= 1 << b.id;
                    }
                    assert_eq!(mask, step.node.writes);
                    if step.node.op == Op::Ngx {
                        assert_eq!(step.barriers.len(), n + usize::from(nis));
                        assert!(step.barriers.iter().all(|c| c.after == SYNC_ALL));
                    }
                }
                assert_eq!(mask, 0);
                assert_eq!(plan.len(), 1 + usize::from(n > 0) + usize::from(nis));
            }
        }
    }
    #[test]
    fn reader_fanout_and_overwrite_require_every_reader() {
        let w = Node {
            op: Op::Guides,
            reads: 0,
            writes: 1,
        };
        let r = Node {
            op: Op::Ngx,
            reads: 1,
            writes: 0,
        };
        let p = compile(&[w, r, r, w, r], 1).unwrap();
        assert_eq!(p[3].deps, 7);
        assert!(compile(&[w, w], 1).is_none());
        assert!(compile(&[w, r], 0).is_none());
        assert!(compile(&[r], 1).is_none());
        assert!(compile(&[Node { reads: 1, ..w }], 1).is_none());
        assert!(compile(&[w], 1).is_none());
    }
}
