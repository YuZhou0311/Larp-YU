//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value, bitcasts through `select` of free
//!   bitcasts) give their operand, `i32` block-entry PHIs strictly carrying
//!   `f32` bitcasts are retyped to `f32`, monotone guarded-demand unwraps
//!   redundant `select` guards, and empty trampolines/dead diamonds collapse
//!   in [`Module::simplify_cfg`]. Float arithmetic is left alone: `x + 0.0`
//!   and `x * 1.0` are not `x` for every `x`.
//!   Also folds wave-uniform `WaveReadLaneFirst` and clears `nonUniformIndex` (see [`Module::wave_uniform`]).
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a comparison in either operand order, a register read as a float
//!   again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the canonical
//!   comparison and its opposite). The lowering branches on a lane's
//!   condition and then guards each instruction behind the branch with the
//!   same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

mod guarded_facts;

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::lower::host_max_wave;
use crate::emit::shader::{CONSTANTS_REACH, ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Loop-invariant code motion: out of natural loops, into the block above
/// the header.
pub const LICM: u32 = 128;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Intra-block Wave32 dead / redundant `dx.op.barrier` elimination
/// (`LARP_W32_BARRIER_OPT`): drops covered adjacent barriers, read-after-read
/// TGSM-only `barrier(9)` between LDS loads, and dead trailing TGSM-only
/// `barrier(9)` before `Term::Ret`.
pub const BARRIERS: u32 = 256;
/// Merges contiguous provably non-wrapping scalar `rawBufferLoad.f32` calls
/// into wide `mask = 3/7/15` loads.
pub const COALESCE: u32 = 512;
/// Native SM 6.2 16-bit float (`half`) lowering where the host supports it.
pub const NATIVE_F16: u32 = 1024;
/// Reuse dominated cross-block raw-buffer SRV loads within a write- and
/// barrier-free memory region.
pub const DOM_LOADS: u32 = 2048;
/// Backward intra-block elision of dead-when-false masked selects (gated to
/// Wave32 hosts in `shader::Shader::finish`).
pub const MASKED_SELECT: u32 = 4096;
/// Hoist duplicate uniform heap handles across sibling branches to their LCA.
pub const HANDLE_HOIST: u32 = 8192;
/// The passes over the module.
pub const MODULE: u32 = DEAD
    | FOLD
    | REUSE
    | FACTS
    | LOADS
    | FIXED
    | LICM
    | COALESCE
    | DOM_LOADS
    | MASKED_SELECT
    | HANDLE_HOIST;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST | NATIVE_F16;

/// Static IEEE-754 properties of an `f32` SSA value for bit-exact
/// `v_mul_legacy_f32` select folding.
#[derive(Clone, Copy, Default)]
struct FloatNonNeg {
    /// `Some(e)` proves the value is strictly finite (never `±Inf` or `NaN`)
    /// with `|v| <= 2^e`.
    bound: Option<f32>,
    /// Proves the IEEE-754 sign bit is `0` for every non-NaN outcome (never
    /// `-0.0`, never negative, and never a negative subnormal that flushes to
    /// `-0.0` under FTZ).
    nonneg_zero: bool,
    /// Proves the value is strictly finite in `[+0.0, 1.0]` with sign bit `0`.
    unit_interval: bool,
}

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
    /// Native 16-bit floating-point (`half` / `NativeLowPrecision`).
    pub native16: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Per-instruction budget multiplier for intra-block backward walks in
/// [`Module::elide_masked_selects`]. Ties total work within any basic block
/// linearly to `blk.body.len()` so pathological interleaved predicate chains
/// cannot cause `O(N^2)` work.
const ELIDE_SELECT_WALK_BUDGET_PER_INST: usize = 32;
/// Minimum per-block walk budget so small blocks with a handful of selects are
/// never throttled.
const ELIDE_SELECT_MIN_BLOCK_BUDGET: usize = 64;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct ElideSelectStats {
    changed: bool,
    walk_steps: usize,
    resolve_steps: usize,
    budget_exhausted_blocks: usize,
}

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            let (p, a, b) = canonical_cmp(*p, *a, *b);
            h.add(2);
            h.add(u64::from(p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            for a in args {
                a.hash(&mut h);
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(insts: &[Inst], types: &[TypeDef], a_idx: u32, b_idx: u32) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => {
            canonical_cmp(*p1, *x1, *y1) == canonical_cmp(*p2, *x2, *y2)
        }
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => f1 == f2 && args1 == args2,
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`0` for entry, `usize::MAX` for unreachable blocks).
    idom: Vec<usize>,
}

impl Tree {
    /// Whether `a` dominates `b` (`b` itself included).
    fn dominates(&self, a: usize, b: usize) -> bool {
        dominates(&self.idom, a, b)
    }
}

fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        if cur == 0 {
            return false;
        }
        cur = idom[cur];
    }
}

/// Canonical `(pred, a, b)` for comparison equivalence: symmetric predicates
/// order operands `a <= b`, and greater-than predicates flip to less-than by
/// swapping `(a, b)`. Preserves IEEE-754 NaN semantics for every float
/// predicate (ordered stays ordered, unordered stays unordered).
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    match p {
        pred::EQ
        | pred::NE
        | pred::OEQ
        | pred::UEQ
        | pred::ONE
        | pred::UNE
        | pred::ORD
        | pred::UNO => {
            if b < a {
                (p, b, a)
            } else {
                (p, a, b)
            }
        }
        pred::IUGT => (pred::IULT, b, a),
        pred::IUGE => (pred::IULE, b, a),
        pred::SGT => (pred::SLT, b, a),
        pred::SGE => (pred::SLE, b, a),
        pred::OGT => (pred::OLT, b, a),
        pred::OGE => (pred::OLE, b, a),
        pred::UGT => (pred::ULT, b, a),
        pred::UGE => (pred::ULE, b, a),
        _ => (p, a, b),
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
    /// Pairs of bits of which one holds (in the order of their values).
    either: FxHashSet<(V, V)>,
    either_undo: Vec<(V, V)>,
}

/// A set hashed as [`FxHashMap`] is.
type FxHashSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<FxHasher>>;

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
            either: FxHashSet::default(),
            either_undo: Vec::new(),
        }
    }

    /// Notes that `a` or `b` holds.
    fn either(&mut self, a: V, b: V) {
        let pair = (a.min(b), a.max(b));
        if a != b && self.either.insert(pair) {
            self.either_undo.push(pair);
        }
    }

    fn one_of(&self, a: V, b: V) -> bool {
        self.either.contains(&(a.min(b), a.max(b)))
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// Decodes IEEE-754 binary16 bits into `f32` (preserving Inf/NaN classification).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let e = 127 - 14 - shift;
            let m = (mant << (shift + 13)) & 0x7F_FFFF;
            sign | (e << 23) | m
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13) | u32::from(mant != 0)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer, resize a resource or
        // change its lane's number.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy")
                || name.starts_with("getDimensions")
                || name == "waveGetLaneIndex" =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

/// Root address space of a pointer operand traced through `Op::Gep` chains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PtrRoot {
    /// Initialized constant table global (immutable).
    ConstGlobal,
    /// Thread-group shared memory global (`space == 3`, LDS/TGSM).
    SharedGlobal,
    /// Any other pointer (conservative).
    Unknown,
}

/// Intra-block `dx.op.barrier(mode)` state machine for [`BARRIERS`]:
/// 1. Adjacent covered barrier: `B1(m1) -> [Effect::Pure*] -> B2(m2)` with
///    `(m2 & m1) == m2` drops `B2`.
/// 2. Read-after-read TGSM-only middle barrier:
///    `B_anchor(m & 9 == 9) -> [>=1 LDS load] -> B_mid(9) -> [>=1 LDS load] -> B_end(m & 9 == 9) | Ret`
///    (with only pure ops, proven read-only SRV loads, or lane ops in between) drops `B_mid`.
/// 3. Dead trailing TGSM-only barrier before `Term::Ret`:
///    `B_tail(mode)` with `(mode & 1) != 0 && (mode & !(1 | 8)) == 0` (explicitly
///    excluding UAV/device fence bits `2 | 4` and fence-only `mode == 8`) followed
///    only by pure ops / const-table loads / proven read-only SRV reads / non-LDS
///    non-atomic sink stores and ending in `Term::Ret` drops `B_tail`.
#[derive(Default)]
struct BarrierState {
    adj: Option<u64>,
    rar: RarState,
    dead_tail: Option<usize>,
}

#[derive(Default, Clone, Copy)]
enum RarState {
    #[default]
    None,
    AfterAnchor {
        anchor_mode: u64,
        saw_lds_load: bool,
    },
    AfterMid {
        anchor_mode: u64,
        mid_mode: u64,
        mid_pos: usize,
        saw_lds_load: bool,
    },
    TailBeforeRet {
        mid_pos: usize,
    },
}

impl BarrierState {
    fn reset(&mut self) {
        self.adj = None;
        self.rar = RarState::None;
        self.dead_tail = None;
    }

    fn is_group_tgsm_only(mode: u64) -> bool {
        (mode & 1) != 0 && (mode & !(1 | 8)) == 0
    }

    fn on_load(&mut self, root: PtrRoot) {
        self.adj = None;
        match root {
            PtrRoot::ConstGlobal => {}
            PtrRoot::SharedGlobal => {
                self.dead_tail = None;
                match &mut self.rar {
                    RarState::AfterAnchor { saw_lds_load, .. }
                    | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                    RarState::TailBeforeRet { .. } | RarState::None => {}
                }
            }
            PtrRoot::Unknown => self.reset(),
        }
    }

    fn on_readonly_srv_read(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterAnchor { anchor_mode, saw_lds_load } => {
                RarState::AfterAnchor { anchor_mode, saw_lds_load }
            }
            RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
                if mid_mode & (2 | 4) == 0 =>
            {
                RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    fn on_lanes(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterAnchor { anchor_mode, saw_lds_load } => {
                RarState::AfterAnchor { anchor_mode, saw_lds_load }
            }
            RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
                if Self::is_group_tgsm_only(mid_mode) =>
            {
                RarState::AfterMid { anchor_mode, mid_mode, mid_pos, saw_lds_load }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid { mid_mode, mid_pos, saw_lds_load: true, .. }
                if Self::is_group_tgsm_only(mid_mode) =>
            {
                RarState::TailBeforeRet { mid_pos }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & FOLD != 0 && passes & BARRIERS != 0 {
            self.narrow_barriers();
        }
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | LICM | BARRIERS | DOM_LOADS | MASKED_SELECT | HANDLE_HOIST) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            // Work hoisted out of a loop in one round can be reused in the next
            // (up to 6 rounds so nested loops hoist all the way out cleanly).
            for _ in 0..6 {
                let mut changed = self.merge(passes);
                if passes & MASKED_SELECT != 0 {
                    changed |= self.elide_masked_selects();
                }
                if passes & LICM != 0 {
                    changed |= self.licm();
                }
                if passes & HANDLE_HOIST != 0 {
                    let effects = self.effects();
                    changed |= self.hoist_heap_handles(&effects);
                }
                if passes & FOLD != 0 {
                    changed |= self.retype_float_phis();
                    changed |= self.split_i64_pair_eq();
                    changed |= self.factor_bool_selects();
                    changed |= self.simplify_guarded_uses();
                    changed |= self.prune();
                    if passes & DEAD != 0 {
                        // Drop dead ALU and unread phis first so dead diamonds
                        // become empty trampolines for `simplify_cfg`.
                        self.drop_dead_insts();
                    }
                    changed |= self.simplify_cfg();
                    changed |= self.fold_uniform_wave_reads();
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & COALESCE != 0 && self.coalesce_raw_loads() {
            if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | DOM_LOADS) != 0 {
                self.merge(passes);
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
        if passes & FOLD != 0 {
            self.narrow_barriers();
        }
    }

    /// Downgrades `dx.op.barrier(mode=11)` (`AllMemoryBarrierWithGroupSync`) to
    /// `mode=9` (`GroupMemoryBarrierWithGroupSync`, TGSM-only) whenever no UAV
    /// store or atomic instruction can execute before the barrier along any CFG
    /// path (including loop back-edges).
    fn narrow_barriers(&mut self) {
        let mut is_uav_write = vec![false; self.funcs.len()];
        let mut barrier_fn = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
            if name == "barrier" {
                barrier_fn = Some(idx as u32);
            } else if name.starts_with("bufferStore")
                || name.starts_with("rawBufferStore")
                || name.starts_with("textureStore")
                || name.starts_with("atomic")
            {
                is_uav_write[idx] = true;
            }
        }
        let Some(barrier_fn) = barrier_fn else {
            return;
        };
        let n = self.blocks.len();
        let mut writes_in_block = vec![false; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in &blk.body {
                if let Op::Call(f, _) = self.insts[i as usize].op
                    && is_uav_write[f as usize]
                {
                    writes_in_block[b] = true;
                    break;
                }
            }
        }
        let mut before_entry = vec![false; n];
        let mut work: Vec<usize> = Vec::new();
        for (b, &w) in writes_in_block.iter().enumerate() {
            if w {
                for &s in successors(self.blocks[b].term).iter() {
                    if !before_entry[s] {
                        before_entry[s] = true;
                        work.push(s);
                    }
                }
            }
        }
        while let Some(b) = work.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !before_entry[s] {
                    before_entry[s] = true;
                    work.push(s);
                }
            }
        }
        let mut to_narrow: Vec<u32> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            let mut seen_uav = before_entry[b];
            for &i in &blk.body {
                if let Op::Call(f, ref args) = self.insts[i as usize].op {
                    if is_uav_write[f as usize] {
                        seen_uav = true;
                    } else if f == barrier_fn
                        && !seen_uav
                        && args.get(1).and_then(|&m| self.int_k(m)) == Some((32, 11))
                    {
                        to_narrow.push(i);
                    }
                }
            }
        }
        if !to_narrow.is_empty() {
            let tgsm_mode = self.i32(9);
            for i in to_narrow {
                if let Op::Call(_, ref mut args) = self.insts[i as usize].op {
                    args[1] = tgsm_mode;
                }
            }
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, repl: &[Option<V>], v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let v = resolve(repl, v);
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(repl, a, true, facts, depth - 1);
                self.learn(repl, b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(repl, a, false, facts, depth - 1);
                self.learn(repl, b, false, facts, depth - 1);
            }
            // One term of an `or` that holds holds (the arm above takes
            // one that does not).
            Op::Bin(Bin::Or, a, b) if holds => {
                facts.either(resolve(repl, a), resolve(repl, b));
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(repl, x, holds != (k != 0), facts, depth - 1);
            }
            // A bit chosen by a bit (as `select(c, t, false)` is `c & t`).
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                let (c, t, f) = (resolve(repl, c), resolve(repl, t), resolve(repl, f));
                let (kt, kf) = (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1));
                match (holds, kt, kf) {
                    (true, Some(0), _) => {
                        self.learn(repl, c, false, facts, depth - 1);
                        self.learn(repl, f, true, facts, depth - 1);
                    }
                    (true, _, Some(0)) => {
                        self.learn(repl, c, true, facts, depth - 1);
                        self.learn(repl, t, true, facts, depth - 1);
                    }
                    (true, Some(1), _) => facts.either(c, f),
                    (false, Some(1), _) => {
                        self.learn(repl, c, false, facts, depth - 1);
                        self.learn(repl, f, false, facts, depth - 1);
                    }
                    (false, _, Some(1)) => {
                        self.learn(repl, c, true, facts, depth - 1);
                        self.learn(repl, t, false, facts, depth - 1);
                    }
                    // !c & f does not hold: c, or not f.
                    (false, Some(0), _) => {
                        if let V::Inst(n) = f
                            && let Op::Bin(Bin::Xor, x, y) = self.insts[n as usize].op
                        {
                            let (x, y) = (resolve(repl, x), resolve(repl, y));
                            match (self.int_k(x), self.int_k(y)) {
                                (None, Some((1, 1))) => facts.either(c, x),
                                (Some((1, 1)), None) => facts.either(c, y),
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
            // The comparison itself and its opposite, both canonicalised so
            // flipped operands (`b > a` vs `a < b`) hit the same entry.
            Op::Cmp(p, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                for (key, val) in [
                    (canonical_cmp(p, a, b), holds),
                    (canonical_cmp(opposite(p), a, b), !holds),
                ] {
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        facts.compares.entry(key)
                    {
                        e.insert(val);
                        facts.compares_undo.push(key);
                    }
                }
            }
            _ => {}
        }
    }

    /// [`FACTS`]: the value of instruction `i` where one of each pair in
    /// `facts.either` holds, if that says it.
    fn with_either(&self, facts: &Facts, i: u32, yes: V) -> Option<V> {
        match self.insts[i as usize].op {
            Op::Bin(Bin::Or, a, b) if facts.one_of(a, b) => Some(yes),
            // c ? t : t & b, c ? t : (b ? t : _), where c or b holds: t.
            Op::Select(c, t, V::Inst(f)) => match self.insts[f as usize].op {
                Op::Bin(Bin::And, x, y)
                    if (x == t && facts.one_of(c, y)) || (y == t && facts.one_of(c, x)) =>
                {
                    Some(t)
                }
                Op::Select(b, x, _) if x == t && facts.one_of(c, b) => Some(t),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether `v` is a strictly positive, normal, finite `f32` constant
    /// (`f32::MIN_POSITIVE <= k <= f32::MAX`): never `±0.0` (even under FTZ),
    /// never negative, never `±Inf`, and never `NaN`.
    fn is_pos_normal_f32_const(&self, v: V) -> bool {
        matches!(
            v,
            V::Const(c) if matches!(
                self.consts[c as usize].1,
                Const::Float(bits) if (0x0080_0000..0x7f80_0000).contains(&bits)
            )
        )
    }

    /// Whether `v` is a nonzero, normal, finite `f32` constant of either sign
    /// (`f32::MIN_POSITIVE <= |k| <= f32::MAX`).
    fn is_nonzero_normal_f32_const(&self, v: V) -> bool {
        matches!(
            v,
            V::Const(c) if matches!(
                self.consts[c as usize].1,
                Const::Float(bits) if (0x0080_0000..0x7f80_0000).contains(&(bits & 0x7fff_ffff))
            )
        )
    }

    /// Whether `v` is the exact `+0.0f32` constant (`0x0000_0000`, never `-0.0`).
    fn is_pos_zero_f32_const(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Float(0)))
    }

    /// Computes conservative, sound [`FloatNonNeg`] properties of an `f32` SSA
    /// value, valid under both FTZ=0 and FTZ=1.
    fn float_nonneg_info(&self, v: V, depth: u32) -> FloatNonNeg {
        if let V::Const(c) = v {
            if let Const::Float(bits) = self.consts[c as usize].1 {
                let f = f32::from_bits(bits);
                let sign0 = (bits >> 31) == 0;
                if f.is_finite() {
                    let e = f.abs().max(1e-30).log2().ceil();
                    return FloatNonNeg {
                        bound: Some(e),
                        nonneg_zero: sign0,
                        unit_interval: sign0 && f <= 1.0,
                    };
                }
                return FloatNonNeg {
                    bound: None,
                    nonneg_zero: !f.is_nan() && sign0,
                    unit_interval: false,
                };
            }
            return FloatNonNeg::default();
        }
        let V::Inst(i) = v else {
            return FloatNonNeg::default();
        };
        if !matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float) {
            return FloatNonNeg::default();
        }
        let Some(depth) = depth.checked_sub(1) else {
            return FloatNonNeg::default();
        };
        let info = |x: V| self.float_nonneg_info(x, depth);
        // Derived arithmetic caps below 2^126 to rule out overflow into `±Inf`.
        let held = |e: f32| (e < 126.0).then_some(e);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, x) => {
                let Some(bits) = self.int_bits(self.type_of(*x)) else {
                    return FloatNonNeg::default();
                };
                if bits <= 64 {
                    FloatNonNeg {
                        bound: Some(bits as f32),
                        nonneg_zero: true,
                        unit_interval: bits == 1,
                    }
                } else {
                    FloatNonNeg::default()
                }
            }
            Op::Cast(Cast::SiToFp, x) => {
                let Some(bits) = self.int_bits(self.type_of(*x)) else {
                    return FloatNonNeg::default();
                };
                if bits <= 64 {
                    FloatNonNeg {
                        bound: Some(bits as f32),
                        nonneg_zero: false,
                        unit_interval: false,
                    }
                } else {
                    FloatNonNeg::default()
                }
            }
            Op::Cast(Cast::Bitcast, x) => {
                if let V::Inst(j) = *x
                    && let Op::Cast(Cast::Bitcast, y) = self.insts[j as usize].op
                    && self.type_of(y) == self.insts[i as usize].ty
                {
                    return info(y);
                }
                FloatNonNeg::default()
            }
            Op::Bin(Bin::Add, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea.max(eb) + 1.0)),
                    nonneg_zero: pa.nonneg_zero && pb.nonneg_zero,
                    unit_interval: false,
                }
            }
            Op::Bin(Bin::Sub, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                if pb.unit_interval
                    && let Some(ka) = self.float_k(*a)
                    && ka.is_finite()
                    && ka >= 1.0
                {
                    return FloatNonNeg {
                        bound: pa.bound,
                        nonneg_zero: true,
                        unit_interval: ka == 1.0,
                    };
                }
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea.max(eb) + 1.0)),
                    nonneg_zero: false,
                    unit_interval: false,
                }
            }
            Op::Bin(Bin::Mul, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                let same = a == b;
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea + eb)),
                    nonneg_zero: same || (pa.nonneg_zero && pb.nonneg_zero),
                    unit_interval: (pa.unit_interval && pb.unit_interval)
                        || (same && pa.bound.is_some_and(|e| e <= 0.0)),
                }
            }
            // In LLVM/DXIL bitcode, opcode 3 (`Bin::UDiv`) encodes `fdiv` on float types.
            Op::Bin(Bin::UDiv, a, b) => {
                if self.is_nonzero_normal_f32_const(*b)
                    && let Some(kb) = self.float_k(*b)
                {
                    let pa = info(*a);
                    // `is_nonzero_normal_f32_const` guarantees `|kb| >= f32::MIN_POSITIVE`
                    // (2^-126), so `log2().floor()` is exact in `[-126.0, 127.0]`.
                    let ek = kb.abs().log2().floor();
                    return FloatNonNeg {
                        bound: pa.bound.and_then(|ea| held(ea - ek)),
                        nonneg_zero: pa.nonneg_zero && kb > 0.0,
                        unit_interval: pa.unit_interval && kb >= 1.0,
                    };
                }
                FloatNonNeg::default()
            }
            Op::Select(_, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).map(|(ea, eb)| ea.max(eb)),
                    nonneg_zero: pa.nonneg_zero && pb.nonneg_zero,
                    unit_interval: pa.unit_interval && pb.unit_interval,
                }
            }
            Op::Phi(incoming) => {
                if incoming.is_empty() || incoming.len() > 8 {
                    return FloatNonNeg::default();
                }
                let mut acc = info(incoming[0].0);
                for &(val, _) in &incoming[1..] {
                    let p = info(val);
                    acc.bound = acc.bound.zip(p.bound).map(|(ea, eb)| ea.max(eb));
                    acc.nonneg_zero &= p.nonneg_zero;
                    acc.unit_interval &= p.unit_interval;
                    if acc.bound.is_none() && !acc.nonneg_zero {
                        return FloatNonNeg::default();
                    }
                }
                acc
            }
            Op::Call(f, args) => {
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return FloatNonNeg::default();
                };
                match (self.funcs[*f as usize].name.as_str(), code, &args[1..]) {
                    // Saturate: D3D12/DXIL clamps to [+0.0, 1.0], NaN -> +0.0, -0.0 -> +0.0.
                    ("dx.op.unary.f32", 7, [_]) => FloatNonNeg {
                        bound: Some(0.0),
                        nonneg_zero: true,
                        unit_interval: true,
                    },
                    // FAbs: clears bit 31 unconditionally.
                    ("dx.op.unary.f32", 6, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound,
                            nonneg_zero: true,
                            unit_interval: px.unit_interval,
                        }
                    }
                    // Exp (2^x): sign bit is always 0 for non-NaN; |x| <= 2^e <= 64 -> 2^x <= 2^(2^e).
                    ("dx.op.unary.f32", 21, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound.and_then(|e| (e <= 6.0).then(|| 2f32.powf(e).ceil())),
                            nonneg_zero: true,
                            unit_interval: false,
                        }
                    }
                    // Rsqrt: rsqrt(-0.0) == -Inf, so require x already nonneg_zero.
                    ("dx.op.unary.f32", 25, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: None,
                            nonneg_zero: px.nonneg_zero,
                            unit_interval: false,
                        }
                    }
                    // Sqrt: IEEE sqrt(-0.0) == -0.0, so require x already nonneg_zero.
                    ("dx.op.unary.f32", 24, [x]) => {
                        let px = info(*x);
                        if px.nonneg_zero {
                            FloatNonNeg {
                                bound: px.bound.map(|e| (e * 0.5).ceil()),
                                nonneg_zero: true,
                                unit_interval: px.unit_interval,
                            }
                        } else {
                            FloatNonNeg::default()
                        }
                    }
                    // Frc: finite nonneg input -> [+0.0, 1.0); conservative on negative/-0.0.
                    ("dx.op.unary.f32", 22, [x]) => {
                        let px = info(*x);
                        if px.bound.is_some() {
                            FloatNonNeg {
                                bound: Some(0.0),
                                nonneg_zero: px.nonneg_zero,
                                unit_interval: px.nonneg_zero,
                            }
                        } else {
                            FloatNonNeg::default()
                        }
                    }
                    // Cos / Sin of finite input -> [-1.0, 1.0].
                    ("dx.op.unary.f32", 12 | 13, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound.map(|_| 0.0),
                            nonneg_zero: false,
                            unit_interval: false,
                        }
                    }
                    // Round_ne / Round_ni / Round_pi / Round_z.
                    ("dx.op.unary.f32", 26..=29, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound.map(|e| e.ceil().max(0.0)),
                            nonneg_zero: px.nonneg_zero,
                            unit_interval: px.unit_interval,
                        }
                    }
                    // FMax / FMin: strictly positive normal constant in FMax guarantees
                    // result >= k > 0.0 (even for -0.0, -Inf, or NaN); FMax(x, +0.0) is
                    // intentionally NOT treated as nonneg_zero (IEEE-754-2008 max(-0.0, +0.0)).
                    ("dx.op.binary.f32", 35 | 36, [a, b]) => {
                        let (pa, pb) = (info(*a), info(*b));
                        let mut bound = pa.bound.zip(pb.bound).map(|(ea, eb)| ea.max(eb));
                        let mut clamp_unit = false;
                        if bound.is_none() {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, outer_k) =
                                if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                            if let Some(ko) = self.float_k(outer_k).filter(|k| k.is_finite())
                                && let V::Inst(j) = inner
                                && let Op::Call(ifn, iargs) = &self.insts[j as usize].op
                                && self.funcs[*ifn as usize].name == "dx.op.binary.f32"
                                && iargs.first().and_then(|&x| self.int_k(x)).map(|x| x.1)
                                    == Some(other)
                                && let Some(&inner_k) =
                                    iargs[1..].iter().find(|&&x| self.float_k(x).is_some())
                                && let Some(ki) = self.float_k(inner_k).filter(|k| k.is_finite())
                            {
                                let eo = ko.abs().max(1e-30).log2().ceil();
                                let ei = ki.abs().max(1e-30).log2().ceil();
                                bound = Some(eo.max(ei));
                                clamp_unit = self.is_pos_normal_f32_const(outer_k)
                                    && self.is_pos_normal_f32_const(inner_k)
                                    && ko <= 1.0
                                    && ki <= 1.0;
                            }
                        }
                        let nonneg_zero = if code == 35 {
                            (pa.nonneg_zero && pb.nonneg_zero)
                                || self.is_pos_normal_f32_const(*a)
                                || self.is_pos_normal_f32_const(*b)
                        } else {
                            pa.nonneg_zero && pb.nonneg_zero
                        };
                        let unit_interval = (pa.unit_interval && pb.unit_interval) || clamp_unit;
                        FloatNonNeg {
                            bound,
                            nonneg_zero,
                            unit_interval,
                        }
                    }
                    // FMad(a, b, c) = a * b + c.
                    ("dx.op.tertiary.f32", 46, [a, b, c]) => {
                        let (pa, pb, pc) = (info(*a), info(*b), info(*c));
                        let ab_nonneg = (a == b) || (pa.nonneg_zero && pb.nonneg_zero);
                        FloatNonNeg {
                            bound: pa
                                .bound
                                .zip(pb.bound)
                                .zip(pc.bound)
                                .and_then(|((ea, eb), ec)| held((ea + eb).max(ec) + 1.0)),
                            nonneg_zero: ab_nonneg && pc.nonneg_zero,
                            unit_interval: false,
                        }
                    }
                    _ => FloatNonNeg::default(),
                }
            }
            _ => FloatNonNeg::default(),
        }
    }

    /// Matches `v_mul_legacy_f32` zero-guard selects (`select(z, +0.0, fmul(a, b))`),
    /// returning `(a, b, single_guarded_x)`:
    /// - `Some((x, other, true))` for a single-factor guard `fcmp oeq x, +0.0`
    ///   (e.g. after constant folding eliminates the other factor's zero check);
    /// - `Some((a, b, false))` for a two-factor OR guard `(a == +0.0) || (b == +0.0)`.
    ///
    /// Intentionally does not match `FMin(FAbs(a), FAbs(b)) == +0.0`, because DXIL
    /// allows `FMin` to flush subnormals while `fmul` may not.
    fn match_legacy_mul_select(&self, cond: V, t: V, f: V) -> Option<(V, V, bool)> {
        if !self.is_pos_zero_f32_const(t) {
            return None;
        }
        let V::Inst(mul_id) = f else { return None };
        if self.types[self.insts[mul_id as usize].ty.0 as usize] != TypeDef::Float {
            return None;
        }
        let Op::Bin(Bin::Mul, a, b) = self.insts[mul_id as usize].op else {
            return None;
        };
        let is_oeq_zero = |v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            let Op::Cmp(pred::OEQ, x, y) = self.insts[id as usize].op else {
                return None;
            };
            if self.is_pos_zero_f32_const(y) {
                Some(x)
            } else if self.is_pos_zero_f32_const(x) {
                Some(y)
            } else {
                None
            }
        };
        if let Some(asked) = is_oeq_zero(cond) {
            if asked == a || asked == b {
                let (x, other) = if asked == a { (a, b) } else { (b, a) };
                return Some((x, other, true));
            }
            return None;
        }
        if let V::Inst(cid) = cond
            && let Op::Bin(Bin::Or, c1, c2) = self.insts[cid as usize].op
            && let (Some(x1), Some(x2)) = (is_oeq_zero(c1), is_oeq_zero(c2))
            && ((x1 == a && x2 == b) || (x1 == b && x2 == a))
        {
            return Some((a, b, false));
        }
        None
    }
}

/// Sound floating-point interval `[lo, hi]` for finite executions (`!may_nf`).
#[derive(Clone, Copy, Debug)]
struct FloatRange {
    lo: f32,
    hi: f32,
}

impl FloatRange {
    const ANY: Self = Self {
        lo: f32::NEG_INFINITY,
        hi: f32::INFINITY,
    };

    #[inline]
    fn exact(k: f32) -> Self {
        if k.is_finite() {
            Self { lo: k, hi: k }
        } else {
            Self::ANY
        }
    }

    #[inline]
    fn union(self, other: Self) -> Self {
        Self {
            lo: if self.lo < other.lo { self.lo } else { other.lo },
            hi: if self.hi > other.hi { self.hi } else { other.hi },
        }
    }

    #[inline]
    fn add(self, other: Self) -> Self {
        let lo = if self.lo.is_finite() && other.lo.is_finite() {
            let s = self.lo + other.lo;
            if s.is_finite() { s } else { f32::NEG_INFINITY }
        } else {
            f32::NEG_INFINITY
        };
        let hi = if self.hi.is_finite() && other.hi.is_finite() {
            let s = self.hi + other.hi;
            if s.is_finite() { s } else { f32::INFINITY }
        } else {
            f32::INFINITY
        };
        Self { lo, hi }
    }

    #[inline]
    fn sub(self, other: Self) -> Self {
        self.add(Self {
            lo: -other.hi,
            hi: -other.lo,
        })
    }

    #[inline]
    fn sq(self) -> Self {
        let lo = if self.lo >= 0.0 {
            let p = self.lo * self.lo;
            if p.is_finite() { p } else { 0.0 }
        } else if self.hi <= 0.0 {
            let p = self.hi * self.hi;
            if p.is_finite() { p } else { 0.0 }
        } else {
            0.0
        };
        let m = self.lo.abs().max(self.hi.abs());
        let hi = if m.is_finite() {
            let p = m * m;
            if p.is_finite() { p } else { f32::INFINITY }
        } else {
            f32::INFINITY
        };
        Self { lo, hi }
    }

    #[inline]
    fn mul(self, other: Self) -> Self {
        if self.lo.is_finite()
            && self.hi.is_finite()
            && other.lo.is_finite()
            && other.hi.is_finite()
        {
            let p0 = self.lo * other.lo;
            let p1 = self.lo * other.hi;
            let p2 = self.hi * other.lo;
            let p3 = self.hi * other.hi;
            let lo = p0.min(p1).min(p2.min(p3));
            let hi = p0.max(p1).max(p2.max(p3));
            return Self {
                lo: if lo.is_finite() { lo } else { f32::NEG_INFINITY },
                hi: if hi.is_finite() { hi } else { f32::INFINITY },
            };
        }
        if self.lo >= 0.0 && other.lo >= 0.0 {
            let lo = if self.lo > 0.0 && other.lo > 0.0 {
                let p = self.lo * other.lo;
                if p.is_finite() { p } else { 0.0 }
            } else {
                0.0
            };
            return Self {
                lo,
                hi: f32::INFINITY,
            };
        }
        if self.hi <= 0.0 && other.lo >= 0.0 {
            let hi = if self.hi < 0.0 && other.lo > 0.0 {
                let p = self.hi * other.lo;
                if p.is_finite() { p } else { 0.0 }
            } else {
                0.0
            };
            return Self {
                lo: f32::NEG_INFINITY,
                hi,
            };
        }
        if other.hi <= 0.0 && self.lo >= 0.0 {
            let hi = if other.hi < 0.0 && self.lo > 0.0 {
                let p = other.hi * self.lo;
                if p.is_finite() { p } else { 0.0 }
            } else {
                0.0
            };
            return Self {
                lo: f32::NEG_INFINITY,
                hi,
            };
        }
        if self.hi <= 0.0 && other.hi <= 0.0 {
            let lo = if self.hi < 0.0 && other.hi < 0.0 {
                let p = self.hi * other.hi;
                if p.is_finite() { p } else { 0.0 }
            } else {
                0.0
            };
            return Self {
                lo,
                hi: f32::INFINITY,
            };
        }
        Self::ANY
    }
}

struct FloatDomain {
    may_nf: Vec<bool>,
    range: Vec<FloatRange>,
}

impl Module {
    #[inline]
    fn val_is_nonfinite(&self, v: V, may_nf: &[bool]) -> bool {
        match v {
            V::Inst(j) => may_nf[j as usize],
            V::Const(c) => match self.consts[c as usize].1 {
                Const::Float(bits) => !f32::from_bits(bits).is_finite(),
                Const::Undef => true,
                _ => false,
            },
            _ => false,
        }
    }

    #[inline]
    fn val_range(&self, v: V, range: &[FloatRange]) -> FloatRange {
        match v {
            V::Inst(j) => range[j as usize],
            V::Const(c) => match self.consts[c as usize].1 {
                Const::Float(bits) => FloatRange::exact(f32::from_bits(bits)),
                _ => FloatRange::ANY,
            },
            _ => FloatRange::ANY,
        }
    }

    /// O(N) non-recursive forward dataflow analysis computing per-instruction
    /// non-finite taint (`may_nf`) and sound finite interval bounds (`range`).
    fn compute_may_nonfinite(&self, order: &[usize]) -> FloatDomain {
        let n = self.insts.len();
        let mut may_nf = vec![false; n];
        let mut range = vec![FloatRange::ANY; n];

        // Pre-index DXIL intrinsic function IDs once so the inner loop does zero string compares.
        let mut fn_unary_f32 = u32::MAX;
        let mut fn_binary_f32 = u32::MAX;
        let mut fn_tertiary_f32 = u32::MAX;
        let mut is_dot_fn = vec![false; self.funcs.len()];
        for (idx, f) in self.funcs.iter().enumerate() {
            match f.name.as_str() {
                "dx.op.unary.f32" => fn_unary_f32 = idx as u32,
                "dx.op.binary.f32" => fn_binary_f32 = idx as u32,
                "dx.op.tertiary.f32" => fn_tertiary_f32 = idx as u32,
                s if s.starts_with("dx.op.dot") => is_dot_fn[idx] = true,
                _ => {}
            }
        }

        for iter in 0..8 {
            let mut changed = false;
            for &b in order {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    let inst = &self.insts[i as usize];
                    if self.types[inst.ty.0 as usize] != TypeDef::Float {
                        continue;
                    }
                    if may_nf[i as usize] {
                        range[i as usize] = FloatRange::ANY;
                        continue;
                    }
                    let (nf, rng) = match &inst.op {
                        // In DXIL bitcode Bin::UDiv on Float encodes fdiv (`v_rcp_f32` / division).
                        // Dividing a finite value by a provably finite denominator bounded away
                        // from zero (`|denom| >= 1e-10`) cannot produce ±Inf/NaN.
                        Op::Bin(Bin::UDiv, a, b) => {
                            let an = self.val_is_nonfinite(*a, &may_nf);
                            let bn = self.val_is_nonfinite(*b, &may_nf);
                            let rb = self.val_range(*b, &range);
                            if !an && !bn && (rb.lo >= 1e-10 || rb.hi <= -1e-10) {
                                let ra = self.val_range(*a, &range);
                                let rng = if rb.lo >= 1e-10 && ra.lo >= 0.0 {
                                    let hi = if ra.hi.is_finite() {
                                        let q = ra.hi / rb.lo;
                                        if q.is_finite() { q } else { f32::INFINITY }
                                    } else {
                                        f32::INFINITY
                                    };
                                    FloatRange { lo: 0.0, hi }
                                } else {
                                    FloatRange::ANY
                                };
                                (false, rng)
                            } else {
                                (true, FloatRange::ANY)
                            }
                        }
                        Op::Bin(Bin::Add, a, b) => {
                            if self.val_is_nonfinite(*a, &may_nf)
                                || self.val_is_nonfinite(*b, &may_nf)
                            {
                                (true, FloatRange::ANY)
                            } else {
                                (false, self.val_range(*a, &range).add(self.val_range(*b, &range)))
                            }
                        }
                        Op::Bin(Bin::Sub, a, b) => {
                            if self.val_is_nonfinite(*a, &may_nf)
                                || self.val_is_nonfinite(*b, &may_nf)
                            {
                                (true, FloatRange::ANY)
                            } else {
                                (false, self.val_range(*a, &range).sub(self.val_range(*b, &range)))
                            }
                        }
                        Op::Bin(Bin::Mul, a, b) => {
                            if self.val_is_nonfinite(*a, &may_nf)
                                || self.val_is_nonfinite(*b, &may_nf)
                            {
                                (true, FloatRange::ANY)
                            } else if a == b {
                                (false, self.val_range(*a, &range).sq())
                            } else {
                                (false, self.val_range(*a, &range).mul(self.val_range(*b, &range)))
                            }
                        }
                        Op::Select(c, t, f) => {
                            // Kept `v_mul_legacy_f32` select on `x * rsqrt(y)` (e.g. `normalize(v)`)
                            // sanitizes `0 * +Inf -> +0.0`; when the other factor is finite its
                            // result is finite and should not taint downstream multiplies.
                            let is_rsqrt = |v: V| -> bool {
                                matches!(
                                    v,
                                    V::Inst(j) if matches!(
                                        &self.insts[j as usize].op,
                                        Op::Call(fn_id, args)
                                            if *fn_id == fn_unary_f32
                                                && args.first().and_then(|&x| self.int_k(x)).map(|k| k.1) == Some(25)
                                    )
                                )
                            };
                            if let Some((a, b, _)) = self.match_legacy_mul_select(*c, *t, *f)
                                && ((is_rsqrt(a) && !self.val_is_nonfinite(b, &may_nf))
                                    || (is_rsqrt(b) && !self.val_is_nonfinite(a, &may_nf)))
                            {
                                (false, FloatRange::ANY)
                            } else if self.val_is_nonfinite(*t, &may_nf)
                                || self.val_is_nonfinite(*f, &may_nf)
                            {
                                (true, FloatRange::ANY)
                            } else {
                                (false, self.val_range(*t, &range).union(self.val_range(*f, &range)))
                            }
                        }
                        Op::Phi(inc) => {
                            if inc.iter().any(|&(v, _)| self.val_is_nonfinite(v, &may_nf)) {
                                (true, FloatRange::ANY)
                            } else if let Some(&(first, _)) = inc.first() {
                                let mut acc = self.val_range(first, &range);
                                for &(v, _) in &inc[1..] {
                                    acc = acc.union(self.val_range(v, &range));
                                }
                                (false, acc)
                            } else {
                                (false, FloatRange::ANY)
                            }
                        }
                        Op::Cast(Cast::UiToFp, x) => {
                            let hi = self
                                .int_bits(self.type_of(*x))
                                .filter(|&b| b <= 64)
                                .map_or(f32::INFINITY, |b| 2f32.powi(b as i32));
                            (false, FloatRange { lo: 0.0, hi })
                        }
                        Op::Cast(Cast::SiToFp, x) => {
                            let hi = self
                                .int_bits(self.type_of(*x))
                                .filter(|&b| b <= 64)
                                .map_or(f32::INFINITY, |b| 2f32.powi(b as i32));
                            (false, FloatRange { lo: -hi, hi })
                        }
                        Op::Cast(Cast::Bitcast, x) => {
                            if let V::Inst(j) = *x
                                && let Op::Cast(Cast::Bitcast, y) = self.insts[j as usize].op
                            {
                                if self.val_is_nonfinite(y, &may_nf) {
                                    (true, FloatRange::ANY)
                                } else {
                                    (false, self.val_range(y, &range))
                                }
                            } else {
                                (false, FloatRange::ANY)
                            }
                        }
                        Op::Call(f, args) => {
                            let f = *f;
                            let code = args.first().and_then(|&a| self.int_k(a)).map(|k| k.1);
                            if f == fn_unary_f32 {
                                match (code, &args[1..]) {
                                    // Saturate always clamps ±Inf/NaN to [0.0, 1.0].
                                    (Some(7), [_]) => (false, FloatRange { lo: 0.0, hi: 1.0 }),
                                    // FAbs: non-negative.
                                    (Some(6), [x]) => {
                                        if self.val_is_nonfinite(*x, &may_nf) {
                                            (true, FloatRange::ANY)
                                        } else {
                                            let rx = self.val_range(*x, &range);
                                            let lo = if rx.lo >= 0.0 {
                                                rx.lo
                                            } else if rx.hi <= 0.0 {
                                                -rx.hi
                                            } else {
                                                0.0
                                            };
                                            let hi = rx.lo.abs().max(rx.hi.abs());
                                            (false, FloatRange { lo, hi })
                                        }
                                    }
                                    // Sqrt of a finite non-negative value is always finite and >= 0.
                                    (Some(24), [x]) => {
                                        let rx = self.val_range(*x, &range);
                                        if !self.val_is_nonfinite(*x, &may_nf) && rx.lo >= 0.0 {
                                            (
                                                false,
                                                FloatRange {
                                                    lo: rx.lo.sqrt(),
                                                    hi: if rx.hi.is_finite() {
                                                        rx.hi.sqrt()
                                                    } else {
                                                        f32::INFINITY
                                                    },
                                                },
                                            )
                                        } else {
                                            (true, FloatRange::ANY)
                                        }
                                    }
                                    // Exp (2^x):
                                    // 1) Finite `x <= 64.0` (including any `x <= 0.0`, e.g. `-k * nonneg`)
                                    //    always produces a finite value in `[+0.0, 2^64]`.
                                    // 2) `pow(base, p) = Exp(mul_legacy(Log(base), p))` with `base in [0, 1]`
                                    //    and finite `p >= 0` (or plain `fmul` with `p > 0`) always produces
                                    //    a finite value in `[+0.0, 1.0]`.
                                    (Some(21), [x]) => {
                                        let rx = self.val_range(*x, &range);
                                        if !self.val_is_nonfinite(*x, &may_nf) && rx.hi <= 64.0 {
                                            let lo = if rx.lo >= -126.0 {
                                                rx.lo.exp2()
                                            } else {
                                                0.0
                                            };
                                            let hi = rx.hi.exp2();
                                            (false, FloatRange { lo, hi })
                                        } else {
                                            let prod = match *x {
                                                V::Inst(j) => match self.insts[j as usize].op {
                                                    Op::Select(c, t, fv) => self
                                                        .match_legacy_mul_select(c, t, fv)
                                                        .map(|(a, b, _)| (a, b, true)),
                                                    Op::Bin(Bin::Mul, a, b) => Some((a, b, false)),
                                                    _ => None,
                                                },
                                                _ => None,
                                            };
                                            let log_base = |v: V| -> Option<V> {
                                                let V::Inst(j) = v else { return None };
                                                let Op::Call(fn_id, a) = &self.insts[j as usize].op else {
                                                    return None;
                                                };
                                                (*fn_id == fn_unary_f32
                                                    && a.first().and_then(|&k| self.int_k(k)).map(|k| k.1) == Some(23))
                                                    .then(|| a.get(1).copied())
                                                    .flatten()
                                            };
                                            let check_pow = |base: V, exp: V, guarded: bool| -> bool {
                                                if self.val_is_nonfinite(base, &may_nf)
                                                    || self.val_is_nonfinite(exp, &may_nf)
                                                {
                                                    return false;
                                                }
                                                let rb = self.val_range(base, &range);
                                                let re = self.val_range(exp, &range);
                                                rb.lo >= 0.0
                                                    && rb.hi <= 1.0
                                                    && if guarded {
                                                        re.lo >= 0.0
                                                    } else {
                                                        re.lo >= 1e-30
                                                    }
                                            };
                                            let pow_unit = prod.is_some_and(|(a, b, guarded)| {
                                                log_base(a).is_some_and(|base| check_pow(base, b, guarded))
                                                    || log_base(b).is_some_and(|base| check_pow(base, a, guarded))
                                            });
                                            if pow_unit {
                                                (false, FloatRange { lo: 0.0, hi: 1.0 })
                                            } else {
                                                (true, FloatRange::ANY)
                                            }
                                        }
                                    }
                                    // Log (log2(x)) is finite whenever `x` is finite and `>= 1e-30`.
                                    (Some(23), [x]) => {
                                        let rx = self.val_range(*x, &range);
                                        if !self.val_is_nonfinite(*x, &may_nf) && rx.lo >= 1e-30 {
                                            let hi = if rx.hi.is_finite() {
                                                rx.hi.log2()
                                            } else {
                                                128.0
                                            };
                                            (false, FloatRange { lo: rx.lo.log2(), hi })
                                        } else {
                                            (true, FloatRange::ANY)
                                        }
                                    }
                                    // Rsqrt (1/sqrt(x)) is finite whenever `x` is finite and `>= 1e-20`.
                                    (Some(25), [x]) => {
                                        let rx = self.val_range(*x, &range);
                                        if !self.val_is_nonfinite(*x, &may_nf) && rx.lo >= 1e-20 {
                                            let lo = if rx.hi.is_finite() {
                                                1.0 / rx.hi.sqrt()
                                            } else {
                                                0.0
                                            };
                                            let hi = 1.0 / rx.lo.sqrt();
                                            (false, FloatRange { lo, hi })
                                        } else {
                                            (true, FloatRange::ANY)
                                        }
                                    }
                                    // Frc: [0, 1] for finite input.
                                    (Some(22), [x]) => {
                                        if self.val_is_nonfinite(*x, &may_nf) {
                                            (true, FloatRange::ANY)
                                        } else {
                                            (false, FloatRange { lo: 0.0, hi: 1.0 })
                                        }
                                    }
                                    // Cos / Sin: [-1, 1] for finite input.
                                    (Some(12 | 13), [x]) => {
                                        if self.val_is_nonfinite(*x, &may_nf) {
                                            (true, FloatRange::ANY)
                                        } else {
                                            (false, FloatRange { lo: -1.0, hi: 1.0 })
                                        }
                                    }
                                    // Round_ne / Round_ni / Round_pi / Round_z.
                                    (Some(26..=29), [x]) => {
                                        if self.val_is_nonfinite(*x, &may_nf) {
                                            (true, FloatRange::ANY)
                                        } else {
                                            let rx = self.val_range(*x, &range);
                                            (
                                                false,
                                                FloatRange {
                                                    lo: rx.lo.floor(),
                                                    hi: rx.hi.ceil(),
                                                },
                                            )
                                        }
                                    }
                                    // Tan can create ±Inf or NaN from finite inputs.
                                    (Some(17), _) => (true, FloatRange::ANY),
                                    (_, [x]) => (self.val_is_nonfinite(*x, &may_nf), FloatRange::ANY),
                                    _ => (false, FloatRange::ANY),
                                }
                            } else if f == fn_binary_f32 {
                                match (code, &args[1..]) {
                                    // FMax / FMin: bounded constant clamp `FMin(FMax(x, lo), hi)` is
                                    // always finite (even for ±Inf/NaN, since DXIL maxNum/minNum skip NaN).
                                    (Some(35 | 36), [a, b]) => {
                                        let is_max = code == Some(35);
                                        let an = self.val_is_nonfinite(*a, &may_nf);
                                        let bn = self.val_is_nonfinite(*b, &may_nf);
                                        if !an && !bn {
                                            let ra = self.val_range(*a, &range);
                                            let rb = self.val_range(*b, &range);
                                            let rng = if is_max {
                                                FloatRange {
                                                    lo: ra.lo.max(rb.lo),
                                                    hi: ra.hi.max(rb.hi),
                                                }
                                            } else {
                                                FloatRange {
                                                    lo: ra.lo.min(rb.lo),
                                                    hi: ra.hi.min(rb.hi),
                                                }
                                            };
                                            (false, rng)
                                        } else {
                                            // Check 1-step clamp `FMin(FMax(x, k1), k2)` or `FMax(FMin(x, k1), k2)`.
                                            let other = if is_max { 36 } else { 35 };
                                            let (inner, outer_k) = if self.float_k(*b).is_some() {
                                                (*a, *b)
                                            } else {
                                                (*b, *a)
                                            };
                                            if let Some(ko) = self.float_k(outer_k).filter(|k| k.is_finite())
                                                && let V::Inst(j) = inner
                                                && let Op::Call(ifn, iargs) = &self.insts[j as usize].op
                                                && *ifn == fn_binary_f32
                                                && iargs.first().and_then(|&x| self.int_k(x)).map(|x| x.1)
                                                    == Some(other)
                                                && let Some(ki) = iargs[1..]
                                                    .iter()
                                                    .find_map(|&x| self.float_k(x))
                                                    .filter(|k| k.is_finite())
                                            {
                                                (
                                                    false,
                                                    FloatRange {
                                                        lo: ko.min(ki),
                                                        hi: ko.max(ki),
                                                    },
                                                )
                                            } else {
                                                (true, FloatRange::ANY)
                                            }
                                        }
                                    }
                                    _ => (false, FloatRange::ANY),
                                }
                            } else if f == fn_tertiary_f32 {
                                match (code, &args[1..]) {
                                    (Some(46), [a, b, c]) => {
                                        if self.val_is_nonfinite(*a, &may_nf)
                                            || self.val_is_nonfinite(*b, &may_nf)
                                            || self.val_is_nonfinite(*c, &may_nf)
                                        {
                                            (true, FloatRange::ANY)
                                        } else {
                                            let ab = if a == b {
                                                self.val_range(*a, &range).sq()
                                            } else {
                                                self.val_range(*a, &range)
                                                    .mul(self.val_range(*b, &range))
                                            };
                                            (false, ab.add(self.val_range(*c, &range)))
                                        }
                                    }
                                    _ => (false, FloatRange::ANY),
                                }
                            } else if is_dot_fn[f as usize] {
                                (
                                    args[1..].iter().any(|&a| self.val_is_nonfinite(a, &may_nf)),
                                    FloatRange::ANY,
                                )
                            } else {
                                (false, FloatRange::ANY)
                            }
                        }
                        _ => (false, FloatRange::ANY),
                    };
                    if nf {
                        may_nf[i as usize] = true;
                        range[i as usize] = FloatRange::ANY;
                        changed = true;
                    } else {
                        let prev = range[i as usize];
                        if rng.lo.to_bits() != prev.lo.to_bits()
                            || rng.hi.to_bits() != prev.hi.to_bits()
                        {
                            range[i as usize] = rng;
                            if iter > 0 {
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        FloatDomain { may_nf, range }
    }

    /// `x` where `v` is the first lane's read of `x`.
    fn first_lane_of(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        match &args[..] {
            &[op, x]
                if self.funcs[*f as usize]
                    .name
                    .starts_with("dx.op.waveReadLaneFirst.")
                    && self.int_k(op) == Some((32, 118)) =>
            {
                Some(x)
            }
            _ => None,
        }
    }

    /// Whether `h` is a handle annotated as a raw buffer the program cannot
    /// write through it (kind 11, without the UAV bit).
    fn read_only_raw(&self, h: Option<V>) -> bool {
        let Some(V::Inst(h)) = h else { return false };
        let Op::Call(f, args) = &self.insts[h as usize].op else {
            return false;
        };
        let Some(&V::Const(props)) = args.get(2) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return false;
        };
        self.funcs[*f as usize].name == "dx.op.annotateHandle"
            && fields
                .first()
                .is_some_and(|&k| self.int_k(V::Const(k)) == Some((32, 11)))
    }

    /// [`FOLD`]: which values are one value in every lane of the host wave
    /// that has them: constants, the group's id, the results of wave
    /// operations, reads of constant buffers and of read-only raw buffers at
    /// such places, arithmetic of such values, and a join of such values
    /// where every lane comes by the same edge (no branch of a lane's own
    /// condition parts the lanes between the block above the join and the
    /// edge, or one that does lets them meet again before it). A value made
    /// in a loop that such a branch parts is not one outside that loop:
    /// its lanes may leave in different rounds.
    fn wave_uniform(&self) -> Uniform<'_> {
        let n = self.blocks.len();
        let tree = self.dominator_tree();
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        for &b in &tree.order {
            for &c in &tree.children[b] {
                idom[c] = b;
            }
        }
        let mut block_of = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                block_of[i as usize] = b;
            }
        }
        let uni = block_of.iter().map(|&b| b != usize::MAX).collect();
        let mut u = Uniform {
            m: self,
            block_of,
            preds: tree.preds,
            idom,
            loops: Vec::new(),
            parted: Vec::new(),
            uni,
        };
        for &h in &tree.order {
            let latches: Vec<usize> = u.preds[h]
                .iter()
                .copied()
                .filter(|&p| u.dominates(h, p))
                .collect();
            if latches.is_empty() {
                continue;
            }
            let mut body = vec![false; n];
            body[h] = true;
            let mut stack = latches;
            while let Some(x) = stack.pop() {
                if !body[x] {
                    body[x] = true;
                    stack.extend(&u.preds[x]);
                }
            }
            u.loops.push(body);
        }
        u.parted = vec![false; u.loops.len()];
        // From every value one value, until each holds of its operands.
        loop {
            let mut changed = false;
            for i in 0..self.insts.len() {
                if u.uni[i] && !u.op(i as u32) {
                    u.uni[i] = false;
                    changed = true;
                }
            }
            for l in 0..u.loops.len() {
                if !u.parted[l] && (0..n).any(|x| u.loops[l][x] && u.lane_branch(x).is_some()) {
                    u.parted[l] = true;
                    changed = true;
                }
            }
            if !changed {
                return u;
            }
        }
    }

    /// [`FOLD`]: see [`Module::wave_uniform`]. Returns whether anything
    /// changed.
    fn fold_uniform_wave_reads(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let (repl, heap) = {
            let u = self.wave_uniform();
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut heap = Vec::new();
            for (i, &b) in u.block_of.iter().enumerate() {
                let Op::Call(f, args) = &self.insts[i].op else {
                    continue;
                };
                if b == usize::MAX {
                    continue;
                }
                if let Some(x) = self.first_lane_of(V::Inst(i as u32))
                    && u.is_u(x, b)
                {
                    repl[i] = Some(x);
                } else if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && let &[_, index, _, per_lane] = &args[..]
                    && self.int_k(per_lane) == Some((1, 1))
                    && u.is_u(index, b)
                {
                    heap.push(i);
                }
            }
            (repl, heap)
        };
        let no = self.bool(false);
        for &i in &heap {
            if let Op::Call(_, args) = &mut self.insts[i].op {
                args[3] = no;
            }
        }
        if repl.iter().all(Option::is_none) {
            return !heap.is_empty();
        }
        let (blocks, insts) = (&mut self.blocks, &mut self.insts);
        for blk in blocks.iter_mut() {
            blk.body.retain(|&i| repl[i as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        for blk in blocks.iter() {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }


    /// Folds a `v_mul_legacy_f32` zero-guard `select(z, +0.0, fmul(a, b))` to
    /// plain `fmul(a, b)` according to [`crate::emit::legacy_mul_mode`].
    fn fold_legacy_mul_select(
        &self,
        cond: V,
        t: V,
        f: V,
        fdom: Option<&FloatDomain>,
    ) -> Option<V> {
        let (a, b, single) = self.match_legacy_mul_select(cond, t, f)?;
        if a == b {
            return Some(f);
        }
        match crate::emit::legacy_mul_mode() {
            crate::emit::LegacyMul::Plain => return Some(f),
            crate::emit::LegacyMul::Safe => {
                if let Some(dom) = fdom {
                    let is_nf = |v: V| self.val_is_nonfinite(v, &dom.may_nf);
                    let is_nonzero_finite = |v: V| {
                        if is_nf(v) {
                            return false;
                        }
                        let r = self.val_range(v, &dom.range);
                        r.lo >= 1e-30 || r.hi <= -1e-30
                    };
                    // For a single-factor zero guard `select(x == 0, +0, fmul(x, other))`,
                    // non-zero/Inf/NaN `x` already bypasses the select, so only `other`
                    // needs to be finite (ensuring `±0 * other == ±0`, never NaN).
                    if single {
                        if !is_nf(b) {
                            return Some(f);
                        }
                    } else if (!is_nf(a) && !is_nf(b))
                        || is_nonzero_finite(a)
                        || is_nonzero_finite(b)
                    {
                        return Some(f);
                    }
                }
            }
            crate::emit::LegacyMul::Exact => {}
        }
        const DEPTH: u32 = 8;
        let pa = self.float_nonneg_info(a, DEPTH);
        let pb = self.float_nonneg_info(b, DEPTH);
        let safe = if single {
            pa.nonneg_zero && pb.nonneg_zero && pb.bound.is_some()
        } else {
            (pa.nonneg_zero && pa.bound.is_some() && pb.nonneg_zero && pb.bound.is_some())
                || (self.is_pos_normal_f32_const(a) && pb.nonneg_zero)
                || (self.is_pos_normal_f32_const(b) && pa.nonneg_zero)
        };
        safe.then_some(f)
    }

    /// Sound upper bound on a 32-bit unsigned integer SSA value (exact).
    fn known_u32_max(&self, v: V, depth: u32, ff: &FixedFuncs) -> u32 {
        if let Some((_, k)) = self.int_k(v) {
            return k as u32;
        }
        let V::Inst(i) = v else {
            return u32::MAX;
        };
        let Some(depth) = depth.checked_sub(1) else {
            return u32::MAX;
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => {
                self.known_u32_max(*a, depth, ff).min(self.known_u32_max(*b, depth, ff))
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((_, k)) = self.int_k(*b)
                    && k < 32
                {
                    self.known_u32_max(*a, depth, ff) >> (k as u32)
                } else {
                    u32::MAX
                }
            }
            Op::Bin(Bin::Shl, a, b) => {
                if let Some((_, k)) = self.int_k(*b)
                    && k < 32
                {
                    let ma = u64::from(self.known_u32_max(*a, depth, ff));
                    let shifted = ma << k;
                    if shifted <= u64::from(u32::MAX) { shifted as u32 } else { u32::MAX }
                } else {
                    u32::MAX
                }
            }
            Op::Bin(Bin::Or, a, b) => {
                let cover = |m: u32| if m == 0 { 0 } else { u32::MAX >> m.leading_zeros() };
                cover(self.known_u32_max(*a, depth, ff)) | cover(self.known_u32_max(*b, depth, ff))
            }
            Op::Bin(Bin::Add, a, b) => self
                .known_u32_max(*a, depth, ff)
                .checked_add(self.known_u32_max(*b, depth, ff))
                .unwrap_or(u32::MAX),
            Op::Select(c, t, f) => {
                let tm = if self.is_in_heap_offset(*c, *t, ff) {
                    CONSTANTS_REACH as u32
                } else {
                    self.known_u32_max(*t, depth, ff)
                };
                tm.max(self.known_u32_max(*f, depth, ff))
            }
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(b) if b < 32 => (1u32 << b) - 1,
                _ => u32::MAX,
            },
            Op::Cast(Cast::Bitcast, x) => {
                // Host view shift table (`SLOT_SHIFTS`, t253 space1) entries are always 0, 4, 8, or 12.
                if let V::Inst(ex) = *x
                    && let Op::Extract(V::Inst(ld), 0) = self.insts[ex as usize].op
                    && self.is_root_srv_read(ld, SLOT_SHIFTS, ff)
                {
                    12
                } else {
                    u32::MAX
                }
            }
            Op::Call(f, args) => {
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && self.int_k(args[0]).is_some_and(|k| k.1 == 40)
                {
                    self.known_u32_max(args[1], depth, ff)
                        .min(self.known_u32_max(args[2], depth, ff))
                } else {
                    u32::MAX
                }
            }
            _ => u32::MAX,
        }
    }

    /// Recognizes `cond = ((entry >> 31) != 0)` and `t = (entry << 4)` where
    /// `entry` was loaded from the host's table list (`SLOT_TABLES`, t252):
    /// the host only sets `CONSTANTS_IN_HEAP`/`BYTES_IN_HEAP` (bit 31) for
    /// offsets `<= CONSTANTS_REACH` (`HostHeap::heap_view`).
    fn is_in_heap_offset(&self, cond: V, t: V, ff: &FixedFuncs) -> bool {
        let V::Inst(ti) = t else { return false };
        let Op::Bin(Bin::Shl, entry, k4) = self.insts[ti as usize].op else {
            return false;
        };
        if self.int_k(k4) != Some((32, 4)) {
            return false;
        }
        let V::Inst(ei) = entry else { return false };
        let Op::Cast(Cast::Bitcast, V::Inst(ex)) = self.insts[ei as usize].op else {
            return false;
        };
        let Op::Extract(V::Inst(ld), 0) = self.insts[ex as usize].op else {
            return false;
        };
        if !self.is_root_srv_read(ld, SLOT_TABLES, ff) {
            return false;
        }
        let V::Inst(ci) = cond else { return false };
        let Op::Cmp(pred::NE, a, b) = self.insts[ci as usize].op else {
            return false;
        };
        let flag = if self.int_k(b) == Some((32, 0)) {
            a
        } else if self.int_k(a) == Some((32, 0)) {
            b
        } else {
            return false;
        };
        let V::Inst(fi) = flag else { return false };
        let Op::Bin(Bin::LShr, e2, k31) = self.insts[fi as usize].op else {
            return false;
        };
        e2 == entry && self.int_k(k31) == Some((32, 31))
    }

    fn is_root_srv_read(&self, i: u32, slot: u8, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        let check = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            Some(
                field(0)? == u64::from(slot)
                    && field(2)? == u64::from(ROOT_CBV_SPACE)
                    && field(3)? == 0,
            )
        };
        check().unwrap_or(false)
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types.get(ty.0 as usize)? {
            TypeDef::Int(bits) => Some(*bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = self.consts.get(i as usize)? else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    #[cfg(test)]
    pub(crate) fn bin_const_count(&self, target: Bin, rhs: u64) -> usize {
        self.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| {
                matches!(
                    self.insts[i as usize].op,
                    Op::Bin(op, _, k) if op == target && self.int_k(k).is_some_and(|(_, v)| v == rhs)
                )
            })
            .count()
    }

    #[cfg(test)]
    pub(crate) fn entry_table_base_stats(
        &self,
        base_byte: V,
        table_handle: Option<V>,
    ) -> (usize, Vec<u32>) {
        let V::Inst(base_id) = base_byte else {
            return (0, Vec::new());
        };
        let entry = &self.blocks[0].body;
        let entry_lshr5 = if entry.contains(&base_id)
            && let Op::Bin(Bin::Shl, V::Inst(slot_id), k2) = self.insts[base_id as usize].op
            && self.int_k(k2).is_some_and(|(_, v)| v == 2)
            && entry.contains(&slot_id)
            && let Op::Bin(Bin::LShr, _, k5) = self.insts[slot_id as usize].op
            && self.int_k(k5).is_some_and(|(_, v)| v == 5)
        {
            1
        } else {
            0
        };
        let Some(handle) = table_handle else {
            return (entry_lshr5, Vec::new());
        };
        let mut offsets: Vec<u32> = self
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter_map(|&i| {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    return None;
                };
                if !self.funcs[*f as usize]
                    .name
                    .starts_with("dx.op.rawBufferLoad")
                    || args.get(1) != Some(&handle)
                {
                    return None;
                }
                let mut byte_arg = *args.get(2)?;
                if let V::Inst(clamp_id) = byte_arg
                    && let Op::Call(cf, cargs) = &self.insts[clamp_id as usize].op
                    && self.funcs[*cf as usize].name == "dx.op.binary.i32"
                    && cargs.len() == 3
                    && self.int_k(cargs[0]).is_some_and(|(_, op)| op == 40)
                    && self.int_k(cargs[2]).is_some_and(|(_, m)| m == 0x7fff_ffc0)
                {
                    byte_arg = cargs[1];
                }
                if byte_arg == base_byte {
                    return Some(0);
                }
                let V::Inst(add_id) = byte_arg else {
                    return None;
                };
                match self.insts[add_id as usize].op {
                    Op::Bin(Bin::Add, a, b) if a == base_byte => {
                        self.int_k(b).map(|(_, v)| v as u32)
                    }
                    Op::Bin(Bin::Add, a, b) if b == base_byte => {
                        self.int_k(a).map(|(_, v)| v as u32)
                    }
                    _ => None,
                }
            })
            .collect();
        offsets.sort_unstable();
        offsets.dedup();
        (entry_lshr5, offsets)
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(
        &mut self,
        i: u32,
        changed: &mut bool,
        ff: &FixedFuncs,
        fdom: Option<&FloatDomain>,
    ) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ if bits == 32 && op == Bin::And => {
                        let was_changed = *changed;
                        if let Some(v) = self.fold_int_bin(i, op, a, b, bits, changed) {
                            return Some(v);
                        }
                        if *changed != was_changed {
                            return None;
                        }
                        if let Some((x, m)) = match (ka, kb) {
                            (None, Some(m)) => Some((a, m as u32)),
                            (Some(m), None) => Some((b, m as u32)),
                            _ => None,
                        } {
                            // Redundant low-bit mask `x & ((1 << n) - 1)` when `x <= mask`.
                            if m != 0 && (m & m.wrapping_add(1)) == 0 && self.known_u32_max(x, 6, ff) <= m {
                                return Some(x);
                            }
                            // Unpack low 16 bits of packed pair `(lo | (hi << s)) & 0xffff == lo`
                            // whenever `s >= 16` and `lo <= 0xffff`.
                            if m == 0xffff
                                && let V::Inst(oi) = x
                                && let Op::Bin(Bin::Or, p, q) = self.insts[oi as usize].op
                            {
                                let shifted_ge16 = |v: V| {
                                    let V::Inst(si) = v else { return false };
                                    let Op::Bin(Bin::Shl, _, s) = self.insts[si as usize].op else {
                                        return false;
                                    };
                                    self.int_k(s).is_some_and(|(_, k)| k >= 16 && k < 32)
                                };
                                if shifted_ge16(p) && self.known_u32_max(q, 6, ff) <= 0xffff {
                                    return Some(q);
                                }
                                if shifted_ge16(q) && self.known_u32_max(p, 6, ff) <= 0xffff {
                                    return Some(p);
                                }
                            }
                        }
                        None
                    }
                    _ if bits == 32 && op == Bin::LShr && kb == Some(16) => {
                        // Unpack high 16 bits of packed pair `(lo | (hi << 16)) >> 16 == hi`
                        // whenever `lo <= 0xffff` and `hi <= 0xffff`.
                        if let V::Inst(oi) = a
                            && let Op::Bin(Bin::Or, p, q) = self.insts[oi as usize].op
                        {
                            let shl16_hi = |v: V| -> Option<V> {
                                let V::Inst(si) = v else { return None };
                                let Op::Bin(Bin::Shl, hi, s) = self.insts[si as usize].op else {
                                    return None;
                                };
                                (self.int_k(s) == Some((32, 16))).then_some(hi)
                            };
                            if let Some(hi) = shl16_hi(p)
                                && self.known_u32_max(q, 6, ff) <= 0xffff
                                && self.known_u32_max(hi, 6, ff) <= 0xffff
                            {
                                return Some(hi);
                            }
                            if let Some(hi) = shl16_hi(q)
                                && self.known_u32_max(p, 6, ff) <= 0xffff
                                && self.known_u32_max(hi, 6, ff) <= 0xffff
                            {
                                return Some(hi);
                            }
                        }
                        self.fold_int_bin(i, op, a, b, bits, changed)
                    }
                    _ => self.fold_int_bin(i, op, a, b, bits, changed),
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (x, y) = match (&self.consts[x as usize].1, &self.consts[y as usize].1) {
                    (Const::Float(x), Const::Float(y)) => (f32::from_bits(*x), f32::from_bits(*y)),
                    (Const::Half(x), Const::Half(y)) => (f16_to_f32(*x), f16_to_f32(*y)),
                    _ => return None,
                };
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                // Unsigned wrap check `(off + shift) < shift` is always false when
                // `known_u32_max(off) + known_u32_max(shift) <= u32::MAX`.
                if p == pred::IULT
                    && let V::Inst(sum_id) = a
                    && let Op::Bin(Bin::Add, x, y) = self.insts[sum_id as usize].op
                    && (x == b || y == b)
                {
                    let other = if x == b { y } else { x };
                    if self
                        .known_u32_max(other, 6, ff)
                        .checked_add(self.known_u32_max(b, 6, ff))
                        .is_some()
                    {
                        return Some(self.bool(false));
                    }
                }
                self.fold_int_cmp(i, p, a, b, changed)
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // On a condition's opposite: the operands the other way round.
                let mut inner = false;
                while let Some(x) = self.bool_not(c) {
                    (c, t, f, inner) = (x, f, t, true);
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                // A bit chosen by a bit: the condition, its opposite, or
                // an `or` or `and` with it.
                if self.int_bits(ty) == Some(1) {
                    let op = match (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1)) {
                        (Some(1), Some(0)) => return Some(c),
                        (Some(0), Some(1)) => Some(Op::Bin(Bin::Xor, c, self.bool(true))),
                        (Some(1), _) => Some(Op::Bin(Bin::Or, c, f)),
                        (_, Some(0)) => Some(Op::Bin(Bin::And, c, t)),
                        _ => None,
                    };
                    if let Some(op) = op {
                        return self.rewrite(i, op, changed);
                    }
                }
                if matches!(self.types[ty.0 as usize], TypeDef::Float)
                    && let Some(prod) = self.fold_legacy_mul_select(c, t, f, fdom)
                {
                    return Some(prod);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        if let V::Inst(s) = x
                            && let Op::Select(c, a, b) = self.insts[s as usize].op
                            && let Some(a2) = self.free_bitcast(a, from, ty)
                            && let Some(b2) = self.free_bitcast(b, from, ty)
                        {
                            self.insts[i as usize].op = Op::Select(c, a2, b2);
                            *changed = true;
                            return None;
                        }
                        self.const_bitcast(x, from, ty)
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            // A ballot's words above the host's lanes.
            Op::Extract(V::Inst(r), n) => {
                let Op::Call(f, _) = self.insts[r as usize].op else {
                    return None;
                };
                (n >= 1
                    && self.funcs[f as usize].name == "dx.op.waveActiveBallot"
                    && host_max_wave() == 32)
                    .then(|| self.k(ty, 32, 0))
            }
            Op::Call(f, ref args) => {
                // Dead UMin(x, limit) -> x when known_u32_max(x) <= limit.
                if self.funcs[f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && self.int_k(args[0]).is_some_and(|k| k.1 == 40)
                {
                    let (a, b) = (args[1], args[2]);
                    if let Some((32, kb)) = self.int_k(b)
                        && self.known_u32_max(a, 6, ff) <= kb as u32
                    {
                        return Some(a);
                    }
                    if let Some((32, ka)) = self.int_k(a)
                        && self.known_u32_max(b, 6, ff) <= ka as u32
                    {
                        return Some(b);
                    }
                }
                self.fold_call(i, changed)
            }
            _ => None,
        }
    }

    /// Gives instruction `i` the operation `op` (simpler, of the same value).
    fn rewrite(&mut self, i: u32, op: Op, changed: &mut bool) -> Option<V> {
        self.insts[i as usize].op = op;
        *changed = true;
        None
    }

    /// `x` where `v` is `x ^ true`.
    fn bool_not(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Xor, x, k) | Op::Bin(Bin::Xor, k, x) if self.int_k(k) == Some((1, 1)) => {
                Some(x)
            }
            _ => None,
        }
    }

    /// A bound the 32-bit integer `v` does not pass (`u32::MAX`: none
    /// known).
    fn u32_upper_bound(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        let (V::Inst(i), Some(depth)) = (v, depth.checked_sub(1)) else {
            return u32::MAX;
        };
        let of = |v: V| self.u32_upper_bound(v, depth);
        match &self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => of(*a).min(of(*b)),
            Op::Bin(Bin::LShr, a, b) => match self.int_k(*b) {
                Some((32, s)) if s < 32 => of(*a) >> s,
                _ => u32::MAX,
            },
            Op::Bin(Bin::Add, a, b) => of(*a).saturating_add(of(*b)),
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(bits) if bits < 32 => mask(bits) as u32,
                _ => u32::MAX,
            },
            Op::Select(_, t, f) => match self.mbcnt_excess(v) {
                Some(x) if of(x) < u32::MAX => of(x).saturating_sub(32),
                _ => of(*t).max(of(*f)),
            },
            Op::Call(f, args) => match (self.funcs[*f as usize].name.as_str(), &args[..]) {
                // UMin
                ("dx.op.binary.i32", [op, a, b]) if self.int_k(*op) == Some((32, 40)) => {
                    of(*a).min(of(*b))
                }
                // (The cache keys on a host of 32 lanes, not on other widths.)
                ("dx.op.waveGetLaneIndex", _) if host_max_wave() == 32 => 31,
                _ => u32::MAX,
            },
            _ => u32::MAX,
        }
    }

    /// How many of the 32-bit integer `v`'s low bits are known zero.
    fn low_zero_bits(&self, v: V) -> u32 {
        let zeros = |k: V| {
            self.int_k(k)
                .map_or(0, |(_, k)| (k as u32).trailing_zeros())
        };
        if self.int_k(v).is_some() {
            return zeros(v);
        }
        let V::Inst(i) = v else { return 0 };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Shl, _, s) => match self.int_k(s) {
                Some((_, s)) if s < 32 => s as u32,
                _ => 0,
            },
            Op::Bin(Bin::Mul | Bin::And, a, b) => zeros(a).max(zeros(b)),
            _ => 0,
        }
    }

    /// `(x, k)` where `v` is `x + k` or `x - (-k)`, `k` a constant of `bits`
    /// bits.
    fn split_add_sub_k(&self, bits: u32, v: V) -> Option<(V, u64)> {
        let V::Inst(i) = v else { return None };
        let k = |v: V| self.int_k(v).filter(|k| k.0 == bits).map(|k| k.1);
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add, x, y) => match (k(x), k(y)) {
                (_, Some(k)) => Some((x, k)),
                (Some(k), _) => Some((y, k)),
                _ => None,
            },
            Op::Bin(Bin::Sub, x, y) => Some((x, k(y)?.wrapping_neg())),
            _ => None,
        }
    }

    /// `x` where `v` is `x` at most 32: `UMin(x, 32)` or its select (the
    /// count of a `v_mbcnt` over the low half).
    fn mbcnt_clamped(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let k32 = |v: V| self.int_k(v) == Some((32, 32));
        match &self.insts[i as usize].op {
            Op::Select(c, t, f) => {
                let V::Inst(c) = *c else { return None };
                let Op::Cmp(p, x, k) = self.insts[c as usize].op else {
                    return None;
                };
                let clamped = k32(k)
                    && match p {
                        pred::IUGE => k32(*t) && *f == x,
                        pred::IULT => k32(*f) && *t == x,
                        _ => false,
                    };
                clamped.then_some(x)
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                match &args[..] {
                    [op, a, b] if self.int_k(*op) == Some((32, 40)) && k32(*b) => Some(*a),
                    [op, a, b] if self.int_k(*op) == Some((32, 40)) && k32(*a) => Some(*b),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `x` where `v` is what `x` passes 32 by, 0 below it (the lane a
    /// `v_mbcnt` over the high half counts to).
    fn mbcnt_excess(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Select(V::Inst(c), t, f) = self.insts[i as usize].op else {
            return None;
        };
        let Op::Cmp(p, x, k) = self.insts[c as usize].op else {
            return None;
        };
        let less = |v: V| {
            let V::Inst(s) = v else { return false };
            matches!(self.insts[s as usize].op,
                Op::Bin(Bin::Sub, a, b) if a == x && self.int_k(b) == Some((32, 32)))
        };
        let zero = |v: V| self.int_k(v) == Some((32, 0));
        let excess = self.int_k(k) == Some((32, 32))
            && match p {
                pred::IULT => zero(t) && less(f),
                pred::IUGE => zero(f) && less(t),
                _ => false,
            };
        excess.then_some(x)
    }

    /// `s` where `v` is `(1 << s) - 1`.
    fn low_mask_of(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Bin(Bin::Sub, shl, one) = self.insts[i as usize].op else {
            return None;
        };
        let V::Inst(shl) = shl else { return None };
        let Op::Bin(Bin::Shl, one2, s) = self.insts[shl as usize].op else {
            return None;
        };
        (self.int_k(one) == Some((32, 1)) && self.int_k(one2) == Some((32, 1))).then_some(s)
    }

    /// Whether `s` is `x & 31`.
    fn is_m31_of(&self, s: V, x: V) -> bool {
        let V::Inst(s) = s else { return false };
        matches!(self.insts[s as usize].op,
            Op::Bin(Bin::And, a, k) if a == x && self.int_k(k) == Some((32, 31)))
    }

    /// [`FOLD`] of an integer operation `i` (`op` of `a` and `b`, of `bits`
    /// bits, not both constants) beyond [`Module::simplify`]'s identities.
    fn fold_int_bin(
        &mut self,
        i: u32,
        op: Bin,
        a: V,
        b: V,
        bits: u32,
        changed: &mut bool,
    ) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
        match (op, ka, kb) {
            (Bin::Sub | Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
            (Bin::And | Bin::Or, _, _)
                if bits == 1 && (self.bool_not(a) == Some(b) || self.bool_not(b) == Some(a)) =>
            {
                Some(self.bool(op == Bin::Or))
            }
            // Constants added in a row: one sum.
            (Bin::Add | Bin::Sub, _, Some(k)) | (Bin::Add, Some(k), _) => {
                let (x, k) = match (op, kb) {
                    (Bin::Sub, _) => (a, k.wrapping_neg()),
                    (_, Some(_)) => (a, k),
                    _ => (b, k),
                };
                let (y, inner) = self.split_add_sub_k(bits, x)?;
                let net = inner.wrapping_add(k) & mask(bits);
                if net == 0 {
                    return Some(y);
                }
                let net = self.k(ty, bits, net);
                self.rewrite(i, Op::Bin(Bin::Add, y, net), changed)
            }
            // Unsigned division by a power of two: a shift, a mask.
            (Bin::UDiv, _, Some(k)) if k.is_power_of_two() => {
                let s = self.k(ty, bits, u64::from(k.trailing_zeros()));
                self.rewrite(i, Op::Bin(Bin::LShr, a, s), changed)
            }
            (Bin::URem, _, Some(k)) if k.is_power_of_two() => {
                let m = self.k(ty, bits, k - 1);
                self.rewrite(i, Op::Bin(Bin::And, a, m), changed)
            }
            (Bin::And, _, Some(m)) | (Bin::And, Some(m), _) if bits == 32 => {
                let (x, m_v) = if kb.is_some() { (a, b) } else { (b, a) };
                self.fold_and_mask(i, x, m_v, m as u32, changed)
            }
            // A shift back that drops no bit the shift there kept.
            (Bin::LShr, _, Some(s)) if bits == 32 && s < 32 => {
                let V::Inst(l) = a else { return None };
                let Op::Bin(Bin::Shl, x, s1) = self.insts[l as usize].op else {
                    return None;
                };
                let Some((32, s1)) = self.int_k(s1) else {
                    return None;
                };
                if s1 == 0 || s1 > s || self.u32_upper_bound(x, 4) > u32::MAX >> s1 {
                    return None;
                }
                if s1 == s {
                    return Some(x);
                }
                let s = self.k(ty, 32, s - s1);
                self.rewrite(i, Op::Bin(Bin::LShr, x, s), changed)
            }
            (Bin::Add, None, None) => {
                // The counts of a `v_mbcnt` over both halves: the lane.
                for (lo, hi) in [(a, b), (b, a)] {
                    if let (Some(x), Some(y)) = (self.mbcnt_clamped(lo), self.mbcnt_excess(hi))
                        && x == y
                    {
                        return Some(x);
                    }
                }
                // countbits(c ? 0 : x) + countbits(c ? x : 0): countbits(x).
                let count_of_select = |v: V| -> Option<(u32, V, V, V, bool)> {
                    let V::Inst(n) = v else { return None };
                    let Op::Call(f, args) = &self.insts[n as usize].op else {
                        return None;
                    };
                    let &[op, V::Inst(s)] = &args[..] else {
                        return None;
                    };
                    if self.funcs[*f as usize].name != "dx.op.unaryBits.i32"
                        || self.int_k(op) != Some((32, 31))
                    {
                        return None;
                    }
                    let Op::Select(c, t, e) = self.insts[s as usize].op else {
                        return None;
                    };
                    if self.int_k(t) == Some((32, 0)) {
                        Some((*f, op, c, e, false))
                    } else if self.int_k(e) == Some((32, 0)) {
                        Some((*f, op, c, t, true))
                    } else {
                        None
                    }
                };
                let (Some((f, op, c, x, on)), Some((_, _, c2, x2, on2))) =
                    (count_of_select(a), count_of_select(b))
                else {
                    return None;
                };
                if c != c2 || x != x2 || on == on2 {
                    return None;
                }
                self.rewrite(i, Op::Call(f, vec![op, x]), changed)
            }
            _ => None,
        }
    }

    /// [`FOLD`] of `i`, `x & m` with the constant `m_v` (`m`, neither 0 nor
    /// all ones).
    fn fold_and_mask(&mut self, i: u32, x: V, m_v: V, m: u32, changed: &mut bool) -> Option<V> {
        // ((y << s) >> s) & m, with no bit of m above 32 - s: y & m.
        if let V::Inst(l) = x
            && let Op::Bin(Bin::LShr, shl, s) = self.insts[l as usize].op
            && let Some((32, s)) = self.int_k(s)
            && (1..32).contains(&s)
            && let V::Inst(shl) = shl
            && let Op::Bin(Bin::Shl, y, s2) = self.insts[shl as usize].op
            && self.int_k(s2) == Some((32, s))
            && m >> (32 - s) == 0
        {
            return self.rewrite(i, Op::Bin(Bin::And, y, m_v), changed);
        }
        // The low bits alone, of a value with no other.
        if !m.wrapping_add(1).is_power_of_two() {
            return None;
        }
        if self.u32_upper_bound(x, 4) <= m {
            return Some(x);
        }
        // Of a sum with a term whose low bits are zero: the other term's.
        let V::Inst(s) = x else { return None };
        let Op::Bin(Bin::Add, y, z) = self.insts[s as usize].op else {
            return None;
        };
        let low = (m + 1).trailing_zeros();
        let rest = if self.low_zero_bits(y) >= low {
            z
        } else if self.low_zero_bits(z) >= low {
            y
        } else {
            return None;
        };
        if self.u32_upper_bound(rest, 4) <= m {
            return Some(rest);
        }
        self.rewrite(i, Op::Bin(Bin::And, rest, m_v), changed)
    }

    /// [`FOLD`] of the integer comparison `i` (`p` of `a` and `b`) beyond
    /// [`Module::simplify`]'s.
    fn fold_int_cmp(&mut self, i: u32, p: u8, a: V, b: V, changed: &mut bool) -> Option<V> {
        // Of a value below the constant it is compared with.
        if let Some((32, k)) = self.int_k(b)
            && self.u32_upper_bound(a, 4) < k as u32
        {
            match p {
                pred::IULT | pred::IULE | pred::NE => return Some(self.bool(true)),
                pred::IUGE | pred::IUGT | pred::EQ => return Some(self.bool(false)),
                _ => {}
            }
        }
        if !matches!(p, pred::EQ | pred::NE) {
            return None;
        }
        for (x, k_v) in [(a, b), (b, a)] {
            let (Some((_, k)), V::Inst(xi)) = (self.int_k(k_v), x) else {
                continue;
            };
            // countbits(y) and UMin(y, nonzero) are zero where y is.
            if k == 0
                && let Op::Call(f, args) = &self.insts[xi as usize].op
            {
                let name = self.funcs[*f as usize].name.as_str();
                let nonzero = |v: V| self.int_k(v).is_some_and(|k| k.1 != 0);
                let y = match (name, &args[..]) {
                    ("dx.op.unaryBits.i32", &[op, y]) if self.int_k(op) == Some((32, 31)) => {
                        Some(y)
                    }
                    ("dx.op.binary.i32", &[op, y, n]) if self.int_k(op) == Some((32, 40)) => {
                        if nonzero(n) {
                            Some(y)
                        } else {
                            nonzero(y).then_some(n)
                        }
                    }
                    _ => None,
                };
                if let Some(y) = y {
                    return self.rewrite(i, Op::Cmp(p, y, k_v), changed);
                }
            }
            // A select of two constants compared with a constant: its
            // condition, the opposite, or a constant.
            if let Op::Select(c, t, f) = self.insts[xi as usize].op
                && let (Some((_, kt)), Some((_, kf))) = (self.int_k(t), self.int_k(f))
                && self.int_bits(self.type_of(c)) == Some(1)
            {
                let eq = p == pred::EQ;
                return match (k == kt, k == kf) {
                    (true, false) | (false, true) if eq == (k == kt) => Some(c),
                    (true, false) | (false, true) => {
                        let yes = self.bool(true);
                        self.rewrite(i, Op::Bin(Bin::Xor, c, yes), changed)
                    }
                    (false, false) => Some(self.bool(!eq)),
                    (true, true) => None,
                };
            }
        }
        None
    }

    /// [`FOLD`] of the call `i`: `dx.op` integer arithmetic on constants,
    /// and bit counts of masks.
    fn fold_call(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let k = |v: V| self.int_k(v).filter(|k| k.0 == 32).map(|k| k.1 as u32);
        let r = match (name, &args[..]) {
            // Countbits, FirstbitLo (-1 for none), Bfrev.
            ("dx.op.unaryBits.i32", &[op, x]) => match (k(op), k(x)) {
                (Some(31), Some(x)) => Some(x.count_ones()),
                (Some(32), Some(0)) => Some(u32::MAX),
                (Some(32), Some(x)) => Some(x.trailing_zeros()),
                (Some(31), None) => return self.fold_count_of_mask(i, x, changed),
                _ => None,
            },
            ("dx.op.unary.i32", &[op, x]) if k(op) == Some(30) => k(x).map(u32::reverse_bits),
            // IMax, IMin, UMax, UMin.
            ("dx.op.binary.i32", &[op, a, b]) => match (k(op), k(a), k(b)) {
                (Some(37), Some(a), Some(b)) => Some((a as i32).max(b as i32) as u32),
                (Some(38), Some(a), Some(b)) => Some((a as i32).min(b as i32) as u32),
                (Some(39), Some(a), Some(b)) => Some(a.max(b)),
                (Some(40), Some(a), Some(b)) => Some(a.min(b)),
                _ => None,
            },
            _ => None,
        };
        r.map(|r| self.k(ty, 32, u64::from(r)))
    }

    /// [`FOLD`] of `i`, countbits(`x`): of `(1 << s) - 1` with `s` below
    /// 32, `s`; of such a mask that is all ones from `s` = 32 on, `s`
    /// clamped to 32 (`v_mbcnt`).
    fn fold_count_of_mask(&mut self, i: u32, x: V, changed: &mut bool) -> Option<V> {
        if let Some(s) = self.low_mask_of(x) {
            let below_32 = match s {
                V::Inst(m) => matches!(self.insts[m as usize].op,
                    Op::Bin(Bin::And, _, k) if self.int_k(k) == Some((32, 31))),
                _ => false,
            };
            return (below_32 || self.u32_upper_bound(s, 4) < 32).then_some(s);
        }
        let V::Inst(sel) = x else { return None };
        let Op::Select(c, t, f) = self.insts[sel as usize].op else {
            return None;
        };
        let V::Inst(cmp) = c else { return None };
        let Op::Cmp(p, s, k32) = self.insts[cmp as usize].op else {
            return None;
        };
        if self.int_k(k32) != Some((32, 32)) {
            return None;
        }
        let ones = |v: V| self.int_k(v) == Some((32, 0xffff_ffff));
        let mask_of_s = |v: V| {
            self.low_mask_of(v)
                .is_some_and(|m| m == s || self.is_m31_of(m, s))
        };
        let op = match p {
            pred::IUGE if ones(t) && mask_of_s(f) => Op::Select(c, k32, s),
            pred::IULT if ones(f) && mask_of_s(t) => Op::Select(c, s, k32),
            _ => return None,
        };
        self.rewrite(i, op, changed)
    }


    /// Constant bitcast `from -> to` without emitting an instruction,
    /// rejecting signaling-NaN integer bit patterns into `f32`.
    fn const_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        let V::Const(c) = v else { return None };
        let to_float = matches!(self.types.get(to.0 as usize)?, TypeDef::Float);
        let to_half = matches!(self.types.get(to.0 as usize)?, TypeDef::Half);
        match self.consts.get(c as usize)?.1 {
            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = bits as u32;
                if (b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0 {
                    return None;
                }
                Some(self.f32(b32))
            }
            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                Some(self.f16(bits as u16))
            }
            Const::Float(bits) if self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
            Const::Half(bits) if self.int_bits(to) == Some(16) => {
                Some(self.i16(bits))
            }
            Const::Undef => Some(self.undef(to)),
            _ => None,
        }
    }

    /// Reinterprets `v` (`from -> to`) for free when `v` is an inverse bitcast
    /// from `to` or a bitcastable constant.
    fn free_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return Some(z);
        }
        self.const_bitcast(v, from, to)
    }

    /// Whether a `dx.op.*` name is a pure value-only math intrinsic safe to
    /// execute speculatively (never accesses descriptors, resources, inputs,
    /// or memory, and never traps on any bit pattern).
    pub(super) fn is_speculatable_pure_call(name: &str) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        matches!(
            base,
            "unary"
                | "unaryBits"
                | "binary"
                | "tertiary"
                | "quaternary"
                | "isSpecialFloat"
                | "legacyF16ToF32"
                | "legacyF32ToF16"
                | "bitcastI16toF16"
                | "bitcastF16toI16"
                | "makeDouble"
                | "splitDouble"
                | "dot2AddHalf"
                | "dot2"
                | "dot3"
                | "dot4"
        )
    }

    /// What kind of instruction `i` is for merging.
    pub(super) fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// Traces a pointer operand through `Op::Gep` chains (bounded depth) to
    /// identify its underlying global address space.
    fn ptr_root(&self, mut ptr: V) -> PtrRoot {
        for _ in 0..16 {
            match ptr {
                V::Inst(g) => match &self.insts[g as usize].op {
                    Op::Gep(_, base, _) => ptr = *base,
                    _ => return PtrRoot::Unknown,
                },
                V::Global(g) => {
                    let global = &self.globals[g as usize];
                    if global.init.is_some() {
                        return PtrRoot::ConstGlobal;
                    }
                    if global.space == 3 {
                        return PtrRoot::SharedGlobal;
                    }
                    return PtrRoot::Unknown;
                }
                _ => return PtrRoot::Unknown,
            }
        }
        PtrRoot::Unknown
    }

    /// Constant `mode` argument of a `dx.op.barrier(80, mode)` call.
    fn barrier_mode(&self, f: u32, args: &[V]) -> Option<u64> {
        if self.funcs[f as usize].name != "dx.op.barrier" {
            return None;
        }
        if args.first().and_then(|&op| self.int_k(op)).map(|k| k.1) != Some(80) {
            return None;
        }
        args.get(1).and_then(|&m| self.int_k(m)).map(|k| k.1)
    }

    /// Whether a `dx.op.*` read call is proven to target a read-only SRV (never a UAV).
    fn is_readonly_srv_read(
        &self,
        i: u32,
        f: u32,
        args: &[V],
        every_buf_ro: bool,
        ff: &FixedFuncs,
    ) -> bool {
        if self.fixed_read(i, every_buf_ro, ff) {
            return true;
        }
        let name = self.funcs[f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        let is_srv_op = name.starts_with("sample")
            || name.starts_with("textureGather")
            || name.starts_with("textureLoad")
            || name.starts_with("bufferLoad")
            || name.starts_with("rawBufferLoad");
        if !is_srv_op {
            return false;
        }
        // Check handle annotation: bit 0x1000 marks a UAV; absent means SRV.
        let Some(&V::Inst(ann)) = args.get(1) else {
            return false;
        };
        let Op::Call(af, aargs) = &self.insts[ann as usize].op else {
            return false;
        };
        if self.funcs[*af as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Const(props)) = aargs.get(2) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return false;
        };
        match fields.first().map(|&idx| &self.consts[idx as usize].1) {
            Some(Const::Int(kind)) => (*kind & 0x1000) == 0,
            _ => false,
        }
    }

    /// Whether a `dx.op.*` call is a non-atomic, non-LDS sink store (stage outputs or
    /// buffer/texture stores) that does not read LDS and is unaffected by a TGSM-only barrier.
    fn is_non_lds_sink_store(&self, f: u32) -> bool {
        let name = self.funcs[f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        name.starts_with("storeOutput")
            || name.starts_with("storeVertexOutput")
            || name.starts_with("storePrimitiveOutput")
            || name == "emitIndices"
            || name.starts_with("bufferStore")
            || name.starts_with("rawBufferStore")
            || name.starts_with("textureStore")
    }

    /// A block inherits its predecessors' last memory definition only when
    /// they all agree. An unvisited back edge starts a new region at the
    /// header, and any write (including a barrier or atomic) on a branch
    /// cuts reuse through the join. Block and instruction IDs use disjoint
    /// ranges (`0..n` vs `n..`).
    fn memory_regions(&self, tree: &Tree, effects: &[Effect]) -> Vec<usize> {
        let n = self.blocks.len();
        let mut entry: Vec<_> = (0..n).collect();
        let mut exit = vec![None; n];
        for &b in &tree.order {
            if let Some((&p, rest)) = tree.preds[b].split_first()
                && let Some(region) = exit[p]
                && rest.iter().all(|&p| exit[p] == Some(region))
            {
                entry[b] = region;
            }
            exit[b] = Some(
                self.blocks[b]
                    .body
                    .iter()
                    .rev()
                    .find(|&&i| self.class(effects, i) == Effect::Writes)
                    .map_or(entry[b], |&i| n + i as usize),
            );
        }
        entry
    }

    /// For a raw-buffer SRV `dx.op.rawBufferLoad.*` (`ResourceProperties` kind
    /// `11`), returns `(func, args)` for region-scoped dominated load reuse.
    fn raw_srv_load(&self, i: u32) -> Option<(u32, &[V])> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !self.funcs[*f as usize]
            .name
            .starts_with("dx.op.rawBufferLoad.")
        {
            return None;
        }
        let V::Inst(handle) = *args.get(1)? else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return None;
        };
        if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        // RawBuffer SRV, no UAV/coherent/ROV flags.
        (self.int_k(V::Const(*words.first()?)) == Some((32, 11)))
            .then_some((*f, args.as_slice()))
    }

    /// Splits 64-bit equality/inequality comparisons over packed 32-bit pairs
    /// `icmp eq/ne i64 ((zext hi1 << 32) | zext lo1), ((zext hi2 << 32) | zext lo2)`
    /// into native 32-bit comparisons combined by `and`/`or`.
    fn split_i64_pair_eq(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Half32 {
            Val(V),
            Const(u32),
        }
        let zext_i32 = |m: &Module, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            match m.insts[id as usize].op {
                Op::Cast(Cast::ZExt, src) if m.int_bits(m.type_of(src)) == Some(32) => Some(src),
                _ => None,
            }
        };
        let shl32_zext_i32 = |m: &Module, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            match m.insts[id as usize].op {
                Op::Bin(Bin::Shl, base, sh) if m.int_k(sh) == Some((64, 32)) => zext_i32(m, base),
                _ => None,
            }
        };
        let unpack = |m: &Module, v: V| -> Option<(Half32, Half32)> {
            if let Some((64, k)) = m.int_k(v) {
                return Some((Half32::Const(k as u32), Half32::Const((k >> 32) as u32)));
            }
            if let Some(lo) = zext_i32(m, v) {
                return Some((Half32::Val(lo), Half32::Const(0)));
            }
            if let Some(hi) = shl32_zext_i32(m, v) {
                return Some((Half32::Const(0), Half32::Val(hi)));
            }
            let V::Inst(id) = v else { return None };
            let Op::Bin(Bin::Or | Bin::Add, x, y) = m.insts[id as usize].op else {
                return None;
            };
            let match_ordered = |a: V, b: V| -> Option<(Half32, Half32)> {
                if let (Some(lo), Some(hi)) = (zext_i32(m, a), shl32_zext_i32(m, b)) {
                    return Some((Half32::Val(lo), Half32::Val(hi)));
                }
                if let (Some(hi), Some((64, k))) = (shl32_zext_i32(m, a), m.int_k(b))
                    && (k >> 32) == 0
                {
                    return Some((Half32::Const(k as u32), Half32::Val(hi)));
                }
                if let (Some(lo), Some((64, k))) = (zext_i32(m, a), m.int_k(b))
                    && (k & 0xffff_ffff) == 0
                {
                    return Some((Half32::Val(lo), Half32::Const((k >> 32) as u32)));
                }
                None
            };
            match_ordered(x, y).or_else(|| match_ordered(y, x))
        };

        let reached = self.reached();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(body.len());
            for inst_id in body {
                if let Op::Cmp(p @ (pred::EQ | pred::NE), a, b_val) = self.insts[inst_id as usize].op
                    && self.int_bits(self.type_of(a)) == Some(64)
                    && let (Some((lo1, hi1)), Some((lo2, hi2))) = (unpack(self, a), unpack(self, b_val))
                {
                    let to_v = |m: &mut Module, h: Half32| match h {
                        Half32::Val(v) => v,
                        Half32::Const(k) => m.i32(k),
                    };
                    if hi1 == hi2 {
                        let l1 = to_v(self, lo1);
                        let l2 = to_v(self, lo2);
                        self.insts[inst_id as usize].op = Op::Cmp(p, l1, l2);
                        new_body.push(inst_id);
                    } else if lo1 == lo2 {
                        let h1 = to_v(self, hi1);
                        let h2 = to_v(self, hi2);
                        self.insts[inst_id as usize].op = Op::Cmp(p, h1, h2);
                        new_body.push(inst_id);
                    } else {
                        let i1t = self.insts[inst_id as usize].ty;
                        let l1 = to_v(self, lo1);
                        let l2 = to_v(self, lo2);
                        let h1 = to_v(self, hi1);
                        let h2 = to_v(self, hi2);
                        let cmp_lo_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Cmp(p, l1, l2),
                        });
                        let cmp_hi_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Cmp(p, h1, h2),
                        });
                        let comb = if p == pred::EQ { Bin::And } else { Bin::Or };
                        self.insts[inst_id as usize].op =
                            Op::Bin(comb, V::Inst(cmp_lo_id), V::Inst(cmp_hi_id));
                        new_body.push(cmp_lo_id);
                        new_body.push(cmp_hi_id);
                        new_body.push(inst_id);
                    }
                    changed = true;
                } else {
                    new_body.push(inst_id);
                }
            }
            self.blocks[b].body = new_body;
        }
        changed
    }

    /// Algebraically factors `i1` boolean `select`/`and`/`or`/`xor` DAGs produced by
    /// BDD lowering: lifts common conjunctive/disjunctive factors out of `select i1`
    /// trees (`sel(c, k & a, k & b) -> k & sel(c, a, b)`), collapses nested selects
    /// (`sel(a, sel(b, x, y), y) -> sel(a & b, x, y)`), and reuses factored sub-DAGs
    /// across the dominator tree. Commits only when the emitted boolean op count is
    /// strictly smaller than the original live boolean op count.
    fn factor_bool_selects(&mut self) -> bool {
        const B_FALSE: u32 = 0;
        const B_TRUE: u32 = 1;

        #[derive(Clone, PartialEq, Eq, Hash)]
        enum BNode {
            False,
            True,
            Leaf(V),
            Not(u32),
            And(Vec<u32>),
            Or(Vec<u32>),
            Xor(u32, u32),
            Sel(u32, u32, u32),
        }

        struct Arena {
            nodes: Vec<BNode>,
            intern: FxHashMap<BNode, u32>,
            cap: usize,
            overflow: bool,
        }

        impl Arena {
            fn new(cap: usize) -> Self {
                let mut intern = FxHashMap::default();
                intern.insert(BNode::False, B_FALSE);
                intern.insert(BNode::True, B_TRUE);
                Self {
                    nodes: vec![BNode::False, BNode::True],
                    intern,
                    cap,
                    overflow: false,
                }
            }

            fn intern(&mut self, n: BNode) -> u32 {
                if let Some(&id) = self.intern.get(&n) {
                    return id;
                }
                if self.nodes.len() >= self.cap {
                    self.overflow = true;
                    return B_FALSE;
                }
                let id = self.nodes.len() as u32;
                self.nodes.push(n.clone());
                self.intern.insert(n, id);
                id
            }

            fn leaf(&mut self, v: V) -> u32 {
                self.intern(BNode::Leaf(v))
            }

            fn mk_not(&mut self, x: u32) -> u32 {
                match self.nodes[x as usize] {
                    BNode::False => B_TRUE,
                    BNode::True => B_FALSE,
                    BNode::Not(inner) => inner,
                    _ => self.intern(BNode::Not(x)),
                }
            }

            fn is_not_of(&self, a: u32, b: u32) -> bool {
                matches!(self.nodes[a as usize], BNode::Not(x) if x == b)
                    || matches!(self.nodes[b as usize], BNode::Not(x) if x == a)
            }

            fn mk_and_slice(&mut self, inputs: &[u32]) -> u32 {
                let mut flat: Vec<u32> = Vec::with_capacity(inputs.len());
                for &x in inputs {
                    match &self.nodes[x as usize] {
                        BNode::False => return B_FALSE,
                        BNode::True => {}
                        BNode::And(xs) => flat.extend_from_slice(xs),
                        _ => flat.push(x),
                    }
                }
                flat.sort_unstable();
                flat.dedup();
                for i in 0..flat.len() {
                    let a = flat[i];
                    if let BNode::Not(inner) = self.nodes[a as usize] {
                        if flat.binary_search(&inner).is_ok() {
                            return B_FALSE;
                        }
                    }
                }
                match flat.len() {
                    0 => B_TRUE,
                    1 => flat[0],
                    _ => self.intern(BNode::And(flat)),
                }
            }

            fn mk_and(&mut self, a: u32, b: u32) -> u32 {
                if a == B_FALSE || b == B_FALSE {
                    return B_FALSE;
                }
                if a == B_TRUE {
                    return b;
                }
                if b == B_TRUE || a == b {
                    return a;
                }
                if self.is_not_of(a, b) {
                    return B_FALSE;
                }
                self.mk_and_slice(&[a, b])
            }

            fn mk_or_slice(&mut self, inputs: &[u32]) -> u32 {
                let mut flat: Vec<u32> = Vec::with_capacity(inputs.len());
                for &x in inputs {
                    match &self.nodes[x as usize] {
                        BNode::True => return B_TRUE,
                        BNode::False => {}
                        BNode::Or(xs) => flat.extend_from_slice(xs),
                        _ => flat.push(x),
                    }
                }
                flat.sort_unstable();
                flat.dedup();
                for i in 0..flat.len() {
                    let a = flat[i];
                    if let BNode::Not(inner) = self.nodes[a as usize] {
                        if flat.binary_search(&inner).is_ok() {
                            return B_TRUE;
                        }
                    }
                }
                match flat.len() {
                    0 => B_FALSE,
                    1 => flat[0],
                    _ => self.intern(BNode::Or(flat)),
                }
            }

            fn mk_or(&mut self, a: u32, b: u32) -> u32 {
                if a == B_TRUE || b == B_TRUE {
                    return B_TRUE;
                }
                if a == B_FALSE {
                    return b;
                }
                if b == B_FALSE || a == b {
                    return a;
                }
                if self.is_not_of(a, b) {
                    return B_TRUE;
                }
                self.mk_or_slice(&[a, b])
            }

            fn mk_xor(&mut self, a: u32, b: u32) -> u32 {
                if a == B_FALSE {
                    return b;
                }
                if b == B_FALSE {
                    return a;
                }
                if a == B_TRUE {
                    return self.mk_not(b);
                }
                if b == B_TRUE {
                    return self.mk_not(a);
                }
                if a == b {
                    return B_FALSE;
                }
                if self.is_not_of(a, b) {
                    return B_TRUE;
                }
                self.intern(BNode::Xor(a.min(b), a.max(b)))
            }

            fn and_terms(&self, x: u32) -> Vec<u32> {
                match &self.nodes[x as usize] {
                    BNode::And(xs) => xs.clone(),
                    _ => vec![x],
                }
            }

            fn or_terms(&self, x: u32) -> Vec<u32> {
                match &self.nodes[x as usize] {
                    BNode::Or(xs) => xs.clone(),
                    _ => vec![x],
                }
            }

            fn mk_sel(&mut self, c: u32, t: u32, f: u32, depth: u8) -> u32 {
                if self.overflow {
                    return B_FALSE;
                }
                if c == B_TRUE {
                    return t;
                }
                if c == B_FALSE || t == f {
                    return f;
                }
                if t == B_TRUE && f == B_FALSE {
                    return c;
                }
                if t == B_FALSE && f == B_TRUE {
                    return self.mk_not(c);
                }
                if t == B_FALSE {
                    let nc = self.mk_not(c);
                    return self.mk_and(nc, f);
                }
                if f == B_FALSE {
                    return self.mk_and(c, t);
                }
                if t == B_TRUE {
                    return self.mk_or(c, f);
                }
                if f == B_TRUE {
                    let nc = self.mk_not(c);
                    return self.mk_or(nc, t);
                }
                if depth >= 24 {
                    return self.intern(BNode::Sel(c, t, f));
                }
                // Canonicalize polarity of `c`.
                if let BNode::Not(inner) = self.nodes[c as usize] {
                    return self.mk_sel(inner, f, t, depth + 1);
                }
                // Factor common AND terms: sel(c, K & A, K & B) = K & sel(c, A, B).
                let at = self.and_terms(t);
                let af = self.and_terms(f);
                let mut common: Vec<u32> = Vec::new();
                let (mut i, mut j) = (0, 0);
                while i < at.len() && j < af.len() {
                    match at[i].cmp(&af[j]) {
                        std::cmp::Ordering::Equal => {
                            common.push(at[i]);
                            i += 1;
                            j += 1;
                        }
                        std::cmp::Ordering::Less => i += 1,
                        std::cmp::Ordering::Greater => j += 1,
                    }
                }
                if !common.is_empty() {
                    let rem_t: Vec<u32> = at.into_iter().filter(|x| common.binary_search(x).is_err()).collect();
                    let rem_f: Vec<u32> = af.into_iter().filter(|x| common.binary_search(x).is_err()).collect();
                    let nt = self.mk_and_slice(&rem_t);
                    let nf = self.mk_and_slice(&rem_f);
                    let k = self.mk_and_slice(&common);
                    let inner = self.mk_sel(c, nt, nf, depth + 1);
                    return self.mk_and(k, inner);
                }
                // Factor common OR terms: sel(c, K | A, K | B) = K | sel(c, A, B).
                let ot = self.or_terms(t);
                let of = self.or_terms(f);
                let (mut i, mut j) = (0, 0);
                while i < ot.len() && j < of.len() {
                    match ot[i].cmp(&of[j]) {
                        std::cmp::Ordering::Equal => {
                            common.push(ot[i]);
                            i += 1;
                            j += 1;
                        }
                        std::cmp::Ordering::Less => i += 1,
                        std::cmp::Ordering::Greater => j += 1,
                    }
                }
                if !common.is_empty() {
                    let rem_t: Vec<u32> = ot.into_iter().filter(|x| common.binary_search(x).is_err()).collect();
                    let rem_f: Vec<u32> = of.into_iter().filter(|x| common.binary_search(x).is_err()).collect();
                    let nt = self.mk_or_slice(&rem_t);
                    let nf = self.mk_or_slice(&rem_f);
                    let k = self.mk_or_slice(&common);
                    let inner = self.mk_sel(c, nt, nf, depth + 1);
                    return self.mk_or(k, inner);
                }
                // Nested select absorption:
                // sel(c, sel(p, x, y), y) -> sel(c & p, x, y)
                // sel(c, sel(p, y, x), y) -> sel(c & !p, x, y)
                if let BNode::Sel(p, x, y) = self.nodes[t as usize] {
                    if y == f {
                        let cp = self.mk_and(c, p);
                        return self.mk_sel(cp, x, f, depth + 1);
                    }
                    if x == f {
                        let np = self.mk_not(p);
                        let cnp = self.mk_and(c, np);
                        return self.mk_sel(cnp, y, f, depth + 1);
                    }
                }
                // sel(c, x, sel(p, x, y)) -> sel(c | p, x, y)
                // sel(c, x, sel(p, y, x)) -> sel(c | !p, x, y)
                if let BNode::Sel(p, x, y) = self.nodes[f as usize] {
                    if x == t {
                        let cp = self.mk_or(c, p);
                        return self.mk_sel(cp, t, y, depth + 1);
                    }
                    if y == t {
                        let np = self.mk_not(p);
                        let cnp = self.mk_or(c, np);
                        return self.mk_sel(cnp, t, x, depth + 1);
                    }
                }
                // Common inner guard lifting:
                // sel(c, sel(p, x, a), sel(p, x, b)) -> sel(p, x, sel(c, a, b))
                // sel(c, sel(p, a, x), sel(p, b, x)) -> sel(p, sel(c, a, b), x)
                if let (BNode::Sel(p1, x1, y1), BNode::Sel(p2, x2, y2)) =
                    (self.nodes[t as usize].clone(), self.nodes[f as usize].clone())
                    && p1 == p2
                {
                    if x1 == x2 {
                        let inner = self.mk_sel(c, y1, y2, depth + 1);
                        return self.mk_sel(p1, x1, inner, depth + 1);
                    }
                    if y1 == y2 {
                        let inner = self.mk_sel(c, x1, x2, depth + 1);
                        return self.mk_sel(p1, inner, y1, depth + 1);
                    }
                }
                self.intern(BNode::Sel(c, t, f))
            }
        }

        // Fast exit: only run when there are enough `select i1` instructions to benefit.
        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let mut is_bool_op = vec![false; n_insts];
        let mut sel_i1_count = 0usize;
        let mut i1_ty: Option<Ty> = None;
        for &b in &tree.order {
            for &id in &self.blocks[b].body {
                let inst = &self.insts[id as usize];
                if self.int_bits(inst.ty) != Some(1) {
                    continue;
                }
                match inst.op {
                    Op::Select(..) => {
                        is_bool_op[id as usize] = true;
                        sel_i1_count += 1;
                        i1_ty.get_or_insert(inst.ty);
                    }
                    Op::Bin(Bin::And | Bin::Or | Bin::Xor, _, _) => {
                        is_bool_op[id as usize] = true;
                        i1_ty.get_or_insert(inst.ty);
                    }
                    _ => {}
                }
            }
        }
        let Some(i1_ty) = i1_ty else {
            return false;
        };
        if sel_i1_count < 4 {
            return false;
        }

        // Mark roots: `is_bool_op` instructions used by any non-`is_bool_op` instruction,
        // phi, or branch terminator in reachable blocks.
        let mut is_root = vec![false; n_insts];
        let mut mark_use = |v: V| {
            if let V::Inst(u) = v
                && (u as usize) < n_insts
                && is_bool_op[u as usize]
            {
                is_root[u as usize] = true;
            }
        };
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        mark_use(v);
                    }
                }
            }
            for &id in &self.blocks[b].body {
                if is_bool_op[id as usize] {
                    continue;
                }
                match &self.insts[id as usize].op {
                    Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
                        mark_use(*a);
                        mark_use(*b);
                    }
                    Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => mark_use(*v),
                    Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
                        mark_use(*a);
                        mark_use(*b);
                        mark_use(*c);
                    }
                    Op::Call(_, args) => {
                        for &a in args {
                            mark_use(a);
                        }
                    }
                    Op::Phi(inc) => {
                        for &(v, _) in inc {
                            mark_use(v);
                        }
                    }
                    Op::Gep(_, p, idx) => {
                        mark_use(*p);
                        for &ix in idx {
                            mark_use(ix);
                        }
                    }
                }
            }
            if let Some(Term::CondBr(c, _, _)) = self.blocks[b].term {
                mark_use(c);
            }
        }

        // Count original live boolean-comb ops reachable from roots.
        let mut live_bool = vec![false; n_insts];
        let mut stack: Vec<u32> = (0..n_insts as u32).filter(|&i| is_root[i as usize]).collect();
        let mut orig_live_ops = 0usize;
        while let Some(id) = stack.pop() {
            if live_bool[id as usize] {
                continue;
            }
            live_bool[id as usize] = true;
            orig_live_ops += 1;
            let mut push_v = |v: V| {
                if let V::Inst(u) = v
                    && (u as usize) < n_insts
                    && is_bool_op[u as usize]
                    && !live_bool[u as usize]
                {
                    stack.push(u);
                }
            };
            match self.insts[id as usize].op {
                Op::Select(c, t, f) => {
                    push_v(c);
                    push_v(t);
                    push_v(f);
                }
                Op::Bin(_, a, b) => {
                    push_v(a);
                    push_v(b);
                }
                _ => {}
            }
        }
        if orig_live_ops < 4 {
            return false;
        }

        // Symbolically evaluate every live boolean-comb instruction in RPO order
        // (guaranteed def-before-use for acyclic SSA edges; non-phi bool ops cannot form cycles).
        let mut arena = Arena::new((orig_live_ops * 8).max(4096));
        let mut node_of: Vec<Option<u32>> = vec![None; n_insts];
        let eval_v = |m: &Module, arena: &mut Arena, node_of: &[Option<u32>], v: V| -> u32 {
            if let Some((_, k)) = m.int_k(v) {
                return if k != 0 { B_TRUE } else { B_FALSE };
            }
            if let V::Inst(u) = v
                && let Some(n) = node_of.get(u as usize).copied().flatten()
            {
                return n;
            }
            arena.leaf(v)
        };
        for &b in &tree.order {
            for &id in &self.blocks[b].body {
                if !live_bool[id as usize] {
                    continue;
                }
                let n = match self.insts[id as usize].op {
                    Op::Select(c, t, f) => {
                        let cn = eval_v(self, &mut arena, &node_of, c);
                        let tn = eval_v(self, &mut arena, &node_of, t);
                        let fn_ = eval_v(self, &mut arena, &node_of, f);
                        arena.mk_sel(cn, tn, fn_, 0)
                    }
                    Op::Bin(Bin::And, a, b) => {
                        let an = eval_v(self, &mut arena, &node_of, a);
                        let bn = eval_v(self, &mut arena, &node_of, b);
                        arena.mk_and(an, bn)
                    }
                    Op::Bin(Bin::Or, a, b) => {
                        let an = eval_v(self, &mut arena, &node_of, a);
                        let bn = eval_v(self, &mut arena, &node_of, b);
                        arena.mk_or(an, bn)
                    }
                    Op::Bin(Bin::Xor, a, b) => {
                        let an = eval_v(self, &mut arena, &node_of, a);
                        let bn = eval_v(self, &mut arena, &node_of, b);
                        arena.mk_xor(an, bn)
                    }
                    _ => continue,
                };
                if arena.overflow {
                    return false;
                }
                node_of[id as usize] = Some(n);
            }
        }

        // Helper: decide whether an And/Or node should emit via 1-op Select, De Morgan, or direct.
        #[derive(Clone, Copy)]
        enum EmitPlan {
            Direct,
            /// `And([Not(c), y])` -> `Select(c, false, y)` or `Or([Not(c), y])` -> `Select(c, y, true)`.
            NegSelect(u32, u32),
            /// All terms are `Not(x_i)` and De Morgan `!(x_0 op' x_1 ...)` uses fewer uncached ops.
            DeMorgan,
        }

        fn choose_nary_plan(
            arena: &Arena,
            terms: &[u32],
            is_and: bool,
            has: &dyn Fn(u32) -> bool,
        ) -> EmitPlan {
            if terms.len() == 2 {
                let (a, b) = (terms[0], terms[1]);
                if let BNode::Not(c) = arena.nodes[a as usize]
                    && !has(a)
                    && !matches!(arena.nodes[b as usize], BNode::Not(_))
                {
                    return EmitPlan::NegSelect(c, b);
                }
                if let BNode::Not(c) = arena.nodes[b as usize]
                    && !has(b)
                    && !matches!(arena.nodes[a as usize], BNode::Not(_))
                {
                    return EmitPlan::NegSelect(c, a);
                }
            }
            if terms.len() >= 2 && terms.iter().all(|&t| matches!(arena.nodes[t as usize], BNode::Not(_))) {
                let uncached_nots = terms.iter().filter(|&&t| !has(t)).count();
                // Direct pays `uncached_nots + (k - 1)`; De Morgan pays `(k - 1) + 1`.
                if uncached_nots > 1 {
                    let _ = is_and;
                    return EmitPlan::DeMorgan;
                }
            }
            EmitPlan::Direct
        }

        // Dry-run cost count across dominator tree (exact mirror of emission).
        fn count_node(
            arena: &Arena,
            n: u32,
            avail: &mut HashSet<u32>,
            undo: &mut Vec<u32>,
            ops: &mut usize,
            limit: usize,
        ) {
            if *ops >= limit || avail.contains(&n) {
                return;
            }
            match &arena.nodes[n as usize] {
                BNode::False | BNode::True | BNode::Leaf(_) => return,
                BNode::Not(x) => {
                    count_node(arena, *x, avail, undo, ops, limit);
                    *ops += 1;
                }
                BNode::Xor(a, b) => {
                    count_node(arena, *a, avail, undo, ops, limit);
                    count_node(arena, *b, avail, undo, ops, limit);
                    *ops += 1;
                }
                BNode::Sel(c, t, f) => {
                    count_node(arena, *c, avail, undo, ops, limit);
                    count_node(arena, *t, avail, undo, ops, limit);
                    count_node(arena, *f, avail, undo, ops, limit);
                    *ops += 1;
                }
                BNode::And(xs) | BNode::Or(xs) => {
                    let is_and = matches!(arena.nodes[n as usize], BNode::And(_));
                    match choose_nary_plan(arena, xs, is_and, &|id| avail.contains(&id)) {
                        EmitPlan::NegSelect(c, y) => {
                            count_node(arena, c, avail, undo, ops, limit);
                            count_node(arena, y, avail, undo, ops, limit);
                            *ops += 1;
                        }
                        EmitPlan::DeMorgan => {
                            for &t in xs {
                                if let BNode::Not(inner) = arena.nodes[t as usize] {
                                    count_node(arena, inner, avail, undo, ops, limit);
                                }
                            }
                            *ops += xs.len(); // (k - 1) dual ops + 1 outer Not
                        }
                        EmitPlan::Direct => {
                            for &t in xs {
                                count_node(arena, t, avail, undo, ops, limit);
                            }
                            *ops += xs.len() - 1;
                        }
                    }
                }
            }
            if avail.insert(n) {
                undo.push(n);
            }
        }

        enum Step {
            Enter(usize),
            Leave(usize),
        }

        let mut new_ops = 0usize;
        {
            let mut avail: HashSet<u32> = HashSet::new();
            let mut undo: Vec<u32> = Vec::new();
            let mut steps = vec![Step::Enter(0)];
            while let Some(step) = steps.pop() {
                match step {
                    Step::Enter(b) => {
                        let mark = undo.len();
                        steps.push(Step::Leave(mark));
                        for &id in &self.blocks[b].body {
                            if is_root[id as usize]
                                && let Some(n) = node_of[id as usize]
                            {
                                count_node(&arena, n, &mut avail, &mut undo, &mut new_ops, orig_live_ops);
                                if new_ops >= orig_live_ops {
                                    return false;
                                }
                            }
                        }
                        for &child in tree.children[b].iter().rev() {
                            steps.push(Step::Enter(child));
                        }
                    }
                    Step::Leave(mark) => {
                        for k in undo.drain(mark..) {
                            avail.remove(&k);
                        }
                    }
                }
            }
        }
        if new_ops >= orig_live_ops {
            return false;
        }

        // Commit: emit factored DAG in dominator-tree pre-order right before each root.
        let true_v = self.bool(true);
        let false_v = self.bool(false);

        fn emit_node(
            m: &mut Module,
            i1_ty: Ty,
            true_v: V,
            false_v: V,
            arena: &Arena,
            n: u32,
            emitted: &mut FxHashMap<u32, V>,
            undo: &mut Vec<u32>,
            out_body: &mut Vec<u32>,
        ) -> V {
            if let Some(&v) = emitted.get(&n) {
                return v;
            }
            let push_inst = |m: &mut Module, out_body: &mut Vec<u32>, op: Op| -> V {
                let id = m.insts.len() as u32;
                m.insts.push(Inst { ty: i1_ty, op });
                out_body.push(id);
                V::Inst(id)
            };
            let v = match &arena.nodes[n as usize] {
                BNode::False => return false_v,
                BNode::True => return true_v,
                BNode::Leaf(lv) => return *lv,
                BNode::Not(x) => {
                    let xv = emit_node(m, i1_ty, true_v, false_v, arena, *x, emitted, undo, out_body);
                    push_inst(m, out_body, Op::Bin(Bin::Xor, xv, true_v))
                }
                BNode::Xor(a, b) => {
                    let av = emit_node(m, i1_ty, true_v, false_v, arena, *a, emitted, undo, out_body);
                    let bv = emit_node(m, i1_ty, true_v, false_v, arena, *b, emitted, undo, out_body);
                    push_inst(m, out_body, Op::Bin(Bin::Xor, av, bv))
                }
                BNode::Sel(c, t, f) => {
                    let cv = emit_node(m, i1_ty, true_v, false_v, arena, *c, emitted, undo, out_body);
                    let tv = emit_node(m, i1_ty, true_v, false_v, arena, *t, emitted, undo, out_body);
                    let fv = emit_node(m, i1_ty, true_v, false_v, arena, *f, emitted, undo, out_body);
                    push_inst(m, out_body, Op::Select(cv, tv, fv))
                }
                BNode::And(xs) | BNode::Or(xs) => {
                    let is_and = matches!(arena.nodes[n as usize], BNode::And(_));
                    match choose_nary_plan(arena, xs, is_and, &|id| emitted.contains_key(&id)) {
                        EmitPlan::NegSelect(c, y) => {
                            let cv = emit_node(m, i1_ty, true_v, false_v, arena, c, emitted, undo, out_body);
                            let yv = emit_node(m, i1_ty, true_v, false_v, arena, y, emitted, undo, out_body);
                            let op = if is_and {
                                Op::Select(cv, false_v, yv)
                            } else {
                                Op::Select(cv, yv, true_v)
                            };
                            push_inst(m, out_body, op)
                        }
                        EmitPlan::DeMorgan => {
                            let dual = if is_and { Bin::Or } else { Bin::And };
                            let mut acc: Option<V> = None;
                            for &t in xs {
                                let BNode::Not(inner) = arena.nodes[t as usize] else {
                                    unreachable!();
                                };
                                let iv = emit_node(m, i1_ty, true_v, false_v, arena, inner, emitted, undo, out_body);
                                acc = Some(match acc {
                                    None => iv,
                                    Some(prev) => push_inst(m, out_body, Op::Bin(dual, prev, iv)),
                                });
                            }
                            push_inst(m, out_body, Op::Bin(Bin::Xor, acc.unwrap(), true_v))
                        }
                        EmitPlan::Direct => {
                            let bin = if is_and { Bin::And } else { Bin::Or };
                            let mut acc: Option<V> = None;
                            for &t in xs {
                                let tv = emit_node(m, i1_ty, true_v, false_v, arena, t, emitted, undo, out_body);
                                acc = Some(match acc {
                                    None => tv,
                                    Some(prev) => push_inst(m, out_body, Op::Bin(bin, prev, tv)),
                                });
                            }
                            acc.unwrap()
                        }
                    }
                }
            };
            emitted.insert(n, v);
            undo.push(n);
            v
        }

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut emitted: FxHashMap<u32, V> = FxHashMap::default();
        let mut undo: Vec<u32> = Vec::new();
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            match step {
                Step::Enter(b) => {
                    let mark = undo.len();
                    steps.push(Step::Leave(mark));
                    let old_body = std::mem::take(&mut self.blocks[b].body);
                    let mut new_body = Vec::with_capacity(old_body.len());
                    for id in old_body {
                        if is_root[id as usize]
                            && let Some(n) = node_of[id as usize]
                        {
                            let v = emit_node(
                                self,
                                i1_ty,
                                true_v,
                                false_v,
                                &arena,
                                n,
                                &mut emitted,
                                &mut undo,
                                &mut new_body,
                            );
                            repl[id as usize] = Some(v);
                            // Drop the replaced root immediately; all external users are remapped below.
                            continue;
                        }
                        if live_bool[id as usize] {
                            // Dead internal boolean-comb op whose roots have all been re-emitted.
                            continue;
                        }
                        new_body.push(id);
                    }
                    self.blocks[b].body = new_body;
                    for &child in tree.children[b].iter().rev() {
                        steps.push(Step::Enter(child));
                    }
                }
                Step::Leave(mark) => {
                    for k in undo.drain(mark..) {
                        emitted.remove(&k);
                    }
                }
            }
        }

        // Remap all uses of replaced roots across phis, bodies, and branch terminators.
        let remap = |v: V| -> V {
            if let V::Inst(u) = v
                && let Some(r) = repl.get(u as usize).copied().flatten()
            {
                return r;
            }
            v
        };
        for b in 0..self.blocks.len() {
            for p_idx in 0..self.blocks[b].phis.len() {
                let p = self.blocks[b].phis[p_idx];
                map_operands(&mut self.insts[p as usize].op, remap);
            }
            for i_idx in 0..self.blocks[b].body.len() {
                let id = self.blocks[b].body[i_idx];
                map_operands(&mut self.insts[id as usize].op, remap);
            }
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(remap(c), t, f));
            }
        }
        true
    }

    /// Whether instruction `id` is a strictly pure, total, per-lane scalar op
    /// whose inactive-lane inputs can never trap, read/write memory, or leak
    /// across lanes/quads.
    fn is_pure_lane_scalar_op(&self, id: u32) -> bool {
        let inst = &self.insts[id as usize];
        let is_fp = matches!(self.types[inst.ty.0 as usize], TypeDef::Float | TypeDef::Double);
        match &inst.op {
            Op::Bin(op, _, b) => match op {
                Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor => true,
                Bin::UDiv | Bin::SDiv => is_fp,
                Bin::URem => false,
                Bin::Shl | Bin::LShr | Bin::AShr => self
                    .int_bits(inst.ty)
                    .is_some_and(|w| self.int_k(*b).is_some_and(|(_, k)| k < u64::from(w))),
            },
            Op::Cast(
                Cast::Bitcast
                | Cast::Trunc
                | Cast::ZExt
                | Cast::SExt
                | Cast::UiToFp
                | Cast::SiToFp,
                _,
            ) => true,
            Op::Cmp(..) | Op::Select(..) => true,
            Op::Call(f, args) => {
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return false;
                };
                match self.funcs[*f as usize].name.as_str() {
                    "dx.op.unary.f32" | "dx.op.unary.f16" => {
                        args.len() == 2 && (6..=29).contains(&code)
                    }
                    "dx.op.unaryBits.i32" => args.len() == 2 && (30..=34).contains(&code),
                    "dx.op.binary.f32" | "dx.op.binary.f16" | "dx.op.binary.i32" => {
                        args.len() == 3 && (35..=40).contains(&code)
                    }
                    "dx.op.tertiary.f32" | "dx.op.tertiary.f16" | "dx.op.tertiary.i32" => {
                        args.len() == 4 && (46..=53).contains(&code)
                    }
                    "dx.op.legacyF32ToF16" | "dx.op.legacyF16ToF32" => {
                        args.len() == 2 && matches!(code, 130 | 131)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Bit-exact intra-block backward elimination of predicated `select(c, t, f)`
    /// temporaries whose every reachable consumer lives in the same basic block
    /// and ignores the value whenever `c == false`.
    fn elide_masked_selects(&mut self) -> bool {
        self.elide_masked_selects_inner().changed
    }

    fn elide_masked_selects_inner(&mut self) -> ElideSelectStats {
        let mut stats = ElideSelectStats::default();
        if self.blocks.is_empty() || self.insts.is_empty() {
            return stats;
        }
        let reached = self.reached();
        let has_select = self.blocks.iter().enumerate().any(|(b, blk)| {
            reached[b]
                && blk
                    .body
                    .iter()
                    .any(|&id| matches!(self.insts[id as usize].op, Op::Select(V::Inst(_), _, _)))
        });
        if !has_select {
            return stats;
        }

        let n = self.insts.len();
        let mut total_uses = vec![0u32; n];
        let mut def_block = vec![usize::MAX; n];
        let mut pos_in_block = vec![u32::MAX; n];
        let mut is_pure = vec![false; n];
        let mut child_head = vec![EMPTY_SLOT; n];
        let mut child_tail = vec![EMPTY_SLOT; n];
        let mut child_edges: Vec<(u32, u32)> = Vec::new();
        let mut has_select_in_block = vec![false; self.blocks.len()];

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                pos_in_block[id as usize] = pos as u32;
                is_pure[id as usize] = self.is_pure_lane_scalar_op(id);
            }
        }

        let mut push_child = |parent: u32, child: u32| {
            let e = child_edges.len() as u32;
            child_edges.push((child, EMPTY_SLOT));
            let p = parent as usize;
            if child_head[p] == EMPTY_SLOT {
                child_head[p] = e;
            } else {
                child_edges[child_tail[p] as usize].1 = e;
            }
            child_tail[p] = e;
        };

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            let mut bump = |v: V| {
                if let V::Inst(id) = v {
                    total_uses[id as usize] = total_uses[id as usize].saturating_add(1);
                }
            };
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, &mut bump);
            }
            for &id in &blk.body {
                let idx = id as usize;
                for_each_operand(&self.insts[idx].op, &mut bump);
                match self.insts[idx].op {
                    Op::Select(V::Inst(_), _, _) => {
                        has_select_in_block[b] = true;
                    }
                    Op::Bin(Bin::And, a, b_op) if self.int_bits(self.insts[idx].ty) == Some(1) => {
                        if let V::Inst(ai) = a {
                            push_child(ai, id);
                        }
                        if let V::Inst(bi) = b_op
                            && V::Inst(bi) != a
                        {
                            push_child(bi, id);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                bump(c);
            }
        }

        let mut sel_gen = vec![0u32; n];
        let mut sel_head = vec![EMPTY_SLOT; n];
        let mut sel_tail = vec![EMPTY_SLOT; n];
        let mut sel_count = vec![0u32; n];
        let mut blk_stamp = 0u32;
        let mut blk_sel_nodes: Vec<(u32, u32)> = Vec::new();
        let mut blk_cond_order: Vec<u32> = Vec::new();

        let mut in_valid = vec![0u32; n];
        let mut rem_gen = vec![0u32; n];
        let mut rem_val = vec![0u32; n];
        let mut masked_gen = vec![0u32; n];
        let mut stamp = 0u32;
        let mut valid_cs: Vec<u32> = Vec::new();
        let mut bfs: Vec<(u32, u8)> = Vec::new();
        let mut queue: Vec<usize> = Vec::new();
        let mut replacements: Vec<Option<V>> = vec![None; n];
        let mut replaced_ids: Vec<u32> = Vec::new();

        for (blk_id, blk) in self.blocks.iter().enumerate() {
            if !reached[blk_id] || !has_select_in_block[blk_id] {
                continue;
            }
            blk_stamp = blk_stamp.wrapping_add(1);
            if blk_stamp == 0 {
                sel_gen.fill(0);
                blk_stamp = 1;
            }
            blk_sel_nodes.clear();
            blk_cond_order.clear();

            for &id in &blk.body {
                if let Op::Select(V::Inst(c), _, _) = self.insts[id as usize].op {
                    let ci = c as usize;
                    let node = blk_sel_nodes.len() as u32;
                    blk_sel_nodes.push((id, EMPTY_SLOT));
                    if sel_gen[ci] != blk_stamp {
                        sel_gen[ci] = blk_stamp;
                        sel_head[ci] = node;
                        sel_tail[ci] = node;
                        sel_count[ci] = 1;
                        blk_cond_order.push(c);
                    } else {
                        blk_sel_nodes[sel_tail[ci] as usize].1 = node;
                        sel_tail[ci] = node;
                        sel_count[ci] = sel_count[ci].saturating_add(1);
                    }
                }
            }

            let mut budget = blk
                .body
                .len()
                .saturating_mul(ELIDE_SELECT_WALK_BUDGET_PER_INST)
                .max(ELIDE_SELECT_MIN_BLOCK_BUDGET);
            let mut consume = || -> bool {
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                stats.walk_steps += 1;
                true
            };

            for &c in &blk_cond_order {
                let ci = c as usize;
                let has_children = child_head[ci] != EMPTY_SLOT;
                if sel_count[ci] < 2 && !has_children {
                    continue;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    in_valid.fill(0);
                    rem_gen.fill(0);
                    masked_gen.fill(0);
                    stamp = 1;
                }
                valid_cs.clear();
                bfs.clear();
                bfs.push((c, 0));
                in_valid[ci] = stamp;
                valid_cs.push(c);
                let mut head = 0usize;
                let mut exhausted = false;
                while head < bfs.len() && valid_cs.len() < 64 {
                    let (cur, depth) = bfs[head];
                    head += 1;
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    if depth >= 4 {
                        continue;
                    }
                    let mut edge = child_head[cur as usize];
                    while edge != EMPTY_SLOT {
                        if valid_cs.len() >= 64 {
                            break;
                        }
                        if !consume() {
                            exhausted = true;
                            break;
                        }
                        let (k, next_edge) = child_edges[edge as usize];
                        if in_valid[k as usize] != stamp {
                            in_valid[k as usize] = stamp;
                            valid_cs.push(k);
                            bfs.push((k, depth + 1));
                        }
                        edge = next_edge;
                    }
                    if exhausted {
                        break;
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                queue.clear();
                let first_sid = blk_sel_nodes[sel_head[ci] as usize].0;
                let min_pos = pos_in_block[first_sid as usize];
                let dec_use = |op_id: usize,
                               def_block: &[usize],
                               pos_in_block: &[u32],
                               blk_id: usize,
                               min_pos: u32,
                               is_pure: &[bool],
                               total_uses: &[u32],
                               rem_gen: &mut [u32],
                               rem_val: &mut [u32],
                               masked_gen: &mut [u32],
                               queue: &mut Vec<usize>,
                               stamp: u32| {
                    let op_pos = pos_in_block[op_id];
                    if def_block[op_id] != blk_id
                        || op_pos < min_pos
                        || !is_pure[op_id]
                        || total_uses[op_id] == 0
                    {
                        return;
                    }
                    if rem_gen[op_id] != stamp {
                        rem_gen[op_id] = stamp;
                        rem_val[op_id] = total_uses[op_id];
                    }
                    if rem_val[op_id] > 0 {
                        rem_val[op_id] -= 1;
                        if rem_val[op_id] == 0 && masked_gen[op_id] != stamp {
                            masked_gen[op_id] = stamp;
                            if op_pos > min_pos {
                                queue.push(op_id);
                            }
                        }
                    }
                };

                'seed: for &uc in &valid_cs {
                    let uci = uc as usize;
                    if sel_gen[uci] != blk_stamp {
                        continue;
                    }
                    let mut node = sel_head[uci];
                    while node != EMPTY_SLOT {
                        if !consume() {
                            exhausted = true;
                            break 'seed;
                        }
                        let (sid, next_node) = blk_sel_nodes[node as usize];
                        if let Op::Select(_, V::Inst(t_id), _) = self.insts[sid as usize].op {
                            dec_use(
                                t_id as usize,
                                &def_block,
                                &pos_in_block,
                                blk_id,
                                min_pos,
                                &is_pure,
                                &total_uses,
                                &mut rem_gen,
                                &mut rem_val,
                                &mut masked_gen,
                                &mut queue,
                                stamp,
                            );
                        }
                        node = next_node;
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                while let Some(u) = queue.pop() {
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    match &self.insts[u].op {
                        Op::Select(uc, _, uf)
                            if matches!(*uc, V::Inst(k) if in_valid[k as usize] == stamp) =>
                        {
                            if let V::Inst(k) = *uc {
                                dec_use(
                                    k as usize,
                                    &def_block,
                                    &pos_in_block,
                                    blk_id,
                                    min_pos,
                                    &is_pure,
                                    &total_uses,
                                    &mut rem_gen,
                                    &mut rem_val,
                                    &mut masked_gen,
                                    &mut queue,
                                    stamp,
                                );
                            }
                            if let V::Inst(fi) = *uf {
                                dec_use(
                                    fi as usize,
                                    &def_block,
                                    &pos_in_block,
                                    blk_id,
                                    min_pos,
                                    &is_pure,
                                    &total_uses,
                                    &mut rem_gen,
                                    &mut rem_val,
                                    &mut masked_gen,
                                    &mut queue,
                                    stamp,
                                );
                            }
                        }
                        op => {
                            for_each_operand(op, |v| {
                                if let V::Inst(op_id) = v {
                                    dec_use(
                                        op_id as usize,
                                        &def_block,
                                        &pos_in_block,
                                        blk_id,
                                        min_pos,
                                        &is_pure,
                                        &total_uses,
                                        &mut rem_gen,
                                        &mut rem_val,
                                        &mut masked_gen,
                                        &mut queue,
                                        stamp,
                                    );
                                }
                            });
                        }
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                let mut node = sel_head[ci];
                while node != EMPTY_SLOT {
                    let (sid, next_node) = blk_sel_nodes[node as usize];
                    if masked_gen[sid as usize] == stamp
                        && let Op::Select(_, t, _) = self.insts[sid as usize].op
                        && replacements[sid as usize].is_none()
                    {
                        replacements[sid as usize] = Some(t);
                        replaced_ids.push(sid);
                    }
                    node = next_node;
                }
            }
        }

        if replaced_ids.is_empty() {
            return stats;
        }
        let mut resolved: Vec<Option<V>> = vec![None; n];
        let mut chain: Vec<u32> = Vec::new();
        for &start in &replaced_ids {
            if resolved[start as usize].is_some() {
                continue;
            }
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                in_valid.fill(0);
                stamp = 1;
            }
            chain.clear();
            let mut cur = start;
            let target = loop {
                if let Some(done) = resolved[cur as usize] {
                    break done;
                }
                let Some(next) = replacements[cur as usize] else {
                    break V::Inst(cur);
                };
                if in_valid[cur as usize] == stamp {
                    break V::Inst(cur);
                }
                in_valid[cur as usize] = stamp;
                chain.push(cur);
                stats.resolve_steps += 1;
                match next {
                    V::Inst(nid) => cur = nid,
                    other => break other,
                }
            };
            for &id in &chain {
                resolved[id as usize] = Some(target);
            }
        }
        let resolve_v = |v: V| match v {
            V::Inst(id) => resolved[id as usize].unwrap_or(v),
            _ => v,
        };
        for blk in &self.blocks {
            for &p in &blk.phis {
                map_operands(&mut self.insts[p as usize].op, resolve_v);
            }
            for &id in &blk.body {
                map_operands(&mut self.insts[id as usize].op, resolve_v);
            }
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, ..)) = &mut blk.term {
                *c = resolve_v(*c);
            }
        }
        stats.changed = true;
        stats
    }

    /// [`HANDLE_HOIST`]: hoists duplicate uniform `createHandleFromHeap` +
    /// `annotateHandle` chains shared across sibling branches to their LCA
    /// block when all operands dominate the LCA.
    fn hoist_heap_handles(&mut self, effects: &[Effect]) -> bool {
        if !self
            .funcs
            .iter()
            .any(|f| f.name == "dx.op.createHandleFromHeap")
        {
            return false;
        }
        #[derive(Clone, PartialEq, Eq, Hash)]
        enum HandleKey {
            Bin(u8, V, V),
            Cast(u8, Ty, V),
            Cmp(u8, V, V),
            Select(V, V, V),
            Call(u32, Vec<V>),
        }
        let make_key = |m: &Module, id: u32| -> Option<HandleKey> {
            let inst = &m.insts[id as usize];
            Some(match &inst.op {
                Op::Bin(op, a, b) => {
                    let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                        && m.int_bits(inst.ty).is_some();
                    let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                    HandleKey::Bin(*op as u8, a, b)
                }
                Op::Cast(op, v) => HandleKey::Cast(*op as u8, inst.ty, *v),
                Op::Cmp(p, a, b) => HandleKey::Cmp(*p, *a, *b),
                Op::Select(c, t, f) => HandleKey::Select(*c, *t, *f),
                Op::Call(f, args) => HandleKey::Call(*f, args.clone()),
                _ => return None,
            })
        };
        let is_pure_handle_op = |id: u32| -> bool {
            if self.class(effects, id) != Effect::Pure {
                return false;
            }
            match &self.insts[id as usize].op {
                Op::Bin(
                    Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                    _,
                    _,
                )
                | Op::Cmp(..)
                | Op::Select(..)
                | Op::Cast(..) => true,
                Op::Call(f, args) => {
                    let f = &self.funcs[*f as usize];
                    f.attr == Some(Attr::ReadNone)
                        && (f.name != "dx.op.createHandleFromHeap"
                            || args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0))))
                }
                _ => false,
            }
        };

        let mut needed = vec![false; self.insts.len()];
        let mut work = Vec::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                    && !needed[id as usize]
                {
                    needed[id as usize] = true;
                    work.push(id);
                }
            }
        }
        if work.is_empty() {
            return false;
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(u) = v
                    && !needed[u as usize]
                    && is_pure_handle_op(u)
                {
                    needed[u as usize] = true;
                    work.push(u);
                }
            });
        }
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.annotateHandle"
                    && let Some(&V::Inst(h)) = args.get(1)
                    && needed[h as usize]
                {
                    needed[id as usize] = true;
                }
            }
        }

        let mut any_changed = false;
        for _ in 0..8 {
            let tree = self.dominator_tree();
            if tree.order.len() < 3 {
                break;
            }
            let n = self.blocks.len();
            let mut depth = vec![0usize; n];
            for &b in tree.order.iter().skip(1) {
                depth[b] = depth[tree.idom[b]] + 1;
            }
            let lca_of = |mut a: usize, mut b: usize| -> usize {
                while depth[a] > depth[b] {
                    a = tree.idom[a];
                }
                while depth[b] > depth[a] {
                    b = tree.idom[b];
                }
                while a != b {
                    a = tree.idom[a];
                    b = tree.idom[b];
                }
                a
            };

            let mut def_block = vec![usize::MAX; self.insts.len()];
            for &b in &tree.order {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    def_block[id as usize] = b;
                }
            }

            let mut index_by_key: FxHashMap<HandleKey, usize> = FxHashMap::default();
            let mut groups: Vec<Vec<(usize, u32)>> = Vec::new();
            for &b in &tree.order {
                if b == 0 {
                    continue;
                }
                for &id in &self.blocks[b].body {
                    if !needed[id as usize] {
                        continue;
                    }
                    let Some(key) = make_key(self, id) else {
                        continue;
                    };
                    if let Some(&gi) = index_by_key.get(&key) {
                        groups[gi].push((b, id));
                    } else {
                        index_by_key.insert(key, groups.len());
                        groups.push(vec![(b, id)]);
                    }
                }
            }

            let mut move_out = vec![false; self.insts.len()];
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut hoist_to: Vec<Vec<u32>> = vec![Vec::new(); n];
            let mut round_changed = false;

            for occs in groups {
                if occs.len() < 2 {
                    continue;
                }
                let first_b = occs[0].0;
                if occs.iter().all(|&(b, _)| b == first_b) {
                    continue;
                }
                let lca = occs
                    .iter()
                    .skip(1)
                    .fold(first_b, |acc, &(b, _)| lca_of(acc, b));
                if occs.iter().any(|&(b, _)| b == lca) {
                    continue;
                }
                let rep = occs[0].1;
                let mut ready = true;
                for_each_operand(&self.insts[rep as usize].op, |v| {
                    if let V::Inst(op) = v {
                        let db = def_block[op as usize];
                        if db == usize::MAX || !dominates(&tree.idom, db, lca) {
                            ready = false;
                        }
                    }
                });
                if !ready {
                    continue;
                }
                move_out[rep as usize] = true;
                hoist_to[lca].push(rep);
                for &(_, other) in &occs[1..] {
                    repl[other as usize] = Some(V::Inst(rep));
                }
                round_changed = true;
            }

            if !round_changed {
                break;
            }
            any_changed = true;
            for &b in &tree.order {
                self.blocks[b]
                    .body
                    .retain(|&id| !move_out[id as usize] && repl[id as usize].is_none());
                if !hoist_to[b].is_empty() {
                    self.blocks[b].body.extend(hoist_to[b].iter().copied());
                }
            }
            for blk in &mut self.blocks {
                for &id in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut self.insts[id as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        any_changed
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`], [`FIXED`], [`DOM_LOADS`] and [`BARRIERS`]:
    /// one walk over the dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let ff = self.fixed_funcs();
        let fixed_every = (passes & (FIXED | BARRIERS | DOM_LOADS) != 0).then(|| !self.stores_to_buffers());
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        struct DomLoadKey {
            region: usize,
            func: u32,
            len: u8,
            args: [V; 6],
        }
        struct DomState {
            regions: Vec<usize>,
            reads: FxHashMap<DomLoadKey, V>,
            undo: Vec<DomLoadKey>,
            marks: Vec<usize>,
        }
        // When `FIXED` already covers every buffer read (no buffer stores in the
        // shader), dominated raw SRV loads are already reused via `known`.
        let mut dom = (passes & DOM_LOADS != 0
            && !(passes & FIXED != 0 && fixed_every.is_some_and(|every| every))
            && self
                .funcs
                .iter()
                .any(|f| f.name.starts_with("dx.op.rawBufferLoad.")))
        .then(|| DomState {
            regions: self.memory_regions(&tree, &effects),
            reads: FxHashMap::default(),
            undo: Vec::new(),
            marks: Vec::new(),
        });
        let may_nf = (passes & FOLD != 0 && crate::emit::legacy_mul_mode() == crate::emit::LegacyMul::Safe)
            .then(|| self.compute_may_nonfinite(&tree.order));
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, bits_mark, cmp_mark, either_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    if let Some(ref mut ds) = dom
                        && let Some(dom_mark) = ds.marks.pop()
                    {
                        for k in ds.undo.drain(dom_mark..) {
                            ds.reads.remove(&k);
                        }
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    for pair in facts.either_undo.drain(either_mark..) {
                        facts.either.remove(&pair);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            let either_mark = facts.either_undo.len();
            let mut region = if let Some(ref mut ds) = dom {
                ds.marks.push(ds.undo.len());
                ds.regions[b]
            } else {
                0
            };
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(&repl, c, b == t, &mut facts, 8);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            let mut barriers = BarrierState::default();
            let mut dropped_kept = false;
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&canonical_cmp(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed, &ff, may_nf.as_ref())
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if !facts.either.is_empty()
                    && let Some(v) = self.with_either(&facts, i, yes)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => passes & FIXED != 0
                        && fixed_every.is_some_and(|every| self.fixed_read(i, every, &ff)),
                    _ => false,
                };
                if unchanging {
                    match known.get_or_insert(&self.insts, &self.types, i) {
                        Lookup::Hit(first) => {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                } else if let Some(ref mut ds) = dom
                    && class == Effect::Reads
                    && let Some((f, args)) = self.raw_srv_load(i)
                    && args.len() <= 6
                {
                    let mut packed = [V::Const(0); 6];
                    packed[..args.len()].copy_from_slice(args);
                    let key = DomLoadKey {
                        region,
                        func: f,
                        len: args.len() as u8,
                        args: packed,
                    };
                    if let Some(&first) = ds.reads.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    ds.reads.insert(key, V::Inst(i));
                    ds.undo.push(key);
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Lookup::Hit(first) = read.get_or_insert(&self.insts, &self.types, i)
                {
                    repl[i as usize] = Some(first);
                    changed = true;
                    continue;
                }
                if passes & BARRIERS != 0 {
                    match &self.insts[i as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                            barriers.reset();
                        }
                        Op::Load(ptr) => {
                            let root = self.ptr_root(*ptr);
                            barriers.on_load(root);
                        }
                        Op::Call(f, args) => {
                            let f = *f;
                            if self.funcs[f as usize].name == "dx.op.barrier" {
                                if let Some(mode) = self.barrier_mode(f, args) {
                                    // 1. Adjacent covered barrier: drop B2 if prev covers all its bits.
                                    if let Some(prev) = barriers.adj
                                        && (mode & prev) == mode
                                    {
                                        changed = true;
                                        continue;
                                    }
                                    // 2. RAR TGSM-only middle barrier bounded on the right by a covering group+TGSM barrier.
                                    if let RarState::AfterMid {
                                        anchor_mode,
                                        mid_mode,
                                        mid_pos,
                                        saw_lds_load: true,
                                    } = barriers.rar
                                        && (mode & 9) == 9
                                        && BarrierState::is_group_tgsm_only(mid_mode)
                                        && (mid_mode & anchor_mode) == mid_mode
                                        && (mid_mode & mode) == mid_mode
                                    {
                                        kept[mid_pos] = u32::MAX;
                                        dropped_kept = true;
                                        changed = true;
                                    }
                                    let pos = kept.len();
                                    barriers.adj = Some(mode);
                                    barriers.dead_tail =
                                        BarrierState::is_group_tgsm_only(mode).then_some(pos);
                                    barriers.rar = if (mode & 9) == 9 {
                                        match barriers.rar {
                                            RarState::AfterAnchor {
                                                anchor_mode,
                                                saw_lds_load: true,
                                            } if BarrierState::is_group_tgsm_only(mode)
                                                && (mode & anchor_mode) == mode =>
                                            {
                                                RarState::AfterMid {
                                                    anchor_mode,
                                                    mid_mode: mode,
                                                    mid_pos: pos,
                                                    saw_lds_load: false,
                                                }
                                            }
                                            _ => RarState::AfterAnchor {
                                                anchor_mode: mode,
                                                saw_lds_load: false,
                                            },
                                        }
                                    } else {
                                        RarState::None
                                    };
                                } else {
                                    barriers.reset();
                                }
                            } else {
                                match class {
                                    Effect::Pure => {}
                                    Effect::Reads => {
                                        if fixed_every.is_some_and(|every| {
                                            self.is_readonly_srv_read(i, f, args, every, &ff)
                                        }) {
                                            barriers.on_readonly_srv_read();
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                    Effect::Lanes => barriers.on_lanes(),
                                    Effect::Writes => {
                                        if self.is_non_lds_sink_store(f) {
                                            barriers.on_non_lds_sink_store();
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if class == Effect::Writes {
                    region = self.blocks.len() + i as usize;
                    read.clear();
                }
                kept.push(i);
            }
            if passes & BARRIERS != 0 && matches!(self.blocks[b].term, Some(Term::Ret)) {
                if let RarState::AfterMid {
                    mid_mode,
                    mid_pos,
                    saw_lds_load: true,
                    ..
                } = barriers.rar
                    && BarrierState::is_group_tgsm_only(mid_mode)
                {
                    kept[mid_pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                } else if let RarState::TailBeforeRet { mid_pos } = barriers.rar {
                    kept[mid_pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                }
                if let Some(pos) = barriers.dead_tail
                    && kept[pos] != u32::MAX
                {
                    kept[pos] = u32::MAX;
                    dropped_kept = true;
                    changed = true;
                }
            }
            if dropped_kept {
                kept.retain(|&x| x != u32::MAX);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = resolve(&repl, c);
                let c = if has_bits { known_bit(&facts.bits, c) } else { c };
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, bits_mark, cmp_mark, either_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`LICM`]: hoists loop-invariant pure ops, immutable buffer reads
    /// (`SLOT_TABLES`/`SLOT_SHIFTS`/`SLOT_STRIDES`, plus any buffer load when
    /// the shader stores to no buffer), and non-speculative read-only loads
    /// out of natural loops.
    ///
    /// When a loop has a single outside predecessor that enters conditionally
    /// (`CondBr(c, header, skip)`), lazily splits a dedicated preheader block on
    /// that edge so hoisted work never executes when the loop is skipped, and
    /// loop-header `Effect::Reads` hoist strictly non-speculatively.
    fn licm(&mut self) -> bool {
        let n = self.blocks.len();
        if n == 0 {
            return false;
        }
        let effects = self.effects();
        let mut tree = self.dominator_tree();
        let ff = self.fixed_funcs();
        let fixed_every = !self.stores_to_buffers();
        let is_implicit_deriv: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("sample.")
                    || name.starts_with("sampleBias.")
                    || name.starts_with("sampleCmp.")
                    || name.starts_with("calculateLOD")
            })
            .collect();
        let mut where_is = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                where_is[p as usize] = b;
            }
            for &i in &blk.body {
                where_is[i as usize] = b;
            }
        }
        // Group back-edges by loop header so multi-latch loops are unified.
        let mut latches_by_header: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut headers = Vec::new();
        for b in 0..n {
            for &s in successors(self.blocks[b].term).iter() {
                if tree.dominates(s, b) {
                    if latches_by_header[s].is_empty() {
                        headers.push(s);
                    }
                    latches_by_header[s].push(b);
                }
            }
        }
        if headers.is_empty() {
            return false;
        }
        // Process inner loops before outer loops (reverse dominator order) so
        // hoisted work can cascade outward cleanly.
        let mut pos = vec![usize::MAX; n];
        for (rank, &b) in tree.order.iter().enumerate() {
            pos[b] = rank;
        }
        headers.sort_unstable_by(|&a, &b| pos[b].cmp(&pos[a]));

        let mut changed = false;
        for header in headers {
            let cur_n = self.blocks.len();
            let mut inside = vec![false; cur_n];
            let mut stack = latches_by_header[header].clone();
            inside[header] = true;
            for &l in &stack {
                inside[l] = true;
            }
            while let Some(x) = stack.pop() {
                if x == header {
                    continue;
                }
                for &p in tree.preds[x].iter() {
                    if !inside[p] {
                        inside[p] = true;
                        stack.push(p);
                    }
                }
            }
            let above = tree.idom[header];
            if above == usize::MAX || inside[above] {
                continue;
            }
            // Check whether `above` is the unique outside predecessor of `header`.
            let mut outside_count = 0usize;
            let mut only_above = true;
            for &p in &tree.preds[header] {
                if !inside[p] {
                    outside_count += 1;
                    if p != above {
                        only_above = false;
                    }
                }
            }
            let above_uncond_to_header = outside_count == 1
                && only_above
                && matches!(self.blocks[above].term, Some(Term::Br(t)) if t == header);
            let can_split_preheader = outside_count == 1
                && only_above
                && matches!(
                    self.blocks[above].term,
                    Some(Term::CondBr(_, t, f)) if t != f && (t == header || f == header)
                );
            // `entry_only` means the hoist target executes if and only if `header` is entered.
            let entry_only = above_uncond_to_header || can_split_preheader;

            // Dominator order: hoisted defs land before their users.
            let members: Vec<usize> = tree.order.iter().copied().filter(|&b| inside[b]).collect();
            let loop_writes = members.iter().any(|&b| {
                self.blocks[b]
                    .body
                    .iter()
                    .any(|&i| self.class(&effects, i) == Effect::Writes)
            });

            // Lazily materialized target block: starts as `above`, switches to a new
            // preheader block on the first hoist if `can_split_preheader` is true.
            let mut target: Option<usize> = (!can_split_preheader).then_some(above);

            for m in members {
                let body = std::mem::take(&mut self.blocks[m].body);
                let mut kept = Vec::with_capacity(body.len());
                let mut saw_write_in_header = false;
                for i in body {
                    let class = self.class(&effects, i);
                    // Non-speculative reads from `header` (before any write/discard in `header`)
                    // execute on iteration 0 whenever the loop is entered.
                    let guaranteed_on_entry = entry_only && m == header && !saw_write_in_header;
                    let dom_target = target.unwrap_or(above);
                    if self.hoistable(
                        &ff,
                        &is_implicit_deriv,
                        &tree,
                        i,
                        class,
                        !loop_writes,
                        fixed_every,
                        guaranteed_on_entry,
                        dom_target,
                        &where_is,
                    ) {
                        let dst = match target {
                            Some(b) => b,
                            None => {
                                let ph = self.new_block();
                                self.blocks[ph].term = Some(Term::Br(header));
                                if let Some(Term::CondBr(c, t, f)) = self.blocks[above].term {
                                    let nt = if t == header { ph } else { t };
                                    let nf = if f == header { ph } else { f };
                                    self.blocks[above].term = Some(Term::CondBr(c, nt, nf));
                                }
                                // Redirect `header` phis incoming from `above` -> `ph`.
                                let phis = self.blocks[header].phis.clone();
                                for p in phis {
                                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                                        for &mut (_, ref mut from) in inc.iter_mut() {
                                            if *from == above {
                                                *from = ph;
                                            }
                                        }
                                    }
                                }
                                // Keep `tree` consistent for subsequent outer loops in this pass.
                                tree.idom.push(above);
                                tree.idom[header] = ph;
                                tree.preds.push(vec![above]);
                                for pred in &mut tree.preds[header] {
                                    if *pred == above {
                                        *pred = ph;
                                    }
                                }
                                target = Some(ph);
                                ph
                            }
                        };
                        where_is[i as usize] = dst;
                        self.blocks[dst].body.push(i);
                        changed = true;
                    } else {
                        if m == header && class == Effect::Writes {
                            saw_write_in_header = true;
                        }
                        kept.push(i);
                    }
                }
                self.blocks[m].body = kept;
            }
        }
        changed
    }

    #[allow(clippy::too_many_arguments)]
    fn hoistable(
        &self,
        ff: &FixedFuncs,
        is_implicit_deriv: &[bool],
        tree: &Tree,
        i: u32,
        class: Effect,
        loop_read_only: bool,
        fixed_every: bool,
        guaranteed_on_entry: bool,
        dom_target: usize,
        where_is: &[usize],
    ) -> bool {
        let inst = &self.insts[i as usize];
        match class {
            Effect::Pure => {
                // Do not speculate integer division/remainder by a non-constant (possible 0).
                if let Op::Bin(Bin::UDiv | Bin::URem, _, b) = inst.op
                    && self.int_bits(inst.ty).is_some()
                    && !self.int_k(b).is_some_and(|(_, k)| k != 0)
                {
                    return false;
                }
            }
            Effect::Reads => {
                if let Op::Call(f, _) = inst.op
                    && is_implicit_deriv[f as usize]
                {
                    return false;
                }
                // Immutable buffer reads (`SLOT_TABLES`/`SLOT_SHIFTS`/`SLOT_STRIDES` always,
                // plus any buffer load when the shader stores to no buffer) are hardware
                // bounds-checked and read-only for the whole shader, so they hoist cleanly
                // into the loop preheader. Texture fetches, LDS loads, and buffer reads in
                // buffer-writing shaders hoist strictly non-speculatively from the header.
                let safe_read = self.fixed_read(i, fixed_every, ff)
                    || (guaranteed_on_entry && loop_read_only);
                if !safe_read {
                    return false;
                }
            }
            _ => return false,
        }
        // Every SSA operand must dominate `dom_target` (strictly guarantees loop
        // invariance and valid SSA dominance even across multi-latch loops).
        let mut ok = true;
        for_each_operand(&inst.op, |v| {
            if let V::Inst(j) = v {
                let b = where_is[j as usize];
                if b == usize::MAX || !tree.dominates(b, dom_target) {
                    ok = false;
                }
            }
        });
        ok
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// [`FOLD`]: retypes `i32` block-entry PHIs that strictly carry float bit
    /// patterns (incoming `bitcast f32 -> i32`, `i32` constants other than sNaN,
    /// `undef`, or peer candidate PHIs) and whose every use is
    /// `bitcast i32 -> f32` (or a peer candidate PHI) directly to `f32`,
    /// eliminating redundant loop-edge bitcasts.
    fn retype_float_phis(&mut self) -> bool {
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };

        let mut candidates: HashSet<u32> = HashSet::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if self.insts[p as usize].ty == i32t
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    candidates.insert(p);
                }
            }
        }
        if candidates.is_empty() {
            return false;
        }

        let mut non_phi_users: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut phi_consumers: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut bad_phi_term: HashSet<u32> = HashSet::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(src) = v
                            && candidates.contains(&src)
                        {
                            phi_consumers.entry(src).or_default().push(p);
                        }
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && candidates.contains(&src)
                    {
                        non_phi_users.entry(src).or_default().push(id);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term
                && candidates.contains(&src)
            {
                bad_phi_term.insert(src);
            }
        }

        let is_bitcast_f32_to_i32 = |m: &Self, v: V| -> Option<V> {
            let V::Inst(src) = v else { return None };
            match m.insts[src as usize].op {
                Op::Cast(Cast::Bitcast, f_val) if m.type_of(f_val) == f32t => Some(f_val),
                _ => None,
            }
        };
        let is_bitcast_i32_to_f32 = |m: &Self, uid: u32, pid: u32| -> bool {
            matches!(
                m.insts[uid as usize].op,
                Op::Cast(Cast::Bitcast, V::Inst(src)) if src == pid && m.insts[uid as usize].ty == f32t
            )
        };

        candidates.retain(|&p| {
            !bad_phi_term.contains(&p)
                && non_phi_users
                    .get(&p)
                    .is_none_or(|us| us.iter().all(|&u| is_bitcast_i32_to_f32(self, u, p)))
        });

        let prune = |candidates: &mut HashSet<u32>| loop {
            let before = candidates.len();
            let snap = candidates.clone();
            candidates.retain(|&p| {
                let consumers_ok = phi_consumers
                    .get(&p)
                    .is_none_or(|qs| qs.iter().all(|q| snap.contains(q)));
                if !consumers_ok {
                    return false;
                }
                let Op::Phi(inc) = &self.insts[p as usize].op else {
                    return false;
                };
                inc.iter().all(|&(v, _)| match v {
                    V::Inst(src) => snap.contains(&src) || is_bitcast_f32_to_i32(self, v).is_some(),
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => {
                            let b32 = bits as u32;
                            !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
                        }
                        Const::Undef => true,
                        _ => false,
                    },
                    _ => false,
                })
            });
            if candidates.len() == before {
                break;
            }
        };
        prune(&mut candidates);

        let mut reaches_bitcast: HashSet<u32> = candidates
            .iter()
            .copied()
            .filter(|p| !non_phi_users.get(p).is_none_or(Vec::is_empty))
            .collect();
        loop {
            let before = reaches_bitcast.len();
            for &p in &candidates {
                if !reaches_bitcast.contains(&p)
                    && phi_consumers
                        .get(&p)
                        .is_some_and(|qs| qs.iter().any(|q| reaches_bitcast.contains(q)))
                {
                    reaches_bitcast.insert(p);
                }
            }
            if reaches_bitcast.len() == before {
                break;
            }
        }
        candidates.retain(|p| reaches_bitcast.contains(p));
        prune(&mut candidates);
        if candidates.is_empty() {
            return false;
        }

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for &p in &candidates {
            if let Some(users) = non_phi_users.get(&p) {
                for &u in users {
                    repl[u as usize] = Some(V::Inst(p));
                }
            }
        }
        let mut new_phis: Vec<(u32, Vec<(V, usize)>)> = Vec::with_capacity(candidates.len());
        let mut cand_list: Vec<u32> = candidates.iter().copied().collect();
        cand_list.sort_unstable();
        for p in cand_list {
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else {
                continue;
            };
            let mut next_inc = Vec::with_capacity(inc.len());
            for (v, pred_blk) in inc {
                let mapped = match v {
                    V::Inst(src) if candidates.contains(&src) => V::Inst(src),
                    V::Inst(src) => match self.insts[src as usize].op {
                        Op::Cast(Cast::Bitcast, f_val) => resolve(&repl, f_val),
                        _ => unreachable!(),
                    },
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => self.f32(bits as u32),
                        Const::Undef => self.undef(f32t),
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                next_inc.push((mapped, pred_blk));
            }
            new_phis.push((p, next_inc));
        }
        for (p, next_inc) in new_phis {
            self.insts[p as usize].ty = f32t;
            self.insts[p as usize].op = Op::Phi(next_inc);
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Simplifies the CFG in place by folding identical-target conditional
    /// branches (`CondBr(_, t, t)` -> `Br(t)`), threading empty phi-free
    /// trampolines into phi-free targets, and coalescing single-predecessor
    /// unconditional chains (`a: Br(b)` into `a`).
    fn simplify_cfg(&mut self) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = self.reached();
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any_changed = false;
        let mut any_phi_replaced = false;

        loop {
            let mut round = false;

            // 1. Fold `CondBr(_, t, t)` -> `Br(t)` when every phi in `t`
            // agrees on a single incoming value for `b`.
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            // 2. Coalesce single-predecessor unconditional fallthrough `a -> b`.
            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first
                            && self.blocks[b].phis.contains(&id)
                        {
                            ok = false;
                            break;
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            // 3. Thread jumps through empty phi-free trampolines (`e: Br(t)`)
            // into phi-free targets `t` (`e != 0`, `t != e`).
            for e in 1..n {
                if !reached[e] {
                    continue;
                }
                if !self.blocks[e].phis.is_empty() || !self.blocks[e].body.is_empty() {
                    continue;
                }
                let Some(Term::Br(t)) = self.blocks[e].term else {
                    continue;
                };
                if t == e || !self.blocks[t].phis.is_empty() {
                    continue;
                }
                for p in 0..n {
                    if !reached[p] || p == e {
                        continue;
                    }
                    match self.blocks[p].term {
                        Some(Term::Br(dst)) if dst == e => {
                            self.blocks[p].term = Some(Term::Br(t));
                            pred_count[e] -= 1;
                            pred_count[t] += 1;
                        }
                        Some(Term::CondBr(c, mut a, mut b)) if a == e || b == e => {
                            if a == e {
                                a = t;
                                pred_count[e] -= 1;
                                pred_count[t] += 1;
                            }
                            if b == e {
                                b = t;
                                pred_count[e] -= 1;
                                pred_count[t] += 1;
                            }
                            self.blocks[p].term = Some(Term::CondBr(c, a, b));
                        }
                        _ => {}
                    }
                }
                debug_assert_eq!(pred_count[e], 0);
                reached[e] = false;
                self.blocks[e].term = None;
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        any_changed
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// Removes dead instructions and phis from reachable blocks and empties
    /// unreachable blocks (leaving function/table cleanup to [`Self::drop_dead`]).
    fn drop_dead_insts(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        self.drop_dead_insts();
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let half = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native16 |= half(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let ty = self.type_of(v);
                    u.int64 |= wide(ty);
                    u.native16 |= half(ty);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn barrier_modes(&self) -> Vec<u64> {
        let mut modes = Vec::new();
        for blk in &self.blocks {
            for &i in &blk.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && let Some(mode) = self.barrier_mode(*f, args)
                {
                    modes.push(mode);
                }
            }
        }
        modes
    }

    #[cfg(test)]
    pub(crate) fn block_barrier_modes(&self, block: usize) -> Vec<u64> {
        let mut modes = Vec::new();
        for &i in &self.blocks[block].body {
            if let Op::Call(f, args) = &self.insts[i as usize].op
                && let Some(mode) = self.barrier_mode(*f, args)
            {
                modes.push(mode);
            }
        }
        modes
    }

    /// [`COALESCE`]: merges contiguous provably non-wrapping intra-block scalar
    /// `rawBufferLoad.f32` calls (`mask = 1`, `align = 4`) on the same
    /// `(handle, base, shift)` into wide `mask = 3/7/15` loads.
    fn coalesce_raw_loads(&mut self) -> bool {
        #[derive(Clone, Copy)]
        struct RawLoadInfo {
            inst: u32,
            pos: usize,
            handle: V,
            raw_addr: V,
            shift: Option<V>,
            base: Option<V>,
            offset: u32,
            clamped: bool,
        }

        let effects = self.effects();
        let ff = self.fixed_funcs();
        let n_insts = self.insts.len();
        let mut bad_use = vec![false; n_insts];
        let mut extract0_users: FxHashMap<u32, Vec<u32>> = FxHashMap::default();

        for b in 0..self.blocks.len() {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        bad_use[s as usize] = true;
                    }
                });
            }
            for &j in &self.blocks[b].body {
                if let Op::Extract(V::Inst(src), 0) = self.insts[j as usize].op {
                    extract0_users.entry(src).or_default().push(j);
                } else {
                    for_each_operand(&self.insts[j as usize].op, |v| {
                        if let V::Inst(s) = v {
                            bad_use[s as usize] = true;
                        }
                    });
                }
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = self.blocks[b].term {
                bad_use[s as usize] = true;
            }
        }

        let known_low_zero_bits = |m: &Self, v: V| -> u32 {
            let V::Inst(vi) = v else { return 0 };
            match m.insts[vi as usize].op {
                Op::Bin(Bin::Shl, _, s) => m
                    .int_k(s)
                    .filter(|&(bits, sh)| bits == 32 && sh < 32)
                    .map_or(0, |(_, sh)| sh as u32),
                Op::Bin(Bin::And, x, y) => {
                    let tz = |u: V| m.int_k(u).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                    tz(x).max(tz(y))
                }
                _ => 0,
            }
        };

        let parse_load = |m: &Self, inst_idx: u32, pos: usize| -> Option<RawLoadInfo> {
            let Op::Call(f, ref args) = m.insts[inst_idx as usize].op else {
                return None;
            };
            if args.len() != 6
                || m.funcs[f as usize].name != "dx.op.rawBufferLoad.f32"
                || m.int_k(args[0]) != Some((32, 139))
                || m.int_k(args[4]) != Some((8, 1))
                || m.int_k(args[5]) != Some((32, 4))
            {
                return None;
            }
            let V::Const(uc) = args[3] else { return None };
            if !matches!(m.consts[uc as usize].1, Const::Undef) {
                return None;
            }
            let handle = args[1];
            let raw_addr = args[2];
            let mut cur = raw_addr;

            let mut clamped = false;
            if let V::Inst(u) = cur
                && let Op::Call(uf, ref uargs) = m.insts[u as usize].op
                && uargs.len() == 3
                && m.funcs[uf as usize].name == "dx.op.binary.i32"
                && m.int_k(uargs[0]) == Some((32, 40))
            {
                if m.int_k(uargs[2]) == Some((32, 0x7fff_ffc0)) {
                    cur = uargs[1];
                    clamped = true;
                } else if m.int_k(uargs[1]) == Some((32, 0x7fff_ffc0)) {
                    cur = uargs[2];
                    clamped = true;
                }
            }

            let mut shift: Option<V> = None;
            if let V::Inst(sel_i) = cur
                && let Op::Select(cond, t_v, f_v) = m.insts[sel_i as usize].op
                && let V::Inst(add_i) = f_v
                && let Op::Bin(Bin::Add, a1, a2) = m.insts[add_i as usize].op
                && let V::Inst(cmp_i) = cond
                && let Op::Cmp(p, c1, c2) = m.insts[cmp_i as usize].op
            {
                let cand = if a1 == t_v {
                    Some(a2)
                } else if a2 == t_v {
                    Some(a1)
                } else {
                    None
                };
                if let Some(sh) = cand
                    && ((p == pred::IULT && c1 == f_v && c2 == sh)
                        || (p == pred::IUGT && c1 == sh && c2 == f_v))
                {
                    cur = t_v;
                    shift = Some(sh);
                }
            }

            let mut base_v = cur;
            let mut offset: u32 = 0;
            for _ in 0..4 {
                if let Some((32, k)) = m.int_k(base_v) {
                    let Some(total) = offset.checked_add(k as u32) else {
                        return None;
                    };
                    return Some(RawLoadInfo {
                        inst: inst_idx,
                        pos,
                        handle,
                        raw_addr,
                        shift,
                        base: None,
                        offset: total,
                        clamped,
                    });
                }
                if let V::Inst(bi) = base_v {
                    match m.insts[bi as usize].op {
                        Op::Bin(Bin::Add, x, y) => {
                            if let Some((32, k)) = m.int_k(y)
                                && let Some(total) = offset.checked_add(k as u32)
                            {
                                offset = total;
                                base_v = x;
                                continue;
                            } else if let Some((32, k)) = m.int_k(x)
                                && let Some(total) = offset.checked_add(k as u32)
                            {
                                offset = total;
                                base_v = y;
                                continue;
                            }
                        }
                        Op::Bin(Bin::Or, x, y) => {
                            // `x | k == x + k` when `k` only sets bits guaranteed zero in `x`.
                            let check_or = |other: V, k_val: V| -> Option<(V, u32)> {
                                let (32, k) = m.int_k(k_val)? else { return None };
                                let k = k as u32;
                                let lz = known_low_zero_bits(m, other);
                                (lz > 0 && (lz >= 32 || (k >> lz) == 0)).then_some((other, k))
                            };
                            if let Some((other, k)) = check_or(x, y).or_else(|| check_or(y, x))
                                && let Some(total) = offset.checked_add(k)
                            {
                                offset = total;
                                base_v = other;
                                continue;
                            }
                        }
                        _ => {}
                    }
                }
                break;
            }
            Some(RawLoadInfo {
                inst: inst_idx,
                pos,
                handle,
                raw_addr,
                shift,
                base: Some(base_v),
                offset,
                clamped,
            })
        };

        let mut any_changed = false;
        let mask_vals = [self.i8(1), self.i8(3), self.i8(7), self.i8(15)];

        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let body = self.blocks[b].body.clone();
            let mut pos_in_block: FxHashMap<u32, usize> = FxHashMap::default();
            for (pos, &inst_id) in body.iter().enumerate() {
                pos_in_block.insert(inst_id, pos);
            }

            let mut deleted: HashSet<u32> = HashSet::new();
            let mut placed_before: FxHashMap<u32, usize> = FxHashMap::default();
            let mut block_changed = false;

            let mut seg_start = 0usize;
            while seg_start < body.len() {
                let mut seg_end = seg_start;
                while seg_end < body.len()
                    && self.class(&effects, body[seg_end]) != Effect::Writes
                {
                    seg_end += 1;
                }

                let mut groups: FxHashMap<(V, Option<V>, Option<V>), Vec<RawLoadInfo>> =
                    FxHashMap::default();
                for pos in seg_start..seg_end {
                    let inst_id = body[pos];
                    if bad_use[inst_id as usize] || !extract0_users.contains_key(&inst_id) {
                        continue;
                    }
                    if let Some(info) = parse_load(self, inst_id, pos) {
                        groups
                            .entry((info.handle, info.base, info.shift))
                            .or_default()
                            .push(info);
                    }
                }

                for ((_, base, shift), mut loads) in groups {
                    if loads.len() < 2 {
                        continue;
                    }
                    loads.sort_by_key(|l| (l.offset, l.pos));

                    let base_max: u64 =
                        base.map_or(0, |bv| u64::from(self.known_u32_max(bv, 6, &ff)));
                    let shift_max: u64 =
                        shift.map_or(0, |sv| u64::from(self.known_u32_max(sv, 6, &ff)));

                    let mut entries: Vec<(u32, RawLoadInfo, Vec<u32>)> = Vec::new();
                    for l in loads {
                        if let Some(last) = entries.last_mut()
                            && last.0 == l.offset
                            && last.1.clamped == l.clamped
                        {
                            last.2.push(l.inst);
                        } else {
                            entries.push((l.offset, l, Vec::new()));
                        }
                    }

                    let mut idx = 0usize;
                    while idx < entries.len() {
                        let start_off = entries[idx].0;
                        let mut end = idx + 1;
                        let mut any_clamped = entries[idx].1.clamped;
                        while end < entries.len() && (end - idx) < 4 {
                            let step = 4 * (end - idx) as u32;
                            let Some(expected) = start_off.checked_add(step) else {
                                break;
                            };
                            if entries[end].0 != expected {
                                break;
                            }
                            let clamped_here = any_clamped || entries[end].1.clamped;
                            let limit: u64 = if clamped_here {
                                0x7fff_ffc0
                            } else {
                                u64::from(u32::MAX)
                            };
                            if base_max + u64::from(expected) + shift_max > limit {
                                break;
                            }
                            any_clamped = clamped_here;
                            end += 1;
                        }
                        let run_len = end - idx;
                        if run_len < 2 {
                            idx += 1;
                            continue;
                        }

                        let mut min_pos = usize::MAX;
                        for e in &entries[idx..end] {
                            min_pos = min_pos.min(e.1.pos);
                            for &dup in &e.2 {
                                if let Some(&dp) = pos_in_block.get(&dup) {
                                    min_pos = min_pos.min(dp);
                                }
                            }
                        }

                        let lead = entries[idx].1;
                        let mut deps: Vec<u32> = Vec::new();
                        let mut can_hoist = true;
                        if lead.pos > min_pos {
                            let mut seen_dep: HashSet<u32> = HashSet::new();
                            let mut work = vec![lead.handle, lead.raw_addr];
                            while let Some(v) = work.pop() {
                                let V::Inst(op) = v else { continue };
                                let Some(&op_pos) = pos_in_block.get(&op) else {
                                    continue;
                                };
                                if op_pos < min_pos || !seen_dep.insert(op) {
                                    continue;
                                }
                                if self.class(&effects, op) != Effect::Pure
                                    || matches!(self.insts[op as usize].op, Op::Phi(_))
                                {
                                    can_hoist = false;
                                    break;
                                }
                                deps.push(op);
                                for_each_operand(&self.insts[op as usize].op, |child| {
                                    work.push(child);
                                });
                            }
                        }

                        if !can_hoist {
                            idx += 1;
                            continue;
                        }

                        if let Op::Call(_, ref mut args) = self.insts[lead.inst as usize].op {
                            args[4] = mask_vals[run_len - 1];
                        }
                        if lead.pos > min_pos {
                            for d in deps {
                                placed_before
                                    .entry(d)
                                    .and_modify(|m| *m = (*m).min(min_pos))
                                    .or_insert(min_pos);
                            }
                            placed_before
                                .entry(lead.inst)
                                .and_modify(|m| *m = (*m).min(min_pos))
                                .or_insert(min_pos);
                        }

                        for (ch, e) in entries[idx..end].iter().enumerate() {
                            if ch > 0 {
                                if let Some(users) = extract0_users.get(&e.1.inst) {
                                    for &u in users {
                                        self.insts[u as usize].op =
                                            Op::Extract(V::Inst(lead.inst), ch as u32);
                                    }
                                }
                                deleted.insert(e.1.inst);
                            }
                            for &dup in &e.2 {
                                if let Some(users) = extract0_users.get(&dup) {
                                    for &u in users {
                                        self.insts[u as usize].op =
                                            Op::Extract(V::Inst(lead.inst), ch as u32);
                                    }
                                }
                                deleted.insert(dup);
                            }
                        }

                        block_changed = true;
                        any_changed = true;
                        idx = end;
                    }
                }

                seg_start = seg_end + 1;
            }

            if block_changed {
                let mut buckets: FxHashMap<usize, Vec<(usize, u32)>> = FxHashMap::default();
                for (&inst_id, &target_pos) in &placed_before {
                    if !deleted.contains(&inst_id)
                        && let Some(&orig_pos) = pos_in_block.get(&inst_id)
                    {
                        buckets
                            .entry(target_pos)
                            .or_default()
                            .push((orig_pos, inst_id));
                    }
                }
                for list in buckets.values_mut() {
                    list.sort_by_key(|&(orig, _)| orig);
                }

                let mut new_body = Vec::with_capacity(body.len());
                for (pos, &inst_id) in body.iter().enumerate() {
                    if let Some(moved) = buckets.get(&pos) {
                        for &(_, mid) in moved {
                            new_body.push(mid);
                        }
                    }
                    if !deleted.contains(&inst_id) && !placed_before.contains_key(&inst_id) {
                        new_body.push(inst_id);
                    }
                }
                self.blocks[b].body = new_body;
            }
        }

        any_changed
    }
}

#[cfg(test)]
mod barrier_opt_tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn emit_barrier(s: &mut Shader, b: usize, mode: u32) {
        let m = s.m.i32(mode);
        let void = s.t.void;
        s.op(b, "barrier", Attr::NoDuplicate, void, 80, &[m]);
    }

    #[test]
    fn adj_covered_barrier_dropped_and_stronger_kept() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let a = s.m.i32(3);
        let c = s.m.i32(5);
        emit_barrier(&mut s, b, 11); // group + UAV + TGSM
        let _sum = s.m.bin(b, Bin::Add, a, c);
        emit_barrier(&mut s, b, 9); // covered by 11 across pure ALU -> drop
        emit_barrier(&mut s, b, 15); // adds device bit 4 (not covered by 11) -> keep
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![11, 15]);
    }

    #[test]
    fn rar_lds_middle_barrier_dropped_and_intervening_store_kept() {
        // Positive: B(9) -> LDS load -> B(9) -> LDS load -> B(9) -> store -> Ret
        // Middle B(9) is RAR and dropped; trailing B(9) is followed by LDS store so kept.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let b = s.entry;
        let lds = s.lds();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let p0 = s.m.element(b, lds, zero);
        let p1 = s.m.element(b, lds, one);
        s.m.store(b, p0, one);
        emit_barrier(&mut s, b, 9);
        let x = s.m.load(b, p0);
        emit_barrier(&mut s, b, 9); // RAR middle -> drop
        let y = s.m.load(b, p1);
        let sum = s.m.bin(b, Bin::Add, x, y);
        emit_barrier(&mut s, b, 9); // WAR before store -> keep
        s.m.store(b, p0, sum);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![9, 9]);

        // Negative: B(9) -> LDS load -> LDS store -> B(9) -> LDS load -> Ret
        // Store between reads makes second B(9) a live RAW sync -> both must stay.
        let mut neg = Shader::new(false);
        neg.lds_dwords = 4;
        let b = neg.entry;
        let lds = neg.lds();
        let zero = neg.m.i32(0);
        let one = neg.m.i32(1);
        let p0 = neg.m.element(b, lds, zero);
        let p1 = neg.m.element(b, lds, one);
        emit_barrier(&mut neg, b, 9);
        let x = neg.m.load(b, p0);
        neg.m.store(b, p1, x);
        emit_barrier(&mut neg, b, 9); // live RAW -> must keep
        let _y = neg.m.load(b, p1);
        neg.m.terminate(b, Term::Ret);
        neg.m.optimise(BARRIERS);
        assert_eq!(neg.m.barrier_modes(), vec![9, 9]);
    }

    #[test]
    fn dead_trailing_tgsm_barrier_dropped_while_uav_and_fence_only_kept() {
        // Positive: trailing B(9) before Ret with no subsequent LDS read/write is dropped.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let b = s.entry;
        let lds = s.lds();
        let zero = s.m.i32(0);
        let p0 = s.m.element(b, lds, zero);
        s.m.store(b, p0, zero);
        emit_barrier(&mut s, b, 9); // live before load
        let v = s.m.load(b, p0);
        emit_barrier(&mut s, b, 9); // dead tail before Ret -> drop
        let uav = s.root_uav_handle(0);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, undef, v, undef, undef, undef, mask, align]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(BARRIERS);
        assert_eq!(s.m.barrier_modes(), vec![9]);

        // Negative 1: trailing B(11) has UAV fence bit 2 -> must stay.
        let mut uav_b = Shader::new(false);
        let b = uav_b.entry;
        emit_barrier(&mut uav_b, b, 11);
        uav_b.m.terminate(b, Term::Ret);
        uav_b.m.optimise(BARRIERS);
        assert_eq!(uav_b.m.barrier_modes(), vec![11]);

        // Negative 2: trailing B(8) is fence-only (no group sync bit 0) -> must stay.
        let mut fence_only = Shader::new(false);
        let b = fence_only.entry;
        emit_barrier(&mut fence_only, b, 8);
        fence_only.m.terminate(b, Term::Ret);
        fence_only.m.optimise(BARRIERS);
        assert_eq!(fence_only.m.barrier_modes(), vec![8]);
    }

    #[test]
    fn mixed_barrier_modes_across_loop_backedge_preserve_fences() {
        // Multi-block loop with a back-edge (entry -> header -> latch -> header, header -> exit)
        // exercising mixed barrier mode bits:
        //   1 = group sync, 2 = UAV group fence, 4 = device/global fence, 8 = TGSM fence.
        // Under full ALL | BARRIERS:
        // - header's leading B(11) must not be absorbed by entry's B(15) across the loop header.
        // - header's middle B(11) between LDS loads has UAV bit 2, so it must not be dropped as RAR.
        // - header's intra-block TGSM-only B(9) bounded by B(11)..B(13) is the only barrier dropped there.
        // - latch's device fence-only B(4), B(11), and TailBeforeRet B(9) before the back-edge
        //   must all stay (back-edge != Term::Ret).
        // - exit's UAV B(11) and device B(13) before Term::Ret must stay while trailing B(9) drops.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        let entry = s.entry;
        let header = s.m.new_block();
        let latch = s.m.new_block();
        let exit = s.m.new_block();

        let lds = s.lds();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let four = s.m.i32(4);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let void = s.t.void;
        let i32t = s.t.i32;

        let p0 = s.m.element(entry, lds, zero);
        let p1 = s.m.element(entry, lds, one);
        let uav = s.root_uav_handle(0);
        let limit = s.op(entry, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[zero]);
        s.m.store(entry, p0, zero);
        emit_barrier(&mut s, entry, 15);
        s.m.terminate(entry, Term::Br(header));

        let iter = s.m.phi(header, i32t);
        emit_barrier(&mut s, header, 11);
        let x = s.m.load(header, p0);
        emit_barrier(&mut s, header, 11);
        let y = s.m.load(header, p1);
        emit_barrier(&mut s, header, 9);
        let z = s.m.load(header, p0);
        emit_barrier(&mut s, header, 13);
        let cond = s.m.cmp(header, pred::IULT, iter, limit);
        s.m.terminate(header, Term::CondBr(cond, latch, exit));

        let xy = s.m.bin(latch, Bin::Add, x, y);
        let sum = s.m.bin(latch, Bin::Add, xy, z);
        s.op(latch, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, undef, sum, undef, undef, undef, mask, align]);
        emit_barrier(&mut s, latch, 4);
        s.m.store(latch, p0, sum);
        emit_barrier(&mut s, latch, 11);
        let a = s.m.load(latch, p0);
        emit_barrier(&mut s, latch, 9);
        let b_val = s.m.load(latch, p1);
        let out2 = s.m.bin(latch, Bin::Add, a, b_val);
        s.op(latch, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, four, undef, out2, undef, undef, undef, mask, align]);
        let next = s.m.bin(latch, Bin::Add, iter, one);
        s.m.terminate(latch, Term::Br(header));
        s.m.set_phi(iter, vec![(zero, entry), (next, latch)]);

        let out = s.m.bin(exit, Bin::Add, x, y);
        s.op(exit, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, undef, out, undef, undef, undef, mask, align]);
        emit_barrier(&mut s, exit, 11);
        emit_barrier(&mut s, exit, 13);
        emit_barrier(&mut s, exit, 9);
        s.m.terminate(exit, Term::Ret);

        s.m.optimise(ALL | BARRIERS);
        assert_eq!(s.m.block_barrier_modes(entry), vec![15]);
        assert_eq!(s.m.block_barrier_modes(header), vec![11, 11, 13]);
        assert_eq!(s.m.block_barrier_modes(latch), vec![4, 11, 9]);
        assert_eq!(s.m.block_barrier_modes(exit), vec![11, 13]);

        // Direct back-edge dead-tail negative check: trailing B(9) before a back-edge CondBr
        // must stay (it synchronizes LDS writes for the next loop iteration), and post-loop
        // device fence B(13) before Term::Ret must stay.
        let mut tail_loop = Shader::new(false);
        tail_loop.lds_dwords = 4;
        let t_entry = tail_loop.entry;
        let t_loop = tail_loop.m.new_block();
        let t_exit = tail_loop.m.new_block();
        let t_lds = tail_loop.lds();
        let t_zero = tail_loop.m.i32(0);
        let t_one = tail_loop.m.i32(1);
        let t_undef = tail_loop.m.undef(tail_loop.t.i32);
        let t_mask = tail_loop.m.i8(1);
        let t_align = tail_loop.m.i32(4);
        let t_void = tail_loop.t.void;
        let t_i32 = tail_loop.t.i32;
        let t_p0 = tail_loop.m.element(t_entry, t_lds, t_zero);
        let t_uav = tail_loop.root_uav_handle(0);
        let t_limit = tail_loop.op(t_entry, "threadIdInGroup.i32", Attr::ReadNone, t_i32, 95, &[t_zero]);
        tail_loop.m.store(t_entry, t_p0, t_zero);
        tail_loop.m.terminate(t_entry, Term::Br(t_loop));

        let t_iter = tail_loop.m.phi(t_loop, t_i32);
        let t_v = tail_loop.m.load(t_loop, t_p0);
        let t_next = tail_loop.m.bin(t_loop, Bin::Add, t_iter, t_one);
        let t_sum = tail_loop.m.bin(t_loop, Bin::Add, t_v, t_next);
        tail_loop.m.store(t_loop, t_p0, t_sum);
        emit_barrier(&mut tail_loop, t_loop, 9);
        let t_cond = tail_loop.m.cmp(t_loop, pred::IULT, t_next, t_limit);
        tail_loop.m.terminate(t_loop, Term::CondBr(t_cond, t_loop, t_exit));
        tail_loop.m.set_phi(t_iter, vec![(t_zero, t_entry), (t_next, t_loop)]);

        let t_final = tail_loop.m.load(t_exit, t_p0);
        tail_loop.op(t_exit, "rawBufferStore.i32", Attr::NoUnwind, t_void, 140, &[t_uav, t_zero, t_undef, t_final, t_undef, t_undef, t_undef, t_mask, t_align]);
        emit_barrier(&mut tail_loop, t_exit, 13);
        tail_loop.m.terminate(t_exit, Term::Ret);

        tail_loop.m.optimise(ALL | BARRIERS);
        assert_eq!(tail_loop.m.block_barrier_modes(t_loop), vec![9]);
        assert_eq!(tail_loop.m.block_barrier_modes(t_exit), vec![13]);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                let (cp, ca, cb) = canonical_cmp(*p, *a, *b);
                RefKey::Cmp(cp, ca, cb)
            }
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => RefKey::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, duplicate Calls/Geps)
        // plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative int Sub
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, &types, idx);
                match (set.get_or_insert(&insts, &types, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        then: usize,
        other: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            then,
            other,
        }
    }

    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    fn select_operands(m: &Module, v: V) -> Option<(V, V, V)> {
        let V::Inst(i) = v else { return None };
        match m.insts.get(i as usize)?.op {
            Op::Select(c, t, f) => Some((c, t, f)),
            _ => None,
        }
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders × 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    #[test]
    fn canonical_facts_propagate_flipped_comparisons() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
        } = diamond();
        // Entry branches on `x <u y`.
        // In `then`: `y >u x` is true, `y <=u x` is false.
        let flipped_true = m.cmp(then, pred::IUGT, y, x);
        let flipped_false = m.cmp(then, pred::IULE, y, x);
        let s1 = m.select(then, flipped_true, x, y);
        let s2 = m.select(then, flipped_false, x, y);
        m.call(then, writes, vec![s1, s2]);
        // In `other`: `y <=u x` is true, `y >u x` is false.
        let o1 = m.cmp(other, pred::IULE, y, x);
        let o2 = m.cmp(other, pred::IUGT, y, x);
        let s3 = m.select(other, o1, x, y);
        let s4 = m.select(other, o2, x, y);
        m.call(other, writes, vec![s3, s4]);
        m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(stores(&m, then), [[x, y]]);
        assert_eq!(stores(&m, other), [[x, y]]);
        m.write();
    }

    #[test]
    fn guarded_demand_unwraps_chains_conjunctions_and_bitcast_selects() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let r2 = m.call(b, reads, vec![z, k3]);
        let old1 = m.call(b, reads, vec![z, k4]);
        let old2 = m.call(b, reads, vec![z, k5]);
        let x1 = m.call(b, reads, vec![z, k6]);
        let x2 = m.call(b, reads, vec![z, k7]);

        let c0 = m.cmp(b, pred::NE, r0, z);
        let c1 = m.cmp(b, pred::NE, r1, z);
        let c2 = m.cmp(b, pred::NE, r2, z);
        let vcc = m.cmp(b, pred::IUGT, x1, x2);
        let g1 = m.bin(b, Bin::And, c0, c1);
        let g2_tail = m.bin(b, Bin::And, c1, c2);
        let g2 = m.bin(b, Bin::And, c0, g2_tail);

        let f1 = m.cast(b, Cast::Bitcast, x1, f32t);
        let f2 = m.cast(b, Cast::Bitcast, x2, f32t);
        let f1_i = m.cast(b, Cast::Bitcast, f1, i32t);
        let s1 = m.select(b, g1, f1_i, old1);

        let s1_f = m.cast(b, Cast::Bitcast, s1, f32t);
        let sum = m.bin(b, Bin::Add, s1_f, f2);
        let sum_i = m.cast(b, Cast::Bitcast, sum, i32t);
        let one_f_bits = m.i32(1.0f32.to_bits());
        let cnd = m.select(b, vcc, sum_i, one_f_bits);
        let cnd_f = m.cast(b, Cast::Bitcast, cnd, f32t);
        let prod = m.bin(b, Bin::Mul, cnd_f, f2);
        let prod_i = m.cast(b, Cast::Bitcast, prod, i32t);
        let out = m.select(b, g2, prod_i, old2);

        m.call(b, writes, vec![out, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let selects: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .copied()
            .collect();
        let bitcasts = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
            .count();
        assert_eq!(selects.len(), 2, "expected 2 selects, got {}", selects.len());
        assert!(
            selects.iter().any(|&i| m.insts[i as usize].ty == f32t),
            "bitcast(select(vcc, bitcast(sum), 0x3f800000)) should fold to f32 select"
        );
        assert_eq!(bitcasts, 3, "expected 3 bitcasts, got {bitcasts}");
        m.write();
    }

    #[test]
    fn guard_facts_keep_true_arm_guard_after_false_arm_use() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let a = m.call(b, reads, vec![z, k3]);
        let oa = m.call(b, reads, vec![z, k4]);
        let old = m.call(b, reads, vec![z, k5]);
        let y = m.call(b, reads, vec![z, k6]);
        let g0 = m.cmp(b, pred::NE, r0, z);
        let g1 = m.cmp(b, pred::NE, r1, z);
        let inner = m.select(b, g0, a, oa);
        let x = m.bin(b, Bin::Add, inner, k7);
        let s0 = m.select(b, g0, x, old);
        let s1 = m.select(b, g1, y, s0);
        m.call(b, writes, vec![s0, z]);
        m.call(b, writes, vec![s1, k1]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | REUSE | DEAD);
        m.write();
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 2, "monotone demand must unwrap inner select, leaving 2");
        assert!(select_operands(&m, inner).is_some());
    }

    #[test]
    fn guarded_demand_negative_controls_preserve_traps_lanes_reads_and_narrowed_false_arm() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let wave_sum = m.function("dx.op.waveActiveAllOp.i32", fty, Some(Attr::NoUnwind), false);

        let (z, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let d = m.call(b, reads, vec![z, k3]);
        let old = m.call(b, reads, vec![z, k4]);
        let g1 = m.cmp(b, pred::NE, r0, z);
        let c2 = m.cmp(b, pred::NE, r1, z);
        let g2 = m.bin(b, Bin::And, g1, c2);

        // 1. Trapping integer UDiv: must NOT unwrap guarded divisor.
        let safe_div = m.select(b, g1, d, k1);
        let q = m.bin(b, Bin::UDiv, r1, safe_div);
        let out_div = m.select(b, g1, q, old);

        // 2. Cross-lane wave op: must NOT unwrap operand under `g1`.
        let lane_in = m.select(b, g1, d, z);
        let wsum = m.call(b, wave_sum, vec![k1, lane_in]);
        let out_wave = m.select(b, g1, wsum, old);

        // 3. Memory read (`Effect::Reads`): must NOT unwrap address/index under `g1`.
        let safe_idx = m.select(b, g1, d, k2);
        let loaded = m.call(b, reads, vec![safe_idx, k1]);
        let out_load = m.select(b, g1, loaded, old);

        // 4. False arm of narrowed guard `g2 = g1 & c2`: `g2 == false` does NOT
        //    imply `g1 == false`.
        let outer_g1 = m.select(b, g1, d, old);
        let out_narrow_f = m.select(b, g2, r1, outer_g1);

        let s1 = m.bin(b, Bin::Add, out_div, out_wave);
        let s2 = m.bin(b, Bin::Add, out_load, out_narrow_f);
        let total = m.bin(b, Bin::Add, s1, s2);
        m.call(b, writes, vec![total, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 8, "all 8 negative-control selects must remain intact");
        m.write();
    }

    #[test]
    fn guarded_demand_crossing_max_set_stays_sound_and_conservative() {
        for true_arm in [true, false] {
            let Kit {
                mut m,
                b,
                reads,
                writes,
            } = kit();
            let z = m.i32(0);
            let preds: Vec<V> = (1..=10)
                .map(|k| {
                    let kk = m.i32(k);
                    let r = m.call(b, reads, vec![z, kk]);
                    m.cmp(b, pred::NE, r, z)
                })
                .collect();
            let (k20, k21, k22, k23) = (m.i32(20), m.i32(21), m.i32(22), m.i32(23));
            let a_hi = m.call(b, reads, vec![z, k20]);
            let b_hi = m.call(b, reads, vec![z, k21]);
            let c_hi = m.call(b, reads, vec![z, k22]);
            let d_hi = m.call(b, reads, vec![z, k23]);
            let olds: Vec<V> = (30..40)
                .map(|k| {
                    let kk = m.i32(k);
                    m.call(b, reads, vec![z, kk])
                })
                .collect();

            // `preds[0]` fits within `MAX_SET = 8`; `preds[9]` overflows it and must
            // be conservatively dropped rather than folded unsoundly.
            let inner_kept = if true_arm {
                m.select(b, preds[0], a_hi, b_hi)
            } else {
                m.select(b, preds[0], b_hi, a_hi)
            };
            let inner_overflow = if true_arm {
                m.select(b, preds[9], c_hi, d_hi)
            } else {
                m.select(b, preds[9], d_hi, c_hi)
            };
            let leaf = m.bin(b, Bin::Add, inner_kept, inner_overflow);

            let mut cur = leaf;
            for i in (0..10).rev() {
                cur = if true_arm {
                    m.select(b, preds[i], cur, olds[i])
                } else {
                    m.select(b, preds[i], olds[i], cur)
                };
            }
            m.call(b, writes, vec![cur, z]);
            m.terminate(b, Term::Ret);

            m.optimise(FOLD | REUSE | DEAD);
            let selects: Vec<V> = m.blocks[b]
                .body
                .iter()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
                .map(|&i| V::Inst(i))
                .collect();
            assert_eq!(
                selects.len(),
                11,
                "true_arm={true_arm}: 10 outer selects + saturated inner_overflow must remain"
            );
            assert!(
                !selects.contains(&inner_kept),
                "true_arm={true_arm}: predicate within MAX_SET=8 must still unwrap"
            );
            assert!(
                selects.contains(&inner_overflow),
                "true_arm={true_arm}: predicate past MAX_SET=8 must stay conservatively guarded"
            );
            let V::Inst(leaf_id) = leaf else { panic!("leaf must be inst") };
            assert!(
                matches!(
                    m.insts[leaf_id as usize].op,
                    Op::Bin(Bin::Add, x, y) if x == a_hi && y == inner_overflow
                ),
                "true_arm={true_arm}: unwrapped arm must keep a_hi and preserve inner_overflow"
            );
            m.write();
        }
    }

    #[test]
    fn guarded_demand_multiblock_phi_overflow_stays_sound() {
        struct Probes {
            phi1: V,
            unwrapped: [V; 8],
            overflow_kept: [V; 8],
            required_kept: [V; 6],
            over_t8_else: V,
        }

        fn eval_module(m: &Module, slots: &FxHashMap<u32, u32>) -> Vec<(u32, u32)> {
            let mut vals = vec![0u32; m.insts.len()];
            let mut outputs = Vec::new();
            let val_of = |vals: &[u32], v: V| -> u32 {
                match v {
                    V::Const(c) => match m.consts[c as usize].1 {
                        Const::Int(k) => k as u32,
                        _ => panic!("unexpected non-int constant"),
                    },
                    V::Inst(i) => vals[i as usize],
                    _ => panic!("unexpected value kind"),
                }
            };
            let (mut prev, mut cur) = (usize::MAX, 0usize);
            for _ in 0..64 {
                let mut phi_updates = Vec::with_capacity(m.blocks[cur].phis.len());
                for &p in &m.blocks[cur].phis {
                    let Op::Phi(ref inc) = m.insts[p as usize].op else {
                        panic!("expected phi");
                    };
                    let &(v, _) = inc
                        .iter()
                        .find(|&&(_, from)| from == prev)
                        .expect("missing incoming phi edge");
                    phi_updates.push((p, val_of(&vals, v)));
                }
                for (p, v) in phi_updates {
                    vals[p as usize] = v;
                }
                for &i in &m.blocks[cur].body {
                    vals[i as usize] = match &m.insts[i as usize].op {
                        Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                            "dx.op.bufferLoad.i32" => {
                                let slot = val_of(&vals, args[1]);
                                slots.get(&slot).copied().unwrap_or(0)
                            }
                            "dx.op.bufferStore.i32" => {
                                outputs.push((val_of(&vals, args[0]), val_of(&vals, args[1])));
                                0
                            }
                            other => panic!("unexpected call {other}"),
                        },
                        Op::Cmp(p, a, b) => {
                            let (va, vb) = (val_of(&vals, *a), val_of(&vals, *b));
                            match *p {
                                pred::EQ => u32::from(va == vb),
                                pred::NE => u32::from(va != vb),
                                _ => panic!("unexpected cmp {p}"),
                            }
                        }
                        Op::Bin(op, a, b) => {
                            let (va, vb) = (val_of(&vals, *a), val_of(&vals, *b));
                            let raw = match op {
                                Bin::Add => va.wrapping_add(vb),
                                Bin::Xor => va ^ vb,
                                Bin::And => va & vb,
                                Bin::Or => va | vb,
                                _ => panic!("unexpected bin {op:?}"),
                            };
                            if matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Int(1))
                            {
                                raw & 1
                            } else {
                                raw
                            }
                        }
                        Op::Select(c, t, f) => {
                            if (val_of(&vals, *c) & 1) != 0 {
                                val_of(&vals, *t)
                            } else {
                                val_of(&vals, *f)
                            }
                        }
                        other => panic!("unexpected op {other:?}"),
                    };
                }
                match m.blocks[cur].term.expect("missing block terminator") {
                    Term::Ret => return outputs,
                    Term::Br(dst) => {
                        prev = cur;
                        cur = dst;
                    }
                    Term::CondBr(c, t, f) => {
                        let dst = if (val_of(&vals, c) & 1) != 0 { t } else { f };
                        prev = cur;
                        cur = dst;
                    }
                }
            }
            panic!("evaluation exceeded step bound");
        }

        let build = || -> (Module, Probes) {
            let Kit {
                mut m,
                b: entry,
                reads,
                writes,
            } = kit();
            let i32t = m.int(32);
            let z = m.i32(0);
            let k1 = m.i32(1);

            let load_slot = |m: &mut Module, blk: usize, slot: u32| -> V {
                let s = m.i32(slot);
                m.call(blk, reads, vec![z, s])
            };
            let load_pred = |m: &mut Module, blk: usize, slot: u32| -> V {
                let v = load_slot(m, blk, slot);
                m.cmp(blk, pred::NE, v, z)
            };

            let br0 = load_pred(&mut m, entry, 1);
            let br1 = load_pred(&mut m, entry, 2);
            let br2 = load_pred(&mut m, entry, 3);
            let t: Vec<V> = (0..11).map(|i| load_pred(&mut m, entry, 10 + i)).collect();
            let f: Vec<V> = (0..11).map(|i| load_pred(&mut m, entry, 30 + i)).collect();
            let t_only_then = load_pred(&mut m, entry, 50);
            let t_only_else = load_pred(&mut m, entry, 51);
            let f_only_then = load_pred(&mut m, entry, 52);
            let f_only_else = load_pred(&mut m, entry, 53);
            let t_req = load_pred(&mut m, entry, 54);
            let f_req = load_pred(&mut m, entry, 55);

            let arms: Vec<(V, V)> = (0..22)
                .map(|i| {
                    let a = load_slot(&mut m, entry, 60 + 2 * i);
                    let b = load_slot(&mut m, entry, 61 + 2 * i);
                    (a, b)
                })
                .collect();
            let tag_b2_then = load_slot(&mut m, entry, 110);
            let tag_b2_else = load_slot(&mut m, entry, 111);
            let tag_b3_then = load_slot(&mut m, entry, 112);
            let tag_b3_else = load_slot(&mut m, entry, 113);
            let base_fb = load_slot(&mut m, entry, 114);
            let mut fb_seq = 0u32;
            let mut next_fb = |m: &mut Module| -> V {
                fb_seq += 1;
                let c = m.i32(fb_seq);
                m.bin(entry, Bin::Add, base_fb, c)
            };

            let b1_then = m.new_block();
            let b1_else = m.new_block();
            let join1 = m.new_block();
            let b2_then = m.new_block();
            let b2_else = m.new_block();
            let join2 = m.new_block();
            let b3_then = m.new_block();
            let b3_else = m.new_block();
            let exit = m.new_block();
            m.terminate(entry, Term::CondBr(br0, b1_then, b1_else));

            // Diamond 1 (`b1_then` / `b1_else` -> `join1`):
            // `t[0..=6]` and `f[0..=6]` fit within `MAX_SET = 8` on every path through
            // `phi3 -> phi2 -> phi1` and unwrap. `t[7..=10]` and `f[7..=10]` overflow
            // `MAX_SET = 8` (directly in `b3` or via DFS Visit-1 saturation before `phi2`
            // shrinks from 8 to 7) and stay conservatively guarded.
            let kept_t0_then = m.select(b1_then, t[0], arms[0].0, arms[0].1);
            let kept_t4_then = m.select(b1_then, t[4], arms[20].0, arms[20].1);
            let kept_f0_then = m.select(b1_then, f[0], arms[2].1, arms[2].0);
            let kept_f4_then = m.select(b1_then, f[4], arms[21].1, arms[21].0);
            let over_t7_then = m.select(b1_then, t[7], arms[4].0, arms[4].1);
            let over_t9_then = m.select(b1_then, t[9], arms[1].0, arms[1].1);
            let over_t10_then = m.select(b1_then, t[10], arms[5].0, arms[5].1);
            let over_f7_then = m.select(b1_then, f[7], arms[6].1, arms[6].0);
            let over_f9_then = m.select(b1_then, f[9], arms[3].1, arms[3].0);
            let over_f10_then = m.select(b1_then, f[10], arms[7].1, arms[7].0);
            let req_path_t = m.select(b1_then, t_only_then, arms[8].0, arms[8].1);
            let req_path_f = m.select(b1_then, f_only_then, arms[9].1, arms[9].0);
            let v1_then = [
                kept_t0_then,
                kept_t4_then,
                kept_f0_then,
                kept_f4_then,
                over_t7_then,
                over_t9_then,
                over_t10_then,
                over_f7_then,
                over_f9_then,
                over_f10_then,
                req_path_t,
                req_path_f,
            ]
            .into_iter()
            .reduce(|acc, x| m.bin(b1_then, Bin::Add, acc, x))
            .unwrap();

            // `phi_shared` merges a saturated 8-guard consumer (`b3_then`) with a narrow
            // 3-guard consumer (`exit`), so `t[5]` / `f[5]` must stay guarded.
            let sh_kept_t0 = m.select(b1_then, t[0], arms[16].0, arms[16].1);
            let sh_kept_f0 = m.select(b1_then, f[0], arms[17].1, arms[17].0);
            let sh_req_t5 = m.select(b1_then, t[5], arms[18].0, arms[18].1);
            let sh_req_f5 = m.select(b1_then, f[5], arms[19].1, arms[19].0);
            let sh_then = [sh_kept_t0, sh_kept_f0, sh_req_t5, sh_req_f5]
                .into_iter()
                .reduce(|acc, x| m.bin(b1_then, Bin::Add, acc, x))
                .unwrap();
            m.terminate(b1_then, Term::Br(join1));

            // Direct select chain on `b1_else` incoming edge exercises PHI-operand rewriting.
            let req_unheld_t = m.select(b1_else, t_req, arms[10].0, arms[10].1);
            let req_unheld_f = m.select(b1_else, f_req, arms[11].1, arms[11].0);
            let core_else = m.bin(b1_else, Bin::Add, req_unheld_t, req_unheld_f);
            let over_f8_else = m.select(b1_else, f[8], arms[12].1, core_else);
            let over_t8_else = m.select(b1_else, t[8], over_f8_else, arms[13].1);
            let kept_f6_else = m.select(b1_else, f[6], arms[14].1, over_t8_else);
            let kept_t6_else = m.select(b1_else, t[6], kept_f6_else, arms[15].1);
            let sh_else = m.bin(b1_else, Bin::Xor, arms[0].0, arms[19].0);
            m.terminate(b1_else, Term::Br(join1));

            let phi1 = m.phi(join1, i32t);
            m.set_phi(phi1, vec![(v1_then, b1_then), (kept_t6_else, b1_else)]);
            let phi_shared = m.phi(join1, i32t);
            m.set_phi(phi_shared, vec![(sh_then, b1_then), (sh_else, b1_else)]);
            m.terminate(join1, Term::CondBr(br1, b2_then, b2_else));

            let mut wrap_guards =
                |m: &mut Module, blk: usize, inner: V, t_gs: &[V], f_gs: &[V]| -> V {
                    let mut cur = inner;
                    for &fg in f_gs.iter().rev() {
                        let fb = next_fb(m);
                        cur = m.select(blk, fg, fb, cur);
                    }
                    for &tg in t_gs.iter().rev() {
                        let fb = next_fb(m);
                        cur = m.select(blk, tg, cur, fb);
                    }
                    cur
                };

            // Diamond 2 (`b2_then` / `b2_else` -> `join2`): refills slot 8 with `t[9]` / `f[9]`
            // and overflows again on `t[10]` / `f[10]`.
            let s2_then_in = m.bin(b2_then, Bin::Add, phi1, tag_b2_then);
            let s2_then = wrap_guards(&mut m, b2_then, s2_then_in, &[t[9], t[10]], &[f[9], f[10]]);
            m.terminate(b2_then, Term::Br(join2));

            let s2_else_in = m.bin(b2_else, Bin::Xor, phi1, tag_b2_else);
            let s2_else = wrap_guards(&mut m, b2_else, s2_else_in, &[t[9], t[10]], &[f[9], f[10]]);
            m.terminate(b2_else, Term::Br(join2));

            let phi2 = m.phi(join2, i32t);
            m.set_phi(phi2, vec![(s2_then, b2_then), (s2_else, b2_else)]);
            m.terminate(join2, Term::CondBr(br2, b3_then, b3_else));

            // Diamond 3 (`b3_then` / `b3_else` -> `exit`): each arm saturates `MAX_SET = 8`
            // with 4 exit guards + 4 arm guards, dropping `t[7..=8]` and `f[7..=8]`, before
            // `phi2` intersects away `t_only_*` / `f_only_*` down to 7 shared guards.
            let b3_then_sum = m.bin(b3_then, Bin::Add, phi2, phi_shared);
            let b3_then_in = m.bin(b3_then, Bin::Add, b3_then_sum, tag_b3_then);
            let s3_then = wrap_guards(
                &mut m,
                b3_then,
                b3_then_in,
                &[t[4], t[5], t[6], t_only_then, t[7], t[8]],
                &[f[4], f[5], f[6], f_only_then, f[7], f[8]],
            );
            m.terminate(b3_then, Term::Br(exit));

            let b3_else_in = m.bin(b3_else, Bin::Xor, phi2, tag_b3_else);
            let s3_else = wrap_guards(
                &mut m,
                b3_else,
                b3_else_in,
                &[t[4], t[5], t[6], t_only_else, t[7], t[8]],
                &[f[4], f[5], f[6], f_only_else, f[7], f[8]],
            );
            m.terminate(b3_else, Term::Br(exit));

            let phi3 = m.phi(exit, i32t);
            m.set_phi(phi3, vec![(s3_then, b3_then), (s3_else, b3_else)]);
            let out_main = wrap_guards(&mut m, exit, phi3, &t[0..4], &f[0..4]);
            m.call(exit, writes, vec![out_main, z]);

            let narrow_hop = m.bin(exit, Bin::Add, phi_shared, tag_b2_then);
            let out_narrow = wrap_guards(&mut m, exit, narrow_hop, &t[0..3], &f[0..3]);
            m.call(exit, writes, vec![out_narrow, k1]);
            m.terminate(exit, Term::Ret);

            let probes = Probes {
                phi1,
                unwrapped: [
                    kept_t0_then,
                    kept_t4_then,
                    kept_f0_then,
                    kept_f4_then,
                    kept_t6_else,
                    kept_f6_else,
                    sh_kept_t0,
                    sh_kept_f0,
                ],
                overflow_kept: [
                    over_t7_then,
                    over_t9_then,
                    over_t10_then,
                    over_f7_then,
                    over_f9_then,
                    over_f10_then,
                    over_t8_else,
                    over_f8_else,
                ],
                required_kept: [
                    req_path_t,
                    req_path_f,
                    req_unheld_t,
                    req_unheld_f,
                    sh_req_t5,
                    sh_req_f5,
                ],
                over_t8_else,
            };
            (m, probes)
        };

        let (m_ref, _) = build();
        m_ref.write();

        for passes in [FOLD | REUSE | DEAD, ALL] {
            let (mut m_opt, probes) = build();
            m_opt.optimise(passes);
            m_opt.write();

            assert_eq!(
                m_opt.reached().iter().filter(|&&r| r).count(),
                10,
                "passes={passes}: all 10 multi-diamond blocks must remain reachable"
            );
            let live_selects: Vec<V> = m_opt
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&i| matches!(m_opt.insts[i as usize].op, Op::Select(..)))
                .map(|&i| V::Inst(i))
                .collect();

            for v in probes.unwrapped {
                assert!(
                    !live_selects.contains(&v),
                    "passes={passes}: within-cap select {v:?} must unwrap across PHIs"
                );
            }
            for v in probes.overflow_kept {
                assert!(
                    live_selects.contains(&v),
                    "passes={passes}: overflow select {v:?} past MAX_SET=8 must stay guarded"
                );
            }
            for v in probes.required_kept {
                assert!(
                    live_selects.contains(&v),
                    "passes={passes}: semantically required select {v:?} must never be removed"
                );
            }
            let V::Inst(phi1_id) = probes.phi1 else {
                panic!("phi1 must be inst");
            };
            let Op::Phi(ref phi1_inc) = m_opt.insts[phi1_id as usize].op else {
                panic!("phi1 must remain a phi");
            };
            assert!(
                phi1_inc.iter().any(|&(v, _)| v == probes.over_t8_else),
                "passes={passes}: phi1 else-edge must unwrap within-cap guards and stop at overflow select"
            );

            let base_env = |br_mask: u32| -> FxHashMap<u32, u32> {
                let mut env = FxHashMap::default();
                for bit in 0..3u32 {
                    env.insert(1 + bit, (br_mask >> bit) & 1);
                }
                for i in 0..11u32 {
                    env.insert(10 + i, 1);
                    env.insert(30 + i, 0);
                }
                env.insert(50, 1);
                env.insert(51, 1);
                env.insert(52, 0);
                env.insert(53, 0);
                env.insert(54, 1);
                env.insert(55, 0);
                for slot in 60..=114u32 {
                    env.insert(slot, slot.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A);
                }
                env
            };

            // Verify every required select is observable and preserved across flips.
            for (br_mask, slot, flipped, out_idx) in [
                (0b011u32, 50u32, 0u32, 0usize),
                (0b011, 52, 1, 0),
                (0b010, 54, 0, 0),
                (0b010, 55, 1, 0),
                (0b111, 15, 0, 1),
                (0b111, 35, 1, 1),
            ] {
                let env_base = base_env(br_mask);
                let mut env_flip = env_base.clone();
                env_flip.insert(slot, flipped);
                let ref_base = eval_module(&m_ref, &env_base);
                let ref_flip = eval_module(&m_ref, &env_flip);
                assert_ne!(
                    ref_base[out_idx], ref_flip[out_idx],
                    "slot {slot} must be semantically observable in output {out_idx}"
                );
                assert_eq!(eval_module(&m_opt, &env_base), ref_base);
                assert_eq!(eval_module(&m_opt, &env_flip), ref_flip);
            }

            // All 8 CFG branch paths and single-predicate perturbations across all 28 predicates.
            let all_pred_slots: Vec<u32> = (10..21).chain(30..41).chain(50..=55).collect();
            for br_mask in 0..8u32 {
                let env = base_env(br_mask);
                assert_eq!(eval_module(&m_opt, &env), eval_module(&m_ref, &env));
                for &slot in &all_pred_slots {
                    let mut tweaked = env.clone();
                    tweaked.insert(slot, tweaked[&slot] ^ 1);
                    assert_eq!(
                        eval_module(&m_opt, &tweaked),
                        eval_module(&m_ref, &tweaked),
                        "passes={passes}, br_mask={br_mask:#b}, flipped slot={slot}"
                    );
                }
            }

            // Pseudo-random truth assignments mixing true/false guards and branch paths.
            let mut rng = 0xD1B5_4A32_D192_ED03u64;
            for seed in 0..256u32 {
                let mut env = FxHashMap::default();
                for slot in (1..=3).chain(10..21).chain(30..41).chain(50..=55) {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    env.insert(slot, (rng & 1) as u32);
                }
                for slot in 60..=114u32 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    env.insert(slot, (rng >> 32) as u32 ^ seed);
                }
                assert_eq!(
                    eval_module(&m_opt, &env),
                    eval_module(&m_ref, &env),
                    "passes={passes}: mismatch on random assignment {seed}"
                );
            }
        }
    }

    #[test]
    fn simplify_cfg_coalesces_chains_dead_diamonds_and_unlocks_cross_block_loads() {
        // 1. Chain `entry -> b1 -> b2` with chained single-pred phis and duplicate
        //    shared loads after an LDS store: coalescing into `entry` unlocks
        //    within-block `LOADS` reuse across the former block boundary.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let (b1, b2) = (k.m.new_block(), k.m.new_block());

        let ptr0 = k.m.element(k.b, lds, k0);
        let ld0 = k.m.load(k.b, ptr0);
        k.m.store(k.b, ptr0, ld0);
        k.m.terminate(k.b, Term::Br(b1));

        let p1 = k.m.phi(b1, i32t);
        k.m.set_phi(p1, vec![(ld0, k.b)]);
        let ld1 = k.m.load(b1, ptr0);
        k.m.terminate(b1, Term::Br(b2));

        let p2 = k.m.phi(b2, i32t);
        k.m.set_phi(p2, vec![(p1, b1)]);
        let ld2 = k.m.load(b2, ptr0);
        let sum = k.m.bin(b2, Bin::Add, p2, ld1);
        let sum2 = k.m.bin(b2, Bin::Add, sum, ld2);
        k.m.call(b2, k.writes, vec![sum2, k1]);
        k.m.terminate(b2, Term::Ret);

        k.m.optimise(FOLD | REUSE | LOADS | DEAD);
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let load_count = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Load(_)))
            .count();
        assert_eq!(load_count, 2, "cross-block duplicate LDS load after store must reuse");
        k.m.write();

        // 2. Empty dead diamond collapses completely into a single straight-line block.
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let _dead_then = m.bin(then, Bin::Add, x, y);
        let _dead_other = m.bin(other, Bin::Xor, x, y);
        m.terminate(then, Term::Br(join));
        m.terminate(other, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (x, other)]);
        m.call(join, writes, vec![p, y]);
        m.terminate(join, Term::Ret);
        m.optimise(ALL);
        assert_eq!(m.reached().iter().filter(|&&r| r).count(), 1);
        assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
        assert_eq!(stores(&m, b), [[x, y]]);
        m.write();

        // 3. Negative controls: live loop header and degenerate dead phi cycle.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let (head, pre, dead_cyc, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iv = k.m.phi(head, i32t);
        let next = k.m.bin(head, Bin::Add, iv, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, pre));
        k.m.set_phi(iv, vec![(k0, k.b), (next, head)]);
        k.m.call(pre, k.writes, vec![next, k0]);
        k.m.terminate(pre, Term::Br(dead_cyc));
        let ca = k.m.phi(dead_cyc, i32t);
        let cb = k.m.phi(dead_cyc, i32t);
        k.m.set_phi(ca, vec![(cb, pre)]);
        k.m.set_phi(cb, vec![(ca, pre)]);
        k.m.call(dead_cyc, k.writes, vec![next, k1]);
        k.m.terminate(dead_cyc, Term::Br(exit));
        k.m.terminate(exit, Term::Ret);
        // Without DEAD first, dead phi cycle prevents merging `dead_cyc` into `pre`.
        k.m.optimise(FOLD);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Br(t)) if t == dead_cyc));
        assert!(!k.m.blocks[dead_cyc].phis.is_empty());
        k.m.write();
        // With FULL passes, `drop_dead_insts` clears the dead cycle and coalesces cleanly.
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, pre), [[next, k0], [next, k1]]);
        k.m.write();
    }

    #[test]
    fn retype_float_phis_eliminates_loop_bitcasts_preserves_bits_and_validates() {
        // 1. Unit IR: i32 PHI carrying Bitcast(f32 -> i32), -0.0, and qNaN retypes to f32.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_nzero, k_nan) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x8000_0000),
            k.m.i32(0x7fc0_0001),
        );
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let pick_nan = k.m.cmp(k.b, pred::EQ, init_bits, k0);
        let br_nan = k.m.new_block();
        let br_nzero = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(pick_nan, br_nan, br_nzero));
        k.m.terminate(br_nan, Term::Br(head));
        k.m.terminate(br_nzero, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let f_phi = k.m.phi(head, i32t);
        let f_val = k.m.cast(head, Cast::Bitcast, f_phi, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let f_next = k.m.bin(head, Bin::Add, f_val, one_f);
        let f_next_i = k.m.cast(head, Cast::Bitcast, f_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_nan), (k0, br_nzero), (next_idx, head)]);
        k.m.set_phi(
            f_phi,
            vec![(k_nan, br_nan), (k_nzero, br_nzero), (f_next_i, head)],
        );

        let f_exit = k.m.cast(exit, Cast::Bitcast, f_phi, f32t);
        let f_exit_scaled = k.m.bin(exit, Bin::Add, f_exit, one_f);
        let f_exit_int = k.m.cast(exit, Cast::FpToSi, f_exit_scaled, i32t);
        let out_mix = k.m.bin(exit, Bin::Add, f_exit_int, idx);
        k.m.call(exit, k.writes, vec![k0, out_mix]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(idx_id) = idx else { unreachable!() };
        let V::Inst(f_phi_id) = f_phi else { unreachable!() };
        assert_eq!(k.m.insts[idx_id as usize].ty, i32t, "integer induction phi stays i32");
        assert_eq!(k.m.insts[f_phi_id as usize].ty, f32t, "float loop phi must retype to f32");
        let Op::Phi(inc) = &k.m.insts[f_phi_id as usize].op else {
            panic!()
        };
        let has_bits = |bits: u32| {
            inc.iter().any(|&(v, _)| match v {
                V::Const(c) => matches!(k.m.consts[c as usize].1, Const::Float(b) if b == bits),
                _ => false,
            })
        };
        assert!(has_bits(0x7fc0_0001), "NaN payload bit pattern must be preserved");
        assert!(has_bits(0x8000_0000), "-0.0 bit pattern must be preserved");
        assert!(inc.iter().any(|&(v, _)| v == f_next), "backedge must take f_next directly");

        // 2. Real Shader container validated by dxil.dll.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 1;
        let ud = s.user_data_handle();
        let (e, si32, sf32) = (s.entry, s.t.i32, s.t.f32);
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.f32", vec![sf32; 4]);
        let (sk0, sk1, sk4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let seed_cb = s.op(e, "cbufferLoadLegacy.f32", Attr::ReadOnly, cbuf_ret, 59, &[ud, sk0]);
        let seed_f = s.m.extract(e, seed_cb, 0);
        let seed_f_i = s.m.cast(e, Cast::Bitcast, seed_f, si32);
        let head_b = s.m.new_block();
        let exit_b = s.m.new_block();
        s.m.terminate(e, Term::Br(head_b));
        let i_phi = s.m.phi(head_b, si32);
        let acc_i_phi = s.m.phi(head_b, si32);
        let acc_f = s.m.cast(head_b, Cast::Bitcast, acc_i_phi, sf32);
        let half_f = s.m.f32(0.5f32.to_bits());
        let acc_next_f = s.m.bin(head_b, Bin::Add, acc_f, half_f);
        let acc_next_i = s.m.cast(head_b, Cast::Bitcast, acc_next_f, si32);
        let i_next = s.m.bin(head_b, Bin::Add, i_phi, sk1);
        let cont = s.m.cmp(head_b, pred::IULT, i_next, sk4);
        s.m.terminate(head_b, Term::CondBr(cont, head_b, exit_b));
        s.m.set_phi(i_phi, vec![(sk0, e), (i_next, head_b)]);
        s.m.set_phi(acc_i_phi, vec![(seed_f_i, e), (acc_next_i, head_b)]);
        let final_f = s.m.cast(exit_b, Cast::Bitcast, acc_i_phi, sf32);
        let uav = s.heap_handle(exit_b, sk0, false, false, (11 | 0x1000, 0));
        let undef_f = s.m.undef(sf32);
        let undef = s.m.undef(si32);
        let mask1 = s.m.i8(1);
        s.op(
            exit_b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, sk0, undef, final_f, undef_f, undef_f, undef_f, mask1, sk4],
        );
        s.m.terminate(exit_b, Term::Ret);

        let V::Inst(acc_phi_id) = acc_i_phi else { unreachable!() };
        s.m.optimise(ALL);
        assert_eq!(s.m.insts[acc_phi_id as usize].ty, sf32);
        let mut dxil = s.finish();
        #[cfg(windows)]
        if let Ok(mut v) = crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut dxil).unwrap();
        }
    }

    #[test]
    fn retype_float_phis_rejects_signaling_nan_bits() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_snan, k_inf) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x7f80_0001),
            k.m.i32(0x7f80_0000),
        );
        let sel_in = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::EQ, sel_in, k0);
        let (br_a, br_b, head, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(k.b, Term::CondBr(cond, br_a, br_b));
        k.m.terminate(br_a, Term::Br(head));
        k.m.terminate(br_b, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let snan_phi = k.m.phi(head, i32t);
        let inf_phi = k.m.phi(head, i32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let snan_f = k.m.cast(head, Cast::Bitcast, snan_phi, f32t);
        let snan_next = k.m.bin(head, Bin::Add, snan_f, one_f);
        let snan_next_i = k.m.cast(head, Cast::Bitcast, snan_next, i32t);
        let inf_f = k.m.cast(head, Cast::Bitcast, inf_phi, f32t);
        let inf_next = k.m.bin(head, Bin::Add, inf_f, one_f);
        let inf_next_i = k.m.cast(head, Cast::Bitcast, inf_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_a), (k0, br_b), (next_idx, head)]);
        k.m.set_phi(
            snan_phi,
            vec![(k_snan, br_a), (k_inf, br_b), (snan_next_i, head)],
        );
        k.m.set_phi(
            inf_phi,
            vec![(k_inf, br_a), (k_inf, br_b), (inf_next_i, head)],
        );

        let snan_out = k.m.cast(exit, Cast::Bitcast, snan_phi, f32t);
        let inf_out = k.m.cast(exit, Cast::Bitcast, inf_phi, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, snan_out, inf_out);
        let sum_i = k.m.cast(exit, Cast::FpToUi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(snan_id) = snan_phi else { unreachable!() };
        let V::Inst(inf_id) = inf_phi else { unreachable!() };
        assert_eq!(k.m.insts[snan_id as usize].ty, i32t, "sNaN incoming phi must remain i32");
        assert_eq!(k.m.insts[inf_id as usize].ty, f32t, "Inf incoming phi may retype to f32");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_prunes_candidates_feeding_unretyped_cyclic_i32_phi() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_f = k.m.cast(k.b, Cast::Bitcast, init_bits, f32t);
        let init_i = k.m.cast(k.b, Cast::Bitcast, init_f, i32t);

        let loop1 = k.m.new_block();
        let loop2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(loop1));

        let idx = k.m.phi(loop1, i32t);
        let p = k.m.phi(loop1, i32t);
        let s = k.m.phi(loop1, i32t);
        let p_f = k.m.cast(loop1, Cast::Bitcast, p, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let p_next_f = k.m.bin(loop1, Bin::Add, p_f, one_f);
        let p_next_i = k.m.cast(loop1, Cast::Bitcast, p_next_f, i32t);
        let next_idx = k.m.bin(loop1, Bin::Add, idx, k1);
        let more1 = k.m.cmp(loop1, pred::IULT, next_idx, k1);
        k.m.terminate(loop1, Term::CondBr(more1, loop1, loop2));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, loop1)]);
        k.m.set_phi(p, vec![(init_i, k.b), (p_next_i, loop1)]);
        k.m.set_phi(s, vec![(init_i, k.b), (p, loop1)]);

        // Cyclic `i32` consumer PHI `q` never reaches a bitcast user, so it stays `i32`.
        // `p` feeds `q`, and `s` consumes `p`; both must be pruned so no dangling `f32`
        // edge enters `q` and no unresolved `s` input remains.
        let q = k.m.phi(loop2, i32t);
        let more2 = k.m.cmp(loop2, pred::IULT, init_bits, k1);
        k.m.set_phi(q, vec![(p, loop1), (q, loop2)]);
        k.m.terminate(loop2, Term::CondBr(more2, loop2, exit));

        let p_out = k.m.cast(exit, Cast::Bitcast, p, f32t);
        let s_out = k.m.cast(exit, Cast::Bitcast, s, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, p_out, s_out);
        let sum_i = k.m.cast(exit, Cast::FpToSi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(!k.m.retype_float_phis());
        for phi_v in [p, s, q] {
            let V::Inst(id) = phi_v else { unreachable!() };
            let phi_ty = k.m.insts[id as usize].ty;
            assert_eq!(phi_ty, i32t, "PHI {id} must stay i32");
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            for &(v, _) in inc {
                assert_eq!(
                    k.m.type_of(v),
                    phi_ty,
                    "PHI {id} incoming {v:?} must match PHI type"
                );
            }
        }
        k.m.write();
    }
}

#[cfg(test)]
mod legacy_mul_fold_tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn emit_legacy_mul(s: &mut Shader, b: usize, a: V, b_val: V) -> V {
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, a, b_val);
        let az = s.m.cmp(b, pred::OEQ, a, zero);
        let bz = s.m.cmp(b, pred::OEQ, b_val, zero);
        let z = s.m.bin(b, Bin::Or, az, bz);
        s.m.select(b, z, zero, m)
    }

    fn emit_legacy_mul_fmin(s: &mut Shader, b: usize, a: V, b_val: V) -> V {
        let f32t = s.t.f32;
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, a, b_val);
        let fa = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[a]);
        let fb = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[b_val]);
        let mn = s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[fa, fb]);
        let z = s.m.cmp(b, pred::OEQ, mn, zero);
        s.m.select(b, z, zero, m)
    }

    fn count_selects(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    fn sink_f32(s: &mut Shader, b: usize, val: V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let h = s.root_uav_handle(1);
        let bits = s.m.cast(b, Cast::Bitcast, val, i32t);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(1);
        let four = s.m.i32(4);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h, zero, undef, bits, undef, undef, undef, mask, four],
        );
    }

    fn load_two_u32s(s: &mut Shader, b: usize) -> (V, V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let h = s.root_srv_handle(0);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(3);
        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let r = s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_i32,
            139,
            &[h, zero, undef, mask, four],
        );
        (s.m.extract(b, r, 0), s.m.extract(b, r, 1))
    }

    #[test]
    fn bit_exact_oracle_under_ftz0_and_ftz1() {
        let flush = |bits: u32, ftz: bool| -> u32 {
            if ftz && (bits & 0x7f80_0000) == 0 && (bits & 0x007f_ffff) != 0 {
                bits & 0x8000_0000
            } else {
                bits
            }
        };
        let eval_mul = |a_bits: u32, b_bits: u32, ftz: bool| -> u32 {
            let a = f32::from_bits(flush(a_bits, ftz));
            let b = f32::from_bits(flush(b_bits, ftz));
            flush((a * b).to_bits(), ftz)
        };
        let eval_mleg = |a_bits: u32, b_bits: u32, single: bool, ftz: bool| -> u32 {
            let a = f32::from_bits(flush(a_bits, ftz));
            let b = f32::from_bits(flush(b_bits, ftz));
            let zero = if single { a == 0.0 } else { a == 0.0 || b == 0.0 };
            if zero { 0u32 } else { eval_mul(a_bits, b_bits, ftz) }
        };
        let sample_bits: &[u32] = &[
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // +min subnormal
            0x8000_0001, // -min subnormal
            0x007f_ffff, // +max subnormal
            0x807f_ffff, // -max subnormal
            0x0080_0000, // +MIN_POSITIVE
            0x8080_0000, // -MIN_POSITIVE
            0x3f00_0000, // +0.5
            0xbf00_0000, // -0.5
            0x3f80_0000, // +1.0
            0xbf80_0000, // -1.0
            0x4000_0000, // +2.0
            0x7f7f_ffff, // +MAX
            0xff7f_ffff, // -MAX
            0x7f80_0000, // +Inf
            0xff80_0000, // -Inf
            0x7fc0_0000, // qNaN
            0x7f80_0001, // sNaN
        ];
        let is_nonneg_finite = |bits: u32| (bits >> 31) == 0 && (bits & 0x7f80_0000) < 0x7f80_0000;
        let is_pos_normal = |bits: u32| (0x0080_0000..0x7f80_0000).contains(&bits);
        let is_nonneg_or_nan = |bits: u32| {
            let f = f32::from_bits(bits);
            f.is_nan() || (bits >> 31) == 0
        };

        for ftz in [false, true] {
            for &a in sample_bits {
                // Rule 0: squaring (`a == b`), both single and two-factor guard.
                for single in [false, true] {
                    assert_eq!(
                        eval_mleg(a, a, single, ftz),
                        eval_mul(a, a, ftz),
                        "square a={a:#010x} single={single} ftz={ftz}"
                    );
                }
                for &b in sample_bits {
                    // Rule 1: both finite and nonneg_zero.
                    if is_nonneg_finite(a) && is_nonneg_finite(b) {
                        assert_eq!(
                            eval_mleg(a, b, false, ftz),
                            eval_mul(a, b, ftz),
                            "both_nonneg_finite a={a:#010x} b={b:#010x} ftz={ftz}"
                        );
                    }
                    // Rule 2: one strictly positive normal constant, other nonneg_zero (may be +Inf/NaN).
                    if is_pos_normal(a) && is_nonneg_or_nan(b) {
                        assert_eq!(
                            eval_mleg(a, b, false, ftz),
                            eval_mul(a, b, ftz),
                            "pos_const_nonneg a={a:#010x} b={b:#010x} ftz={ftz}"
                        );
                    }
                    // Rule 3: single-factor guard on `a` (nonneg_zero, may be +Inf/NaN) and `b` finite nonneg_zero.
                    if is_nonneg_or_nan(a) && is_nonneg_finite(b) {
                        assert_eq!(
                            eval_mleg(a, b, true, ftz),
                            eval_mul(a, b, ftz),
                            "single_guard a={a:#010x} b={b:#010x} ftz={ftz}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn folds_all_bit_exact_positive_cases() {
        let run_case = |kind: u8| -> usize {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
            let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
            let half = s.m.f32(0.5f32.to_bits());
            let one = s.m.f32(1.0f32.to_bits());
            let two = s.m.f32(2.0f32.to_bits());

            let out = match kind {
                // 0: saturate(x) * saturate(y)
                0 => emit_legacy_mul(&mut s, b, sat_x, sat_y),
                // 1: (1.0 - saturate(x)) * saturate(y)
                1 => {
                    let inv = s.m.bin(b, Bin::Sub, one, sat_x);
                    emit_legacy_mul(&mut s, b, inv, sat_y)
                }
                // 2: FAbs(x) * 0.5 (single-factor guard after const-fold of 0.5 == 0.0)
                2 => emit_legacy_mul(&mut s, b, abs_x, half),
                // 3: UiToFp(u32) * 2.0
                3 => {
                    let u = s.m.cast(b, Cast::UiToFp, xi, f32t);
                    emit_legacy_mul(&mut s, b, u, two)
                }
                // 4: Sqrt(FAbs(x)) * 0.5
                4 => {
                    let sq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 24, &[abs_x]);
                    emit_legacy_mul(&mut s, b, sq, half)
                }
                // 5: Exp(saturate(x)) * saturate(y)
                5 => {
                    let ex = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[sat_x]);
                    emit_legacy_mul(&mut s, b, ex, sat_y)
                }
                // 6: FMax(x, 0.001) * 0.5
                6 => {
                    let eps = s.m.f32(0.001f32.to_bits());
                    let mx = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, eps]);
                    emit_legacy_mul(&mut s, b, mx, half)
                }
                // 7: (x * x) * 2.0
                7 => {
                    let sq = s.m.bin(b, Bin::Mul, xf, xf);
                    emit_legacy_mul(&mut s, b, sq, two)
                }
                // 8: (saturate(x) / 255.0) * saturate(y)
                8 => {
                    let k255 = s.m.f32(255.0f32.to_bits());
                    let q = s.m.bin(b, Bin::UDiv, sat_x, k255);
                    emit_legacy_mul(&mut s, b, q, sat_y)
                }
                // 9: squaring `mleg(xf, xf)` (e.g. equal factors after CSE)
                9 => emit_legacy_mul(&mut s, b, xf, xf),
                // 10: Rsqrt(FAbs(x)) * 0.5 (unbounded nonneg_zero with positive normal const)
                _ => {
                    let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[abs_x]);
                    emit_legacy_mul(&mut s, b, rsq, half)
                }
            };
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            count_selects(&s.m)
        };

        for kind in 0..=10u8 {
            assert_eq!(run_case(kind), 0, "positive case {kind} must fold away select");
        }
    }

    #[test]
    fn refuses_all_unsafe_neg_zero_subnormal_inf_nan_traps() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                crate::emit::TEST_LEGACY_MUL.set(None);
            }
        }
        crate::emit::TEST_LEGACY_MUL.set(Some(crate::emit::LegacyMul::Exact));
        let _reset = Reset;
        let run_trap = |trap: u8| -> usize {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
            let half = s.m.f32(0.5f32.to_bits());
            let neg_half = s.m.f32((-0.5f32).to_bits());
            let zero = s.m.f32(0);

            let out = match trap {
                // 0: FMax(x, +0.0) can preserve -0.0 under IEEE-754-2008 maxNum
                0 => {
                    let mx = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, zero]);
                    emit_legacy_mul(&mut s, b, mx, half)
                }
                // 1: SiToFp can be negative -> (-1.0) * (+0.0) = -0.0
                1 => {
                    let si = s.m.cast(b, Cast::SiToFp, xi, f32t);
                    emit_legacy_mul(&mut s, b, si, sat_x)
                }
                // 2: negative constant factor (-0.5) * (+0.0) = -0.0
                2 => emit_legacy_mul(&mut s, b, sat_x, neg_half),
                // 3: dynamic value capped by a positive subnormal can be +0.0/subnormal -> (+0.0) * (+Inf) = NaN
                3 => {
                    let sub = s.m.f32(0x0000_0001);
                    let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[yf]);
                    let small = s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[sat_y, sub]);
                    emit_legacy_mul(&mut s, b, abs_x, small)
                }
                // 4: Sqrt(unknown) can return -0.0 for x = -0.0
                4 => {
                    let sq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 24, &[xf]);
                    emit_legacy_mul(&mut s, b, sq, half)
                }
                // 5: Rsqrt(unknown) can return -Inf for x = -0.0
                5 => {
                    let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[xf]);
                    emit_legacy_mul(&mut s, b, rsq, half)
                }
                // 6: Exp(unknown) can be +Inf -> (+Inf) * (+0.0) = NaN
                6 => {
                    let ex = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[xf]);
                    emit_legacy_mul(&mut s, b, ex, sat_x)
                }
                // 7: FDiv by tiny normal constant (1e-35) can overflow UiToFp to +Inf
                7 => {
                    let ui = s.m.cast(b, Cast::UiToFp, xi, f32t);
                    let tiny = s.m.f32(1e-35f32.to_bits());
                    let q = s.m.bin(b, Bin::UDiv, ui, tiny);
                    emit_legacy_mul(&mut s, b, q, sat_x)
                }
                // 8: FDiv sat_x / f32::MIN_POSITIVE hits bound 0 - (-126) = 126 (must stay unbounded)
                8 => {
                    let min_pos = s.m.f32(f32::MIN_POSITIVE.to_bits());
                    let q = s.m.bin(b, Bin::UDiv, sat_x, min_pos);
                    emit_legacy_mul(&mut s, b, q, sat_x)
                }
                // 9: FAbs(x) * saturate(y): FAbs(x) can be +Inf, and +Inf * +0.0 = NaN
                9 => emit_legacy_mul(&mut s, b, abs_x, sat_x),
                // 10: arbitrary unknown floats
                10 => emit_legacy_mul(&mut s, b, xf, yf),
                // 11: Round(unknown) can return -0.0 for x = -0.1
                11 => {
                    let rn = s.op(b, "unary.f32", Attr::ReadNone, f32t, 26, &[xf]);
                    emit_legacy_mul(&mut s, b, rn, half)
                }
                // 12: Frc(unknown) can be NaN for x = ±Inf
                _ => {
                    let fr = s.op(b, "unary.f32", Attr::ReadNone, f32t, 22, &[xf]);
                    emit_legacy_mul(&mut s, b, fr, sat_x)
                }
            };
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            count_selects(&s.m)
        };

        for trap in 0..=12u8 {
            assert_eq!(run_trap(trap), 1, "unsafe trap {trap} MUST NOT fold");
        }

        // Direct two-factor check: positive subnormal constant is NOT treated as
        // `is_pos_normal_f32_const`, so `mleg(FAbs(x), +min_subnormal)` must not fold.
        let mut s = Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let (xi, _) = load_two_u32s(&mut s, b);
        let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
        let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
        let sub = s.m.f32(0x0000_0001);
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, abs_x, sub);
        let az = s.m.cmp(b, pred::OEQ, abs_x, zero);
        let bz = s.m.cmp(b, pred::OEQ, sub, zero);
        let z = s.m.bin(b, Bin::Or, az, bz);
        assert_eq!(s.m.fold_legacy_mul_select(z, zero, m, None), None);

        // `FMin(FAbs(a), FAbs(b)) == 0.0` guard must NOT fold even for non-negative
        // finite factors (DXIL allows FMin to flush subnormals such as 0x0000_0001
        // while fmul(0x0000_0001, f32::MAX) may stay non-zero).
        let mut s_fmin = Shader::new(false);
        let bf = s_fmin.entry;
        let f32t = s_fmin.t.f32;
        let (xi, yi) = load_two_u32s(&mut s_fmin, bf);
        let xf = s_fmin.m.cast(bf, Cast::Bitcast, xi, f32t);
        let yf = s_fmin.m.cast(bf, Cast::Bitcast, yi, f32t);
        let sat_x = s_fmin.op(bf, "saturate.f32", Attr::ReadNone, f32t, 7, &[xf]);
        let sat_y = s_fmin.op(bf, "saturate.f32", Attr::ReadNone, f32t, 7, &[yf]);
        let out_fmin = emit_legacy_mul_fmin(&mut s_fmin, bf, sat_x, sat_y);
        sink_f32(&mut s_fmin, bf, out_fmin);
        let min_sub = s_fmin.m.f32(0x0000_0001);
        let fmax = s_fmin.m.f32(f32::MAX.to_bits());
        let out_sub = emit_legacy_mul_fmin(&mut s_fmin, bf, min_sub, fmax);
        sink_f32(&mut s_fmin, bf, out_sub);
        s_fmin.m.terminate(bf, Term::Ret);
        s_fmin.m.optimise(FOLD | DEAD);
        assert_eq!(
            count_selects(&s_fmin.m),
            2,
            "FMin(FAbs(a), FAbs(b)) == 0 guard must keep select (including 0x0000_0001 * f32::MAX)"
        );
    }

    #[test]
    fn safe_legacy_mul_folds_finite_and_preserves_nonfinite_chains() {
        let prev = crate::emit::TEST_LEGACY_MUL.replace(Some(crate::emit::LegacyMul::Safe));
        struct Restore(Option<crate::emit::LegacyMul>);
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::emit::TEST_LEGACY_MUL.set(self.0);
            }
        }
        let _restore = Restore(prev);
        let run = |kind: u8| -> usize {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let out = match kind {
                // Finite input multiply -> folds in Safe mode.
                0 => emit_legacy_mul(&mut s, b, xf, yf),
                // Rsqrt chain (normalize(0) = 0 * +Inf) -> MUST stay guarded.
                1 => {
                    let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[xf]);
                    emit_legacy_mul(&mut s, b, rsq, yf)
                }
                // FDiv chain -> MUST stay guarded.
                2 => {
                    let q = s.m.bin(b, Bin::UDiv, xf, yf);
                    emit_legacy_mul(&mut s, b, q, yf)
                }
                // Log chain -> MUST stay guarded.
                3 => {
                    let lg = s.op(b, "unary.f32", Attr::ReadNone, f32t, 23, &[xf]);
                    emit_legacy_mul(&mut s, b, lg, yf)
                }
                // Saturate clears non-finite taint -> folds safely.
                _ => {
                    let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[xf]);
                    let sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[rsq]);
                    emit_legacy_mul(&mut s, b, sat, yf)
                }
            };
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            count_selects(&s.m)
        };
        assert_eq!(run(0), 0, "finite inputs fold in Safe mode");
        assert_eq!(run(1), 1, "Rsqrt chain keeps zero-guard in Safe mode");
        assert_eq!(run(2), 1, "FDiv chain keeps zero-guard in Safe mode");
        assert_eq!(run(3), 1, "Log chain keeps zero-guard in Safe mode");
        assert_eq!(run(4), 0, "Saturate clears non-finite taint in Safe mode");
    }

    #[test]
    fn safe_legacy_mul_bounded_fdiv_exp_pow_and_single_const() {
        let prev = crate::emit::TEST_LEGACY_MUL.replace(Some(crate::emit::LegacyMul::Safe));
        struct Restore(Option<crate::emit::LegacyMul>);
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::emit::TEST_LEGACY_MUL.set(self.0);
            }
        }
        let _restore = Restore(prev);
        let run = |kind: u8| -> usize {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let one = s.m.f32(1.0f32.to_bits());
            let eps = s.m.f32(1e-4f32.to_bits());
            let neg_ln2 = s.m.f32((-1.442695f32).to_bits());
            let out = match kind {
                // 0: single-factor guard with finite constant `select(rsq == 0, +0, rsq * 2.0)` -> folds!
                0 => {
                    let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[xf]);
                    let k2 = s.m.f32(2.0f32.to_bits());
                    emit_legacy_mul(&mut s, b, rsq, k2)
                }
                // 1: fdiv(1.0, FMax(1e-4, xf)) -> finite, downstream mul folds!
                1 => {
                    let denom = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[eps, xf]);
                    let q = s.m.bin(b, Bin::UDiv, one, denom);
                    emit_legacy_mul(&mut s, b, q, yf)
                }
                // 2: fdiv(1.0, FAbs(xf) + 1e-4) -> finite, downstream mul folds!
                2 => {
                    let ax = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
                    let denom = s.m.bin(b, Bin::Add, ax, eps);
                    let q = s.m.bin(b, Bin::UDiv, one, denom);
                    emit_legacy_mul(&mut s, b, q, yf)
                }
                // 3: Exp(-1.442695 * (xf * xf)) -> finite in [0, 1], downstream mul folds!
                3 => {
                    let sq = s.m.bin(b, Bin::Mul, xf, xf);
                    let arg = s.m.bin(b, Bin::Mul, neg_ln2, sq);
                    let e = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[arg]);
                    emit_legacy_mul(&mut s, b, e, yf)
                }
                // 4: pow(saturate(xf), FAbs(yf)) = Exp(mul_legacy(Log(sat), FAbs(yf))) ->
                //    inner pow guard stays (1 select for pow(0,0)), outer mul with xf folds!
                4 => {
                    let sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
                    let lg = s.op(b, "unary.f32", Attr::ReadNone, f32t, 23, &[sat]);
                    let p = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[yf]);
                    let prod = emit_legacy_mul(&mut s, b, lg, p);
                    let pw = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[prod]);
                    emit_legacy_mul(&mut s, b, pw, xf)
                }
                // 5: Log(FMax(1e-4, xf)) -> finite, downstream mul folds!
                5 => {
                    let pos = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[eps, xf]);
                    let lg = s.op(b, "unary.f32", Attr::ReadNone, f32t, 23, &[pos]);
                    emit_legacy_mul(&mut s, b, lg, yf)
                }
                // 6: Rsqrt(xf*xf + 1e-4) -> finite, downstream mul folds!
                6 => {
                    let denom = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[xf, xf, eps]);
                    let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[denom]);
                    emit_legacy_mul(&mut s, b, rsq, yf)
                }
                // 7 (HAZARD): Exp(xf) with unbounded positive xf -> MUST stay guarded!
                7 => {
                    let e = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[xf]);
                    emit_legacy_mul(&mut s, b, e, yf)
                }
                // 8 (HAZARD): fdiv(1.0, xf + 1e-4) where xf may be negative -> MUST stay guarded!
                8 => {
                    let denom = s.m.bin(b, Bin::Add, xf, eps);
                    let q = s.m.bin(b, Bin::UDiv, one, denom);
                    emit_legacy_mul(&mut s, b, q, yf)
                }
                // 9 (HAZARD): Exp(mul_legacy(Log(xf), FAbs(yf))) where xf may be < 0 -> MUST keep BOTH guards!
                _ => {
                    let lg = s.op(b, "unary.f32", Attr::ReadNone, f32t, 23, &[xf]);
                    let p = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[yf]);
                    let prod = emit_legacy_mul(&mut s, b, lg, p);
                    let pw = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[prod]);
                    emit_legacy_mul(&mut s, b, pw, xf)
                }
            };
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            count_selects(&s.m)
        };
        assert_eq!(run(0), 0, "single-factor const guard folds");
        assert_eq!(run(1), 0, "fdiv by FMax(eps, x) is finite");
        assert_eq!(run(2), 0, "fdiv by nonneg + eps is finite");
        assert_eq!(run(3), 0, "Exp(neg_const * sq) is finite");
        assert_eq!(run(4), 1, "pow(sat, nonneg) keeps pow(0,0) guard but clears outer taint");
        assert_eq!(run(5), 0, "Log(FMax(eps, x)) is finite");
        assert_eq!(run(6), 0, "Rsqrt(x*x + eps) is finite");
        assert_eq!(run(7), 1, "Exp(unbounded) must keep guard");
        assert_eq!(run(8), 1, "fdiv(1, signed + eps) must keep guard");
        assert_eq!(run(9), 2, "pow(signed, nonneg) may produce NaN and must keep outer guard");
    }

    #[test]
    fn narrow_barriers_downgrades_only_when_no_uav_write_reaches() {
        let barrier_modes = |m: &Module| -> Vec<u64> {
            let mut out = Vec::new();
            for blk in &m.blocks {
                for &i in &blk.body {
                    if let Op::Call(f, args) = &m.insts[i as usize].op
                        && m.funcs[*f as usize].name == "dx.op.barrier"
                        && let Some((_, mode)) = m.int_k(args[1])
                    {
                        out.push(mode);
                    }
                }
            }
            out
        };

        // Case 1: barrier(11) BEFORE any UAV store -> narrows to barrier(9).
        let mut s = Shader::new(false);
        let b = s.entry;
        let m11 = s.m.i32(11);
        let voidt = s.t.void;
        s.op(b, "barrier", Attr::NoDuplicate, voidt, 80, &[m11]);
        let z = s.m.f32(0);
        sink_f32(&mut s, b, z);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD);
        assert_eq!(barrier_modes(&s.m), vec![9]);

        // Case 2: UAV store BEFORE barrier(11) -> MUST stay barrier(11).
        let mut s2 = Shader::new(false);
        let b2 = s2.entry;
        let z2 = s2.m.f32(0);
        sink_f32(&mut s2, b2, z2);
        let m11 = s2.m.i32(11);
        let voidt2 = s2.t.void;
        s2.op(b2, "barrier", Attr::NoDuplicate, voidt2, 80, &[m11]);
        s2.m.terminate(b2, Term::Ret);
        s2.m.optimise(FOLD | DEAD);
        assert_eq!(barrier_modes(&s2.m), vec![11]);
    }

    #[test]
    fn packed_half_unpack_and_known_u32_max_fold_exact() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let (x, y) = load_two_u32s(&mut s, b);
        let m16 = s.m.i32(0xffff);
        let k16 = s.m.i32(16);
        let lo = s.m.bin(b, Bin::And, x, m16);
        let hi = s.m.bin(b, Bin::And, y, m16);
        let hi_s = s.m.bin(b, Bin::Shl, hi, k16);
        let packed = s.m.bin(b, Bin::Or, lo, hi_s);
        // Unpack lo and hi back out, plus redundant `& 0xffff` and dead `UMin(lo, 0xffff)`:
        let lo_back = s.m.bin(b, Bin::And, packed, m16);
        let hi_raw = s.m.bin(b, Bin::LShr, packed, k16);
        let hi_back = s.m.bin(b, Bin::And, hi_raw, m16);
        let clamped = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[lo_back, m16]);
        let sum = s.m.bin(b, Bin::Add, clamped, hi_back);
        let fsum = s.m.cast(b, Cast::Bitcast, sum, s.t.f32);
        sink_f32(&mut s, b, fsum);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD);

        // `shl`, `or`, `lshr`, and `UMin` must ALL be eliminated; only the 2 initial `& 0xffff` remain.
        let mut saw_pack_or_umin = false;
        for blk in &s.m.blocks {
            for &i in &blk.body {
                match &s.m.insts[i as usize].op {
                    Op::Bin(Bin::Or | Bin::Shl | Bin::LShr, _, _) => saw_pack_or_umin = true,
                    Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.binary.i32" => {
                        saw_pack_or_umin = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(!saw_pack_or_umin, "packed half round-trip and dead UMin should fold completely");
    }

    #[test]
    fn licm_hoists_invariant_pure_and_fixed_table_reads_but_not_writes_or_loop_carried() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let header = s.m.new_block();
        let exit = s.m.new_block();
        let i32t = s.t.i32;
        let (x, _) = load_two_u32s(&mut s, entry);
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let ten = s.m.i32(10);
        let four = s.m.i32(4);
        let handle_t252 = s.root_srv_handle(SLOT_TABLES);
        s.m.terminate(entry, Term::Br(header));

        let idx = s.m.phi(header, i32t);
        // Loop-invariant pure op + immutable t252 host-table read: MUST hoist to `entry`.
        let inv_off = s.m.bin(header, Bin::Shl, x, four);
        let iu = s.m.undef(i32t);
        let m1 = s.m.i8(1);
        let al = s.m.i32(4);
        let tbl_ld = s.op(
            header,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[handle_t252, inv_off, iu, m1, al],
        );
        let tbl_val = s.m.extract(header, tbl_ld, 0);
        // Loop-carried op + UAV store: MUST stay inside `header`.
        let next = s.m.bin(header, Bin::Add, idx, one);
        s.m.set_phi(idx, vec![(zero, entry), (next, header)]);
        sink_f32(&mut s, header, tbl_val);
        let cont = s.m.cmp(header, pred::IULT, next, ten);
        s.m.terminate(header, Term::CondBr(cont, header, exit));
        s.m.terminate(exit, Term::Ret);

        s.m.optimise(LICM | DEAD);

        let V::Inst(inv_id) = inv_off else { unreachable!() };
        let V::Inst(tbl_id) = tbl_ld else { unreachable!() };
        let V::Inst(next_id) = next else { unreachable!() };
        assert!(s.m.blocks[entry].body.contains(&inv_id), "invariant pure op must hoist to preheader");
        assert!(
            s.m.blocks[entry].body.contains(&tbl_id),
            "immutable t252 table read must hoist even when loop writes UAV"
        );
        assert!(s.m.blocks[header].body.contains(&next_id), "loop-carried add must stay in header");
    }

    #[test]
    fn licm_splits_preheader_for_guarded_loop_and_avoids_speculating_conditional_reads() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let header = s.m.new_block();
        let cond_blk = s.m.new_block();
        let latch = s.m.new_block();
        let exit = s.m.new_block();
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let (x, y) = load_two_u32s(&mut s, entry);
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let fzero = s.m.f32(0.0f32.to_bits());
        let handle_srv = s.root_srv_handle(0);
        let enter_cond = s.m.cmp(entry, pred::NE, x, zero);
        s.m.terminate(entry, Term::CondBr(enter_cond, header, exit));

        // Loop writes nothing inside the loop, but `exit` writes a UAV!
        let idx = s.m.phi(header, i32t);
        let acc = s.m.phi(header, f32t);
        let iu = s.m.undef(i32t);
        let m1 = s.m.i8(1);
        let al = s.m.i32(4);
        // Header-level invariant SRV read: safe to hoist into a split preheader (NOT `entry`).
        let hdr_ld = s.op(
            header,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[handle_srv, y, iu, m1, al],
        );
        let hdr_val = s.m.extract(header, hdr_ld, 0);
        let inner_cond = s.m.cmp(header, pred::NE, idx, zero);
        s.m.terminate(header, Term::CondBr(inner_cond, cond_blk, latch));

        // Conditional block SRV read: MUST NOT be speculated out of `cond_blk`.
        let off2 = s.m.bin(cond_blk, Bin::Add, y, al);
        let cond_ld = s.op(
            cond_blk,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[handle_srv, off2, iu, m1, al],
        );
        let cond_val = s.m.extract(cond_blk, cond_ld, 0);
        s.m.terminate(cond_blk, Term::Br(latch));

        let pick = s.m.phi(latch, f32t);
        s.m.set_phi(pick, vec![(hdr_val, header), (cond_val, cond_blk)]);
        let acc_next = s.m.bin(latch, Bin::Add, acc, pick);
        let next = s.m.bin(latch, Bin::Add, idx, one);
        let cont = s.m.cmp(latch, pred::IULT, next, x);
        s.m.terminate(latch, Term::CondBr(cont, header, exit));
        s.m.set_phi(idx, vec![(zero, entry), (next, latch)]);
        s.m.set_phi(acc, vec![(fzero, entry), (acc_next, latch)]);

        let out = s.m.phi(exit, f32t);
        s.m.set_phi(out, vec![(fzero, entry), (acc_next, latch)]);
        // UAV store AFTER the loop (shader writes memory, loop itself does not).
        sink_f32(&mut s, exit, out);
        s.m.terminate(exit, Term::Ret);

        let before_blocks = s.m.blocks.len();
        s.m.optimise(LICM | DEAD);

        // A dedicated preheader block must have been split on `entry -> header`.
        assert_eq!(s.m.blocks.len(), before_blocks + 1, "expected lazy preheader block");
        let ph = before_blocks;
        assert!(matches!(s.m.blocks[entry].term, Some(Term::CondBr(_, t, _)) if t == ph));
        assert!(matches!(s.m.blocks[ph].term, Some(Term::Br(t)) if t == header));

        let V::Inst(hdr_ld_id) = hdr_ld else { unreachable!() };
        let V::Inst(cond_ld_id) = cond_ld else { unreachable!() };
        assert!(
            s.m.blocks[ph].body.contains(&hdr_ld_id),
            "header invariant read in read-only loop must hoist to preheader"
        );
        assert!(
            !s.m.blocks[entry].body.contains(&hdr_ld_id),
            "hoisted load must NOT execute before entry guard"
        );
        assert!(
            s.m.blocks[cond_blk].body.contains(&cond_ld_id),
            "conditional non-table read inside loop must NOT be speculated"
        );
    }
}

/// [`FOLD`]: which values are one value in every lane of the host wave that
/// has them, where a wave operation reads them (see [`Module::wave_uniform`]).
struct Uniform<'a> {
    m: &'a Module,
    /// Per instruction: its block (`usize::MAX`: in none reached).
    block_of: Vec<usize>,
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
    /// Per loop: its blocks.
    loops: Vec<Vec<bool>>,
    /// Per loop: whether a lane's branch in it parts its lanes (they may
    /// then leave it in different rounds).
    parted: Vec<bool>,
    /// Per instruction: whether its result is one value.
    uni: Vec<bool>,
}

impl Uniform<'_> {
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        loop {
            if a == b {
                return true;
            }
            if b == 0 || self.idom[b] == usize::MAX {
                return false;
            }
            b = self.idom[b];
        }
    }

    /// Whether `v` is one value in the lanes that read it in block `at`: and
    /// was not made in a loop whose lanes may leave it in different rounds,
    /// outside that loop.
    fn is_u(&self, v: V, at: usize) -> bool {
        let V::Inst(i) = v else { return true };
        let b = self.block_of[i as usize];
        self.uni[i as usize]
            && !(self.loops.iter().zip(&self.parted)).any(|(l, &p)| p && l[b] && !l[at])
    }

    /// The two sides of block `x`'s branch, if it parts the lanes.
    fn lane_branch(&self, x: usize) -> Option<(usize, usize)> {
        match self.m.blocks[x].term {
            Some(Term::CondBr(c, t, f)) if t != f && !self.is_u(c, x) => Some((t, f)),
            _ => None,
        }
    }

    /// Whether instruction `i` gives one value, its operands as [`Self::uni`]
    /// says.
    fn op(&self, i: u32) -> bool {
        let at = self.block_of[i as usize];
        let u = |v: V| self.is_u(v, at);
        match &self.m.insts[i as usize].op {
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) => u(*a) && u(*b),
            Op::Cast(_, v) | Op::Extract(v, _) => u(*v),
            // Either side where they are one value: the first lane's read of
            // the other (a helper lane taking its own, `helper_reads_own`).
            Op::Select(c, t, f) => {
                u(*t)
                    && u(*f)
                    && (u(*c)
                        || self.m.first_lane_of(*t) == Some(*f)
                        || self.m.first_lane_of(*f) == Some(*t))
            }
            Op::Phi(incoming) => self.join(at, incoming),
            Op::Call(f, args) => {
                let name = self.m.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                let arg = |n: usize| args.get(n).is_some_and(|&a| u(a));
                if [
                    "groupId.",
                    "waveReadLaneFirst.",
                    "waveActiveAllEqual.",
                    "waveActiveOp.",
                    "waveActiveBit.",
                ]
                .iter()
                .any(|p| name.starts_with(p))
                    || matches!(
                        name,
                        "waveAnyTrue" | "waveAllTrue" | "waveActiveBallot"
                    )
                {
                    true
                } else if name == "createHandleFromBinding" {
                    // Its binding and its index in that binding's range,
                    // which a lane may choose for itself.
                    arg(1) && arg(2)
                } else if name.starts_with("cbufferLoadLegacy.") {
                    arg(1) && arg(2)
                } else if name == "createHandleFromHeap" || name == "annotateHandle" {
                    arg(1)
                } else if name.starts_with("waveReadLaneAt.") {
                    arg(2)
                } else if name.starts_with("rawBufferLoad.") {
                    // Of a raw buffer read-only through this view; the
                    // second offset is unused.
                    self.m.read_only_raw(args.get(1).copied()) && arg(1) && arg(2)
                } else if [
                    "unary.",
                    "unaryBits.",
                    "binary.",
                    "tertiary.",
                    "isSpecialFloat.",
                    "dot",
                ]
                .iter()
                .any(|p| name.starts_with(p))
                {
                    args.iter().all(|&a| u(a))
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// Whether a join in block `b` of `incoming` gives one value: each of
    /// them at the end of its block, and every lane at the join came by
    /// the same edge (no lane's branch since the block above `b`, or since
    /// a loop's start for the edge that goes round it, parts the lanes
    /// before they meet again short of the edge).
    fn join(&self, b: usize, incoming: &[(V, usize)]) -> bool {
        if b == 0
            || !incoming
                .iter()
                .all(|&(v, p)| self.idom[p] != usize::MAX && self.is_u(v, p))
        {
            return false;
        }
        let n = self.m.blocks.len();
        let mut seen = vec![false; n];
        let mut leaves = vec![false; n];
        let mut region = Vec::new();
        for &(_, pred) in incoming {
            let stop = if self.dominates(b, pred) {
                b
            } else {
                self.idom[b]
            };
            for &x in &region {
                seen[x] = false;
                leaves[x] = false;
            }
            // The blocks from `stop` to `pred`.
            region.clear();
            region.push(pred);
            seen[pred] = true;
            let mut stack = vec![pred];
            while let Some(x) = stack.pop() {
                if x == stop {
                    continue;
                }
                if x == 0 {
                    return false;
                }
                for &p in &self.preds[x] {
                    if !seen[p] {
                        seen[p] = true;
                        region.push(p);
                        stack.push(p);
                    }
                }
            }
            // Those with a way out of them other than by `pred` (to the
            // loop's start, round a loop).
            let mut more = true;
            while more {
                more = false;
                for &x in &region {
                    if x == pred || x == stop || leaves[x] {
                        continue;
                    }
                    let out = successors(self.m.blocks[x].term).iter().any(|&s| {
                        !seen[s]
                            || (stop == b && s == stop)
                            || (s != pred && s != stop && leaves[s])
                    });
                    if out {
                        leaves[x] = true;
                        more = true;
                    }
                }
            }
            for &x in &region {
                let Some((t, f)) = self.lane_branch(x) else {
                    continue;
                };
                if x == pred
                    || x == stop
                    || !seen[t]
                    || !seen[f]
                    || (stop == b && (t == stop || f == stop))
                    || leaves[t]
                    || leaves[f]
                {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod wave_tests {
    use super::*;

    /// `main`'s entry block and the declarations the tests call.
    struct Kit {
        m: Module,
        b: usize,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit { m, b }
    }

    impl Kit {
        /// `dx.op.<name>` of `opcode` and `args`, in block `b`.
        fn op(&mut self, b: usize, name: &str, attr: Attr, ret: Ty, code: u32, args: &[V]) -> V {
            let i32t = self.m.int(32);
            let mut params = vec![i32t];
            params.extend(args.iter().map(|&a| self.m.type_of(a)));
            let fty = self.m.func_ty(ret, params);
            self.m.ptr(fty);
            let f = self
                .m
                .function(&format!("dx.op.{name}"), fty, Some(attr), false);
            let mut call = vec![self.m.i32(code)];
            call.extend_from_slice(args);
            self.m.call(b, f, call)
        }

        fn i32_op(&mut self, b: usize, name: &str, attr: Attr, code: u32, args: &[V]) -> V {
            let i32t = self.m.int(32);
            self.op(b, name, attr, i32t, code, args)
        }

        fn first(&mut self, b: usize, x: V) -> V {
            self.i32_op(b, "waveReadLaneFirst.i32", Attr::NoUnwind, 118, &[x])
        }

        fn thread(&mut self, b: usize) -> V {
            let z = self.m.i32(0);
            self.i32_op(b, "threadId.i32", Attr::ReadNone, 93, &[z])
        }

        fn group(&mut self, b: usize) -> V {
            let z = self.m.i32(0);
            self.i32_op(b, "groupId.i32", Attr::ReadNone, 94, &[z])
        }

        fn store(&mut self, b: usize, v: V) {
            let z = self.m.i32(0);
            let void = self.m.void();
            self.op(b, "bufferStore.i32", Attr::NoUnwind, void, 69, &[z, v]);
        }

        /// A raw buffer handle from the heap at `index` (`per_lane`: marked
        /// as indexed per lane), annotated with `kind`.
        fn raw(&mut self, b: usize, index: V, per_lane: bool, kind: u32) -> V {
            let i32t = self.m.int(32);
            let handle = self.m.named_struct("dx.types.Handle", vec![i32t]);
            let props_ty = self
                .m
                .named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let (no, nu) = (self.m.bool(false), self.m.bool(per_lane));
            let h = self.op(
                b,
                "createHandleFromHeap",
                Attr::ReadNone,
                handle,
                218,
                &[index, no, nu],
            );
            let p = [self.m.i32(kind), self.m.i32(0)];
            let props = self.m.aggregate(props_ty, &p);
            self.op(
                b,
                "annotateHandle",
                Attr::ReadNone,
                handle,
                216,
                &[h, props],
            )
        }

        /// A raw buffer handle from binding range `t0..t7` at `index`,
        /// annotated with `kind`.
        fn bound(&mut self, b: usize, index: V, kind: u32) -> V {
            let (i32t, i8t) = (self.m.int(32), self.m.int(8));
            let handle = self.m.named_struct("dx.types.Handle", vec![i32t]);
            let bind_ty = self
                .m
                .named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = self
                .m
                .named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let range = [self.m.i32(0), self.m.i32(7), self.m.i32(0), self.m.i8(0)];
            let bind = self.m.aggregate(bind_ty, &range);
            let no = self.m.bool(false);
            let h = self.op(
                b,
                "createHandleFromBinding",
                Attr::ReadNone,
                handle,
                217,
                &[bind, index, no],
            );
            let p = [self.m.i32(kind), self.m.i32(0)];
            let props = self.m.aggregate(props_ty, &p);
            self.op(
                b,
                "annotateHandle",
                Attr::ReadNone,
                handle,
                216,
                &[h, props],
            )
        }

        fn load(&mut self, b: usize, h: V, at: V) -> V {
            let i32t = self.m.int(32);
            let ret = self.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let undef = self.m.undef(i32t);
            let (mask, align) = (self.m.i8(1), self.m.i32(4));
            let r = self.op(
                b,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                ret,
                139,
                &[h, at, undef, mask, align],
            );
            self.m.extract(b, r, 0)
        }
    }

    fn calls(m: &Module, name: &str) -> usize {
        let reached = m.reached();
        (m.blocks.iter().enumerate())
            .filter(|(b, _)| reached[*b])
            .flat_map(|(_, blk)| &blk.body)
            .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with(name)))
            .count()
    }

    /// Whether the first lane's read of `v` stands in block `b`.
    fn read_of(m: &Module, b: usize, v: V) -> bool {
        m.blocks[b]
            .body
            .iter()
            .any(|&i| m.first_lane_of(V::Inst(i)) == Some(v))
    }

    /// The per-lane mark of the heap handles of block `b`.
    fn per_lane(m: &Module, b: usize) -> Vec<bool> {
        (m.blocks[b].body.iter())
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" => {
                    Some(m.int_k(args[3]) == Some((1, 1)))
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn first_lane_reads_of_one_value_fold() {
        let mut k = kit();
        let b = k.b;
        let (tid, gid) = (k.thread(b), k.group(b));
        let one = k.m.i32(1);
        let g1 = k.m.bin(b, Bin::Add, gid, one);
        // A read-only raw buffer at the group's place, and a writable one.
        let h = k.raw(b, one, false, 11);
        let at = k.m.bin(b, Bin::Shl, g1, one);
        let ro = k.load(b, h, at);
        let w = k.raw(b, one, false, 11 | 0x1000);
        let rw = k.load(b, w, at);
        let per = k.load(b, h, tid);
        for v in [g1, ro, rw, tid, per] {
            let r = k.first(b, v);
            k.store(b, r);
        }
        k.m.terminate(b, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(calls(&k.m, "dx.op.waveReadLaneFirst"), 3);
        assert!(!read_of(&k.m, b, g1) && !read_of(&k.m, b, ro));
        assert!(read_of(&k.m, b, rw) && read_of(&k.m, b, tid) && read_of(&k.m, b, per));
        k.m.write();
    }

    #[test]
    fn handles_of_a_lane_chosen_binding_index_are_not_one_value() {
        let mut k = kit();
        let b = k.b;
        let (tid, gid) = (k.thread(b), k.group(b));
        let two = k.m.i32(2);
        // A read-only raw buffer in a binding range, at the group's place,
        // through the same view for every lane and through each lane's own.
        let fixed = k.bound(b, two, 11);
        let same = k.load(b, fixed, gid);
        let lane = k.m.bin(b, Bin::And, tid, two);
        let own = k.bound(b, lane, 11);
        let per = k.load(b, own, gid);
        for v in [same, per] {
            let r = k.first(b, v);
            k.store(b, r);
        }
        k.m.terminate(b, Term::Ret);
        k.m.optimise(ALL);
        assert!(!read_of(&k.m, b, same));
        assert!(read_of(&k.m, b, per));
        k.m.write();
    }

    /// Entry branches on `cond` to `left` and `right`, which meet at the
    /// returned join (a join of `a` from the left and `b` from the right).
    fn diamond(k: &mut Kit, from: usize, cond: V, a: V, b: V) -> (usize, V) {
        let (left, right, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(from, Term::CondBr(cond, left, right));
        k.m.terminate(left, Term::Br(join));
        k.m.terminate(right, Term::Br(join));
        let i32t = k.m.int(32);
        let p = k.m.phi(join, i32t);
        k.m.set_phi(p, vec![(a, left), (b, right)]);
        (join, p)
    }

    #[test]
    fn joins_after_a_branch_of_one_value_and_heap_indices() {
        let mut k = kit();
        let b = k.b;
        let (tid, gid) = (k.thread(b), k.group(b));
        let (z, five) = (k.m.i32(0), k.m.i32(5));
        let same = k.m.cmp(b, pred::NE, gid, z);
        let (u_join, u) = diamond(&mut k, b, same, gid, five);
        let r = k.first(u_join, u);
        k.store(u_join, r);
        let h = k.raw(u_join, u, true, 11);
        let x = k.load(u_join, h, z);
        k.store(u_join, x);
        let lane = k.m.cmp(u_join, pred::NE, tid, z);
        let (d_join, d) = diamond(&mut k, u_join, lane, gid, five);
        let r = k.first(d_join, d);
        k.store(d_join, r);
        let h = k.raw(d_join, d, true, 11);
        let x = k.load(d_join, h, z);
        k.store(d_join, x);
        k.m.terminate(d_join, Term::Ret);
        k.m.optimise(ALL);
        assert!(!read_of(&k.m, u_join, u) && read_of(&k.m, d_join, d));
        assert_eq!(per_lane(&k.m, u_join), [false]);
        assert_eq!(per_lane(&k.m, d_join), [true]);
    }

    /// A loop of `body` blocks from `entry`: the header `h` (a counter from
    /// 0 to the group's id), and the block after the loop. `lanes`: the
    /// loop also leaves where a lane's own condition says so.
    fn counted_loop(k: &mut Kit, lanes: bool) -> (usize, usize, V, V) {
        let entry = k.b;
        let (tid, gid) = (k.thread(entry), k.group(entry));
        let (h, latch, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(entry, Term::Br(h));
        let i32t = k.m.int(32);
        let n = k.m.phi(h, i32t);
        let (z, one) = (k.m.i32(0), k.m.i32(1));
        let next = k.m.bin(h, Bin::Add, n, one);
        let more = k.m.cmp(h, pred::IULT, next, gid);
        k.m.terminate(h, Term::CondBr(more, latch, exit));
        let stay = if lanes {
            k.m.cmp(latch, pred::IULT, next, tid)
        } else {
            k.m.bool(true)
        };
        k.m.terminate(latch, Term::CondBr(stay, h, exit));
        k.m.set_phi(n, vec![(z, entry), (next, latch)]);
        (h, exit, n, next)
    }

    #[test]
    fn a_loop_its_lanes_leave_together_counts_as_one() {
        let mut k = kit();
        let (h, exit, n, next) = counted_loop(&mut k, false);
        let r = k.first(h, n);
        k.store(h, r);
        let r = k.first(exit, next);
        k.store(exit, r);
        k.m.terminate(exit, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(calls(&k.m, "dx.op.waveReadLaneFirst"), 0);
    }

    #[test]
    fn a_loop_its_lanes_leave_apart_counts_per_lane() {
        let mut k = kit();
        let (h, exit, n, _) = counted_loop(&mut k, true);
        let one = k.m.i32(1);
        // A wave sum in the loop is one value there, not after it.
        let sum = k.i32_op(h, "waveActiveOp.i32", Attr::NoUnwind, 119, &[one]);
        let r = k.first(h, sum);
        k.store(h, r);
        let r = k.first(exit, sum);
        k.store(exit, r);
        let r = k.first(h, n);
        k.store(h, r);
        k.m.terminate(exit, Term::Ret);
        k.m.optimise(ALL);
        assert!(!read_of(&k.m, h, sum));
        assert!(read_of(&k.m, exit, sum));
        assert!(read_of(&k.m, h, n), "a count some lanes leave early");
    }

    #[test]
    fn a_helper_lane_taking_its_own_value_keeps_one_value() {
        let mut k = kit();
        let entry = k.b;
        let (lp, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(entry, Term::Br(lp));
        let (i1t, i32t) = (k.m.int(1), k.m.int(32));
        let idx = k.m.phi(lp, i32t);
        let r = k.first(lp, idx);
        let helper = k.op(lp, "isHelperLane.i1", Attr::ReadOnly, i1t, 221, &[]);
        let sel = k.m.select(lp, helper, idx, r);
        let (z, one, eight) = (k.m.i32(0), k.m.i32(1), k.m.i32(8));
        let next = k.m.bin(lp, Bin::Add, sel, one);
        k.m.set_phi(idx, vec![(z, entry), (next, lp)]);
        let more = k.m.cmp(lp, pred::IULT, next, eight);
        k.m.terminate(lp, Term::CondBr(more, lp, exit));
        k.store(exit, next);
        k.m.terminate(exit, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(calls(&k.m, "dx.op.waveReadLaneFirst"), 0);
        assert_eq!(calls(&k.m, "dx.op.isHelperLane"), 0);
    }

    #[test]
    fn lanes_parted_and_met_again_inside_a_loop() {
        let mut k = kit();
        let entry = k.b;
        let (tid, gid) = (k.thread(entry), k.group(entry));
        let (h, body, t, f, latch, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(entry, Term::Br(h));
        let i32t = k.m.int(32);
        let n = k.m.phi(h, i32t);
        let (z, one) = (k.m.i32(0), k.m.i32(1));
        let r = k.first(h, n);
        let next = k.m.bin(h, Bin::Add, r, one);
        let more = k.m.cmp(h, pred::IULT, r, gid);
        k.m.terminate(h, Term::CondBr(more, body, exit));
        let lane = k.m.cmp(body, pred::EQ, tid, r);
        k.m.terminate(body, Term::CondBr(lane, t, f));
        k.store(t, r);
        k.m.terminate(t, Term::Br(latch));
        k.store(f, next);
        k.m.terminate(f, Term::Br(latch));
        k.m.terminate(latch, Term::Br(h));
        k.m.set_phi(n, vec![(z, entry), (next, latch)]);
        k.m.terminate(exit, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(calls(&k.m, "dx.op.waveReadLaneFirst"), 0);
    }

    #[test]
    fn the_lane_number_is_one_value_for_the_whole_run() {
        let mut k = kit();
        let entry = k.b;
        let next = k.m.new_block();
        let a = k.i32_op(entry, "waveGetLaneIndex", Attr::ReadOnly, 111, &[]);
        k.store(entry, a);
        k.m.terminate(entry, Term::Br(next));
        let b = k.i32_op(next, "waveGetLaneIndex", Attr::ReadOnly, 111, &[]);
        k.store(next, b);
        let _unread = k.i32_op(next, "waveGetLaneIndex", Attr::ReadOnly, 111, &[]);
        k.m.terminate(next, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(calls(&k.m, "dx.op.waveGetLaneIndex"), 1);
    }
}

#[cfg(test)]
mod fold_tests {
    use super::*;
    use crate::emit::lower;

    /// `main` with one block, a read of an input (`bufferLoad` of the
    /// input's number) and a store.
    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    impl Kit {
        /// Input `n`.
        fn input(&mut self, n: u32) -> V {
            let n = self.m.i32(n);
            self.m.call(self.b, self.reads, vec![n, n])
        }

        fn store(&mut self, v: V) {
            let ty = self.m.type_of(v);
            let v = match self.m.int_bits(ty) {
                Some(32) => v,
                Some(_) => {
                    let i32t = self.m.int(32);
                    self.m.cast(self.b, Cast::ZExt, v, i32t)
                }
                None => panic!("an integer"),
            };
            let z = self.m.i32(0);
            self.m.call(self.b, self.writes, vec![z, v]);
        }

        /// `dx.op.<name>` of `opcode` and `args`.
        fn op(&mut self, name: &str, ret: Ty, opcode: u32, args: &[V]) -> V {
            let i32t = self.m.int(32);
            let mut params = vec![i32t];
            params.extend(args.iter().map(|&a| self.m.type_of(a)));
            let fty = self.m.func_ty(ret, params);
            self.m.ptr(fty);
            let f = self
                .m
                .function(&format!("dx.op.{name}"), fty, Some(Attr::ReadNone), false);
            let mut call = vec![self.m.i32(opcode)];
            call.extend_from_slice(args);
            self.m.call(self.b, f, call)
        }
    }

    /// Runs `m` on `inputs`: the values it stores, in order.
    fn run(m: &Module, inputs: &[u32]) -> Vec<u64> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut stored = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(_) => m.int_k(v).expect("an integer constant").1,
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..1000 {
            let blk = &m.blocks[b];
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty).unwrap_or(0);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let shift = || {
                            assert!(y < u64::from(bits), "a shift by the width or more");
                            y
                        };
                        let r = match op {
                            Bin::Add => x.wrapping_add(y),
                            Bin::Sub => x.wrapping_sub(y),
                            Bin::Mul => x.wrapping_mul(y),
                            Bin::UDiv => x / y,
                            Bin::URem => x % y,
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                            Bin::Shl => x << shift(),
                            Bin::LShr => x >> shift(),
                            Bin::AShr => (signed(bits, x) >> shift()) as u64,
                            Bin::SDiv => panic!("no signed division here"),
                        };
                        r & mask(bits)
                    }
                    Op::Cmp(p, x, y) => {
                        let w = m.int_bits(m.type_of(*x)).expect("integers");
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let (sx, sy) = (signed(w, x), signed(w, y));
                        u64::from(match *p {
                            pred::EQ => x == y,
                            pred::NE => x != y,
                            pred::IUGT => x > y,
                            pred::IUGE => x >= y,
                            pred::IULT => x < y,
                            pred::IULE => x <= y,
                            pred::SGT => sx > sy,
                            pred::SGE => sx >= sy,
                            pred::SLT => sx < sy,
                            _ => sx <= sy,
                        })
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from = m.int_bits(m.type_of(*x)).expect("integers");
                        let x = eval(&vals, *x);
                        match op {
                            Cast::SExt => signed(from, x) as u64 & mask(bits),
                            _ => x & mask(bits),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let x = |n: usize| a[n] as u32;
                        u64::from(match (m.funcs[*f as usize].name.as_str(), x(0)) {
                            ("dx.op.bufferLoad.i32", n) => inputs[n as usize],
                            ("dx.op.bufferStore.i32", _) => {
                                stored.push(a[1]);
                                0
                            }
                            ("dx.op.unaryBits.i32", 31) => x(1).count_ones(),
                            ("dx.op.unaryBits.i32", 32) if x(1) == 0 => u32::MAX,
                            ("dx.op.unaryBits.i32", 32) => x(1).trailing_zeros(),
                            ("dx.op.unary.i32", 30) => x(1).reverse_bits(),
                            ("dx.op.binary.i32", 37) => (x(1) as i32).max(x(2) as i32) as u32,
                            ("dx.op.binary.i32", 38) => (x(1) as i32).min(x(2) as i32) as u32,
                            ("dx.op.binary.i32", 39) => x(1).max(x(2)),
                            ("dx.op.binary.i32", 40) => x(1).min(x(2)),
                            (name, code) => panic!("a call the tests do not make: {name} {code}"),
                        })
                    }
                    op => panic!("an instruction the tests do not make: {op:?}"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => return stored,
                Term::Br(t) => t,
                Term::CondBr(c, t, _) if eval(&vals, c) != 0 => t,
                Term::CondBr(_, _, f) => f,
            };
        }
        panic!("still running")
    }

    /// Inputs for four reads: the edges of 32-bit arithmetic against each
    /// other, and some others.
    fn inputs() -> Vec<[u32; 4]> {
        const EDGES: [u32; 16] = [
            0,
            1,
            2,
            7,
            31,
            32,
            33,
            63,
            64,
            255,
            4096,
            0x7fff_ffff,
            0x8000_0000,
            0x8000_0001,
            0xffff_fffe,
            0xffff_ffff,
        ];
        let mut all = Vec::new();
        for a in EDGES {
            for b in EDGES {
                all.push([a, b, a ^ b.rotate_left(7), b.wrapping_sub(a)]);
            }
        }
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..256 {
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng as u32
            };
            all.push([next(), next() >> (next() & 31), next(), next() & 63]);
        }
        all
    }

    /// Makes a program with `build` twice and cleans one up with
    /// `passes`: both store the same for every input. The clean one, with
    /// what `build` returned.
    fn same<T>(passes: u32, build: impl Fn(&mut Kit) -> T) -> (Module, T) {
        let mut plain = kit();
        build(&mut plain);
        plain.m.terminate(plain.b, Term::Ret);
        let mut k = kit();
        let made = build(&mut k);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(passes);
        for inputs in inputs() {
            assert_eq!(
                run(&plain.m, &inputs),
                run(&k.m, &inputs),
                "inputs {inputs:#x?}"
            );
        }
        k.m.write();
        (k.m, made)
    }

    /// The instructions of the blocks reached.
    fn ops(m: &Module) -> Vec<&Op> {
        let reached = m.reached();
        let blocks = m.blocks.iter().enumerate().filter(|(b, _)| reached[*b]);
        blocks
            .flat_map(|(_, blk)| blk.phis.iter().chain(&blk.body))
            .map(|&i| &m.insts[i as usize].op)
            .collect()
    }

    /// The values stored, in order (as the program's operands).
    fn stored(m: &Module) -> Vec<V> {
        ops(m)
            .into_iter()
            .filter_map(|op| match op {
                Op::Call(f, args) if m.funcs[*f as usize].name.contains("Store") => Some(args[1]),
                _ => None,
            })
            .collect()
    }

    fn count(m: &Module, f: impl Fn(&Op) -> bool) -> usize {
        ops(m).into_iter().filter(|op| f(op)).count()
    }

    fn calls(m: &Module, name: &str) -> usize {
        count(
            m,
            |op| matches!(op, Op::Call(f, _) if m.funcs[*f as usize].name == name),
        )
    }

    #[test]
    fn constants_added_in_a_row_are_one_sum() {
        let (m, x) = same(ALL, |k| {
            let x = k.input(0);
            let (big, five, seven, three, minus3) = (
                k.m.i32(17336),
                k.m.i32(5),
                k.m.i32(7),
                k.m.i32(3),
                k.m.i32(-3i32 as u32),
            );
            let a = k.m.bin(k.b, Bin::Add, x, big);
            let a = k.m.bin(k.b, Bin::Sub, a, big);
            k.store(a);
            let b = k.m.bin(k.b, Bin::Sub, x, five);
            let b = k.m.bin(k.b, Bin::Add, seven, b);
            k.store(b);
            let c = k.m.bin(k.b, Bin::Add, three, x);
            let c = k.m.bin(k.b, Bin::Add, c, minus3);
            k.store(c);
            // `k - x` is not `x + k`.
            let d = k.m.bin(k.b, Bin::Sub, five, x);
            let d = k.m.bin(k.b, Bin::Add, d, seven);
            k.store(d);
            x
        });
        let s = stored(&m);
        assert_eq!((s[0], s[2]), (x, x));
        let two = m.consts.iter().position(|c| c.1 == Const::Int(2));
        assert!(
            matches!(m.insts[s[1].inst()].op, Op::Bin(Bin::Add, a, V::Const(k))
            if a == x && Some(k as usize) == two)
        );
        assert!(matches!(m.insts[s[3].inst()].op, Op::Bin(Bin::Add, ..)));
    }

    #[test]
    fn a_value_less_itself_is_zero() {
        let (m, _) = same(ALL, |k| {
            let x = k.input(0);
            let a = k.m.bin(k.b, Bin::Sub, x, x);
            let b = k.m.bin(k.b, Bin::Xor, x, x);
            k.store(a);
            k.store(b);
            let y = k.input(1);
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let yes = k.m.bool(true);
            let nc = k.m.bin(k.b, Bin::Xor, c, yes);
            let both = k.m.bin(k.b, Bin::And, c, nc);
            let either = k.m.bin(k.b, Bin::Or, nc, c);
            k.store(both);
            k.store(either);
        });
        assert_eq!(count(&m, |op| matches!(op, Op::Bin(..) | Op::Cmp(..))), 0);
    }

    #[test]
    fn unsigned_division_by_a_power_of_two_shifts() {
        let (m, _) = same(ALL, |k| {
            let x = k.input(0);
            for (op, d) in [
                (Bin::UDiv, 8),
                (Bin::UDiv, 0x8000_0000),
                (Bin::UDiv, 6),
                (Bin::URem, 32),
                (Bin::URem, 1),
                (Bin::URem, 0x8000_0000),
                (Bin::URem, 12),
            ] {
                let d = k.m.i32(d);
                let r = k.m.bin(k.b, op, x, d);
                k.store(r);
            }
        });
        let div = |op: &&Op, n: Bin| matches!(op, Op::Bin(b, ..) if *b == n);
        let ops = ops(&m);
        assert_eq!(ops.iter().filter(|op| div(op, Bin::UDiv)).count(), 1);
        assert_eq!(ops.iter().filter(|op| div(op, Bin::URem)).count(), 1);
        assert_eq!(ops.iter().filter(|op| div(op, Bin::LShr)).count(), 2);
    }

    #[test]
    fn shifts_there_and_back_that_drop_nothing() {
        let (m, _) = same(ALL, |k| {
            let x = k.input(0);
            let (k8, k12, k16, ff, ffff, wider) = (
                k.m.i32(8),
                k.m.i32(12),
                k.m.i32(16),
                k.m.i32(0xff),
                k.m.i32(0xffff),
                k.m.i32(0x1ffff),
            );
            // ((x << 16) >> 16) & 0xffff: x & 0xffff.
            let up = k.m.bin(k.b, Bin::Shl, x, k16);
            let back = k.m.bin(k.b, Bin::LShr, up, k16);
            let a = k.m.bin(k.b, Bin::And, back, ffff);
            k.store(a);
            // A mask with a bit the shifts clear stays.
            let b = k.m.bin(k.b, Bin::And, wider, back);
            k.store(b);
            // ((x & 0xff) << 8) >> 12: (x & 0xff) >> 4.
            let low = k.m.bin(k.b, Bin::And, x, ff);
            let up = k.m.bin(k.b, Bin::Shl, low, k8);
            let c = k.m.bin(k.b, Bin::LShr, up, k12);
            k.store(c);
            let up = k.m.bin(k.b, Bin::Shl, low, k12);
            let d = k.m.bin(k.b, Bin::LShr, up, k12);
            k.store(d);
            // x unbounded: (x << 8) >> 12 stays.
            let up = k.m.bin(k.b, Bin::Shl, x, k8);
            let e = k.m.bin(k.b, Bin::LShr, up, k12);
            k.store(e);
        });
        let s = stored(&m);
        assert!(matches!(m.insts[s[0].inst()].op, Op::Bin(Bin::And, ..)));
        assert!(
            matches!(m.insts[s[2].inst()].op, Op::Bin(Bin::LShr, V::Inst(l), _)
            if matches!(m.insts[l as usize].op, Op::Bin(Bin::And, ..)))
        );
        assert!(matches!(m.insts[s[3].inst()].op, Op::Bin(Bin::And, ..)));
        assert!(
            matches!(m.insts[s[4].inst()].op, Op::Bin(Bin::LShr, V::Inst(l), _)
            if matches!(m.insts[l as usize].op, Op::Bin(Bin::Shl, ..)))
        );
        assert_eq!(count(&m, |op| matches!(op, Op::Bin(Bin::Shl, ..))), 2);
    }

    #[test]
    fn masks_and_compares_of_bounded_values() {
        let (m, _) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let i32t = k.m.int(32);
            let (k15, k16, k17, k28, ff, fff, one) = (
                k.m.i32(15),
                k.m.i32(16),
                k.m.i32(17),
                k.m.i32(28),
                k.m.i32(0xff),
                k.m.i32(0xfff),
                k.m.i32(1),
            );
            let low = k.m.bin(k.b, Bin::And, x, ff);
            let a = k.m.bin(k.b, Bin::And, fff, low);
            k.store(a);
            let top = k.m.bin(k.b, Bin::LShr, x, k28);
            let b = k.m.bin(k.b, Bin::And, top, k15);
            k.store(b);
            let bit = k.m.cmp(k.b, pred::IULT, x, y);
            let wide = k.m.cast(k.b, Cast::ZExt, bit, i32t);
            let c = k.m.bin(k.b, Bin::And, wide, one);
            k.store(c);
            // A sum of two bounded values, a select of them, UMin.
            let sum = k.m.bin(k.b, Bin::Add, top, wide);
            for p in [
                pred::IULT,
                pred::IULE,
                pred::NE,
                pred::IUGE,
                pred::IUGT,
                pred::EQ,
                pred::SLT,
            ] {
                let c = k.m.cmp(k.b, p, sum, k17);
                k.store(c);
            }
            let sel = k.m.select(k.b, bit, top, low);
            let k256 = k.m.i32(256);
            let d = k.m.cmp(k.b, pred::IULT, sel, k256);
            k.store(d);
            let min = k.op("binary.i32", i32t, 40, &[y, k15]);
            let e = k.m.cmp(k.b, pred::IULT, min, k16);
            k.store(e);
        });
        let s = stored(&m);
        assert!(matches!(
            m.insts[s[0].inst()].op,
            Op::Bin(Bin::And, _, V::Const(_))
        ));
        assert!(matches!(m.insts[s[1].inst()].op, Op::Bin(Bin::LShr, ..)));
        assert!(matches!(m.insts[s[2].inst()].op, Op::Cast(Cast::ZExt, _)));
        // Seven compares with 17: all but the signed one are constants.
        assert_eq!(count(&m, |op| matches!(op, Op::Cmp(..))), 2);
    }

    #[test]
    fn the_low_bits_of_a_sum_with_an_aligned_term() {
        let (m, _) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let (minus32, k31, k32, k5, k64) = (
                k.m.i32(-32i32 as u32),
                k.m.i32(31),
                k.m.i32(32),
                k.m.i32(5),
                k.m.i32(64),
            );
            let aligned = k.m.bin(k.b, Bin::And, x, minus32);
            let lane = k.m.bin(k.b, Bin::And, y, k31);
            let sum = k.m.bin(k.b, Bin::Add, aligned, lane);
            let a = k.m.bin(k.b, Bin::URem, sum, k32);
            k.store(a);
            let up = k.m.bin(k.b, Bin::Shl, x, k5);
            let sum = k.m.bin(k.b, Bin::Add, y, up);
            let b = k.m.bin(k.b, Bin::And, sum, k31);
            k.store(b);
            let times = k.m.bin(k.b, Bin::Mul, k64, x);
            let sum = k.m.bin(k.b, Bin::Add, times, y);
            let c = k.m.bin(k.b, Bin::And, sum, k31);
            k.store(c);
            // Aligned to 16 only: stays.
            let k16 = k.m.i32(16);
            let times = k.m.bin(k.b, Bin::Mul, x, k16);
            let sum = k.m.bin(k.b, Bin::Add, times, y);
            let d = k.m.bin(k.b, Bin::And, sum, k31);
            k.store(d);
            lane
        });
        let s = stored(&m);
        assert!(matches!(m.insts[s[0].inst()].op, Op::Bin(Bin::And, ..)));
        for v in &s[..3] {
            let Op::Bin(Bin::And, a, _) = m.insts[v.inst()].op else {
                panic!("a mask")
            };
            assert!(matches!(m.insts[a.inst()].op, Op::Call(..)), "of the read");
        }
        assert!(
            matches!(m.insts[s[3].inst()].op, Op::Bin(Bin::And, V::Inst(a), _)
            if matches!(m.insts[a as usize].op, Op::Bin(Bin::Add, ..)))
        );
    }

    #[test]
    fn compares_with_zero_of_counts_minima_and_selects() {
        let (m, (x, c)) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let i32t = k.m.int(32);
            let (z, k4096, ones, five, two, one) = (
                k.m.i32(0),
                k.m.i32(4096),
                k.m.i32(u32::MAX),
                k.m.i32(5),
                k.m.i32(2),
                k.m.i32(1),
            );
            let min = k.op("binary.i32", i32t, 40, &[k4096, x]);
            let a = k.m.cmp(k.b, pred::NE, min, z);
            k.store(a);
            // UMin with zero is zero: not x's test.
            let min0 = k.op("binary.i32", i32t, 40, &[x, z]);
            let a0 = k.m.cmp(k.b, pred::EQ, z, min0);
            k.store(a0);
            let n = k.op("unaryBits.i32", i32t, 31, &[x]);
            let b = k.m.cmp(k.b, pred::EQ, n, z);
            k.store(b);
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let sel = k.m.select(k.b, c, ones, z);
            for (p, kv) in [
                (pred::EQ, ones),
                (pred::NE, ones),
                (pred::EQ, z),
                (pred::NE, z),
                (pred::EQ, five),
                (pred::NE, five),
            ] {
                let t = k.m.cmp(k.b, p, sel, kv);
                k.store(t);
            }
            let sel = k.m.select(k.b, c, one, two);
            let t = k.m.cmp(k.b, pred::EQ, two, sel);
            k.store(t);
            (x, c)
        });
        let s = stored(&m);
        let wide = |v: V| match m.insts[v.inst()].op {
            Op::Cast(Cast::ZExt, b) => b,
            _ => panic!("a widened bit"),
        };
        assert!(matches!(m.insts[wide(s[0]).inst()].op, Op::Cmp(pred::NE, a, _) if a == x));
        assert!(matches!(m.insts[wide(s[2]).inst()].op, Op::Cmp(pred::EQ, a, _) if a == x));
        let not_c = |v: V| matches!(m.insts[v.inst()].op, Op::Bin(Bin::Xor, a, _) if a == c);
        assert_eq!(wide(s[3]), c);
        assert!(not_c(wide(s[4])));
        assert!(not_c(wide(s[5])));
        assert_eq!(wide(s[6]), c);
        assert_eq!(
            (m.int_k(s[7]), m.int_k(s[8])),
            (Some((32, 0)), Some((32, 1)))
        );
        assert!(not_c(wide(s[9])));
        assert_eq!(count(&m, |op| matches!(op, Op::Select(..))), 0);
        assert_eq!(calls(&m, "dx.op.unaryBits.i32"), 0);
    }

    #[test]
    fn selects_of_bits_and_on_opposites() {
        let (m, (c, d)) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let (yes, no) = (k.m.bool(true), k.m.bool(false));
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let d = k.m.cmp(k.b, pred::SLT, x, y);
            let a = k.m.select(k.b, c, no, yes);
            k.store(a);
            let b = k.m.select(k.b, c, yes, d);
            k.store(b);
            let e = k.m.select(k.b, c, d, no);
            k.store(e);
            let not_c = k.m.bin(k.b, Bin::Xor, yes, c);
            let f = k.m.select(k.b, not_c, x, y);
            k.store(f);
            (c, d)
        });
        let s = stored(&m);
        let wide = |v: V| match m.insts[v.inst()].op {
            Op::Cast(Cast::ZExt, b) => b,
            _ => panic!("a widened bit"),
        };
        assert!(matches!(m.insts[wide(s[0]).inst()].op, Op::Bin(Bin::Xor, a, _) if a == c));
        assert!(
            matches!(m.insts[wide(s[1]).inst()].op, Op::Bin(Bin::Or, a, b) if (a, b) == (c, d))
        );
        assert!(
            matches!(m.insts[wide(s[2]).inst()].op, Op::Bin(Bin::And, a, b) if (a, b) == (c, d))
        );
        assert!(matches!(m.insts[s[3].inst()].op, Op::Select(a, ..) if a == c));
    }

    #[test]
    fn integer_intrinsics_of_constants() {
        let (m, _) = same(ALL, |k| {
            let i32t = k.m.int(32);
            let (z, one, minus1, f0) = (k.m.i32(0), k.m.i32(1), k.m.i32(u32::MAX), k.m.i32(0xf0));
            for (name, code, args) in [
                ("unaryBits.i32", 31, vec![f0]),
                ("unaryBits.i32", 31, vec![minus1]),
                ("unaryBits.i32", 32, vec![z]),
                ("unaryBits.i32", 32, vec![f0]),
                ("unary.i32", 30, vec![one]),
                ("binary.i32", 37, vec![minus1, one]),
                ("binary.i32", 38, vec![minus1, one]),
                ("binary.i32", 39, vec![minus1, one]),
                ("binary.i32", 40, vec![minus1, one]),
            ] {
                let r = k.op(name, i32t, code, &args);
                k.store(r);
            }
        });
        let s: Vec<_> = stored(&m)
            .into_iter()
            .map(|v| m.int_k(v).expect("a constant").1)
            .collect();
        assert_eq!(
            s,
            [
                4,
                32,
                0xffff_ffff,
                4,
                0x8000_0000,
                1,
                0xffff_ffff,
                0xffff_ffff,
                1
            ]
        );
    }

    #[test]
    fn counts_of_masks_and_of_split_selects() {
        let (m, (x, sh)) = same(ALL, |k| {
            let (x, y) = (k.input(0), k.input(1));
            let i32t = k.m.int(32);
            let (z, one, k31, k32, ones) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(31),
                k.m.i32(32),
                k.m.i32(u32::MAX),
            );
            // `v_mbcnt` of all lanes: the bits below `x`, all from 32 on.
            let sh = k.m.bin(k.b, Bin::And, x, k31);
            let bit = k.m.bin(k.b, Bin::Shl, one, sh);
            let below = k.m.bin(k.b, Bin::Sub, bit, one);
            let a = k.op("unaryBits.i32", i32t, 31, &[below]);
            k.store(a);
            let full = k.m.cmp(k.b, pred::IUGE, x, k32);
            let mask = k.m.select(k.b, full, ones, below);
            let b = k.op("unaryBits.i32", i32t, 31, &[mask]);
            k.store(b);
            let low = k.m.cmp(k.b, pred::IULT, x, k32);
            let mask = k.m.select(k.b, low, below, ones);
            let b2 = k.op("unaryBits.i32", i32t, 31, &[mask]);
            k.store(b2);
            // The count of the high half: what x passes 32 by.
            let less = k.m.bin(k.b, Bin::Sub, x, k32);
            let over = k.m.select(k.b, low, z, less);
            let c = k.m.bin(k.b, Bin::Add, b, over);
            k.store(c);
            let min = k.op("binary.i32", i32t, 40, &[x, k32]);
            let c2 = k.m.bin(k.b, Bin::Add, over, min);
            k.store(c2);
            // Counts of the two sides of a select.
            let c = k.m.cmp(k.b, pred::IULT, x, y);
            let s0 = k.m.select(k.b, c, z, y);
            let s1 = k.m.select(k.b, c, y, z);
            let (n0, n1) = (
                k.op("unaryBits.i32", i32t, 31, &[s0]),
                k.op("unaryBits.i32", i32t, 31, &[s1]),
            );
            let d = k.m.bin(k.b, Bin::Add, n0, n1);
            k.store(d);
            (x, sh)
        });
        let s = stored(&m);
        assert_eq!(s[0], sh);
        assert!(
            matches!(m.insts[s[1].inst()].op, Op::Select(_, k, v) if v == x && m.int_k(k) == Some((32, 32)))
        );
        assert!(
            matches!(m.insts[s[2].inst()].op, Op::Select(_, v, k) if v == x && m.int_k(k) == Some((32, 32)))
        );
        assert_eq!((s[3], s[4]), (x, x));
        assert_eq!(calls(&m, "dx.op.unaryBits.i32"), 1);
    }

    #[test]
    fn a_host_of_32_lanes_bounds_the_lane_and_the_ballot() {
        for (lanes, known) in [(Some(32), 4), (Some(64), 0), (None, 0)] {
            let before = lower::TEST_HOST_WAVE.replace(lanes);
            let mut k = kit();
            let i32t = k.m.int(32);
            let four = k.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let lane = k.op("waveGetLaneIndex", i32t, 111, &[]);
            let k32 = k.m.i32(32);
            let low = k.m.cmp(k.b, pred::IULT, lane, k32);
            k.store(low);
            let yes = k.m.bool(true);
            let ballot = k.op("waveActiveBallot", four, 116, &[yes]);
            for n in 0..4 {
                let w = k.m.extract(k.b, ballot, n);
                k.store(w);
            }
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL);
            lower::TEST_HOST_WAVE.set(before);
            let s = stored(&k.m);
            let constants = s.iter().filter(|&&v| k.m.int_k(v).is_some()).count();
            assert_eq!(constants, known, "{lanes:?} lanes");
            k.m.write();
        }
    }

    /// `build`'s program cleaned up with every pass (not run: what it
    /// does is not defined for every input).
    fn cleaned(build: impl Fn(&mut Kit)) -> Module {
        let mut k = kit();
        build(&mut k);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(ALL);
        k.m.write();
        k.m
    }

    #[test]
    fn division_by_zero_is_left_as_it_is() {
        let m = cleaned(|k| {
            let x = k.input(0);
            let (z, eight) = (k.m.i32(0), k.m.i32(8));
            for op in [Bin::UDiv, Bin::URem] {
                for a in [x, eight] {
                    let r = k.m.bin(k.b, op, a, z);
                    k.store(r);
                }
            }
        });
        let div = |n: Bin| count(&m, |op| matches!(op, Op::Bin(b, ..) if *b == n));
        assert_eq!((div(Bin::UDiv), div(Bin::URem)), (2, 2));
        assert_eq!(div(Bin::LShr) + div(Bin::And), 0);
    }

    #[test]
    fn shifts_by_the_width_or_more_are_left_as_they_are() {
        let m = cleaned(|k| {
            let x = k.input(0);
            let (one, k32, k33, ffff) = (k.m.i32(1), k.m.i32(32), k.m.i32(33), k.m.i32(0xffff));
            // Of constants: not folded.
            let a = k.m.bin(k.b, Bin::Shl, one, k32);
            k.store(a);
            let b = k.m.bin(k.b, Bin::LShr, ffff, k33);
            k.store(b);
            // No bound from a shift by 32: the mask and the compare stay.
            let top = k.m.bin(k.b, Bin::LShr, x, k32);
            let c = k.m.bin(k.b, Bin::And, top, one);
            k.store(c);
            let d = k.m.cmp(k.b, pred::IULT, top, one);
            k.store(d);
            // Not a shift pair that drops nothing.
            let up = k.m.bin(k.b, Bin::Shl, x, k32);
            let back = k.m.bin(k.b, Bin::LShr, up, k32);
            let e = k.m.bin(k.b, Bin::And, back, ffff);
            k.store(e);
        });
        let by_32_or_more = |n: Bin| {
            count(&m, |op| matches!(op, Op::Bin(b, _, s) if *b == n
                && m.int_k(*s).is_some_and(|(_, s)| s >= 32)))
        };
        assert_eq!((by_32_or_more(Bin::Shl), by_32_or_more(Bin::LShr)), (2, 3));
        assert!(stored(&m).iter().all(|&v| m.int_k(v).is_none()));
        assert_eq!(count(&m, |op| matches!(op, Op::Bin(Bin::And, ..))), 2);
        assert_eq!(count(&m, |op| matches!(op, Op::Cmp(..))), 1);
    }

    #[test]
    fn masks_of_no_bits_and_of_every_bit() {
        let (m, x) = same(ALL, |k| {
            let x = k.input(0);
            let (z, all, ff) = (k.m.i32(0), k.m.i32(u32::MAX), k.m.i32(0xff));
            let low = k.m.bin(k.b, Bin::And, x, ff);
            for v in [x, low] {
                for (op, mask) in [(Bin::And, z), (Bin::And, all), (Bin::Or, z), (Bin::Or, all)] {
                    let r = k.m.bin(k.b, op, v, mask);
                    k.store(r);
                    let r = k.m.bin(k.b, op, mask, v);
                    k.store(r);
                }
            }
            x
        });
        let s = stored(&m);
        for (n, &v) in s.iter().enumerate() {
            let k = match n % 8 {
                0 | 1 => Some(0),
                6 | 7 => Some(u64::from(u32::MAX)),
                _ => None,
            };
            assert_eq!(m.int_k(v).map(|k| k.1), k, "store {n}");
        }
        // Of every bit, and with no bits, the value itself.
        assert!(s[2..6].iter().all(|&v| v == x));
        assert!(s[10..14].iter().all(|&v| v == s[10]));
    }

    #[test]
    fn a_host_of_32_lanes_bounds_the_lane_at_31() {
        // On a host of 32 lanes, compares of the lane with 32 are constants;
        // with 31, the lane's own top value, they are not.
        for (lanes, known) in [(Some(32), 3), (Some(64), 0), (None, 0)] {
            let before = lower::TEST_HOST_WAVE.replace(lanes);
            let mut k = kit();
            let i32t = k.m.int(32);
            let lane = k.op("waveGetLaneIndex", i32t, 111, &[]);
            for (p, n) in [
                (pred::IULT, 32),
                (pred::IUGE, 32),
                (pred::EQ, 32),
                (pred::IULT, 31),
                (pred::IUGE, 31),
                (pred::EQ, 31),
                (pred::IULE, 31),
            ] {
                let n = k.m.i32(n);
                let c = k.m.cmp(k.b, p, lane, n);
                k.store(c);
            }
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL);
            lower::TEST_HOST_WAVE.set(before);
            let s = stored(&k.m);
            let constants: Vec<_> = s.iter().map(|&v| k.m.int_k(v).map(|k| k.1)).collect();
            let expect: &[Option<u64>] = if known > 0 {
                &[Some(1), Some(0), Some(0), None, None, None, None]
            } else {
                &[None; 7]
            };
            assert_eq!(constants, expect, "{lanes:?} lanes");
            k.m.write();
        }
    }

    #[test]
    fn factor_bool_selects_lifts_common_factors_and_preserves_truth_table() {
        // Mirrors the BDD blowup pattern in heavy pixel shaders:
        // a 3-atom conjunction guard `!(g1 & g2 & g3)` repeated at every leaf of a
        // 3-level select tree, plus nested select absorption `sel(p2, sel(p1, x, y), y)`.
        let mut k = kit();
        let i32t = k.m.int(32);
        let z = k.m.i32(0);
        let mk_bit = |k: &mut Kit, idx: u32| -> V {
            let x = k.input(idx);
            k.m.cmp(k.b, pred::NE, x, z)
        };
        let g1 = mk_bit(&mut k, 0);
        let g2 = mk_bit(&mut k, 1);
        let g3 = mk_bit(&mut k, 2);
        let c1 = mk_bit(&mut k, 3);
        let c2 = mk_bit(&mut k, 4);
        let x0 = mk_bit(&mut k, 5);
        let x1 = mk_bit(&mut k, 6);
        let x2 = mk_bit(&mut k, 7);
        let x3 = mk_bit(&mut k, 8);
        let fv = k.m.bool(false);

        let guard3 = |m: &mut Module, b: usize, v: V| -> V {
            let s1 = m.select(b, g1, fv, v);
            let s2 = m.select(b, g2, s1, v);
            m.select(b, g3, s2, v)
        };
        // 4 guarded leaves combined by a 2-level select tree: 4*3 + 3 = 15 select i1 ops.
        let l0 = guard3(&mut k.m, k.b, x0);
        let l1 = guard3(&mut k.m, k.b, x1);
        let l2 = guard3(&mut k.m, k.b, x2);
        let l3 = guard3(&mut k.m, k.b, x3);
        let m0 = k.m.select(k.b, c1, l1, l0);
        let m1 = k.m.select(k.b, c1, l3, l2);
        let root1 = k.m.select(k.b, c2, m1, m0);

        // Nested select absorption: sel(g1, sel(g2, x0, x1), x1) == sel(g1 & g2, x0, x1).
        let inner = k.m.select(k.b, g2, x0, x1);
        let root2 = k.m.select(k.b, g1, inner, x1);

        let one = k.m.i32(1);
        let out1 = k.m.select(k.b, root1, one, z);
        let out2 = k.m.select(k.b, root2, one, z);
        k.store(out1);
        k.store(out2);
        k.m.terminate(k.b, Term::Ret);
        let _ = i32t;

        // Evaluate an arbitrary boolean IR DAG under any assignment to leaves.
        let leaves = [g1, g2, g3, c1, c2, x0, x1, x2, x3];
        fn eval_ir(m: &Module, v: V, env: &HashMap<V, bool>) -> bool {
            if let Some((_, k)) = m.int_k(v) {
                return k != 0;
            }
            if let Some(&b) = env.get(&v) {
                return b;
            }
            let V::Inst(id) = v else { panic!("unexpected leaf {v:?}") };
            match m.insts[id as usize].op {
                Op::Select(c, t, f) => {
                    if eval_ir(m, c, env) {
                        eval_ir(m, t, env)
                    } else {
                        eval_ir(m, f, env)
                    }
                }
                Op::Bin(Bin::And, a, b) => eval_ir(m, a, env) & eval_ir(m, b, env),
                Op::Bin(Bin::Or, a, b) => eval_ir(m, a, env) | eval_ir(m, b, env),
                Op::Bin(Bin::Xor, a, b) => eval_ir(m, a, env) ^ eval_ir(m, b, env),
                ref op => panic!("unexpected bool op {op:?}"),
            }
        }

        // Capture exact truth table over all 2^9 = 512 assignments BEFORE optimisation.
        let mut expected1 = Vec::with_capacity(512);
        let mut expected2 = Vec::with_capacity(512);
        for mask in 0..512u32 {
            let mut env = HashMap::new();
            for (bit, &lv) in leaves.iter().enumerate() {
                env.insert(lv, (mask >> bit) & 1 != 0);
            }
            expected1.push(eval_ir(&k.m, root1, &env));
            expected2.push(eval_ir(&k.m, root2, &env));
        }

        k.m.optimise(ALL);

        // Count remaining i1 boolean ops (should drop from 17 down to <= 8!).
        let bool_ops = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| {
                k.m.int_bits(k.m.insts[id as usize].ty) == Some(1)
                    && matches!(
                        k.m.insts[id as usize].op,
                        Op::Select(..) | Op::Bin(Bin::And | Bin::Or | Bin::Xor, _, _)
                    )
            })
            .count();
        assert!(bool_ops <= 9, "expected factored bool ops <= 9, got {bool_ops}");

        // Verify exact bit-for-bit truth-table equivalence across all 512 assignments.
        let s = stored(&k.m);
        let Op::Select(opt_root1, _, _) = k.m.insts[s[0].inst()].op else {
            panic!("expected select");
        };
        let Op::Select(opt_root2, _, _) = k.m.insts[s[1].inst()].op else {
            panic!("expected select");
        };
        for mask in 0..512u32 {
            let mut env = HashMap::new();
            for (bit, &lv) in leaves.iter().enumerate() {
                env.insert(lv, (mask >> bit) & 1 != 0);
            }
            assert_eq!(eval_ir(&k.m, opt_root1, &env), expected1[mask as usize], "root1 mismatch at mask {mask:#x}");
            assert_eq!(eval_ir(&k.m, opt_root2, &env), expected2[mask as usize], "root2 mismatch at mask {mask:#x}");
        }
        k.m.write();
    }

    impl V {
        fn inst(self) -> usize {
            match self {
                V::Inst(i) => i as usize,
                _ => panic!("an instruction: {self:?}"),
            }
        }
    }
}
