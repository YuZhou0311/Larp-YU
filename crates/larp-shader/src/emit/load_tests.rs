//! Synthetic console programs lowered on any host (no GPU), their DXIL
//! calls inspected ([`super::shader::LAST_CALLS`]):
//!
//! - scalar buffer loads through a raw view read up to four dwords per
//!   `rawBufferLoad`, as the console does, not one per dword (`lower.rs`
//!   `raw_dwords`);
//! - a pixel program's `v_readfirstlane_b32` gives a helper lane its own
//!   value only inside a loop (`lower.rs` `helper_reads_own`, `in_loop`).

use super::bitcode::CallArg;
use super::lower;
use super::shader::LAST_CALLS;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{gfx10, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SOP2 `s_sub_u32 sdst, src0, src1`.
const fn s_sub_u32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | 0x01 << 23 | (sdst as u32) << 16 | (src1 as u32) << 8 | src0 as u32
}

/// SOPC `s_cmp_lg_u32 src0, src1`.
const fn s_cmp_lg_u32(src0: u8, src1: u8) -> u32 {
    0xBF00_0000 | 0x07 << 16 | (src1 as u32) << 8 | src0 as u32
}

/// SOPP `s_cbranch_scc1` by `dwords` from the next instruction.
const fn s_cbranch_scc1(dwords: i16) -> u32 {
    0xBF85_0000 | dwords as u16 as u32
}

/// SMEM `op s[dst..], s[base:base+1], offset` (soffset = null).
const fn smem(op: u32, dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | op << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25 | offset,
    ]
}

/// VOP1 `op vdst, src0` (`src0`: 0..105 SGPR, 128.. inline, 256.. VGPR).
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `op vdst, src0, vsrc1`.
const fn vop2(op: u32, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    op << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP3 `v_mbcnt_lo_u32_b32 vdst, -1, 0`: the lane's index (a value that
/// differs between lanes).
const fn v_mbcnt_lo(vdst: u8) -> [u32; 2] {
    [0xD400_0000 | 0x365 << 16 | vdst as u32, 0xC1 | 0x80 << 9]
}

/// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0`.
const fn buffer_store_dword(vdata: u8, srsrc: u8) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

const V_MOV: u16 = 0x001;
const V_READFIRSTLANE: u16 = 0x002;
const V_ADD_NC_U32: u32 = 0x25;

/// A console program of `stage` with 4 root constants in `s0..s3` and a
/// table (user data `s4`) holding a raw UAV (dword 0, loaded to `s[8:11]`)
/// and a raw SRV (dword 8, loaded to `s[12:15]`): runs `body`, then stores
/// `v0` through the UAV. Lowered; returns its calls.
fn lower_program(stage: HwStage, body: &[u32]) -> Vec<(String, Vec<CallArg>)> {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend(smem(0x02, 8, 4, 0)); // s_load_dwordx4 s[8:11], s[4:5], 0
    words.extend(smem(0x02, 12, 4, 32)); // s_load_dwordx4 s[12:15], s[4:5], 32
    words.extend_from_slice(body);
    words.extend(buffer_store_dword(0, 8));
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    // The encodings above are the instructions they are named for.
    let names: Vec<String> = gfx10::decode(&code)
        .expect("decode")
        .iter()
        .filter_map(|i| i.name().map(str::to_owned))
        .collect();
    assert_eq!(
        names.last().map(String::as_str),
        Some("s_endpgm"),
        "{names:?}"
    );
    let table = |kind, dword| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: dword,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    let native = NativeProgram {
        stage,
        wave64: stage == HwStage::Ps,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![table(ResourceType::Uav, 0), table(ResourceType::Srv, 8)],
        io: match stage {
            HwStage::Ps => StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                patches: Vec::new(),
            },
            _ => StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
                threads: [64, 1, 1],
            }),
        },
        code,
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");
    LAST_CALLS.with(|c| c.borrow().clone())
}

/// The masks of the `rawBufferLoad`s through a view picked from the heap
/// (a table's SRV; the host's own tables are root views), in order.
fn heap_load_masks(calls: &[(String, Vec<CallArg>)]) -> Vec<i64> {
    // A handle: through `annotateHandle` to the call that made it.
    let made = |mut n: usize| loop {
        match (calls[n].0.as_str(), calls[n].1.get(1)) {
            ("dx.op.annotateHandle", Some(&CallArg::Call(m))) => n = m,
            _ => return calls[n].0.as_str(),
        }
    };
    calls
        .iter()
        .filter(|(name, _)| name.starts_with("dx.op.rawBufferLoad"))
        .filter(|(_, args)| {
            matches!(args[1], CallArg::Call(h) if made(h) == "dx.op.createHandleFromHeap")
        })
        .map(|(_, args)| match args[4] {
            CallArg::Int(mask) => mask,
            a => panic!("a mask that is no constant: {a:?}"),
        })
        .collect()
}

#[test]
fn scalar_buffer_loads_read_four_dwords_at_a_time() {
    // s_buffer_load_dword, _x2, _x4, _x8, _x16 s[16..], s[12:15], 0; then
    // every dword summed into v0 (so each is read).
    for (op, count, masks) in [
        (0x08, 1u8, vec![0x1]),
        (0x09, 2, vec![0x3]),
        (0x0A, 4, vec![0xF]),
        (0x0B, 8, vec![0xF, 0xF]),
        (0x0C, 16, vec![0xF, 0xF, 0xF, 0xF]),
    ] {
        let mut body = smem(op, 16, 12, 0).to_vec();
        body.push(vop1(V_MOV, 0, 16));
        for k in 1..count {
            body.push(vop2(V_ADD_NC_U32, 0, u16::from(16 + k), 0));
        }
        let calls = lower_program(HwStage::Cs, &body);
        assert_eq!(heap_load_masks(&calls), masks, "{count} dwords");
    }
}

#[test]
fn a_partial_last_group_loads_only_its_dwords() {
    // Two loads of three dwords' worth: x2 at 0 and x1 at 8, then x4 at 16
    // read as 2 + 1 + 4 dwords, each load its own group.
    let mut body = smem(0x09, 16, 12, 0).to_vec();
    body.extend(smem(0x08, 18, 12, 8));
    body.extend(smem(0x0A, 20, 12, 16));
    body.push(vop1(V_MOV, 0, 16));
    for s in 17..24u16 {
        body.push(vop2(V_ADD_NC_U32, 0, s, 0));
    }
    let calls = lower_program(HwStage::Cs, &body);
    assert_eq!(heap_load_masks(&calls), vec![0x3, 0x1, 0xF]);
}

/// How many `isHelperLane` calls a program makes.
fn helper_asks(calls: &[(String, Vec<CallArg>)]) -> usize {
    calls
        .iter()
        .filter(|(name, _)| name.starts_with("dx.op.isHelperLane"))
        .count()
}

/// `v1` = the lane's index, then `v_readfirstlane_b32 s20, v1` (inside a
/// three-pass loop if `looped`), `v0 = s20`.
fn first_lane_body(looped: bool) -> Vec<u32> {
    let mut body = v_mbcnt_lo(1).to_vec();
    if looped {
        body.push(s_mov_b32(21, 0x83)); // s21 = 3
        // loop: readfirstlane; s21 -= 1; s21 != 0 ? loop
        body.push(vop1(V_READFIRSTLANE, 20, 257));
        body.push(s_sub_u32(21, 21, 0x81));
        body.push(s_cmp_lg_u32(21, 0x80));
        body.push(s_cbranch_scc1(-4));
    } else {
        body.push(vop1(V_READFIRSTLANE, 20, 257));
    }
    body.push(vop1(V_MOV, 0, 20));
    body
}

#[test]
fn helper_lanes_take_their_own_value_only_inside_a_loop() {
    assert_eq!(
        helper_asks(&lower_program(HwStage::Ps, &first_lane_body(false))),
        0,
        "outside a loop"
    );
    assert!(
        helper_asks(&lower_program(HwStage::Ps, &first_lane_body(true))) > 0,
        "inside a loop"
    );
    // Not a pixel program: never.
    assert_eq!(
        helper_asks(&lower_program(HwStage::Cs, &first_lane_body(true))),
        0,
        "compute"
    );
}
