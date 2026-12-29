//! VP9 概率模型、压缩头里的概率更新，以及帧末概率自适应。
#![allow(clippy::needless_range_loop)]

use super::rc::{update_prob, RangeCoder};
use super::tables;
use tables::*;

pub const TX_4X4: usize = 0;
pub const TX_8X8: usize = 1;
pub const TX_16X16: usize = 2;
pub const TX_32X32: usize = 3;
pub const TX_SWITCHABLE: usize = 4;

pub const FILTER_8TAP_SMOOTH: usize = 0;
pub const FILTER_8TAP_REGULAR: usize = 1;
pub const FILTER_8TAP_SHARP: usize = 2;
pub const FILTER_BILINEAR: usize = 3;
pub const FILTER_SWITCHABLE: usize = 4;

pub const PRED_SINGLEREF: usize = 0;
pub const PRED_COMPREF: usize = 1;
pub const PRED_SWITCHABLE: usize = 2;

pub const NEARESTMV: usize = 10;
pub const NEARMV: usize = 11;
pub const ZEROMV: usize = 12;
pub const NEWMV: usize = 13;

pub const PARTITION_NONE: usize = 0;
pub const PARTITION_H: usize = 1;
pub const PARTITION_V: usize = 2;
pub const PARTITION_SPLIT: usize = 3;

pub const BS_64x64: usize = 0;
pub const BS_64x32: usize = 1;
pub const BS_32x64: usize = 2;
pub const BS_32x32: usize = 3;
pub const BS_32x16: usize = 4;
pub const BS_16x32: usize = 5;
pub const BS_16x16: usize = 6;
pub const BS_16x8: usize = 7;
pub const BS_8x16: usize = 8;
pub const BS_8x8: usize = 9;
pub const BS_8x4: usize = 10;
pub const BS_4x8: usize = 11;
pub const BS_4x4: usize = 12;

#[derive(Clone, Copy, Default)]
pub struct MvCompProbs {
    pub sign: u8,
    pub classes: [u8; 10],
    pub class0: u8,
    pub bits: [u8; 10],
    pub class0_fp: [[u8; 3]; 2],
    pub fp: [u8; 3],
    pub class0_hp: u8,
    pub hp: u8,
}

#[derive(Clone, Copy)]
pub struct ProbContext {
    pub y_mode: [[u8; 9]; 4],
    pub uv_mode: [[u8; 9]; 10],
    pub filter: [[u8; 2]; 4],
    pub mv_mode: [[u8; 3]; 7],
    pub intra: [u8; 4],
    pub comp: [u8; 5],
    pub single_ref: [[u8; 2]; 5],
    pub comp_ref: [u8; 5],
    pub tx32p: [[u8; 3]; 2],
    pub tx16p: [[u8; 2]; 2],
    pub tx8p: [u8; 2],
    pub skip: [u8; 3],
    pub mv_joint: [u8; 3],
    pub mv_comp: [MvCompProbs; 2],
    pub partition: [[[u8; 3]; 4]; 4],
}

pub type CoefProbs3 = [[[[[[u8; 3]; 6]; 6]; 2]; 2]; 4];
pub type CoefProbs11 = [[[[[[u8; 11]; 6]; 6]; 2]; 2]; 4];

#[derive(Clone)]
pub struct ProbCtx {
    pub p: ProbContext,
    pub coef: CoefProbs3,
}

impl Default for ProbCtx {
    fn default() -> Self {
        Self { p: DEFAULT_PROBS, coef: DEFAULT_COEF_PROBS }
    }
}

#[derive(Clone)]
pub struct ProbState {
    pub p: ProbContext,
    pub coef: CoefProbs11,
}

impl ProbState {
    pub fn new() -> Self {
        Self { p: DEFAULT_PROBS, coef: [[[[[[0u8; 11]; 6]; 6]; 2]; 2]; 4] }
    }
}

#[derive(Clone)]
pub struct ProbCounts {
    pub y_mode: [[u32; 10]; 4],
    pub uv_mode: [[u32; 10]; 10],
    pub filter: [[u32; 3]; 4],
    pub mv_mode: [[u32; 4]; 7],
    pub intra: [[u32; 2]; 4],
    pub comp: [[u32; 2]; 5],
    pub single_ref: [[[u32; 2]; 2]; 5],
    pub comp_ref: [[u32; 2]; 5],
    pub tx32p: [[u32; 4]; 2],
    pub tx16p: [[u32; 3]; 2],
    pub tx8p: [[u32; 2]; 2],
    pub skip: [[u32; 2]; 3],
    pub mv_joint: [u32; 4],
    pub mv_comp: [MvCompCounts; 2],
    pub partition: [[[u32; 4]; 4]; 4],
    pub coef: [[[[[[u32; 3]; 6]; 6]; 2]; 2]; 4],
    pub eob: [[[[[[u32; 2]; 6]; 6]; 2]; 2]; 4],
}

#[derive(Clone, Default)]
pub struct MvCompCounts {
    pub sign: [u32; 2],
    pub classes: [u32; 11],
    pub class0: [u32; 2],
    pub bits: [[u32; 2]; 10],
    pub class0_fp: [[u32; 4]; 2],
    pub fp: [u32; 4],
    pub class0_hp: [u32; 2],
    pub hp: [u32; 2],
}

impl Default for ProbCounts {
    fn default() -> Self {
        // 全部清零
        Self {
            y_mode: [[0; 10]; 4],
            uv_mode: [[0; 10]; 10],
            filter: [[0; 3]; 4],
            mv_mode: [[0; 4]; 7],
            intra: [[0; 2]; 4],
            comp: [[0; 2]; 5],
            single_ref: [[[0; 2]; 2]; 5],
            comp_ref: [[0; 2]; 5],
            tx32p: [[0; 4]; 2],
            tx16p: [[0; 3]; 2],
            tx8p: [[0; 2]; 2],
            skip: [[0; 2]; 3],
            mv_joint: [0; 4],
            mv_comp: [MvCompCounts::default(), MvCompCounts::default()],
            partition: [[[0; 4]; 4]; 4],
            coef: [[[[[[0; 3]; 6]; 6]; 2]; 2]; 4],
            eob: [[[[[[0; 2]; 6]; 6]; 2]; 2]; 4],
        }
    }
}

#[derive(Clone)]
pub struct Vp9Header {
    pub profile: u8,
    pub keyframe: bool,
    pub invisible: bool,
    pub errorres: bool,
    pub intraonly: bool,
    pub resetctx: u8,
    pub refreshrefmask: u8,
    pub highprecisionmvs: bool,
    pub filtermode: usize,
    pub allowcompinter: bool,
    pub refreshctx: bool,
    pub parallelmode: bool,
    pub framectxid: usize,
    pub use_last_frame_mvs: bool,
    pub refidx: [usize; 3],
    pub signbias: [bool; 3],
    pub fixcompref: usize,
    pub varcompref: [usize; 2],
    pub filter_level: u8,
    pub sharpness: u8,
    pub lf_delta_enabled: bool,
    pub lf_delta_updated: bool,
    pub lf_delta_mode: [i8; 2],
    pub lf_delta_ref: [i8; 4],
    pub yac_qi: u8,
    pub ydc_qdelta: i8,
    pub uvdc_qdelta: i8,
    pub uvac_qdelta: i8,
    pub lossless: bool,
    pub seg_enabled: bool,
    pub seg_temporal: bool,
    pub seg_absolute_vals: bool,
    pub seg_update_map: bool,
    pub seg_prob: [u8; 7],
    pub seg_pred_prob: [u8; 3],
    pub seg_feat: [SegFeat; 8],
    pub txfmmode: usize,
    pub comppredmode: usize,
    pub log2_tile_cols: u32,
    pub log2_tile_rows: u32,
    pub tile_cols: usize,
    pub tile_rows: usize,
    pub compressed_header_size: usize,
    pub uncompressed_header_size: usize,
    pub width: usize,
    pub height: usize,
    pub sb_cols: usize,
    pub sb_rows: usize,
    pub cols: usize,
    pub rows: usize,
    pub show_existing: bool,
    pub show_existing_idx: usize,
    pub last_keyframe: bool,
    pub mvscale: [[u16; 2]; 3],
    pub mvstep: [[u8; 2]; 3],
}

#[derive(Clone, Copy, Default)]
pub struct SegFeat {
    pub q_enabled: bool,
    pub lf_enabled: bool,
    pub ref_enabled: bool,
    pub skip_enabled: bool,
    pub ref_val: u8,
    pub q_val: i16,
    pub lf_val: i8,
    pub qmul: [[i16; 2]; 2],
    pub lflvl: [[u8; 2]; 4],
}

fn clip_uint(v: i32, bits: u32) -> i32 {
    let max = (1i32 << bits) - 1;
    v.clamp(0, max)
}

/// 解析压缩头：读 txfm / 系数 / 模式概率的更新，并把 `prob` 置成本帧的最终概率。
pub fn read_compressed_header(c: &mut RangeCoder, hdr: &mut Vp9Header, prob: &mut ProbState, ctx: &[ProbCtx; 4]) -> Result<(), String> {
    let c_id = hdr.framectxid;
    prob.p = ctx[c_id].p;

    // marker bit
    if c.get_prob(128) != 0 {
        return Err("vp9: marker bit was set".into());
    }

    if hdr.lossless {
        hdr.txfmmode = TX_4X4;
    } else {
        hdr.txfmmode = c.get_uint(2) as usize;
        if hdr.txfmmode == 3 {
            hdr.txfmmode += c.get_bit() as usize;
        }
    }
    let txfmmode = hdr.txfmmode;

    if txfmmode == TX_SWITCHABLE {
        for i in 0..2 {
            if c.get_prob(252) != 0 {
                prob.p.tx8p[i] = update_prob(c, prob.p.tx8p[i] as i32);
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                if c.get_prob(252) != 0 {
                    prob.p.tx16p[i][j] = update_prob(c, prob.p.tx16p[i][j] as i32);
                }
            }
        }
        for i in 0..2 {
            for j in 0..3 {
                if c.get_prob(252) != 0 {
                    prob.p.tx32p[i][j] = update_prob(c, prob.p.tx32p[i][j] as i32);
                }
            }
        }
    }

    // coef updates: tx = 0..=txfmmode (TX_SWITCHABLE 时 4 表示四个都要更新)
    let max_tx = if txfmmode == TX_SWITCHABLE { 3 } else { txfmmode };
    for i in 0..=max_tx {
        let has_update = c.get_bit() != 0;
        for j in 0..2 {
            for k in 0..2 {
                for l in 0..6 {
                    for m in 0..6 {
                        if l == 0 && m >= 3 {
                            break;
                        }
                        let r = &ctx[c_id].coef[i][j][k][l][m];
                        let dst = &mut prob.coef[i][j][k][l][m];
                        if has_update {
                            for n in 0..3 {
                                if c.get_prob(252) != 0 {
                                    dst[n] = update_prob(c, r[n] as i32);
                                } else {
                                    dst[n] = r[n];
                                }
                            }
                        } else {
                            dst[..3].copy_from_slice(&r[..]);
                        }
                        let p2 = dst[2] as usize;
                        dst[3..11].copy_from_slice(&MODEL_PARETO8[p2]);
                    }
                }
            }
        }
        if txfmmode == i {
            break;
        }
    }

    for i in 0..3 {
        if c.get_prob(252) != 0 {
            prob.p.skip[i] = update_prob(c, prob.p.skip[i] as i32);
        }
    }

    if !hdr.keyframe && !hdr.intraonly {
        for i in 0..7 {
            for j in 0..3 {
                if c.get_prob(252) != 0 {
                    prob.p.mv_mode[i][j] = update_prob(c, prob.p.mv_mode[i][j] as i32);
                }
            }
        }
        if hdr.filtermode == FILTER_SWITCHABLE {
            for i in 0..4 {
                for j in 0..2 {
                    if c.get_prob(252) != 0 {
                        prob.p.filter[i][j] = update_prob(c, prob.p.filter[i][j] as i32);
                    }
                }
            }
        }
        for i in 0..4 {
            if c.get_prob(252) != 0 {
                prob.p.intra[i] = update_prob(c, prob.p.intra[i] as i32);
            }
        }
        if hdr.allowcompinter {
            let mut cm = c.get_bit() as usize;
            if cm != 0 {
                cm += c.get_bit() as usize;
            }
            hdr.comppredmode = cm;
            if cm == PRED_SWITCHABLE {
                for i in 0..5 {
                    if c.get_prob(252) != 0 {
                        prob.p.comp[i] = update_prob(c, prob.p.comp[i] as i32);
                    }
                }
            }
        } else {
            hdr.comppredmode = PRED_SINGLEREF;
        }
        if hdr.comppredmode != PRED_COMPREF {
            for i in 0..5 {
                if c.get_prob(252) != 0 {
                    prob.p.single_ref[i][0] = update_prob(c, prob.p.single_ref[i][0] as i32);
                }
                if c.get_prob(252) != 0 {
                    prob.p.single_ref[i][1] = update_prob(c, prob.p.single_ref[i][1] as i32);
                }
            }
        }
        if hdr.comppredmode != PRED_SINGLEREF {
            for i in 0..5 {
                if c.get_prob(252) != 0 {
                    prob.p.comp_ref[i] = update_prob(c, prob.p.comp_ref[i] as i32);
                }
            }
        }
        for i in 0..4 {
            for j in 0..9 {
                if c.get_prob(252) != 0 {
                    prob.p.y_mode[i][j] = update_prob(c, prob.p.y_mode[i][j] as i32);
                }
            }
        }
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..3 {
                    if c.get_prob(252) != 0 {
                        let bl = 3 - i;
                        prob.p.partition[bl][j][k] = update_prob(c, prob.p.partition[bl][j][k] as i32);
                    }
                }
            }
        }
        for i in 0..3 {
            if c.get_prob(252) != 0 {
                prob.p.mv_joint[i] = ((c.get_uint(7) << 1) | 1) as u8;
            }
        }
        for i in 0..2 {
            if c.get_prob(252) != 0 {
                prob.p.mv_comp[i].sign = ((c.get_uint(7) << 1) | 1) as u8;
            }
            for j in 0..10 {
                if c.get_prob(252) != 0 {
                    prob.p.mv_comp[i].classes[j] = ((c.get_uint(7) << 1) | 1) as u8;
                }
            }
            if c.get_prob(252) != 0 {
                prob.p.mv_comp[i].class0 = ((c.get_uint(7) << 1) | 1) as u8;
            }
            for j in 0..10 {
                if c.get_prob(252) != 0 {
                    prob.p.mv_comp[i].bits[j] = ((c.get_uint(7) << 1) | 1) as u8;
                }
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..3 {
                    if c.get_prob(252) != 0 {
                        prob.p.mv_comp[i].class0_fp[j][k] = ((c.get_uint(7) << 1) | 1) as u8;
                    }
                }
            }
            for j in 0..3 {
                if c.get_prob(252) != 0 {
                    prob.p.mv_comp[i].fp[j] = ((c.get_uint(7) << 1) | 1) as u8;
                }
            }
        }
        if hdr.highprecisionmvs {
            for i in 0..2 {
                if c.get_prob(252) != 0 {
                    prob.p.mv_comp[i].class0_hp = ((c.get_uint(7) << 1) | 1) as u8;
                }
                if c.get_prob(252) != 0 {
                    prob.p.mv_comp[i].hp = ((c.get_uint(7) << 1) | 1) as u8;
                }
            }
        }
    }
    Ok(())
}

pub fn fill_seg_qmul_lflvl(hdr: &mut Vp9Header) {
    let n = if hdr.seg_enabled { 8 } else { 1 };
    let bpp_index = 0usize;
    for i in 0..n {
        let qyac = if hdr.seg_enabled && hdr.seg_feat[i].q_enabled {
            if hdr.seg_absolute_vals {
                clip_uint(hdr.seg_feat[i].q_val as i32, 8)
            } else {
                clip_uint(hdr.yac_qi as i32 + hdr.seg_feat[i].q_val as i32, 8)
            }
        } else {
            clip_uint(hdr.yac_qi as i32, 8)
        };
        let qydc = clip_uint(qyac + hdr.ydc_qdelta as i32, 8);
        let quvdc = clip_uint(qyac + hdr.uvdc_qdelta as i32, 8);
        let quvac = clip_uint(qyac + hdr.uvac_qdelta as i32, 8);
        hdr.seg_feat[i].qmul[0][0] = DC_QLOOKUP[bpp_index][qydc as usize];
        hdr.seg_feat[i].qmul[0][1] = AC_QLOOKUP[bpp_index][qyac as usize];
        hdr.seg_feat[i].qmul[1][0] = DC_QLOOKUP[bpp_index][quvdc as usize];
        hdr.seg_feat[i].qmul[1][1] = AC_QLOOKUP[bpp_index][quvac as usize];

        let sh = if hdr.filter_level >= 32 { 1 } else { 0 };
        let lflvl = if hdr.seg_enabled && hdr.seg_feat[i].lf_enabled {
            if hdr.seg_absolute_vals {
                clip_uint(hdr.seg_feat[i].lf_val as i32, 6)
            } else {
                clip_uint(hdr.filter_level as i32 + hdr.seg_feat[i].lf_val as i32, 6)
            }
        } else {
            hdr.filter_level as i32
        };
        if hdr.lf_delta_enabled {
            hdr.seg_feat[i].lflvl[0][0] = clip_uint(lflvl + hdr.lf_delta_ref[0] as i32 * (1 << sh), 6) as u8;
            hdr.seg_feat[i].lflvl[0][1] = hdr.seg_feat[i].lflvl[0][0];
            for j in 1..4 {
                let v0 = lflvl + (hdr.lf_delta_ref[j] as i32 + hdr.lf_delta_mode[0] as i32) * (1 << sh);
                let v1 = lflvl + (hdr.lf_delta_ref[j] as i32 + hdr.lf_delta_mode[1] as i32) * (1 << sh);
                hdr.seg_feat[i].lflvl[j][0] = clip_uint(v0, 6) as u8;
                hdr.seg_feat[i].lflvl[j][1] = clip_uint(v1, 6) as u8;
            }
        } else {
            for j in 0..4 {
                hdr.seg_feat[i].lflvl[j][0] = lflvl as u8;
                hdr.seg_feat[i].lflvl[j][1] = lflvl as u8;
            }
        }
    }
}

#[inline]
fn adapt_prob(p: &mut u8, ct0: u32, ct1: u32, max_count: u32, update_factor: u32) {
    let ct = ct0 + ct1;
    if ct == 0 {
        return;
    }
    let count = ct.min(max_count);
    let factor = (update_factor * count) / max_count;
    let p1 = *p as i32;
    let p2 = ((((ct0 as i64) << 8) + (ct >> 1) as i64) / ct as i64).clamp(1, 255) as i32;
    *p = (p1 + (((p2 - p1) * factor as i32 + 128) >> 8)) as u8;
}

/// 帧末概率自适应（仅当 refreshctx && !parallelmode）。
pub fn adapt_probs(hdr: &Vp9Header, ctx: &mut [ProbCtx; 4], cur: &ProbState, counts: &ProbCounts) {
    let id = hdr.framectxid;
    let uf = if hdr.keyframe || hdr.intraonly || !hdr.last_keyframe { 112 } else { 128 };

    // 系数
    for i in 0..4 {
        for j in 0..2 {
            for k in 0..2 {
                for l in 0..6 {
                    for m in 0..6 {
                        if l == 0 && m >= 3 {
                            break;
                        }
                        let pp = &mut ctx[id].coef[i][j][k][l][m];
                        let e = counts.eob[i][j][k][l][m];
                        let c = counts.coef[i][j][k][l][m];
                        adapt_prob(&mut pp[0], e[0], e[1], 24, uf);
                        adapt_prob(&mut pp[1], c[0], c[1] + c[2], 24, uf);
                        adapt_prob(&mut pp[2], c[1], c[2], 24, uf);
                    }
                }
            }
        }
    }

    if hdr.keyframe || hdr.intraonly {
        let p = &mut ctx[id].p;
        p.skip = cur.p.skip;
        p.tx32p = cur.p.tx32p;
        p.tx16p = cur.p.tx16p;
        p.tx8p = cur.p.tx8p;
        return;
    }

    let p = &mut ctx[id].p;
    for i in 0..3 {
        adapt_prob(&mut p.skip[i], counts.skip[i][0], counts.skip[i][1], 20, 128);
    }
    for i in 0..4 {
        adapt_prob(&mut p.intra[i], counts.intra[i][0], counts.intra[i][1], 20, 128);
    }
    if hdr.comppredmode == PRED_SWITCHABLE {
        for i in 0..5 {
            adapt_prob(&mut p.comp[i], counts.comp[i][0], counts.comp[i][1], 20, 128);
        }
    }
    if hdr.comppredmode != PRED_SINGLEREF {
        for i in 0..5 {
            adapt_prob(&mut p.comp_ref[i], counts.comp_ref[i][0], counts.comp_ref[i][1], 20, 128);
        }
    }
    if hdr.comppredmode != PRED_COMPREF {
        for i in 0..5 {
            adapt_prob(&mut p.single_ref[i][0], counts.single_ref[i][0][0], counts.single_ref[i][0][1], 20, 128);
            adapt_prob(&mut p.single_ref[i][1], counts.single_ref[i][1][0], counts.single_ref[i][1][1], 20, 128);
        }
    }
    for i in 0..4 {
        for j in 0..4 {
            let c = counts.partition[i][j];
            adapt_prob(&mut p.partition[i][j][0], c[0], c[1] + c[2] + c[3], 20, 128);
            adapt_prob(&mut p.partition[i][j][1], c[1], c[2] + c[3], 20, 128);
            adapt_prob(&mut p.partition[i][j][2], c[2], c[3], 20, 128);
        }
    }
    if hdr.txfmmode == TX_SWITCHABLE {
        for i in 0..2 {
            let c16 = counts.tx16p[i];
            let c32 = counts.tx32p[i];
            adapt_prob(&mut p.tx8p[i], counts.tx8p[i][0], counts.tx8p[i][1], 20, 128);
            adapt_prob(&mut p.tx16p[i][0], c16[0], c16[1] + c16[2], 20, 128);
            adapt_prob(&mut p.tx16p[i][1], c16[1], c16[2], 20, 128);
            adapt_prob(&mut p.tx32p[i][0], c32[0], c32[1] + c32[2] + c32[3], 20, 128);
            adapt_prob(&mut p.tx32p[i][1], c32[1], c32[2] + c32[3], 20, 128);
            adapt_prob(&mut p.tx32p[i][2], c32[2], c32[3], 20, 128);
        }
    }
    if hdr.filtermode == FILTER_SWITCHABLE {
        for i in 0..4 {
            let c = counts.filter[i];
            adapt_prob(&mut p.filter[i][0], c[0], c[1] + c[2], 20, 128);
            adapt_prob(&mut p.filter[i][1], c[1], c[2], 20, 128);
        }
    }
    for i in 0..7 {
        let c = counts.mv_mode[i];
        adapt_prob(&mut p.mv_mode[i][0], c[2], c[1] + c[0] + c[3], 20, 128);
        adapt_prob(&mut p.mv_mode[i][1], c[0], c[1] + c[3], 20, 128);
        adapt_prob(&mut p.mv_mode[i][2], c[1], c[3], 20, 128);
    }
    {
        let c = counts.mv_joint;
        adapt_prob(&mut p.mv_joint[0], c[0], c[1] + c[2] + c[3], 20, 128);
        adapt_prob(&mut p.mv_joint[1], c[1], c[2] + c[3], 20, 128);
        adapt_prob(&mut p.mv_joint[2], c[2], c[3], 20, 128);
    }
    for i in 0..2 {
        adapt_prob(&mut p.mv_comp[i].sign, counts.mv_comp[i].sign[0], counts.mv_comp[i].sign[1], 20, 128);
        let c = counts.mv_comp[i].classes;
        let mut sum = c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7] + c[8] + c[9] + c[10];
        adapt_prob(&mut p.mv_comp[i].classes[0], c[0], sum, 20, 128);
        sum -= c[1];
        adapt_prob(&mut p.mv_comp[i].classes[1], c[1], sum, 20, 128);
        sum -= c[2] + c[3];
        adapt_prob(&mut p.mv_comp[i].classes[2], c[2] + c[3], sum, 20, 128);
        adapt_prob(&mut p.mv_comp[i].classes[3], c[2], c[3], 20, 128);
        sum -= c[4] + c[5];
        adapt_prob(&mut p.mv_comp[i].classes[4], c[4] + c[5], sum, 20, 128);
        adapt_prob(&mut p.mv_comp[i].classes[5], c[4], c[5], 20, 128);
        sum -= c[6];
        adapt_prob(&mut p.mv_comp[i].classes[6], c[6], sum, 20, 128);
        adapt_prob(&mut p.mv_comp[i].classes[7], c[7] + c[8], c[9] + c[10], 20, 128);
        adapt_prob(&mut p.mv_comp[i].classes[8], c[7], c[8], 20, 128);
        adapt_prob(&mut p.mv_comp[i].classes[9], c[9], c[10], 20, 128);

        adapt_prob(&mut p.mv_comp[i].class0, counts.mv_comp[i].class0[0], counts.mv_comp[i].class0[1], 20, 128);
        for j in 0..10 {
            adapt_prob(&mut p.mv_comp[i].bits[j], counts.mv_comp[i].bits[j][0], counts.mv_comp[i].bits[j][1], 20, 128);
        }
        for j in 0..2 {
            let c = counts.mv_comp[i].class0_fp[j];
            adapt_prob(&mut p.mv_comp[i].class0_fp[j][0], c[0], c[1] + c[2] + c[3], 20, 128);
            adapt_prob(&mut p.mv_comp[i].class0_fp[j][1], c[1], c[2] + c[3], 20, 128);
            adapt_prob(&mut p.mv_comp[i].class0_fp[j][2], c[2], c[3], 20, 128);
        }
        let c = counts.mv_comp[i].fp;
        adapt_prob(&mut p.mv_comp[i].fp[0], c[0], c[1] + c[2] + c[3], 20, 128);
        adapt_prob(&mut p.mv_comp[i].fp[1], c[1], c[2] + c[3], 20, 128);
        adapt_prob(&mut p.mv_comp[i].fp[2], c[2], c[3], 20, 128);
        if hdr.highprecisionmvs {
            adapt_prob(&mut p.mv_comp[i].class0_hp, counts.mv_comp[i].class0_hp[0], counts.mv_comp[i].class0_hp[1], 20, 128);
            adapt_prob(&mut p.mv_comp[i].hp, counts.mv_comp[i].hp[0], counts.mv_comp[i].hp[1], 20, 128);
        }
    }
    for i in 0..4 {
        let c = counts.y_mode[i];
        let s2v = c[1] + c[3] + c[4] + c[5] + c[6] + c[7] + c[8] + c[9];
        let mut sum = c[0] + c[1] + c[3] + c[4] + c[5] + c[6] + c[7] + c[8] + c[9];
        adapt_prob(&mut p.y_mode[i][0], c[2], sum, 20, 128);
        sum -= c[9];
        adapt_prob(&mut p.y_mode[i][1], c[9], sum, 20, 128);
        sum -= c[0];
        adapt_prob(&mut p.y_mode[i][2], c[0], sum, 20, 128);
        let s2 = c[1] + c[4] + c[5];
        sum -= s2;
        adapt_prob(&mut p.y_mode[i][3], s2, sum, 20, 128);
        let s2b = s2 - c[1];
        adapt_prob(&mut p.y_mode[i][4], c[1], s2b, 20, 128);
        adapt_prob(&mut p.y_mode[i][5], c[4], c[5], 20, 128);
        sum -= c[3];
        adapt_prob(&mut p.y_mode[i][6], c[3], sum, 20, 128);
        sum -= c[7];
        adapt_prob(&mut p.y_mode[i][7], c[7], sum, 20, 128);
        adapt_prob(&mut p.y_mode[i][8], c[6], c[8], 20, 128);
        let _ = s2v;
    }
    for i in 0..10 {
        let c = counts.uv_mode[i];
        let mut sum = c[0] + c[1] + c[3] + c[4] + c[5] + c[6] + c[7] + c[8] + c[9];
        adapt_prob(&mut p.uv_mode[i][0], c[2], sum, 20, 128);
        sum -= c[9];
        adapt_prob(&mut p.uv_mode[i][1], c[9], sum, 20, 128);
        sum -= c[0];
        adapt_prob(&mut p.uv_mode[i][2], c[0], sum, 20, 128);
        let s2 = c[1] + c[4] + c[5];
        sum -= s2;
        adapt_prob(&mut p.uv_mode[i][3], s2, sum, 20, 128);
        let s2b = s2 - c[1];
        adapt_prob(&mut p.uv_mode[i][4], c[1], s2b, 20, 128);
        adapt_prob(&mut p.uv_mode[i][5], c[4], c[5], 20, 128);
        sum -= c[3];
        adapt_prob(&mut p.uv_mode[i][6], c[3], sum, 20, 128);
        sum -= c[7];
        adapt_prob(&mut p.uv_mode[i][7], c[7], sum, 20, 128);
        adapt_prob(&mut p.uv_mode[i][8], c[6], c[8], 20, 128);
    }
}
