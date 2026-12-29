//! **自研 VP8 软解**（Profile 0，8bit 4:2:0）。
//!
//! 流程与 VP8 规范 / FFmpeg 参考实现对齐：帧标签与未压缩头 → 压缩头（分段、
//! 环路滤波参数、量化、参考帧更新、概率更新）→ 宏块模式与运动矢量 → 系数
//! （token 分区）→ 帧内/帧间预测与逆变换 → 帧末环路滤波。

mod lpf;
mod mc;
mod predict;
mod rc;
mod tables;

use std::sync::Arc;

use me_core::{MediaError, Result};

use crate::video::pool;
use crate::{VideoDecoder, VideoFrame};
use mc::Mv;
use rc::RangeCoder;
use tables::*;

const MODE_I4X4: u8 = 4;
const MVMODE_ZERO: u8 = 5;
const MVMODE_MV: u8 = 6;
const MVMODE_SPLIT: u8 = 7;

const SPLIT_16X8: u8 = 0;
const SPLIT_8X16: u8 = 1;
const SPLIT_8X8: u8 = 2;
const SPLIT_4X4: u8 = 3;
const SPLIT_NONE: u8 = 4;

const FRAME_CURRENT: i8 = 0;
const FRAME_PREVIOUS: i8 = 1;
const FRAME_GOLDEN: i8 = 2;
const FRAME_GOLDEN2: i8 = 3;
const FRAME_NONE: i8 = -1;

#[derive(Clone)]
struct ProbState {
    segmentid: [u8; 3],
    mbskip: u8,
    intra: u8,
    last: u8,
    golden: u8,
    pred16x16: [u8; 4],
    pred8x8c: [u8; 3],
    token: [[[[u8; 11]; 3]; 16]; 4],
    mvc: [[u8; 19]; 2],
    scan: [usize; 16],
}

impl Default for ProbState {
    fn default() -> Self {
        Self {
            segmentid: [255; 3],
            mbskip: 0,
            intra: 0,
            last: 0,
            golden: 0,
            pred16x16: [0; 4],
            pred8x8c: [0; 3],
            token: [[[[0; 11]; 3]; 16]; 4],
            mvc: [[0; 19]; 2],
            scan: ZIGZAG_SCAN,
        }
    }
}

impl ProbState {
    fn reset_keyframe_tables(&mut self) {
        for ctx in 0..4 {
            for pos in 0..16 {
                let band = VP8_COEFF_BAND[pos] as usize;
                self.token[ctx][pos] = VP8_TOKEN_DEFAULT_PROBS[ctx][band];
            }
        }
        self.pred16x16 = VP8_PRED16X16_PROB_INTER;
        self.pred8x8c = VP8_PRED8X8C_PROB_INTER;
        self.mvc = VP8_MV_DEFAULT_PROB;
        self.scan = ZIGZAG_SCAN;
    }
}

#[derive(Clone, Default)]
struct Segmentation {
    enabled: bool,
    update_map: bool,
    absolute_vals: bool,
    base_quant: [i8; 4],
    filter_level: [i8; 4],
}

#[derive(Clone, Default)]
struct LfDelta {
    enabled: bool,
    ref_delta: [i16; 4],
    mode_delta: [i16; 8],
}

#[derive(Clone, Copy, Default)]
struct QMat {
    luma: [i16; 2],
    luma_dc: [i16; 2],
    chroma: [i16; 2],
}

#[derive(Clone, Copy, Default)]
struct Mb {
    segment: u8,
    skip: bool,
    mode: u8,
    ref_frame: u8,
    chroma_mode: u8,
    partitioning: u8,
    mv: Mv,
    bmv: [Mv; 16],
    intra4x4: [u8; 16],
}

#[derive(Clone)]
struct Vp8Image {
    width: usize,
    height: usize,
    y_stride: usize,
    uv_stride: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    seg_map: Vec<u8>,
}

impl Vp8Image {
    fn to_nv12(&self, pts_us: i64) -> VideoFrame {
        let w = self.width;
        let h = self.height;
        // 4:2:0 的色度尺寸是 ceil(w/2) x ceil(h/2)；偶数尺寸时等价于 w*h*3/2，
        // 奇数尺寸时按 FFmpeg 的紧凑 NV12 布局（色度行宽 2*ceil(w/2)）。
        let cw = (w + 1) / 2;
        let ch = (h + 1) / 2;
        let uv_stride = cw * 2;
        let uv_off = w * h;
        let len = uv_off + uv_stride * ch;
        let mut nv12 = pool::take_u8(len).unwrap_or_else(|| vec![0u8; len]);
        for y in 0..h {
            nv12[y * w..y * w + w]
                .copy_from_slice(&self.y[y * self.y_stride..y * self.y_stride + w]);
        }
        for y in 0..ch {
            let src_y = &self.u[y * self.uv_stride..y * self.uv_stride + cw];
            let src_v = &self.v[y * self.uv_stride..y * self.uv_stride + cw];
            let dst = &mut nv12[uv_off + y * uv_stride..uv_off + (y + 1) * uv_stride];
            for x in 0..cw {
                dst[2 * x] = src_y[x];
                dst[2 * x + 1] = src_v[x];
            }
        }
        VideoFrame {
            width: w as u32,
            height: h as u32,
            pts_us,
            nv12,
        }
    }
}

#[derive(Default)]
struct Vp8Decoder {
    width: usize,
    height: usize,
    mb_w: usize,
    mb_h: usize,
    profile: u8,
    keyframe: bool,
    invisible: bool,
    framep: [Option<Arc<Vp8Image>>; 4],
    prob0: ProbState,
    prob1: ProbState,
    seg: Segmentation,
    filter_simple: bool,
    filter_level: u8,
    filter_sharpness: u8,
    lf_delta: LfDelta,
    quants: [QMat; 4],
    mbskip_enabled: bool,
    update_golden: i8,
    update_altref: i8,
    update_last: bool,
    update_probabilities: bool,
    sign_bias: [i8; 4],
}

impl Vp8Decoder {
    fn new() -> Self {
        Self::default()
    }

    fn decode_frame(&mut self, sample: &[u8], pts_us: i64) -> Result<Option<VideoFrame>> {
        if sample.len() < 3 {
            return Err(MediaError::Bitstream("vp8: 帧过短".into()));
        }
        let b0 = sample[0] as usize;
        let b1 = sample[1] as usize;
        let b2 = sample[2] as usize;
        let tag = b0 | (b1 << 8) | (b2 << 16);
        let keyframe = (b0 & 1) == 0;
        let profile = ((b0 >> 1) & 7) as u8;
        let invisible = (b0 & 0x10) == 0;
        let header_size = tag >> 5;

        let mut pos = 3usize;
        let width;
        let height;
        if keyframe {
            if sample.len() < 10 {
                return Err(MediaError::Bitstream("vp8: 关键帧头越界".into()));
            }
            if sample[3..6] != [0x9d, 0x01, 0x2a] {
                return Err(MediaError::Bitstream("vp8: 关键帧起始码错误".into()));
            }
            let frame_w = (u16::from_le_bytes([sample[6], sample[7]]) as usize) & 0x3fff;
            let frame_h = (u16::from_le_bytes([sample[8], sample[9]]) as usize) & 0x3fff;
            width = frame_w;
            height = frame_h;
            if width == 0 || height == 0 || width > 16383 || height > 16383 {
                return Err(MediaError::Bitstream("vp8: 非法帧尺寸".into()));
            }
            pos += 7;
            self.keyframe = true;
            self.update_golden = FRAME_CURRENT;
            self.update_altref = FRAME_CURRENT;
            self.prob0.reset_keyframe_tables();
            self.seg = Segmentation::default();
            self.lf_delta = LfDelta::default();
            self.width = width;
            self.height = height;
            self.mb_w = (width + 15) / 16;
            self.mb_h = (height + 15) / 16;
            self.framep = [None, None, None, None];
        } else {
            self.keyframe = false;
            if self.mb_w == 0 || self.mb_h == 0 {
                return Err(MediaError::Bitstream("vp8: 缺少关键帧".into()));
            }
            width = self.width;
            height = self.height;
        }
        self.profile = profile;
        self.invisible = invisible;

        if header_size == 0 || header_size > sample.len() - pos {
            return Err(MediaError::Bitstream("vp8: 压缩头尺寸越界".into()));
        }
        let header_start = pos;
        pos += header_size;
        let token_data_start = pos;
        if token_data_start > sample.len() {
            return Err(MediaError::Bitstream("vp8: 帧数据越界".into()));
        }

        let mut hc = RangeCoder::new(&sample[header_start..], header_size);

        if keyframe {
            // colorspace / fullrange
            let _colorspace = hc.get_bit();
            let _fullrange = hc.get_bit();
        }

        self.seg.enabled = hc.get_bit() != 0;
        if self.seg.enabled {
            parse_segment_info(&mut hc, &mut self.seg, &mut self.prob0);
        } else {
            self.seg.update_map = false;
        }

        self.filter_simple = hc.get_bit() != 0;
        self.filter_level = hc.get_uint(6) as u8;
        self.filter_sharpness = hc.get_uint(3) as u8;

        self.lf_delta.enabled = hc.get_bit() != 0;
        if self.lf_delta.enabled {
            let update = hc.get_bit() != 0;
            if update {
                update_lf_deltas(&mut hc, &mut self.lf_delta);
            }
        }

        // setup_partitions
        let num_parts = 1usize << hc.get_uint(2);
        let token_data = &sample[token_data_start..];
        let sizes_bytes = 3 * (num_parts - 1);
        if token_data.len() < sizes_bytes {
            return Err(MediaError::Bitstream("vp8: 分区表越界".into()));
        }
        let mut part_starts = Vec::with_capacity(num_parts);
        let mut part_sizes = Vec::with_capacity(num_parts);
        let mut data_off = sizes_bytes;
        let mut remaining = token_data.len() - sizes_bytes;
        for i in 0..num_parts - 1 {
            let sz = (token_data[3 * i] as usize)
                | ((token_data[3 * i + 1] as usize) << 8)
                | ((token_data[3 * i + 2] as usize) << 16);
            if sz > remaining {
                return Err(MediaError::Bitstream("vp8: 分区尺寸非法".into()));
            }
            part_starts.push(data_off);
            part_sizes.push(sz);
            data_off += sz;
            remaining -= sz;
        }
        part_starts.push(data_off);
        part_sizes.push(remaining);

        // quants
        let yac_qi = hc.get_uint(7) as i32;
        let ydc_delta = hc.get_sint(4);
        let y2dc_delta = hc.get_sint(4);
        let y2ac_delta = hc.get_sint(4);
        let uvdc_delta = hc.get_sint(4);
        let uvac_delta = hc.get_sint(4);
        for i in 0..4 {
            let mut base_qi = if self.seg.enabled {
                let mut v = self.seg.base_quant[i] as i32;
                if !self.seg.absolute_vals {
                    v += yac_qi;
                }
                v
            } else {
                yac_qi
            };
            let clip7 = |v: i32| v.clamp(0, 127) as usize;
            let _ = &mut base_qi;
            let q = &mut self.quants[i];
            q.luma[0] = VP8_DC_QLOOKUP[clip7(base_qi + ydc_delta)] as i16;
            q.luma[1] = VP8_AC_QLOOKUP[clip7(base_qi)] as i16;
            q.luma_dc[0] = VP8_DC_QLOOKUP[clip7(base_qi + y2dc_delta)] as i16 * 2;
            let v = (VP8_AC_QLOOKUP[clip7(base_qi + y2ac_delta)] as i32 * 101581) >> 16;
            q.luma_dc[1] = v.max(8) as i16;
            q.chroma[0] = (VP8_DC_QLOOKUP[clip7(base_qi + uvdc_delta)] as i16).min(132);
            q.chroma[1] = VP8_AC_QLOOKUP[clip7(base_qi + uvac_delta)] as i16;
        }

        if !keyframe {
            let update_golden = hc.get_bit() != 0;
            let update_altref = hc.get_bit() != 0;
            self.update_golden = ref_to_update(&mut hc, update_golden, FRAME_GOLDEN);
            self.update_altref = ref_to_update(&mut hc, update_altref, FRAME_GOLDEN2);
            self.sign_bias[2] = hc.get_bit() as i8;
            self.sign_bias[3] = hc.get_bit() as i8;
        }

        self.update_probabilities = hc.get_bit() != 0;
        if !self.update_probabilities {
            self.prob1 = self.prob0.clone();
        }
        self.update_last = if keyframe { true } else { hc.get_bit() != 0 };

        update_token_probs(&mut hc, &mut self.prob0);

        self.mbskip_enabled = hc.get_bit() != 0;
        if self.mbskip_enabled {
            self.prob0.mbskip = hc.get_uint(8) as u8;
        }
        if !keyframe {
            self.prob0.intra = hc.get_uint(8) as u8;
            self.prob0.last = hc.get_uint(8) as u8;
            self.prob0.golden = hc.get_uint(8) as u8;
            if hc.get_bit() != 0 {
                for i in 0..4 {
                    self.prob0.pred16x16[i] = hc.get_uint(8) as u8;
                }
            }
            if hc.get_bit() != 0 {
                for i in 0..3 {
                    self.prob0.pred8x8c[i] = hc.get_uint(8) as u8;
                }
            }
            for i in 0..2 {
                for j in 0..19 {
                    if hc.branchy(VP8_MV_UPDATE_PROB[i][j]) {
                        self.prob0.mvc[i][j] = hc.get_nn() as u8;
                    }
                }
            }
        }

        if !keyframe {
            if self.framep[1].is_none() || self.framep[2].is_none() || self.framep[3].is_none() {
                return Err(MediaError::Bitstream("vp8: 缺少参考帧".into()));
            }
        }

        let mb_w = self.mb_w;
        let mb_h = self.mb_h;
        let pw = mb_w * 16;
        let ph = mb_h * 16;
        let cw = pw / 2;
        let ch = ph / 2;
        let mut img = Vp8Image {
            width,
            height,
            y_stride: pw,
            uv_stride: cw,
            y: vec![0u8; pw * ph],
            u: vec![0u8; cw * ch],
            v: vec![0u8; cw * ch],
            seg_map: vec![0u8; mb_w * mb_h],
        };

        let prev_frame = self.framep[0].clone();
        let prev_seg_owned: Option<Vec<u8>> = prev_frame.as_ref().map(|f| f.seg_map.clone());
        let refs = self.framep.clone();
        let mut prcs: Vec<RangeCoder> = part_starts
            .iter()
            .zip(part_sizes.iter())
            .map(|(&off, &sz)| {
                let start = token_data_start + off;
                RangeCoder::new(&sample[start..], sz)
            })
            .collect();

        let mut mbs = vec![Mb::default(); mb_w * mb_h];
        let mut top_nnz: Vec<[u8; 9]> = vec![[0u8; 9]; mb_w];
        let mut i4x4_top = vec![2u8; mb_w * 4];
        let mbskip_enabled = self.mbskip_enabled;

        for mb_y in 0..mb_h {
            let mut left_nnz = [0u8; 9];
            let mut i4x4_left = [2u8; 4];
            for mb_x in 0..mb_w {
                let idx = mb_y * mb_w + mb_x;
                let left = if mb_x > 0 { mbs[idx - 1] } else { Mb::default() };
                let top = if mb_y > 0 { mbs[idx - mb_w] } else { Mb::default() };
                let topleft = if mb_x > 0 && mb_y > 0 { mbs[idx - mb_w - 1] } else { Mb::default() };

                let mv_min_x = -(((mb_x + 1) as i32) * 64);
                let mv_max_x = ((mb_w - mb_x) as i32) * 64;
                let mv_min_y = -(((mb_y + 1) as i32) * 64);
                let mv_max_y = ((mb_h - mb_y) as i32) * 64;

                let mut mb = decode_mb_mode(
                    &mut hc,
                    &self.prob0,
                    &self.seg,
                    prev_seg_owned.as_deref(),
                    self.keyframe,
                    mb_x,
                    mb_y,
                    mb_w,
                    idx,
                    &left,
                    &top,
                    &topleft,
                    mbskip_enabled,
                    &mut i4x4_top[mb_x * 4..mb_x * 4 + 4],
                    &mut i4x4_left,
                    &self.sign_bias,
                    (mv_min_x, mv_max_x, mv_min_y, mv_max_y),
                );

                let mut blocks: [[[i16; 16]; 4]; 6] = [[[0i16; 16]; 4]; 6];
                let mut dc = [0i16; 16];
                let mut nnz_cache = [[0u8; 4]; 6];
                let initial_skip = mb.skip;
                if !initial_skip {
                    let part_idx = mb_y & (num_parts - 1);
                    let qmat = self.quants[mb.segment as usize];
                    let nnz_total = decode_mb_coeffs(
                        &mut prcs[part_idx],
                        &self.prob0,
                        &mut blocks,
                        &mut dc,
                        &mut nnz_cache,
                        &mut top_nnz[mb_x],
                        &mut left_nnz,
                        &mb,
                        qmat,
                    );
                    if nnz_total == 0 {
                        mb.skip = true;
                    }
                }

                let x0 = mb_x * 16;
                let y0 = mb_y * 16;
                if mb.mode <= MODE_I4X4 {
                    if mb.mode < MODE_I4X4 {
                        predict::predict16x16(&mut img.y, img.y_stride, mb_x, mb_y, mb.mode);
                    } else {
                        for by in 0..4 {
                            for bx in 0..4 {
                                let m = mb.intra4x4[by * 4 + bx];
                                predict::predict4x4(
                                    &mut img.y,
                                    img.y_stride,
                                    mb_x,
                                    mb_y,
                                    bx,
                                    by,
                                    m,
                                );
                                let nnz = nnz_cache[by][bx];
                                if nnz > 0 {
                                    predict::add_residual(
                                        &mut img.y,
                                        img.y_stride,
                                        x0 + bx * 4,
                                        y0 + by * 4,
                                        &blocks[by][bx],
                                        nnz,
                                    );
                                }
                            }
                        }
                    }
                    predict::predict8x8(&mut img.u, img.uv_stride, mb_x, mb_y, mb.chroma_mode);
                    predict::predict8x8(&mut img.v, img.uv_stride, mb_x, mb_y, mb.chroma_mode);
                } else {
                    inter_predict(
                        &refs,
                        &mut img,
                        mb_x,
                        mb_y,
                        &mb,
                        self.profile,
                        mb_w,
                        mb_h,
                    );
                }

                if !mb.skip {
                    if mb.mode != MODE_I4X4 {
                        for by in 0..4 {
                            for bx in 0..4 {
                                let nnz = nnz_cache[by][bx];
                                if nnz > 0 {
                                    predict::add_residual(
                                        &mut img.y,
                                        img.y_stride,
                                        x0 + bx * 4,
                                        y0 + by * 4,
                                        &blocks[by][bx],
                                        nnz,
                                    );
                                }
                            }
                        }
                    }
                    for ch_i in 0..2 {
                        let plane = if ch_i == 0 { &mut img.u } else { &mut img.v };
                        for by in 0..2 {
                            for bx in 0..2 {
                                let bidx = (by << 1) | bx;
                                let nnz = nnz_cache[4 + ch_i][bidx];
                                if nnz > 0 {
                                    predict::add_residual(
                                        plane,
                                        img.uv_stride,
                                        mb_x * 8 + bx * 4,
                                        mb_y * 8 + by * 4,
                                        &blocks[4 + ch_i][bidx],
                                        nnz,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    for i in 0..8 {
                        left_nnz[i] = 0;
                        top_nnz[mb_x][i] = 0;
                    }
                    if mb.mode != MODE_I4X4 && mb.mode != MVMODE_SPLIT {
                        left_nnz[8] = 0;
                        top_nnz[mb_x][8] = 0;
                    }
                }

                img.seg_map[idx] = mb.segment;
                mbs[idx] = mb;
            }
        }

        // 环路滤波（整帧重建完成后按宏块行顺序执行，等价于 FFmpeg 的未滤波顶边备份）。
        // FFmpeg 的 deblock_filter 只由头部 filter.level 决定（为 0 时即使开了
        // segmentation / lf_delta 也整帧不滤波）。
        if self.filter_level > 0 {
            for mb_y in 0..mb_h {
                for mb_x in 0..mb_w {
                    let mb = mbs[mb_y * mb_w + mb_x];
                    let mut fl = if self.seg.enabled {
                        let mut v = self.seg.filter_level[mb.segment as usize] as i32;
                        if !self.seg.absolute_vals {
                            v += self.filter_level as i32;
                        }
                        v
                    } else {
                        self.filter_level as i32
                    };
                    if self.lf_delta.enabled {
                        fl += self.lf_delta.ref_delta[mb.ref_frame as usize] as i32;
                        fl += self.lf_delta.mode_delta[mb.mode as usize] as i32;
                    }
                    let level = fl.clamp(0, 63) as u8;
                    if level == 0 {
                        continue;
                    }
                    let mut il = level as i32;
                    if self.filter_sharpness != 0 {
                        il >>= (self.filter_sharpness as i32 + 3) >> 2;
                        il = il.min(9 - self.filter_sharpness as i32);
                    }
                    il = il.max(1);
                    let fs = lpf::FilterStrength {
                        level,
                        inner_limit: il as u8,
                        inner_filter: !mb.skip || mb.mode == MODE_I4X4 || mb.mode == MVMODE_SPLIT,
                    };
                    lpf::filter_mb(
                        &mut img.y,
                        img.y_stride,
                        &mut img.u,
                        &mut img.v,
                        img.uv_stride,
                        &fs,
                        mb_x,
                        mb_y,
                        self.keyframe,
                        self.filter_simple,
                    );
                }
            }
        }

        if !self.update_probabilities {
            self.prob0 = self.prob1.clone();
        }

        let cur = Arc::new(img);
        let mut next: [Option<Arc<Vp8Image>>; 4] = [None, None, None, None];
        next[0] = Some(cur.clone());
        next[1] = if self.update_last {
            Some(cur.clone())
        } else {
            self.framep[1].clone()
        };
        let select_ref = |r: i8, cur: &Arc<Vp8Image>| -> Option<Arc<Vp8Image>> {
            match r {
                0 => Some(cur.clone()),
                1 => self.framep[1].clone(),
                2 => self.framep[2].clone(),
                3 => self.framep[3].clone(),
                _ => None,
            }
        };
        next[3] = if self.update_altref != FRAME_NONE {
            select_ref(self.update_altref, &cur)
        } else {
            self.framep[3].clone()
        };
        next[2] = if self.update_golden != FRAME_NONE {
            select_ref(self.update_golden, &cur)
        } else {
            self.framep[2].clone()
        };
        self.framep = next;

        if !invisible {
            Ok(Some(cur.to_nv12(pts_us)))
        } else {
            Ok(None)
        }
    }
}

fn parse_segment_info(hc: &mut RangeCoder, seg: &mut Segmentation, prob: &mut ProbState) {
    seg.update_map = hc.get_bit() != 0;
    if hc.get_bit() != 0 {
        seg.absolute_vals = hc.get_bit() != 0;
        for i in 0..4 {
            seg.base_quant[i] = hc.get_sint(7) as i8;
        }
        for i in 0..4 {
            seg.filter_level[i] = hc.get_sint(6) as i8;
        }
    }
    if seg.update_map {
        for i in 0..3 {
            prob.segmentid[i] = if hc.get_bit() != 0 {
                hc.get_uint(8) as u8
            } else {
                255
            };
        }
    }
}

fn update_lf_deltas(hc: &mut RangeCoder, lf: &mut LfDelta) {
    for i in 0..4 {
        if hc.get_bit() != 0 {
            let mut v = hc.get_uint(6) as i16;
            if hc.get_bit() != 0 {
                v = -v;
            }
            lf.ref_delta[i] = v;
        }
    }
    for i in MODE_I4X4 as usize..=MVMODE_SPLIT as usize {
        if hc.get_bit() != 0 {
            let mut v = hc.get_uint(6) as i16;
            if hc.get_bit() != 0 {
                v = -v;
            }
            lf.mode_delta[i] = v;
        }
    }
}

fn ref_to_update(hc: &mut RangeCoder, update: bool, reference: i8) -> i8 {
    if update {
        return FRAME_CURRENT;
    }
    match hc.get_uint(2) {
        1 => FRAME_PREVIOUS,
        2 => {
            if reference == FRAME_GOLDEN {
                FRAME_GOLDEN2
            } else {
                FRAME_GOLDEN
            }
        }
        _ => FRAME_NONE,
    }
}

fn update_token_probs(hc: &mut RangeCoder, prob: &mut ProbState) {
    for i in 0..4 {
        for j in 0..8 {
            for k in 0..3 {
                for l in 0..11 {
                    if hc.branchy(VP8_TOKEN_UPDATE_PROBS[i][j][k][l]) {
                        let p = hc.get_uint(8) as u8;
                        for m in 0..10 {
                            let idx = VP8_COEFF_BAND_INDEXES[j][m];
                            if idx < 0 {
                                break;
                            }
                            prob.token[i][idx as usize][k][l] = p;
                        }
                    }
                }
            }
        }
    }
}

fn decode_intra4x4_keyframe(
    hc: &mut RangeCoder,
    out: &mut [u8; 16],
    top: &mut [u8],
    left: &mut [u8; 4],
) {
    for y in 0..4 {
        for x in 0..4 {
            let probs = &VP8_PRED4X4_PROB_INTRA[top[x] as usize][left[y] as usize];
            let mode = hc.get_tree(&VP8_PRED4X4_TREE, probs) as u8;
            out[y * 4 + x] = mode;
            top[x] = mode;
            left[y] = mode;
        }
    }
}

fn decode_intra4x4_inter(hc: &mut RangeCoder, out: &mut [u8; 16]) {
    for i in 0..16 {
        out[i] = hc.get_tree(&VP8_PRED4X4_TREE, &VP8_PRED4X4_PROB_INTER) as u8;
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_mb_mode(
    hc: &mut RangeCoder,
    prob: &ProbState,
    seg: &Segmentation,
    prev_seg: Option<&[u8]>,
    keyframe: bool,
    mb_x: usize,
    mb_y: usize,
    mb_w: usize,
    idx: usize,
    left: &Mb,
    top: &Mb,
    topleft: &Mb,
    mbskip_enabled: bool,
    i4x4_top4: &mut [u8],
    i4x4_left: &mut [u8; 4],
    sign_bias: &[i8; 4],
    mv_bounds: (i32, i32, i32, i32),
) -> Mb {
    let mut mb = Mb::default();

    let segment = if seg.update_map {
        let bit = hc.get_prob(prob.segmentid[0]) as usize;
        let b2 = hc.get_prob(prob.segmentid[1 + bit]) as usize;
        (b2 + 2 * bit) as u8
    } else if seg.enabled {
        prev_seg.and_then(|s| s.get(idx)).copied().unwrap_or(0)
    } else {
        0
    };
    mb.segment = segment;

    mb.skip = if mbskip_enabled {
        hc.branchy(prob.mbskip)
    } else {
        false
    };

    if keyframe {
        let mode = hc.get_tree(&VP8_PRED16X16_TREE_INTRA, &VP8_PRED16X16_PROB_INTRA) as u8;
        mb.mode = mode;
        mb.ref_frame = FRAME_CURRENT as u8;
        if mode == MODE_I4X4 {
            decode_intra4x4_keyframe(hc, &mut mb.intra4x4, i4x4_top4, i4x4_left);
        } else {
            let mapped = VP8_PRED4X4_MODE[mode as usize];
            for i in 0..4 {
                i4x4_top4[i] = mapped;
                i4x4_left[i] = mapped;
            }
        }
        mb.chroma_mode = hc.get_tree(&VP8_PRED8X8C_TREE, &VP8_PRED8X8C_PROB_INTRA) as u8;
    } else if hc.branchy(prob.intra) {
        // 帧间宏块：先选参考帧，再解码运动矢量模式。
        mb.ref_frame = if hc.branchy(prob.last) {
            if hc.get_prob(prob.golden) != 0 {
                FRAME_GOLDEN2 as u8
            } else {
                FRAME_GOLDEN as u8
            }
        } else {
            FRAME_PREVIOUS as u8
        };
        decode_mvs(
            hc,
            prob,
            &mut mb,
            left,
            top,
            topleft,
            sign_bias,
            mv_bounds,
        );
    } else {
        // 帧内宏块（帧间帧中）
        let mode = hc.get_tree(&VP8_PRED16X16_TREE_INTER, &prob.pred16x16) as u8;
        mb.mode = mode;
        mb.ref_frame = FRAME_CURRENT as u8;
        if mode == MODE_I4X4 {
            decode_intra4x4_inter(hc, &mut mb.intra4x4);
        }
        mb.chroma_mode = hc.get_tree(&VP8_PRED8X8C_TREE, &prob.pred8x8c) as u8;
        mb.partitioning = SPLIT_NONE;
    }
    let _ = (mb_x, mb_y, mb_w);
    mb
}

fn clamp_mv(src: Mv, bounds: (i32, i32, i32, i32)) -> Mv {
    let (min_x, max_x, min_y, max_y) = bounds;
    let min_x = min_x.clamp(i16::MIN as i32, i16::MAX as i32);
    let max_x = max_x.clamp(i16::MIN as i32, i16::MAX as i32);
    let min_y = min_y.clamp(i16::MIN as i32, i16::MAX as i32);
    let max_y = max_y.clamp(i16::MIN as i32, i16::MAX as i32);
    Mv {
        x: (src.x as i32).clamp(min_x, max_x) as i16,
        y: (src.y as i32).clamp(min_y, max_y) as i16,
    }
}

fn read_mv_component(hc: &mut RangeCoder, p: &[u8; 19]) -> i32 {
    let mut x = 0i32;
    if hc.branchy(p[0]) {
        for i in 0..3 {
            x += (hc.get_prob(p[9 + i]) as i32) << i;
        }
        for i in (4..=9).rev() {
            x += (hc.get_prob(p[9 + i]) as i32) << i;
        }
        if (x & 0xFFF0) == 0 || hc.get_prob(p[12]) != 0 {
            x += 8;
        }
    } else {
        let mut idx = 2usize;
        let bit = hc.get_prob(p[idx]) as usize;
        idx += 1 + 3 * bit;
        x += 4 * bit as i32;
        let bit2 = hc.get_prob(p[idx]) as usize;
        idx += 1 + bit2;
        x += 2 * bit2 as i32;
        x += hc.get_prob(p[idx]) as i32;
    }
    if x != 0 && hc.get_prob(p[1]) != 0 {
        -x
    } else {
        x
    }
}

fn get_submv_prob(left: Mv, above: Mv) -> &'static [u8; 3] {
    let left_zero = left == Mv::ZERO;
    let top_zero = above == Mv::ZERO;
    if left == above {
        &VP8_SUBMV_PROB[4 - (!left_zero) as usize]
    } else if top_zero {
        &VP8_SUBMV_PROB[2]
    } else {
        &VP8_SUBMV_PROB[1 - (!left_zero) as usize]
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_mvs(
    hc: &mut RangeCoder,
    prob: &ProbState,
    mb: &mut Mb,
    left: &Mb,
    top: &Mb,
    topleft: &Mb,
    sign_bias: &[i8; 4],
    bounds: (i32, i32, i32, i32),
) {
    let cur_sign_bias = sign_bias[mb.ref_frame as usize];
    let mut near_mv = [Mv::ZERO; 4];
    let mut cnt = [0u8; 4];
    let mut idx = 0usize;

    let edge_mbs = [
        (top, 2u8),
        (left, 2u8),
        (topleft, 1u8),
    ];
    for (n, (edge, weight)) in edge_mbs.iter().enumerate() {
        if edge.ref_frame == FRAME_CURRENT as u8 {
            continue;
        }
        let mut mv = edge.mv;
        if mv != Mv::ZERO {
            if cur_sign_bias != sign_bias[edge.ref_frame as usize] {
                mv = Mv {
                    x: mv.x.wrapping_neg(),
                    y: mv.y.wrapping_neg(),
                };
            }
            if n == 0 || mv != near_mv[idx] {
                idx += 1;
                near_mv[idx] = mv;
            }
            cnt[idx] += *weight;
        } else {
            cnt[0] += *weight;
        }
    }

    mb.partitioning = SPLIT_NONE;
    if hc.branchy(VP8_MODE_CONTEXTS[cnt[0] as usize][0] as u8) {
        mb.mode = MVMODE_MV;
        if cnt[3] != 0 && near_mv[1] == near_mv[3] {
            cnt[1] += 1;
        }
        if cnt[2] > cnt[1] {
            cnt.swap(1, 2);
            near_mv.swap(1, 2);
        }
        if hc.branchy(VP8_MODE_CONTEXTS[cnt[1] as usize][1] as u8) {
            if hc.branchy(VP8_MODE_CONTEXTS[cnt[2] as usize][2] as u8) {
                let base = if cnt[1] >= cnt[0] {
                    near_mv[1]
                } else {
                    near_mv[0]
                };
                mb.mv = clamp_mv(base, bounds);
                let split_ctx = ((left.mode == MVMODE_SPLIT) as u8
                    + (top.mode == MVMODE_SPLIT) as u8)
                    * 2
                    + (topleft.mode == MVMODE_SPLIT) as u8;
                cnt[3] = split_ctx;
                if hc.branchy(VP8_MODE_CONTEXTS[cnt[3] as usize][3] as u8) {
                    mb.mode = MVMODE_SPLIT;
                    let num = decode_splitmvs(hc, prob, mb, left, top);
                    mb.mv = mb.bmv[num - 1];
                } else {
                    let dy = read_mv_component(hc, &prob.mvc[0]) as i16;
                    let dx = read_mv_component(hc, &prob.mvc[1]) as i16;
                    mb.mv.y = mb.mv.y.wrapping_add(dy);
                    mb.mv.x = mb.mv.x.wrapping_add(dx);
                    mb.bmv[0] = mb.mv;
                }
            } else {
                mb.mv = clamp_mv(near_mv[2], bounds);
                mb.bmv[0] = mb.mv;
            }
        } else {
            mb.mv = clamp_mv(near_mv[1], bounds);
            mb.bmv[0] = mb.mv;
        }
    } else {
        mb.mode = MVMODE_ZERO;
        mb.mv = Mv::ZERO;
        mb.bmv[0] = Mv::ZERO;
    }
}

fn decode_splitmvs(
    hc: &mut RangeCoder,
    prob: &ProbState,
    mb: &mut Mb,
    left: &Mb,
    top: &Mb,
) -> usize {
    let part_idx = if hc.branchy(VP8_MBSPLIT_PROB[0]) {
        if hc.branchy(VP8_MBSPLIT_PROB[1]) {
            SPLIT_16X8 + hc.get_prob(VP8_MBSPLIT_PROB[2]) as u8
        } else {
            SPLIT_8X8
        }
    } else {
        SPLIT_4X4
    };
    let num = VP8_MBSPLIT_COUNT[part_idx as usize] as usize;
    let mbsplits_cur = &VP8_MBSPLITS[part_idx as usize];
    let mbsplits_left = &VP8_MBSPLITS[left.partitioning as usize];
    let mbsplits_top = &VP8_MBSPLITS[top.partitioning as usize];
    let firstidx = &VP8_MBFIRSTIDX[part_idx as usize];
    let base_mv = mb.mv;
    mb.partitioning = part_idx;

    for n in 0..num {
        let k = firstidx[n] as usize;
        let left_mv = if k & 3 == 0 {
            left.bmv[mbsplits_left[k + 3] as usize]
        } else {
            mb.bmv[mbsplits_cur[k - 1] as usize]
        };
        let above_mv = if k <= 3 {
            top.bmv[mbsplits_top[k + 12] as usize]
        } else {
            mb.bmv[mbsplits_cur[k - 4] as usize]
        };
        let submv_prob = get_submv_prob(left_mv, above_mv);
        let new_mv = if hc.branchy(submv_prob[0]) {
            if hc.branchy(submv_prob[1]) {
                if hc.branchy(submv_prob[2]) {
                    let dy = read_mv_component(hc, &prob.mvc[0]) as i16;
                    let dx = read_mv_component(hc, &prob.mvc[1]) as i16;
                    Mv {
                        x: base_mv.x.wrapping_add(dx),
                        y: base_mv.y.wrapping_add(dy),
                    }
                } else {
                    Mv::ZERO
                }
            } else {
                above_mv
            }
        } else {
            left_mv
        };
        mb.bmv[n] = new_mv;
    }
    num
}

fn decode_block_coeffs(
    hc: &mut RangeCoder,
    block: &mut [i16; 16],
    probs: &[[[u8; 11]; 3]; 16],
    start: usize,
    zero_nhood: usize,
    qmul: [i16; 2],
    scan: &[usize; 16],
) -> i32 {
    let mut i = start;
    let mut tp: &[u8; 11] = &probs[i][zero_nhood];
    if !hc.branchy(tp[0]) {
        return 0;
    }
    let mut at_restart = false;
    loop {
        if at_restart && !hc.branchy(tp[0]) {
            break;
        }
        at_restart = false;
        if !hc.branchy(tp[1]) {
            // DCT_0
            i += 1;
            if i == 16 {
                break;
            }
            tp = &probs[i][0];
            continue;
        }
        let coeff: i32;
        if !hc.branchy(tp[2]) {
            // DCT_1
            coeff = 1;
            if i + 1 < 16 {
                tp = &probs[i + 1][1];
            }
        } else if !hc.branchy(tp[3]) {
            // DCT_2/3/4
            let mut c = hc.branchy(tp[4]) as i32;
            if c != 0 {
                c += hc.get_prob(tp[5]) as i32;
            }
            coeff = c + 2;
            if i + 1 < 16 {
                tp = &probs[i + 1][2];
            }
        } else if !hc.branchy(tp[6]) {
            if !hc.branchy(tp[7]) {
                coeff = 5 + hc.get_prob(VP8_DCT_CAT1_PROB[0]) as i32;
            } else {
                let mut c = 7;
                c += (hc.get_prob(VP8_DCT_CAT2_PROB[0]) as i32) << 1;
                c += hc.get_prob(VP8_DCT_CAT2_PROB[1]) as i32;
                coeff = c;
            }
            if i + 1 < 16 {
                tp = &probs[i + 1][2];
            }
        } else {
            let a = hc.get_prob(tp[8]) as usize;
            let b = hc.get_prob(tp[9 + a]) as usize;
            let cat = (a << 1) + b;
            coeff = 3 + (8 << cat) + hc.get_coeff(DCT_CAT_PROBS[cat]) as i32;
            if i + 1 < 16 {
                tp = &probs[i + 1][2];
            }
        }
        let signed = if hc.get_bit() != 0 { -coeff } else { coeff };
        let q = qmul[if i != 0 { 1 } else { 0 }] as i32;
        block[scan[i]] = (signed * q) as i16;
        i += 1;
        if i >= 16 {
            break;
        }
        at_restart = true;
    }
    i as i32
}

#[allow(clippy::too_many_arguments)]
fn decode_mb_coeffs(
    hc: &mut RangeCoder,
    prob: &ProbState,
    blocks: &mut [[[i16; 16]; 4]; 6],
    dc: &mut [i16; 16],
    nnz_cache: &mut [[u8; 4]; 6],
    top_nnz: &mut [u8; 9],
    left_nnz: &mut [u8; 9],
    mb: &Mb,
    qmat: QMat,
) -> i32 {
    let mut nnz_total = 0i32;
    let mut block_dc = 0u8;
    let mut luma_start = 0usize;
    let luma_ctx: usize;

    if mb.mode != MODE_I4X4 && mb.mode != MVMODE_SPLIT {
        let nnz_pred = (top_nnz[8] + left_nnz[8]) as usize;
        let nnz = decode_block_coeffs(
            hc,
            dc,
            &prob.token[1],
            0,
            nnz_pred,
            qmat.luma_dc,
            &prob.scan,
        );
        let nz = (nnz != 0) as u8;
        top_nnz[8] = nz;
        left_nnz[8] = nz;
        if nnz != 0 {
            nnz_total += nnz;
            block_dc = 1;
            if nnz == 1 {
                predict::luma_dc_wht_dc(blocks, dc);
            } else {
                predict::luma_dc_wht(blocks, dc);
            }
        }
        luma_start = 1;
        luma_ctx = 0;
    } else {
        luma_ctx = 3;
    }

    for y in 0..4 {
        for x in 0..4 {
            let nnz_pred = (left_nnz[y] + top_nnz[x]) as usize;
            let nnz = decode_block_coeffs(
                hc,
                &mut blocks[y][x],
                &prob.token[luma_ctx],
                luma_start,
                nnz_pred,
                qmat.luma,
                &prob.scan,
            );
            nnz_cache[y][x] = (nnz + block_dc as i32) as u8;
            let nz = (nnz != 0) as u8;
            top_nnz[x] = nz;
            left_nnz[y] = nz;
            nnz_total += nnz;
        }
    }

    for ch_i in 0..2 {
        let plane = 4 + ch_i;
        for y in 0..2 {
            for x in 0..2 {
                let nnz_pred = (left_nnz[plane + 2 * y] + top_nnz[plane + 2 * x]) as usize;
                let bidx = (y << 1) | x;
                let nnz = decode_block_coeffs(
                    hc,
                    &mut blocks[plane][bidx],
                    &prob.token[2],
                    0,
                    nnz_pred,
                    qmat.chroma,
                    &prob.scan,
                );
                nnz_cache[plane][bidx] = nnz as u8;
                let nz = (nnz != 0) as u8;
                top_nnz[plane + 2 * x] = nz;
                left_nnz[plane + 2 * y] = nz;
                nnz_total += nnz;
            }
        }
    }
    nnz_total
}

#[allow(clippy::too_many_arguments)]
fn mc_part(
    ref_img: &Vp8Image,
    img: &mut Vp8Image,
    mb_x: usize,
    mb_y: usize,
    bx_off: usize,
    by_off: usize,
    block_w: usize,
    block_h: usize,
    mv: Mv,
    profile: u8,
    pw: usize,
    ph: usize,
) {
    let x_off = (mb_x * 16) as i32;
    let y_off = (mb_y * 16) as i32;
    mc::mc_luma(
        &ref_img.y,
        ref_img.y_stride,
        pw,
        ph,
        &mut img.y,
        img.y_stride,
        mb_x * 16 + bx_off,
        mb_y * 16 + by_off,
        block_w,
        block_h,
        x_off + bx_off as i32,
        y_off + by_off as i32,
        mv,
        profile,
    );
    let mut uvmv = mv;
    if profile == 3 {
        uvmv.x &= !7;
        uvmv.y &= !7;
    }
    let cx = (x_off >> 1) + (bx_off >> 1) as i32;
    let cy = (y_off >> 1) + (by_off >> 1) as i32;
    let cw = pw / 2;
    let ch = ph / 2;
    mc::mc_chroma(
        &ref_img.u,
        ref_img.uv_stride,
        cw,
        ch,
        &mut img.u,
        img.uv_stride,
        mb_x * 8 + (bx_off >> 1),
        mb_y * 8 + (by_off >> 1),
        block_w >> 1,
        block_h >> 1,
        cx,
        cy,
        uvmv,
        profile,
    );
    mc::mc_chroma(
        &ref_img.v,
        ref_img.uv_stride,
        cw,
        ch,
        &mut img.v,
        img.uv_stride,
        mb_x * 8 + (bx_off >> 1),
        mb_y * 8 + (by_off >> 1),
        block_w >> 1,
        block_h >> 1,
        cx,
        cy,
        uvmv,
        profile,
    );
}

#[allow(clippy::too_many_arguments)]
fn inter_predict(
    refs: &[Option<Arc<Vp8Image>>; 4],
    img: &mut Vp8Image,
    mb_x: usize,
    mb_y: usize,
    mb: &Mb,
    profile: u8,
    mb_w: usize,
    mb_h: usize,
) {
    let ref_img = refs[mb.ref_frame as usize]
        .as_ref()
        .expect("vp8 inter frame reference must exist");
    let pw = mb_w * 16;
    let ph = mb_h * 16;
    match mb.partitioning {
        SPLIT_NONE => {
            mc_part(ref_img, img, mb_x, mb_y, 0, 0, 16, 16, mb.mv, profile, pw, ph);
        }
        SPLIT_4X4 => {
            for by in 0..4 {
                for bx in 0..4 {
                    let mv = mb.bmv[by * 4 + bx];
                    let x_off = (mb_x * 16 + bx * 4) as i32;
                    let y_off = (mb_y * 16 + by * 4) as i32;
                    mc::mc_luma(
                        &ref_img.y,
                        ref_img.y_stride,
                        pw,
                        ph,
                        &mut img.y,
                        img.y_stride,
                        mb_x * 16 + bx * 4,
                        mb_y * 16 + by * 4,
                        4,
                        4,
                        x_off,
                        y_off,
                        mv,
                        profile,
                    );
                }
            }
            let cw = pw / 2;
            let ch = ph / 2;
            for by in 0..2 {
                for bx in 0..2 {
                    let sx = mb.bmv[(2 * by) * 4 + 2 * bx].x as i32
                        + mb.bmv[(2 * by) * 4 + 2 * bx + 1].x as i32
                        + mb.bmv[(2 * by + 1) * 4 + 2 * bx].x as i32
                        + mb.bmv[(2 * by + 1) * 4 + 2 * bx + 1].x as i32;
                    let sy = mb.bmv[(2 * by) * 4 + 2 * bx].y as i32
                        + mb.bmv[(2 * by) * 4 + 2 * bx + 1].y as i32
                        + mb.bmv[(2 * by + 1) * 4 + 2 * bx].y as i32
                        + mb.bmv[(2 * by + 1) * 4 + 2 * bx + 1].y as i32;
                    let mut uvmv = Mv {
                        x: ((sx + 2 + (sx >> 31)) >> 2) as i16,
                        y: ((sy + 2 + (sy >> 31)) >> 2) as i16,
                    };
                    if profile == 3 {
                        uvmv.x &= !7;
                        uvmv.y &= !7;
                    }
                    let cx = (mb_x * 8 + 4 * bx) as i32;
                    let cy = (mb_y * 8 + 4 * by) as i32;
                    mc::mc_chroma(
                        &ref_img.u,
                        ref_img.uv_stride,
                        cw,
                        ch,
                        &mut img.u,
                        img.uv_stride,
                        mb_x * 8 + 4 * bx,
                        mb_y * 8 + 4 * by,
                        4,
                        4,
                        cx,
                        cy,
                        uvmv,
                        profile,
                    );
                    mc::mc_chroma(
                        &ref_img.v,
                        ref_img.uv_stride,
                        cw,
                        ch,
                        &mut img.v,
                        img.uv_stride,
                        mb_x * 8 + 4 * bx,
                        mb_y * 8 + 4 * by,
                        4,
                        4,
                        cx,
                        cy,
                        uvmv,
                        profile,
                    );
                }
            }
        }
        SPLIT_16X8 => {
            mc_part(ref_img, img, mb_x, mb_y, 0, 0, 16, 8, mb.bmv[0], profile, pw, ph);
            mc_part(ref_img, img, mb_x, mb_y, 0, 8, 16, 8, mb.bmv[1], profile, pw, ph);
        }
        SPLIT_8X16 => {
            mc_part(ref_img, img, mb_x, mb_y, 0, 0, 8, 16, mb.bmv[0], profile, pw, ph);
            mc_part(ref_img, img, mb_x, mb_y, 8, 0, 8, 16, mb.bmv[1], profile, pw, ph);
        }
        SPLIT_8X8 => {
            mc_part(ref_img, img, mb_x, mb_y, 0, 0, 8, 8, mb.bmv[0], profile, pw, ph);
            mc_part(ref_img, img, mb_x, mb_y, 8, 0, 8, 8, mb.bmv[1], profile, pw, ph);
            mc_part(ref_img, img, mb_x, mb_y, 0, 8, 8, 8, mb.bmv[2], profile, pw, ph);
            mc_part(ref_img, img, mb_x, mb_y, 8, 8, 8, 8, mb.bmv[3], profile, pw, ph);
        }
        _ => {
            mc_part(ref_img, img, mb_x, mb_y, 0, 0, 16, 16, mb.mv, profile, pw, ph);
        }
    }
}

pub struct Vp8VideoDecoder {
    inner: Vp8Decoder,
}

impl Vp8VideoDecoder {
    pub fn new() -> Self {
        Self {
            inner: Vp8Decoder::new(),
        }
    }
}

impl VideoDecoder for Vp8VideoDecoder {
    fn decode(&mut self, sample: &[u8], pts_us: i64) -> Result<Vec<VideoFrame>> {
        let mut out = Vec::new();
        if let Some(f) = self.inner.decode_frame(sample, pts_us)? {
            out.push(f);
        }
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        Ok(Vec::new())
    }

    fn backend(&self) -> &'static str {
        "vp8-software-self"
    }
}
