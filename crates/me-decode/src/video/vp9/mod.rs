//! **自研 VP9 软解**（8bit 4:2:0，Profile 0）。
//!
//! 流程与 VP9 规范/FFmpeg 参考实现对齐：非压缩头 → 压缩头（概率更新）→
//! 瓦片(range coder) → 64x64 超块四叉分区 → 块模式/系数 → 预测/反变换 → 帧末环路滤波。

mod block;
mod lpf;
mod mc;
mod mv;
mod probs;
mod rc;
mod recon;
mod tables;

use std::sync::Arc;

use me_core::{MediaError, Result};

use crate::video::pool;
use crate::{VideoDecoder, VideoFrame};
use probs::*;
use recon::DC_PRED;
use rc::{BitReader, RangeCoder};

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Mv {
    pub x: i16,
    pub y: i16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MvPair {
    pub mv: [Mv; 2],
    pub refs: [i8; 2],
}
impl Default for MvPair {
    fn default() -> Self {
        Self { mv: [Mv::default(); 2], refs: [-1, -1] }
    }
}

/// 滤波强度与边掩码，按 64x64 超块组织。
#[derive(Clone, Copy)]
pub struct Vp9Filter {
    pub level: [u8; 64],
    pub mask: [[[[u8; 4]; 8]; 2]; 2], // [plane][col/row][row/col index][4]
}
impl Default for Vp9Filter {
    fn default() -> Self {
        Self { level: [0; 64], mask: [[[[0; 4]; 8]; 2]; 2] }
    }
}

/// 解码出的参考帧：像素按超块对齐补齐（便于越界块重建），并携带分割图、运动场。
pub struct Vp9Frame {
    pub width: usize,
    pub height: usize,
    pub cols: usize,
    pub rows: usize,
    pub sb_cols: usize,
    pub sb_rows: usize,
    pub mv_stride: usize,
    pub y_stride: usize,
    pub uv_stride: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub seg: Vec<u8>,
    pub mv: Vec<MvPair>,
}

impl Vp9Frame {
    pub fn new(w: usize, h: usize) -> Self {
        let sb_cols = (w + 63) >> 6;
        let sb_rows = (h + 63) >> 6;
        let cols = (w + 7) >> 3;
        let rows = (h + 7) >> 3;
        let pw = sb_cols * 64;
        let ph = sb_rows * 64;
        let mv_stride = sb_cols * 8;
        let mv_rows = sb_rows * 8;
        Self {
            width: w,
            height: h,
            cols,
            rows,
            sb_cols,
            sb_rows,
            mv_stride,
            y_stride: pw,
            uv_stride: pw / 2,
            y: vec![0u8; pw * ph],
            u: vec![0u8; (pw / 2) * (ph / 2)],
            v: vec![0u8; (pw / 2) * (ph / 2)],
            seg: vec![0u8; mv_stride * mv_rows],
            mv: vec![MvPair::default(); mv_stride * mv_rows],
        }
    }

    /// 输出紧凑 NV12（裁剪到可见宽高；奇数时色度向下取整）。
    pub fn to_nv12(&self, pts_us: i64) -> VideoFrame {
        let w = self.width;
        let h = self.height;
        let mut nv12 = pool::take_u8(w * h * 3 / 2).unwrap_or_else(|| vec![0u8; w * h * 3 / 2]);
        for y in 0..h {
            nv12[y * w..y * w + w].copy_from_slice(&self.y[y * self.y_stride..y * self.y_stride + w]);
        }
        let cw = w / 2;
        let ch = h / 2;
        let uv_off = w * h;
        for y in 0..ch {
            let src_y = &self.u[y * self.uv_stride..y * self.uv_stride + cw];
            let src_v = &self.v[y * self.uv_stride..y * self.uv_stride + cw];
            let dst = &mut nv12[uv_off + y * w..uv_off + y * w + w];
            for x in 0..cw {
                dst[2 * x] = src_y[x];
                dst[2 * x + 1] = src_v[x];
            }
        }
        VideoFrame { width: w as u32, height: h as u32, pts_us, nv12 }
    }
}

/// 上方/跨块上下文（按 8x8 列；mode/mv/nnz 按 4x4 列的 2 倍空间）。
pub struct AboveCtx {
    pub partition: Vec<u8>,
    pub y_nnz: Vec<u8>,
    pub mode: Vec<u8>,
    pub mv: Vec<[Mv; 2]>,
    pub uv_nnz: [Vec<u8>; 2],
    pub skip: Vec<u8>,
    pub txfm: Vec<u8>,
    pub segpred: Vec<u8>,
    pub intra: Vec<u8>,
    pub comp: Vec<u8>,
    pub refs: Vec<u8>,
    pub filter: Vec<u8>,
}

impl AboveCtx {
    fn new(cols: usize, keyframe: bool) -> Self {
        let m = if keyframe { DC_PRED as u8 } else { NEARESTMV as u8 };
        Self {
            partition: vec![0; cols + 8],
            y_nnz: vec![0; cols * 2 + 16],
            mode: vec![m; cols * 2 + 16],
            mv: vec![[Mv::default(); 2]; cols * 2 + 16],
            uv_nnz: [vec![0; cols * 2 + 16], vec![0; cols * 2 + 16]],
            skip: vec![0; cols + 8],
            txfm: vec![0; cols + 8],
            segpred: vec![0; cols + 8],
            intra: vec![0; cols + 8],
            comp: vec![0; cols + 8],
            refs: vec![0; cols + 8],
            filter: vec![0; cols + 8],
        }
    }
}

/// 单个瓦片的左侧上下文。
pub struct LeftCtx {
    pub partition: [u8; 8],
    pub y_nnz: [u8; 16],
    pub mode: [u8; 16],
    pub mv: [[Mv; 2]; 16],
    pub uv_nnz: [[u8; 16]; 2],
    pub skip: [u8; 8],
    pub txfm: [u8; 8],
    pub segpred: [u8; 8],
    pub intra: [u8; 8],
    pub comp: [u8; 8],
    pub refs: [u8; 8],
    pub filter: [u8; 8],
    pub tile_col_start: usize,
}

impl LeftCtx {
    fn new(keyframe: bool) -> Self {
        let mut s = Self {
            partition: [0; 8],
            y_nnz: [0; 16],
            mode: [0; 16],
            mv: [[Mv::default(); 2]; 16],
            uv_nnz: [[0; 16]; 2],
            skip: [0; 8],
            txfm: [0; 8],
            segpred: [0; 8],
            intra: [0; 8],
            comp: [0; 8],
            refs: [0; 8],
            filter: [0; 8],
            tile_col_start: 0,
        };
        let m = if keyframe { DC_PRED as u8 } else { NEARESTMV as u8 };
        s.mode.fill(m);
        s
    }
}

/// 解码过程中的块级信息。
#[derive(Clone, Copy)]
pub struct Block {
    pub bs: usize,
    pub tx: usize,
    pub uvtx: usize,
    /// sub8x8: 4 个 luma 预测模式；否则仅 mode[0] 有效。inter 模式下为 10..13。
    pub mode: [usize; 4],
    pub uvmode: usize,
    pub intra: bool,
    pub comp: bool,
    pub refs: [usize; 2],
    pub filter: usize,
    pub skip: bool,
    pub seg_id: usize,
    /// 每个子块（8x8 起 1 个，子 8x8 4 个）的 2 个参考 MV
    pub mv: [[Mv; 2]; 4],
    pub segpred: u8,
    pub seg_qmul: [[i16; 2]; 2],
    pub seg_lflvl: [[u8; 2]; 4],
}

impl Default for Block {
    fn default() -> Self {
        Self {
            bs: BS_8x8,
            tx: 0,
            uvtx: 0,
            mode: [DC_PRED; 4],
            uvmode: DC_PRED,
            intra: true,
            comp: false,
            refs: [0; 2],
            filter: 0,
            skip: false,
            seg_id: 0,
            mv: [[Mv::default(); 2]; 4],
            segpred: 0,
            seg_qmul: [[0; 2]; 2],
            seg_lflvl: [[0; 2]; 4],
        }
    }
}

impl Block {
    #[inline]
    pub fn is_intra(&self) -> bool {
        self.intra
    }
}

pub struct Vp9Decoder {
    pub hdr: Vp9Header,
    pub prob: ProbState,
    pub prob_ctx: [ProbCtx; 4],
    pub counts: ProbCounts,
    pub refs: [Option<Arc<Vp9Frame>>; 8],
    pub prev: Option<Arc<Vp9Frame>>, // 上一帧解码/显示结果（CUR_FRAME 语义）
    pub ref_segmap: Option<Arc<Vp9Frame>>, // REF_FRAME_SEGMAP（保留上次更新的分割图）
    frame: Option<Vp9Frame>,
    pub above: AboveCtx,
    pub left: LeftCtx,
    pub lflvl: Vec<Vp9Filter>,
    pub filter_lut_lim: [u8; 64],
    pub filter_lut_mblim: [u8; 64],
    pub last_show: Option<Arc<Vp9Frame>>,
}

impl Vp9Decoder {
    pub fn new() -> Self {
        Self {
            hdr: default_header(),
            prob: ProbState::new(),
            prob_ctx: [ProbCtx::default(), ProbCtx::default(), ProbCtx::default(), ProbCtx::default()],
            counts: ProbCounts::default(),
            refs: [None, None, None, None, None, None, None, None],
            prev: None,
            ref_segmap: None,
            frame: None,
            above: AboveCtx::new(1, true),
            left: LeftCtx::new(true),
            lflvl: Vec::new(),
            filter_lut_lim: [0; 64],
            filter_lut_mblim: [0; 64],
            last_show: None,
        }
    }

    pub fn current_ref(&self, idx: usize) -> Option<&Arc<Vp9Frame>> {
        self.refs[idx].as_ref()
    }

    fn decode_frame(&mut self, data: &[u8], pts_us: i64) -> Result<Option<VideoFrame>> {
        let mut br = BitReader::new(data);
        let marker = br.read(2);
        if marker != 2 {
            return Err(MediaError::Bitstream("vp9: 帧标记不是 2".into()));
        }
        let mut profile = br.flag() as u8;
        profile |= (br.flag() as u8) << 1;
        if profile == 3 {
            profile += br.flag() as u8;
        }
        if profile != 0 {
            return Err(MediaError::Unsupported(format!("vp9: 仅支持 Profile 0（8bit 4:2:0），当前 profile={profile}")));
        }
        if br.flag() {
            let idx = br.read(3) as usize;
            let fr = self.refs[idx].clone().ok_or_else(|| MediaError::Bitstream(format!("vp9: show_existing_frame 引用了空槽 {idx}")))?;
            self.last_show = Some(fr.clone());
            return Ok(Some(fr.to_nv12(pts_us)));
        }

        // retain_segmap_ref 依据上一帧的 header 状态
        let retain_segmap_ref = self.ref_segmap.is_some() && (!self.hdr.seg_enabled || !self.hdr.seg_update_map);
        let mut hdr = self.hdr.clone();
        hdr.profile = 0;
        hdr.last_keyframe = self.hdr.keyframe;
        hdr.intraonly = false;
        let last_invisible = self.hdr.invisible;
        hdr.keyframe = !br.flag();
        hdr.invisible = !br.flag();
        hdr.errorres = br.flag();
        hdr.use_last_frame_mvs = !hdr.errorres && !last_invisible;

        let (w, h);
        if hdr.keyframe {
            if br.read(24) != 0x498342 {
                return Err(MediaError::Bitstream("vp9: 关键帧同步码不对".into()));
            }
            // profile 0：bit_depth=8, 4:2:0；颜色配置只有 3 bit colorspace + 1 bit range
            let _colorspace = br.read(3);
            let _range = br.flag();
            hdr.refreshrefmask = 0xff;
            w = br.read(16) as usize + 1;
            h = br.read(16) as usize + 1;
            if br.flag() {
                br.skip(32);
            }
        } else {
            hdr.intraonly = if hdr.invisible { br.flag() } else { false };
            hdr.resetctx = if hdr.errorres { 0 } else { br.read(2) as u8 };
            if hdr.intraonly {
                if br.read(24) != 0x498342 {
                    return Err(MediaError::Bitstream("vp9: intra-only 同步码不对".into()));
                }
                // profile 0 不走 read_colorspace_details
                hdr.refreshrefmask = br.read(8) as u8;
                w = br.read(16) as usize + 1;
                h = br.read(16) as usize + 1;
                if br.flag() {
                    br.skip(32);
                }
            } else {
                hdr.refreshrefmask = br.read(8) as u8;
                for i in 0..3 {
                    hdr.refidx[i] = br.read(3) as usize;
                    hdr.signbias[i] = br.flag() && !hdr.errorres;
                }
                if self.refs[hdr.refidx[0]].is_none() || self.refs[hdr.refidx[1]].is_none() || self.refs[hdr.refidx[2]].is_none() {
                    return Err(MediaError::Bitstream("vp9: 帧间帧引用了尚未解码的参考帧".into()));
                }
                if br.flag() {
                    let r = self.refs[hdr.refidx[0]].as_ref().unwrap();
                    w = r.width; h = r.height;
                } else if br.flag() {
                    let r = self.refs[hdr.refidx[1]].as_ref().unwrap();
                    w = r.width; h = r.height;
                } else if br.flag() {
                    let r = self.refs[hdr.refidx[2]].as_ref().unwrap();
                    w = r.width; h = r.height;
                } else {
                    w = br.read(16) as usize + 1;
                    h = br.read(16) as usize + 1;
                }
                hdr.use_last_frame_mvs &= self.prev.as_ref().map(|f| f.width == w && f.height == h).unwrap_or(false);
                if br.flag() {
                    br.skip(32);
                }
                hdr.highprecisionmvs = br.flag();
                hdr.filtermode = if br.flag() { FILTER_SWITCHABLE } else { br.read(2) as usize };
                hdr.allowcompinter = hdr.signbias[0] != hdr.signbias[1] || hdr.signbias[0] != hdr.signbias[2];
                if hdr.allowcompinter {
                    if hdr.signbias[0] == hdr.signbias[1] {
                        hdr.fixcompref = 2; hdr.varcompref = [0, 1];
                    } else if hdr.signbias[0] == hdr.signbias[2] {
                        hdr.fixcompref = 1; hdr.varcompref = [0, 2];
                    } else {
                        hdr.fixcompref = 0; hdr.varcompref = [1, 2];
                    }
                }
            }
        }
        hdr.width = w;
        hdr.height = h;
        hdr.sb_cols = (w + 63) >> 6;
        hdr.sb_rows = (h + 63) >> 6;
        hdr.cols = (w + 7) >> 3;
        hdr.rows = (h + 7) >> 3;

        hdr.refreshctx = if hdr.errorres { false } else { br.flag() };
        hdr.parallelmode = if hdr.errorres { true } else { br.flag() };
        let c = br.read(2) as usize;
        hdr.framectxid = if hdr.keyframe || hdr.intraonly { 0 } else { c };

        if hdr.keyframe || hdr.errorres || hdr.intraonly {
            hdr.lf_delta_ref = [1, 0, -1, -1];
            hdr.lf_delta_mode = [0, 0];
            hdr.seg_feat = [SegFeat::default(); 8];
        }
        hdr.filter_level = br.read(6) as u8;
        hdr.sharpness = br.read(3) as u8;
        hdr.lf_delta_enabled = br.flag();
        if hdr.lf_delta_enabled {
            hdr.lf_delta_updated = br.flag();
            if hdr.lf_delta_updated {
                for i in 0..4 {
                    if br.flag() { hdr.lf_delta_ref[i] = br.sbits(6) as i8; }
                }
                for i in 0..2 {
                    if br.flag() { hdr.lf_delta_mode[i] = br.sbits(6) as i8; }
                }
            }
        }

        hdr.yac_qi = br.read(8) as u8;
        hdr.ydc_qdelta = if br.flag() { br.sbits(4) as i8 } else { 0 };
        hdr.uvdc_qdelta = if br.flag() { br.sbits(4) as i8 } else { 0 };
        hdr.uvac_qdelta = if br.flag() { br.sbits(4) as i8 } else { 0 };
        hdr.lossless = hdr.yac_qi == 0 && hdr.ydc_qdelta == 0 && hdr.uvdc_qdelta == 0 && hdr.uvac_qdelta == 0;

        hdr.seg_enabled = br.flag();
        if hdr.seg_enabled {
            hdr.seg_update_map = br.flag();
            if hdr.seg_update_map {
                for i in 0..7 {
                    hdr.seg_prob[i] = if br.flag() { br.read(8) as u8 } else { 255 };
                }
                hdr.seg_temporal = br.flag();
                if hdr.seg_temporal {
                    for i in 0..3 {
                        hdr.seg_pred_prob[i] = if br.flag() { br.read(8) as u8 } else { 255 };
                    }
                }
            }
            if br.flag() {
                hdr.seg_absolute_vals = br.flag();
                for i in 0..8 {
                    if br.flag() {
                        hdr.seg_feat[i].q_enabled = true;
                        hdr.seg_feat[i].q_val = br.sbits(8) as i16;
                    }
                    if br.flag() {
                        hdr.seg_feat[i].lf_enabled = true;
                        hdr.seg_feat[i].lf_val = br.sbits(6) as i8;
                    }
                    if br.flag() {
                        hdr.seg_feat[i].ref_enabled = true;
                        hdr.seg_feat[i].ref_val = br.read(2) as u8;
                    }
                    hdr.seg_feat[i].skip_enabled = br.flag();
                }
            }
        }
        fill_seg_qmul_lflvl(&mut hdr);

        let mut log2_cols = 0u32;
        while hdr.sb_cols > (64usize << log2_cols) {
            log2_cols += 1;
        }
        let mut max = 0u32;
        while (hdr.sb_cols >> max) >= 4 {
            max += 1;
        }
        max = max.saturating_sub(1);
        while max > log2_cols {
            if br.flag() { log2_cols += 1; } else { break; }
        }
        let log2_rows = decode_012_br(&mut br);
        hdr.log2_tile_cols = log2_cols;
        hdr.log2_tile_rows = log2_rows;
        hdr.tile_cols = 1 << log2_cols;
        hdr.tile_rows = 1 << log2_rows;

        // 参考帧缩放（不同尺寸参考帧在 MC 中按 VP9 规范缩放）
        if !hdr.keyframe && !hdr.intraonly {
            for i in 0..3 {
                let slot = hdr.refidx[i];
                if let Some(r) = self.refs[slot].as_ref() {
                    let rw = r.width;
                    let rh = r.height;
                    if rw == w && rh == h {
                        hdr.mvscale[i] = [0, 0];
                        hdr.mvstep[i] = [0, 0];
                    } else if w * 2 < rw || h * 2 < rh || w > 16 * rw || h > 16 * rh {
                        hdr.mvscale[i] = [0xffff, 0xffff];
                        hdr.mvstep[i] = [0, 0];
                    } else {
                        let sx = ((rw << 14) / w) as u16;
                        let sy = ((rh << 14) / h) as u16;
                        hdr.mvscale[i] = [sx, sy];
                        hdr.mvstep[i] = [((16usize * sx as usize) >> 14) as u8, ((16usize * sy as usize) >> 14) as u8];
                    }
                }
            }
        }
        hdr.compressed_header_size = br.read(16) as usize;
        hdr.uncompressed_header_size = br.byte_pos();

        if hdr.keyframe || hdr.errorres || (hdr.intraonly && hdr.resetctx == 3) {
            for i in 0..4 {
                self.prob_ctx[i] = ProbCtx::default();
            }
        } else if hdr.intraonly && hdr.resetctx == 2 {
            self.prob_ctx[hdr.framectxid] = ProbCtx::default();
        }

        let compressed_start = hdr.uncompressed_header_size;
        let compressed_size = hdr.compressed_header_size;
        if compressed_start + compressed_size > data.len() {
            return Err(MediaError::Bitstream("vp9: 压缩头越过采样末尾".into()));
        }
        let mut rc = RangeCoder::new(&data[compressed_start..compressed_start + compressed_size]).map_err(MediaError::Bitstream)?;
        read_compressed_header(&mut rc, &mut hdr, &mut self.prob, &self.prob_ctx).map_err(MediaError::Bitstream)?;
        let header_total = compressed_start + compressed_size;

        // REF_FRAME_SEGMAP 更新（在解码当前帧前，与 FFmpeg 一致）
        let cur_w = hdr.width;
        let cur_h = hdr.height;
        if !retain_segmap_ref || hdr.keyframe || hdr.intraonly {
            self.ref_segmap = None;
            if !hdr.keyframe && !hdr.intraonly && !hdr.errorres {
                if let Some(prev) = self.prev.as_ref() {
                    self.ref_segmap = Some(prev.clone());
                }
            }
        }
        if let Some(segref) = self.ref_segmap.as_ref() {
            if segref.width != cur_w || segref.height != cur_h {
                self.ref_segmap = None;
            }
        }
        self.hdr = hdr;
        self.frame = Some(Vp9Frame::new(self.hdr.width, self.hdr.height));
        self.above = AboveCtx::new(self.hdr.cols, self.hdr.keyframe || self.hdr.intraonly);
        self.lflvl = vec![Vp9Filter::default(); self.hdr.sb_cols * self.hdr.sb_rows];
        self.counts = ProbCounts::default();
        self.compute_filter_luts();

        let tile_data = &data[header_total..];
        self.decode_tiles(tile_data)?;

        if self.hdr.filter_level > 0 {
            self.loopfilter_frame();
        }

        let frame = self.frame.take().unwrap();
        let visible = !self.hdr.invisible;
        let arc = Arc::new(frame);
        let refresh = self.hdr.refreshrefmask;
        for i in 0..8 {
            if refresh & (1 << i) != 0 {
                self.refs[i] = Some(arc.clone());
            }
        }
        if self.hdr.refreshctx && self.hdr.parallelmode {
            let id = self.hdr.framectxid;
            self.prob_ctx[id].p = self.prob.p;
            let max_tx = if self.hdr.txfmmode == TX_SWITCHABLE { 3 } else { self.hdr.txfmmode };
            for i in 0..=max_tx {
                for j in 0..2 {
                    for k in 0..2 {
                        for l in 0..6 {
                            for m in 0..6 {
                                if l == 0 && m >= 3 { break; }
                                self.prob_ctx[id].coef[i][j][k][l][m]
                                    .copy_from_slice(&self.prob.coef[i][j][k][l][m][..3]);
                            }
                        }
                    }
                }
            }
        } else if self.hdr.refreshctx && !self.hdr.parallelmode {
            let mut ctx = self.prob_ctx.clone();
            adapt_probs(&self.hdr, &mut ctx, &self.prob, &self.counts);
            self.prob_ctx = ctx;
        }
        self.prev = Some(arc.clone());
        self.last_show = Some(arc.clone());
        if visible {
            Ok(Some(arc.to_nv12(pts_us)))
        } else {
            Ok(None)
        }
    }

    fn compute_filter_luts(&mut self) {
        let mut lim = [0u8; 64];
        let mut mblim = [0u8; 64];
        let sharp = self.hdr.sharpness as i32;
        for i in 1..64 {
            let mut limit = i as i32;
            if sharp > 0 {
                limit >>= (sharp + 3) >> 2;
                limit = limit.min(9 - sharp);
            }
            limit = limit.max(1);
            lim[i] = limit as u8;
            mblim[i] = (2 * (i as i32 + 2) + limit) as u8;
        }
        self.filter_lut_lim = lim;
        self.filter_lut_mblim = mblim;
    }

    fn decode_tiles(&mut self, data: &[u8]) -> Result<()> {
        let tile_cols = self.hdr.tile_cols;
        let tile_rows = self.hdr.tile_rows;
        let sb_cols = self.hdr.sb_cols;
        let sb_rows = self.hdr.sb_rows;
        let mut pos = 0usize;
        for tile_row in 0..tile_rows {
            let (rs, re) = set_tile_offset(tile_row, tile_rows, sb_rows);
            let mut coders: Vec<RangeCoder> = Vec::with_capacity(tile_cols);
            for tile_col in 0..tile_cols {
                let is_last = tile_row == tile_rows - 1 && tile_col == tile_cols - 1;
                let size = if is_last {
                    data.len().checked_sub(pos).ok_or_else(|| MediaError::Bitstream("vp9: 瓦片尺寸越界".into()))?
                } else {
                    if pos + 4 > data.len() { return Err(MediaError::Bitstream("vp9: 瓦片头越界".into())); }
                    let s = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
                    pos += 4;
                    s
                };
                if pos + size > data.len() {
                    return Err(MediaError::Bitstream("vp9: 瓦片数据越界".into()));
                }
                let mut c = RangeCoder::new(&data[pos..pos + size]).map_err(MediaError::Bitstream)?;
                if c.get_prob(128) != 0 {
                    return Err(MediaError::Bitstream("vp9: 瓦片 marker 位非 0".into()));
                }
                pos += size;
                coders.push(c);
            }
            let mut row = rs;
            while row < re {
                for tile_col in 0..tile_cols {
                    let (cs, ce) = set_tile_offset(tile_col, tile_cols, sb_cols);
                    self.left = LeftCtx::new(self.hdr.keyframe || self.hdr.intraonly);
                    self.left.tile_col_start = cs;
                    let mut col = cs;
                    while col < ce {
                        let lf_idx = (row >> 3) * sb_cols + (col >> 3);
                        self.decode_sb(&mut coders[tile_col], row, col, lf_idx, 0)?;
                        col += 8;
                    }
                }
                row += 8;
            }
        }
        Ok(())
    }
}

fn decode_012_br(br: &mut BitReader) -> u32 {
    if !br.flag() { 0 } else if !br.flag() { 1 } else { 2 }
}

fn default_header() -> Vp9Header {
    Vp9Header {
        profile: 0,
        keyframe: true,
        invisible: false,
        errorres: false,
        intraonly: false,
        resetctx: 0,
        refreshrefmask: 0,
        highprecisionmvs: false,
        filtermode: FILTER_8TAP_REGULAR,
        allowcompinter: false,
        refreshctx: false,
        parallelmode: false,
        framectxid: 0,
        use_last_frame_mvs: false,
        refidx: [0; 3],
        signbias: [false; 3],
        fixcompref: 0,
        varcompref: [0; 2],
        filter_level: 0,
        sharpness: 0,
        lf_delta_enabled: false,
        lf_delta_updated: false,
        lf_delta_mode: [0; 2],
        lf_delta_ref: [0; 4],
        yac_qi: 0,
        ydc_qdelta: 0,
        uvdc_qdelta: 0,
        uvac_qdelta: 0,
        lossless: false,
        seg_enabled: false,
        seg_temporal: false,
        seg_absolute_vals: false,
        seg_update_map: false,
        seg_prob: [0; 7],
        seg_pred_prob: [0; 3],
        seg_feat: [SegFeat::default(); 8],
        txfmmode: 0,
        comppredmode: PRED_SINGLEREF,
        log2_tile_cols: 0,
        log2_tile_rows: 0,
        tile_cols: 1,
        tile_rows: 1,
        compressed_header_size: 0,
        uncompressed_header_size: 0,
        width: 0,
        height: 0,
        sb_cols: 0,
        sb_rows: 0,
        cols: 0,
        rows: 0,
        show_existing: false,
        show_existing_idx: 0,
        last_keyframe: false,
        mvscale: [[0; 2]; 3],
        mvstep: [[0; 2]; 3],
    }
}

fn set_tile_offset(tile: usize, tiles: usize, sb_size: usize) -> (usize, usize) {
    let log2 = tiles.trailing_zeros();
    let start = ((tile * sb_size) >> log2).min(sb_size);
    let end = (((tile + 1) * sb_size) >> log2).min(sb_size);
    (start << 3, end << 3)
}

pub struct Vp9VideoDecoder {
    inner: Vp9Decoder,
}

impl Vp9VideoDecoder {
    pub fn new() -> Self {
        Self { inner: Vp9Decoder::new() }
    }
}

impl VideoDecoder for Vp9VideoDecoder {
    fn decode(&mut self, sample: &[u8], pts_us: i64) -> Result<Vec<VideoFrame>> {
        let mut out = Vec::new();
        for unit in split_superframe(sample)? {
            if let Some(f) = self.inner.decode_frame(unit, pts_us)? {
                out.push(f);
            }
        }
        Ok(out)
    }
    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        Ok(Vec::new())
    }
    fn backend(&self) -> &'static str {
        "vp9-software-self"
    }
}

/// 按 VP9 superframe index 拆分采样。返回每个帧单元的切片。
fn split_superframe(sample: &[u8]) -> Result<Vec<&[u8]>> {
    if sample.is_empty() {
        return Err(MediaError::Bitstream("vp9: 空采样".into()));
    }
    let n = sample.len();
    let last = sample[n - 1];
    if (last & 0xE0) != 0xC0 {
        return Ok(vec![sample]);
    }
    let mag = ((last >> 3) & 3) as usize + 1;
    let frames = (last & 7) as usize + 1;
    let idx_sz = 2 + mag * frames;
    if n < idx_sz || sample[n - idx_sz] != last {
        return Ok(vec![sample]);
    }
    let mut out = Vec::with_capacity(frames);
    let mut pos = 0usize;
    for i in 0..frames {
        let mut sz = 0usize;
        for j in 0..mag {
            sz |= (sample[n - idx_sz + 1 + i * mag + j] as usize) << (8 * j);
        }
        if pos + sz > n - idx_sz {
            return Err(MediaError::Bitstream("vp9: superframe 子帧尺寸越界".into()));
        }
        out.push(&sample[pos..pos + sz]);
        pos += sz;
    }
    Ok(out)
}
