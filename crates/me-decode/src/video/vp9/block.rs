//! VP9 超块分区、块级语法（模式/系数）与重建接线。
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

use me_core::Result;

use super::mv::fill_mv;
use super::probs::*;
use super::rc::RangeCoder;
use super::recon::*;
use super::tables::*;
use super::*;

const LEFT_CTX: [u8; 13] = [0x0, 0x8, 0x0, 0x8, 0xc, 0x8, 0xc, 0xe, 0xc, 0xe, 0xf, 0xe, 0xf];
const ABOVE_CTX: [u8; 13] = [0x0, 0x0, 0x8, 0x8, 0x8, 0xc, 0xc, 0xc, 0xe, 0xe, 0xe, 0xf, 0xf];
const MAX_TX_FOR_BL: [usize; 13] = [3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0];

const INTER_MODE_CTX_LUT: [[u8; 14]; 14] = [
    [6,6,6,6,6,6,6,6,6,6,5,5,5,5],
    [6,6,6,6,6,6,6,6,6,6,5,5,5,5],
    [6,6,6,6,6,6,6,6,6,6,5,5,5,5],
    [6,6,6,6,6,6,6,6,6,6,5,5,5,5],
    [6,6,6,6,6,6,6,6,6,6,5,5,5,5],
    [6,6,6,6,6,6,6,6,6,6,5,5,5,5],
    [6,6,6,6,6,6,6,6,6,6,5,5,5,5],
    [6,6,6,6,6,6,6,6,6,6,5,5,5,5],
    [6,6,6,6,6,6,6,6,6,6,5,5,5,5],
    [6,6,6,6,6,6,6,6,6,6,5,5,5,5],
    [5,5,5,5,5,5,5,5,5,5,2,2,1,3],
    [5,5,5,5,5,5,5,5,5,5,2,2,1,3],
    [5,5,5,5,5,5,5,5,5,5,1,1,0,3],
    [5,5,5,5,5,5,5,5,5,5,3,3,3,4],
];

const INTER_CTX_OFF: [usize; 10] = [3, 0, 0, 1, 0, 0, 0, 0, 0, 0];

fn setctx_2d_rowmajor(buf: &mut [u8], off: usize, w: usize, h: usize, stride: usize, v: u8) {
    for y in 0..h {
        for x in 0..w {
            buf[off + y * stride + x] = v;
        }
    }
}

impl Vp9Decoder {
    pub(super) fn decode_sb(
        &mut self,
        c: &mut RangeCoder,
        row: usize,
        col: usize,
        lf_idx: usize,
        bl: usize,
    ) -> Result<()> {
        let p_idx = ((self.above.partition[col] >> (3 - bl)) & 1)
            | (((self.left.partition[row & 7] >> (3 - bl)) & 1) << 1);
        let p: [u8; 3];
        if self.hdr.keyframe || self.hdr.intraonly {
            p = DEFAULT_KF_PARTITION_PROBS[bl][p_idx as usize];
        } else {
            p = self.prob.p.partition[bl][p_idx as usize];
        }
        let hbs = 4usize >> bl;
        let cols = self.hdr.cols;
        let rows = self.hdr.rows;
        let bp;
        if bl == 3 {
            bp = c.get_tree(&PARTITION_TREE, &p);
            return self.decode_block(c, row, col, lf_idx, bl, bp);
        } else if col + hbs < cols {
            if row + hbs < rows {
                bp = c.get_tree(&PARTITION_TREE, &p);
                match bp {
                    PARTITION_NONE => return self.decode_block(c, row, col, lf_idx, bl, bp),
                    PARTITION_H => {
                        self.decode_block(c, row, col, lf_idx, bl, bp)?;
                        return self.decode_block(c, row + hbs, col, lf_idx, bl, bp);
                    }
                    PARTITION_V => {
                        self.decode_block(c, row, col, lf_idx, bl, bp)?;
                        return self.decode_block(c, row, col + hbs, lf_idx, bl, bp);
                    }
                    PARTITION_SPLIT => {
                        self.decode_sb(c, row, col, lf_idx, bl + 1)?;
                        self.decode_sb(c, row, col + hbs, lf_idx, bl + 1)?;
                        self.decode_sb(c, row + hbs, col, lf_idx, bl + 1)?;
                        self.decode_sb(c, row + hbs, col + hbs, lf_idx, bl + 1)?;
                    }
                    _ => unreachable!(),
                }
            } else if c.get_prob(p[1]) != 0 {
                self.decode_sb(c, row, col, lf_idx, bl + 1)?;
                self.decode_sb(c, row, col + hbs, lf_idx, bl + 1)?;
                bp = PARTITION_SPLIT;
            } else {
                bp = PARTITION_H;
                self.decode_block(c, row, col, lf_idx, bl, bp)?;
            }
        } else if row + hbs < rows {
            if c.get_prob(p[2]) != 0 {
                self.decode_sb(c, row, col, lf_idx, bl + 1)?;
                self.decode_sb(c, row + hbs, col, lf_idx, bl + 1)?;
                bp = PARTITION_SPLIT;
            } else {
                bp = PARTITION_V;
                self.decode_block(c, row, col, lf_idx, bl, bp)?;
            }
        } else {
            bp = PARTITION_SPLIT;
            self.decode_sb(c, row, col, lf_idx, bl + 1)?;
        }
        self.counts.partition[bl][p_idx as usize][bp] += 1;
        Ok(())
    }

    fn decode_block(
        &mut self,
        c: &mut RangeCoder,
        row: usize,
        col: usize,
        lf_idx: usize,
        bl: usize,
        bp: usize,
    ) -> Result<()> {
        let bs = bl * 3 + bp;
        let w4 = BWH_TAB[1][bs][0] as usize;
        let h4 = BWH_TAB[1][bs][1] as usize;
        let row7 = row & 7;
        let col7 = col & 7;
        let mut b = Block::default();
        b.bs = bs;
        let min_mv = Mv {
            x: (-(128i32 + col as i32 * 64)) as i16,
            y: (-(128i32 + row as i32 * 64)) as i16,
        };
        let max_mv = Mv {
            x: (128i32 + (self.hdr.cols as i32 - col as i32 - w4 as i32) * 64) as i16,
            y: (128i32 + (self.hdr.rows as i32 - row as i32 - h4 as i32) * 64) as i16,
        };
        self.decode_mode(c, row, col, bs, &mut b, min_mv, max_mv)?;
        let tx = b.tx;
        b.uvtx = if w4 * 2 == (1 << tx) || h4 * 2 == (1 << tx) { tx - 1 } else { tx };

        let mut ycoef = [0i16; 4096];
        let mut y_eob = [0u16; 256];
        let mut ucoef = [0i16; 1024];
        let mut vcoef = [0i16; 1024];
        let mut u_eob = [0u16; 64];
        let mut v_eob = [0u16; 64];

        if !b.skip {
            let has = self.decode_coeffs(c, row, col, &b, &mut ycoef, &mut y_eob, &mut ucoef, &mut u_eob, &mut vcoef, &mut v_eob);
            if !has && b.bs <= BS_8x8 && !b.intra {
                b.skip = true;
                self.set_skip_ctx(row, col, w4, h4, true);
            }
        } else {
            self.set_skip_ctx(row, col, w4, h4, false);
        }

        // 重建（写入当前帧）
        if b.intra {
            self.recon_intra_block(row, col, &b, &mut ycoef, &y_eob, &mut ucoef, &u_eob, &mut vcoef, &v_eob);
        } else {
            self.recon_inter_block(row, col, &b, &mut ycoef, &y_eob, &mut ucoef, &u_eob, &mut vcoef, &v_eob)?;
        }

        // 滤波强度与边掩码
        let m = if b.mode[3] != ZEROMV { 1 } else { 0 };
        let lvl = if b.intra {
            b.seg_lflvl[0][m]
        } else {
            b.seg_lflvl[b.refs[0].min(2) + 1][m]
        };
        if self.hdr.filter_level > 0 && lvl > 0 {
            let x_end = (self.hdr.cols - col).min(w4);
            let y_end = (self.hdr.rows - row).min(h4);
            let skip_inter = !b.intra && b.skip;
            {
                let lf = &mut self.lflvl[lf_idx];
                for y in 0..h4 {
                    for x in 0..w4 {
                        lf.level[(row7 + y) * 8 + col7 + x] = lvl;
                    }
                }
                let col_end = if (self.hdr.cols & 1) != 0 && col + w4 >= self.hdr.cols { self.hdr.cols & 7 } else { 0 };
                let row_end = if (self.hdr.rows & 1) != 0 && row + h4 >= self.hdr.rows { self.hdr.rows & 7 } else { 0 };
                mask_edges(&mut lf.mask[0], 0, 0, row7, col7, x_end, y_end, 0, 0, b.tx, skip_inter);
                mask_edges(&mut lf.mask[1], 1, 1, row7, col7, x_end, y_end, col_end, row_end, b.uvtx, skip_inter);
            }
        }
        let _ = tx;
        Ok(())
    }

    fn set_skip_ctx(&mut self, row: usize, col: usize, w4: usize, h4: usize, skip: bool) {
        let row7 = row & 7;
        if skip {
            for x in 0..w4 {
                self.above.skip[col + x] = 1;
            }
            for y in 0..h4 {
                self.left.skip[row7 + y] = 1;
            }
            return;
        }
        // 跳过的块：清零该块覆盖区域的 nnz 上下文（y 为 4x4 粒度、uv 为 8x8 粒度）
        for x in 0..w4 {
            self.above.y_nnz[(col + x) * 2] = 0;
            self.above.y_nnz[(col + x) * 2 + 1] = 0;
            self.above.uv_nnz[0][col + x] = 0;
            self.above.uv_nnz[1][col + x] = 0;
        }
        for y in 0..h4 {
            self.left.y_nnz[(row7 + y) * 2] = 0;
            self.left.y_nnz[(row7 + y) * 2 + 1] = 0;
            self.left.uv_nnz[0][row7 + y] = 0;
            self.left.uv_nnz[1][row7 + y] = 0;
        }
    }

    fn decode_mode(
        &mut self,
        c: &mut RangeCoder,
        row: usize,
        col: usize,
        bs: usize,
        b: &mut Block,
        min_mv: Mv,
        max_mv: Mv,
    ) -> Result<()> {
        let row7 = row & 7;
        let col7 = col & 7;
        let max_tx = MAX_TX_FOR_BL[bs];
        let bw4 = BWH_TAB[1][bs][0] as usize;
        let bh4 = BWH_TAB[1][bs][1] as usize;
        let w4_full = bw4;
        let w4 = (self.hdr.cols - col).min(bw4);
        let bh4_full = bh4;
        let h4 = (self.hdr.rows - row).min(bh4);
        let have_a = row > 0;
        let have_l = col > self.left.tile_col_start;
        let mut vref = 0usize;
        let mut filter_id = 0usize;

        // ---- segmentation id ----
        if !self.hdr.seg_enabled {
            b.seg_id = 0;
        } else if self.hdr.keyframe || self.hdr.intraonly {
            b.seg_id = if !self.hdr.seg_update_map {
                0
            } else {
                c.get_tree(&SEGMENTATION_TREE, &self.hdr.seg_prob[..7])
            };
        } else {
            let pred_cond = !self.hdr.seg_update_map
                || (self.hdr.seg_temporal
                    && c.get_prob(self.hdr.seg_pred_prob[self.above.segpred[col] as usize + self.left.segpred[row7] as usize]) != 0);
            if pred_cond {
                let mut pred = 8usize;
                if !self.hdr.errorres {
                    if let Some(ref prev) = self.ref_segmap {
                        if !prev.seg.is_empty() {
                            let st = prev.mv_stride;
                            for y in 0..h4 {
                                let idx_base = (y + row) * st + col;
                                for x in 0..w4 {
                                    if idx_base + x < prev.seg.len() {
                                        pred = pred.min(prev.seg[idx_base + x] as usize);
                                    }
                                }
                            }
                        }
                    }
                }
                b.seg_id = if pred < 8 { pred } else { 0 };
                for x in 0..w4 { self.above.segpred[col + x] = 1; }
                for y in 0..h4 { self.left.segpred[row7 + y] = 1; }
            } else {
                b.seg_id = c.get_tree(&SEGMENTATION_TREE, &self.hdr.seg_prob[..7]);
                for x in 0..w4 { self.above.segpred[col + x] = 0; }
                for y in 0..h4 { self.left.segpred[row7 + y] = 0; }
            }
        }
        if self.hdr.seg_enabled && (self.hdr.seg_update_map || self.hdr.keyframe || self.hdr.intraonly) {
            let feat = self.hdr.seg_feat[b.seg_id];
            b.seg_qmul = feat.qmul;
            b.seg_lflvl = feat.lflvl;
            if let Some(ref mut f) = self.frame {
                let st = f.mv_stride;
                for y in 0..bh4 {
                    for x in 0..bw4 {
                        let idx = (row + y) * st + col + x;
                        if idx < f.seg.len() {
                            f.seg[idx] = b.seg_id as u8;
                        }
                    }
                }
            }
        } else {
            let feat = self.hdr.seg_feat[0];
            b.seg_qmul = feat.qmul;
            b.seg_lflvl = feat.lflvl;
        }
        b.segpred = (have_a && self.above.segpred[col] != 0) as u8;

        // ---- skip ----
        b.skip = self.hdr.seg_enabled && self.hdr.seg_feat[b.seg_id].skip_enabled;
        if !b.skip {
            let c2 = (self.left.skip[row7] + self.above.skip[col]) as usize;
            b.skip = c.get_prob(self.prob.p.skip[c2]) != 0;
            self.counts.skip[c2][b.skip as usize] += 1;
        }

        // ---- intra/inter ----
        if self.hdr.keyframe || self.hdr.intraonly {
            b.intra = true;
        } else if self.hdr.seg_enabled && self.hdr.seg_feat[b.seg_id].ref_enabled {
            b.intra = self.hdr.seg_feat[b.seg_id].ref_val == 0;
        } else {
            let ai = self.above.intra[col];
            let li = self.left.intra[row7];
            let c2 = if have_a && have_l {
                let t = ai + li;
                (t + (t == 2) as u8) as usize
            } else if have_a {
                (2 * ai) as usize
            } else if have_l {
                (2 * li) as usize
            } else {
                0
            };
            let bit = c.get_prob(self.prob.p.intra[c2]);
            self.counts.intra[c2][bit as usize] += 1;
            b.intra = bit == 0;
        }

        // ---- tx size ----
        if (b.intra || !b.skip) && self.hdr.txfmmode == TX_SWITCHABLE {
            let c2 = if have_a {
                if have_l {
                    let a = if self.above.skip[col] != 0 { max_tx } else { self.above.txfm[col] as usize };
                    let l = if self.left.skip[row7] != 0 { max_tx } else { self.left.txfm[row7] as usize };
                    ((a + l) > max_tx) as usize
                } else {
                    if self.above.skip[col] != 0 { 1 } else { ((self.above.txfm[col] as usize) * 2 > max_tx) as usize }
                }
            } else if have_l {
                if self.left.skip[row7] != 0 { 1 } else { ((self.left.txfm[row7] as usize) * 2 > max_tx) as usize }
            } else {
                1
            };
            match max_tx {
                TX_32X32 => {
                    b.tx = c.get_prob(self.prob.p.tx32p[c2][0]) as usize;
                    if b.tx != 0 {
                        b.tx += c.get_prob(self.prob.p.tx32p[c2][1]) as usize;
                        if b.tx == 2 {
                            b.tx += c.get_prob(self.prob.p.tx32p[c2][2]) as usize;
                        }
                    }
                    self.counts.tx32p[c2][b.tx] += 1;
                }
                TX_16X16 => {
                    b.tx = c.get_prob(self.prob.p.tx16p[c2][0]) as usize;
                    if b.tx != 0 {
                        b.tx += c.get_prob(self.prob.p.tx16p[c2][1]) as usize;
                    }
                    self.counts.tx16p[c2][b.tx] += 1;
                }
                TX_8X8 => {
                    b.tx = c.get_prob(self.prob.p.tx8p[c2]) as usize;
                    self.counts.tx8p[c2][b.tx] += 1;
                }
                _ => b.tx = TX_4X4,
            }
        } else {
            b.tx = max_tx.min(self.hdr.txfmmode);
        }

        // ---- modes ----
        if self.hdr.keyframe || self.hdr.intraonly {
            b.comp = false;
            if bs > BS_8x8 {
                let mut a0 = self.above.mode[col * 2] as usize;
                let mut a1 = self.above.mode[col * 2 + 1] as usize;
                let mut l0 = self.left.mode[row7 * 2] as usize;
                let mut l1 = self.left.mode[row7 * 2 + 1] as usize;
                b.mode[0] = c.get_tree(&INTRAMODE_TREE, &DEFAULT_KF_YMODE_PROBS[a0][l0]);
                a0 = b.mode[0];
                if bs != BS_8x4 {
                    b.mode[1] = c.get_tree(&INTRAMODE_TREE, &DEFAULT_KF_YMODE_PROBS[a1][b.mode[0]]);
                    l0 = b.mode[1]; a1 = b.mode[1];
                } else {
                    l0 = b.mode[0]; a1 = b.mode[0]; b.mode[1] = b.mode[0];
                }
                if bs != BS_4x8 {
                    b.mode[2] = c.get_tree(&INTRAMODE_TREE, &DEFAULT_KF_YMODE_PROBS[a0][l1]);
                    a0 = b.mode[2];
                    if bs != BS_8x4 {
                        b.mode[3] = c.get_tree(&INTRAMODE_TREE, &DEFAULT_KF_YMODE_PROBS[a1][b.mode[2]]);
                        l1 = b.mode[3]; a1 = b.mode[3];
                    } else {
                        l1 = b.mode[2]; a1 = b.mode[2]; b.mode[3] = b.mode[2];
                    }
                } else {
                    b.mode[2] = b.mode[0];
                    l1 = b.mode[1]; a1 = b.mode[1]; b.mode[3] = b.mode[1];
                }
                self.above.mode[col * 2] = a0 as u8;
                self.above.mode[col * 2 + 1] = a1 as u8;
                self.left.mode[row7 * 2] = l0 as u8;
                self.left.mode[row7 * 2 + 1] = l1 as u8;
            } else {
                b.mode[0] = c.get_tree(&INTRAMODE_TREE, &DEFAULT_KF_YMODE_PROBS[self.above.mode[col * 2] as usize][self.left.mode[row7 * 2] as usize]);
                b.mode[3] = b.mode[0]; b.mode[2] = b.mode[0]; b.mode[1] = b.mode[0];
                for x in 0..BWH_TAB[0][bs][0] as usize { self.above.mode[col * 2 + x] = b.mode[0] as u8; }
                for y in 0..BWH_TAB[0][bs][1] as usize { self.left.mode[row7 * 2 + y] = b.mode[0] as u8; }
            }
            b.uvmode = c.get_tree(&INTRAMODE_TREE, &DEFAULT_KF_UVMODE_PROBS[b.mode[3]]);
        } else if b.intra {
            b.comp = false;
            if bs > BS_8x8 {
                b.mode[0] = c.get_tree(&INTRAMODE_TREE, &self.prob.p.y_mode[0]);
                self.counts.y_mode[0][b.mode[0]] += 1;
                if bs != BS_8x4 {
                    b.mode[1] = c.get_tree(&INTRAMODE_TREE, &self.prob.p.y_mode[0]);
                    self.counts.y_mode[0][b.mode[1]] += 1;
                } else { b.mode[1] = b.mode[0]; }
                if bs != BS_4x8 {
                    b.mode[2] = c.get_tree(&INTRAMODE_TREE, &self.prob.p.y_mode[0]);
                    self.counts.y_mode[0][b.mode[2]] += 1;
                    if bs != BS_8x4 {
                        b.mode[3] = c.get_tree(&INTRAMODE_TREE, &self.prob.p.y_mode[0]);
                        self.counts.y_mode[0][b.mode[3]] += 1;
                    } else { b.mode[3] = b.mode[2]; }
                } else {
                    b.mode[2] = b.mode[0]; b.mode[3] = b.mode[1];
                }
            } else {
                let size_group = [3usize, 3, 3, 3, 2, 2, 2, 1, 1, 1];
                let sz = size_group[bs];
                b.mode[0] = c.get_tree(&INTRAMODE_TREE, &self.prob.p.y_mode[sz]);
                b.mode[1] = b.mode[0]; b.mode[2] = b.mode[0]; b.mode[3] = b.mode[0];
                self.counts.y_mode[sz][b.mode[3]] += 1;
            }
            b.uvmode = c.get_tree(&INTRAMODE_TREE, &self.prob.p.uv_mode[b.mode[3]]);
            self.counts.uv_mode[b.mode[3]][b.uvmode] += 1;
        } else {
            // inter
            let seg_ref = self.hdr.seg_enabled && self.hdr.seg_feat[b.seg_id].ref_enabled;
            if seg_ref {
                b.comp = false;
                b.refs[0] = self.hdr.seg_feat[b.seg_id].ref_val as usize - 1;
            } else {
                if self.hdr.comppredmode != PRED_SWITCHABLE {
                    b.comp = self.hdr.comppredmode == PRED_COMPREF;
                } else {
                    let c2: usize;
                    if have_a && have_l {
                        let comp_a = self.above.comp[col] != 0;
                        let comp_l = self.left.comp[row7] != 0;
                        if comp_a && comp_l {
                            c2 = 4;
                        } else if comp_a {
                            c2 = 2 + ((self.left.intra[row7] != 0) || (self.left.refs[row7] as usize == self.hdr.fixcompref)) as usize;
                        } else if comp_l {
                            c2 = 2 + ((self.above.intra[col] != 0) || (self.above.refs[col] as usize == self.hdr.fixcompref)) as usize;
                        } else {
                            let x = (self.above.intra[col] == 0 && self.above.refs[col] as usize == self.hdr.fixcompref) as usize;
                            let y = (self.left.intra[row7] == 0 && self.left.refs[row7] as usize == self.hdr.fixcompref) as usize;
                            c2 = x ^ y;
                        }
                    } else if have_a {
                        if self.above.comp[col] != 0 { c2 = 3; }
                        else { c2 = (self.above.intra[col] == 0 && self.above.refs[col] as usize == self.hdr.fixcompref) as usize; }
                    } else if have_l {
                        if self.left.comp[row7] != 0 { c2 = 3; }
                        else { c2 = (self.left.intra[row7] == 0 && self.left.refs[row7] as usize == self.hdr.fixcompref) as usize; }
                    } else { c2 = 1; }
                    let bit = c.get_prob(self.prob.p.comp[c2]) as usize;
                    self.counts.comp[c2][bit] += 1;
                    b.comp = bit != 0;
                }

                if b.comp {
                    let fix_idx = self.hdr.signbias[self.hdr.fixcompref] as usize;
                    let var_idx = 1 - fix_idx;
                    b.refs[fix_idx] = self.hdr.fixcompref;
                    let c2: usize;
                    if have_a {
                        if have_l {
                            let ai = self.above.intra[col] != 0;
                            let li = self.left.intra[row7] != 0;
                            if ai {
                                if li { c2 = 2; }
                                else { c2 = 1 + 2 * ((self.left.refs[row7] as usize) != self.hdr.varcompref[1]) as usize; }
                            } else if li {
                                c2 = 1 + 2 * ((self.above.refs[col] as usize) != self.hdr.varcompref[1]) as usize;
                            } else {
                                let rl = self.left.refs[row7] as usize;
                                let ra = self.above.refs[col] as usize;
                                let cl = self.left.comp[row7] != 0;
                                let ca = self.above.comp[col] != 0;
                                if rl == ra && ra == self.hdr.varcompref[1] {
                                    c2 = 0;
                                } else if !cl && !ca {
                                    if (ra == self.hdr.fixcompref && rl == self.hdr.varcompref[0]) ||
                                       (rl == self.hdr.fixcompref && ra == self.hdr.varcompref[0]) {
                                        c2 = 4;
                                    } else { c2 = if ra == rl { 3 } else { 1 }; }
                                } else if !cl {
                                    if ra == self.hdr.varcompref[1] && rl != self.hdr.varcompref[1] { c2 = 1; }
                                    else { c2 = if rl == self.hdr.varcompref[1] && ra != self.hdr.varcompref[1] { 2 } else { 4 }; }
                                } else if !ca {
                                    if rl == self.hdr.varcompref[1] && ra != self.hdr.varcompref[1] { c2 = 1; }
                                    else { c2 = if ra == self.hdr.varcompref[1] && rl != self.hdr.varcompref[1] { 2 } else { 4 }; }
                                } else {
                                    c2 = if rl == ra { 4 } else { 2 };
                                }
                            }
                        } else {
                            if self.above.intra[col] != 0 { c2 = 2; }
                            else if self.above.comp[col] != 0 { c2 = 4 * ((self.above.refs[col] as usize) != self.hdr.varcompref[1]) as usize; }
                            else { c2 = 3 * ((self.above.refs[col] as usize) != self.hdr.varcompref[1]) as usize; }
                        }
                    } else if have_l {
                        if self.left.intra[row7] != 0 { c2 = 2; }
                        else if self.left.comp[row7] != 0 { c2 = 4 * ((self.left.refs[row7] as usize) != self.hdr.varcompref[1]) as usize; }
                        else { c2 = 3 * ((self.left.refs[row7] as usize) != self.hdr.varcompref[1]) as usize; }
                    } else { c2 = 2; }
                    let bit = c.get_prob(self.prob.p.comp_ref[c2]) as usize;
                    self.counts.comp_ref[c2][bit] += 1;
                    b.refs[var_idx] = self.hdr.varcompref[bit];
                } else {
                    // single reference
                    let c2: usize;
                    let fix0 = self.hdr.fixcompref == 0;
                    if have_a && self.above.intra[col] == 0 {
                        if have_l && self.left.intra[row7] == 0 {
                            let cl = self.left.comp[row7] != 0;
                            let ca = self.above.comp[col] != 0;
                            let rl = self.left.refs[row7] as usize;
                            let ra = self.above.refs[col] as usize;
                            if cl {
                                if ca {
                                    c2 = 1 + (!fix0 || rl == 0 || ra == 0) as usize;
                                } else {
                                    c2 = 3 * (ra == 0) as usize + (!fix0 || rl == 0) as usize;
                                }
                            } else if ca {
                                c2 = 3 * (rl == 0) as usize + (!fix0 || ra == 0) as usize;
                            } else {
                                c2 = 2 * (rl == 0) as usize + 2 * (ra == 0) as usize;
                            }
                        } else if self.above.intra[col] != 0 {
                            c2 = 2;
                        } else if self.above.comp[col] != 0 {
                            c2 = 1 + (!fix0 || self.above.refs[col] == 0) as usize;
                        } else {
                            c2 = 4 * (self.above.refs[col] == 0) as usize;
                        }
                    } else if have_l && self.left.intra[row7] == 0 {
                        if self.left.intra[row7] != 0 {
                            c2 = 2;
                        } else if self.left.comp[row7] != 0 {
                            c2 = 1 + (!fix0 || self.left.refs[row7] == 0) as usize;
                        } else {
                            c2 = 4 * (self.left.refs[row7] == 0) as usize;
                        }
                    } else {
                        c2 = 2;
                    }
                    let bit = c.get_prob(self.prob.p.single_ref[c2][0]) as usize;
                    self.counts.single_ref[c2][0][bit] += 1;
                    if bit == 0 {
                        b.refs[0] = 0;
                    } else {
                        let c3: usize;
                        let ra = self.above.refs[col] as usize;
                        let rl = self.left.refs[row7] as usize;
                        let ai = self.above.intra[col] != 0;
                        let li = self.left.intra[row7] != 0;
                        let ca = self.above.comp[col] != 0;
                        let cl = self.left.comp[row7] != 0;
                        let fix1 = self.hdr.fixcompref == 1;
                        if have_a {
                            if have_l {
                                if li {
                                    if ai { c3 = 2; }
                                    else if ca { c3 = 1 + 2 * (fix1 || ra == 1) as usize; }
                                    else if ra == 0 { c3 = 3; }
                                    else { c3 = 4 * (ra == 1) as usize; }
                                } else if ai {
                                    if cl { c3 = 1 + 2 * (fix1 || rl == 1) as usize; }
                                    else if rl == 0 { c3 = 3; }
                                    else { c3 = 4 * (rl == 1) as usize; }
                                } else if ca {
                                    if cl {
                                        if rl == ra { c3 = 3 * (fix1 || rl == 1) as usize; }
                                        else { c3 = 2; }
                                    } else {
                                        if rl == 0 { c3 = 1 + 2 * (fix1 || ra == 1) as usize; }
                                        else { c3 = 3 * (rl == 1) as usize + (fix1 || ra == 1) as usize; }
                                    }
                                } else if cl {
                                    if ra == 0 { c3 = 1 + 2 * (fix1 || rl == 1) as usize; }
                                    else { c3 = 3 * (ra == 1) as usize + (fix1 || rl == 1) as usize; }
                                } else if ra == 0 {
                                    if rl == 0 { c3 = 3; }
                                    else { c3 = 4 * (rl == 1) as usize; }
                                } else if rl == 0 {
                                    c3 = 4 * (ra == 1) as usize;
                                } else {
                                    c3 = 2 * (rl == 1) as usize + 2 * (ra == 1) as usize;
                                }
                            } else if ai || (!ca && ra == 0) {
                                c3 = 2;
                            } else if ca {
                                c3 = 3 * (fix1 || ra == 1) as usize;
                            } else {
                                c3 = 4 * (ra == 1) as usize;
                            }
                        } else if have_l {
                            if li || (!cl && rl == 0) {
                                c3 = 2;
                            } else if cl {
                                c3 = 3 * (fix1 || rl == 1) as usize;
                            } else {
                                c3 = 4 * (rl == 1) as usize;
                            }
                        } else {
                            c3 = 2;
                        }
                        let bit2 = c.get_prob(self.prob.p.single_ref[c3][1]) as usize;
                        self.counts.single_ref[c3][1][bit2] += 1;
                        b.refs[0] = 1 + bit2;
                    }
                }
            }

            // inter 模式上下文（大块用 off 偏移定位上/左模式上下文）
            let off = [3usize, 0, 0, 1, 0, 0, 0, 0, 0, 0];
            let c2 = if bs <= BS_8x8 {
                INTER_MODE_CTX_LUT[self.above.mode[col + off[bs]] as usize]
                    [self.left.mode[row7 + off[bs]] as usize] as usize
            } else {
                INTER_MODE_CTX_LUT[self.above.mode[col] as usize][self.left.mode[row7] as usize] as usize
            };

            // FFmpeg 顺序：bs <= BS_8x8 先读单个 inter 模式，再读 filter；
            // bs > BS_8x8 先读 filter，再逐个读子块模式。
            if bs <= BS_8x8 {
                if self.hdr.seg_enabled && self.hdr.seg_feat[b.seg_id].skip_enabled {
                    b.mode[0] = ZEROMV;
                } else {
                    b.mode[0] = c.get_tree(&INTER_MODE_TREE, &self.prob.p.mv_mode[c2]);
                    self.counts.mv_mode[c2][b.mode[0] - 10] += 1;
                }
            }

            if self.hdr.filtermode == FILTER_SWITCHABLE {
                let cf: usize;
                if have_a && self.above.mode[col] as usize >= NEARESTMV {
                    if have_l && self.left.mode[row7] as usize >= NEARESTMV {
                        let af = self.above.filter[col];
                        let lf = self.left.filter[row7];
                        cf = if af == lf { lf as usize } else { 3 };
                    } else { cf = self.above.filter[col] as usize; }
                } else if have_l && self.left.mode[row7] as usize >= NEARESTMV {
                    cf = self.left.filter[row7] as usize;
                } else { cf = 3; }
                filter_id = c.get_tree(&FILTER_TREE, &self.prob.p.filter[cf]);
                self.counts.filter[cf][filter_id] += 1;
                b.filter = FILTER_LUT[filter_id] as usize;
            } else {
                b.filter = self.hdr.filtermode;
            }

            if bs > BS_8x8 {
                b.mode[0] = c.get_tree(&INTER_MODE_TREE, &self.prob.p.mv_mode[c2]);
                self.counts.mv_mode[c2][b.mode[0] - 10] += 1;
                fill_mv(self, c, row, col, b, 0, true, min_mv, max_mv)?;
                if bs != BS_8x4 {
                    b.mode[1] = c.get_tree(&INTER_MODE_TREE, &self.prob.p.mv_mode[c2]);
                    self.counts.mv_mode[c2][b.mode[1] - 10] += 1;
                    fill_mv(self, c, row, col, b, 1, true, min_mv, max_mv)?;
                } else {
                    b.mode[1] = b.mode[0];
                    b.mv[1] = b.mv[0];
                }
                if bs != BS_4x8 {
                    b.mode[2] = c.get_tree(&INTER_MODE_TREE, &self.prob.p.mv_mode[c2]);
                    self.counts.mv_mode[c2][b.mode[2] - 10] += 1;
                    fill_mv(self, c, row, col, b, 2, true, min_mv, max_mv)?;
                    if bs != BS_8x4 {
                        b.mode[3] = c.get_tree(&INTER_MODE_TREE, &self.prob.p.mv_mode[c2]);
                        self.counts.mv_mode[c2][b.mode[3] - 10] += 1;
                        fill_mv(self, c, row, col, b, 3, true, min_mv, max_mv)?;
                    } else {
                        b.mode[3] = b.mode[2];
                        b.mv[3] = b.mv[2];
                    }
                } else {
                    b.mode[2] = b.mode[0];
                    b.mv[2] = b.mv[0];
                    b.mode[3] = b.mode[1];
                    b.mv[3] = b.mv[1];
                }
            } else {
                fill_mv(self, c, row, col, b, 0, false, min_mv, max_mv)?;
                b.mode[1] = b.mode[0];
                b.mode[2] = b.mode[0];
                b.mode[3] = b.mode[0];
                b.mv[1] = b.mv[0];
                b.mv[2] = b.mv[0];
                b.mv[3] = b.mv[0];
            }
            vref = b.refs[if b.comp { self.hdr.signbias[self.hdr.varcompref[0]] as usize } else { 0 }];
        }

        // ---- 更新块上下文 ----
        let n_above = w4_full;
        let n_left = bh4_full;
        for x in 0..n_above {
            let i = col + x;
            self.above.skip[i] = b.skip as u8;
            self.above.txfm[i] = b.tx as u8;
            self.above.partition[i] = ABOVE_CTX[bs];
            if !self.hdr.keyframe && !self.hdr.intraonly {
                self.above.intra[i] = b.intra as u8;
                self.above.comp[i] = b.comp as u8;
                self.above.mode[i] = b.mode[3] as u8;
                if !b.intra {
                    self.above.refs[i] = vref as u8;
                    if self.hdr.filtermode == FILTER_SWITCHABLE {
                        self.above.filter[i] = filter_id as u8;
                    }
                }
            }
        }
        for y in 0..n_left {
            let i = row7 + y;
            self.left.skip[i] = b.skip as u8;
            self.left.txfm[i] = b.tx as u8;
            self.left.partition[i] = LEFT_CTX[bs];
            if !self.hdr.keyframe && !self.hdr.intraonly {
                self.left.intra[i] = b.intra as u8;
                self.left.comp[i] = b.comp as u8;
                self.left.mode[i] = b.mode[3] as u8;
                if !b.intra {
                    self.left.refs[i] = vref as u8;
                    if self.hdr.filtermode == FILTER_SWITCHABLE {
                        self.left.filter[i] = filter_id as u8;
                    }
                }
            }
        }

        // ---- 更新 mv 上下文与运动场 ----
        self.update_mv_ctx(row, col, row7, col7, bs, b, min_mv, max_mv);

        // 运动场（供后续帧 use_last_frame_mvs 与环内参考）
        if let Some(ref mut f) = self.frame {
            let st = f.mv_stride;
            for y in 0..h4 {
                let o = (row + y) * st + col;
                for x in 0..w4 {
                    let idx = o + x;
                    if idx >= f.mv.len() { continue; }
                    if b.intra {
                        f.mv[idx].refs = [-1, -1];
                    } else if b.comp {
                        f.mv[idx].refs = [b.refs[0] as i8, b.refs[1] as i8];
                        f.mv[idx].mv = [b.mv[3][0], b.mv[3][1]];
                    } else {
                        f.mv[idx].refs = [b.refs[0] as i8, -1];
                        f.mv[idx].mv[0] = b.mv[3][0];
                    }
                }
            }
        }
        let _ = (row7, col7, have_a, have_l, min_mv, max_mv);
        Ok(())
    }

    fn update_mv_ctx(&mut self, row: usize, col: usize, row7: usize, col7: usize, bs: usize, b: &Block, _min_mv: Mv, _max_mv: Mv) {
        let _ = (row, row7, col7);
        if self.hdr.keyframe || self.hdr.intraonly {
            return;
        }
        let w4 = BWH_TAB[1][bs][0] as usize;
        let h4 = BWH_TAB[1][bs][1] as usize;
        if bs > BS_8x8 {
            // 子 8x8：上方保存左下/右下的 MVs，左侧保存右上/右下的 MVs
            // 对应 FFmpeg: above_mv_ctx[col*2+0] = mv[2], [col*2+1] = mv[3]；
            // left_mv_ctx[row7*2+0] = mv[1], [row7*2+1] = mv[3]
            // 但我们的 mv 数组是单参考 Mv，FFmpeg 中 mv 是 [Mv;2] 复合对；
            // 这里只存参考0 的 Mv（复合场景在 mc 中重新求）。
            self.above.mv[col * 2] = b.mv[2];
            self.above.mv[col * 2 + 1] = b.mv[3];
            self.left.mv[row7 * 2] = b.mv[1];
            self.left.mv[row7 * 2 + 1] = b.mv[3];
        } else {
            for n in 0..w4 * 2 {
                self.above.mv[col * 2 + n] = b.mv[3];
            }
            for n in 0..h4 * 2 {
                self.left.mv[row7 * 2 + n] = b.mv[3];
            }
        }
    }

    fn decode_coeffs(
        &mut self,
        c: &mut RangeCoder,
        row: usize,
        col: usize,
        b: &Block,
        ycoef: &mut [i16; 4096],
        yeob: &mut [u16; 256],
        ucoef: &mut [i16; 1024],
        ueob: &mut [u16; 64],
        vcoef: &mut [i16; 1024],
        veob: &mut [u16; 64],
    ) -> bool {
        let cols = self.hdr.cols;
        let rows = self.hdr.rows;
        let row7 = row & 7;
        let is_inter = !b.intra;
        let lossless = self.hdr.lossless as usize;
        let tx = b.tx;
        let w4 = (BWH_TAB[1][b.bs][0] as usize) << 1;
        let h4 = (BWH_TAB[1][b.bs][1] as usize) << 1;
        let end_x = (2 * (cols - col)).min(w4);
        let end_y = (2 * (rows - row)).min(h4);
        let band_counts: [[i16; 8]; 4] = [
            [1, 2, 3, 4, 3, 3, 0, 0],
            [1, 2, 3, 4, 11, 43, 0, 0],
            [1, 2, 3, 4, 11, 235, 0, 0],
            [1, 2, 3, 4, 11, 1003, 0, 0],
        ];
        let mut total = false;

        let p_y = &self.prob.coef[tx][0][is_inter as usize];
        let cnt_y = &mut self.counts.coef[tx][0][is_inter as usize];
        let eob_y = &mut self.counts.eob[tx][0][is_inter as usize];
        let a_off = col * 2;
        let l_off = row7 * 2;
        let step_for_tx = [1usize, 2, 4, 8];
        let step = if lossless != 0 { 1 } else { step_for_tx[tx] };
        if step > 1 {
            for n in (0..end_y).step_by(step) {
                let any = self.left.y_nnz[l_off + n..l_off + n + step].iter().any(|&v| v != 0);
                self.left.y_nnz[l_off + n] = any as u8;
            }
            for n in (0..end_x).step_by(step) {
                let any = self.above.y_nnz[a_off + n..a_off + n + step].iter().any(|&v| v != 0);
                self.above.y_nnz[a_off + n] = any as u8;
            }
        }
        let qmul_y = b.seg_qmul[0];
        let scan_tx_idx = if lossless != 0 { 4 } else { tx };
        let mut n = 0usize;
        let mut y = 0usize;
        while y < end_y {
            let mut x = 0usize;
            while x < end_x {
                let mode_index = if b.bs > BS_8x8 { n } else { 0 };
                let txtp = if b.intra { INTRA_TXFM_TYPE[b.mode[mode_index]] as usize } else { 0 };
                let scan = get_scan(scan_tx_idx, txtp);
                let nb = get_nb(scan_tx_idx, txtp);
                let nnz = (self.above.y_nnz[a_off + x] + self.left.y_nnz[l_off + y]) as usize;
                let ret = coeffs_b(
                    c, &mut ycoef[16 * n..], 16 * step * step, (lossless == 0) && (tx == TX_32X32),
                    cnt_y, eob_y, p_y, nnz, scan, nb, &band_counts[if lossless != 0 { 0 } else { tx }], qmul_y,
                );
                self.above.y_nnz[a_off + x] = (ret != 0) as u8;
                self.left.y_nnz[l_off + y] = (ret != 0) as u8;
                total |= ret != 0;
                if n < yeob.len() { yeob[n] = ret as u16; }
                x += step;
                n += step * step;
            }
            y += step;
        }
        if step > 1 {
            splat_ctx(&mut self.above.y_nnz[a_off..], end_x, step, end_x == w4);
            splat_ctx(&mut self.left.y_nnz[l_off..], end_y, step, end_y == h4);
        }

        // 色度：4:2:0
        let uvtx = b.uvtx;
        let p_uv = &self.prob.coef[uvtx][1][is_inter as usize];
        let cnt_uv = &mut self.counts.coef[uvtx][1][is_inter as usize];
        let eob_uv = &mut self.counts.eob[uvtx][1][is_inter as usize];
        let w4c = w4 >> 1;
        let h4c = h4 >> 1;
        let end_xc = end_x >> 1;
        let end_yc = end_y >> 1;
        let step_uv = step_for_tx[uvtx];
        let uv_band = &band_counts[uvtx];
        let scan_uv = get_scan(uvtx, 0);
        let nb_uv = get_nb(uvtx, 0);
        let qmul_uv = b.seg_qmul[1];
        for pl in 0..2 {
            let (coef, eob_arr) = if pl == 0 { (&mut *ucoef, &mut *ueob) } else { (&mut *vcoef, &mut *veob) };
            if step_uv > 1 {
                for n in (0..end_yc).step_by(step_uv) {
                    let any = self.left.uv_nnz[pl][row7 + n..row7 + n + step_uv].iter().any(|&v| v != 0);
                    self.left.uv_nnz[pl][row7 + n] = any as u8;
                }
                for n in (0..end_xc).step_by(step_uv) {
                    let any = self.above.uv_nnz[pl][col + n..col + n + step_uv].iter().any(|&v| v != 0);
                    self.above.uv_nnz[pl][col + n] = any as u8;
                }
            }
            let mut n = 0usize;
            let mut y = 0usize;
            while y < end_yc {
                let mut x = 0usize;
                while x < end_xc {
                    let nnz = (self.above.uv_nnz[pl][col + x] + self.left.uv_nnz[pl][row7 + y]) as usize;
                    let ret = coeffs_b(
                        c, &mut coef[16 * n..], 16 * step_uv * step_uv, (lossless == 0) && (uvtx == TX_32X32),
                        cnt_uv, eob_uv, p_uv, nnz, scan_uv, nb_uv, uv_band, qmul_uv,
                    );
                    self.above.uv_nnz[pl][col + x] = (ret != 0) as u8;
                    self.left.uv_nnz[pl][row7 + y] = (ret != 0) as u8;
                    total |= ret != 0;
                    if n < eob_arr.len() { eob_arr[n] = ret as u16; }
                    x += step_uv;
                    n += step_uv * step_uv;
                }
                y += step_uv;
            }
            if step_uv > 1 {
                splat_ctx(&mut self.above.uv_nnz[pl][col..], end_xc, step_uv, end_xc == w4c);
                splat_ctx(&mut self.left.uv_nnz[pl][row7..], end_yc, step_uv, end_yc == h4c);
            }
        }
        total
    }

    fn recon_intra_block(
        &mut self,
        row: usize,
        col: usize,
        b: &Block,
        ycoef: &mut [i16; 4096],
        yeob: &[u16; 256],
        ucoef: &mut [i16; 1024],
        ueob: &[u16; 64],
        vcoef: &mut [i16; 1024],
        veob: &[u16; 64],
    ) {
        let cols = self.hdr.cols;
        let rows = self.hdr.rows;
        let tile_col_start = self.left.tile_col_start;
        let lossless_tx = 4 * self.hdr.lossless as usize;
        let w4 = (BWH_TAB[1][b.bs][0] as usize) << 1;
        let h4 = (BWH_TAB[1][b.bs][1] as usize) << 1;
        let tx = b.tx;
        let step1d = 1usize << tx;
        let step = step1d * step1d;
        let end_x = (2 * (cols - col)).min(w4);
        let end_y = (2 * (rows - row)).min(h4);
        let mut n = 0usize;
        let mut y = 0usize;
        while y < end_y {
            let mut x = 0usize;
            while x < end_x {
                let mode = b.mode[if b.bs > BS_8x8 && tx == TX_4X4 { y * 2 + x } else { 0 }];
                let eob = yeob[n] as usize;
                let px = col * 8 + x * 4;
                let py = row * 8 + y * 4;
                let (mut pred, pn) = build_intra_pred(
                    self.frame.as_ref().unwrap(), 0, cols, rows, px, py, tx, mode,
                    x < w4 - 1, tile_col_start,
                );
                if eob > 0 {
                    let txtp = INTRA_TXFM_TYPE[mode] as usize;
                    itxfm_add(&mut pred[..pn * pn], pn, &mut ycoef[..], 16 * n, eob, lossless_tx + tx, txtp, 1);
                }
                write_plane(self.frame.as_mut().unwrap(), 0, px, py, pn, &pred[..pn * pn]);
                x += step1d;
                n += step;
            }
            y += step1d;
        }
        // U/V
        let uvtx = b.uvtx;
        let w4c = w4 >> 1;
        let h4c = h4 >> 1;
        let end_xc = end_x >> 1;
        let end_yc = end_y >> 1;
        let step1dc = 1usize << uvtx;
        let stepc = step1dc * step1dc;
        let mode = b.uvmode;
        for pl in 0..2usize {
            let (coef, eob_arr): (&mut [i16; 1024], &[u16; 64]) = if pl == 0 {
                (&mut *ucoef, &*ueob)
            } else {
                (&mut *vcoef, &*veob)
            };
            let mut n = 0usize;
            let mut y = 0usize;
            while y < end_yc {
                let mut x = 0usize;
                while x < end_xc {
                    let eob = eob_arr[n] as usize;
                    let px = col * 4 + x * 4;
                    let py = row * 4 + y * 4;
                    let (mut pred, pn) = build_intra_pred(
                        self.frame.as_ref().unwrap(), 1 + pl, cols, rows, px, py, uvtx, mode,
                        x < w4c - 1, tile_col_start,
                    );
                    if eob > 0 {
                        itxfm_add(&mut pred[..pn * pn], pn, &mut *coef, 16 * n, eob, lossless_tx + uvtx, 0, 1);
                    }
                    write_plane(self.frame.as_mut().unwrap(), 1 + pl, px, py, pn, &pred[..pn * pn]);
                    x += step1dc;
                    n += stepc;
                }
                y += step1dc;
            }
        }
        let _ = h4c;
    }
}

#[inline]
fn bs_index(b: &Block) -> usize {
    b.bs
}

fn mask_edges(
    mask: &mut [[[u8; 4]; 8]; 2],
    ss_h: usize,
    ss_v: usize,
    row_and_7: usize,
    col_and_7: usize,
    mut w: usize,
    mut h: usize,
    col_end: usize,
    row_end: usize,
    tx: usize,
    skip_inter: bool,
) {
    const WIDE_FILTER_COL_MASK: [usize; 2] = [0x11, 0x01];
    const WIDE_FILTER_ROW_MASK: [usize; 2] = [0x03, 0x07];
    if tx == TX_4X4 && (ss_v | ss_h) != 0 {
        if h == ss_v {
            if row_and_7 & 1 != 0 { return; }
            if row_end == 0 { h += 1; }
        }
        if w == ss_h {
            if col_and_7 & 1 != 0 { return; }
            if col_end == 0 { w += 1; }
        }
    }
    if tx == TX_4X4 && !skip_inter {
        let t = 1usize << col_and_7;
        let m_col = (t << w) - t;
        let m_row_8 = m_col & WIDE_FILTER_COL_MASK[ss_h];
        let m_row_4 = m_col - m_row_8;
        for y in row_and_7..(h + row_and_7) {
            let col_mask_id = 2 - (!(y & WIDE_FILTER_ROW_MASK[ss_v] != 0)) as usize;
            mask[0][y][1] |= m_row_8 as u8;
            mask[0][y][2] |= m_row_4 as u8;
            if (ss_h & ss_v) != 0 && (col_end & 1) != 0 && (y & 1) != 0 {
                mask[1][y][col_mask_id] |= ((t << (w - 1)) - t) as u8;
            } else {
                mask[1][y][col_mask_id] |= m_col as u8;
            }
            if ss_h == 0 { mask[0][y][3] |= m_col as u8; }
            if ss_v == 0 {
                if ss_h != 0 && (col_end & 1) != 0 {
                    mask[1][y][3] |= ((t << (w - 1)) - t) as u8;
                } else {
                    mask[1][y][3] |= m_col as u8;
                }
            }
        }
    } else {
        let t = 1usize << col_and_7;
        let m_col = (t << w) - t;
        if !skip_inter {
            let mask_id = (tx == TX_8X8) as usize;
            let l2 = tx + ss_h - 1;
            let masks: [usize; 4] = [0xff, 0x55, 0x11, 0x01];
            let m_row = m_col & masks[l2];
            if ss_h != 0 && tx > TX_8X8 && (w ^ (w - 1)) == 1 {
                let m_row_16 = ((t << (w - 1)) - t) & masks[l2];
                let m_row_8 = m_row - m_row_16;
                for y in row_and_7..(h + row_and_7) {
                    mask[0][y][0] |= m_row_16 as u8;
                    mask[0][y][1] |= m_row_8 as u8;
                }
            } else {
                for y in row_and_7..(h + row_and_7) {
                    mask[0][y][mask_id] |= m_row as u8;
                }
            }
            let l2 = tx + ss_v - 1;
            let step1d = 1usize << l2;
            if ss_v != 0 && tx > TX_8X8 && (h ^ (h - 1)) == 1 {
                let mut y = row_and_7;
                while y < h + row_and_7 - 1 {
                    mask[1][y][0] |= m_col as u8;
                    y += step1d;
                }
                if y - row_and_7 == h - 1 {
                    mask[1][y][1] |= m_col as u8;
                }
            } else {
                let mut y = row_and_7;
                while y < h + row_and_7 {
                    mask[1][y][mask_id] |= m_col as u8;
                    y += step1d;
                }
            }
        } else if tx != TX_4X4 {
            let mask_id = ((tx == TX_8X8) || (h == ss_v)) as usize;
            mask[1][row_and_7][mask_id] |= m_col as u8;
            let mask_id = ((tx == TX_8X8) || (w == ss_h)) as usize;
            for y in row_and_7..(h + row_and_7) {
                mask[0][y][mask_id] |= t as u8;
            }
        } else {
            let t8 = t & WIDE_FILTER_COL_MASK[ss_h];
            let t4 = t - t8;
            for y in row_and_7..(h + row_and_7) {
                mask[0][y][2] |= t4 as u8;
                mask[0][y][1] |= t8 as u8;
            }
            let idx = 2 - (!(row_and_7 & WIDE_FILTER_ROW_MASK[ss_v] != 0)) as usize;
            mask[1][row_and_7][idx] |= m_col as u8;
        }
    }
}

fn splat_ctx(arr: &mut [u8], end: usize, step: usize, unclipped: bool) {
    if step == 2 {
        let mut n = 1;
        while n < end {
            arr[n] = arr[n - 1];
            n += 2;
        }
    } else if step == 4 {
        let mut n = 0;
        while n < end {
            if unclipped {
                let v = arr[n];
                for k in 1..4 { arr[n + k] = v; }
            } else {
                let v = arr[n];
                let cnt = 3.min(end - n - 1);
                for k in 1..=cnt { arr[n + k] = v; }
            }
            n += 4;
        }
    } else if step == 8 {
        let mut n = 0;
        while n < end {
            if unclipped {
                let v = arr[n];
                for k in 1..8 { arr[n + k] = v; }
            } else {
                let v = arr[n];
                let cnt = 7.min(end - n - 1);
                for k in 1..=cnt { arr[n + k] = v; }
            }
            n += 8;
        }
    }
}

fn get_scan(tx: usize, txtp: usize) -> &'static [i16] {
    match tx {
        0 => match txtp { 1 => &COL_SCAN_4X4, 2 => &ROW_SCAN_4X4, _ => &DEFAULT_SCAN_4X4 },
        1 => match txtp { 1 => &COL_SCAN_8X8, 2 => &ROW_SCAN_8X8, _ => &DEFAULT_SCAN_8X8 },
        2 => match txtp { 1 => &COL_SCAN_16X16, 2 => &ROW_SCAN_16X16, _ => &DEFAULT_SCAN_16X16 },
        3 => &DEFAULT_SCAN_32X32,
        _ => &DEFAULT_SCAN_4X4,
    }
}

fn get_nb(tx: usize, txtp: usize) -> &'static [[i16; 2]] {
    match tx {
        0 => match txtp { 1 => &COL_SCAN_4X4_NB, 2 => &ROW_SCAN_4X4_NB, _ => &DEFAULT_SCAN_4X4_NB },
        1 => match txtp { 1 => &COL_SCAN_8X8_NB, 2 => &ROW_SCAN_8X8_NB, _ => &DEFAULT_SCAN_8X8_NB },
        2 => match txtp { 1 => &COL_SCAN_16X16_NB, 2 => &ROW_SCAN_16X16_NB, _ => &DEFAULT_SCAN_16X16_NB },
        3 => &DEFAULT_SCAN_32X32_NB,
        _ => &DEFAULT_SCAN_4X4_NB,
    }
}

fn coeffs_b(
    c: &mut RangeCoder,
    coef: &mut [i16],
    n_coeffs: usize,
    is_tx32: bool,
    cnt: &mut [[[u32; 3]; 6]; 6],
    eob: &mut [[[u32; 2]; 6]; 6],
    p: &[[[u8; 11]; 6]; 6],
    mut nnz: usize,
    scan: &[i16],
    nb: &[[i16; 2]],
    band_counts: &[i16],
    qmul: [i16; 2],
) -> usize {
    let mut i = 0usize;
    let mut band = 0usize;
    let mut band_left = band_counts[0];
    let mut cache = [0u8; 1024];
    'outer: loop {
        if i >= n_coeffs {
            break;
        }
        let tp0 = &p[band][nnz];
        let val = c.get_prob(tp0[0]);
        eob[band][nnz][val as usize] += 1;
        if val == 0 {
            break;
        }
        loop {
            let tp = &p[band][nnz];
            if c.get_prob(tp[1]) == 0 {
                cnt[band][nnz][0] += 1;
                band_left -= 1;
                if band_left == 0 {
                    band += 1;
                    band_left = band_counts[band];
                }
                cache[scan[i] as usize] = 0;
                nnz = ((1 + cache[nb[i][0] as usize] as usize + cache[nb[i][1] as usize] as usize) >> 1) as usize;
                i += 1;
                if i >= n_coeffs {
                    break 'outer;
                }
                continue;
            }
            let rc = scan[i] as usize;
            let magnitude: u32;
            if c.get_prob(tp[2]) == 0 {
                cnt[band][nnz][1] += 1;
                magnitude = 1;
                cache[rc] = 1;
            } else {
                cnt[band][nnz][2] += 1;
                if c.get_prob(tp[3]) == 0 {
                    if c.get_prob(tp[4]) == 0 {
                        magnitude = 2;
                        cache[rc] = 2;
                    } else {
                        let b = c.get_prob(tp[5]);
                        magnitude = 3 + b;
                        cache[rc] = 3;
                    }
                } else if c.get_prob(tp[6]) == 0 {
                    cache[rc] = 4;
                    if c.get_prob(tp[7]) == 0 {
                        magnitude = c.get_prob(159) + 5;
                    } else {
                        magnitude = (c.get_prob(165) << 1) + 7 + c.get_prob(145);
                    }
                } else {
                    cache[rc] = 5;
                    if c.get_prob(tp[8]) == 0 {
                        if c.get_prob(tp[9]) == 0 {
                            magnitude = 11 + (c.get_prob(173) << 2) + (c.get_prob(148) << 1) + c.get_prob(140);
                        } else {
                            magnitude = 19 + (c.get_prob(176) << 3) + (c.get_prob(155) << 2) + (c.get_prob(140) << 1) + c.get_prob(135);
                        }
                    } else if c.get_prob(tp[10]) == 0 {
                        magnitude = 35 + (c.get_prob(180) << 4) + (c.get_prob(157) << 3) + (c.get_prob(141) << 2) + (c.get_prob(134) << 1) + c.get_prob(130);
                    } else {
                        magnitude = 67
                            + (c.get_prob(254) << 13) + (c.get_prob(254) << 12) + (c.get_prob(254) << 11)
                            + (c.get_prob(252) << 10) + (c.get_prob(249) << 9) + (c.get_prob(243) << 8)
                            + (c.get_prob(230) << 7) + (c.get_prob(196) << 6) + (c.get_prob(177) << 5)
                            + (c.get_prob(153) << 4) + (c.get_prob(140) << 3) + (c.get_prob(133) << 2)
                            + (c.get_prob(130) << 1) + c.get_prob(129);
                    }
                }
            }
            band_left -= 1;
            if band_left == 0 {
                band += 1;
                band_left = band_counts[band];
            }
            let sign_neg = c.get_bool() != 0;
            let mut v = if sign_neg { -(magnitude as i32) } else { magnitude as i32 };
            let q = qmul[if i == 0 { 0 } else { 1 }] as i32;
            v *= q;
            if is_tx32 {
                v /= 2;
            }
            if rc < coef.len() {
                coef[rc] = v as i16;
            }
            nnz = ((1 + cache[nb[i][0] as usize] as usize + cache[nb[i][1] as usize] as usize) >> 1) as usize;
            i += 1;
            break;
        }
    }
    i
}

fn write_plane(frame: &mut Vp9Frame, plane: usize, px: usize, py: usize, n: usize, src: &[u8]) {
    let (data, stride): (&mut [u8], usize) = match plane {
        0 => (&mut frame.y, frame.y_stride),
        1 => (&mut frame.u, frame.uv_stride),
        _ => (&mut frame.v, frame.uv_stride),
    };
    for y in 0..n {
        let d = (py + y) * stride + px;
        data[d..d + n].copy_from_slice(&src[y * n..y * n + n]);
    }
}

fn build_intra_pred(
    frame: &Vp9Frame,
    plane: usize,
    cols: usize,
    rows: usize,
    px: usize,
    py: usize,
    tx: usize,
    mode0: usize,
    have_right: bool,
    tile_col_start: usize,
) -> ([u8; 1024], usize) {
    let n = 4usize << tx;
    let (data, stride, limit_w, limit_h): (&[u8], usize, usize, usize) = match plane {
        0 => (&frame.y, frame.y_stride, cols * 8, rows * 8),
        1 => (&frame.u, frame.uv_stride, cols * 4, rows * 4),
        _ => (&frame.v, frame.uv_stride, cols * 4, rows * 4),
    };
    let have_left = if plane == 0 { px > tile_col_start * 8 } else { px > tile_col_start * 4 };
    let have_top = py > 0;
    let mode = convert_intra_mode(mode0, have_left, have_top);
    let (needs_left, needs_top, needs_topleft, needs_topright, invert_left) = pred_needs(mode);
    let mut top = [0u8; 64];
    let mut left = [0u8; 32];
    let mut tl = 128u8;
    if needs_top {
        if have_top {
            let have = limit_w - px;
            let avail = n.min(have);
            for i in 0..avail {
                top[i] = data[(py - 1) * stride + px + i];
            }
            for i in avail..n {
                top[i] = top[avail - 1];
            }
            if tx == 0 && needs_topright {
                if have_right && have >= n + 4 {
                    for i in 0..4 {
                        top[n + i] = data[(py - 1) * stride + px + n + i];
                    }
                } else {
                    let v = top[n - 1];
                    for i in 0..4 {
                        top[n + i] = v;
                    }
                }
            }
        } else {
            for i in 0..n {
                top[i] = 127;
            }
            if tx == 0 && needs_topright {
                for i in 0..4 {
                    top[n + i] = 127;
                }
            }
        }
        if needs_topleft {
            if have_left && have_top {
                tl = data[(py - 1) * stride + px - 1];
            } else {
                tl = if have_top { 129 } else { 127 };
            }
        }
    }
    if needs_left {
        if have_left {
            let have = limit_h - py;
            let avail = n.min(have);
            if invert_left {
                for i in 0..avail {
                    left[i] = data[(py + i) * stride + px - 1];
                }
                for i in avail..n {
                    left[i] = left[avail - 1];
                }
            } else {
                for i in 0..avail {
                    left[n - 1 - i] = data[(py + i) * stride + px - 1];
                }
                for i in 0..n - avail {
                    left[i] = left[n - avail];
                }
            }
        } else {
            for i in 0..n {
                left[i] = 129;
            }
        }
    }
    let mut pred = [0u8; 1024];
    intra_pred(&mut pred[..n * n], n, &left, &top, tl, mode, n);
    (pred, n)
}
