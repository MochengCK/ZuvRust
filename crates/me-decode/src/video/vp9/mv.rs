//! VP9 运动矢量预测/解码，移植自 FFmpeg vp9mvs.c。
#![allow(clippy::too_many_arguments)]
use me_core::Result;
use super::rc::RangeCoder;
use super::tables::*;
use super::*;

const MV_REF_BLK_OFF: [[[i8; 2]; 8]; 13] = [
    [[3, -1], [-1, 3], [4, -1], [-1, 4], [-1, -1], [0, -1], [-1, 0], [6, -1]],
    [[0, -1], [-1, 0], [4, -1], [-1, 2], [-1, -1], [0, -3], [-3, 0], [2, -1]],
    [[-1, 0], [0, -1], [-1, 4], [2, -1], [-1, -1], [-3, 0], [0, -3], [-1, 2]],
    [[1, -1], [-1, 1], [2, -1], [-1, 2], [-1, -1], [0, -3], [-3, 0], [-3, -3]],
    [[0, -1], [-1, 0], [2, -1], [-1, -1], [-1, 1], [0, -3], [-3, 0], [-3, -3]],
    [[-1, 0], [0, -1], [-1, 2], [-1, -1], [1, -1], [-3, 0], [0, -3], [-3, -3]],
    [[0, -1], [-1, 0], [1, -1], [-1, 1], [-1, -1], [0, -3], [-3, 0], [-3, -3]],
    [[0, -1], [-1, 0], [1, -1], [-1, -1], [0, -2], [-2, 0], [-2, -1], [-1, -2]],
    [[-1, 0], [0, -1], [-1, 1], [-1, -1], [-2, 0], [0, -2], [-1, -2], [-2, -1]],
    [[0, -1], [-1, 0], [-1, -1], [0, -2], [-2, 0], [-1, -2], [-2, -1], [-2, -2]],
    [[0, -1], [-1, 0], [-1, -1], [0, -2], [-2, 0], [-1, -2], [-2, -1], [-2, -2]],
    [[0, -1], [-1, 0], [-1, -1], [0, -2], [-2, 0], [-1, -2], [-2, -1], [-2, -2]],
    [[0, -1], [-1, 0], [-1, -1], [0, -2], [-2, 0], [-1, -2], [-2, -1], [-2, -2]],
];

#[inline]
fn clamp_mv(mv: Mv, min_mv: Mv, max_mv: Mv) -> Mv {
    Mv {
        x: mv.x.clamp(min_mv.x, max_mv.x),
        y: mv.y.clamp(min_mv.y, max_mv.y),
    }
}

struct RefMvCtx<'a> {
    mv: Mv,
    mem: Option<Mv>,
    mem_sub8x8: Option<Mv>,
    idx: bool,
    sb: i32,
    ref_idx: usize,
    min_mv: Mv,
    max_mv: Mv,
    _p: std::marker::PhantomData<&'a ()>,
}

impl<'a> RefMvCtx<'a> {
    fn return_direct_mv(&mut self, mv: Mv) -> bool {
        if !self.idx {
            self.mv = mv;
            true
        } else if self.mem.is_none() {
            self.mem = Some(mv);
            false
        } else if self.mem != Some(mv) {
            self.mv = mv;
            true
        } else {
            false
        }
    }

    fn return_mv(&mut self, mv: Mv) -> bool {
        if self.sb > 0 {
            // 只会在 idx==1 时走到这里（idx==0 已在 RETURN_DIRECT 中返回）
            if self.mem_sub8x8.is_none() {
                let tmp = clamp_mv(mv, self.min_mv, self.max_mv);
                if self.mem != Some(tmp) {
                    self.mv = tmp;
                    return true;
                }
                self.mem_sub8x8 = Some(mv);
            } else if self.mem_sub8x8 != Some(mv) {
                let tmp = clamp_mv(mv, self.min_mv, self.max_mv);
                if self.mem != Some(tmp) {
                    self.mv = tmp;
                } else {
                    self.mv = Mv { x: 0, y: 0 };
                }
                return true;
            }
            false
        } else {
            if !self.idx {
                self.mv = clamp_mv(mv, self.min_mv, self.max_mv);
                true
            } else if self.mem.is_none() {
                self.mem = Some(mv);
                false
            } else if self.mem != Some(mv) {
                self.mv = clamp_mv(mv, self.min_mv, self.max_mv);
                true
            } else {
                false
            }
        }
    }

    fn return_scale_mv(&mut self, mv: Mv, scale: bool) -> bool {
        if scale {
            self.return_mv(Mv { x: -mv.x, y: -mv.y })
        } else {
            self.return_mv(mv)
        }
    }
}

impl Vp9Decoder {
    fn find_ref_mvs(
        &self,
        b: &Block,
        row: usize,
        col: usize,
        ref_idx: usize,
        z: usize,
        idx: bool,
        sb: i32,
        min_mv: Mv,
        max_mv: Mv,
    ) -> Mv {
        let mut r = RefMvCtx {
            mv: Mv::default(),
            mem: None,
            mem_sub8x8: None,
            idx,
            sb,
            ref_idx,
            min_mv,
            max_mv,
            _p: std::marker::PhantomData,
        };
        let row7 = row & 7;
        let cur = self.frame.as_ref().unwrap();
        let stride = cur.mv_stride;
        let cols = self.hdr.cols;
        let rows = self.hdr.rows;
        let tile_col_start = self.left.tile_col_start;
        let p = &MV_REF_BLK_OFF[b.bs];
        let mut i = 0usize;
        if sb >= 0 {
            if sb == 1 || sb == 2 {
                if r.return_direct_mv(b.mv[0][z]) { return r.mv; }
            } else if sb == 3 {
                if r.return_direct_mv(b.mv[2][z]) { return r.mv; }
                if r.return_direct_mv(b.mv[1][z]) { return r.mv; }
                if r.return_direct_mv(b.mv[0][z]) { return r.mv; }
            }
            if row > 0 {
                let cell = &cur.mv[(row - 1) * stride + col];
                let slot = 2 * col + (sb as usize & 1);
                if cell.refs[0] as usize == ref_idx && cell.refs[0] >= 0 {
                    if r.return_mv(self.above.mv[slot][0]) { return r.mv; }
                } else if cell.refs[1] as usize == ref_idx && cell.refs[1] >= 0 {
                    if r.return_mv(self.above.mv[slot][1]) { return r.mv; }
                }
            }
            if col > tile_col_start {
                let cell = &cur.mv[row * stride + col - 1];
                let slot = 2 * row7 + ((sb as usize) >> 1);
                if cell.refs[0] as usize == ref_idx && cell.refs[0] >= 0 {
                    if r.return_mv(self.left.mv[slot][0]) { return r.mv; }
                } else if cell.refs[1] as usize == ref_idx && cell.refs[1] >= 0 {
                    if r.return_mv(self.left.mv[slot][1]) { return r.mv; }
                }
            }
            i = 2;
        }
        // 同参考帧的邻域 MV
        for k in i..8 {
            let c = col as isize + p[k][0] as isize;
            let rr = row as isize + p[k][1] as isize;
            if c >= tile_col_start as isize && c < cols as isize && rr >= 0 && rr < rows as isize {
                let cell = &cur.mv[rr as usize * stride + c as usize];
                if cell.refs[0] == ref_idx as i8 {
                    if r.return_mv(cell.mv[0]) { return r.mv; }
                } else if cell.refs[1] == ref_idx as i8 {
                    if r.return_mv(cell.mv[1]) { return r.mv; }
                }
            }
        }
        // 上一帧同位置、同参考帧的 MV
        if self.hdr.use_last_frame_mvs {
            if let Some(prev) = self.prev.as_ref() {
                if row * prev.mv_stride + col < prev.mv.len() {
                    let cell = &prev.mv[row * prev.mv_stride + col];
                    if cell.refs[0] as usize == ref_idx && cell.refs[0] >= 0 {
                        if r.return_mv(cell.mv[0]) { return r.mv; }
                    } else if cell.refs[1] as usize == ref_idx && cell.refs[1] >= 0 {
                        if r.return_mv(cell.mv[1]) { return r.mv; }
                    }
                }
            }
        }
        // 邻域中使用不同参考帧的 MV（按 signbias 取反）
        for k in 0..8 {
            let c = col as isize + p[k][0] as isize;
            let rr = row as isize + p[k][1] as isize;
            if c >= tile_col_start as isize && c < cols as isize && rr >= 0 && rr < rows as isize {
                let cell = &cur.mv[rr as usize * stride + c as usize];
                if cell.refs[0] >= 0 && cell.refs[0] as usize != ref_idx {
                    let sc = self.hdr.signbias[cell.refs[0] as usize] != self.hdr.signbias[ref_idx];
                    if r.return_scale_mv(cell.mv[0], sc) { return r.mv; }
                }
                if cell.refs[1] >= 0 && cell.refs[1] as usize != ref_idx &&
                    (cell.mv[0].x != cell.mv[1].x || cell.mv[0].y != cell.mv[1].y)
                {
                    let sc = self.hdr.signbias[cell.refs[1] as usize] != self.hdr.signbias[ref_idx];
                    if r.return_scale_mv(cell.mv[1], sc) { return r.mv; }
                }
            }
        }
        // 上一帧同位置、不同参考帧的 MV
        if self.hdr.use_last_frame_mvs {
            if let Some(prev) = self.prev.as_ref() {
                if row * prev.mv_stride + col < prev.mv.len() {
                    let cell = &prev.mv[row * prev.mv_stride + col];
                    if cell.refs[0] >= 0 && cell.refs[0] as usize != ref_idx {
                        let sc = self.hdr.signbias[cell.refs[0] as usize] != self.hdr.signbias[ref_idx];
                        if r.return_scale_mv(cell.mv[0], sc) { return r.mv; }
                    }
                    if cell.refs[1] >= 0 && cell.refs[1] as usize != ref_idx &&
                        (cell.mv[0].x != cell.mv[1].x || cell.mv[0].y != cell.mv[1].y)
                    {
                        let sc = self.hdr.signbias[cell.refs[1] as usize] != self.hdr.signbias[ref_idx];
                        if r.return_scale_mv(cell.mv[1], sc) { return r.mv; }
                    }
                }
            }
        }
        clamp_mv(Mv { x: 0, y: 0 }, min_mv, max_mv)
    }

    fn read_mv_component(&mut self, c: &mut RangeCoder, idx: usize, hp: bool) -> i32 {
        let p = self.prob.p.mv_comp[idx];
        let sign = c.get_prob(p.sign) as usize;
        let cls = c.get_tree(&MV_CLASS_TREE, &p.classes);
        let cnt = &mut self.counts.mv_comp[idx];
        cnt.sign[sign] += 1;
        cnt.classes[cls] += 1;
        let mut n: i32;
        if cls != 0 {
            let mut m = 0i32;
            let mut val = 0i32;
            while m < cls as i32 {
                let bit = c.get_prob(p.bits[m as usize]) as usize;
                val |= (bit as i32) << m;
                cnt.bits[m as usize][bit] += 1;
                m += 1;
            }
            n = val << 3;
            let fpidx = c.get_tree(&MV_FP_TREE, &p.fp);
            cnt.fp[fpidx] += 1;
            n |= (fpidx as i32) << 1;
            if hp {
                let bit = c.get_prob(p.hp) as usize;
                cnt.hp[bit] += 1;
                n |= bit as i32;
            } else {
                n |= 1;
                cnt.hp[1] += 1;
            }
            n += 8 << cls;
        } else {
            let b0 = c.get_prob(p.class0) as usize;
            cnt.class0[b0] += 1;
            let fp = c.get_tree(&MV_FP_TREE, &p.class0_fp[b0]);
            cnt.class0_fp[b0][fp] += 1;
            n = ((b0 as i32) << 3) | ((fp as i32) << 1);
            if hp {
                let bit = c.get_prob(p.class0_hp) as usize;
                cnt.class0_hp[bit] += 1;
                n |= bit as i32;
            } else {
                n |= 1;
                cnt.class0_hp[1] += 1;
            }
        }
        if sign != 0 { -(n + 1) } else { n + 1 }
    }
}

pub fn fill_mv(
    dec: &mut Vp9Decoder,
    c: &mut RangeCoder,
    row: usize,
    col: usize,
    b: &mut Block,
    sub: usize,
    is_sub8: bool,
    min_mv: Mv,
    max_mv: Mv,
) -> Result<()> {
    let mode = b.mode[sub];
    let mut mvs = [Mv::default(); 2];
    if mode == ZEROMV {
        b.mv[sub] = [Mv::default(); 2];
        return Ok(());
    }
    let sb = if mode == NEWMV { -1 } else if is_sub8 { sub as i32 } else { -1 };
    let mut hp;
    mvs[0] = dec.find_ref_mvs(b, row, col, b.refs[0], 0, mode == NEARMV, sb, min_mv, max_mv);
    hp = dec.hdr.highprecisionmvs && mvs[0].x.abs() < 64 && mvs[0].y.abs() < 64;
    if (mode == NEWMV || sb == -1) && !hp {
        if mvs[0].y & 1 != 0 {
            if mvs[0].y < 0 { mvs[0].y += 1; } else { mvs[0].y -= 1; }
        }
        if mvs[0].x & 1 != 0 {
            if mvs[0].x < 0 { mvs[0].x += 1; } else { mvs[0].x -= 1; }
        }
    }
    if mode == NEWMV {
        let j = c.get_tree(&MV_JOINT_TREE, &dec.prob.p.mv_joint);
        dec.counts.mv_joint[j] += 1;
        if j >= 2 {
            let d = dec.read_mv_component(c, 0, hp);
            mvs[0].y = mvs[0].y.wrapping_add(d as i16);
        }
        if j & 1 != 0 {
            let d = dec.read_mv_component(c, 1, hp);
            mvs[0].x = mvs[0].x.wrapping_add(d as i16);
        }
    }
    if b.comp {
        mvs[1] = dec.find_ref_mvs(b, row, col, b.refs[1], 1, mode == NEARMV, sb, min_mv, max_mv);
        hp = dec.hdr.highprecisionmvs && mvs[1].x.abs() < 64 && mvs[1].y.abs() < 64;
        if (mode == NEWMV || sb == -1) && !hp {
            if mvs[1].y & 1 != 0 {
                if mvs[1].y < 0 { mvs[1].y += 1; } else { mvs[1].y -= 1; }
            }
            if mvs[1].x & 1 != 0 {
                if mvs[1].x < 0 { mvs[1].x += 1; } else { mvs[1].x -= 1; }
            }
        }
        if mode == NEWMV {
            let j = c.get_tree(&MV_JOINT_TREE, &dec.prob.p.mv_joint);
            dec.counts.mv_joint[j] += 1;
            if j >= 2 {
                let d = dec.read_mv_component(c, 0, hp);
                mvs[1].y = mvs[1].y.wrapping_add(d as i16);
            }
            if j & 1 != 0 {
                let d = dec.read_mv_component(c, 1, hp);
                mvs[1].x = mvs[1].x.wrapping_add(d as i16);
            }
        }
    }
    b.mv[sub] = mvs;
    Ok(())
}
