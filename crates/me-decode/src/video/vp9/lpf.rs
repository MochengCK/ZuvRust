//! VP9 环路滤波（8bit，4:2:0），移植自 FFmpeg vp9lpf.c / vp9dsp_template.c。
#![allow(clippy::too_many_arguments)]

use super::*;

#[inline]
fn clip_px(v: i32) -> u8 {
    if v < 0 { 0 } else if v > 255 { 255 } else { v as u8 }
}

#[inline]
fn clip_intp2(v: i32) -> i32 {
    if v > 127 { 127 } else if v < -128 { -128 } else { v }
}

fn loop_filter_run(
    data: &mut [u8],
    stride: usize,
    mut dst: usize,
    dir_h: bool,
    wd: usize,
    e: i32,
    i_lim: i32,
    h: i32,
) {
    let stridea: isize = if dir_h { stride as isize } else { 1 };
    let strideb: isize = if dir_h { 1 } else { stride as isize };
    let f = 1i32;
    let e = e & 0xff;
    let i_lim = i_lim & 0xff;
    let h = h & 0xff;
    for _ in 0..8 {
        let base = dst as isize;
        let idx = |k: isize| -> usize { (base + k * strideb) as usize };
        let p3 = data[idx(-4)] as i32;
        let p2 = data[idx(-3)] as i32;
        let p1 = data[idx(-2)] as i32;
        let p0 = data[idx(-1)] as i32;
        let q0 = data[idx(0)] as i32;
        let q1 = data[idx(1)] as i32;
        let q2 = data[idx(2)] as i32;
        let q3 = data[idx(3)] as i32;
        let fm = (p3 - p2).abs() <= i_lim
            && (p2 - p1).abs() <= i_lim
            && (p1 - p0).abs() <= i_lim
            && (q1 - q0).abs() <= i_lim
            && (q2 - q1).abs() <= i_lim
            && (q3 - q2).abs() <= i_lim
            && (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= e;
        if !fm {
            dst = (dst as isize + stridea) as usize;
            continue;
        }
        let mut flat8out = false;
        let mut flat8in = false;
        let mut p7 = 0;
        let mut p6 = 0;
        let mut p5 = 0;
        let mut p4 = 0;
        let mut q4 = 0;
        let mut q5 = 0;
        let mut q6 = 0;
        let mut q7 = 0;
        if wd >= 16 {
            p7 = data[idx(-8)] as i32;
            p6 = data[idx(-7)] as i32;
            p5 = data[idx(-6)] as i32;
            p4 = data[idx(-5)] as i32;
            q4 = data[idx(4)] as i32;
            q5 = data[idx(5)] as i32;
            q6 = data[idx(6)] as i32;
            q7 = data[idx(7)] as i32;
            flat8out = (p7 - p0).abs() <= f
                && (p6 - p0).abs() <= f
                && (p5 - p0).abs() <= f
                && (p4 - p0).abs() <= f
                && (q4 - q0).abs() <= f
                && (q5 - q0).abs() <= f
                && (q6 - q0).abs() <= f
                && (q7 - q0).abs() <= f;
        }
        if wd >= 8 {
            flat8in = (p3 - p0).abs() <= f
                && (p2 - p0).abs() <= f
                && (p1 - p0).abs() <= f
                && (q1 - q0).abs() <= f
                && (q2 - q0).abs() <= f
                && (q3 - q0).abs() <= f;
        }
        if wd >= 16 && flat8out && flat8in {
            let vals: [(isize, i32); 14] = [
                (-7, (p7 * 7 + p6 * 2 + p5 + p4 + p3 + p2 + p1 + p0 + q0 + 8) >> 4),
                (-6, (p7 * 6 + p6 + p5 * 2 + p4 + p3 + p2 + p1 + p0 + q0 + q1 + 8) >> 4),
                (-5, (p7 * 5 + p6 + p5 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + q1 + q2 + 8) >> 4),
                (-4, (p7 * 4 + p6 + p5 + p4 + p3 * 2 + p2 + p1 + p0 + q0 + q1 + q2 + q3 + 8) >> 4),
                (-3, (p7 * 3 + p6 + p5 + p4 + p3 + p2 * 2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 + 8) >> 4),
                (-2, (p7 * 2 + p6 + p5 + p4 + p3 + p2 + p1 * 2 + p0 + q0 + q1 + q2 + q3 + q4 + q5 + 8) >> 4),
                (-1, (p7 + p6 + p5 + p4 + p3 + p2 + p1 + p0 * 2 + q0 + q1 + q2 + q3 + q4 + q5 + q6 + 8) >> 4),
                (0, (p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0 * 2 + q1 + q2 + q3 + q4 + q5 + q6 + q7 + 8) >> 4),
                (1, (p5 + p4 + p3 + p2 + p1 + p0 + q0 + q1 * 2 + q2 + q3 + q4 + q5 + q6 + q7 * 2 + 8) >> 4),
                (2, (p4 + p3 + p2 + p1 + p0 + q0 + q1 + q2 * 2 + q3 + q4 + q5 + q6 + q7 * 3 + 8) >> 4),
                (3, (p3 + p2 + p1 + p0 + q0 + q1 + q2 + q3 * 2 + q4 + q5 + q6 + q7 * 4 + 8) >> 4),
                (4, (p2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 + q6 + q7 * 5 + 8) >> 4),
                (5, (p1 + p0 + q0 + q1 + q2 + q3 + q4 + q5 * 2 + q6 + q7 * 6 + 8) >> 4),
                (6, (p0 + q0 + q1 + q2 + q3 + q4 + q5 + q6 * 2 + q7 * 7 + 8) >> 4),
            ];
            for (k, v) in vals {
                data[idx(k)] = clip_px(v);
            }
        } else if wd >= 8 && flat8in {
            let vals: [(isize, i32); 6] = [
                (-3, (p3 * 3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3),
                (-2, (p3 * 2 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3),
                (-1, (p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3),
                (0, (p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3),
                (1, (p1 + p0 + q0 + 2 * q1 + q2 + q3 * 2 + 4) >> 3),
                (2, (p0 + q0 + q1 + 2 * q2 + q3 * 3 + 4) >> 3),
            ];
            for (k, v) in vals {
                data[idx(k)] = clip_px(v);
            }
        } else {
            let hev = (p1 - p0).abs() > h || (q1 - q0).abs() > h;
            if hev {
                let mut f1 = clip_intp2(p1 - q1);
                f1 = clip_intp2(3 * (q0 - p0) + f1);
                let f1a = (f1 + 4).min(127) >> 3;
                let f2a = (f1 + 3).min(127) >> 3;
                data[idx(-1)] = clip_px(p0 + f2a);
                data[idx(0)] = clip_px(q0 - f1a);
            } else {
                let f = clip_intp2(3 * (q0 - p0));
                let f1 = (f + 4).min(127) >> 3;
                let f2 = (f + 3).min(127) >> 3;
                data[idx(-1)] = clip_px(p0 + f2);
                data[idx(0)] = clip_px(q0 - f1);
                let ff = (f1 + 1) >> 1;
                data[idx(-2)] = clip_px(p1 + ff);
                data[idx(1)] = clip_px(q1 - ff);
            }
        }
        dst = (dst as isize + stridea) as usize;
    }
}

fn lf_8(data: &mut [u8], stride: usize, dst: usize, dir_h: bool, wd: usize, e: i32, i_lim: i32, h: i32) {
    loop_filter_run(data, stride, dst, dir_h, wd, e, i_lim, h);
}

fn lf_16(data: &mut [u8], stride: usize, dst: usize, dir_h: bool, e: i32, i_lim: i32, h: i32) {
    let step = if dir_h { stride } else { 1 };
    lf_8(data, stride, dst, dir_h, 16, e, i_lim, h);
    lf_8(data, stride, dst + 8 * step, dir_h, 16, e, i_lim, h);
}

fn lf_mix2(
    data: &mut [u8],
    stride: usize,
    dst: usize,
    dir_h: bool,
    wd1: usize,
    wd2: usize,
    e: i32,
    i_lim: i32,
    h: i32,
) {
    let step = if dir_h { stride } else { 1 };
    lf_8(data, stride, dst, dir_h, wd1, e & 0xff, i_lim & 0xff, h & 0xff);
    lf_8(data, stride, dst + 8 * step, dir_h, wd2, e >> 8, i_lim >> 8, h >> 8);
}

fn filter_plane_cols(
    data: &mut [u8],
    stride: usize,
    col: usize,
    ss_h: usize,
    ss_v: usize,
    lvl: &[u8],
    mask: &[[u8; 4]; 8],
    base: usize,
    lim_lut: &[u8; 64],
    mblim_lut: &[u8; 64],
) {
    let mut y = 0usize;
    let mut dst = base;
    let mut lvl_off = 0usize;
    let step_y = 2usize << ss_v;
    while y < 8 {
        let mut ptr = dst;
        let mut l = lvl_off;
        let hmask1 = mask[y];
        let hmask2 = mask[y + 1 + ss_v];
        let hm1 = (hmask1[0] | hmask1[1] | hmask1[2]) as u32;
        let hm13 = hmask1[3] as u32;
        let hm2 = (hmask2[1] | hmask2[2]) as u32;
        let hm23 = hmask2[3] as u32;
        let hm = hm1 | hm2 | hm13 | hm23;
        let mut x = 1usize;
        while hm & !((x as u32).wrapping_sub(1)) != 0 {
            if col != 0 || x > 1 {
                if hm1 & x as u32 != 0 {
                    let mut ll = lvl[l] as usize;
                    let mut hh = (ll >> 4) as i32;
                    let mut ee = mblim_lut[ll] as i32;
                    let mut ii = lim_lut[ll] as i32;
                    if hmask1[0] as u32 & x as u32 != 0 {
                        if hmask2[0] as u32 & x as u32 != 0 {
                            lf_16(data, stride, ptr, true, ee, ii, hh);
                        } else {
                            lf_8(data, stride, ptr, true, 16, ee, ii, hh);
                        }
                    } else if hm2 & x as u32 != 0 {
                        ll = lvl[l + (8 << ss_v)] as usize;
                        hh |= ((ll >> 4) as i32) << 8;
                        ee |= (mblim_lut[ll] as i32) << 8;
                        ii |= (lim_lut[ll] as i32) << 8;
                        let a = ((hmask1[1] as u32 & x as u32) != 0) as usize;
                        let b = ((hmask2[1] as u32 & x as u32) != 0) as usize;
                        let wd1 = if a != 0 { 8 } else { 4 };
                        let wd2 = if b != 0 { 8 } else { 4 };
                        lf_mix2(data, stride, ptr, true, wd1, wd2, ee, ii, hh);
                    } else {
                        let wd = if (hmask1[1] as u32 & x as u32) != 0 { 8 } else { 4 };
                        lf_8(data, stride, ptr, true, wd, ee, ii, hh);
                    }
                } else if hm2 & x as u32 != 0 {
                    let ll = lvl[l + (8 << ss_v)] as usize;
                    let hh = (ll >> 4) as i32;
                    let ee = mblim_lut[ll] as i32;
                    let ii = lim_lut[ll] as i32;
                    let wd = if (hmask2[1] as u32 & x as u32) != 0 { 8 } else { 4 };
                    lf_8(data, stride, ptr + 8 * stride, true, wd, ee, ii, hh);
                }
            }
            if ss_h != 0 {
                if x & 0xAA != 0 {
                    l += 2;
                }
            } else {
                if hm13 & x as u32 != 0 {
                    let mut ll = lvl[l] as usize;
                    let mut hh = (ll >> 4) as i32;
                    let mut ee = mblim_lut[ll] as i32;
                    let mut ii = lim_lut[ll] as i32;
                    if hm23 & x as u32 != 0 {
                        ll = lvl[l + (8 << ss_v)] as usize;
                        hh |= ((ll >> 4) as i32) << 8;
                        ee |= (mblim_lut[ll] as i32) << 8;
                        ii |= (lim_lut[ll] as i32) << 8;
                        lf_mix2(data, stride, ptr + 4, true, 4, 4, ee, ii, hh);
                    } else {
                        lf_8(data, stride, ptr + 4, true, 4, ee, ii, hh);
                    }
                } else if hm23 & x as u32 != 0 {
                    let ll = lvl[l + (8 << ss_v)] as usize;
                    let hh = (ll >> 4) as i32;
                    let ee = mblim_lut[ll] as i32;
                    let ii = lim_lut[ll] as i32;
                    lf_8(data, stride, ptr + 8 * stride + 4, true, 4, ee, ii, hh);
                }
                l += 1;
            }
            x <<= 1;
            ptr += 8 >> ss_h;
        }
        dst += 16 * stride;
        lvl_off += 16 << ss_v;
        y += step_y;
    }
}

fn filter_plane_rows(
    data: &mut [u8],
    stride: usize,
    row: usize,
    ss_h: usize,
    ss_v: usize,
    lvl: &[u8],
    mask: &[[u8; 4]; 8],
    base: usize,
    lim_lut: &[u8; 64],
    mblim_lut: &[u8; 64],
) {
    let mut y = 0usize;
    let mut dst = base;
    let mut lvl_off = 0usize;
    while y < 8 {
        let mut ptr = dst;
        let mut l = lvl_off;
        let vmask = mask[y];
        let vm = (vmask[0] | vmask[1] | vmask[2]) as u32;
        let vm3 = vmask[3] as u32;
        let mut x = 1usize;
        let x_step = 2usize << ss_h;
        while vm & !((x as u32).wrapping_sub(1)) != 0 {
            if row != 0 || y != 0 {
                if vm & x as u32 != 0 {
                    let mut ll = lvl[l] as usize;
                    let mut hh = (ll >> 4) as i32;
                    let mut ee = mblim_lut[ll] as i32;
                    let mut ii = lim_lut[ll] as i32;
                    if vmask[0] as u32 & x as u32 != 0 {
                        if vmask[0] as u32 & (x << (1 + ss_h)) as u32 != 0 {
                            lf_16(data, stride, ptr, false, ee, ii, hh);
                        } else {
                            lf_8(data, stride, ptr, false, 16, ee, ii, hh);
                        }
                    } else if vm & (x << (1 + ss_h)) as u32 != 0 {
                        ll = lvl[l + 1 + ss_h] as usize;
                        hh |= ((ll >> 4) as i32) << 8;
                        ee |= (mblim_lut[ll] as i32) << 8;
                        ii |= (lim_lut[ll] as i32) << 8;
                        let a = ((vmask[1] as u32 & x as u32) != 0) as usize;
                        let b = ((vmask[1] as u32 & (x << (1 + ss_h)) as u32) != 0) as usize;
                        let wd1 = if a != 0 { 8 } else { 4 };
                        let wd2 = if b != 0 { 8 } else { 4 };
                        lf_mix2(data, stride, ptr, false, wd1, wd2, ee, ii, hh);
                    } else {
                        let wd = if (vmask[1] as u32 & x as u32) != 0 { 8 } else { 4 };
                        lf_8(data, stride, ptr, false, wd, ee, ii, hh);
                    }
                } else if vm & (x << (1 + ss_h)) as u32 != 0 {
                    let ll = lvl[l + 1 + ss_h] as usize;
                    let hh = (ll >> 4) as i32;
                    let ee = mblim_lut[ll] as i32;
                    let ii = lim_lut[ll] as i32;
                    let wd = if (vmask[1] as u32 & (x << (1 + ss_h)) as u32) != 0 { 8 } else { 4 };
                    lf_8(data, stride, ptr + 8, false, wd, ee, ii, hh);
                }
            }
            if ss_v == 0 {
                if vm3 & x as u32 != 0 {
                    let mut ll = lvl[l] as usize;
                    let mut hh = (ll >> 4) as i32;
                    let mut ee = mblim_lut[ll] as i32;
                    let mut ii = lim_lut[ll] as i32;
                    if vm3 & (x << (1 + ss_h)) as u32 != 0 {
                        ll = lvl[l + 1 + ss_h] as usize;
                        hh |= ((ll >> 4) as i32) << 8;
                        ee |= (mblim_lut[ll] as i32) << 8;
                        ii |= (lim_lut[ll] as i32) << 8;
                        lf_mix2(data, stride, ptr + 4 * stride, false, 4, 4, ee, ii, hh);
                    } else {
                        lf_8(data, stride, ptr + 4 * stride, false, 4, ee, ii, hh);
                    }
                } else if vm3 & (x << (1 + ss_h)) as u32 != 0 {
                    let ll = lvl[l + 1 + ss_h] as usize;
                    let hh = (ll >> 4) as i32;
                    let ee = mblim_lut[ll] as i32;
                    let ii = lim_lut[ll] as i32;
                    lf_8(data, stride, ptr + 4 * stride + 8, false, 4, ee, ii, hh);
                }
            }
            x <<= x_step;
            ptr += 16;
            l += x_step;
        }
        if ss_v != 0 {
            if y & 1 != 0 {
                lvl_off += 16;
            }
        } else {
            lvl_off += 8;
        }
        dst += (8 * stride) >> ss_v;
        y += 1;
    }
}

impl Vp9Decoder {
    pub(super) fn loopfilter_frame(&mut self) {
        let sb_cols = self.hdr.sb_cols;
        let sb_rows = self.hdr.sb_rows;
        let lim_lut = self.filter_lut_lim;
        let mblim_lut = self.filter_lut_mblim;
        for sb_row in 0..sb_rows {
            for sb_col in 0..sb_cols {
                let lf = self.lflvl[sb_row * sb_cols + sb_col];
                let row = sb_row * 8;
                let col = sb_col * 8;
                let frame = self.frame.as_mut().unwrap();
                let y_stride = frame.y_stride;
                let uv_stride = frame.uv_stride;
                let y_base = (row * 8) * y_stride + col * 8;
                {
                    let y = &mut frame.y;
                    filter_plane_cols(y, y_stride, col, 0, 0, &lf.level, &lf.mask[0][0], y_base, &lim_lut, &mblim_lut);
                    filter_plane_rows(y, y_stride, row, 0, 0, &lf.level, &lf.mask[0][1], y_base, &lim_lut, &mblim_lut);
                }
                let uv_base = (row * 4) * uv_stride + col * 4;
                for pl in 0..2 {
                    let (u, v): (&mut [u8], &mut [u8]) = (&mut frame.u, &mut frame.v);
                    let plane = if pl == 0 { u } else { v };
                    filter_plane_cols(plane, uv_stride, col, 1, 1, &lf.level, &lf.mask[1][0], uv_base, &lim_lut, &mblim_lut);
                    filter_plane_rows(plane, uv_stride, row, 1, 1, &lf.level, &lf.mask[1][1], uv_base, &lim_lut, &mblim_lut);
                }
            }
        }
    }
}
