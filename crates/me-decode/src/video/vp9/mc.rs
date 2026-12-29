//! VP9 帧间预测（MC）与帧间重建，移植自 FFmpeg vp9recon.c / vp9_mc_template.c / vp9dsp_template.c。
#![allow(clippy::too_many_arguments)]
use std::sync::Arc;
use me_core::{MediaError, Result};
use super::*;
use super::tables::BWH_TAB;
use super::recon::itxfm_add;

// 子像素 8 tap 滤波器表：[filter_type][phase][tap]
// filter_type: 0=smooth, 1=regular, 2=sharp（对应 FFmpeg FILTER_8TAP_* 枚举）
static SUBPEL_FILTERS: [[[i16; 8]; 16]; 3] = [
    // smooth (index 0)
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [-3, -1, 32, 64, 38, 1, -3, 0],
        [-2, -2, 29, 63, 41, 2, -3, 0],
        [-2, -2, 26, 63, 43, 4, -4, 0],
        [-2, -3, 24, 62, 46, 5, -4, 0],
        [-2, -3, 21, 60, 49, 7, -4, 0],
        [-1, -4, 18, 59, 51, 9, -4, 0],
        [-1, -4, 16, 57, 53, 12, -4, -1],
        [-1, -4, 14, 55, 55, 14, -4, -1],
        [-1, -4, 12, 53, 57, 16, -4, -1],
        [0, -4, 9, 51, 59, 18, -4, -1],
        [0, -4, 7, 49, 60, 21, -3, -2],
        [0, -4, 5, 46, 62, 24, -3, -2],
        [0, -4, 4, 43, 63, 26, -2, -2],
        [0, -3, 2, 41, 63, 29, -2, -2],
        [0, -3, 1, 38, 64, 32, -1, -3],
    ],
    // regular (index 1)
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 1, -5, 126, 8, -3, 1, 0],
        [-1, 3, -10, 122, 18, -6, 2, 0],
        [-1, 4, -13, 118, 27, -9, 3, -1],
        [-1, 4, -16, 112, 37, -11, 4, -1],
        [-1, 5, -18, 105, 48, -14, 4, -1],
        [-1, 5, -19, 97, 58, -16, 5, -1],
        [-1, 6, -19, 88, 68, -18, 5, -1],
        [-1, 6, -19, 78, 78, -19, 6, -1],
        [-1, 5, -18, 68, 88, -19, 6, -1],
        [-1, 5, -16, 58, 97, -19, 5, -1],
        [-1, 4, -14, 48, 105, -18, 5, -1],
        [-1, 4, -11, 37, 112, -16, 4, -1],
        [-1, 3, -9, 27, 118, -13, 4, -1],
        [0, 2, -6, 18, 122, -10, 3, -1],
        [0, 1, -3, 8, 126, -5, 1, 0],
    ],
    // sharp (index 2)
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [-1, 3, -7, 127, 8, -3, 1, 0],
        [-2, 5, -13, 125, 17, -6, 3, -1],
        [-3, 7, -17, 121, 27, -10, 5, -2],
        [-4, 9, -20, 115, 37, -13, 6, -2],
        [-4, 10, -23, 108, 48, -16, 8, -3],
        [-4, 10, -24, 100, 59, -19, 9, -3],
        [-4, 11, -24, 90, 70, -21, 10, -4],
        [-4, 11, -23, 80, 80, -23, 11, -4],
        [-4, 10, -21, 70, 90, -24, 11, -4],
        [-3, 9, -19, 59, 100, -24, 10, -4],
        [-3, 8, -16, 48, 108, -23, 10, -4],
        [-2, 6, -13, 37, 115, -20, 9, -4],
        [-2, 5, -10, 27, 121, -17, 7, -3],
        [-1, 3, -6, 17, 125, -13, 5, -2],
        [0, 1, -3, 8, 127, -7, 3, -1],
    ],
];

#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

struct SrcPlane<'a> {
    data: &'a [u8],
    stride: usize,
    w: usize,
    h: usize,
}

impl<'a> SrcPlane<'a> {
    #[inline]
    fn at(&self, x: isize, y: isize) -> i32 {
        let xx = x.clamp(0, self.w as isize - 1) as usize;
        let yy = y.clamp(0, self.h as isize - 1) as usize;
        self.data[yy * self.stride + xx] as i32
    }
}

#[inline]
fn bilin(a: i32, b: i32, f: i32) -> i32 {
    a + ((f * (b - a) + 8) >> 4)
}

#[inline]
fn filter_8tap_at(src: &SrcPlane, x: isize, y: isize, filter: &[i16; 8]) -> i32 {
    let mut sum = 0i32;
    for k in 0..8 {
        sum += filter[k] as i32 * src.at(x + k as isize - 3, y);
    }
    clip_u8((sum + 64) >> 7) as i32
}

#[inline]
fn filter_8tap_row(src: &SrcPlane, x0: isize, y: isize, w: usize, filter: &[i16; 8], out: &mut [u8]) {
    for i in 0..w {
        out[i] = clip_u8(({
            let mut sum = 0i32;
            for k in 0..8 {
                sum += filter[k] as i32 * src.at(x0 + i as isize + k as isize - 3, y);
            }
            (sum + 64) >> 7
        }) as i32);
    }
}

#[inline]
fn write_out(dst: &mut [u8], off: usize, val: i32, avg: bool) {
    if off < dst.len() {
        if avg {
            dst[off] = ((dst[off] as i32 + val + 1) >> 1) as u8;
        } else {
            dst[off] = val as u8;
        }
    }
}

/// 非缩放 MC（8bit 4:2:0 平面）。
fn mc_unscaled(
    dst: &mut [u8], dst_off: usize, dst_stride: usize,
    src: &SrcPlane, x0: isize, y0: isize,
    w: usize, h: usize, filter: usize, mx: i32, my: i32, avg: bool,
) {
    if filter == FILTER_BILINEAR {
        let mut tmp = [0u8; 64 * 65];
        for r in 0..=h {
            let sy = y0 + r as isize;
            let row = &mut tmp[r * 64..r * 64 + w];
            for i in 0..w {
                let a = src.at(x0 + i as isize, sy);
                let b = src.at(x0 + i as isize + 1, sy);
                row[i] = bilin(a, b, mx) as u8;
            }
        }
        for j in 0..h {
            for i in 0..w {
                let a = tmp[j * 64 + i] as i32;
                let b = tmp[(j + 1) * 64 + i] as i32;
                let v = bilin(a, b, my);
                write_out(dst, dst_off + j * dst_stride + i, v, avg);
            }
        }
    } else {
        let fx = &SUBPEL_FILTERS[filter][mx as usize];
        let fy = &SUBPEL_FILTERS[filter][my as usize];
        let mut tmp = [0u8; 64 * 71];
        for r in 0..(h + 7) {
            let sy = y0 - 3 + r as isize;
            let row = &mut tmp[r * 64..r * 64 + w];
            filter_8tap_row(src, x0, sy, w, fx, row);
        }
        for j in 0..h {
            for i in 0..w {
                let mut sum = 0i32;
                for k in 0..8 {
                    sum += fy[k] as i32 * tmp[(j + k) * 64 + i] as i32;
                }
                let v = clip_u8((sum + 64) >> 7) as i32;
                write_out(dst, dst_off + j * dst_stride + i, v, avg);
            }
        }
    }
}

/// 缩放 MC（8bit 4:2:0 平面），对应 FFmpeg do_scaled_*_c。
fn mc_scaled(
    dst: &mut [u8], dst_off: usize, dst_stride: usize,
    src: &SrcPlane, x0: isize, y0: isize,
    w: usize, h: usize, filter: usize, mx: i32, my: i32, dx: i32, dy: i32, avg: bool,
) {
    // 每个输出列在参考帧中的整像素偏移与相位
    let mut col_off = [0i32; 64];
    let mut col_frac = [0i32; 64];
    {
        let mut imx = mx;
        let mut ioff = 0i32;
        for i in 0..w {
            col_off[i] = ioff;
            col_frac[i] = imx;
            imx += dx;
            ioff += imx >> 4;
            imx &= 15;
        }
    }
    if filter == FILTER_BILINEAR {
        let tmp_h = ((((h as i32 - 1) * dy + my) >> 4) + 2) as usize;
        let mut tmp = [0u8; 64 * 160];
        for r in 0..tmp_h {
            let sy = y0 + r as isize;
            for i in 0..w {
                let xx = x0 + col_off[i] as isize;
                let a = src.at(xx, sy);
                let b = src.at(xx + 1, sy);
                tmp[r * 64 + i] = bilin(a, b, col_frac[i]) as u8;
            }
        }
        let mut row_base = 0usize;
        let mut myf = my;
        for j in 0..h {
            for i in 0..w {
                let a = tmp[row_base * 64 + i] as i32;
                let b = tmp[(row_base + 1) * 64 + i] as i32;
                let v = bilin(a, b, myf);
                write_out(dst, dst_off + j * dst_stride + i, v, avg);
            }
            myf += dy;
            row_base += (myf >> 4) as usize;
            myf &= 15;
        }
    } else {
        let tmp_h = ((((h as i32 - 1) * dy + my) >> 4) + 8) as usize;
        let mut tmp = [0u8; 64 * 160];
        for r in 0..tmp_h {
            let sy = y0 - 3 + r as isize;
            for i in 0..w {
                let f = &SUBPEL_FILTERS[filter][col_frac[i] as usize];
                let mut sum = 0i32;
                let xx = x0 + col_off[i] as isize;
                for k in 0..8 {
                    sum += f[k] as i32 * src.at(xx + k as isize - 3, sy);
                }
                tmp[r * 64 + i] = clip_u8((sum + 64) >> 7);
            }
        }
        let mut row_base = 0usize;
        let mut myf = my;
        for j in 0..h {
            let f = &SUBPEL_FILTERS[filter][myf as usize];
            for i in 0..w {
                let mut sum = 0i32;
                for k in 0..8 {
                    sum += f[k] as i32 * tmp[(row_base + k) * 64 + i] as i32;
                }
                let v = clip_u8((sum + 64) >> 7) as i32;
                write_out(dst, dst_off + j * dst_stride + i, v, avg);
            }
            myf += dy;
            row_base += (myf >> 4) as usize;
            myf &= 15;
        }
    }
}

#[inline]
fn rounded_div(a: i32, b: i32) -> i32 {
    if a >= 0 { (a + (b >> 1)) / b } else { (a - (b >> 1)) / b }
}

#[inline]
fn round_mv4(mvs: &[[Mv; 2]; 4], ri: usize) -> Mv {
    let sx = mvs[0][ri].x as i32 + mvs[1][ri].x as i32 + mvs[2][ri].x as i32 + mvs[3][ri].x as i32;
    let sy = mvs[0][ri].y as i32 + mvs[1][ri].y as i32 + mvs[2][ri].y as i32 + mvs[3][ri].y as i32;
    Mv { x: rounded_div(sx, 4) as i16, y: rounded_div(sy, 4) as i16 }
}

/// 对参考帧的一个平面执行一次 MC 预测并写入当前帧（avg=true 时与已有预测取平均）。
fn predict_one(
    dst: &mut [u8], dst_stride: usize,
    dst_x: usize, dst_y: usize,
    ref_frame: &Vp9Frame, plane: usize,
    bw: usize, bh: usize,
    px: usize, py: usize, pw: usize, ph: usize,
    frame_x: usize, frame_y: usize,
    mv: Mv, filter: usize, avg: bool,
    hdr: &Vp9Header, ref_type: usize,
    cur_w: usize, cur_h: usize,
) -> Result<()> {
    let (src_data, src_stride, src_w, src_h): (&[u8], usize, usize, usize) = match plane {
        0 => (&ref_frame.y, ref_frame.y_stride, ref_frame.width, ref_frame.height),
        1 => (&ref_frame.u, ref_frame.uv_stride, (ref_frame.width + 1) >> 1, (ref_frame.height + 1) >> 1),
        _ => (&ref_frame.v, ref_frame.uv_stride, (ref_frame.width + 1) >> 1, (ref_frame.height + 1) >> 1),
    };
    let src = SrcPlane { data: src_data, stride: src_stride, w: src_w, h: src_h };
    let scale = hdr.mvscale[ref_type];
    let step = hdr.mvstep[ref_type];
    let scaled = cur_w != ref_frame.width || cur_h != ref_frame.height;
    let dst_off = dst_y * dst_stride + dst_x;
    if scale[0] == 0xffff || scale[1] == 0xffff {
        return Err(MediaError::Bitstream("vp9: 参考帧尺寸超出缩放范围".into()));
    }
    if !scaled {
        if plane == 0 {
            let x = frame_x as isize + (mv.x >> 3) as isize;
            let y = frame_y as isize + (mv.y >> 3) as isize;
            let mx = ((mv.x & 7) << 1) as i32;
            let my = ((mv.y & 7) << 1) as i32;
            mc_unscaled(dst, dst_off, dst_stride, &src, x, y, bw, bh, filter, mx, my, avg);
        } else {
            // 4:2:0: 色度 MV 以 1/16 像素为单位
            let mxx = mv.x as i32;
            let myy = mv.y as i32;
            let x = frame_x as isize + (mxx >> 4) as isize;
            let y = frame_y as isize + (myy >> 4) as isize;
            let mx = mxx & 15;
            let my = myy & 15;
            mc_unscaled(dst, dst_off, dst_stride, &src, x, y, bw, bh, filter, mx, my, avg);
        }
    } else {
        let scale_mv = |n: i32, dim: usize| -> i32 {
            (((n as i64) * (scale[dim] as i64)) >> 14) as i32
        };
        let (mx, my);
        if plane == 0 {
            let x = frame_x as i32;
            let y = frame_y as i32;
            let vx = (mv.x as i32).clamp(-(x + pw as i32 - px as i32 + 4) * 8,
                                          (hdr.cols as i32 * 8 - x + px as i32 + 3) * 8);
            let vy = (mv.y as i32).clamp(-(y + ph as i32 - py as i32 + 4) * 8,
                                          (hdr.rows as i32 * 8 - y + py as i32 + 3) * 8);
            mx = scale_mv(vx * 2, 0) + scale_mv(x * 16, 0);
            my = scale_mv(vy * 2, 1) + scale_mv(y * 16, 1);
        } else {
            let x = frame_x as i32;
            let y = frame_y as i32;
            let vx = (mv.x as i32).clamp(-(x + pw as i32 - px as i32 + 4) * 16,
                                          (hdr.cols as i32 * 4 - x + px as i32 + 3) * 16);
            let vy = (mv.y as i32).clamp(-(y + ph as i32 - py as i32 + 4) * 16,
                                          (hdr.rows as i32 * 4 - y + py as i32 + 3) * 16);
            mx = scale_mv(vx, 0) + (scale_mv(x * 16, 0) & !15) + (scale_mv(x * 32, 0) & 15);
            my = scale_mv(vy, 1) + (scale_mv(y * 16, 1) & !15) + (scale_mv(y * 32, 1) & 15);
        }
        let x0 = (mx >> 4) as isize;
        let y0 = (my >> 4) as isize;
        let fx = mx & 15;
        let fy = my & 15;
        mc_scaled(dst, dst_off, dst_stride, &src, x0, y0, bw, bh, filter, fx, fy,
                  step[0] as i32, step[1] as i32, avg);
    }
    Ok(())
}

impl Vp9Decoder {
    pub(super) fn recon_inter_block(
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
    ) -> Result<()> {
        let hdr = self.hdr.clone();
        let nref = if b.comp { 2 } else { 1 };
        let mut rfs: Vec<(Arc<Vp9Frame>, usize)> = Vec::with_capacity(nref);
        for ri in 0..nref {
            let rt = b.refs[ri];
            if rt >= 3 { return Err(MediaError::Bitstream("vp9: 无效参考帧类型".into())); }
            let slot = hdr.refidx[rt];
            let rf = self.refs[slot].clone().ok_or_else(|| MediaError::Bitstream("vp9: 参考帧为空".into()))?;
            rfs.push((rf, rt));
        }
        let mut dst_frame = self.frame.take().unwrap();
        let cur_w = hdr.width;
        let cur_h = hdr.height;
        let bs = b.bs;
        let filter = b.filter;
        let do_plane = |plane: usize, dst_frame: &mut Vp9Frame,
                            dst_x: usize, dst_y: usize, bw: usize, bh: usize,
                            px: usize, py: usize, pw: usize, ph: usize,
                            frame_x: usize, frame_y: usize,
                            mv: Mv, ri: usize, avg: bool| -> Result<()> {
            let (rf, rt) = &rfs[ri];
            let stride = if plane == 0 { dst_frame.y_stride } else { dst_frame.uv_stride };
            let data: &mut [u8] = match plane {
                0 => &mut dst_frame.y,
                1 => &mut dst_frame.u,
                _ => &mut dst_frame.v,
            };
            predict_one(data, stride, dst_x, dst_y, rf, plane, bw, bh,
                        px, py, pw, ph, frame_x, frame_y, mv, filter, avg,
                        &hdr, *rt, cur_w, cur_h)
        };

        for ri in 0..nref {
            let avg = ri == 1;
            if bs > BS_8x8 {
                // 4:2:0 子 8x8：统一按 4x4 子块预测（与 FFmpeg SCALED 分支一致）
                let fy0 = row * 8;
                let fx0 = col * 8;
                let subs = [(0usize, 0usize), (4, 0), (0, 4), (4, 4)];
                for sb_i in 0..4 {
                    let (dx, dy) = subs[sb_i];
                    let mv = b.mv[sb_i][ri];
                    do_plane(0, &mut dst_frame, fx0 + dx, fy0 + dy, 4, 4,
                             dx, dy, 8, 8, fx0 + dx, fy0 + dy, mv, ri, avg)?;
                }
                let uvmv = round_mv4(&b.mv, ri);
                do_plane(1, &mut dst_frame, col * 4, row * 4, 4, 4,
                         0, 0, 4, 4, col * 4, row * 4, uvmv, ri, avg)?;
                do_plane(2, &mut dst_frame, col * 4, row * 4, 4, 4,
                         0, 0, 4, 4, col * 4, row * 4, uvmv, ri, avg)?;
            } else {
                let bw = BWH_TAB[0][bs][0] as usize * 4;
                let bh = BWH_TAB[0][bs][1] as usize * 4;
                let uvbw = BWH_TAB[1][bs][0] as usize * 4;
                let uvbh = BWH_TAB[1][bs][1] as usize * 4;
                let mv = b.mv[0][ri];
                do_plane(0, &mut dst_frame, col * 8, row * 8, bw, bh,
                         0, 0, bw, bh, col * 8, row * 8, mv, ri, avg)?;
                do_plane(1, &mut dst_frame, col * 4, row * 4, uvbw, uvbh,
                         0, 0, uvbw, uvbh, col * 4, row * 4, mv, ri, avg)?;
                do_plane(2, &mut dst_frame, col * 4, row * 4, uvbw, uvbh,
                         0, 0, uvbw, uvbh, col * 4, row * 4, mv, ri, avg)?;
            }
        }

        // 残差反变换并叠加
        if !b.skip {
            let cols = hdr.cols;
            let rows = hdr.rows;
            let lossless_tx = 4 * hdr.lossless as usize;
            let w4 = (BWH_TAB[1][bs][0] as usize) << 1;
            let h4 = (BWH_TAB[1][bs][1] as usize) << 1;
            let tx = b.tx;
            let step1d = 1usize << tx;
            let step = step1d * step1d;
            let end_x = (2 * (cols - col)).min(w4);
            let end_y = (2 * (rows - row)).min(h4);
            let mut n = 0usize;
            let y = 0usize;
            let mut yy = 0usize;
            while yy < end_y {
                let mut xx = 0usize;
                while xx < end_x {
                    let eob = yeob[n] as usize;
                    if eob > 0 {
                        let px = col * 8 + xx * 4;
                        let py = row * 8 + yy * 4;
                        let stride = dst_frame.y_stride;
                        let off = py * stride + px;
                        itxfm_add(&mut dst_frame.y[off..], stride, &mut ycoef[..], 16 * n,
                                  eob, lossless_tx + tx, 0, 1);
                    }
                    xx += step1d;
                    n += step;
                }
                yy += step1d;
            }
            let _ = y;
            let uvtx = b.uvtx;
            let w4c = w4 >> 1;
            let h4c = h4 >> 1;
            let end_xc = end_x >> 1;
            let end_yc = end_y >> 1;
            let step1dc = 1usize << uvtx;
            let stepc = step1dc * step1dc;
            for pl in 0..2usize {
                let (coef, eob_arr): (&mut [i16], &[u16]) = if pl == 0 { (&mut ucoef[..], &ueob[..]) } else { (&mut vcoef[..], &veob[..]) };
                let stride = dst_frame.uv_stride;
                let data: &mut [u8] = if pl == 0 { &mut dst_frame.u } else { &mut dst_frame.v };
                let mut n = 0usize;
                let mut yy = 0usize;
                while yy < end_yc {
                    let mut xx = 0usize;
                    while xx < end_xc {
                        let eob = eob_arr[n] as usize;
                        if eob > 0 {
                            let px = col * 4 + xx * 4;
                            let py = row * 4 + yy * 4;
                            let off = py * stride + px;
                            itxfm_add(&mut data[off..], stride, coef, 16 * n, eob,
                                      lossless_tx + uvtx, 0, 1);
                        }
                        xx += step1dc;
                        n += stepc;
                    }
                    yy += step1dc;
                }
            }
            let _ = (w4c, h4c);
        }
        self.frame = Some(dst_frame);
        Ok(())
    }
}
