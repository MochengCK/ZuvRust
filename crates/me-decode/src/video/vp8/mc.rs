//! VP8 帧间运动补偿（6-tap / 4-tap 子像素预测）。

use super::tables::{SUBPEL_FILTERS, SUBPEL_IDX};

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Mv {
    pub x: i16,
    pub y: i16,
}

impl Mv {
    pub const ZERO: Mv = Mv { x: 0, y: 0 };
}

#[inline]
fn sample(plane: &[u8], stride: usize, w: usize, h: usize, x: i32, y: i32) -> i32 {
    let xx = x.clamp(0, w as i32 - 1) as usize;
    let yy = y.clamp(0, h as i32 - 1) as usize;
    plane[yy * stride + xx] as i32
}

#[inline]
fn htap<F: Fn(i32, i32) -> i32>(get: F, x: i32, y: i32, mx: usize) -> i32 {
    let idx = SUBPEL_IDX[0][mx];
    let f = &SUBPEL_FILTERS[mx - 1];
    let v = if idx == 1 {
        f[2] * get(x, y) - f[1] * get(x - 1, y) + f[3] * get(x + 1, y)
            - f[4] * get(x + 2, y)
            + 64
    } else {
        f[2] * get(x, y) - f[1] * get(x - 1, y) + f[0] * get(x - 2, y)
            + f[3] * get(x + 1, y) - f[4] * get(x + 2, y) + f[5] * get(x + 3, y) + 64
    };
    (v >> 7).clamp(0, 255)
}

#[inline]
fn vtaps_at(tmp: &[i32], w: usize, row: i32, x: usize, my: usize) -> i32 {
    let idx = SUBPEL_IDX[0][my];
    let f = &SUBPEL_FILTERS[my - 1];
    let get = |dy: i32| tmp[(row + dy) as usize * w + x];
    let v = if idx == 1 {
        f[2] * get(0) - f[1] * get(-1) + f[3] * get(1) - f[4] * get(2) + 64
    } else {
        f[2] * get(0) - f[1] * get(-1) + f[0] * get(-2)
            + f[3] * get(1) - f[4] * get(2) + f[5] * get(3) + 64
    };
    (v >> 7).clamp(0, 255)
}

/// 通用块插值：在 `(sx, sy)` 为块左上角整数锚点，`mx/my` 为 1/8（亮度 1/4）像素相位。
fn interp_block(
    src: &[u8],
    src_stride: usize,
    sw: usize,
    sh: usize,
    dst: &mut [u8],
    dst_stride: usize,
    dx0: usize,
    dy0: usize,
    block_w: usize,
    block_h: usize,
    sx: i32,
    sy: i32,
    mx: usize,
    my: usize,
    profile: u8,
) {
    let s = |x: i32, y: i32| sample(src, src_stride, sw, sh, x, y);
    if profile > 0 {
        // bilinear
        if mx == 0 && my == 0 {
            for y in 0..block_h {
                for x in 0..block_w {
                    dst[(dy0 + y) * dst_stride + dx0 + x] = s(sx + x as i32, sy + y as i32) as u8;
                }
            }
        } else if my == 0 {
            let a = 8 - mx as i32;
            let b = mx as i32;
            for y in 0..block_h {
                for x in 0..block_w {
                    let px = sx + x as i32;
                    let py = sy + y as i32;
                    dst[(dy0 + y) * dst_stride + dx0 + x] =
                        (((a * s(px, py) + b * s(px + 1, py) + 4) >> 3).clamp(0, 255)) as u8;
                }
            }
        } else if mx == 0 {
            let c = 8 - my as i32;
            let d = my as i32;
            for y in 0..block_h {
                for x in 0..block_w {
                    let px = sx + x as i32;
                    let py = sy + y as i32;
                    dst[(dy0 + y) * dst_stride + dx0 + x] =
                        (((c * s(px, py) + d * s(px, py + 1) + 4) >> 3).clamp(0, 255)) as u8;
                }
            }
        } else {
            let a = 8 - mx as i32;
            let b = mx as i32;
            let c = 8 - my as i32;
            let d = my as i32;
            let mut tmp = vec![0i32; (block_h + 1) * block_w];
            for y in 0..block_h + 1 {
                for x in 0..block_w {
                    let px = sx + x as i32;
                    let py = sy + y as i32;
                    tmp[y * block_w + x] = (a * s(px, py) + b * s(px + 1, py) + 4) >> 3;
                }
            }
            for y in 0..block_h {
                for x in 0..block_w {
                    dst[(dy0 + y) * dst_stride + dx0 + x] =
                        (((c * tmp[y * block_w + x] + d * tmp[(y + 1) * block_w + x] + 4) >> 3)
                            .clamp(0, 255)) as u8;
                }
            }
        }
        return;
    }

    if mx == 0 && my == 0 {
        for y in 0..block_h {
            for x in 0..block_w {
                dst[(dy0 + y) * dst_stride + dx0 + x] = s(sx + x as i32, sy + y as i32) as u8;
            }
        }
        return;
    }
    if my == 0 {
        let hf = |x: i32, y: i32| s(x, y);
        for y in 0..block_h {
            for x in 0..block_w {
                let px = sx + x as i32;
                let py = sy + y as i32;
                dst[(dy0 + y) * dst_stride + dx0 + x] =
                    htap(|a, b| hf(a, b), px, py, mx) as u8;
            }
        }
    } else if mx == 0 {
        for y in 0..block_h {
            for x in 0..block_w {
                let px = sx + x as i32;
                let py = sy + y as i32;
                let idx = SUBPEL_IDX[0][my];
                let f = &SUBPEL_FILTERS[my - 1];
                let v = if idx == 1 {
                    f[2] * s(px, py) - f[1] * s(px, py - 1) + f[3] * s(px, py + 1)
                        - f[4] * s(px, py + 2) + 64
                } else {
                    f[2] * s(px, py) - f[1] * s(px, py - 1) + f[0] * s(px, py - 2)
                        + f[3] * s(px, py + 1) - f[4] * s(px, py + 2) + f[5] * s(px, py + 3) + 64
                };
                dst[(dy0 + y) * dst_stride + dx0 + x] = ((v >> 7).clamp(0, 255)) as u8;
            }
        }
    } else {
        // 水平滤波生成中间行：按 VTAPS 需要 rows -top .. block_h-1+bottom。
        let vtaps = if SUBPEL_IDX[0][my] == 1 { 4i32 } else { 6i32 };
        let top_pad = if vtaps == 4 { 1i32 } else { 2i32 };
        let rows = block_h as i32 + vtaps - 1;
        let mut tmp = vec![0i32; rows as usize * block_w];
        for (ri, r) in (0..rows).enumerate() {
            let yy = sy + r - top_pad;
            for x in 0..block_w {
                let px = sx + x as i32;
                tmp[ri * block_w + x] =
                    htap(|a, b| sample(src, src_stride, sw, sh, a, b), px, yy, mx);
            }
        }
        // 输出第 y 行时垂直滤波基准行为 tmp 中 (top_pad + y) 行；vtaps_at 使用 -1..+2 / -2..+3 偏移。
        for y in 0..block_h {
            for x in 0..block_w {
                let out = vtaps_at(&tmp, block_w, top_pad + y as i32, x, my);
                dst[(dy0 + y) * dst_stride + dx0 + x] = (out & 0xff) as u8;
            }
        }
    }
}

pub fn mc_luma(
    src: &[u8],
    src_stride: usize,
    sw: usize,
    sh: usize,
    dst: &mut [u8],
    dst_stride: usize,
    dx: usize,
    dy: usize,
    block_w: usize,
    block_h: usize,
    x_off: i32,
    y_off: i32,
    mv: Mv,
    profile: u8,
) {
    if mv.x == 0 && mv.y == 0 {
        for y in 0..block_h {
            let srow = (y_off as usize + y) * src_stride + x_off as usize;
            let drow = (dy + y) * dst_stride + dx;
            dst[drow..drow + block_w].copy_from_slice(&src[srow..srow + block_w]);
        }
        return;
    }
    let mx = (((mv.x as i32) * 2) & 7) as usize;
    let my = (((mv.y as i32) * 2) & 7) as usize;
    let sx = x_off + ((mv.x as i32) >> 2);
    let sy = y_off + ((mv.y as i32) >> 2);
    interp_block(
        src, src_stride, sw, sh, dst, dst_stride, dx, dy, block_w, block_h, sx, sy, mx, my,
        profile,
    );
}

pub fn mc_chroma(
    src: &[u8],
    src_stride: usize,
    sw: usize,
    sh: usize,
    dst: &mut [u8],
    dst_stride: usize,
    dx: usize,
    dy: usize,
    block_w: usize,
    block_h: usize,
    x_off: i32,
    y_off: i32,
    mv: Mv,
    profile: u8,
) {
    if mv.x == 0 && mv.y == 0 {
        for y in 0..block_h {
            let srow = (y_off as usize + y) * src_stride + x_off as usize;
            let drow = (dy + y) * dst_stride + dx;
            dst[drow..drow + block_w].copy_from_slice(&src[srow..srow + block_w]);
        }
        return;
    }
    let mx = ((mv.x as i32) & 7) as usize;
    let my = ((mv.y as i32) & 7) as usize;
    let sx = x_off + ((mv.x as i32) >> 3);
    let sy = y_off + ((mv.y as i32) >> 3);
    interp_block(
        src, src_stride, sw, sh, dst, dst_stride, dx, dy, block_w, block_h, sx, sy, mx, my,
        profile,
    );
}
