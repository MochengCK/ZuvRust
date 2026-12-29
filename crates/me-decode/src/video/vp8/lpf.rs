//! VP8 环路滤波（普通 / 简单模式）。

use super::tables::HEV_THRESH_LUT;

#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn clip_i8(v: i32) -> i32 {
    v.clamp(-128, 127)
}

#[inline]
fn simple_limit(p1: i32, p0: i32, q0: i32, q1: i32, flim: i32) -> bool {
    2 * (p0 - q0).abs() + ((p1 - q1).abs() >> 1) <= flim
}

#[inline]
fn normal_limit(
    p3: i32, p2: i32, p1: i32, p0: i32, q0: i32, q1: i32, q2: i32, q3: i32,
    e: i32, i: i32,
) -> bool {
    simple_limit(p1, p0, q0, q1, e)
        && (p3 - p2).abs() <= i
        && (p2 - p1).abs() <= i
        && (p1 - p0).abs() <= i
        && (q3 - q2).abs() <= i
        && (q2 - q1).abs() <= i
        && (q1 - q0).abs() <= i
}

#[inline]
fn hev(p1: i32, p0: i32, q0: i32, q1: i32, thresh: i32) -> bool {
    (p1 - p0).abs() > thresh || (q1 - q0).abs() > thresh
}

/// 返回 (p0', q0', p1', q1')；is4tap 时 p1/q1 不变。
#[inline]
fn filter_common_vals(
    p2: i32, p1: i32, p0: i32, q0: i32, q1: i32, q2: i32, is4tap: bool,
) -> (i32, i32, i32, i32) {
    let _ = (p2, q2);
    let mut a = 3 * (q0 - p0);
    if is4tap {
        a += clip_i8(p1 - q1);
    }
    a = clip_i8(a);
    let f1 = (a + 4).min(127) >> 3;
    let f2 = (a + 3).min(127) >> 3;
    let np0 = p0 + f2;
    let nq0 = q0 - f1;
    if !is4tap {
        let a2 = (f1 + 1) >> 1;
        (np0, nq0, p1 + a2, q1 - a2)
    } else {
        (np0, nq0, p1, q1)
    }
}

#[inline]
fn mbedge_vals(p2: i32, p1: i32, p0: i32, q0: i32, q1: i32, q2: i32) -> (i32, i32, i32, i32, i32, i32) {
    let mut w = clip_i8(p1 - q1);
    w = clip_i8(w + 3 * (q0 - p0));
    let a0 = (27 * w + 63) >> 7;
    let a1 = (18 * w + 63) >> 7;
    let a2 = (9 * w + 63) >> 7;
    (p2 + a2, p1 + a1, p0 + a0, q0 - a0, q1 - a1, q2 - a2)
}

#[inline]
fn get(plane: &[u8], stride: usize, x: usize, y: usize) -> i32 {
    plane[y * stride + x] as i32
}

/// 过滤竖直边（左右宏块/块边界）：边位于列 `x_edge`，对 `size` 行进行。
#[allow(clippy::too_many_arguments)]
fn filter_h_edge(
    plane: &mut [u8],
    stride: usize,
    x_edge: usize,
    y0: usize,
    size: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
    inner: bool,
) {
    for y in y0..y0 + size {
        let p3 = get(plane, stride, x_edge - 4, y);
        let p2 = get(plane, stride, x_edge - 3, y);
        let p1 = get(plane, stride, x_edge - 2, y);
        let p0 = get(plane, stride, x_edge - 1, y);
        let q0 = get(plane, stride, x_edge, y);
        let q1 = get(plane, stride, x_edge + 1, y);
        let q2 = get(plane, stride, x_edge + 2, y);
        let q3 = get(plane, stride, x_edge + 3, y);
        if normal_limit(p3, p2, p1, p0, q0, q1, q2, q3, flim_e, flim_i) {
            let high = hev(p1, p0, q0, q1, hev_thresh);
            if inner {
                let is4tap = high;
                let (np0, nq0, np1, nq1) =
                    filter_common_vals(p2, p1, p0, q0, q1, q2, is4tap);
                plane[y * stride + x_edge - 1] = clip_u8(np0);
                plane[y * stride + x_edge] = clip_u8(nq0);
                if !is4tap {
                    plane[y * stride + x_edge - 2] = clip_u8(np1);
                    plane[y * stride + x_edge + 1] = clip_u8(nq1);
                }
            } else if high {
                let (np0, nq0, _, _) = filter_common_vals(p2, p1, p0, q0, q1, q2, true);
                plane[y * stride + x_edge - 1] = clip_u8(np0);
                plane[y * stride + x_edge] = clip_u8(nq0);
            } else {
                let (np2, np1, np0, nq0, nq1, nq2) = mbedge_vals(p2, p1, p0, q0, q1, q2);
                plane[y * stride + x_edge - 3] = clip_u8(np2);
                plane[y * stride + x_edge - 2] = clip_u8(np1);
                plane[y * stride + x_edge - 1] = clip_u8(np0);
                plane[y * stride + x_edge] = clip_u8(nq0);
                plane[y * stride + x_edge + 1] = clip_u8(nq1);
                plane[y * stride + x_edge + 2] = clip_u8(nq2);
            }
        }
    }
}

/// 过滤水平边（上下宏块/块边界）：边位于行 `y_edge`，对 `size` 列进行。
#[allow(clippy::too_many_arguments)]
fn filter_v_edge(
    plane: &mut [u8],
    stride: usize,
    x0: usize,
    y_edge: usize,
    size: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
    inner: bool,
) {
    for x in x0..x0 + size {
        let p3 = get(plane, stride, x, y_edge - 4);
        let p2 = get(plane, stride, x, y_edge - 3);
        let p1 = get(plane, stride, x, y_edge - 2);
        let p0 = get(plane, stride, x, y_edge - 1);
        let q0 = get(plane, stride, x, y_edge);
        let q1 = get(plane, stride, x, y_edge + 1);
        let q2 = get(plane, stride, x, y_edge + 2);
        let q3 = get(plane, stride, x, y_edge + 3);
        if normal_limit(p3, p2, p1, p0, q0, q1, q2, q3, flim_e, flim_i) {
            let high = hev(p1, p0, q0, q1, hev_thresh);
            if inner {
                let is4tap = high;
                let (np0, nq0, np1, nq1) =
                    filter_common_vals(p2, p1, p0, q0, q1, q2, is4tap);
                plane[(y_edge - 1) * stride + x] = clip_u8(np0);
                plane[y_edge * stride + x] = clip_u8(nq0);
                if !is4tap {
                    plane[(y_edge - 2) * stride + x] = clip_u8(np1);
                    plane[(y_edge + 1) * stride + x] = clip_u8(nq1);
                }
            } else if high {
                let (np0, nq0, _, _) = filter_common_vals(p2, p1, p0, q0, q1, q2, true);
                plane[(y_edge - 1) * stride + x] = clip_u8(np0);
                plane[y_edge * stride + x] = clip_u8(nq0);
            } else {
                let (np2, np1, np0, nq0, nq1, nq2) = mbedge_vals(p2, p1, p0, q0, q1, q2);
                plane[(y_edge - 3) * stride + x] = clip_u8(np2);
                plane[(y_edge - 2) * stride + x] = clip_u8(np1);
                plane[(y_edge - 1) * stride + x] = clip_u8(np0);
                plane[y_edge * stride + x] = clip_u8(nq0);
                plane[(y_edge + 1) * stride + x] = clip_u8(nq1);
                plane[(y_edge + 2) * stride + x] = clip_u8(nq2);
            }
        }
    }
}

fn filter_h_simple(plane: &mut [u8], stride: usize, x_edge: usize, y0: usize, flim: i32) {
    for y in y0..y0 + 16 {
        let p2 = get(plane, stride, x_edge - 3, y);
        let p1 = get(plane, stride, x_edge - 2, y);
        let p0 = get(plane, stride, x_edge - 1, y);
        let q0 = get(plane, stride, x_edge, y);
        let q1 = get(plane, stride, x_edge + 1, y);
        let q2 = get(plane, stride, x_edge + 2, y);
        if simple_limit(p1, p0, q0, q1, flim) {
            let (np0, nq0, _, _) = filter_common_vals(p2, p1, p0, q0, q1, q2, true);
            plane[y * stride + x_edge - 1] = clip_u8(np0);
            plane[y * stride + x_edge] = clip_u8(nq0);
        }
    }
}

fn filter_v_simple(plane: &mut [u8], stride: usize, x0: usize, y_edge: usize, flim: i32) {
    for x in x0..x0 + 16 {
        let p2 = get(plane, stride, x, y_edge - 3);
        let p1 = get(plane, stride, x, y_edge - 2);
        let p0 = get(plane, stride, x, y_edge - 1);
        let q0 = get(plane, stride, x, y_edge);
        let q1 = get(plane, stride, x, y_edge + 1);
        let q2 = get(plane, stride, x, y_edge + 2);
        if simple_limit(p1, p0, q0, q1, flim) {
            let (np0, nq0, _, _) = filter_common_vals(p2, p1, p0, q0, q1, q2, true);
            plane[(y_edge - 1) * stride + x] = clip_u8(np0);
            plane[y_edge * stride + x] = clip_u8(nq0);
        }
    }
}

pub struct FilterStrength {
    pub level: u8,
    pub inner_limit: u8,
    pub inner_filter: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn filter_mb(
    y: &mut [u8],
    y_stride: usize,
    u: &mut [u8],
    v: &mut [u8],
    uv_stride: usize,
    f: &FilterStrength,
    mb_x: usize,
    mb_y: usize,
    keyframe: bool,
    simple: bool,
) {
    let fl = f.level as i32;
    if fl == 0 {
        return;
    }
    let il = f.inner_limit as i32;

    if simple {
        let bedge = 2 * fl + il;
        let mbedge = bedge + 4;
        let x = mb_x * 16;
        let yy = mb_y * 16;
        if mb_x > 0 {
            filter_h_simple(y, y_stride, x, yy, mbedge);
        }
        if f.inner_filter {
            filter_h_simple(y, y_stride, x + 4, yy, bedge);
            filter_h_simple(y, y_stride, x + 8, yy, bedge);
            filter_h_simple(y, y_stride, x + 12, yy, bedge);
        }
        if mb_y > 0 {
            filter_v_simple(y, y_stride, x, yy, mbedge);
        }
        if f.inner_filter {
            filter_v_simple(y, y_stride, x, yy + 4, bedge);
            filter_v_simple(y, y_stride, x, yy + 8, bedge);
            filter_v_simple(y, y_stride, x, yy + 12, bedge);
        }
        return;
    }

    let bedge = 2 * fl + il;
    let mbedge = bedge + 4;
    let hev_thresh = HEV_THRESH_LUT[keyframe as usize][fl as usize] as i32;
    let x = mb_x * 16;
    let yy = mb_y * 16;
    let cx = mb_x * 8;
    let cy = mb_y * 8;

    if mb_x > 0 {
        filter_h_edge(y, y_stride, x, yy, 16, mbedge, il, hev_thresh, false);
        filter_h_edge(u, uv_stride, cx, cy, 8, mbedge, il, hev_thresh, false);
        filter_h_edge(v, uv_stride, cx, cy, 8, mbedge, il, hev_thresh, false);
    }
    if f.inner_filter {
        filter_h_edge(y, y_stride, x + 4, yy, 16, bedge, il, hev_thresh, true);
        filter_h_edge(y, y_stride, x + 8, yy, 16, bedge, il, hev_thresh, true);
        filter_h_edge(y, y_stride, x + 12, yy, 16, bedge, il, hev_thresh, true);
        filter_h_edge(u, uv_stride, cx + 4, cy, 8, bedge, il, hev_thresh, true);
        filter_h_edge(v, uv_stride, cx + 4, cy, 8, bedge, il, hev_thresh, true);
    }
    if mb_y > 0 {
        filter_v_edge(y, y_stride, x, yy, 16, mbedge, il, hev_thresh, false);
        filter_v_edge(u, uv_stride, cx, cy, 8, mbedge, il, hev_thresh, false);
        filter_v_edge(v, uv_stride, cx, cy, 8, mbedge, il, hev_thresh, false);
    }
    if f.inner_filter {
        filter_v_edge(y, y_stride, x, yy + 4, 16, bedge, il, hev_thresh, true);
        filter_v_edge(y, y_stride, x, yy + 8, 16, bedge, il, hev_thresh, true);
        filter_v_edge(y, y_stride, x, yy + 12, 16, bedge, il, hev_thresh, true);
        filter_v_edge(u, uv_stride, cx, cy + 4, 8, bedge, il, hev_thresh, true);
        filter_v_edge(v, uv_stride, cx, cy + 4, 8, bedge, il, hev_thresh, true);
    }
}
