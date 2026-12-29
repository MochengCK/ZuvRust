//! VP8 帧内预测与整数变换（与 libvpx/FFmpeg 位精确一致）。


#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

// ---------------------------------------------------------------------------
// 逆变换
// ---------------------------------------------------------------------------

#[inline]
fn mul20091(a: i16) -> i32 {
    (((a as i32) * 20091) >> 16) + a as i32
}
#[inline]
fn mul35468(a: i16) -> i32 {
    ((a as i32) * 35468) >> 16
}

pub fn luma_dc_wht(block: &mut [[[i16; 16]; 4]; 6], dc: &mut [i16; 16]) {
    for i in 0..4 {
        let d0 = dc[i] as i32;
        let d1 = dc[4 + i] as i32;
        let d2 = dc[8 + i] as i32;
        let d3 = dc[12 + i] as i32;
        let t0 = d0 + d3;
        let t1 = d1 + d2;
        let t2 = d1 - d2;
        let t3 = d0 - d3;
        dc[i] = (t0 + t1) as i16;
        dc[4 + i] = (t3 + t2) as i16;
        dc[8 + i] = (t0 - t1) as i16;
        dc[12 + i] = (t3 - t2) as i16;
    }
    for i in 0..4 {
        let base = i * 4;
        let t0 = dc[base] as i32 + dc[base + 3] as i32 + 3;
        let t1 = dc[base + 1] as i32 + dc[base + 2] as i32;
        let t2 = dc[base + 1] as i32 - dc[base + 2] as i32;
        let t3 = dc[base] as i32 - dc[base + 3] as i32 + 3;
        block[i][0][0] = ((t0 + t1) >> 3) as i16;
        block[i][1][0] = ((t3 + t2) >> 3) as i16;
        block[i][2][0] = ((t0 - t1) >> 3) as i16;
        block[i][3][0] = ((t3 - t2) >> 3) as i16;
        for k in 0..4 {
            dc[base + k] = 0;
        }
    }
}

pub fn luma_dc_wht_dc(block: &mut [[[i16; 16]; 4]; 6], dc: &mut [i16; 16]) {
    let val = ((dc[0] as i32 + 3) >> 3) as i16;
    dc[0] = 0;
    for i in 0..4 {
        for j in 0..4 {
            block[i][j][0] = val;
        }
    }
}

pub fn idct_add(plane: &mut [u8], stride: usize, x0: usize, y0: usize, block: &[i16; 16]) {
    let mut tmp = [0i16; 16];
    for i in 0..4 {
        let t0 = block[i] as i32 + block[8 + i] as i32;
        let t1 = block[i] as i32 - block[8 + i] as i32;
        let t2 = mul35468(block[4 + i]) - mul20091(block[12 + i]);
        let t3 = mul20091(block[4 + i]) + mul35468(block[12 + i]);
        tmp[i * 4] = (t0 + t3) as i16;
        tmp[i * 4 + 1] = (t1 + t2) as i16;
        tmp[i * 4 + 2] = (t1 - t2) as i16;
        tmp[i * 4 + 3] = (t0 - t3) as i16;
    }
    for i in 0..4 {
        let t0 = tmp[i] as i32 + tmp[8 + i] as i32;
        let t1 = tmp[i] as i32 - tmp[8 + i] as i32;
        let t2 = mul35468(tmp[4 + i]) - mul20091(tmp[12 + i]);
        let t3 = mul20091(tmp[4 + i]) + mul35468(tmp[12 + i]);
        let row = (y0 + i) * stride + x0;
        plane[row] = clip_u8(plane[row] as i32 + ((t0 + t3 + 4) >> 3));
        plane[row + 1] = clip_u8(plane[row + 1] as i32 + ((t1 + t2 + 4) >> 3));
        plane[row + 2] = clip_u8(plane[row + 2] as i32 + ((t1 - t2 + 4) >> 3));
        plane[row + 3] = clip_u8(plane[row + 3] as i32 + ((t0 - t3 + 4) >> 3));
    }
}

pub fn idct_dc_add(plane: &mut [u8], stride: usize, x0: usize, y0: usize, block: &[i16; 16]) {
    let dc = (block[0] as i32 + 4) >> 3;
    for i in 0..4 {
        let row = (y0 + i) * stride + x0;
        for j in 0..4 {
            plane[row + j] = clip_u8(plane[row + j] as i32 + dc);
        }
    }
}

pub fn add_residual(
    plane: &mut [u8],
    stride: usize,
    x0: usize,
    y0: usize,
    block: &[i16; 16],
    nnz: u8,
) {
    if nnz == 1 {
        idct_dc_add(plane, stride, x0, y0, block);
    } else if nnz > 1 {
        idct_add(plane, stride, x0, y0, block);
    }
}

// ---------------------------------------------------------------------------
// 帧内预测
// ---------------------------------------------------------------------------

// 4x4 预测模式的 H264/FFmpeg 枚举值。
const VERT_PRED: u8 = 0;
const HOR_PRED: u8 = 1;
const DC_PRED: u8 = 2;
const DIAG_DOWN_LEFT_PRED: u8 = 3;
const DIAG_DOWN_RIGHT_PRED: u8 = 4;
const VERT_RIGHT_PRED: u8 = 5;
const HOR_DOWN_PRED: u8 = 6;
const VERT_LEFT_PRED: u8 = 7;
const HOR_UP_PRED: u8 = 8;
const TM_VP8_PRED: u8 = 9;
const VERT_VP8_PRED: u8 = 10;
const DC_127_PRED: u8 = 12;
const DC_129_PRED: u8 = 13;
const HOR_VP8_PRED: u8 = 14;

fn check_tm_4x4(mode: u8, gx: usize, gy: usize) -> u8 {
    if gx == 0 {
        if gy > 0 { VERT_VP8_PRED } else { DC_129_PRED }
    } else if gy > 0 {
        mode
    } else {
        HOR_VP8_PRED
    }
}

fn check_intra4x4(mode: u8, gx: usize, gy: usize, copy_buf: &mut bool) -> u8 {
    match mode {
        VERT_PRED => {
            if gx == 0 && gy > 0 {
                *copy_buf = true;
                VERT_PRED
            } else if gy == 0 {
                DC_127_PRED
            } else {
                VERT_PRED
            }
        }
        DIAG_DOWN_LEFT_PRED | VERT_LEFT_PRED => {
            if gy == 0 { DC_127_PRED } else { mode }
        }
        HOR_PRED => {
            if gy == 0 {
                *copy_buf = true;
                HOR_PRED
            } else if gx == 0 {
                DC_129_PRED
            } else {
                HOR_PRED
            }
        }
        HOR_UP_PRED => {
            if gx == 0 { DC_129_PRED } else { HOR_UP_PRED }
        }
        TM_VP8_PRED => check_tm_4x4(mode, gx, gy),
        DC_PRED | DIAG_DOWN_RIGHT_PRED | VERT_RIGHT_PRED | HOR_DOWN_PRED => {
            if gy == 0 || gx == 0 {
                *copy_buf = true;
            }
            mode
        }
        _ => mode,
    }
}

/// 对一个 4x4 块进行帧内预测并写入 `plane`（位置为全局像素坐标，当前帧未滤波）。
pub fn predict4x4(
    plane: &mut [u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    bx: usize,
    by: usize,
    raw_mode: u8,
) {
    let x0 = mb_x * 16 + bx * 4;
    let y0 = mb_y * 16 + by * 4;
    let width = stride;
    let gx = mb_x * 4 + bx;
    let gy = mb_y * 4 + by;
    let mut copy_buf = false;
    let mode = check_intra4x4(raw_mode, gx, gy, &mut copy_buf);

    // 顶部样本（t[0..4]）与右上样本（t[4..8]）。
    let mut t = [0u8; 8];
    if y0 > 0 {
        let row = (y0 - 1) * stride;
        for i in 0..4 {
            t[i] = plane[row + x0 + i];
        }
    }
    let mb_w = width / 16;
    if mb_y == 0 && (by == 0 || bx == 3) {
        // FFmpeg tr_top：顶宏块行中块顶行或最右块，右上样本固定 127。
        t[4..8].fill(127);
    } else if bx == 3 {
        // tr_right：指向宏块上方、下一宏块列的首像素；最右宏块扩展最右像素。
        let row = (mb_y * 16 - 1) * stride;
        let base_x = mb_x * 16 + 16;
        if mb_x + 1 == mb_w {
            let v = plane[row + mb_x * 16 + 15];
            t[4..8].fill(v);
        } else {
            for k in 0..4 {
                t[4 + k] = plane[row + base_x + k];
            }
        }
    } else if y0 > 0 {
        let row = (y0 - 1) * stride;
        for k in 0..4 {
            t[4 + k] = plane[row + x0 + 4 + k];
        }
    }

    // 左侧样本（l[0..4]）。
    let mut l = [0u8; 4];
    if copy_buf {
        // FFmpeg check_intra_pred4x4_mode_emuedge 的 copy_dst 语义。
        if y0 == 0 {
            for i in 0..4 {
                t[i] = 127;
                t[4 + i] = 127;
            }
        }
        if x0 == 0 {
            for i in 0..4 {
                l[i] = 129;
            }
        } else {
            for i in 0..4 {
                l[i] = plane[(y0 + i) * stride + x0 - 1];
            }
        }
    } else if x0 > 0 {
        for i in 0..4 {
            l[i] = plane[(y0 + i) * stride + x0 - 1];
        }
    }

    let lt: u8 = if y0 == 0 {
        127
    } else if x0 == 0 {
        129
    } else {
        plane[(y0 - 1) * stride + x0 - 1]
    };

    // 顶部样本独立于左侧，copy 时仅当 y0==0 才覆盖为 127；否则保持真实值。
    if copy_buf && y0 == 0 {
        // 顶部/右上已在上方设为 127。
    }
    if y0 == 0 && !copy_buf {
        // 理论上无法走到（顶边界模式都被 emulation 处理），保持 127 防御。
        for i in 0..8 { t[i] = 127; }
    }
    if x0 == 0 && !copy_buf {
        for i in 0..4 { l[i] = 129; }
    }

    let mut out = [0u8; 16];
    let ti = |i: usize| t[i] as i32;
    let li = |i: usize| l[i] as i32;
    let lti = lt as i32;
    match mode {
        VERT_PRED => {
            let v = [
                (lti + 2 * ti(0) + ti(1) + 2) >> 2,
                (ti(0) + 2 * ti(1) + ti(2) + 2) >> 2,
                (ti(1) + 2 * ti(2) + ti(3) + 2) >> 2,
                (ti(2) + 2 * ti(3) + ti(4) + 2) >> 2,
            ];
            for y in 0..4 { for x in 0..4 { out[y * 4 + x] = v[x] as u8; } }
        }
        HOR_PRED => {
            let v = [
                (lti + 2 * li(0) + li(1) + 2) >> 2,
                (li(0) + 2 * li(1) + li(2) + 2) >> 2,
                (li(1) + 2 * li(2) + li(3) + 2) >> 2,
                (li(2) + 2 * li(3) + li(3) + 2) >> 2,
            ];
            for y in 0..4 { for x in 0..4 { out[y * 4 + x] = v[y] as u8; } }
        }
        DC_PRED => {
            let dc = ((ti(0) + ti(1) + ti(2) + ti(3) + li(0) + li(1) + li(2) + li(3) + 4) >> 3) as u8;
            for v in out.iter_mut() { *v = dc; }
        }
        DIAG_DOWN_LEFT_PRED => {
            out[0] = ((ti(0) + ti(2) + 2 * ti(1) + 2) >> 2) as u8;
            out[1] = ((ti(1) + ti(3) + 2 * ti(2) + 2) >> 2) as u8;
            out[4] = ((ti(1) + ti(3) + 2 * ti(2) + 2) >> 2) as u8;
            out[2] = ((ti(2) + ti(4) + 2 * ti(3) + 2) >> 2) as u8;
            out[5] = ((ti(2) + ti(4) + 2 * ti(3) + 2) >> 2) as u8;
            out[8] = ((ti(2) + ti(4) + 2 * ti(3) + 2) >> 2) as u8;
            out[3] = ((ti(3) + ti(5) + 2 * ti(4) + 2) >> 2) as u8;
            out[6] = ((ti(3) + ti(5) + 2 * ti(4) + 2) >> 2) as u8;
            out[9] = ((ti(3) + ti(5) + 2 * ti(4) + 2) >> 2) as u8;
            out[12] = ((ti(3) + ti(5) + 2 * ti(4) + 2) >> 2) as u8;
            out[7] = ((ti(4) + ti(6) + 2 * ti(5) + 2) >> 2) as u8;
            out[10] = ((ti(4) + ti(6) + 2 * ti(5) + 2) >> 2) as u8;
            out[13] = ((ti(4) + ti(6) + 2 * ti(5) + 2) >> 2) as u8;
            out[11] = ((ti(5) + ti(7) + 2 * ti(6) + 2) >> 2) as u8;
            out[14] = ((ti(5) + ti(7) + 2 * ti(6) + 2) >> 2) as u8;
            out[15] = ((ti(6) + 3 * ti(7) + 2) >> 2) as u8;
        }
        DIAG_DOWN_RIGHT_PRED => {
            out[12] = ((li(3) + 2 * li(2) + li(1) + 2) >> 2) as u8;
            out[8] = ((li(2) + 2 * li(1) + li(0) + 2) >> 2) as u8;
            out[13] = ((li(2) + 2 * li(1) + li(0) + 2) >> 2) as u8;
            out[4] = ((li(1) + 2 * li(0) + lti + 2) >> 2) as u8;
            out[9] = ((li(1) + 2 * li(0) + lti + 2) >> 2) as u8;
            out[14] = ((li(1) + 2 * li(0) + lti + 2) >> 2) as u8;
            out[0] = ((li(0) + 2 * lti + ti(0) + 2) >> 2) as u8;
            out[5] = ((li(0) + 2 * lti + ti(0) + 2) >> 2) as u8;
            out[10] = ((li(0) + 2 * lti + ti(0) + 2) >> 2) as u8;
            out[15] = ((li(0) + 2 * lti + ti(0) + 2) >> 2) as u8;
            out[1] = ((lti + 2 * ti(0) + ti(1) + 2) >> 2) as u8;
            out[6] = ((lti + 2 * ti(0) + ti(1) + 2) >> 2) as u8;
            out[11] = ((lti + 2 * ti(0) + ti(1) + 2) >> 2) as u8;
            out[2] = ((ti(0) + 2 * ti(1) + ti(2) + 2) >> 2) as u8;
            out[7] = ((ti(0) + 2 * ti(1) + ti(2) + 2) >> 2) as u8;
            out[3] = ((ti(1) + 2 * ti(2) + ti(3) + 2) >> 2) as u8;
        }
        VERT_RIGHT_PRED => {
            out[0] = ((lti + ti(0) + 1) >> 1) as u8;
            out[9] = ((lti + ti(0) + 1) >> 1) as u8;
            out[1] = ((ti(0) + ti(1) + 1) >> 1) as u8;
            out[10] = ((ti(0) + ti(1) + 1) >> 1) as u8;
            out[2] = ((ti(1) + ti(2) + 1) >> 1) as u8;
            out[11] = ((ti(1) + ti(2) + 1) >> 1) as u8;
            out[3] = ((ti(2) + ti(3) + 1) >> 1) as u8;
            out[4] = ((li(0) + 2 * lti + ti(0) + 2) >> 2) as u8;
            out[13] = ((li(0) + 2 * lti + ti(0) + 2) >> 2) as u8;
            out[5] = ((lti + 2 * ti(0) + ti(1) + 2) >> 2) as u8;
            out[14] = ((lti + 2 * ti(0) + ti(1) + 2) >> 2) as u8;
            out[6] = ((ti(0) + 2 * ti(1) + ti(2) + 2) >> 2) as u8;
            out[15] = ((ti(0) + 2 * ti(1) + ti(2) + 2) >> 2) as u8;
            out[7] = ((ti(1) + 2 * ti(2) + ti(3) + 2) >> 2) as u8;
            out[8] = ((lti + 2 * li(0) + li(1) + 2) >> 2) as u8;
            out[12] = ((li(0) + 2 * li(1) + li(2) + 2) >> 2) as u8;
        }
        VERT_LEFT_PRED => {
            out[0] = ((ti(0) + ti(1) + 1) >> 1) as u8;
            out[1] = ((ti(1) + ti(2) + 1) >> 1) as u8;
            out[8] = ((ti(1) + ti(2) + 1) >> 1) as u8;
            out[2] = ((ti(2) + ti(3) + 1) >> 1) as u8;
            out[9] = ((ti(2) + ti(3) + 1) >> 1) as u8;
            out[3] = ((ti(3) + ti(4) + 1) >> 1) as u8;
            out[10] = ((ti(3) + ti(4) + 1) >> 1) as u8;
            out[4] = ((ti(0) + 2 * ti(1) + ti(2) + 2) >> 2) as u8;
            out[5] = ((ti(1) + 2 * ti(2) + ti(3) + 2) >> 2) as u8;
            out[12] = ((ti(1) + 2 * ti(2) + ti(3) + 2) >> 2) as u8;
            out[6] = ((ti(2) + 2 * ti(3) + ti(4) + 2) >> 2) as u8;
            out[13] = ((ti(2) + 2 * ti(3) + ti(4) + 2) >> 2) as u8;
            out[7] = ((ti(3) + 2 * ti(4) + ti(5) + 2) >> 2) as u8;
            out[14] = ((ti(3) + 2 * ti(4) + ti(5) + 2) >> 2) as u8;
            out[11] = ((ti(4) + 2 * ti(5) + ti(6) + 2) >> 2) as u8;
            out[15] = ((ti(5) + 2 * ti(6) + ti(7) + 2) >> 2) as u8;
        }
        HOR_DOWN_PRED => {
            out[0] = ((lti + li(0) + 1) >> 1) as u8;
            out[6] = ((lti + li(0) + 1) >> 1) as u8;
            out[1] = ((li(0) + 2 * lti + ti(0) + 2) >> 2) as u8;
            out[7] = ((li(0) + 2 * lti + ti(0) + 2) >> 2) as u8;
            out[2] = ((lti + 2 * ti(0) + ti(1) + 2) >> 2) as u8;
            out[3] = ((ti(0) + 2 * ti(1) + ti(2) + 2) >> 2) as u8;
            out[4] = ((li(0) + li(1) + 1) >> 1) as u8;
            out[10] = ((li(0) + li(1) + 1) >> 1) as u8;
            out[5] = ((lti + 2 * li(0) + li(1) + 2) >> 2) as u8;
            out[11] = ((lti + 2 * li(0) + li(1) + 2) >> 2) as u8;
            out[8] = ((li(1) + li(2) + 1) >> 1) as u8;
            out[14] = ((li(1) + li(2) + 1) >> 1) as u8;
            out[9] = ((li(0) + 2 * li(1) + li(2) + 2) >> 2) as u8;
            out[15] = ((li(0) + 2 * li(1) + li(2) + 2) >> 2) as u8;
            out[12] = ((li(2) + li(3) + 1) >> 1) as u8;
            out[13] = ((li(1) + 2 * li(2) + li(3) + 2) >> 2) as u8;
        }
        HOR_UP_PRED => {
            out[0] = ((li(0) + li(1) + 1) >> 1) as u8;
            out[1] = ((li(0) + 2 * li(1) + li(2) + 2) >> 2) as u8;
            out[4] = ((li(1) + li(2) + 1) >> 1) as u8;
            out[2] = ((li(1) + li(2) + 1) >> 1) as u8;
            out[5] = ((li(1) + 2 * li(2) + li(3) + 2) >> 2) as u8;
            out[3] = ((li(1) + 2 * li(2) + li(3) + 2) >> 2) as u8;
            out[8] = ((li(2) + li(3) + 1) >> 1) as u8;
            out[6] = ((li(2) + li(3) + 1) >> 1) as u8;
            out[9] = ((li(2) + 2 * li(3) + li(3) + 2) >> 2) as u8;
            out[7] = ((li(2) + 2 * li(3) + li(3) + 2) >> 2) as u8;
            out[10] = li(3) as u8;
            out[11] = li(3) as u8;
            out[12] = li(3) as u8;
            out[13] = li(3) as u8;
            out[14] = li(3) as u8;
            out[15] = li(3) as u8;
        }
        TM_VP8_PRED => {
            for y in 0..4 {
                for x in 0..4 {
                    out[y * 4 + x] = clip_u8(ti(x) + li(y) - lti);
                }
            }
        }
        VERT_VP8_PRED => {
            for y in 0..4 { for x in 0..4 { out[y * 4 + x] = ti(x) as u8; } }
        }
        HOR_VP8_PRED => {
            for y in 0..4 { for x in 0..4 { out[y * 4 + x] = li(y) as u8; } }
        }
        DC_127_PRED => out.fill(127),
        DC_129_PRED => out.fill(129),
        _ => out.fill(128),
    }
    for y in 0..4 {
        let row = (y0 + y) * stride + x0;
        plane[row..row + 4].copy_from_slice(&out[y * 4..y * 4 + 4]);
    }
}

// ---------------------------------------------------------------------------
// 16x16 / 8x8 预测（H264 风格 emulated mode）
// ---------------------------------------------------------------------------

const DC_PRED8X8: u8 = 0;
const HOR_PRED8X8: u8 = 1;
const VERT_PRED8X8: u8 = 2;
const PLANE_PRED8X8: u8 = 3;
const LEFT_DC_PRED8X8: u8 = 4;
const TOP_DC_PRED8X8: u8 = 5;
const DC_128_PRED8X8: u8 = 6;
const DC_127_PRED8X8: u8 = 7;
const DC_129_PRED8X8: u8 = 8;

fn check_intra8x8_mode(mode: u8, mb_x: usize, mb_y: usize) -> u8 {
    match mode {
        DC_PRED8X8 => {
            if mb_x == 0 {
                if mb_y > 0 { TOP_DC_PRED8X8 } else { DC_128_PRED8X8 }
            } else if mb_y > 0 {
                DC_PRED8X8
            } else {
                LEFT_DC_PRED8X8
            }
        }
        VERT_PRED8X8 => if mb_y == 0 { DC_127_PRED8X8 } else { mode },
        HOR_PRED8X8 => if mb_x == 0 { DC_129_PRED8X8 } else { mode },
        PLANE_PRED8X8 => {
            if mb_x == 0 {
                if mb_y > 0 { VERT_PRED8X8 } else { DC_129_PRED8X8 }
            } else if mb_y > 0 {
                PLANE_PRED8X8
            } else {
                HOR_PRED8X8
            }
        }
        _ => mode,
    }
}

/// 16x16 亮度帧内预测。
pub fn predict16x16(
    plane: &mut [u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    raw_mode: u8,
) {
    let mode = check_intra8x8_mode(raw_mode, mb_x, mb_y);
    let x0 = mb_x * 16;
    let y0 = mb_y * 16;
    let mut top = [0i32; 16];
    let mut left = [0i32; 16];
    if mb_y > 0 {
        for i in 0..16 { top[i] = plane[(y0 - 1) * stride + x0 + i] as i32; }
    }
    if mb_x > 0 {
        for i in 0..16 { left[i] = plane[(y0 + i) * stride + x0 - 1] as i32; }
    }
    let lt = if mb_x > 0 && mb_y > 0 {
        plane[(y0 - 1) * stride + x0 - 1] as i32
    } else { 0 };
    let pred: [i32; 16] = match mode {
        DC_PRED8X8 => {
            let dc = (top.iter().sum::<i32>() + left.iter().sum::<i32>() + 16) >> 5;
            [dc; 16]
        }
        TOP_DC_PRED8X8 => [(top.iter().sum::<i32>() + 8) >> 4; 16],
        LEFT_DC_PRED8X8 => [(left.iter().sum::<i32>() + 8) >> 4; 16],
        DC_127_PRED8X8 => [127; 16],
        DC_128_PRED8X8 => [128; 16],
        DC_129_PRED8X8 => [129; 16],
        VERT_PRED8X8 => top,
        HOR_PRED8X8 => left,
        PLANE_PRED8X8 => {
            let mut p = [0i32; 16];
            for i in 0..16 { p[i] = (top[i] + left[i] - lt).clamp(0, 255); }
            p
        }
        _ => [128; 16],
    };
    for y in 0..16 {
        let row = (y0 + y) * stride + x0;
        let val = match mode {
            VERT_PRED8X8 | HOR_PRED8X8 => pred[y],
            _ => 0,
        };
        match mode {
            HOR_PRED8X8 => {
                plane[row..row + 16].fill(val as u8);
            }
            PLANE_PRED8X8 => {
                // p 存放的是 top[y] + left[y] - lt，按列/行需重新按公式计算。
                for x in 0..16 {
                    let v = (top[x] + left[y] - lt).clamp(0, 255) as u8;
                    plane[row + x] = v;
                }
            }
            _ => {
                if mode == DC_PRED8X8 || mode == TOP_DC_PRED8X8 || mode == LEFT_DC_PRED8X8
                    || mode == DC_127_PRED8X8 || mode == DC_128_PRED8X8 || mode == DC_129_PRED8X8
                {
                    plane[row..row + 16].fill(pred[0] as u8);
                } else {
                    // VERT
                    for x in 0..16 { plane[row + x] = top[x] as u8; }
                }
            }
        }
    }
}

/// 8x8 色度帧内预测（U 或 V 平面）。
pub fn predict8x8(
    plane: &mut [u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    raw_mode: u8,
) {
    let mode = check_intra8x8_mode(raw_mode, mb_x, mb_y);
    let x0 = mb_x * 8;
    let y0 = mb_y * 8;
    let mut top = [0i32; 8];
    let mut left = [0i32; 8];
    if mb_y > 0 {
        for i in 0..8 { top[i] = plane[(y0 - 1) * stride + x0 + i] as i32; }
    }
    if mb_x > 0 {
        for i in 0..8 { left[i] = plane[(y0 + i) * stride + x0 - 1] as i32; }
    }
    let lt = if mb_x > 0 && mb_y > 0 {
        plane[(y0 - 1) * stride + x0 - 1] as i32
    } else { 0 };
    let dc = match mode {
        DC_PRED8X8 => (top.iter().sum::<i32>() + left.iter().sum::<i32>() + 8) >> 4,
        TOP_DC_PRED8X8 => (top.iter().sum::<i32>() + 4) >> 3,
        LEFT_DC_PRED8X8 => (left.iter().sum::<i32>() + 4) >> 3,
        DC_127_PRED8X8 => 127,
        DC_128_PRED8X8 => 128,
        DC_129_PRED8X8 => 129,
        _ => 0,
    };
    for y in 0..8 {
        let row = (y0 + y) * stride + x0;
        match mode {
            VERT_PRED8X8 => {
                for x in 0..8 { plane[row + x] = top[x] as u8; }
            }
            HOR_PRED8X8 => {
                plane[row..row + 8].fill(left[y] as u8);
            }
            PLANE_PRED8X8 => {
                for x in 0..8 {
                    plane[row + x] = (top[x] + left[y] - lt).clamp(0, 255) as u8;
                }
            }
            _ => {
                plane[row..row + 8].fill(dc as u8);
            }
        }
    }
}
