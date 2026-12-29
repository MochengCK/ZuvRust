//! VP9 8bit 帧内预测与反变换（4x4/8x8/16x16/32x32 DCT/ADST + lossless IWHT）。
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

pub const VERT_PRED: usize = 0;
pub const HOR_PRED: usize = 1;
pub const DC_PRED: usize = 2;
pub const DIAG_DOWN_LEFT_PRED: usize = 3;
pub const DIAG_DOWN_RIGHT_PRED: usize = 4;
pub const VERT_RIGHT_PRED: usize = 5;
pub const HOR_DOWN_PRED: usize = 6;
pub const VERT_LEFT_PRED: usize = 7;
pub const HOR_UP_PRED: usize = 8;
pub const TM_VP8_PRED: usize = 9;
pub const LEFT_DC_PRED: usize = 10;
pub const TOP_DC_PRED: usize = 11;
pub const DC_128_PRED: usize = 12;
pub const DC_127_PRED: usize = 13;
pub const DC_129_PRED: usize = 14;

#[inline]
pub fn clip_pixel(v: i32) -> u8 {
    if v < 0 { 0 } else if v > 255 { 255 } else { v as u8 }
}

pub fn convert_intra_mode(mode: usize, have_left: bool, have_top: bool) -> usize {
    // [mode][have_left][have_top]
    const CONV: [[[usize; 2]; 2]; 10] = [
        [[DC_127_PRED, VERT_PRED], [DC_127_PRED, VERT_PRED]],                 // VERT
        [[DC_129_PRED, DC_129_PRED], [HOR_PRED, HOR_PRED]],                   // HOR
        [[DC_128_PRED, TOP_DC_PRED], [LEFT_DC_PRED, DC_PRED]],                // DC
        [[DC_127_PRED, DIAG_DOWN_LEFT_PRED], [DC_127_PRED, DIAG_DOWN_LEFT_PRED]], // DDL
        [[DIAG_DOWN_RIGHT_PRED, DIAG_DOWN_RIGHT_PRED], [DIAG_DOWN_RIGHT_PRED, DIAG_DOWN_RIGHT_PRED]],
        [[VERT_RIGHT_PRED, VERT_RIGHT_PRED], [VERT_RIGHT_PRED, VERT_RIGHT_PRED]],
        [[HOR_DOWN_PRED, HOR_DOWN_PRED], [HOR_DOWN_PRED, HOR_DOWN_PRED]],
        [[DC_127_PRED, VERT_LEFT_PRED], [DC_127_PRED, VERT_LEFT_PRED]],       // VERT_LEFT
        [[DC_129_PRED, DC_129_PRED], [HOR_UP_PRED, HOR_UP_PRED]],             // HOR_UP
        [[DC_129_PRED, VERT_PRED], [HOR_PRED, TM_VP8_PRED]],                  // TM
    ];
    CONV[mode][have_left as usize][have_top as usize]
}

#[inline]
pub fn pred_needs(mode: usize) -> (bool, bool, bool, bool, bool) {
    // (left, top, topleft, topright, invert_left)
    const E: [(bool, bool, bool, bool, bool); 15] = [
        (false, true, false, false, false),  // VERT
        (true, false, false, false, false),  // HOR
        (true, true, false, false, false),   // DC
        (false, true, false, true, false),   // DDL
        (true, true, true, false, false),    // DDR
        (true, true, true, false, false),    // VERT_R
        (true, true, true, false, false),    // HOR_D
        (false, true, false, true, false),   // VERT_L
        (true, false, false, false, true),   // HOR_UP
        (true, true, true, false, false),    // TM
        (true, false, false, false, false),  // LEFT_DC
        (false, true, false, false, false),  // TOP_DC
        (false, false, false, false, false), // DC128
        (false, false, false, false, false), // DC127
        (false, false, false, false, false), // DC129
    ];
    E[mode]
}

/// 在 `dst` 上按 VP9 帧内预测写入 n x n 像素。
/// `left` 的排列遵循 FFmpeg 约定：普通模式 left[0] 为最下端，HOR_UP 时 left[0] 为最上端；
/// `top` 从 top[0] 开始至少有 2n 个可用值（第二半为 above-right）。
pub fn intra_pred(
    dst: &mut [u8],
    stride: usize,
    left: &[u8; 32],
    top: &[u8; 64],
    tl: u8,
    mode: usize,
    n: usize,
) {
    let log2n = match n { 4 => 2, 8 => 3, 16 => 4, 32 => 5, _ => unreachable!() };
    match mode {
        VERT_PRED => {
            for y in 0..n {
                dst[y * stride..y * stride + n].copy_from_slice(&top[..n]);
            }
        }
        HOR_PRED => {
            for y in 0..n {
                let v = left[n - 1 - y];
                dst[y * stride..y * stride + n].fill(v);
            }
        }
        DC_PRED | LEFT_DC_PRED | TOP_DC_PRED | DC_128_PRED | DC_127_PRED | DC_129_PRED => {
            let v = match mode {
                DC_128_PRED => 128u8,
                DC_127_PRED => 127,
                DC_129_PRED => 129,
                LEFT_DC_PRED => {
                    let s: u32 = left[..n].iter().map(|&x| x as u32).sum();
                    ((s + (n as u32 >> 1)) >> log2n) as u8
                }
                TOP_DC_PRED => {
                    let s: u32 = top[..n].iter().map(|&x| x as u32).sum();
                    ((s + (n as u32 >> 1)) >> log2n) as u8
                }
                _ => {
                    // DC_PRED：此时必有 left 和 top
                    let s: u32 = left[..n].iter().map(|&x| x as u32).sum::<u32>()
                        + top[..n].iter().map(|&x| x as u32).sum::<u32>();
                    ((s + n as u32) >> (log2n + 1)) as u8
                }
            };
            for y in 0..n {
                dst[y * stride..y * stride + n].fill(v);
            }
        }
        TM_VP8_PRED => {
            for y in 0..n {
                let l_m_tl = left[n - 1 - y] as i32 - tl as i32;
                for x in 0..n {
                    dst[y * stride + x] = clip_pixel(top[x] as i32 + l_m_tl);
                }
            }
        }
        DIAG_DOWN_LEFT_PRED => {
            if n == 4 {
                let a = |i: usize| top[i] as i32;
                let mut put = |x: usize, y: usize, v: i32| dst[y * stride + x] = clip_pixel(v);
                put(0, 0, (a(0) + a(1) * 2 + a(2) + 2) >> 2);
                put(1, 0, (a(1) + a(2) * 2 + a(3) + 2) >> 2);
                put(0, 1, (a(1) + a(2) * 2 + a(3) + 2) >> 2);
                put(2, 0, (a(2) + a(3) * 2 + a(4) + 2) >> 2);
                put(1, 1, (a(2) + a(3) * 2 + a(4) + 2) >> 2);
                put(0, 2, (a(2) + a(3) * 2 + a(4) + 2) >> 2);
                put(3, 0, (a(3) + a(4) * 2 + a(5) + 2) >> 2);
                put(2, 1, (a(3) + a(4) * 2 + a(5) + 2) >> 2);
                put(1, 2, (a(3) + a(4) * 2 + a(5) + 2) >> 2);
                put(0, 3, (a(3) + a(4) * 2 + a(5) + 2) >> 2);
                put(3, 1, (a(4) + a(5) * 2 + a(6) + 2) >> 2);
                put(2, 2, (a(4) + a(5) * 2 + a(6) + 2) >> 2);
                put(1, 3, (a(4) + a(5) * 2 + a(6) + 2) >> 2);
                put(3, 2, (a(5) + a(6) * 2 + a(7) + 2) >> 2);
                put(2, 3, (a(5) + a(6) * 2 + a(7) + 2) >> 2);
                put(3, 3, a(7));
            } else {
                let mut v = [0i32; 32];
                for i in 0..n - 2 {
                    v[i] = (top[i] as i32 + top[i + 1] as i32 * 2 + top[i + 2] as i32 + 2) >> 2;
                }
                v[n - 2] = (top[n - 2] as i32 + top[n - 1] as i32 * 3 + 2) >> 2;
                for j in 0..n {
                    for x in 0..n - 1 - j {
                        dst[j * stride + x] = v[j + x] as u8;
                    }
                    for x in n - 1 - j..n {
                        dst[j * stride + x] = top[n - 1];
                    }
                }
            }
        }
        DIAG_DOWN_RIGHT_PRED => {
            let mut v = [0i32; 64];
            for i in 0..n - 2 {
                v[i] = (left[i] as i32 + left[i + 1] as i32 * 2 + left[i + 2] as i32 + 2) >> 2;
                v[n + 1 + i] = (top[i] as i32 + top[i + 1] as i32 * 2 + top[i + 2] as i32 + 2) >> 2;
            }
            v[n - 2] = (left[n - 2] as i32 + left[n - 1] as i32 * 2 + tl as i32 + 2) >> 2;
            v[n - 1] = (left[n - 1] as i32 + tl as i32 * 2 + top[0] as i32 + 2) >> 2;
            v[n] = (tl as i32 + top[0] as i32 * 2 + top[1] as i32 + 2) >> 2;
            for j in 0..n {
                for x in 0..n {
                    dst[j * stride + x] = v[n - 1 - j + x] as u8;
                }
            }
        }
        VERT_RIGHT_PRED => {
            let mut ve = [0i32; 48];
            let mut vo = [0i32; 48];
            for i in 0..n / 2 - 2 {
                vo[i] = (left[i * 2 + 3] as i32 + left[i * 2 + 2] as i32 * 2 + left[i * 2 + 1] as i32 + 2) >> 2;
                ve[i] = (left[i * 2 + 4] as i32 + left[i * 2 + 3] as i32 * 2 + left[i * 2 + 2] as i32 + 2) >> 2;
            }
            vo[n / 2 - 2] = (left[n - 1] as i32 + left[n - 2] as i32 * 2 + left[n - 3] as i32 + 2) >> 2;
            ve[n / 2 - 2] = (tl as i32 + left[n - 1] as i32 * 2 + left[n - 2] as i32 + 2) >> 2;
            ve[n / 2 - 1] = (tl as i32 + top[0] as i32 + 1) >> 1;
            vo[n / 2 - 1] = (left[n - 1] as i32 + tl as i32 * 2 + top[0] as i32 + 2) >> 2;
            for i in 0..n - 1 {
                ve[n / 2 + i] = (top[i] as i32 + top[i + 1] as i32 + 1) >> 1;
                let tprev = if i == 0 { tl as i32 } else { top[i - 1] as i32 };
                vo[n / 2 + i] = (tprev + top[i] as i32 * 2 + top[i + 1] as i32 + 2) >> 2;
            }
            for j in 0..n / 2 {
                let start = n / 2 - 1 - j;
                for x in 0..n {
                    dst[(j * 2) * stride + x] = ve[start + x] as u8;
                    dst[(j * 2 + 1) * stride + x] = vo[start + x] as u8;
                }
            }
        }
        HOR_DOWN_PRED => {
            let mut v = [0i32; 96];
            for i in 0..n - 2 {
                v[i * 2] = (left[i + 1] as i32 + left[i] as i32 + 1) >> 1;
                v[i * 2 + 1] = (left[i + 2] as i32 + left[i + 1] as i32 * 2 + left[i] as i32 + 2) >> 2;
                let tprev = if i == 0 { tl as i32 } else { top[i - 1] as i32 };
                v[n * 2 + i] = (tprev + top[i] as i32 * 2 + top[i + 1] as i32 + 2) >> 2;
            }
            v[n * 2 - 2] = (tl as i32 + left[n - 1] as i32 + 1) >> 1;
            v[n * 2 - 4] = (left[n - 1] as i32 + left[n - 2] as i32 + 1) >> 1;
            v[n * 2 - 1] = (top[0] as i32 + tl as i32 * 2 + left[n - 1] as i32 + 2) >> 2;
            v[n * 2 - 3] = (tl as i32 + left[n - 1] as i32 * 2 + left[n - 2] as i32 + 2) >> 2;
            for j in 0..n {
                let start = n * 2 - 2 - j * 2;
                for x in 0..n {
                    dst[j * stride + x] = v[start + x] as u8;
                }
            }
        }
        VERT_LEFT_PRED => {
            if n == 4 {
                let a = |i: usize| top[i] as i32;
                for j in 0..2usize {
                    for x in 0..4usize {
                        let k = j + x;
                        dst[(j * 2) * stride + x] = ((a(k) + a(k + 1) + 1) >> 1) as u8;
                        dst[(j * 2 + 1) * stride + x] = ((a(k) + a(k + 1) * 2 + a(k + 2) + 2) >> 2) as u8;
                    }
                }
                return;
            }
            let mut ve = [0i32; 32];
            let mut vo = [0i32; 32];
            for i in 0..n - 2 {
                ve[i] = (top[i] as i32 + top[i + 1] as i32 + 1) >> 1;
                vo[i] = (top[i] as i32 + top[i + 1] as i32 * 2 + top[i + 2] as i32 + 2) >> 2;
            }
            ve[n - 2] = (top[n - 2] as i32 + top[n - 1] as i32 + 1) >> 1;
            vo[n - 2] = (top[n - 2] as i32 + top[n - 1] as i32 * 3 + 2) >> 2;
            for j in 0..n / 2 {
                for x in 0..n - j - 1 {
                    dst[(j * 2) * stride + x] = ve[j + x] as u8;
                    dst[(j * 2 + 1) * stride + x] = vo[j + x] as u8;
                }
                for x in n - j - 1..n {
                    dst[(j * 2) * stride + x] = top[n - 1];
                    dst[(j * 2 + 1) * stride + x] = top[n - 1];
                }
            }
        }
        HOR_UP_PRED => {
            let mut v = [0i32; 64];
            for i in 0..n - 2 {
                v[i * 2] = (left[i] as i32 + left[i + 1] as i32 + 1) >> 1;
                v[i * 2 + 1] = (left[i] as i32 + left[i + 1] as i32 * 2 + left[i + 2] as i32 + 2) >> 2;
            }
            v[n * 2 - 4] = (left[n - 2] as i32 + left[n - 1] as i32 + 1) >> 1;
            v[n * 2 - 3] = (left[n - 2] as i32 + left[n - 1] as i32 * 3 + 2) >> 2;
            for j in 0..n / 2 {
                for x in 0..n {
                    dst[j * stride + x] = v[j * 2 + x] as u8;
                }
            }
            for j in n / 2..n {
                let len = n * 2 - 2 - j * 2;
                for x in 0..len {
                    dst[j * stride + x] = v[j * 2 + x] as u8;
                }
                for x in len..n {
                    dst[j * stride + x] = left[n - 1];
                }
            }
        }
        _ => unreachable!(),
    }
}

// ------------------------- 1D 反变换 -------------------------
// in/out 均为连续数组；pass=0 表示列方向首遍（4x4 的 iwht 有 >>2），pass=1 表示末遍。

#[inline]
fn idct4_1d(inp: &[i32], stride: usize, out: &mut [i32]) {
    let x0 = inp[0]; let x1 = inp[stride]; let x2 = inp[2 * stride]; let x3 = inp[3 * stride];
    let t0 = ((x0 + x2) * 11585 + 8192) >> 14;
    let t1 = ((x0 - x2) * 11585 + 8192) >> 14;
    let t2 = (x1 * 6270 - x3 * 15137 + 8192) >> 14;
    let t3 = (x1 * 15137 + x3 * 6270 + 8192) >> 14;
    out[0] = t0 + t3; out[1] = t1 + t2; out[2] = t1 - t2; out[3] = t0 - t3;
}

#[inline]
fn iadst4_1d(inp: &[i32], stride: usize, out: &mut [i32]) {
    let x0 = inp[0]; let x1 = inp[stride]; let x2 = inp[2 * stride]; let x3 = inp[3 * stride];
    let t0 = 5283 * x0 + 15212 * x2 + 9929 * x3;
    let t1 = 9929 * x0 - 5283 * x2 - 15212 * x3;
    let t2 = 13377 * (x0 - x2 + x3);
    let t3 = 13377 * x1;
    out[0] = (t0 + t3 + 8192) >> 14;
    out[1] = (t1 + t3 + 8192) >> 14;
    out[2] = (t2 + 8192) >> 14;
    out[3] = (t0 + t1 - t3 + 8192) >> 14;
}

#[inline]
fn idct8_1d(inp: &[i32], stride: usize, out: &mut [i32]) {
    let i = |n: usize| inp[n * stride];
    let t0a = ((i(0) + i(4)) * 11585 + 8192) >> 14;
    let t1a = ((i(0) - i(4)) * 11585 + 8192) >> 14;
    let t2a = (i(2) * 6270 - i(6) * 15137 + 8192) >> 14;
    let t3a = (i(2) * 15137 + i(6) * 6270 + 8192) >> 14;
    let t4a = (i(1) * 3196 - i(7) * 16069 + 8192) >> 14;
    let t5a = (i(5) * 13623 - i(3) * 9102 + 8192) >> 14;
    let t6a = (i(5) * 9102 + i(3) * 13623 + 8192) >> 14;
    let t7a = (i(1) * 16069 + i(7) * 3196 + 8192) >> 14;
    let t0 = t0a + t3a; let t1 = t1a + t2a; let t2 = t1a - t2a; let t3 = t0a - t3a;
    let t4 = t4a + t5a; let t5a2 = t4a - t5a; let t7 = t7a + t6a; let t6a2 = t7a - t6a;
    let t5 = ((t6a2 - t5a2) * 11585 + 8192) >> 14;
    let t6 = ((t6a2 + t5a2) * 11585 + 8192) >> 14;
    out[0] = t0 + t7; out[1] = t1 + t6; out[2] = t2 + t5; out[3] = t3 + t4;
    out[4] = t3 - t4; out[5] = t2 - t5; out[6] = t1 - t6; out[7] = t0 - t7;
}

#[inline]
fn iadst8_1d(inp: &[i32], stride: usize, out: &mut [i32]) {
    let i = |n: usize| inp[n * stride];
    let t0a = 16305 * i(7) + 1606 * i(0);
    let t1a = 1606 * i(7) - 16305 * i(0);
    let t2a = 14449 * i(5) + 7723 * i(2);
    let t3a = 7723 * i(5) - 14449 * i(2);
    let t4a = 10394 * i(3) + 12665 * i(4);
    let t5a = 12665 * i(3) - 10394 * i(4);
    let t6a = 4756 * i(1) + 15679 * i(6);
    let t7a = 15679 * i(1) - 4756 * i(6);
    let t0 = (t0a + t4a + 8192) >> 14;
    let t1 = (t1a + t5a + 8192) >> 14;
    let t2 = (t2a + t6a + 8192) >> 14;
    let t3 = (t3a + t7a + 8192) >> 14;
    let t4 = (t0a - t4a + 8192) >> 14;
    let t5 = (t1a - t5a + 8192) >> 14;
    let t6 = (t2a - t6a + 8192) >> 14;
    let t7 = (t3a - t7a + 8192) >> 14;
    let t4a2 = 15137 * t4 + 6270 * t5;
    let t5a2 = 6270 * t4 - 15137 * t5;
    let t6a2 = 15137 * t7 - 6270 * t6;
    let t7a2 = 6270 * t7 + 15137 * t6;
    out[0] = t0 + t2;
    out[7] = -(t1 + t3);
    let t2b = t0 - t2;
    let t3b = t1 - t3;
    out[1] = -((8192 + t4a2 + t6a2) >> 14);
    out[6] = (8192 + t5a2 + t7a2) >> 14;
    let t6b = (8192 + t4a2 - t6a2) >> 14;
    let t7b = (8192 + t5a2 - t7a2) >> 14;
    out[3] = -(((t2b + t3b) * 11585 + 8192) >> 14);
    out[4] = ((t2b - t3b) * 11585 + 8192) >> 14;
    out[2] = ((t6b + t7b) * 11585 + 8192) >> 14;
    out[5] = -(((t6b - t7b) * 11585 + 8192) >> 14);
}

#[inline]
fn idct16_1d(inp: &[i32], stride: usize, out: &mut [i32]) {
    let i = |n: usize| inp[n * stride];
    let t0a = ((i(0) + i(8)) * 11585 + 8192) >> 14;
    let t1a = ((i(0) - i(8)) * 11585 + 8192) >> 14;
    let t2a = (i(4) * 6270 - i(12) * 15137 + 8192) >> 14;
    let t3a = (i(4) * 15137 + i(12) * 6270 + 8192) >> 14;
    let t4a = (i(2) * 3196 - i(14) * 16069 + 8192) >> 14;
    let t7a = (i(2) * 16069 + i(14) * 3196 + 8192) >> 14;
    let t5a = (i(10) * 13623 - i(6) * 9102 + 8192) >> 14;
    let t6a = (i(10) * 9102 + i(6) * 13623 + 8192) >> 14;
    let t8a = (i(1) * 1606 - i(15) * 16305 + 8192) >> 14;
    let t15a = (i(1) * 16305 + i(15) * 1606 + 8192) >> 14;
    let t9a = (i(9) * 12665 - i(7) * 10394 + 8192) >> 14;
    let t14a = (i(9) * 10394 + i(7) * 12665 + 8192) >> 14;
    let t10a = (i(5) * 7723 - i(11) * 14449 + 8192) >> 14;
    let t13a = (i(5) * 14449 + i(11) * 7723 + 8192) >> 14;
    let t11a = (i(13) * 15679 - i(3) * 4756 + 8192) >> 14;
    let t12a = (i(13) * 4756 + i(3) * 15679 + 8192) >> 14;
    let t0 = t0a + t3a; let t1 = t1a + t2a; let t2 = t1a - t2a; let t3 = t0a - t3a;
    let t4 = t4a + t5a; let t5 = t4a - t5a; let t6 = t7a - t6a; let t7 = t7a + t6a;
    let t8 = t8a + t9a; let t9 = t8a - t9a; let t10 = t11a - t10a; let t11 = t11a + t10a;
    let t12 = t12a + t13a; let t13 = t12a - t13a; let t14 = t15a - t14a; let t15 = t15a + t14a;
    let t5a2 = ((t6 - t5) * 11585 + 8192) >> 14;
    let t6a2 = ((t6 + t5) * 11585 + 8192) >> 14;
    let t9a2 = (t14 * 6270 - t9 * 15137 + 8192) >> 14;
    let t14a2 = (t14 * 15137 + t9 * 6270 + 8192) >> 14;
    let t10a2 = (-(t13 * 15137 + t10 * 6270) + 8192) >> 14;
    let t13a2 = (t13 * 6270 - t10 * 15137 + 8192) >> 14;
    let t0a2 = t0 + t7; let t1a2 = t1 + t6a2; let t2a2 = t2 + t5a2; let t3a2 = t3 + t4;
    let t4b = t3 - t4; let t5b = t2 - t5a2; let t6b = t1 - t6a2; let t7b = t0 - t7;
    let t8a2 = t8 + t11; let t9b = t9a2 + t10a2; let t10b = t9a2 - t10a2; let t11a2 = t8 - t11;
    let t12a2 = t15 - t12; let t13b = t14a2 - t13a2; let t14b = t14a2 + t13a2; let t15a2 = t15 + t12;
    let t10a3 = ((t13b - t10b) * 11585 + 8192) >> 14;
    let t13a3 = ((t13b + t10b) * 11585 + 8192) >> 14;
    let t11b = ((t12a2 - t11a2) * 11585 + 8192) >> 14;
    let t12b = ((t12a2 + t11a2) * 11585 + 8192) >> 14;
    out[0] = t0a2 + t15a2; out[1] = t1a2 + t14b; out[2] = t2a2 + t13a3; out[3] = t3a2 + t12b;
    out[4] = t4b + t11b; out[5] = t5b + t10a3; out[6] = t6b + t9b; out[7] = t7b + t8a2;
    out[8] = t7b - t8a2; out[9] = t6b - t9b; out[10] = t5b - t10a3; out[11] = t4b - t11b;
    out[12] = t3a2 - t12b; out[13] = t2a2 - t13a3; out[14] = t1a2 - t14b; out[15] = t0a2 - t15a2;
}

#[inline]
fn iadst16_1d(inp: &[i32], stride: usize, out: &mut [i32]) {
    let i = |n: usize| inp[n * stride];
    let t0 = i(15) * 16364 + i(0) * 804;
    let t1 = i(15) * 804 - i(0) * 16364;
    let t2 = i(13) * 15893 + i(2) * 3981;
    let t3 = i(13) * 3981 - i(2) * 15893;
    let t4 = i(11) * 14811 + i(4) * 7005;
    let t5 = i(11) * 7005 - i(4) * 14811;
    let t6 = i(9) * 13160 + i(6) * 9760;
    let t7 = i(9) * 9760 - i(6) * 13160;
    let t8 = i(7) * 11003 + i(8) * 12140;
    let t9 = i(7) * 12140 - i(8) * 11003;
    let t10 = i(5) * 8423 + i(10) * 14053;
    let t11 = i(5) * 14053 - i(10) * 8423;
    let t12 = i(3) * 5520 + i(12) * 15426;
    let t13 = i(3) * 15426 - i(12) * 5520;
    let t14 = i(1) * 2404 + i(14) * 16207;
    let t15 = i(1) * 16207 - i(14) * 2404;
    let t0a = (8192 + t0 + t8) >> 14; let t1a = (8192 + t1 + t9) >> 14;
    let t2a = (8192 + t2 + t10) >> 14; let t3a = (8192 + t3 + t11) >> 14;
    let t4a = (8192 + t4 + t12) >> 14; let t5a = (8192 + t5 + t13) >> 14;
    let t6a = (8192 + t6 + t14) >> 14; let t7a = (8192 + t7 + t15) >> 14;
    let t8a = (8192 + t0 - t8) >> 14; let t9a = (8192 + t1 - t9) >> 14;
    let t10a = (8192 + t2 - t10) >> 14; let t11a = (8192 + t3 - t11) >> 14;
    let t12a = (8192 + t4 - t12) >> 14; let t13a = (8192 + t5 - t13) >> 14;
    let t14a = (8192 + t6 - t14) >> 14; let t15a = (8192 + t7 - t15) >> 14;
    let t8b = t8a * 16069 + t9a * 3196;
    let t9b = t8a * 3196 - t9a * 16069;
    let t10b = t10a * 9102 + t11a * 13623;
    let t11b = t10a * 13623 - t11a * 9102;
    let t12b = t13a * 16069 - t12a * 3196;
    let t13b = t13a * 3196 + t12a * 16069;
    let t14b = t15a * 9102 - t14a * 13623;
    let t15b = t15a * 13623 + t14a * 9102;
    let t0b = t0a + t4a; let t1b = t1a + t5a; let t2b = t2a + t6a; let t3b = t3a + t7a;
    let t4c = t0a - t4a; let t5c = t1a - t5a; let t6c = t2a - t6a; let t7c = t3a - t7a;
    let t8a2 = (8192 + t8b + t12b) >> 14; let t9a2 = (8192 + t9b + t13b) >> 14;
    let t10a2 = (8192 + t10b + t14b) >> 14; let t11a2 = (8192 + t11b + t15b) >> 14;
    let t12a2 = (8192 + t8b - t12b) >> 14; let t13a2 = (8192 + t9b - t13b) >> 14;
    let t14a2 = (8192 + t10b - t14b) >> 14; let t15a2 = (8192 + t11b - t15b) >> 14;
    let t4a2 = t4c * 15137 + t5c * 6270;
    let t5a2 = t4c * 6270 - t5c * 15137;
    let t6a2 = t7c * 15137 - t6c * 6270;
    let t7a2 = t7c * 6270 + t6c * 15137;
    let t12c = t12a2 * 15137 + t13a2 * 6270;
    let t13c = t12a2 * 6270 - t13a2 * 15137;
    let t14c = t15a2 * 15137 - t14a2 * 6270;
    let t15c = t15a2 * 6270 + t14a2 * 15137;
    out[0] = t0b + t2b;
    out[15] = -(t1b + t3b);
    let t2a3 = t0b - t2b;
    let t3a3 = t1b - t3b;
    out[3] = -((8192 + t4a2 + t6a2) >> 14);
    out[12] = (8192 + t5a2 + t7a2) >> 14;
    let t6d = (8192 + t4a2 - t6a2) >> 14;
    let t7d = (8192 + t5a2 - t7a2) >> 14;
    out[1] = -(t8a2 + t10a2);
    out[14] = t9a2 + t11a2;
    let t10c = t8a2 - t10a2;
    let t11c = t9a2 - t11a2;
    out[2] = (8192 + t12c + t14c) >> 14;
    out[13] = -((8192 + t13c + t15c) >> 14);
    let t14a3 = (8192 + t12c - t14c) >> 14;
    let t15a3 = (8192 + t13c - t15c) >> 14;
    out[7] = (-(t2a3 + t3a3) * 11585 + 8192) >> 14;
    out[8] = ((t2a3 - t3a3) * 11585 + 8192) >> 14;
    out[4] = ((t7d + t6d) * 11585 + 8192) >> 14;
    out[11] = ((t7d - t6d) * 11585 + 8192) >> 14;
    out[6] = ((t11c + t10c) * 11585 + 8192) >> 14;
    out[9] = ((t11c - t10c) * 11585 + 8192) >> 14;
    out[5] = (-(t14a3 + t15a3) * 11585 + 8192) >> 14;
    out[10] = ((t14a3 - t15a3) * 11585 + 8192) >> 14;
}

#[inline]
fn idct32_1d(inp: &[i32], stride: usize, out: &mut [i32]) {
    let i = |n: usize| inp[n * stride];
    let t0a = ((i(0) + i(16)) * 11585 + 8192) >> 14;
    let t1a = ((i(0) - i(16)) * 11585 + 8192) >> 14;
    let t2a = (i(8) * 6270 - i(24) * 15137 + 8192) >> 14;
    let t3a = (i(8) * 15137 + i(24) * 6270 + 8192) >> 14;
    let t4a = (i(4) * 3196 - i(28) * 16069 + 8192) >> 14;
    let t7a = (i(4) * 16069 + i(28) * 3196 + 8192) >> 14;
    let t5a = (i(20) * 13623 - i(12) * 9102 + 8192) >> 14;
    let t6a = (i(20) * 9102 + i(12) * 13623 + 8192) >> 14;
    let t8a = (i(2) * 1606 - i(30) * 16305 + 8192) >> 14;
    let t15a = (i(2) * 16305 + i(30) * 1606 + 8192) >> 14;
    let t9a = (i(18) * 12665 - i(14) * 10394 + 8192) >> 14;
    let t14a = (i(18) * 10394 + i(14) * 12665 + 8192) >> 14;
    let t10a = (i(10) * 7723 - i(22) * 14449 + 8192) >> 14;
    let t13a = (i(10) * 14449 + i(22) * 7723 + 8192) >> 14;
    let t11a = (i(26) * 15679 - i(6) * 4756 + 8192) >> 14;
    let t12a = (i(26) * 4756 + i(6) * 15679 + 8192) >> 14;
    let t16a = (i(1) * 804 - i(31) * 16364 + 8192) >> 14;
    let t31a = (i(1) * 16364 + i(31) * 804 + 8192) >> 14;
    let t17a = (i(17) * 12140 - i(15) * 11003 + 8192) >> 14;
    let t30a = (i(17) * 11003 + i(15) * 12140 + 8192) >> 14;
    let t18a = (i(9) * 7005 - i(23) * 14811 + 8192) >> 14;
    let t29a = (i(9) * 14811 + i(23) * 7005 + 8192) >> 14;
    let t19a = (i(25) * 15426 - i(7) * 5520 + 8192) >> 14;
    let t28a = (i(25) * 5520 + i(7) * 15426 + 8192) >> 14;
    let t20a = (i(5) * 3981 - i(27) * 15893 + 8192) >> 14;
    let t27a = (i(5) * 15893 + i(27) * 3981 + 8192) >> 14;
    let t21a = (i(21) * 14053 - i(11) * 8423 + 8192) >> 14;
    let t26a = (i(21) * 8423 + i(11) * 14053 + 8192) >> 14;
    let t22a = (i(13) * 9760 - i(19) * 13160 + 8192) >> 14;
    let t25a = (i(13) * 13160 + i(19) * 9760 + 8192) >> 14;
    let t23a = (i(29) * 16207 - i(3) * 2404 + 8192) >> 14;
    let t24a = (i(29) * 2404 + i(3) * 16207 + 8192) >> 14;
    let t0 = t0a + t3a; let t1 = t1a + t2a; let t2 = t1a - t2a; let t3 = t0a - t3a;
    let t4 = t4a + t5a; let t5 = t4a - t5a; let t6 = t7a - t6a; let t7 = t7a + t6a;
    let t8 = t8a + t9a; let t9 = t8a - t9a; let t10 = t11a - t10a; let t11 = t11a + t10a;
    let t12 = t12a + t13a; let t13 = t12a - t13a; let t14 = t15a - t14a; let t15 = t15a + t14a;
    let t16 = t16a + t17a; let t17 = t16a - t17a; let t18 = t19a - t18a; let t19 = t19a + t18a;
    let t20 = t20a + t21a; let t21 = t20a - t21a; let t22 = t23a - t22a; let t23 = t23a + t22a;
    let t24 = t24a + t25a; let t25 = t24a - t25a; let t26 = t27a - t26a; let t27 = t27a + t26a;
    let t28 = t28a + t29a; let t29 = t28a - t29a; let t30 = t31a - t30a; let t31 = t31a + t30a;
    let t5a2 = ((t6 - t5) * 11585 + 8192) >> 14;
    let t6a2 = ((t6 + t5) * 11585 + 8192) >> 14;
    let t9a2 = (t14 * 6270 - t9 * 15137 + 8192) >> 14;
    let t14a2 = (t14 * 15137 + t9 * 6270 + 8192) >> 14;
    let t10a2 = (-(t13 * 15137 + t10 * 6270) + 8192) >> 14;
    let t13a2 = (t13 * 6270 - t10 * 15137 + 8192) >> 14;
    let t17a2 = (t30 * 3196 - t17 * 16069 + 8192) >> 14;
    let t30a2 = (t30 * 16069 + t17 * 3196 + 8192) >> 14;
    let t18a2 = (-(t29 * 16069 + t18 * 3196) + 8192) >> 14;
    let t29a2 = (t29 * 3196 - t18 * 16069 + 8192) >> 14;
    let t21a2 = (t26 * 13623 - t21 * 9102 + 8192) >> 14;
    let t26a2 = (t26 * 9102 + t21 * 13623 + 8192) >> 14;
    let t22a2 = (-(t25 * 9102 + t22 * 13623) + 8192) >> 14;
    let t25a2 = (t25 * 13623 - t22 * 9102 + 8192) >> 14;
    let t0a2 = t0 + t7; let t1a2 = t1 + t6a2; let t2a2 = t2 + t5a2; let t3a2 = t3 + t4;
    let t4a2 = t3 - t4; let t5b = t2 - t5a2; let t6b = t1 - t6a2; let t7a2 = t0 - t7;
    let t8a2 = t8 + t11; let t9b = t9a2 + t10a2; let t10b = t9a2 - t10a2; let t11a2 = t8 - t11;
    let t12a2 = t15 - t12; let t13b = t14a2 - t13a2; let t14b = t14a2 + t13a2; let t15a2 = t15 + t12;
    let t16a2 = t16 + t19; let t17b = t17a2 + t18a2; let t18b = t17a2 - t18a2; let t19a2 = t16 - t19;
    let t20a2 = t23 - t20; let t21b = t22a2 - t21a2; let t22b = t22a2 + t21a2; let t23a2 = t23 + t20;
    let t24a2 = t24 + t27; let t25b = t25a2 + t26a2; let t26b = t25a2 - t26a2; let t27a2 = t24 - t27;
    let t28a2 = t31 - t28; let t29b = t30a2 - t29a2; let t30b = t30a2 + t29a2; let t31a2 = t31 + t28;
    let t10a3 = ((t13b - t10b) * 11585 + 8192) >> 14;
    let t13a3 = ((t13b + t10b) * 11585 + 8192) >> 14;
    let t11b = ((t12a2 - t11a2) * 11585 + 8192) >> 14;
    let t12b = ((t12a2 + t11a2) * 11585 + 8192) >> 14;
    let t18a3 = (t29b * 6270 - t18b * 15137 + 8192) >> 14;
    let t29a3 = (t29b * 15137 + t18b * 6270 + 8192) >> 14;
    let t19b = (t28a2 * 6270 - t19a2 * 15137 + 8192) >> 14;
    let t28b = (t28a2 * 15137 + t19a2 * 6270 + 8192) >> 14;
    let t20b = (-(t27a2 * 15137 + t20a2 * 6270) + 8192) >> 14;
    let t27b = (t27a2 * 6270 - t20a2 * 15137 + 8192) >> 14;
    let t21c = (-(t26b * 15137 + t21b * 6270) + 8192) >> 14;
    let t26c = (t26b * 6270 - t21b * 15137 + 8192) >> 14;
    let t0b = t0a2 + t15a2; let t1b = t1a2 + t14b; let t2b = t2a2 + t13a3; let t3b = t3a2 + t12b;
    let t4b = t4a2 + t11b; let t5a3 = t5b + t10a3; let t6a3 = t6b + t9b; let t7b = t7a2 + t8a2;
    let t8b = t7a2 - t8a2; let t9a3 = t6b - t9b; let t10c = t5b - t10a3; let t11c = t4a2 - t11b;
    let t12c = t3a2 - t12b; let t13c = t2a2 - t13a3; let t14c = t1a2 - t14b; let t15b = t0a2 - t15a2;
    let t16b = t16a2 + t23a2; let t17c = t17b + t22b; let t18c = t18a3 + t21c; let t19c = t19b + t20b;
    let t20c = t19b - t20b; let t21d = t18a3 - t21c; let t22c = t17b - t22b; let t23b = t16a2 - t23a2;
    let t24b = t31a2 - t24a2; let t25c = t30b - t25b; let t26d = t29a3 - t26c; let t27c = t28b - t27b;
    let t28c = t28b + t27b; let t29c = t29a3 + t26c; let t30c = t30b + t25b; let t31b = t31a2 + t24a2;
    let t20d = ((t27c - t20c) * 11585 + 8192) >> 14;
    let t27d = ((t27c + t20c) * 11585 + 8192) >> 14;
    let t21e = ((t26d - t21d) * 11585 + 8192) >> 14;
    let t26e = ((t26d + t21d) * 11585 + 8192) >> 14;
    let t22d = ((t25c - t22c) * 11585 + 8192) >> 14;
    let t25d = ((t25c + t22c) * 11585 + 8192) >> 14;
    let t23c = ((t24b - t23b) * 11585 + 8192) >> 14;
    let t24c = ((t24b + t23b) * 11585 + 8192) >> 14;
    out[0] = t0b + t31b; out[1] = t1b + t30c; out[2] = t2b + t29c; out[3] = t3b + t28c;
    out[4] = t4b + t27d; out[5] = t5a3 + t26e; out[6] = t6a3 + t25d; out[7] = t7b + t24c;
    out[8] = t8b + t23c; out[9] = t9a3 + t22d; out[10] = t10c + t21e; out[11] = t11c + t20d;
    out[12] = t12c + t19c; out[13] = t13c + t18c; out[14] = t14c + t17c; out[15] = t15b + t16b;
    out[16] = t15b - t16b; out[17] = t14c - t17c; out[18] = t13c - t18c; out[19] = t12c - t19c;
    out[20] = t11c - t20d; out[21] = t10c - t21e; out[22] = t9a3 - t22d; out[23] = t8b - t23c;
    out[24] = t7b - t24c; out[25] = t6a3 - t25d; out[26] = t5a3 - t26e; out[27] = t4b - t27d;
    out[28] = t3b - t28c; out[29] = t2b - t29c; out[30] = t1b - t30c; out[31] = t0b - t31b;
}

#[inline]
fn iwht4_1d(inp: &[i32], stride: usize, out: &mut [i32], pass: usize) {
    let (mut t0, mut t1, mut t2, mut t3) = if pass == 0 {
        (inp[0] >> 2, inp[3 * stride] >> 2, inp[stride] >> 2, inp[2 * stride] >> 2)
    } else {
        (inp[0], inp[3 * stride], inp[stride], inp[2 * stride])
    };
    t0 += t2;
    t3 -= t1;
    let t4 = (t0 - t3) >> 1;
    t1 = t4 - t1;
    t2 = t4 - t2;
    t0 -= t1;
    t3 += t2;
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

/// 反变换并叠加到目标像素：`dst` 指向变换块左上角，`stride` 为行跨度，
/// `block` 为按 4x4 块顺序存放的系数数组（以 `n_blocks` 个 4x4 为单位，每块 16 个系数），
/// `coef_offset` 为本次变换块在该数组中的起始偏移（单位：i16）。
pub fn itxfm_add(
    dst: &mut [u8],
    stride: usize,
    coeffs: &mut [i16],
    coef_offset: usize,
    eob: usize,
    tx_mode: usize,
    txtp: usize,
    n_blocks: usize,
) {
    if eob == 0 {
        return;
    }
    let n = if tx_mode >= 4 { 4 } else { 4usize << tx_mode };
    let ncoef = n * n;
    let bits: u32 = match tx_mode { 0 => 4, 1 => 5, 2 | 3 => 6, _ => 0 };
    if (tx_mode != 4) && (txtp == 0) && eob == 1 {
        let c0 = coeffs[coef_offset] as i32;
        let t = (((c0 * 11585 + 8192) >> 14) * 11585 + 8192) >> 14;
        coeffs[coef_offset] = 0;
        let add = (t + (1 << (bits - 1))) >> bits;
        for y in 0..n {
            for x in 0..n {
                let idx = y * stride + x;
                dst[idx] = clip_pixel(dst[idx] as i32 + add);
            }
        }
        return;
    }
    // 系数存储布局：coef[x * n + y]（列优先，x 为横向频率）。
    let mut b = [0i32; 1024];
    for i in 0..ncoef { b[i] = coeffs[coef_offset + i] as i32; }
    // tmp[y_freq * n + x]：先做横向反变换后的中间结果。
    let mut tmp = [0i32; 1024];
    let mut v = [0i32; 32];
    let mut out = [0i32; 32];
    if tx_mode == 4 {
        // lossless 4x4 iwht：先横向（pass 0，输入 >>2），再纵向（pass 1）
        for yf in 0..4 {
            for xf in 0..4 { v[xf] = b[xf * 4 + yf]; }
            let mut h_out = [0i32; 4];
            iwht4_1d(&v[..4], 1, &mut h_out, 0);
            for x in 0..4 { tmp[yf * 4 + x] = h_out[x]; }
        }
        for x in 0..4 {
            for yf in 0..4 { v[yf] = tmp[yf * 4 + x]; }
            let mut col_out = [0i32; 4];
            iwht4_1d(&v[..4], 1, &mut col_out, 1);
            for y in 0..4 {
                let idx = y * stride + x;
                dst[idx] = clip_pixel(dst[idx] as i32 + col_out[y]);
            }
        }
    } else {
        let horiz_adst = txtp == 1 || txtp == 3;
        let vert_adst = txtp == 2 || txtp == 3;
        // 横向
        for yf in 0..n {
            for xf in 0..n { v[xf] = b[xf * n + yf]; }
            match (n, horiz_adst) {
                (4, false) => idct4_1d(&v[..4], 1, &mut out[..4]),
                (4, true) => iadst4_1d(&v[..4], 1, &mut out[..4]),
                (8, false) => idct8_1d(&v[..8], 1, &mut out[..8]),
                (8, true) => iadst8_1d(&v[..8], 1, &mut out[..8]),
                (16, false) => idct16_1d(&v[..16], 1, &mut out[..16]),
                (16, true) => iadst16_1d(&v[..16], 1, &mut out[..16]),
                (32, false) => idct32_1d(&v[..32], 1, &mut out[..32]),
                _ => unreachable!(),
            }
            for x in 0..n { tmp[yf * n + x] = out[x]; }
        }
        // 纵向
        for x in 0..n {
            for yf in 0..n { v[yf] = tmp[yf * n + x]; }
            match (n, vert_adst) {
                (4, false) => idct4_1d(&v[..4], 1, &mut out[..4]),
                (4, true) => iadst4_1d(&v[..4], 1, &mut out[..4]),
                (8, false) => idct8_1d(&v[..8], 1, &mut out[..8]),
                (8, true) => iadst8_1d(&v[..8], 1, &mut out[..8]),
                (16, false) => idct16_1d(&v[..16], 1, &mut out[..16]),
                (16, true) => iadst16_1d(&v[..16], 1, &mut out[..16]),
                (32, false) => idct32_1d(&v[..32], 1, &mut out[..32]),
                _ => unreachable!(),
            }
            for y in 0..n {
                let add = (out[y] + (1 << (bits - 1))) >> bits;
                let idx = y * stride + x;
                dst[idx] = clip_pixel(dst[idx] as i32 + add);
            }
        }
    }
    for i in 0..ncoef { coeffs[coef_offset + i] = 0; }
    let _ = n_blocks;
}
