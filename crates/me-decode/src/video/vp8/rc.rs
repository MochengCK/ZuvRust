//! VP8 布尔算术解码器（RFC 6386 第 7 章，与 libvpx/FFmpeg 位精确一致）。

pub struct RangeCoder<'a> {
    buf: &'a [u8],
    pos: usize,
    end: usize,
    high: i32,
    bits: i32,
    code_word: u32,
}

impl<'a> RangeCoder<'a> {
    pub fn new(buf: &'a [u8], end: usize) -> Self {
        let mut c = RangeCoder {
            buf,
            pos: 0,
            end,
            high: 255,
            bits: -16,
            code_word: 0,
        };
        let b0 = c.byte(0) as u32;
        let b1 = c.byte(1) as u32;
        let b2 = c.byte(2) as u32;
        c.pos = 3;
        c.code_word = (b0 << 16) | (b1 << 8) | b2;
        c
    }

    #[inline]
    fn byte(&self, i: usize) -> u8 {
        self.buf.get(i).copied().unwrap_or(0)
    }

    #[inline]
    fn renorm(&mut self) -> u32 {
        let shift = NORM_SHIFT[self.high as usize] as i32;
        let mut cw = self.code_word.wrapping_shl(shift as u32);
        self.high <<= shift;
        self.bits += shift;
        if self.bits >= 0 && self.pos < self.end {
            let b0 = self.byte(self.pos) as u32;
            let b1 = self.byte(self.pos + 1) as u32;
            cw |= ((b0 << 8) | b1) << self.bits;
            self.pos += 2;
            self.bits -= 16;
        }
        cw
    }

    #[inline]
    pub fn get_prob(&mut self, prob: u8) -> u32 {
        let cw = self.renorm();
        let low = 1 + (((self.high - 1) * prob as i32) >> 8);
        let low_shift = (low as u32) << 16;
        if cw >= low_shift {
            self.high -= low;
            self.code_word = cw - low_shift;
            1
        } else {
            self.high = low;
            self.code_word = cw;
            0
        }
    }

    #[inline]
    pub fn branchy(&mut self, prob: u8) -> bool {
        self.get_prob(prob) != 0
    }

    #[inline]
    pub fn get_bit(&mut self) -> u32 {
        self.get_prob(128)
    }

    /// 无符号定长整数，低位在前（逐位 MSB-first 读取）。
    pub fn get_uint(&mut self, mut bits: u32) -> u32 {
        let mut value = 0u32;
        while bits > 0 {
            value = (value << 1) | self.get_bit();
            bits -= 1;
        }
        value
    }

    /// 带符号定长整数（先读非零标志，再读数值与符号位）。
    pub fn get_sint(&mut self, bits: u32) -> i32 {
        if self.get_bit() == 0 {
            return 0;
        }
        let mut value = self.get_uint(bits) as i32;
        if self.get_bit() != 0 {
            value = -value;
        }
        value
    }

    /// 普通树（vp56_rac_get_tree）。
    pub fn get_tree(&mut self, tree: &[[i8; 2]], probs: &[u8]) -> usize {
        let mut i = 0i32;
        loop {
            let bit = self.get_prob(probs[i as usize]) as usize;
            let next = tree[i as usize][bit] as i32;
            if next <= 0 {
                return (-next) as usize;
            }
            i = next;
        }
    }

    /// 近邻运动矢量捷径。
    pub fn get_nn(&mut self) -> i32 {
        let v = (self.get_uint(7) << 1) as i32;
        v + if v == 0 { 1 } else { 0 }
    }

    /// 分类系数（vp8_rac_get_coeff）。
    pub fn get_coeff(&mut self, probs: &[u8]) -> u32 {
        let mut v = 0u32;
        let mut i = 0usize;
        loop {
            v = (v << 1) + self.get_prob(probs[i]);
            i += 1;
            if probs[i] == 0 {
                break;
            }
        }
        v
    }
}

const NORM_SHIFT: [i8; 256] = [
    8, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
