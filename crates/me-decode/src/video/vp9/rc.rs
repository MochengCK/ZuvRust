//! VP9 的位读取器、布尔算术解码器（vp56 range coder）以及概率更新辅助。

pub struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }
    pub fn bits_left(&self) -> usize {
        self.data.len() * 8 - self.bit_pos.min(self.data.len() * 8)
    }
    pub fn read(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = self.bit_pos >> 3;
            let bit = (self.data.get(byte).copied().unwrap_or(0) >> (7 - (self.bit_pos & 7))) & 1;
            v = (v << 1) | bit as u32;
            self.bit_pos += 1;
        }
        v
    }
    pub fn flag(&mut self) -> bool {
        self.read(1) != 0
    }
    pub fn skip(&mut self, n: u32) {
        self.bit_pos += n as usize;
    }
    pub fn bit_pos(&self) -> usize {
        self.bit_pos
    }
    pub fn byte_pos(&self) -> usize {
        (self.bit_pos + 7) >> 3
    }
    pub fn align(&mut self) {
        self.bit_pos = (self.bit_pos + 7) & !7;
    }
    pub fn sbits(&mut self, n: u32) -> i32 {
        let v = self.read(n) as i32;
        if self.flag() { -v } else { v }
    }
}

pub struct RangeCoder<'a> {
    high: i32,
    bits: i32,
    code_word: u32,
    buf: &'a [u8],
    pos: usize,
    end_reached: i32,
}

impl<'a> RangeCoder<'a> {
    pub fn new(buf: &'a [u8]) -> Result<Self, String> {
        if buf.is_empty() {
            return Err("vp9: empty range coder buffer".into());
        }
        let mut c = Self {
            high: 255,
            bits: -16,
            code_word: 0,
            buf,
            pos: 0,
            end_reached: 0,
        };
        let b0 = c.byte();
        let b1 = c.byte();
        let b2 = c.byte();
        c.code_word = ((b0 as u32) << 16) | ((b1 as u32) << 8) | b2 as u32;
        Ok(c)
    }

    #[inline]
    fn byte(&mut self) -> u8 {
        let v = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    #[inline]
    fn word_be(&mut self) -> u32 {
        let hi = self.byte() as u32;
        let lo = self.byte() as u32;
        (hi << 8) | lo
    }

    #[inline]
    fn renorm(&mut self) -> u32 {
        let h = self.high as u32;
        let shift = h.leading_zeros() as i32 - 24;
        self.high <<= shift;
        self.code_word = self.code_word.wrapping_shl(shift as u32);
        self.bits += shift;
        if self.bits >= 0 && self.pos < self.buf.len() {
            let w = self.word_be();
            self.code_word |= w.wrapping_shl(self.bits as u32);
            self.bits -= 16;
        }
        self.code_word
    }

    #[inline]
    pub fn get_prob(&mut self, prob: u8) -> u32 {
        let code_word = self.renorm();
        let low = 1 + (((self.high - 1) as u32 * prob as u32) >> 8);
        let low_shift = low << 16;
        if code_word >= low_shift {
            self.high -= low as i32;
            self.code_word = code_word - low_shift;
            1
        } else {
            self.high = low as i32;
            self.code_word = code_word;
            0
        }
    }

    #[inline]
    pub fn get_bool(&mut self) -> u32 {
        let code_word = self.renorm();
        let low = ((self.high + 1) >> 1) as u32;
        let low_shift = low << 16;
        if code_word >= low_shift {
            self.high -= low as i32;
            self.code_word = code_word - low_shift;
            1
        } else {
            self.high = low as i32;
            self.code_word = code_word;
            0
        }
    }

    #[inline]
    pub fn get_bit(&mut self) -> u32 {
        self.get_prob(128)
    }

    pub fn get_uint(&mut self, bits: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..bits {
            v = (v << 1) | self.get_bit();
        }
        v
    }

    pub fn get_tree(&mut self, tree: &[[i8; 2]], probs: &[u8]) -> usize {
        let mut i = 0usize;
        loop {
            let bit = self.get_prob(probs[i]) as usize;
            let n = tree[i][bit];
            if n <= 0 {
                return (-n) as usize;
            }
            i = n as usize;
        }
    }

    pub fn is_end(&mut self) -> bool {
        if self.buf.len() <= self.pos && self.bits >= 0 {
            self.end_reached += 1;
        }
        self.end_reached > 10
    }
}

const INV_MAP_TABLE: [u8; 255] = [
      7,  20,  33,  46,  59,  72,  85,  98, 111, 124, 137, 150, 163, 176,
    189, 202, 215, 228, 241, 254,   1,   2,   3,   4,   5,   6,   8,   9,
     10,  11,  12,  13,  14,  15,  16,  17,  18,  19,  21,  22,  23,  24,
     25,  26,  27,  28,  29,  30,  31,  32,  34,  35,  36,  37,  38,  39,
     40,  41,  42,  43,  44,  45,  47,  48,  49,  50,  51,  52,  53,  54,
     55,  56,  57,  58,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,
     70,  71,  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,  84,
     86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,  99, 100,
    101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 112, 113, 114, 115,
    116, 117, 118, 119, 120, 121, 122, 123, 125, 126, 127, 128, 129, 130,
    131, 132, 133, 134, 135, 136, 138, 139, 140, 141, 142, 143, 144, 145,
    146, 147, 148, 149, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160,
    161, 162, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175,
    177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 190, 191,
    192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 203, 204, 205, 206,
    207, 208, 209, 210, 211, 212, 213, 214, 216, 217, 218, 219, 220, 221,
    222, 223, 224, 225, 226, 227, 229, 230, 231, 232, 233, 234, 235, 236,
    237, 238, 239, 240, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251,
    252, 253, 253,
];

fn inv_recenter_nonneg(v: i32, m: i32) -> i32 {
    if v > 2 * m {
        return v;
    }
    if v & 1 != 0 {
        m - ((v + 1) >> 1)
    } else {
        m + (v >> 1)
    }
}

pub fn update_prob(c: &mut RangeCoder, p: i32) -> u8 {
    let d: i32;
    if c.get_bool() == 0 {
        d = c.get_uint(4) as i32;
    } else if c.get_bool() == 0 {
        d = c.get_uint(4) as i32 + 16;
    } else if c.get_bool() == 0 {
        d = c.get_uint(5) as i32 + 32;
    } else {
        let mut v = c.get_uint(7) as i32;
        if v >= 65 {
            v = (v << 1) - 65 + c.get_bool() as i32;
        }
        d = v + 64;
    }
    let idx = INV_MAP_TABLE[d as usize] as i32;
    if p <= 128 {
        (1 + inv_recenter_nonneg(idx, p - 1)) as u8
    } else {
        (255 - inv_recenter_nonneg(idx, 255 - p)) as u8
    }
}

pub fn decode_012(c: &mut RangeCoder) -> u32 {
    if c.get_bool() == 0 {
        0
    } else if c.get_bool() == 0 {
        1
    } else {
        2
    }
}
