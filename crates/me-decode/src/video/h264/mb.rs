//! **宏块层**（§7.3.4 切片数据 / §7.3.5 宏块层）：切片数据怎么走、每个宏块的语法
//! 长什么样，以及 §9.2.1 第 4~7 步那个 `nC` 推导。
//!
//! ## 这一层在干什么
//!
//! 到 [`super::cavlc`] 为止，我们只会解"一个 4×4 块的系数"。这一层把它接成
//! **宏块**：`mb_type`（表 7-11）→ 帧内预测模式 → `coded_block_pattern`（表 9-4）
//! → `mb_qp_delta` → `residual()`（亮度 DC/AC、8×8 变换、色度 DC/AC 的分支）。
//!
//! ## 两个容易被忽略但一定会踩的点
//!
//! 1. **`nC` 用的是"左邻/上邻 4×4 块的 TotalCoeff"，不是当前块自己的**
//!    （§9.2.1 第 4~7 步）。NOTE 1 说得很明确：`Intra_16x16` 与色度块那边
//!    **不算 DC** —— 因为 DC 是单独解出来的。所以这张计数网格里，
//!    `Intra_16x16` 宏块存的是 **AC 的个数**，而 `I_NxN` / 帧间宏块存的是全量。
//!    存错的症状是"从某个宏块起整片花"。
//! 2. **可用性就是"在不在画面里"**。渐进帧、无 FMO、无 MBAFF 时，
//!    `mbAddrA` 可用 ⟺ 块不在最左列、`mbAddrB` 可用 ⟺ 块不在最上行 ——
//!    不需要那一整套 `6.4.11.x` 邻居推导。这是引擎的支持口径（参数集那层已经
//!    把 FMO/场编码拒掉了）换来的简化。
//!
//! ## 验收
//!
//! [`super::cavlc::Cavlc::check_rbsp_trailing`]：一条切片的所有宏块解完之后，
//! 读位必须**正好**停在 `rbsp_trailing_bits` 上。不需要参考解码器，
//! 而且多读/少读一位都对不上。

use me_core::{MediaError, Result};

use super::cavlc::Cavlc;
use super::cavlc_tables::{CODED_BLOCK_PATTERN_INTRA, CODED_BLOCK_PATTERN_INTER};
use super::inter::{self, Mv, MvInfo};
use crate::h264::{Pps, SliceHeader, Sps};

/// `mb_type == 0`（I 切片）：`I_NxN`（帧内 4×4 或 8×8）。
pub const I_NXN: u32 = 0;
/// `mb_type == 25`：`I_PCM`（原始样本直接写进画面）。
pub const I_PCM: u32 = 25;

/// 4:2:0 下一个宏块的色度样本数（§6.4.3 的 `MbWidthC` / `MbHeightC`）。
///
/// 引擎的支持口径已经写死成 8 位 4:2:0（[`crate::h264::Sps::check_supported`]），
/// 所以这里是常量；哪天要接 4:2:2，这里必须跟着 `SubWidthC` / `SubHeightC` 走。
const MB_W_C: usize = 8;
const MB_H_C: usize = 8;

/// 宏块用哪种帧内预测（表 7-11 的 `MbPartPredMode` 与 `transform_size_8x8_flag`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntraPred {
    /// `I_NxN` 且 `transform_size_8x8_flag == 0`：16 个 4×4 块
    NxN4x4,
    /// `I_NxN` 且 `transform_size_8x8_flag == 1`：4 个 8×8 块
    NxN8x8,
    /// `I_16x16`：整个宏块一个预测模式
    I16x16,
    /// `I_PCM`
    Pcm,
}

/// `I_16x16` 的 `mb_type` 拆出来的三段（表 7-11 的结构就是"1 + 模式×4 + 色度cbp×3 + 亮度cbp×2"）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct I16x16Parts {
    pub pred_mode: u8,
    pub cbp_chroma: u32,
    pub cbp_luma: u32,
}

/// `1 <= mb_type <= 24` 时把三段拆出来；`I_NxN` / `I_PCM` 返回 `None`。
pub fn i16x16_parts(mb_type: u32) -> Option<I16x16Parts> {
    let t = mb_type.checked_sub(1)?;
    if t >= 24 {
        return None;
    }
    Some(I16x16Parts {
        pred_mode: (t % 4) as u8,
        cbp_chroma: (t / 4) % 3,
        cbp_luma: if t >= 12 { 15 } else { 0 },
    })
}

/// 一个宏块解出来的语法信息（预测与去块滤波都要用）。
#[derive(Debug, Clone)]
pub struct MbInfo {
    pub mb_type: u32,
    pub intra_pred: IntraPred,
    /// `Intra_16x16` 的预测模式（0=垂直 1=水平 2=DC 3=平面），其余无意义
    pub intra16x16_pred_mode: u8,
    /// 色度的预测模式（0..3 对应规范里的四种，4 = `Intra_8x8` 的 DC 之类，见 §8.3.4）
    pub intra_chroma_pred_mode: u8,
    /// `prev_intra4x4_pred_mode_flag` / `rem_intra4x4_pred_mode`（**最终模式**要
    /// 等重建那一层按 §8.3.1.1 从邻居推，所以这里存的是原始语法）
    pub intra4x4_prev: [bool; 16],
    pub intra4x4_rem: [u8; 16],
    pub intra8x8_prev: [bool; 4],
    pub intra8x8_rem: [u8; 4],
    pub cbp_luma: u32,
    pub cbp_chroma: u32,
    pub transform_8x8: bool,
    /// 这个宏块的 `QPY`（= 26 + `pic_init_qp_minus26` + `slice_qp_delta` + 累计 `mb_qp_delta`）
    pub qp_y: i32,
    /// `I_PCM`：去块滤波时它的 `QPY` 要**当 0 用**（表 8-16 那一节的口径）
    pub is_pcm: bool,
    /// 这个宏块是"跳过"（`mb_skip_run` / `mb_skip_flag`）而不是显式编码的。
    /// `mb_type` 与 `P_L0_16x16` 撞号，CABAC 的 `mb_skip_flag` 上下文要区分它们。
    pub skipped: bool,
    /// 帧间预测信息；`None` = 帧内宏块
    ///
    /// 只存"这个宏块用了什么"，**不存分区形状** —— 重建那一层按 4×4 网格逐块
    /// 做运动补偿（同一个分区里 4 个 4×4 的 MV 相同），去块滤波也按 4×4 取，
    /// 少一层"分区索引 ↔ 像素坐标"的换算就少一类错位。
    pub inter: Option<InterMb>,
}

/// 一个帧间宏块的运动信息。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InterMb {
    /// 16 个 4×4 亮度块的 L0 MV / 参考索引，按 **`[y4][x4]`** 排
    pub mv: [[MvInfo; 4]; 4],
    /// 16 个 4×4 亮度块的 L1 MV / 参考索引（仅 B 切片用；`ref_idx < 0` = 不用 L1）
    pub mv_l1: [[MvInfo; 4]; 4],
    /// 这个宏块有几个"分区"（`P_8x8` 的四个子宏块各算一个）——
    /// 目前只有诊断与去块滤波的 `partition` 判断会用
    pub parts: u8,
}

/// 参考帧身份（时间 direct 把同位帧的参考索引映射到当前列表时用）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RefId {
    pub frame_num: u32,
    pub long_term_frame_idx: Option<u32>,
}

/// 一张已解码参考帧的运动信息快照（B 切片的 direct 模式要读同位帧的 MV）。
#[derive(Debug, Clone, Default)]
pub struct MotionSnapshot {
    pub cols4: usize,
    pub rows4: usize,
    pub mv_l0: Vec<MvInfo>,
    pub mv_l1: Vec<MvInfo>,
    pub mb_cols: usize,
    pub mb_intra: Vec<bool>,
    /// 该帧解码时 RefPicList0 / RefPicList1 每个索引对应的参考帧身份。
    pub ref_ids_l0: Vec<RefId>,
    pub ref_ids_l1: Vec<RefId>,
}

impl MotionSnapshot {
    #[inline]
    pub fn get(&self, list: usize, x4: i32, y4: i32) -> Option<MvInfo> {
        if x4 < 0 || y4 < 0 || x4 as usize >= self.cols4 || y4 as usize >= self.rows4 {
            return None;
        }
        let m = if list == 0 {
            self.mv_l0[y4 as usize * self.cols4 + x4 as usize]
        } else {
            self.mv_l1[y4 as usize * self.cols4 + x4 as usize]
        };
        (m.ref_idx != -1).then_some(m)
    }

    /// 不做 `-1`/`-2` 过滤的原始网格值（时间 direct 要区分「帧内 = -2」）。
    #[inline]
    pub fn raw(&self, list: usize, x4: i32, y4: i32) -> MvInfo {
        if x4 < 0 || y4 < 0 || x4 as usize >= self.cols4 || y4 as usize >= self.rows4 {
            return MvInfo::default();
        }
        let idx = y4 as usize * self.cols4 + x4 as usize;
        if list == 0 { self.mv_l0[idx] } else { self.mv_l1[idx] }
    }
}

impl Default for MbInfo {
    fn default() -> Self {
        Self {
            mb_type: u32::MAX,
            intra_pred: IntraPred::I16x16,
            intra16x16_pred_mode: 0,
            intra_chroma_pred_mode: 0,
            intra4x4_prev: [false; 16],
            intra4x4_rem: [0; 16],
            intra8x8_prev: [false; 4],
            intra8x8_rem: [0; 4],
            cbp_luma: 0,
            cbp_chroma: 0,
            transform_8x8: false,
            qp_y: 26,
            is_pcm: false,
            skipped: false,
            inter: None,
        }
    }
}

impl MbInfo {
    /// 这个宏块是不是帧内（去块滤波的 bS 推导要看）。
    ///
    /// 现在 I 切片里必然全是帧内；帧间那一层接上后要按 `intra_pred` 判。
    pub fn is_intra(&self) -> bool {
        self.inter.is_none()
    }
}

/// 一个宏块的系数（**按扫描序**，重建那一层直接拿去反扫描/反量化/反变换）。
#[derive(Debug, Clone)]
pub struct MbCoeffs {
    /// `Intra_16x16` 的 16 个亮度 DC（4×4 网格）
    pub luma_dc: [i32; 16],
    /// 16 个 4×4 亮度块；`Intra_16x16` 时存的是 **AC**（第 0 位恒为 0）
    pub luma4: [[i32; 16]; 16],
    /// `transform_size_8x8_flag == 1` 时的 4 个 8×8 亮度块（其余情况全零）
    pub luma8: [[i32; 64]; 4],
    pub cb_dc: [i32; 4],
    pub cr_dc: [i32; 4],
    pub cb4: [[i32; 16]; 4],
    pub cr4: [[i32; 16]; 4],
    /// `I_PCM` 的原始样本：256 亮度 + 64 Cb + 64 Cr（4:2:0），其余宏块是空
    pub pcm: Vec<u8>,
}

impl Default for MbCoeffs {
    fn default() -> Self {
        Self {
            luma_dc: [0; 16],
            luma4: [[0; 16]; 16],
            luma8: [[0; 64]; 4],
            cb_dc: [0; 4],
            cr_dc: [0; 4],
            cb4: [[0; 16]; 4],
            cr4: [[0; 16]; 4],
            pcm: Vec::new(),
        }
    }
}

/// **`nC` 推导用的非零计数网格**（§9.2.1 第 4~7 步）。
///
/// 存的是"相邻 4×4 块该报给 `nC` 的那个数"：`I_PCM` 报 16；`Intra_16x16`
/// 与色度块报 **AC** 的个数（注释见模块抬头）；其余报全量 `TotalCoeff`。
/// `CodedBlockPattern` 对应位为 0 的块自然就是 0，不用特判。
pub struct TcMap {
    /// 亮度：`mb_cols*4` × `mb_rows*4`
    luma: Vec<u8>,
    /// Cb / Cr：各 `mb_cols*2` × `mb_rows*2`
    cb: Vec<u8>,
    cr: Vec<u8>,
    /// 亮度 4×4 网格的**列数**（每行 `cols4` 个）—— 行数由 `luma.len()/cols4` 得出
    cols4: usize,
}

impl TcMap {
    pub fn new(mb_cols: usize, mb_rows: usize) -> Self {
        let (cols4, rows4) = (mb_cols * 4, mb_rows * 4);
        Self {
            luma: vec![0; cols4 * rows4],
            cb: vec![0; (cols4 / 2) * (rows4 / 2)],
            cr: vec![0; (cols4 / 2) * (rows4 / 2)],
            cols4,
        }
    }

    #[inline]
    pub(super) fn luma_set(&mut self, x4: usize, y4: usize, v: u8) {
        self.luma[y4 * self.cols4 + x4] = v;
    }

    /// 亮度 4×4 块自己的非零个数（CABAC 的 `coded_block_flag` 上下文要读邻居的）。
    #[inline]
    pub fn luma_get(&self, x4: usize, y4: usize) -> u8 {
        self.luma[y4 * self.cols4 + x4]
    }

    /// 亮度 4×4 块 `(x4, y4)` 的 `nC`：左邻与上邻都**只在画面内**才算可用。
    pub fn luma_nc(&self, x4: usize, y4: usize) -> i32 {
        let a = (x4 > 0).then(|| self.luma[y4 * self.cols4 + x4 - 1] as i32);
        let b = (y4 > 0).then(|| self.luma[(y4 - 1) * self.cols4 + x4] as i32);
        combine(a, b)
    }

    #[inline]
    fn chroma_set(v: &mut [u8], cols: usize, x4: usize, y4: usize, n: u8) {
        v[y4 * cols + x4] = n;
    }

    /// 色度 4×4 块自己的非零个数。
    #[inline]
    pub fn chroma_get(&self, plane: usize, x4: usize, y4: usize) -> u8 {
        let (v, cols) = if plane == 0 {
            (&self.cb, self.cols4 / 2)
        } else {
            (&self.cr, self.cols4 / 2)
        };
        v[y4 * cols + x4]
    }

    /// 色度 4×4 块的非零个数写回（平面 0 = Cb、1 = Cr）。
    pub fn chroma_put(&mut self, plane: usize, x4: usize, y4: usize, n: u8) {
        let cols = self.cols4 / 2;
        if plane == 0 {
            Self::chroma_set(&mut self.cb, cols, x4, y4, n);
        } else {
            Self::chroma_set(&mut self.cr, cols, x4, y4, n);
        }
    }

    fn chroma_nc(v: &[u8], cols: usize, x4: usize, y4: usize) -> i32 {
        let a = (x4 > 0).then(|| v[y4 * cols + x4 - 1] as i32);
        let b = (y4 > 0).then(|| v[(y4 - 1) * cols + x4] as i32);
        combine(a, b)
    }

    pub fn cb_nc(&self, x4: usize, y4: usize) -> i32 {
        Self::chroma_nc(&self.cb, self.cols4 / 2, x4, y4)
    }

    pub fn cr_nc(&self, x4: usize, y4: usize) -> i32 {
        Self::chroma_nc(&self.cr, self.cols4 / 2, x4, y4)
    }
}

/// §9.2.1 第 7 步。
fn combine(a: Option<i32>, b: Option<i32>) -> i32 {
    match (a, b) {
        (Some(a), Some(b)) => (a + b + 1) >> 1,
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => 0,
    }
}

/// 一张图的宏块级产物。
pub struct PictureInfo {
    pub mb_cols: usize,
    pub mb_rows: usize,
    pub mb: Vec<MbInfo>,
    pub coeffs: Vec<MbCoeffs>,
    pub tc: TcMap,
    /// 每个 4×4 亮度块的帧间信息（L0）。`ref_idx < 0` = 不可用（帧内宏块、
    /// 或还没解到的邻居）。运动矢量预测（§8.4.1.3）与去块滤波的 `bS` 都读它。
    mv_l0: Vec<MvInfo>,
    /// 每个 4×4 亮度块的 L1 运动信息（只用于 B 切片；`ref_idx < 0` = 不用）
    mv_l1: Vec<MvInfo>,
    /// 每个 4×4 亮度块的 **|mvd|**（CABAC 的 `mvd` 上下文要用）。
    /// CAVLC 不读它；CABAC 每解一个分区就往这格里按 4×4 铺一份。
    mvd_abs: Vec<[i32; 2]>,
    /// 每个 4×4 亮度块属于 L1 的 `|mvd|`（CABAC B 切片用；与 L0 分开存）
    mvd_abs_l1: Vec<[i32; 2]>,
    /// 每个 4×4 亮度块是不是 B direct 子块（CABAC 的 ref_idx 上下文要排除）。
    direct: Vec<bool>,
    /// 哪些宏块已经解过（CABAC 的"邻居可用性"与 `nC` 都靠它）。
    /// 切片可以从图中间开始，所以不能用"地址 < 当前"来判断。
    pub decoded: Vec<bool>,
    mv_cols4: usize,
    /// 诊断用：这张图是解码器解的第几张（与参考解码器对齐时要用）
    pub pic_index: u64,
}

impl PictureInfo {
    pub fn new(mb_cols: usize, mb_rows: usize) -> Self {
        Self {
            mb_cols,
            mb_rows,
            mb: vec![MbInfo::default(); mb_cols * mb_rows],
            coeffs: vec![MbCoeffs::default(); mb_cols * mb_rows],
            tc: TcMap::new(mb_cols, mb_rows),
            mv_l0: vec![MvInfo::default(); mb_cols * 4 * mb_rows * 4],
            mv_l1: vec![MvInfo::default(); mb_cols * 4 * mb_rows * 4],
            mvd_abs: vec![[0; 2]; mb_cols * 4 * mb_rows * 4],
            mvd_abs_l1: vec![[0; 2]; mb_cols * 4 * mb_rows * 4],
            direct: vec![false; mb_cols * 4 * mb_rows * 4],
            decoded: vec![false; mb_cols * mb_rows],
            mv_cols4: mb_cols * 4,
            pic_index: 0,
        }
    }

    /// 取 4×4 亮度块的 `|mvd|`；不可用（画面外 / 没解到）按 0 算 —— §9.3.3.1.1.7
    /// 的 `condTermFlag` 就是"不可用 → 0"。
    pub fn mvd_abs_get(&self, x4: i32, y4: i32, cur_addr: usize) -> [i32; 2] {
        self.mvd_abs_get_list(0, x4, y4, cur_addr)
    }

    /// 指定列表的 4×4 `|mvd|`（0 = L0，1 = L1）。
    pub fn mvd_abs_get_list(&self, list: usize, x4: i32, y4: i32, cur_addr: usize) -> [i32; 2] {
        if x4 < 0 || y4 < 0 || x4 as usize >= self.mv_cols4 {
            return [0; 2];
        }
        let grid = if list == 0 { &self.mvd_abs } else { &self.mvd_abs_l1 };
        let rows = grid.len() / self.mv_cols4;
        if y4 as usize >= rows {
            return [0; 2];
        }
        let mbx = x4 as usize / 4;
        let mby = y4 as usize / 4;
        let mb_addr = mby * self.mb_cols + mbx;
        if !self.decoded[mb_addr] && mb_addr != cur_addr {
            return [0; 2];
        }
        grid[y4 as usize * self.mv_cols4 + x4 as usize]
    }

    pub fn mvd_abs_set(&mut self, x4: usize, y4: usize, v: [i32; 2]) {
        self.mvd_abs_set_list(0, x4, y4, v);
    }

    pub fn mvd_abs_set_list(&mut self, list: usize, x4: usize, y4: usize, v: [i32; 2]) {
        let cols = self.mv_cols4;
        let idx = y4 * cols + x4;
        if list == 0 {
            self.mvd_abs[idx] = v;
        } else {
            self.mvd_abs_l1[idx] = v;
        }
    }

    /// 这个 4×4 块是不是当前图里某个宏块的 direct 子块（画面外/未解码按 false）。
    pub fn direct_get(&self, x4: i32, y4: i32) -> bool {
        if x4 < 0 || y4 < 0 || x4 as usize >= self.mv_cols4 {
            return false;
        }
        let rows = self.direct.len() / self.mv_cols4;
        if y4 as usize >= rows {
            return false;
        }
        self.direct[y4 as usize * self.mv_cols4 + x4 as usize]
    }

    pub(super) fn direct_set(&mut self, x4: usize, y4: usize, v: bool) {
        let cols = self.mv_cols4;
        self.direct[y4 * cols + x4] = v;
    }

    /// 清掉当前宏块整块的 direct 标记（开始解新宏块时调用）。
    pub(super) fn clear_direct_mb(&mut self, x4_0: usize, y4_0: usize) {
        for dy in 0..4 {
            for dx in 0..4 {
                self.direct_set(x4_0 + dx, y4_0 + dy, false);
            }
        }
    }

    /// 取 4×4 网格上的 L0 MV 信息；画面外返回 `None`（= 不可用）。
    #[inline]
    pub fn mv_get(&self, x4: i32, y4: i32) -> Option<MvInfo> {
        self.mv_get_list(0, x4, y4)
    }

    /// 取指定列表（0 = L0，1 = L1）4×4 网格上的 MV 信息。
    #[inline]
    pub fn mv_get_list(&self, list: usize, x4: i32, y4: i32) -> Option<MvInfo> {
        if x4 < 0 || y4 < 0 || x4 as usize >= self.mv_cols4 || y4 as usize >= self.mv_l0.len() / self.mv_cols4 {
            return None;
        }
        let idx = y4 as usize * self.mv_cols4 + x4 as usize;
        let m = if list == 0 { self.mv_l0[idx] } else { self.mv_l1[idx] };
        // `-1` = 真的没有（画面外/还没解到）；`-2` = 有宏块但它是帧内的（要走
        // 不同的推导分支），所以不能一律按"没有"处理
        (m.ref_idx != -1).then_some(m)
    }

    /// 预测运动矢量 / direct 用的邻居读取：**块存在就返回 `Some`**，即使该列表
    /// 没有运动（`ref_idx == -1` 也照样作为邻居参与预测，MV 按 0 算）。
    /// 只有画面外、还没解到的宏块、或不属于当前/已解宏块才返回 `None`
    /// （= 规范里的 neighbour 不可用）。`cur_addr` 是正在解的这个宏块的地址。
    pub fn mv_neighbor_list(
        &self,
        list: usize,
        x4: i32,
        y4: i32,
        cur_addr: usize,
    ) -> Option<MvInfo> {
        if x4 < 0 || y4 < 0 || x4 as usize >= self.mv_cols4 {
            return None;
        }
        let rows = self.mv_l0.len() / self.mv_cols4;
        if y4 as usize >= rows {
            return None;
        }
        let mbx = x4 as usize / 4;
        let mby = y4 as usize / 4;
        let mb_addr = mby * self.mb_cols + mbx;
        if !self.decoded[mb_addr] && mb_addr != cur_addr {
            return None;
        }
        let idx = y4 as usize * self.mv_cols4 + x4 as usize;
        let m = if list == 0 { self.mv_l0[idx] } else { self.mv_l1[idx] };
        Some(if m.ref_idx == -1 { MvInfo::default() } else { m })
    }
    #[inline]
    pub(super) fn mv_set(&mut self, x4: usize, y4: usize, v: MvInfo) {
        self.mv_set_list(0, x4, y4, v);
    }

    #[inline]
    pub(super) fn mv_set_list(&mut self, list: usize, x4: usize, y4: usize, v: MvInfo) {
        let cols = self.mv_cols4;
        let idx = y4 * cols + x4;
        if list == 0 {
            self.mv_l0[idx] = v;
        } else {
            self.mv_l1[idx] = v;
        }
    }

    /// 把当前图的运动信息（参考帧管理用，B 切片 direct 要读同位帧）拷一份快照。
    pub fn motion_snapshot(&self) -> MotionSnapshot {
        MotionSnapshot {
            cols4: self.mv_cols4,
            rows4: self.mv_l0.len() / self.mv_cols4,
            mv_l0: self.mv_l0.clone(),
            mv_l1: self.mv_l1.clone(),
            mb_cols: self.mb_cols,
            mb_intra: self.mb.iter().map(|m| m.is_intra()).collect(),
            ref_ids_l0: Vec::new(),
            ref_ids_l1: Vec::new(),
        }
    }

    /// 帧内宏块在运动网格里占位：L0 / L1 都标 `-2`（区分"帧内"与"没有"）。
    pub(super) fn mark_intra_motion(&mut self, x4_0: usize, y4_0: usize) {
        let slot = MvInfo { mv: Mv::ZERO, ref_idx: -2 };
        for dy in 0..4 {
            for dx in 0..4 {
                self.mv_set_list(0, x4_0 + dx, y4_0 + dy, slot);
                self.mv_set_list(1, x4_0 + dx, y4_0 + dy, slot);
                self.direct_set(x4_0 + dx, y4_0 + dy, false);
            }
        }
    }

    #[inline]
    pub(super) fn mb_at(&mut self, addr: usize) -> (&mut MbInfo, &mut MbCoeffs) {
        (&mut self.mb[addr], &mut self.coeffs[addr])
    }
}

/// 解一条 **I 切片**的数据部分，把结果写进 `info`。
///
/// `raw` 是"NAL 头 + 去竞争字节后的负载"，与切片头解析用的是同一条缓冲。
pub fn decode_i_slice(
    header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    raw: &[u8],
    info: &mut PictureInfo,
) -> Result<()> {
    if !header.is_i() {
        return Err(MediaError::Unsupported(format!(
            "宏块层现在只接了 I 切片（这条是 slice_type = {}），P/B 见 h264/mod.rs 抬头那张表",
            header.slice_type
        )));
    }
    if pps.entropy_coding_mode_flag {
        return Err(MediaError::Unsupported(
            "这条流用的是 CABAC（entropy_coding_mode_flag = 1），自研软解还没接 —— 见 h264/mod.rs 抬头那张表"
                .into(),
        ));
    }
    let mut c = Cavlc::new(raw, header.slice_data_bit_offset)?;
    let total_mb = info.mb_cols * info.mb_rows;
    let mut addr = header.first_mb_in_slice as usize;
    if addr >= total_mb {
        return Err(MediaError::Bitstream(format!(
            "first_mb_in_slice = {} 超过了这张图的宏块数 {total_mb}",
            header.first_mb_in_slice
        )));
    }
    // §7.3.4：`QPY` 在切片内**累加**（`mb_qp_delta` 是相对上一个宏块的增量）
    let mut qp_y = 26 + pps.pic_init_qp_minus26 + header.slice_qp_delta;
    if trace_mb() {
        eprintln!("I 切片起点 first_mb={} 共 {total_mb} 个宏块", header.first_mb_in_slice);
    }
    let mut mb_count = 0usize;
    loop {
        qp_y = macroblock_layer(&mut c, sps, pps, info, addr, qp_y)
            .map_err(|e| MediaError::Bitstream(format!("I 切片(MB {addr}): {e}")))?;
        info.decoded[addr] = true;
        mb_count += 1;
        if !c.more_rbsp_data() {
            break;
        }
        addr += 1;
        if addr >= total_mb {
            return Err(MediaError::Bitstream(format!(
                "宏块还没解完就到了图末尾（已解 {addr} 个，图里只有 {total_mb} 个）—— 多半是语法错位"
            )));
        }
    }
    c.check_rbsp_trailing()
        .map_err(|e| MediaError::Bitstream(format!("I 切片（first_mb={}）：{e}", header.first_mb_in_slice)))?;
    Ok(())
}

/// 解一条 **P 切片**的数据部分（CAVLC）。
///
/// 与 [`decode_i_slice`] 同一套骨架，差别只在"每个宏块之前先读 `mb_skip_run`"、
/// 以及 `mb_type` 的表从 7-11 换成 7-13。
pub fn decode_p_slice(
    header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    raw: &[u8],
    info: &mut PictureInfo,
) -> Result<()> {
    if !header.is_p() {
        return Err(MediaError::Unsupported(format!(
            "decode_p_slice 只接 P 切片（这条是 slice_type = {}）",
            header.slice_type
        )));
    }
    if pps.entropy_coding_mode_flag {
        return Err(MediaError::Unsupported(
            "这条流用的是 CABAC（entropy_coding_mode_flag = 1），自研软解还没接".into(),
        ));
    }
    let mut c = Cavlc::new(raw, header.slice_data_bit_offset)?;
    let total_mb = info.mb_cols * info.mb_rows;
    let mut addr = header.first_mb_in_slice as usize;
    if addr >= total_mb {
        return Err(MediaError::Bitstream(format!(
            "first_mb_in_slice = {} 超过了这张图的宏块数 {total_mb}",
            header.first_mb_in_slice
        )));
    }
    let mut qp_y = 26 + pps.pic_init_qp_minus26 + header.slice_qp_delta;
    if trace_mb() {
        eprintln!("P 切片起点 first_mb={} 共 {total_mb} 个宏块", header.first_mb_in_slice);
    }
    loop {
        // 图里的宏块解完了就收工：不能回头再读一个 `mb_skip_run` ——
        // `rbsp_trailing_bits` 里那几位会被当成语法读进来，症状是
        // "多读了 1 位"（踩过：末宏块之后多解一个 skip_run）
        if addr >= total_mb {
            break;
        }
        // §7.3.4：P/B 切片里**每个宏块之前**都有一个 `mb_skip_run`
        let skip_run = c.ue()? as usize;
        if trace_mb() {
            eprintln!("  mb_skip_run={skip_run} @addr={addr} 位={}", c.position_bits());
        }
        for _ in 0..skip_run {
            if addr >= total_mb {
                return Err(MediaError::Bitstream(format!(
                    "mb_skip_run 越过了图末尾（addr = {addr}，图里只有 {total_mb} 个宏块）"
                )));
            }
            skip_macroblock(info, addr, qp_y);
            addr += 1;
        }
        if !c.more_rbsp_data() {
            break;
        }
        if addr >= total_mb {
            return Err(MediaError::Bitstream(format!(
                "宏块还没解完就到了图末尾（已解 {addr} 个，图里只有 {total_mb} 个）—— 多半是语法错位"
            )));
        }
        qp_y = macroblock_layer_p(&mut c, header, sps, pps, info, addr, qp_y)
            .map_err(|e| MediaError::Bitstream(format!("P 切片(MB {addr}): {e}")))?;
        info.decoded[addr] = true;
        addr += 1;
    }
    if trace_mb() {
        eprintln!(
            "P 切片解完：first_mb={} 到 addr={addr}（图共 {total_mb} 个宏块），位位置 {}",
            header.first_mb_in_slice,
            c.position_bits()
        );
    }
    c.check_rbsp_trailing()
        .map_err(|e| MediaError::Bitstream(format!("P 切片（first_mb={}）：{e}", header.first_mb_in_slice)))?;
    Ok(())
}

/// 一个**被跳过**的宏块（`mb_skip_run` 里的那些）。
///
/// 跳过的宏块等价于 `P_L0_16x16` + `ref_idx = 0` + **残差全零**，
/// 运动矢量取预测值（§8.4.1.1）。
pub(super) fn skip_macroblock(info: &mut PictureInfo, addr: usize, qp_y: i32) {
    let (mbx, mby) = (addr % info.mb_cols, addr / info.mb_cols);
    let mvp = pskip_mv(info, mbx * 4, mby * 4);
    if trace_mb() {
        eprintln!(
            "MB[pic={}] {addr}: 跳过 mv={:?} 左={:?} 上={:?}",
            info.pic_index,
            mvp,
            info.mv_get(mbx as i32 * 4 - 1, mby as i32 * 4).map(|m| (m.mv, m.ref_idx)),
            info.mv_get(mbx as i32 * 4, mby as i32 * 4 - 1).map(|m| (m.mv, m.ref_idx))
        );
    }
    let mut inter = InterMb {
        parts: 1,
        ..InterMb::default()
    };
    let slot = MvInfo {
        mv: mvp,
        ref_idx: 0,
    };
    for row in inter.mv.iter_mut() {
        *row = [slot; 4];
    }
    for dy in 0..4 {
        for dx in 0..4 {
            info.mv_set(mbx * 4 + dx, mby * 4 + dy, slot);
        }
    }
    let mut mb = MbInfo {
        mb_type: 0,
        skipped: true,
        inter: Some(inter),
        qp_y,
        ..MbInfo::default()
    };
    mb.cbp_luma = 0;
    mb.cbp_chroma = 0;
    let (slot_mb, _) = info.mb_at(addr);
    *slot_mb = mb;
    info.decoded[addr] = true;
}

/// **跳过宏块**的运动矢量（§8.4.1.1，与普通分区不是同一条规则）。
///
/// 三条硬规则，缺一条就会"整帧缓慢漂"：
///
/// 1. **左或上邻居不可用**（在画面外 / 还没解到）→ 整个宏块 MV = 0；
/// 2. 左或上邻居**存在但是帧内** → 它的 MV 按 0 参与，但**不**触发归零；
/// 3. 左或上邻居 ref=0 且 MV=(0,0) → 直接归零（否则跳过的平坦区会被
///    邻居的 MV 一路带走，画面越拖越偏）。
fn pskip_mv(info: &PictureInfo, x4: usize, y4: usize) -> Mv {
    let (xi, yi) = (x4 as i32, y4 as i32);
    let cur_addr = (y4 / 4) * info.mb_cols + x4 / 4;
    let left = info.mv_neighbor_list(0, xi - 1, yi, cur_addr);
    let top = info.mv_neighbor_list(0, xi, yi - 1, cur_addr);
    let c = info
        .mv_neighbor_list(0, xi + 4, yi - 1, cur_addr)
        .or_else(|| info.mv_neighbor_list(0, xi - 1, yi - 1, cur_addr));
    if left.is_none() || top.is_none() {
        return Mv::ZERO;
    }
    let is_zero_ref = |m: &Option<MvInfo>| {
        m.is_some_and(|v| v.ref_idx == 0 && v.mv == Mv::ZERO)
    };
    if is_zero_ref(&left) || is_zero_ref(&top) {
        return Mv::ZERO;
    }
    inter::predict_mv(0, left, top, c)
}

/// §8.4.1.3 的邻居选择：A（左）、B（上）、C（右上，不可用则退到左上 D）。
///
/// `shape`：0 = 普通（16×16 / 子分区），1 = 16×8 分区，2 = 8×16 分区。
pub(super) fn predict_partition_mv_shape(
    info: &PictureInfo,
    list: usize,
    x4: usize,
    y4: usize,
    w4: usize,
    ref_idx: i8,
    shape: u8,
) -> Mv {
    let (x4, y4) = (x4 as i32, y4 as i32);
    let cur_addr = (y4 as usize / 4) * info.mb_cols + (x4 as usize / 4);
    let a = info.mv_neighbor_list(list, x4 - 1, y4, cur_addr);
    let b = info.mv_neighbor_list(list, x4, y4 - 1, cur_addr);
    let c = info
        .mv_neighbor_list(list, x4 + w4 as i32, y4 - 1, cur_addr)
        .or_else(|| info.mv_neighbor_list(list, x4 - 1, y4 - 1, cur_addr));

    // §8.4.1.3.2：16×8 / 8×16 的分区预测不是直接取中位数，而是先看
    // 方向邻居：16×8 上块看正上方、下块看正左方；8×16 左块看正左方、
    // 右块看上右对角。邻居 ref 与当前一致时直接采用它的 MV，否则才退回
    // pred_motion 的三邻居中位数（含 ref 匹配规则）。
    let match_mv = |m: Option<MvInfo>| -> Option<Mv> {
        m.filter(|v| v.ref_idx == ref_idx).map(|v| v.mv)
    };
    if shape == 2 {
        if x4 % 4 == 0 {
            if let Some(mv) = match_mv(a) {
                return mv;
            }
        } else if let Some(mv) = match_mv(c) {
            return mv;
        }
    } else if shape == 1 {
        if y4 % 4 == 0 {
            if let Some(mv) = match_mv(b) {
                return mv;
            }
        } else if let Some(mv) = match_mv(info.mv_neighbor_list(list, x4 - 1, y4, cur_addr)) {
            return mv;
        }
    }
    inter::predict_mv(ref_idx, a, b, c)
}

/// P 切片的版本（只走 L0；`mb_type` 1/2 就是 16×8 / 8×16）。
pub(super) fn predict_partition_mv(
    info: &PictureInfo,
    x4: usize,
    y4: usize,
    w4: usize,
    ref_idx: i8,
    mb_type: u8,
) -> Mv {
    let shape = if mb_type == 1 || mb_type == 2 { mb_type } else { 0 };
    predict_partition_mv_shape(info, 0, x4, y4, w4, ref_idx, shape)
}

/// B 切片 direct 模式用的 MB 级基准（由邻近的 A/B/C 三个 4×4 块推出）。
#[derive(Debug, Clone, Copy)]
pub(super) struct BDirectBase {
    pub ref0: i8,
    pub mv0: Mv,
    pub ref1: i8,
    pub mv1: Mv,
}

/// §8.4.1.2.1 空间 direct：取 A/B/C 三个邻居各自列表的**最小非负参考索引**，
/// 再按参考索引匹配个数预测该列表的 MV。两个列表都没有可用邻居 ⇒ 都用 ref 0 + 零 MV。
/// 时间 direct 见 [`b_direct_fill_temporal_rect`]。
pub(super) fn b_direct_base(info: &PictureInfo, addr: usize) -> BDirectBase {
    let mbx = addr % info.mb_cols;
    let mby = addr / info.mb_cols;
    let (x4, y4) = ((mbx * 4) as i32, (mby * 4) as i32);
    let mut out = BDirectBase {
        ref0: -1,
        mv0: Mv::ZERO,
        ref1: -1,
        mv1: Mv::ZERO,
    };
    for list in 0..2usize {
        let a = info.mv_neighbor_list(list, x4 - 1, y4, addr);
        let b = info.mv_neighbor_list(list, x4, y4 - 1, addr);
        let c = info
            .mv_neighbor_list(list, x4 + 4, y4 - 1, addr)
            .or_else(|| info.mv_neighbor_list(list, x4 - 1, y4 - 1, addr));
        let min_ref = [a, b, c]
            .iter()
            .filter_map(|m| m.map(|v| v.ref_idx).filter(|&r| r >= 0))
            .min()
            .unwrap_or(-1);
        let (mv, r) = if min_ref >= 0 {
            (inter::predict_mv(min_ref, a, b, c), min_ref)
        } else {
            (Mv::ZERO, -1)
        };
        if list == 0 {
            out.ref0 = r;
            out.mv0 = mv;
        } else {
            out.ref1 = r;
            out.mv1 = mv;
        }
    }
    if out.ref0 < 0 && out.ref1 < 0 {
        out.ref0 = 0;
        out.ref1 = 0;
        out.mv0 = Mv::ZERO;
        out.mv1 = Mv::ZERO;
    }
    out
}

/// direct 的 `colZeroFlag`：同位帧对应块非帧内、且其 L0 参考索引为 0、MV 两个分量
/// 绝对值都 ≤ 1（1/4 样本）。若同位块 L0 未用而 L1 ref=0 同条件，也按 FFmpeg
/// 对 x264 流的兼容口径视为 true。
/// 空间 direct 的 8×8 象限 colZeroFlag：按参考实现（FFmpeg h264_direct）的取样点，
/// 取同位帧该象限的「外角」4×4 块（x8*3, y8*3）。同位帧是 16×16 / 帧内时四个
/// 象限一致；同位帧是 8×16 / 16×8 / 8×8 分区时，各象限可能一边为零一边不为零，
/// 必须逐象限判断（整块只查左上角会把某一边的 MV 错误清零）。
pub(super) fn b_col_zero_quadrant(
    ctx_col: Option<&MotionSnapshot>,
    addr: usize,
    x8: usize,
    y8: usize,
) -> bool {
    b_col_zero(ctx_col, addr, x8 * 3, y8 * 3)
}

pub(super) fn b_col_zero(ctx_col: Option<&MotionSnapshot>, addr: usize, bx4: usize, by4: usize) -> bool {
    let Some(snap) = ctx_col else { return false };
    let mb_cols = snap.mb_cols;
    if *snap.mb_intra.get(addr).unwrap_or(&false) {
        return false;
    }
    let mbx = addr % mb_cols;
    let mby = addr / mb_cols;
    let x4 = (mbx * 4 + bx4) as i32;
    let y4 = (mby * 4 + by4) as i32;
    let small = |m: MvInfo| m.mv.x.abs() <= 1 && m.mv.y.abs() <= 1;
    let m0 = snap.get(0, x4, y4).unwrap_or_default();
    if m0.ref_idx == 0 && small(m0) {
        return true;
    }
    if m0.ref_idx < 0 {
        let m1 = snap.get(1, x4, y4).unwrap_or_default();
        return m1.ref_idx == 0 && small(m1);
    }
    false
}

/// 当前 RefPicList0 中一帧的描述（时间 direct 缩放 / 映射用）。
#[derive(Debug, Clone, Copy)]
pub struct DirectRef {
    pub frame_num: u32,
    pub poc: i32,
    pub long_term_frame_idx: Option<u32>,
}

/// 当前 B 切片 direct 推导的上下文（空间 / 时间两种模式共用入口）。
pub struct DirectCtx<'a> {
    /// 同位帧（RefPicList1[0]）的运动快照
    pub col: Option<&'a MotionSnapshot>,
    /// `direct_spatial_mv_pred_flag`：true = 空间 direct，false = 时间 direct
    pub spatial: bool,
    pub cur_poc: i32,
    /// RefPicList1[0] 的 POC（时间 direct 的 ColPic）
    pub col_poc: i32,
    /// 当前 RefPicList0（按 active 列表顺序，含补齐的重复项）
    pub l0_refs: &'a [DirectRef],
}

/// §8.4.1.2.2 时间 direct 的距离缩放因子（与 FFmpeg `get_scale_factor` 同口径）。
fn temporal_scale(direct: &DirectCtx, ref0: usize) -> i64 {
    let Some(r) = direct.l0_refs.get(ref0) else {
        return 256;
    };
    let td = (direct.col_poc as i64 - r.poc as i64).clamp(-128, 127);
    if td == 0 || r.long_term_frame_idx.is_some() {
        return 256;
    }
    let tb = (direct.cur_poc as i64 - r.poc as i64).clamp(-128, 127);
    let tx = (16384 + (td.abs() >> 1)) / td;
    ((tb * tx + 32) >> 6).clamp(-1024, 1023)
}

/// 把同位帧的参考索引按「frame_num / 长期索引」映射到当前 RefPicList0 下标。
/// 找不到时按参考实现口径回退到 0。
fn map_col_ref_to_l0(direct: &DirectCtx, id: RefId) -> usize {
    direct
        .l0_refs
        .iter()
        .position(|r| match (id.long_term_frame_idx, r.long_term_frame_idx) {
            (Some(a), Some(b)) => a == b,
            (None, None) => r.frame_num == id.frame_num,
            _ => false,
        })
        .unwrap_or(0)
}

/// 从同位帧 x4/y4 处的 4×4 块推导时间 direct 的 (ref0, mv0, ref1, mv1)。
fn temporal_direct_block(direct: &DirectCtx, snap: &MotionSnapshot, x4: i32, y4: i32) -> BDirectBase {
    let zero = BDirectBase {
        ref0: 0,
        mv0: Mv::ZERO,
        ref1: 0,
        mv1: Mv::ZERO,
    };
    let m0 = snap.raw(0, x4, y4);
    let m1 = snap.raw(1, x4, y4);
    // 帧内宏块在网格里两列表都标 -2；确认一下宏块级标记，防脏数据
    let intra = m0.ref_idx == -2
        || m1.ref_idx == -2
        || snap
            .mb_intra
            .get((y4 as usize / 4) * snap.mb_cols + (x4 as usize / 4))
            .copied()
            .unwrap_or(true);
    if intra {
        return zero;
    }
    // 同位块用了 L0 就取 L0，否则取 L1（与 FFmpeg 的 l1ref0 / l1ref1 选择一致）
    let (ids, col_ref, mv_col) = if m0.ref_idx >= 0 {
        (&snap.ref_ids_l0, m0.ref_idx as usize, m0.mv)
    } else if m1.ref_idx >= 0 {
        (&snap.ref_ids_l1, m1.ref_idx as usize, m1.mv)
    } else {
        return zero;
    };
    let id = ids.get(col_ref).copied().unwrap_or_default();
    let ref0 = map_col_ref_to_l0(direct, id);
    let scale = temporal_scale(direct, ref0);
    let mv0 = Mv::new(
        ((scale * mv_col.x as i64 + 128) >> 8) as i32,
        ((scale * mv_col.y as i64 + 128) >> 8) as i32,
    );
    let mv1 = Mv::new(mv0.x - mv_col.x, mv0.y - mv_col.y);
    BDirectBase {
        ref0: ref0 as i8,
        mv0,
        ref1: 0,
        mv1,
    }
}

/// 时间 direct：把矩形内的 4×4 块逐个按同位帧运动信息推导并写入网格。
#[allow(clippy::too_many_arguments)]
pub(super) fn b_direct_fill_temporal_rect(
    info: &mut PictureInfo,
    addr: usize,
    bx4: usize,
    by4: usize,
    w4: usize,
    h4: usize,
    direct: &DirectCtx,
) {
    let mbx = addr % info.mb_cols;
    let mby = addr / info.mb_cols;
    for dy in 0..h4 {
        for dx in 0..w4 {
            let x4 = (mbx * 4 + bx4 + dx) as i32;
            let y4 = (mby * 4 + by4 + dy) as i32;
            let b = match direct.col {
                Some(snap) => temporal_direct_block(direct, snap, x4, y4),
                None => BDirectBase { ref0: 0, mv0: Mv::ZERO, ref1: 0, mv1: Mv::ZERO },
            };
            info.mv_set_list(0, x4 as usize, y4 as usize, MvInfo { mv: b.mv0, ref_idx: b.ref0 });
            info.mv_set_list(1, x4 as usize, y4 as usize, MvInfo { mv: b.mv1, ref_idx: b.ref1 });
            info.direct_set(x4 as usize, y4 as usize, true);
        }
    }
}

/// 把 direct 基准（含 colZero 归零规则）写进 `info` 的 4×4 MV 网格的一个矩形区域。
#[allow(clippy::too_many_arguments)]
pub(super) fn b_direct_fill_rect(
    info: &mut PictureInfo,
    addr: usize,
    bx4: usize,
    by4: usize,
    w4: usize,
    h4: usize,
    base: BDirectBase,
    col_zero: bool,
) {
    let mbx = addr % info.mb_cols;
    let mby = addr / info.mb_cols;
    let (x4, y4) = (mbx * 4 + bx4, mby * 4 + by4);
    let m0 = if col_zero && base.ref0 == 0 { Mv::ZERO } else { base.mv0 };
    let m1 = if col_zero && base.ref1 == 0 { Mv::ZERO } else { base.mv1 };
    let s0 = if base.ref0 >= 0 { MvInfo { mv: m0, ref_idx: base.ref0 } } else { MvInfo::default() };
    let s1 = if base.ref1 >= 0 { MvInfo { mv: m1, ref_idx: base.ref1 } } else { MvInfo::default() };
    for dy in 0..h4 {
        for dx in 0..w4 {
            info.mv_set_list(0, x4 + dx, y4 + dy, s0);
            info.mv_set_list(1, x4 + dx, y4 + dy, s1);
            info.direct_set(x4 + dx, y4 + dy, true);
        }
    }
}

/// 把 `info` 里当前宏块的 4×4 网格抄成 [`InterMb`]（重建与去块读它）。
pub(super) fn inter_from_grid(info: &PictureInfo, addr: usize, parts: u8) -> InterMb {
    let mut inter = InterMb { parts, ..InterMb::default() };
    let mbx = addr % info.mb_cols;
    let mby = addr / info.mb_cols;
    for dy in 0..4 {
        for dx in 0..4 {
            let (x4, y4) = ((mbx * 4 + dx) as i32, (mby * 4 + dy) as i32);
            inter.mv[dy][dx] = info.mv_get_list(0, x4, y4).unwrap_or_default();
            inter.mv_l1[dy][dx] = info.mv_get_list(1, x4, y4).unwrap_or_default();
        }
    }
    inter
}

/// 整个宏块填 `B_Direct_16x16` 的预测（只写 4×4 网格，不写 `MbInfo`；显式
/// `B_Direct` 宏块后面还要读 cbp / 残差，skip 则由 [`b_direct_macroblock`] 收尾）。
pub(super) fn b_direct_fill_mb(
    info: &mut PictureInfo,
    addr: usize,
    direct: &DirectCtx,
) -> InterMb {
    if direct.spatial {
        let base = b_direct_base(info, addr);
        for q in 0..4usize {
            let (x8, y8) = (q % 2, q / 2);
            let cz = b_col_zero_quadrant(direct.col, addr, x8, y8);
            b_direct_fill_rect(info, addr, x8 * 2, y8 * 2, 2, 2, base, cz);
        }
    } else {
        b_direct_fill_temporal_rect(info, addr, 0, 0, 4, 4, direct);
    }
    inter_from_grid(info, addr, 1)
}

/// 整个宏块都用 `B_Direct_16x16`（B 切片的 skip）。
pub(super) fn b_direct_macroblock(
    info: &mut PictureInfo,
    addr: usize,
    qp_y: i32,
    direct: &DirectCtx,
    skipped: bool,
) {
    let inter = b_direct_fill_mb(info, addr, direct);
    let mb = MbInfo {
        mb_type: 0,
        inter: Some(inter),
        qp_y,
        skipped,
        ..MbInfo::default()
    };
    let (slot, _) = info.mb_at(addr);
    *slot = mb;
}

/// CAVLC 的 `ref_idx`（§7.3.5.1 / 9.1.1）：`num_ref_idx_active == 2` 用的是
/// 截短的 1 bit（0→1、1→0，FFmpeg 写作 `get_bits1() ^ 1`），不是 Exp-Golomb。
fn cavlc_ref_idx(c: &mut Cavlc<'_>, nref: u32) -> Result<i8> {
    if nref <= 1 {
        Ok(0)
    } else if nref == 2 {
        Ok((c.u(1)? ^ 1) as i8)
    } else {
        let v = c.ue()?;
        if v >= nref {
            return Err(MediaError::Bitstream(format!(
                "ref_idx = {v} 越界（只有 {nref} 个参考帧）"
            )));
        }
        Ok(v as i8)
    }
}

/// P 切片的宏块层（表 7-13）；返回这个宏块之后的 `QPY`。
fn macroblock_layer_p(
    c: &mut Cavlc<'_>,
    header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    info: &mut PictureInfo,
    addr: usize,
    qp_y: i32,
) -> Result<i32> {
    let mb_type = c.ue()?;
    // 表 7-13：0..4 是帧间，>= 5 是帧内（编号减 5 后就是表 7-11）
    if mb_type >= 5 {
        return macroblock_intra(c, sps, pps, info, addr, qp_y, mb_type - 5);
    }
    let (mbx, mby) = (addr % info.mb_cols, addr / info.mb_cols);

    // ── 分区表 ────────────────────────────────────────────────────────────
    // `(x, y, w, h, ref_slot)`（宏块内像素）。`P_8x8` 要先读四个 `sub_mb_type` 再展开，
    // ref_idx 按 **8×8 子宏块** 读一次（四个子分区共用），不是按子分区逐个读。
    let mut parts: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    let is_p8x8 = mb_type == 3 || mb_type == 4;
    // P_8x8 只有在四个 sub_mb_type 全是 8×8（st == 0）时才允许 8×8 变换；
    // 其它 P 宏块（16×16 / 16×8 / 8×16）都允许（只要 PPS 开了 8×8 模式）。
    // 非 P_8x8 恒允许；P_8x8 在下面读到任意非 8×8 子类型时置 false。
    let mut allow_t8 = true;
    match mb_type {
        0 => parts.push((0, 0, 16, 16, 0)),
        1 => {
            parts.push((0, 0, 16, 8, 0));
            parts.push((0, 8, 16, 8, 1));
        }
        2 => {
            parts.push((0, 0, 8, 16, 0));
            parts.push((8, 0, 8, 16, 1));
        }
        _ => {
            for q in 0..4usize {
                let st = c.ue()?;
                if st != 0 {
                    allow_t8 = false;
                }
                let (qx, qy) = ((q % 2) * 8, (q / 2) * 8);
                match st {
                    0 => parts.push((qx, qy, 8, 8, q)),
                    // 表 7-14：sub_mb_type 1 = 两个 8×4 上下叠（**不是** 8 宽 16 高）
                    1 => {
                        parts.push((qx, qy, 8, 4, q));
                        parts.push((qx, qy + 4, 8, 4, q));
                    }
                    // 2 = 两个 4×8 左右并排
                    2 => {
                        parts.push((qx, qy, 4, 8, q));
                        parts.push((qx + 4, qy, 4, 8, q));
                    }
                    3 => {
                        for k in 0..4 {
                            parts.push((qx + (k % 2) * 4, qy + (k / 2) * 4, 4, 4, q));
                        }
                    }
                    other => {
                        return Err(MediaError::Unsupported(format!(
                            "P 切片的 sub_mb_type = {other}（4..12 是子宏块帧内预测，还没接）"
                        )))
                    }
                }
            }
        }
    }

    // ── ref_idx 与 mvd ────────────────────────────────────────────────────
    // 顺序按 §7.3.5.1：先把所有 ref_idx 读完（P_8x8 / P_8x8ref0 是四个 8×8
    // 各一个，其它按分区），再逐个分区读 mvd（se, se）。
    let nref = header.num_ref_idx_l0_active;
    let ref_slots = if is_p8x8 { 4 } else { parts.len() };
    let mut refs = vec![0i8; ref_slots];
    if nref > 1 && mb_type != 4 {
        for slot in 0..ref_slots {
            refs[slot] = cavlc_ref_idx(c, nref)?;
        }
    }
    // 先把 ref 铺到 4×4 网格（MV=0），后面同一宏块内/相邻分区的 MVP 才能看到正确的 ref
    for &(px, py, pw, ph, slot) in &parts {
        let (x4, y4) = (mbx * 4 + px / 4, mby * 4 + py / 4);
        let placeholder = MvInfo { mv: Mv::ZERO, ref_idx: refs[slot] };
        for dy in 0..ph / 4 {
            for dx in 0..pw / 4 {
                info.mv_set(x4 + dx, y4 + dy, placeholder);
            }
        }
    }
    let mut inter = InterMb {
        parts: parts.len() as u8,
        ..InterMb::default()
    };
    for &(px, py, pw, ph, slot) in &parts {
        let ref_idx = refs[slot];
        let (x4, y4) = (mbx * 4 + px / 4, mby * 4 + py / 4);
        let mvp = predict_partition_mv(info, x4, y4, pw / 4, ref_idx, mb_type as u8);
        let mvd = Mv::new(c.se()?, c.se()?);
        let mv = Mv::new(mvp.x + mvd.x, mvp.y + mvd.y);
        if trace_mvp() {
            let a = info.mv_get(x4 as i32 - 1, y4 as i32).map(|m| m.mv);
            let bb = info.mv_get(x4 as i32, y4 as i32 - 1).map(|m| m.mv);
            let cc = info
                .mv_get(x4 as i32 + (pw / 4) as i32, y4 as i32 - 1)
                .or_else(|| info.mv_get(x4 as i32 - 1, y4 as i32 - 1))
                .map(|m| m.mv);
            eprintln!(
                "  MVP[pic={}] MB{addr} part=({px},{py},{pw},{ph}) x4={x4} y4={y4} A={a:?} B={bb:?} C={cc:?} mvp={mvp:?} mvd={mvd:?} → {mv:?}",
                info.pic_index
            );
        }
        let s = MvInfo { mv, ref_idx };
        for dy in 0..ph / 4 {
            for dx in 0..pw / 4 {
                info.mv_set(x4 + dx, y4 + dy, s);
                inter.mv[py / 4 + dy][px / 4 + dx] = s;
            }
        }
    }

    // ── 残差 ──────────────────────────────────────────────────────────────
    let mut mb = MbInfo {
        mb_type,
        inter: Some(inter),
        qp_y,
        ..MbInfo::default()
    };
    let code_num = c.ue()? as usize;
    if code_num >= 48 {
        return Err(MediaError::Bitstream(format!(
            "coded_block_pattern 的 codeNum = {code_num} 越界（0..47）"
        )));
    }
    let cbp = CODED_BLOCK_PATTERN_INTER[code_num];
    mb.cbp_luma = (cbp % 16) as u32;
    mb.cbp_chroma = (cbp / 16) as u32;
    // §7.3.5.1：CBP 之后、mb_qp_delta 之前读 transform_size_8x8_flag
    // （CAVLC 只读这一位；残差仍按 4×4 读，重建时才拼成 8×8）。
    if pps.transform_8x8_mode_flag && mb.cbp_luma != 0 && allow_t8 {
        mb.transform_8x8 = c.u(1)? == 1;
    }

    let mut qp_y = qp_y;
    if mb.cbp_luma > 0 || mb.cbp_chroma > 0 {
        qp_y += c.se()?;
        if !(0..=51).contains(&qp_y) {
            return Err(MediaError::Bitstream(format!(
                "这个宏块的 QPY = {qp_y} 越界（0..51）—— 多半是语法错位"
            )));
        }
        mb.qp_y = qp_y;
        residual(c, sps, pps, info, addr, &mb)?;
    }
    if trace_mb() {
        eprintln!(
            "MB {addr}: type={mb_type} 帧间 分区={} cbp=({:x},{}) t8={} qp={qp_y} mv={:?}",
            mb.inter.as_ref().map(|i| i.parts).unwrap_or(0),
            mb.cbp_luma,
            mb.cbp_chroma,
            mb.transform_8x8,
            mb.inter.as_ref().map(|i| i.mv[0][0].mv),
        );
    }
    let (slot_mb, _) = info.mb_at(addr);
    *slot_mb = mb;
    Ok(qp_y)
}

/// §7.3.5 `macroblock_layer()`（**I 切片**）；返回这个宏块之后的 `QPY`。
fn macroblock_layer(
    c: &mut Cavlc<'_>,
    sps: &Sps,
    pps: &Pps,
    info: &mut PictureInfo,
    addr: usize,
    qp_y: i32,
) -> Result<i32> {
    let mb_type = c.ue()?;
    macroblock_intra(c, sps, pps, info, addr, qp_y, mb_type)
}

/// 宏块层里**帧内**那一段（I 切片的全部、P/B 切片里 `mb_type >= 5` 的那些）。
///
/// `mb_type` 用的是**表 7-11 的 I 切片编号**（0..25）。P/B 切片里的帧内宏块
/// 在码流里是 `mb_type - 5`，调用方先减掉再进来 —— 语法体完全一样。
fn macroblock_intra(
    c: &mut Cavlc<'_>,
    sps: &Sps,
    pps: &Pps,
    info: &mut PictureInfo,
    addr: usize,
    mut qp_y: i32,
    mb_type: u32,
) -> Result<i32> {
    let (mbx, mby) = (addr % info.mb_cols, addr / info.mb_cols);
    let (x4_0, y4_0) = (mbx * 4, mby * 4);

    if mb_type > I_PCM {
        return Err(MediaError::Unsupported(format!(
            "I 切片里出现了 mb_type = {mb_type}（表 7-11 只到 25 = I_PCM）"
        )));
    }

    if mb_type == I_PCM {
        // I_PCM：对齐之后**原样** 8 位一读写进画面，没有残差、没有 QP 增量。
        // 去块滤波时它的 QPY 要当 0 用（表 8-16 那一节），所以 `qp_y` 不动、
        // 只用 `is_pcm` 打标。
        c.align_zero_bits()?;
        // `pcm_sample_luma`（256）+ `pcm_sample_chroma`（Cb 64 + Cr 64，4:2:0）
        let mut pcm = Vec::with_capacity(256 + 2 * MB_W_C * MB_H_C);
        for _ in 0..256 + 2 * MB_W_C * MB_H_C {
            pcm.push(c.byte()?);
        }
        let (mb, coeffs) = info.mb_at(addr);
        *mb = MbInfo {
            mb_type,
            intra_pred: IntraPred::Pcm,
            is_pcm: true,
            qp_y,
            ..MbInfo::default()
        };
        *coeffs = MbCoeffs { pcm, ..MbCoeffs::default() };
        // 相邻块看到的"这个块的 TotalCoeff"是 16（§9.2.1 第 6 步）
        for dy in 0..4 {
            for dx in 0..4 {
                info.tc.luma_set(x4_0 + dx, y4_0 + dy, 16);
            }
        }
        let ccols = info.tc.cols4 / 2;
        // ⚠️ 色度网格是按 **4×4 块**数的：一个宏块占 2×2 个色度 4×4 块，
        // 所以起点是 `mbx * 2` —— 写成 `mbx * MB_W_C`（色度**样本**数）会越界。
        for dy in 0..2 {
            for dx in 0..2 {
                TcMap::chroma_set(&mut info.tc.cb, ccols, mbx * 2 + dx, mby * 2 + dy, 16);
                TcMap::chroma_set(&mut info.tc.cr, ccols, mbx * 2 + dx, mby * 2 + dy, 16);
            }
        }
        return Ok(qp_y);
    }

    // ── 预测模式 ────────────────────────────────────────────────────────────
    let mut transform_8x8 = false;
    if pps.transform_8x8_mode_flag && mb_type == I_NXN {
        transform_8x8 = c.u(1)? == 1;
    }
    let parts = i16x16_parts(mb_type);
    let intra_pred = match parts {
        Some(_) => IntraPred::I16x16,
        None if transform_8x8 => IntraPred::NxN8x8,
        None => IntraPred::NxN4x4,
    };

    let mut mb = MbInfo {
        mb_type,
        intra_pred,
        transform_8x8,
        ..MbInfo::default()
    };
    if let Some(p) = parts {
        mb.intra16x16_pred_mode = p.pred_mode;
        mb.cbp_chroma = p.cbp_chroma;
        mb.cbp_luma = p.cbp_luma;
    }

    // mb_pred()：帧内那半（§7.3.5.1）
    match intra_pred {
        IntraPred::NxN4x4 => {
            for i in 0..16 {
                mb.intra4x4_prev[i] = c.u(1)? == 1;
                if !mb.intra4x4_prev[i] {
                    mb.intra4x4_rem[i] = c.u(3)? as u8;
                }
            }
        }
        IntraPred::NxN8x8 => {
            for i in 0..4 {
                mb.intra8x8_prev[i] = c.u(1)? == 1;
                if !mb.intra8x8_prev[i] {
                    mb.intra8x8_rem[i] = c.u(3)? as u8;
                }
            }
        }
        _ => {}
    }
    if sps.chroma_format_idc != 1 {
        return Err(MediaError::Unsupported(
            "色度格式不是 4:2:0，自研软解还没接".into(),
        ));
    }
    // §7.3.5.1：`intra_chroma_pred_mode` 在**三种帧内模式都要读**
    // （包括 `Intra_16x16` —— 漏读会让整个宏块从这一位起错位）
    if intra_pred != IntraPred::Pcm {
        mb.intra_chroma_pred_mode = c.ue()? as u8;
        if mb.intra_chroma_pred_mode > 4 {
            return Err(MediaError::Bitstream(format!(
                "intra_chroma_pred_mode = {} 越界（0..4）",
                mb.intra_chroma_pred_mode
            )));
        }
    }

    // coded_block_pattern：I 切片一律走表 9-4(a) 的"帧内"那一列
    if intra_pred != IntraPred::I16x16 {
        let code_num = c.ue()? as usize;
        if code_num >= 48 {
            return Err(MediaError::Bitstream(format!(
                "coded_block_pattern 的 codeNum = {code_num} 越界（0..47）"
            )));
        }
        // ⚠️ 拆法见式 (7-38)：**低位是亮度、高位是色度**
        // （`Luma = cbp % 16`、`Chroma = cbp / 16`）—— 反过来会让每个宏块的残差
        // 布点整体错位，画面糊成一片但语法照样走得下去。
        let cbp = CODED_BLOCK_PATTERN_INTRA[code_num];
        let _ = CODED_BLOCK_PATTERN_INTER; // 帧间那一列等 P/B 接上再用
        mb.cbp_luma = (cbp % 16) as u32;
        mb.cbp_chroma = (cbp / 16) as u32;
    }

    // mb_qp_delta 与 residual()
    if mb.cbp_luma > 0 || mb.cbp_chroma > 0 || intra_pred == IntraPred::I16x16 {
        qp_y += c.se()?;
        if !(0..=51).contains(&qp_y) {
            return Err(MediaError::Bitstream(format!(
                "这个宏块的 QPY = {qp_y} 越界（0..51）—— 多半是语法错位"
            )));
        }
        mb.qp_y = qp_y;
        residual(c, sps, pps, info, addr, &mb)?;
    } else {
        mb.qp_y = qp_y;
    }

    // `H264_TRACE_MB=1`：逐宏块的语法摘要（排查"哪一类宏块开始不对"最快的一条）
    if trace_mb() {
        let nz = |b: &[i32; 16]| b.iter().filter(|&&v| v != 0).count();
        let c = &info.coeffs[addr];
        let nz_ac: usize = (0..16).map(|i| nz(&c.luma4[i])).sum();
        eprintln!(
            "MB {addr}: type={mb_type} pred={:?} mode16={} chroma={} cbp=({:x},{}) t8={} qp={qp_y} \
             dc_nz={} ac_nz={nz_ac}",
            mb.intra_pred,
            mb.intra16x16_pred_mode,
            mb.intra_chroma_pred_mode,
            mb.cbp_luma,
            mb.cbp_chroma,
            mb.transform_8x8,
            nz(&c.luma_dc),
        );
    }
    // 帧内宏块也要"占住" MV 网格：邻居读到这里要能区分"帧内"与"不可用" ——
    // 跳过宏块的推导里两者待遇完全不同（帧内按 0 参与，不可用直接整体归零）。
    info.mark_intra_motion(x4_0, y4_0);
    let (mb_slot, _) = info.mb_at(addr);
    *mb_slot = mb;
    Ok(qp_y)
}


/// B 切片 `mb_type`（表 7-14）里 `1..=21` 的 (分区形状, 两个分区的预测模式)：
/// 模式 0 = L0、1 = L1、2 = Bi；形状 0 = 16×16、1 = 16×8、2 = 8×16。
pub(super) fn b_mb_type_spec(raw: u32) -> Option<(u8, [u8; 2])> {
    Some(match raw {
        1 => (0, [0, 0]),
        2 => (0, [1, 1]),
        3 => (0, [2, 2]),
        4 => (1, [0, 0]),
        5 => (2, [0, 0]),
        6 => (1, [1, 1]),
        7 => (2, [1, 1]),
        8 => (1, [0, 1]),
        9 => (2, [0, 1]),
        10 => (1, [1, 0]),
        11 => (2, [1, 0]),
        12 => (1, [0, 2]),
        13 => (2, [0, 2]),
        14 => (1, [1, 2]),
        15 => (2, [1, 2]),
        16 => (1, [2, 0]),
        17 => (2, [2, 0]),
        18 => (1, [2, 1]),
        19 => (2, [2, 1]),
        20 => (1, [2, 2]),
        21 => (2, [2, 2]),
        _ => return None,
    })
}

/// B_8x8 的 `sub_mb_type`（表 7-17）：形状列表里每项是 `(dx, dy, w, h, 模式)`。
/// `None` = `B_Direct_8x8`（不走显式 ref/mvd 语法）。
pub(super) fn b_sub_mb_type_parts(st: u32) -> Option<Vec<(usize, usize, usize, usize, u8)>> {
    Some(match st {
        1 => vec![(0, 0, 8, 8, 0)],
        2 => vec![(0, 0, 8, 8, 1)],
        3 => vec![(0, 0, 8, 8, 2)],
        4 => vec![(0, 0, 8, 4, 0), (0, 4, 8, 4, 0)],
        5 => vec![(0, 0, 4, 8, 0), (4, 0, 4, 8, 0)],
        6 => vec![(0, 0, 8, 4, 1), (0, 4, 8, 4, 1)],
        7 => vec![(0, 0, 4, 8, 1), (4, 0, 4, 8, 1)],
        8 => vec![(0, 0, 8, 4, 2), (0, 4, 8, 4, 2)],
        9 => vec![(0, 0, 4, 8, 2), (4, 0, 4, 8, 2)],
        10 => vec![(0, 0, 4, 4, 0), (4, 0, 4, 4, 0), (0, 4, 4, 4, 0), (4, 4, 4, 4, 0)],
        11 => vec![(0, 0, 4, 4, 1), (4, 0, 4, 4, 1), (0, 4, 4, 4, 1), (4, 4, 4, 4, 1)],
        12 => vec![(0, 0, 4, 4, 2), (4, 0, 4, 4, 2), (0, 4, 4, 4, 2), (4, 4, 4, 4, 2)],
        _ => return None,
    })
}

/// 把 B 的 `InterMb` 从 `info` 网格抄好，并检查 cbp / 残差、写回 `MbInfo`。
#[allow(clippy::too_many_arguments)]
fn finish_b_mb(
    c: &mut Cavlc<'_>,
    _header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    info: &mut PictureInfo,
    addr: usize,
    qp_y_in: i32,
    mb_type_raw: u32,
    inter: Option<InterMb>,
    allow_t8: bool,
) -> Result<i32> {
    let mut mb = MbInfo {
        mb_type: mb_type_raw,
        inter,
        qp_y: qp_y_in,
        ..MbInfo::default()
    };
    let code_num = c.ue()? as usize;
    if code_num >= 48 {
        return Err(MediaError::Bitstream(format!(
            "coded_block_pattern 的 codeNum = {code_num} 越界（0..47）"
        )));
    }
    let cbp = CODED_BLOCK_PATTERN_INTER[code_num];
    mb.cbp_luma = (cbp % 16) as u32;
    mb.cbp_chroma = (cbp / 16) as u32;
    if pps.transform_8x8_mode_flag && mb.cbp_luma != 0 && allow_t8 {
        mb.transform_8x8 = c.u(1)? == 1;
    }
    let mut qp_y = qp_y_in;
    if mb.cbp_luma > 0 || mb.cbp_chroma > 0 {
        qp_y += c.se()?;
        if !(0..=51).contains(&qp_y) {
            return Err(MediaError::Bitstream(format!(
                "这个宏块的 QPY = {qp_y} 越界（0..51）—— 多半是语法错位"
            )));
        }
        mb.qp_y = qp_y;
        residual(c, sps, pps, info, addr, &mb)?;
    }
    if trace_mb() {
        eprintln!(
            "MB {addr}: type={mb_type_raw} B帧间 分区={} cbp=({:x},{}) t8={} qp={qp_y}",
            mb.inter.as_ref().map(|i| i.parts).unwrap_or(0),
            mb.cbp_luma,
            mb.cbp_chroma,
            mb.transform_8x8,
        );
    }
    let (slot_mb, _) = info.mb_at(addr);
    *slot_mb = mb;
    Ok(qp_y)
}

/// B 切片的宏块层（表 7-14，CAVLC）。
#[allow(clippy::too_many_arguments)]
fn macroblock_layer_b(
    c: &mut Cavlc<'_>,
    header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    info: &mut PictureInfo,
    addr: usize,
    qp_y: i32,
    direct: &DirectCtx,
) -> Result<i32> {
    let raw = c.ue()?;
    if raw >= 23 {
        return macroblock_intra(c, sps, pps, info, addr, qp_y, raw - 23);
    }
    let (mbx, mby) = (addr % info.mb_cols, addr / info.mb_cols);
    let n0 = header.num_ref_idx_l0_active;
    let n1 = header.num_ref_idx_l1_active;

    // B_Direct_16x16（显式，非 skip）
    if raw == 0 {
        let inter = b_direct_fill_mb(info, addr, direct);
        let t8_ok = sps.direct_8x8_inference_flag;
        return finish_b_mb(c, header, sps, pps, info, addr, qp_y, raw, Some(inter), t8_ok);
    }

    if raw <= 21 {
        let (shape, modes) = b_mb_type_spec(raw).ok_or_else(|| {
            MediaError::Bitstream(format!("B mb_type = {raw} 不在表 7-14 里"))
        })?;
        let parts_xy: [(usize, usize, usize, usize); 2] = if shape == 0 {
            [(0, 0, 4, 4), (0, 0, 0, 0)]
        } else if shape == 1 {
            [(0, 0, 4, 2), (0, 2, 4, 2)]
        } else {
            [(0, 0, 2, 4), (2, 0, 2, 4)]
        };
        let nparts = if shape == 0 { 1 } else { 2 };
        let mut parts = Vec::new();
        for i in 0..nparts {
            let m = modes[i];
            parts.push((parts_xy[i].0, parts_xy[i].1, parts_xy[i].2, parts_xy[i].3, m));
        }
        let uses = |m: u8, list: usize| if list == 0 { m != 1 } else { m != 0 };
        // ref_idx：先整个 L0，再整个 L1（§7.3.5.1）
        let mut refs0 = vec![0i8; nparts];
        let mut refs1 = vec![0i8; nparts];
        for list in 0..2usize {
            let nref = if list == 0 { n0 } else { n1 };
            let refs = if list == 0 { &mut refs0 } else { &mut refs1 };
            for i in 0..nparts {
                if !uses(parts[i].4, list) {
                    continue;
                }
                let r: i8 = if nref > 1 {
                    let v = cavlc_ref_idx(c, nref)?;
                    if v as u32 >= nref {
                        return Err(MediaError::Bitstream(format!(
                            "B 切片的 ref_idx_l{list} = {v} 越界（只有 {nref} 个参考帧）"
                        )));
                    }
                    v
                } else {
                    0
                };
                refs[i] = r;
                // 先铺 ref 占位（MV=0），后面 MVD 循环按分区顺序覆盖
                let (px, py, pw, ph, _) = parts[i];
                let (x4, y4) = (mbx * 4 + px, mby * 4 + py);
                for dy in 0..ph {
                    for dx in 0..pw {
                        info.mv_set_list(list, x4 + dx, y4 + dy, MvInfo { mv: Mv::ZERO, ref_idx: r });
                    }
                }
            }
        }
        // mvd：先 L0 所有分区，再 L1 所有分区
        for list in 0..2usize {
            for i in 0..nparts {
                if !uses(parts[i].4, list) {
                    continue;
                }
                let (px, py, pw, ph, _) = parts[i];
                let (x4, y4) = (mbx * 4 + px, mby * 4 + py);
                let ref_idx = if list == 0 { refs0[i] } else { refs1[i] };
                let mvp = predict_partition_mv_shape(info, list, x4, y4, pw, ref_idx, shape);
                let mvd = Mv::new(c.se()?, c.se()?);
                let mv = Mv::new(mvp.x + mvd.x, mvp.y + mvd.y);
                let slot = MvInfo { mv, ref_idx };
                for dy in 0..ph {
                    for dx in 0..pw {
                        info.mv_set_list(list, x4 + dx, y4 + dy, slot);
                    }
                }
            }
        }
        let inter = inter_from_grid(info, addr, nparts as u8);
        return finish_b_mb(c, header, sps, pps, info, addr, qp_y, raw, Some(inter), true);
    }

    // raw == 22: B_8x8
    if raw != 22 {
        return Err(MediaError::Bitstream(format!("B mb_type = {raw} 不在表 7-14 里")));
    }
    let mut subs: Vec<Option<Vec<(usize, usize, usize, usize, u8)>>> = Vec::with_capacity(4);
    for _ in 0..4 {
        let st = c.ue()?;
        if st == 0 {
            subs.push(None);
        } else {
            let p = b_sub_mb_type_parts(st).ok_or_else(|| {
                MediaError::Bitstream(format!("B 的 sub_mb_type = {st} 不在表 7-17 里"))
            })?;
            subs.push(Some(p));
        }
    }
    let any_direct = subs.iter().any(|s| s.is_none());
    let mut allow_t8 = true;
    if any_direct {
        if direct.spatial {
            // direct 子块的基准用宏块外面的邻居，必须在任何本宏块写入之前算好
            let base = b_direct_base(info, addr);
            for q in 0..4usize {
                if subs[q].is_none() {
                    let (qx, qy) = ((q % 2) * 8, (q / 2) * 8);
                    if sps.direct_8x8_inference_flag {
                        let cz = b_col_zero_quadrant(direct.col, addr, q % 2, q / 2);
                        b_direct_fill_rect(info, addr, qx / 4, qy / 4, 2, 2, base, cz);
                    } else {
                        allow_t8 = false;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let cz = b_col_zero(direct.col, addr, qx / 4 + dx, qy / 4 + dy);
                                b_direct_fill_rect(info, addr, qx / 4 + dx, qy / 4 + dy, 1, 1, base, cz);
                            }
                        }
                    }
                }
            }
        } else {
            for q in 0..4usize {
                if subs[q].is_none() {
                    let (qx, qy) = ((q % 2) * 8, (q / 2) * 8);
                    b_direct_fill_temporal_rect(info, addr, qx / 4, qy / 4, 2, 2, direct);
                }
            }
            if !sps.direct_8x8_inference_flag {
                allow_t8 = false;
            }
        }
    } else if !sps.direct_8x8_inference_flag {
        // 没有 direct 子块时 direct_8x8_inference 不影响 t8
    }
    // 判断是否四个子宏块都是 8×8 形状（决定能不能读 transform_size_8x8_flag）
    for q in 0..4usize {
        match &subs[q] {
            None => {}
            Some(parts) => {
                if parts.len() != 1 || parts[0].2 != 8 || parts[0].3 != 8 {
                    allow_t8 = false;
                }
            }
        }
    }

    // ref_idx 与占位：先 L0 四个子宏块，再 L1 四个子宏块
    let mut refs0 = [0i8; 4];
    let mut refs1 = [0i8; 4];
    for list in 0..2usize {
        let nref = if list == 0 { n0 } else { n1 };
        let refs = if list == 0 { &mut refs0 } else { &mut refs1 };
        for q in 0..4usize {
            let Some(parts) = &subs[q] else { continue }; // direct 子块跳过
            let uses_list = parts.iter().any(|p| if list == 0 { p.4 != 1 } else { p.4 != 0 });
            if !uses_list {
                continue;
            }
            let r: i8 = if nref > 1 {
                let v = cavlc_ref_idx(c, nref)?;
                if v as u32 >= nref {
                    return Err(MediaError::Bitstream(format!(
                        "B_8x8 的 ref_idx_l{list} = {v} 越界（只有 {nref} 个参考帧）"
                    )));
                }
                v
            } else {
                0
            };
            refs[q] = r;
            let (qx, qy) = ((q % 2) * 8, (q / 2) * 8);
            for dy in 0..2 {
                for dx in 0..2 {
                    info.mv_set_list(list, mbx * 4 + qx / 4 + dx, mby * 4 + qy / 4 + dy,
                        MvInfo { mv: Mv::ZERO, ref_idx: r });
                }
            }
        }
    }
    // mvd：先 L0 所有子分区，再 L1 所有子分区
    for list in 0..2usize {
        for q in 0..4usize {
            let Some(parts) = &subs[q] else { continue };
            let uses_list = parts.iter().any(|p| if list == 0 { p.4 != 1 } else { p.4 != 0 });
            if !uses_list {
                continue;
            }
            let ref_idx = if list == 0 { refs0[q] } else { refs1[q] };
            let (qx, qy) = ((q % 2) * 8, (q / 2) * 8);
            for &(dx, dy, pw, ph, m) in parts {
                if !(if list == 0 { m != 1 } else { m != 0 }) {
                    continue;
                }
                let (px, py) = (qx + dx, qy + dy);
                let (x4, y4) = (mbx * 4 + px / 4, mby * 4 + py / 4);
                let mvp = predict_partition_mv_shape(info, list, x4, y4, pw / 4, ref_idx, 0);
                let mvd = Mv::new(c.se()?, c.se()?);
                let mv = Mv::new(mvp.x + mvd.x, mvp.y + mvd.y);
                let slot = MvInfo { mv, ref_idx };
                for yy in 0..ph / 4 {
                    for xx in 0..pw / 4 {
                        info.mv_set_list(list, x4 + xx, y4 + yy, slot);
                    }
                }
            }
        }
    }
    let inter = inter_from_grid(info, addr, 4);
    finish_b_mb(c, header, sps, pps, info, addr, qp_y, raw, Some(inter), allow_t8)
}

/// 解一条 **B 切片**的数据部分（CAVLC）。
pub fn decode_b_slice(
    header: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    raw: &[u8],
    info: &mut PictureInfo,
    direct: &DirectCtx,
) -> Result<()> {
    if !header.is_b() {
        return Err(MediaError::Unsupported(format!(
            "decode_b_slice 只接 B 切片（这条是 slice_type = {}）",
            header.slice_type
        )));
    }
    let mut c = Cavlc::new(raw, header.slice_data_bit_offset)?;
    let total_mb = info.mb_cols * info.mb_rows;
    let mut addr = header.first_mb_in_slice as usize;
    if addr >= total_mb {
        return Err(MediaError::Bitstream(format!(
            "first_mb_in_slice = {} 超过了这张图的宏块数 {total_mb}",
            header.first_mb_in_slice
        )));
    }
    let mut qp_y = 26 + pps.pic_init_qp_minus26 + header.slice_qp_delta;
    if trace_mb() {
        eprintln!("B 切片起点 first_mb={} 共 {total_mb} 个宏块", header.first_mb_in_slice);
    }
    loop {
        if addr >= total_mb {
            break;
        }
        let skip_run = c.ue()? as usize;
        if trace_mb() {
            eprintln!("  mb_skip_run={skip_run} @addr={addr} 位={}", c.position_bits());
        }
        for _ in 0..skip_run {
            if addr >= total_mb {
                return Err(MediaError::Bitstream(format!(
                    "mb_skip_run 越过了图末尾（addr = {addr}，图里只有 {total_mb} 个宏块）"
                )));
            }
            b_direct_macroblock(info, addr, qp_y, direct, true);
            info.decoded[addr] = true;
            addr += 1;
        }
        if !c.more_rbsp_data() {
            break;
        }
        if addr >= total_mb {
            return Err(MediaError::Bitstream(format!(
                "宏块还没解完就到了图末尾（已解 {addr} 个，图里只有 {total_mb} 个）—— 多半是语法错位"
            )));
        }
        qp_y = macroblock_layer_b(&mut c, header, sps, pps, info, addr, qp_y, direct)
            .map_err(|e| MediaError::Bitstream(format!("B 切片(MB {addr}): {e}")))?;
        info.decoded[addr] = true;
        addr += 1;
    }
    if trace_mb() {
        eprintln!(
            "B 切片解完：first_mb={} 到 addr={addr}（图共 {total_mb} 个宏块），位位置 {}",
            header.first_mb_in_slice,
            c.position_bits()
        );
    }
    c.check_rbsp_trailing()
        .map_err(|e| MediaError::Bitstream(format!("B 切片（first_mb={}）：{e}", header.first_mb_in_slice)))?;
    Ok(())
}

/// §7.3.5.3 `residual(0, 15)`。
fn residual(
    c: &mut Cavlc<'_>,
    _sps: &Sps,
    _pps: &Pps,
    info: &mut PictureInfo,
    addr: usize,
    mb: &MbInfo,
) -> Result<()> {
    let mbx = addr % info.mb_cols;
    let mby = addr / info.mb_cols;
    let (x4_0, y4_0) = (mbx * 4, mby * 4);
    let mut coeffs = MbCoeffs::default();

    // ── 亮度 ────────────────────────────────────────────────────────────────
    //
    // ⚠️ 两个**很容易搞反**的地方，都在 §7.3.5.3.1 的这几行里：
    //
    // 1. **`CodedBlockPatternLuma` 是 4 位、一位管一个 8×8 组**
    //    （条件写的是 `& (1 << i8x8)`，不是 `1 << (i8x8*4+i4x4)`）。
    //    按 16 位去测会让"只该有 4 个块有残差"的宏块多解或少解 12 个块。
    // 2. **CAVLC 下即使 `transform_size_8x8_flag == 1`，系数也是按 4 个 4×4 读的**
    //    （条件 `!transform_size_8x8_flag || !entropy_coding_mode_flag` 恒真），
    //    读完再按 `level8x8[i8x8][4*i + i4x4] = level4x4[...][i]` 反交错进 8×8 数组。
    //    只有 CABAC 才走 `maxNumCoeff = 64` 那一支 —— 那一支连 `total_zeros`
    //    的表都只到 `tzVlcIndex = 15`，所以按 64 去读必然撞墙。
    let is_i16 = mb.inter.is_none() && mb.intra_pred == IntraPred::I16x16;
    if is_i16 {
        // `Intra16x16DCLevel`：nC 按 `luma4x4BlkIdx = 0` 的邻居算（NOTE 2）
        let n_c = info.tc.luma_nc(x4_0, y4_0);
        let (blk, _) = c.residual_block(16, n_c)?;
        coeffs.luma_dc = blk;
    }
    for i8x8 in 0..4usize {
        let has_group = mb.cbp_luma & (1 << i8x8) != 0;
        for i4x4 in 0..4usize {
            let idx = i8x8 * 4 + i4x4;
            // ⚠️ luma4x4BlkIdx 是**象限序**（图 6-10），不是行主序；
            // `blk4_xy` 给的是**像素**偏移，而 `x4_0/y4_0` 是 4×4 块单位 —— 要除 4
            let (dx, dy) = super::reconstruct::blk4_xy(idx);
            let bx = x4_0 + dx / 4;
            let by = y4_0 + dy / 4;
            if !has_group {
                info.tc.luma_set(bx, by, 0);
                continue;
            }
            let n_c = info.tc.luma_nc(bx, by);
            if is_i16 {
                // AC：15 个系数，`maxNumCoeff = 15`；DC 在单独那块里
                let (blk, _) = c.residual_block(15, n_c)?;
                coeffs.luma4[idx] = blk;
                info.tc.luma_set(bx, by, total_of(&blk, 15) as u8);
            } else {
                let (blk, _) = c.residual_block(16, n_c)?;
                coeffs.luma4[idx] = blk;
                info.tc.luma_set(bx, by, total_of(&blk, 16) as u8);
                if mb.transform_8x8 {
                    // §7.3.5.3.1 的原文（`residual_luma`）就是这么一行：
                    //
                    // ```text
                    // if( !entropy_coding_mode_flag && transform_size_8x8_flag )
                    //     for( i = 0; i < 16; i++ )
                    //         level8x8[ i8x8 ][ 4 * i + i4x4 ] = level4x4[ i8x8 * 4 + i4x4 ][ i ];
                    // ```
                    //
                    // 也就是**按 `4 * i + i4x4` 直接交错**，不是"把子块摆回空间位置"。
                    // ⚠️ 这条我一度按"zigzag 槽位"重写过（看着更"对"），
                    // 结果 8×8 用例整帧偏 —— 规范怎么写的就怎么抄。
                    for (i, &v) in blk.iter().enumerate() {
                        coeffs.luma8[i8x8][4 * i + i4x4] = v;
                    }
                }
            }
        }
    }

    // ── 色度（4:2:0） ───────────────────────────────────────────────────────
    let ccols = info.tc.cols4 / 2;
    // 色度网格按 4×4 块数：一个宏块 = 2×2 个色度 4×4 块
    let (cx0, cy0) = (mbx * 2, mby * 2);
    // 表 7-15 的口径：`cbp_chroma != 0` ⇒ DC 一定解（值 2 是"DC 可能有"），
    // `& 2` ⇒ AC 解。所以 DC 的条件是 `!= 0`、AC 的条件是 `& 2`。
    let chroma_dc = mb.cbp_chroma != 0;
    let chroma_ac = mb.cbp_chroma & 2 != 0;
    for i_cbcr in 0..2 {
        // ⚠️ 位序是 §7.3.5.3 定的，**不能按分量交替读**：
        //
        // ```text
        // for( iCbCr = 0; iCbCr < 2; iCbCr++ )      ← 两个分量的 DC 先读完
        //     if( (CodedBlockPatternChroma & 3) && startIdx == 0 )
        //         residual_block( ChromaDCLevel[iCbCr], 0, 4*NumC8x8−1, 4*NumC8x8 )
        // for( iCbCr = 0; iCbCr < 2; iCbCr++ )      ← 再读 AC
        //     for( i8x8 ... ) for( i4x4 ... )
        //         if( CodedBlockPatternChroma & 2 )
        //             residual_block( ChromaACLevel[iCbCr][i8x8*4+i4x4], ..., 15 )
        // ```
        //
        // 也就是 **Cb DC → Cr DC → Cb AC×4 → Cr AC×4**。写成
        // 「Cb DC → Cb AC×4 → Cr DC → Cr AC×4」在 `cbp_chroma == 1`（只有 DC）时
        // 恰好一样，所以纯 DC 的用例全过；一旦有 AC（`& 2`）整条流就从这里串开，
        // 症状是 CAVLC 报"run 越界"之类的**看起来像表抄错**的错。
        let dc_nc = -1; // 4:2:0 的色度 DC 固定 nC = −1（§9.2.1）
        let mut dc = [0i32; 4];
        if chroma_dc {
            let (blk, _) = c.residual_block(4, dc_nc)?;
            dc.copy_from_slice(&blk[..4]);
        }
        if i_cbcr == 0 {
            coeffs.cb_dc = dc;
        } else {
            coeffs.cr_dc = dc;
        }
    }

    // 现在才轮到色度 AC —— 同样先 Cb 四块、再 Cr 四块
    for i_cbcr in 0..2 {
        // ⚠️ `NumC8x8 = 4 / (SubWidthC * SubHeightC)`（§7.3.5.3）—— **4:2:0 时是 1**，
        // 也就是色度 AC 这里只循环一圈 `i4x4 = 0..3`（一个 8×8 色度区域正好是四块
        // 4×4）。写成 `i8x8 = 0..4` 会把坐标乘多一倍，直接越界。
        for i4x4 in 0..4usize {
            let bx = cx0 + (i4x4 % 2);
            let by = cy0 + (i4x4 / 2);
            if !chroma_ac {
                TcMap::chroma_set(
                    if i_cbcr == 0 { &mut info.tc.cb } else { &mut info.tc.cr },
                    ccols,
                    bx,
                    by,
                    0,
                );
                continue;
            }
            let n_c = if i_cbcr == 0 {
                info.tc.cb_nc(bx, by)
            } else {
                info.tc.cr_nc(bx, by)
            };
            let (blk, _) = c.residual_block(15, n_c)?;
            if i_cbcr == 0 {
                coeffs.cb4[i4x4] = blk;
                TcMap::chroma_set(&mut info.tc.cb, ccols, bx, by, total_of(&blk, 15) as u8);
            } else {
                coeffs.cr4[i4x4] = blk;
                TcMap::chroma_set(&mut info.tc.cr, ccols, bx, by, total_of(&blk, 15) as u8);
            }
        }
    }

    info.coeffs[addr] = coeffs;
    Ok(())
}

/// `H264_TRACE_MB=1` 时逐宏块打摘要（热路径上每次都读环境变量太贵，缓存一次）。
fn trace_mvp() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("H264_TRACE_MVP").is_ok_and(|v| v != "0"))
}

pub(super) fn trace_mb() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("H264_TRACE_MB").is_ok_and(|v| v != "0"))
}

/// 一个块里非零系数的个数（写回 `nC` 网格用）。
fn total_of(blk: &[i32; 16], len: usize) -> u32 {
    blk[..len].iter().filter(|&&v| v != 0).count() as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h264 as ps_parser;

    /// 拆开夹具：`u32 be avcC 长度 | avcC | u32 be 采样长度 | 采样`。
    ///
    /// 夹具是 [`tools/h264ref/dump_fixture.py`](../../../../tools/h264ref/dump_fixture.py)
    /// 从 libx264 编出来的 mp4 里抠的**真实访问单元** —— 不是手造位流。
    /// 手造位流只能证明"位序自洽"（写测试的和写解析器的是同一份理解，会一起错），
    /// 真实码流才能证伪"规范理解"。
    fn split_fixture(bytes: &[u8]) -> (&[u8], &[u8]) {
        let l = u32::from_be_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let avcc = &bytes[4..4 + l];
        let s0 = 4 + l;
        let s = u32::from_be_bytes(bytes[s0..s0 + 4].try_into().unwrap()) as usize;
        (avcc, &bytes[s0 + 4..s0 + 4 + s])
    }

    /// 把夹具里的 I 切片解到语法层；成功 = **一位不差地读完了整条切片**。
    fn decode_fixture(bytes: &[u8]) -> Result<PictureInfo> {
        let (avcc, sample) = split_fixture(bytes);
        let cfg = ps_parser::Config::parse(avcc)?;
        let mut ps = crate::video::h264::nal::ParamSets::new();
        ps.load_from_avcc(avcc)?;
        let nals = ps_parser::split_avcc_sample(sample, cfg.nal_length_size)?;
        let mut out = None;
        for nal in nals {
            if !ps_parser::is_vcl(crate::video::h264::nal::nal_type(nal)) {
                continue;
            }
            let pps_id = crate::video::h264::nal::read_slice_pps_id(nal)?;
            let pps = ps.pps(pps_id)?.clone();
            let sps = ps.sps(pps.sps_id)?.clone();
            let header = ps_parser::parse_slice_header(nal, &sps, &pps)?;
            header.check_supported()?;
            let raw = crate::video::h264::nal::rbsp_of_nal(nal);
            let mut info =
                PictureInfo::new(sps.coded_width() as usize / 16, sps.coded_height() as usize / 16);
            decode_i_slice(&header, &sps, &pps, &raw, &mut info)?;
            out = Some(info);
        }
        out.ok_or_else(|| MediaError::Bitstream("夹具里没有 VCL 切片".into()))
    }

    /// **这一层最硬的判据**：libx264 用 Baseline（CAVLC）写出来的 IDR 切片，
    /// 从 `slice_header` 到最后一个宏块，读位必须**正好**停在 `rbsp_trailing_bits`。
    ///
    /// 多读一位（语法多解了东西）或少读一位（漏了分支）都对不上，而且
    /// **不需要参考解码器**。`coeff_token` 选错列、`nC` 推导差一格、
    /// `coded_block_pattern` 拆反（式 7-38 的 `% 16` / `/ 16`）、
    /// `NumC8x8` 记成 4 —— 这些都能被它抓出来。
    #[test]
    fn a_real_cavlc_i_slice_consumes_the_bitstream_exactly() {
        let info = decode_fixture(include_bytes!("testdata/i_slice_cavlc.bin"))
            .expect("平场 96×64 的 IDR 切片应当能一位不差地解完");
        assert_eq!(info.mb.len(), 24, "6×4 个宏块");
        assert!(
            info.mb.iter().all(|m| m.mb_type != u32::MAX),
            "24 个宏块都得解到（有一个没解到就说明循环提前停了）"
        );
    }

    /// 同一件事，换一张内容更"难"的流：四个各自平坦的象限 ⇒
    /// 帧内预测方向、`coded_block_pattern` 的取值分布都不一样。
    #[test]
    fn a_real_cavlc_i_slice_with_quadrants_also_consumes_exactly() {
        let info = decode_fixture(include_bytes!("testdata/i_slice_cavlc_quadrants.bin"))
            .expect("四象限 96×64 的 IDR 切片应当能一位不差地解完");
        assert_eq!(info.mb.len(), 24);
        assert!(info.mb.iter().all(|m| m.mb_type != u32::MAX));
    }

    /// **整帧逐样本 == 参考解码器** —— 这一层最外的判据。
    ///
    /// 夹具里同时固化了**同一个访问单元**用 FFmpeg 原生 h264 解码器解出来的
    /// 裸 NV12（见 `tools/h264ref/dump_fixture.py --ref-out`），所以这条测试
    /// 比的是**外部实现**，不是"拿自己的实现跟自己的理解对"。
    ///
    /// 它盖住的范围：切片头 → CAVLC → 宏块层 → 帧内预测（16×16 / 4×4 / 8×8、
    /// 色度四种、参考样本可用性）→ 反扫描 / 反量化 / 反变换（含 `Intra_16x16`
    /// 的 DC Hadamard 与色度 DC 2×2）→ 加残差 → NV12 打包。
    ///
    /// 覆盖范围包含 **§8.7 去块滤波**（参考帧是正常解码的结果）。
    /// ⚠️ `x264-params deblock=0:0` 并不是"关掉去块"，只是"用 QP 推导的默认强度"，
    /// 所以这两个夹具的参考帧里是带去块的。
    fn reconstruct_fixture(bytes: &[u8]) -> Result<Vec<u8>> {
        let (avcc, sample) = split_fixture(bytes);
        let cfg = ps_parser::Config::parse(avcc)?;
        let mut ps = crate::video::h264::nal::ParamSets::new();
        ps.load_from_avcc(avcc)?;
        for nal in ps_parser::split_avcc_sample(sample, cfg.nal_length_size)? {
            if !ps_parser::is_vcl(crate::video::h264::nal::nal_type(nal)) {
                continue;
            }
            let pps_id = crate::video::h264::nal::read_slice_pps_id(nal)?;
            let pps = ps.pps(pps_id)?.clone();
            let sps = ps.sps(pps.sps_id)?.clone();
            let header = ps_parser::parse_slice_header(nal, &sps, &pps)?;
            header.check_supported()?;
            let raw = crate::video::h264::nal::rbsp_of_nal(nal);
            let mut info =
                PictureInfo::new(sps.coded_width() as usize / 16, sps.coded_height() as usize / 16);
            decode_i_slice(&header, &sps, &pps, &raw, &mut info)?;
            let mut frame = crate::video::h264::frame::FrameBuf::for_sps(&sps);
            // I 切片没有参考帧，传空列表即可
            let no_refs: [&crate::video::h264::frame::FrameBuf; 0] = [];
            crate::video::h264::reconstruct::reconstruct_picture(
                &mut frame,
                &mut info,
                &sps,
                &pps,
                &no_refs,
                &no_refs,
                &header,
                &[],
                &[],
                0,
            )?;
            // §8.7：去块在整图重建之后做，参考帧也是**含去块**的
            crate::video::h264::deblock::deblock_picture(&mut frame, &mut info, &pps, &header, &[], &[])?;
            return Ok(frame.to_nv12());
        }
        Err(MediaError::Bitstream("夹具里没有 VCL 切片".into()))
    }

    #[test]
    fn a_real_i_slice_reconstructs_bit_exactly_like_the_reference() {
        for (name, fixture, reference) in [
            (
                "平场 96×64",
                include_bytes!("testdata/i_slice_cavlc.bin") as &[u8],
                include_bytes!("testdata/i_slice_cavlc.nv12") as &[u8],
            ),
            (
                "四象限 96×64",
                include_bytes!("testdata/i_slice_cavlc_quadrants.bin") as &[u8],
                include_bytes!("testdata/i_slice_cavlc_quadrants.nv12") as &[u8],
            ),
        ] {
            let got = reconstruct_fixture(fixture)
                .unwrap_or_else(|e| panic!("{name}：重建失败 {e}"));
            assert_eq!(got.len(), reference.len(), "{name}：NV12 长度");
            if let Some(i) = got.iter().zip(reference).position(|(a, b)| a != b) {
                let (w, h) = (96usize, 64usize);
                let plane = if i < w * h { "Y" } else { "CbCr" };
                panic!(
                    "{name}：{plane} 平面第 {i} 个样本不一致（我们 {} / 参考 {}）\n\
                     共 {} 处不一致",
                    got[i],
                    reference[i],
                    got.iter().zip(reference).filter(|(a, b)| a != b).count()
                );
            }
        }
    }

    /// 表 7-11 的结构：`1 + 模式×4 + 色度 cbp×3 + 亮度 cbp×2`。
    #[test]
    fn i16x16_mb_type_splits_into_three_parts() {
        let p = i16x16_parts(1).unwrap();
        assert_eq!((p.pred_mode, p.cbp_chroma, p.cbp_luma), (0, 0, 0), "I_16x16_0_0_0");
        let p = i16x16_parts(4).unwrap();
        assert_eq!((p.pred_mode, p.cbp_chroma, p.cbp_luma), (3, 0, 0), "I_16x16_3_0_0");
        let p = i16x16_parts(5).unwrap();
        assert_eq!((p.pred_mode, p.cbp_chroma, p.cbp_luma), (0, 1, 0), "I_16x16_0_1_0");
        let p = i16x16_parts(13).unwrap();
        assert_eq!((p.pred_mode, p.cbp_chroma, p.cbp_luma), (0, 0, 15), "I_16x16_0_0_1");
        let p = i16x16_parts(24).unwrap();
        assert_eq!((p.pred_mode, p.cbp_chroma, p.cbp_luma), (3, 2, 15), "I_16x16_3_2_1");
        assert!(i16x16_parts(0).is_none(), "I_NxN 不是 I_16x16");
        assert!(i16x16_parts(25).is_none(), "I_PCM 不是 I_16x16");
    }

    /// §9.2.1 第 7 步的三种合并方式。
    #[test]
    fn nc_combines_neighbours_like_the_spec() {
        assert_eq!(combine(Some(4), Some(6)), 5, "(4+6+1)>>1");
        assert_eq!(combine(Some(4), None), 4);
        assert_eq!(combine(None, Some(6)), 6);
        assert_eq!(combine(None, None), 0);
    }

    /// 可用性就是"在不在画面里"：最左列没有左邻、最上行没有上邻。
    #[test]
    fn tc_map_treats_out_of_picture_as_unavailable() {
        let mut m = TcMap::new(2, 2);
        m.luma_set(0, 0, 7);
        m.luma_set(1, 0, 5);
        m.luma_set(0, 1, 3);
        // (1,1) 的左邻是 (0,1)=3、上邻是 (1,0)=5
        assert_eq!(m.luma_nc(1, 1), (3 + 5 + 1) >> 1);
        // (0,0) 两边都在画面外
        assert_eq!(m.luma_nc(0, 0), 0);
        // (1,0) 只有左邻
        assert_eq!(m.luma_nc(1, 0), 7);
        // (0,1) 只有上邻
        assert_eq!(m.luma_nc(0, 1), 7, "上邻是 (0,0) = 7");
    }

    /// 时间 direct：同位块 MV 按 POC 距离缩放（`mvL0 = scale * mvCol`、
    /// `mvL1 = mvL0 - mvCol`、L1 ref 恒为 0）；同位块帧内 ⇒ 双列表 ref 0 + 零 MV。
    #[test]
    fn temporal_direct_scales_col_mv_and_maps_ref_by_identity() {
        let mut info = PictureInfo::new(1, 1);
        let mut snap = MotionSnapshot {
            cols4: 4,
            rows4: 4,
            mv_l0: vec![MvInfo::default(); 16],
            mv_l1: vec![MvInfo::default(); 16],
            mb_cols: 1,
            mb_intra: vec![false],
            ref_ids_l0: vec![RefId { frame_num: 1, long_term_frame_idx: None }],
            ref_ids_l1: Vec::new(),
        };
        snap.mv_l0[0] = MvInfo { mv: Mv::new(100, -40), ref_idx: 0 };
        let l0_refs = [
            DirectRef { frame_num: 1, poc: 2, long_term_frame_idx: None },
            DirectRef { frame_num: 2, poc: 6, long_term_frame_idx: None },
        ];
        {
            let ctx = DirectCtx {
                col: Some(&snap),
                spatial: false,
                cur_poc: 4,
                col_poc: 6,
                l0_refs: &l0_refs,
            };
            let b = temporal_direct_block(&ctx, &snap, 0, 0);
            assert_eq!((b.ref0, b.ref1), (0, 0), "按 frame_num=1 映射到当前 L0[0]");
            // td = 6-2 = 4, tb = 4-2 = 2 ⇒ tx = 4096, scale = (2*4096+32)>>6 = 128
            assert_eq!(b.mv0, Mv::new((100 * 128 + 128) >> 8, (-40 * 128 + 128) >> 8));
            assert_eq!(b.mv1, Mv::new(b.mv0.x - 100, b.mv0.y + 40));
            assert_eq!(b.mv1, Mv::new(-b.mv0.x, -b.mv0.y), "对称参考距离下双向 MV 互为相反数");
        }

        // 同位块帧内 ⇒ ref 0 + 零 MV
        snap.mv_l0[1] = MvInfo { mv: Mv::ZERO, ref_idx: -2 };
        snap.mv_l1[1] = MvInfo { mv: Mv::ZERO, ref_idx: -2 };
        let ctx = DirectCtx {
            col: Some(&snap),
            spatial: false,
            cur_poc: 4,
            col_poc: 6,
            l0_refs: &l0_refs,
        };
        let intra = temporal_direct_block(&ctx, &snap, 1, 0);
        assert_eq!((intra.ref0, intra.ref1), (0, 0));
        assert_eq!((intra.mv0, intra.mv1), (Mv::ZERO, Mv::ZERO));

        // 填整块时每个 4×4 都写进网格
        b_direct_fill_temporal_rect(&mut info, 0, 0, 0, 4, 4, &ctx);
        assert!(info.direct_get(3, 3));
        assert_eq!(info.mv_get_list(1, 3, 3).unwrap().ref_idx, 0);
    }

    /// 空间 direct 的 colZeroFlag 必须按 8×8 象限分别判断：同位帧是 8×16 分区、
    /// 右半有运动左半没有时，左象限清零（colZero=true）、右象限保留原 MV。
    #[test]
    fn spatial_col_zero_is_checked_per_8x8_quadrant() {
        let mut snap = MotionSnapshot {
            cols4: 4,
            rows4: 4,
            mv_l0: vec![MvInfo { mv: Mv::ZERO, ref_idx: 0 }; 16],
            mv_l1: vec![MvInfo::default(); 16],
            mb_cols: 1,
            mb_intra: vec![false],
            ref_ids_l0: Vec::new(),
            ref_ids_l1: Vec::new(),
        };
        // 右半（x4 = 2,3）是 8×16 分区，有 7 像素的水平运动
        for y in 0..4 {
            for x in 2..4 {
                snap.mv_l0[y * 4 + x] = MvInfo { mv: Mv::new(28, 0), ref_idx: 0 };
            }
        }
        assert!(b_col_zero_quadrant(Some(&snap), 0, 0, 0), "左象限定点为 0,0");
        assert!(!b_col_zero_quadrant(Some(&snap), 0, 1, 0), "右上象限外角 (3,0) 有大 MV");
        assert!(b_col_zero_quadrant(Some(&snap), 0, 0, 1), "左下象限外角 (0,3) 仍为零");
        assert!(!b_col_zero_quadrant(Some(&snap), 0, 1, 1), "右下象限外角 (3,3) 有大 MV");
    }
}
