//! H.265/HEVC 码流解析：**硬解后端共用的参数集 / 参考帧共识层**。
//!
//! 与 [`crate::h264`] 的分工一样：
//!
//! - **VideoToolbox（macOS）**：码流交给系统解析，这里只负责从 `hvcC` 拆出
//!   VPS/SPS/PPS，并把引擎不支持的构造提前说清楚；
//! - **D3D11VA（Windows）/ VA-API（Linux）**：VLD 接口，驱动只做熵解码往后的
//!   部分，SPS/PPS、切片头的 POC / RPS、DPB 参考帧匹配都由这里解析出来，
//!   再翻译成 DXVA / VA-API 的结构体。
//!
//! ## 支持口径
//!
//! **8 位 4:2:0 的逐行帧（Main profile 现实素材的形态）**。HEVC 的 10 位 /
//! 4:2:2 / 4:4:4 需要 P010/P210 等输出面，而引擎对外统一是 8 位 NV12，遇到就
//! 明确报 [`me_core::MediaError::Unsupported`]。范围扩展 / SCC 等扩展语法同样
//! 不猜着解。
//!
//! 规范引用均指 **ITU-T H.265（ISO/IEC 23008-2）**：语法见 7.3、POC 推导见 8.3.1、
//! 参考帧集构造见 8.3.2。

use me_core::bits::{remove_emulation_prevention, BitReader};
use me_core::{MediaError, Result};

// ── NAL 单元类型（7.4.2.2） ──────────────────────────────────────────────────

pub const NAL_VPS: u8 = 32;
pub const NAL_SPS: u8 = 33;
pub const NAL_PPS: u8 = 34;
pub const NAL_AUD: u8 = 35;
pub const NAL_EOS: u8 = 36;
pub const NAL_EOB: u8 = 37;
pub const NAL_FD: u8 = 38;
pub const NAL_SEI_PREFIX: u8 = 39;
pub const NAL_SEI_SUFFIX: u8 = 40;

/// HEVC 的 NAL 头是 2 字节：类型在第一个字节的高 6 位里。
pub fn nal_type(nal: &[u8]) -> Option<u8> {
    nal.first().map(|b| (b >> 1) & 0x3F)
}

/// 时间层号（`nuh_temporal_id_plus1 - 1`）。
pub fn temporal_id(nal: &[u8]) -> u8 {
    nal.get(1).map(|b| (b & 0x07).saturating_sub(1)).unwrap_or(0)
}

/// 这个 NAL 类型是不是带画面数据的 VCL（0..31）。
pub fn is_vcl(t: u8) -> bool {
    t < 32
}

/// 随机访问点（BLA / IDR / CRA）：16..=21。
pub fn is_irap(t: u8) -> bool {
    (16..=21).contains(&t)
}

pub fn is_idr(t: u8) -> bool {
    matches!(t, 19 | 20)
}

pub fn is_bla(t: u8) -> bool {
    matches!(t, 16..=18)
}

/// 当前 NAL 是否属于非参考的 RASL / RADL（不更新 `poc_tid0`）。
fn is_rasl_radl(t: u8) -> bool {
    (6..=9).contains(&t)
}

/// 这个 VCL 类型在语法上是否标为参考帧（`TRAIL_R` 这类奇数类型与 IRAP）。
pub fn nal_is_reference(t: u8) -> bool {
    is_irap(t) || (t < 10 && (t & 1) == 1)
}

/// 一片的 RBSP（去掉 2 字节 NAL 头与防竞争字节）。
fn rbsp_body(nal: &[u8]) -> Result<Vec<u8>> {
    if nal.len() < 2 {
        return Err(MediaError::Bitstream("HEVC 的 NAL 不足 2 字节头".into()));
    }
    Ok(remove_emulation_prevention(&nal[2..]))
}

fn bs(msg: impl Into<String>) -> MediaError {
    MediaError::Bitstream(msg.into())
}

/// `ceil(log2(v))`，`v <= 1` 时为 0（对应语法里的 `Ceil(Log2(n))`）。
fn ceil_log2(v: usize) -> u32 {
    if v <= 1 {
        0
    } else {
        (usize::BITS - (v - 1).leading_zeros()).min(31)
    }
}

// ── 参考帧集（short_term_ref_pic_set） ───────────────────────────────────────

/// 短参考帧集（7.3.7）。`entries[i].0` 是相对当前图的 POC 差（负 = 前向），
/// 顺序与 FFmpeg / 规范一致：负值按**由近到远**排，正值按**由近到远**排。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ShortTermRps {
    pub entries: Vec<(i32, bool)>,
    pub num_negative_pics: u32,
    /// 仅当该 RPS 是"预测自某个 SPS RPS"时记下被预测 RPS 的 delta POC 个数
    /// （DXVA 的 `ucNumDeltaPocsOfRefRpsIdx`）。
    pub rps_idx_num_delta_pocs: u8,
}

impl ShortTermRps {
    pub fn num_delta_pocs(&self) -> usize {
        self.entries.len()
    }
}

/// 解析 `st_ref_pic_set()`（7.3.7）。
///
/// - `read_predict_bit`：语法里是否先出现 `inter_ref_pic_set_prediction_flag`；
///   由调用方按"是不是第一个 SPS RPS / 有没有 SPS RPS"决定。
/// - `prev_sps_rps`：SPS 内预测或切片内 `delta_idx_minus1` 指向的 SPS RPS 列表。
/// - `is_slice`：切片头里的 RPS 允许 `delta_idx_minus1` 显式指回某个 SPS RPS。
fn parse_short_term_rps(
    r: &mut BitReader,
    prev_sps_rps: &[ShortTermRps],
    sps_nb_st_rps: usize,
    is_slice: bool,
    predict_bit: bool,
    sps_index: Option<usize>,
) -> Result<ShortTermRps> {
    let mut rps = ShortTermRps::default();
    let predict = if predict_bit { r.read_bit()? == 1 } else { false };
    if predict {
        let ref_rps: &ShortTermRps = if is_slice {
            let delta_idx = r.read_ue()? + 1;
            if delta_idx as usize > sps_nb_st_rps {
                return Err(bs(format!(
                    "切片 RPS 的 delta_idx_minus1 越界（{delta_idx} > {sps_nb_st_rps}）"
                )));
            }
            &prev_sps_rps[sps_nb_st_rps - delta_idx as usize]
        } else {
            let idx = sps_index.unwrap_or(0);
            if idx == 0 || idx > prev_sps_rps.len() {
                return Err(bs("SPS 的预测 RPS 下标不合法"));
            }
            &prev_sps_rps[idx - 1]
        };
        rps.rps_idx_num_delta_pocs = ref_rps.num_delta_pocs().min(255) as u8;
        let delta_rps_sign = r.read_bit()? == 1;
        let abs_delta_rps = r.read_ue()? as i64 + 1;
        if abs_delta_rps > 32768 {
            return Err(bs(format!("RPS 的 abs_delta_rps_minus1 越界（{abs_delta_rps}）")));
        }
        let delta_rps = if delta_rps_sign {
            -abs_delta_rps
        } else {
            abs_delta_rps
        };
        let mut entries: Vec<(i32, bool)> = Vec::new();
        let ref_len = ref_rps.entries.len();
        for i in 0..=ref_len {
            let used = r.read_bit()? == 1;
            let use_delta = if used { false } else { r.read_bit()? == 1 };
            if used || use_delta {
                let base = if i < ref_len {
                    ref_rps.entries[i].0 as i64
                } else {
                    0
                };
                let delta = delta_rps + base;
                if !(-32768..=32767).contains(&delta) {
                    return Err(bs("预测 RPS 算出的 delta POC 越界"));
                }
                entries.push((delta as i32, used));
            }
            if entries.len() > 32 {
                return Err(bs("预测 RPS 的参考帧数量过多"));
            }
        }
        // 规范 7-47：先按 delta POC 递增排序，再把负值段翻转（由近到远）。
        entries.sort_by_key(|e| e.0);
        let neg = entries.iter().take_while(|e| e.0 < 0).count();
        entries[..neg].reverse();
        rps.num_negative_pics = neg as u32;
        rps.entries = entries;
        return Ok(rps);
    }

    let num_negative = r.read_ue()?;
    let num_positive = r.read_ue()?;
    if num_negative >= 16 || num_positive >= 16 {
        return Err(bs(format!(
            "短参考帧集数量过多（负 {num_negative} / 正 {num_positive}）"
        )));
    }
    let mut entries = Vec::with_capacity((num_negative + num_positive) as usize);
    let mut prev: i64 = 0;
    for _ in 0..num_negative {
        let d = r.read_ue()? as i64 + 1;
        if !(1..=32768).contains(&d) {
            return Err(bs(format!("RPS 的 delta_poc_s0_minus1 越界（{d}）")));
        }
        prev -= d;
        if prev < i32::MIN as i64 {
            return Err(bs("RPS 的负 delta POC 溢出"));
        }
        let used = r.read_bit()? == 1;
        entries.push((prev as i32, used));
    }
    prev = 0;
    for _ in 0..num_positive {
        let d = r.read_ue()? as i64 + 1;
        if !(1..=32768).contains(&d) {
            return Err(bs(format!("RPS 的 delta_poc_s1_minus1 越界（{d}）")));
        }
        prev += d;
        if prev > i32::MAX as i64 {
            return Err(bs("RPS 的正 delta POC 溢出"));
        }
        let used = r.read_bit()? == 1;
        entries.push((prev as i32, used));
    }
    rps.num_negative_pics = num_negative;
    rps.entries = entries;
    Ok(rps)
}

/// 长参考帧（7.3.7 `long_term_ref_pics` / 8.3.2）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LongTermRef {
    /// `poc_msb_present = 1` 时是完整 POC；否则是 `poc_lsb`（匹配时按低位掩码）。
    pub poc: i32,
    pub used: bool,
    pub poc_msb_present: bool,
}

// ── SPS ──────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PcmInfo {
    pub bit_depth_luma_minus1: u8,
    pub bit_depth_chroma_minus1: u8,
    pub log2_min_pcm_cb_size_minus3: u8,
    pub log2_diff_max_min_pcm_cb_size: u8,
    pub loop_filter_disabled: bool,
}

/// 缩放矩阵。`sl[size_id][matrix_id]` 按光栅顺序存（4x4 只用前 16 项），
/// `dc[0]` 是 16x16 的 DC，`dc[1]` 是 32x32 的 DC。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalingList {
    pub sl: [[[u8; 64]; 6]; 4],
    pub dc: [[u8; 6]; 2],
}

const DEFAULT_SCALING_LIST_INTRA: [u8; 64] = [
    16, 16, 16, 16, 17, 18, 21, 24, 16, 16, 16, 16, 17, 19, 22, 25, 16, 16, 17, 18, 20, 22, 25,
    29, 16, 16, 18, 21, 24, 27, 31, 36, 17, 17, 20, 24, 30, 35, 41, 47, 18, 19, 22, 27, 35, 44,
    54, 65, 21, 22, 25, 31, 41, 54, 70, 88, 24, 25, 29, 36, 47, 65, 88, 115,
];
const DEFAULT_SCALING_LIST_INTER: [u8; 64] = [
    16, 16, 16, 16, 17, 18, 20, 24, 16, 16, 16, 17, 18, 20, 24, 25, 16, 16, 17, 18, 20, 24, 25,
    28, 16, 17, 18, 20, 24, 25, 28, 33, 17, 18, 20, 24, 25, 28, 33, 41, 18, 20, 24, 25, 28, 33,
    41, 54, 20, 24, 25, 28, 33, 41, 54, 71, 24, 25, 28, 33, 41, 54, 71, 91,
];

const DIAG_SCAN4_X: [u8; 16] = [0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 1, 2, 3, 2, 3, 3];
const DIAG_SCAN4_Y: [u8; 16] = [0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 3, 2, 3];
const DIAG_SCAN8_X: [u8; 64] = [
    0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 0,
    1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7, 3, 4, 5, 6, 7, 4, 5, 6, 7,
    5, 6, 7, 6, 7, 7,
];
const DIAG_SCAN8_Y: [u8; 64] = [
    0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 4, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0, 6, 5, 4, 3, 2, 1, 0, 7,
    6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 7, 6, 5, 4, 3, 2, 7, 6, 5, 4, 3, 7, 6, 5, 4,
    7, 6, 5, 7, 6, 7,
];

impl Default for ScalingList {
    fn default() -> Self {
        let mut sl = [[[16u8; 64]; 6]; 4];
        for m in 0..6 {
            sl[1][m] = DEFAULT_SCALING_LIST_INTRA;
            sl[2][m] = DEFAULT_SCALING_LIST_INTRA;
            sl[3][m] = DEFAULT_SCALING_LIST_INTRA;
        }
        for m in 3..6 {
            sl[1][m] = DEFAULT_SCALING_LIST_INTER;
            sl[2][m] = DEFAULT_SCALING_LIST_INTER;
            sl[3][m] = DEFAULT_SCALING_LIST_INTER;
        }
        Self { sl, dc: [[16u8; 6], [16u8; 6]] }
    }
}

/// `scaling_list_data()`（7.3.4）：增量系数按对角扫描写入光栅位置。
fn parse_scaling_list_data(
    r: &mut BitReader,
    sl: &mut ScalingList,
    chroma_format_idc: u8,
) -> Result<()> {
    for size_id in 0..4usize {
        let step = if size_id == 3 { 3 } else { 1 };
        let mut matrix_id = 0usize;
        while matrix_id < 6 {
            let pred_mode = r.read_bit()? == 1;
            if !pred_mode {
                let delta = r.read_ue()? as usize;
                if delta != 0 {
                    let delta = delta * step;
                    if matrix_id < delta {
                        return Err(bs(format!(
                            "scaling_list_data 的 delta 越界（matrix {matrix_id} < {delta}）"
                        )));
                    }
                    sl.sl[size_id][matrix_id] = sl.sl[size_id][matrix_id - delta];
                    if size_id > 1 {
                        sl.dc[size_id - 2][matrix_id] =
                            sl.dc[size_id - 2][matrix_id - delta];
                    }
                }
            } else {
                let mut next_coef: i32 = 8;
                let coef_num = if size_id == 0 { 16 } else { 64 };
                if size_id > 1 {
                    let v = r.read_se()?;
                    if !(-7..=247).contains(&v) {
                        return Err(bs(format!("scaling_list_dc_coef 越界（{v}）")));
                    }
                    next_coef = v + 8;
                    sl.dc[size_id - 2][matrix_id] = next_coef as u8;
                }
                for i in 0..coef_num {
                    let pos = if size_id == 0 {
                        4 * DIAG_SCAN4_Y[i] as usize + DIAG_SCAN4_X[i] as usize
                    } else {
                        8 * DIAG_SCAN8_Y[i] as usize + DIAG_SCAN8_X[i] as usize
                    };
                    let delta = r.read_se()?;
                    next_coef = (next_coef + 256 + delta).rem_euclid(256);
                    sl.sl[size_id][matrix_id][pos] = next_coef as u8;
                }
            }
            matrix_id += step;
        }
    }
    if chroma_format_idc == 3 {
        for m in [1usize, 2, 4, 5] {
            sl.sl[3][m] = sl.sl[2][m];
        }
        for m in [1usize, 2, 4, 5] {
            sl.dc[1][m] = sl.dc[0][m];
        }
    }
    Ok(())
}


/// 解析 `profile_tier_level(profilePresentFlag=1, maxNumSubLayersMinus1)` 的通用部分，
/// 返回 `(general_profile_idc, general_level_idc)`。
fn parse_ptl(r: &mut BitReader, max_sub_layers_minus1: u8) -> Result<(u8, u8)> {
    if max_sub_layers_minus1 > 6 {
        return Err(bs(format!("SPS 的 max_sub_layers_minus1 越界（{max_sub_layers_minus1}）")));
    }
    let _profile_space = r.read_bits(2)?;
    let _tier = r.read_bit()?;
    let profile_idc = r.read_bits(5)? as u8;
    // general_profile_compatibility_flags[32]
    let compat_lo = r.read_bits(32)?;
    let _ = compat_lo;
    // general_constraint_indicator_flags[48]（按 profile 分组读取，但总长恒为 48 位）
    r.skip_bits(48)?;
    let level_idc = r.read_bits(8)? as u8;

    let mut sub_profile_present = [false; 8];
    let mut sub_level_present = [false; 8];
    for i in 0..max_sub_layers_minus1 as usize {
        sub_profile_present[i] = r.read_bit()? == 1;
        sub_level_present[i] = r.read_bit()? == 1;
    }
    if max_sub_layers_minus1 > 0 {
        for _ in max_sub_layers_minus1..8 {
            r.skip_bits(2)?;
        }
    }
    for i in 0..max_sub_layers_minus1 as usize {
        if sub_profile_present[i] {
            // profile_space(2)+tier(1)+profile_idc(5)+compat(32)+constraints(48) = 88 位
            r.skip_bits(88)?;
        }
        if sub_level_present[i] {
            r.skip_bits(8)?;
        }
    }
    Ok((profile_idc, level_idc))
}

/// 序列参数集（只保留硬解 VLD 后端与校验需要的字段）。
#[derive(Debug, Clone)]
pub struct Sps {
    pub id: u32,
    pub vps_id: u8,
    pub max_sub_layers: u8,
    pub profile_idc: u8,
    pub level_idc: u8,
    pub chroma_format_idc: u8,
    pub separate_colour_plane: bool,
    /// 编码尺寸（luma 采样数，未减 conformance window）
    pub width: u32,
    pub height: u32,
    pub conf_left: u32,
    pub conf_right: u32,
    pub conf_top: u32,
    pub conf_bottom: u32,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub log2_max_pic_order_cnt_lsb: u8,
    pub max_dec_pic_buffering: u32,
    pub max_num_reorder_pics: u32,
    pub log2_min_cb_size: u32,
    pub log2_ctb_size: u32,
    pub log2_diff_max_min_cb: u32,
    pub log2_min_tb_size: u32,
    pub log2_diff_max_min_tb: u32,
    pub log2_max_trafo_size: u32,
    pub max_transform_hierarchy_depth_inter: u32,
    pub max_transform_hierarchy_depth_intra: u32,
    pub scaling_list_enabled: bool,
    pub scaling_list_data_present: bool,
    pub scaling_list: ScalingList,
    pub amp_enabled: bool,
    pub sao_enabled: bool,
    pub pcm: Option<PcmInfo>,
    pub short_term_rps: Vec<ShortTermRps>,
    pub long_term_ref_pics_present: bool,
    pub num_long_term_ref_pics_sps: u32,
    pub lt_ref_pic_poc_lsb_sps: Vec<u32>,
    pub used_by_curr_pic_lt_sps: u32,
    pub temporal_mvp_enabled: bool,
    pub strong_intra_smoothing: bool,
    /// 减去 conformance window 后的显示宽高
    pub display_width: u32,
    pub display_height: u32,
    /// 裁剪偏移（luma 像素，4:2:0 时 = conformance 偏移 × 2）
    pub crop_left: u32,
    pub crop_top: u32,
    pub min_cb_width: u32,
    pub min_cb_height: u32,
    pub ctb_width: u32,
    pub ctb_height: u32,
}

impl Sps {
    pub fn parse(nal: &[u8]) -> Result<Self> {
        if nal_type(nal) != Some(NAL_SPS) {
            return Err(bs("这不是 HEVC 的 SPS NAL（type 33）"));
        }
        let body = rbsp_body(nal)?;
        let mut r = BitReader::new(&body);
        let vps_id = r.read_bits(4)? as u8;
        let max_sub_layers_minus1 = r.read_bits(3)? as u8;
        let max_sub_layers = max_sub_layers_minus1 + 1;
        let _temporal_id_nesting = r.read_bit()?;
        let (profile_idc, level_idc) = parse_ptl(&mut r, max_sub_layers_minus1)?;
        let id = r.read_ue()?;
        let chroma_format_idc = r.read_ue()? as u8;
        if chroma_format_idc > 3 {
            return Err(bs(format!("SPS 的 chroma_format_idc 非法（{chroma_format_idc}）")));
        }
        let separate_colour_plane = if chroma_format_idc == 3 {
            r.read_bit()? == 1
        } else {
            false
        };
        let width = r.read_ue()?;
        let height = r.read_ue()?;
        let (mut conf_left, mut conf_right, mut conf_top, mut conf_bottom) = (0u32, 0u32, 0u32, 0u32);
        if r.read_bit()? == 1 {
            conf_left = r.read_ue()?;
            conf_right = r.read_ue()?;
            conf_top = r.read_ue()?;
            conf_bottom = r.read_ue()?;
        }
        let bit_depth_luma = r.read_ue()? as u8 + 8;
        let bit_depth_chroma = r.read_ue()? as u8 + 8;
        let log2_max_pic_order_cnt_lsb = r.read_ue()? as u8 + 4;
        if log2_max_pic_order_cnt_lsb > 16 {
            return Err(bs(format!(
                "SPS 的 log2_max_pic_order_cnt_lsb_minus4 越界（{}）",
                log2_max_pic_order_cnt_lsb - 4
            )));
        }

        let sublayer_ordering_info = r.read_bit()? == 1;
        let start = if sublayer_ordering_info { 0 } else { max_sub_layers_minus1 as usize };
        let mut max_dec_pic_buffering = 1u32;
        let mut max_num_reorder_pics = 0u32;
        for _ in start..max_sub_layers as usize {
            let dpb_minus1 = r.read_ue()?;
            max_dec_pic_buffering = dpb_minus1 + 1;
            max_num_reorder_pics = r.read_ue()?;
            let _max_latency_increase_plus1 = r.read_ue()?;
        }
        if max_dec_pic_buffering > 16 {
            return Err(bs(format!(
                "SPS 的 max_dec_pic_buffering_minus1 越界（{}）",
                max_dec_pic_buffering - 1
            )));
        }

        let log2_min_cb_size = r.read_ue()? + 3;
        let log2_diff_max_min_cb = r.read_ue()?;
        let log2_min_tb_size = r.read_ue()? + 2;
        let log2_diff_max_min_tb = r.read_ue()?;
        let log2_max_trafo_size = log2_min_tb_size + log2_diff_max_min_tb;
        let max_transform_hierarchy_depth_inter = r.read_ue()?;
        let max_transform_hierarchy_depth_intra = r.read_ue()?;
        if !(3..=6).contains(&log2_min_cb_size) {
            return Err(bs(format!("SPS 的 log2_min_luma_coding_block_size 越界（{log2_min_cb_size}）")));
        }
        if log2_diff_max_min_cb > 30 {
            return Err(bs("SPS 的 log2_diff_max_min_luma_coding_block_size 越界"));
        }
        if log2_min_tb_size < 2 || log2_min_tb_size >= log2_min_cb_size {
            return Err(bs(format!("SPS 的 log2_min_transform_block_size 非法（{log2_min_tb_size}）")));
        }
        if log2_diff_max_min_tb > 30 {
            return Err(bs("SPS 的 log2_diff_max_min_transform_block_size 越界"));
        }

        let scaling_list_enabled = r.read_bit()? == 1;
        let mut scaling_list = ScalingList::default();
        let mut sps_scaling_list_data_present = false;
        if scaling_list_enabled {
            sps_scaling_list_data_present = r.read_bit()? == 1;
            if sps_scaling_list_data_present {
                parse_scaling_list_data(&mut r, &mut scaling_list, chroma_format_idc)?;
            }
        }
        let amp_enabled = r.read_bit()? == 1;
        let sao_enabled = r.read_bit()? == 1;
        let pcm_enabled = r.read_bit()? == 1;
        let pcm = if pcm_enabled {
            let bit_depth_luma_minus1 = r.read_bits(4)? as u8;
            let bit_depth_chroma_minus1 = r.read_bits(4)? as u8;
            let log2_min_pcm_cb_size_minus3 = r.read_ue()? as u8;
            let log2_diff_max_min_pcm_cb_size = r.read_ue()? as u8;
            let loop_filter_disabled = r.read_bit()? == 1;
            Some(PcmInfo {
                bit_depth_luma_minus1,
                bit_depth_chroma_minus1,
                log2_min_pcm_cb_size_minus3,
                log2_diff_max_min_pcm_cb_size,
                loop_filter_disabled,
            })
        } else {
            None
        };

        let nb_st_rps = r.read_ue()? as usize;
        if nb_st_rps > 64 {
            return Err(bs(format!("SPS 的短参考帧集过多（{nb_st_rps}）")));
        }
        let mut short_term_rps: Vec<ShortTermRps> = Vec::with_capacity(nb_st_rps);
        for i in 0..nb_st_rps {
            let predict_bit = i > 0 && nb_st_rps > 0;
            let rps = parse_short_term_rps(
                &mut r,
                &short_term_rps,
                nb_st_rps,
                false,
                predict_bit,
                Some(i),
            )?;
            short_term_rps.push(rps);
        }

        let long_term_ref_pics_present = r.read_bit()? == 1;
        let mut num_long_term_ref_pics_sps = 0u32;
        let mut lt_ref_pic_poc_lsb_sps = Vec::new();
        let mut used_by_curr_pic_lt_sps = 0u32;
        if long_term_ref_pics_present {
            num_long_term_ref_pics_sps = r.read_ue()?;
            if num_long_term_ref_pics_sps > 32 {
                return Err(bs(format!(
                    "SPS 的长参考帧过多（{num_long_term_ref_pics_sps}）"
                )));
            }
            for i in 0..num_long_term_ref_pics_sps {
                let lsb = r.read_bits(log2_max_pic_order_cnt_lsb as u8)? as u32;
                lt_ref_pic_poc_lsb_sps.push(lsb);
                if r.read_bit()? == 1 && i < 32 {
                    used_by_curr_pic_lt_sps |= 1u32 << i;
                }
            }
        }
        let temporal_mvp_enabled = r.read_bit()? == 1;
        let strong_intra_smoothing = r.read_bit()? == 1;
        // 之后是 VUI / 扩展语法：与硬解参数结构无关，不继续读（也就不会
        // 因为某个可选 VUI 扩展字段而误判整条码流）。
        let _vui_present = r.read_bit()?;

        let log2_ctb_size = log2_min_cb_size + log2_diff_max_min_cb;
        if !(4..=6).contains(&log2_ctb_size) {
            return Err(bs(format!("SPS 的 CTB 尺寸越界（log2={log2_ctb_size}）")));
        }
        if max_transform_hierarchy_depth_inter > log2_ctb_size - log2_min_tb_size
            || max_transform_hierarchy_depth_intra > log2_ctb_size - log2_min_tb_size
        {
            return Err(bs("SPS 的 transform hierarchy 深度越界"));
        }
        if log2_max_trafo_size > log2_ctb_size.min(5) {
            return Err(bs("SPS 的最大变换块尺寸越界"));
        }
        if width == 0 || height == 0 {
            return Err(bs("SPS 的宽高为 0"));
        }
        let cb_mask = (1u32 << log2_min_cb_size) - 1;
        if (width & cb_mask) != 0 || (height & cb_mask) != 0 {
            return Err(bs(format!(
                "SPS 的宽高 {width}x{height} 不是最小编码块（{}）的整数倍",
                1u32 << log2_min_cb_size
            )));
        }
        let ctb_size = 1u32 << log2_ctb_size;
        let ctb_width = (width + ctb_size - 1) / ctb_size;
        let ctb_height = (height + ctb_size - 1) / ctb_size;
        let min_cb_width = width >> log2_min_cb_size;
        let min_cb_height = height >> log2_min_cb_size;
        let (sub_w, sub_h) = if separate_colour_plane {
            (1u32, 1u32)
        } else {
            match chroma_format_idc {
                1 => (2, 2),
                2 => (2, 1),
                _ => (1, 1),
            }
        };
        let display_width = width.saturating_sub((conf_left + conf_right) * sub_w);
        let display_height = height.saturating_sub((conf_top + conf_bottom) * sub_h);
        if conf_left + conf_right >= width / sub_w.max(1)
            || conf_top + conf_bottom >= height / sub_h.max(1)
        {
            return Err(bs(format!(
                "SPS 的 conformance window 裁剪越界（{}x{}，裁剪 {conf_left}/{conf_right}/{conf_top}/{conf_bottom}）",
                width, height
            )));
        }
        let crop_left = conf_left * sub_w;
        let crop_top = conf_top * sub_h;

        Ok(Self {
            id,
            vps_id,
            max_sub_layers,
            profile_idc,
            level_idc,
            chroma_format_idc,
            separate_colour_plane,
            width,
            height,
            conf_left,
            conf_right,
            conf_top,
            conf_bottom,
            bit_depth_luma,
            bit_depth_chroma,
            log2_max_pic_order_cnt_lsb,
            max_dec_pic_buffering,
            max_num_reorder_pics,
            log2_min_cb_size,
            log2_ctb_size,
            log2_diff_max_min_cb,
            log2_min_tb_size,
            log2_diff_max_min_tb,
            log2_max_trafo_size,
            max_transform_hierarchy_depth_inter,
            max_transform_hierarchy_depth_intra,
            scaling_list_enabled,
            scaling_list_data_present: sps_scaling_list_data_present,
            scaling_list,
            amp_enabled,
            sao_enabled,
            pcm,
            short_term_rps,
            long_term_ref_pics_present,
            num_long_term_ref_pics_sps,
            lt_ref_pic_poc_lsb_sps,
            used_by_curr_pic_lt_sps,
            temporal_mvp_enabled,
            strong_intra_smoothing,
            display_width,
            display_height,
            crop_left,
            crop_top,
            min_cb_width,
            min_cb_height,
            ctb_width,
            ctb_height,
        })
    }

    /// 引擎对外只出 8 位 NV12：只接受 8 位 4:2:0 逐行帧。
    pub fn check_supported(&self) -> Result<()> {
        if self.separate_colour_plane || self.chroma_format_idc != 1 {
            return Err(MediaError::Unsupported(format!(
                "HEVC 只支持 4:2:0（当前 chroma_format_idc={}，separate_colour_plane={}）",
                self.chroma_format_idc, self.separate_colour_plane
            )));
        }
        if self.bit_depth_luma != 8 || self.bit_depth_chroma != 8 {
            return Err(MediaError::Unsupported(format!(
                "HEVC 是 {}/{} 位深，而引擎对外的画面格式是 8 位 NV12（高位深要等重建层做转换）",
                self.bit_depth_luma, self.bit_depth_chroma
            )));
        }
        if self.display_width == 0 || self.display_height == 0 {
            return Err(bs("HEVC SPS 的显示宽高为 0"));
        }
        Ok(())
    }

    pub fn max_dec_pic_buffering_minus1(&self) -> u8 {
        self.max_dec_pic_buffering.saturating_sub(1).min(255) as u8
    }
}

// ── PPS ──────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct Pps {
    pub id: u32,
    pub sps_id: u32,
    pub dependent_slice_segments_enabled: bool,
    pub output_flag_present: bool,
    pub num_extra_slice_header_bits: u8,
    pub sign_data_hiding: bool,
    pub cabac_init_present: bool,
    pub num_ref_idx_l0_default_active: u16,
    pub num_ref_idx_l1_default_active: u16,
    pub pic_init_qp_minus26: i8,
    pub constrained_intra_pred: bool,
    pub transform_skip_enabled: bool,
    pub cu_qp_delta_enabled: bool,
    pub diff_cu_qp_delta_depth: u8,
    pub cb_qp_offset: i8,
    pub cr_qp_offset: i8,
    pub chroma_qp_offsets_present: bool,
    pub weighted_pred: bool,
    pub weighted_bipred: bool,
    pub transquant_bypass_enabled: bool,
    pub tiles_enabled: bool,
    pub entropy_coding_sync_enabled: bool,
    pub num_tile_columns: u32,
    pub num_tile_rows: u32,
    pub uniform_spacing: bool,
    pub column_widths: Vec<u32>,
    pub row_heights: Vec<u32>,
    pub loop_filter_across_tiles_enabled: bool,
    pub seq_loop_filter_across_slices_enabled: bool,
    pub deblocking_filter_control_present: bool,
    pub deblocking_filter_override_enabled: bool,
    pub disable_dbf: bool,
    pub beta_offset_div2: i8,
    pub tc_offset_div2: i8,
    pub scaling_list_data_present: bool,
    pub scaling_list: Option<ScalingList>,
    pub lists_modification_present: bool,
    pub log2_parallel_merge_level_minus2: u8,
    pub slice_header_extension_present: bool,
}

impl Pps {
    pub fn parse(nal: &[u8], sps_list: &[Sps]) -> Result<Self> {
        if nal_type(nal) != Some(NAL_PPS) {
            return Err(bs("这不是 HEVC 的 PPS NAL（type 34）"));
        }
        let body = rbsp_body(nal)?;
        let mut r = BitReader::new(&body);
        let id = r.read_ue()?;
        let sps_id = r.read_ue()?;
        let sps = sps_list
            .iter()
            .find(|s| s.id == sps_id)
            .ok_or_else(|| bs(format!("PPS {id} 引用了没见过的 SPS {sps_id}")))?;
        let dependent_slice_segments_enabled = r.read_bit()? == 1;
        let output_flag_present = r.read_bit()? == 1;
        let num_extra_slice_header_bits = r.read_bits(3)? as u8;
        let sign_data_hiding = r.read_bit()? == 1;
        let cabac_init_present = r.read_bit()? == 1;
        let num_ref_idx_l0_default_active = (r.read_ue()? + 1).min(u16::MAX as u32) as u16;
        let num_ref_idx_l1_default_active = (r.read_ue()? + 1).min(u16::MAX as u32) as u16;
        if num_ref_idx_l0_default_active >= 16 || num_ref_idx_l1_default_active >= 16 {
            return Err(bs(format!(
                "PPS 的默认参考帧数过多（{}/{}）",
                num_ref_idx_l0_default_active, num_ref_idx_l1_default_active
            )));
        }
        let pic_init_qp_minus26 = r.read_se()?.clamp(-127, 127) as i8;
        let constrained_intra_pred = r.read_bit()? == 1;
        let transform_skip_enabled = r.read_bit()? == 1;
        let cu_qp_delta_enabled = r.read_bit()? == 1;
        let diff_cu_qp_delta_depth = if cu_qp_delta_enabled {
            let v = r.read_ue()?;
            if v > sps.log2_diff_max_min_cb {
                return Err(bs(format!(
                    "PPS 的 diff_cu_qp_delta_depth 越界（{v} > {}）",
                    sps.log2_diff_max_min_cb
                )));
            }
            v as u8
        } else {
            0
        };
        let cb_qp_offset = r.read_se()?.clamp(-127, 127) as i8;
        let cr_qp_offset = r.read_se()?.clamp(-127, 127) as i8;
        let chroma_qp_offsets_present = r.read_bit()? == 1;
        let weighted_pred = r.read_bit()? == 1;
        let weighted_bipred = r.read_bit()? == 1;
        let transquant_bypass_enabled = r.read_bit()? == 1;
        let tiles_enabled = r.read_bit()? == 1;
        let entropy_coding_sync_enabled = r.read_bit()? == 1;
        let mut num_tile_columns = 1u32;
        let mut num_tile_rows = 1u32;
        let mut uniform_spacing = true;
        let mut column_widths = Vec::new();
        let mut row_heights = Vec::new();
        let mut loop_filter_across_tiles_enabled = true;
        if tiles_enabled {
            num_tile_columns = r.read_ue()? + 1;
            num_tile_rows = r.read_ue()? + 1;
            if num_tile_columns < 1
                || num_tile_columns > sps.ctb_width
                || num_tile_rows < 1
                || num_tile_rows > sps.ctb_height
            {
                return Err(bs(format!(
                    "PPS 的 tile 网格越界（{}x{} / CTB {}x{}）",
                    num_tile_columns, num_tile_rows, sps.ctb_width, sps.ctb_height
                )));
            }
            uniform_spacing = r.read_bit()? == 1;
            column_widths.resize(num_tile_columns as usize, 0);
            row_heights.resize(num_tile_rows as usize, 0);
            if !uniform_spacing {
                let mut sum = 0u32;
                for i in 0..num_tile_columns as usize - 1 {
                    let w = r.read_ue()? + 1;
                    column_widths[i] = w;
                    sum += w;
                }
                if sum >= sps.ctb_width {
                    return Err(bs("PPS 的 tile 列宽总和超过画面宽度"));
                }
                column_widths[num_tile_columns as usize - 1] = sps.ctb_width - sum;
                sum = 0;
                for i in 0..num_tile_rows as usize - 1 {
                    let h = r.read_ue()? + 1;
                    row_heights[i] = h;
                    sum += h;
                }
                if sum >= sps.ctb_height {
                    return Err(bs("PPS 的 tile 行高总和超过画面高度"));
                }
                row_heights[num_tile_rows as usize - 1] = sps.ctb_height - sum;
            }
            loop_filter_across_tiles_enabled = r.read_bit()? == 1;
        }
        let seq_loop_filter_across_slices_enabled = r.read_bit()? == 1;
        let deblocking_filter_control_present = r.read_bit()? == 1;
        let mut deblocking_filter_override_enabled = false;
        let mut disable_dbf = false;
        let mut beta_offset_div2 = 0i8;
        let mut tc_offset_div2 = 0i8;
        if deblocking_filter_control_present {
            deblocking_filter_override_enabled = r.read_bit()? == 1;
            disable_dbf = r.read_bit()? == 1;
            if !disable_dbf {
                let b = r.read_se()?;
                let t = r.read_se()?;
                if !(-6..=6).contains(&b) || !(-6..=6).contains(&t) {
                    return Err(bs(format!("PPS 的去块偏移越界（beta={b}, tc={t}）")));
                }
                beta_offset_div2 = b as i8;
                tc_offset_div2 = t as i8;
            }
        }
        let scaling_list_data_present = r.read_bit()? == 1;
        let scaling_list = if scaling_list_data_present {
            let mut sl = ScalingList::default();
            parse_scaling_list_data(&mut r, &mut sl, sps.chroma_format_idc)?;
            Some(sl)
        } else {
            None
        };
        let lists_modification_present = r.read_bit()? == 1;
        let log2_parallel_merge_level_minus2 = r.read_ue()?;
        if log2_parallel_merge_level_minus2 > sps.log2_ctb_size {
            return Err(bs(format!(
                "PPS 的 log2_parallel_merge_level_minus2 越界（{log2_parallel_merge_level_minus2}）"
            )));
        }
        let slice_header_extension_present = r.read_bit()? == 1;
        let pps_extension_present = r.read_bit()? == 1;
        if pps_extension_present {
            let range_ext = r.read_bit()? == 1;
            let multilayer_ext = r.read_bit()? == 1;
            let ext3d = r.read_bit()? == 1;
            let scc_ext = r.read_bit()? == 1;
            let _ext4 = r.read_bits(4)?;
            if range_ext || multilayer_ext || ext3d || scc_ext {
                return Err(MediaError::Unsupported(
                    "HEVC PPS 用了范围扩展 / 多层 / 3D / SCC 扩展语法，这一版不支持".into(),
                ));
            }
        }
        Ok(Self {
            id,
            sps_id,
            dependent_slice_segments_enabled,
            output_flag_present,
            num_extra_slice_header_bits,
            sign_data_hiding,
            cabac_init_present,
            num_ref_idx_l0_default_active,
            num_ref_idx_l1_default_active,
            pic_init_qp_minus26,
            constrained_intra_pred,
            transform_skip_enabled,
            cu_qp_delta_enabled,
            diff_cu_qp_delta_depth,
            cb_qp_offset,
            cr_qp_offset,
            chroma_qp_offsets_present,
            weighted_pred,
            weighted_bipred,
            transquant_bypass_enabled,
            tiles_enabled,
            entropy_coding_sync_enabled,
            num_tile_columns,
            num_tile_rows,
            uniform_spacing,
            column_widths,
            row_heights,
            loop_filter_across_tiles_enabled,
            seq_loop_filter_across_slices_enabled,
            deblocking_filter_control_present,
            deblocking_filter_override_enabled,
            disable_dbf,
            beta_offset_div2,
            tc_offset_div2,
            scaling_list_data_present,
            scaling_list,
            lists_modification_present,
            log2_parallel_merge_level_minus2: log2_parallel_merge_level_minus2 as u8,
            slice_header_extension_present,
        })
    }

    /// 当前生效的缩放矩阵（PPS 自带优先，否则用 SPS 的）。
    pub fn effective_scaling<'a>(&'a self, sps: &'a Sps) -> &'a ScalingList {
        self.scaling_list.as_ref().unwrap_or(&sps.scaling_list)
    }
}

// ── 切片头 / POC ─────────────────────────────────────────────────────────────

/// 按 8.3.1 计算 POC（只需要 `poc_tid0`、`poc_lsb` 与 NAL 类型）。
fn compute_poc2(log2_max_poc_lsb: u8, poc_tid0: i32, poc_lsb: u32, nal_type: u8) -> i32 {
    let max_poc_lsb = 1i32 << log2_max_poc_lsb;
    let prev_poc_lsb = poc_tid0 % max_poc_lsb;
    let prev_poc_msb = poc_tid0 - prev_poc_lsb;
    let mut poc_msb;
    if (poc_lsb as i32) < prev_poc_lsb && prev_poc_lsb - poc_lsb as i32 >= max_poc_lsb / 2 {
        poc_msb = prev_poc_msb + max_poc_lsb;
    } else if poc_lsb as i32 > prev_poc_lsb && poc_lsb as i32 - prev_poc_lsb > max_poc_lsb / 2 {
        poc_msb = prev_poc_msb - max_poc_lsb;
    } else {
        poc_msb = prev_poc_msb;
    }
    if is_bla(nal_type) {
        poc_msb = 0;
    }
    poc_msb + poc_lsb as i32
}

/// 跨图记录 `pocTid0`（8.3.1：前一个 TemporalId 为 0 的非 RASL/RADL 图的 POC）。
#[derive(Debug, Clone, Default)]
pub struct PocState {
    pub prev_tid0_poc: i32,
}

impl PocState {
    pub fn new() -> Self {
        Self { prev_tid0_poc: 0 }
    }

    pub fn compute(
        &mut self,
        sps: &Sps,
        nal_type: u8,
        temporal_id: u8,
        poc_lsb: u32,
    ) -> i32 {
        let poc = if is_idr(nal_type) {
            0
        } else {
            compute_poc2(sps.log2_max_pic_order_cnt_lsb, self.prev_tid0_poc, poc_lsb, nal_type)
        };
        if temporal_id == 0 && !is_rasl_radl(nal_type) {
            self.prev_tid0_poc = poc;
        }
        poc
    }
}

/// 一个切片段的完整头部解析结果（VA-API VLD 需要的字段都在这里）。
///
/// `first_slice = true` 是图首切片；非首切片（独立切片段）也会被解析，
/// 依赖型切片段（`dependent_slice_segment_flag = 1`）目前明确报 `Unsupported`。
#[derive(Debug, Clone, Default)]
pub struct SliceHeader {
    pub first_slice: bool,
    pub slice_segment_address: u32,
    pub nal_type: u8,
    pub temporal_id: u8,
    pub no_output_of_prior_pics_flag: bool,
    pub pps_id: u32,
    pub slice_type: u8,
    pub pic_output_flag: bool,
    pub poc: i32,
    pub poc_lsb: u32,
    pub short_term_rps: ShortTermRps,
    /// 该图的短 RPS 是切片头里显式携带的（不是引用 SPS 的第 i 个）。
    pub using_slice_rps: bool,
    pub st_rps_ref_delta_pocs: u8,
    /// 切片头里短 RPS 语法占的位数（用于 DXVA 的 `wNumBitsForShortTermRPSInSlice`）。
    pub st_rps_bits: u16,
    pub long_term_rps: Vec<LongTermRef>,
    pub slice_sao_luma: bool,
    pub slice_sao_chroma: bool,
    pub slice_temporal_mvp_enabled: bool,
    /// 解析后的实际激活参考数（P/B 切片；I 切片为 0）。
    pub num_ref_idx_l0_active: u16,
    pub num_ref_idx_l1_active: u16,
    pub rpl_modification_flag: [bool; 2],
    pub list_entry_lx: [[u8; 15]; 2],
    pub mvd_l1_zero: bool,
    pub cabac_init_flag: bool,
    pub collocated_from_l0: bool,
    pub collocated_ref_idx: u8,
    pub luma_log2_weight_denom: u8,
    pub chroma_log2_weight_denom: u8,
    pub luma_weight_l0: [i16; 15],
    pub luma_offset_l0: [i16; 15],
    pub chroma_weight_l0: [[i16; 2]; 15],
    pub chroma_offset_l0: [[i16; 2]; 15],
    pub luma_weight_l1: [i16; 15],
    pub luma_offset_l1: [i16; 15],
    pub chroma_weight_l1: [[i16; 2]; 15],
    pub chroma_offset_l1: [[i16; 2]; 15],
    pub slice_qp_delta: i8,
    pub slice_cb_qp_offset: i8,
    pub slice_cr_qp_offset: i8,
    pub slice_deblocking_filter_disabled: bool,
    pub slice_beta_offset_div2: i8,
    pub slice_tc_offset_div2: i8,
    pub slice_loop_filter_across_slices_enabled: bool,
    pub five_minus_max_num_merge_cand: u8,
    pub num_entry_point_offsets: u16,
    /// 从 NAL 头（含 2 字节 NAL 头、按 RBSP 计）到 `slice_data()` 起点的字节偏移。
    pub slice_data_byte_offset: u32,
}

impl SliceHeader {
    pub fn is_irap(&self) -> bool {
        is_irap(self.nal_type)
    }

    pub fn is_idr(&self) -> bool {
        is_idr(self.nal_type)
    }

    pub fn is_intra_pic(&self) -> bool {
        self.is_irap() || self.slice_type == 2
    }
}

/// 切片是否以 `first_slice_segment_in_pic_flag = 1` 开头（不解析整个头）。
pub fn first_slice_segment_flag(nal: &[u8]) -> Result<bool> {
    let body = rbsp_body(nal)?;
    let mut r = BitReader::new(&body);
    Ok(r.read_bit()? == 1)
}

/// 解析 `long_term_ref_pics`（切片头里紧跟在短 RPS 后面）。
fn parse_long_term_rps(
    r: &mut BitReader,
    sps: &Sps,
    cur_poc: i32,
    poc_lsb: u32,
) -> Result<Vec<LongTermRef>> {
    if !sps.long_term_ref_pics_present {
        return Ok(Vec::new());
    }
    let nb_sps = if sps.num_long_term_ref_pics_sps > 0 {
        r.read_ue()?
    } else {
        0
    };
    let nb_sh = r.read_ue()?;
    if nb_sps > sps.num_long_term_ref_pics_sps || nb_sps + nb_sh > 32 {
        return Err(bs(format!(
            "长参考帧数量非法（sps={nb_sps}，slice={nb_sh}）"
        )));
    }
    let total = (nb_sps + nb_sh) as usize;
    let max_poc_lsb = 1i64 << sps.log2_max_pic_order_cnt_lsb;
    let mut out = Vec::with_capacity(total);
    let mut prev_delta_msb: i64 = 0;
    for i in 0..total {
        let (poc_raw, used) = if i < nb_sps as usize {
            let idx = if sps.num_long_term_ref_pics_sps > 1 {
                let bits = ceil_log2(sps.num_long_term_ref_pics_sps as usize) as u8;
                r.read_bits(bits)? as usize
            } else {
                0
            };
            if idx >= sps.lt_ref_pic_poc_lsb_sps.len() {
                return Err(bs(format!("lt_idx_sps 越界（{idx}）")));
            }
            (
                sps.lt_ref_pic_poc_lsb_sps[idx],
                (sps.used_by_curr_pic_lt_sps >> idx) & 1 == 1,
            )
        } else {
            let p = r.read_bits(sps.log2_max_pic_order_cnt_lsb)? as u32;
            let u = r.read_bit()? == 1;
            (p, u)
        };
        let poc_msb_present = r.read_bit()? == 1;
        let mut poc_val = poc_raw as i32;
        if poc_msb_present {
            let mut delta = r.read_ue()? as i64;
            if i > 0 && i as u32 != nb_sps {
                delta += prev_delta_msb;
            }
            let p = poc_raw as i64 + cur_poc as i64 - delta * max_poc_lsb
                - poc_lsb as i64;
            if p < i32::MIN as i64 || p > i32::MAX as i64 {
                return Err(bs("长参考帧的 POC 计算溢出"));
            }
            poc_val = p as i32;
            prev_delta_msb = delta;
        }
        out.push(LongTermRef { poc: poc_val, used, poc_msb_present });
    }
    Ok(out)
}

/// 解析一张权重表（7.3.6.2 `pred_weight_table`）：把 L0/L1 的权重和偏移
/// 直接算成 VA-API 需要的最终值（不是语法里的 delta）。
fn parse_pred_weight_table(r: &mut BitReader, sps: &Sps, sh: &mut SliceHeader) -> Result<()> {
    let luma_denom = r.read_ue()?;
    if luma_denom > 7 {
        return Err(bs(format!("luma_log2_weight_denom 越界（{luma_denom}）")));
    }
    let chroma_denom = if sps.chroma_format_idc != 0 {
        let d = r.read_se()?;
        let c = luma_denom as i32 + d;
        if !(0..=7).contains(&c) {
            return Err(bs(format!("chroma_log2_weight_denom 越界（{c}）")));
        }
        c as u8
    } else {
        luma_denom as u8
    };
    sh.luma_log2_weight_denom = luma_denom as u8;
    sh.chroma_log2_weight_denom = chroma_denom;

    let lists = if sh.slice_type == 0 { 2 } else { 1 };
    for list in 0..lists {
        let count = if list == 0 {
            sh.num_ref_idx_l0_active as usize
        } else {
            sh.num_ref_idx_l1_active as usize
        };
        if count == 0 || count > 15 {
            return Err(bs(format!("加权预测的参考帧数非法（{count}）")));
        }
        let luma_flags = r.read_bits(count as u8)? as u32;
        let chroma_flags = if sps.chroma_format_idc != 0 {
            r.read_bits(count as u8)? as u32
        } else {
            0
        };
        for i in 0..count {
            let flag_bit = 1u32 << (count - 1 - i);
            let (lw, lo) = if luma_flags & flag_bit != 0 {
                let dl = r.read_se()?;
                if !(-128..=127).contains(&dl) {
                    return Err(bs(format!("delta_luma_weight 越界（{dl}）")));
                }
                let off = r.read_se()?;
                if !(-128..=127).contains(&off) {
                    return Err(bs(format!("luma_offset 越界（{off}）")));
                }
                (((1i32 << luma_denom) + dl) as i16, off as i16)
            } else {
                ((1i32 << luma_denom) as i16, 0)
            };
            let (cw, co) = if chroma_flags & flag_bit != 0 {
                let mut w = [0i16; 2];
                let mut o = [0i16; 2];
                for j in 0..2 {
                    let dw = r.read_se()?;
                    if !(-128..=127).contains(&dw) {
                        return Err(bs(format!("delta_chroma_weight 越界（{dw}）")));
                    }
                    let doff = r.read_se()?;
                    if !(-(1 << 17)..=(1 << 17)).contains(&doff) {
                        return Err(bs(format!("delta_chroma_offset 越界（{doff}）")));
                    }
                    let ww = (1i32 << chroma_denom) + dw;
                    let oo = (doff - ((128 * ww) >> chroma_denom) + 128).clamp(-128, 127);
                    w[j] = ww as i16;
                    o[j] = oo as i16;
                }
                (w, o)
            } else {
                ([1i32 << chroma_denom as i32; 2].map(|v| v as i16), [0i16; 2])
            };
            if list == 0 {
                sh.luma_weight_l0[i] = lw;
                sh.luma_offset_l0[i] = lo;
                sh.chroma_weight_l0[i] = cw;
                sh.chroma_offset_l0[i] = co;
            } else {
                sh.luma_weight_l1[i] = lw;
                sh.luma_offset_l1[i] = lo;
                sh.chroma_weight_l1[i] = cw;
                sh.chroma_offset_l1[i] = co;
            }
        }
    }
    Ok(())
}

/// 解析一个切片段的完整头部（含首/非首独立切片段）。
///
/// VLD 硬解（DXVA / VA-API）需要的切片级参数一直解析到 `byte_alignment()`，
/// 并给出 [`SliceHeader::slice_data_byte_offset`]（按 RBSP 计、含 2 字节 NAL 头）。
pub fn parse_slice_header(
    nal: &[u8],
    sps_list: &[Sps],
    pps_list: &[Pps],
    poc_state: &mut PocState,
) -> Result<SliceHeader> {
    let nt = nal_type(nal).ok_or_else(|| bs("HEVC 的 NAL 为空"))?;
    if !is_vcl(nt) {
        return Err(bs(format!("不是 HEVC 的 VCL NAL（type {nt}）")));
    }
    let tid = temporal_id(nal);
    let body = rbsp_body(nal)?;
    let mut r = BitReader::new(&body);
    let first = r.read_bit()? == 1;
    let irap = is_irap(nt);
    let idr = is_idr(nt);
    let no_output_of_prior_pics_flag = if irap { r.read_bit()? == 1 } else { false };
    let pps_id = r.read_ue()?;
    let pps = pps_list
        .iter()
        .find(|p| p.id == pps_id)
        .ok_or_else(|| bs(format!("切片引用了没见过的 PPS（id {pps_id}）")))?;
    let sps = sps_list
        .iter()
        .find(|s| s.id == pps.sps_id)
        .ok_or_else(|| bs(format!("PPS {pps_id} 引用的 SPS {} 不存在", pps.sps_id)))?;

    let mut slice_segment_address = 0u32;
    if !first {
        let dependent = if pps.dependent_slice_segments_enabled {
            r.read_bit()? == 1
        } else {
            false
        };
        if dependent {
            return Err(MediaError::Unsupported(
                "HEVC 依赖型切片段（dependent_slice_segment_flag=1）暂不支持".into(),
            ));
        }
        let addr_bits = ceil_log2((sps.ctb_width * sps.ctb_height) as usize) as u8;
        let addr = if addr_bits > 0 { r.read_bits(addr_bits)? as u32 } else { 0 };
        if addr >= sps.ctb_width * sps.ctb_height {
            return Err(bs(format!(
                "切片地址越界（{addr} >= CTB 数 {}）",
                sps.ctb_width * sps.ctb_height
            )));
        }
        slice_segment_address = addr;
    }

    for _ in 0..pps.num_extra_slice_header_bits {
        r.skip_bits(1)?;
    }
    let slice_type = r.read_ue()? as u8;
    if slice_type > 2 {
        return Err(bs(format!("未知的 HEVC 切片类型（{slice_type}）")));
    }
    if irap && slice_type != 2 {
        return Err(bs(format!(
            "IRAP 图里出现非 I 切片（slice_type={slice_type}）"
        )));
    }
    let pic_output_flag = if pps.output_flag_present {
        r.read_bit()? == 1
    } else {
        true
    };
    if sps.separate_colour_plane {
        r.skip_bits(2)?;
    }

    let (poc_lsb, poc) = if idr {
        // IDR 没有 slice_pic_order_cnt_lsb，POC 恒为 0
        let poc = if first {
            poc_state.compute(sps, nt, tid, 0)
        } else {
            let mut tmp = poc_state.clone();
            tmp.compute(sps, nt, tid, 0)
        };
        (0u32, poc)
    } else {
        let lsb = r.read_bits(sps.log2_max_pic_order_cnt_lsb)? as u32;
        let poc = if first {
            poc_state.compute(sps, nt, tid, lsb)
        } else {
            let mut tmp = poc_state.clone();
            tmp.compute(sps, nt, tid, lsb)
        };
        (lsb, poc)
    };

    let mut short_term_rps = ShortTermRps::default();
    let mut using_slice_rps = false;
    let mut st_rps_ref_delta_pocs = 0u8;
    let mut st_rps_bits = 0u16;
    let mut long_term_rps = Vec::new();
    let mut slice_temporal_mvp_enabled = false;
    if !idr {
        let sps_flag = r.read_bit()? == 1;
        // FFmpeg 的 `short_term_ref_pic_set_size` 不含最前面这个
        // `short_term_ref_pic_set_sps_flag` 位，驱动按这个长度解析切片头。
        let start_bits = r.position_bits();
        if !sps_flag {
            using_slice_rps = true;
            let rps = parse_short_term_rps(
                &mut r,
                &sps.short_term_rps,
                sps.short_term_rps.len(),
                true,
                !sps.short_term_rps.is_empty(),
                None,
            )?;
            st_rps_ref_delta_pocs = rps.rps_idx_num_delta_pocs;
            short_term_rps = rps;
        } else {
            if sps.short_term_rps.is_empty() {
                return Err(bs("切片引用了 SPS 短参考帧集，但 SPS 里一个都没有"));
            }
            let numbits = ceil_log2(sps.short_term_rps.len()) as u8;
            let idx = if numbits > 0 { r.read_bits(numbits)? as usize } else { 0 };
            if idx >= sps.short_term_rps.len() {
                return Err(bs(format!(
                    "短参考帧集下标越界（{idx} / {}）",
                    sps.short_term_rps.len()
                )));
            }
            short_term_rps = sps.short_term_rps[idx].clone();
        }
        let bits = r.position_bits().saturating_sub(start_bits);
        st_rps_bits = bits.min(u16::MAX as usize) as u16;
        long_term_rps = parse_long_term_rps(&mut r, sps, poc, poc_lsb)?;
        if sps.temporal_mvp_enabled {
            slice_temporal_mvp_enabled = r.read_bit()? == 1;
        }
    }

    let mut slice_sao_luma = false;
    let mut slice_sao_chroma = false;
    if sps.sao_enabled {
        slice_sao_luma = r.read_bit()? == 1;
        if sps.chroma_format_idc != 0 {
            slice_sao_chroma = r.read_bit()? == 1;
        }
    }

    let mut hdr = SliceHeader {
        first_slice: first,
        slice_segment_address,
        nal_type: nt,
        temporal_id: tid,
        no_output_of_prior_pics_flag,
        pps_id,
        slice_type,
        pic_output_flag,
        poc,
        poc_lsb,
        short_term_rps,
        using_slice_rps,
        st_rps_ref_delta_pocs,
        st_rps_bits,
        long_term_rps,
        slice_sao_luma,
        slice_sao_chroma,
        slice_temporal_mvp_enabled,
        collocated_from_l0: true,
        ..SliceHeader::default()
    };

    if slice_type == 0 || slice_type == 1 {
        let is_b = slice_type == 0;
        let mut l0 = pps.num_ref_idx_l0_default_active;
        let mut l1 = if is_b { pps.num_ref_idx_l1_default_active } else { 0 };
        if r.read_bit()? == 1 {
            l0 = (r.read_ue()? + 1).min(u16::MAX as u32) as u16;
            if is_b {
                l1 = (r.read_ue()? + 1).min(u16::MAX as u32) as u16;
            }
        }
        if l0 == 0 || l0 > 15 || l1 > 15 {
            return Err(MediaError::Unsupported(format!(
                "HEVC 切片参考帧数超出支持上限 15（L0={l0}，L1={l1}）"
            )));
        }
        hdr.num_ref_idx_l0_active = l0;
        hdr.num_ref_idx_l1_active = l1;

        // 当前图 RPS 里 used_by_curr_pic 的总数决定列表修改用几位下标
        let nb_total = hdr.short_term_rps.entries.iter().filter(|(_, used)| *used).count()
            + hdr.long_term_rps.iter().filter(|r| r.used).count();
        if nb_total == 0 {
            return Err(bs("P/B 切片的参考帧集里没有任何被当前图使用的参考帧"));
        }
        if nb_total > 15 {
            return Err(MediaError::Unsupported(format!(
                "HEVC 当前图参考帧数 {nb_total} 超出支持上限 15"
            )));
        }
        if pps.lists_modification_present && nb_total > 1 {
            let bits = ceil_log2(nb_total) as u8;
            hdr.rpl_modification_flag[0] = r.read_bit()? == 1;
            if hdr.rpl_modification_flag[0] {
                for i in 0..l0 as usize {
                    let idx = if bits > 0 { r.read_bits(bits)? as u8 } else { 0 };
                    if idx as usize >= nb_total {
                        return Err(bs(format!("列表 0 的参考帧下标越界（{idx} / {nb_total}）")));
                    }
                    hdr.list_entry_lx[0][i] = idx;
                }
            }
            if is_b {
                hdr.rpl_modification_flag[1] = r.read_bit()? == 1;
                if hdr.rpl_modification_flag[1] {
                    for i in 0..l1 as usize {
                        let idx = if bits > 0 { r.read_bits(bits)? as u8 } else { 0 };
                        if idx as usize >= nb_total {
                            return Err(bs(format!(
                                "列表 1 的参考帧下标越界（{idx} / {nb_total}）"
                            )));
                        }
                        hdr.list_entry_lx[1][i] = idx;
                    }
                }
            }
        }
        if is_b {
            hdr.mvd_l1_zero = r.read_bit()? == 1;
        }
        if pps.cabac_init_present {
            hdr.cabac_init_flag = r.read_bit()? == 1;
        }
        if hdr.slice_temporal_mvp_enabled {
            if is_b {
                hdr.collocated_from_l0 = r.read_bit()? == 1;
            }
            let collocated_count = if hdr.collocated_from_l0 { l0 } else { l1 };
            if collocated_count > 1 {
                let idx = r.read_ue()?;
                if idx >= collocated_count as u32 {
                    return Err(bs(format!(
                        "collocated_ref_idx 越界（{idx} / {collocated_count}）"
                    )));
                }
                hdr.collocated_ref_idx = idx as u8;
            }
        }
        if (slice_type == 1 && pps.weighted_pred) || (is_b && pps.weighted_bipred) {
            parse_pred_weight_table(&mut r, sps, &mut hdr)?;
        }
        let five_minus = r.read_ue()?;
        if five_minus > 4 {
            return Err(bs(format!("five_minus_max_num_merge_cand 越界（{five_minus}）")));
        }
        hdr.five_minus_max_num_merge_cand = five_minus as u8;
    }

    let qp_delta = r.read_se()?;
    if !(-128..=127).contains(&qp_delta) {
        return Err(bs(format!("slice_qp_delta 越界（{qp_delta}）")));
    }
    hdr.slice_qp_delta = qp_delta as i8;

    if pps.chroma_qp_offsets_present {
        let cb = r.read_se()?;
        let cr = r.read_se()?;
        if !(-12..=12).contains(&cb) || !(-12..=12).contains(&cr) {
            return Err(bs(format!("切片色度 QP 偏移越界（cb={cb}, cr={cr}）")));
        }
        hdr.slice_cb_qp_offset = cb as i8;
        hdr.slice_cr_qp_offset = cr as i8;
    }

    let (disabled, beta, tc) = if pps.deblocking_filter_control_present {
        let mut override_flag = false;
        if pps.deblocking_filter_override_enabled {
            override_flag = r.read_bit()? == 1;
        }
        if override_flag {
            let d = r.read_bit()? == 1;
            if d {
                (true, 0i8, 0i8)
            } else {
                let b = r.read_se()?;
                let t = r.read_se()?;
                if !(-6..=6).contains(&b) || !(-6..=6).contains(&t) {
                    return Err(bs(format!("切片去块偏移越界（beta={b}, tc={t}）")));
                }
                (false, b as i8, t as i8)
            }
        } else {
            (pps.disable_dbf, pps.beta_offset_div2, pps.tc_offset_div2)
        }
    } else {
        (false, 0i8, 0i8)
    };
    hdr.slice_deblocking_filter_disabled = disabled;
    hdr.slice_beta_offset_div2 = beta;
    hdr.slice_tc_offset_div2 = tc;

    hdr.slice_loop_filter_across_slices_enabled = if pps.seq_loop_filter_across_slices_enabled
        && (hdr.slice_sao_luma || hdr.slice_sao_chroma || !disabled)
    {
        r.read_bit()? == 1
    } else {
        pps.seq_loop_filter_across_slices_enabled
    };

    if pps.tiles_enabled || pps.entropy_coding_sync_enabled {
        let n = r.read_ue()?;
        if n > u16::MAX as u32 || n as usize > r.remaining_bits() {
            return Err(bs(format!("num_entry_point_offsets 非法（{n}）")));
        }
        hdr.num_entry_point_offsets = n as u16;
        if n > 0 {
            let offset_len = r.read_ue()? + 1;
            if !(1..=32).contains(&offset_len) {
                return Err(bs(format!("offset_len_minus1 非法（{offset_len}）")));
            }
            for _ in 0..n {
                let _ = r.read_bits(offset_len as u8)?;
            }
        }
    }

    if pps.slice_header_extension_present {
        let len = r.read_ue()? as usize;
        if len.saturating_mul(8) > r.remaining_bits() {
            return Err(bs(format!("slice_header_extension 长度非法（{len}）")));
        }
        r.skip_bits(len * 8)?;
    }

    // byte_alignment(): 一个 1 位，后面补 0 到字节边界
    if r.read_bit()? != 1 {
        return Err(bs("切片头结尾的 byte_alignment 位不是 1"));
    }
    let bits = r.position_bits();
    let aligned = (bits + 7) & !7;
    hdr.slice_data_byte_offset = (2 + aligned / 8) as u32;
    Ok(hdr)
}

/// 把一个长度前缀采样（`[长度][NAL]…`）拆成 NAL 单元（与 H.264 共用实现）。
pub fn split_length_prefixed<'a>(sample: &'a [u8], length_size: usize) -> Result<Vec<&'a [u8]>> {
    crate::h264::split_avcc_sample(sample, length_size)
}

// ── hvcC ─────────────────────────────────────────────────────────────────────

/// `hvcC` 拆出来的参数集：原始 NAL（给 VideoToolbox 建格式描述）与解析结果。
#[derive(Debug, Clone)]
pub struct Hvcc {
    pub vps_nals: Vec<Vec<u8>>,
    pub sps_nals: Vec<Vec<u8>>,
    pub pps_nals: Vec<Vec<u8>>,
    pub sps: Vec<Sps>,
    pub pps: Vec<Pps>,
    pub nal_length_size: usize,
}

impl Hvcc {
    pub fn parse(hvcc: &[u8]) -> Result<Self> {
        if hvcc.len() < 23 || hvcc[0] != 1 {
            return Err(bs("hvcC 头不合法（太短或 configurationVersion != 1）"));
        }
        // hvcC[21] 低 2 位 = lengthSizeMinusOne；高 6 位是 numTemporalLayers 等
        let nal_length_size = (hvcc[21] & 0x03) as usize + 1;
        let num_arrays = hvcc[22] as usize;
        let mut pos = 23usize;
        let mut vps_nals = Vec::new();
        let mut sps_nals = Vec::new();
        let mut pps_nals = Vec::new();
        for _ in 0..num_arrays {
            if pos + 3 > hvcc.len() {
                return Err(bs("hvcC 的数组头越界"));
            }
            let array_type = hvcc[pos] & 0x3F;
            let count = u16::from_be_bytes([hvcc[pos + 1], hvcc[pos + 2]]) as usize;
            pos += 3;
            for _ in 0..count {
                if pos + 2 > hvcc.len() {
                    return Err(bs("hvcC 的 NAL 长度越界"));
                }
                let len = u16::from_be_bytes([hvcc[pos], hvcc[pos + 1]]) as usize;
                pos += 2;
                if pos + len > hvcc.len() || len < 2 {
                    return Err(bs("hvcC 的 NAL 数据越界"));
                }
                let nal = hvcc[pos..pos + len].to_vec();
                pos += len;
                let ty = nal_type(&nal).unwrap_or(array_type);
                match ty {
                    NAL_VPS => vps_nals.push(nal),
                    NAL_SPS => sps_nals.push(nal),
                    NAL_PPS => pps_nals.push(nal),
                    _ => {}
                }
            }
        }
        if sps_nals.is_empty() {
            return Err(bs("hvcC 里没有 SPS（type 33）"));
        }
        if pps_nals.is_empty() {
            return Err(bs("hvcC 里没有 PPS（type 34）"));
        }
        let mut sps = Vec::with_capacity(sps_nals.len());
        for n in &sps_nals {
            sps.push(Sps::parse(n)?);
        }
        let mut pps = Vec::with_capacity(pps_nals.len());
        for n in &pps_nals {
            pps.push(Pps::parse(n, &sps)?);
        }
        Ok(Self { vps_nals, sps_nals, pps_nals, sps, pps, nal_length_size })
    }

    pub fn first_sps(&self) -> Result<&Sps> {
        self.sps.first().ok_or_else(|| bs("hvcC 里没有可解析的 SPS"))
    }

    pub fn pps_for_current_sps(&self) -> Result<&Pps> {
        let sps = self.first_sps()?;
        self.pps
            .iter()
            .find(|p| p.sps_id == sps.id)
            .ok_or_else(|| bs(format!("hvcC 里没有引用 SPS {} 的 PPS", sps.id)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_short_hvcc() {
        assert!(Hvcc::parse(&[]).is_err());
        assert!(Hvcc::parse(&[1, 0, 0]).is_err());
    }

    #[test]
    fn nal_type_reads_six_bits_and_temporal_id() {
        // NAL 头：0x26 0x01 = type 19 (IDR_W_RADL)，temporal_id_plus1 = 1
        assert_eq!(nal_type(&[0x26, 0x01]), Some(19));
        assert_eq!(temporal_id(&[0x26, 0x01]), 0);
        assert!(is_idr(19) && is_irap(19) && is_vcl(19));
        // 0x02 0x01 = type 1 (TRAIL_R)
        assert_eq!(nal_type(&[0x02, 0x01]), Some(1));
    }
}
