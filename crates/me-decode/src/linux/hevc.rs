//! Linux 硬解：**VA-API HEVC（H.265）VLD 解码**。
//!
//! 与 H.264 的 [`super::VaDecoder`] 共用同一套 libva 加载、DRM 打开方式、
//! 面池三规则与读面逻辑；差异在参数翻译：HEVC 没有 MMCO，参考帧完全由
//! 切片头里的短/长参考帧集（RPS）决定，所以这里按 H.265 8.3.2/8.3.4
//! 做 DPB 匹配与 RefPicList 构造，再把结果填进 `VAPictureParameterBufferHEVC`
//! / `VASliceParameterBufferHEVC`。
//!
//! 支持口径与解析层 [`crate::h265`] 一致：**8 位 4:2:0 逐行帧（Main）**。
//! 10 位 / 4:2:2 / 4:4:4 在打开时由 `Sps::check_supported` 明确拒绝。

use super::*;
use crate::h265::{
    self, Hvcc, PocState, Pps, ScalingList, SliceHeader, Sps, NAL_AUD, NAL_EOB, NAL_EOS,
    NAL_FD, NAL_PPS, NAL_SEI_PREFIX, NAL_SEI_SUFFIX, NAL_SPS, NAL_VPS,
};

// ── VA-API HEVC 结构体（逐字对齐 va/va_dec_hevc.h） ─────────────────────────

const VA_PICTURE_HEVC_INVALID: u32 = 0x0000_0001;
const VA_PICTURE_HEVC_LONG_TERM_REFERENCE: u32 = 0x0000_0008;
const VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE: u32 = 0x0000_0010;
const VA_PICTURE_HEVC_RPS_ST_CURR_AFTER: u32 = 0x0000_0020;
const VA_PICTURE_HEVC_RPS_LT_CURR: u32 = 0x0000_0040;

const NAL_CRA_NUT: u8 = 21;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct VaPictureHevc {
    picture_id: VASurfaceID,
    pic_order_cnt: i32,
    flags: u32,
    reserved: [u32; 4],
}

impl VaPictureHevc {
    fn invalid() -> Self {
        Self {
            picture_id: VA_INVALID_SURFACE,
            pic_order_cnt: 0,
            flags: VA_PICTURE_HEVC_INVALID,
            reserved: [0; 4],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VaPictureParameterBufferHevc {
    curr_pic: VaPictureHevc,
    reference_frames: [VaPictureHevc; 15],
    pic_width_in_luma_samples: u16,
    pic_height_in_luma_samples: u16,
    /// 位域 union `pic_fields`（拼装见 [`pic_fields_value`]）
    pic_fields: u32,
    sps_max_dec_pic_buffering_minus1: u8,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    pcm_sample_bit_depth_luma_minus1: u8,
    pcm_sample_bit_depth_chroma_minus1: u8,
    log2_min_luma_coding_block_size_minus3: u8,
    log2_diff_max_min_luma_coding_block_size: u8,
    log2_min_transform_block_size_minus2: u8,
    log2_diff_max_min_transform_block_size: u8,
    log2_min_pcm_luma_coding_block_size_minus3: u8,
    log2_diff_max_min_pcm_luma_coding_block_size: u8,
    max_transform_hierarchy_depth_intra: u8,
    max_transform_hierarchy_depth_inter: u8,
    init_qp_minus26: i8,
    diff_cu_qp_delta_depth: u8,
    pps_cb_qp_offset: i8,
    pps_cr_qp_offset: i8,
    log2_parallel_merge_level_minus2: u8,
    num_tile_columns_minus1: u8,
    num_tile_rows_minus1: u8,
    column_width_minus1: [u16; 19],
    row_height_minus1: [u16; 21],
    /// 位域 union `slice_parsing_fields`（拼装见 [`slice_parsing_fields_value`]）
    slice_parsing_fields: u32,
    log2_max_pic_order_cnt_lsb_minus4: u8,
    num_short_term_ref_pic_sets: u8,
    num_long_term_ref_pic_sps: u8,
    num_ref_idx_l0_default_active_minus1: u8,
    num_ref_idx_l1_default_active_minus1: u8,
    pps_beta_offset_div2: i8,
    pps_tc_offset_div2: i8,
    num_extra_slice_header_bits: u8,
    st_rps_bits: u32,
    va_reserved: [u32; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VaSliceParameterBufferHevc {
    slice_data_size: u32,
    slice_data_offset: u32,
    slice_data_flag: u32,
    slice_data_byte_offset: u32,
    slice_segment_address: u32,
    ref_pic_list: [[u8; 15]; 2],
    /// 位域 union `LongSliceFlags`（拼装见 [`long_slice_flags_value`]）
    long_slice_flags: u32,
    collocated_ref_idx: u8,
    num_ref_idx_l0_active_minus1: u8,
    num_ref_idx_l1_active_minus1: u8,
    slice_qp_delta: i8,
    slice_cb_qp_offset: i8,
    slice_cr_qp_offset: i8,
    slice_beta_offset_div2: i8,
    slice_tc_offset_div2: i8,
    luma_log2_weight_denom: u8,
    delta_chroma_log2_weight_denom: i8,
    delta_luma_weight_l0: [i8; 15],
    luma_offset_l0: [i8; 15],
    delta_chroma_weight_l0: [[i8; 2]; 15],
    chroma_offset_l0: [[i8; 2]; 15],
    delta_luma_weight_l1: [i8; 15],
    luma_offset_l1: [i8; 15],
    delta_chroma_weight_l1: [[i8; 2]; 15],
    chroma_offset_l1: [[i8; 2]; 15],
    five_minus_max_num_merge_cand: u8,
    num_entry_point_offsets: u16,
    entry_offset_to_subset_array: u16,
    slice_data_num_emu_prevn_bytes: u16,
    va_reserved: [u32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VaIqMatrixBufferHevc {
    scaling_list_4x4: [[u8; 16]; 6],
    scaling_list_8x8: [[u8; 64]; 6],
    scaling_list_16x16: [[u8; 64]; 6],
    scaling_list_32x32: [[u8; 64]; 2],
    scaling_list_dc16x16: [u8; 6],
    scaling_list_dc32x32: [u8; 2],
    va_reserved: [u32; 4],
}

// 布局必须与 C 头逐字节一致：字段少一个 padding 驱动就会把参数读花
const _: () = {
    use std::mem::offset_of;
    assert!(std::mem::size_of::<VaPictureHevc>() == 28);
    assert!(std::mem::size_of::<VaPictureParameterBufferHevc>() == 604);
    assert!(offset_of!(VaPictureParameterBufferHevc, pic_width_in_luma_samples) == 448);
    assert!(offset_of!(VaPictureParameterBufferHevc, pic_fields) == 452);
    assert!(offset_of!(VaPictureParameterBufferHevc, sps_max_dec_pic_buffering_minus1) == 456);
    assert!(offset_of!(VaPictureParameterBufferHevc, column_width_minus1) == 476);
    assert!(offset_of!(VaPictureParameterBufferHevc, row_height_minus1) == 514);
    assert!(offset_of!(VaPictureParameterBufferHevc, slice_parsing_fields) == 556);
    assert!(offset_of!(VaPictureParameterBufferHevc, st_rps_bits) == 568);
    assert!(offset_of!(VaPictureParameterBufferHevc, va_reserved) == 572);
    assert!(std::mem::size_of::<VaSliceParameterBufferHevc>() == 264);
    assert!(offset_of!(VaSliceParameterBufferHevc, slice_segment_address) == 16);
    assert!(offset_of!(VaSliceParameterBufferHevc, ref_pic_list) == 20);
    assert!(offset_of!(VaSliceParameterBufferHevc, long_slice_flags) == 52);
    assert!(offset_of!(VaSliceParameterBufferHevc, collocated_ref_idx) == 56);
    assert!(offset_of!(VaSliceParameterBufferHevc, luma_log2_weight_denom) == 64);
    assert!(offset_of!(VaSliceParameterBufferHevc, five_minus_max_num_merge_cand) == 246);
    assert!(offset_of!(VaSliceParameterBufferHevc, num_entry_point_offsets) == 248);
    assert!(offset_of!(VaSliceParameterBufferHevc, va_reserved) == 256);
    assert!(std::mem::size_of::<VaIqMatrixBufferHevc>() == 1016);
};

// ── 位域拼装（位序照 va_dec_hevc.h，低位在前） ──────────────────────────────

fn pic_fields_value(sps: &Sps, pps: &Pps) -> u32 {
    let mut v = 0u32;
    v |= (sps.chroma_format_idc as u32) & 0x3; // bit 0-1
    v |= (sps.separate_colour_plane as u32) << 2;
    v |= (sps.pcm.is_some() as u32) << 3;
    v |= (sps.scaling_list_enabled as u32) << 4;
    v |= (pps.transform_skip_enabled as u32) << 5;
    v |= (sps.amp_enabled as u32) << 6;
    v |= (sps.strong_intra_smoothing as u32) << 7;
    v |= (pps.sign_data_hiding as u32) << 8;
    v |= (pps.constrained_intra_pred as u32) << 9;
    v |= (pps.cu_qp_delta_enabled as u32) << 10;
    v |= (pps.weighted_pred as u32) << 11;
    v |= (pps.weighted_bipred as u32) << 12;
    v |= (pps.transquant_bypass_enabled as u32) << 13;
    v |= (pps.tiles_enabled as u32) << 14;
    v |= (pps.entropy_coding_sync_enabled as u32) << 15;
    v |= (pps.seq_loop_filter_across_slices_enabled as u32) << 16;
    v |= ((pps.tiles_enabled && pps.loop_filter_across_tiles_enabled) as u32) << 17;
    v |= (sps.pcm.as_ref().is_some_and(|p| p.loop_filter_disabled) as u32) << 18;
    // bit 19 NoPicReorderingFlag / bit 20 NoBiPredFlag 与 FFmpeg 的映射一致留 0
    v
}

fn slice_parsing_fields_value(sps: &Sps, pps: &Pps, sh: &SliceHeader) -> u32 {
    let mut v = 0u32;
    v |= (pps.lists_modification_present as u32) << 0;
    v |= (sps.long_term_ref_pics_present as u32) << 1;
    v |= (sps.temporal_mvp_enabled as u32) << 2;
    v |= (pps.cabac_init_present as u32) << 3;
    v |= (pps.output_flag_present as u32) << 4;
    v |= (pps.dependent_slice_segments_enabled as u32) << 5;
    v |= (pps.chroma_qp_offsets_present as u32) << 6;
    v |= (sps.sao_enabled as u32) << 7;
    v |= (pps.deblocking_filter_override_enabled as u32) << 8;
    v |= (pps.disable_dbf as u32) << 9;
    v |= (pps.slice_header_extension_present as u32) << 10;
    v |= (sh.is_irap() as u32) << 11;
    v |= (sh.is_idr() as u32) << 12;
    v |= (sh.is_intra_pic() as u32) << 13;
    v
}

fn long_slice_flags_value(sh: &SliceHeader, last_slice: bool) -> u32 {
    let mut v = 0u32;
    v |= (last_slice as u32) << 0;
    // dependent_slice_segment_flag 恒为 0（依赖型切片段在解析层已明确拒绝）
    v |= ((sh.slice_type as u32) & 0x3) << 2;
    // color_plane_id 仅 4:4:4 或 separate_colour_plane 才有，4:2:0 下为 0
    v |= (sh.slice_sao_luma as u32) << 6;
    v |= (sh.slice_sao_chroma as u32) << 7;
    v |= (sh.mvd_l1_zero as u32) << 8;
    v |= (sh.cabac_init_flag as u32) << 9;
    v |= (sh.slice_temporal_mvp_enabled as u32) << 10;
    v |= (sh.slice_deblocking_filter_disabled as u32) << 11;
    v |= (sh.collocated_from_l0 as u32) << 12;
    v |= (sh.slice_loop_filter_across_slices_enabled as u32) << 13;
    v
}

// ── DPB / 参考帧集匹配 ───────────────────────────────────────────────────────

/// 一帧仍被后续图当作参考的旧图（对应一个 VA surface）。
#[derive(Debug, Clone, Copy)]
struct DpbRef {
    slot: u32,
    poc: i32,
    long: bool,
}

/// 当前图 RPS 解析到 DPB 里的结果。
struct ResolvedRefs {
    /// 写进 `ReferenceFrames[15]` 的顺序（当前图 RPS 中列出的旧参考帧，按 DPB 顺序）
    all: Vec<DpbRef>,
    before: Vec<u32>,
    after: Vec<u32>,
    lt: Vec<u32>,
}

impl ResolvedRefs {
    fn index_of(&self, slot: u32) -> u8 {
        self.all
            .iter()
            .position(|r| r.slot == slot)
            .map(|i| i as u8)
            .unwrap_or(0xff)
    }
}

struct SliceUnit {
    header: SliceHeader,
    nal: Vec<u8>,
}

struct HevcPicturePlan {
    header: SliceHeader,
    slices: Vec<SliceUnit>,
    pts_us: i64,
}

struct PendingFrame {
    slot: usize,
    poc: i32,
    pts_us: i64,
}

// ── 解码器 ───────────────────────────────────────────────────────────────────

pub struct VaHevcDecoder {
    libs: &'static VaLibs,
    _drm_file: std::fs::File,
    display: VADisplay,
    config: VAConfigID,
    context: VAContextID,
    profile: VAProfile,
    coded_width: u32,
    coded_height: u32,
    display_width: u32,
    display_height: u32,
    /// conformance window 裁剪偏移，单位是亮度像素
    crop_left: u32,
    crop_top: u32,
    sps: Sps,
    pps: Pps,
    nal_length_size: usize,
    poc_state: PocState,
    /// 上一张图解码后留在 DPB 里的参考帧（**不含**当前正在解的这一张）
    dpb_refs: Vec<DpbRef>,
    pending: Vec<PendingFrame>,
    reorder_window: usize,
    slots: Vec<VASurfaceID>,
    slot_use: Vec<SlotUse>,
    max_emitted_poc: i32,
    derive_unavailable: bool,
    trace: bool,
    /// 随机访问从 CRA 开始时，后面的 RASL 前沿图必须丢弃（8.3.1）
    skip_rasl: bool,
    seen_first_picture: bool,
}

impl VaHevcDecoder {
    /// 用 `hvcC` 开一个 VA-API HEVC 硬解解码器。
    pub fn open(hvcc: &[u8]) -> Result<Self> {
        let libs = libs().ok_or_else(|| {
            MediaError::Unsupported(
                "这台机器没有 VA-API 硬解（找不到 libva.so.2 / libva-drm.so.2）".into(),
            )
        })?;
        let parsed = Hvcc::parse(hvcc)?;
        let sps = parsed.first_sps()?.clone();
        sps.check_supported()?;
        let pps = parsed.pps_for_current_sps()?.clone();
        let reorder_window = (sps.max_num_reorder_pics as usize).min(MAX_REORDER_WINDOW as usize);
        let (file, display) = open_display(libs)?;

        let mut dec = Self {
            libs,
            _drm_file: file,
            display,
            config: 0,
            context: 0,
            profile: 0,
            coded_width: sps.width,
            coded_height: sps.height,
            display_width: sps.display_width,
            display_height: sps.display_height,
            crop_left: sps.crop_left,
            crop_top: sps.crop_top,
            sps,
            pps,
            nal_length_size: parsed.nal_length_size,
            poc_state: PocState::new(),
            dpb_refs: Vec::new(),
            pending: Vec::new(),
            reorder_window,
            slots: Vec::new(),
            slot_use: Vec::new(),
            max_emitted_poc: i32::MIN,
            derive_unavailable: false,
            trace: std::env::var_os("ME_VA_TRACE").is_some(),
            skip_rasl: false,
            seen_first_picture: false,
        };
        if let Err(e) = dec.init_va() {
            dec.teardown();
            return Err(e);
        }
        Ok(dec)
    }

    fn init_va(&mut self) -> Result<()> {
        let va = &self.libs.va;
        // 这里只接受 Main（8 位 4:2:0）；Main10 被解析层拒绝，所以候选只有 Main
        let status = unsafe {
            (va.create_config)(
                self.display,
                VA_PROFILE_HEVC_MAIN,
                VA_ENTRYPOINT_VLD,
                std::ptr::null(),
                0,
                &mut self.config,
            )
        };
        if status != VA_STATUS_SUCCESS {
            return Err(MediaError::Unsupported(format!(
                "驱动建不了 HEVC Main 解码配置：{}",
                va.msg(status)
            )));
        }
        self.profile = VA_PROFILE_HEVC_MAIN;

        // 面池：参考帧上限 + 重排窗口 + 余量（正在解的那张、正在读的那张）
        let pool =
            (self.sps.max_dec_pic_buffering as usize + self.reorder_window + 3).clamp(6, 20);
        let mut surfaces = vec![0u32; pool];
        let status = unsafe {
            (va.create_surfaces)(
                self.display,
                VA_RT_FORMAT_YUV420,
                self.coded_width,
                self.coded_height,
                surfaces.as_mut_ptr(),
                pool as u32,
                std::ptr::null_mut(),
                0,
            )
        };
        if status != VA_STATUS_SUCCESS {
            return Err(MediaError::Unsupported(format!(
                "建 {} 张 {}x{} HEVC 解码面失败：{}",
                pool,
                self.coded_width,
                self.coded_height,
                va.msg(status)
            )));
        }
        self.slots = surfaces;
        self.slot_use = vec![SlotUse::Free; pool];

        let status = unsafe {
            (va.create_context)(
                self.display,
                self.config,
                self.coded_width as c_int,
                self.coded_height as c_int,
                VA_PROGRESSIVE,
                self.slots.as_mut_ptr(),
                self.slots.len() as c_int,
                &mut self.context,
            )
        };
        if status != VA_STATUS_SUCCESS {
            return Err(MediaError::Unsupported(format!(
                "建 HEVC 解码上下文失败：{}",
                va.msg(status)
            )));
        }
        if self.trace {
            tracing::info!(
                "VA-API HEVC 解码器：{}x{}（显示 {}x{}）面池 {} 张 / 重排窗口 {} / DPB 上限 {}",
                self.coded_width,
                self.coded_height,
                self.display_width,
                self.display_height,
                self.slots.len(),
                self.reorder_window,
                self.sps.max_dec_pic_buffering
            );
        }
        Ok(())
    }

    fn teardown(&mut self) {
        let va = &self.libs.va;
        unsafe {
            if self.context != 0 {
                (va.destroy_context)(self.display, self.context);
                self.context = 0;
            }
            if !self.slots.is_empty() {
                (va.destroy_surfaces)(
                    self.display,
                    self.slots.as_mut_ptr(),
                    self.slots.len() as c_int,
                );
                self.slots.clear();
                self.slot_use.clear();
            }
            if self.config != 0 {
                (va.destroy_config)(self.display, self.config);
                self.config = 0;
            }
            (va.terminate)(self.display);
        }
    }

    fn set_sps(&mut self, sps: Sps) -> Result<()> {
        if sps.width != self.coded_width
            || sps.height != self.coded_height
            || sps.display_width != self.display_width
            || sps.display_height != self.display_height
        {
            return Err(MediaError::Unsupported(format!(
                "HEVC 码流中途换了分辨率（{}x{} → {}x{}），这一版不支持",
                self.coded_width, self.coded_height, sps.width, sps.height
            )));
        }
        self.sps = sps;
        Ok(())
    }

    fn set_pps(&mut self, pps: Pps) -> Result<()> {
        self.pps = pps;
        Ok(())
    }

    fn take_surface(&mut self, out: &mut Vec<VideoFrame>) -> Result<usize> {
        if let Some(idx) = self.slot_use.iter().position(|s| s.free()) {
            self.slot_use[idx] = SlotUse::Decoding;
            return Ok(idx);
        }
        if self.pending.is_empty() {
            return Err(MediaError::Bitstream(
                "VA-API HEVC 面池全被参考帧占住且没有待显示帧可挤：参考帧记账出错".into(),
            ));
        }
        self.bump_one(out)?;
        let idx = self
            .slot_use
            .iter()
            .position(|s| s.free())
            .ok_or_else(|| MediaError::Bitstream("VA-API HEVC 腾不出空面（不该发生）".into()))?;
        self.slot_use[idx] = SlotUse::Decoding;
        Ok(idx)
    }

    /// 按当前图的短/长参考帧集去 DPB 里匹配旧参考帧。
    fn resolve_refs(&self, sh: &SliceHeader) -> Result<ResolvedRefs> {
        resolve_refs_in_dpb(&self.sps, sh, &self.dpb_refs)
    }

    /// 构造 `VASliceParameterBufferHEVC.RefPicList[2][15]`（H.265 8.3.4）。
    fn build_ref_lists(&self, refs: &ResolvedRefs, sh: &SliceHeader) -> Result<[[u8; 15]; 2]> {
        build_ref_lists_inner(refs, sh)
    }

    fn picture_params(
        &self,
        surface: VASurfaceID,
        sh: &SliceHeader,
        refs: &ResolvedRefs,
    ) -> Result<VaPictureParameterBufferHevc> {
        let sps = &self.sps;
        let pps = &self.pps;
        let mut pp: VaPictureParameterBufferHevc = unsafe { std::mem::zeroed() };
        pp.reference_frames = [VaPictureHevc::invalid(); 15];
        pp.curr_pic = VaPictureHevc {
            picture_id: surface,
            pic_order_cnt: sh.poc,
            flags: 0,
            reserved: [0; 4],
        };
        for (i, r) in refs.all.iter().enumerate().take(15) {
            let Some(&sid) = self.slots.get(r.slot as usize) else {
                return Err(MediaError::Bitstream(format!(
                    "VA-API HEVC 参考面下标越界（slot {}）",
                    r.slot
                )));
            };
            let mut flags = if r.long { VA_PICTURE_HEVC_LONG_TERM_REFERENCE } else { 0 };
            if refs.before.contains(&r.slot) {
                flags |= VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE;
            }
            if refs.after.contains(&r.slot) {
                flags |= VA_PICTURE_HEVC_RPS_ST_CURR_AFTER;
            }
            if refs.lt.contains(&r.slot) {
                flags |= VA_PICTURE_HEVC_RPS_LT_CURR;
            }
            pp.reference_frames[i] = VaPictureHevc {
                picture_id: sid,
                pic_order_cnt: r.poc,
                flags,
                reserved: [0; 4],
            };
        }

        pp.pic_width_in_luma_samples = sps.width.min(u16::MAX as u32) as u16;
        pp.pic_height_in_luma_samples = sps.height.min(u16::MAX as u32) as u16;
        pp.pic_fields = pic_fields_value(sps, pps);
        pp.sps_max_dec_pic_buffering_minus1 = sps.max_dec_pic_buffering_minus1();
        pp.bit_depth_luma_minus8 = sps.bit_depth_luma.saturating_sub(8);
        pp.bit_depth_chroma_minus8 = sps.bit_depth_chroma.saturating_sub(8);
        if let Some(pcm) = &sps.pcm {
            pp.pcm_sample_bit_depth_luma_minus1 = pcm.bit_depth_luma_minus1;
            pp.pcm_sample_bit_depth_chroma_minus1 = pcm.bit_depth_chroma_minus1;
            pp.log2_min_pcm_luma_coding_block_size_minus3 = pcm.log2_min_pcm_cb_size_minus3;
            pp.log2_diff_max_min_pcm_luma_coding_block_size =
                pcm.log2_diff_max_min_pcm_cb_size;
        }
        pp.log2_min_luma_coding_block_size_minus3 = (sps.log2_min_cb_size - 3) as u8;
        pp.log2_diff_max_min_luma_coding_block_size = sps.log2_diff_max_min_cb as u8;
        pp.log2_min_transform_block_size_minus2 = (sps.log2_min_tb_size - 2) as u8;
        pp.log2_diff_max_min_transform_block_size = sps.log2_diff_max_min_tb as u8;
        pp.max_transform_hierarchy_depth_intra =
            sps.max_transform_hierarchy_depth_intra as u8;
        pp.max_transform_hierarchy_depth_inter =
            sps.max_transform_hierarchy_depth_inter as u8;
        pp.init_qp_minus26 = pps.pic_init_qp_minus26;
        pp.diff_cu_qp_delta_depth = pps.diff_cu_qp_delta_depth;
        pp.pps_cb_qp_offset = pps.cb_qp_offset;
        pp.pps_cr_qp_offset = pps.cr_qp_offset;
        pp.log2_parallel_merge_level_minus2 = pps.log2_parallel_merge_level_minus2;
        if pps.tiles_enabled {
            if pps.num_tile_columns > 20 || pps.num_tile_rows > 22 {
                return Err(MediaError::Unsupported(format!(
                    "HEVC 的 tile 网格过大（{}x{}），超出 VA-API 结构体数组",
                    pps.num_tile_columns, pps.num_tile_rows
                )));
            }
            pp.num_tile_columns_minus1 = (pps.num_tile_columns - 1) as u8;
            pp.num_tile_rows_minus1 = (pps.num_tile_rows - 1) as u8;
            let cols = effective_tile_sizes(
                pps.num_tile_columns,
                pps.uniform_spacing,
                &pps.column_widths,
                sps.ctb_width,
            );
            let rows = effective_tile_sizes(
                pps.num_tile_rows,
                pps.uniform_spacing,
                &pps.row_heights,
                sps.ctb_height,
            );
            for (i, w) in cols.iter().take(19).enumerate() {
                pp.column_width_minus1[i] = w.saturating_sub(1).min(u16::MAX as u32) as u16;
            }
            for (i, h) in rows.iter().take(21).enumerate() {
                pp.row_height_minus1[i] = h.saturating_sub(1).min(u16::MAX as u32) as u16;
            }
        }
        pp.slice_parsing_fields = slice_parsing_fields_value(sps, pps, sh);
        pp.log2_max_pic_order_cnt_lsb_minus4 = sps.log2_max_pic_order_cnt_lsb.saturating_sub(4);
        pp.num_short_term_ref_pic_sets = sps.short_term_rps.len().min(255) as u8;
        pp.num_long_term_ref_pic_sps = sps.num_long_term_ref_pics_sps.min(255) as u8;
        pp.num_ref_idx_l0_default_active_minus1 =
            pps.num_ref_idx_l0_default_active.saturating_sub(1).min(255) as u8;
        pp.num_ref_idx_l1_default_active_minus1 =
            pps.num_ref_idx_l1_default_active.saturating_sub(1).min(255) as u8;
        pp.pps_beta_offset_div2 = pps.beta_offset_div2;
        pp.pps_tc_offset_div2 = pps.tc_offset_div2;
        pp.num_extra_slice_header_bits = pps.num_extra_slice_header_bits;
        pp.st_rps_bits = if sh.using_slice_rps { sh.st_rps_bits as u32 } else { 0 };
        Ok(pp)
    }

    fn qmatrix(&self) -> VaIqMatrixBufferHevc {
        let sl: &ScalingList = self.pps.effective_scaling(&self.sps);
        let mut qm: VaIqMatrixBufferHevc = unsafe { std::mem::zeroed() };
        for i in 0..6 {
            qm.scaling_list_4x4[i] = sl.sl[0][i][..16].try_into().unwrap();
            qm.scaling_list_8x8[i] = sl.sl[1][i];
            qm.scaling_list_16x16[i] = sl.sl[2][i];
            if i < 2 {
                qm.scaling_list_32x32[i] = sl.sl[3][i * 3];
                qm.scaling_list_dc32x32[i] = sl.dc[1][i * 3];
            }
            qm.scaling_list_dc16x16[i] = sl.dc[0][i];
        }
        qm
    }

    fn slice_params(
        &self,
        sh: &SliceHeader,
        nal_len: u32,
        ref_list: &[[u8; 15]; 2],
        last_slice: bool,
    ) -> Result<VaSliceParameterBufferHevc> {
        let pps = &self.pps;
        let mut p: VaSliceParameterBufferHevc = unsafe { std::mem::zeroed() };
        p.slice_data_size = nal_len;
        p.slice_data_offset = 0;
        p.slice_data_flag = VA_SLICE_DATA_FLAG_ALL;
        p.slice_data_byte_offset = sh.slice_data_byte_offset;
        p.slice_segment_address = sh.slice_segment_address;
        p.ref_pic_list = *ref_list;
        p.long_slice_flags = long_slice_flags_value(sh, last_slice);
        p.collocated_ref_idx = if sh.slice_temporal_mvp_enabled {
            sh.collocated_ref_idx
        } else {
            0xff
        };
        p.num_ref_idx_l0_active_minus1 = if sh.num_ref_idx_l0_active > 0 {
            (sh.num_ref_idx_l0_active - 1) as u8
        } else {
            0
        };
        p.num_ref_idx_l1_active_minus1 = if sh.num_ref_idx_l1_active > 0 {
            (sh.num_ref_idx_l1_active - 1) as u8
        } else {
            0
        };
        p.slice_qp_delta = sh.slice_qp_delta;
        p.slice_cb_qp_offset = sh.slice_cb_qp_offset;
        p.slice_cr_qp_offset = sh.slice_cr_qp_offset;
        p.slice_beta_offset_div2 = sh.slice_beta_offset_div2;
        p.slice_tc_offset_div2 = sh.slice_tc_offset_div2;
        p.five_minus_max_num_merge_cand = sh.five_minus_max_num_merge_cand;
        p.num_entry_point_offsets = sh.num_entry_point_offsets;

        let weighted = if sh.slice_type == 1 {
            pps.weighted_pred
        } else if sh.slice_type == 0 {
            pps.weighted_bipred
        } else {
            false
        };
        if weighted {
            let luma_denom = sh.luma_log2_weight_denom;
            let chroma_denom = sh.chroma_log2_weight_denom;
            p.luma_log2_weight_denom = luma_denom;
            p.delta_chroma_log2_weight_denom = chroma_denom as i8 - luma_denom as i8;
            let l0 = (sh.num_ref_idx_l0_active as usize).min(15);
            for i in 0..l0 {
                p.delta_luma_weight_l0[i] =
                    (sh.luma_weight_l0[i] as i32 - (1i32 << luma_denom)) as i8;
                p.luma_offset_l0[i] = sh.luma_offset_l0[i] as i8;
                for j in 0..2 {
                    p.delta_chroma_weight_l0[i][j] =
                        (sh.chroma_weight_l0[i][j] as i32 - (1i32 << chroma_denom)) as i8;
                    p.chroma_offset_l0[i][j] = sh.chroma_offset_l0[i][j] as i8;
                }
            }
            if sh.slice_type == 0 {
                let l1 = (sh.num_ref_idx_l1_active as usize).min(15);
                for i in 0..l1 {
                    p.delta_luma_weight_l1[i] =
                        (sh.luma_weight_l1[i] as i32 - (1i32 << luma_denom)) as i8;
                    p.luma_offset_l1[i] = sh.luma_offset_l1[i] as i8;
                    for j in 0..2 {
                        p.delta_chroma_weight_l1[i][j] =
                            (sh.chroma_weight_l1[i][j] as i32 - (1i32 << chroma_denom)) as i8;
                        p.chroma_offset_l1[i][j] = sh.chroma_offset_l1[i][j] as i8;
                    }
                }
            }
        }
        Ok(p)
    }

    fn decode_picture(&mut self, plan: HevcPicturePlan, out: &mut Vec<VideoFrame>) -> Result<()> {
        let first = plan.header.clone();
        if self.pps.id != first.pps_id {
            return Err(MediaError::Bitstream(format!(
                "切片引用了没见过的 PPS（id {}）",
                first.pps_id
            )));
        }
        // 随机访问点：IDR / BLA 总在刷新；新开解码器直接落在 CRA 上时也一样
        let random_access = first.is_idr()
            || h265::is_bla(first.nal_type)
            || (first.nal_type == NAL_CRA_NUT && self.skip_rasl);
        if random_access {
            self.flush_pending(out)?;
            let old = std::mem::take(&mut self.dpb_refs);
            for r in old {
                self.release_ref_slot(r.slot);
            }
            if first.is_idr() || h265::is_bla(first.nal_type) {
                self.poc_state.prev_tid0_poc = 0;
            }
            self.max_emitted_poc = i32::MIN;
        }
        let refs = self.resolve_refs(&first)?;
        let slot = self.take_surface(out)?;
        let surface = self.slots[slot];

        let pp = match self.picture_params(surface, &first, &refs) {
            Ok(v) => v,
            Err(e) => {
                self.slot_use[slot] = SlotUse::Free;
                return Err(e);
            }
        };
        let qm = if self.pps.scaling_list_data_present || self.sps.scaling_list_enabled {
            Some(self.qmatrix())
        } else {
            None
        };

        // 先把所有切片的参数准备好（出错时还没碰驱动，面直接还回池子）
        let mut prepared: Vec<(VaSliceParameterBufferHevc, &[u8])> =
            Vec::with_capacity(plan.slices.len());
        if plan.slices.is_empty() {
            self.slot_use[slot] = SlotUse::Free;
            return Err(MediaError::Bitstream("这一张 HEVC 图没有任何切片".into()));
        }
        for (i, unit) in plan.slices.iter().enumerate() {
            let ref_list = match self.build_ref_lists(&refs, &unit.header) {
                Ok(v) => v,
                Err(e) => {
                    self.slot_use[slot] = SlotUse::Free;
                    return Err(e);
                }
            };
            let last = i + 1 == plan.slices.len();
            match self.slice_params(
                &unit.header,
                unit.nal.len() as u32,
                &ref_list,
                last,
            ) {
                Ok(sp) => prepared.push((sp, unit.nal.as_slice())),
                Err(e) => {
                    self.slot_use[slot] = SlotUse::Free;
                    return Err(e);
                }
            }
        }

        let mut buffers: Vec<VABufferID> = Vec::new();
        match self.create_buffer(VA_PICTURE_PARAMETER_BUFFER_TYPE, as_bytes(&pp)) {
            Ok(b) => buffers.push(b),
            Err(e) => {
                self.slot_use[slot] = SlotUse::Free;
                return Err(e);
            }
        }
        if let Some(qm) = qm.as_ref() {
            match self.create_buffer(VA_IQ_MATRIX_BUFFER_TYPE, as_bytes(qm)) {
                Ok(b) => buffers.push(b),
                Err(e) => {
                    self.destroy_buffers(&buffers);
                    self.slot_use[slot] = SlotUse::Free;
                    return Err(e);
                }
            }
        }

        let va = &self.libs.va;
        let status = unsafe { (va.begin_picture)(self.display, self.context, surface) };
        if status != VA_STATUS_SUCCESS {
            self.destroy_buffers(&buffers);
            self.slot_use[slot] = SlotUse::Free;
            return Err(MediaError::Bitstream(format!(
                "vaBeginPicture 失败：{}",
                va.msg(status)
            )));
        }
        let status = unsafe {
            (va.render_picture)(
                self.display,
                self.context,
                buffers.as_ptr(),
                buffers.len() as c_int,
            )
        };
        if status != VA_STATUS_SUCCESS {
            unsafe { (va.end_picture)(self.display, self.context) };
            self.destroy_buffers(&buffers);
            self.slot_use[slot] = SlotUse::Free;
            return Err(MediaError::Bitstream(format!(
                "送 HEVC 画面参数失败：{}",
                va.msg(status)
            )));
        }

        let mut slice_err: Option<String> = None;
        for (i, (sp, nal)) in prepared.iter().enumerate() {
            let param_buf = match self.create_buffer(VA_SLICE_PARAMETER_BUFFER_TYPE, as_bytes(sp)) {
                Ok(b) => b,
                Err(e) => {
                    slice_err = Some(format!("{e}"));
                    break;
                }
            };
            let data_buf = match self.create_buffer(VA_SLICE_DATA_BUFFER_TYPE, nal) {
                Ok(b) => b,
                Err(e) => {
                    self.destroy_buffers(&[param_buf]);
                    slice_err = Some(format!("{e}"));
                    break;
                }
            };
            let pair = [param_buf, data_buf];
            let status =
                unsafe { (va.render_picture)(self.display, self.context, pair.as_ptr(), 2) };
            self.destroy_buffers(&pair);
            if status != VA_STATUS_SUCCESS {
                slice_err = Some(format!("送第 {} 个 HEVC 切片失败：{}", i + 1, va.msg(status)));
                break;
            }
        }

        let end_status = unsafe { (va.end_picture)(self.display, self.context) };
        self.destroy_buffers(&buffers);
        if let Some(e) = slice_err {
            self.slot_use[slot] = SlotUse::Free;
            return Err(MediaError::Bitstream(e));
        }
        if end_status != VA_STATUS_SUCCESS {
            self.slot_use[slot] = SlotUse::Free;
            return Err(MediaError::Bitstream(format!(
                "vaEndPicture 失败：{}",
                va.msg(end_status)
            )));
        }

        // 更新 DPB：旧参考帧里只留下本图 RPS 列出的；当前图是参考帧才入 DPB
        let is_ref = h265::nal_is_reference(first.nal_type);
        let mut new_refs = refs.all.clone();
        if is_ref {
            new_refs.push(DpbRef { slot: slot as u32, poc: first.poc, long: false });
        }
        let old_refs = std::mem::replace(&mut self.dpb_refs, new_refs);
        for r in old_refs {
            if !self.dpb_refs.iter().any(|n| n.slot == r.slot) {
                self.release_ref_slot(r.slot);
            }
        }
        self.slot_use[slot] = match (is_ref, first.pic_output_flag) {
            (true, true) => SlotUse::ReferenceAndPending,
            (true, false) => SlotUse::Reference,
            (false, true) => SlotUse::PendingDisplay,
            (false, false) => SlotUse::Free,
        };
        if first.pic_output_flag {
            self.pending.push(PendingFrame { slot, poc: first.poc, pts_us: plan.pts_us });
            while self.pending.len() > self.reorder_window {
                self.bump_one(out)?;
            }
        }
        Ok(())
    }

    fn release_ref_slot(&mut self, slot: u32) {
        let Some(state) = self.slot_use.get_mut(slot as usize) else {
            return;
        };
        if *state == SlotUse::Decoding {
            return;
        }
        *state = if state.is_pending() { SlotUse::PendingDisplay } else { SlotUse::Free };
    }

    fn bump_one(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
        let Some(pos) = (0..self.pending.len()).min_by_key(|&i| self.pending[i].poc) else {
            return Err(MediaError::Bitstream("VA-API HEVC 显示队列是空的，没有可吐的帧".into()));
        };
        let frame = self.pending.remove(pos);
        if frame.poc < self.max_emitted_poc {
            tracing::warn!(
                "VA-API HEVC 显示顺序出现回退（POC {} 晚于 {} 才吐出）：重排窗口 {} 不够，画面顺序可能有一处错位",
                frame.poc,
                self.max_emitted_poc,
                self.reorder_window
            );
        }
        self.max_emitted_poc = self.max_emitted_poc.max(frame.poc);
        let idx = frame.slot;
        let nv12 = self.read_surface(self.slots[idx])?;
        self.slot_use[idx] = if self.slot_use[idx].is_reference() {
            SlotUse::Reference
        } else {
            SlotUse::Free
        };
        out.push(VideoFrame {
            width: self.display_width,
            height: self.display_height,
            pts_us: frame.pts_us,
            nv12,
        });
        Ok(())
    }

    fn flush_pending(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
        while !self.pending.is_empty() {
            self.bump_one(out)?;
        }
        Ok(())
    }

    fn create_buffer(&self, kind: VABufferType, data: &[u8]) -> Result<VABufferID> {
        let va = &self.libs.va;
        let mut id: VABufferID = 0;
        let status = unsafe {
            (va.create_buffer)(
                self.display,
                self.context,
                kind,
                data.len() as u32,
                1,
                data.as_ptr() as *const c_void,
                &mut id,
            )
        };
        if status != VA_STATUS_SUCCESS {
            return Err(MediaError::Io(format!(
                "建 VA 缓冲失败（类型 {kind}）：{}",
                va.msg(status)
            )));
        }
        Ok(id)
    }

    fn destroy_buffers(&self, ids: &[VABufferID]) {
        let va = &self.libs.va;
        for id in ids {
            unsafe {
                (va.destroy_buffer)(self.display, *id);
            }
        }
    }

    /// 把一张面读成**紧凑 NV12**（按 conformance window 裁边）。
    fn read_surface(&mut self, surface: VASurfaceID) -> Result<Vec<u8>> {
        let va = &self.libs.va;
        let status = unsafe { (va.sync_surface)(self.display, surface) };
        if status != VA_STATUS_SUCCESS {
            return Err(MediaError::Bitstream(format!(
                "等 HEVC 解码结果失败：{}",
                va.msg(status)
            )));
        }
        let mut surface_status: VASurfaceStatus = 0;
        let st = unsafe { (va.query_surface_status)(self.display, surface, &mut surface_status) };
        if st == VA_STATUS_SUCCESS && surface_status != VASURFACE_READY {
            return Err(MediaError::Bitstream(format!(
                "这张 HEVC 面还没准备好（状态 {surface_status}）"
            )));
        }

        let mut image = VaImage::default();
        let derive_status = unsafe { (va.derive_image)(self.display, surface, &mut image) };
        let derived_nv12 =
            derive_status == VA_STATUS_SUCCESS && image.format.fourcc == VA_FOURCC_NV12;
        if derive_status == VA_STATUS_SUCCESS && !derived_nv12 {
            unsafe { (va.destroy_image)(self.display, image.image_id) };
            image = VaImage::default();
        }
        if !derived_nv12 {
            if !self.derive_unavailable {
                self.derive_unavailable = true;
                tracing::info!(
                    "vaDeriveImage 不可用（{}），改走 vaCreateImage + vaGetImage",
                    va.msg(derive_status)
                );
            }
            image = VaImage::default();
            let format = VaImageFormat {
                fourcc: VA_FOURCC_NV12,
                byte_order: 1,
                bits_per_pixel: 12,
                ..VaImageFormat::default()
            };
            let st = unsafe {
                (va.create_image)(
                    self.display,
                    &format,
                    self.coded_width as c_int,
                    self.coded_height as c_int,
                    &mut image,
                )
            };
            if st != VA_STATUS_SUCCESS {
                return Err(MediaError::Bitstream(format!(
                    "建临时 HEVC 图像失败：{}",
                    va.msg(st)
                )));
            }
            let st = unsafe {
                (va.get_image)(
                    self.display,
                    surface,
                    0,
                    0,
                    self.coded_width,
                    self.coded_height,
                    image.image_id,
                )
            };
            if st != VA_STATUS_SUCCESS {
                unsafe { (va.destroy_image)(self.display, image.image_id) };
                return Err(MediaError::Bitstream(format!(
                    "把 HEVC 画面拷进临时图像失败：{}",
                    va.msg(st)
                )));
            }
        }

        let result = self.copy_image(&image);
        unsafe { (va.destroy_image)(self.display, image.image_id) };
        result
    }

    fn copy_image(&self, image: &VaImage) -> Result<Vec<u8>> {
        let va = &self.libs.va;
        let fmt = image.format.fourcc;
        if fmt != VA_FOURCC_NV12 {
            return Err(MediaError::Unsupported(format!(
                "驱动给的图像不是 NV12（fourcc {fmt:#x}），引擎对外只有 NV12"
            )));
        }
        if image.num_planes < 2 {
            return Err(MediaError::Bitstream("NV12 图像应当有两个平面".into()));
        }
        if (image.width as u32) < self.coded_width || (image.height as u32) < self.coded_height {
            return Err(MediaError::Bitstream(format!(
                "图像比面还小（{}x{} < {}x{}）",
                image.width, image.height, self.coded_width, self.coded_height
            )));
        }
        let mut base: *mut c_void = std::ptr::null_mut();
        let status = unsafe { (va.map_buffer)(self.display, image.buf, &mut base) };
        if status != VA_STATUS_SUCCESS || base.is_null() {
            return Err(MediaError::Io(format!("映射图像失败：{}", va.msg(status))));
        }
        let w = self.display_width as usize;
        let h = self.display_height as usize;
        let mut out = vec![0u8; VideoFrame::expected_len(self.display_width, self.display_height)];
        // HEVC conformance window 的偏移在解析层已换算成亮度像素：
        // 亮度平面按像素偏移；NV12 色度平面一行是 CbCr 交织（每 2 个亮度宽对应 2 字节），
        // 所以水平字节偏移 = crop_left（亮度像素数），垂直行偏移 = crop_top / 2。
        let y_x = self.crop_left as usize;
        let y_y = self.crop_top as usize;
        let c_x = self.crop_left as usize;
        let c_y = (self.crop_top / 2) as usize;
        let y_len = w * h;
        unsafe {
            let y_src = (base as *const u8).add(image.offsets[0] as usize);
            let y_pitch = image.pitches[0] as usize;
            for row in 0..h {
                let src = y_src.add((y_y + row) * y_pitch + y_x);
                std::ptr::copy_nonoverlapping(src, out.as_mut_ptr().add(row * w), w);
            }
            let c_src = (base as *const u8).add(image.offsets[1] as usize);
            let c_pitch = image.pitches[1] as usize;
            for row in 0..h / 2 {
                let src = c_src.add((c_y + row) * c_pitch + c_x);
                std::ptr::copy_nonoverlapping(src, out.as_mut_ptr().add(y_len + row * w), w);
            }
            (va.unmap_buffer)(self.display, image.buf);
        }
        Ok(out)
    }
}

/// 非均匀 tile 用 PPS 里解析出的宽高；均匀分布（或未填）时按规范公式算。
fn effective_tile_sizes(
    count: u32,
    uniform: bool,
    parsed: &[u32],
    total_ctbs: u32,
) -> Vec<u32> {
    if !uniform && parsed.len() == count as usize {
        return parsed.to_vec();
    }
    if count == 0 {
        return Vec::new();
    }
    (0..count)
        .map(|i| {
            let end = (i + 1) * total_ctbs / count;
            let start = i * total_ctbs / count;
            end.saturating_sub(start)
        })
        .collect()
}

fn resolve_refs_in_dpb(sps: &Sps, sh: &SliceHeader, old: &[DpbRef]) -> Result<ResolvedRefs> {
    let mask = (1i32 << sps.log2_max_pic_order_cnt_lsb) - 1;
    let intra = sh.is_intra_pic();
    // (slot, is_long)
    let mut matched: Vec<(u32, bool)> = Vec::new();
    let mut before: Vec<u32> = Vec::new();
    let mut after: Vec<u32> = Vec::new();
    let mut lt: Vec<u32> = Vec::new();
    let push_unique = |v: &mut Vec<u32>, slot: u32| {
        if !v.contains(&slot) {
            v.push(slot);
        }
    };

    for &(delta, used) in &sh.short_term_rps.entries {
        let target = sh.poc.wrapping_add(delta);
        if let Some(r) = old.iter().find(|r| r.poc == target) {
            if let Some(e) = matched.iter_mut().find(|(s, _)| *s == r.slot) {
                e.1 = false;
            } else {
                matched.push((r.slot, false));
            }
            if used {
                if delta < 0 {
                    push_unique(&mut before, r.slot);
                } else {
                    push_unique(&mut after, r.slot);
                }
            }
        } else if used && !intra {
            return Err(MediaError::Bitstream(format!(
                "HEVC 短参考帧缺失（当前 POC {}，要找的参考 POC {target}）：流可能不是从随机访问点开始的",
                sh.poc
            )));
        }
    }
    for l in &sh.long_term_rps {
        let found = old.iter().find(|r| {
            if l.poc_msb_present {
                r.poc == l.poc
            } else {
                (r.poc & mask) == (l.poc & mask) && r.poc != sh.poc
            }
        });
        if let Some(r) = found {
            if let Some(e) = matched.iter_mut().find(|(s, _)| *s == r.slot) {
                e.1 = true;
            } else {
                matched.push((r.slot, true));
            }
            if l.used {
                push_unique(&mut lt, r.slot);
            }
        } else if l.used && !intra {
            return Err(MediaError::Bitstream(format!(
                "HEVC 长参考帧缺失（当前 POC {}，要找的参考 POC {}）：流可能不是从随机访问点开始的",
                sh.poc, l.poc
            )));
        }
    }

    let all: Vec<DpbRef> = old
        .iter()
        .filter_map(|r| {
            matched
                .iter()
                .find(|(s, _)| *s == r.slot)
                .map(|(_, long)| DpbRef { slot: r.slot, poc: r.poc, long: *long || r.long })
        })
        .collect();
    if all.len() > 15 {
        return Err(MediaError::Unsupported(format!(
            "HEVC 参考帧数量 {} 超过 VA-API 的 15 上限",
            all.len()
        )));
    }
    if before.len() > 15 || after.len() > 15 || lt.len() > 15 {
        return Err(MediaError::Unsupported(format!(
            "HEVC 当前图参考帧集超出 VA-API 上限（前 {} / 后 {} / 长 {}）",
            before.len(),
            after.len(),
            lt.len()
        )));
    }
    Ok(ResolvedRefs { all, before, after, lt })
}

fn build_ref_lists_inner(refs: &ResolvedRefs, sh: &SliceHeader) -> Result<[[u8; 15]; 2]> {
    let mut lists = [[0xffu8; 15]; 2];
    if sh.slice_type == 2 {
        return Ok(lists);
    }
    let is_b = sh.slice_type == 0;
    if !is_b && sh.slice_type != 1 {
        return Err(MediaError::Bitstream(format!(
            "未知的 HEVC 切片类型（{}）",
            sh.slice_type
        )));
    }
    let list_count = if is_b { 2 } else { 1 };
    for (list_idx, out) in lists.iter_mut().enumerate().take(list_count) {
        let count = if list_idx == 0 {
            sh.num_ref_idx_l0_active as usize
        } else {
            sh.num_ref_idx_l1_active as usize
        };
        if count == 0 || count > 15 {
            return Err(MediaError::Bitstream(format!(
                "HEVC 参考帧列表数量非法（list {list_idx} = {count}）"
            )));
        }
        // L0: StCurrBefore → StCurrAfter → LtCurr；L1: After → Before → Lt
        let (first, second) = if list_idx == 0 {
            (&refs.before, &refs.after)
        } else {
            (&refs.after, &refs.before)
        };
        let mut candidates: Vec<u8> = Vec::new();
        for slot in first.iter().chain(second.iter()).chain(refs.lt.iter()) {
            let idx = refs.index_of(*slot);
            if idx == 0xff {
                return Err(MediaError::Bitstream(format!(
                    "HEVC 参考帧列表引用了不在 ReferenceFrames 里的面（slot {slot}）"
                )));
            }
            candidates.push(idx);
        }
        if candidates.is_empty() {
            return Err(MediaError::Bitstream(
                "HEVC P/B 切片的参考帧列表为空".into(),
            ));
        }
        // 按 8.3.4 构造 RefPicListTemp：不够时长就循环轮转候选列表（FFmpeg 同款）
        let mut temp: Vec<u8> = Vec::new();
        while temp.len() < count {
            let before_len = temp.len();
            for &idx in &candidates {
                if temp.len() >= 15 {
                    break;
                }
                temp.push(idx);
            }
            if temp.len() == before_len {
                return Err(MediaError::Bitstream(
                    "HEVC 参考帧列表构造不出足够的项".into(),
                ));
            }
        }
        if sh.rpl_modification_flag[list_idx] {
            for (i, out_slot) in out.iter_mut().enumerate().take(count) {
                let idx = sh.list_entry_lx[list_idx][i] as usize;
                if idx >= temp.len() {
                    return Err(MediaError::Bitstream(format!(
                        "HEVC 参考帧列表修改下标越界（list {list_idx}，{idx} >= {}）",
                        temp.len()
                    )));
                }
                *out_slot = temp[idx];
            }
        } else {
            for (i, out_slot) in out.iter_mut().enumerate().take(count) {
                *out_slot = temp[i];
            }
        }
    }
    Ok(lists)
}

impl crate::VideoDecoder for VaHevcDecoder {
    fn decode(&mut self, sample_avcc: &[u8], pts_us: i64) -> Result<Vec<VideoFrame>> {
        if sample_avcc.is_empty() {
            return Ok(Vec::new());
        }
        let nals = h265::split_length_prefixed(sample_avcc, self.nal_length_size)?;
        let mut out = Vec::new();
        let mut plan: Option<HevcPicturePlan> = None;
        for nal in nals {
            let Some(ty) = h265::nal_type(nal) else {
                continue;
            };
            match ty {
                NAL_VPS | NAL_AUD | NAL_EOS | NAL_EOB | NAL_FD | NAL_SEI_PREFIX | NAL_SEI_SUFFIX => {}
                NAL_SPS => {
                    let sps = Sps::parse(nal)?;
                    sps.check_supported()?;
                    self.set_sps(sps)?;
                }
                NAL_PPS => {
                    let sps_list = [self.sps.clone()];
                    let pps = Pps::parse(nal, &sps_list)?;
                    self.set_pps(pps)?;
                }
                t if h265::is_vcl(t) => {
                    let first_slice = h265::first_slice_segment_flag(nal)?;
                    if !first_slice {
                        if let Some(p) = plan.as_mut() {
                            let sh = h265::parse_slice_header(
                                nal,
                                std::slice::from_ref(&self.sps),
                                std::slice::from_ref(&self.pps),
                                &mut self.poc_state,
                            )?;
                            p.slices.push(SliceUnit { header: sh, nal: nal.to_vec() });
                        }
                        continue;
                    }
                    if let Some(prev) = plan.take() {
                        self.decode_picture(prev, &mut out)?;
                    }
                    let is_rasl = t == 8 || t == 9;
                    if !self.seen_first_picture {
                        self.seen_first_picture = true;
                        // 解码器新开且第一帧就是 CRA：属于随机访问，后面跟着的
                        // 前沿 RASL 图依赖上一 GOP 的参考帧，不能输出也不能解。
                        if t == NAL_CRA_NUT {
                            self.skip_rasl = true;
                        }
                        if is_rasl {
                            continue;
                        }
                    } else if self.skip_rasl {
                        if is_rasl {
                            if self.trace {
                                tracing::info!(
                                    "HEVC 随机访问：丢弃 CRA 前沿的 RASL 图（type {t}）"
                                );
                            }
                            continue;
                        }
                        self.skip_rasl = false;
                    }
                    let sh = h265::parse_slice_header(
                        nal,
                        std::slice::from_ref(&self.sps),
                        std::slice::from_ref(&self.pps),
                        &mut self.poc_state,
                    )?;
                    plan = Some(HevcPicturePlan {
                        header: sh.clone(),
                        slices: vec![SliceUnit { header: sh, nal: nal.to_vec() }],
                        pts_us,
                    });
                }
                _ => {}
            }
        }
        if let Some(plan) = plan {
            self.decode_picture(plan, &mut out)?;
        }
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        let mut out = Vec::new();
        self.flush_pending(&mut out)?;
        Ok(out)
    }

    fn backend(&self) -> &'static str {
        "vaapi-hevc"
    }
}

unsafe impl Send for VaHevcDecoder {}

impl Drop for VaHevcDecoder {
    fn drop(&mut self) {
        if self.display.is_null() {
            return;
        }
        self.teardown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picture_and_slice_bit_fields_follow_va_header() {
        // 用内嵌的 640x360 HEVC 样本做真实解析，再核对位域位置
        let hvcc = include_bytes!("../../tests/data/hevc2s/hvcc.bin");
        let parsed = Hvcc::parse(hvcc).unwrap();
        let sps = parsed.first_sps().unwrap();
        let pps = parsed.pps_for_current_sps().unwrap();
        let pf = pic_fields_value(sps, pps);
        assert_eq!(pf & 0x3, 1, "chroma_format_idc 占 bit0-1");
        assert_eq!((pf >> 8) & 1, pps.sign_data_hiding as u32, "sign_data_hiding bit8");
        assert_eq!((pf >> 9) & 1, pps.constrained_intra_pred as u32, "constrained_intra_pred bit9");
        assert_eq!((pf >> 10) & 1, pps.cu_qp_delta_enabled as u32, "cu_qp_delta_enabled bit10");
        assert_eq!((pf >> 11) & 1, pps.weighted_pred as u32, "weighted_pred bit11");
        assert_eq!((pf >> 12) & 1, pps.weighted_bipred as u32, "weighted_bipred bit12");
        assert_eq!((pf >> 14) & 1, pps.tiles_enabled as u32, "tiles_enabled bit14");
        assert_eq!((pf >> 15) & 1, pps.entropy_coding_sync_enabled as u32, "entropy_coding_sync bit15");

        let idr_nal = include_bytes!("../../tests/data/hevc2s/4.bin");
        let mut poc = PocState::new();
        let sh = h265::parse_slice_header(idr_nal, std::slice::from_ref(sps), std::slice::from_ref(pps), &mut poc).unwrap();
        let sp = slice_parsing_fields_value(sps, pps, &sh);
        assert_eq!(sp & 1, pps.lists_modification_present as u32, "lists_modification_present bit0");
        assert_eq!((sp >> 1) & 1, sps.long_term_ref_pics_present as u32, "long_term_ref_pics_present bit1");
        assert_eq!((sp >> 2) & 1, sps.temporal_mvp_enabled as u32, "sps_temporal_mvp_enabled bit2");
        assert_eq!((sp >> 3) & 1, pps.cabac_init_present as u32, "cabac_init_present bit3");
        assert_eq!((sp >> 7) & 1, sps.sao_enabled as u32, "sao_enabled bit7");
        assert_eq!((sp >> 11) & 1, 1, "IDR RapPicFlag");
        assert_eq!((sp >> 12) & 1, 1, "IDR IdrPicFlag");
        assert_eq!((sp >> 13) & 1, 1, "IDR IntraPicFlag");

        let lf = long_slice_flags_value(&sh, true);
        assert_eq!(lf & 1, 1, "LastSliceOfPic bit0");
        assert_eq!((lf >> 2) & 0x3, 2, "IDR 的 slice_type=I(2) 占 bit2-3");
        assert_eq!((lf >> 6) & 1, sh.slice_sao_luma as u32, "sao_luma bit6");
        assert_eq!((lf >> 7) & 1, sh.slice_sao_chroma as u32, "sao_chroma bit7");
        assert_eq!((lf >> 11) & 1, sh.slice_deblocking_filter_disabled as u32, "deblocking_disabled bit11");
        assert_eq!((lf >> 12) & 1, sh.collocated_from_l0 as u32, "collocated_from_l0 bit12");
    }

    #[test]
    fn sample_stream_resolves_dpb_and_reference_lists() {
        let hvcc = include_bytes!("../../tests/data/hevc2s/hvcc.bin");
        let par = Hvcc::parse(hvcc).unwrap();
        let sps = par.first_sps().unwrap().clone();
        let pps = par.pps_for_current_sps().unwrap().clone();
        let nals: [&[u8]; 8] = [
            include_bytes!("../../tests/data/hevc2s/4.bin"),
            include_bytes!("../../tests/data/hevc2s/5.bin"),
            include_bytes!("../../tests/data/hevc2s/6.bin"),
            include_bytes!("../../tests/data/hevc2s/7.bin"),
            include_bytes!("../../tests/data/hevc2s/8.bin"),
            include_bytes!("../../tests/data/hevc2s/9.bin"),
            include_bytes!("../../tests/data/hevc2s/10.bin"),
            include_bytes!("../../tests/data/hevc2s/11.bin"),
        ];
        let mut poc_state = PocState::new();
        let mut dpb: Vec<DpbRef> = Vec::new();
        let mut decoded: Vec<i32> = Vec::new();
        let mut lists_by_nal: Vec<Option<[[u8; 15]; 2]>> = Vec::new();
        let mut refs_by_nal: Vec<Vec<i32>> = Vec::new();

        for (i, n) in nals.iter().enumerate() {
            let sh = h265::parse_slice_header(n, &[sps.clone()], &[pps.clone()], &mut poc_state)
                .unwrap();
            decoded.push(sh.poc);
            let refs = resolve_refs_in_dpb(&sps, &sh, &dpb)
                .unwrap_or_else(|e| panic!("第 {i} 张图参考匹配失败：{e}"));
            refs_by_nal.push(refs.all.iter().map(|r| r.poc).collect());
            let lists = build_ref_lists_inner(&refs, &sh)
                .unwrap_or_else(|e| panic!("第 {i} 张图参考列表构造失败：{e}"));
            if sh.slice_type != 2 {
                for list in 0..if sh.slice_type == 0 { 2 } else { 1 } {
                    let count = if list == 0 {
                        sh.num_ref_idx_l0_active as usize
                    } else {
                        sh.num_ref_idx_l1_active as usize
                    };
                    for &entry in &lists[list][..count] {
                        assert!((entry as usize) < refs.all.len(), "第 {i} 张图列表项越界");
                    }
                }
            } else {
                assert_eq!(lists, [[0xff; 15]; 2], "I 切片的参考列表应全 0xFF");
            }
            lists_by_nal.push(Some(lists));

            // 模拟 decode_picture 的 DPB 更新（slot 用当前图序号代替真实面号）
            let mut new_refs = refs.all;
            if h265::nal_is_reference(sh.nal_type) {
                new_refs.push(DpbRef { slot: i as u32 + 100, poc: sh.poc, long: false });
            }
            dpb = new_refs;
        }

        assert_eq!(decoded, vec![0, 5, 3, 1, 2, 4, 10, 8]);
        // 第 2 张 P（POC 5）只参考 POC 0
        let p5 = lists_by_nal[1].unwrap();
        assert_eq!(p5[0][0] as usize, 0);
        assert_eq!(refs_by_nal[1], vec![0]);
        // 第 3 张 B（POC 3）：L0 先取前向 POC 0，L1 先取后向 POC 5
        assert_eq!(refs_by_nal[2], vec![0, 5]);
        let b3 = lists_by_nal[2].unwrap();
        assert_eq!(b3[0][0], 0, "L0[0] 指向 ReferenceFrames[0]（POC 0）");
        assert_eq!(b3[1][0], 1, "L1[0] 指向 ReferenceFrames[1]（POC 5）");
        // 第 7 张 P（POC 10）参考 POC 5/3/0，列表项都落在匹配出的参考帧集合内
        assert!(refs_by_nal[6].contains(&0) && refs_by_nal[6].contains(&5));
        assert_eq!(refs_by_nal[6].len(), 3);
        // 非参考图（type 0）不进入 DPB：POC 1 解完后，POC 2 的参考集合里没有 POC 1
        assert!(!refs_by_nal[4].contains(&1));
    }

    #[test]
    fn uniform_tile_sizes_split_ctb_grid() {
        assert_eq!(effective_tile_sizes(1, true, &[], 10), vec![10]);
        assert_eq!(effective_tile_sizes(2, true, &[], 10), vec![5, 5]);
        assert_eq!(effective_tile_sizes(3, true, &[], 10), vec![3, 3, 4]);
        assert_eq!(effective_tile_sizes(2, false, &[2, 8], 10), vec![2, 8]);
    }
}
