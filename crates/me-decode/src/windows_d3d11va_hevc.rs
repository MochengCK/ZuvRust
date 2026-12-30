//! Windows 硬解的 HEVC 通路：**D3D11VA**。
//!
//! 和 [`super::d3d11va`]（H.264）同构：D3D11VA 是 VLD 接口，参考帧、POC 重排、
//! 缩放矩阵与参考帧集由 [`crate::h265`] 解析，这里把它们翻译成
//! `DXVA_PicParams_HEVC` / `DXVA_Qmatrix_HEVC` / `DXVA_Slice_HEVC_Short` 喂给驱动。
//!
//! HEVC 的 D3D11VA 切片控制只有 `Short` 一种形态（没有 H.264 的 Long 版本）：
//! 驱动自己从码流里解析切片头，我们只需要给出每片在 Annex-B 缓冲里的偏移与长度。
//! 画面参数里的 `RefPicSetStCurrBefore/After/LtCurr` 是当前图 RPS 里
//! `used_by_curr_pic` 为 1 的参考帧在 `RefPicList` 中的下标（FFmpeg `dxva2_hevc.c`
//! 的口径）。
//!
//! 面池尺寸与 H.264 相同；HEVC 的 D3D11VA 规范要求解码纹理按 128 像素对齐
//! （编码尺寸本身可以不是 128 的倍数），读回时按 SPS 的 conformance window 裁边。

use std::ffi::c_void;
use std::sync::OnceLock;

use me_core::{MediaError, Result};

use crate::h265::{self, Pps, SliceHeader, Sps, NAL_AUD, NAL_EOS, NAL_EOB, NAL_FD, NAL_PPS, NAL_SEI_PREFIX, NAL_SEI_SUFFIX, NAL_SPS, NAL_VPS};
use crate::VideoFrame;

use super::{
    query_interface, release, slot, Guid, DxgiSampleDesc, D3d11Texture2DDesc,
    D3D11CreateDevice, D3D11_CREATE_DEVICE_VIDEO_SUPPORT, D3D11_CPU_ACCESS_READ, D3D11_MAP_READ,
    D3D11_SDK_VERSION, D3D11_USAGE_STAGING, D3D_DRIVER_TYPE_HARDWARE, DXGI_FORMAT_NV12,
};

// ── 接口 IID / GUID ──────────────────────────────────────────────────────────

const IID_ID3D11_VIDEO_DEVICE: Guid = Guid {
    data1: 0x10ec4d5b,
    data2: 0x975a,
    data3: 0x4689,
    data4: [0xb9, 0xe4, 0xd0, 0xaa, 0xc3, 0x0f, 0xe3, 0x33],
};
const IID_ID3D11_VIDEO_CONTEXT: Guid = Guid {
    data1: 0x61f21c45,
    data2: 0x3c0e,
    data3: 0x4a74,
    data4: [0x9c, 0xea, 0x67, 0x10, 0x0d, 0x9a, 0xd5, 0xe4],
};
/// `D3D11_DECODER_PROFILE_HEVC_VLD_MAIN`（= DXVA2_ModeHEVC_VLD_Main）。
const PROFILE_HEVC_VLD_MAIN: Guid = Guid {
    data1: 0x5b11d51b,
    data2: 0x2f4c,
    data3: 0x4452,
    data4: [0xbc, 0xc3, 0x09, 0xf2, 0xa1, 0x16, 0x0c, 0xc0],
};

const D3D11_USAGE_DEFAULT: u32 = 0;
const D3D11_BIND_SHADER_RESOURCE: u32 = 0x8;
const D3D11_BIND_DECODER: u32 = 0x200;
const D3D11_VDOV_DIMENSION_TEXTURE2D: u32 = 1;

const D3D11_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS: u32 = 0;
const D3D11_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX: u32 = 4;
const D3D11_VIDEO_DECODER_BUFFER_SLICE_CONTROL: u32 = 5;
const D3D11_VIDEO_DECODER_BUFFER_BITSTREAM: u32 = 6;

const E_PENDING: u32 = 0x8000_000A;
const MAX_REORDER_WINDOW: u32 = 8;
const NAL_CRA_NUT: u8 = 21;

// ── D3D11VA 的 C 结构体（值取自 d3d11.h / dxva.h） ───────────────────────────

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct D3d11VideoDecoderDesc {
    guid: Guid,
    sample_width: u32,
    sample_height: u32,
    output_format: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct D3d11VideoDecoderConfig {
    guid_config_bitstream_encryption: Guid,
    guid_config_mbcontrol_encryption: Guid,
    guid_config_resid_diff_encryption: Guid,
    config_bitstream_raw: u32,
    config_mbcontrol_raster_order: u32,
    config_resid_diff_host: u32,
    config_spatial_resid8: u32,
    config_resid8_subtraction: u32,
    config_spatial_host8or9_clipping: u32,
    config_spatial_resid_interleaved: u32,
    config_intra_resid_unsigned: u32,
    config_resid_diff_accelerator: u32,
    config_host_inverse_scan: u32,
    config_specific_idct: u32,
    config4_grouped_coefs: u32,
    config_min_render_target_buff_count: u16,
    config_decoder_specific: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct D3d11VideoDecoderOutputViewDesc {
    decode_profile: Guid,
    view_dimension: u32,
    array_slice: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct D3d11EncryptedBlockInfo {
    num_encrypted_bytes_at_beginning: u32,
    num_bytes_in_skip_pattern: u32,
    num_bytes_in_encrypt_pattern: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct D3d11VideoDecoderBufferDesc {
    buffer_type: u32,
    buffer_index: u32,
    data_offset: u32,
    data_size: u32,
    first_mb_address: u32,
    num_mbs_in_buffer: u32,
    width: u32,
    height: u32,
    stride: u32,
    reserved_bits: u32,
    iv: *mut c_void,
    iv_size: u32,
    partial_encryption: i32,
    encrypted_block_info: D3d11EncryptedBlockInfo,
}

// DXVA 的 HEVC 结构体也是 `#pragma pack(1)`。
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct DxvaPicParamsHevc {
    pic_width_in_min_cbs_y: u16,
    pic_height_in_min_cbs_y: u16,
    w_format_and_sequence_info_flags: u16,
    curr_pic: u8,
    sps_max_dec_pic_buffering_minus1: u8,
    log2_min_luma_coding_block_size_minus3: u8,
    log2_diff_max_min_luma_coding_block_size: u8,
    log2_min_transform_block_size_minus2: u8,
    log2_diff_max_min_transform_block_size: u8,
    max_transform_hierarchy_depth_inter: u8,
    max_transform_hierarchy_depth_intra: u8,
    num_short_term_ref_pic_sets: u8,
    num_long_term_ref_pics_sps: u8,
    num_ref_idx_l0_default_active_minus1: u8,
    num_ref_idx_l1_default_active_minus1: u8,
    init_qp_minus26: i8,
    uc_num_delta_pocs_of_ref_rps_idx: u8,
    w_num_bits_for_short_term_rps_in_slice: u16,
    reserved_bits2: u16,
    dw_coding_param_tool_flags: u32,
    dw_coding_setting_picture_property_flags: u32,
    pps_cb_qp_offset: i8,
    pps_cr_qp_offset: i8,
    num_tile_columns_minus1: u8,
    num_tile_rows_minus1: u8,
    column_width_minus1: [u16; 19],
    row_height_minus1: [u16; 21],
    diff_cu_qp_delta_depth: u8,
    pps_beta_offset_div2: i8,
    pps_tc_offset_div2: i8,
    log2_parallel_merge_level_minus2: u8,
    curr_pic_order_cnt_val: i32,
    ref_pic_list: [u8; 15],
    reserved_bits5: u8,
    pic_order_cnt_val_list: [i32; 15],
    ref_pic_set_st_curr_before: [u8; 8],
    ref_pic_set_st_curr_after: [u8; 8],
    ref_pic_set_lt_curr: [u8; 8],
    reserved_bits6: u16,
    reserved_bits7: u16,
    status_report_feedback_number: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct DxvaQmatrixHevc {
    uc_scaling_lists0: [[u8; 16]; 6],
    uc_scaling_lists1: [[u8; 64]; 6],
    uc_scaling_lists2: [[u8; 64]; 6],
    uc_scaling_lists3: [[u8; 64]; 2],
    uc_scaling_list_dc_coef_size_id2: [u8; 6],
    uc_scaling_list_dc_coef_size_id3: [u8; 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct DxvaSliceHevcShort {
    bsnalunit_data_location: u32,
    slice_bytes_in_buffer: u32,
    w_bad_slice_chopping: u16,
}

const _: () = {
    assert!(std::mem::size_of::<D3d11VideoDecoderConfig>() == 100);
    assert!(std::mem::size_of::<D3d11VideoDecoderOutputViewDesc>() == 24);
    assert!(std::mem::size_of::<DxvaPicParamsHevc>() == 232);
    assert!(std::mem::size_of::<DxvaQmatrixHevc>() == 1000);
    assert!(std::mem::size_of::<DxvaSliceHevcShort>() == 10);
};

unsafe fn zeroed<T>() -> T {
    std::mem::zeroed()
}

fn as_bytes<T>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(value as *const T as *const u8, std::mem::size_of::<T>()) }
}

// ── 底层调用小工具（与 H.264 的 d3d11va 模块同一套 vtable 槽位） ──────────────

unsafe fn create_video_device() -> Option<(*mut c_void, *mut c_void)> {
    let levels = [0xb000u32, 0xa100, 0xa000, 0x9300, 0x9100];
    let mut device: *mut c_void = std::ptr::null_mut();
    let mut context: *mut c_void = std::ptr::null_mut();
    let hr = D3D11CreateDevice(
        std::ptr::null_mut(),
        D3D_DRIVER_TYPE_HARDWARE,
        std::ptr::null_mut(),
        D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
        levels.as_ptr(),
        levels.len() as u32,
        D3D11_SDK_VERSION,
        &mut device,
        std::ptr::null_mut(),
        &mut context,
    );
    if hr != 0 || device.is_null() || context.is_null() {
        if !device.is_null() {
            release(device);
        }
        if !context.is_null() {
            release(context);
        }
        return None;
    }
    Some((device, context))
}

unsafe fn vd_profile_count(vd: *mut c_void) -> u32 {
    let f: unsafe extern "system" fn(*mut c_void) -> u32 = slot(vd, 11);
    f(vd)
}

unsafe fn vd_profile(vd: *mut c_void, index: u32, out: &mut Guid) -> i32 {
    let f: unsafe extern "system" fn(*mut c_void, u32, *mut Guid) -> i32 = slot(vd, 12);
    f(vd, index, out as *mut Guid)
}

unsafe fn vd_check_format(vd: *mut c_void, profile: &Guid, format: u32, ok: &mut i32) -> i32 {
    let f: unsafe extern "system" fn(*mut c_void, *const Guid, u32, *mut i32) -> i32 = slot(vd, 13);
    f(vd, profile as *const Guid, format, ok as *mut i32)
}

unsafe fn vd_config_count(vd: *mut c_void, desc: &D3d11VideoDecoderDesc, count: &mut u32) -> i32 {
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3d11VideoDecoderDesc,
        *mut u32,
    ) -> i32 = slot(vd, 14);
    f(vd, desc as *const _, count as *mut u32)
}

unsafe fn vd_config(
    vd: *mut c_void,
    desc: &D3d11VideoDecoderDesc,
    index: u32,
    out: &mut D3d11VideoDecoderConfig,
) -> i32 {
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3d11VideoDecoderDesc,
        u32,
        *mut D3d11VideoDecoderConfig,
    ) -> i32 = slot(vd, 15);
    f(vd, desc as *const _, index, out as *mut _)
}

unsafe fn vd_create_output_view(
    vd: *mut c_void,
    texture: *mut c_void,
    desc: &D3d11VideoDecoderOutputViewDesc,
    out: &mut *mut c_void,
) -> i32 {
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *const D3d11VideoDecoderOutputViewDesc,
        *mut *mut c_void,
    ) -> i32 = slot(vd, 7);
    f(vd, texture, desc as *const _, out as *mut *mut c_void)
}

unsafe fn vd_create_decoder(
    vd: *mut c_void,
    desc: &D3d11VideoDecoderDesc,
    config: &D3d11VideoDecoderConfig,
    out: &mut *mut c_void,
) -> i32 {
    let f: unsafe extern "system" fn(
        *mut c_void,
        *const D3d11VideoDecoderDesc,
        *const D3d11VideoDecoderConfig,
        *mut *mut c_void,
    ) -> i32 = slot(vd, 3);
    f(vd, desc as *const _, config as *const _, out as *mut *mut c_void)
}

unsafe fn vc_get_decoder_buffer(
    vc: *mut c_void,
    decoder: *mut c_void,
    kind: u32,
    size: &mut u32,
    data: &mut *mut c_void,
) -> i32 {
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        u32,
        *mut u32,
        *mut *mut c_void,
    ) -> i32 = slot(vc, 7);
    f(vc, decoder, kind, size as *mut u32, data as *mut *mut c_void)
}

unsafe fn vc_release_decoder_buffer(vc: *mut c_void, decoder: *mut c_void, kind: u32) -> i32 {
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) -> i32 = slot(vc, 8);
    f(vc, decoder, kind)
}

unsafe fn vc_begin_frame(
    vc: *mut c_void,
    decoder: *mut c_void,
    view: *mut c_void,
) -> i32 {
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, u32, *const c_void) -> i32 =
        slot(vc, 9);
    f(vc, decoder, view, 0, std::ptr::null())
}

unsafe fn vc_end_frame(vc: *mut c_void, decoder: *mut c_void) -> i32 {
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32 = slot(vc, 10);
    f(vc, decoder)
}

unsafe fn vc_submit(
    vc: *mut c_void,
    decoder: *mut c_void,
    descs: &[D3d11VideoDecoderBufferDesc],
) -> i32 {
    let f: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        u32,
        *const D3d11VideoDecoderBufferDesc,
    ) -> i32 = slot(vc, 11);
    f(vc, decoder, descs.len() as u32, descs.as_ptr())
}

/// 探一次 D3D11VA 有没有 HEVC Main VLD 硬解（失败一律当"没有"）。
pub(super) fn probe() -> bool {
    static PROBE: OnceLock<bool> = OnceLock::new();
    *PROBE.get_or_init(|| {
        super::ensure_com();
        unsafe {
            let Some((device, context)) = create_video_device() else {
                tracing::info!("D3D11 视频设备建不起来（没有 GPU 或驱动不支持视频加速）");
                return false;
            };
            let Some(vd) = query_interface(device, &IID_ID3D11_VIDEO_DEVICE) else {
                release(context);
                release(device);
                tracing::info!("D3D11 设备没有视频设备接口（没有硬件视频解码能力）");
                return false;
            };
            let mut available = false;
            for i in 0..vd_profile_count(vd) {
                let mut profile = Guid::default();
                if vd_profile(vd, i, &mut profile) != 0 || profile != PROFILE_HEVC_VLD_MAIN {
                    continue;
                }
                let mut fmt_ok = 0i32;
                if vd_check_format(vd, &profile, DXGI_FORMAT_NV12, &mut fmt_ok) == 0 && fmt_ok != 0 {
                    available = true;
                    break;
                }
            }
            release(vd);
            release(context);
            release(device);
            if available {
                tracing::info!("D3D11VA 硬件 HEVC 解码可用");
            } else {
                tracing::info!("D3D11VA 没有 HEVC Main VLD 解码配置");
            }
            available
        }
    })
}

// ── 解码器 ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotUse {
    Free,
    Decoding,
    Reference,
    PendingDisplay,
    ReferenceAndPending,
}

impl SlotUse {
    fn is_reference(self) -> bool {
        matches!(self, SlotUse::Reference | SlotUse::ReferenceAndPending)
    }

    fn is_pending(self) -> bool {
        matches!(self, SlotUse::PendingDisplay | SlotUse::ReferenceAndPending)
    }

    fn free(self) -> bool {
        self == SlotUse::Free
    }
}

struct PicturePlan {
    header: SliceHeader,
    slices: Vec<Vec<u8>>,
    pts_us: i64,
}

struct PendingFrame {
    slot: usize,
    poc: i32,
    pts_us: i64,
}

/// 一帧仍被后续图当作参考的旧图（对应 D3D11 纹理数组的一个 slice）。
#[derive(Debug, Clone, Copy)]
struct DpbRef {
    slot: u32,
    poc: i32,
    long: bool,
}

struct ResolvedRefs {
    /// 写进 `RefPicList[15]` 的顺序（旧参考帧，按 DPB 顺序）
    all: Vec<DpbRef>,
    before: [u8; 8],
    after: [u8; 8],
    lt_curr: [u8; 8],
}

fn align128(v: u32) -> u32 {
    (v + 127) & !127
}

pub struct D3d11VaHevcDecoder {
    device: *mut c_void,
    context: *mut c_void,
    video_device: *mut c_void,
    video_context: *mut c_void,
    texture: *mut c_void,
    views: Vec<*mut c_void>,
    decoder: *mut c_void,
    #[allow(dead_code)]
    decoder_config: D3d11VideoDecoderConfig,
    staging: *mut c_void,
    /// 编码尺寸（D3D11_VIDEO_DECODER_DESC 与面参数用）
    coded_width: u32,
    coded_height: u32,
    /// 解码纹理对齐后的尺寸（HEVC 规范要求 128 像素对齐）
    aligned_width: u32,
    aligned_height: u32,
    display_width: u32,
    display_height: u32,
    crop_left: u32,
    crop_top: u32,
    sps: Sps,
    pps: Pps,
    nal_length_size: usize,
    poc_state: h265::PocState,
    /// 上一张图解码后留在 DPB 里的参考帧（**不含**当前正在解的这一张）
    dpb_refs: Vec<DpbRef>,
    pending: Vec<PendingFrame>,
    reorder_window: usize,
    slot_use: Vec<SlotUse>,
    max_emitted_poc: i32,
    feedback_number: u32,
    trace: bool,
    /// 随机访问从 CRA 开始时，后面的 RASL 前沿图必须丢弃（8.3.1）
    skip_rasl: bool,
    seen_first_picture: bool,
}

impl D3d11VaHevcDecoder {
    pub fn open(hvcc: &[u8]) -> Result<Self> {
        super::ensure_com();
        let parsed = h265::Hvcc::parse(hvcc)?;
        let sps = parsed.first_sps()?.clone();
        sps.check_supported()?;
        let pps = parsed.pps_for_current_sps()?.clone();
        let reorder_window = (sps.max_num_reorder_pics as usize).min(MAX_REORDER_WINDOW as usize);
        let mut dec = Self {
            device: std::ptr::null_mut(),
            context: std::ptr::null_mut(),
            video_device: std::ptr::null_mut(),
            video_context: std::ptr::null_mut(),
            texture: std::ptr::null_mut(),
            views: Vec::new(),
            decoder: std::ptr::null_mut(),
            decoder_config: unsafe { zeroed() },
            staging: std::ptr::null_mut(),
            coded_width: sps.width,
            coded_height: sps.height,
            aligned_width: align128(sps.width),
            aligned_height: align128(sps.height),
            display_width: sps.display_width,
            display_height: sps.display_height,
            crop_left: sps.crop_left,
            crop_top: sps.crop_top,
            sps,
            pps,
            nal_length_size: parsed.nal_length_size,
            poc_state: h265::PocState::new(),
            dpb_refs: Vec::new(),
            pending: Vec::new(),
            reorder_window,
            slot_use: Vec::new(),
            max_emitted_poc: i32::MIN,
            feedback_number: 0,
            trace: std::env::var_os("ME_D3D11VA_TRACE").is_some(),
            skip_rasl: false,
            seen_first_picture: false,
        };
        if let Err(e) = dec.init() {
            dec.teardown();
            return Err(e);
        }
        Ok(dec)
    }

    fn init(&mut self) -> Result<()> {
        unsafe {
            let (device, context) = create_video_device().ok_or_else(|| {
                MediaError::Unsupported(
                    "D3D11 视频设备建不起来（这台机器没有可用的 GPU 视频加速）".into(),
                )
            })?;
            self.device = device;
            self.context = context;
            let vd = query_interface(device, &IID_ID3D11_VIDEO_DEVICE)
                .ok_or_else(|| MediaError::Unsupported("D3D11 设备没有视频设备接口".into()))?;
            self.video_device = vd;
            let vc = query_interface(context, &IID_ID3D11_VIDEO_CONTEXT)
                .ok_or_else(|| MediaError::Unsupported("D3D11 设备没有视频上下文接口".into()))?;
            self.video_context = vc;

            let mut fmt_ok = 0i32;
            if vd_check_format(vd, &PROFILE_HEVC_VLD_MAIN, DXGI_FORMAT_NV12, &mut fmt_ok) != 0
                || fmt_ok == 0
            {
                return Err(MediaError::Unsupported(
                    "这台机器的 D3D11 视频设备不支持 HEVC Main VLD（NV12）解码".into(),
                ));
            }

            let desc = D3d11VideoDecoderDesc {
                guid: PROFILE_HEVC_VLD_MAIN,
                sample_width: self.coded_width,
                sample_height: self.coded_height,
                output_format: DXGI_FORMAT_NV12,
            };
            let mut count = 0u32;
            let hr = vd_config_count(vd, &desc, &mut count);
            if hr != 0 || count == 0 {
                return Err(MediaError::Unsupported(format!(
                    "D3D11VA 取不到 HEVC 解码配置（{:#x}）",
                    hr as u32
                )));
            }
            let mut chosen: Option<D3d11VideoDecoderConfig> = None;
            for i in 0..count {
                let mut c = zeroed::<D3d11VideoDecoderConfig>();
                if vd_config(vd, &desc, i, &mut c) != 0 {
                    continue;
                }
                // HEVC DXVA 只有短切片控制；对应 ConfigBitstreamRaw=1。
                if c.config_bitstream_raw == 1 {
                    let no_encrypt = c.guid_config_bitstream_encryption == Guid::default();
                    if chosen.is_none() || no_encrypt {
                        chosen = Some(c);
                    }
                    if no_encrypt {
                        break;
                    }
                }
            }
            let config = chosen.ok_or_else(|| {
                MediaError::Unsupported(
                    "D3D11VA 驱动没有提供 HEVC 解码配置（ConfigBitstreamRaw=1）".into(),
                )
            })?;

            let pool = (self.sps.max_dec_pic_buffering as usize + self.reorder_window + 3)
                .clamp(6, 20);
            let create_texture: unsafe extern "system" fn(
                *mut c_void,
                *const D3d11Texture2DDesc,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = slot(device, 5);
            let tex_desc = D3d11Texture2DDesc {
                width: self.aligned_width,
                height: self.aligned_height,
                mip_levels: 1,
                array_size: pool as u32,
                format: DXGI_FORMAT_NV12,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_DECODER | D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let mut texture: *mut c_void = std::ptr::null_mut();
            let hr = create_texture(device, &tex_desc, std::ptr::null(), &mut texture);
            if hr != 0 || texture.is_null() {
                return Err(MediaError::Unsupported(format!(
                    "D3D11VA 建 {} 张 {}x{} NV12 解码纹理失败（{:#x}）",
                    pool, self.aligned_width, self.aligned_height, hr as u32
                )));
            }
            self.texture = texture;

            for i in 0..pool {
                let view_desc = D3d11VideoDecoderOutputViewDesc {
                    decode_profile: PROFILE_HEVC_VLD_MAIN,
                    view_dimension: D3D11_VDOV_DIMENSION_TEXTURE2D,
                    array_slice: i as u32,
                };
                let mut view: *mut c_void = std::ptr::null_mut();
                let hr = vd_create_output_view(vd, texture, &view_desc, &mut view);
                if hr != 0 || view.is_null() {
                    return Err(MediaError::Unsupported(format!(
                        "D3D11VA 建第 {} 个 HEVC 输出视图失败（{:#x}）",
                        i,
                        hr as u32
                    )));
                }
                self.views.push(view);
            }

            let mut decoder: *mut c_void = std::ptr::null_mut();
            let hr = vd_create_decoder(vd, &desc, &config, &mut decoder);
            if hr != 0 || decoder.is_null() {
                return Err(MediaError::Unsupported(format!(
                    "D3D11VA 建 HEVC 解码器失败（{:#x}）",
                    hr as u32
                )));
            }
            self.decoder = decoder;
            self.decoder_config = config;
            self.slot_use = vec![SlotUse::Free; pool];

            let staging_desc = D3d11Texture2DDesc {
                width: self.aligned_width,
                height: self.aligned_height,
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_NV12,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_STAGING,
                bind_flags: 0,
                cpu_access_flags: D3D11_CPU_ACCESS_READ,
                misc_flags: 0,
            };
            let mut staging: *mut c_void = std::ptr::null_mut();
            let hr = create_texture(device, &staging_desc, std::ptr::null(), &mut staging);
            if hr != 0 || staging.is_null() {
                return Err(MediaError::Unsupported(format!(
                    "D3D11VA 建 HEVC 读回 staging 纹理失败（{:#x}）",
                    hr as u32
                )));
            }
            self.staging = staging;

            if self.trace {
                tracing::info!(
                    "D3D11VA HEVC 解码器：编码 {}x{}（纹理 {}x{}，显示 {}x{}）面池 {} 张 / 重排窗口 {}",
                    self.coded_width,
                    self.coded_height,
                    self.aligned_width,
                    self.aligned_height,
                    self.display_width,
                    self.display_height,
                    pool,
                    self.reorder_window
                );
            }
            Ok(())
        }
    }

    fn teardown(&mut self) {
        unsafe {
            if !self.decoder.is_null() {
                release(self.decoder);
                self.decoder = std::ptr::null_mut();
            }
            if !self.staging.is_null() {
                release(self.staging);
                self.staging = std::ptr::null_mut();
            }
            for v in self.views.drain(..) {
                release(v);
            }
            if !self.texture.is_null() {
                release(self.texture);
                self.texture = std::ptr::null_mut();
            }
            if !self.video_context.is_null() {
                release(self.video_context);
                self.video_context = std::ptr::null_mut();
            }
            if !self.video_device.is_null() {
                release(self.video_device);
                self.video_device = std::ptr::null_mut();
            }
            if !self.context.is_null() {
                release(self.context);
                self.context = std::ptr::null_mut();
            }
            if !self.device.is_null() {
                release(self.device);
                self.device = std::ptr::null_mut();
            }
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
                "D3D11VA 面池全被参考帧占住且没有待显示帧可挤：参考帧记账出错".into(),
            ));
        }
        self.bump_one(out)?;
        let idx = self
            .slot_use
            .iter()
            .position(|s| s.free())
            .ok_or_else(|| MediaError::Bitstream("D3D11VA 腾不出空面（不该发生）".into()))?;
        self.slot_use[idx] = SlotUse::Decoding;
        Ok(idx)
    }

    /// 按当前图的 RPS 去 DPB 里匹配旧参考帧，并算出 DXVA 需要的三个下标数组。
    fn resolve_refs(&self, sh: &SliceHeader) -> Result<ResolvedRefs> {
        let mask = (1i32 << self.sps.log2_max_pic_order_cnt_lsb) - 1;
        let old = &self.dpb_refs;
        // (slot, is_long)
        let mut matched: Vec<(u32, bool)> = Vec::new();
        let mut before_slots: Vec<u32> = Vec::new();
        let mut after_slots: Vec<u32> = Vec::new();
        let mut lt_slots: Vec<u32> = Vec::new();
        let mut push_unique = |v: &mut Vec<u32>, slot: u32| {
            if !v.contains(&slot) {
                v.push(slot);
            }
        };

        for &(delta, used) in &sh.short_term_rps.entries {
            let target = sh.poc.wrapping_add(delta);
            if let Some(r) = old.iter().find(|r| r.poc == target) {
                if let Some(e) = matched.iter_mut().find(|(s, _)| *s == r.slot) {
                    e.1 = false; // 短参考帧不是长期参考
                } else {
                    matched.push((r.slot, false));
                }
                if used {
                    if delta < 0 {
                        push_unique(&mut before_slots, r.slot);
                    } else {
                        push_unique(&mut after_slots, r.slot);
                    }
                }
            } else if used {
                return Err(MediaError::Bitstream(format!(
                    "HEVC 短参考帧缺失（当前 POC {}，要找的参考 POC {target}）：流可能不是从随机访问点开始的",
                    sh.poc
                )));
            }
        }
        for lt in &sh.long_term_rps {
            let found = old.iter().find(|r| {
                if lt.poc_msb_present {
                    r.poc == lt.poc
                } else {
                    (r.poc & mask) == (lt.poc & mask) && r.poc != sh.poc
                }
            });
            if let Some(r) = found {
                if let Some(e) = matched.iter_mut().find(|(s, _)| *s == r.slot) {
                    e.1 = true;
                } else {
                    matched.push((r.slot, true));
                }
                if lt.used {
                    push_unique(&mut lt_slots, r.slot);
                }
            } else if lt.used {
                return Err(MediaError::Bitstream(format!(
                    "HEVC 长参考帧缺失（当前 POC {}，要找的参考 POC {}）：流可能不是从随机访问点开始的",
                    sh.poc, lt.poc
                )));
            }
        }

        let all: Vec<DpbRef> = old
            .iter()
            .filter_map(|r| {
                matched.iter().find(|(s, _)| *s == r.slot).map(|(_, long)| DpbRef {
                    slot: r.slot,
                    poc: r.poc,
                    long: *long,
                })
            })
            .collect();
        if all.len() > 15 {
            return Err(MediaError::Unsupported(format!(
                "HEVC 参考帧数量 {} 超过 DXVA 的 15 上限",
                all.len()
            )));
        }
        if before_slots.len() > 8 || after_slots.len() > 8 || lt_slots.len() > 8 {
            return Err(MediaError::Unsupported(format!(
                "HEVC 当前图的参考帧集超出 DXVA 数组上限（前 {} / 后 {} / 长 {}）",
                before_slots.len(),
                after_slots.len(),
                lt_slots.len()
            )));
        }
        let index_of = |slot: u32| -> u8 {
            all.iter().position(|r| r.slot == slot).map(|i| i as u8).unwrap_or(0xff)
        };
        let mut before = [0xffu8; 8];
        let mut after = [0xffu8; 8];
        let mut lt_curr = [0xffu8; 8];
        for (i, slot) in before_slots.iter().enumerate() {
            before[i] = index_of(*slot);
        }
        for (i, slot) in after_slots.iter().enumerate() {
            after[i] = index_of(*slot);
        }
        for (i, slot) in lt_slots.iter().enumerate() {
            lt_curr[i] = index_of(*slot);
        }
        Ok(ResolvedRefs { all, before, after, lt_curr })
    }

    fn picture_params(
        &mut self,
        slot: u32,
        sh: &SliceHeader,
        refs: &ResolvedRefs,
    ) -> Result<DxvaPicParamsHevc> {
        self.feedback_number = self.feedback_number.wrapping_add(1).max(1);
        let feedback_number = self.feedback_number;
        let sps = &self.sps;
        let pps = &self.pps;
        let mut pp = unsafe { zeroed::<DxvaPicParamsHevc>() };
        pp.pic_width_in_min_cbs_y = sps.min_cb_width as u16;
        pp.pic_height_in_min_cbs_y = sps.min_cb_height as u16;
        let mut seq = 0u16;
        seq |= (sps.chroma_format_idc as u16 & 0x3) << 0;
        seq |= (sps.separate_colour_plane as u16) << 2;
        seq |= ((sps.bit_depth_luma.saturating_sub(8)) as u16 & 0x7) << 3;
        seq |= ((sps.bit_depth_chroma.saturating_sub(8)) as u16 & 0x7) << 6;
        seq |= ((sps.log2_max_pic_order_cnt_lsb.saturating_sub(4)) as u16 & 0xF) << 9;
        pp.w_format_and_sequence_info_flags = seq;
        pp.curr_pic = ((slot as u8) & 0x7f) | 0x80;
        if slot >= 0x7f {
            return Err(MediaError::Bitstream(format!("D3D11VA 面下标越界（{slot}）")));
        }
        pp.sps_max_dec_pic_buffering_minus1 = sps.max_dec_pic_buffering_minus1();
        pp.log2_min_luma_coding_block_size_minus3 = (sps.log2_min_cb_size - 3) as u8;
        pp.log2_diff_max_min_luma_coding_block_size = sps.log2_diff_max_min_cb as u8;
        pp.log2_min_transform_block_size_minus2 = (sps.log2_min_tb_size - 2) as u8;
        pp.log2_diff_max_min_transform_block_size = sps.log2_diff_max_min_tb as u8;
        pp.max_transform_hierarchy_depth_inter = sps.max_transform_hierarchy_depth_inter as u8;
        pp.max_transform_hierarchy_depth_intra = sps.max_transform_hierarchy_depth_intra as u8;
        pp.num_short_term_ref_pic_sets = sps.short_term_rps.len().min(255) as u8;
        pp.num_long_term_ref_pics_sps = sps.num_long_term_ref_pics_sps.min(255) as u8;
        pp.num_ref_idx_l0_default_active_minus1 =
            pps.num_ref_idx_l0_default_active.saturating_sub(1).min(255) as u8;
        pp.num_ref_idx_l1_default_active_minus1 =
            pps.num_ref_idx_l1_default_active.saturating_sub(1).min(255) as u8;
        pp.init_qp_minus26 = pps.pic_init_qp_minus26;
        if sh.using_slice_rps {
            pp.uc_num_delta_pocs_of_ref_rps_idx = sh.st_rps_ref_delta_pocs;
            pp.w_num_bits_for_short_term_rps_in_slice = sh.st_rps_bits;
        }

        let mut tool = 0u32;
        tool |= (sps.scaling_list_enabled as u32) << 0;
        tool |= (sps.amp_enabled as u32) << 1;
        tool |= (sps.sao_enabled as u32) << 2;
        tool |= (sps.pcm.is_some() as u32) << 3;
        if let Some(p) = &sps.pcm {
            tool |= (p.bit_depth_luma_minus1 as u32 & 0xF) << 4;
            tool |= (p.bit_depth_chroma_minus1 as u32 & 0xF) << 8;
            tool |= (p.log2_min_pcm_cb_size_minus3 as u32 & 0x3) << 12;
            tool |= (p.log2_diff_max_min_pcm_cb_size as u32 & 0x3) << 14;
            tool |= (p.loop_filter_disabled as u32) << 16;
        }
        tool |= (sps.long_term_ref_pics_present as u32) << 17;
        tool |= (sps.temporal_mvp_enabled as u32) << 18;
        tool |= (sps.strong_intra_smoothing as u32) << 19;
        tool |= (pps.dependent_slice_segments_enabled as u32) << 20;
        tool |= (pps.output_flag_present as u32) << 21;
        tool |= ((pps.num_extra_slice_header_bits as u32) & 0x7) << 22;
        tool |= (pps.sign_data_hiding as u32) << 25;
        tool |= (pps.cabac_init_present as u32) << 26;
        pp.dw_coding_param_tool_flags = tool;

        let mut pic = 0u32;
        pic |= (pps.constrained_intra_pred as u32) << 0;
        pic |= (pps.transform_skip_enabled as u32) << 1;
        pic |= (pps.cu_qp_delta_enabled as u32) << 2;
        pic |= (pps.chroma_qp_offsets_present as u32) << 3;
        pic |= (pps.weighted_pred as u32) << 4;
        pic |= (pps.weighted_bipred as u32) << 5;
        pic |= (pps.transquant_bypass_enabled as u32) << 6;
        pic |= (pps.tiles_enabled as u32) << 7;
        pic |= (pps.entropy_coding_sync_enabled as u32) << 8;
        pic |= (pps.uniform_spacing as u32) << 9;
        pic |= ((pps.tiles_enabled && pps.loop_filter_across_tiles_enabled) as u32) << 10;
        pic |= (pps.seq_loop_filter_across_slices_enabled as u32) << 11;
        pic |= (pps.deblocking_filter_override_enabled as u32) << 12;
        pic |= (pps.disable_dbf as u32) << 13;
        pic |= (pps.lists_modification_present as u32) << 14;
        pic |= (pps.slice_header_extension_present as u32) << 15;
        pic |= (sh.is_irap() as u32) << 16;
        pic |= (sh.is_idr() as u32) << 17;
        pic |= (sh.is_intra_pic() as u32) << 18;
        pp.dw_coding_setting_picture_property_flags = pic;

        pp.pps_cb_qp_offset = pps.cb_qp_offset;
        pp.pps_cr_qp_offset = pps.cr_qp_offset;
        if pps.tiles_enabled {
            if pps.num_tile_columns > 20 || pps.num_tile_rows > 22 {
                return Err(MediaError::Unsupported(format!(
                    "HEVC 的 tile 网格过大（{}x{}），超出 DXVA 结构体数组",
                    pps.num_tile_columns, pps.num_tile_rows
                )));
            }
            pp.num_tile_columns_minus1 = (pps.num_tile_columns - 1) as u8;
            pp.num_tile_rows_minus1 = (pps.num_tile_rows - 1) as u8;
            if !pps.uniform_spacing {
                let mut cols = [0u16; 19];
                for (i, w) in pps.column_widths.iter().take(19).enumerate() {
                    cols[i] = w.saturating_sub(1).min(u16::MAX as u32) as u16;
                }
                let mut rows = [0u16; 21];
                for (i, h) in pps.row_heights.iter().take(21).enumerate() {
                    rows[i] = h.saturating_sub(1).min(u16::MAX as u32) as u16;
                }
                unsafe {
                    std::ptr::write_unaligned(std::ptr::addr_of_mut!(pp.column_width_minus1), cols);
                    std::ptr::write_unaligned(std::ptr::addr_of_mut!(pp.row_height_minus1), rows);
                }
            }
        }
        pp.diff_cu_qp_delta_depth = pps.diff_cu_qp_delta_depth;
        pp.pps_beta_offset_div2 = pps.beta_offset_div2;
        pp.pps_tc_offset_div2 = pps.tc_offset_div2;
        pp.log2_parallel_merge_level_minus2 = pps.log2_parallel_merge_level_minus2;
        pp.curr_pic_order_cnt_val = sh.poc;

        let mut ref_pic_list = [0xffu8; 15];
        let mut poc_list = [0i32; 15];
        for (i, r) in refs.all.iter().take(15).enumerate() {
            if r.slot >= 0x7f {
                return Err(MediaError::Bitstream(format!(
                    "D3D11VA 参考面下标越界（{}）",
                    r.slot
                )));
            }
            ref_pic_list[i] = (r.slot as u8 & 0x7f) | ((r.long as u8) << 7);
            poc_list[i] = r.poc;
        }
        unsafe {
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(pp.ref_pic_list), ref_pic_list);
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(pp.pic_order_cnt_val_list), poc_list);
            std::ptr::write_unaligned(
                std::ptr::addr_of_mut!(pp.ref_pic_set_st_curr_before),
                refs.before,
            );
            std::ptr::write_unaligned(
                std::ptr::addr_of_mut!(pp.ref_pic_set_st_curr_after),
                refs.after,
            );
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(pp.ref_pic_set_lt_curr), refs.lt_curr);
        }
        pp.reserved_bits5 = 0;
        pp.reserved_bits6 = 0;
        pp.reserved_bits7 = 0;
        pp.status_report_feedback_number = feedback_number;
        Ok(pp)
    }

    fn qmatrix(&self) -> DxvaQmatrixHevc {
        let sl = self.pps.effective_scaling(&self.sps);
        let mut qm = unsafe { zeroed::<DxvaQmatrixHevc>() };
        let mut q0 = [[0u8; 16]; 6];
        let mut q1 = [[0u8; 64]; 6];
        let mut q2 = [[0u8; 64]; 6];
        let mut q3 = [[0u8; 64]; 2];
        let mut dc2 = [0u8; 6];
        let mut dc3 = [0u8; 2];
        for i in 0..6 {
            for j in 0..16 {
                let pos = 4 * h265_diag_y4(j) + h265_diag_x4(j);
                q0[i][j] = sl.sl[0][i][pos];
            }
            for j in 0..64 {
                let pos = 8 * h265_diag_y8(j) + h265_diag_x8(j);
                q1[i][j] = sl.sl[1][i][pos];
                q2[i][j] = sl.sl[2][i][pos];
                if i < 2 {
                    q3[i][j] = sl.sl[3][i * 3][pos];
                }
            }
            dc2[i] = sl.dc[0][i];
            if i < 2 {
                dc3[i] = sl.dc[1][i * 3];
            }
        }
        unsafe {
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(qm.uc_scaling_lists0), q0);
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(qm.uc_scaling_lists1), q1);
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(qm.uc_scaling_lists2), q2);
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(qm.uc_scaling_lists3), q3);
            std::ptr::write_unaligned(
                std::ptr::addr_of_mut!(qm.uc_scaling_list_dc_coef_size_id2),
                dc2,
            );
            std::ptr::write_unaligned(
                std::ptr::addr_of_mut!(qm.uc_scaling_list_dc_coef_size_id3),
                dc3,
            );
        }
        qm
    }

    fn upload_buffer(
        &self,
        kind: u32,
        data: &[u8],
        desc: &mut D3d11VideoDecoderBufferDesc,
    ) -> Result<()> {
        unsafe {
            let mut size = 0u32;
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let hr = vc_get_decoder_buffer(
                self.video_context,
                self.decoder,
                kind,
                &mut size,
                &mut ptr,
            );
            if hr != 0 || ptr.is_null() {
                return Err(MediaError::Io(format!(
                    "D3D11VA GetDecoderBuffer（类型 {kind}）失败（{:#x}）",
                    hr as u32
                )));
            }
            let mut result = Ok(());
            if data.len() > size as usize {
                result = Err(MediaError::Io(format!(
                    "D3D11VA 缓冲 {kind} 太小（要 {} 字节，只有 {size} 字节）",
                    data.len()
                )));
            } else if !data.is_empty() {
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
                *desc = zeroed::<D3d11VideoDecoderBufferDesc>();
                desc.buffer_type = kind;
                desc.data_size = data.len() as u32;
                // FFmpeg 对 HEVC 的 bitstream / slice control 也填 0
                desc.num_mbs_in_buffer = 0;
            }
            let rel = vc_release_decoder_buffer(self.video_context, self.decoder, kind);
            if result.is_ok() && rel != 0 {
                result = Err(MediaError::Io(format!(
                    "D3D11VA ReleaseDecoderBuffer（类型 {kind}）失败（{:#x}）",
                    rel as u32
                )));
            }
            result
        }
    }

    fn submit_picture(
        &mut self,
        slot: usize,
        pp: &DxvaPicParamsHevc,
        qm: Option<&DxvaQmatrixHevc>,
        bitstream: &[u8],
        slices: &[DxvaSliceHevcShort],
    ) -> Result<()> {
        unsafe {
            let view = *self
                .views
                .get(slot)
                .ok_or_else(|| MediaError::Bitstream("D3D11VA 输出视图下标越界".into()))?;
            let mut hr = vc_begin_frame(self.video_context, self.decoder, view);
            let mut tries = 0;
            while hr as u32 == E_PENDING && tries < 50 {
                std::thread::sleep(std::time::Duration::from_millis(2));
                hr = vc_begin_frame(self.video_context, self.decoder, view);
                tries += 1;
            }
            if hr != 0 {
                return Err(MediaError::Bitstream(format!(
                    "D3D11VA DecoderBeginFrame 失败（{:#x}）",
                    hr as u32
                )));
            }
            let mut result: Result<()> = Ok(());
            let mut descs: Vec<D3d11VideoDecoderBufferDesc> = Vec::with_capacity(4);
            // 顺序照 FFmpeg dxva2：画面参数 →（有缩放矩阵时）量化矩阵 → 码流 → 切片控制。
            let mut pp_desc = zeroed::<D3d11VideoDecoderBufferDesc>();
            if let Err(e) = self.upload_buffer(
                D3D11_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS,
                as_bytes(pp),
                &mut pp_desc,
            ) {
                result = Err(e);
            }
            descs.push(pp_desc);
            if let Some(qm) = qm {
                let mut qm_desc = zeroed::<D3d11VideoDecoderBufferDesc>();
                if result.is_ok() {
                    if let Err(e) = self.upload_buffer(
                        D3D11_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX,
                        as_bytes(qm),
                        &mut qm_desc,
                    ) {
                        result = Err(e);
                    }
                }
                descs.push(qm_desc);
            }
            let mut bs_desc = zeroed::<D3d11VideoDecoderBufferDesc>();
            if result.is_ok() {
                if let Err(e) = self.upload_buffer(
                    D3D11_VIDEO_DECODER_BUFFER_BITSTREAM,
                    bitstream,
                    &mut bs_desc,
                ) {
                    result = Err(e);
                }
            }
            descs.push(bs_desc);
            let mut sc_desc = zeroed::<D3d11VideoDecoderBufferDesc>();
            if result.is_ok() {
                let slice_bytes = std::slice::from_raw_parts(
                    slices.as_ptr() as *const u8,
                    slices.len() * std::mem::size_of::<DxvaSliceHevcShort>(),
                );
                if let Err(e) = self.upload_buffer(
                    D3D11_VIDEO_DECODER_BUFFER_SLICE_CONTROL,
                    slice_bytes,
                    &mut sc_desc,
                ) {
                    result = Err(e);
                }
            }
            descs.push(sc_desc);
            if result.is_ok() {
                let hr = vc_submit(self.video_context, self.decoder, &descs);
                if hr != 0 {
                    result = Err(MediaError::Bitstream(format!(
                        "D3D11VA SubmitDecoderBuffers 失败（{:#x}）",
                        hr as u32
                    )));
                }
            }
            let end_hr = vc_end_frame(self.video_context, self.decoder);
            if result.is_ok() && end_hr != 0 {
                result = Err(MediaError::Bitstream(format!(
                    "D3D11VA DecoderEndFrame 失败（{:#x}）",
                    end_hr as u32
                )));
            }
            result
        }
    }

    fn decode_picture(&mut self, plan: PicturePlan, out: &mut Vec<VideoFrame>) -> Result<()> {
        let first = plan.header.clone();
        if self.pps.id != first.pps_id {
            return Err(MediaError::Bitstream(format!(
                "切片引用了没见过的 PPS（id {}）",
                first.pps_id
            )));
        }
        // 随机访问点：IDR / BLA 总在刷新；新开解码器直接落在 CRA 上时也一样
        // （此时 `skip_rasl` 为真，CRA 的 RASL 前沿图已经在 `decode` 里被丢弃）。
        if first.is_idr()
            || h265::is_bla(first.nal_type)
            || (first.nal_type == NAL_CRA_NUT && self.skip_rasl)
        {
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
        let pp = match self.picture_params(slot as u32, &first, &refs) {
            Ok(v) => v,
            Err(e) => {
                self.slot_use[slot] = SlotUse::Free;
                return Err(e);
            }
        };
        let qm = if self.sps.scaling_list_enabled {
            Some(self.qmatrix())
        } else {
            None
        };

        let mut bitstream: Vec<u8> = Vec::new();
        let mut slices: Vec<DxvaSliceHevcShort> = Vec::with_capacity(plan.slices.len());
        for nal in &plan.slices {
            let mut sc = unsafe { zeroed::<DxvaSliceHevcShort>() };
            sc.bsnalunit_data_location = bitstream.len() as u32;
            sc.slice_bytes_in_buffer = (3 + nal.len()) as u32;
            sc.w_bad_slice_chopping = 0;
            bitstream.extend_from_slice(&[0, 0, 1]);
            bitstream.extend_from_slice(nal);
            slices.push(sc);
        }
        if slices.is_empty() {
            self.slot_use[slot] = SlotUse::Free;
            return Err(MediaError::Bitstream("这一张 HEVC 图没有任何切片".into()));
        }
        // 末尾补到 128 字节对齐（至少补齐 1 字节；不足部分计入最后一个切片）
        let padding = 128 - (bitstream.len() & 127);
        if let Some(last) = slices.last_mut() {
            last.slice_bytes_in_buffer += padding as u32;
        }
        bitstream.resize(bitstream.len() + padding, 0);

        if let Err(e) = self.submit_picture(slot, &pp, qm.as_ref(), &bitstream, &slices) {
            self.slot_use[slot] = SlotUse::Free;
            return Err(e);
        }

        // 更新 DPB：旧参考帧里只留下本图 RPS 列出的，再把当前图（短参考）放进去。
        let mut new_refs = refs.all.clone();
        new_refs.push(DpbRef { slot: slot as u32, poc: first.poc, long: false });
        let old_refs = std::mem::replace(&mut self.dpb_refs, new_refs);
        for r in old_refs {
            if !self.dpb_refs.iter().any(|n| n.slot == r.slot) {
                self.release_ref_slot(r.slot);
            }
        }
        self.slot_use[slot] = if first.pic_output_flag {
            SlotUse::ReferenceAndPending
        } else {
            SlotUse::Reference
        };
        if first.pic_output_flag {
            self.pending.push(PendingFrame {
                slot,
                poc: first.poc,
                pts_us: plan.pts_us,
            });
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
        *state = if state.is_pending() {
            SlotUse::PendingDisplay
        } else {
            SlotUse::Free
        };
    }

    fn bump_one(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
        let Some(pos) = (0..self.pending.len()).min_by_key(|&i| self.pending[i].poc) else {
            return Err(MediaError::Bitstream("D3D11VA 显示队列是空的，没有可吐的帧".into()));
        };
        let frame = self.pending.remove(pos);
        if frame.poc < self.max_emitted_poc {
            tracing::warn!(
                "D3D11VA HEVC 显示顺序出现回退（POC {} 晚于 {} 才吐出）：重排窗口 {} 不够，画面顺序可能有一处错位",
                frame.poc,
                self.max_emitted_poc,
                self.reorder_window
            );
        }
        self.max_emitted_poc = self.max_emitted_poc.max(frame.poc);
        let idx = frame.slot;
        let nv12 = self.read_surface(idx)?;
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

    /// 把纹理数组的一个 slice 拷到 staging 再读成紧凑 NV12（按 conformance window 裁边）。
    fn read_surface(&mut self, slot_index: usize) -> Result<Vec<u8>> {
        unsafe {
            let copy_subresource: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                u32,
                u32,
                u32,
                u32,
                *mut c_void,
                u32,
                *const c_void,
            ) = slot(self.context, 46);
            copy_subresource(
                self.context,
                self.staging,
                0,
                0,
                0,
                0,
                self.texture,
                slot_index as u32,
                std::ptr::null(),
            );
            let map: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                u32,
                u32,
                u32,
                *mut super::D3d11MappedSubresource,
            ) -> i32 = slot(self.context, 14);
            let mut mapped = super::D3d11MappedSubresource::default();
            let hr = map(self.context, self.staging, 0, D3D11_MAP_READ, 0, &mut mapped);
            if hr != 0 || mapped.data.is_null() {
                return Err(MediaError::Io(format!(
                    "D3D11VA 映射 staging 纹理失败（{:#x}）",
                    hr as u32
                )));
            }
            let unmap: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = slot(self.context, 15);
            let w = self.display_width as usize;
            let h = self.display_height as usize;
            let src_w = self.aligned_width as usize;
            let src_h = self.aligned_height as usize;
            let row_pitch = mapped.row_pitch as usize;
            let mut out = vec![0u8; VideoFrame::expected_len(self.display_width, self.display_height)];
            let result = (|| -> Result<()> {
                let y_x = self.crop_left as usize;
                let y_y = self.crop_top as usize;
                let c_x = self.crop_left as usize / 2;
                let c_y = self.crop_top as usize / 2;
                if w == 0
                    || h == 0
                    || y_x + w > src_w
                    || y_y + h > src_h
                    || c_x + w / 2 > src_w / 2
                    || c_y + h / 2 > src_h / 2
                    || row_pitch < src_w
                {
                    return Err(MediaError::Bitstream(format!(
                        "D3D11VA HEVC 解码尺寸不对（纹理 {src_w}x{src_h}，显示 {w}x{h}，裁剪 {}+{}）",
                        self.crop_left, self.crop_top
                    )));
                }
                let src = mapped.data as *const u8;
                // NV12 的色度平面紧跟在完整亮度平面之后，两平面共用 RowPitch。
                let chroma = src.add(row_pitch * src_h);
                for row in 0..h {
                    std::ptr::copy_nonoverlapping(
                        src.add((y_y + row) * row_pitch + y_x),
                        out.as_mut_ptr().add(row * w),
                        w,
                    );
                }
                let y_len = w * h;
                for row in 0..h / 2 {
                    std::ptr::copy_nonoverlapping(
                        chroma.add((c_y + row) * row_pitch + c_x),
                        out.as_mut_ptr().add(y_len + row * w),
                        w,
                    );
                }
                Ok(())
            })();
            unmap(self.context, self.staging, 0);
            result?;
            Ok(out)
        }
    }
}

impl crate::VideoDecoder for D3d11VaHevcDecoder {
    fn decode(&mut self, sample_avcc: &[u8], pts_us: i64) -> Result<Vec<VideoFrame>> {
        if sample_avcc.is_empty() {
            return Ok(Vec::new());
        }
        let nals = h265::split_length_prefixed(sample_avcc, self.nal_length_size)?;
        let mut out = Vec::new();
        let mut plan: Option<PicturePlan> = None;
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
                            p.slices.push(nal.to_vec());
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
                                tracing::info!("HEVC 随机访问：丢弃 CRA 前沿的 RASL 图（type {t}）");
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
                    plan = Some(PicturePlan {
                        header: sh,
                        slices: vec![nal.to_vec()],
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
        "d3d11va"
    }
}

unsafe impl Send for D3d11VaHevcDecoder {}

impl Drop for D3d11VaHevcDecoder {
    fn drop(&mut self) {
        self.teardown();
    }
}

// 对角扫描坐标（与 h265.rs 里缩放矩阵解析用的表一致；这里再放一份是为了
// 不把内部表暴露成公共 API；两处一致性由 h265 的单元测试约束）。
fn h265_diag_x4(i: usize) -> usize {
    [0usize, 0, 1, 0, 1, 2, 0, 1, 2, 3, 1, 2, 3, 2, 3, 3][i]
}
fn h265_diag_y4(i: usize) -> usize {
    [0usize, 1, 0, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 3, 2, 3][i]
}
fn h265_diag_x8(i: usize) -> usize {
    [
        0usize, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5,
        6, 0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7, 3, 4, 5, 6, 7, 4,
        5, 6, 7, 5, 6, 7, 6, 7, 7,
    ][i]
}
fn h265_diag_y8(i: usize) -> usize {
    [
        0usize, 1, 0, 2, 1, 0, 3, 2, 1, 0, 4, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0, 6, 5, 4, 3, 2, 1,
        0, 7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 7, 6, 5, 4, 3, 2, 7, 6, 5, 4, 3, 7,
        6, 5, 4, 7, 6, 5, 7, 6, 7,
    ][i]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_guid_matches_dxva_header() {
        assert_eq!(PROFILE_HEVC_VLD_MAIN.data1, 0x5b11_d51b);
        assert_eq!(PROFILE_HEVC_VLD_MAIN.data4, [0xbc, 0xc3, 0x09, 0xf2, 0xa1, 0x16, 0x0c, 0xc0]);
    }
}
