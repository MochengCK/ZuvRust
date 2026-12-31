//! Windows 硬解的第二条通路：**Direct3D 11 Video（D3D11VA）**。
//!
//! 为什么除了 Media Foundation 还要它：很多机器（典型是 Boot Camp 的 Intel 核显、
//! 没装厂商媒体组件的驱动）只注册了 MF 的 H.264 **编码器**，硬件解码器 MFT 根本
//! 不在 MFTEnumEx(HARDWARE) 里；但 D3D11 视频设备仍然暴露
//! `D3D11_DECODER_PROFILE_H264_VLD_NOFGT`。这时走 D3D11VA 才能真正用上硬解。
//!
//! 分工与 Linux 的 VA-API 完全同构：D3D11VA 也是 VLD 入口 —— 切片头、参考帧列表
//! （8.2.4 / MMCO / 长期参考 / 跳号）和 POC 重排由 [`crate::h264`] 负责，这里只把
//! 它们翻译成 DXVA 的结构体并喂给驱动。面池规则也沿用 VA-API 那套：
//! 参考帧/待显示面不能复用，池子不够时先把显示队头吐出去。

use std::ffi::c_void;
use std::sync::OnceLock;

use me_core::{MediaError, Result};

use crate::h264::{
    self, Config, Dpb, PocState, RefPic, SliceHeader, NAL_AUD, NAL_PPS, NAL_SEI, NAL_SPS,
};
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
/// `D3D11_DECODER_PROFILE_H264_VLD_NOFGT`（= DXVA2_ModeH264_E 的 D3D11 名）。
const PROFILE_H264_VLD_NOFGT: Guid = Guid {
    data1: 0x1b81be68,
    data2: 0xa0c7,
    data3: 0x11d3,
    data4: [0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5],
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

// ── D3D11VA 的 C 结构体（值取自 d3d11.h / dxva.h）────────────────────────────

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

// DXVA 的 H.264 结构体全部是 `#pragma pack(1)`：字段必须紧凑对齐，不能按自然对齐。
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct DxvaPicParamsH264 {
    frame_width_in_mbs_minus1: u16,
    frame_height_in_mbs_minus1: u16,
    curr_pic: u8,
    num_ref_frames: u8,
    w_bit_fields: u16,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    reserved16_bits: u16,
    status_report_feedback_number: u32,
    ref_frame_list: [u8; 16],
    curr_field_order_cnt: [i32; 2],
    field_order_cnt_list: [[i32; 2]; 16],
    pic_init_qs_minus26: i8,
    chroma_qp_index_offset: i8,
    second_chroma_qp_index_offset: i8,
    continuation_flag: u8,
    pic_init_qp_minus26: i8,
    num_ref_idx_l0_active_minus1: u8,
    num_ref_idx_l1_active_minus1: u8,
    reserved8_bits_a: u8,
    frame_num_list: [u16; 16],
    used_for_reference_flags: u32,
    non_existing_frame_flags: u16,
    frame_num: u16,
    log2_max_frame_num_minus4: u8,
    pic_order_cnt_type: u8,
    log2_max_pic_order_cnt_lsb_minus4: u8,
    delta_pic_order_always_zero_flag: u8,
    direct_8x8_inference_flag: u8,
    entropy_coding_mode_flag: u8,
    pic_order_present_flag: u8,
    num_slice_groups_minus1: u8,
    slice_group_map_type: u8,
    deblocking_filter_control_present_flag: u8,
    redundant_pic_cnt_present_flag: u8,
    reserved8_bits_b: u8,
    slice_group_change_rate_minus1: u16,
    slice_group_map: [u8; 810],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct DxvaQmatrixH264 {
    scaling_lists_4x4: [[u8; 16]; 6],
    scaling_lists_8x8: [[u8; 64]; 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct DxvaSliceH264Long {
    bsnalunit_data_location: u32,
    slice_bytes_in_buffer: u32,
    bad_slice_chopping: u16,
    first_mb_in_slice: u16,
    num_mbs_for_slice: u16,
    bit_offset_to_slice_data: u16,
    slice_type: u8,
    luma_log2_weight_denom: u8,
    chroma_log2_weight_denom: u8,
    num_ref_idx_l0_active_minus1: u8,
    num_ref_idx_l1_active_minus1: u8,
    slice_alpha_c0_offset_div2: i8,
    slice_beta_offset_div2: i8,
    reserved8_bits: u8,
    ref_pic_list: [[u8; 32]; 2],
    weights: [[[[i16; 2]; 3]; 32]; 2],
    slice_qs_delta: i8,
    slice_qp_delta: i8,
    redundant_pic_cnt: u8,
    direct_spatial_mv_pred_flag: u8,
    cabac_init_idc: u8,
    disable_deblocking_filter_idc: u8,
    slice_id: u16,
}

const _: () = {
    assert!(std::mem::size_of::<D3d11VideoDecoderConfig>() == 100);
    assert!(std::mem::size_of::<D3d11VideoDecoderOutputViewDesc>() == 24);
    assert!(std::mem::size_of::<DxvaPicParamsH264>() == 1040);
    assert!(std::mem::size_of::<DxvaQmatrixH264>() == 224);
    assert!(std::mem::size_of::<DxvaSliceH264Long>() == 864);
};

unsafe fn zeroed<T>() -> T {
    std::mem::zeroed()
}

fn as_bytes<T>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(value as *const T as *const u8, std::mem::size_of::<T>()) }
}

// ── 底层调用小工具 ───────────────────────────────────────────────────────────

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

/// 探一次 D3D11VA 有没有 H.264 VLD 硬解（只用于能力汇报，失败一律当"没有"）。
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
                if vd_profile(vd, i, &mut profile) != 0 || profile != PROFILE_H264_VLD_NOFGT {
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
                tracing::info!("D3D11VA 硬件 H.264 解码可用");
            } else {
                tracing::info!("D3D11VA 没有 H.264 VLD 解码配置");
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

pub struct D3d11VaDecoder {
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
    coded_width: u32,
    coded_height: u32,
    display_width: u32,
    display_height: u32,
    crop_left_units: u32,
    crop_top_units: u32,
    sps: h264::Sps,
    pps: h264::Pps,
    nal_length_size: usize,
    poc: PocState,
    dpb: Dpb,
    pending: Vec<PendingFrame>,
    reorder_window: usize,
    slot_use: Vec<SlotUse>,
    max_emitted_poc: i32,
    feedback_number: u32,
    trace: bool,
}

impl D3d11VaDecoder {
    pub fn open(avcc: &[u8]) -> Result<Self> {
        super::ensure_com();
        let cfg = Config::parse(avcc)?;
        cfg.sps.check_supported()?;
        cfg.pps.check_supported()?;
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
            coded_width: cfg.sps.coded_width(),
            coded_height: cfg.sps.coded_height(),
            display_width: cfg.sps.width(),
            display_height: cfg.sps.height(),
            crop_left_units: cfg.sps.crop_left,
            crop_top_units: cfg.sps.crop_top,
            reorder_window: cfg.sps.max_num_reorder_frames().min(MAX_REORDER_WINDOW) as usize,
            sps: cfg.sps.clone(),
            pps: cfg.pps.clone(),
            nal_length_size: cfg.nal_length_size,
            poc: PocState::new(),
            dpb: Dpb::default(),
            pending: Vec::new(),
            slot_use: Vec::new(),
            max_emitted_poc: i32::MIN,
            feedback_number: 0,
            trace: std::env::var_os("ME_D3D11VA_TRACE").is_some(),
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
                MediaError::Unsupported("D3D11 视频设备建不起来（这台机器没有可用的 GPU 视频加速）".into())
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
            if vd_check_format(vd, &PROFILE_H264_VLD_NOFGT, DXGI_FORMAT_NV12, &mut fmt_ok) != 0
                || fmt_ok == 0
            {
                return Err(MediaError::Unsupported(
                    "这台机器的 D3D11 视频设备不支持 H.264 VLD（NV12）解码".into(),
                ));
            }

            let desc = D3d11VideoDecoderDesc {
                guid: PROFILE_H264_VLD_NOFGT,
                sample_width: self.coded_width,
                sample_height: self.coded_height,
                output_format: DXGI_FORMAT_NV12,
            };
            let mut count = 0u32;
            let hr = vd_config_count(vd, &desc, &mut count);
            if hr != 0 || count == 0 {
                return Err(MediaError::Unsupported(format!(
                    "D3D11VA 取不到 H.264 解码配置（{:#x}）",
                    hr as u32
                )));
            }
            let mut chosen: Option<D3d11VideoDecoderConfig> = None;
            for i in 0..count {
                let mut c = zeroed::<D3d11VideoDecoderConfig>();
                if vd_config(vd, &desc, i, &mut c) != 0 {
                    continue;
                }
                // 长切片控制（ConfigBitstreamRaw=1）才能逐切片传参考列表与权重。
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
                    "D3D11VA 驱动没有提供 H.264 长切片控制（ConfigBitstreamRaw=1）解码配置".into(),
                )
            })?;

            let pool = (self.sps.max_num_ref_frames as usize + self.reorder_window + 3).clamp(6, 20);
            let create_texture: unsafe extern "system" fn(
                *mut c_void,
                *const D3d11Texture2DDesc,
                *const c_void,
                *mut *mut c_void,
            ) -> i32 = slot(device, 5);
            let tex_desc = D3d11Texture2DDesc {
                width: self.coded_width,
                height: self.coded_height,
                mip_levels: 1,
                array_size: pool as u32,
                format: DXGI_FORMAT_NV12,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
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
                    pool, self.coded_width, self.coded_height, hr as u32
                )));
            }
            self.texture = texture;

            for i in 0..pool {
                let view_desc = D3d11VideoDecoderOutputViewDesc {
                    decode_profile: PROFILE_H264_VLD_NOFGT,
                    view_dimension: D3D11_VDOV_DIMENSION_TEXTURE2D,
                    array_slice: i as u32,
                };
                let mut view: *mut c_void = std::ptr::null_mut();
                let hr = vd_create_output_view(vd, texture, &view_desc, &mut view);
                if hr != 0 || view.is_null() {
                    return Err(MediaError::Unsupported(format!(
                        "D3D11VA 建第 {} 个解码输出视图失败（{:#x}）",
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
                    "D3D11VA 建 H.264 解码器失败（{:#x}）",
                    hr as u32
                )));
            }
            self.decoder = decoder;
            self.decoder_config = config;
            self.slot_use = vec![SlotUse::Free; pool];

            let staging_desc = D3d11Texture2DDesc {
                width: self.coded_width,
                height: self.coded_height,
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_NV12,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: D3D11_USAGE_STAGING,
                bind_flags: 0,
                cpu_access_flags: D3D11_CPU_ACCESS_READ,
                misc_flags: 0,
            };
            let mut staging: *mut c_void = std::ptr::null_mut();
            let hr = create_texture(device, &staging_desc, std::ptr::null(), &mut staging);
            if hr != 0 || staging.is_null() {
                return Err(MediaError::Unsupported(format!(
                    "D3D11VA 建读回 staging 纹理失败（{:#x}）",
                    hr as u32
                )));
            }
            self.staging = staging;

            if self.trace {
                tracing::info!(
                    "D3D11VA 解码器：{}x{}（显示 {}x{}）面池 {} 张 / 重排窗口 {}",
                    self.coded_width,
                    self.coded_height,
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

    fn set_sps(&mut self, sps: h264::Sps) -> Result<()> {
        if sps.coded_width() != self.coded_width || sps.coded_height() != self.coded_height {
            return Err(MediaError::Unsupported(format!(
                "码流中途换了分辨率（{}x{} → {}x{}），这一版不支持",
                self.coded_width,
                self.coded_height,
                sps.coded_width(),
                sps.coded_height()
            )));
        }
        self.sps = sps;
        Ok(())
    }

    fn set_pps(&mut self, pps: h264::Pps) -> Result<()> {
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

    fn picture_params(&mut self, slot: u32, first: &SliceHeader, poc: i32) -> DxvaPicParamsH264 {
        self.feedback_number = self.feedback_number.wrapping_add(1).max(1);
        let feedback_number = self.feedback_number;
        let sps = &self.sps;
        let pps = &self.pps;
        let refs = self.dpb.refs();
        let mut pp = unsafe { zeroed::<DxvaPicParamsH264>() };
        pp.frame_width_in_mbs_minus1 = (self.coded_width / 16).saturating_sub(1) as u16;
        pp.frame_height_in_mbs_minus1 = (self.coded_height / 16).saturating_sub(1) as u16;
        pp.curr_pic = (slot as u8) & 0x7f;
        pp.num_ref_frames = sps.max_num_ref_frames.min(16) as u8;

        // wBitFields（位序照 dxva.h）
        let mut bits = 0u16;
        // field_pic_flag = 0（隔行/场编码已在解析层拒绝）
        // MbaffFrameFlag = 0（Sps::check_supported 已拒绝 MBaff）
        bits |= ((sps.chroma_format_idc as u16) & 0x3) << 4;
        bits |= (first.is_reference() as u16) << 6;
        bits |= (pps.constrained_intra_pred_flag as u16) << 7;
        bits |= (pps.weighted_pred_flag as u16) << 8;
        bits |= ((pps.weighted_bipred_idc as u16) & 0x3) << 9;
        bits |= 1 << 11; // MbsConsecutiveFlag
        bits |= (sps.frame_mbs_only_flag as u16) << 12;
        bits |= (pps.transform_8x8_mode_flag as u16) << 13;
        bits |= ((sps.level_idc >= 31) as u16) << 14;
        bits |= 1 << 15; // IntraPicFlag（随后按非 I 切片清掉）
        if !first.is_i() {
            bits &= !(1 << 15);
        }
        pp.w_bit_fields = bits;
        pp.bit_depth_luma_minus8 = sps.bit_depth_luma_minus8;
        pp.bit_depth_chroma_minus8 = sps.bit_depth_chroma_minus8;
        pp.reserved16_bits = 3;
        pp.status_report_feedback_number = feedback_number;

        let mut ref_list = [0xffu8; 16];
        let mut focs = [[0i32; 2]; 16];
        let mut fnums = [0u16; 16];
        let mut used = 0u32;
        for (i, r) in refs.iter().take(16).enumerate() {
            ref_list[i] = ((r.slot as u8) & 0x7f) | ((r.is_long_term() as u8) << 7);
            focs[i] = [r.poc, r.poc];
            fnums[i] = r.long_term_frame_idx.unwrap_or(r.frame_num) as u16;
            used |= 3u32 << (2 * i);
        }
        unsafe {
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(pp.ref_frame_list), ref_list);
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(pp.field_order_cnt_list), focs);
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(pp.frame_num_list), fnums);
        }
        pp.curr_field_order_cnt = [poc, poc];
        pp.used_for_reference_flags = used;
        pp.non_existing_frame_flags = 0;
        pp.frame_num = first.frame_num as u16;
        pp.log2_max_frame_num_minus4 = sps.log2_max_frame_num.saturating_sub(4);
        pp.pic_order_cnt_type = sps.pic_order_cnt_type;
        if sps.pic_order_cnt_type == 0 {
            pp.log2_max_pic_order_cnt_lsb_minus4 = sps.log2_max_pic_order_cnt_lsb.saturating_sub(4);
        } else if sps.pic_order_cnt_type == 1 {
            pp.delta_pic_order_always_zero_flag = sps.delta_pic_order_always_zero_flag as u8;
        }
        pp.direct_8x8_inference_flag = sps.direct_8x8_inference_flag as u8;
        pp.entropy_coding_mode_flag = pps.entropy_coding_mode_flag as u8;
        pp.pic_order_present_flag = pps.bottom_field_pic_order_in_frame_present_flag as u8;
        pp.num_slice_groups_minus1 = 0;
        pp.slice_group_map_type = 0;
        pp.deblocking_filter_control_present_flag = pps.deblocking_filter_control_present_flag as u8;
        pp.redundant_pic_cnt_present_flag = pps.redundant_pic_cnt_present_flag as u8;
        pp.pic_init_qs_minus26 = pps.pic_init_qs_minus26 as i8;
        pp.chroma_qp_index_offset = pps.chroma_qp_index_offset as i8;
        pp.second_chroma_qp_index_offset = pps.second_chroma_qp_index_offset as i8;
        pp.continuation_flag = 1;
        pp.pic_init_qp_minus26 = pps.pic_init_qp_minus26 as i8;
        pp.num_ref_idx_l0_active_minus1 = pps.num_ref_idx_l0_default_active_minus1.min(31) as u8;
        pp.num_ref_idx_l1_active_minus1 = pps.num_ref_idx_l1_default_active_minus1.min(31) as u8;
        pp.slice_group_change_rate_minus1 = 0;
        pp
    }

    fn qmatrix(&self) -> DxvaQmatrixH264 {
        let (l4, l8) = self.pps.effective_scaling(&self.sps);
        let mut qm = unsafe { zeroed::<DxvaQmatrixH264>() };
        unsafe {
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(qm.scaling_lists_4x4), l4);
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(qm.scaling_lists_8x8), l8);
        }
        qm
    }

    fn slice_long(&self, sh: &SliceHeader, poc: i32, slice_id: usize) -> Result<DxvaSliceH264Long> {
        if sh.slice_data_bit_offset < 8 || sh.slice_data_bit_offset - 8 > u16::MAX as usize {
            return Err(MediaError::Bitstream(format!(
                "切片头太长（{} 位），超出 D3D11VA 的表示范围",
                sh.slice_data_bit_offset
            )));
        }
        let mut s = unsafe { zeroed::<DxvaSliceH264Long>() };
        s.bad_slice_chopping = 0;
        s.first_mb_in_slice = sh.first_mb_in_slice as u16;
        s.num_mbs_for_slice = 0;
        // DXVA/D3D11VA 的 BitOffsetToSliceData 从 NAL 负载（跳过 1 字节 NAL 头）
        // 起算；我们的解析口径把 NAL 头也算进去，所以这里减 8 位（与 FFmpeg
        // dxva2_h264 的 `get_bits_count(&gb) - 8` 一致）。多减这 8 位会让硬件
        // 从切片头字节开始按宏块解码，解出画面全错但驱动仍返回成功。
        s.bit_offset_to_slice_data = (sh.slice_data_bit_offset - 8) as u16;
        s.slice_type = sh.kind() + if sh.slice_type >= 5 { 5 } else { 0 };
        let weight = sh.pred_weight.clone().unwrap_or_default();
        let denom_luma = weight.luma_log2_weight_denom;
        let denom_chroma = weight.chroma_log2_weight_denom;
        s.luma_log2_weight_denom = denom_luma as u8;
        s.chroma_log2_weight_denom = denom_chroma as u8;
        if !sh.is_i() {
            s.num_ref_idx_l0_active_minus1 = sh.num_ref_idx_l0_active.saturating_sub(1) as u8;
        }
        if sh.is_b() {
            s.num_ref_idx_l1_active_minus1 = sh.num_ref_idx_l1_active.saturating_sub(1) as u8;
        }
        s.slice_alpha_c0_offset_div2 = sh.slice_alpha_c0_offset_div2 as i8;
        s.slice_beta_offset_div2 = sh.slice_beta_offset_div2 as i8;
        s.reserved8_bits = 0;

        let max_frame_num = 1u32 << self.sps.log2_max_frame_num;
        let mut ref_lists = [[0xffu8; 32]; 2];
        let mut weights = [[[[0i16; 2]; 3]; 32]; 2];
        let lists: [Option<Vec<RefPic>>; 2] = if sh.is_b() {
            [
                Some(self.dpb.ref_list(
                    false,
                    true,
                    poc,
                    sh.num_ref_idx_l0_active,
                    &sh.l0_mod,
                    sh.frame_num,
                    max_frame_num,
                )?),
                Some(self.dpb.ref_list(
                    true,
                    true,
                    poc,
                    sh.num_ref_idx_l1_active,
                    &sh.l1_mod,
                    sh.frame_num,
                    max_frame_num,
                )?),
            ]
        } else if sh.is_p() {
            [Some(self.dpb.ref_list(
                false,
                false,
                poc,
                sh.num_ref_idx_l0_active,
                &sh.l0_mod,
                sh.frame_num,
                max_frame_num,
            )?), None]
        } else {
            [None, None]
        };
        let refs = self.dpb.refs();
        for list in 0..2 {
            let Some(ref_list) = lists[list].as_ref() else {
                continue;
            };
            let count = if list == 0 {
                sh.num_ref_idx_l0_active as usize
            } else {
                sh.num_ref_idx_l1_active as usize
            };
            let entries = if list == 0 { &weight.l0 } else { &weight.l1 };
            for i in 0..count.min(32) {
                let Some(r) = ref_list.get(i) else {
                    break;
                };
                let pos = refs.iter().position(|old| old.slot == r.slot).unwrap_or(0x7f);
                ref_lists[list][i] = pos as u8;
                let entry = entries.get(i).copied().unwrap_or_default();
                let (lw, lo) = entry.luma.unwrap_or((1 << denom_luma, 0));
                weights[list][i][0] = [lw as i16, lo as i16];
                let chroma = entry.chroma.unwrap_or([
                    (1 << denom_chroma, 0),
                    (1 << denom_chroma, 0),
                ]);
                weights[list][i][1] = [chroma[0].0 as i16, chroma[0].1 as i16];
                weights[list][i][2] = [chroma[1].0 as i16, chroma[1].1 as i16];
            }
        }
        unsafe {
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(s.ref_pic_list), ref_lists);
            std::ptr::write_unaligned(std::ptr::addr_of_mut!(s.weights), weights);
        }
        s.slice_qs_delta = 0;
        s.slice_qp_delta = sh.slice_qp_delta as i8;
        s.redundant_pic_cnt = 0;
        if sh.is_b() {
            s.direct_spatial_mv_pred_flag = sh.direct_spatial_mv_pred_flag as u8;
        }
        s.cabac_init_idc = if self.pps.entropy_coding_mode_flag {
            sh.cabac_init_idc as u8
        } else {
            0
        };
        s.disable_deblocking_filter_idc = sh.disable_deblocking_filter_idc as u8;
        s.slice_id = slice_id as u16;
        Ok(s)
    }

    fn upload_buffer(
        &self,
        kind: u32,
        data: &[u8],
        mb_count: u32,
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
            } else {
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
                *desc = zeroed::<D3d11VideoDecoderBufferDesc>();
                desc.buffer_type = kind;
                desc.data_size = data.len() as u32;
                desc.num_mbs_in_buffer = mb_count;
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
        pp: &DxvaPicParamsH264,
        qm: &DxvaQmatrixH264,
        bitstream: &[u8],
        slices: &[DxvaSliceH264Long],
        mb_count: u32,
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
            let mut descs = [zeroed::<D3d11VideoDecoderBufferDesc>(); 4];
            // 顺序照 FFmpeg dxva2：画面参数 → 量化矩阵 → 码流 → 切片控制。
            if let Err(e) = self.upload_buffer(
                D3D11_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS,
                as_bytes(pp),
                0,
                &mut descs[0],
            ) {
                result = Err(e);
            }
            if result.is_ok() {
                if let Err(e) = self.upload_buffer(
                    D3D11_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX,
                    as_bytes(qm),
                    0,
                    &mut descs[1],
                ) {
                    result = Err(e);
                }
            }
            if result.is_ok() {
                if let Err(e) = self.upload_buffer(
                    D3D11_VIDEO_DECODER_BUFFER_BITSTREAM,
                    bitstream,
                    mb_count,
                    &mut descs[2],
                ) {
                    result = Err(e);
                }
            }
            if result.is_ok() {
                let slice_bytes = std::slice::from_raw_parts(
                    slices.as_ptr() as *const u8,
                    slices.len() * std::mem::size_of::<DxvaSliceH264Long>(),
                );
                if let Err(e) = self.upload_buffer(
                    D3D11_VIDEO_DECODER_BUFFER_SLICE_CONTROL,
                    slice_bytes,
                    mb_count,
                    &mut descs[3],
                ) {
                    result = Err(e);
                }
            }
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
        if first.idr {
            self.flush_pending(out)?;
            // 新 CVS：POC 从 0 重新数，显示顺序回退的判定基准也跟着清零
            // （不重置的话，每个 IDR 之后的帧都会被当成"POC 回退"）。 HEVC 那两条路
            // 在 IDR 处就是这么做的。
            self.max_emitted_poc = i32::MIN;
            let old_refs: Vec<RefPic> = self.dpb.refs().to_vec();
            self.dpb.clear();
            for r in old_refs {
                self.release_ref_slot(r.slot);
            }
        }
        for r in self.dpb.handle_gaps(&self.sps, &first) {
            self.release_ref_slot(r.slot);
        }
        let poc = self.poc.compute(&self.sps, &first)?;
        let slot = self.take_surface(out)?;
        let mut final_dpb = self.dpb.clone();
        let update = match final_dpb.finish_picture(&self.sps, &first, slot as u32, poc) {
            Ok(u) => u,
            Err(e) => {
                self.slot_use[slot] = SlotUse::Free;
                return Err(e);
            }
        };
        let pp = self.picture_params(slot as u32, &first, poc);
        let qm = self.qmatrix();

        let mut bitstream: Vec<u8> = Vec::new();
        let mut slices: Vec<DxvaSliceH264Long> = Vec::with_capacity(plan.slices.len());
        for (i, nal) in plan.slices.iter().enumerate() {
            let sh = if i == 0 {
                first.clone()
            } else {
                match h264::parse_slice_header(nal, &self.sps, &self.pps) {
                    Ok(sh) => sh,
                    Err(e) => {
                        self.slot_use[slot] = SlotUse::Free;
                        return Err(MediaError::Bitstream(format!(
                            "第 {} 个切片头解析失败：{e}",
                            i + 1
                        )));
                    }
                }
            };
            let mut sc = match self.slice_long(&sh, poc, i) {
                Ok(sc) => sc,
                Err(e) => {
                    self.slot_use[slot] = SlotUse::Free;
                    return Err(e);
                }
            };
            sc.bsnalunit_data_location = bitstream.len() as u32;
            sc.slice_bytes_in_buffer = (3 + nal.len()) as u32;
            bitstream.extend_from_slice(&[0, 0, 1]);
            bitstream.extend_from_slice(nal);
            slices.push(sc);
        }
        if slices.is_empty() {
            self.slot_use[slot] = SlotUse::Free;
            return Err(MediaError::Bitstream("这一张图没有任何切片".into()));
        }
        let mb_count = (self.coded_width / 16) * (self.coded_height / 16);
        for i in 0..slices.len() {
            let first_mb = slices[i].first_mb_in_slice as i64;
            let next = if i + 1 < slices.len() {
                slices[i + 1].first_mb_in_slice as i64
            } else {
                mb_count as i64
            };
            if next < first_mb || next > mb_count as i64 {
                self.slot_use[slot] = SlotUse::Free;
                return Err(MediaError::Bitstream(format!(
                    "第 {} 个切片的 first_mb_in_slice 不在合理范围（{first_mb}..{next} / {mb_count}）",
                    i + 1
                )));
            }
            slices[i].num_mbs_for_slice = (next - first_mb) as u16;
        }
        // 码流末尾补到 128 字节对齐（至少补齐 1 字节；不足部分计入最后一个切片）
        let padding = 128 - (bitstream.len() & 127);
        if let Some(last) = slices.last_mut() {
            last.slice_bytes_in_buffer += padding as u32;
        }
        bitstream.resize(bitstream.len() + padding, 0);

        if let Err(e) = self.submit_picture(slot, &pp, &qm, &bitstream, &slices, mb_count) {
            self.slot_use[slot] = SlotUse::Free;
            return Err(e);
        }

        self.dpb = final_dpb;
        for r in update.removed {
            if r.slot != slot as u32 {
                self.release_ref_slot(r.slot);
            }
        }
        self.slot_use[slot] = if first.is_reference() {
            SlotUse::ReferenceAndPending
        } else {
            SlotUse::PendingDisplay
        };
        self.pending.push(PendingFrame {
            slot,
            poc,
            pts_us: plan.pts_us,
        });
        while self.pending.len() > self.reorder_window {
            self.bump_one(out)?;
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
                "D3D11VA 显示顺序出现回退（POC {} 晚于 {} 才吐出）：重排窗口 {} 不够，画面顺序可能有一处错位",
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

    /// 把一张纹理数组 slice 拷到 staging 再读成紧凑 NV12（按 frame_cropping 裁边）。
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
            let hr = map(
                self.context,
                self.staging,
                0,
                D3D11_MAP_READ,
                0,
                &mut mapped,
            );
            if hr != 0 || mapped.data.is_null() {
                return Err(MediaError::Io(format!(
                    "D3D11VA 映射 staging 纹理失败（{:#x}）",
                    hr as u32
                )));
            }
            let unmap: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = slot(self.context, 15);
            let w = self.display_width as usize;
            let h = self.display_height as usize;
            let src_w = self.coded_width as usize;
            let src_h = self.coded_height as usize;
            let row_pitch = mapped.row_pitch as usize;
            let mut out = vec![0u8; VideoFrame::expected_len(self.display_width, self.display_height)];
            let result = (|| -> Result<()> {
                if w == 0
                    || h == 0
                    || w > src_w
                    || h > src_h
                    || (self.crop_left_units * 2) as usize + w > src_w
                    || (self.crop_top_units * 2) as usize + h > src_h
                {
                    return Err(MediaError::Bitstream(format!(
                        "D3D11VA 解码尺寸不对（面 {src_w}x{src_h}，显示 {w}x{h}，裁剪 {}+{}）",
                        self.crop_left_units, self.crop_top_units
                    )));
                }
                let y_x = (self.crop_left_units * 2) as usize;
                let y_y = (self.crop_top_units * 2) as usize;
                let c_x = self.crop_left_units as usize;
                let c_y = self.crop_top_units as usize;
                let src = mapped.data as *const u8;
                // D3D11 的 NV12 单子资源里色度平面紧跟在完整亮度平面之后，
                // 两平面共用同一个 RowPitch；色度偏移必须按源纹理高度算。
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

impl crate::VideoDecoder for D3d11VaDecoder {
    fn decode(&mut self, sample_avcc: &[u8], pts_us: i64) -> Result<Vec<VideoFrame>> {
        if sample_avcc.is_empty() {
            return Ok(Vec::new());
        }
        let nals = h264::split_avcc_sample(sample_avcc, self.nal_length_size)?;
        let mut out = Vec::new();
        let mut plan: Option<PicturePlan> = None;
        for nal in nals {
            match nal[0] & 0x1F {
                NAL_SPS => {
                    let sps = h264::Sps::parse(nal)?;
                    sps.check_supported()?;
                    self.set_sps(sps)?;
                }
                NAL_PPS => {
                    let pps = h264::Pps::parse(nal, &self.sps)?;
                    pps.check_supported()?;
                    self.set_pps(pps)?;
                }
                NAL_SEI | NAL_AUD => {}
                t if h264::is_vcl(t) => {
                    if plan.is_none() {
                        let sh = h264::parse_slice_header(nal, &self.sps, &self.pps)?;
                        sh.check_supported()?;
                        plan = Some(PicturePlan {
                            header: sh,
                            slices: Vec::new(),
                            pts_us,
                        });
                    }
                    if let Some(p) = plan.as_mut() {
                        p.slices.push(nal.to_vec());
                    }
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

unsafe impl Send for D3d11VaDecoder {}

impl Drop for D3d11VaDecoder {
    fn drop(&mut self) {
        self.teardown();
    }
}
