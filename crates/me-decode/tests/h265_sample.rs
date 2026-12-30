//! 真实 HEVC 样本（640x360 2s，libx265 默认参数：open-GOP / bframes=4 /
//! ref=3 / log2_max_poc_lsb=8 / 单 slice）的解析回归测试。
//!
//! 样本的 hvcC 与解码顺序前 12 个 NAL 作为固定数据内嵌，不依赖本机媒体文件。

use me_decode::h265::{self, Hvcc, PocState};

const HVCC: &[u8] = include_bytes!("data/hevc2s/hvcc.bin");

fn nal(i: usize) -> &'static [u8] {
    match i {
        0 => include_bytes!("data/hevc2s/0.bin"),
        1 => include_bytes!("data/hevc2s/1.bin"),
        2 => include_bytes!("data/hevc2s/2.bin"),
        3 => include_bytes!("data/hevc2s/3.bin"),
        4 => include_bytes!("data/hevc2s/4.bin"),
        5 => include_bytes!("data/hevc2s/5.bin"),
        6 => include_bytes!("data/hevc2s/6.bin"),
        7 => include_bytes!("data/hevc2s/7.bin"),
        8 => include_bytes!("data/hevc2s/8.bin"),
        9 => include_bytes!("data/hevc2s/9.bin"),
        10 => include_bytes!("data/hevc2s/10.bin"),
        11 => include_bytes!("data/hevc2s/11.bin"),
        _ => panic!("样本里只有 12 个 NAL"),
    }
}

#[test]
fn hvcc_parameter_sets_match_the_encoder() {
    let h = Hvcc::parse(HVCC).unwrap();
    assert_eq!(h.nal_length_size, 4);
    assert!(!h.vps_nals.is_empty());
    let sps = h.first_sps().unwrap();
    assert_eq!((sps.width, sps.height), (640, 360));
    assert_eq!((sps.display_width, sps.display_height), (640, 360));
    assert_eq!(sps.profile_idc, 1); // Main
    assert_eq!(sps.level_idc, 63); // L6.3（x265 对 360p 的默认 level）
    assert_eq!(sps.bit_depth_luma, 8);
    assert_eq!(sps.bit_depth_chroma, 8);
    assert_eq!(sps.chroma_format_idc, 1);
    assert_eq!(sps.max_dec_pic_buffering, 5);
    assert_eq!(sps.max_num_reorder_pics, 2);
    assert_eq!(sps.log2_max_pic_order_cnt_lsb, 8);
    assert_eq!((sps.min_cb_width, sps.min_cb_height), (80, 45));
    assert_eq!(sps.log2_min_cb_size, 3); // 8x8 最小编码块
    assert_eq!(sps.log2_diff_max_min_cb, 3); // 最大 CTB 64x64
    assert_eq!(sps.short_term_rps.len(), 0); // 切片显式携带 RPS
    assert!(!sps.long_term_ref_pics_present);
    // 8bit 4:2:0 Main 是硬解通路支持的构造
    sps.check_supported().unwrap();

    let pps = h.pps_for_current_sps().unwrap();
    assert_eq!(pps.sps_id, sps.id);
    assert!(!pps.dependent_slice_segments_enabled);
    assert!(!pps.output_flag_present);
    assert_eq!(pps.num_extra_slice_header_bits, 0);
    assert!(pps.sign_data_hiding);
    assert!(!pps.cabac_init_present);
    assert_eq!((pps.num_ref_idx_l0_default_active, pps.num_ref_idx_l1_default_active), (1, 1));
    assert_eq!(pps.pic_init_qp_minus26, 0);
    assert!(pps.cu_qp_delta_enabled);
    assert_eq!(pps.diff_cu_qp_delta_depth, 1);
    assert!(pps.weighted_pred);
    assert!(!pps.weighted_bipred);
    assert!(!pps.tiles_enabled);
    assert!(pps.uniform_spacing);
    assert!(pps.entropy_coding_sync_enabled);
    assert!(!pps.deblocking_filter_override_enabled);
    assert!(!pps.disable_dbf);
    assert!(!pps.scaling_list_data_present);
    assert!(!pps.lists_modification_present);
    assert_eq!(pps.log2_parallel_merge_level_minus2, 0);
}

#[test]
fn first_eight_pictures_in_decode_order_have_expected_poc_and_rps() {
    let h = Hvcc::parse(HVCC).unwrap();
    let sps = h.first_sps().unwrap().clone();
    let pps = h.pps_for_current_sps().unwrap().clone();
    let mut poc_state = PocState::new();

    // (nal 序号, 类型, POC, slice_type, 显式切片 RPS, RPS 语法位数(不含 flag 位))
    // RPS 里 `true` 表示 used_by_curr_pic；负值是前向参考，正值是后向参考。
    let expected: &[(usize, u8, i32, u8, &[(i32, bool)], u16)] = &[
        (4, 20, 0, 2, &[], 0),                                           // IDR_N_LP
        (5, 1, 5, 1, &[(-5, true)], 10),                                  // P：只参考 IDR
        (6, 1, 3, 0, &[(-3, true), (2, true)], 14),                       // B：参考 POC 0 和 5
        (7, 0, 1, 0, &[(-1, true), (2, true), (4, true)], 16),            // B：参考 POC 0/3/5
        (8, 0, 2, 0, &[(-2, true), (1, true), (3, true)], 16),            // B：参考 POC 0/3/4/5
        (9, 0, 4, 0, &[(-1, true), (-4, true), (1, true)], 14),           // B：参考 POC 0/3/5
        (10, 1, 10, 1, &[(-5, true), (-7, true), (-10, true)], 20),       // P
        (11, 1, 8, 0, &[(-3, true), (-5, true), (-8, true), (2, true)], 24), // B
    ];
    for &(idx, ty, poc, slice_type, rps, bits) in expected {
        let n = nal(idx);
        assert_eq!(h265::nal_type(n), Some(ty));
        assert!(h265::first_slice_segment_flag(n).unwrap());
        let sh = h265::parse_slice_header(n, &[sps.clone()], &[pps.clone()], &mut poc_state)
            .unwrap_or_else(|e| panic!("解析 NAL {idx} 失败：{e}"));
        assert_eq!(sh.nal_type, ty, "NAL {idx}");
        assert_eq!(sh.poc, poc, "NAL {idx} 的 POC");
        assert_eq!(sh.slice_type, slice_type, "NAL {idx}");
        let got: Vec<(i32, bool)> = sh.short_term_rps.entries.clone();
        assert_eq!(got, rps, "NAL {idx} 的 RPS");
        assert_eq!(sh.using_slice_rps, !rps.is_empty() || idx > 4, "NAL {idx}");
        assert_eq!(sh.st_rps_bits, bits, "NAL {idx} 的 RPS 语法位数（不含 sps_flag 位）");
        assert_eq!(sh.st_rps_ref_delta_pocs, 0, "样本 SPS 没有 RPS，预测参考数为 0");
        assert!(sh.long_term_rps.is_empty());
    }
    // 前 8 张图里 IDR 外的 TemporalId 都是 0，PocState 记的是最后一张 tid0 图 POC=8
    assert_eq!(poc_state.prev_tid0_poc, 8);
}

#[test]
fn length_prefixed_split_preserves_nals() {
    // 把 3 个 NAL（VPS/SPS/PPS）拼成 4 字节长度前缀采样，拆回来要逐字节一致
    let mut sample = Vec::new();
    for n in [nal(0), nal(1), nal(2)] {
        sample.extend_from_slice(&(n.len() as u32).to_be_bytes());
        sample.extend_from_slice(n);
    }
    let split = h265::split_length_prefixed(&sample, 4).unwrap();
    assert_eq!(split.len(), 3);
    assert_eq!(split[0], nal(0));
    assert_eq!(split[1], nal(1));
    assert_eq!(split[2], nal(2));
    // 截断的长度前缀必须报错而不是 panic
    assert!(h265::split_length_prefixed(&sample[..sample.len() - 1], 4).is_err());
}
