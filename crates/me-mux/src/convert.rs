//! 码流形态转换：Annex-B ↔ 长度前缀（AVCC），以及 `extradata` 的两种形态互转。
//!
//! 这一层存在的唯一理由是 **`extradata` 与采样数据的形态随来源不同**：
//!
//! | 来源 | 采样数据 | `extradata` |
//! |---|---|---|
//! | MPEG-TS | Annex-B（含起始码） | Annex-B 参数集（SPS/PPS 带起始码） |
//! | ISO BMFF | 长度前缀（每 NAL 前 4 字节长度） | `avcC` / `hvcC` 的载荷 |
//!
//! 全引擎的约定是：**解析层如实报告来源形态，转换由 muxer 负责**。
//! 把"形态"当隐式约定往上传，任何一层都可能猜错，而猜错的后果是黑屏 ——
//! 所以转换集中在这里，并且**判断来源形态用"能不能按该形态解析"而不是猜**。

use me_core::{CodecId, MediaError, Result};

use me_container::codec;

/// 判断"这段 extradata 是不是 `avcC` / `hvcC` / `av1C` 载荷"。
///
/// 判据是**能不能解析出配置**，不是看头几个字节：
/// - `avcC`：第 0 字节必须是 1（configurationVersion），第 5 字节是 SPS 个数，
///   并且第一段 SPS 的长度字段要落在缓冲里；
/// - `hvcC`：第 0 字节必须是 1，第 22 字节是数组个数，第一个数组的类型要合法；
/// - `av1C`：第 0 字节必须是 `0x81`（marker=1 + version=1）—— AV1 没有 Annex-B
///   形态，这个 marker 是唯一能把它和"任意一段字节"分开的东西。
///
/// 这样判断比"看有没有起始码"更稳：Annex-B 参数集里出现 `01` 开头是完全可能的。
pub fn looks_like_avcc(codec: &CodecId, extradata: &[u8]) -> bool {
    match codec {
        CodecId::H264 => {
            // 第 0 字节版本、第 5 字节 SPS 个数、第 6~7 字节第一个 SPS 长度：
            // 至少要 8 字节才能读到长度字段（原来写成 < 7，恰好 7 字节时会越界 panic）。
            if extradata.len() < 8 || extradata[0] != 1 {
                return false;
            }
            let num_sps = extradata[5] as usize;
            if num_sps == 0 {
                return false;
            }
            let len = u16::from_be_bytes([extradata[6], extradata[7]]) as usize;
            8 + len <= extradata.len()
        }
        CodecId::H265 => {
            if extradata.len() < 24 || extradata[0] != 1 {
                return false;
            }
            let arrays = extradata[22] as usize;
            if arrays == 0 {
                return false;
            }
            // 第一个数组：类型(1) + numNalus(2)，类型必须在 32..=39 之间
            let ty = extradata[23] & 0x3F;
            (32..=39).contains(&ty)
        }
        CodecId::Av1 => is_av1c(extradata),
        _ => false,
    }
}

/// 这段字节是不是 `av1C`（AV1CodecConfigurationRecord，ISO/IEC 14496-15）。
///
/// `0x81` = marker(1) + version(7)。长度至少 4 字节（marker/profile/位深/保留）。
pub fn is_av1c(extradata: &[u8]) -> bool {
    extradata.len() >= 4 && extradata[0] == 0x81
}

/// 参数集（Annex-B 形态，含起始码）→ `avcC` / `hvcC` 载荷。
///
/// `annexb` 里可以是 SPS+PPS（H.264）或 VPS+SPS+PPS（H.265），顺序不限 ——
/// 按 NAL 类型分拣，而不是假设"第一个是 SPS"。
pub fn annexb_to_avcc_extradata(codec: &CodecId, annexb: &[u8], nal_len: u8) -> Result<Vec<u8>> {
    let nals = codec::split_annexb(annexb);
    if nals.is_empty() {
        return Err(MediaError::Bitstream("extradata 里没有任何 NAL".into()));
    }
    let nal_len = nal_len.clamp(1, 4);
    match codec {
        CodecId::H264 => {
            let mut sps: Vec<&[u8]> = Vec::new();
            let mut pps: Vec<&[u8]> = Vec::new();
            for n in &nals {
                match codec::h264_nal_type(n) {
                    Some(7) => sps.push(n),
                    Some(8) => pps.push(n),
                    _ => {}
                }
            }
            if sps.is_empty() || pps.is_empty() {
                return Err(MediaError::Bitstream(
                    "H.264 的 extradata 必须同时含 SPS(7) 与 PPS(8)".into(),
                ));
            }
            let head = &sps[0];
            let mut out = Vec::with_capacity(annexb.len() + 16);
            out.push(1); // configurationVersion
            out.push(*head.get(1).unwrap_or(&0x42)); // AVCProfileIndication
            out.push(*head.get(2).unwrap_or(&0)); // profile_compatibility
            out.push(*head.get(3).unwrap_or(&0)); // AVCLevelIndication
            out.push(0xFC | (nal_len - 1)); // lengthSizeMinusOne
            out.push(0xE0 | (sps.len().min(31) as u8)); // numOfSequenceParameterSets
            for s in sps.iter().take(31) {
                out.extend_from_slice(&(s.len() as u16).to_be_bytes());
                out.extend_from_slice(s);
            }
            out.push(pps.len().min(255) as u8);
            for p in pps.iter().take(255) {
                out.extend_from_slice(&(p.len() as u16).to_be_bytes());
                out.extend_from_slice(p);
            }
            Ok(out)
        }
        CodecId::H265 => {
            let mut vps: Vec<&[u8]> = Vec::new();
            let mut sps: Vec<&[u8]> = Vec::new();
            let mut pps: Vec<&[u8]> = Vec::new();
            for n in &nals {
                match codec::h265_nal_type(n) {
                    Some(32) => vps.push(n),
                    Some(33) => sps.push(n),
                    Some(34) => pps.push(n),
                    _ => {}
                }
            }
            if sps.is_empty() || pps.is_empty() {
                return Err(MediaError::Bitstream(
                    "H.265 的 extradata 至少要含 SPS(33) 与 PPS(34)".into(),
                ));
            }
            let mut out = Vec::with_capacity(annexb.len() + 32);
            out.push(1); // configurationVersion
            out.push(0x01); // general_profile_space/tier/profile_idc
            out.extend_from_slice(&[0, 0, 0, 0]); // compatibility flags
            out.extend_from_slice(&[0, 0, 0, 0, 0, 0]); // constraint flags
            out.push(0); // general_level_idc
            out.extend_from_slice(&0xF000u16.to_be_bytes()); // min_spatial_segmentation_idc
            out.push(0xFC); // parallelismType
            out.push(0xFC | 1); // chromaFormat = 1 (4:2:0)
            out.push(0xF8); // bitDepthLumaMinus8 = 0
            out.push(0xF8); // bitDepthChromaMinus8 = 0
            out.extend_from_slice(&0u16.to_be_bytes()); // avgFrameRate
            out.push(0x0F | (nal_len - 1)); // constantFrameRate/numTemporalLayers/temporalIdNested/lengthSizeMinusOne
            let arrays: Vec<(u8, &Vec<&[u8]>)> =
                vec![(32, &vps), (33, &sps), (34, &pps)];
            let present: Vec<&(u8, &Vec<&[u8]>)> = arrays.iter().filter(|(_, l)| !l.is_empty()).collect();
            out.push(present.len() as u8);
            for (ty, list) in present {
                out.push(0x80 | ty); // array_completeness = 1
                out.extend_from_slice(&(list.len() as u16).to_be_bytes());
                for n in list.iter() {
                    out.extend_from_slice(&(n.len() as u16).to_be_bytes());
                    out.extend_from_slice(n);
                }
            }
            Ok(out)
        }
        other => Err(MediaError::Unsupported(format!(
            "{} 没有 avcC/hvcC 形态的 extradata",
            other.name()
        ))),
    }
}

/// `avcC` / `hvcC` 载荷 → 参数集（Annex-B 形态，含 4 字节起始码）。
pub fn avcc_to_annexb_extradata(codec: &CodecId, extradata: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(extradata.len() + 32);
    match codec {
        CodecId::H264 => {
            if extradata.len() < 7 {
                return Err(MediaError::Bitstream("avcC 太短".into()));
            }
            let mut pos = 5usize;
            let num_sps = (extradata[pos] & 0x1F) as usize;
            pos += 1;
            for _ in 0..num_sps {
                let len = read_u16(extradata, pos)?;
                pos += 2;
                let n = extradata.get(pos..pos + len).ok_or_else(|| MediaError::Bitstream("avcC 越界".into()))?;
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(n);
                pos += len;
            }
            let num_pps = *extradata.get(pos).ok_or_else(|| MediaError::Bitstream("avcC 缺 PPS".into()))? as usize;
            pos += 1;
            for _ in 0..num_pps {
                let len = read_u16(extradata, pos)?;
                pos += 2;
                let n = extradata.get(pos..pos + len).ok_or_else(|| MediaError::Bitstream("avcC 越界".into()))?;
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(n);
                pos += len;
            }
        }
        CodecId::H265 => {
            if extradata.len() < 23 {
                return Err(MediaError::Bitstream("hvcC 太短".into()));
            }
            let arrays = extradata[22] as usize;
            let mut pos = 23usize;
            for _ in 0..arrays {
                let ty = *extradata.get(pos).ok_or_else(|| MediaError::Bitstream("hvcC 越界".into()))? & 0x3F;
                let count = read_u16(extradata, pos + 1)?;
                pos += 3;
                // 只取参数集（VPS/SPS/PPS），别的 NAL 类型（SEI 之类）不要
                let keep = matches!(ty, 32..=34);
                for _ in 0..count {
                    let len = read_u16(extradata, pos)?;
                    pos += 2;
                    let n = extradata.get(pos..pos + len).ok_or_else(|| MediaError::Bitstream("hvcC 越界".into()))?;
                    if keep {
                        out.extend_from_slice(&[0, 0, 0, 1]);
                        out.extend_from_slice(n);
                    }
                    pos += len;
                }
            }
        }
        other => {
            return Err(MediaError::Unsupported(format!(
                "{} 没有 avcC/hvcC 形态的 extradata",
                other.name()
            )))
        }
    }
    if out.is_empty() {
        return Err(MediaError::Bitstream("extradata 里没解出任何参数集".into()));
    }
    Ok(out)
}

/// `extradata` → Annex-B 参数集（**自动识别来源形态**）。
pub fn extradata_to_annexb(codec: &CodecId, extradata: &[u8]) -> Result<Vec<u8>> {
    if extradata.is_empty() {
        return Err(MediaError::Bitstream("extradata 为空".into()));
    }
    if looks_like_avcc(codec, extradata) {
        return avcc_to_annexb_extradata(codec, extradata);
    }
    if codec::split_annexb(extradata).is_empty() {
        return Err(MediaError::Bitstream(
            "extradata 既不是 Annex-B 参数集，也不是 avcC/hvcC".into(),
        ));
    }
    Ok(extradata.to_vec())
}

/// `extradata` → `avcC`/`hvcC`/`av1C` 载荷（**自动识别来源形态**）。
pub fn extradata_to_avcc(codec: &CodecId, extradata: &[u8], nal_len: u8) -> Result<Vec<u8>> {
    // AV1 没有 Annex-B 形态：extradata 本来就是 `av1C`，原样用它。
    // 不像 `av1C` 就**明确报错**，不要掉进"按 NAL 拆"那条路 —— 那条路对 OBU 流
    // 只会给出看不懂的错误（"找不到起始码"）。
    if matches!(codec, CodecId::Av1) {
        if !is_av1c(extradata) {
            let head: Vec<String> = extradata
                .iter()
                .take(4)
                .map(|b| format!("{b:02X}"))
                .collect();
            return Err(MediaError::Bitstream(format!(
                "AV1 的 extradata 必须是 av1C（首字节 0x81），读到 [{}]（共 {} 字节）",
                head.join(" "),
                extradata.len()
            )));
        }
        return Ok(extradata.to_vec());
    }
    if looks_like_avcc(codec, extradata) {
        return Ok(extradata.to_vec());
    }
    annexb_to_avcc_extradata(codec, extradata, nal_len)
}

/// 从 `extradata` 里取 NALU 长度前缀的字节数（`avcC`/`hvcC` 里的 `lengthSizeMinusOne`）。
pub fn nal_length_size(codec: &CodecId, extradata: &[u8]) -> u8 {
    // 只有真正的 avcC / hvcC 才能按固定偏移读 lengthSizeMinusOne。Annex-B 参数集
    // 的第 4 字节是参数集内容（或 3 字节起始码时是 0x67 等 NAL 头），拿它算出来
    // 的 1~4 是随机值，之后每个采样都会按错误的长度前缀被切开。
    if !looks_like_avcc(codec, extradata) {
        return 4;
    }
    match codec {
        CodecId::H264 => extradata.get(4).map(|b| (b & 0x03) + 1).unwrap_or(4),
        CodecId::H265 => extradata.get(21).map(|b| (b & 0x03) + 1).unwrap_or(4),
        _ => 4,
    }
}

/// 引擎里的采样 → **解码层要的形态**。
///
/// - H.264 / H.265：引擎里统一是 Annex-B，解码层要长度前缀（AVCC）；
/// - **AV1 / VP9 / VP8：原样透传** —— 它们的采样自带长度信息（AV1 的每个 OBU
///   带 `leb128` 长度），根本没有 Annex-B 形态。
///
/// 为什么这条要在**采样的每一个消费点**都走它：按 NAL 去拆 AV1 的 OBU 流会
/// 拆不出任何 NAL，于是"采样变成空的" → 调用方 `continue` 跳过 → 整条流
/// **一帧都不解、进程还退出 0**（实测踩到：`decode --out` 报 `frames: 0`，
/// 没有任何报错，比失败更难发现）。
pub fn to_decoder_sample(codec: &CodecId, engine_sample: &[u8], nal_len: u8) -> Vec<u8> {
    match codec {
        CodecId::Av1 | CodecId::Vp9 | CodecId::Vp8 => engine_sample.to_vec(),
        _ => annexb_to_avcc(engine_sample, nal_len),
    }
}

/// Annex-B 码流 → 长度前缀布局。
///
/// 一条 NAL 都没拆出来时返回空 `Vec`（与历史行为一致）；需要区分"输入形态不对"
/// 的调用方用 [`annexb_to_avcc_checked`]。
pub fn annexb_to_avcc(data: &[u8], nal_len: u8) -> Vec<u8> {
    annexb_to_avcc_inner(data, nal_len, false).unwrap().0
}

/// 同 [`annexb_to_avcc`]，但明确告诉调用方"这段数据里有没有 NAL"，
/// 并在 NAL 长度装不进 `nal_len` 字节前缀时返回错误（封装器必须用这个版本：
/// 静默截断长度字段会写出一个能生成但解码器读错边界的损坏采样）。
///
/// 为什么要有这个版本：封装器的 `convert_sample` 以前先 `split_annexb(...).is_empty()`
/// 校验一遍、再调 `annexb_to_avcc` 又拆一遍 —— **同一帧被扫两遍、分配两个 Vec**。
/// 合并是逐帧的热路径（600 秒 1080p 素材 43800 帧，实测这一处占了 `write_packet`
/// 近一半的时间），所以扫描只做一次、顺带把"空输入"这件事报出来。
pub fn annexb_to_avcc_checked(data: &[u8], nal_len: u8) -> Result<(Vec<u8>, bool)> {
    annexb_to_avcc_inner(data, nal_len, true)
}

/// 单次扫描：边找起始码边把 `长度 + NAL` 写进输出，不再构造中间的切片数组。
///
/// 返回值第二项 = 是否至少拆出一条 NAL。`strict=true` 时 NAL 超长返回错误。
fn annexb_to_avcc_inner(data: &[u8], nal_len: u8, strict: bool) -> Result<(Vec<u8>, bool)> {
    let nal_len = nal_len.clamp(1, 4) as usize;
    let max_len = (1usize << (8 * nal_len)) - 1;
    let mut out = Vec::with_capacity(data.len() + nal_len);
    let mut any = false;
    // 当前 NAL 的内容起点（起始码之后）
    let mut nal_start: Option<usize> = None;
    let mut i = 0usize;
    while i + 3 <= data.len() {
        // 跳到下一个 0x00：起始码一定以 0 开头，没必要逐字节看
        let Some(z) = find_zero(data, i) else { break };
        if z + 3 > data.len() {
            break;
        }
        if data[z] == 0 && data[z + 1] == 0 && data[z + 2] == 1 {
            // 上一个 NAL 到此为止。4 字节起始码（`00 00 00 01`）要把它自己的
            // 那个 0 也算进起始码里 —— 与 `split_annexb` 的判定保持一致。
            if let Some(s) = nal_start {
                let end = if z > 0 && data[z - 1] == 0 { z - 1 } else { z };
                if end > s {
                    let nal = &data[s..end];
                    if strict && nal.len() > max_len {
                        return Err(MediaError::Bitstream(format!(
                            "NAL 有 {} 字节，装不进 {nal_len} 字节的长度前缀",
                            nal.len()
                        )));
                    }
                    write_len_prefixed(&mut out, nal, nal_len);
                    any = true;
                }
            }
            nal_start = Some(z + 3);
            i = z + 3;
        } else {
            // 这个 0 不是起始码的开头（比如码流里的普通 0x00），往后一格继续
            i = z + 1;
        }
    }
    if let Some(s) = nal_start {
        if data.len() > s {
            let nal = &data[s..];
            if strict && nal.len() > max_len {
                return Err(MediaError::Bitstream(format!(
                    "NAL 有 {} 字节，装不进 {nal_len} 字节的长度前缀",
                    nal.len()
                )));
            }
            write_len_prefixed(&mut out, nal, nal_len);
            any = true;
        }
    }
    Ok((out, any))
}

/// 从 `from` 起找第一个 `0x00` 的下标，一次比较 8 字节（SWAR）。
///
/// 为什么不写 `iter().position(|&b| b == 0)`：起始码查找是**逐帧**热路径
/// （600 秒 1080p 素材 43800 帧、每帧 8 KB），朴素循环每字节一次比较；
/// 这里一次看 8 字节，命中率低的数据（H.264 经过防竞争字节替换后 0 很少）
/// 能少跑近一个数量级的分支。
#[inline]
fn find_zero(data: &[u8], from: usize) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let mut i = from;
    while i + 8 <= data.len() {
        let word = u64::from_le_bytes([
            data[i],
            data[i + 1],
            data[i + 2],
            data[i + 3],
            data[i + 4],
            data[i + 5],
            data[i + 6],
            data[i + 7],
        ]);
        // 经典的"字里有 0 字节"判定：减 1 会把每个 0 借位成 0xFF
        let hit = word.wrapping_sub(LO) & !word & HI;
        if hit != 0 {
            // 小端下最低的命中位对应的就是最低地址的那个 0
            return Some(i + (hit.trailing_zeros() / 8) as usize);
        }
        i += 8;
    }
    while i < data.len() {
        if data[i] == 0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn write_len_prefixed(out: &mut Vec<u8>, nal: &[u8], nal_len: usize) {
    let len = nal.len();
    for i in (0..nal_len).rev() {
        out.push(((len >> (8 * i)) & 0xFF) as u8);
    }
    out.extend_from_slice(nal);
}

/// 长度前缀布局 → Annex-B 码流。
pub fn avcc_to_annexb(data: &[u8], nal_len: u8) -> Vec<u8> {
    let nal_len = nal_len.clamp(1, 4) as usize;
    let mut out = Vec::with_capacity(data.len() + 8);
    let mut pos = 0usize;
    while pos + nal_len <= data.len() {
        let mut len = 0usize;
        for i in 0..nal_len {
            len = (len << 8) | data[pos + i] as usize;
        }
        pos += nal_len;
        if len == 0 {
            continue;
        }
        if pos + len > data.len() {
            // 长度越界：把剩下的当最后一个 NAL 带上（坏采样丢帧，不丢整条流）
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(&data[pos..]);
            return out;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&data[pos..pos + len]);
        pos += len;
    }
    if out.is_empty() && !data.is_empty() {
        return data.to_vec();
    }
    out
}

/// 这段 Annex-B 码流里有没有参数集（SPS/PPS/VPS）。
pub fn has_parameter_sets(codec: &CodecId, annexb: &[u8]) -> bool {
    let hevc = matches!(codec, CodecId::H265);
    codec::split_annexb(annexb).iter().any(|n| {
        if hevc {
            matches!(codec::h265_nal_type(n), Some(32) | Some(33) | Some(34))
        } else {
            matches!(codec::h264_nal_type(n), Some(7) | Some(8))
        }
    })
}

fn read_u16(buf: &[u8], pos: usize) -> Result<usize> {
    let a = *buf.get(pos).ok_or_else(|| MediaError::Bitstream("描述符越界".into()))?;
    let b = *buf.get(pos + 1).ok_or_else(|| MediaError::Bitstream("描述符越界".into()))?;
    Ok(u16::from_be_bytes([a, b]) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 造一个 1920x1080 的 SPS（与 me-container 测试里用的是同一套位序列）。
    fn sps_1080p() -> Vec<u8> {
        fn push(bits: &mut Vec<u8>, v: u64, n: u32) {
            for i in (0..n).rev() {
                bits.push(((v >> i) & 1) as u8);
            }
        }
        fn ue(bits: &mut Vec<u8>, v: u32) {
            let v1 = v as u64 + 1;
            let n = 64 - v1.leading_zeros();
            for _ in 0..n - 1 {
                bits.push(0);
            }
            for i in (0..n).rev() {
                bits.push(((v1 >> i) & 1) as u8);
            }
        }
        let mut bits = Vec::new();
        push(&mut bits, 66, 8);
        push(&mut bits, 0, 8);
        push(&mut bits, 30, 8);
        ue(&mut bits, 0);
        ue(&mut bits, 0);
        ue(&mut bits, 0);
        ue(&mut bits, 0);
        ue(&mut bits, 1);
        push(&mut bits, 0, 1);
        ue(&mut bits, 119);
        ue(&mut bits, 67);
        push(&mut bits, 1, 1);
        push(&mut bits, 1, 1);
        push(&mut bits, 1, 1);
        ue(&mut bits, 0);
        ue(&mut bits, 0);
        ue(&mut bits, 0);
        ue(&mut bits, 4);
        push(&mut bits, 0, 1);
        let mut bytes = vec![0x67u8];
        let mut cur = 0u8;
        let mut n = 0;
        for b in &bits {
            cur = (cur << 1) | b;
            n += 1;
            if n == 8 {
                bytes.push(cur);
                cur = 0;
                n = 0;
            }
        }
        if n > 0 {
            bytes.push(cur << (8 - n));
        }
        bytes
    }

    fn annexb_params() -> Vec<u8> {
        let mut v = vec![0, 0, 0, 1];
        v.extend_from_slice(&sps_1080p());
        v.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xCE, 0x3C, 0x80]); // PPS
        v
    }

    #[test]
    fn annexb_and_avcc_roundtrip() {
        let annexb = {
            let mut v = annexb_params();
            v.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x11, 0x22]);
            v.extend_from_slice(&[0, 0, 1, 0x41, 0x33]); // 3 字节起始码
            v
        };
        let avcc = annexb_to_avcc(&annexb, 4);
        let back = avcc_to_annexb(&avcc, 4);
        // 3 字节起始码会被规范成 4 字节，所以比的是 NAL 序列
        let a: Vec<&[u8]> = codec::split_annexb(&annexb);
        let b: Vec<&[u8]> = codec::split_annexb(&back);
        assert_eq!(a, b, "往返之后 NAL 序列必须一致");
    }

    #[test]
    fn avcc_length_prefix_uses_the_requested_width() {
        let annexb = vec![0, 0, 0, 1, 0x65, 0xAA, 0xBB];
        let two = annexb_to_avcc(&annexb, 2);
        assert_eq!(two, vec![0x00, 0x03, 0x65, 0xAA, 0xBB]);
        let four = annexb_to_avcc(&annexb, 4);
        assert_eq!(four, vec![0x00, 0x00, 0x00, 0x03, 0x65, 0xAA, 0xBB]);
    }

    #[test]
    fn short_avcc_is_not_avcc_and_never_panics() {
        // 恰好 7 字节：旧实现 len<7 放行后读 extradata[7] 会 panic。
        let seven = [1u8, 0x42, 0, 0x1E, 0xFF, 1, 0];
        assert!(!looks_like_avcc(&CodecId::H264, &seven));
        // Annex-B 参数集不能被当成 avcC，nal_length_size 也不能读随机字节。
        let annexb = annexb_params();
        assert!(!looks_like_avcc(&CodecId::H264, &annexb));
        assert_eq!(nal_length_size(&CodecId::H264, &annexb), 4);
        // 3 字节起始码的 Annex-B：旧实现会把第 4 字节当 lengthSizeMinusOne。
        let mut three = vec![0u8, 0, 1, 0x67, 0x42, 0x42, 0x42, 0x42];
        three.extend_from_slice(&crc8_stub());
        assert_eq!(nal_length_size(&CodecId::H264, &three), 4);
    }

    fn crc8_stub() -> [u8; 0] { [] }

    #[test]
    fn extradata_converts_both_ways_and_detects_form() {
        let annexb = annexb_params();
        let avcc = annexb_to_avcc_extradata(&CodecId::H264, &annexb, 4).unwrap();
        assert!(looks_like_avcc(&CodecId::H264, &avcc), "产出的必须是合法 avcC");
        assert!(!looks_like_avcc(&CodecId::H264, &annexb), "Annex-B 参数集不该被认成 avcC");
        assert_eq!(nal_length_size(&CodecId::H264, &avcc), 4);

        let back = avcc_to_annexb_extradata(&CodecId::H264, &avcc).unwrap();
        let a: Vec<&[u8]> = codec::split_annexb(&annexb);
        let b: Vec<&[u8]> = codec::split_annexb(&back);
        assert_eq!(a, b, "参数集往返必须一致");

        // 自动识别：两种形态都能转成另一种
        assert_eq!(extradata_to_avcc(&CodecId::H264, &annexb, 4).unwrap(), avcc);
        assert_eq!(extradata_to_annexb(&CodecId::H264, &avcc).unwrap(), back);
    }

    #[test]
    fn extradata_errors_are_explicit_not_panics() {
        assert!(annexb_to_avcc_extradata(&CodecId::H264, &[], 4).is_err(), "空参数集要报错");
        // 只有 SPS 没有 PPS
        let mut only_sps = vec![0, 0, 0, 1];
        only_sps.extend_from_slice(&sps_1080p());
        assert!(annexb_to_avcc_extradata(&CodecId::H264, &only_sps, 4).is_err());
        // 垃圾字节
        assert!(extradata_to_annexb(&CodecId::H264, &[0x11; 16]).is_err());
        assert!(extradata_to_annexb(&CodecId::H264, &[]).is_err());
    }

    #[test]
    fn checked_conversion_rejects_nals_that_overflow_the_length_prefix() {
        // 300 字节的 NAL 装不进 1 字节长度前缀（上限 255）
        let mut data = vec![0, 0, 0, 1, 0x65];
        data.extend(std::iter::repeat(0xAA).take(300));
        let err = annexb_to_avcc_checked(&data, 1).unwrap_err();
        assert!(format!("{err}").contains("长度前缀"), "{err}");
        // 4 字节前缀没问题
        let (out, any) = annexb_to_avcc_checked(&data, 4).unwrap();
        assert!(any);
        assert_eq!(&out[..4], &[0, 0, 1, 45]);
    }

    #[test]
    fn has_parameter_sets_detects_them() {
        assert!(has_parameter_sets(&CodecId::H264, &annexb_params()));
        assert!(!has_parameter_sets(&CodecId::H264, &[0, 0, 0, 1, 0x65, 0x11]));
    }

    #[test]
    fn av1_extradata_is_passed_through_untouched() {
        // av1C：marker(0x81) + profile/level + 位深/色度 + 保留
        let av1c = vec![0x81u8, 0x00, 0x0C, 0x00];
        assert!(is_av1c(&av1c));
        assert!(looks_like_avcc(&CodecId::Av1, &av1c), "av1C 本身就是配置盒的形态");
        // 关键：**原样透传**。AV1 没有 Annex-B 形态，走"按 NAL 拆"那条路会
        // 把 OBU 流拆坏（或者报"找不到起始码"）
        assert_eq!(extradata_to_avcc(&CodecId::Av1, &av1c, 4).unwrap(), av1c);
    }

    #[test]
    fn av1_extradata_that_is_not_av1c_says_why() {
        let err = extradata_to_avcc(&CodecId::Av1, &[0x00, 0x00, 0x00, 0x01, 0x67], 4);
        let text = format!("{}", err.expect_err("不是 av1C 就该报错"));
        assert!(text.contains("av1C"), "错误里要指名 av1C：{text}");
        assert!(
            !text.contains("起始码"),
            "不能掉进 NAL 拆分那条路（那会给出看不懂的错误）：{text}"
        );
        assert!(!is_av1c(&[0x81, 0x00]), "太短的也不算 av1C");
    }

    #[test]
    fn avcc_to_annexb_survives_broken_lengths() {
        let data = vec![0, 0, 0, 99, 0x65, 0x11];
        let out = avcc_to_annexb(&data, 4);
        assert_eq!(&out[..4], &[0, 0, 0, 1]);
        assert!(out.ends_with(&[0x65, 0x11]));
        // nal_len = 0 会被夹到 1，不能 panic
        let _ = avcc_to_annexb(&data, 0);
        let _ = annexb_to_avcc(&data, 0);
    }

    // ───────────────────── 与旧实现的对拍（不标准输入也要一致） ─────────────────────

    /// 优化前的参照实现：`split_annexb` 拆成切片数组再逐个拷。
    ///
    /// 单次扫描版本（`annexb_to_avcc_inner`）必须与它**逐字节相同** ——
    /// 包括各种不规范的起始码组合。这里把它原样抄一份当"黄金参照"，
    /// 免得以后有人顺手"优化"掉这条对拍。
    fn reference_annexb_to_avcc(data: &[u8], nal_len: u8) -> Vec<u8> {
        let nal_len = nal_len.clamp(1, 4) as usize;
        let nals = codec::split_annexb(data);
        let mut out = Vec::with_capacity(data.len() + nals.len() * nal_len);
        for n in nals {
            let len = n.len();
            for i in (0..nal_len).rev() {
                out.push(((len >> (8 * i)) & 0xFF) as u8);
            }
            out.extend_from_slice(n);
        }
        out
    }

    /// 穷举所有长度 ≤ 9 的 `{00, 01, AA}` 组合（含 3/4 字节起始码、连续起始码、
    /// 空 NAL、末尾只剩起始码、完全没有起始码），逐条与参照实现比对。
    #[test]
    fn single_pass_scan_matches_reference_on_every_short_combination() {
        const ALPHABET: [u8; 3] = [0x00, 0x01, 0xAA];
        let mut checked = 0usize;
        // 三进制计数器：0..=3^10 覆盖长度 0..=9 的全部组合
        let mut total = 1usize;
        for _ in 0..10 {
            total *= 3;
        }
        for code in 0..total {
            let mut n = code;
            let mut data = Vec::new();
            for _ in 0..10 {
                if n == 0 {
                    break;
                }
                data.push(ALPHABET[n % 3]);
                n /= 3;
            }
            for nal_len in [1u8, 2, 3, 4] {
                let got = annexb_to_avcc(&data, nal_len);
                let want = reference_annexb_to_avcc(&data, nal_len);
                assert_eq!(
                    got, want,
                    "与参照实现不一致：data={data:02X?} nal_len={nal_len}"
                );
                // `any` 必须与"参照实现拆出的 NAL 非空"一致
                let (_, any) = annexb_to_avcc_checked(&data, nal_len).unwrap();
                assert_eq!(
                    any,
                    !codec::split_annexb(&data).is_empty(),
                    "空输入的判定不一致：data={data:02X?}"
                );
                checked += 1;
            }
        }
        assert!(checked > 100_000, "穷举覆盖面太小：{checked}");
    }

    /// 随机字节（偏向 0x00 / 0x01，命中起始码的概率远高于真实码流）上的对拍。
    #[test]
    fn single_pass_scan_matches_reference_on_random_data() {
        // 固定种子的 LCG：失败可复现，不引入 rand 依赖
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for case in 0..20_000 {
            let len = (next() % 400) as usize;
            let mut data = Vec::with_capacity(len);
            for _ in 0..len {
                // 一半概率直接给 0/1（制造起始码），另一半给普通字节
                let b = match next() % 8 {
                    0 => 0x00,
                    1 => 0x01,
                    2 => 0x00,
                    _ => (next() & 0xFF) as u8,
                };
                data.push(b);
            }
            for nal_len in [1u8, 2, 3, 4] {
                assert_eq!(
                    annexb_to_avcc(&data, nal_len),
                    reference_annexb_to_avcc(&data, nal_len),
                    "随机用例 #{case} 与参照实现不一致（len={} nal_len={nal_len}）",
                    data.len()
                );
            }
        }
    }

    /// 真实形态的边界：混合 3/4 字节起始码、参数集与帧、末尾带/不带内容。
    #[test]
    fn single_pass_scan_handles_real_world_start_code_mix() {
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("空", vec![]),
            ("只有 3 字节起始码", vec![0, 0, 1]),
            ("只有 4 字节起始码", vec![0, 0, 0, 1]),
            ("起始码后无内容", vec![0, 0, 0, 1, 0, 0, 1]),
            ("连续三个起始码", vec![0, 0, 1, 0, 0, 1, 0, 0, 1]),
            ("单个 0", vec![0]),
            ("两个 0", vec![0, 0]),
            ("全零", vec![0; 32]),
            ("没有起始码", vec![0x65, 0x11, 0x22, 0x33]),
            // 4 字节 + 3 字节混用（TS 转封装时很常见）
            (
                "混用 3/4 字节",
                vec![0, 0, 0, 1, 0x67, 0x42, 0, 0, 1, 0x68, 0xCE, 0, 0, 0, 1, 0x65, 0x88],
            ),
            // NAL 内容里出现 00 00 01（防竞争字节被破坏的坏码流）
            (
                "内容里含伪起始码",
                vec![0, 0, 1, 0x65, 0xAA, 0, 0, 1, 0xBB],
            ),
            // 五个 0 后跟 1：4 字节起始码前还多一个 0
            ("五个 0 加 1", vec![0, 0, 0, 0, 0, 1, 0x65]),
        ];
        for (name, data) in cases {
            for nal_len in [1u8, 2, 3, 4] {
                assert_eq!(
                    annexb_to_avcc(&data, nal_len),
                    reference_annexb_to_avcc(&data, nal_len),
                    "用例「{name}」与参照实现不一致（nal_len={nal_len}）"
                );
            }
        }
    }

    /// 单次扫描的 `find_zero` 不能漏掉任何 0 —— 它决定了起始码能不能被找到。
    #[test]
    fn find_zero_finds_every_zero() {
        // 穷举 0..=8 字节的 {00, 01, FF} 组合，逐个断言"第一个 0 的位置"
        const ALPHABET: [u8; 3] = [0x00, 0x01, 0xFF];
        for code in 0..6561usize {
            // 3^8
            let mut n = code;
            let mut data = Vec::new();
            for _ in 0..8 {
                data.push(ALPHABET[n % 3]);
                n /= 3;
            }
            for from in 0..=data.len() {
                let want = data[from..].iter().position(|&b| b == 0).map(|p| p + from);
                assert_eq!(find_zero(&data, from), want, "data={data:02X?} from={from}");
            }
        }
    }
}
