//! FLV 解封装：`FLV header + [Tag]*`，H.264 画面 + AAC / MP3 声音。
//!
//! 与 [`crate::mp4`] / [`crate::mkv`] 保持同一条约定：H.264 轨的 `extradata`
//! 是 `avcC` 载荷，采样输出 Annex-B；AAC 的 `extradata` 是 `AudioSpecificConfig`，
//! 采样是裸帧；MP3 没有 `extradata`。FLV 时间戳本身是毫秒，这里直接采用
//! 1000 Hz 时基（`pts` / `dts` 都是毫秒刻度）。
//!
//! `onMetaData` 只读常用字段（duration / width / height / framerate），
//! 不认识的 AMF 类型按 AMF0 的长度规则跳过，绝不因为一条元数据让整份文件打不开。

use std::collections::VecDeque;
use std::sync::Arc;

use me_core::{CodecId, MediaError, MediaInfo, MediaKind, Packet, ReadAt, Result, Timebase, Track};

use crate::codec;

const TAG_AUDIO: u8 = 8;
const TAG_VIDEO: u8 = 9;
const TAG_SCRIPT: u8 = 18;

const MAX_TAG_BYTES: usize = 16 * 1024 * 1024;
const SCAN_MAX_TAGS: usize = 2048;

/// 文件头探测：`FLV` + 版本 1 + flags 只允许 audio/video 两位 + DataOffset ≥ 9。
pub fn looks_like_flv(head: &[u8]) -> bool {
    if head.len() < 13 || &head[..3] != b"FLV" || head[3] != 1 {
        return false;
    }
    if head[4] & !0x05 != 0 {
        return false;
    }
    let offset = u32::from_be_bytes([head[5], head[6], head[7], head[8]]);
    offset >= 9 && (offset as usize) + 4 <= head.len().max(13) && (offset as usize) <= 4096
}

#[derive(Default)]
struct Meta {
    duration_us: Option<i64>,
    width: u32,
    height: u32,
    frame_rate: Option<(u32, u32)>,
}

pub struct FlvDemuxer {
    src: Arc<dyn ReadAt>,
    first_tag_pos: u64,
    pos: u64,
    info: MediaInfo,
    video_id: Option<u32>,
    audio_id: Option<u32>,
    video_nal_len: u8,
    pending: VecDeque<Packet>,
}

impl FlvDemuxer {
    pub fn new(src: Arc<dyn ReadAt>, source: &str) -> Result<Self> {
        let head = src.read_range(0, 13)?;
        if !looks_like_flv(&head) && !(head.len() >= 9 && &head[..3] == b"FLV" && head[3] == 1) {
            return Err(MediaError::container("不是 FLV 文件（缺少 FLV 头）"));
        }
        let flags = head[4];
        let data_offset = u32::from_be_bytes([head[5], head[6], head[7], head[8]]) as u64;
        if data_offset < 9 {
            return Err(MediaError::container(format!("FLV DataOffset={data_offset} 非法")));
        }
        let first_tag_pos = data_offset + 4; // 跳过 PreviousTagSize0

        let mut meta = Meta::default();
        let mut avcc: Vec<u8> = Vec::new();
        let mut asc: Vec<u8> = Vec::new();
        let mut mp3_rate = 0u32;
        let mut mp3_channels = 0u16;
        let mut audio_is_mp3 = false;
        let mut video_seen_data = false;
        let mut audio_seen_data = false;
        let want_video = flags & 0x04 != 0;
        let want_audio = flags & 0x01 != 0;

        // 扫头部，拿到脚本元数据与两路 sequence header。只扫描到两路都出现首个
        // 媒体 Tag 为止（或上限），然后把读取位置复位到第一个 Tag，不丢采样。
        let mut scan_pos = first_tag_pos;
        for _ in 0..SCAN_MAX_TAGS {
            let Some(tag) = read_tag(&*src, scan_pos)? else { break };
            scan_pos = tag.next_pos;
            match tag.kind {
                TAG_SCRIPT => {
                    if meta.duration_us.is_none() && meta.width == 0 {
                        parse_on_metadata(&tag.body, &mut meta);
                    }
                }
                TAG_VIDEO if !tag.body.is_empty() => {
                    let frame_type = tag.body[0] >> 4;
                    let codec_id = tag.body[0] & 0x0F;
                    if codec_id != 7 {
                        return Err(MediaError::Unsupported(format!(
                            "FLV 画面只支持 H.264（AVC），这里是 FLV codec id {codec_id}"
                        )));
                    }
                    if tag.body.len() >= 5 {
                        match tag.body[1] {
                            0 => {
                                if avcc.is_empty() {
                                    avcc = tag.body[5..].to_vec();
                                }
                            }
                            1 => video_seen_data = true,
                            _ => {}
                        }
                    }
                    let _ = frame_type;
                }
                TAG_AUDIO if !tag.body.is_empty() => {
                    let format = tag.body[0] >> 4;
                    match format {
                        10 => {
                            if tag.body.len() >= 2 {
                                match tag.body[1] {
                                    0 => {
                                        if asc.is_empty() {
                                            asc = tag.body[2..].to_vec();
                                        }
                                    }
                                    1 => audio_seen_data = true,
                                    _ => {}
                                }
                            }
                        }
                        2 | 14 => {
                            audio_is_mp3 = true;
                            if let Some((r, c)) = tag.body.get(1..).and_then(parse_mp3_info) {
                                mp3_rate = r;
                                mp3_channels = c;
                            }
                            audio_seen_data = true;
                        }
                        other => {
                            return Err(MediaError::Unsupported(format!(
                                "FLV 声音只支持 AAC / MP3，这里是 FLV SoundFormat {other}"
                            )));
                        }
                    }
                }
                _ => {}
            }
            if (!want_video || video_seen_data) && (!want_audio || audio_seen_data) {
                break;
            }
            if !want_video && !want_audio && scan_pos > first_tag_pos + 1024 * 1024 {
                break;
            }
        }

        let mut tracks = Vec::new();
        let mut video_id = None;
        let mut audio_id = None;
        let mut video_nal_len = 4u8;
        if !avcc.is_empty() {
            let (w, h) = size_from_avcc(&avcc).unwrap_or((0, 0));
            video_nal_len = avcc.get(4).map(|b| (b & 0x03) + 1).unwrap_or(4);
            let mut t = Track::new(1, MediaKind::Video, CodecId::H264, Timebase::new(1000));
            t.extradata = avcc;
            t.width = if meta.width > 0 { meta.width } else { w };
            t.height = if meta.height > 0 { meta.height } else { h };
            t.frame_rate = meta.frame_rate;
            video_id = Some(1);
            tracks.push(t);
        }
        let has_audio = !asc.is_empty() || audio_is_mp3 || audio_seen_data;
        if has_audio {
            let id = if tracks.is_empty() { 1 } else { 2 };
            if !asc.is_empty() {
                let (rate, ch) = parse_asc(&asc).unwrap_or((44_100, 2));
                let mut t = Track::new(id, MediaKind::Audio, CodecId::Aac, Timebase::new(1000));
                t.extradata = asc;
                t.sample_rate = rate;
                t.channels = ch;
                audio_id = Some(id);
                tracks.push(t);
            } else if audio_is_mp3 || audio_seen_data {
                let mut t = Track::new(id, MediaKind::Audio, CodecId::Mp3, Timebase::new(1000));
                t.sample_rate = if mp3_rate > 0 { mp3_rate } else { 44_100 };
                t.channels = if mp3_channels > 0 { mp3_channels } else { 2 };
                audio_id = Some(id);
                tracks.push(t);
            }
        }
        if tracks.is_empty() {
            return Err(MediaError::container("FLV 里没有可识别的 H.264 / AAC / MP3 轨道"));
        }

        let info = MediaInfo {
            container: "flv".into(),
            duration_us: meta.duration_us,
            bitrate: None,
            tracks,
            source: source.to_string(),
        };
        Ok(Self {
            src,
            first_tag_pos,
            pos: first_tag_pos,
            info,
            video_id,
            audio_id,
            video_nal_len,
            pending: VecDeque::new(),
        })
    }

    fn read_next_packet(&mut self) -> Result<Option<(u64, Packet)>> {
        loop {
            let tag_pos = self.pos;
            let Some(tag) = read_tag(&*self.src, tag_pos)? else { return Ok(None) };
            self.pos = tag.next_pos;
            match tag.kind {
                TAG_VIDEO => {
                    let Some(id) = self.video_id else { continue };
                    if tag.body.len() < 5 {
                        continue;
                    }
                    let frame_type = tag.body[0] >> 4;
                    let pkt_type = tag.body[1];
                    if pkt_type != 1 {
                        continue;
                    }
                    let cts = decode_avc_cts(&tag.body[2..5]);
                    let raw = &tag.body[5..];
                    let data = codec::length_prefixed_to_annexb(raw, self.video_nal_len);
                    let keyframe = frame_type == 1 || has_idr_nal(&data);
                    let dts = tag.ts_ms;
                    let mut p = Packet::new(id, dts + cts, dts, 0, data);
                    p.keyframe = keyframe;
                    return Ok(Some((tag_pos, p)));
                }
                TAG_AUDIO => {
                    let Some(id) = self.audio_id else { continue };
                    if tag.body.is_empty() {
                        continue;
                    }
                    let format = tag.body[0] >> 4;
                    let data = match format {
                        10 => {
                            if tag.body.len() < 2 || tag.body[1] != 1 {
                                continue;
                            }
                            tag.body[2..].to_vec()
                        }
                        2 | 14 => tag.body[1..].to_vec(),
                        _ => continue,
                    };
                    if data.is_empty() {
                        continue;
                    }
                    let p = Packet::new(id, tag.ts_ms, tag.ts_ms, 0, data);
                    return Ok(Some((tag_pos, p)));
                }
                _ => continue,
            }
        }
    }
}

struct FlvTag {
    kind: u8,
    ts_ms: i64,
    body: Vec<u8>,
    next_pos: u64,
}

fn read_tag(src: &dyn ReadAt, pos: u64) -> Result<Option<FlvTag>> {
    let hdr = src.read_range(pos, 11)?;
    if hdr.is_empty() {
        return Ok(None);
    }
    if hdr.len() < 11 {
        return Ok(None);
    }
    let kind = hdr[0];
    if !matches!(kind, TAG_AUDIO | TAG_VIDEO | TAG_SCRIPT) {
        if kind == 0 && hdr.iter().all(|&b| b == 0) {
            return Ok(None);
        }
        return Err(MediaError::container(format!(
            "FLV Tag 类型非法：0x{kind:02X}（偏移 {pos}）"
        )));
    }
    let size = ((hdr[1] as usize) << 16) | ((hdr[2] as usize) << 8) | hdr[3] as usize;
    if size > MAX_TAG_BYTES {
        return Err(MediaError::container(format!("FLV Tag 过大：{size} 字节")));
    }
    let ts_ms = ((hdr[4] as i64) << 16) | ((hdr[5] as i64) << 8) | hdr[6] as i64
        | ((hdr[7] as i64) << 24);
    let body = src.read_range(pos + 11, size)?;
    if body.len() < size {
        return Ok(None);
    }
    let next_pos = pos + 11 + size as u64 + 4;
    Ok(Some(FlvTag { kind, ts_ms, body, next_pos }))
}

fn has_idr_nal(annexb: &[u8]) -> bool {
    codec::split_annexb(annexb).iter().any(|nal| codec::h264_nal_type(nal) == Some(5))
}

fn size_from_avcc(avcc: &[u8]) -> Option<(u32, u32)> {
    let num = *avcc.get(5)? as usize;
    if num == 0 {
        return None;
    }
    let len = u16::from_be_bytes([*avcc.get(6)?, *avcc.get(7)?]) as usize;
    let sps = avcc.get(8..8 + len)?;
    let mut nal = Vec::with_capacity(len + 1);
    nal.push(0x67);
    nal.extend_from_slice(sps);
    let info = codec::parse_h264_sps(&nal)?;
    (info.width > 0 && info.height > 0).then_some((info.width, info.height))
}

/// AudioSpecificConfig → `(采样率, 声道数)`（AAC-LC 常用值）。
fn parse_asc(asc: &[u8]) -> Option<(u32, u16)> {
    if asc.len() < 2 {
        return None;
    }
    let mut bits = 0u64;
    for &b in asc.iter().take(5) {
        bits = (bits << 8) | b as u64;
    }
    let total_bits = asc.len().min(5) * 8;
    let read = |start: usize, n: usize| -> Option<u32> {
        if start + n > total_bits {
            return None;
        }
        let shift = total_bits - start - n;
        Some(((bits >> shift) & ((1u64 << n) - 1)) as u32)
    };
    let obj = read(0, 5)?;
    let sfi = read(5, 4)?;
    let ch_cfg = read(9, 4)?;
    let rates = [96_000u32, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000, 7_350];
    let rate = if sfi == 0xF {
        read(13, 24)?
    } else {
        *rates.get(sfi as usize)?
    };
    // GA specific config 之后才可能有显式声道数；大多数文件用 ch_cfg 描述。
    let channels = if ch_cfg != 0 {
        match ch_cfg {
            7 => 8,
            n => n as u16,
        }
    } else if obj == 5 || obj == 29 {
        // （HE-AAC 这里只做宽容回退；AAC-LC 正常不会走到）
        2
    } else {
        2
    };
    Some((rate, channels))
}

fn parse_mp3_info(data: &[u8]) -> Option<(u32, u16)> {
    let i = data.windows(2).position(|w| w[0] == 0xFF && (w[1] & 0xE0) == 0xE0)?;
    let h = data.get(i..i + 4)?;
    let ver = (h[1] >> 3) & 0x03;
    let layer = (h[1] >> 1) & 0x03;
    if ver == 1 || layer != 1 {
        return None; // 只认 Layer III
    }
    let sri = ((h[2] >> 2) & 0x03) as usize;
    if sri == 3 {
        return None;
    }
    let base = [44_100u32, 48_000, 32_000];
    let rate = match ver {
        3 => base[sri],
        2 => base[sri] / 2,
        0 => base[sri] / 4,
        _ => return None,
    };
    let mode = (h[3] >> 6) & 0x03;
    Some((rate, if mode == 3 { 1 } else { 2 }))
}

/// AMF0 `onMetaData` 的最小解析：只取 duration / width / height / framerate。
fn parse_on_metadata(payload: &[u8], meta: &mut Meta) {
    let mut r = AmfReader { d: payload, p: 0 };
    if r.u8() != Some(0x02) {
        return;
    }
    let Some(name) = r.string() else { return };
    if name != "onMetaData" {
        return;
    }
    let Some(kind) = r.u8() else { return };
    match kind {
        0x08 => {
            let _ = r.u32();
        }
        0x03 => {}
        _ => return,
    }
    let mut guard = 0usize;
    while guard < 128 {
        guard += 1;
        let Some(key) = r.string() else { break };
        let Some(ty) = r.u8() else { break };
        match ty {
            0x00 => {
                if let Some(v) = r.f64() {
                    match key.as_str() {
                        "duration" if v.is_finite() && v > 0.0 => {
                            meta.duration_us = Some((v * 1_000_000.0).round() as i64);
                        }
                        "width" if v.is_finite() && v > 0.0 => meta.width = v.round() as u32,
                        "height" if v.is_finite() && v > 0.0 => meta.height = v.round() as u32,
                        "framerate" if v.is_finite() && v > 0.0 => {
                            meta.frame_rate = rational_from_f64(v);
                        }
                        _ => {}
                    }
                }
            }
            0x01 => {
                let _ = r.u8();
            }
            0x02 => {
                let _ = r.string();
            }
            0x03 => {
                if !skip_object(&mut r) {
                    break;
                }
            }
            0x05 | 0x06 => {
                let _ = r.u8();
                let _ = r.u16();
            }
            0x07 => {
                let _ = r.u16();
            }
            0x08 => {
                let _ = r.u32();
                if !skip_ecma_pairs(&mut r) {
                    break;
                }
            }
            0x0A => {
                let _ = r.u32();
            }
            0x0B => {
                let _ = r.f64();
                let _ = r.u16();
            }
            0x0C => {
                if let Some(n) = r.u32() {
                    if !r.skip(n as usize) {
                        break;
                    }
                }
            }
            0x0F => {
                // XMLDocument 与长字符串一样是 4 字节长度
                if let Some(n) = r.u32() {
                    if !r.skip(n as usize) {
                        break;
                    }
                }
            }
            _ => break,
        }
        if r.p >= r.d.len() {
            break;
        }
    }
}

fn rational_from_f64(v: f64) -> Option<(u32, u32)> {
    for den in [1u32, 10, 100, 1000] {
        let num = (v * den as f64).round();
        if num > 0.0 && (num / den as f64 - v).abs() < 1.0 / den as f64 {
            let mut n = num as u32;
            let mut d = den;
            while d > 1 && n % 2 == 0 && d % 2 == 0 {
                n /= 2;
                d /= 2;
            }
            return Some((n, d));
        }
    }
    Some(((v.round() as u32).max(1), 1))
}

fn skip_object(r: &mut AmfReader<'_>) -> bool {
    for _ in 0..64 {
        let Some(key) = r.string() else { return false };
        if key.is_empty() {
            let Some(k) = r.u8() else { return false };
            if k == 0x09 {
                return true;
            }
            r.p -= 1;
        }
        if !skip_value(r) {
            return false;
        }
    }
    false
}

fn skip_ecma_pairs(r: &mut AmfReader<'_>) -> bool {
    for _ in 0..64 {
        if r.p + 3 <= r.d.len() && &r.d[r.p..r.p + 3] == b"\x00\x00\x09" {
            r.p += 3;
            return true;
        }
        let Some(key) = r.string() else { return false };
        if key.is_empty() {
            let Some(k) = r.u8() else { return false };
            if k == 0x09 {
                return true;
            }
            r.p -= 1;
        }
        if !skip_value(r) {
            return false;
        }
    }
    false
}

fn skip_value(r: &mut AmfReader<'_>) -> bool {
    let Some(ty) = r.u8() else { return false };
    match ty {
        0x00 => r.skip(8),
        0x01 => r.skip(1),
        0x02 => r.string().is_some(),
        0x03 => skip_object(r),
        0x05 | 0x06 => r.skip(3),
        0x07 => r.skip(2),
        0x08 => {
            if r.u32().is_none() {
                return false;
            }
            skip_ecma_pairs(r)
        }
        0x0A => {
            let Some(n) = r.u32() else { return false };
            for _ in 0..n.min(1024) {
                if !skip_value(r) {
                    return false;
                }
            }
            true
        }
        0x0B => r.skip(10),
        0x0C | 0x0F => {
            let Some(n) = r.u32() else { return false };
            r.skip(n as usize)
        }
        _ => false,
    }
}

struct AmfReader<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> AmfReader<'a> {
    fn u8(&mut self) -> Option<u8> {
        let v = *self.d.get(self.p)?;
        self.p += 1;
        Some(v)
    }
    fn u16(&mut self) -> Option<u16> {
        let b = self.d.get(self.p..self.p + 2)?;
        self.p += 2;
        Some(u16::from_be_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Option<u32> {
        let b = self.d.get(self.p..self.p + 4)?;
        self.p += 4;
        Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f64(&mut self) -> Option<f64> {
        let b = self.d.get(self.p..self.p + 8)?;
        self.p += 8;
        Some(f64::from_be_bytes(b.try_into().ok()?))
    }
    fn skip(&mut self, n: usize) -> bool {
        if self.p.saturating_add(n) > self.d.len() {
            return false;
        }
        self.p += n;
        true
    }
    fn string(&mut self) -> Option<String> {
        let n = self.u16()? as usize;
        let b = self.d.get(self.p..self.p + n)?;
        self.p += n;
        Some(String::from_utf8_lossy(b).into_owned())
    }
}

/// 解码 FLV AVCVIDEOPACKET 的 CompositionTime 字段（3 字节大端）。
///
/// 规范（Adobe FLV spec / Enhanced RTMP）明确 CTS 是 24 位**有符号**整数
/// （SI24，范围 -8388608..=8388607），编码时直接取低 24 位二进制补码。
/// 旧实现用 `[0, b0, b1, b2]` 当无符号 24 位解析：负 CTS（启用 B 帧且
/// 首帧 PTS 小于 DTS 时常见）会变成 ~1677 万毫秒的超大正值，导致
/// PTS/DTS 顺序崩坏、音画严重不同步、seek 目标全部错位。
fn decode_avc_cts(bytes: &[u8]) -> i64 {
    let raw = ((bytes[0] as i32) << 16) | ((bytes[1] as i32) << 8) | bytes[2] as i32;
    // 24 位符号扩展
    let signed = if raw & 0x0080_0000 != 0 {
        raw | !0x00FF_FFFF
    } else {
        raw
    };
    signed as i64
}

impl crate::demux::Demuxer for FlvDemuxer {
    fn info(&self) -> MediaInfo {
        self.info.clone()
    }

    fn next_packet(&mut self) -> Result<Option<Packet>> {
        if let Some(p) = self.pending.pop_front() {
            return Ok(Some(p));
        }
        let Some((_, p)) = self.read_next_packet()? else { return Ok(None) };
        Ok(Some(p))
    }

    fn seek(&mut self, pts_us: i64) -> Result<i64> {
        let target_ms = pts_us.div_euclid(1000);
        let mut scan = self.first_tag_pos;
        let mut prev: Option<(i64, u64)> = None;
        let mut first_audio: Option<(i64, u64)> = None;
        let mut done = None;
        loop {
            let tag_pos = scan;
            let Some(tag) = read_tag(&*self.src, scan)? else { break };
            scan = tag.next_pos;
            let is_primary = if self.video_id.is_some() {
                tag.kind == TAG_VIDEO
            } else {
                tag.kind == TAG_AUDIO
            };
            if !is_primary || tag.body.len() < 2 {
                continue;
            }
            let (ts, key) = if tag.kind == TAG_VIDEO {
                if tag.body.len() < 5 || tag.body[1] != 1 || tag.body[0] & 0x0F != 7 {
                    continue;
                }
                let cts = decode_avc_cts(&tag.body[2..5]);
                let raw = &tag.body[5..];
                let annexb = codec::length_prefixed_to_annexb(raw, self.video_nal_len);
                let key = tag.body[0] >> 4 == 1 || has_idr_nal(&annexb);
                (tag.ts_ms + cts, key)
            } else {
                if self.audio_id.is_none() {
                    continue;
                }
                if tag.body[0] >> 4 == 10 && (tag.body.len() < 2 || tag.body[1] != 1) {
                    continue;
                }
                (tag.ts_ms, true)
            };
            if tag.kind == TAG_AUDIO && self.video_id.is_none() {
                if first_audio.is_none() {
                    first_audio = Some((ts, tag_pos));
                }
                if ts <= target_ms {
                    prev = Some((ts, tag_pos));
                } else {
                    done = Some((ts, tag_pos));
                    break;
                }
                continue;
            }
            if !key {
                continue;
            }
            if ts <= target_ms {
                prev = Some((ts, tag_pos));
            } else {
                done = Some((ts, tag_pos));
                break;
            }
        }
        let chosen = if self.video_id.is_some() {
            prev.or(done)
        } else {
            prev.or(first_audio).or(done)
        };
        if let Some((ts, pos)) = chosen {
            self.pos = pos;
            self.pending.clear();
            Ok(ts * 1000)
        } else {
            self.pos = self.first_tag_pos;
            self.pending.clear();
            Ok(0)
        }
    }

    fn duration_us(&self) -> Option<i64> {
        self.info.duration_us
    }

    fn container(&self) -> &'static str {
        "flv"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::Demuxer;
    use crate::probe::{sniff_bytes, ContainerFormat};
    use me_core::Cursor;

    fn tag(kind: u8, ts: u32, body: &[u8]) -> Vec<u8> {
        let n = body.len();
        let mut v = vec![kind, (n >> 16) as u8, (n >> 8) as u8, n as u8];
        v.extend_from_slice(&[(ts >> 16) as u8, (ts >> 8) as u8, ts as u8, (ts >> 24) as u8]);
        v.extend_from_slice(&[0, 0, 0]);
        v.extend_from_slice(body);
        v.extend_from_slice(&((11 + n) as u32).to_be_bytes());
        v
    }

    fn avcc() -> Vec<u8> {
        // avcC：version + profile/compat/level + lengthSizeMinusOne=3 + SPS 数组
        let sps = [
            0x67, 0x42, 0x00, 0x1E, 0x95, 0xA8, 0x28, 0x0F, 0x00, 0x44, 0xFC, 0xB8, 0x08, 0x80,
            0x00, 0x03, 0x00, 0x08, 0x00, 0x00, 0x03, 0x01, 0xE0, 0x78, 0xB1, 0x6C, 0x90,
        ];
        let mut v = vec![1, 0x42, 0x00, 0x1E, 0xFF, 0xE1];
        v.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        v.extend_from_slice(&sps);
        v.push(1);
        v.extend_from_slice(&4u16.to_be_bytes());
        v.extend_from_slice(&[0x68, 0xCE, 0x3C, 0x80]);
        v
    }

    fn meta_body() -> Vec<u8> {
        let mut v = vec![0x02, 0x00, 0x0A];
        v.extend_from_slice(b"onMetaData");
        v.push(0x08);
        v.extend_from_slice(&4u32.to_be_bytes());
        for (k, val) in [
            ("duration", 12.5f64),
            ("width", 640.0f64),
            ("height", 360.0f64),
            ("framerate", 25.0f64),
        ] {
            v.extend_from_slice(&(k.len() as u16).to_be_bytes());
            v.extend_from_slice(k.as_bytes());
            v.push(0x00);
            v.extend_from_slice(&val.to_be_bytes());
        }
        v
    }

    fn sample_flv() -> Vec<u8> {
        let mut v = b"FLV\x01\x05\x00\x00\x00\x09\x00\x00\x00\x00".to_vec();
        v.extend_from_slice(&tag(TAG_SCRIPT, 0, &meta_body()));
        let mut vcfg = vec![0x17, 0, 0, 0, 0];
        vcfg.extend_from_slice(&avcc());
        v.extend_from_slice(&tag(TAG_VIDEO, 0, &vcfg));
        v.extend_from_slice(&tag(TAG_AUDIO, 0, &[0xAF, 0x00, 0x12, 0x10]));
        // 关键帧：CTS = 80 ms
        let mut vp = vec![0x17, 1, 0, 0, 80, 0, 0, 0, 6, 0x65, 0x11, 0x22, 0x33, 0x44];
        v.extend_from_slice(&tag(TAG_VIDEO, 100, &vp));
        // 音频帧
        v.extend_from_slice(&tag(TAG_AUDIO, 120, &[0xAF, 1, 0x21, 0x10, 0x05]));
        // 非关键帧
        let vp2 = vec![0x27, 1, 0, 0, 0, 0, 0, 0, 1, 0x41];
        v.extend_from_slice(&tag(TAG_VIDEO, 140, &vp2));
        v
    }

    #[test]
    fn detects_flv_header() {
        let f = sample_flv();
        assert!(looks_like_flv(&f));
        assert_eq!(sniff_bytes(&f), ContainerFormat::Flv);
    }

    #[test]
    fn probes_tracks_and_metadata() {
        let d = FlvDemuxer::new(Arc::new(Cursor::new(sample_flv())), "x.flv").unwrap();
        let info = crate::demux::Demuxer::info(&d);
        assert_eq!(info.container, "flv");
        assert_eq!(info.duration_us, Some(12_500_000));
        assert_eq!(info.tracks.len(), 2);
        let v = info.video().unwrap();
        assert_eq!(v.codec, CodecId::H264);
        assert_eq!(v.width, 640);
        assert_eq!(v.height, 360);
        assert_eq!(v.frame_rate, Some((25, 1)));
        assert_eq!(v.timebase, Timebase::new(1000));
        assert_eq!(v.extradata, avcc());
        let a = info.audio().unwrap();
        assert_eq!(a.codec, CodecId::Aac);
        assert_eq!(a.sample_rate, 44_100);
        assert_eq!(a.channels, 2);
    }

    #[test]
    fn emits_annexb_video_with_cts_and_audio_frames() {
        let mut d = FlvDemuxer::new(Arc::new(Cursor::new(sample_flv())), "x.flv").unwrap();
        let p1 = d.next_packet().unwrap().unwrap();
        assert_eq!(p1.track_id, 1);
        assert_eq!(p1.dts, 100);
        assert_eq!(p1.pts, 180);
        assert!(p1.keyframe);
        assert_eq!(p1.data, vec![0, 0, 0, 1, 0x65, 0x11, 0x22, 0x33, 0x44]);
        let p2 = d.next_packet().unwrap().unwrap();
        assert_eq!(p2.track_id, 2);
        assert_eq!(p2.pts, 120);
        assert_eq!(p2.data, vec![0x21, 0x10, 0x05]);
        let p3 = d.next_packet().unwrap().unwrap();
        assert_eq!(p3.pts, 140);
        assert!(!p3.keyframe);
        assert!(d.next_packet().unwrap().is_none());
    }

    #[test]
    fn seek_lands_on_keyframe_at_or_before_target() {
        let mut d = FlvDemuxer::new(Arc::new(Cursor::new(sample_flv())), "x.flv").unwrap();
        assert_eq!(d.seek(150_000).unwrap(), 180_000);
        let p = d.next_packet().unwrap().unwrap();
        assert_eq!(p.pts, 180);
    }

    #[test]
    fn negative_composition_time_is_sign_extended() {
        assert_eq!(decode_avc_cts(&[0x00, 0x00, 0x00]), 0);
        assert_eq!(decode_avc_cts(&[0x00, 0x00, 0x50]), 80);
        assert_eq!(decode_avc_cts(&[0x7F, 0xFF, 0xFF]), 8_388_607);
        assert_eq!(decode_avc_cts(&[0xFF, 0xFF, 0xD8]), -40);
        assert_eq!(decode_avc_cts(&[0x80, 0x00, 0x00]), -8_388_608);
    }

    #[test]
    fn emits_negative_cts_and_seeks_by_decoded_pts() {
        let mut f = b"FLV\x01\x05\x00\x00\x00\x09\x00\x00\x00\x00".to_vec();
        let mut vcfg = vec![0x17, 0, 0, 0, 0];
        vcfg.extend_from_slice(&avcc());
        f.extend_from_slice(&tag(TAG_VIDEO, 0, &vcfg));
        // 关键帧 dts=1000ms, CTS=-40ms → pts=960ms
        let vp = vec![0x17, 1, 0xFF, 0xFF, 0xD8, 0, 0, 0, 1, 0x65];
        f.extend_from_slice(&tag(TAG_VIDEO, 1000, &vp));
        let mut d = FlvDemuxer::new(Arc::new(Cursor::new(f)), "neg.flv").unwrap();
        let p = d.next_packet().unwrap().unwrap();
        assert_eq!(p.dts, 1000);
        assert_eq!(p.pts, 960, "负 CTS 必须符号扩展为 dts-40，而非 1677 万");
        assert!(p.keyframe);
        // PTS 已倒退到 960ms：seek(950ms) 应命中该关键帧
        assert_eq!(d.seek(950_000).unwrap(), 960_000);
    }
}
