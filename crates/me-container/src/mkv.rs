//! Matroska / WebM 解封装（`.mkv` / `.webm` / `.mka` / `.weba`）。
//!
//! ## 为什么补这一块
//!
//! 市面上下载回来的「音视频分离」资源里，除了 DASH 的 fMP4 与 HLS 的 TS，
//! 很大一部分是 **Matroska 家族**：视频站导出的 `.webm`（VP9 / AV1 + Opus）、
//! 影视资源站的 `.mkv`（H.264 / H.265 + AAC / AC-3）。在这之前引擎完全认不出
//! 它们 —— `probe` 会说"无法识别的容器"，合并更是无从谈起。
//!
//! ## 与别的解封装器共享的那套约定
//!
//! - **`extradata` 保留容器原始形态**（avcC / hvcC / av1C / vpcC / OpusHead /
//!   AudioSpecificConfig），与 fMP4 那条链完全一致 —— 因为 Matroska 的
//!   `CodecPrivate` 存放的就是这些东西；
//! - **`Packet::data` 里的视频一律是 Annex-B**，所以 H.264 / H.265 的采样要按
//!   `avcC` / `hvcC` 声明的长度宽度做转换（[`codec::length_prefixed_to_annexb`]，
//!   与 fMP4 共用同一份实现）；AV1 的 OBU、VP9 的压缩帧、音频帧都原样搬。
//!
//! ## 时间戳：MKV 只给 PTS
//!
//! 块的 timestamp 是**显示时间**，而块在文件里是**按解码顺序**存的。
//! 无 B 帧时两者一致（WebM 的 VP9/AV1、大多数 H.264 配置都如此），直接用；
//! 一旦 PTS 在存储顺序里回退（有 B 帧），就把 DTS 按"上一帧 + 步长"推上去保证
//! 单调 —— fMP4 封装器会当场拒绝倒退的 `tfdt`，而"一条流直接读不了"比
//! "重构出来的 DTS 略有偏差"糟得多。
//!
//! 采样时长同样不在块里：只能等**同一条轨的下一帧**来了才知道这一帧有多长
//! （见 [`MkvDemuxer::push_with_duration`]）。
//!
//! ## 明确不支持的（宁可报错，不产出坏文件）
//!
//! - **Vorbis**：引擎没有它的解码器，`CodecId` 里也没有这个变体。
//!
//! FLAC **已支持**：`CodecPrivate` 是 `fLaC` 头 + 元数据块序列，读入时就地规范化成
//! 引擎内部的 `dfLa` 载荷形态（见 [`crate::flac_config`]，与 Opus 同一条纪律）。
//!
//! 字幕轨与非音视频轨**直接跳过**（`.mkv` 带字幕是常态，不该因此整个读不了）；
//! 但**一条能用的音视频轨都没有**时仍然报错。

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use me_core::{CodecId, MediaError, MediaInfo, MediaKind, MediaTags, Packet, ReadAt, Result, Timebase, Track};

use crate::codec;
use crate::demux::Demuxer;

// ── EBML 元素 ID ──
const ID_EBML: u32 = 0x1A45_DFA3;
const ID_SEGMENT: u32 = 0x1853_8067;
const ID_INFO: u32 = 0x1549_A966;
const ID_TITLE: u32 = 0x7BA9;
const ID_TAGS: u32 = 0x1254_C367;
const ID_TAG: u32 = 0x7373;
const ID_SIMPLE_TAG: u32 = 0x67C8;
const ID_TAG_NAME: u32 = 0x45A3;
const ID_TAG_STRING: u32 = 0x4487;
const ID_SEEK_HEAD: u32 = 0x114D_9B74;
const ID_SEEK: u32 = 0x4DBB;
const ID_SEEK_ID: u32 = 0x53AB;
const ID_SEEK_POSITION: u32 = 0x53AC;
const ID_CUES: u32 = 0x1C53_BB6B;
const ID_CUE_POINT: u32 = 0xBB;
const ID_CUE_TIME: u32 = 0xB3;
const ID_CUE_TRACK_POSITIONS: u32 = 0xB7;
const ID_CUE_TRACK: u32 = 0xF7;
const ID_CUE_CLUSTER_POSITION: u32 = 0xF1;
const ID_TIMESTAMP_SCALE: u32 = 0x2AD7_B1;
const ID_DURATION: u32 = 0x4489;
const ID_TRACKS: u32 = 0x1654_AE6B;
const ID_TRACK_ENTRY: u32 = 0xAE;
const ID_TRACK_NUMBER: u32 = 0xD7;
const ID_TRACK_TYPE: u32 = 0x83;
const ID_CODEC_ID: u32 = 0x86;
const ID_CODEC_PRIVATE: u32 = 0x63A2;
const ID_DEFAULT_DURATION: u32 = 0x23E3_83;
const ID_LANGUAGE: u32 = 0x22B5_9C;
const ID_VIDEO: u32 = 0xE0;
const ID_PIXEL_WIDTH: u32 = 0xB0;
const ID_PIXEL_HEIGHT: u32 = 0xBA;
const ID_AUDIO: u32 = 0xE1;
const ID_SAMPLING_FREQ: u32 = 0xB5;
const ID_CHANNELS: u32 = 0x9F;
const ID_CLUSTER: u32 = 0x1F43_B675;
const ID_CLUSTER_TS: u32 = 0xE7;
const ID_SIMPLE_BLOCK: u32 = 0xA3;
const ID_BLOCK_GROUP: u32 = 0xA0;
const ID_BLOCK: u32 = 0xA1;
const ID_BLOCK_DURATION: u32 = 0x9B;
const ID_REFERENCE_BLOCK: u32 = 0xFB;

/// EBML 头魔数。探测只认它。
pub fn looks_like_mkv(head: &[u8]) -> bool {
    head.len() >= 4 && head[0..4] == [0x1A, 0x45, 0xDF, 0xA3]
}

/// 读一个 EBML 变长整数。
///
/// `keep_marker`：元素 **ID** 要保留长度标志位（它是 ID 的一部分）；
/// **长度** 则要去掉标志位、取剩余的位。这是 EBML 里最容易写错的一处 ——
/// 把 ID 的标志位去掉，所有元素常量都会对不上。
fn read_vint(data: &[u8], pos: usize, keep_marker: bool) -> Option<(u64, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None; // 超过 8 字节：非法
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || pos + len > data.len() {
        return None;
    }
    let mut v = if keep_marker {
        u64::from(first)
    } else {
        // len == 8 时长度标志位占满首字节、值部分为空（mask = 0）。
        // ⚠️ 不能直接写 `0xFF >> len`：len 到 8 会溢出，debug 下当场 panic。
        let mask = if len >= 8 { 0u8 } else { 0xFF >> len };
        u64::from(first & mask)
    };
    for i in 1..len {
        v = (v << 8) | u64::from(data[pos + i]);
    }
    Some((v, len))
}

/// 未知长度："长度字段的**值位**全为 1"（标志位不算）。
///
/// ⚠️ 不能写成 `v == u64::MAX`：8 字节长度的 vint 只承载 7 个字节的值位，
/// 读出来是 `0x00FF_FFFF_FFFF_FFFF`，永远等不上 `u64::MAX` —— 那样写
/// 的结果是"未知长度"一个都认不出来，流式写入的 WebM 全部解析失败。
fn is_unknown_size(v: u64, len: usize) -> bool {
    let bits = 7 * len;
    bits >= 1 && bits <= 63 && v == (1u64 << bits) - 1
}

fn read_uint(data: &[u8]) -> u64 {
    data.iter().fold(0u64, |a, b| (a << 8) | u64::from(*b))
}

fn read_float(data: &[u8]) -> Option<f64> {
    match data.len() {
        4 => Some(f32::from_be_bytes([data[0], data[1], data[2], data[3]]) as f64),
        8 => {
            let mut b = [0u8; 8];
            b.copy_from_slice(data);
            Some(f64::from_be_bytes(b))
        }
        _ => None,
    }
}

/// 去掉 EBML 字符串末尾的填充 0（规范允许，实际文件里也常见）。
fn trim_nul(b: &[u8]) -> &[u8] {
    let end = b.iter().rposition(|c| *c != 0).map(|i| i + 1).unwrap_or(0);
    &b[..end]
}

// ───────────────────────── 分块读取 ─────────────────────────

/// 一次拉多少字节。解析 EBML 是"读几个字节 → 跳过一大段 → 再读几个字节"，
/// 逐个字段直接打 `ReadAt` 会产生大量小请求（网络源上尤其明显）。
const CHUNK: usize = 64 * 1024;

struct Reader {
    src: Arc<dyn ReadAt>,
    buf: Vec<u8>,
    base: u64,
}

impl Reader {
    fn new(src: Arc<dyn ReadAt>) -> Self {
        Self { src, buf: Vec::new(), base: 0 }
    }

    /// 把 `off` 起至少 `n` 字节装进缓冲。
    ///
    /// **读不满不算错**（文件末尾就是这样），调用方用 [`Reader::slice`] 拿
    /// "有多少给多少"的切片，或用 [`Reader::at`] 要求严格长度。
    fn ensure(&mut self, off: u64, n: usize) -> Result<()> {
        let covered = off >= self.base && (off + n as u64) <= self.base + self.buf.len() as u64;
        if covered {
            return Ok(());
        }
        // 已经为这个偏移读过一次、还是没读满 ⇒ 确认到文件末尾了，别再重读。
        // ⚠️ `!self.buf.is_empty()` 不能省：初始状态就是 base = 0 + 空缓冲，
        // 少了它会把**第一次**读取直接当成"已到末尾"（所有元素都读不出来）。
        if self.base == off && !self.buf.is_empty() && self.buf.len() < n {
            return Ok(());
        }
        let data = self.src.read_range(off, CHUNK.max(n))?;
        self.base = off;
        self.buf = data;
        Ok(())
    }

    /// 从 `off` 起最多 `n` 字节；到文件末尾时返回**短的**切片，不报错。
    ///
    /// 读元素头必须用这个：文件最后一个元素的头上只剩三五个字节是常态，
    /// 要求"必须读满 12 字节"会把正常的结尾当成解析失败。
    fn slice(&mut self, off: u64, n: usize) -> Result<&[u8]> {
        self.ensure(off, n)?;
        let s = (off - self.base) as usize;
        if s >= self.buf.len() {
            return Ok(&[]);
        }
        let e = (s + n).min(self.buf.len());
        Ok(&self.buf[s..e])
    }

    fn at(&mut self, off: u64, n: usize) -> Result<&[u8]> {
        self.ensure(off, n)?;
        let s = (off - self.base) as usize;
        if s + n > self.buf.len() {
            return Err(MediaError::NeedMore { need: n, have: self.buf.len().saturating_sub(s) });
        }
        Ok(&self.buf[s..s + n])
    }
}

/// 一个元素头。
#[derive(Debug, Clone, Copy)]
struct Element {
    id: u32,
    /// 数据长度；`None` = 未知长度（Segment / Cluster 会用到）。
    size: Option<u64>,
    /// 数据起始偏移。
    data_off: u64,
}

/// 读一个元素头；`None` = 到这里读不出合法头了（到边界 / 文件结束）。
fn read_element(r: &mut Reader, off: u64) -> Result<Option<Element>> {
    // 头最长 = ID(4) + 长度(8)，但文件末尾可能只剩几字节 —— 用宽松的 slice
    let head = r.slice(off, 12)?;
    let Some((id_v, id_len)) = read_vint(head, 0, true) else {
        return Ok(None);
    };
    let Some((size_v, size_len)) = read_vint(head, id_len, false) else {
        return Ok(None);
    };
    let unknown = is_unknown_size(size_v, size_len);
    Ok(Some(Element {
        id: id_v as u32,
        size: if unknown { None } else { Some(size_v) },
        data_off: off + (id_len + size_len) as u64,
    }))
}

// ───────────────────────── 轨道 ─────────────────────────

#[derive(Debug, Clone, Copy)]
struct CueEntry {
    time_ticks: u64,
    track_number: u64,
    cluster_pos: u64,
}

struct MkvTrack {
    /// 引擎侧轨道号（= 下标 + 1；muxer 会重新分配）。
    id: u32,
    kind: MediaKind,
    /// 长度前缀布局的宽度（0 = 不转换）。H.264 / H.265 从 avcC / hvcC 里读。
    nal_len: u8,
    /// 一帧的标称时长（时基刻度），来自 `DefaultDuration`。
    default_duration: i64,
}

/// `CodecID` 字符串 → 引擎的编解码器。
///
/// `None` = "这个名字引擎不支持"（Vorbis / FLAC-in-MKV），调用方据此报一条
/// **说明了原因**的错误，而不是笼统的"不认识的编码"。
fn codec_of(id: &str) -> Option<CodecId> {
    Some(match id {
        "V_MPEG4/ISO/AVC" => CodecId::H264,
        "V_MPEGH/ISO/HEVC" => CodecId::H265,
        "V_AV1" => CodecId::Av1,
        "V_VP9" => CodecId::Vp9,
        "V_VP8" => CodecId::Vp8,
        // AAC 的 CodecID 带很多后缀（A_AAC/MPEG4/LC、A_AAC/MPEG2/LC/SBR…）
        s if s.starts_with("A_AAC") => CodecId::Aac,
        "A_OPUS" => CodecId::Opus,
        "A_MPEG/L3" => CodecId::Mp3,
        "A_AC3" => CodecId::Ac3,
        "A_EAC3" => CodecId::Eac3,
        "A_FLAC" => CodecId::Flac,
        // 字幕：只认**纯文本**格式。PGS / DVD 的图形字幕（S_HDMV/PGS、
        // S_VOBSUB）是位图，需要另一条渲染链，这里明确不支持。
        "S_TEXT/UTF8" => CodecId::SUBRIP,
        "S_TEXT/ASS" | "S_TEXT/SSA" => CodecId::ASS,
        "S_TEXT/WEBVTT" => CodecId::WEBVTT,
        _ => return None,
    })
}

// ───────────────────────── 解封装器 ─────────────────────────

pub struct MkvDemuxer {
    reader: Reader,
    info: MediaInfo,
    tracks: Vec<MkvTrack>,
    by_number: HashMap<u64, usize>,
    /// 解析游标（下一个元素的起点）。
    off: u64,
    /// Segment 数据的结束位置（未知长度时为 `None`）。
    segment_end: Option<u64>,
    /// Segment 数据起始偏移（Cues 里的 ClusterPosition 相对它）。
    segment_data_off: u64,
    /// Cues 索引（按 time_ticks 升序，仅 SeekHead 指到 Cues 时才有）。
    cues: Vec<CueEntry>,
    /// 本次解析中 SeekHead 找到的 Cues 绝对偏移（临时状态）。
    segment_cues_pos: Option<u64>,
    /// 当前 Cluster 的基准时间戳（时基刻度）。
    cluster_ts: i64,
    /// 标题 / 艺术家 / 专辑（Info 的 Title 与 Tags 里的 SimpleTag）
    tags: MediaTags,
    /// 已经切好、等着返回的采样（lacing 一包多帧，且每轨延迟一帧）。
    queue: VecDeque<Packet>,
    /// 每条轨"上一条还没定 duration 的采样"。
    pending: HashMap<u32, Packet>,
    /// 每条轨已产出的最大 DTS（保证单调）。
    last_dts: HashMap<u32, i64>,
    eof: bool,
}

impl MkvDemuxer {
    pub fn new(src: Arc<dyn ReadAt>, source: &str) -> Result<Self> {
        let mut me = Self {
            reader: Reader::new(src),
            info: MediaInfo {
                container: "matroska".into(),
                duration_us: None,
                bitrate: None,
                tracks: Vec::new(),
                source: source.to_string(),
            },
            tracks: Vec::new(),
            tags: MediaTags::default(),
            by_number: HashMap::new(),
            off: 0,
            segment_end: None,
            segment_data_off: 0,
            cues: Vec::new(),
            segment_cues_pos: None,
            cluster_ts: 0,
            queue: VecDeque::new(),
            pending: HashMap::new(),
            last_dts: HashMap::new(),
            eof: false,
        };
        me.parse_head()?;
        Ok(me)
    }

    /// 解析 EBML 头 → Segment → Info / Tracks，并停在第一个 Cluster 上。
    /// `new` 与 `seek` 都用它（seek 就是"重头再来"）。
    fn parse_head(&mut self) -> Result<()> {
        self.reader = Reader::new(self.reader.src.clone());
        self.off = 0;
        self.segment_end = None;
        self.segment_data_off = 0;
        self.cues.clear();
        self.segment_cues_pos = None;
        self.cluster_ts = 0;
        self.queue.clear();
        self.pending.clear();
        self.last_dts.clear();
        self.by_number.clear();
        self.tracks.clear();
        self.info.tracks.clear();
        self.info.duration_us = None;
        self.eof = false;

        // ── EBML 头 ──
        let head = read_element(&mut self.reader, 0)?
            .ok_or_else(|| MediaError::container("不是 EBML 文件（读不出头元素）"))?;
        if head.id != ID_EBML {
            return Err(MediaError::container("不是 EBML 文件（魔数不匹配）"));
        }
        let head_size = head.size.ok_or_else(|| {
            MediaError::container("EBML 头声明了未知长度，这不是合法的 Matroska")
        })?;

        // ── Segment（它的长度常常是"未知"，那就一直读到文件末尾）──
        let seg_off = head.data_off + head_size;
        let seg = read_element(&mut self.reader, seg_off)?
            .ok_or_else(|| MediaError::container("EBML 头之后没有 Segment"))?;
        if seg.id != ID_SEGMENT {
            return Err(MediaError::container(format!(
                "EBML 头之后的第一个元素不是 Segment（读到 0x{:X}）",
                seg.id
            )));
        }
        self.segment_end = seg.size.map(|s| seg.data_off + s);
        self.segment_data_off = seg.data_off;
        self.off = seg.data_off;

        // ── Segment 内的头部元素 ──
        let mut scale_ns: u64 = 1_000_000; // 规范默认 1 ms
        let mut duration_ticks: Option<f64> = None;
        loop {
            let Some(elem) = read_element(&mut self.reader, self.off)? else { break };
            if elem.id == ID_CLUSTER {
                break; // 头读完了，停在 Cluster 上
            }
            let Some(size) = elem.size else { break }; // 未知长度的头部元素：停下
            let end = elem.data_off + size;
            match elem.id {
                ID_INFO => self.parse_info(elem.data_off, end, &mut scale_ns, &mut duration_ticks)?,
                ID_TRACKS => self.parse_tracks(elem.data_off, end)?,
                ID_TAGS => self.parse_tags(elem.data_off, end)?,
                ID_SEEK_HEAD => self.parse_seek_head(elem.data_off, end)?,
                ID_CUES => self.parse_cues(elem.data_off, end)?,
                _ => {}
            }
            self.off = end;
        }

        if self.info.tracks.is_empty() {
            return Err(MediaError::container(
                "Matroska 里没有可用的音视频轨（可能只有字幕，或编码不被支持）",
            ));
        }

        // Cues 通常在 Cluster 之后：SeekHead 给出偏移时直接跳过去读，
        // 不顺序扫 Cluster（流式写入的文件可能没有 SeekHead，那就退回顺序 seek）。
        if let Some(cue_pos) = self.segment_cues_pos.take() {
            let ok_end = self.segment_end.unwrap_or(u64::MAX);
            if cue_pos >= self.segment_data_off && cue_pos < ok_end {
                if let Some(e) = read_element(&mut self.reader, cue_pos)? {
                    if e.id == ID_CUES {
                        if let Some(sz) = e.size {
                            self.parse_cues(e.data_off, e.data_off + sz)?;
                        }
                    }
                }
            }
        }
        self.cues.sort_by_key(|c| c.time_ticks);

        // 时基：块的 timestamp 单位是 TimestampScale（默认 1 ms）⇒ 每秒
        // 10^9 / scale 个刻度。scale 正好 1 ms 时就是 1000，块时间戳可直接用。
        let ticks_per_sec = u32::try_from(1_000_000_000u64 / scale_ns.max(1))
            .unwrap_or(1000)
            .max(1);
        let tb = Timebase::new(ticks_per_sec);
        for t in self.info.tracks.iter_mut() {
            t.timebase = tb;
        }
        self.info.duration_us = duration_ticks
            .map(|d| (d * scale_ns as f64 / 1000.0).round() as i64)
            .filter(|d| *d > 0);

        // 帧率：有 DefaultDuration 就能算出来
        for (i, mt) in self.tracks.iter().enumerate() {
            if mt.kind == MediaKind::Video && mt.default_duration > 0 {
                let ns = mt.default_duration as u64 * scale_ns;
                if ns > 0 && ns <= u32::MAX as u64 {
                    self.info.tracks[i].frame_rate = Some((1_000_000_000, ns as u32));
                }
            }
        }
        Ok(())
    }

    /// 解析 Segment 头部里的 SeekHead，记下 Cues 的绝对偏移。
    fn parse_seek_head(&mut self, off: u64, end: u64) -> Result<()> {
        let mut cur = off;
        while cur < end {
            let Some(e) = read_element(&mut self.reader, cur)? else { break };
            let Some(sz) = e.size else { break };
            if e.id == ID_SEEK {
                let mut seek_id: Option<u32> = None;
                let mut pos: Option<u64> = None;
                let mut c = e.data_off;
                let e_end = e.data_off + sz;
                while c < e_end {
                    let Some(x) = read_element(&mut self.reader, c)? else { break };
                    let Some(xsz) = x.size else { break };
                    match x.id {
                        ID_SEEK_ID => {
                            let raw = self.reader.at(x.data_off, xsz as usize)?;
                            seek_id = Some(read_uint(raw) as u32);
                        }
                        ID_SEEK_POSITION => {
                            let raw = self.reader.at(x.data_off, xsz as usize)?;
                            pos = Some(read_uint(raw));
                        }
                        _ => {}
                    }
                    c = x.data_off + xsz;
                }
                if seek_id == Some(ID_CUES) {
                    if let Some(p) = pos {
                        self.segment_cues_pos = Some(self.segment_data_off + p);
                    }
                }
            }
            cur = e.data_off + sz;
        }
        Ok(())
    }

    /// 解析 Cues：每个 CuePoint 的 CueTime + CueTrackPositions（按目标轨保留）。
    fn parse_cues(&mut self, off: u64, end: u64) -> Result<()> {
        let mut cur = off;
        while cur < end {
            let Some(e) = read_element(&mut self.reader, cur)? else { break };
            let Some(sz) = e.size else { break };
            if e.id == ID_CUE_POINT {
                let mut time: Option<u64> = None;
                let mut positions: Vec<(u64, u64)> = Vec::new();
                let mut c = e.data_off;
                let ce = e.data_off + sz;
                while c < ce {
                    let Some(x) = read_element(&mut self.reader, c)? else { break };
                    let Some(xsz) = x.size else { break };
                    match x.id {
                        ID_CUE_TIME => {
                            let raw = self.reader.at(x.data_off, xsz as usize)?;
                            time = Some(read_uint(raw));
                        }
                        ID_CUE_TRACK_POSITIONS => {
                            let mut track = 0u64;
                            let mut cpos: Option<u64> = None;
                            let mut cc = x.data_off;
                            let cce = x.data_off + xsz;
                            while cc < cce {
                                let Some(y) = read_element(&mut self.reader, cc)? else { break };
                                let Some(ysz) = y.size else { break };
                                match y.id {
                                    ID_CUE_TRACK => {
                                        let raw = self.reader.at(y.data_off, ysz as usize)?;
                                        track = read_uint(raw);
                                    }
                                    ID_CUE_CLUSTER_POSITION => {
                                        let raw = self.reader.at(y.data_off, ysz as usize)?;
                                        cpos = Some(read_uint(raw));
                                    }
                                    _ => {}
                                }
                                cc = y.data_off + ysz;
                            }
                            if let (true, Some(p)) = (track != 0, cpos) {
                                positions.push((track, p));
                            }
                        }
                        _ => {}
                    }
                    c = x.data_off + xsz;
                }
                if let Some(t) = time {
                    for (track_number, cluster_pos) in positions {
                        self.cues.push(CueEntry { time_ticks: t, track_number, cluster_pos });
                    }
                }
            }
            cur = e.data_off + sz;
        }
        Ok(())
    }

    fn parse_info(
        &mut self,
        off: u64,
        end: u64,
        scale_ns: &mut u64,
        duration: &mut Option<f64>,
    ) -> Result<()> {
        let mut cur = off;
        while cur < end {
            let Some(e) = read_element(&mut self.reader, cur)? else { break };
            let Some(sz) = e.size else { break };
            let data = self.reader.at(e.data_off, sz as usize)?.to_vec();
            match e.id {
                ID_TIMESTAMP_SCALE => *scale_ns = read_uint(&data).max(1),
                ID_DURATION => *duration = read_float(&data),
                ID_TITLE => {
                    let t = String::from_utf8_lossy(&data).trim().to_string();
                    if !t.is_empty() {
                        self.tags.title = Some(t);
                    }
                }
                _ => {}
            }
            cur = e.data_off + sz;
        }
        Ok(())
    }

    /// 解析 `Tags`：`Tag` → `SimpleTag` → (`TagName`, `TagString`)。
    ///
    /// 只认 TITLE / ARTIST / ALBUM 这三个名字（Matroska 的标签名是自由文本，
    /// 大小写不敏感，这里统一按大写比较）。同名标签取第一次出现的值。
    fn parse_tags(&mut self, off: u64, end: u64) -> Result<()> {
        let mut cur = off;
        while cur < end {
            let Some(e) = read_element(&mut self.reader, cur)? else { break };
            let Some(sz) = e.size else { break };
            if e.id == ID_TAG {
                self.parse_tag(e.data_off, e.data_off + sz)?;
            }
            cur = e.data_off + sz;
        }
        Ok(())
    }

    fn parse_tag(&mut self, off: u64, end: u64) -> Result<()> {
        let mut cur = off;
        while cur < end {
            let Some(e) = read_element(&mut self.reader, cur)? else { break };
            let Some(sz) = e.size else { break };
            if e.id == ID_SIMPLE_TAG {
                self.parse_simple_tag(e.data_off, e.data_off + sz)?;
            }
            cur = e.data_off + sz;
        }
        Ok(())
    }

    fn parse_simple_tag(&mut self, off: u64, end: u64) -> Result<()> {
        let mut name = String::new();
        let mut value = String::new();
        let mut cur = off;
        while cur < end {
            let Some(e) = read_element(&mut self.reader, cur)? else { break };
            let Some(sz) = e.size else { break };
            let data = self.reader.at(e.data_off, sz as usize)?.to_vec();
            match e.id {
                ID_TAG_NAME => name = String::from_utf8_lossy(&data).trim().to_ascii_uppercase(),
                ID_TAG_STRING => value = String::from_utf8_lossy(&data).trim().to_string(),
                _ => {}
            }
            cur = e.data_off + sz;
        }
        if value.is_empty() {
            return Ok(());
        }
        match name.as_str() {
            "TITLE" if self.tags.title.is_none() => self.tags.title = Some(value),
            "ARTIST" if self.tags.artist.is_none() => self.tags.artist = Some(value),
            "ALBUM" if self.tags.album.is_none() => self.tags.album = Some(value),
            _ => {}
        }
        Ok(())
    }

    fn parse_tracks(&mut self, off: u64, end: u64) -> Result<()> {
        let mut cur = off;
        while cur < end {
            let Some(e) = read_element(&mut self.reader, cur)? else { break };
            let Some(sz) = e.size else { break };
            if e.id == ID_TRACK_ENTRY {
                self.parse_track_entry(e.data_off, e.data_off + sz)?;
            }
            cur = e.data_off + sz;
        }
        Ok(())
    }

    fn parse_track_entry(&mut self, off: u64, end: u64) -> Result<()> {
        let mut number: u64 = 0;
        let mut track_type: u64 = 0;
        let mut codec_id = String::new();
        let mut private: Vec<u8> = Vec::new();
        let mut default_duration: i64 = 0;
        let mut width = 0u32;
        let mut height = 0u32;
        let mut sample_rate = 0u32;
        let mut channels = 0u16;
        let mut language: Option<String> = None;

        let mut cur = off;
        while cur < end {
            let Some(e) = read_element(&mut self.reader, cur)? else { break };
            let Some(sz) = e.size else { break };
            match e.id {
                ID_TRACK_NUMBER => number = read_uint(self.reader.at(e.data_off, sz as usize)?),
                ID_TRACK_TYPE => track_type = read_uint(self.reader.at(e.data_off, sz as usize)?),
                ID_CODEC_ID => {
                    let b = self.reader.at(e.data_off, sz as usize)?;
                    codec_id = String::from_utf8_lossy(trim_nul(b)).to_string();
                }
                ID_CODEC_PRIVATE => {
                    private = self.reader.at(e.data_off, sz as usize)?.to_vec();
                }
                ID_DEFAULT_DURATION => {
                    default_duration =
                        read_uint(self.reader.at(e.data_off, sz as usize)?) as i64
                }
                ID_LANGUAGE => {
                    let b = self.reader.at(e.data_off, sz as usize)?;
                    language = Some(String::from_utf8_lossy(trim_nul(b)).to_string());
                }
                ID_VIDEO => {
                    for (id, v) in self.read_children(e.data_off, e.data_off + sz)? {
                        match id {
                            ID_PIXEL_WIDTH => width = v as u32,
                            ID_PIXEL_HEIGHT => height = v as u32,
                            _ => {}
                        }
                    }
                }
                ID_AUDIO => {
                    for (id, v) in self.read_children_float(e.data_off, e.data_off + sz)? {
                        match id {
                            ID_SAMPLING_FREQ => sample_rate = v.0 as u32,
                            ID_CHANNELS => channels = v.1 as u16,
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
            cur = e.data_off + sz;
        }

        // TrackType：1 = 视频、2 = 音频、17 = 字幕；其余（按钮 / 控制）跳过
        let kind = match track_type {
            1 => MediaKind::Video,
            2 => MediaKind::Audio,
            17 => MediaKind::Subtitle,
            _ => return Ok(()),
        };

        let codec = match codec_of(&codec_id) {
            Some(c) => c,
            // 图形字幕（PGS / VobSub）是位图，我们不做这条渲染链；
            // 跳过这条轨就行，不能因为它打不开整部片子
            None if kind == MediaKind::Subtitle => return Ok(()),
            None => {
                return Err(MediaError::Unsupported(format!(
                    "这个 Matroska 里的 `{codec_id}` 引擎还不支持（Vorbis 还没做）"
                )))
            }
        };

        // 长度前缀宽度：H.264 / H.265 的采样是「[N 字节长度][NAL]」，N 写在配置盒里
        let nal_len = match codec {
            CodecId::H264 => private.get(4).map(|b| (b & 0x03) + 1).unwrap_or(0),
            CodecId::H265 => private.get(21).map(|b| (b & 0x03) + 1).unwrap_or(0),
            _ => 0,
        };

        let id = self.info.tracks.len() as u32 + 1;
        let is_flac = codec == CodecId::Flac;
        let mut t = Track::new(id, kind, codec, Timebase::new(1000));
        // FLAC 的 `CodecPrivate` 是 `fLaC` + 元数据块，而引擎内部统一用 `dfLa` 载荷形态
        // ⇒ 就地规范化（与 Opus 的 `OpusHead` 同一条纪律，见 `flac_config`）。
        t.extradata = if is_flac {
            crate::flac_config::flac_header_to_dfla(&private)?
        } else {
            private
        };
        t.width = width;
        t.height = height;
        t.sample_rate = sample_rate;
        t.channels = channels;
        t.language = language;
        self.info.tracks.push(t);
        self.tracks.push(MkvTrack { id, kind, nal_len, default_duration });
        self.by_number.insert(number, self.tracks.len() - 1);
        Ok(())
    }

    /// 读一层子元素的 `(id, 无符号值)`。
    fn read_children(&mut self, off: u64, end: u64) -> Result<Vec<(u32, u64)>> {
        let mut out = Vec::new();
        let mut cur = off;
        while cur < end {
            let Some(e) = read_element(&mut self.reader, cur)? else { break };
            let Some(sz) = e.size else { break };
            let v = read_uint(self.reader.at(e.data_off, sz as usize)?);
            out.push((e.id, v));
            cur = e.data_off + sz;
        }
        Ok(out)
    }

    /// 音频子元素里既有整数（声道数）又有浮点（采样率），分两种取值方式。
    fn read_children_float(&mut self, off: u64, end: u64) -> Result<Vec<(u32, (f64, u64))>> {
        let mut out = Vec::new();
        let mut cur = off;
        while cur < end {
            let Some(e) = read_element(&mut self.reader, cur)? else { break };
            let Some(sz) = e.size else { break };
            let raw = self.reader.at(e.data_off, sz as usize)?.to_vec();
            let f = read_float(&raw).unwrap_or(0.0);
            let u = read_uint(&raw);
            out.push((e.id, (f, u)));
            cur = e.data_off + sz;
        }
        Ok(out)
    }

    /// 取下一个采样（内部状态机）。
    fn poll(&mut self) -> Result<Option<Packet>> {
        loop {
            if let Some(p) = self.queue.pop_front() {
                return Ok(Some(p));
            }
            if self.eof {
                return Ok(None);
            }
            if let Some(end) = self.segment_end {
                if self.off >= end {
                    self.finish_pending();
                    self.eof = true;
                    continue;
                }
            }
            let Some(elem) = read_element(&mut self.reader, self.off)? else {
                self.finish_pending();
                self.eof = true;
                continue;
            };
            match elem.id {
                // Cluster 只是个容器：把游标移进它的数据区接着解析子元素。
                // 它的长度常常是"未知"（流式写入），所以不能靠 size 跳过。
                ID_CLUSTER => {
                    self.off = elem.data_off;
                    self.cluster_ts = 0;
                }
                ID_CLUSTER_TS => {
                    let sz = elem.size.unwrap_or(0) as usize;
                    self.cluster_ts = read_uint(self.reader.at(elem.data_off, sz)?) as i64;
                    self.off = elem.data_off + sz as u64;
                }
                ID_SIMPLE_BLOCK => {
                    let sz = elem.size.unwrap_or(0) as usize;
                    let data = self.reader.at(elem.data_off, sz)?.to_vec();
                    self.off = elem.data_off + sz as u64;
                    self.parse_block(&data, None)?;
                }
                ID_BLOCK_GROUP => {
                    let sz = elem.size.unwrap_or(0) as usize;
                    let end = elem.data_off + sz as u64;
                    self.parse_block_group(elem.data_off, end)?;
                    self.off = end;
                }
                // 其它顶层元素（Cues / Tags / SeekHead / Void…）：整块跳过
                _ => match elem.size {
                    Some(s) => self.off = elem.data_off + s,
                    None => {
                        self.finish_pending();
                        self.eof = true;
                    }
                },
            }
        }
    }

    fn parse_block_group(&mut self, off: u64, end: u64) -> Result<()> {
        let mut cur = off;
        let mut block: Option<Vec<u8>> = None;
        let mut duration: Option<u64> = None;
        let mut referenced = false;
        while cur < end {
            let Some(e) = read_element(&mut self.reader, cur)? else { break };
            let Some(sz) = e.size else { break };
            match e.id {
                ID_BLOCK => block = Some(self.reader.at(e.data_off, sz as usize)?.to_vec()),
                ID_BLOCK_DURATION => {
                    duration = Some(read_uint(self.reader.at(e.data_off, sz as usize)?))
                }
                ID_REFERENCE_BLOCK => referenced = true,
                _ => {}
            }
            cur = e.data_off + sz;
        }
        if let Some(b) = block {
            // BlockGroup 里的关键帧判据是**没有 ReferenceBlock**
            self.parse_block(&b, Some((!referenced, duration)))?;
        }
        Ok(())
    }

    /// 解析一个 (Simple)Block：轨道号 + 相对时间戳 + 标志 + lacing + 帧数据。
    fn parse_block(&mut self, data: &[u8], group: Option<(bool, Option<u64>)>) -> Result<()> {
        let Some((number, n_len)) = read_vint(data, 0, false) else {
            return Ok(());
        };
        let Some(idx) = self.by_number.get(&number).copied() else {
            return Ok(()); // 不认识的轨（字幕…）：跳过这一块
        };
        if data.len() < n_len + 3 {
            return Ok(());
        }
        let rel = i16::from_be_bytes([data[n_len], data[n_len + 1]]) as i64;
        let flags = data[n_len + 2];
        let keyframe = match group {
            Some((kf, _)) => kf,
            None => flags & 0x80 != 0,
        };
        let lacing = (flags & 0x06) >> 1;

        let mut p = n_len + 3;
        if p > data.len() {
            return Ok(());
        }
        let frame_count = if lacing == 0 {
            1usize
        } else {
            // lacing 头缺失的截断块：不能凭空当作 1 帧继续解（旧实现
            // 会 p 越过末尾、吐出一个空包并推进 last_dts）
            let Some(&n) = data.get(p) else { return Ok(()) };
            p += 1;
            n as usize + 1
        };

        // 先算出前 n-1 帧的长度（最后一帧吃掉剩下的全部）
        let mut sizes: Vec<usize> = Vec::with_capacity(frame_count.saturating_sub(1));
        match lacing {
            0 => {}
            // Xiph：长度按"255 累加"编码（读满 255 就继续加）
            1 => {
                for _ in 0..frame_count - 1 {
                    let mut sz = 0usize;
                    loop {
                        let Some(b) = data.get(p) else { return Ok(()) };
                        p += 1;
                        sz += usize::from(*b);
                        if *b != 255 {
                            break;
                        }
                    }
                    sizes.push(sz);
                }
            }
            // 固定：等分（除不尽时余数留给最后一帧）
            2 => {
                let remain = data.len().saturating_sub(p);
                let each = remain / frame_count;
                for _ in 0..frame_count - 1 {
                    sizes.push(each);
                }
            }
            // EBML：第一个是 vint 长度，之后每个是"与上一个的**带符号**差"
            3 => {
                let mut prev = 0i64;
                for i in 0..frame_count - 1 {
                    let Some((v, l)) = read_vint(data, p, false) else { return Ok(()) };
                    p += l;
                    let cur = if i == 0 {
                        v as i64
                    } else {
                        // 有符号 vint 的偏置：2^(7n-1) - 1
                        let bias = (1i64 << (7 * l as u32 - 1)) - 1;
                        prev + (v as i64 - bias)
                    };
                    if cur < 0 {
                        return Ok(());
                    }
                    prev = cur;
                    sizes.push(cur as usize);
                }
            }
            _ => return Ok(()),
        }

        let (track_id, nal_len, default_dur) = {
            let t = &self.tracks[idx];
            (t.id, t.nal_len, t.default_duration)
        };
        let group_dur = group.and_then(|(_, d)| d).unwrap_or(0) as i64;

        for i in 0..frame_count {
            let len = if i + 1 == frame_count {
                data.len().saturating_sub(p)
            } else {
                sizes.get(i).copied().unwrap_or(0)
            };
            if p + len > data.len() {
                break;
            }
            let raw = &data[p..p + len];
            p += len;

            // 视频统一成 Annex-B；音频与 AV1/VP9 原样搬
            let content = if nal_len > 0 {
                codec::length_prefixed_to_annexb(raw, nal_len)
            } else {
                raw.to_vec()
            };

            let pts = self.cluster_ts + rel + i as i64 * default_dur;
            // 每条轨的 DTS 必须严格递增：MKV 只给 PTS，无 B 帧时两者相等
            let step = if default_dur > 0 { default_dur } else { 1 };
            let dts = match self.last_dts.get(&track_id).copied() {
                Some(prev) if pts <= prev => prev + step,
                _ => pts,
            };
            self.last_dts.insert(track_id, dts);

            let dur = if group_dur > 0 {
                group_dur.min(u32::MAX as i64) as u32
            } else {
                default_dur.clamp(0, u32::MAX as i64) as u32
            };
            // Packet::new 的参数顺序是 (track_id, pts, dts, duration, data)：
            // pts 是显示时间（B 帧下可回跳），dts 是解码顺序（必须单调）。
            let mut packet = Packet::new(track_id, pts, dts, dur, content);
            packet.keyframe = keyframe;
            self.push_with_duration(packet);
        }
        Ok(())
    }

    /// 入队，并顺手给**同一条轨的上一个采样**补上真实时长。
    ///
    /// MKV 的块不带时长，唯一可靠的算法是"同轨下一帧的时间戳减这一帧的"。
    /// 代价是每条轨都延迟一帧才吐出来 —— 所以 `finish_pending` 必须存在，
    /// 否则每条轨的最后一条会被吞掉。
    fn push_with_duration(&mut self, p: Packet) {
        if let Some(mut prev) = self.pending.insert(p.track_id, p.clone()) {
            if prev.duration == 0 {
                let d = (p.dts - prev.dts).max(0);
                prev.duration = d.min(u32::MAX as i64) as u32;
            }
            self.queue.push_back(prev);
        }
    }

    /// 收尾：把每条轨最后那一条（等不到下一帧的）放出去。
    fn finish_pending(&mut self) {
        let mut left: Vec<Packet> = self.pending.drain().map(|(_, p)| p).collect();
        left.sort_by_key(|p| p.dts);
        for p in left {
            self.queue.push_back(p);
        }
    }

    /// 用 Cues 直接跳到目标之前最近的 Cluster。返回 `None` 表示没有可用索引，
    /// 调用方继续走顺序扫描。
    fn try_seek_cues(&mut self, target_us: i64) -> Result<Option<i64>> {
        if self.cues.is_empty() {
            return Ok(None);
        }
        let Some(primary_id) = self
            .tracks
            .iter()
            .find(|t| t.kind == MediaKind::Video)
            .or_else(|| self.tracks.first())
            .map(|t| t.id)
        else {
            return Ok(None);
        };
        let Some(primary_number) = self
            .by_number
            .iter()
            .find(|(_, &idx)| self.tracks[idx].id == primary_id)
            .map(|(&num, _)| num)
        else {
            return Ok(None);
        };
        let primary_tb = self
            .info
            .tracks
            .iter()
            .find(|t| t.id == primary_id)
            .map(|t| t.timebase)
            .unwrap_or(Timebase::new(1000));
        let target_ticks = primary_tb.us_to_ticks(target_us);
        let best = self
            .cues
            .iter()
            .filter(|c| c.track_number == primary_number)
            .take_while(|c| c.time_ticks as i64 <= target_ticks)
            .last()
            .copied();
        let Some(cue) = best else { return Ok(None) };
        let abs = self.segment_data_off.saturating_add(cue.cluster_pos);
        if let Some(end) = self.segment_end {
            if abs >= end {
                return Ok(None);
            }
        }
        let Some(elem) = read_element(&mut self.reader, abs)? else { return Ok(None) };
        if elem.id != ID_CLUSTER {
            return Ok(None);
        }
        self.off = abs;
        self.cluster_ts = 0;
        self.queue.clear();
        self.pending.clear();
        self.last_dts.clear();
        self.eof = false;
        Ok(Some(primary_tb.ticks_to_us(cue.time_ticks as i64)))
    }
}

impl Demuxer for MkvDemuxer {
    fn info(&self) -> MediaInfo {
        self.info.clone()
    }

    fn next_packet(&mut self) -> Result<Option<Packet>> {
        match self.poll() {
            Ok(v) => Ok(v),
            Err(e) => {
                self.eof = true;
                Err(e)
            }
        }
    }

    fn seek(&mut self, pts_us: i64) -> Result<i64> {
        // 没有 Cues 索引，只能重头顺序扫到目标附近的关键帧。
        // 慢，但**一定对** —— 合并路径基本不用 seek，而播放器那边宁可多等，
        // 也不要跳到一个解不出来的位置（宁可正确，不要"看起来能用"）。
        let target_us = pts_us.max(0);
        if target_us == 0 {
            self.parse_head()?;
            return Ok(0);
        }

        // Cues 索引可用时直接跳到目标之前最近的索引 Cluster；没有索引或
        // 索引落点无效时退回下面的顺序扫描，保证永远落在可用关键帧上。
        self.parse_head()?;
        if let Some(landed) = self.try_seek_cues(target_us)? {
            return Ok(landed);
        }

        // 先找“目标之后的第一个关键帧”；目标落在最后一个 GOP 内时后面
        // 已经没有关键帧了，再从头扫一遍回落到最后一个关键帧（否则尾巴
        // 会被整段丢掉）。
        let mut search_us = target_us;
        loop {
            self.parse_head()?;
            // 主轨：优先视频。音频块的 SimpleBlock 关键帧位几乎恒为 1，
            // 拿它当落点会停在音频包上，视频解码器拿到的第一条却是 P 帧
            // （报“缺少关键帧”）。没有视频轨时才退回第一条轨。
            let Some(primary_id) = self
                .tracks
                .iter()
                .find(|t| t.kind == MediaKind::Video)
                .or_else(|| self.tracks.first())
                .map(|t| t.id)
            else {
                return Ok(0);
            };
            let timebases: HashMap<u32, Timebase> =
                self.info.tracks.iter().map(|t| (t.id, t.timebase)).collect();
            let primary_tb = timebases
                .get(&primary_id)
                .copied()
                .unwrap_or(Timebase::new(1000));
            let dbg = std::env::var("MKV_SEEK_DEBUG").is_ok();
            let mut kf_count = 0usize;
            let mut last_kf_us: Option<i64> = None;
            let mut landed = 0i64;
            let mut rescued: Vec<Packet> = Vec::new();
            let mut hit = false;

            while let Some(p) = self.poll()? {
                let p_tb = timebases
                    .get(&p.track_id)
                    .copied()
                    .unwrap_or(primary_tb);
                let us = p_tb.ticks_to_us(p.pts);
                if p.track_id == primary_id {
                    if !p.keyframe {
                        continue;
                    }
                    if dbg && kf_count < 6 {
                        eprintln!(
                            "[seek] keyframe track={} us={:.3}s target={:.3}s",
                            p.track_id,
                            us as f64 / 1e6,
                            search_us as f64 / 1e6
                        );
                    }
                    kf_count += 1;
                    if us >= search_us {
                        landed = us;
                        // 扫描落点关键帧的过程中，其它轨（音频）的包可能已经
                        // 被 poll 出来；按“结束后仍覆盖落点”的条件放回队列，
                        // 排在关键帧后面，避免 seek 后音轨少一截。
                        let mut queued = VecDeque::new();
                        queued.push_back(p);
                        for q in rescued.drain(..) {
                            let q_tb = timebases
                                .get(&q.track_id)
                                .copied()
                                .unwrap_or(primary_tb);
                            let q_start = q_tb.ticks_to_us(q.pts);
                            let q_end = q_start + q_tb.ticks_to_us(q.duration as i64);
                            if q_end >= landed {
                                queued.push_back(q);
                            }
                        }
                        while let Some(q) = self.queue.pop_front() {
                            queued.push_back(q);
                        }
                        self.queue = queued;
                        hit = true;
                        break;
                    }
                    last_kf_us = Some(us);
                    landed = us;
                } else {
                    // 只保留可能与目标/落点重叠的非主轨包：开始时间在
                    // search_us 之后，或其显示区间跨过 search_us
                    let q_start = us;
                    let q_end = q_start + p_tb.ticks_to_us(p.duration as i64);
                    if q_start >= search_us || q_end >= search_us {
                        rescued.push(p);
                    }
                }
            }
            if dbg {
                eprintln!(
                    "[seek] 结束: keyframes={} landed={:.3}s queue={}",
                    kf_count,
                    landed as f64 / 1e6,
                    self.queue.len()
                );
            }
            if hit {
                return Ok(landed);
            }
            if search_us != target_us {
                // 第二遍也没找到（空文件/没有视频关键帧）：回到开头
                self.parse_head()?;
                return Ok(0);
            }
            match last_kf_us {
                Some(last) => search_us = last,
                None => {
                    self.parse_head()?;
                    return Ok(0);
                }
            }
        }
    }

    fn duration_us(&self) -> Option<i64> {
        self.info.duration_us
    }

    fn container(&self) -> &'static str {
        "matroska"
    }

    fn tags(&self) -> MediaTags {
        self.tags.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use me_core::Cursor;

    // ── 手拼 Matroska 字节流 ──
    //
    // 与 mp4.rs 那套合成的思路一致：把字节拼出来能精确构造真实文件里那些
    // 难遇上的形态（未知长度 Segment、Xiph lacing、BlockGroup…），
    // 而"这个用例到底在测什么"也能从代码读出来。

    /// EBML 长度：固定用 8 字节编码（首字节 0x01 是长度标志）。
    fn elen(n: u64) -> Vec<u8> {
        let mut v = [0u8; 8];
        v[0] = 0x01;
        v[1..].copy_from_slice(&n.to_be_bytes()[1..]);
        v.to_vec()
    }

    /// 一个元素：ID（去前导 0，标志位本来就在）+ 长度 + 数据。
    fn el(id: u32, body: &[u8]) -> Vec<u8> {
        let mut v = id.to_be_bytes().to_vec();
        while v.len() > 1 && v[0] == 0 {
            v.remove(0);
        }
        v.extend_from_slice(&elen(body.len() as u64));
        v.extend_from_slice(body);
        v
    }

    /// 未知长度的元素（Segment / Cluster 在流式写入时常见）。
    ///
    /// 编码是 `0x01`（8 字节长度标志）后面跟 7 个 `0xFF`（值位全 1）——
    /// **不是** 8 个 `0xFF`：那样首字节的 `0xFF` 会被读成"1 字节长度"。
    fn el_unknown(id: u32, body: &[u8]) -> Vec<u8> {
        let mut v = id.to_be_bytes().to_vec();
        while v.len() > 1 && v[0] == 0 {
            v.remove(0);
        }
        v.extend_from_slice(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
        v.extend_from_slice(body);
        v
    }

    /// 无符号整数：最少字节数的大端。
    fn uint(v: u64) -> Vec<u8> {
        let b = v.to_be_bytes();
        let s = b.iter().position(|x| *x != 0).unwrap_or(b.len() - 1);
        b[s..].to_vec()
    }

    fn f64b(v: f64) -> Vec<u8> {
        v.to_be_bytes().to_vec()
    }

    fn vint(v: u64) -> Vec<u8> {
        // 单字节 vint（值 < 127 时够用）
        vec![0x80 | v as u8]
    }

    struct Builder {
        tracks: Vec<u8>,
        clusters: Vec<u8>,
        ts_scale: u64,
        duration: Option<f64>,
        seg_unknown: bool,
        title: Option<String>,
        tags: Vec<(String, String)>,
    }

    impl Builder {
        fn new() -> Self {
            Self { tracks: Vec::new(), clusters: Vec::new(), ts_scale: 1_000_000, duration: None, seg_unknown: false,
            title: None,
            tags: Vec::new(),
        }
        }

        /// 加一条轨。`codec_id` 是 Matroska 的字符串（`V_VP9` / `A_OPUS`…）。
        fn track(mut self, number: u64, track_type: u64, codec_id: &str, private: &[u8]) -> Self {
            let mut e = el(ID_TRACK_NUMBER, &uint(number));
            e.extend_from_slice(&el(ID_TRACK_TYPE, &uint(track_type)));
            e.extend_from_slice(&el(ID_CODEC_ID, codec_id.as_bytes()));
            if !private.is_empty() {
                e.extend_from_slice(&el(ID_CODEC_PRIVATE, private));
            }
            if track_type == 1 {
                let mut v = el(ID_PIXEL_WIDTH, &uint(640));
                v.extend_from_slice(&el(ID_PIXEL_HEIGHT, &uint(360)));
                e.extend_from_slice(&el(ID_VIDEO, &v));
            } else if track_type == 2 {
                let mut v = el(ID_SAMPLING_FREQ, &f64b(48_000.0));
                v.extend_from_slice(&el(ID_CHANNELS, &uint(2)));
                e.extend_from_slice(&el(ID_AUDIO, &v));
            }
            self.tracks.extend_from_slice(&el(ID_TRACK_ENTRY, &e));
            self
        }

        fn title(mut self, t: &str) -> Self {
            self.title = Some(t.to_string());
            self
        }

        fn tag(mut self, name: &str, value: &str) -> Self {
            self.tags.push((name.to_string(), value.to_string()));
            self
        }

        /// 一个 Cluster：时间戳（时基刻度）+ 若干块。
        fn cluster(mut self, ts: i64, blocks: &[Vec<u8>]) -> Self {
            let mut c = el(ID_CLUSTER_TS, &uint(ts as u64));
            for b in blocks {
                c.extend_from_slice(&el(ID_SIMPLE_BLOCK, b));
            }
            self.clusters.extend_from_slice(&el(ID_CLUSTER, &c));
            self
        }

        fn build(self) -> Vec<u8> {
            let mut ebml = el(0x4282, b"matroska"); // DocType
            ebml.extend_from_slice(&el(0x4286, &uint(1))); // EBMLVersion
            let mut out = el(ID_EBML, &ebml);

            let mut info = el(ID_TIMESTAMP_SCALE, &uint(self.ts_scale));
            if let Some(d) = self.duration {
                info.extend_from_slice(&el(ID_DURATION, &f64b(d)));
            }
            if let Some(t) = &self.title {
                info.extend_from_slice(&el(ID_TITLE, t.as_bytes()));
            }
            let mut seg = el(ID_INFO, &info);
            seg.extend_from_slice(&el(ID_TRACKS, &self.tracks));
            if !self.tags.is_empty() {
                let mut tags = Vec::new();
                for (k, v) in &self.tags {
                    let mut simple = el(ID_TAG_NAME, k.as_bytes());
                    simple.extend_from_slice(&el(ID_TAG_STRING, v.as_bytes()));
                    let mut tag = el(ID_SIMPLE_TAG, &simple);
                    tags.extend_from_slice(&el(ID_TAG, &tag));
                    tag.clear();
                }
                seg.extend_from_slice(&el(ID_TAGS, &tags));
            }
            seg.extend_from_slice(&self.clusters);
            out.extend_from_slice(&if self.seg_unknown {
                el_unknown(ID_SEGMENT, &seg)
            } else {
                el(ID_SEGMENT, &seg)
            });
            out
        }
    }

    /// 一个 SimpleBlock 的体：轨道号 + 相对时间戳 + flags + 帧。
    fn block(track: u64, rel: i16, keyframe: bool, frame: &[u8]) -> Vec<u8> {
        let mut v = vint(track);
        v.extend_from_slice(&rel.to_be_bytes());
        v.push(if keyframe { 0x80 } else { 0x00 });
        v.extend_from_slice(frame);
        v
    }

    fn open(bytes: Vec<u8>) -> MkvDemuxer {
        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(bytes));
        MkvDemuxer::new(src, "test.mkv").expect("应当能打开")
    }

    fn drain(d: &mut MkvDemuxer) -> Vec<Packet> {
        let mut out = Vec::new();
        while let Some(p) = d.next_packet().expect("读采样") {
            out.push(p);
        }
        out
    }

    #[test]
    fn recognizes_the_ebml_magic() {
        assert!(looks_like_mkv(&[0x1A, 0x45, 0xDF, 0xA3, 0x00]));
        assert!(!looks_like_mkv(&[0x1A, 0x45, 0xDF, 0xA2]));
        assert!(!looks_like_mkv(b"ftyp"));
        assert!(!looks_like_mkv(&[]));
    }

    #[test]
    fn parses_a_minimal_file_and_yields_packets() {
        let bytes = Builder::new()
            .track(1, 1, "V_VP9", &[])
            .track(2, 2, "A_OPUS", &[0u8; 19])
            .cluster(0, &[block(1, 0, true, b"VIDEOFRAME"), block(2, 0, true, b"AUDIO")])
            .cluster(1000, &[block(1, 40, false, b"V2"), block(2, 20, true, b"A2")])
            .build();
        let mut d = open(bytes);
        let info = d.info();
        assert_eq!(info.container, "matroska");
        assert_eq!(info.tracks.len(), 2);
        assert_eq!(info.tracks[0].kind, MediaKind::Video);
        assert_eq!(info.tracks[0].codec, CodecId::Vp9);
        assert_eq!(info.tracks[1].kind, MediaKind::Audio);
        assert_eq!(info.tracks[1].codec, CodecId::Opus);

        let packets = drain(&mut d);
        assert_eq!(packets.len(), 4, "两个 cluster 各两块");
        // 时间戳按 cluster 基准 + 相对值落在时基刻度上（1 ms/刻度）
        let v2 = packets.iter().find(|p| p.data == b"V2").expect("第二段视频");
        assert_eq!(v2.track_id, 1);
        assert_eq!(v2.pts, 1040, "cluster 1000 + 相对 40");
    }

    #[test]
    fn duration_comes_from_the_next_frame_of_the_same_track() {
        // MKV 的块不带时长：第 1 帧的时长应当等于"同轨下一帧的时间戳 - 自己"
        let bytes = Builder::new()
            .track(1, 1, "V_VP9", &[])
            .cluster(0, &[block(1, 0, true, b"A")])
            .cluster(1000, &[block(1, 0, false, b"B"), block(1, 500, false, b"C")])
            .build();
        let mut d = open(bytes);
        let packets = drain(&mut d);
        assert_eq!(packets.len(), 3);
        assert_eq!(packets[0].duration, 1000, "第 1 帧到第 2 帧差 1000 刻度");
        assert_eq!(packets[1].duration, 500, "第 2 帧到第 3 帧差 500");
    }

    #[test]
    fn avc_codec_private_is_kept_and_frames_become_annexb() {
        // avcC：第 4 字节低 2 位 + 1 = NAL 长度宽度。这里造 4 字节宽度。
        let mut avcc = vec![1u8, 0x42, 0x00, 0x1E, 0xFF];
        avcc.extend_from_slice(&[0xE0, 0x00, 0x00]); // numSPS 等（内容不重要）
        let mut frame = Vec::new();
        frame.extend_from_slice(&3u32.to_be_bytes());
        frame.extend_from_slice(&[0x65, 0x11, 0x22]); // 一个 NAL
        frame.extend_from_slice(&2u32.to_be_bytes());
        frame.extend_from_slice(&[0x41, 0x33]); // 再来一个

        let bytes = Builder::new()
            .track(1, 1, "V_MPEG4/ISO/AVC", &avcc)
            .cluster(0, &[block(1, 0, true, &frame)])
            .build();
        let mut d = open(bytes);
        assert_eq!(d.info().tracks[0].extradata, avcc, "配置盒要原样带过去");
        let packets = drain(&mut d);
        assert_eq!(packets.len(), 1);
        assert_eq!(
            packets[0].data,
            vec![0, 0, 0, 1, 0x65, 0x11, 0x22, 0, 0, 0, 1, 0x41, 0x33],
            "长度前缀要变成 Annex-B（与 fMP4 那条链同一套约定）"
        );
    }

    #[test]
    fn xiph_lacing_splits_one_block_into_frames() {
        // Xiph lacing：帧数 - 1 在 flags 后一个字节，长度按 255 累加编码
        let f1 = b"AA".to_vec();
        let f2 = b"BBB".to_vec();
        let f3 = b"CCCC".to_vec();
        let mut body = vint(1);
        body.extend_from_slice(&0i16.to_be_bytes());
        body.push(0x80 | (1 << 1)); // keyframe + Xiph lacing
        body.push(0x02); // frames - 1 = 2
        body.push(f1.len() as u8);
        body.push(f2.len() as u8);
        body.extend_from_slice(&f1);
        body.extend_from_slice(&f2);
        body.extend_from_slice(&f3);

        let bytes = Builder::new()
            .track(1, 1, "V_VP9", &[])
            .cluster(0, &[body])
            .build();
        let mut d = open(bytes);
        let packets = drain(&mut d);
        assert_eq!(packets.len(), 3, "一个块里切出三帧");
        assert_eq!(packets[0].data, f1);
        assert_eq!(packets[1].data, f2);
        assert_eq!(packets[2].data, f3);
    }

    #[test]
    fn subtitle_tracks_are_kept_as_text() {
        // 文本字幕轨要进轨道表（宿主靠它列"字幕"菜单），图形字幕仍然跳过：
        // PGS / VobSub 是位图，需要另一条渲染链。
        let bytes = Builder::new()
            .track(1, 1, "V_VP9", &[])
            .track(2, 17, "S_TEXT/UTF8", &[])
            .track(3, 17, "S_HDMV/PGS", &[])
            .cluster(0, &[block(1, 0, true, b"V")])
            .build();
        let d = open(bytes);
        assert_eq!(d.info().tracks.len(), 2, "只留视频轨 + 文本字幕轨");
        assert_eq!(d.info().tracks[0].kind, MediaKind::Video);
        assert_eq!(d.info().tracks[1].kind, MediaKind::Subtitle);
        assert_eq!(d.info().tracks[1].codec, CodecId::SUBRIP);
    }

    #[test]
    fn subtitle_blocks_come_out_as_packets() {
        // 字幕包必须真的出得来：宿主靠 (pts, duration, text) 显示字幕，
        // 轨道进了表但包被吞掉的话，界面上永远是一行都没有。
        let bytes = Builder::new()
            .track(1, 1, "V_VP9", &[])
            .track(2, 17, "S_TEXT/UTF8", &[])
            .cluster(0, &[
                block(1, 0, true, b"V"),
                block(2, 1000, false, "你好".as_bytes()),
                block(2, 3000, false, "世界".as_bytes()),
            ])
            .build();
        let mut d = open(bytes);
        let packets = drain(&mut d);
        let subs: Vec<_> = packets.iter().filter(|p| p.track_id == 2).collect();
        assert_eq!(subs.len(), 2, "两条字幕都要出来");
        assert_eq!(subs[0].data, "你好".as_bytes());
        assert_eq!(subs[1].data, "世界".as_bytes());
        assert_eq!(subs[0].pts, 1000, "时基 1ms，1000 = 1 秒");
        // 时长由"同轨下一条"补出来：1 秒 → 3 秒 = 2000ms
        assert_eq!(subs[0].duration, 2000);
    }

    #[test]
    fn title_and_tags_are_read() {
        let bytes = Builder::new()
            .title("我的片子")
            .tag("ARTIST", "某个歌手")
            .tag("ALBUM", "某张专辑")
            .track(1, 1, "V_VP9", &[])
            .cluster(0, &[block(1, 0, true, b"V")])
            .build();
        let d = open(bytes);
        let tags = d.tags();
        assert_eq!(tags.title.as_deref(), Some("我的片子"));
        assert_eq!(tags.artist.as_deref(), Some("某个歌手"));
        assert_eq!(tags.album.as_deref(), Some("某张专辑"));
    }

    #[test]
    fn an_unsupported_codec_says_which_one() {
        let bytes = Builder::new().track(1, 2, "A_VORBIS", &[]).build();
        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(bytes));
        let e = match MkvDemuxer::new(src, "t.mkv") {
            Ok(_) => panic!("Vorbis 应当被拒绝"),
            Err(e) => e,
        };
        let msg = format!("{e}");
        assert!(msg.contains("A_VORBIS"), "要说清是哪个 CodecID：{msg}");
    }

    #[test]
    fn unknown_length_segment_and_cluster_still_parse() {
        let mut b = Builder::new();
        b.seg_unknown = true;
        b = b.track(1, 1, "V_VP9", &[]).cluster(0, &[block(1, 0, true, b"FRAME")]);
        let mut d = open(b.build());
        let packets = drain(&mut d);
        assert_eq!(packets.len(), 1, "未知长度的 Segment/Cluster 也要能读到末尾");
        assert_eq!(packets[0].data, b"FRAME");
    }

    #[test]
    fn duration_comes_from_the_header() {
        let mut b = Builder::new();
        // 2000 个时间戳单位；TimestampScale 是 1 ms ⇒ 2000 刻度 = 2 秒
        b.duration = Some(2000.0);
        let bytes = b
            .track(1, 1, "V_VP9", &[])
            .cluster(0, &[block(1, 0, true, b"F")])
            .build();
        let d = open(bytes);
        assert_eq!(d.duration_us(), Some(2_000_000));
    }

    #[test]
    fn seek_lands_on_video_keyframe_not_audio_block() {
        // 音频块的 SimpleBlock 关键帧位也是 1；seek 必须落在主视频轨的关键帧上，
        // 不能停在目标附近第一个音频包（否则视频解码器第一条拿到 P 帧）。
        let bytes = Builder::new()
            .track(1, 1, "V_VP8", &[])
            .track(2, 2, "A_OPUS", &[0u8; 19])
            .cluster(0, &[
                block(1, 0, true, b"V0"),
                block(2, 0, true, b"A0"),
            ])
            .cluster(1000, &[
                block(1, 0, false, b"V1"),
                block(2, 0, true, b"A1"),
                block(2, 500, true, b"A2"),
            ])
            .cluster(2000, &[
                block(1, 0, true, b"V2"),
                block(2, 0, true, b"A3"),
                block(2, 20, true, b"A4"),
            ])
            .cluster(2080, &[block(1, 0, false, b"V3")])
            .build();
        let mut d = open(bytes);
        let landed = d.seek(1_500_001).expect("seek");
        assert_eq!(landed, 2_000_000, "落到 2s 的视频关键帧，而不是 1.5s 的音频块");
        let first = d.next_packet().expect("读采样").expect("首包");
        assert_eq!(first.track_id, 1, "首包必须是视频轨，不能把音频包塞到最前");
        assert_eq!(first.data, b"V2");
        assert!(first.keyframe, "seek 后第一条视频必须是关键帧");
        // 后续同一 GOP 的音频与视频都还在
        let rest = drain(&mut d);
        assert!(rest.iter().any(|p| p.data == b"A3"), "落点处的音频包不能丢");
        assert!(rest.iter().any(|p| p.data == b"V3"), "后续视频帧不能丢");
    }

    #[test]
    fn seek_past_last_keyframe_falls_back_to_last_keyframe() {
        // 目标落在最后一个 GOP 内（后面没有关键帧）：不能扫到 EOF 把整段丢掉，
        // 应回到最后一个关键帧并保留后面的包。
        let bytes = Builder::new()
            .track(1, 1, "V_VP8", &[])
            .track(2, 2, "A_OPUS", &[0u8; 19])
            .cluster(0, &[block(1, 0, true, b"V0"), block(2, 0, true, b"A0")])
            .cluster(2000, &[block(1, 0, true, b"V2"), block(2, 0, true, b"A2")])
            .cluster(2080, &[block(1, 0, false, b"V3"), block(2, 80, true, b"A3")])
            .cluster(3000, &[block(1, 0, false, b"V4"), block(2, 920, true, b"A4")])
            .build();
        let mut d = open(bytes);
        let landed = d.seek(2_500_000).expect("seek");
        assert_eq!(landed, 2_000_000, "回落到最后一个视频关键帧");
        let first = d.next_packet().expect("读采样").expect("首包");
        assert_eq!(first.data, b"V2");
        let rest = drain(&mut d);
        assert!(rest.iter().any(|p| p.data == b"V3"), "关键帧后的视频帧不能丢");
        assert!(rest.iter().any(|p| p.data == b"V4"), "片尾视频帧不能丢");
    }
}