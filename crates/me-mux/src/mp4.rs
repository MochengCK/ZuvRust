//! MP4 封装：分片 fMP4（默认）与渐进式（普通）MP4（`set_progressive`）。
//!
//! ## 两种形态，各管一段
//!
//! - **分片 fMP4**：`ftyp + moov(mvex) + [sidx + moof + mdat]*`。HLS/DASH 与
//!   "边下边播"要的形态 —— 一个分片一到就能播，不用等整片写完，可以边写边落盘。
//!   `stream`（喂 MSE）走这条。
//! - **渐进式（普通）MP4**：`ftyp + moov + mdat`，完整采样表写进 `stbl`、`moov`
//!   前置（faststart）。`mux` 的落盘产物走这条 —— 播放器/系统预览读一次 `moov`
//!   就能建索引（issue #14：分片形态要扫全 `moof`，表现为"打开慢、无缩略图"）。
//!   代价是采样索引必须等全部写完才能定稿：载荷先落临时文件，收尾再组装。
//!
//! ## 几个必须做对、错了就"能生成但播不了"的点
//!
//! 1. **视频采样必须是长度前缀布局**（`avcC` 的 `lengthSizeMinusOne` 说了宽度）。
//!    引擎内部约定视频是 Annex-B，转换在这里做。**AV1 是例外**：它的采样本来就是
//!    OBU 流（每个 OBU 自带 leb128 长度），没有 Annex-B 这种形态，原样搬即可。
//! 2. **音频在 fMP4 里是裸帧**（不带 ADTS 头）。输入是 ADTS 时要剥掉。
//! 3. **`tfdt` 跨分片必须连续递增**。它是"这个分片从媒体的哪一刻开始"，
//!    写错会让播放器在切分片时跳时间（音画错开、进度条乱跳）。
//! 4. **`trun.data_offset` 的基准**（ISO 14496-12 §8.8.8）：写了
//!    `tfhd.base_data_offset` 就用它；否则（`default-base-is-moof`，或本 moof 的
//!    **第一个** traf）基准是**这个 moof 的起点**。所以我们写
//!    `default-base-is-moof`，偏移写成 `moof 长度 + 8`，正好指向紧随其后的
//!    mdat 载荷 —— 这也是 B 站 / ffmpeg 的写法，双方互相都读得对。
//!    把它当成"相对 moof 末尾"会让**每个分片的数据整整错位一个 moof 长度**：
//!    自产自销时看不出来（读写两边一致），一读别人的文件就全是垃圾。
//! 5. **`stsd` 里的 `esds` 长度字段用变长编码**（1~4 字节，最高位表示续接）。
//!    写死 1 字节在描述符稍大时就溢出，解析器读到的是一段错位的垃圾。
//! 6. **Opus 的配置盒是 `dOps`**（`OpusHead` 的另一种字节形态：大端、没有魔数，
//!    而且**不是 FullBox**）。引擎内部统一用 `OpusHead` 形态，转换在
//!    [`me_container::opus_config`]；Opus 的采样时长必须是 **48 kHz 刻度**，
//!    所以时基不是 48000 时这里直接报错，而不是写出一条越播越漂的时间轴。
//! 7. **VP9 的采样不做任何转换**（与 AV1 一样）：它没有起始码/长度前缀可言，
//!    `.webm` 与 fMP4 里的字节完全一致，走 H.264/H.265 那条路会以
//!    "找不到起始码"报错。
//! 8. **每个分片带一个 `sidx`**（就在它的 `moof` 前面，见 [`write_sidx`]）：
//!    分片形态的 `mvhd.duration` 是 0（写 moov 时还不知道总时长），播放器只能
//!    扫全文件或"边读边涨"地猜时长与 seek 目标；`sidx` 把"这一段覆盖多少字节、
//!    多少媒体时间"直接写在段首，播放器（Chromium 的 MSE、dash.js、ffmpeg 系工具）
//!    读一段就能建索引。它是**在 moof 之前**写的，所以流式直写（管道）也支持 ——
//!    前提是分片在内存里先组好、字节数已知（本文件就是这么做的）。

use std::io::{Read, Write};

use me_core::{ByteWriter, CodecId, MediaError, MediaKind, Packet, Result, Timebase, Track};

use crate::convert;
use crate::sink::Sink;

/// 一个分片的目标时长（微秒）。2 秒是 HLS/DASH 的常见取值。
pub const DEFAULT_FRAGMENT_US: i64 = 2_000_000;

/// 一条轨道攒着的一条采样。
#[derive(Debug, Clone)]
struct Sample {
    data: Vec<u8>,
    duration: u32,
    /// 合成偏移（`pts − dts`），B 帧重排用。
    cts: i32,
    keyframe: bool,
}

/// 渐进式 MP4 里的一条采样元数据（数据本身已经写进暂存的 mdat 载荷）。
#[derive(Debug, Clone)]
struct ProgSample {
    /// mdat 载荷内的偏移（不含 box 头）。
    offset: u64,
    size: u32,
    duration: u32,
    cts: i32,
    keyframe: bool,
    dts: i64,
}

/// 渐进式 MP4 的 mdat 载荷暂存。
///
/// 为什么不能直接写进产物：渐进式 MP4 的 `moov`（采样表）必须**前置**，而
/// 采样表的大小要等全部采样写完才知道；`mdat` 的 32/64 位长度头也同理。
/// 所以先把载荷顺序写进一个临时文件，收尾时按 `ftyp + moov + mdat` 组装。
/// 内存里只留每条采样的元数据（约 32 字节），与产物大小无关。
///
/// 为什么这里要自己包一层 `BufWriter`：调用方是**逐采样**写进来的（一帧一次），
/// 裸 `File` 会让每一帧都付一次 write syscall。合成 600 秒 1080p 素材实测
/// （143 MB / 43800 帧）：裸写 sys 0.95 s，1 MiB 缓冲后 0.30 s，整条合并路径
/// 的 CPU 时间从 2.4 s 降到 1.7 s。缓冲在 `copy_to` 之前必须 flush。
struct ProgPayload {
    file: std::io::BufWriter<std::fs::File>,
    path: std::path::PathBuf,
    len: u64,
}

impl ProgPayload {
    fn create(dir: Option<&std::path::Path>) -> Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let mut path = match dir {
            Some(d) => d.to_path_buf(),
            None => std::env::temp_dir(),
        };
        path.push(format!(
            "zuvrust-mux-{}-{}.tmp",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .map_err(|e| MediaError::Io(format!("创建 mux 临时文件失败：{e}")))?;
        Ok(Self {
            file: std::io::BufWriter::with_capacity(1 << 20, file),
            path,
            len: 0,
        })
    }

    fn write(&mut self, bytes: &[u8]) -> Result<()> {
        self.file
            .write_all(bytes)
            .map_err(|e| MediaError::Io(format!("写 mux 临时文件失败：{e}")))?;
        self.len += bytes.len() as u64;
        Ok(())
    }

    /// 收尾组装时把载荷按块拷进产物（内存占用固定 1 MiB）。
    fn copy_to(&mut self, sink: &mut Sink) -> Result<()> {
        self.file
            .flush()
            .map_err(|e| MediaError::Io(format!("刷新 mux 临时文件失败：{e}")))?;
        let mut src = std::fs::File::open(&self.path)
            .map_err(|e| MediaError::Io(format!("打开 mux 临时文件失败：{e}")))?;
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = src
                .read(&mut buf)
                .map_err(|e| MediaError::Io(format!("读 mux 临时文件失败：{e}")))?;
            if n == 0 {
                break;
            }
            sink.write_all(&buf[..n])?;
        }
        Ok(())
    }
}

impl Drop for ProgPayload {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// 一条轨道的封装状态。
#[derive(Debug)]
struct EsTrack {
    track: Track,
    timescale: u32,
    nal_len: u8,
    /// 本分片已攒的采样。
    samples: Vec<Sample>,
    /// 与 `samples` 一一对应的 dts（补时长要用）。
    sample_dts: Vec<i64>,
    /// 渐进式模式下攒的全部采样元数据（数据在暂存文件里）。
    prog_samples: Vec<ProgSample>,
    /// 渐进式模式：本轨**第一条采样**的 dts（相对封装器基准，可能为负）。
    ///
    /// `stbl` 没有"轨起始偏移"字段：采样表天然从 0 开始，所以这条轨在电影时间轴
    /// 上的真实起点只能靠 `edts/elst` 的**空编辑**补回来（见 `finish_progressive`）。
    /// 少写这一步，晚开始的那条轨（通常是音频）会比画面早若干毫秒。
    prog_first_dts: Option<i64>,
    /// 本分片第一条采样的 dts（写 `tfdt` 用）。
    frag_start_dts: Option<i64>,
    /// 本分片最后一条采样的结束时间（刻度）。分片边界按它算。
    frag_end_dts: i64,
    /// 上一片结束时"下一条采样"的 dts：用来检查调用方有没有把时间倒回去。
    next_dts: Option<i64>,
    /// 上一条采样的 dts（用来给"时长为 0"的采样补时长）。
    last_dts: Option<i64>,
    /// 最近一次见到的非零时长（给分片最后一条采样兜底）。
    last_duration: u32,
    /// 编辑列表的媒体起点（本轨刻度）：> 0 时写 `edts/elst`。
    ///
    /// 片段裁剪要用：视频切片只能从关键帧起（否则首帧没有参考帧，解码就是花屏），
    /// 而用户要的切点通常落在关键帧之后。把这一段"解码铺垫"留在文件里、用编辑
    /// 列表把**呈现起点**挪到真正的切点，播放器从 0 秒看到的就是切点那一帧 ——
    /// 这就是"帧级裁剪"在只搬字节（不重编码）前提下的实现方式。
    edit_onset_ticks: i64,
}


impl EsTrack {
    fn is_video(&self) -> bool {
        matches!(self.track.kind, MediaKind::Video)
    }

    /// 新采样到来时**只补上一条**的时长。
    ///
    /// 为什么不是每次全量推导：刚 push 进来的那一条还不知道自己的时长，
    /// 全量推导会给它填上兜底值（1），而下一次推送时它已经有"非零时长"，
    /// 就再也不会被正确修正 —— 实测后果是整条视频轨的时长全是 1 个刻度，
    /// 播放器的时间轴直接坏掉。
    fn fix_previous_duration(&mut self) {
        let n = self.samples.len();
        if n < 2 {
            return;
        }
        let i = n - 2;
        if self.samples[i].duration == 0 {
            let d = self.sample_dts[n - 1] - self.sample_dts[i];
            if d > 0 {
                self.samples[i].duration = d as u32;
            }
        }
        if self.samples[i].duration != 0 {
            self.last_duration = self.samples[i].duration;
        }
    }

    /// 落盘前把还缺时长的采样补齐（主要是本分片的最后一条）。
    ///
    /// 视频采样常常没有时长（TS 里的视频 PES 就没有），而 fMP4 的 `trun`/`stts`
    /// 必须给出每条的时长 —— 不补的话播放器的时间轴是坏的（时长 0、进度条不动）。
    fn infer_durations(&mut self) {
        for i in 0..self.samples.len() {
            if self.samples[i].duration != 0 {
                self.last_duration = self.samples[i].duration;
                continue;
            }
            // 后面还有采样 → 用"下一条的 dts − 这一条的 dts"
            if i + 1 < self.samples.len() {
                let d = self.sample_dts[i + 1] - self.sample_dts[i];
                if d > 0 {
                    self.samples[i].duration = d as u32;
                    self.last_duration = self.samples[i].duration;
                    continue;
                }
            }
            // 最后一条（或时间戳没前进）：沿用上一条的时长；
            // 一条参考都没有时给 1 个刻度 —— 0 会让时间轴退化成 0
            self.samples[i].duration = if self.last_duration > 0 { self.last_duration } else { 1 };
            self.last_duration = self.samples[i].duration;
        }
    }

    /// 渐进式模式：补齐整条轨的采样时长（`stts` 必须逐条给时长）。
    fn infer_prog_durations(&mut self) {
        let mut last = 0u32;
        let n = self.prog_samples.len();
        for i in 0..n {
            if self.prog_samples[i].duration != 0 {
                last = self.prog_samples[i].duration;
                continue;
            }
            // 视频采样常常没有时长：先用"下一条 dts − 这一条 dts"
            if i + 1 < n {
                let d = self.prog_samples[i + 1].dts - self.prog_samples[i].dts;
                if d > 0 {
                    self.prog_samples[i].duration = d as u32;
                    last = self.prog_samples[i].duration;
                    continue;
                }
            }
            // 最后一条：沿用上一条；一条参考都没有时给 1 个刻度（0 会把时间轴压成 0）
            self.prog_samples[i].duration = if last > 0 { last } else { 1 };
            last = self.prog_samples[i].duration;
        }
    }

    /// 渐进式模式：轨道媒体总长（最后一个采样的结束时刻，本轨刻度）。
    fn prog_media_end_ticks(&self) -> i64 {
        self.prog_samples
            .last()
            .map(|s| s.dts + s.duration as i64)
            .unwrap_or(0)
    }
}


/// MP4 封装器。
///
/// 两种产物形态：
/// - **分片 fMP4**（默认）：`ftyp + moov(mvex) + [sidx + moof/mdat]*`，供
///   `stream`（MSE）与"边下边播"使用 —— 每个分片自包含，可以边写边落盘；
/// - **渐进式（普通）MP4**（[`Mp4Muxer::set_progressive`]）：`ftyp + moov + mdat`，
///   采样表完整写进 `stbl`、`moov` 前置（faststart）。`mux` 的落盘产物走这条 ——
///   播放器与系统缩略图读一次 `moov` 就能建索引，不用扫全文件。
pub struct Mp4Muxer {
    tracks: Vec<EsTrack>,
    /// 产物落点：内存（测试）或直写目标（生产）。
    ///
    /// 为什么不是 `Vec<u8>`：分片 fMP4 的每个 `moof+mdat` 都是自包含的，
    /// 大小在写入时就定了，**没有任何字段需要回头改**，所以可以边写边落盘。
    /// 攒在内存里会让内存占用与产物大小成正比（2 GB 的视频要 2 GB 内存）。
    sink: Sink,
    fragment_us: i64,
    /// 已写出的分片数（也是 `mfhd` 的序号）。
    fragment_seq: u32,
    /// **时间轴基准（微秒）**。
    ///
    /// - `None`（默认）：由第一条写入的采样决定（合并时每一段都从头归零）；
    /// - `Some`：由 [`Mp4Muxer::set_timeline_base_us`] 给定 —— 播放要的是
    ///   **绝对时间轴**（seek 到 300 秒之后，片段的时间戳就该从 300 秒开始，
    ///   否则播放器的进度条与 `currentTime` 全是错的）。
    base_us: Option<i64>,
    /// `ftyp`（分片形态则是 `ftyp + moov`）是否已经写出。
    header_written: bool,
    packets_written: u64,
    /// 编辑列表的呈现起点（微秒）：0 = 不写 `edts`（见 [`Mp4Muxer::set_edit_onset_us`]）。
    edit_onset_us: i64,
    /// 渐进式（普通）MP4 模式：采样表进 `stbl`、`moov` 前置。
    progressive: bool,
    /// 渐进式模式的 mdat 载荷暂存（第一条采样时才创建）。
    prog_payload: Option<ProgPayload>,
    /// 渐进式暂存文件所在目录（默认系统临时目录）。
    ///
    /// 生产路径由调用方指到**产物所在目录**：系统临时目录在 Linux 上常是
    /// tmpfs，几个 GB 的合并会把内存/交换区打满；同目录也能保证收尾拷贝不跨盘。
    temp_dir: Option<std::path::PathBuf>,
}

impl Default for Mp4Muxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Mp4Muxer {
    /// 内存落点（测试与小产物）。
    pub fn new() -> Self {
        Self::with_sink(Sink::mem())
    }

    /// 直写目标：产物**不驻留内存**（大文件合并走这条）。
    ///
    /// 调用方负责包缓冲（`BufWriter`），因为"要不要缓冲、缓冲多大"取决于
    /// 目标的性质，封装器不该替它决定。
    pub fn with_writer(w: Box<dyn Write + Send>) -> Self {
        Self::with_sink(Sink::writer(w))
    }

    fn with_sink(sink: Sink) -> Self {
        Self {
            tracks: Vec::new(),
            sink,
            fragment_us: DEFAULT_FRAGMENT_US,
            fragment_seq: 0,
            base_us: None,
            header_written: false,
            packets_written: 0,
            edit_onset_us: 0,
            progressive: false,
            prog_payload: None,
            temp_dir: None,
        }
    }

    /// 切换为渐进式（普通）MP4：完整 `stbl` 采样表 + `moov` 前置（faststart）。
    ///
    /// 必须在 `set_tracks` **之前**调用。分片模式（默认）用于 `stream`（MSE）——
    /// 两种模式的产物布局不同，不能中途切换。
    ///
    /// 代价：采样元数据（约 32 字节/条）会留在内存里，载荷先落到临时文件，
    /// 收尾时按 `ftyp + moov + mdat` 组装（一次顺序拷贝）。所以内存占用只与
    /// 采样条数有关，与产物字节数无关。
    pub fn set_progressive(&mut self, enabled: bool) -> Result<()> {
        if self.header_written {
            return Err(MediaError::Container(
                "set_progressive 必须在 set_tracks 之前调用（ftyp 已经写出）".into(),
            ));
        }
        self.progressive = enabled;
        Ok(())
    }

    /// 渐进式暂存文件的目录（默认系统临时目录；生产建议指到产物所在目录）。
    pub fn set_temp_dir(&mut self, dir: impl Into<std::path::PathBuf>) {
        self.temp_dir = Some(dir.into());
    }

    /// 设置分片目标时长（微秒）。渐进式模式下无效（没有分片）。
    pub fn set_fragment_duration_us(&mut self, us: i64) {
        self.fragment_us = us.max(1);
    }

    /// 固定时间轴基准（微秒）：`0` = 从头归零，`landing_us` = 保留绝对时间。
    ///
    /// 播放（`stream`）要用绝对值：seek 到 300 秒后片段的时间戳从 300 秒开始，
    /// 播放器的 `currentTime` 与进度条才是媒体真实位置。
    pub fn set_timeline_base_us(&mut self, us: i64) {
        self.base_us = Some(us);
    }

    /// 设「呈现起点」：写 `edts/elst`，让播放从媒体的第 `us` 微秒开始。
    ///
    /// 必须在本结构的 `set_tracks`（它会写 `ftyp + moov`）**之前**调用，
    /// 之后再设也进不去产物。
    ///
    /// 用途是片段裁剪：文件里从关键帧写起（解码需要），但用户要的切点是
    /// 关键帧之后的某一帧 —— 编辑列表把呈现时间轴的 0 点挪到切点。
    /// `us <= 0` = 不写（普通合并/换容器不受影响）。
    pub fn set_edit_onset_us(&mut self, us: i64) {
        self.edit_onset_us = us.max(0);
    }

    /// 已经落盘的分片数（流式播放靠它判断"该把管道刷出去"了）。
    pub fn fragments_written(&self) -> u32 {
        self.fragment_seq
    }

    /// 把已经写出的字节刷到目标。
    ///
    /// 流式播放（`stream`）每凑够一个分片就必须调它：产物写向的是**管道**，
    /// 而管道那一头是等着喂数据的播放器 —— 不刷的话分片会留在用户态缓冲里，
    /// 播放器那边表现为"一直没有数据"（而进程其实在正常干活，最难查的一类问题）。
    pub fn flush_output(&mut self) -> Result<()> {
        self.sink.flush()
    }

    /// 声明轨道并写出 `ftyp + moov`。
    pub fn set_tracks(&mut self, tracks: &[Track]) -> Result<()> {
        if tracks.is_empty() {
            return Err(MediaError::Container("fMP4 至少需要一条轨道".into()));
        }
        self.tracks.clear();
        for t in tracks {
            let timescale = t.timebase.ticks_per_second.max(1);
            let nal_len = if matches!(t.kind, MediaKind::Video) && !t.extradata.is_empty() {
                convert::nal_length_size(&t.codec, &t.extradata)
            } else {
                4
            };
            // 视频必须能给出 avcC / hvcC / av1C / vpcC —— 给不出就是"解不出来"，
            // 当场报错比产出黑屏强
            if matches!(t.kind, MediaKind::Video)
                && !matches!(t.codec, CodecId::H264 | CodecId::H265 | CodecId::Av1 | CodecId::Vp9)
            {
                return Err(MediaError::Unsupported(format!(
                    "fMP4 封装暂不支持 {} 视频（只有 H.264 / H.265 / AV1 / VP9 有 avcC/hvcC/av1C/vpcC 形态）",
                    t.codec.name()
                )));
            }
            self.tracks.push(EsTrack {
                track: t.clone(),
                timescale,
                nal_len,
                samples: Vec::new(),
                sample_dts: Vec::new(),
                prog_samples: Vec::new(),
                prog_first_dts: None,
                frag_start_dts: None,
                frag_end_dts: 0,
                next_dts: None,
                last_dts: None,
                last_duration: 0,
                edit_onset_ticks: t.timebase.us_to_ticks(self.edit_onset_us),
            });
        }
        self.write_header()?;
        Ok(())
    }

    /// 写一条采样（攒够一个分片就自动落盘）。
    ///
    /// **起点归零**：第一条采样建立基准，之后所有时间戳都按它平移。
    /// 为什么在这里做：解析层如实报告的 dts 可能是负的（MP4 的编辑列表会平移出
    /// 负值），而容器的 `tfdt` 是无符号的。整条流一起平移能保住采样间距与
    /// 音视频相对偏移；在解析层夹取会让前几帧的时间戳撞在一起。
    pub fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if self.tracks.is_empty() {
            return Err(MediaError::Container("写采样之前必须先 set_tracks".into()));
        }
        let idx = self
            .tracks
            .iter()
            .position(|t| t.track.id == p.track_id)
            .ok_or_else(|| MediaError::Container(format!("轨道 {} 不在 moov 里", p.track_id)))?;
        let tb = self.tracks[idx].track.timebase;
        // 时间轴基准**按微秒存**，再换算回本轨的刻度。
        //
        // 为什么不能直接存某个轨的刻度：各轨时基不同（fMP4 视频常见 15360、
        // 音频是采样率），拿视频轨的刻度去减音频轨的 dts 是**在减两个不同单位**。
        // 起点恰好都是 0 时看不出来，一旦有偏移（编辑列表 / seek 到中间）就会
        // 让音视频错开一段 —— 这类错误在播放时表现为"声音比画面早/晚一点"，极难定位。
        let base = match self.base_us {
            Some(us) => tb.us_to_ticks(us),
            None => {
                let us = tb.ticks_to_us(p.dts);
                self.base_us = Some(us);
                tb.us_to_ticks(us)
            }
        };
        let dts = p.dts - base;
        let pts = p.pts - base;

        // 时间**严格后退**会让 tfdt 乱掉、播放器跳时间：当场报错，别产出坏文件。
        // 注意判据是"后退"而不是"重叠"：编辑列表平移后的前几帧允许时间戳相同
        // （真实文件就是这样），要求严格递增会把合法文件判成坏的。
        if let Some(prev) = self.tracks[idx].last_dts {
            if dts < prev {
                return Err(MediaError::Container(format!(
                    "轨道 {} 的时间戳倒流了（{} < {}）：调用方必须先交织好再写",
                    p.track_id, dts, prev
                )));
            }
        }

        let data = self.convert_sample(idx, p)?;
        let cts = (pts - dts).clamp(i32::MIN as i64, i32::MAX as i64) as i32;

        // 渐进式：数据顺序写进暂存的 mdat 载荷，只在内存里留元数据。
        // 采样表要等全部采样写完才能定稿（`moov` 前置），所以不能像分片那样边写边定稿。
        if self.progressive {
            if self.prog_payload.is_none() {
                self.prog_payload = Some(ProgPayload::create(self.temp_dir.as_deref())?);
            }
            let payload = self.prog_payload.as_mut().expect("刚创建");
            let offset = payload.len;
            payload.write(&data)?;
            let t = &mut self.tracks[idx];
            if t.prog_first_dts.is_none() {
                t.prog_first_dts = Some(dts);
            }
            t.prog_samples.push(ProgSample {
                offset,
                size: data.len() as u32,
                duration: p.duration,
                cts,
                keyframe: p.keyframe,
                dts,
            });
            let end = dts + p.duration as i64;
            t.frag_end_dts = t.frag_end_dts.max(end).max(dts);
            t.next_dts = Some(end);
            t.last_dts = Some(dts);
            self.packets_written += 1;
            return Ok(());
        }

        let t = &mut self.tracks[idx];
        if t.frag_start_dts.is_none() {
            t.frag_start_dts = Some(dts);
        }
        t.samples.push(Sample { data, duration: p.duration, cts, keyframe: p.keyframe });
        t.sample_dts.push(dts);
        let end = dts + p.duration as i64;
        t.frag_end_dts = t.frag_end_dts.max(end).max(dts);
        t.next_dts = Some(end);
        t.last_dts = Some(dts);
        // 补上一条的时长（视频常常没有时长，见 `fix_previous_duration`）
        t.fix_previous_duration();
        self.packets_written += 1;

        // 到分片边界就落盘。判据用**时间跨度**而不是"时长之和"：
        // 视频采样的时长可能是补出来的、甚至补不出来（首片只有一条），
        // 拿跨度判断在任何情况下都成立。
        let has_video = self.tracks.iter().any(|t| t.is_video());
        let should_flush = self
            .tracks
            .iter()
            .filter(|t| !has_video || t.is_video())
            .any(|t| {
                let start = t.frag_start_dts.unwrap_or(t.frag_end_dts);
                Timebase::new(t.timescale).ticks_to_us(t.frag_end_dts - start) >= self.fragment_us
            });
        if should_flush {
            self.flush_fragment()?;
        }
        Ok(())
    }

    /// 收尾：把最后半个分片写完，并（内存模式下）交出整份文件。
    ///
    /// 流式模式下返回值是**空的** —— 字节已经在目标里了；用
    /// [`Mp4Muxer::bytes_written`] 取总量。返回 `Result` 是因为落盘可能失败，
    /// 而"写不进去"绝不能当成成功（否则用户拿到一个截断的文件却以为合并好了）。
    pub fn finish(&mut self) -> Result<Vec<u8>> {
        if self.progressive {
            self.finish_progressive()?;
        } else {
            self.flush_fragment()?;
        }
        self.sink.flush()?;
        Ok(self.sink.take_bytes())
    }

    /// 已经写出的字节数（进度上报用）。
    ///
    /// 渐进式模式下产物要等收尾才组装，写到一半时用"暂存载荷 + 已写头部"近似，
    /// 收尾后载荷已并入 `sink`，不能再重复计。
    pub fn bytes_written(&self) -> u64 {
        let staged = self.prog_payload.as_ref().map_or(0, |p| p.len);
        self.sink.bytes_written() + staged
    }

    /// 渐进式收尾：`ftyp` 已在 `set_tracks` 写出，这里补 `moov + mdat`。
    ///
    /// 采样表要两次拼装：第一次拿到 `moov` 的字节数，第二次用真实 chunk 偏移
    /// （绝对偏移 = moov 起点 + moov 长度 + mdat 头 + 载荷内偏移）。盒子大小与
    /// 偏移数值无关（stco 定长 4 字节、co64 定长 8 字节），所以第二次长度不变。
    fn finish_progressive(&mut self) -> Result<()> {
        for t in &mut self.tracks {
            t.infer_prog_durations();
        }

        let payload_len = self.prog_payload.as_ref().map_or(0, |p| p.len);
        let mdat_header = mdat_header_len(payload_len);
        let moov_base = self.sink.bytes_written();

        // 电影时间轴的零点：所有轨里**最早的**第一条采样 dts。
        //
        // 为什么不用封装器基准（`base_us`）：它由第一条写进来的采样决定，而交织顺序
        // 取决于 dts —— 带 B 帧的视频 dts 比音频早 80 ms，基准于是变成视频的 dts，
        // 音频在电影时间轴上就"晚 80 ms 开始"。这个偏移必须由 `elst` 空编辑补回来，
        // 否则 MP4 里画面比声音晚 80 ms（mkv / ts 因为如实保留时间戳不受影响）。
        let start_ref = self
            .tracks
            .iter()
            .filter_map(|t| t.prog_first_dts)
            .min()
            .unwrap_or(0);

        // 先按"不含 moov"的粗略上界判断是否必须用 co64，再用真实 moov 长度复核
        //（stco 只有 32 位，产物越过 4 GiB 时必须换 co64）。
        let mut co64 = moov_base + mdat_header + payload_len > u32::MAX as u64;
        let mut moov_len = self.build_progressive_moov(co64, 0, start_ref)?.len();
        if !co64 && moov_base + moov_len as u64 + mdat_header + payload_len > u32::MAX as u64 {
            co64 = true;
            moov_len = self.build_progressive_moov(true, 0, start_ref)?.len();
        }

        let chunk_base = moov_base + moov_len as u64 + mdat_header;
        let moov = self.build_progressive_moov(co64, chunk_base, start_ref)?;
        if moov.len() != moov_len {
            // stco/co64 都是定长表项，换数值不该改变盒子长度；变了说明某个字段
            // 被写成了变长 —— 宁可不写，也不产出一个索引错位的文件。
            return Err(MediaError::Container(format!(
                "渐进式 MP4 的 moov 长度不稳定（{} / {}）",
                moov_len,
                moov.len()
            )));
        }

        self.sink.write_all(&moov)?;
        let mut header = ByteWriter::with_capacity(16);
        write_mdat_header(&mut header, payload_len);
        self.sink.write_all(&header.into_vec())?;
        if let Some(mut payload) = self.prog_payload.take() {
            payload.copy_to(&mut self.sink)?;
        }
        Ok(())
    }

    /// 拼渐进式 MP4 的 `moov`：完整 `stbl` 采样表 + 真实时长。
    ///
    /// `chunk_base` 是 mdat 载荷第一个字节的绝对文件偏移；每条采样各自成一个
    /// chunk（交织后的同轨采样通常不连续，按采样建 chunk 是唯一不会写错的形态）。
    /// `start_ref` 是电影时间轴零点（所有轨里最早的第一条采样 dts），比它晚开始的
    /// 轨靠 `edts/elst` 空编辑补齐偏移。
    fn build_progressive_moov(
        &self,
        co64: bool,
        chunk_base: u64,
        start_ref: i64,
    ) -> Result<Vec<u8>> {
        let movie_ts = 1000u32;
        let timings: Vec<TrackTiming> = self
            .tracks
            .iter()
            .map(|t| {
                let first = t.prog_first_dts.unwrap_or(0);
                // 采样表从 0 开始：媒体时长必须按**本轨自己的**第一条采样量，
                // 不能用封装器基准（差的就是 first − base 那一段）。
                let media_len = (t.prog_media_end_ticks() - first).max(0);
                let onset = t.edit_onset_ticks.clamp(0, media_len);
                let delay_ticks = (first - start_ref).max(0);
                TrackTiming {
                    media_len,
                    onset,
                    delay_movie: ticks_to_movie(t.track.timebase, delay_ticks, movie_ts),
                    presented_movie: ticks_to_movie(t.track.timebase, media_len - onset, movie_ts),
                }
            })
            .collect();
        let movie_duration = timings
            .iter()
            .map(|t| t.delay_movie + t.presented_movie)
            .max()
            .unwrap_or(0);

        let mut w = ByteWriter::with_capacity(
            1024 + self.tracks.iter().map(|t| t.prog_samples.len()).sum::<usize>() * 24,
        );
        let moov_at = box_open(&mut w, b"moov");
        write_mvhd_progressive(&mut w, movie_ts, movie_duration);
        for (i, t) in self.tracks.iter().enumerate() {
            let track_id = (i + 1) as u32;
            self.write_trak_progressive(&mut w, t, track_id, &timings[i], co64, chunk_base)?;
        }
        box_close(&mut w, moov_at);
        Ok(w.into_vec())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_trak_progressive(
        &self,
        w: &mut ByteWriter,
        t: &EsTrack,
        track_id: u32,
        timing: &TrackTiming,
        co64: bool,
        chunk_base: u64,
    ) -> Result<()> {
        let trak_at = box_open(w, b"trak");
        write_tkhd_progressive(w, t, track_id, timing.delay_movie + timing.presented_movie);
        write_edts_progressive(w, timing);
        let mdia_at = box_open(w, b"mdia");
        write_mdhd_progressive(w, t, timing.media_len);
        write_hdlr(w, t);
        let minf_at = box_open(w, b"minf");
        match t.track.kind {
            MediaKind::Video => {
                let at = full_box_open(w, b"vmhd", 0, 1);
                w.u16_be(0);
                w.u16_be(0);
                w.u16_be(0);
                w.u16_be(0);
                box_close(w, at);
            }
            MediaKind::Audio => {
                let at = full_box_open(w, b"smhd", 0, 0);
                w.u16_be(0);
                w.u16_be(0);
                box_close(w, at);
            }
            _ => {
                let at = full_box_open(w, b"nmhd", 0, 0);
                box_close(w, at);
            }
        }
        let dinf_at = box_open(w, b"dinf");
        let dref_at = full_box_open(w, b"dref", 0, 0);
        w.u32_be(1);
        let url_at = full_box_open(w, b"url ", 0, 1);
        box_close(w, url_at);
        box_close(w, dref_at);
        box_close(w, dinf_at);
        let stbl_at = box_open(w, b"stbl");
        write_stsd(w, t)?;
        write_stbl_progressive(w, t, co64, chunk_base);
        box_close(w, stbl_at);
        box_close(w, minf_at);
        box_close(w, mdia_at);
        box_close(w, trak_at);
        Ok(())
    }

    pub fn packets_written(&self) -> u64 {
        self.packets_written
    }

    /// 采样数据形态转换（视频 → 长度前缀；AAC → 剥掉 ADTS）。
    fn convert_sample(&mut self, idx: usize, p: &Packet) -> Result<Vec<u8>> {
        let kind = self.tracks[idx].track.kind;
        let codec = self.tracks[idx].track.codec.clone();
        match kind {
            // AV1 没有 Annex-B 这种形态：fMP4 里的采样本来就是 OBU 流
            // （每个 OBU 自带 leb128 长度），与目标形态完全一致 —— **原样搬，不做转换**。
            // 走下面那条 H.264/H.265 的路会以"找不到起始码"报错。
            // VP9 同理：它的压缩帧没有任何起始码/长度前缀可言，源与目标字节完全一致
            // （`.webm` 与 fMP4 里的 VP9 采样是同一串字节）。
            MediaKind::Video if matches!(codec, CodecId::Av1 | CodecId::Vp9) => Ok(p.data.clone()),
            MediaKind::Video => {
                let nal_len = self.tracks[idx].nal_len;
                // 输入必须是 Annex-B（全引擎约定）。判断"是不是长度前缀"用
                // "按 Annex-B 拆出来有没有 NAL" —— 拆不出来说明形态不对，报错而不是瞎转。
                // 扫描与转换合并成一次（以前先 split 校验、再 split 转换，同一帧扫两遍）。
                let (out, any) = convert::annexb_to_avcc_checked(&p.data, nal_len)?;
                if !any {
                    return Err(MediaError::Bitstream(format!(
                        "轨道 {} 的视频采样不是 Annex-B（找不到起始码）",
                        p.track_id
                    )));
                }
                Ok(out)
            }
            MediaKind::Audio if codec == CodecId::Aac => Ok(strip_adts(&p.data)),
            MediaKind::Subtitle => {
                // tx3g 采样 = 2 字节大端文本长度 + UTF-8 文本（超长截断到 u16）
                let text = &p.data;
                let len = text.len().min(u16::MAX as usize);
                let mut out = Vec::with_capacity(len + 2);
                out.extend_from_slice(&(len as u16).to_be_bytes());
                out.extend_from_slice(&text[..len]);
                Ok(out)
            }
            _ => Ok(p.data.clone()),
        }
    }

    /// 写出 `ftyp`（分片形态再写出 `moov`；渐进式的 `moov` 要等收尾才能定稿）。
    fn write_header(&mut self) -> Result<()> {
        let mut w = ByteWriter::with_capacity(2048);
        // ftyp
        let at = box_open(&mut w, b"ftyp");
        if self.progressive {
            // 普通 MP4：isom 系品牌，播放器/系统预览按渐进式索引来读
            w.bytes(b"isom");
            w.u32_be(512);
            w.bytes(b"isomiso2mp41");
        } else {
            w.bytes(b"iso5"); // major_brand：分片 MP4
            w.u32_be(512);
            w.bytes(b"iso5iso6mp41");
        }
        box_close(&mut w, at);

        if !self.progressive {
            // moov
            let moov_at = box_open(&mut w, b"moov");
            write_mvhd(&mut w);
            for (i, t) in self.tracks.iter().enumerate() {
                write_trak(&mut w, t, (i + 1) as u32)?;
            }
            // mvex/trex：分片模式必须要有，否则播放器不知道分片里采样描述的下标
            let mvex_at = box_open(&mut w, b"mvex");
            for i in 0..self.tracks.len() {
                let trex_at = full_box_open(&mut w, b"trex", 0, 0);
                w.u32_be((i + 1) as u32); // track_ID
                w.u32_be(1); // default_sample_description_index
                w.u32_be(0); // default_sample_duration（分片里逐条写，这里给 0）
                w.u32_be(0); // default_sample_size
                w.u32_be(0); // default_sample_flags
                box_close(&mut w, trex_at);
            }
            box_close(&mut w, mvex_at);
            box_close(&mut w, moov_at);
        }

        self.sink.write_all(&w.into_vec())?;
        self.header_written = true;
        Ok(())
    }

    /// 写一个分片（`moof` + `mdat`）。
    fn flush_fragment(&mut self) -> Result<()> {
        if !self.header_written {
            return Ok(());
        }
        if self.tracks.iter().all(|t| t.samples.is_empty()) {
            return Ok(());
        }
        self.fragment_seq += 1;
        // 落盘前把最后一条的时长补上（视频的时长常常是补出来的）
        for t in &mut self.tracks {
            t.infer_durations();
        }

        // `trun.data_offset` 的基准是**这个 moof 的起点**（我们写了
        // `default-base-is-moof`）。所以偏移 = moof 长度 + 8（mdat 头）
        // + 前面那些轨的数据长度 —— 数据紧接着 moof 之后，第一轨的偏移正好
        // 落在 mdat 的载荷起点上。
        //
        // `data_offset` 是**定长 4 字节**，它的数值不改变 moof 的总长度，
        // 所以可以先构建一次拿到长度、再用正确的偏移重建（两次都很便宜）。
        let sizes: Vec<i64> = self
            .tracks
            .iter()
            .map(|t| t.samples.iter().map(|s| s.data.len() as i64).sum())
            .collect();
        let moof_len = build_moof(&self.tracks, self.fragment_seq, |_| 0).len() as i64;
        let offsets: Vec<i64> = (0..self.tracks.len())
            .map(|i| moof_len + 8 + sizes[..i].iter().sum::<i64>())
            .collect();

        let moof = build_moof(&self.tracks, self.fragment_seq, |i| offsets[i]);
        debug_assert_eq!(
            moof.len() as i64,
            moof_len,
            "data_offset 定长，重建后 moof 长度不该变"
        );

        // mdat 头固定 8 字节（u32 size + "mdat"），载荷长度 = 各轨采样长度之和。
        // 不再把整个分片的采样再拼进一块 mdat Vec（4K 高码率下分片本身就有十几 MB，
        // 那份拷贝会让峰值内存直接翻倍）：长度已确定 ⇒ 先写头，再逐条直写采样数据。
        let payload_len: i64 = sizes.iter().sum();
        let mdat_len = 8 + payload_len;

        // ── 32 位字段上限校验：宁可明确报错，也不静默截断写出坏索引 ──
        // `mdat` box 长度是 32 位（本封装器不写 64 位 largesize 形式）；
        // `sidx` 的 referenced_size 只有 31 位（reference_type 占最高位）；
        // `subsegment_duration` 固定 32 位（不会随 sidx version 1 变宽）。
        // 旧实现直接 `as u32` / `& 0x7fff_ffff` / clamp，越界时会产出
        // 指向错误字节数与错误时长的索引，播放器 seek 直接错位。
        if mdat_len > u32::MAX as i64 {
            return Err(MediaError::Container(format!(
                "单个分片的 mdat 有 {mdat_len} 字节，超过 32 位 box 长度上限"
            )));
        }
        let referenced_size = moof_len + mdat_len;
        if referenced_size > 0x7fff_ffff {
            return Err(MediaError::Container(format!(
                "单个分片有 {referenced_size} 字节，超过 sidx referenced_size 的 31 位上限"
            )));
        }

        // ── `sidx`（SegmentIndexBox，§8.16.3）：**每个分片一个**，紧贴在 `moof` 前 ──
        //
        // 分片 fMP4 的 `moov` 里 `mvhd.duration` 是 0（写 moov 时还不知道总时长），
        // 没有索引时播放器只能"扫全文件"或"边读边涨"地猜时长与 seek 目标。
        // DASH 的标准答案就是每个分片带一个 `sidx`：它给出**这一段覆盖的字节数**
        // 与**这一段的媒体时长**，播放器（Chromium 的 MSE、dash.js、ffmpeg 系工具）
        // 读一个分片就能把索引建起来 —— 于是 seek 能精确落到分片边界、
        // 时长也不必等整条流读完。它**不**解决"一眼知道整片总长"（那要 `mehd`，
        // 而 moov 写在全文件最前面，写它的时候还不知道总时长）。
        //
        // 引用哪条轨：本分片里**第一条有采样的轨**（一般是视频）—— 分片时长由它
        // 代表（视频分片的时长就是它的帧数 × 帧间隔）；`referenced_size` 覆盖
        // `moof + mdat` 全部字节（多轨复用的分片就是这么标的，DASH 侧同样如此）。
        let (ref_idx, reference) = self
            .tracks
            .iter()
            .enumerate()
            .find(|(_, t)| !t.samples.is_empty())
            .expect("上面刚判过：至少一条轨有采样");
        let reference_id = (ref_idx + 1) as u32;
        // 本分片的**呈现**跨度：B 帧下首条的 pts 可能不是最小，按 min/max 取。
        let mut earliest_pts = i64::MAX;
        let mut end_pts = i64::MIN;
        for (i, s) in reference.samples.iter().enumerate() {
            let pts = reference.sample_dts[i] + s.cts as i64;
            earliest_pts = earliest_pts.min(pts);
            end_pts = end_pts.max(pts + s.duration as i64);
        }
        let starts_with_sap = reference.samples.first().is_some_and(|s| s.keyframe);
        let subsegment_duration = (end_pts - earliest_pts).max(0);
        if subsegment_duration > u32::MAX as i64 {
            return Err(MediaError::Container(format!(
                "分片在时基 {} 下的跨度 {subsegment_duration} 超过 sidx 32 位时长上限",
                reference.timescale
            )));
        }
        let mut idx = ByteWriter::with_capacity(64);
        write_sidx(
            &mut idx,
            reference.timescale,
            reference_id,
            earliest_pts,
            subsegment_duration,
            starts_with_sap,
            referenced_size,
        );

        // 分片一写完就落盘：**内存占用只与一个分片有关，与产物总大小无关**。
        // `moof` 与 `mdat` 的大小在这里都已确定（没有任何回头要改的字段），
        // 所以不需要"先占位再回填"，也就不需要把产物攒在内存里。
        self.sink.write_all(&idx.into_vec())?;
        self.sink.write_all(&moof)?;
        let mut mdat_head = [0u8; 8];
        mdat_head[..4].copy_from_slice(&(mdat_len as u32).to_be_bytes());
        mdat_head[4..].copy_from_slice(b"mdat");
        self.sink.write_all(&mdat_head)?;
        for t in &self.tracks {
            for s in &t.samples {
                self.sink.write_all(&s.data)?;
            }
        }

        // 清空各轨缓冲，准备下一个分片（`frag_start_dts` 也要清：下一片的 tfdt
        // 由它自己的第一条采样决定）
        for t in &mut self.tracks {
            t.samples.clear();
            t.sample_dts.clear();
            t.frag_start_dts = None;
            t.frag_end_dts = 0;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// box 拼装
// ---------------------------------------------------------------------------

/// `sidx`（`SegmentIndexBox`，§8.16.3）—— **一个分片一条引用**。
///
/// 载荷（`FullBox`，version 0/1）：
/// ```text
/// u32 reference_ID          引用的轨（我们写本分片第一条有采样的轨）
/// u32 timescale             下面所有时间刻度的时基
/// v0: u32 earliest_presentation_time | u64 first_offset
/// v1: u64 earliest_presentation_time | u64 first_offset
/// u16 reserved = 0 ; u16 reference_count = 1
/// 引用项条（32 位）：reference_type(1) | referenced_size(31)
///                     subsegment_duration(32)
///                     starts_with_SAP(1) | SAP_type(3) | SAP_delta_time(28)
/// ```
///
/// 细节：
/// * `first_offset = 0`：引用数据就在本 `sidx` 之后紧接着开始（我们就是这么写的）；
/// * `starts_with_SAP` **如实反映**该轨本分片的首条是不是关键帧 —— 我们的分片
///   按**时长**切（2 秒一段，`DEFAULT_FRAGMENT_US`），并不是每段都从关键帧起，
///   所以不能无条件写"是 SAP"（那会让 seek 到这一段直接就解码出花屏）；
/// * version 取 0/1 由**数值是否越过 u32** 决定（大时基的源，比如 1e9 的
///   `mdhd.timescale`，20 分钟就能越过 32 位）。
fn write_sidx(
    w: &mut ByteWriter,
    timescale: u32,
    reference_id: u32,
    earliest_presentation_time: i64,
    subsegment_duration: i64,
    starts_with_sap: bool,
    referenced_size: i64,
) {
    let ept = earliest_presentation_time.max(0);
    // 调用方（flush_fragment）已经校验过：subsegment_duration 与 referenced_size
    // 都在各自 32/31 位字段范围内，这里不再静默截断。
    let dur = subsegment_duration;
    let version: u8 = if ept > u32::MAX as i64 { 1 } else { 0 };
    let at = full_box_open(w, b"sidx", version, 0);
    w.u32_be(reference_id);
    w.u32_be(timescale.max(1));
    if version == 1 {
        w.u64_be(ept as u64);
        w.u64_be(0); // first_offset：引用数据紧跟本 box
    } else {
        w.u32_be(ept as u32);
        w.u32_be(0);
    }
    w.u16_be(0); // reserved
    w.u16_be(1); // reference_count
    // 引用项：reference_type = 0（直接指向媒体），referenced_size ≤ 2³¹−1（调用方已校验）
    w.u32_be(referenced_size as u32);
    w.u32_be(dur as u32);
    // `starts_with_SAP=1, SAP_type=1, SAP_delta_time=0` = 0x9000_0000（与 ffmpeg 同口径）
    w.u32_be(if starts_with_sap { 0x9000_0000 } else { 0 });
    box_close(w, at);
}

fn box_open(w: &mut ByteWriter, kind: &[u8; 4]) -> usize {
    let at = w.len();
    w.u32_be(0);
    w.bytes(kind);
    at
}fn box_close(w: &mut ByteWriter, at: usize) {
    let size = (w.len() - at) as u32;
    let _ = w.patch_u32_be(at, size);
}

fn full_box_open(w: &mut ByteWriter, kind: &[u8; 4], version: u8, flags: u32) -> usize {
    let at = box_open(w, kind);
    w.u8(version);
    w.bytes(&flags.to_be_bytes()[1..]);
    at
}

/// 单位矩阵（3×3 的 16.16 定点，按 [a,b,u,c,d,v,x,y,w] 顺序存）。
const UNITY_MATRIX: [u32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];

fn write_mvhd(w: &mut ByteWriter) {
    let at = full_box_open(w, b"mvhd", 0, 0);
    w.u32_be(0); // creation_time
    w.u32_be(0); // modification_time
    w.u32_be(1000); // timescale（电影层用 1000 就够，分片的时长由 tfdt 决定）
    w.u32_be(0); // duration：分片文件的 mvhd 时长必须是 0
    w.u32_be(0x0001_0000); // rate = 1.0
    w.u16_be(0x0100); // volume = 1.0
    w.u16_be(0); // reserved
    w.u32_be(0);
    w.u32_be(0);
    for v in UNITY_MATRIX {
        w.u32_be(v);
    }
    for _ in 0..6 {
        w.u32_be(0); // pre_defined
    }
    w.u32_be(0xFFFF_FFFF); // next_track_ID
    box_close(w, at);
}

fn write_trak(w: &mut ByteWriter, t: &EsTrack, track_id: u32) -> Result<()> {
    let trak_at = box_open(w, b"trak");
    write_tkhd(w, t, track_id);
    // 编辑列表（`edts/elst`）：只在片段裁剪设过「呈现起点」时写。
    //
    // 文件里的媒体**从关键帧开始**（视频不从关键帧起就解不出来），而用户要的
    // 切点在关键帧之后；编辑列表把呈现时间轴的 0 点挪到切点，于是：
    // 产物多带了一小段解码铺垫（最多一个 GOP，通常 1~3 秒），但**看到的**
    // 第一帧就是切点那一帧，时长也正好是裁出来的长度。
    //
    // `segment_duration = 0` 是 MP4 里"这一段一直到媒体末尾"的写法 —— 分片
    // 文件在写 moov 时还不知道总时长（mvhd/tkhd 的 duration 同样是 0）。
    if t.edit_onset_ticks > 0 {
        let edts_at = box_open(w, b"edts");
        // elst v0 的 media_time 是有符号 32 位；高时基长片（如 90000 下超过
        // 6.6 小时，1000 下超过 24.8 天）的裁剪点会越过 i32::MAX，按 v0 写
        // 出去会变成负数（无效编辑）。越过时改用 v1 的 64 位字段。
        let big = t.edit_onset_ticks > i32::MAX as i64;
        let elst_at = full_box_open(w, b"elst", if big { 1 } else { 0 }, 0);
        w.u32_be(1); // entry_count
        if big {
            w.u64_be(0); // segment_duration（0 = 到媒体末尾）
            w.u64_be(t.edit_onset_ticks as u64); // media_time（64 位）
        } else {
            w.u32_be(0); // segment_duration（0 = 到媒体末尾）
            w.u32_be(t.edit_onset_ticks as u32); // media_time（32 位）
        }
        w.u16_be(1); // media_rate_integer = 1.0
        w.u16_be(0); // media_rate_fraction
        box_close(w, elst_at);
        box_close(w, edts_at);
    }
    let mdia_at = box_open(w, b"mdia");
    write_mdhd(w, t);
    write_hdlr(w, t);
    let minf_at = box_open(w, b"minf");
    // 媒体头：视频要 vmhd、音频要 smhd，其它用 nmhd
    match t.track.kind {
        MediaKind::Video => {
            let at = full_box_open(w, b"vmhd", 0, 1);
            w.u16_be(0); // graphicsmode
            w.u16_be(0);
            w.u16_be(0);
            w.u16_be(0);
            box_close(w, at);
        }
        MediaKind::Audio => {
            let at = full_box_open(w, b"smhd", 0, 0);
            w.u16_be(0); // balance
            w.u16_be(0); // reserved
            box_close(w, at);
        }
        _ => {
            let at = full_box_open(w, b"nmhd", 0, 0);
            box_close(w, at);
        }
    }
    // dinf/dref：声明"数据就在这个文件里"
    let dinf_at = box_open(w, b"dinf");
    let dref_at = full_box_open(w, b"dref", 0, 0);
    w.u32_be(1); // entry_count
    let url_at = full_box_open(w, b"url ", 0, 1); // flags = 1：self-contained
    box_close(w, url_at);
    box_close(w, dref_at);
    box_close(w, dinf_at);

    let stbl_at = box_open(w, b"stbl");
    write_stsd(w, t)?;
    // 分片文件的 stbl 是空的：采样索引在 moof/trun 里
    for kind in [b"stts", b"stsc", b"stsz", b"stco"] {
        let at = full_box_open(w, kind, 0, 0);
        if kind == b"stsz" {
            w.u32_be(0); // sample_size
        }
        w.u32_be(0); // entry_count
        box_close(w, at);
    }
    box_close(w, stbl_at);
    box_close(w, minf_at);
    box_close(w, mdia_at);
    box_close(w, trak_at);
    Ok(())
}

fn write_tkhd(w: &mut ByteWriter, t: &EsTrack, track_id: u32) {
    let at = full_box_open(w, b"tkhd", 0, 0x7); // enabled | in_movie | in_preview
    w.u32_be(0); // creation_time
    w.u32_be(0); // modification_time
    w.u32_be(track_id);
    w.u32_be(0); // reserved
    w.u32_be(0); // duration：分片文件里为 0
    w.u32_be(0);
    w.u32_be(0);
    w.u16_be(0); // layer
    w.u16_be(0); // alternate_group
    // volume：音频轨要有值，视频轨为 0
    w.u16_be(if matches!(t.track.kind, MediaKind::Audio) { 0x0100 } else { 0 });
    w.u16_be(0); // reserved
    for v in UNITY_MATRIX {
        w.u32_be(v);
    }
    w.u32_be(t.track.width << 16); // 16.16 定点
    w.u32_be(t.track.height << 16);
    box_close(w, at);
}

fn write_mdhd(w: &mut ByteWriter, t: &EsTrack) {
    let at = full_box_open(w, b"mdhd", 0, 0);
    w.u32_be(0);
    w.u32_be(0);
    w.u32_be(t.timescale);
    w.u32_be(0); // duration：分片文件里为 0
    w.u16_be(pack_language(t.track.language.as_deref()));
    w.u16_be(0); // pre_defined
    box_close(w, at);
}

/// 语言：3 个 5 位字母，各 -0x60；缺省 `und`。
fn pack_language(lang: Option<&str>) -> u16 {
    let b = lang.unwrap_or("und").as_bytes();
    if b.len() == 3 {
        (((b[0].saturating_sub(0x60)) as u16) << 10)
            | (((b[1].saturating_sub(0x60)) as u16) << 5)
            | ((b[2].saturating_sub(0x60)) as u16)
    } else {
        (21 << 10) | (14 << 5) | 4 // "und"
    }
}

/// 本轨刻度 → 电影层刻度（`mvhd`/`tkhd`/`elst` 用）。
fn ticks_to_movie(tb: Timebase, ticks: i64, movie_ts: u32) -> i64 {
    let us = tb.ticks_to_us(ticks.max(0));
    ((us as i128 * movie_ts as i128) / 1_000_000) as i64
}

/// 渐进式 `mvhd`：真实总时长（分片形态这里是 0，靠每段 `sidx` 补）。
fn write_mvhd_progressive(w: &mut ByteWriter, timescale: u32, duration: i64) {
    let big = duration > u32::MAX as i64;
    let at = full_box_open(w, b"mvhd", if big { 1 } else { 0 }, 0);
    if big {
        w.u64_be(0); // creation_time
        w.u64_be(0); // modification_time
        w.u32_be(timescale);
        w.u64_be(duration.max(0) as u64);
    } else {
        w.u32_be(0);
        w.u32_be(0);
        w.u32_be(timescale);
        w.u32_be(duration.max(0) as u32);
    }
    w.u32_be(0x0001_0000); // rate = 1.0
    w.u16_be(0x0100); // volume = 1.0
    w.u16_be(0);
    w.u32_be(0);
    w.u32_be(0);
    for v in UNITY_MATRIX {
        w.u32_be(v);
    }
    for _ in 0..6 {
        w.u32_be(0);
    }
    w.u32_be(0xFFFF_FFFF); // next_track_ID
    box_close(w, at);
}

/// 渐进式产物里一条轨的时间信息（时长用电影时基，媒体时长用本轨时基）。
struct TrackTiming {
    /// 媒体时长（本轨刻度）：从这条轨**自己的**第一条采样算起。
    media_len: i64,
    /// 片段裁剪要跳过的媒体起点（本轨刻度）。
    onset: i64,
    /// 空编辑时长（电影刻度）：这条轨比时间轴零点晚开始多少。
    delay_movie: i64,
    /// 实际呈现时长（电影刻度）。
    presented_movie: i64,
}

/// 渐进式的 `edts/elst`：**空编辑**（晚开始多少）+ 正片编辑（从媒体的哪一点开始播）。
///
/// 为什么需要空编辑：`stbl` 的采样表没有"轨起始偏移"字段，媒体天然从 0 开始。
/// 合并时如果这条轨的第一条采样比别的轨晚（带 B 帧的视频 dts 为负，基准被它拉走，
/// 音频于是"晚 80 ms 开始"），不写空编辑就会让音频在 MP4 里比画面早 80 ms ——
/// 也就是用户听到的"声音比画面快半拍"。mkv / ts / flv 如实保留时间戳，没有这个问题。
///
/// ⚠️ 空编辑后面**必须**再跟一条正片编辑：编辑列表是这条轨在电影时间轴上的**完整**
/// 描述，只写空编辑等于"这条轨什么都不播"（实测 PyAV/ffmpeg 直接解不出任何音频包）。
fn write_edts_progressive(w: &mut ByteWriter, timing: &TrackTiming) {
    let delay = timing.delay_movie > 0;
    let trim = timing.onset > 0;
    if !delay && !trim {
        return;
    }
    let big = timing.delay_movie > u32::MAX as i64
        || timing.presented_movie > u32::MAX as i64
        // v0 的 media_time 是有符号 32 位：超过 i32 就得换 v1，否则写出来是负数
        || timing.onset > i32::MAX as i64;
    let edts_at = box_open(w, b"edts");
    let elst_at = full_box_open(w, b"elst", if big { 1 } else { 0 }, 0);
    w.u32_be(if delay { 2 } else { 1 });
    if delay {
        // media_time = -1（无符号位全 1）：这段时长里什么都不播
        if big {
            w.u64_be(timing.delay_movie as u64);
            w.u64_be(u64::MAX);
        } else {
            w.u32_be(timing.delay_movie as u32);
            w.u32_be(u32::MAX);
        }
        w.u16_be(1);
        w.u16_be(0);
    }
    // 正片：从媒体的 `onset` 开始播 `presented_movie`
    if big {
        w.u64_be(timing.presented_movie as u64);
        w.u64_be(timing.onset as u64);
    } else {
        w.u32_be(timing.presented_movie as u32);
        w.u32_be(timing.onset as u32);
    }
    w.u16_be(1);
    w.u16_be(0);
    box_close(w, elst_at);
    box_close(w, edts_at);
}

fn write_tkhd_progressive(w: &mut ByteWriter, t: &EsTrack, track_id: u32, duration: i64) {
    let big = duration > u32::MAX as i64;
    let at = full_box_open(w, b"tkhd", if big { 1 } else { 0 }, 0x7); // enabled | in_movie | in_preview
    if big {
        w.u64_be(0); // creation_time
        w.u64_be(0); // modification_time
        w.u32_be(track_id);
        w.u32_be(0); // reserved
        w.u64_be(duration.max(0) as u64);
        w.u64_be(0); // reserved
    } else {
        w.u32_be(0);
        w.u32_be(0);
        w.u32_be(track_id);
        w.u32_be(0); // reserved
        w.u32_be(duration.max(0) as u32);
        w.u32_be(0);
        w.u32_be(0);
    }
    w.u16_be(0); // layer
    w.u16_be(0); // alternate_group
    w.u16_be(if matches!(t.track.kind, MediaKind::Audio) { 0x0100 } else { 0 });
    w.u16_be(0); // reserved
    for v in UNITY_MATRIX {
        w.u32_be(v);
    }
    w.u32_be(t.track.width << 16);
    w.u32_be(t.track.height << 16);
    box_close(w, at);
}

fn write_mdhd_progressive(w: &mut ByteWriter, t: &EsTrack, duration_ticks: i64) {
    let big = duration_ticks > u32::MAX as i64;
    let at = full_box_open(w, b"mdhd", if big { 1 } else { 0 }, 0);
    if big {
        w.u64_be(0);
        w.u64_be(0);
        w.u32_be(t.timescale);
        w.u64_be(duration_ticks.max(0) as u64);
    } else {
        w.u32_be(0);
        w.u32_be(0);
        w.u32_be(t.timescale);
        w.u32_be(duration_ticks.max(0) as u32);
    }
    w.u16_be(pack_language(t.track.language.as_deref()));
    w.u16_be(0); // pre_defined
    box_close(w, at);
}

/// 渐进式 `stbl`：`stts / ctts / stsc / stsz / stco|co64 / stss`。
///
/// 每条采样各自成一个 chunk（交织后的同轨采样通常不连续）；`stsc` 因此只有
/// 一条记录（1 chunk = 1 sample）。`stss` 只在视频轨且确实存在非关键帧时才写
/// （规范里"没有 stss"= 全部都是同步点）。
fn write_stbl_progressive(w: &mut ByteWriter, t: &EsTrack, co64: bool, chunk_base: u64) {
    // stts：时长游程
    let at = full_box_open(w, b"stts", 0, 0);
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for s in &t.prog_samples {
        match runs.last_mut() {
            Some((n, d)) if *d == s.duration => *n += 1,
            _ => runs.push((1, s.duration)),
        }
    }
    w.u32_be(runs.len() as u32);
    for (n, d) in runs {
        w.u32_be(n);
        w.u32_be(d);
    }
    box_close(w, at);

    // ctts：只有存在合成偏移（B 帧）时才写；负偏移需要 version 1
    if t.prog_samples.iter().any(|s| s.cts != 0) {
        let signed = t.prog_samples.iter().any(|s| s.cts < 0);
        let at = full_box_open(w, b"ctts", if signed { 1 } else { 0 }, 0);
        let mut runs: Vec<(u32, i32)> = Vec::new();
        for s in &t.prog_samples {
            match runs.last_mut() {
                Some((n, c)) if *c == s.cts => *n += 1,
                _ => runs.push((1, s.cts)),
            }
        }
        w.u32_be(runs.len() as u32);
        for (n, c) in runs {
            w.u32_be(n);
            w.u32_be(c as u32);
        }
        box_close(w, at);
    }

    let chunks = t.prog_samples.len() as u32;
    // stsc：1 chunk = 1 sample
    let at = full_box_open(w, b"stsc", 0, 0);
    w.u32_be(if chunks > 0 { 1 } else { 0 });
    if chunks > 0 {
        w.u32_be(1); // first_chunk
        w.u32_be(1); // samples_per_chunk
        w.u32_be(1); // sample_description_index
    }
    box_close(w, at);

    // stsz
    let at = full_box_open(w, b"stsz", 0, 0);
    w.u32_be(0); // sample_size = 0 → 逐条给
    w.u32_be(chunks);
    for s in &t.prog_samples {
        w.u32_be(s.size);
    }
    box_close(w, at);

    // stco / co64：绝对文件偏移
    let at = full_box_open(w, if co64 { b"co64" } else { b"stco" }, 0, 0);
    w.u32_be(chunks);
    for s in &t.prog_samples {
        let off = chunk_base + s.offset;
        if co64 {
            w.u64_be(off);
        } else {
            w.u32_be(off as u32);
        }
    }
    box_close(w, at);

    // stss：视频轨的关键帧表
    if t.is_video() && t.prog_samples.iter().any(|s| !s.keyframe) {
        let keys: Vec<u32> = t
            .prog_samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.keyframe)
            .map(|(i, _)| (i + 1) as u32)
            .collect();
        let at = full_box_open(w, b"stss", 0, 0);
        w.u32_be(keys.len() as u32);
        for k in keys {
            w.u32_be(k);
        }
        box_close(w, at);
    }
}

/// `mdat` 头长度：载荷超过 4 GiB 时用 64 位长度（size=1 + largesize）。
fn mdat_header_len(payload: u64) -> u64 {
    if payload + 8 <= u32::MAX as u64 { 8 } else { 16 }
}

fn write_mdat_header(w: &mut ByteWriter, payload: u64) {
    if payload + 8 <= u32::MAX as u64 {
        w.u32_be((payload + 8) as u32);
        w.bytes(b"mdat");
    } else {
        w.u32_be(1);
        w.bytes(b"mdat");
        w.u64_be(payload + 16);
    }
}

fn write_hdlr(w: &mut ByteWriter, t: &EsTrack) {
    let at = full_box_open(w, b"hdlr", 0, 0);
    w.u32_be(0); // pre_defined
    w.bytes(match t.track.kind {
        MediaKind::Video => b"vide",
        MediaKind::Audio => b"soun",
        MediaKind::Subtitle => b"sbtl",
        MediaKind::Other => b"meta",
    });
    for _ in 0..3 {
        w.u32_be(0); // reserved
    }
    // name：以 0 结尾的字符串（要含结尾的 0）
    let name = b"ZuvRust";
    w.bytes(name);
    w.u8(0);
    box_close(w, at);
}

/// `stsd`：采样描述。这里决定了"用什么解码器解、参数集长什么样"。
fn write_stsd(w: &mut ByteWriter, t: &EsTrack) -> Result<()> {
    let stsd_at = full_box_open(w, b"stsd", 0, 0);
    w.u32_be(1); // entry_count
    match t.track.kind {
        MediaKind::Video => write_visual_entry(w, t)?,
        MediaKind::Audio => write_audio_entry(w, t)?,
        MediaKind::Subtitle => write_subtitle_entry(w, t)?,
        _ => {
            return Err(MediaError::Unsupported(format!(
                "轨道 {} 的类型（{:?}）暂时不能写进 fMP4",
                t.track.id, t.track.kind
            )))
        }
    }
    box_close(w, stsd_at);
    Ok(())
}

/// 字幕采样条目（`tx3g` = 3GPP timed text / mov_text）。
///
/// 只写默认样式（白字黑底、底部居中）：MP4 的 timed text 没有 ASS 的排版能力，
/// 弹幕的文字内容与时间轴保住了，滚动/颜色等样式由播放器按默认样式显示。
fn write_subtitle_entry(w: &mut ByteWriter, t: &EsTrack) -> Result<()> {
    if !matches!(t.track.codec, CodecId::MOVTEXT | CodecId::ASS | CodecId::SUBRIP) {
        return Err(MediaError::Unsupported(format!(
            "{} 暂时不能写进 fMP4 的字幕轨",
            t.track.codec.name()
        )));
    }
    let entry_at = box_open(w, b"tx3g");
    w.bytes(&[0u8; 6]); // reserved
    w.u16_be(1); // data_reference_index
    w.u32_be(0); // displayFlags
    w.u8(0); // horizontal-justification
    w.u8(0); // vertical-justification
    w.bytes(&[0, 0, 0, 0]); // background-color
    w.u16_be(0); // default-text-box top
    w.u16_be(0); // left
    w.u16_be(0); // bottom
    w.u16_be(0); // right
    w.u16_be(0); // style startChar
    w.u16_be(0); // style endChar
    w.u16_be(1); // style font-ID
    w.u8(0); // style face-style-flags
    w.u8(18); // style font-size
    w.bytes(&[0xFF, 0xFF, 0xFF, 0xFF]); // style text-color (RGBA)
    // font-table: 一项 Arial
    w.u16_be(1); // entry-count
    w.u16_be(1); // font-ID
    w.u8(5); // font-name-length
    w.bytes(b"Arial");
    box_close(w, entry_at);
    Ok(())
}

fn write_visual_entry(w: &mut ByteWriter, t: &EsTrack) -> Result<()> {
    let (format, extra_kind): (&[u8; 4], &[u8; 4]) = match &t.track.codec {
        CodecId::H264 => (b"avc1", b"avcC"),
        CodecId::H265 => (b"hvc1", b"hvcC"),
        // AV1（B 站等站点已经在用的编码）：采样条目是 `av01`，
        // 配置盒是 `av1C`（4 字节头 + sequence header OBU 的载荷）
        CodecId::Av1 => (b"av01", b"av1C"),
        // VP9：采样条目是 `vp09`，配置盒是 `vpcC`（FullBox，version 1）
        CodecId::Vp9 => (b"vp09", b"vpcC"),
        other => {
            return Err(MediaError::Unsupported(format!(
                "{} 暂时不能写进 fMP4 的视频轨",
                other.name()
            )))
        }
    };
    let entry_at = box_open(w, format);
    w.bytes(&[0u8; 6]); // reserved
    w.u16_be(1); // data_reference_index
    w.u16_be(0); // pre_defined
    w.u16_be(0); // reserved
    for _ in 0..3 {
        w.u32_be(0); // pre_defined
    }
    w.u16_be(t.track.width.min(0xFFFF) as u16);
    w.u16_be(t.track.height.min(0xFFFF) as u16);
    w.u32_be(0x0048_0000); // horizresolution 72dpi
    w.u32_be(0x0048_0000); // vertresolution
    w.u32_be(0); // reserved
    w.u16_be(1); // frame_count
    let mut name = [0u8; 32];
    let src = b"ZuvRust";
    name[..src.len()].copy_from_slice(src);
    name[0] = src.len() as u8; // 长度前缀
    w.bytes(&name);
    w.u16_be(0x0018); // depth = 24
    w.u16_be(0xFFFF); // pre_defined
    // avcC / hvcC / av1C / vpcC：
    //   · H.264/H.265 的 extradata 可能是 Annex-B 参数集，由 convert 转成配置盒载荷；
    //   · AV1 的 extradata **就是** av1C 的载荷本身（解封装给什么就写什么，
    //     它没有任何"另一种形态"可转）；
    //   · VP9 同理：`vpcC` 描述的是 profile / 位深 / 色彩三要素，与采样排列无关，
    //     从哪里读到的就写回哪里。
    let payload = if matches!(t.track.codec, CodecId::Av1 | CodecId::Vp9) {
        let who = if matches!(t.track.codec, CodecId::Av1) { "av1C" } else { "vpcC" };
        if t.track.extradata.is_empty() {
            return Err(MediaError::Bitstream(format!(
                "{} 轨 {} 缺少 {who} 配置（extradata 为空），写出来的画面解不了",
                t.track.codec.name(),
                t.track.id
            )));
        }
        if matches!(t.track.codec, CodecId::Vp9) {
            // vpcC 是定长结构（+ 可选的初始化数据）：version 0 是 9 字节，
            // version 1 是 11 字节（多一个 `codecInitializationDataSize`）。
            // 长度不够说明配置盒本身是坏的 —— 报错，别写一个解不了的文件。
            let vpc = &t.track.extradata;
            let min = match vpc[0] {
                0 => 9usize,
                1 => 11,
                other => {
                    return Err(MediaError::Unsupported(format!(
                        "VP9 轨 {} 的 vpcC 版本 {other} 不认识（本引擎认 0 与 1）",
                        t.track.id
                    )))
                }
            };
            if vpc.len() < min {
                return Err(MediaError::Bitstream(format!(
                    "VP9 轨 {} 的 vpcC 只有 {} 字节（版本 {} 至少要 {min} 字节），配置不完整",
                    t.track.id,
                    vpc.len(),
                    vpc[0]
                )));
            }
            // version 1 还声明了一段初始化数据：它的长度必须真的落在盒子里
            if vpc[0] == 1 {
                let n = u16::from_be_bytes([vpc[9], vpc[10]]) as usize;
                if vpc.len() < min + n {
                    return Err(MediaError::Bitstream(format!(
                        "VP9 轨 {} 的 vpcC 声明了 {n} 字节初始化数据，但盒子里只剩 {} 字节",
                        t.track.id,
                        vpc.len() - min
                    )));
                }
            }
        }
        t.track.extradata.clone()
    } else {
        convert::extradata_to_avcc(&t.track.codec, &t.track.extradata, t.nal_len)?
    };
    let sub_at = box_open(w, extra_kind);
    w.bytes(&payload);
    box_close(w, sub_at);
    box_close(w, entry_at);
    Ok(())
}

/// 音频采样条目：AAC / MP3（`mp4a` + `esds`）、FLAC（`fLaC` + `dfLa`）、
/// Opus（`Opus` + `dOps`）与 AC-3（`ac-3` + `dac3`）。
///
/// 为什么 FLAC 也得支持：B 站的"Hi-Res 无损音质"就是 FLAC 装在 fMP4 里。
/// 它与 AAC 的差别**只在配置盒** —— 采样数据都是"裸帧"，合并时原样搬、不重编码。
/// Opus 同理（`.opus` 与 fMP4 里的 Opus 包是同一串字节），它多两条自己的规矩：
///
/// - **时基必须是 48 kHz**：fMP4 里 Opus 的采样时长就是 48 kHz 刻度，输入轨时基
///   不是 48000 时 `duration` 会被按别的单位解释，时间轴整体漂；
/// - **配置盒是 `dOps` 而不是 `OpusHead`**：两者只差魔数与字节序，转换在
///   [`me_container::opus_config`]（引擎内部统一用 `OpusHead` 形态）。
///
/// **MP3 与 AAC 共用 `mp4a` 采样条目**，靠 `esds` 里的 objectTypeIndication 区分
/// （0x40 = MPEG-4 Audio、0x6B = MPEG-1 Audio）。MP3 **没有解码配置**
/// （参数都在每帧的帧头里），所以它的 esds 里不带 DecoderSpecificInfo ——
/// 这也是它与 AAC 在写侧唯一的实质差别。读侧（`me-container/src/mp4.rs`）本来
/// 就按 OTI 把 `mp4a` 分成 AAC/MP3/AC-3，写侧补齐后两边才对称。
///
/// **AC-3 的配置盒是 `dac3`**：TS 与裸流里没有它，参数只能从 syncframe 头里读
/// （见 [`me_container::ac3`]）；`mux` 层在写 moov 之前会把缺的补进 extradata。
fn write_audio_entry(w: &mut ByteWriter, t: &EsTrack) -> Result<()> {
    let entry_kind: &[u8; 4] = match &t.track.codec {
        CodecId::Aac | CodecId::Mp3 => b"mp4a",
        CodecId::Flac => b"fLaC",
        CodecId::Opus => b"Opus",
        CodecId::Ac3 => b"ac-3",
        other => {
            return Err(MediaError::Unsupported(format!(
                "{} 暂时不能写进 fMP4 的音频轨（目前支持 AAC / MP3 / FLAC / Opus / AC-3）",
                other.name()
            )))
        }
    };
    // MP3 没有解码配置：它的采样率/声道都在每一帧的帧头里，extradata 为空是**正常**的
    let needs_config = !matches!(t.track.codec, CodecId::Mp3);
    if needs_config && t.track.extradata.is_empty() {
        // 说清缺的是哪样东西：AAC 缺的是 AudioSpecificConfig、FLAC 缺的是 STREAMINFO
        let what = match &t.track.codec {
            CodecId::Aac => "AudioSpecificConfig",
            CodecId::Flac => "STREAMINFO（dfLa）",
            CodecId::Opus => "OpusHead（dOps 的来源）",
            CodecId::Ac3 => "dac3（应当由 mux 层从第一帧的 syncframe 里补出来）",
            _ => "解码配置",
        };
        return Err(MediaError::Bitstream(format!(
            "{} 轨 {} 缺少 {what}（extradata 为空），写出来解不了",
            t.track.codec.name(),
            t.track.id
        )));
    }
    // Opus 的配置盒要先解析出来：声道数**以它为准**（`AudioSampleEntry` 里那个
    // channelcount 在真实文件里时常与码流不一致），时基也要在这里就查掉。
    let opus_cfg = if matches!(t.track.codec, CodecId::Opus) {
        let cfg = me_container::opus_config::OpusConfig::parse_head(&t.track.extradata)
            .map_err(|e| {
                MediaError::Bitstream(format!(
                    "Opus 轨 {} 的 extradata 不是可用的 OpusHead：{e}",
                    t.track.id
                ))
            })?;
        if t.timescale != me_container::opus_config::OPUS_RATE {
            return Err(MediaError::Unsupported(format!(
                "Opus 轨 {} 的时基是 {}，但 fMP4 里 Opus 的采样时长必须是 48 kHz 刻度（48000）",
                t.track.id, t.timescale
            )));
        }
        Some(cfg)
    } else {
        None
    };

    let entry_at = box_open(w, entry_kind);
    w.bytes(&[0u8; 6]); // reserved
    w.u16_be(1); // data_reference_index
    w.u32_be(0); // reserved
    w.u32_be(0); // reserved
    let channels = opus_cfg.as_ref().map(|c| c.channels as u16).unwrap_or(t.track.channels);
    w.u16_be(channels.max(1));
    w.u16_be(16); // sample_size
    w.u16_be(0); // pre_defined
    w.u16_be(0); // reserved
    // 采样率是 16.16 定点，但**整数部分只有 16 位**：Hi-Res 的 96k / 192k 左移 16 位
    // 会直接溢出 u32，写出一个荒唐的采样率。装不下时写 0（语义是"看解码配置"），
    // 真实采样率在 esds / dfLa 里，解码器认那个。
    // Opus 例外：它的**解码采样率按定义恒为 48 kHz**（`OpusHead`/`dOps` 里那个
    // "输入采样率"只是编码前的元数据），所以这里直接写规范值，不看来源轨字段。
    let rate =
        if opus_cfg.is_some() { me_container::opus_config::OPUS_RATE } else { t.track.sample_rate };
    w.u32_be(if rate > 0xFFFF { 0 } else { rate << 16 });

    match &t.track.codec {
        // 同为 `mp4a`，靠 objectTypeIndication 区分：0x40 = MPEG-4 Audio、
        // 0x6B = MPEG-1 Audio（MP3）。MP3 不带 DecoderSpecificInfo。
        CodecId::Aac => write_esds(w, &t.track.extradata, 0x40)?,
        CodecId::Mp3 => write_esds(w, &[], 0x6B)?,
        CodecId::Flac => {
            // `dfLa` 是 FullBox，而解封装交给我们的 extradata **已经是它的载荷**
            // （含 version + flags）—— 所以这里用普通 `box_open`，不能再套一层 FullBox 头，
            // 否则版本字段会被写两遍（解析器读到的 STREAMINFO 就错位了）。
            let at = box_open(w, b"dfLa");
            w.bytes(&t.track.extradata);
            box_close(w, at);
        }
        CodecId::Opus => {
            // `dOps` 与 `dfLa` 一样是"载荷自带全部内容"的盒子。注意它**不是 FullBox**：
            // 第 0 字节就是规范里的 `Version`（值 0）。当成 FullBox 写会让后面每个字段
            // 整体错位 4 字节 —— 而错位后读出来的采样率/声道数都还是"像样的数"，
            // 属于那种"文件能生成、播放器解不了"的错误。
            let cfg = opus_cfg.as_ref().expect("上面已经解析过 Opus 的配置盒");
            let at = box_open(w, b"dOps");
            w.bytes(&cfg.to_dops());
            box_close(w, at);
        }
        CodecId::Ac3 => {
            // `dac3` 是定长 3 字节：长度不对说明 mux 层补进来的不是 dac3 载荷，
            // 直接拒绝 —— 写一个字段错位的配置盒出去，症状是"能生成但解不了"。
            if t.track.extradata.len() != 3 {
                return Err(MediaError::Bitstream(format!(
                    "AC-3 轨 {} 的 dac3 载荷应当是 3 字节，实际 {}",
                    t.track.id,
                    t.track.extradata.len()
                )));
            }
            let at = box_open(w, b"dac3");
            w.bytes(&t.track.extradata);
            box_close(w, at);
        }
        _ => unreachable!("上面已经拦过不支持的编码"),
    }
    box_close(w, entry_at);
    Ok(())
}

/// `esds`：把解码配置放进 DecoderSpecificInfo。
///
/// `object_type` 是 `objectTypeIndication`：0x40 = MPEG-4 Audio（AAC）、
/// 0x6B = MPEG-1 Audio（MP3）。MP3 的参数都在帧头里，`config` 传空时
/// **整个 DecoderSpecificInfo 都不写**（写一个长度 0 的 DSI 虽然合法，
/// 但会让一部分老播放器在解析描述符链时提前收尾）。
fn write_esds(w: &mut ByteWriter, asc: &[u8], object_type: u8) -> Result<()> {
    let esds_at = full_box_open(w, b"esds", 0, 0);
    // 描述符长度是**变长编码**（1~4 字节，最高位表示续接），所以先把内层拼进
    // Vec 里、拿到长度再写外层 —— 写死一字节在描述符稍大时就溢出
    let mut dsi = Vec::new();
    if !asc.is_empty() {
        dsi.push(0x05); // DecoderSpecificInfo
        write_desc_len(&mut dsi, asc.len());
        dsi.extend_from_slice(asc);
    }

    let mut dc = Vec::new();
    dc.push(0x04); // DecoderConfigDescriptor
    write_desc_len(&mut dc, 13 + dsi.len());
    dc.push(object_type); // objectTypeIndication
    dc.push(0x15); // streamType = audio
    dc.extend_from_slice(&[0, 0, 0]); // bufferSizeDB
    dc.extend_from_slice(&0u32.to_be_bytes()); // maxBitrate
    dc.extend_from_slice(&0u32.to_be_bytes()); // avgBitrate
    dc.extend_from_slice(&dsi);

    let mut es = Vec::new();
    es.extend_from_slice(&0u16.to_be_bytes()); // ES_ID
    es.push(0); // flags
    es.extend_from_slice(&dc);

    let mut payload = Vec::new();
    payload.push(0x03); // ES_Descriptor
    write_desc_len(&mut payload, es.len());
    payload.extend_from_slice(&es);
    w.bytes(&payload);
    box_close(w, esds_at);
    Ok(())
}

/// 描述符长度：1~4 字节变长编码（最高位表示"后面还有"）。
fn write_desc_len(out: &mut Vec<u8>, len: usize) {
    let mut bytes = [0u8; 4];
    let mut n = 0usize;
    let mut v = len;
    loop {
        bytes[n] = (v & 0x7F) as u8;
        n += 1;
        v >>= 7;
        if v == 0 || n == 4 {
            break;
        }
    }
    for i in (0..n).rev() {
        let more = if i == 0 { 0 } else { 0x80 };
        out.push(bytes[i] | more);
    }
}

// ---------------------------------------------------------------------------
// moof
// ---------------------------------------------------------------------------

/// 采样标志：`sample_is_non_sync_sample` 是 bit 16。
fn sample_flags(keyframe: bool, is_video: bool) -> u32 {
    if !is_video {
        return 0x0200_0000; // 音频每条都能独立解码
    }
    if keyframe {
        0x0200_0000 // depends_on = 2（不依赖别人）、non_sync = 0
    } else {
        0x0101_0000 // depends_on = 1 + non_sync = 1
    }
}
/// 拼 `moof`。`data_offset_of(i)` 给出第 i 条轨道的 `trun.data_offset`。
/// `tfhd` 的 `default-base-is-moof` 标志（采样数据以 moof 起点为基准）。
const TFHD_DEFAULT_BASE_IS_MOOF: u32 = 0x02_0000;

fn build_moof<F: Fn(usize) -> i64>(tracks: &[EsTrack], seq: u32, data_offset_of: F) -> Vec<u8> {
    let mut w = ByteWriter::with_capacity(1024);
    let moof_at = box_open(&mut w, b"moof");
    let mfhd_at = full_box_open(&mut w, b"mfhd", 0, 0);
    w.u32_be(seq);
    box_close(&mut w, mfhd_at);

    for (i, t) in tracks.iter().enumerate() {
        if t.samples.is_empty() {
            continue;
        }
        let traf_at = box_open(&mut w, b"traf");
        // tfhd：track_ID + default-base-is-moof
        //（声明"采样数据的基准是这个 moof 的起点"，与 trun 里的偏移配套）
        let tfhd_at = full_box_open(&mut w, b"tfhd", 0, TFHD_DEFAULT_BASE_IS_MOOF);
        w.u32_be((i + 1) as u32);
        box_close(&mut w, tfhd_at);
        // tfdt：这个分片从媒体的哪一刻开始（跨分片必须连续）。
        // 超过 32 位时用 version 1（64 位 baseMediaDecodeTime），否则会回绕成
        // 一个很小的时间戳，播放器在长片/高时基（如 1e9）后段直接跳回开头。
        let frag_start = t.frag_start_dts.unwrap_or(0).max(0) as u64;
        let tfdt_version = if frag_start > u32::MAX as u64 { 1 } else { 0 };
        let tfdt_at = full_box_open(&mut w, b"tfdt", tfdt_version, 0);
        if tfdt_version == 1 {
            w.u64_be(frag_start);
        } else {
            w.u32_be(frag_start as u32);
        }
        box_close(&mut w, tfdt_at);
        // trun：逐条写时长/大小/标志/合成偏移。
        // 合成偏移的有符号性由 trun version 决定：version 0 是无符号、version 1
        // 是有符号。B 帧重排时 cts 常为负；旧实现固定写 version 0 并把负数
        // 强转成 u32（0xFFFF_xxxx），符合规范的解析器会读成四十多亿刻度，
        // 时间轴整段错乱。这里按是否出现负偏移选择 version。
        let signed_cts = t.samples.iter().any(|s| s.cts < 0);
        let trun_at = full_box_open(
            &mut w,
            b"trun",
            if signed_cts { 1 } else { 0 },
            0x0001 | 0x0100 | 0x0200 | 0x0400 | 0x0800,
        );
        w.u32_be(t.samples.len() as u32);
        w.u32_be(data_offset_of(i) as u32);
        for s in &t.samples {
            w.u32_be(s.duration);
            w.u32_be(s.data.len() as u32);
            w.u32_be(sample_flags(s.keyframe, t.is_video()));
            w.u32_be(s.cts as u32);
        }
        box_close(&mut w, trun_at);
        box_close(&mut w, traf_at);
    }
    box_close(&mut w, moof_at);
    w.into_vec()
}

/// 剥掉 ADTS 头（fMP4 里的 AAC 是裸帧）。
pub(crate) fn strip_adts(data: &[u8]) -> Vec<u8> {
    if data.len() >= 7 && data[0] == 0xFF && (data[1] & 0xF0) == 0xF0 {
        let header_len = if data[1] & 0x01 == 1 { 7 } else { 9 };
        if data.len() > header_len {
            return data[header_len..].to_vec();
        }
    }
    data.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use me_container::Mp4Demuxer;
    use me_core::{Cursor, ReadAt};
    use std::collections::HashMap;
    use std::sync::Arc;

    fn sps() -> Vec<u8> {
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

    fn video_track() -> Track {
        let mut t = Track::new(1, MediaKind::Video, CodecId::H264, Timebase::new(30_000));
        t.width = 1920;
        t.height = 1080;
        let mut ed = vec![0, 0, 0, 1];
        ed.extend_from_slice(&sps());
        ed.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xCE, 0x3C, 0x80]);
        t.extradata = ed;
        t
    }

    fn audio_track() -> Track {
        let mut t = Track::new(2, MediaKind::Audio, CodecId::Aac, Timebase::new(44_100));
        t.sample_rate = 44_100;
        t.channels = 2;
        t.language = Some("eng".into());
        t.extradata = vec![0x12, 0x10];
        t
    }

    fn video_packet(dts: i64, keyframe: bool) -> Packet {
        let mut v = vec![0u8, 0, 0, 1];
        v.push(if keyframe { 0x65 } else { 0x41 });
        v.extend_from_slice(&[0x11, 0x22, 0x33]);
        let mut p = Packet::new(1, dts, dts, 1000, v);
        p.keyframe = keyframe;
        p
    }

    fn audio_packet(dts: i64) -> Packet {
        // 裸 AAC（4 字节）
        Packet::new(2, dts, dts, 1024, vec![0x21, 0x10, 0x05, 0x55])
    }

    fn mux_av(fragments: usize) -> Vec<u8> {
        let mut m = Mp4Muxer::new();
        m.set_fragment_duration_us(1_000_000); // 1 秒一片
        m.set_tracks(&[video_track(), audio_track()]).unwrap();
        for f in 0..fragments {
            for i in 0..30 {
                let dts = (f * 30 + i) as i64 * 1000;
                m.write_packet(&video_packet(dts, i == 0)).unwrap();
            }
            for i in 0..43 {
                let dts = (f * 43 + i) as i64 * 1024;
                m.write_packet(&audio_packet(dts)).unwrap();
            }
        }
        m.finish().unwrap()
    }

    #[test]
    fn roundtrip_through_our_own_demuxer() {
        let data = mux_av(3);
        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let d = Mp4Demuxer::new(src, "mem").unwrap();
        assert!(d.is_fragmented(), "产出必须是分片形态");
        let info = d.info();
        assert_eq!(info.tracks.len(), 2);
        let v = info.video().expect("要有视频轨");
        assert_eq!(v.codec, CodecId::H264);
        assert_eq!((v.width, v.height), (1920, 1080));
        assert_eq!(v.timebase.ticks_per_second, 30_000);
        let a = info.audio().expect("要有音频轨");
        assert_eq!(a.codec, CodecId::Aac);
        assert_eq!(a.sample_rate, 44_100);
        assert_eq!(a.channels, 2);
        assert_eq!(a.language.as_deref(), Some("eng"));
    }

    #[test]
    fn samples_roundtrip_with_continuous_timestamps() {
        let data = mux_av(3);
        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let mut d = Mp4Demuxer::new(src, "mem").unwrap();
        let mut video_dts = Vec::new();
        let mut audio_dts = Vec::new();
        let mut video_data = Vec::new();
        while let Some(p) = d.next_packet().unwrap() {
            if p.track_id == 1 {
                video_dts.push(p.dts);
                video_data.push(p.data.clone());
                assert!(p.keyframe == (p.dts % 30_000 == 0), "关键帧标志必须还原");
            } else {
                audio_dts.push(p.dts);
            }
        }
        assert_eq!(video_dts.len(), 90);
        assert_eq!(audio_dts.len(), 129);
        // 视频 dts 必须是 0,1000,2000,...（跨分片连续，tfdt 没写错）
        for (i, d) in video_dts.iter().enumerate() {
            assert_eq!(*d, i as i64 * 1000, "第 {i} 条视频采样的 dts 不对（tfdt 跨分片断了？）");
        }
        for (i, d) in audio_dts.iter().enumerate() {
            assert_eq!(*d, i as i64 * 1024, "第 {i} 条音频采样的 dts 不对");
        }
        // 视频读回来必须是 Annex-B，且与原 NAL 一致
        assert_eq!(&video_data[0][..4], &[0, 0, 0, 1]);
        assert_eq!(video_data[0][4], 0x65);
        assert_eq!(video_data[1][4], 0x41);
    }

    /// 走一遍顶层 box 列表，把每个 `sidx` 与它后面那一对 `moof + mdat` 对起来。
    ///
    /// 返回 `(referenced_size, timescale, ept, duration, sap, reference_id)` 五元组
    /// （按出现顺序），并断言 `referenced_size` 正好等于 `moof + mdat` 的字节数。
    #[allow(clippy::type_complexity)]
    fn walk_sidx(data: &[u8]) -> Vec<(u32, u32, u32, u32, u32, u32)> {
        let mut out = Vec::new();
        let mut off = 0usize;
        while off + 8 <= data.len() {
            let size = u32::from_be_bytes(data[off..off + 4].try_into().unwrap()) as usize;
            assert!(size >= 8 && off + size <= data.len(), "box 尺寸不合法（{size}）");
            let kind = &data[off + 4..off + 8];
            if kind == b"sidx" {
                let body = &data[off + 8..off + size];
                assert_eq!(body[0], 0, "这条用例的时基不该触发 v1");
                let reference_id = u32::from_be_bytes(body[4..8].try_into().unwrap());
                let timescale = u32::from_be_bytes(body[8..12].try_into().unwrap());
                let ept = u32::from_be_bytes(body[12..16].try_into().unwrap());
                let first_offset = u32::from_be_bytes(body[16..20].try_into().unwrap());
                let count = u16::from_be_bytes(body[22..24].try_into().unwrap());
                assert_eq!(first_offset, 0, "引用数据紧跟 sidx");
                assert_eq!(count, 1, "一个分片一条引用");
                let referenced =
                    u32::from_be_bytes(body[24..28].try_into().unwrap()) & 0x7fff_ffff;
                let dur = u32::from_be_bytes(body[28..32].try_into().unwrap());
                let sap = u32::from_be_bytes(body[32..36].try_into().unwrap());
                // 紧跟其后的 moof + mdat
                let moof_at = off + size;
                assert_eq!(&data[moof_at + 4..moof_at + 8], b"moof", "sidx 后面必须是 moof");
                let moof_size =
                    u32::from_be_bytes(data[moof_at..moof_at + 4].try_into().unwrap()) as usize;
                let mdat_at = moof_at + moof_size;
                assert_eq!(&data[mdat_at + 4..mdat_at + 8], b"mdat", "moof 后面必须是 mdat");
                let mdat_size =
                    u32::from_be_bytes(data[mdat_at..mdat_at + 4].try_into().unwrap()) as usize;
                assert_eq!(
                    referenced as usize,
                    moof_size + mdat_size,
                    "referenced_size 必须覆盖整个分片（moof + mdat）"
                );
                out.push((referenced, timescale, ept, dur, sap, reference_id));
                off = mdat_at + mdat_size;
                continue;
            }
            off += size;
        }
        out
    }

    #[test]
    fn every_fragment_carries_a_sidx() {
        let data = mux_av(3);
        let idx = walk_sidx(&data);
        // ⚠️ 4 个分片而不是 3：`mux_av` 每片先写 30 帧视频、再写 43 包音频，
        // 第三片在最后那批音频**之前**就按视频跨度落盘了 ⇒ 末尾剩下一片纯音频
        // （它反过来验证了"参考轨要挑本片里第一条有采样的轨"这条）。
        assert_eq!(idx.len(), 4, "3 个视频分片 + 1 个音频尾片");
        for (i, &(_, timescale, ept, dur, sap, reference_id)) in idx.iter().take(3).enumerate() {
            assert_eq!(reference_id, 1, "引用的是第一条轨（视频）");
            assert_eq!(timescale, 30_000, "用参考轨的时基");
            assert_eq!(ept, i as u32 * 30_000, "第 {i} 片的呈现起点");
            assert_eq!(dur, 30_000, "第 {i} 片的时长 = 30 帧 × 1000 刻度");
            // `mux_av` 里每一片的第一条视频采样都是关键帧
            assert_eq!(sap, 0x9000_0000, "第 {i} 片从关键帧起 ⇒ starts_with_SAP");
        }
        // 尾片只有音频：引用必须切到音频轨，时长按音频跨度算
        let (_, timescale, ept, dur, sap, reference_id) = idx[3];
        assert_eq!(reference_id, 2, "纯音频片引用音频轨");
        assert_eq!(timescale, 44_100);
        assert_eq!(ept, 2 * 43 * 1024, "第三批音频的第一条 dts");
        assert_eq!(dur, 43 * 1024, "43 包 × 1024 刻度");
        assert_eq!(sap, 0, "音频包不是关键帧 ⇒ 不能写 SAP");
    }

    /// 分片不是从关键帧切的时候，`sidx` 必须**如实报** `starts_with_SAP = 0`
    /// （否则播放器 seek 到这一段直接解码会出花屏）。
    #[test]
    fn sidx_reports_sap_honestly_when_a_fragment_starts_mid_gop() {
        let mut m = Mp4Muxer::new();
        m.set_fragment_duration_us(1_000_000);
        // 只留视频轨：分片边界就只由视频跨度决定，数得清
        m.set_tracks(&[video_track()]).unwrap();
        for i in 0..60 {
            // 只有第 0 条是关键帧 ⇒ 第 2 片从"P 帧"起
            m.write_packet(&video_packet(i as i64 * 1000, i == 0)).unwrap();
        }
        let idx = walk_sidx(&m.finish().unwrap());
        assert_eq!(idx.len(), 2, "60 帧 = 2 片");
        assert_eq!(idx[0].4, 0x9000_0000, "第一片从关键帧起");
        assert_eq!(idx[1].4, 0, "第二片从 P 帧起 ⇒ 不能写 SAP");
    }

    #[test]
    fn fragments_are_split_on_the_target_duration() {
        let data = mux_av(3);
        let mut moofs = 0;
        let mut pos = 0usize;
        while pos + 8 <= data.len() {
            let size = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
            if size < 8 || pos + size > data.len() {
                break;
            }
            if &data[pos + 4..pos + 8] == b"moof" {
                moofs += 1;
            }
            pos += size;
        }
        assert!(moofs >= 3, "1 秒一片 + 3 秒素材应该至少有 3 个分片，实际 {moofs}");
    }

    #[test]
    fn timeline_base_is_per_track_not_shared_ticks() {
        // 两条轨时基不同（视频 15360、音频 44100），且都**不从 0 开始**。
        // 基准必须按微秒存再换算回各轨刻度：直接拿"第一条采样的 dts"
        // 去减另一条轨的 dts 等于在减两个不同单位，会让音视频错开一段。
        let mut v = video_track();
        v.timebase = Timebase::new(15_360); // 0.1s = 1536 刻度
        let mut a = audio_track();
        a.timebase = Timebase::new(44_100); // 0.1s = 4410 刻度

        let mut m = Mp4Muxer::new();
        m.set_tracks(&[v, a]).unwrap();
        for i in 0..4 {
            let dts = 1536 + i * 512;
            let mut p = video_packet(dts, i == 0);
            p.pts = dts;
            p.dts = dts;
            m.write_packet(&p).unwrap();

            let adts = 4410 + i as i64 * 1024;
            m.write_packet(&Packet::new(2, adts, adts, 1024, vec![0x21, 0x10, 0x05, 0x55]))
                .unwrap();
        }
        let data = m.finish().unwrap();

        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let mut d = Mp4Demuxer::new(src, "mem").unwrap();
        let mut first: HashMap<u32, i64> = HashMap::new();
        while let Some(p) = d.next_packet().unwrap() {
            first.entry(p.track_id).or_insert(p.dts);
        }
        assert_eq!(first.get(&1).copied(), Some(0), "视频第一条要从 0 开始（按微秒定的基准）");
        assert_eq!(first.get(&2).copied(), Some(0), "音频第一条也要从 0 开始");
    }

    #[test]
    fn explicit_timeline_base_keeps_absolute_positions() {
        // `--timeline` 的用途：seek 到 300 秒后播放器要能显示真实位置。
        // 这里用 5 秒做同样的验证：片段的时间戳应当保留"媒体真实时刻"。
        let mut m = Mp4Muxer::new();
        m.set_tracks(&[video_track()]).unwrap();
        m.set_timeline_base_us(0); // = 绝对值模式（把 5s 处的 5s 原样保留）
        for i in 0..3 {
            let dts = 150_000 + i * 1000; // 5.000s 起，30fps
            let mut p = video_packet(dts, i == 0);
            p.pts = dts;
            p.dts = dts;
            m.write_packet(&p).unwrap();
        }
        let data = m.finish().unwrap();

        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let mut d = Mp4Demuxer::new(src, "mem").unwrap();
        let p = d.next_packet().unwrap().unwrap();
        // 30000 时基下 5 秒 = 150000 刻度
        assert_eq!(p.dts, 150_000, "显式基准 0 = 保留绝对时间戳");
    }

    #[test]
    fn audio_adts_is_stripped_to_raw_frames() {
        let mut m = Mp4Muxer::new();
        m.set_tracks(&[audio_track()]).unwrap();
        // 造一个带 ADTS 头的帧
        let mut frame = vec![0xFFu8, 0xF1, 0x50, 0x80, 0x01, 0xBF, 0xFC];
        frame.extend_from_slice(&[0x21, 0x10, 0x05, 0x55]);
        m.write_packet(&Packet::new(2, 0, 0, 1024, frame)).unwrap();
        let data = m.finish().unwrap();

        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let mut d = Mp4Demuxer::new(src, "mem").unwrap();
        let p = d.next_packet().unwrap().unwrap();
        assert_eq!(p.data, vec![0x21, 0x10, 0x05, 0x55], "fMP4 里必须是裸 AAC 帧");
    }

    #[test]
    fn esds_lengths_use_variable_encoding() {
        // 描述符长度 > 127 时必须是多字节变长编码，写死一字节会溢出
        let mut m = Mp4Muxer::new();
        let mut a = audio_track();
        let mut asc = vec![0x12u8, 0x10];
        asc.extend(std::iter::repeat(0xAA).take(200)); // 202 字节 → 需要 2 字节长度
        a.extradata = asc;
        m.set_tracks(&[a]).unwrap();
        let data = m.finish().unwrap();
        let pos = data.windows(4).position(|w| w == b"esds").expect("要有 esds");
        let body = pos + 4; // 跳过 box 头
        assert_eq!(data[body + 4], 0x03, "第一个描述符必须是 ES_Descriptor");
        // 长度字段（可能多字节）解析出来必须等于后面的实际字节数
        let mut i = body + 5;
        let mut len = 0usize;
        let mut bytes = 0;
        loop {
            let b = data[i];
            i += 1;
            bytes += 1;
            len = (len << 7) | (b & 0x7F) as usize;
            if b & 0x80 == 0 {
                break;
            }
        }
        assert!(bytes >= 2, "202 字节的描述符必须用多字节长度（实际 {bytes} 字节）");
        let box_size = u32::from_be_bytes([data[pos - 4], data[pos - 3], data[pos - 2], data[pos - 1]]) as usize;
        let box_end = pos - 4 + box_size;
        assert_eq!(i + len, box_end, "描述符长度必须与实际字节数一致");
    }

    #[test]
    fn video_must_be_annexb() {
        let mut m = Mp4Muxer::new();
        m.set_tracks(&[video_track()]).unwrap();
        // 长度前缀形态（不是 Annex-B）：必须报错，而不是瞎转
        let bad = Packet::new(1, 0, 0, 1000, vec![0, 0, 0, 3, 0x65, 0x11, 0x22]);
        let e = m.write_packet(&bad);
        assert!(e.is_err());
        assert!(e.unwrap_err().to_string().contains("Annex-B"));
    }

    #[test]
    fn timestamp_going_backwards_is_an_error() {
        let mut m = Mp4Muxer::new();
        m.set_tracks(&[video_track()]).unwrap();
        m.write_packet(&video_packet(1000, true)).unwrap();
        let e = m.write_packet(&video_packet(500, false));
        assert!(e.is_err(), "时间倒流会写出坏的 tfdt，必须报错");
        assert!(e.unwrap_err().to_string().contains("倒流"));
    }

    #[test]
    fn errors_are_explicit_for_unsupported_inputs() {
        let mut m = Mp4Muxer::new();
        assert!(m.set_tracks(&[]).is_err());
        assert!(m.write_packet(&video_packet(0, true)).is_err());

        // 缺少 AudioSpecificConfig 的 AAC 轨：连 moov 都写不出来（写不出可解的 esds），
        // 必须在 set_tracks 就失败 —— 越早失败越不可能产出坏文件
        let mut m2 = Mp4Muxer::new();
        let mut a = audio_track();
        a.extradata.clear();
        let e = m2.set_tracks(&[a]);
        assert!(e.is_err());
        assert!(e.unwrap_err().to_string().contains("AudioSpecificConfig"));
    }

    // ── 渐进式（普通）MP4：issue #14 的产物形态 ─────────────────────────────

    /// 顶层 box 列表（kind + 起点）。
    fn top_level_boxes(data: &[u8]) -> Vec<([u8; 4], usize)> {
        let mut out = Vec::new();
        let mut off = 0usize;
        while off + 8 <= data.len() {
            let size = u32::from_be_bytes(data[off..off + 4].try_into().unwrap()) as usize;
            assert!(size >= 8 && off + size <= data.len(), "box 尺寸不合法（{size}）");
            let mut kind = [0u8; 4];
            kind.copy_from_slice(&data[off + 4..off + 8]);
            out.push((kind, off));
            off += size;
        }
        out
    }

    /// `moov` 里某个表的字节范围（找不到返回 None）。
    fn moov_box<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
        let moov = top_level_boxes(data).into_iter().find(|(k, _)| k == b"moov")?;
        let size = u32::from_be_bytes(data[moov.1..moov.1 + 4].try_into().unwrap()) as usize;
        let body = &data[moov.1 + 8..moov.1 + size];
        body.windows(4)
            .position(|w| w == kind)
            .map(|p| &body[p - 4..])
    }

    fn mux_av_progressive(fragments: usize) -> Vec<u8> {
        let mut m = Mp4Muxer::new();
        m.set_progressive(true).unwrap();
        m.set_tracks(&[video_track(), audio_track()]).unwrap();
        for f in 0..fragments {
            for i in 0..30 {
                let dts = (f * 30 + i) as i64 * 1000;
                m.write_packet(&video_packet(dts, i == 0)).unwrap();
            }
            for i in 0..43 {
                let dts = (f * 43 + i) as i64 * 1024;
                m.write_packet(&audio_packet(dts)).unwrap();
            }
        }
        m.finish().unwrap()
    }

    #[test]
    fn progressive_output_is_faststart_with_full_sample_tables() {
        let data = mux_av_progressive(3);
        let boxes = top_level_boxes(&data);
        let kinds: Vec<[u8; 4]> = boxes.iter().map(|(k, _)| *k).collect();
        assert_eq!(kinds.first(), Some(b"ftyp"), "第一个 box 必须是 ftyp");
        assert_eq!(kinds.get(1), Some(b"moov"), "moov 必须前置（faststart）");
        assert_eq!(kinds.get(2), Some(b"mdat"), "mdat 跟在 moov 之后");
        assert!(!kinds.iter().any(|k| k == b"moof"), "渐进式产物里不能有 moof");
        assert!(!kinds.iter().any(|k| k == b"mvex"), "渐进式产物里不能有 mvex");

        // 采样表必须真的写出来了：stts / stsc / stsz / stco / stss
        for kind in [b"stts", b"stsc", b"stsz", b"stco", b"stss"] {
            assert!(moov_box(&data, kind).is_some(), "缺少采样表 {kind:?}");
        }

        // 采样表里每条采样一个 chunk：stco 的 entry_count 必须等于采样数
        let stco = moov_box(&data, b"stco").unwrap();
        // size(4) + type(4) + version/flags(4) + entry_count(4)
        let count = u32::from_be_bytes(stco[12..16].try_into().unwrap());
        assert_eq!(count as usize, 90, "第一条（视频）轨的 chunk 数 = 视频采样数");
        let moov_size = {
            let (_, at) = top_level_boxes(&data).into_iter().find(|(k, _)| k == b"moov").unwrap();
            u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize
        };
        let moov_at = top_level_boxes(&data)
            .into_iter()
            .find(|(k, _)| k == b"moov")
            .unwrap()
            .1;
        let moov_bytes = &data[moov_at..moov_at + moov_size];
        assert_eq!(
            moov_bytes.windows(4).filter(|w| *w == b"stco").count(),
            2,
            "两条轨各一张 stco"
        );

        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let mut d = Mp4Demuxer::new(src, "mem").unwrap();
        assert!(!d.is_fragmented(), "渐进式产物不能被判成分片");
        let info = d.info();
        let v = info.video().expect("要有视频轨");
        assert_eq!(v.codec, CodecId::H264);
        assert_eq!((v.width, v.height), (1920, 1080));
        let a = info.audio().expect("要有音频轨");
        assert_eq!(a.codec, CodecId::Aac);

        let mut video_dts = Vec::new();
        let mut audio_dts = Vec::new();
        let mut video_data = Vec::new();
        while let Some(p) = d.next_packet().unwrap() {
            if p.track_id == 1 {
                video_dts.push(p.dts);
                video_data.push(p.data.clone());
                assert!(p.keyframe == (p.dts % 30_000 == 0), "关键帧标志必须还原");
                assert_eq!(p.duration, 1000, "stts 的时长必须还原");
            } else {
                audio_dts.push(p.dts);
                assert_eq!(p.duration, 1024);
            }
        }
        assert_eq!(video_dts.len(), 90);
        assert_eq!(audio_dts.len(), 129);
        for (i, d) in video_dts.iter().enumerate() {
            assert_eq!(*d, i as i64 * 1000, "第 {i} 条视频采样的 dts 不对");
        }
        for (i, d) in audio_dts.iter().enumerate() {
            assert_eq!(*d, i as i64 * 1024, "第 {i} 条音频采样的 dts 不对");
        }
        assert_eq!(&video_data[0][..4], &[0, 0, 0, 1]);
        assert_eq!(video_data[0][4], 0x65);
        assert_eq!(video_data[1][4], 0x41);
    }

    #[test]
    fn progressive_omits_ctts_unless_composition_offsets_exist() {
        // 没有 B 帧：不该写 ctts（多余的表会让某些老播放器误判重排）
        let plain = {
            let mut m = Mp4Muxer::new();
            m.set_progressive(true).unwrap();
            m.set_tracks(&[video_track()]).unwrap();
            for i in 0..5 {
                m.write_packet(&video_packet(i * 1000, i == 0)).unwrap();
            }
            m.finish().unwrap()
        };
        assert!(moov_box(&plain, b"ctts").is_none(), "无 B 帧时不该写 ctts");

        // 有合成偏移（pts = dts + 2 帧）：必须写 ctts，且解回来 pts 正确
        let mut m = Mp4Muxer::new();
        m.set_progressive(true).unwrap();
        m.set_tracks(&[video_track()]).unwrap();
        for i in 0..5 {
            let dts = i * 1000;
            let mut p = video_packet(dts, i == 0);
            p.pts = dts + 2000;
            m.write_packet(&p).unwrap();
        }
        let data = m.finish().unwrap();
        assert!(moov_box(&data, b"ctts").is_some(), "有 B 帧时必须写 ctts");
        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let mut d = Mp4Demuxer::new(src, "mem").unwrap();
        let p = d.next_packet().unwrap().unwrap();
        assert_eq!(p.pts, 2000, "ctts 的合成偏移必须还原");
    }

    #[test]
    fn progressive_late_starting_track_gets_empty_edit() {
        // 模拟真实合并：带 B 帧的视频 dts 是负的（-80 ms），基准被它拉走，
        // 音频在电影时间轴上于是"晚 80 ms 开始"。stbl 表达不了这个偏移，
        // 必须写 `elst` 空编辑 —— 否则 MP4 里声音比画面早 80 ms。
        let mut m = Mp4Muxer::new();
        m.set_progressive(true).unwrap();
        m.set_tracks(&[video_track(), audio_track()]).unwrap();
        for i in 0..5 {
            let dts = -2400 + i * 1000; // 30_000 时基 → 80 ms 解码延迟
            let mut p = video_packet(dts, i == 0);
            p.pts = dts + 2400; // 首帧呈现时间 = 0
            m.write_packet(&p).unwrap();
        }
        for i in 0..5 {
            m.write_packet(&audio_packet(i * 1024)).unwrap();
        }
        let data = m.finish().unwrap();

        // 只有音频轨需要空编辑（视频的 dts 就是基准）
        let moov = {
            let (_, at) = top_level_boxes(&data).into_iter().find(|(k, _)| k == b"moov").unwrap();
            let size = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
            &data[at..at + size]
        };
        assert_eq!(
            moov.windows(4).filter(|w| *w == b"edts").count(),
            1,
            "只有晚开始的那条轨才写编辑列表"
        );

        let elst = moov_box(&data, b"elst").expect("晚开始的轨必须有 elst");
        let count = u32::from_be_bytes(elst[12..16].try_into().unwrap());
        assert_eq!(count, 2, "空编辑 + 正片编辑（只写空编辑等于这条轨不播）");
        let delay = u32::from_be_bytes(elst[16..20].try_into().unwrap());
        let media_time = u32::from_be_bytes(elst[20..24].try_into().unwrap());
        assert_eq!(delay, 80, "空编辑时长必须是 80 ms（电影时基 1000）");
        assert_eq!(media_time, u32::MAX, "空编辑的 media_time 必须写 -1");
        let play_media_time = u32::from_be_bytes(elst[32..36].try_into().unwrap());
        assert_eq!(play_media_time, 0, "正片编辑从媒体的 0 开始播");

        // 解回来：两轨的呈现起点必须都在 80 ms（源里视频 pts 0 / 音频 dts 0）
        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let mut d = Mp4Demuxer::new(src, "mem").unwrap();
        let mut first = std::collections::HashMap::new();
        while let Some(p) = d.next_packet().unwrap() {
            first.entry(p.track_id).or_insert(p.pts);
        }
        assert_eq!(first[&1], 2400, "视频首帧呈现时间（30_000 时基）= 80 ms");
        assert_eq!(first[&2], 3528, "音频首帧呈现时间（44_100 时基）= 80 ms");

        // 片段裁剪 + 晚开始：两条编辑，**空编辑必须在前**（先等 80 ms，再从切点播）
        let mut m = Mp4Muxer::new();
        m.set_progressive(true).unwrap();
        m.set_edit_onset_us(1_000_000);
        m.set_tracks(&[video_track(), audio_track()]).unwrap();
        for i in 0..90 {
            let dts = -2400 + i * 1000;
            let mut p = video_packet(dts, i == 0);
            p.pts = dts + 2400;
            m.write_packet(&p).unwrap();
        }
        for i in 0..90 {
            m.write_packet(&audio_packet(i * 1024)).unwrap();
        }
        let data = m.finish().unwrap();
        let (_, at) = top_level_boxes(&data).into_iter().find(|(k, _)| k == b"moov").unwrap();
        let size = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        let moov = &data[at..at + size];
        let mut combined = 0;
        for (i, w) in moov.windows(4).enumerate() {
            if w != b"elst" {
                continue;
            }
            let count = u32::from_be_bytes(moov[i + 8..i + 12].try_into().unwrap());
            if count == 2 {
                // 第一条必须是空编辑（时长 80 ms、media_time = -1）
                let d = u32::from_be_bytes(moov[i + 12..i + 16].try_into().unwrap());
                let mt = u32::from_be_bytes(moov[i + 16..i + 20].try_into().unwrap());
                assert_eq!((d, mt), (80, u32::MAX), "空编辑必须在裁剪编辑之前");
                // 第二条从媒体的 1 秒处开始播
                let mt2 = u32::from_be_bytes(moov[i + 28..i + 32].try_into().unwrap());
                assert_eq!(mt2, 44_100);
                combined += 1;
            }
        }
        assert_eq!(combined, 1, "音频轨必须是「空编辑 + 裁剪」两条");
    }

    #[test]
    fn progressive_tracks_starting_together_write_no_edts() {
        // 两条轨都从 0 起：不该多写 edts（多余的空编辑会被某些播放器当成延迟）
        let mut m = Mp4Muxer::new();
        m.set_progressive(true).unwrap();
        m.set_tracks(&[video_track(), audio_track()]).unwrap();
        for i in 0..5 {
            m.write_packet(&video_packet(i * 1000, i == 0)).unwrap();
            m.write_packet(&audio_packet(i * 1024)).unwrap();
        }
        let data = m.finish().unwrap();
        assert!(moov_box(&data, b"elst").is_none(), "没有偏移时不该写编辑列表");
    }

    #[test]
    fn progressive_empty_muxer_still_declares_tracks() {
        let mut m = Mp4Muxer::new();
        m.set_progressive(true).unwrap();
        m.set_tracks(&[video_track()]).unwrap();
        let data = m.finish().unwrap();
        let boxes = top_level_boxes(&data);
        assert!(boxes.iter().any(|(k, _)| k == b"mdat"), "空产物也要有 mdat");
        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let d = Mp4Demuxer::new(src, "mem").unwrap();
        assert!(!d.is_fragmented());
        assert_eq!(d.info().tracks.len(), 1);
    }

    #[test]
    fn progressive_edit_list_moves_presentation_start() {
        let mut m = Mp4Muxer::new();
        m.set_progressive(true).unwrap();
        m.set_edit_onset_us(1_000_000); // 1 秒
        m.set_tracks(&[video_track()]).unwrap();
        for i in 0..90 {
            m.write_packet(&video_packet(i * 1000, i == 0)).unwrap();
        }
        let data = m.finish().unwrap();
        let elst = moov_box(&data, b"elst").expect("裁剪必须写编辑列表");
        // size(4) + type(4) + version/flags(4) + entry_count(4)
        let entry_count = u32::from_be_bytes(elst[12..16].try_into().unwrap());
        assert_eq!(entry_count, 1);
        let segment = u32::from_be_bytes(elst[16..20].try_into().unwrap());
        let media_time = u32::from_be_bytes(elst[20..24].try_into().unwrap());
        assert_eq!(media_time, 30_000, "media_time = 1 秒（30k 时基）");
        assert_eq!(segment, 2_000, "呈现时长 = 3 秒 − 铺垫 1 秒（movie 1000 时基）");
    }

    #[test]
    fn fragmented_edit_onset_beyond_i32_uses_elst_version_1() {
        // 30k 时基下 80000 秒 = 2.4e9 刻度，越过有符号 32 位；v0 的 media_time
        // 会写成一个负数，播放器直接认成空编辑/无效。必须升到 v1 写 64 位。
        let mut m = Mp4Muxer::new();
        m.set_edit_onset_us(80_000_000_000);
        m.set_tracks(&[video_track()]).unwrap();
        m.write_packet(&video_packet(0, true)).unwrap();
        let data = m.finish().unwrap();
        let pos = data
            .windows(4)
            .position(|w| w == b"elst")
            .expect("裁剪必须写编辑列表");
        let elst = &data[pos + 4..];
        assert_eq!(elst[0], 1, "media_time 越过 i32 必须用 elst v1");
        let media_time = u64::from_be_bytes(elst[16..24].try_into().unwrap());
        assert_eq!(media_time, 2_400_000_000);
    }

    #[test]
    fn empty_muxer_still_produces_a_valid_header() {
        // 一条采样都没有时也要产出"能被解析出轨道"的文件（合并失败的边界场景）
        let mut m = Mp4Muxer::new();
        m.set_tracks(&[video_track()]).unwrap();
        let data = m.finish().unwrap();
        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let d = Mp4Demuxer::new(src, "mem").unwrap();
        let info = d.info();
        assert_eq!(info.tracks.len(), 1);
        assert_eq!(info.video().unwrap().width, 1920);
    }

    #[test]
    fn nal_length_size_follows_the_extradata() {
        // avcC 形态的 extradata 里写的是 2 字节长度前缀，产物必须照它写
        let mut t = video_track();
        t.extradata = convert::extradata_to_avcc(&CodecId::H264, &t.extradata, 2).unwrap();
        assert_eq!(convert::nal_length_size(&CodecId::H264, &t.extradata), 2);

        let mut m = Mp4Muxer::new();
        m.set_tracks(&[t]).unwrap();
        m.write_packet(&video_packet(0, true)).unwrap();
        let data = m.finish().unwrap();

        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let mut d = Mp4Demuxer::new(src, "mem").unwrap();
        let p = d.next_packet().unwrap().unwrap();
        // 解析器按 avcC 说的宽度解回来，应当还原成 Annex-B
        assert_eq!(&p.data[..4], &[0, 0, 0, 1]);
        assert_eq!(p.data[4], 0x65);
    }

    // ── AV1（B 站等站点在用的编码）─────────────────────────────────────────

    /// av1C 的载荷：4 字节头（marker/version + seq_profile/level/tier + 色度信息）
    /// 后跟 sequence header OBU 的载荷。
    fn av1_config() -> Vec<u8> {
        vec![0x81, 0x00, 0x0C, 0x00, 0x0A, 0x0B, 0x0C, 0x0D]
    }

    fn av1_track() -> Track {
        let mut t = Track::new(1, MediaKind::Video, CodecId::Av1, Timebase::new(30_000));
        t.width = 1920;
        t.height = 1080;
        t.extradata = av1_config();
        t
    }

    /// 一条 AV1 采样：temporal delimiter OBU + 一个（假的）frame OBU。
    /// 形态就是 fMP4 要求的"OBU 流"，**没有起始码**。
    fn av1_packet(dts: i64, keyframe: bool) -> Packet {
        let mut v = vec![0x12, 0x00]; // OBU_TEMPORAL_DELIMITER，长度 0
        v.extend_from_slice(&[0x32, 0x05]); // OBU_FRAME（假）长度 5
        v.extend_from_slice(if keyframe { &[0x11, 0x22, 0x33, 0x44, 0x55] } else { &[0xAA; 5] });
        let mut p = Packet::new(1, dts, dts, 1000, v);
        p.keyframe = keyframe;
        p
    }

    fn has(hay: &[u8], needle: &[u8]) -> bool {
        hay.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn av1_samples_and_config_roundtrip() {
        let mut m = Mp4Muxer::new();
        m.set_tracks(&[av1_track()]).unwrap();
        for i in 0..10 {
            m.write_packet(&av1_packet(i as i64 * 1000, i == 0)).unwrap();
        }
        let data = m.finish().unwrap();

        // 采样条目与配置盒都必须是 AV1 的形态
        assert!(has(&data, b"av01"), "采样条目应当是 av01");
        assert!(has(&data, b"av1C"), "配置盒应当是 av1C");

        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let mut d = Mp4Demuxer::new(src, "mem").unwrap();
        let info = d.info();
        let v = info.video().expect("要有视频轨");
        assert_eq!(v.codec, CodecId::Av1);
        // av1C 的载荷必须**原样**过去（不是 Annex-B 转出来的东西）
        assert_eq!(v.extradata, av1_config());

        let first = d.next_packet().unwrap().unwrap();
        assert_eq!(
            first.data,
            av1_packet(0, true).data,
            "AV1 的 OBU 流必须原样搬（按 Annex-B 转会把采样的长度前缀搞坏）"
        );
        assert!(first.keyframe, "关键帧标志要还原");
    }

    #[test]
    fn av1_without_config_is_rejected_not_written_blindly() {
        // 没有 av1C 就写不出能解的画面：宁可报错，也不要产出一个播放器打不开的文件
        let mut t = av1_track();
        t.extradata.clear();
        let mut m = Mp4Muxer::new();
        let e = m.set_tracks(&[t]);
        assert!(e.is_err(), "缺 av1C 时必须在开工前就拒绝");
        assert!(e.unwrap_err().to_string().contains("av1C"));
    }

    // ── VP9 ───────────────────────────────────────────────────────────────

    /// `vpcC` 的载荷：version 1 + profile/level/位深色度/色彩三要素 +
    /// `codecInitializationDataSize`（0）。
    fn vp9_config() -> Vec<u8> {
        vec![1, 0, 0, 0, 0x00, 0x0A, 0x81, 0x01, 0x02, 0x00, 0x00, 0x00]
    }

    fn vp9_track() -> Track {
        let mut t = Track::new(1, MediaKind::Video, CodecId::Vp9, Timebase::new(30_000));
        t.width = 640;
        t.height = 360;
        t.extradata = vp9_config();
        t
    }

    /// 一条 VP9 采样：压缩帧就是"一整帧字节"，没有起始码也没有长度前缀。
    fn vp9_packet(dts: i64, keyframe: bool) -> Packet {
        let mut v = vec![0x82, 0x49, 0x83, 0x42]; // 假的帧头（uncompressed header 开头）
        v.extend_from_slice(if keyframe { &[0x11; 6] } else { &[0xAA; 6] });
        let mut p = Packet::new(1, dts, dts, 1000, v);
        p.keyframe = keyframe;
        p
    }

    #[test]
    fn vp9_samples_and_config_roundtrip() {
        let mut m = Mp4Muxer::new();
        m.set_tracks(&[vp9_track()]).unwrap();
        for i in 0..10 {
            m.write_packet(&vp9_packet(i as i64 * 1000, i == 0)).unwrap();
        }
        let data = m.finish().unwrap();

        assert!(has(&data, b"vp09"), "采样条目应当是 vp09");
        assert!(has(&data, b"vpcC"), "配置盒应当是 vpcC");

        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let mut d = Mp4Demuxer::new(src, "mem").unwrap();
        let v = d.info().video().expect("要有视频轨").clone();
        assert_eq!(v.codec, CodecId::Vp9);
        assert_eq!(v.extradata, vp9_config(), "vpcC 的载荷必须原样过去");
        assert_eq!((v.width, v.height), (640, 360));

        let first = d.next_packet().unwrap().unwrap();
        assert_eq!(
            first.data,
            vp9_packet(0, true).data,
            "VP9 的压缩帧必须原样搬（按 Annex-B 转会以找不到起始码报错）"
        );
        assert!(first.keyframe, "关键帧标志要还原");
    }

    #[test]
    fn vp9_without_config_is_rejected_not_written_blindly() {
        // 没有 vpcC，播放器就不知道 profile/位深/色度采样：宁可报错
        let mut t = vp9_track();
        t.extradata.clear();
        let mut m = Mp4Muxer::new();
        let e = m.set_tracks(&[t]).unwrap_err();
        assert!(e.to_string().contains("vpcC"), "错误要点名 vpcC：{e}");
    }

    #[test]
    fn vp9_with_broken_config_is_rejected() {
        // 版本不认识
        let mut t = vp9_track();
        t.extradata[0] = 7;
        let e = Mp4Muxer::new().set_tracks(&[t]).unwrap_err();
        assert!(e.to_string().contains("版本"), "{e}");

        // 版本 1 至少 11 字节：短的说明盒子被截断了
        let mut t = vp9_track();
        t.extradata.truncate(9);
        let e = Mp4Muxer::new().set_tracks(&[t]).unwrap_err();
        assert!(e.to_string().contains("11"), "{e}");

        // 声明了初始化数据却没有那一段字节
        let mut t = vp9_track();
        t.extradata[9] = 0;
        t.extradata[10] = 4;
        let e = Mp4Muxer::new().set_tracks(&[t]).unwrap_err();
        assert!(e.to_string().contains("初始化数据"), "{e}");
    }

    // ── Opus（`.opus` 与 fMP4 里的 Opus 包是同一串字节）────────────────────

    /// `OpusHead`（Ogg 形态，小端）：引擎内部的统一形态。
    fn opus_head_cfg(channels: u8, pre_skip: u16) -> Vec<u8> {
        let mut v = b"OpusHead".to_vec();
        v.push(1); // version
        v.push(channels);
        v.extend_from_slice(&pre_skip.to_le_bytes());
        v.extend_from_slice(&48_000u32.to_le_bytes());
        v.extend_from_slice(&0i16.to_le_bytes());
        v.push(0); // 映射族 0
        v
    }

    fn opus_track() -> Track {
        let mut t = Track::new(1, MediaKind::Audio, CodecId::Opus, Timebase::new(48_000));
        t.sample_rate = 48_000;
        t.channels = 2;
        t.extradata = opus_head_cfg(2, 312);
        t
    }

    /// 一个 20 ms 的 Opus 包（960 个 48 kHz 样点）：TOC 0x78 = CELT 全带 20 ms 单帧。
    fn opus_packet(dts: i64) -> Packet {
        let mut v = vec![0x78];
        v.extend_from_slice(&[0xAA; 40]);
        Packet::new(1, dts, dts, 960, v)
    }

    #[test]
    fn opus_samples_and_config_roundtrip() {
        let mut m = Mp4Muxer::new();
        m.set_tracks(&[opus_track()]).unwrap();
        for i in 0..12 {
            m.write_packet(&opus_packet(i * 960)).unwrap();
        }
        let data = m.finish().unwrap();

        assert!(has(&data, b"Opus"), "采样条目应当是 Opus");
        assert!(has(&data, b"dOps"), "配置盒应当是 dOps");

        let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
        let mut d = Mp4Demuxer::new(src, "mem").unwrap();
        let a = d.info().audio().expect("要有音频轨").clone();
        assert_eq!(a.codec, CodecId::Opus);
        assert_eq!(a.sample_rate, 48_000, "Opus 的解码采样率恒为 48 kHz");
        assert_eq!(a.channels, 2);
        // 引擎内部的统一形态是 OpusHead（Ogg 那边也是它），所以读回来应当**逐字节相同**
        assert_eq!(a.extradata, opus_head_cfg(2, 312), "dOps 必须被规范化成 OpusHead");

        let first = d.next_packet().unwrap().unwrap();
        assert_eq!(first.data, opus_packet(0).data, "Opus 包原样搬");
        assert_eq!(first.duration, 960, "采样时长就是 48 kHz 刻度下的样点数");
        assert_eq!(first.pts, 0);
    }

    #[test]
    fn opus_dops_is_not_a_full_box() {
        // `dOps` 写成 FullBox（多 4 字节 version+flags）是最容易犯的错：字段整体错位，
        // 但错位后读出来的每个数值都"像样的"。这里直接按字节核对盒子内容。
        let mut m = Mp4Muxer::new();
        m.set_tracks(&[opus_track()]).unwrap();
        m.write_packet(&opus_packet(0)).unwrap();
        let data = m.finish().unwrap();

        let at = data.windows(4).position(|w| w == b"dOps").expect("moov 里要有 dOps");
        // 类型字段之前 4 字节是盒子长度，之后 4 字节就是载荷本身
        let size = u32::from_be_bytes([data[at - 4], data[at - 3], data[at - 2], data[at - 1]]);
        assert_eq!(size, 8 + 11, "映射族 0 的 dOps 载荷是 11 字节");
        let p = &data[at + 4..at + 4 + 11];
        assert_eq!(p[0], 0, "第 0 字节是 Version（0），不是 FullBox 的 version+flags");
        assert_eq!(p[1], 2, "声道数");
        assert_eq!(u16::from_be_bytes([p[2], p[3]]), 312, "pre-skip 是**大端**");
        assert_eq!(u32::from_be_bytes([p[4], p[5], p[6], p[7]]), 48_000);
        assert_eq!(p[10], 0, "声道映射族");
    }

    #[test]
    fn opus_without_config_is_rejected_not_written_blindly() {
        let mut t = opus_track();
        t.extradata.clear();
        let e = Mp4Muxer::new().set_tracks(&[t]).unwrap_err();
        assert!(e.to_string().contains("OpusHead"), "错误要说清缺的是 OpusHead：{e}");
    }

    #[test]
    fn opus_timescale_must_be_48k() {
        // 时基不是 48 kHz 时，`duration`（样点数）会被按别的单位解释，
        // 时间轴越播越漂 —— 必须在开工前拦住
        let mut t = opus_track();
        t.timebase = Timebase::new(44_100);
        t.sample_rate = 44_100;
        let e = Mp4Muxer::new().set_tracks(&[t]).unwrap_err();
        assert!(e.to_string().contains("48000"), "{e}");
    }

    // ── FLAC（B 站的"Hi-Res 无损音质"就是它）──────────────────────────────

    /// `dfLa` 的载荷：version/flags + 一个 STREAMINFO metadata block。
    fn flac_config(sample_rate: u32, channels: u8) -> Vec<u8> {
        let mut v = vec![0, 0, 0, 0]; // version + flags
        v.extend_from_slice(&[0x80, 0, 0, 34]); // last-metadata-block + STREAMINFO(34)
        let mut si = vec![0u8; 34];
        // 采样率是 STREAMINFO 里的 20 位字段（偏移 10），后面紧跟 channels-1
        si[10] = ((sample_rate >> 12) & 0xFF) as u8;
        si[11] = ((sample_rate >> 4) & 0xFF) as u8;
        si[12] = (((sample_rate & 0x0F) << 4) as u8) | (((channels - 1) & 0x07) << 1);
        v.extend_from_slice(&si);
        v
    }

    fn flac_track(sample_rate: u32) -> Track {
        let mut t = Track::new(1, MediaKind::Audio, CodecId::Flac, Timebase::new(sample_rate));
        t.sample_rate = sample_rate;
        t.channels = 2;
        t.extradata = flac_config(sample_rate, 2);
        t
    }

    fn flac_packet(dts: i64) -> Packet {
        // 裸 FLAC 帧（帧头 + 假子帧数据），fMP4 里就是这种形态
        Packet::new(1, dts, dts, 4096, vec![0xFF, 0xF8, 0x69, 0x08, 0x00, 0x11, 0x22])
    }

    #[test]
    fn flac_roundtrips_including_hires_sample_rates() {
        // 96k / 192k 是 Hi-Res 的常态。AudioSampleEntry 的采样率字段是 16.16 定点、
        // 整数部分只有 16 位 —— 直接 `rate << 16` 会溢出 u32，写出一个荒唐的采样率。
        for rate in [44_100u32, 96_000, 192_000] {
            let mut m = Mp4Muxer::new();
            m.set_tracks(&[flac_track(rate)]).unwrap();
            for i in 0..5 {
                m.write_packet(&flac_packet(i * 4096)).unwrap();
            }
            let data = m.finish().unwrap();
            assert!(has(&data, b"fLaC"), "采样条目应当是 fLaC（rate={rate}）");
            assert!(has(&data, b"dfLa"), "配置盒应当是 dfLa（rate={rate}）");

            let src: Arc<dyn ReadAt> = Arc::new(Cursor::new(data));
            let mut d = Mp4Demuxer::new(src, "mem").unwrap();
            let info = d.info();
            let a = info.audio().expect("要有音频轨");
            assert_eq!(a.codec, CodecId::Flac);
            assert_eq!(
                a.extradata,
                flac_config(rate, 2),
                "dfLa 载荷要原样往返（不能多写一层 FullBox 头，rate={rate}）"
            );
            assert_eq!(a.sample_rate, rate, "采样率要从 STREAMINFO 读回来（rate={rate}）");
            let p = d.next_packet().unwrap().unwrap();
            assert_eq!(p.data, flac_packet(0).data, "FLAC 裸帧必须原样搬");
        }
    }

    #[test]
    fn sidx_duration_overflow_is_an_error_not_a_silent_clamp() {
        // 时基 1e9，分片设成 6 秒：两条 3 秒采样让分片跨度 6e9 刻度 > u32::MAX。
        // 旧实现把 sidx 的 subsegment_duration clamp 成 u32::MAX，索引时长直接错。
        let mut t = video_track();
        t.timebase = Timebase::new(1_000_000_000);
        let mut m = Mp4Muxer::new();
        m.set_fragment_duration_us(6_000_000);
        m.set_tracks(&[t]).unwrap();
        let mut p1 = video_packet(0, true);
        p1.duration = 3_000_000_000;
        m.write_packet(&p1).unwrap();
        let mut p2 = video_packet(3_000_000_000, false);
        p2.duration = 3_000_000_000;
        let e = m.write_packet(&p2).expect_err("跨度超过 32 位的 sidx 时长必须报错");
        assert!(matches!(e, MediaError::Container(_)), "实际错误：{e}");
    }
}
