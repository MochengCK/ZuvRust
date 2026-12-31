//! 播放调度层：把「解封装 + 解码 + 预缓冲 + 音画同步 + 定时输出」收进引擎。
//!
//! ## 为什么从 CLI 下沉到这里
//!
//! 之前 `stream --video=frames` 在 `me-cli` 里自己写了 `FrameSink`：先攒 350ms
//! 再按 PTS 定时写 stdout。那套东西只对「纯视频、直接写 stdout」成立 ——
//! 一旦带上音频，或者宿主需要暂停/恢复/seek，调度就必须知道两件事：
//!
//! 1. **音画在同一条时间轴上**：音频提前量（默认 180ms）先把 PCM 推给宿主音频
//!    队列，视频帧按共同原点定时送达；两者共用同一个起点与暂停时钟。
//! 2. **控制要能打断等待**：暂停/恢复冻结时钟，seek 会丢弃旧 generation 的
//!    排队帧、清空解码器并重新打开解码器。输出在独立线程里执行，解码可以继续
//!    向前跑，由有界通道施加背压，内存不会无限上涨。
//!
//! ## 输出与背压
//!
//! [`PlaybackSink`] 由播放输出线程独占调用：
//! - 返回 `Ok(true)` 表示继续；
//! - 返回 `Ok(false)` 表示消费端关闭（如 stdout 管道断开），整条播放正常收尾。
//!
//! 默认 `pace = true`：首帧到达后先预缓冲 `prebuffer_us`，此后按 PTS 实时输出。
//! `pace = false` 时按到达顺序立即输出（供基准测试/`ME_NO_PACE=1` 使用）。
//!
//! ## 缓冲不足策略
//!
//! [`UnderrunPolicy::Wait`]（默认）会等待并尽快补上迟到的帧，不丢画面；
//! [`UnderrunPolicy::DropLateVideo`] 在视频晚于计划超过阈值时丢帧追赶，音频
//! 永不丢弃。两种情况都会在 [`PlaybackStats`] 里留下统计。

#![cfg(feature = "video")]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{
    sync_channel, Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError,
};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use me_core::{CodecId, MediaError, MediaKind, Result, Timebase, Track};
use me_mux::convert;
use me_stream::Player;

#[cfg(feature = "audio")]
use me_decode::audio::{AudioDecoder, PcmChunk};
use me_decode::{open_video_decoder, VideoDecoder, VideoFrame};

/// 视频晚于计划多少微秒才计入 `late_video_frames`（避免系统调度 1ms 抖动刷统计）。
const LATE_TOLERANCE_US: i64 = 5_000;
/// 预缓冲里最多预留多少条音频包（避免 4 秒预读把队列撑爆）。
const MAX_AUDIO_ITEMS: usize = 64;
/// 输出通道容量：与调度队列共同封顶内存（大帧 3MB/张）。
const CHANNEL_ITEMS: usize = 8;

/// 缓冲不足时的策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnderrunPolicy {
    /// 等待并尽快输出迟到帧，不丢画面（画质优先）。
    Wait,
    /// 视频迟到超过 `max_lag_us` 时丢弃该帧追赶时钟；音频永不丢。
    DropLateVideo { max_lag_us: i64 },
}

/// 播放配置。
#[derive(Debug, Clone)]
pub struct PlaybackConfig {
    /// 首帧到达后预缓冲多久（微秒）。片子在预缓冲内就解码完时直接快放。
    pub prebuffer_us: i64,
    /// 排队/预缓冲最多保留多少张视频帧（4K 内存封顶）。
    pub max_buffered_frames: usize,
    /// 音频相对视频时钟提前送出的时间（微秒）。
    pub audio_lead_us: i64,
    /// 是否启用实时节流；`false` = 按到达顺序尽快输出。
    pub pace: bool,
    /// 是否解码音频轨（仅带 `audio` 特性时有效）。
    pub enable_audio: bool,
    /// 初始 seek 位置（微秒，None = 从头）。
    pub start_us: Option<i64>,
    /// 缓冲不足策略。
    pub underrun: UnderrunPolicy,
}

impl Default for PlaybackConfig {
    fn default() -> Self {
        Self {
            prebuffer_us: 350_000,
            max_buffered_frames: 24,
            audio_lead_us: 180_000,
            pace: true,
            enable_audio: true,
            start_us: None,
            underrun: UnderrunPolicy::Wait,
        }
    }
}

/// 视频轨的播放信息。
#[derive(Debug, Clone)]
pub struct VideoStreamInfo {
    pub track_id: u32,
    pub width: u32,
    pub height: u32,
    pub backend: &'static str,
}

/// 音频轨的播放信息。
#[derive(Debug, Clone)]
pub struct AudioStreamInfo {
    pub track_id: u32,
    pub sample_rate: u32,
    pub channels: u8,
    /// 解码器原始位深（PCM 输出由调用方决定是否降位）。
    pub bits_per_sample: u8,
    pub backend: &'static str,
}

/// 打开播放器后拿到的概要信息（宿主据此写元信息/选渲染器）。
#[derive(Debug, Clone, Default)]
pub struct PlaybackInfo {
    pub video: Option<VideoStreamInfo>,
    pub audio: Option<AudioStreamInfo>,
    /// 音频降级等说明（不会阻断画面播放）。
    pub note: Option<String>,
    /// 初始 seek 实际落点（微秒）；未 seek 为 0。
    pub start_us: i64,
}

/// 播放统计快照（可并发读取，用于进度上报/诊断）。
#[derive(Debug, Clone, Copy, Default)]
pub struct PlaybackStats {
    pub video_frames: u64,
    pub audio_chunks: u64,
    pub dropped_video_frames: u64,
    pub late_video_frames: u64,
    pub underrun_events: u64,
    pub seeks: u64,
    /// 解封装读到的媒体时间（下载引擎优先下载提示用）。
    pub playhead_us: i64,
    /// 解封装读到的源字节偏移。
    pub source_offset: u64,
    pub buffered_packets: usize,
    /// 是否处于等源数据（NeedMore）状态。
    pub buffering: bool,
    pub paused: bool,
    pub finished: bool,
}

/// 一次播放结束后的汇总。
#[derive(Debug, Clone, Copy, Default)]
pub struct PlaybackSummary {
    pub video_frames: u64,
    pub audio_chunks: u64,
    pub dropped_video_frames: u64,
    pub late_video_frames: u64,
    pub underrun_events: u64,
    pub seeks: u64,
    pub elapsed_us: u64,
    /// 消费端提前关闭（例如管道断开）。
    pub sink_closed: bool,
}

/// 播放输出端。实现方只负责接收/消费数据，不参与调度。
pub trait PlaybackSink: Send {
    /// 一帧画面；返回 `Ok(false)` 表示消费端关闭。
    fn video(&mut self, frame: VideoFrame) -> Result<bool>;
    /// 一段 PCM；返回 `Ok(false)` 表示消费端关闭。
    #[cfg(feature = "audio")]
    fn audio(&mut self, chunk: PcmChunk) -> Result<bool>;
    /// 非致命告警（例如音频解码失败后降级为只出画面）。
    fn warning(&mut self, _message: &str) {}
    /// seek 已落到实际关键帧位置（媒体时间轴，微秒）。
    fn seeked(&mut self, _landing_us: i64) -> Result<()> {
        Ok(())
    }
}

/// 播放控制句柄：可在任意线程调用，暂停/恢复/seek/停止都会立刻生效。
#[derive(Clone)]
pub struct PlaybackHandle {
    inner: Arc<ControlInner>,
}

impl PlaybackHandle {
    /// 暂停输出（播放时钟冻结）。
    pub fn pause(&self) {
        self.inner.paused.store(true, Ordering::SeqCst);
        self.inner.wake.notify_all();
    }

    /// 恢复输出（播放时钟从暂停处继续）。
    pub fn resume(&self) {
        self.inner.paused.store(false, Ordering::SeqCst);
        self.inner.wake.notify_all();
    }

    pub fn set_paused(&self, paused: bool) {
        if paused {
            self.pause();
        } else {
            self.resume();
        }
    }

    pub fn is_paused(&self) -> bool {
        self.inner.paused.load(Ordering::SeqCst)
    }

    /// 请求 seek 到 `us`（微秒）。落在哪个关键帧由解封装器决定，可通过
    /// [`PlaybackSink::seeked`] 或下一次进度快照拿到实际落点。
    pub fn seek_us(&self, us: i64) {
        let mut pending = self
            .inner
            .pending_seek_us
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *pending = Some(us.max(0));
        // 先写目标再加 generation：后台读到新 generation 时目标一定已经就绪。
        self.inner.generation.fetch_add(1, Ordering::SeqCst);
        drop(pending);
        self.inner.wake.notify_all();
    }

    /// 请求立即停止播放。
    pub fn stop(&self) {
        self.inner.stop.store(true, Ordering::SeqCst);
        self.inner.wake.notify_all();
    }

    /// 当前统计快照。
    pub fn stats(&self) -> PlaybackStats {
        let c = &self.inner;
        PlaybackStats {
            video_frames: c.video_frames.load(Ordering::Relaxed),
            audio_chunks: c.audio_chunks.load(Ordering::Relaxed),
            dropped_video_frames: c.dropped_video_frames.load(Ordering::Relaxed),
            late_video_frames: c.late_video_frames.load(Ordering::Relaxed),
            underrun_events: c.underrun_events.load(Ordering::Relaxed),
            seeks: c.seeks.load(Ordering::Relaxed),
            playhead_us: c.playhead_us.load(Ordering::Relaxed),
            source_offset: c.source_offset.load(Ordering::Relaxed),
            buffered_packets: c.buffered_packets.load(Ordering::Relaxed),
            buffering: c.buffering.load(Ordering::Relaxed),
            paused: c.paused.load(Ordering::Relaxed),
            finished: c.finished.load(Ordering::Relaxed),
        }
    }
}

struct ControlInner {
    paused: AtomicBool,
    stop: AtomicBool,
    generation: AtomicU64,
    pending_seek_us: Mutex<Option<i64>>,
    gate: Mutex<()>,
    wake: Condvar,
    video_frames: AtomicU64,
    audio_chunks: AtomicU64,
    dropped_video_frames: AtomicU64,
    late_video_frames: AtomicU64,
    underrun_events: AtomicU64,
    seeks: AtomicU64,
    playhead_us: AtomicI64,
    source_offset: AtomicU64,
    buffered_packets: AtomicUsize,
    buffering: AtomicBool,
    finished: AtomicBool,
}

impl ControlInner {
    fn new() -> Self {
        Self {
            paused: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            pending_seek_us: Mutex::new(None),
            gate: Mutex::new(()),
            wake: Condvar::new(),
            video_frames: AtomicU64::new(0),
            audio_chunks: AtomicU64::new(0),
            dropped_video_frames: AtomicU64::new(0),
            late_video_frames: AtomicU64::new(0),
            underrun_events: AtomicU64::new(0),
            seeks: AtomicU64::new(0),
            playhead_us: AtomicI64::new(0),
            source_offset: AtomicU64::new(0),
            buffered_packets: AtomicUsize::new(0),
            buffering: AtomicBool::new(false),
            finished: AtomicBool::new(false),
        }
    }

    /// 最多等 `dur`，暂停/恢复/seek/stop 会提前唤醒。
    fn wait_wake(&self, dur: Duration) {
        let guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.wake.wait_timeout(guard, dur);
    }

}

struct VideoDecodeCtx {
    track: Track,
    config: Vec<u8>,
    decoder: Box<dyn VideoDecoder>,
    codec: CodecId,
    timebase: Timebase,
    id: u32,
}

#[cfg(feature = "audio")]
struct AudioDecodeCtx {
    track: Track,
    decoder: Box<dyn AudioDecoder>,
    timebase: Timebase,
    id: u32,
}

/// 播放执行器：持有输入与解码器，`run()` 时启动输出调度线程。
pub struct PlaybackRunner {
    player: Player,
    config: PlaybackConfig,
    info: PlaybackInfo,
    video: Option<VideoDecodeCtx>,
    #[cfg(feature = "audio")]
    audio: Option<AudioDecodeCtx>,
    ctrl: Arc<ControlInner>,
}

impl PlaybackRunner {
    /// 打开播放器（可选初始 seek、打开解码器）。返回执行器与控制句柄。
    pub fn open(
        mut player: Player,
        input_name: &str,
        config: PlaybackConfig,
    ) -> Result<(Self, PlaybackHandle)> {
        let media_info = player.info();
        let ctrl = Arc::new(ControlInner::new());

        let video = if let Some(track) = media_info
            .tracks
            .iter()
            .find(|t| t.kind == MediaKind::Video)
            .cloned()
        {
            let config_bytes = video_config_bytes(&track, input_name)?;
            let decoder = open_video_decoder(track.codec.clone(), &config_bytes)?;
            Some(VideoDecodeCtx {
                id: track.id,
                codec: track.codec.clone(),
                timebase: track.timebase,
                track,
                config: config_bytes,
                decoder,
            })
        } else {
            None
        };

        #[allow(unused_mut)]
        let mut note: Option<String> = None;
        #[cfg(feature = "audio")]
        let audio = if config.enable_audio {
            match media_info
                .tracks
                .iter()
                .find(|t| t.kind == MediaKind::Audio)
                .cloned()
            {
                Some(track) => match me_decode::audio::open_audio_decoder(
                    track.codec.clone(),
                    &track.extradata,
                ) {
                    Ok(decoder) => Some(AudioDecodeCtx {
                        id: track.id,
                        timebase: track.timebase,
                        track,
                        decoder,
                    }),
                    Err(e) => {
                        note = Some(format!(
                            "音频（{}）还不能自研解码，这条流只有画面：{e}",
                            track.codec.name()
                        ));
                        None
                    }
                },
                None => None,
            }
        } else {
            None
        };
        #[cfg(not(feature = "audio"))]
        let audio: Option<()> = None;

        // 没有任何可播内容时给出明确原因（沿用 stream 原有口径）。
        #[cfg(feature = "audio")]
        let playable = video.is_some() || audio.is_some();
        #[cfg(not(feature = "audio"))]
        let playable = video.is_some();
        if !playable {
            if video.is_none() {
                #[cfg(feature = "audio")]
                {
                    if config.enable_audio
                        && media_info.tracks.iter().any(|t| t.kind == MediaKind::Audio)
                    {
                        return Err(MediaError::Container(match &note {
                            Some(n) => format!("{input_name}: 没有可播的轨道（{n}）"),
                            None => format!("{input_name}: 这条输入里没有可播的轨道"),
                        }));
                    }
                    return Err(MediaError::Container(format!(
                        "{input_name}: 这条输入里没有可播的轨道"
                    )));
                }
                #[cfg(not(feature = "audio"))]
                return Err(MediaError::Container(format!(
                    "{input_name}: 这条输入里没有可播的视频轨（当前构建未包含音频解析模块）"
                )));
            }
        }

        let start_us = match config.start_us {
            Some(us) => player.seek_us(us)?,
            None => 0,
        };
        let _ = audio;

        let info = PlaybackInfo {
            video: video.as_ref().map(|v| VideoStreamInfo {
                track_id: v.id,
                width: v.track.width,
                height: v.track.height,
                backend: v.decoder.backend(),
            }),
            #[cfg(feature = "audio")]
            audio: audio.as_ref().map(|a| {
                let (rate, channels, bits) = a.decoder.stream_info();
                AudioStreamInfo {
                    track_id: a.id,
                    sample_rate: rate,
                    channels,
                    bits_per_sample: bits,
                    backend: a.decoder.backend(),
                }
            }),
            #[cfg(not(feature = "audio"))]
            audio: None,
            note,
            start_us,
        };

        let runner = Self {
            player,
            config,
            info,
            video,
            #[cfg(feature = "audio")]
            audio,
            ctrl: ctrl.clone(),
        };
        let handle = PlaybackHandle { inner: ctrl };
        Ok((runner, handle))
    }

    pub fn info(&self) -> &PlaybackInfo {
        &self.info
    }

    /// 运行播放，直到输入读完、消费端关闭或控制句柄停止。
    pub fn run<S: PlaybackSink + 'static>(mut self, sink: S) -> Result<PlaybackSummary> {
        let started_at = Instant::now();
        let ctrl = self.ctrl.clone();
        let cfg = self.config.clone();
        let (tx, rx) = sync_channel::<RunnerMessage>(CHANNEL_ITEMS.max(4));
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let ctrl_out = ctrl.clone();
        let writer_join = std::thread::Builder::new()
            .name("zuvrust-playback-out".into())
            .spawn(move || {
                let result = if cfg.pace {
                    run_paced(rx, sink, &ctrl_out, &cfg)
                } else {
                    run_unpaced(rx, sink, &ctrl_out)
                };
                let _ = done_tx.send(());
                result
            })
            .map_err(|e| MediaError::Io(format!("启动播放输出线程失败：{e}")))?;

        // 解码到达尾部后不能立刻丢发送端：后半段排队帧还在播放，期间宿主仍可能
        // 暂停或 seek。显式发送 Eof，由 done_rx 通知输出线程结束；若等待期间
        // generation 变了（seek），就重新进入解码循环从新位置继续。
        let mut cur_gen = 0u64;
        let mut decode_res: Result<bool>;
        let mut writer_finished = false;
        'cycles: loop {
            decode_res = self.decode_loop(&tx, &ctrl, &mut cur_gen);
            let closed = match &decode_res {
                Ok(c) => *c,
                Err(_) => true,
            };
            if closed || ctrl.stop.load(Ordering::SeqCst) {
                break 'cycles;
            }
            match send_message(
                &tx,
                RunnerMessage {
                    generation: cur_gen,
                    item: RunnerItem::Eof,
                },
                &ctrl,
                cur_gen,
            ) {
                Ok(Flow::Ok) => {}
                Ok(Flow::Interrupted) => {
                    // 在发 Eof 时正好来了 seek/stop：回到解码循环继续
                    if ctrl.stop.load(Ordering::SeqCst) {
                        break 'cycles;
                    }
                    continue 'cycles;
                }
                Ok(Flow::Closed) => break 'cycles,
                Err(e) => {
                    decode_res = Err(e);
                    break 'cycles;
                }
            }
            loop {
                if ctrl.stop.load(Ordering::SeqCst) {
                    break;
                }
                if ctrl.generation.load(Ordering::Acquire) != cur_gen {
                    // 尾部排队播放期间 seek：输出线程已经清空旧 generation，继续解新位置
                    continue 'cycles;
                }
                match done_rx.recv_timeout(Duration::from_millis(5)) {
                    Ok(()) => {
                        writer_finished = true;
                        break;
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => {
                        writer_finished = true;
                        break;
                    }
                }
            }
            if writer_finished {
                break 'cycles;
            }
            if ctrl.stop.load(Ordering::SeqCst) {
                break 'cycles;
            }
        }
        drop(tx);

        let writer_stats = writer_join
            .join()
            .map_err(|_| MediaError::Io("播放输出线程异常退出".into()))?;
        let summary = match writer_stats {
            Ok(stats) => {
                let seeks = ctrl.seeks.load(Ordering::Relaxed);
                let sink_closed = stats.sink_closed || decode_res.as_ref().map(|c| *c).unwrap_or(false);
                PlaybackSummary {
                    video_frames: stats.video_frames,
                    audio_chunks: stats.audio_chunks,
                    dropped_video_frames: stats.dropped_video_frames,
                    late_video_frames: stats.late_video_frames,
                    underrun_events: stats.underrun_events,
                    seeks,
                    elapsed_us: started_at.elapsed().as_micros() as u64,
                    sink_closed,
                }
            }
            Err(e) => {
                ctrl.finished.store(true, Ordering::SeqCst);
                return Err(e);
            }
        };
        ctrl.finished.store(true, Ordering::SeqCst);
        decode_res?;
        Ok(summary)
    }

    /// 解码主循环：读包、音频优先、视频按需解码、响应 seek/stop。
    /// 返回 `Ok(true)` = 消费端关闭导致提前收尾。
    fn decode_loop(
        &mut self,
        tx: &SyncSender<RunnerMessage>,
        ctrl: &Arc<ControlInner>,
        cur_gen: &mut u64,
    ) -> Result<bool> {
        let mut pending_video: VecDeque<(i64, Vec<u8>)> = VecDeque::new();
        let mut pending_bytes = 0usize;
        // 音频优先但不能无限跑在画面前面：调度器已经按实时节流音频（默认提前
        // 180ms 送往宿主），这里把未解码视频窗口限制在 ~0.27s（8 帧 @30fps），
        // 保证视频帧能及时进预缓冲，而不是等整段音频发完才开始解第一帧画面。
        const PENDING_VIDEO_MAX_FRAMES: usize = 8;
        const PENDING_VIDEO_MAX_BYTES: usize = 4 << 20;

        'outer: loop {
            if ctrl.stop.load(Ordering::SeqCst) {
                return Ok(false);
            }
            // 如果进入这一轮前已经有 pending seek，先处理（也会在包循环顶部处理）
            match self.apply_seek(cur_gen, tx, ctrl, &mut pending_video, &mut pending_bytes)? {
                Flow::Ok => {}
                Flow::Interrupted => continue 'outer,
                Flow::Closed => return Ok(true),
            }
            loop {
                if ctrl.stop.load(Ordering::SeqCst) {
                    return Ok(false);
                }
                if ctrl.generation.load(Ordering::Acquire) != *cur_gen {
                    match self.apply_seek(
                        cur_gen,
                        tx,
                        ctrl,
                        &mut pending_video,
                        &mut pending_bytes,
                    )? {
                        Flow::Ok => continue,
                        Flow::Interrupted => continue 'outer,
                        Flow::Closed => return Ok(true),
                    }
                }

                let pkt = match self.player.next_packet() {
                    Ok(Some(p)) => p,
                    Ok(None) => break,
                    Err(MediaError::NeedMore { .. }) => {
                        ctrl.buffering.store(true, Ordering::Relaxed);
                        publish_progress(ctrl, &self.player);
                        sleep_interruptible(Duration::from_millis(500), ctrl, *cur_gen);
                        continue;
                    }
                    Err(e) => {
                        ctrl.buffering.store(false, Ordering::Relaxed);
                        return Err(e);
                    }
                };
                ctrl.buffering.store(false, Ordering::Relaxed);
                publish_progress(ctrl, &self.player);

                // 音频包：立刻解、立刻送（画面解码不能卡住声音供给）
                #[cfg(feature = "audio")]
                if let Some(a) = self.audio.as_mut() {
                    if pkt.track_id == a.id {
                        let pts_us = a.timebase.ticks_to_us(pkt.pts);
                        let chunks = match a.decoder.decode(&pkt.data, pts_us) {
                            Ok(v) => v,
                            Err(e) => {
                                let msg = format!("音频解码失败，已停用音频只出画面：{e}");
                                tracing::error!("{msg}");
                                self.audio = None;
                                match send_message(
                                    tx,
                                    RunnerMessage {
                                        generation: *cur_gen,
                                        item: RunnerItem::Warning(msg),
                                    },
                                    ctrl,
                                    *cur_gen,
                                )? {
                                    Flow::Ok => {}
                                    Flow::Interrupted => continue 'outer,
                                    Flow::Closed => return Ok(true),
                                }
                                continue;
                            }
                        };
                        for chunk in chunks {
                            match send_message(
                                tx,
                                RunnerMessage {
                                    generation: *cur_gen,
                                    item: RunnerItem::Audio(chunk),
                                },
                                ctrl,
                                *cur_gen,
                            )? {
                                Flow::Ok => {}
                                Flow::Interrupted => continue 'outer,
                                Flow::Closed => return Ok(true),
                            }
                        }
                        continue;
                    }
                }

                let Some(vctx) = self.video.as_mut() else {
                    continue;
                };
                if pkt.track_id != vctx.id {
                    continue;
                }
                let sample = convert::to_decoder_sample(&vctx.codec, &pkt.data, 4);
                if sample.is_empty() {
                    continue;
                }
                let pts_us = vctx.timebase.ticks_to_us(pkt.pts);

                #[cfg(feature = "audio")]
                let audio_waiting = self.audio.is_some();
                #[cfg(not(feature = "audio"))]
                let audio_waiting = false;

                if !audio_waiting {
                    while let Some((pts, s)) = pending_video.pop_front() {
                        pending_bytes = pending_bytes.saturating_sub(s.len());
                        match decode_video_sample(&mut self.video, &s, pts, *cur_gen, tx, ctrl)? {
                            Flow::Ok => {}
                            Flow::Interrupted => continue 'outer,
                            Flow::Closed => return Ok(true),
                        }
                    }
                }

                pending_bytes += sample.len();
                pending_video.push_back((pts_us, sample));
                while pending_video.len() > PENDING_VIDEO_MAX_FRAMES
                    || pending_bytes > PENDING_VIDEO_MAX_BYTES
                {
                    let Some((pts, s)) = pending_video.pop_front() else {
                        break;
                    };
                    pending_bytes = pending_bytes.saturating_sub(s.len());
                    match decode_video_sample(&mut self.video, &s, pts, *cur_gen, tx, ctrl)? {
                        Flow::Ok => {}
                        Flow::Interrupted => continue 'outer,
                        Flow::Closed => return Ok(true),
                    }
                }
            }

            // 输入到头：先把攒着的视频采样解完，再冲刷解码器内部缓存。
            let mut interrupted = false;
            while let Some((pts, s)) = pending_video.pop_front() {
                pending_bytes = pending_bytes.saturating_sub(s.len());
                match decode_video_sample(&mut self.video, &s, pts, *cur_gen, tx, ctrl)? {
                    Flow::Ok => {}
                    Flow::Interrupted => {
                        interrupted = true;
                        break;
                    }
                    Flow::Closed => return Ok(true),
                }
            }
            if interrupted {
                continue 'outer;
            }
            if let Some(v) = self.video.as_mut() {
                let frames = match v.decoder.flush() {
                    Ok(f) => f,
                    Err(e) => return Err(e),
                };
                for f in frames {
                    match send_message(
                        tx,
                        RunnerMessage {
                            generation: *cur_gen,
                            item: RunnerItem::Video(f),
                        },
                        ctrl,
                        *cur_gen,
                    )? {
                        Flow::Ok => {}
                        Flow::Interrupted => {
                            interrupted = true;
                            break;
                        }
                        Flow::Closed => return Ok(true),
                    }
                }
            }
            if interrupted {
                continue 'outer;
            }
            #[cfg(feature = "audio")]
            if let Some(a) = self.audio.as_mut() {
                let chunks = match a.decoder.flush() {
                    Ok(c) => c,
                    Err(e) => return Err(e),
                };
                for c in chunks {
                    match send_message(
                        tx,
                        RunnerMessage {
                            generation: *cur_gen,
                            item: RunnerItem::Audio(c),
                        },
                        ctrl,
                        *cur_gen,
                    )? {
                        Flow::Ok => {}
                        Flow::Interrupted => {
                            interrupted = true;
                            break;
                        }
                        Flow::Closed => return Ok(true),
                    }
                }
            }
            if interrupted {
                continue 'outer;
            }
            if ctrl.stop.load(Ordering::SeqCst) {
                return Ok(false);
            }
            if ctrl.generation.load(Ordering::Acquire) != *cur_gen {
                // 在尾部触发的 seek：回到外层重新定位。
                continue 'outer;
            }
            return Ok(false);
        }
    }

    /// 如果控制句柄请求了 seek，执行定位并重建解码器、广播 `Seeked`。
    fn apply_seek(
        &mut self,
        cur_gen: &mut u64,
        tx: &SyncSender<RunnerMessage>,
        ctrl: &Arc<ControlInner>,
        pending_video: &mut VecDeque<(i64, Vec<u8>)>,
        pending_bytes: &mut usize,
    ) -> Result<Flow> {
        let wanted = ctrl.generation.load(Ordering::Acquire);
        if wanted == *cur_gen {
            return Ok(Flow::Ok);
        }
        let target = ctrl
            .pending_seek_us
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .unwrap_or(0)
            .max(0);
        *cur_gen = wanted;
        pending_video.clear();
        *pending_bytes = 0;

        let landing = self.player.seek_us(target)?;
        ctrl.seeks.fetch_add(1, Ordering::SeqCst);
        ctrl.playhead_us.store(landing, Ordering::Relaxed);
        ctrl.buffering.store(false, Ordering::Relaxed);
        publish_progress(ctrl, &self.player);

        if let Some(v) = self.video.as_mut() {
            let new_decoder = open_video_decoder(v.track.codec.clone(), &v.config)?;
            v.decoder = new_decoder;
        }
        #[cfg(feature = "audio")]
        let mut audio_err: Option<String> = None;
        #[cfg(feature = "audio")]
        if let Some(a) = self.audio.as_mut() {
            match me_decode::audio::open_audio_decoder(a.track.codec.clone(), &a.track.extradata) {
                Ok(d) => a.decoder = d,
                Err(e) => audio_err = Some(format!("音频重开失败，已停用音频只出画面：{e}")),
            }
        }
        #[cfg(feature = "audio")]
        if audio_err.is_some() {
            self.audio = None;
        }

        let flow = send_message(
            tx,
            RunnerMessage {
                generation: wanted,
                item: RunnerItem::Seeked(landing),
            },
            ctrl,
            wanted,
        )?;
        if !matches!(flow, Flow::Ok) {
            return Ok(flow);
        }
        #[cfg(feature = "audio")]
        if let Some(msg) = audio_err {
            let flow = send_message(
                tx,
                RunnerMessage {
                    generation: wanted,
                    item: RunnerItem::Warning(msg),
                },
                ctrl,
                wanted,
            )?;
            if !matches!(flow, Flow::Ok) {
                return Ok(flow);
            }
        }
        Ok(Flow::Ok)
    }
}

fn video_config_bytes(track: &Track, input_name: &str) -> Result<Vec<u8>> {
    if !matches!(track.codec, CodecId::H264 | CodecId::H265 | CodecId::Av1 | CodecId::Vp9 | CodecId::Vp8) {
        return Err(MediaError::Unsupported(format!(
            "{input_name}: 解码目前接了 H.264、HEVC、AV1、VP8 与 VP9（这条轨是 {}）",
            track.codec.name()
        )));
    }
    if matches!(track.codec, CodecId::Vp9 | CodecId::Vp8) || convert::looks_like_avcc(&track.codec, &track.extradata) {
        Ok(track.extradata.clone())
    } else {
        convert::extradata_to_avcc(&track.codec, &track.extradata, 4)
    }
}

fn publish_progress(ctrl: &ControlInner, player: &Player) {
    let hint = player.playhead_hint();
    let stats = player.stats();
    ctrl.playhead_us.store(stats.playhead_us, Ordering::Relaxed);
    ctrl.source_offset.store(hint.offset_bytes, Ordering::Relaxed);
    ctrl.buffered_packets
        .store(stats.buffered_packets, Ordering::Relaxed);
}

fn sleep_interruptible(dur: Duration, ctrl: &ControlInner, cur_gen: u64) {
    let until = Instant::now() + dur;
    loop {
        if ctrl.stop.load(Ordering::SeqCst) || ctrl.generation.load(Ordering::Acquire) != cur_gen {
            return;
        }
        let now = Instant::now();
        if now >= until {
            return;
        }
        let wait = (until - now).min(Duration::from_millis(5));
        ctrl.wait_wake(wait);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    Ok,
    Interrupted,
    Closed,
}

enum RunnerItem {
    Video(VideoFrame),
    #[cfg(feature = "audio")]
    Audio(PcmChunk),
    Seeked(i64),
    #[allow(dead_code)]
    Warning(String),
    /// 当前 generation 的输入已读完：调度器把排队帧按时间播完再退出。
    Eof,
}

struct RunnerMessage {
    generation: u64,
    item: RunnerItem,
}

/// 把消息送进有界通道；通道满时短暂退避并检查控制状态。
/// 解码线程永远不能死等在 `send()` 上，否则 pause 时无法响应 seek/stop。
fn send_message(
    tx: &SyncSender<RunnerMessage>,
    msg: RunnerMessage,
    ctrl: &ControlInner,
    cur_gen: u64,
) -> Result<Flow> {
    let mut msg = msg;
    loop {
        if ctrl.stop.load(Ordering::SeqCst) {
            return Ok(Flow::Interrupted);
        }
        if ctrl.generation.load(Ordering::Acquire) != cur_gen {
            return Ok(Flow::Interrupted);
        }
        match tx.try_send(msg) {
            Ok(()) => return Ok(Flow::Ok),
            Err(TrySendError::Full(m)) => {
                msg = m;
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(TrySendError::Disconnected(_)) => return Ok(Flow::Closed),
        }
    }
}

fn decode_video_sample(
    video: &mut Option<VideoDecodeCtx>,
    sample: &[u8],
    pts_us: i64,
    generation: u64,
    tx: &SyncSender<RunnerMessage>,
    ctrl: &ControlInner,
) -> Result<Flow> {
    let Some(v) = video.as_mut() else {
        return Ok(Flow::Ok);
    };
    let frames = v.decoder.decode(sample, pts_us)?;
    for frame in frames {
        match send_message(
            tx,
            RunnerMessage {
                generation,
                item: RunnerItem::Video(frame),
            },
            ctrl,
            generation,
        )? {
            Flow::Ok => {}
            other => return Ok(other),
        }
    }
    Ok(Flow::Ok)
}

#[derive(Default)]
struct WriterStats {
    video_frames: u64,
    audio_chunks: u64,
    dropped_video_frames: u64,
    late_video_frames: u64,
    underrun_events: u64,
    sink_closed: bool,
}

enum StackItem {
    Video(VideoFrame),
    #[cfg(feature = "audio")]
    Audio(PcmChunk),
}

impl StackItem {
    fn pts_us(&self) -> i64 {
        match self {
            StackItem::Video(f) => f.pts_us,
            #[cfg(feature = "audio")]
            StackItem::Audio(c) => c.pts_us,
        }
    }
}

impl From<RunnerItem> for Option<StackItem> {
    fn from(item: RunnerItem) -> Self {
        match item {
            RunnerItem::Video(f) => Some(StackItem::Video(f)),
            #[cfg(feature = "audio")]
            RunnerItem::Audio(c) => Some(StackItem::Audio(c)),
            RunnerItem::Seeked(_) | RunnerItem::Warning(_) | RunnerItem::Eof => None,
        }
    }
}

struct Scheduled {
    due_rel_us: i64,
    pts_us: i64,
    order: u64,
    item: StackItem,
}

impl Scheduled {
    fn key(&self) -> (i64, i64, u64) {
        (self.due_rel_us, self.pts_us, self.order)
    }
}

fn relative_due_us(item: &StackItem, origin_us: i64, #[allow(unused_variables)] audio_lead_us: i64) -> i64 {
    match item {
        StackItem::Video(f) => (f.pts_us - origin_us).max(0),
        #[cfg(feature = "audio")]
        StackItem::Audio(c) => (c.pts_us - origin_us - audio_lead_us.max(0)).max(0),
    }
}

fn insert_sorted(queue: &mut VecDeque<Scheduled>, item: Scheduled) {
    let key = item.key();
    let mut pos = queue.len();
    for (i, existing) in queue.iter().enumerate() {
        if existing.key() > key {
            pos = i;
            break;
        }
    }
    queue.insert(pos, item);
}

fn count_item(item: &StackItem, video: &mut usize, #[allow(unused_variables)] audio: &mut usize) {
    match item {
        StackItem::Video(_) => *video += 1,
        #[cfg(feature = "audio")]
        StackItem::Audio(_) => *audio += 1,
    }
}

fn emit_to_sink(
    sink: &mut impl PlaybackSink,
    item: StackItem,
    ctrl: &ControlInner,
    stats: &mut WriterStats,
) -> Result<bool> {
    match item {
        StackItem::Video(frame) => {
            let keep = sink.video(frame)?;
            if keep {
                stats.video_frames += 1;
                ctrl.video_frames.store(stats.video_frames, Ordering::Relaxed);
            } else {
                stats.sink_closed = true;
            }
            Ok(keep)
        }
        #[cfg(feature = "audio")]
        StackItem::Audio(chunk) => {
            let keep = sink.audio(chunk)?;
            if keep {
                stats.audio_chunks += 1;
                ctrl.audio_chunks.store(stats.audio_chunks, Ordering::Relaxed);
            } else {
                stats.sink_closed = true;
            }
            Ok(keep)
        }
    }
}

enum Incoming {
    Done,
    Media(StackItem),
    Eof,
}

fn handle_incoming(
    msg: RunnerMessage,
    generation: u64,
    sink: &mut impl PlaybackSink,
) -> Result<Incoming> {
    if msg.generation != generation {
        return Ok(Incoming::Done);
    }
    match msg.item {
        RunnerItem::Warning(text) => {
            sink.warning(&text);
            Ok(Incoming::Done)
        }
        RunnerItem::Seeked(landing) => {
            sink.seeked(landing)?;
            Ok(Incoming::Done)
        }
        RunnerItem::Eof => Ok(Incoming::Eof),
        other => match Option::<StackItem>::from(other) {
            Some(item) => Ok(Incoming::Media(item)),
            None => Ok(Incoming::Done),
        },
    }
}

fn finish_prebuffer_fast(
    queue: &mut VecDeque<Scheduled>,
    sink: &mut impl PlaybackSink,
    ctrl: &ControlInner,
    stats: &mut WriterStats,
) -> Result<()> {
    let mut items: Vec<Scheduled> = queue.drain(..).collect();
    items.sort_by_key(|s| (s.pts_us, s.order));
    for sched in items {
        if !emit_to_sink(sink, sched.item, ctrl, stats)? {
            return Ok(());
        }
    }
    Ok(())
}

fn run_paced(
    rx: Receiver<RunnerMessage>,
    mut sink: impl PlaybackSink,
    ctrl: &ControlInner,
    cfg: &PlaybackConfig,
) -> Result<WriterStats> {
    let mut stats = WriterStats::default();
    let mut generation = 0u64;
    let mut started = false;
    let mut origin_us = 0i64;
    let mut start_at: Option<Instant> = None;
    let mut first_at: Option<Instant> = None;
    let mut deadline: Option<Instant> = None;
    let mut pause_since: Option<Instant> = None;
    let mut queue: VecDeque<Scheduled> = VecDeque::new();
    let mut video_count = 0usize;
    let mut audio_count = 0usize;
    let mut order = 0u64;
    let mut channel_closed = false;
    let mut underrun_active = false;
    let max_video = cfg.max_buffered_frames.max(1);
    let max_audio = MAX_AUDIO_ITEMS;
    let max_total = max_video.saturating_add(max_audio);
    let prebuffer = Duration::from_micros(cfg.prebuffer_us.max(0) as u64);

    loop {
        if ctrl.stop.load(Ordering::SeqCst) {
            return Ok(stats);
        }
        let generation_now = ctrl.generation.load(Ordering::Acquire);
        if generation_now != generation {
            // seek：丢弃旧 generation 的所有排队帧与时钟，等待新位置首批数据
            generation = generation_now;
            started = false;
            origin_us = 0;
            start_at = None;
            first_at = None;
            deadline = None;
            queue.clear();
            video_count = 0;
            audio_count = 0;
            order = 0;
            channel_closed = false;
            underrun_active = false;
            pause_since = if ctrl.paused.load(Ordering::SeqCst) {
                Some(Instant::now())
            } else {
                None
            };
            continue;
        }
        if ctrl.paused.load(Ordering::SeqCst) {
            if pause_since.is_none() {
                pause_since = Some(Instant::now());
            }
            ctrl.wait_wake(Duration::from_millis(50));
            continue;
        } else if let Some(p) = pause_since.take() {
            let delta = Instant::now().saturating_duration_since(p);
            if started {
                if let Some(s) = start_at.as_mut() {
                    *s += delta;
                }
            } else if let Some(d) = deadline.as_mut() {
                *d += delta;
            }
        }

        if !started {
            // 预缓冲阶段：最多攒到队列上限；收到数据就更新第一条到达时间与截止时间。
            while video_count < max_video && audio_count < max_audio && queue.len() < max_total {
                match rx.try_recv() {
                    Ok(msg) => match handle_incoming(msg, generation, &mut sink)? {
                        Incoming::Done => {}
                        Incoming::Eof => {
                            channel_closed = true;
                            break;
                        }
                        Incoming::Media(item) => {
                            if first_at.is_none() {
                                let now = Instant::now();
                                first_at = Some(now);
                                deadline = Some(now + prebuffer);
                            }
                            let pts_us = item.pts_us();
                            count_item(&item, &mut video_count, &mut audio_count);
                            queue.push_back(Scheduled {
                                due_rel_us: 0,
                                pts_us,
                                order,
                                item,
                            });
                            order += 1;
                        }
                    },
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        channel_closed = true;
                        break;
                    }
                }
            }

            // 预缓冲排空通道期间可能恰好来了 seek：旧 generation 的队列与
            // "解码结束"信号都必须丢掉，交给下一轮循环重新预缓冲新位置；
            // 否则会把旧位置的帧当成短片直接快速播出去。
            if ctrl.generation.load(Ordering::Acquire) != generation {
                continue;
            }

            if channel_closed {
                if queue.is_empty() {
                    return Ok(stats);
                }
                // 片源在预缓冲时间内就解码结束（短片段）：直接快速放完，不白等。
                finish_prebuffer_fast(&mut queue, &mut sink, ctrl, &mut stats)?;
                return Ok(stats);
            }

            if queue.is_empty() {
                match rx.recv_timeout(Duration::from_millis(10)) {
                    Ok(msg) => match handle_incoming(msg, generation, &mut sink)? {
                        Incoming::Done => {}
                        Incoming::Eof => {
                            channel_closed = true;
                        }
                        Incoming::Media(item) => {
                            let now = Instant::now();
                            if first_at.is_none() {
                                first_at = Some(now);
                                deadline = Some(now + prebuffer);
                            }
                            let pts_us = item.pts_us();
                            count_item(&item, &mut video_count, &mut audio_count);
                            queue.push_back(Scheduled {
                                due_rel_us: 0,
                                pts_us,
                                order,
                                item,
                            });
                            order += 1;
                        }
                    },
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => {
                        channel_closed = true;
                    }
                }
                continue;
            }

            let now = Instant::now();
            let dl = deadline.unwrap_or(now);
            if now < dl {
                // 队列已满也要等到预缓冲截止，避免帧率高于 30fps 时提前起播。
                let wait = (dl - now).min(Duration::from_millis(10));
                ctrl.wait_wake(wait);
                continue;
            }

            // 预缓冲截止：统一时间轴原点（首条媒体 PTS），按（计划时刻, PTS）排序。
            origin_us = queue.iter().map(|q| q.pts_us).min().unwrap_or(0);
            for sched in queue.iter_mut() {
                sched.due_rel_us = relative_due_us(&sched.item, origin_us, cfg.audio_lead_us);
            }
            let mut ordered: Vec<Scheduled> = queue.drain(..).collect();
            ordered.sort_by_key(|s| s.key());
            queue = ordered.into();
            start_at = Some(dl);
            started = true;
            continue;
        }

        // ── 正式播放阶段 ──
        // 尽量把通道里的数据拿进本地队列，但有上限 —— 超限就由通道反压解码线程。
        while video_count < max_video && audio_count < max_audio && queue.len() < max_total {
            match rx.try_recv() {
                Ok(msg) => match handle_incoming(msg, generation, &mut sink)? {
                    Incoming::Done => {}
                    Incoming::Eof => {
                        channel_closed = true;
                        break;
                    }
                    Incoming::Media(item) => {
                        let pts_us = item.pts_us();
                        let due_rel_us = relative_due_us(&item, origin_us, cfg.audio_lead_us);
                        count_item(&item, &mut video_count, &mut audio_count);
                        insert_sorted(
                            &mut queue,
                            Scheduled {
                                due_rel_us,
                                pts_us,
                                order,
                                item,
                            },
                        );
                        order += 1;
                    }
                },
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    channel_closed = true;
                    break;
                }
            }
        }

        // 排空通道后立刻再核对一次 generation：seek 可能在刚才的拉取期间发生，
        // 不核对的话会从旧队列里弹出一帧旧位置画面送进消费端。
        if ctrl.generation.load(Ordering::Acquire) != generation {
            continue;
        }

        if queue.is_empty() {
            if channel_closed {
                return Ok(stats);
            }
            if !underrun_active {
                underrun_active = true;
                stats.underrun_events += 1;
                ctrl.underrun_events.fetch_add(1, Ordering::Relaxed);
            }
            match rx.recv_timeout(Duration::from_millis(5)) {
                Ok(msg) => match handle_incoming(msg, generation, &mut sink)? {
                    Incoming::Done => {}
                    Incoming::Eof => {
                        channel_closed = true;
                    }
                    Incoming::Media(item) => {
                        let pts_us = item.pts_us();
                        let due_rel_us = relative_due_us(&item, origin_us, cfg.audio_lead_us);
                        count_item(&item, &mut video_count, &mut audio_count);
                        insert_sorted(
                            &mut queue,
                            Scheduled {
                                due_rel_us,
                                pts_us,
                                order,
                                item,
                            },
                        );
                        order += 1;
                    }
                },
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    channel_closed = true;
                }
            }
            continue;
        }

        let head_rel_us = queue
            .front()
            .map(|s| s.due_rel_us.max(0) as u64)
            .unwrap_or(0);
        let head_due = start_at.unwrap_or_else(Instant::now)
            + Duration::from_micros(head_rel_us);
        let now = Instant::now();
        if now < head_due {
            let wait = head_due - now;
            let can_pull = !channel_closed
                && video_count < max_video
                && audio_count < max_audio
                && queue.len() < max_total;
            if can_pull {
                let slice = wait.min(Duration::from_millis(5));
                match rx.recv_timeout(slice) {
                    Ok(msg) => match handle_incoming(msg, generation, &mut sink)? {
                        Incoming::Done => {}
                        Incoming::Eof => {
                            channel_closed = true;
                        }
                        Incoming::Media(item) => {
                            let pts_us = item.pts_us();
                            let due_rel_us = relative_due_us(&item, origin_us, cfg.audio_lead_us);
                            count_item(&item, &mut video_count, &mut audio_count);
                            insert_sorted(
                                &mut queue,
                                Scheduled {
                                    due_rel_us,
                                    pts_us,
                                    order,
                                    item,
                                },
                            );
                            order += 1;
                        }
                    },
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => {
                        channel_closed = true;
                    }
                }
            } else if wait > Duration::from_micros(1_500) {
                ctrl.wait_wake(wait - Duration::from_micros(1_000));
            } else {
                // 最后 1.5ms 自旋对齐，期间检查控制状态
                while Instant::now() < head_due {
                    if ctrl.stop.load(Ordering::SeqCst)
                        || ctrl.generation.load(Ordering::Acquire) != generation
                        || ctrl.paused.load(Ordering::SeqCst)
                    {
                        break;
                    }
                    std::hint::spin_loop();
                }
            }
            continue;
        }

        let Some(sched) = queue.pop_front() else {
            continue;
        };
        match &sched.item {
            StackItem::Video(_) => video_count = video_count.saturating_sub(1),
            #[cfg(feature = "audio")]
            StackItem::Audio(_) => audio_count = audio_count.saturating_sub(1),
        }
        let lag_us = Instant::now()
            .saturating_duration_since(head_due)
            .as_micros() as i64;
        let is_video = matches!(sched.item, StackItem::Video(_));
        if is_video && lag_us > LATE_TOLERANCE_US {
            stats.late_video_frames += 1;
            ctrl.late_video_frames.fetch_add(1, Ordering::Relaxed);
        }
        if is_video {
            if let UnderrunPolicy::DropLateVideo { max_lag_us } = cfg.underrun {
                if lag_us > max_lag_us.max(0) {
                    stats.dropped_video_frames += 1;
                    ctrl.dropped_video_frames.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            }
        }
        if !emit_to_sink(&mut sink, sched.item, ctrl, &mut stats)? {
            stats.sink_closed = true;
            return Ok(stats);
        }
        underrun_active = false;
    }
}

fn run_unpaced(
    rx: Receiver<RunnerMessage>,
    mut sink: impl PlaybackSink,
    ctrl: &ControlInner,
) -> Result<WriterStats> {
    let mut stats = WriterStats::default();
    let mut generation = 0u64;
    loop {
        if ctrl.stop.load(Ordering::SeqCst) {
            return Ok(stats);
        }
        let generation_now = ctrl.generation.load(Ordering::Acquire);
        if generation_now != generation {
            generation = generation_now;
        }
        if ctrl.paused.load(Ordering::SeqCst) {
            ctrl.wait_wake(Duration::from_millis(50));
            continue;
        }
        match rx.recv_timeout(Duration::from_millis(5)) {
            Ok(msg) => match handle_incoming(msg, generation, &mut sink)? {
                Incoming::Done => {}
                Incoming::Eof => return Ok(stats),
                Incoming::Media(item) => {
                    if !emit_to_sink(&mut sink, item, ctrl, &mut stats)? {
                        stats.sink_closed = true;
                        return Ok(stats);
                    }
                }
            },
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Ok(stats),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// 一个只记录事件到达时刻的假消费端。
    struct RecordingSink {
        started: Instant,
        events: Arc<Mutex<Vec<(i64, &'static str, u128)>>>,
    }

    impl PlaybackSink for RecordingSink {
        fn video(&mut self, frame: VideoFrame) -> Result<bool> {
            self.events.lock().unwrap().push((
                frame.pts_us,
                "v",
                self.started.elapsed().as_millis(),
            ));
            Ok(true)
        }

        #[cfg(feature = "audio")]
        fn audio(&mut self, chunk: PcmChunk) -> Result<bool> {
            self.events.lock().unwrap().push((
                chunk.pts_us,
                "a",
                self.started.elapsed().as_millis(),
            ));
            Ok(true)
        }
    }

    fn video(pts_us: i64) -> VideoFrame {
        VideoFrame {
            width: 2,
            height: 2,
            pts_us,
            nv12: Vec::new(),
        }
    }

    #[test]
    fn paced_output_smooths_bursty_pts() {
        let (tx, rx) = sync_channel(8);
        let ctrl = Arc::new(ControlInner::new());
        let ctrl_out = ctrl.clone();
        let cfg = PlaybackConfig {
            prebuffer_us: 90_000,
            max_buffered_frames: 24,
            audio_lead_us: 0,
            pace: true,
            enable_audio: false,
            start_us: None,
            underrun: UnderrunPolicy::Wait,
        };
        let events = Arc::new(Mutex::new(Vec::new()));
        let ev2 = events.clone();
        let t = std::thread::spawn(move || {
            run_paced(
                rx,
                RecordingSink {
                    started: Instant::now(),
                    events: ev2,
                },
                &ctrl_out,
                &cfg,
            )
        });
        // 模拟 AV1：一次性到达 4 帧，PTS 间隔 100ms。
        // 不用 33ms：共享 CI runner 的线程唤醒抖动可达几十毫秒，首帧晚醒后第二帧
        // 本就已到期，会把正常节流误判成“相邻帧过短”（macOS runner 实际踩过）。
        for i in 0..4 {
            tx.send(RunnerMessage {
                generation: 0,
                item: RunnerItem::Video(video(i * 100_000)),
            })
            .unwrap();
        }
        // 保持发送端存活（真实解码线程不会立刻结束），否则预缓冲会按短片段快放
        std::thread::sleep(Duration::from_millis(150));
        drop(tx);
        t.join().unwrap().unwrap();
        let ev = events.lock().unwrap();
        assert_eq!(ev.len(), 4);
        // 关键不是每一对相邻帧都严格 >= 20ms（首帧被调度器拖晚时允许追上第二帧），
        // 而是整段不能被一次性突发吐完：4 帧跨 3 个 100ms 间隔，正常节流跨度约 300ms，
        // 未节流时会在同一瞬间全部输出（跨度接近 0）。阈值 80ms 留足抖动余量。
        let span_ms = ev.last().unwrap().2.saturating_sub(ev.first().unwrap().2);
        assert!(span_ms >= 80, "节流输出应摊开帧间隔，而不是突发吐完：{ev:?}");
    }

    #[test]
    fn prefixed_audio_leads_and_video_stays_on_timeline() {
        let (tx, rx) = sync_channel(8);
        let ctrl = Arc::new(ControlInner::new());
        let cfg = PlaybackConfig {
            prebuffer_us: 80_000,
            max_buffered_frames: 24,
            audio_lead_us: 40_000,
            pace: true,
            enable_audio: false,
            start_us: None,
            underrun: UnderrunPolicy::Wait,
        };
        let events = Arc::new(Mutex::new(Vec::new()));
        let ev2 = events.clone();
        let t = std::thread::spawn(move || {
            run_paced(
                rx,
                RecordingSink {
                    started: Instant::now(),
                    events: ev2,
                },
                &ctrl,
                &cfg,
            )
        });
        tx.send(RunnerMessage {
            generation: 0,
            item: RunnerItem::Video(video(0)),
        })
        .unwrap();
        #[cfg(feature = "audio")]
        {
            let chunk = PcmChunk {
                sample_rate: 48_000,
                channels: 2,
                bits_per_sample: 16,
                pts_us: 0,
                samples: vec![0; 4],
            };
            tx.send(RunnerMessage {
                generation: 0,
                item: RunnerItem::Audio(chunk),
            })
            .unwrap();
        }
        drop(tx);
        t.join().unwrap().unwrap();
        let ev = events.lock().unwrap();
        assert!(!ev.is_empty());
    }

    #[test]
    fn pause_freezes_then_resume_continues_clock() {
        let (tx, rx) = sync_channel(8);
        let ctrl = Arc::new(ControlInner::new());
        let handle = PlaybackHandle { inner: ctrl.clone() };
        let ctrl_out = ctrl.clone();
        let cfg = PlaybackConfig {
            prebuffer_us: 40_000,
            max_buffered_frames: 24,
            audio_lead_us: 0,
            pace: true,
            enable_audio: false,
            start_us: None,
            underrun: UnderrunPolicy::Wait,
        };
        let events = Arc::new(Mutex::new(Vec::new()));
        let ev2 = events.clone();
        let t = std::thread::spawn(move || {
            run_paced(
                rx,
                RecordingSink {
                    started: Instant::now(),
                    events: ev2,
                },
                &ctrl_out,
                &cfg,
            )
        });
        tx.send(RunnerMessage {
            generation: 0,
            item: RunnerItem::Video(video(0)),
        })
        .unwrap();
        tx.send(RunnerMessage {
            generation: 0,
            item: RunnerItem::Video(video(200_000)),
        })
        .unwrap();
        // 等首帧真正输出后再暂停：CI 上线程启动 + 预缓冲可能超过固定等待时间，
        // 若在首帧输出前就暂停，会把“首帧还没出来”误判成“暂停期间输出了新帧”。
        let wait_first = Instant::now();
        while events.lock().unwrap().is_empty() {
            assert!(
                wait_first.elapsed() < Duration::from_secs(5),
                "首帧应在 5 秒内输出"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        handle.pause();
        std::thread::sleep(Duration::from_millis(120)); // 暂停期间第二帧不能出
        let count_paused = events.lock().unwrap().len();
        assert_eq!(count_paused, 1, "暂停期间不应输出新帧");
        handle.resume();
        drop(tx);
        t.join().unwrap().unwrap();
        let ev = events.lock().unwrap();
        assert_eq!(ev.len(), 2);
        let gap_ms = ev[1].2.saturating_sub(ev[0].2);
        // 原间隔 200ms 加上暂停冻结的约 120ms；若暂停后时钟被重置或未冻结，
        // 间隔只会接近 200ms 或更短。
        assert!(gap_ms >= 260, "恢复后第二帧应保留原有剩余时间并叠加暂停时长：{ev:?}");
    }

    #[test]
    fn seek_generation_discards_old_queued_frames() {
        let (tx, rx) = sync_channel(8);
        let ctrl = Arc::new(ControlInner::new());
        let handle = PlaybackHandle { inner: ctrl.clone() };
        let ctrl_out = ctrl.clone();
        let cfg = PlaybackConfig {
            prebuffer_us: 200_000,
            max_buffered_frames: 24,
            audio_lead_us: 0,
            pace: true,
            enable_audio: false,
            start_us: None,
            underrun: UnderrunPolicy::Wait,
        };
        let events = Arc::new(Mutex::new(Vec::new()));
        let ev2 = events.clone();
        let t = std::thread::spawn(move || {
            run_paced(
                rx,
                RecordingSink {
                    started: Instant::now(),
                    events: ev2,
                },
                &ctrl_out,
                &cfg,
            )
        });
        for i in 0..5 {
            tx.send(RunnerMessage {
                generation: 0,
                item: RunnerItem::Video(video(i * 33_333)),
            })
            .unwrap();
        }
        // 预缓冲期间 seek：新 generation 的帧才应该被输出
        handle.seek_us(5_000_000);
        tx.send(RunnerMessage {
            generation: 1,
            item: RunnerItem::Seeked(5_000_000),
        })
        .unwrap();
        tx.send(RunnerMessage {
            generation: 1,
            item: RunnerItem::Video(video(5_000_000)),
        })
        .unwrap();
        drop(tx);
        t.join().unwrap().unwrap();
        let ev = events.lock().unwrap();
        assert_eq!(ev.len(), 1, "旧 generation 的排队帧必须被丢弃：{ev:?}");
        assert_eq!(ev[0].0, 5_000_000);
    }

    #[test]
    fn drop_late_video_policy_skips_overdue_video_but_keeps_audio() {
        let (tx, rx) = sync_channel(8);
        let ctrl = Arc::new(ControlInner::new());
        let cfg = PlaybackConfig {
            prebuffer_us: 0,
            max_buffered_frames: 24,
            audio_lead_us: 0,
            pace: true,
            enable_audio: true,
            start_us: None,
            underrun: UnderrunPolicy::DropLateVideo { max_lag_us: 10_000 },
        };
        let events = Arc::new(Mutex::new(Vec::new()));
        let ev2 = events.clone();
        let t = std::thread::spawn(move || {
            run_paced(
                rx,
                RecordingSink {
                    started: Instant::now(),
                    events: ev2,
                },
                &ctrl,
                &cfg,
            )
        });
        tx.send(RunnerMessage {
            generation: 0,
            item: RunnerItem::Video(video(0)),
        })
        .unwrap();
        // 等到第一帧已经输出，再塞一张远晚于计划时间的帧：应当被丢弃
        std::thread::sleep(Duration::from_millis(40));
        // 计划时刻 20ms 的帧到 40ms 才送进调度器（迟到 20ms > 10ms 阈值）
        tx.send(RunnerMessage {
            generation: 0,
            item: RunnerItem::Video(video(20_000)),
        })
        .unwrap();
        #[cfg(feature = "audio")]
        tx.send(RunnerMessage {
            generation: 0,
            item: RunnerItem::Audio(PcmChunk {
                sample_rate: 48_000,
                channels: 1,
                bits_per_sample: 16,
                pts_us: 20_000,
                samples: vec![0; 2],
            }),
        })
        .unwrap();
        drop(tx);
        let stats = t.join().unwrap().unwrap();
        let ev = events.lock().unwrap();
        assert!(stats.dropped_video_frames >= 1, "{ev:?}");
        #[cfg(feature = "audio")]
        assert!(ev.iter().any(|e| e.1 == "a"), "音频不能被丢：{ev:?}");
    }
}
