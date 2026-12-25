//! me-stream —— 流层（把协议/文件的字节接进容器，提供播放缓冲与寻址）。
//!
//! 三块：
//!
//! - [`source`]：把"文件 / 还在增长的下载文件 / HTTP / HLS / DASH"统一成
//!   [`me_core::ReadAt`]，并提供取消标志；
//! - [`playback`]：播放器（有界缓冲、寻址、**播放头上报**）；
//! - 依赖方向：只依赖 me-core / me-container；默认还依赖 me-net（`net` 特性，
//!   覆盖 HTTP / HLS / DASH）。关掉 `net` 后 `me-net` 整棵依赖树不参与编译，
//!   网络输入在 [`source::open_input`] 里明确报"当前构建未包含网络模块"。
//!
//! ## 与下载引擎的边界
//!
//! **BT 下载由下载引擎（XferRust）负责，媒体引擎只负责播放。**
//! 所以这里没有 BT 网络会话；"边下边播"靠 [`source::GrowingFileSource`]
//! 读另一个进程正在写的文件，靠 [`playback::PlayheadHint`] 把播放位置报出去。

pub mod avail;
pub mod playback;
pub mod source;

// 只给测试用：一个极小的本地 HTTP 服务器（起真 socket、说真 HTTP），
// 用来验证"取清单 → 拼分片"整条链路走的是真协议，而不是被 mock 掉。
// 只有 `net` 构建才有 HLS/DASH 可测，没开时连这个模块都不编。
#[cfg(all(test, feature = "net"))]
mod testutil;

pub use playback::{Player, PlayerConfig, PlayerStats, PlayheadHint};
pub use source::{
    classify, default_client, open_input, CancelFlag, DashTrack, GrowingFileSource,
    GrowingOptions, HlsSource, InputKind, OpenOptions, OpenedSource,
};
#[cfg(feature = "net")]
pub use source::{open_dash_tracks, open_hls, RangeSource};