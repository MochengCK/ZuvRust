//! 基准素材生成器（只给性能测量用，不进产物）。
//!
//! 用法：
//!   cargo run --release -p me-cli --example gen_bench -- <输出目录> [秒数] [视频帧字节数]
//!
//! 产出 `<dir>/video.m4s` 与 `<dir>/audio.m4s`：
//! - 视频：H.264 Annex-B 形态的假采样（起始码 + NAL 头 + 填充），30 fps；
//! - 音频：AAC 裸帧，43 帧/秒（1024/44100 ≈ 23.2 ms）。
//!
//! 为什么需要它：合并吞吐只能在**足够大的输入**上量出来（几百 KB 的合成素材
//! 全在缓存里，测的是函数调用开销而不是数据通路）。这里刻意让每帧带上可配置的
//! 载荷，模拟真实码率下的 memcpy / 写盘压力。

use std::io::BufWriter;

use me_core::{CodecId, MediaKind, Packet, Timebase, Track};
use me_mux::Mp4Muxer;

fn video_track() -> Track {
    let mut t = Track::new(1, MediaKind::Video, CodecId::H264, Timebase::new(30_000));
    t.width = 1920;
    t.height = 1080;
    // Annex-B 形态的 extradata（SPS + PPS）
    let mut ed = vec![0u8, 0, 0, 1];
    ed.extend_from_slice(&[
        0x67, 0x42, 0x00, 0x1E, 0x95, 0xA8, 0x28, 0x0F, 0x00, 0x44, 0xFC, 0xB8, 0x08, 0x80, 0x00,
        0x03, 0x00, 0x08, 0x00, 0x00, 0x03, 0x01, 0xE0, 0x78, 0xB1, 0x6C, 0x90,
    ]);
    ed.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xCE, 0x3C, 0x80]);
    t.extradata = ed;
    t
}

fn audio_track() -> Track {
    let mut t = Track::new(2, MediaKind::Audio, CodecId::Aac, Timebase::new(44_100));
    t.sample_rate = 44_100;
    t.channels = 2;
    t.extradata = vec![0x12, 0x10];
    t
}

/// 一条视频采样：起始码 + NAL 头 + 填充。
///
/// 填充用 0xAA：不能出现 `00 00 01`，否则会被当成新的起始码拆开。
fn video_packet(dts: i64, keyframe: bool, payload: usize) -> Packet {
    let mut v = Vec::with_capacity(payload + 5);
    v.extend_from_slice(&[0, 0, 0, 1]);
    v.push(if keyframe { 0x65 } else { 0x41 });
    v.resize(payload + 5, 0xAA);
    let mut p = Packet::new(1, dts, dts, 1000, v);
    p.keyframe = keyframe;
    p
}

fn audio_packet(dts: i64) -> Packet {
    // 200 字节 ≈ 128 kbps 的 AAC 帧量级
    Packet::new(2, dts, dts, 1024, vec![0x21; 200])
}

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().unwrap_or_else(|| "/tmp/zuvrust-bench".into());
    let secs: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(600);
    let payload: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(8000);

    std::fs::create_dir_all(&dir).expect("建目录");

    // 视频：30 fps
    let vpath = std::path::Path::new(&dir).join("video.m4s");
    {
        let f = std::fs::File::create(&vpath).expect("建视频输入");
        let mut m = Mp4Muxer::with_writer(Box::new(BufWriter::with_capacity(1 << 20, f)));
        m.set_fragment_duration_us(1_000_000);
        m.set_tracks(&[video_track()]).expect("写视频头");
        for i in 0..secs * 30 {
            m.write_packet(&video_packet(i as i64 * 1000, i % 30 == 0, payload))
                .expect("写视频帧");
        }
        m.finish().expect("收尾视频");
    }

    // 音频：43 帧/秒
    let apath = std::path::Path::new(&dir).join("audio.m4s");
    {
        let f = std::fs::File::create(&apath).expect("建音频输入");
        let mut m = Mp4Muxer::with_writer(Box::new(BufWriter::with_capacity(1 << 20, f)));
        m.set_fragment_duration_us(1_000_000);
        m.set_tracks(&[audio_track()]).expect("写音频头");
        for i in 0..secs * 43 {
            m.write_packet(&audio_packet(i as i64 * 1024)).expect("写音频帧");
        }
        m.finish().expect("收尾音频");
    }

    let vs = std::fs::metadata(&vpath).map(|m| m.len()).unwrap_or(0);
    let as_ = std::fs::metadata(&apath).map(|m| m.len()).unwrap_or(0);
    println!(
        "生成完成：{} ({} MB) + {} ({} MB)，共 {} 秒",
        vpath.display(),
        vs / 1_048_576,
        apath.display(),
        as_ / 1_048_576,
        secs
    );
}
