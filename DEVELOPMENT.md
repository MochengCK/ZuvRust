# ZuvRust 开发文档

> **面向使用者（怎么用、支持什么、契约是什么）请看 [README.md](README.md)。**
> 本文是**面向改引擎的人**的：分层结构、必须守住的硬约定、通信层契约、
> 性能数据与逐刀改造记录。名字从 `README.md` 改成 `DEVELOPMENT.md` 也是为此 ——
> 原来那份一千多行的开发笔记当门面，使用者第一眼看到的是"第 30 刀改了什么"。

---

一个用 Rust 从零写起的音视频引擎：**不引入任何第三方媒体库**，
自己完成容器解封装、多轨合并、多协议取流与 BT 边下边播。

它与宿主（Electron 桌面端 / Android / 任何应用）之间**只走进程边界**：

```
宿主 ──(命令行 + NDJSON)──────────────▶  zuvrust probe/mux/remux/...
     ──(JSON-RPC over stdio)──────────▶  zuvrust serve --stdio
```

两种形态都不链接引擎代码、不共享内存、不匹配 ABI。引擎升级 = 换一个可执行文件。
**新应用优先用 `serve --stdio`**（请求 ID、取消、进度、二进制流都封装好了，
官方 JS 客户端在 `sdk/js/`），协议见 `API.md`；一次性 CLI 留给脚本与排障。

---

## 一、为什么要"自研 + 独立进程"

| 目标 | 做法 | 收益 |
|---|---|---|
| 完全自主 | 容器/合并/协议/BT 全部自己写，零媒体库依赖 | 不受上游行为变更与许可证牵制 |
| 崩溃隔离 | 引擎跑在独立进程 | 容器解析面对的是全网最脏的字节；进程内崩一次宿主就跟着崩，独立进程崩了宿主只收到一个非零退出码 |
| 零耦合 | 只通过命令行 + 文本协议通信 | 宿主不需要 Rust 工具链、不需要匹配 ABI、不需要为每个平台重新链接 |
| 可测 | 任何人拿 `curl` 与 `zuvrust` 就能复现问题 | 不用起整个宿主 |

代价是进程启动开销（毫秒级）与大文件不能共享内存。对"下载 / 合并"这类
本来就是磁盘 IO 主导的任务，这个代价可以忽略。

---

## 二、分层架构

依赖方向**严格单向**（下层永远不知道上层的存在）：

```
                 ┌──────────────────────────────────────────┐
                 │  me-cli   通信层端点（zuvrust 可执行）│
                 └──────────────────────────────────────────┘
                       ▲            ▲             ▲
        ┌──────────────┘            │             └──────────────┐
┌───────────────┐          ┌────────────────┐          ┌─────────────────┐
│  me-stream    │          │    me-mux      │          │     me-net      │
│ 边下边播缓冲   │          │ 多轨交织 + 封装 │          │ HLS/DASH/HTTP   │
│ 与寻址        │          │ TS / fMP4      │          │ 自研 URL/AES/XML│
└───────────────┘          └────────────────┘          └─────────────────┘
        ▲  ▲                        ▲                          ▲
        │  └────────────┐           │                          │
        │        ┌──────────────┐    │                          │
        │        │    me-bt     │    │                          │
        │        │ BT 协议与调度 │    │                          │
        │        └──────────────┘    │                          │
        │                            │                          │
        └────────────┬───────────────┴──────────────────────────┘
                     ▼
        ┌──────────────────────────────────┐
        │  me-container  容器与裸流解封装  │
        │  TS / BMFF / MKV / Ogg / 裸流    │
        └──────────────────────────────────┘
                     ▲
                     │
        ┌──────────────────────────────┐
        │  me-core  基础类型（无算法无IO）│
        └──────────────────────────────┘
```

| crate | 职责 | 关键点 |
|---|---|---|
| `me-core` | 时间基/轨道/采样/字节读写/随机访问字节源 | 只有"数据形状"，没有算法与 IO |
| `me-container` | MPEG-TS / ISO BMFF / **Matroska（`.mkv` `.webm`）** / **FLV** / Ogg / 裸流（MPEG 音频、ADTS AAC、FLAC）的探测与解封装 | 探测只读头部，绝不读 `mdat`；封面这类大元数据块只跳块头不读载荷 |
| `me-decode` | 自研解码（AAC / MP3 / FLAC / Opus / **AV1 / VP8 / VP9 软解**）+ 平台硬解（H.264 / HEVC：macOS VideoToolbox / Windows Media Foundation + D3D11VA / Linux VA-API；AV1 另有 macOS 硬解）| 硬解优先、自研软解兜底；完全不依赖任何第三方解码库 |
| `me-mux` | 多轨交织 + TS / fMP4 / Matroska / FLV / Ogg / 裸流封装 + 形态转换 | 只搬字节，不重编码 |
| `me-net` | HLS / DASH / HTTP / 自研 AES / URL / XML | 不碰容器解析 |
| `me-bt` | bencode / 元信息 / 片选择 / 片存储 / 线协议 / tracker | **预留层**：只做协议编解码与调度，不做网络 IO（见 6.4 的边界） |
| `me-stream` | 把文件/协议的字节接进容器，提供播放缓冲与寻址 | 读哪里就上报播放头；BT 下载不在这里 |
| `me-cli` | 通信层端点（`zuvrust` 可执行文件） | 退出码与 NDJSON 是对外契约 |

> 图里没有画 `me-decode`：它只被 `me-cli` 的 `decode` / `stream` 用到，不在
> "取流 → 解封装 → 合并"这条主链路上（容器层与合并层完全不需要解码器，见第三章第 3 条）。

### 各层状态

| crate | 状态 | 测试 |
|---|---|---|
| `me-core` | 完成 | 47 |
| `me-container` | 完成（TS 188/192/204、ISO BMFF、fMP4 分片、**Matroska / WebM**、**FLV**、Ogg/Opus、裸 MP3 / ADTS AAC / FLAC） | 149 |
| `me-decode` | 完成（AAC / MP3 / FLAC / **Opus 全链**：CELT 与 SILK 两条编码路径 + 混合模式 + 冗余帧 + 两侧丢包隐藏与舒适噪声）；**AV1 硬解已接、自研软解已能出像素**（OBU / 序列头 / 颜色配置 / **整段非压缩帧头** / **瓦片切分与算术解码器（§8.2）** / **分区树（§5.11.4）** / **块级语法（§5.11.1/§5.11.5 + 系数）** ✅ 14 条真实参照流逐位精确 / **帧内预测（§7.11.2）** / **反量化 + 反变换（§7.12.4/§7.13）** / **环路滤波：去块（§7.14）+ CDEF（§7.15）+ 环路恢复（§7.17）** / **超分上采样（§7.16）** / **帧间预测（含复合、局部仿射与全局 warp、OBMC、interintra）** / **胶片颗粒合成（§7.18.3）** / **屏幕内容流：`intrabc`（§5.11.5）与 palette（§5.11.18/19）** ✅ 与 dav1d 逐像素一致）；**H.264 三平台硬解已接**（macOS VideoToolbox / Windows Media Foundation + D3D11 / Linux VA-API，共用 `h264.rs` 的解析层）；**HEVC 三平台硬解已接**（Main 8 位 4:2:0：macOS VideoToolbox / Windows D3D11VA / Linux VA-API，解析层 `h265.rs`，Linux 暂无 `/dev/dri` 真机验证）；**VP8 / VP9 自研软解已接**（Profile 0，8 位 4:2:0） | 515 |
| `me-mux` | 完成（交织、TS、fMP4、**Matroska/.mkv 封装**、**FLV**、**Ogg/Opus**、**裸 MP3**、Annex-B↔AVCC、Opus/VP9 配置盒） | 89 |
| `me-net` | 完成（HLS 全标签+LL-HLS、DASH+自研 XML、HTTP、自研 AES） | 104 + 2 |
| `me-bt` | 完成但**不在播放路径上**（见 6.4） | 88 |
| `me-stream` | 完成（增长文件源、HLS/DASH 接入、播放器） | 31 |
| `me-cli` | 完成（probe / mux / remux / download / play / decode） | 50 |

> 合计 **853 项**单测（另有 2 项 doc-test），全部不依赖网络与样例文件
> （HTTP 相关测试起本地 socket；需要外部码流的对比测试默认 `#[ignore]`，手工跑；
> AV1 那条链路自己合成 AV1 采样与 fMP4，所以不需要外部素材 —— 另有
> `AV1_REAL_FILE=<文件> cargo test -p me-cli --bin zuvrust -- --ignored`
> 拿真实素材把整条轨的每个采样都走一遍 OBU/序列头/整段非压缩头，把 36845 个瓦片组
> 与 `tile_info()` 逐一对照，把每个瓦片的算术流喂进熵解码器，并走完 36845 棵分区树
> 检查"恰好覆盖"；分区树那一趟在 debug 下要几分钟，建议加 `--release`）。


### 一条数据流长什么样

```
磁力（由下载引擎负责）/ m3u8 / mpd / 本地文件
        │
        ├─ 下载引擎（XferRust）：把字节写进文件 ─────┐
        ├─ me-net（HLS/DASH）：清单 → 分片计划 ─────┤
        └─ 本地文件 ───────────────────────────────┤
                                                    ▼
                                      Arc<dyn ReadAt>（随机访问字节源）
                                                    │
                                      me-container::probe / open
                                                    │
                                       Demuxer（统一接口，不知道数据从哪来）
                                                    │
                            ┌───────────────────────┴────────────────────┐
                            ▼                                            ▼
                    me-mux（交织 + 封装）                        me-stream（播放缓冲）
                            │                                            │
                            ▼                                            ▼
                    输出文件 / 分片                                 NDJSON 采样流给宿主
                                                                 + 播放头上报
```

**所有上层解析只认 `ReadAt` 这一个接口**。这是"边下边播"能成立的根基：
播放器读哪里，就把哪里的位置报给下载引擎；而容器层完全不知道数据来自磁盘、
HLS 分片还是另一个进程正在写的文件。

---

## 三、必须守住的硬约定

| # | 约定 | 为什么 |
|---|---|---|
| 1 | 时间一律**整数刻度 + 时基**，禁浮点秒 | 长片子上浮点累积误差足够让音画错开一帧 |
| 2 | 采样自带**完整时序**（pts/dts/duration） | 合并双轨要靠它交织，靠推算必然错 |
| 3 | `CodecId` 只描述"是什么"，**不含解码器** | 容器/合并/协议层完全不需要解码器 |
| 4 | 视频一律 **Annex-B** 字节流 | 统一形态，muxer 负责长度前缀与 Annex-B 的互转 |
| 5 | `extradata` 形态**随来源不同** | TS 出来是 Annex-B 参数集，MP4 出来是 `avcC` 载荷。硬统一会逼 TS→TS 重封装做无谓转换，出错即黑屏 |
| 6 | `MediaKind::as_i32()` 的 `0/1/2/3` 是**对外契约** | 宿主按整数分发，改名等于破坏宿主 |
| 7 | `ReadAt::read_at` 允许阻塞、允许短读，但**不许用错误表示"暂时没有"** | BT 边下边播时"等数据"是正常路径 |
| 8 | **不许增加任何第三方依赖**（无 tokio/reqwest/aes/url/xml 等） | "完全自研"是硬要求 |
| 9 | 注释与文档一律**中文**，讲"为什么" | 项目风格 |

### 关于第 5 条：extradata 的两种形态

```
从 MPEG-TS 解出来：  00 00 00 01 67 …（SPS）  00 00 00 01 68 …（PPS）    ← Annex-B
从 ISO BMFF 解出来： 01 42 00 1E FF E1 …（avcC 的载荷原字节）            ← avcC
```

解析层**如实报告**来源形态，转换由 muxer 负责（`me-mux` 提供
`annexb_to_avcc` / `avcc_to_annexb`）。判断来源形态用"能不能按该形态解析"，
不靠猜。

---

## 四、通信层契约

### 4.1 子命令

```
zuvrust probe    <输入> [--json] [--grow] [--size=字节]   探测容器与轨道信息
zuvrust mux      <输出> <输入>... [--json] [--progress]    合并成文件（输入个数不限）
zuvrust remux    <输出> <输入> [--json]                    换容器重新封装（不重编码）
zuvrust download <地址> [--out=路径] [--json] [--progress]  下载（HTTP / HLS / DASH）
zuvrust play     <输入> [--seek=秒] [--json] [--no-grow]    边下边播时给宿主喂采样 + 上报播放头
zuvrust version  [--json]                                  版本与支持的容器/协议

`--grow` / `--no-grow` 决定本地文件是否按"另一个进程可能还在写"的方式读
（默认：`play` 用增长模式、其它命令用普通模式）。`--size=字节` 告诉引擎文件的
**最终**大小（下载引擎从种子元信息里知道），这样 `moov` 在末尾的文件也能直接读。
```

通用选项：`--json`（输出压成一行）、`--log=<级别>`（日志走 stderr）、`--help`。

### 4.2 输出：NDJSON（一行一条 JSON）

为什么不是"一个完整 JSON 文档"：下载/播放是**流式**的，进度要实时吐给宿主；
攒成一个文档就得等任务结束，宿主界面上的进度条就没法动。

```jsonc
// 成功结果
{"ok":true,"result":{ ... }}
// 流式进度（`type` 是任务名：mux / download / playhead；宿主按它分发）
{"ok":true,"type":"mux","data":{"percent":42,"outputBytes":123456,"inputBytes":300000,"mediaTimeUs":1000000,"durationUs":2000000}}
// 失败（stderr，仍是单行 JSON）
{"ok":false,"error":{"kind":"protocol","message":"...","retryable":true}}
```

`kind` 是机器可读的分类（`io` / `container` / `bitstream` / `protocol` /
`unsupported` / `need-more` / `cancelled`），`retryable` 告诉宿主**要不要重试**。
只给文案的话，宿主只能靠字符串匹配判断"这是网络问题还是格式问题"，
而引擎的文案一改宿主就失灵。

`retryable` 的判据只有一条：**同一份输入重试有没有意义**。

| kind | 可重试 | 典型原因 |
|---|---|---|
| `protocol` | ✅ | 网络超时、连接被拒、TLS 失败 |
| `need-more` | ✅ | 数据还没到（BT 还没下到那一片、直播还没推上来） |
| `io` | ❌ | 路径不存在、权限不足、磁盘满（同一个路径重试永远不会成功） |
| `container` / `bitstream` | ❌ | 文件坏了、码流非法 |
| `unsupported` | ❌ | 这个格式/协议引擎不认 |
| `cancelled` | ❌ | 调用方主动取消 |

### 4.3 退出码（对外契约）

| 码 | 含义 | 宿主该怎么做 |
|---|---|---|
| `0` | 成功 | —— |
| `2` | 用法错误（子命令拼错、缺参数、不支持的操作） | **重试无用** |
| `3` | 输入不可用（路径打不开、容器认不出、码流非法） | **重试无用** |
| `4` | 临时失败（网络超时、BT 还没下到那一段） | **可以重试** |
| `5` | 引擎内部错误（bug 或环境缺东西） | 上报 |
| `6` | 调用方取消 | —— |

退出码与错误行里的 `retryable` **必须一致**：宿主可能只看其中一个，
两者打架就会出现"退出码说内部错误、JSON 说可重试"这种自相矛盾的信号。

### 4.4 能力探测

`zuvrust version --json` 返回支持的容器/协议/特性列表，宿主据此决定
界面上哪些按钮可点（而不是"点了再报错"）。

从按模块构建开始，结果里多了一个 **`modules`** 字段：它是这个二进制**实际
编译进来**的模块（`audio` / `video` / `mux` 的子集），与 `features` 一起由
同一份 `#[cfg(feature = ...)]` 清单生成。未编译的命令不会"消失"或报内部错误，
而是返回退出码 2 + 一句"需要用哪个 feature 重新构建"。`net` 不进 `modules`
数组：它体现在 `protocols`（无 `net` 时为 `[]`）与 `features`（无 `net` 时
不含 `download`），以及 URL 输入/`download` 命令的报错里。

---

## 五、构建与测试

```bash
cd ZuvRust
./scripts/build-modules.sh --release    # 默认三个模块全开
cargo test  --workspace                 # 全部单测（无外部依赖，不需要网络/样例文件）
cargo clippy --workspace

# JSON-RPC 服务契约（起真进程、按帧读写、含 mux 与 fMP4 流）
cargo test -p me-cli --test serve_contract
# 官方 JS SDK（零依赖；先构建 mux 引擎）
cargo build -p me-cli --no-default-features --features mux
node sdk/js/test/run.mjs --bin target/debug/zuvrust
```

`serve --stdio` 的协议与错误码以 `API.md` 为准；`API-CN.md` 是中文版。
它只做协议/并发/生命周期，任务仍然起子进程，所以裁剪构建也能用 `serve`。

### 5.1 按模块构建

四个模块各自是一个 Cargo feature，可以任意组合：

| feature | 编译进来的东西 | 典型应用 |
|---|---|---|
| `audio` | `me-decode/audio`（AAC / MP3 / FLAC / Opus 软解） | 纯音频播放/转换 |
| `video` | `me-decode/video`（AV1 / VP8 / VP9 软解、H.264 / HEVC 三平台硬解） | 视频播放器 |
| `mux` | `me-mux` 的封装器（probe / mux / remux / fMP4 转封装） | 下载器、合并工具 |
| `net` | `me-stream/net` → `me-net`（HTTP / HLS / DASH）＋ ureq / rustls / ring | 流媒体下载、URL 输入 |

`probe` / `play` / `serve` 属于基础层，任何组合都保留（本地文件照常处理）。
`net` 门控 `me-stream` 的网络栈：没有它时 `download` 命令返回退出码 2 并提示
`--features net`，`probe` 等命令的 URL 输入报"当前构建未包含网络模块"，
`version --json` 的 `protocols` 为 `[]`、`features` 不含 `download`。
`me-stream` 在 workspace 里声明为 `default-features = false`，需要网络的调用方
（me-cli 的 `net`、me-capi）显式打开 `features = ["net"]`；me-cli 的 `mux` 组合
因此**不**拖进 TLS/HTTP 栈（Linux release 实测 4.10 MB → 1.43 MB）。
`me-mux::convert` 不依赖 `mux` feature（视频解码也要用它做 Annex-B ↔ AVCC
转换），所以它始终很小；封装器才由 `mux` 门控。

```bash
./scripts/build-modules.sh --modules=video,mux --release  # 桌面端：视频解码 + 转封装，无 net
./scripts/build-modules.sh --modules=audio,video,net --release
./scripts/build-modules.sh --modules=all --release
./scripts/build-modules.sh --modules=audio,audio   # 报错：模块重复
```

**CI 的应用映射**（`.github/workflows/ci.yml` 的 `ENGINE_MODULES`）：

| 应用 | 模块 | 原因 |
|---|---|---|
| Lerxu 桌面端 | `video,mux` | 启用视频解码/播放，同时保留 probe / mux / remux；只读本地文件（不带 `net`，暂不含 `audio`） |

以后新增应用时改这一处（或矩阵里的 `modules`），产物名保持不变，宿主回填路径
就不用跟着改。手动触发工作流可以覆盖模块组合，用于验收 `audio` / `video` /
`mux` / `net` / 全量；非默认组合的产物名会带 `-audio-video-mux-net` 这类后缀，且
**只上传 Actions artifact、不进 Release**（Release 只收桌面端默认的 `video,mux` 产物）。
默认组合包含 `video` 时，四个原生平台会自动通过 `scripts/build-pgo.sh` 做 PGO 发布构建；
linux-arm64 交叉构建在 x64 runner 上无法运行训练，仍走普通构建。

### 5.2 版本入口

版本号只有一个运行时源：`me-core::ENGINE_VERSION`。CLI 的 `version --json`、
JSON-RPC `initialize` 与契约测试都读它；它自己有一条测试与工作区
`Cargo.toml` 的 `version` 严格对拍（照 XferRust 的 `xfer-types::ENGINE_VERSION`
做法）。发布版本仍以 `Cargo.toml` 为准（CI 从这里取 tag）。

SDK 的 `sdk/js/package.json` 必须与引擎版本一致；`sdk/js/test/run.mjs` 会把
`engine.version` 与包版本对拍，所以升级时漏改一边会直接失败。

`protocolVersion`（JSON-RPC 线上协议版本）是**独立**的，不跟引擎版本升级；
只有分帧/方法/错误码发生不兼容变化时才动它。

### macOS 沙箱的坑（必读）

在某些沙箱环境里，新链接出来的 Rust 二进制**未 ad-hoc 签名会被系统直接杀掉**，
症状是 `cargo test` 偶发 SIGSEGV（连 hello world 都崩）。这不是代码问题：

```bash
export RUSTFLAGS="-C link-arg=-Wl,-adhoc_codesign"
cargo test --workspace
```

### 测试输出

测试输出建议重定向到文件再 grep，直接打终端容易被截断：

```bash
cargo test --workspace > /tmp/me.log 2>&1; echo "exit=$?"; grep -E "test result|FAILED" /tmp/me.log
```

---

## 六、宿主集成

### 6.0 推荐入口：`serve --stdio`

常驻 JSON-RPC 2.0 服务，协议见 `API.md`，官方 Node 客户端见 `sdk/js/`。
它把"起进程、拼参数、逐行解析 NDJSON、区分进度/结果/错误、取消"全部收进 SDK；
任务仍然跑在子进程里，保留崩溃隔离。

```js
import { ZuvRust } from 'zuvrust-client'
const engine = await ZuvRust.start({ bin: '/path/to/zuvrust' })
const info = await engine.probe('movie.mkv')
await engine.mux('out.mp4', ['video.mp4', 'audio.m4a'], { onProgress: console.log })
await engine.close()
```

服务本身**不编任何媒体代码**：它只做协议、并发与生命周期管理，每个请求再起一个
`zuvrust` 子进程。所以纯 `mux` 构建也能提供 `serve`；`decode` 这类未编模块的
方法会返回 `1002 / unsupported`。

### 6.1 二进制放哪

按仓库既有约定（与 `xferrust` 完全一致），引擎二进制**源码不入宿主仓库、
产物回填到 `extra/<平台>/<架构>/engine/`**：

```
开发期：<仓库>/extra/{darwin,win32,linux}/{x64,arm64}/engine/zuvrust
打包后：<resourcesPath>/engine/zuvrust
```

宿主解析顺序与既有引擎相同（`src/main/utils/index.js` 的 `getEnginePath` /
`getEngineBin`）：开发期读 `extra/`，生产期读 `resourcesPath/engine`，
并优先使用用户数据目录里的副本以便热替换升级。

### 6.2 前端（Electron）

桌面端现在**统一走 `serve --stdio`**，不再由渲染进程 spawn 引擎：

```
渲染进程 EngineClient.vue
   └─ IPC (media-engine:*)
        └─ 主进程 MediaEngineService（单例）
             ├─ EngineApi（JSON-RPC 客户端）
             ├─ 合并 / 探测 / 转封装
             └─ EnginePlayer（API stream + 背压）
```

- 渲染进程只发 `probe/mux/remux/download/decode` IPC，进度经
  `media-engine:progress` 回来；超时/卸载用 `media-engine:cancel` 取消。
- 播放只在主进程：`EnginePlayer` 用 API `stream`，把原始 MEV1/fMP4 块写进
  `MediaStreamServer` 的响应体；seek = 取消旧流、按新位置再开一条。
- `decodeMode` / `threads` 作为 API 参数按流传给子进程，不再靠渲染进程拼
  `ME_DECODE` / `ME_THREADS` 环境变量。
- 具体落点：

| 位置 | 作用 |
|---|---|
| `src/main/engine/EngineApi.js` | 分帧 JSON-RPC 客户端（请求/进度/取消/原始流） |
| `src/main/engine/MediaEngineService.js` | 主进程单例、路径热替换、退出关闭 |
| `src/main/engine/ipc.js` | `media-engine:*` IPC 契约 |
| `src/shared/zuvrust/index.js` | 纯函数：二进制定位、进度归一化、解码偏好 |
| `src/main/playback/EnginePlayer.js` | API stream → HTTP 响应（元信息/背压/seek） |
| `src/renderer/components/Native/EngineClient.vue` | 合并/探测/转封装改走 IPC |
| `test/zuvrust/run.mjs` | 适配层 + `EngineApi` 真实契约测试 |
| `test/playback/run.mjs` | 播放数据通路（含背压、seek、播放头） |

**引擎缺失/版本过旧时直接报错**（不回退 ffmpeg，也不回退 CLI）：回退会把
"引擎坏了"藏起来，而且两条路径的产物形态会不一致。宿主提示里写明二进制
该放在哪里。

### 6.3 Android

同样只调二进制（`assets/zuvrust` 解包到应用私有目录后执行），
**不链接引擎代码**。Android 端可直接说 `serve --stdio` 的 JSON-RPC；
引擎升级不需要重新发版宿主。

### 6.4 与下载引擎的分工（重要边界）

**BT 下载由下载引擎（XferRust）负责，媒体引擎只负责播放。**

所以媒体引擎里**没有** BT 网络会话（不连 peer、不 announce tracker、不跑 DHT）。
"边下边播"是这样成立的：

```
下载引擎（另一个进程）──写──▶ 还在增长的视频文件 ──读──▶ 媒体引擎
                                        ▲                 │
                                        └── 播放头位置 ◀────┘
                                            （宿主转达给下载引擎）
```

- 媒体引擎用「增长文件源」读那个文件：请求的区间还没落盘就**阻塞等待**
  （只要文件还在长大就不算超时），超时才返回 `need-more`；
- `zuvrust play` 的输出里带**播放头**（字节偏移 + 时间），
  宿主把它转达给下载引擎，下载引擎据此把播放位置附近的片提到最前；
- `magnet:` 输入会被明确拒绝，并提示"磁力下载由下载引擎负责"。

这样两个引擎之间**没有共享内存、没有链接、没有私有协议**，
只有"一个文件 + 一条播放头提示"，各自可以独立升级。

### 6.5 前端实际调用的三个命令

| 场景 | 命令 |
|---|---|
| 合并音视频 / 串接分片 | `zuvrust mux <输出> <输入>... --json --progress` |
| 校验产物（必须同时含视频与音频） | `zuvrust probe <产物> --json` |
| 换容器（产物落到最终文件名） | `zuvrust remux <目标> <来源> --json` |

合并的输入清单**由引擎自己解释**，调用方只需按顺序给文件：

- 每个输入的角色（画面 / 声音）由**容器探测**决定，与文件名无关；
- 同角色的多个输入按**传入顺序接起来**（一个视频被切成 `标题-1-32080.m4s`、
  `标题-2-32080.m4s` 时，两段会接成一条连续时间轴），段与段之间按
  "上一段各轨的结束时间"平移，保证 `tfdt` 严格递增；
- 同一个文件同时含音视频（整片 mp4）时，那两条轨都取自它。

进度行：`{"ok":true,"type":"mux","data":{"percent":..,"outputBytes":..,"inputBytes":..,"mediaTimeUs":..,"durationUs":..}}`

`percent` 的分母优先取**输入总字节**（合并只搬字节，产物字节量与输入线性相关），
媒体时长做分母只在输入大小未知时才用 —— 分片式 fMP4 的 `mvhd.duration` 通常是 0，
拿它当分母会让进度条一直停在 0。

---

## 七、已知限制与后续工作

- **音画零点按"每个输入的第一条采样 `pts`"取**（2026-11-27 修）：以前按**轨**各取
  `dts`，带 B 帧的 H.264 第一帧 dts 是负的（解码延迟）⇒ 视频被整条推后一个延迟、
  音频不动，产物音画错开（ffmpeg 造的 25 fps 素材实测 80 ms，flv/ts/mkv 全中）。
  现在同一个输入里的两条轨减**同一个**零点（按输入各归零，多输入串接不受影响）。
- **MP4 的轨起点偏移用 `edts/elst` 空编辑补**（2026-11-27 修，0.2.4）：`stbl` 的
  采样表没有"轨起始偏移"字段，播放天然从 0 开始；晚开始的轨（带 B 帧的视频 dts 为负，
  基准被它拉走，音频于是晚 80 ms）必须写「空编辑（`media_time = -1`，时长 = 偏移）+
  正片编辑」两条。⚠️ **只写空编辑等于这条轨完全不播**（实测 PyAV/ffmpeg 一个音频包
  都解不出来）—— 这条第一次踩就是靠 `probe.py` 里音频直接 `None` 发现的。
  现在 mp4 与 mkv / ts / flv 一致（同一素材 v1+a1：两者都是 0.080 / 0.080）。
- AAC 的**编码预热（priming）帧仍会被播出来**：源 MP4 用 `elst` 裁掉的那 1024 个采样
  （≈23 ms）在合并后原样保留（各容器一致）。实际听觉上不可分辨，但与 ffmpeg 直接
  重封装相比音频内容整体晚 ≈23 ms；要彻底消掉得把源的裁剪量一路带到 muxer。
- 合并层不做**重编码**：输入编解码器不被目标容器支持时报错（`mux` 会在开工前
  就检查并拒绝），不静默产出坏文件。
- `remux` 需要目标容器支持该编解码器：TS 里 AAC 要带 ADTS、fMP4 里是裸帧，
  这个转换由 muxer 负责（已实现，TS→fMP4→TS 往返有测试）。
- 合并/转封装的输出容器：**fMP4（`.mp4/.m4s/.mov/.m4a`）、MPEG-TS（`.ts`）、
  Matroska（`.mkv/.mka`）、WebM（`.webm`）、FLV（`.flv`）、Ogg（`.ogg/.oga/.opus`）、
  裸 MPEG 音频（`.mp3`）、裸 FLAC（`.flac`）、裸 ADTS（`.aac`）**；
  `mux` 支持 `--fragment-ms=<毫秒>`（分片/簇时长）与 `--audio-only` / `--video-only`
  （轨选择：提取音轨 / 丢掉音轨）。宿主侧对应「设置 → 视频」的四项（合并格式 /
  分片时长 / 解码线程数 / **解码方式**三档：自适应 / 仅硬解 / 仅软解 → `ME_DECODE`，
  旧名 `ME_NO_HW` 仍等价于"仅软解"）。
  - **WebM 是 Matroska 的受限子集**：只允许 VP8 / VP9 / AV1 画面与 Opus 声音，
    其它编码在 `set_tracks` 阶段就明确报错（否则会产出"扩展名是 webm、浏览器
    打不开"的文件）。`DocType` 写 `webm`、版本号 2/2。
  - **`.flac` / `.aac` / `.ogg` / `.mp3` 只能装声音**：容器本身没有"轨"的概念 ⇒
    引擎自动只留声音（调用方不必再传 `--audio-only`），且只能装一条轨。
  - **`.flv`（`me-mux/src/flv.rs`）**：H.264 + AAC / MP3。
    - Tag 头里的**时间戳是 24 位大端毫秒 + 8 位扩展**（不是小端：这个字段的字节序
      曾经写反，用真实 FLV 逐 Tag 对过才定下来），视频 Tag 写 **DTS**，`pts - dts`
      放进 `CompositionTime`（SI24 毫秒）。
    - **每个 Tag 末尾的 `PreviousTagSize` 必须 = 11 + DataSize**，写错一个后面全乱。
    - H.264 采样要长度前缀布局，**采样里的 SPS/PPS 要剔掉**（只放在 sequence header
      的 `avcC` 里；重复出现会让部分解码器报"参数集不一致"）。
    - AAC 的 sequence header 是 `AudioSpecificConfig`，采样从 TS 来时要**剥 ADTS**；
      MP3 没有 sequence header，首字节只描述格式/采样率/声道。
    - `onMetaData` 的 `duration` 只能取调用方声明的时长（分片输入的 `mvhd` 常是 0，
      没有声明就不写这一项，写 0 会让播放器显示 0 秒）。
    - 读侧（`me-container/src/flv.rs`）同步支持：`probe` / `play` 直接读 `.flv`，
      解析 `onMetaData` 的 duration / width / height / framerate，H.264 轨按 `avcC`
      的长度前缀转 Annex-B，AAC 轨保留 AudioSpecificConfig，MP3 首帧补采样率/声道；
      产物用 PyAV（FFmpeg）独立验证过：真实 H.264 + AAC 素材 3 秒 → 解出 75 帧画面、
      132 帧音频，两段素材串接后 Tag 时间戳仍单调。
  - **Ogg（`me-mux/src/ogg.rs`）只有 Opus**：granule = **累计 48 kHz 采样数**，
    包的时长只看 TOC（`me_container::ogg::toc_duration`），**不看 `Packet::duration`**
    （跨容器重封装时它可能已被换算取整）；页 CRC 用 Ogg 自己的多项式
    （`0x04C11DB7`、不反射、初值 0），实现复用读侧那份；
    包长正好是 255 的整数倍时要补一个 0 段收尾；最后一页必须带 EOS ⇒ 写侧永远
    "压着上一页"，等下一批数据到了再落盘（内存里最多两页）。
    - 不做 **end trimming**：源文件末尾那点裁剪信息不在包时长里，产物解码出来
      最多多一个包的样本（≤ 120 ms）。对拍：3.000 s 的 Opus 源 → 产物解出 144648
      个样本（= 151 包 × 960 − pre-skip 312），比源多 648 个。
  - **裸 MP3（`me-mux/src/mp3.rs`）**：逐帧校验帧头后原样写出，**不加 ID3v2**。
    产物与输入的帧序列逐字节相同（CLI 测试按这个判）。
  - **FLAC in MKV 已支持**：`CodecPrivate` 要 `fLaC` 头形态，引擎内部是 `dfLa` 载荷，
    转换收在 `me-container/src/flac_config.rs`（唯一转换处，与 Opus 的
    `OpusHead`/`dOps` 同一条纪律），读入时规范化、写出时转回去。
- fMP4 封装支持 **H.264 / H.265 / AV1 / VP9 + AAC / MP3 / FLAC / Opus / AC-3**
  （各自有 `avcC` / `hvcC` / `av1C` / `vpcC` / `esds` / `dfLa` / `dOps` / `dac3` 配置盒，
  见 `me-mux/src/mp4.rs` 的 `write_stsd`）。
  - **MP3 与 AAC 共用 `mp4a` 采样条目**，靠 `esds` 里的 `objectTypeIndication` 区分
    （0x40 = MPEG-4 Audio、0x6B = MPEG-1 Audio）。MP3 **没有解码配置**
    （采样率/声道都在每帧的帧头里），所以它的 `extradata` 为空是**正常**的，
    esds 里也不带 DecoderSpecificInfo。读侧本来就按 OTI 把 `mp4a` 分成
    AAC / MP3 / AC-3，写侧补齐后两边才对称。
  - **AC-3 的配置盒 `dac3` 在 TS 与裸流里不存在**（采样率码、码率码、声道配置
    都写在每个 syncframe 的头里），而 fMP4 产物必须有它。`mux` 层在
    `Muxer::with_writer` **之前**（即写 moov 之前）从目标轨的第一帧读出来补进
    extradata，解析在 `me-container/src/ac3.rs`。
    ⚠️ **读那一帧必须按轨道号过滤**：解封装器吐出的第一条采样是按解码时间交织的，
    大多是**画面**那一条 —— 不加过滤就会拿视频帧去解 AC-3 同步字，报出
    "第一帧不是 AC-3"这种指向完全错误的结论（2026-10-05 实际踩到）。
  - **AV1 与 VP9 的采样不做任何转换**（原样搬）：AV1 本来就是 OBU 流（每个 OBU 自带
    leb128 长度），VP9 的压缩帧也没有起始码/长度前缀可言 —— 走 H.264/H.265 那条
    "Annex-B → 长度前缀"的路会以"找不到起始码"报错。
  - **Opus 的配置盒是 `dOps`（不是 `OpusHead`）**：两者字段**完全一样**，只差魔数与
    字节序（`dOps` 是**大端**，而且**不是 FullBox** —— 第 0 字节就是规范里的 `Version`，
    当成 FullBox 写会让后面所有字段整体错位 4 字节，而错位后读出来的采样率/声道数
    还都"像模像样"，属于典型的"能生成但解不了"）。全引擎统一用 `OpusHead` 形态：
    fMP4 读到的 `dOps` 在**读入时就地规范化**成 `OpusHead`（`me-container/src/opus_config.rs`），
    所以解码器只有一条路径；写 fMP4 时反过来从 `OpusHead` 生成 `dOps`。
  - **Opus 轨的时基必须是 48 kHz**：fMP4 里 Opus 的采样时长就是 48 kHz 刻度，输入时基
    不是 48000 时直接报错 —— 否则 `duration` 会被按别的单位解释，时间轴越播越漂。
  - **FLAC 的高采样率**（Hi-Res 的 96k/192k）装不进 `AudioSampleEntry` 那个
    16.16 定点字段（整数部分只有 16 位），此时写 0，真实采样率在 `dfLa` 的
    STREAMINFO 里 —— 解封装侧也从 STREAMINFO 读回来。
- **VP9 / Matroska 的两条已知缺口**（2026-10-05 接上 Matroska 解封装后更新）：
  `.mkv` / `.webm` 现在**读得进来**（`me-container/src/mkv.rs`），VP9 in fMP4 的验证也
  不必再绕道外部素材。但要注意两件事：
  1. **常见 WebM 没有 `CodecPrivate`** —— 那时 VP9 轨的 `extradata` 是空的，
     合并进 fMP4 会以"缺少 vpcC 配置"失败（这是**故意的**：宁可报错，也不要写一个
     profile / 位深猜错的 `vpcC` 出去）。要支持这类文件，得补"从第一帧帧头推导
     profile / 位深 / 色彩"的转换 —— 文档里那条 handoff 仍然有效。
  2. Matroska 的 VP9 `CodecPrivate` **就是** `vpcC` 的载荷，有它的文件零转换可用。
  - 另外 **Vorbis 还不支持**：引擎没有解码器、`CodecId` 里也没有这个变体。
    （FLAC-in-MKV 2026-10-25 已支持，见 `me-container/src/flac_config.rs`。）
    这个变体；后者的 `CodecPrivate`（`fLaC` 头 + 元数据块序列）与内部的 `dfLa` 载荷
    形态不同，转换还没做。两者都会**明确报错**（并指出是哪个 CodecID），不会静默跳过。
  - 字幕轨与非音视频轨**直接跳过**（`.mkv` 带字幕是常态）；一条能用的轨都没有时才报错。
  - `seek` 优先读 `SeekHead → Cues`（`CueTime` + `CueClusterPosition`）直接跳到目标之前
    最近的索引 Cluster；没有 `SeekHead`/`Cues` 或落点无效时，仍回退为"重头顺序扫到目标
    附近的关键帧"，保证一定能落在可用关键帧上。
- 分片 fMP4 的**索引**（2026-10-06 更新）：**每个分片带 `sidx` 了**（写在它的 `moof` 前，
  覆盖 `moof+mdat` 的字节数与这一段的媒体时长），播放器读一段就能建索引 ——
  seek 能精确落到分片边界，也不必等整条流读完才知道时长。仍**不写** `mehd` / `mfra`：
  `mehd` 在 `moov` 里（写 moov 时还不知道总时长，管道产物更没法回填），
  `mfra`/`tfra` 只能在收尾时追加（对管道没有意义）。所以"一眼知道整片总长"仍要看
  各段的 `sidx` 之和或扫全文件（AVFoundation 一次扫全文件、Chromium 边读边涨）。
  对"边下边播"没有影响（本来就是顺序读）。
- DASH 只支持 `SegmentTemplate`（`SegmentList` / 单文件 MPD 会明确报不支持）。
- HLS 直播是**快照**语义：不做时移、不做清单轮询刷新（重新打开即可追直播）。
- BT 下载不在本引擎内（见 6.4）：`me-bt` 保留了 bencode/元信息/片选择/片存储/
  线协议/tracker 的实现与 88 项测试，供下载引擎侧复用，但**播放路径不依赖它**。
- 合并时的起始时间归一化按"输入"做（不是按轨道）：同一个输入里音视频的相对
  偏移是真实信息（AAC 预热会让音频略早），不能抹掉。
- **多输入是"按段串接"**：第 i 段 = 画面序列的第 i 个 + 声音序列的第 i 个。
  段内**轮流**从每个输入各取一条采样（写成一个输入读完再读下一个，后读的那条轨
  会被整段堆进最后一个分片 —— 播放时前面大半段没有声音）。
  所以调用方要保证"同角色输入的传入顺序"就是正确的时间顺序（宿主的做法是按
  文件名里的分片序号排序）。同一个 stem 下若有多种清晰度的视频分片，引擎会
  把它们当成同一轨的不同分段接起来 —— 调用方应先挑定一个清晰度。
- **段间的时间轴平移是「按轨」的，不是"全片一个起点"**（2026-10-05 修）：
  每条输出轨各自接在**自己**上一段的末尾，段数不等时才不会把少的那一方推走。
  用全片最大末尾的写法在"一整条画面 + 三段声音"上会把第 2、3 段声音推到画面
  结束之后 —— 产物中间整整一段没有声音（`more_audio_segments_than_video_segments`
  钉住这条）。按轨平移下每条轨自己的 `tfdt` 仍然严格递增（fMP4 的硬要求是
  **每轨**递增，不是跨轨）。
- **`trun.data_offset` 的相对基准**（ISO 14496-12 §8.8.8）：写了 `tfhd.base_data_offset`
  就用它；否则（`default-base-is-moof`，或本 moof 的**第一个** traf）基准是
  **这个 moof 的起点**。B 站 / ffmpeg 都是这么写的（`data_offset = moof 长度 + 8`），
  引擎写出去的文件也照此办理。**把它当成"相对 moof 末尾"会让每个分片的数据整整
  错位一个 moof 的长度** —— 自产自销时读写一致、看不出问题，一读别人的文件就
  全是垃圾，最后一个分片还会直接读越界（报 `need-more`）。
- 封装器**直写产物**（`me-mux/src/sink.rs`）：`ftyp+moov` 之后每个 `moof+mdat`
  都是自包含的，没有任何字段需要回头改，所以内存占用只与"一个分片"有关，
  与产物大小无关。合并 2 GB 的视频不再需要 2 GB 内存。
- **裸流（`.mp3` / `.aac` / `.flac`）没有索引**：这三种输入都是首尾相接的帧序列，里面
  没有任何定位表，所以 `seek` 只能按"时间比例 ≈ 字节比例"插值（FLAC 的总样本数来自
  STREAMINFO、MP3 来自 Xing 头，而 ADTS **只能估** —— 它的帧头里既没有总帧数也没有
  码率字段，做法是在整段上取几个采样点量平均帧长），落点之后再**往后**同步到真帧头 ——
  因此给出的位置**只会晚、不会早，最多晚一帧**（实测 96 kHz FLAC 请求 250 ms 落到
  288 ms，那正好是第 6 帧的开头，从那里解出来的 PCM 与全长解码逐样本一致）。
  另外 AAC / MP3 这类**跨帧叠加**的编码从中间切入时，**落点那一帧**的解码结果与连续
  解码不同（解码器手里没有上一帧的尾巴），第二帧起逐样本一致。要更准只能建帧索引
  （Xing 的 TOC 表能把 MP3 的误差压到一帧以内）—— **没做，记在这儿**。
- **Ogg 容器（`.opus`）已接；Opus 解码器（CELT + SILK + 混合）已经整条通了，并且接进了
  引擎**：`decode --audio` 能把 `.opus` 写成 WAV（真实素材 228 s / 11406 包，与参考解码
  逐样本最大差 **1 个量化步长**、只有 0.02% 的样本不同）。
  - **CELT 这条链**：熵层、前端、比特分配、PVQ 组合数、细能量/归一化还原、频带形状
    （递归分裂 + θ 立体声 + 折叠）、反塌陷、**IMDCT 合成（自研混合基 FFT）+ 重叠相加 +
    后置滤波 + 去加重**都落地了（逐层与参考实现对拍），顺序整链解了真实素材的
    **全部 11406 帧**（228 s、2180 万样本逐样本比过）。官方向量 01/07/11 另通过了
    **RFC §6.1 的"解码器最终区间状态与编码器一致"**（6886 个包全对）。
  - **SILK 这条链**：熵层（包首标志、立体声预测、帧索引、激励脉冲）、参数重建
    （增益反量化、NLSF→LPC、pitch lag、LTP 参数）、核心合成（激励重建 + LTP + LPC）、
    立体声 MS→LR、**重采样（内部 8/12/16 kHz → 48 kHz）**、整合层（声道/采样率状态机 +
    交织）—— 前三层**逐位/逐样本**与参考一致（向量 02~06/12 共 8693 包 / 9769 帧），
    整链输出 **349 万个样点逐样本相同**（SILK-only 的 02/03/04）。
  - **整包层**：混合模式相加（CELT 侧 `start_band = 17`）、**冗余帧**（SILK 侧的包常带一段
    5 ms 的 CELT 冗余帧，要对 PCM 的首/尾 2.5 ms 做等功率交叉淡入）、模式切换时的 CELT
    状态复位 —— **全部 12 组官方向量（3078 万样本）逐样本对齐**，纯 SILK 的
    02/03/04 **逐样本完全相同（最大差 0）**，其余最大差 1 步。
  - **丢包隐藏两侧都已完成**：空载荷 / DTX、连续丢包、以及 **SILK ↔ CELT 的模式切换过渡**
    （`pcm_transition`：拿上一模式的隐藏帧做 5 ms 交叉淡入）。
    - **CELT 侧**（`celt_decode_lost`）：pitch 预测（pitch 搜索 + LPC 白化/合成 + 衰减 +
      TDAC）与噪声填充（`backgroundLogE` + LCG）。
    - **SILK 侧**（`silk_PLC_conceal` + `silk_CNG`）：LTP/LPC 外推 + 随机激励 +
      逐子帧衰减 + pitch 缓慢漂移，再叠一层舒适噪声。
    - 验收办法是给参考实现喂**同一套丢包图样**再逐样本比：**24 组 / 6071 万样本**，
      CELT 侧最大差 2 个量化步长，**SILK 侧逐样本完全相同（最大差 0）**；
      官方向量 08/09/10 因此**从"拒解"变成逐样本对齐**。
  - **没有已知残余了**：最后那处 `testvector10` 的偏差（模式切换处 5 ms CELT 冗余帧
    多一层高频振铃）已定位并修掉 —— 混合模式的**冗余帧长度读成了 `ec_dec_uint(8)`
    而不是 `ec_dec_uint(256)`**，参数是上界、不是位数；于是冗余帧长度与主数据的
    `celt_len` 一起偏，两种冗余帧都解到了错的字节上。修完 tv10 的 4606 帧全对。
  进度：容器 ✅ → 熵层 ✅ → CELT 前端/分配/PVQ/细能量/频带形状/合成/整链 ✅（含 §6.1）
  → SILK 熵层/参数/合成/重采样/整链 ✅ → 整包（混合 + 冗余帧）✅ → 接 `open_audio_decoder` ✅
  → 丢包隐藏（CELT + SILK）✅ → **12 组官方向量全部对齐**。
- 解码层的覆盖是 **H.264 / HEVC / AV1 / VP8 / VP9（视频）+ AAC / MP3 / FLAC / Opus（音频）**：音频全是
  自研实现，视频是"**硬解优先 + 自研软解兜底**"（HEVC 目前只有硬解，HEVC Main10/HDR、
  码流中途分辨率切换、依赖型切片段尚未支持）。
  FLAC 拿系统解码器做逐样本比对（与原始 WAV 差 0 才算过），MP3 与参考解码器逐样本
  最大差不到 1 个 16 位量化步长；Opus 同口径（见上一条）。
  **Opus 的容器侧已经接上了**（`ogg`：`.opus` 能 `probe`、能 `play`、轨道参数与时长都对），
  解码器三条路径（CELT-only / SILK-only / 混合）连同两侧的丢包隐藏都已落地并接进
  `open_audio_decoder`（`decode --audio` 能写 WAV）。
- **AV1（2026-09-29 起）**：容器与 mux 侧早就通了（`av01`/`av1C`、OBU 原样搬），
  以前缺的只有解码。现在分两条后端：
  - **硬解**：VideoToolbox（`CMVideoFormatDescriptionCreate('av01')` + `{"av1C": …}`
    采样描述盒）。**Apple 只从 M3 起提供**，所以这一档只在 M3 及以后的机器上生效。
  - **自研软解**（`me-decode/src/video/`）：分层推进中，**已完成 OBU 层、序列头/
    颜色配置、整段非压缩帧头、瓦片切分与多符号算术解码器** ——
    帧头部分含身份/显示行为、参考帧索引与 `set_frame_refs`、帧尺寸与渲染尺寸、超分、
    插值滤波标志，再加上参数段（`tile_info()`、`quantization_params()`、
    `segmentation_params()`、delta_q/delta_lf、`loop_filter_params()`、`cdef_params()`、
    `lr_params()`、`read_tx_mode()`、`frame_reference_mode()`、`skip_mode_params()`、
    全局运动、胶片颗粒）与收尾的 `byte_alignment`/`trailing_bits`；带一份参考帧状态
    （`RefFrameStore`，含 `SavedFrameState`：环路滤波 delta / 分割特征 / 全局运动
    这些"没写就沿用上一帧"的项）。`tile.rs` 按 `tile_group_obu` 切出每个瓦片的
    算术流（含 `le(TileSizeBytes)` 小端尺寸字段），`entropy.rs` 是 §8.2 的完整
    符号解码器（`init_symbol` / `read_symbol` / `read_bool` / `read_literal` /
    `exit_symbol` + CDF 自适应）；`partition.rs` 是 §5.11.4 的分区树
    （`PartitionW*Cdf` 与 `MiSizes` 邻居上下文、超块扫描、`Partition_Subsize` 递归、
    `MiSizes` 全网格）。
    这条链路现在已经是**一条完整管线**（语法 → 预测 → 变换 → 环路滤波 → 输出），
    逐层内容见下面的 M5、超分上采样与胶片颗粒三条。屏幕内容流的 `intrabc` 与
    palette 已在 2026-10-01 补齐并对拍通过（见下）。
    未实现的分支一律**如实报错**，不产黑帧（错误文案里带真实读到的序列头、
    最近一帧摘要与瓦片摘要，含瓦片网格、`base_q_idx`、"分区树切成 N 个块"）。
  - **熵层的验收口径**（别自我安慰）：`read_symbol` 靠**两份独立实现对拍** ——
    `entropy.rs` 末尾的固定向量是先照规范用 Python 另写一份解码器
    （`/tmp/av1_entropy_ref.py`）算出来的：同一段确定性数据、同一份 CDF（直接取
    规范里的真实 `Default_Partition_*` 表），两边必须给出一样的符号序列、一样的
    自适应后 CDF、一样的位位置。真素材上验的是"核心不变量（每次读符号后
    `SymbolValue < SymbolRange`）+ 位记账（读满一个瓦片后位置正好等于字节数）"。
    **`exit_symbol()` 的硬验收要等块级语法做完**：它检查瓦片末尾的 trailing bits，
    只有按真实语法把算术流消耗干净，那个位置才落在编码器写下的 trailing 上。
  - **分区树的验收口径**：**恰好覆盖**（瓦片里每个 4×4 位置被写且只被写一次）
    + **大瓦片遍历完分区树后算术流还剩着位**（分区符号只占一小部分）。
    这两条抓的是 `Partition_Subsize` 表、`hasRows/hasCols` 边界、CDF 上下文
    （`MiSizes` 邻居形状）这三处最容易错的地方。
  - **真实素材验收（2026-09-29）**：拿一份 B 站 1080p AV1 素材（20 分钟、1228 s）
    把整条轨走了一遍：
    - OBU/序列头：**36845 个采样全部切成 OBU**、246 个序列头；序列头与容器 `av1C`
      记录（profile 0 / level 4.0 / 8bit 4:2:0）和 `probe` 的尺寸（1920×1080）三方一致。
    - 帧头：**55758 帧全部解析成功**，每帧都解析出 1920×1080（帧间帧的尺寸是从参考帧
      继承的）；**显示顺序的 `order_hint` 在 36845 个显示帧上 0 处不连续**（模 128 连续），
      唯一 5 处跳变都是编码器自己在关键帧上把计数重置为 0（严格周期，每 10896 帧一次）。
      这条流是**分层 B 帧金字塔**：18913 个隐藏帧（`show_frame = 0`）拿"未来"的 order hint
      （32/16/8/4/2…），再由 18913 个 `show_existing_frame` 按 0,1,2,3… 显示出来。
    - 参数段（M2.5/M2.6）：非压缩头长度 **8..224 位**（含收尾）且**每帧的收尾检查都过**；
      **36845 个瓦片组与 `tile_info()` 自洽**（按声明的瓦片长度切分，正好用完整段数据）；
      **18913 个 `OBU_FRAME_HEADER` 的载荷恰好用完**（`trailing_bits` 收尾）；
      瓦片网格全片一致（1 列 × 1 行）；`base_q_idx` 36..208、`tx_mode` 恒为
      `TX_MODE_SELECT`、CDEF 阻尼 4 或 5、11814 帧开环路恢复 —— 这些值全都落在合理范围，
      反过来证明位读正确。
    - 熵层（M3）：**36845 个瓦片组全部切分成功**（每帧一个瓦片，与 `tile_info()`
      对得上；瓦片字节数 15..65931），每个瓦片的算术流都能 `init_symbol`；
      抽样的瓦片"读满整条流"后**位置指示器正好等于字节数**（16/16），
      且每次读符号都满足 `SymbolValue < SymbolRange`。
      这条流是**单瓦片**编码，所以瓦片组的强度主要来自"长度累加正好用完 + 对齐"。
    - 分区树（M4a）：**36845 棵全部"恰好覆盖整个瓦片"**（0 个 4×4 位置漏掉），
      合计 1.87 亿个树节点、2.5 亿个叶子块，最大深度 5，平均每棵 5082 个节点；
      分区类型分布是典型的真实编码器形状（NONE 39% / SPLIT 25% / HORZ 13% /
      VERT 8.7%，另有 3:4 与 1:4 分区）；3266 棵大瓦片（≥8 KiB）遍历完分区树后
      **全都还剩着算术流**（最小 47123 位）。
    - 块级语法（M4b）：真素材上 `decode_block` 与分区叶子**一一对应**（0 缺口、0 冗余），
      位记账三层自洽（块级 = 模式 + 残差、残差 = 系数）。
      **`exit_symbol()` 的硬验收改用「应有消耗位」这个精确整数判据**：消耗位必须
      **恰好**等于「瓦片里最后一个 `1` 的位置」（推导见
      `me_decode::video::entropy::required_consumed_bits`）。当前
      `tools/av1probe/samples/` 里 **14 条真实编码器（libaom）写出来的参照流全部
      逐位精确吻合**（16×16 / 32×32 / 64×64，含残差非零与进 Exp-Golomb 的形态；
      常驻回归测试 `bundled_probe_streams_pass_exit_symbol_exactly`）。
      ⚠️ 这条结论**推翻了此前那句"帧内帧多读约 9%"**：它是判据自己抄错了扫位顺序
      （取到"末字节最高位那侧的 `1`"而不是整段最后一个 `1`），于是 14 条流被整齐地
      误报成"少读 1~6 位"。判据改正后一条都不差。更长的 1080p 真素材需要
      `AV1_REAL_FILE`（仓库里没有），待复跑确认。
      新增一道守卫：**128 张默认 CDF 表全量校验**（严格递增、末项 `1<<15`、计数器 ≤32）
      + 全部扫描表是 `0..n` 的排列 —— 表是机器从规范抽取的，这两条能兜住抽取/手抄错误。
    - **M5（像素重建）已完成**：帧内预测（§7.11.2，含 `filter_intra` / 边滤波 / CFL）
      → 反量化 + 反变换（§7.12.4 / §7.13，19 个 `tx_sz` × 16 个 `tx_type` + 逆 WHT）
      → 环路滤波（去块 §7.14 → CDEF §7.15 → 超分上采样 §7.16 → 环路恢复 §7.17）→ 帧间预测（参考帧管理 /
      运动矢量 / 复合（平均·楔形·距离·差分）/ 局部仿射与全局 warp / OBMC / interintra）
      → 输出色彩转换；`av1.rs` 把它们接成完整帧管线
      （`decode_tile` → `filters::decode_frame_wrapup` → `nv12_frame`）。
      `intrabc` 与 palette 于 2026-10-01 补上（见下），至此规范 §7.11 的预测工具全齐。
    - **像素级验收（不依赖参考解码器）**：`#808080` 那三条参照流（16/32/64）解出
      **8064 个采样全部等于 128**（该颜色恰好等于帧内 DC 预测的默认值 ⇒ 残差恒为 0，
      回归测试 `bundled_probe_flat_gray_samples_reconstruct_to_128`）；
      10 条带非零残差的平坦流解出 **30 个平面全部像素级平坦**、色度恒为 128；
      四象限流解出 `[16, 160, 64, 240]` 四个各自完全平坦且互不相同的象限
      —— 反量化/反变换/分区边界/邻居推导任何一处偏差都会破掉。
    - **胶片颗粒合成（§7.18.3）补全（2026-10-01）**：参数（§5.9.30）读全，点表与
      自回归系数都留下，`update_grain == 0` 走 `load_grain_params(ref_idx)`；合成按
      §7.18.3.2/3/5/6 实现（模板 82×73 / 色度 44×38、32×32 块混合、`overlap_flag`
      加权、`clip_to_restricted_range`）。**只作用于输出帧** —— 参考帧槽存的是加颗粒
      之前的 `LrFrame`，`show_existing_frame` 按槽里保存的参数补颗粒。
      验收走 `tools/av1ref/`（对拍 dav1d）：libaom 的 **16 组 `film_grain_test_vectors`**
      （覆盖 `ar_coeff_lag` 0/2/3、`num_y_points` 1~14、`num_uv_points` 0~9、
      `chroma_scaling_from_luma`、`overlap_flag` 0/1、`clip_to_restricted_range` 0/1、
      `grain_scale_shift` 0/1/2、`cb,cr_mult/luma_mult/offset` 非默认值，以及
      **`update_grain = 0`** 从参考槽继承参数）、`--denoise-noise-level`、
      **10 位（`--bit-depth=10`）**、以及一条 **alt-ref 流（40 帧里 13 个
      `show_existing_frame`）**，在 `--grain=1` 下 **Y/U/V 三平面全部逐像素一致**；
      把参考端的颗粒摘掉（`--grain=0`）则出现 88~94% 的差异 —— 反证颗粒确实生效。
    - 这条验收暴露了 5 个合成测试抓不到的错误：① `initial_display_delay_present_flag`
      在 `timing_info_present_flag = 0` 时**也要读**（写进 timing 分支里就整体少读一位 →
      1920×1080 被解成 "10bit mono、6×1792"）；② profile 2 非 12 位时色度是 `(1,0)`
      且**不读位**；③ BT.709+sRGB+identity 那条分支**不 return**，末尾的
      `separate_uv_delta_q` 仍要读；④ `show_existing_frame` 的 `order_hint` **不从位流读**，
      要取 `RefOrderHint[frame_to_show_map_idx]`；⑤ **两种 OBU 的收尾不同** ——
      `OBU_FRAME_HEADER` 用 `trailing_bits()`（一个 `1` + 补 `0`），`OBU_FRAME` 用
      `byte_alignment()`（后面接字节对齐的瓦片组）。第 ⑤ 条的铁证：这种帧的载荷是 1 字节
      `0xc8` = `1`（show_existing）+ `100`（槽 4）+ `1000`（trailing）。
    - **超分上采样（§7.16）补全（2026-10-01）**：`use_superres = 1` 时编码器把一帧
      **横向压窄**再编（`FrameWidth = UpscaledWidth * 8 / superres_denom`），解码端在
      **去块 → CDEF → 上采样 → 环路恢复** 之间把它拉回去。实现了规范的横向 8 抽头
      **规范化**滤波器（`Upscale_Filter[64][8]`）、`stepX` / `err` / `initialSubpelX`
      定点推进与"按帧边复制"的边界钳位；输出帧按 `UpscaledWidth` 开（环路恢复随后作用在
      拉宽后的帧上，参考帧槽存的也是拉宽后的帧）。验收走 `tools/av1ref/`：
      `coded 宽是 8 的倍数`的四条（648→432 / 648→576 / 1920→1280 / 640→320，含 `stepX`
      非整倍数的路径）在 `--grain=1` 下 **Y/U/V 逐像素一致**。
    - **屏幕内容流：`intrabc` 与 palette 补齐（2026-10-01）**：`intrabc` 走
      §5.11.5 的 `use_intrabc`（`refIdx = -1`、参考就是当前帧已重建的部分）：
      解析侧复用 `find_mv_stack` / `assign_mv`（邻居里的 intrabc 块
      `RefFrames[..][0]` 也是 `INTRA_FRAME`，正是候选来源），像素侧在
      `inter.rs::predict_intrabc`（先算整块再写回 —— 源与目的同一份像素；
      `mv_scale` 的参考尺寸取 `FrameWidth/UpscaledWidth` 那一档，缩放恒为 1；
      裁剪边界换成 `MiCols*MI_SIZE` / `MiRows*MI_SIZE`）。palette 走
      §5.11.18/19 的颜色表与索引图，Y/UV 可各自独立（`pal = (0,4)` 合法），
      像素侧在 `intra.rs::predict_palette`（含索引图残差与 `get_palette_color_context`
      的局部频率重排）。验收走 `tools/av1ref/`：libaom 640×360 / 1280×720 的
      `--intrabc` 流（1280×720 另有一条 4 帧流）与 `--palette` 三条在 `--grain=1`
      下 **Y/U/V 逐像素一致**；反证用 `AV1_NO_INTRABC=1`（整块拷贝不做）——
      720p 首帧色度立刻差 81%，说明这条流真的在用 intrabc。
    - 这条验收暴露了 2 个合成测试抓不到的错误：① **帧间块（含 intrabc 拷贝块）
      也必须标 `BlockDecoded`** —— 规范 `transform_block` 的收尾循环把覆盖到的
      4×4 标成"已重建"，漏标时后面帧内块的 `haveAboveRight` 会把真实的上右样本
      丢掉（边沿退化成"复制一整列"，再顺着 DC 预测逐块扩散；640×360 intrabc 流
      亮度曾差 5.16%）；② **intrabc 的色度尺寸要按 `plane_residual_size` 走**
      —— intrabc 块在 `RefFrames` 网格里是 `INTRA_FRAME` ⇒ `compute_prediction`
      必走 `someUseIntra` 那一支 ⇒ `predW/predH = num4x4W*4 / num4x4H*4`，
      子 8×8 的块（4×4 / 8×4 / 4×8）色度被钳到 4×4（整个 8×8 亮度单元的色度由
      右下角那块预测）；按"亮度尺寸 >> sub"只写左上 2×2，剩下的像素永远停在 128
      （而且会被后面的 intrabc 拷贝沿参考链放大成同一形状的洞）。
    - **整轨解码验收 + 一个真 bug（2026-10-01）**：以前只验过解码顺序前 7 帧
      （`--count=8` **只认等号形式**，写成 `--count 8` 会被静默忽略 ⇒ 整轨跑），
      把 B 站 ASMR 1080p **整条轨**跑下去才发现第 34 个带瓦片的帧会越界。
      根因是 `coeff.rs::CoeffContexts::reset_block` 的**色度清范围**算错：规范
      `reset_block_context( bw4, bh4 )` 清的是 `MiCol >> subX .. ( MiCol + bw4 ) >> subX`
      （下界取整、上界取整），旧实现写成"`bw4` 是奇数就一格都不清" ⇒ `bw4 = 1`、
      `MiCol = 311` 的 4×4 跳过块漏清 1 格 ⇒ 该列残留上一个变换块的 `level`
      ⇒ `txb_skip` 选错上下文（`skip_ctx` 7 → 8）⇒ 整条算术流从那里起错位。
      定位靠 §"符号级对拍"那套：`AV1_TRACE_SB` 定超块 → libaom 逐符号 diff 找到
      首个分叉符号（值相同、CDF 不同 ⇒ 上下文问题）→ 两边变换块级 trace 对齐到
      具体 txb → `AV1_TRACE_CTXW` 的 `pub/rst` 追出"谁写了这个槽位"→ 给 libaom 的
      `av1_reset_entropy_context` 加清除插桩，一眼看出**它清了、我们没清**。
      修后：第 33 帧 **330196 个符号**、第 61 帧 **8712 个符号**与 libaom
      **逐符号完全一致**；`--count=120` 全通（约 0.81 s/帧，1080p release）。
      回归钉子：`reset_block_clears_the_chroma_slots_the_spec_range_covers`。
    - **像素级验收：两处 OBMC bug（2026-10-01 下半场）**。真素材（B 站 ASMR 1080p）
      与 `aomdec` 逐样本比对，帧 1 差 183 个、帧 2 差 584、**且逐帧放大**。
      用"**外科式中和实验**"（两边同时关掉同一个工具，见
      `tools/av1ref/probe_neutralize.py`）一刀切开：**两边同时关 OBMC ⇒ 帧 1 归零**。
      根因两条，都在 `inter.rs`：
      1. **OBMC 邻块预测的插值滤波器取错了对象**：规范 §7.11.3.4 的
         `block_inter_prediction` 用 `candRow/candCol` 查 `InterpFilters[candRow][candCol]`，
         OBMC 传的是**邻居块**坐标 ⇒ 要用**邻居自己的**滤波器，我们原来用了当前块的。
      2. **`get_plane_residual_size >= BLOCK_8X8` 这个门被当成了整体早退**：规范把它写在
         `if ( AvailU )` 内部，libaom 的 `av1_skip_u4x4_pred_in_obmc(bsize, pd, dir)`
         返回 `dir == 0` —— **只挡上边那一条**，左边无条件做 ⇒ 我们漏掉了子 8×8 色度的
         **左边整条**叠加。
      修后：**帧 0/1 逐样本完全一致**，帧 2~19 稳定在 **26~53 个样本、`max` 恒为 1**
      （约 0.001%，且**不再逐帧放大**）。`cargo test --workspace` = 874 passed / 0 failed。
      顺带纠正两个**会骗人的测量口径**（都写进了 `tools/av1ref/README.md`）：
      `aomdec --i420` 是**平面式 I420**、我们写 **NV12**（整块比对必错）；
      块轨迹是**解码序**、落盘帧是**显示序**（B 金字塔下 `--count=3` 有 8 段块轨迹），
      必须按 `order_hint` 对齐。残差归因见 `me-decode/src/video/mod.rs` 抬头。
    - **性能（2026-10-01 晚）**：先量差距 —— **同一台 Intel 机上 dav1d 单线程 11.4 ms/帧
      （88 fps）、8 线程 4.9 ms/帧（203 fps）**，我们优化前是 ~1017 ms/帧。
      也就是说"AV1 只能在 M3+ 上实时"这个说法**不成立**：差距全在实现里
      （dav1d 靠 SIMD 内核 + row-mt 线程架构）。六轮下来压到 **~360 ms/帧（单线程）/
      ~300 ms/帧（8 线程）**，即 **2.8 倍**（`decode --count=120` 的墙钟 136.7 s → 44 s）。
      ⚠️ **测量口径**：这台机器**既不能信墙钟、也不能信 `user` 时间**（后者随 CPU 频率
      缩放波动，同一二进制两次实测 40.67 s / 31.19 s，差 30%）。唯一稳的做法是
      **两个二进制交替各跑 N 轮、比 `min` 与中位数**（用引擎自报的 `elapsedMs` 就够）。
      六轮的内容：① 诊断开关一次性缓存、`box_filter` 可分离滑动和、去块一次读进样本窗口、
      中间缓冲全放栈上、CDEF 与环路恢复按行并行（`ME_THREADS=n`，1 = 串行）；
      ② 手写 AVX2 内核（`video/simd.rs`，运行时探测、`ME_NO_SIMD=1` 可关）：
      MC 的整数相位/不缩放快路径 + 8 抽头横纵向 3 个内核；
      ③ **CDEF 的 SIMD**（一行 8 个通道一次算完，CDEF 从忙时 33% → 1.8%）；
      ④ **去掉每帧的整帧拷贝**（超分关时上采样就是恒等映射 ⇒ 直接搬帧；环路恢复的
      输出按块写满，不再预拷）+ **帧缓冲池**（`video/pool.rs`）；
      ⑤ **去块并行**（`video/deblock.rs`：pass 0 只碰 4 行 ⇒ 按行带切、pass 1 只碰 4 列
      ⇒ 按列带切，四种线程数 + 串行输出逐字节相同）；
      ⑥ **`inter` 去掉逐块堆分配**（`block_inter_prediction`/`warp::block_warp` 改成
      写进调用方缓冲，缓冲由 `BlockCtx` 每瓦片持有一份）；
      ⑦ **去块的 SIMD**（`simd::deblock_edge4`，2026-10-02：一条边的 4 条平行线一次滤完，
      竖边读入/写出各做一次 4×8/4×4 转置，掩码与逐线分支全用通道掩码融合；
      去块占忙时 6.4% → 4.2%，单线程整帧 **1.06x**）；
      ⑧ **反变换的去分配 + SIMD**（`simd::inv_txfm_rows`/`inv_txfm_cols`：先干掉
      `permute` 的逐行 malloc 与逐块 `vec![]`（1.051x），再按 4 条平行线一组向量化
      （i64×4；做了值域分析：乘法输入 ≤ 2^19.5 ⇒ `mul_epi32` 精确、积和到 2^32 ⇒
      必须 i64 通道），反变换占忙时 8.7% → 4.6%、合计 **1.15x**。踩坑：辅助函数漏写
      `#[target_feature(enable="avx2")]` 会让每条 intrinsic 变成函数调用、反而慢 47%）；
      ⑨ **环路恢复的"每块重算/每样本重查"**（`box_filter` 的 `a2` 除法换 256 项常量表、
      `get_source_sample` 的钳位/stripe 判定从逐样本改逐行、恢复单元几何每平面算一次、
      `RESTORE_NONE` 与各滤波器输出改按行写；LR 占忙时 25% → 11%，单线程整帧 **1.07x**）；
      ⑩ **帧间预测写回路径去逐像素 `dst.set`**（六条写回路径 + intrabc 统一改按行落盘，
      两条纯钳位路径走新的 AVX2 `store_row_clamped`（min+packus+16 字节写）；
      `compute_prediction` 占忙时 ~11% → ~6%，单线程整帧 **1.11x**）；
      ⑪ **MC/OBMC 的 scratch 复用 + `project_frame` 常量外提**（MC 的横向中间量从
      "每次调用 memset 16KB 的栈数组"改成瓦片级复用；OBMC/intrabc 的逐块 scratch
      改为复用；`project_frame` 把每格重算的 7 个目标帧常量提到循环外。
      8 线程 **1.11x**，≈211 ms/帧）。
      ⑫ **MC 横向内核换 16 位通道**（`mc_horiz16_8bpc`：8bit 的 `Σ|coef|·255 = 32640`
      装得进 i16，一次 16 个输出；10/12bit 仍走 i32。8 线程 **1.07x**，≈187 ms/帧）。
      ⑬ **环路恢复按 64 像素一档处理**（2026-10-03，`lr::LR_CHUNK`）：原先按 **4×4 块**
      调用，`box_filter` 的 A/B 滑动和把同一批样本重复算 **4~6 倍**、每 16 个像素付一次
      函数调用 + 定长缓冲清零。一档 64 像素后（2 的幂 + 恢复单元 ≥64 且对齐 ⇒ 一档必在
      同一单元内；钳位是逐样本语义 ⇒ **逐位不变**）滤波阶段 8 线程 **46 → 32 ms**、
      整帧交替 A/B **≈1.10x**。顺带把 row-mt 的等待从 `yield` 改成 20µs 短睡（≈1.03x）。
      ⑭ **row-mt 语法阶段不再重复预测**（2026-10-03 晚，`block.rs` 帧间分支）：row-mt 的
      "语法阶段"本应只记工单、不写像素，但 `compute_prediction` 那处调用**没判 `recording`**，
      于是整帧预测被算了两遍（第二遍覆盖第一遍，第一遍纯属白跑）—— 这就是 row-mt 一直
      比 inline 慢 ~28ms/帧的根因。加一个 `!recording` 的守卫后 `RMSTAGES` 的 `syntax=`
      从 58~61ms 降到 **16~38ms**；同一窗口交替 A/B：row-mt 并行 **9613 → 6715 ms**
      （36 帧 8 线程，**1.33x**），并**第一次快过 inline**（6715 vs 7255）。默认路径不受
      影响（旧/新二进制默认输出**逐字节相同**），调色板 flush 路径照旧就地预测。
      ⚠️ 提醒：**8 线程相对单线程仍只有 ~1.45x** —— 单线程里串行核心（熵+预测+
      变换+簿记）≈ 100 ms、并行滤波 ≈ 30 ms。要摸到 30fps（33 ms/帧）还差 ~4x，
      关键在把**帧级流水 + 剩余内核 SIMD**（row-mt 已可开：`ME_ROW_MT=1
      ME_ROW_MT_PAR=1`）。
      ⑮ **row-mt 记录体瘦身**（2026-10-03 深夜）：第 ⑭ 刀之后语法阶段仍恒比"纯语法"
      （`AV1_SYNTAX_ONLY=1`）慢 ~1.8x，差额就是**记录**。两处根因：
      （a）`coeffs` 里的 `quant: [i32; 1024]` **栈数组** —— `levels_out=Some` 时它必须真物化
      （LLVM 生成逐元素 store 而非 `memset`，**~2µs/次**、一帧 3 万块 ⇒ 几十 ms）；
      改成 `TxScratch` 里的**复用缓冲**，每次只 `fill(0)` `min(w*h, MAX_TXB_COEFFS)` 个
      （真素材平均不到 100）。
      （b）`push_txb` 按 `w*h` 整段拷 —— 有效长度其实只有 `min(w*h, MAX_TXB_COEFFS)`
      （64 尺寸的变换只把系数放在左上 32×32），写入/读取两侧统一截断。
      同窗口交替 A/B：row-mt 并行 **6134 → 4106 ms ≈ 1.5x**（两轮独立测得 1.369x / 1.493x）。
      **⚠️ 又一个反直觉的实测**：本机 **8 线程不如 4 线程**（1→5973、2→4678、
      **4→4301**、8→4678 ms）—— 4 物理核 / 8 逻辑核，而并行回放的有效并行度只够 ~8 路。
      调优时 `ME_THREADS=4` 更稳。
      ⑯ **并行回放的"同带左邻列"依赖改为条件性**（2026-10-04 凌晨）：作业图里那条
      `deps[2]` 本来只为**帧内预测的左邻读取**而画，却**无条件**加上 ⇒ 一条带内的
      15 个列作业串成一条链、有效并行度被压到"对角线上 ~8 个"。而**纯帧间块不读当前帧
      像素**（预测来自参考帧；`warp` 的样本只从**邻居的 MV** 估计、语法阶段就填好了），
      所以整列纯帧间时那条边可以省（判据 `reads_cur_frame`）。
      实测：4 线程 **0.995x（无收益）**、8 线程 **1.085x**。4 线程总时间没变，但
      **worker 利用率 74.9% → 83.8%、回放作用域 28.3 → 23.7ms** —— 回放确实变快了，
      只是 4 线程的瓶颈已转移到别处（串行 `syntax` ≈15ms、并行 `filters` ≈31ms）。
      **这一刀是为更多物理核准备的。** 另：整轮耗时里的 ~19ms/帧缺口是**落盘 IO**
      （36 帧 nv12 ≈112MB），不是解码开销。
      ⑰ **record 阶段直写 arena**（2026-10-04 凌晨）：第五刀之后语法阶段仍比纯语法贵
      **1.67x**（20.9 vs 12.6 ms/帧，同口径）⇒ 记录税 8.4ms/帧。根因是 record 有**两次**
      拷贝（`coeffs` 先写 `TxScratch::levels`、`push_txb` 再整段拷进 arena）。
      新增 `reserve_levels(n)` + `push_txb_meta(job)`，让 `coeffs` **直接写 arena**，
      两次并一次（借用用 `record.take()` / 放回绕开）。实测 `syntax` **-11%**
      （20.9 → 18.6 ms/帧）。⚠️ **本机 `elapsedMs` 噪声 ±25%，5% 以下的差异一律用
      进程内指标（`PHASE`/`SYNMS`）量** —— 这次交替 A/B 的符号都不稳定。
      ⑱ **LR 竖直方向也按档**（2026-10-04）：`restore_block` 原先水平按 64 像素一档、
      竖直仍按 `MI_SIZE`（亮度每 4 行）整个重来。依据是**三条边界同源** ——
      `stripe_num = (lumaY+8)/64`、`unit_row = ((lumaY+8)>>sub_y)>>log2(unit_size)`
      （`unit_size ∈ {64,128,256}`），所以只要档从 `(lumaY+8)` 的 64 倍数起算，
      stripe / 恢复单元 / `rtype` 在档内**全恒定** ⇒ 逐位不变。
      ⚠️ 并行切分点必须**吸附到档边界**（MI 行 `16m−2`），否则一个档被切在 worker
      交界处会误用前一个 `rtype`。顺带删掉 `f0`/`f1`/`interm` 的**死 `fill(0)`**
      （`box_filter` 的三条出口与 `wiener_filter` 的双重循环本就全量覆写）。
      实测 `Σfilters` **−11.5%**（3870→3521，再删 fill 后 3041→2693），`tiles` 不动，
      整帧 **75.9 → 72.7 ms/帧（−4.2%）**。
      ⚠️ 这条上一轮曾被"按采样比例估算 <1%"判为放弃 —— **估错了两处**：
      漏算 per-call 开销与死 fill，且误判"64 行档必跨 stripe"（其实同源、不跨）。
      ⑲ **内核向量化 + 修白拷贝**（2026-10-04）：`box_filter` 两段都做 8 路 AVX2 ——
      末段的 3×3 加权（`simd::sgr_final_8`）、A/B 表的窗口和（`simd::sgr_ab_8`，
      把**水平滑动**换成**前缀和相减**以解开串行依赖）；去块把 92% 出口的
      `isTxEdge` 判定抽成 `#[inline(always)] lf_gate` 由 `run_line` 热循环内联
      （`loop_filter_edge` 采样 **678 → 207**）；再修三处白拷贝
      （每帧 1.55 MB 的解码顺序网格复用、`f0`/`f1`/`interm` 的死 `fill(0)`、
      `sgr_filter` 的整行 `copy_from_slice` 改直写）。
      实测 `Σfilters` **−18.1%**（3271→2678），每帧 **88.0 → 83.7 ms**。
      ⚠️ 第一版在 `box_filter` 末段**多加了 `clip1`**，60 帧全错 —— 被
      **`ME_NO_SIMD` 开/关逐字节**当场抓住（规范那一步只写 `F`，不钳位）。
      ⚠️ **仍差 1.78x**（17 fps vs 30 fps）：见 ⑳ 与 `内部优化记录` 三·十节。
      ⑳ **MC 中间量改 i16 + 修一处白扫**（2026-10-04）：先做了一次**对照测量** ——
      **dav1d 在本机 8.6 ms/帧（116 fps）**（⚠️ 后来发现这是**多线程**数，见 ㉑），我们 4 线程 58.6 ms ⇒
      **目标 33 ms 只需 dav1d 的 1/4 效率，不是硬件不够**。分段（单线程）：
      纯语法 24.6 ms（不慢）、**重建 137.8 ms 才是全部差距**（MC 70.2 占 75%）。
      改动：① `compute_prediction` 的 `some_use_intra` 扫描限定在
      **`MiSize < BLOCK_8X8`**（规范里只可能出现在"子 8×8"那支；原实现无条件扫整块，
      128×128 要扫 1024 个 4×4 单元 ×3 平面）——单线程 tiles **−10.8%**；
      ② MC 横向中间量 **i32 → i16**（值域 8bit ±4.5e3 / 12bit 30712，装得下；
      128 宽块的中间量 **69 KB → 34.5 KB**，dav1d `prep_8tap_c` 用的就是 i16），
      `mc_vert8` 顺带变成**一次 16 个输出**。
      实测同窗口交替：**4T row-mt 整帧 94 → 58.6 ms（−38%）= 17.1 fps**。
      ⚠️ **度量课**：`stream` 的"10 秒窗口数产物"会被**预热**污染（同配置连测
      8.1→15.1→20.9→25.9→30.6→34.4 fps 单调爬升），据此得出的"row-mt 是负优化"
      **是错的**。吞吐测量必须**同窗口交替 + 多轮取最优**。
      **每一步都逐字节可复现**（输出与优化前**逐字节相同**，并与 dav1d 逐像素一致）。
      ㉒ **`COMPOUND_DIFFWTD` 掩码向量化 + 跨块复用**（2026-10-04）：先**量频率** ——
      `AV1_TRACE_BLKATTR=1` 数出 DIFFWTD 占帧间块 **17%**、**每帧 189 块 / 66 万像素**
      ⇒ 原来每帧付 `vec![0i32; w*h]` × 189（**2.58 MB 分配 + 清零**）加 66 万像素的
      标量掩码算术（这就是 `compute_prediction` 自占 4.7% 的主体）。
      改成 ① `PredScratch::mask` **跨块复用**（只在增长时 `resize`，之后 `truncate`，
      **不写内存**）；② `simd::diffwtd_mask8` 把 `Round2(x,s)/16` 并成
      `(x + (1<<(s-1))) >> (s+4)`（非负整数下两层向下取整可并），每 8 像素 6 条指令，
      并加单测 `diffwtd_mask8_matches_the_two_step_formula` 把这条代数**钉死**。
      实测（同窗口交替 **6 轮、每轮换序**）`tiles` 47.2 → **44.4（−6.0%）**、
      整帧 76.9 → **74.1（−3.6%）**；`ME_NO_SIMD` 开/关逐字节相同。
      ⚠️ 同段还测实：**多线程只买到 ~1.15x**（8T row-mt 并行 44.6/47.9 ms ⇒ ~22 fps），
      **光靠线程也不够 30fps**；`cdef_direction` 每 64×64 只调一次，所以 CDEF 的钱不在
      方向搜索上 —— **filters 是"半标量 + u16"，dav1d 是"全 SIMD + u8"**。
      ㉑ **单线程目标 + 三个整帧拷贝 + 两个测量口径坑**（2026-10-04）：用户重设目标 ——
      对照物都是**单线程**跑的，所以以**单线程 30fps（33 ms/帧）** 为准。
      **校准**：dav1d 单线程实测 **13.2 ms/帧**（⑳ 里的 8.6 ms 是**多线程**数 ——
      PyAV 的 `threads=` 没作用到解码器，要显式设 `codec_context.thread_count=1`
      且 `thread_type="NONE"`）；我们本轮开始时 ≈76 ms ⇒ 差 **5.8x**，要落进 2.5x 内。
      **两个测量口径坑**（比优化本身更值钱）：① `PHASE` 的 `tiles`/`filters`
      **只包 `finish_frame`**，而 `BlockGrid`/`MiGrid` 是在**帧头解析**阶段建的
      ⇒ 单帧总预算 = `setup + tiles + filters + ref + out`，本轮把 `setup=` 补进了 `PHASE`；
      ② 本机负载会飘到 **load ≈ 10**（8 线程机），同一二进制不同时间窗测出
      71 / 96 / 113 / 197 ms ⇒ **绝对 fps 一律不可信**，只能**同窗口交替 A/B + 多轮取中位**。
      改动：① 4 处**热路径裸 `std::env::var`** 改缓存（`AV1_TRACE_CTXW` 在**逐变换块**路径、
      `AV1_TRACE_ROWDEP`/`AV1_TRACE_UVR` 在**逐帧内块**路径；采样里 `__findenv_locked`
      的调用栈直指 `transform_block`）；② `BlockGrid`/`MiGrid` **跨帧复用**
      （`reset_all`，语义与 `new()` 逐格一致）⇒ `setup` **3.07 → 1.02 ms/帧**；
      ③ 参考帧改 **`Arc<CurrFrame>`**（原来**每个被刷新的槽**各拷 6.2 MB）⇒ `ref` 4.1 → 1.2 ms；
      ④ **`cdef::apply` 空操作时返回 `None`**（规范里 `CdefFrame ≡ CurrFrame`，原来
      `return Ok(frame.clone())` 白拷整帧）⇒ `lr::apply` 的 `up_cdef` 变 `Option`。
      同窗口 A/B（120 帧单线程、三轮中位）**197.7 → 179.4 ms = 1.10x**（真实约 +12%）。
      ⚠️ **仍差 2.0~2.3x**；剩余大头**铺开**（MC 28% / 内存 12% / LR 10% / 去块 10% /
      CDEF 8% / 变换 6% / 语法熵 11%）。**结构性两件**：`Plane` 是 `Vec<u16>`
      （8bit 也 2 字节/样本 ⇒ 内存流量 2x、SIMD 通道减半；dav1d 走 `uint8_t`），
      以及 `BlockGrid` 每帧仍写 ≈11 MB 初值。见 `内部优化记录` 第七节。
      ㉒ **`BlockGrid` 逐数组免初值**（2026-10-04）：`decode_block` 的两个收尾 `stamp`
      是**无条件**的、块铺满 `mi_rows × mi_cols` 网格 ⇒ 9 个数组（`y_modes`/
      `ref_frames`/`skips`/`skip_modes`/`is_inters`/`inter_tx_sizes`/`delta_lfs`/
      `palette_sizes`/`palette_colors`）本帧必被写满，初值改 `ensure_len` 白省
      ≈ **6.1 MB/帧**的写。`setup` **1.9 → 1.2 ms/帧**（5 轮区间不重叠），整帧净收益
      ~0.5%。`uv_modes`/`mvs`/`interp_filters`（有跨块读取）与 `seg_ids`/
      `prev_seg_ids`（牵涉 segmap 语义，别顺手改）保留初值。20 帧与改前**逐字节相同**、
      与 dav1d 逐像素一致；13 受控流 / 调色板 3 / intrabc 3 / 385 单测 / `ME_NO_SIMD`
      开关 / row-mt 三路全绿。㉑ 之后还有一批中间刀只记在 `内部优化记录`
      （LR 按 64 像素档、row-mt 等待 20µs 短睡、warp 内点快路径、LR 列向 SIMD、
      CDEF 方向整行读、`mv_scale` 同尺寸快路径、u8 镜像实验＝负结果已回退）。
      ㉓ **Wiener 两趟 SIMD**（2026-10-04）：`wiener_filter` 原是**纯标量**的两趟
      7 抽头 FIR，而真素材 LR 全是 wiener/switchable ⇒ 先用临时桩量天花板
      （`lr::apply` 闭包采样 401→181 ≈ 3.2%），再写 `simd::wiener_horiz_rows` /
      `wiener_vert_row`（8 列一组 `cvtepu16_epi32+vpmulld+vpaddd`，尾组重叠重算；
      列窗口触边的档走标量）。实测（同二进制 `AV1_WIENER_SCALAR` 门 3 轮交替）：
      `filters` **−200 ms / 47 帧 = −4.3 ms/帧（−9.4%）**、闭包采样回到 221；
      逐位一致有三条判据：新内核单测（8/17/64 列 × 尾组 × 8/12bit × clamp 边界）+
      与改前**逐字节相同** + `ME_NO_SIMD` 开/关逐字节。
      ㉔ **去块扫描改"按变换块跳"**（2026-10-04）：`run_line` 原按 step 逐格走
      （一帧约 39 万次 gate，92% 白走）。`isTxEdge` 只可能在"这一格是所属变换块的
      第一格"处成立、`lf_tx_sizes` 每格正好存块大小 ⇒ 从块首按 `TX_WIDTH/HEIGHT`
      跳即可（实际滤波集合逐边不变）。6 轮交替：`filters` 中位 **−117 ms/47 帧
      ≈ −2.5 ms/帧**；20 帧仍与改前逐字节相同。
      ㉕ **`project_frame` 提表 + 补齐 `setup` 口径**（2026-10-04）：采样里
      `project_frame` 常年 300 样本左右，而它**不在任何 PHASE 段里**（`setup` 结算
      在运动场估计之前）—— 先把运动场估计算进 `setup`（补齐后 `setup` 平均
      4.18 ms/帧 ⇒ 这块 ≈3 ms/帧，以前是隐形的），再把 `ref_offset`/`pos_valid`
      提成 8 项小表、`field.set` 的边界整格提前判（越界时 7 次投影不再白算）：
      该符号 **318 → 243 样本**、墙钟 ~−0.8%（逐位不变，20 帧逐字节相同）。
      ㉖ **`predict_intra_txb` 的诊断白算**（2026-10-04）：里面对 `AV1_TRACE_UVR`
      打印用的一段（2×`vec!` + 一遍 `derive_edges` + 2×`to_vec`，**每帧内变换块**）
      原来无条件执行 ⇒ 改成按需。4 轮换序 A/B 全胜（≈ −2%）。
      ⚠️ **方法教训**：以前 A/B 都让旧二进制先跑，每轮第二个进程疑似系统性偏快；
      这轮起**轮内换序**（三刀合计 6 轮换序中位 −3.2%）。
      ⚠️ 旧表里的占比是 10-01 深夜的数字，**换优化前先重新采样**；按 2026-10-03 最新采样
      （单线程）：**MC（预测+内核+warp）≈23%、LR ≈12%（已从 23% 削下来）、去块 ≈10%、
      CDEF ≈6.7%、反变换 ≈4%、纯语法 ≈13%**；而 8 线程整帧里**串行的瓦片阶段占 ~70%**
      —— 路线图（含参考对象）在 `me-decode/src/video/mod.rs` 抬头的"第十六轮"。
      ㉗ **CDEF 内核换 i16 通道 + 两行打包；帧缓冲池按字节封顶**（2026-10-04）：
      ① `simd::cdef_block8`（i32 通道、一次一行 8 像素）→ **`cdef_pair16`**
      （**i16 通道、两行 × 8 列 = 16 通道**）。i16 装得下的界（12 位最坏）：样本 ≤ 4095、
      阈值 ≤ 240、`constrain` 结果 ≤ 240、`Σ_{12} tap·val` ≤ **11520**、输出 ⊆ [-719, 4815]。
      顺带砍掉两处白活：`cdef_filter` 里 `let mut out = [0i16; 64]`（**每次调用**清零
      128 字节 ⇒ 1080p **~12 MB/帧**的白写）改成**每个 CDEF worker 一份、跨块复用**；
      `RowsSink::set_row_i16` 从"逐样本取值/比较/截断/存"改成**一次 `memcpy`**。
      **内核级微基准（同进程交替，`bench_cdef_kernels`）：448.6 → 199.9 ns/8×8 块 = 2.24x。**
      ② 帧缓冲池的"最多 8 块"改成**按字节封顶（96 MB）** —— 8 块在 1080p 下只装得下
      3~5 块工作缓冲（luma ≈ 4.5 MB、chroma ≈ 1.2 MB），而稳态活着的缓冲超过 20 块
      ⇒ 池每帧都在 miss。**用确定性计数量的**（新增 `AV1_TRACE_POOL=1`）：

      | 池上限 | 命中率 | 稳态落空 |
      |---|---|---|
      | 1 MB | 0.0% | 7.7 次/帧 |
      | 8 MB（≈ 旧"8 块"）| 54.2% | 3.5 次/帧 |
      | 16 MB | 86.3% | ~1 次/帧 |
      | **96 MB（新默认）** | **89.2%** | **0 次/帧**（33 次落空全在头 12 帧） |

      ⚠️ **整帧收益墙钟测不出来**：同一对二进制 8 轮换序交替，base 的 `PHASE` 总和
      从 **44.8 漂到 90.6 ms（±40%）**。**这台机器上 ±5% 以下的改动一律不可测** ——
      以后内核改动先看微基准（`cargo test --release -p me-decode --lib bench_cdef --
      --ignored --nocapture`），"某个机制有没有在工作"用**确定性计数**回答。
      验收：20 帧与改前**逐字节相同**、dav1d **逐像素一致**、`ME_NO_SIMD` 开/关逐字节、
      row-mt 顺序/并行逐字节、13 受控流 0 差、**workspace 882 项 0 failed**。
      ㉘ **深挖 `setup`：运动场估计是隐形大头**（2026-10-05）：`PHASE` 原来只报 `setup=` 一个数，
      这轮把它拆成 **`grid=` / `ctx=` / `mf=`** 三段，一次就看清 `mf`（运动场估计）
      **4.14 ms/帧** —— 比任何单个内核都显眼。两处根因：① `project_frame` 的内层 7 个目标帧，
      **每格每目标帧两次 i64 乘**（`round2_signed(mv·num·Div_Mult[den], 14)`），而 `num` 只跟
      `(src,dst)` 有关、`den` 只跟 `src` 有关 ⇒ 提前算成 `k = num·Div_Mult[den]`（8×8 小表），
      每格每目标帧降到一次乘（整数乘可结合 ⇒ **逐位相同**，新增单测
      `project_k_matches_the_reference_projection` 对全部 den×num×11 组 mv 逐值对拍）；
      ② `MotionField::new` 每帧 `vec![哨兵; 7·h8·w8]` ≈ **2 MB**，走 mmap + ~512 次缺页 ⇒
      改成**跨帧复用同一块缓冲**（`MotionField::reset`）。⇒ `mf` **4.14 → 2.91 ms（−30%）**。
      另两处：CDEF 的 SIMD 内核**就地写目标平面**（省掉 78 万次 16 字节的 scratch 往返）；
      `palette_colors` 只在真是调色板块时写（原来 **4.2 MB/帧**白写）。
      **8 轮换序交替：52.05 → 50.10 ms（−3.7%）**。`-C target-cpu=native` 试过只值 0~3.5%
      且在噪声内，**未采纳**（会把产物绑死在构建机的指令集上）。
      ⚠️ 一个被单测当场抓住的坑：内核改成"裸指针 + 绝对行号"后，**测试的目标缓冲也必须
      同 stride、同 `x0/y0` 约定**（第一版写成 `h*wu` + `dst_stride=wu` ⇒ 越界 SIGSEGV）。

      **全面检查报告见 `AV1 内部检查报告`** —— 正确性硬判据 / 未实现路径 /
      安全性 / 三平台 / 测试缺口 / **按收益-风险排序的优化清单**。
      ㉙ **MC 8 宽内核 / `mc_shift_row` / CDEF 方向搜索向量化**（2026-10-05，第二十九刀）：
      先量清楚两件事 —— ① **亮度块 93.4% 宽 ≥16，但色度只有 59.7%**（4:2:0 下
      `16×16` 的色度就是 8 宽），而横向 MC 的 SIMD 门槛是 `c + 16 <= wu`
      ⇒ **40% 的块色度横向整段走标量**；② **row-mt 的并行没有毛病**：
      `SYNMS` 显示纯语法阶段 **13.8 ms/帧 = 瓦片 44%**，worker 空等 43%，
      即回放已接近这台机器（4 物理核）能给的并行度 ⇒ 多线程上限 ≈ **1.9x**，
      瓶颈是"语法阶段串行"而不是同步。
      据此落四刀：**① `mc_horiz8_8bpc`**（128 位通道的 8 输出版，取址界恰好等于
      `interior_x` 保证的 `base + wu + 3`，不放宽任何前提）—— 内核微基准
      **标量 2.882 → SIMD 1.301 ns/像素（2.22x）**，顺带去掉 `interior_x` 为真时
      标量尾循环里白做的逐样本 `clamp`；**② `mc_shift_row`**（把行循环搬进内核；
      原来每 8 个像素一次跨 `target_feature` 调用，1920 宽一行 240 次）——
      采样占比 **3.5% → 2.3%**；**③ CDEF 方向搜索向量化**（`cdef_dir_accum`：
      512 次散列标量加 → 每行 7 条向量加 + 1 个标量和，`partial` 补到 16 项/行；
      新单测独立再写一遍标量式逐格对拍）；**④ 删掉每帧重复的 `reset_frame()`**
      （`reset_all` 刚填过同一组数组，白写 ≈ 1 MB/帧）。
      **实测（12 轮交替，CPU 时间口径，120 帧/轮）配对中位 B/A = 0.9557（−4.4%），
      12 轮里 11 轮更快。**
      ⚠️ 本轮最该记住的：**墙钟在这台机器上已彻底不可用**（同一二进制两次跑
      50.6 vs 61.6 ms/帧，min 与 median 差 20%），改用量 **子进程 CPU 时间**做
      交替 A/B 取配对中位。另：当时 **`ME_PLANE_U8=1` 会 panic —— u8 迁移远未完成**（2026-12-28 已完成并默认开启）。

      ㉚ **语法阶段专项：−22%**（2026-10-05，第三十刀）：先用 **`AV1_SYNTAX_ONLY=1`
      跑再 `sample`**（采样的分母就只剩语法阶段），一眼看出前几名 ——
      `decode_block` 15.9% / **`project_frame` 13.0%** / `read_symbol_inner` 11.4% /
      `BlockGrid::stamp` 6.1% / MV 栈 7.9%。据此四刀：
      **① `MotionField` 布局 `[ref][y][x]` → `[y][x][ref]`** —— 规范写法下"投影一格
      写满 7 个目标"的 7 次写落在**相隔 259 KB 的 7 个平面**上（每次都一条独立
      缓存行），改完是**一段连续 56 字节**；`mf` 段 **3.075 → 2.300 ms（−25%）**。
      **② `BlockGrid::stamp` 改按行给切片**（原来是逐格闭包，每个 `g.field[i]=v`
      都要重载 `Vec` 指针 + 越界判断，编译器没法提升）—— 语法阶段 6.1% → 3.0%。
      **③ `read_bits_at` 逐位循环 → 64 位大端窗口**（原来每位一次除法/取模/越界判断，
      而归一化几乎每个符号都要读 1~15 位）—— 这是最值钱的一刀。
      **④ CDF 自适应拆两段单调无分支循环**。
      **实测**：纯语法 `tiles` **10.725 → 8.375 ms（−22%）**、`setup` **3.80 → 3.00 ms
      （−21%）**、完整解码 `tiles` 配对中位 −3.0%、**总账（CPU 时间 / 120 帧）
      9.64 → 9.44 s（−2.1%，10/12 轮同向）**。两条新对拍单测
      （`read_bits_at_matches_the_bitwise_version` 按位位置×位长逐值对拍；
      `cdf_adapt_split_matches_the_single_loop_version` 按 n×symbol×rate 对拍）。
      ⚠️ 教训：**别拿"语法 −22%"乘占比**（语法占整帧 29%，但只砍掉其中一部分，
      且 `mf` 在 `setup` 里）—— **段级百分比只用来排序，最终必须看总账**。

      ㉛ **"别做白工"批 + 把 u8 路线算清楚**（2026-10-05，第三十一刀）：
      三处"同一件事做两遍/三遍"：**① 去块** `run_line` 已按变换块跳着走并取过 `tx_sz`，
      `lf_gate` 与 `loop_filter_edge` 又各取一遍 ⇒ **一条边读 3 次 `lf_tx_sizes`**，
      改成只读一次往下传；**② 反变换** `residual` 复用缓冲原来是
      `if len != w*h { clear(); resize(w*h, 0) }` ⇒ **每换一次块尺寸就白写一遍**
      （最大 32 KB），改成**只增不减**；**③ 反量化** 每个系数一条**硬件除法**
      `(Abs(dq) & 0xFFFFFF) / dqDenom`（32×32 块 = 1024 次），而 `dqDenom` 只可能是
      **1/2/4**、分子恒非负 ⇒ **除法就是右移**，另外零系数直接落 0。
      **实测：配对中位 −0.6% / −1.7%（两段窗口），已到本机噪声边缘。**
      ⭐ **更值钱的是把"8bit 走 u8 存储"这条算清了 —— 它站不住**：
      `pmaddubsw` 的一对是 `sat(i16, s·c_a + s'·c_b)`，而 AV1 的 `SUBPEL_FILTERS`
      在 **384 个抽头对里有 18 个** `Σ|c| > 32767/255 = 128.5`（最坏 **138**）⇒ **会饱和，
      直接用是错的**（非 δ 相位的 `max|c| = 126` 装得进 i8 ⇒ 卡住的**不是系数范围、
      是配对和**）；退一步只把载入换成 u8 + `vpmovzxbw`（新内核 `mc_horiz16_u8`，
      新增逐位对拍单测）**实测慢 11%**（0.767 → 0.854 ns/像素，数据 L1 常驻、瓶颈是
      **载入条数**不是字节数）。⇒ 审计第 5 条的收益数字与前置**都要重推**。

      ㉜ **反变换的基础算子：−3.0%**（2026-10-05，第三十二刀）：`vt_forward_1d` 是
      第 3 大热点（6.5%），而且**通道必须留在 i64**（文件里 2026-10-02 的插桩写着
      "积与和要到 ~2^32"，i32 装不下）⇒ 只能**逐条指令**省。三刀：
      **① i64 算术右移 5 条 → 3 条**：AVX2 没有 `srai_epi64`，老写法是
      "复制符号位 + 逻辑右移 + 或回去"（`shuffle` + `sllv` + `srlv` + `or`）；
      而**一个 i64 = 两个 i32**、32 位**有** `srai_epi32` ⇒
      `blend_epi32::<0xAA>(srli_epi64::<N>, srai_epi32::<N>)` 就够。
      配 `vt_round2_c::<N, SHL>`（`SHL = 64-N`，stable 还不能在 const 泛型里做算术），
      把所有常量移位落点换掉：蝴蝶 ×2、ADST4、identity/1:2 预缩放、
      行写回（`row_shift ∈ {0,1,2}`）、列写回（`col_shift ∈ {0,4}`）。
      **② `cos128`/`sin128` 的四象限分支 → 256 项直查表**（编译期按同一式子生成）；
      **③ `brev` 的逐位循环 → 64 项表**（`vt_dct_permute` 对**每个元素**都要调一次！）。
      **实测**：`vt_forward_1d` **6.5% → 4.5%（−31%）**；整帧
      **14 轮交替配对中位 −3.0%**（中位 10.16 → 9.86 s，**14 轮里 13 轮更快**）。
      ⚠️ **第一版写错了**：把 `(v << (64-N)) >> (64-N)` 当成算术右移 —— 那是**逻辑**
      右移，负数全错；是 `ME_THREADS=1` 的**逐字节对拍在第一次构建后就抓出来的**。
      现在这条由 `vt_srai_const_matches_arithmetic_shift` 对着 **Rust 自己的 `i64 >> n`**
      逐值对拍（`N ∈ 1..=31` × 含 `i64::MIN/MAX/-1` 的输入）—— 比"跟另一份 SIMD 实现
      对拍"强，**不会两个都错还互相印证**。

      ㉝ **先立基线，再下刀：横向 MC 收尾 11 条 → 2 条 + 系数缓冲的白写**（2026-10-05，
      第三十三/三十四刀）：这一段先把"我们到底差在哪"量清楚，再动手。
      **基线**（CPU 时间口径、`ME_THREADS=1`、1080p 真素材）：本机 **62.9 ms/帧**
      （`PHASE` 合计 59.3 = `tiles 38.3` + `filters 16.8` + `setup 3.2`），
      **dav1d 单线程同口径 17.3 ms/帧 ⇒ 5.28x**。
      三条**否定性**结论（都省掉了后面的白工）：**`-C target-cpu=native` 只快 1.7%**
      （10 轮配对中位 0.9834）⇒ "没全局开 AVX2"不是瓶颈，不值得为它牺牲可移植性；
      **u8 存储路线作废**（上一轮已算清）；**帧缓冲的中灰填充早就是"只填 padding"**
      ⇒ `sample` 里那 3% `bzero` 另有出处。
      三个**隔离开关**量出的真实阶段成本（`tools/av1ref/cpuab.py`，新写的
      **子进程 CPU 时间**交替 A/B 工具）：`AV1_NO_DEBLOCK` **−10.3%**、
      `AV1_NO_CDEF` **−10.5%**、`AV1_NO_LR` **−6.8%** ⇒ **三个环路滤波合计 ≈ 27.6%**。
      **刀 1**：`mc_horiz16_8bpc` / `mc_horiz8_8bpc` / `mc_horiz16_u8` 与
      `mc_horiz_rows_8bpc` 的 16 宽内联段，末尾的
      "`cvtepi16_epi32`×2 → `add_epi32`×2 → `rnd`×2 → `packs_epi32` → `permute4x64`"
      是 **11 条**；而带偏置累加的 `acc = Σ − 2¹⁴` 全程在 i16 里，
      **`PMULHRSW(acc, 2^(15−n))` 恰好就是 `(acc + 2^(n−1)) >> n`** ⇒ 再加 `2^(14−n)`
      即得 `Round2(Σc·s, n)`，**两条指令**（`horiz_round_mul` / `horiz_round_add`）。
      整条链 ≈ 36 → ≈ 20 条 / 16 个输出。⚠️ 写反过一次（写成 `psubw`）——
      `horiz16_matches_scalar_bit_for_bit`（96 相位 × 4 类行 × `round ∈ {3,5}`）
      当场变红。**刀 2**：`sample` 调用树显示 `bzero` 第二大来源是
      `ResidualCtx::transform_block`（**整帧 2.1%**）：每个变换块一次
      `quant[..min(w·h,1024)].fill(0)`。其中 `all_zero` 的块**一个字节都没被读**
      （`eob == 0` ⇒ `add_residual` 不被调用），其余块只需清
      `[0,n) − scan[0..eob)` 那个补集（`DEFAULT_SCAN_*` 是**不单调的对角扫描** ⇒
      用 16 项位图标已写位置）。**最终状态与"先整块清"逐位相同。**
      **实测**：刀 1 单独 −1.4%（10/12 轮）；两刀合计在干净窗口 24 轮复测
      **−1.5%（18/24 轮更快）**。**验收全绿**：24 帧与改前逐字节相同、
      **7 条受控流 0 差**、真素材 60 帧三平面与 dav1d **逐像素一致**、
      `ME_NO_SIMD` 开/关逐字节、row-mt 串/并行逐字节、**workspace 904 passed / 0 failed**、
      clippy **0 error**、aarch64 `cargo check` **0 error**。
      ⚠️ **新写的 `cpuab.py` 是本项目缺失的那块**：墙钟在本机 ±20%，而
      `elapsedMs`/`PHASE` 只在"两版都稳定"的窗口里可比；子进程
      `getrusage` 的 CPU 时间 + 交替配对中位才是能跨窗口比较的口径。

      ㉞ **CDEF 的 4×4 块：通道从"用一半"到"全用满"**（2026-10-05，第三十五刀）：
      CDEF 内核对每个像素取 12 个候选，代价与"处理了多少通道"成正比。原来的
      `cdef_pair16` 一次算 **2 行 × 8 列**（16 个 i16 通道，低/高 128 位各一行）——
      **亮度块 8×8 全部用满**，但 **4:2:0 的色度块只有 4×4**，16 个通道里**只有 8 个
      有用**（另外 8 个读到右边的样本、算完丢弃），**一半算力白花**；而色度恰好占
      CDEF 内核时间的一半（每平面 2 次迭代 × 2 平面 = 与亮度同样的 4 次）。
      新增 `cdef_quad8`：**4 行 × 4 列**塞进同一个 256 位寄存器（4 个 qword），
      同样 16 个通道全部有用、迭代次数从 `h/2` 降到 `h/4`；每个候选的取址从
      "两次 128 位载入 + 拼接"变成"四次 64 位载入 + 拼接"，**指令条数不变、
      每次迭代多产出一倍**，且取址要求**更弱**（每行只读 4 个 u16）⇒
      `cdef.rs` 的窗口判据一行都不用改。
      ⚠️ **第一版漏了 `y0·stride`**（读成第 0..3 行）—— 被新写的
      `cdef_quad8_matches_cdef_pair16_bit_for_bit` 当场抓住。**为什么不对着标量再写
      一遍**：`cdef_pair16` 已经被 `cdef_pair16_matches_scalar_bit_for_bit` 钉住，
      对它对拍同样强、也更短，还顺带挡住"qword 拼装顺序写反"这类**只在 4×4 出现**的错误。
      **实测测不出来**（load 10~29：20 轮 −0.9%/12 轮同向，32 轮 −0.2%/19 同向）——
      保留的依据是"**严格更少的工作量 + 逐字节相同**"，不是那个数字。
      **验收全绿**：24 帧逐字节相同、**7 条受控流 0 差**、真素材 60 帧三平面与 dav1d
      **逐像素一致**、`ME_NO_SIMD` 逐字节、row-mt 串/并行逐字节、
      **workspace 905 passed / 0 failed**、clippy 与 aarch64 均 0 error。

      ㉟ **去块宽滤波器的精确递推：−1.3%**（2026-10-05，第三十六刀）：
      `dbl_wide`（§7.14.6.4）原来是**每个输出直接求和**，16 抽头时每输出 13 项
      ⇒ 12 个输出 **156 次 `paddd`**。把 `A(i+1) − A(i)` 按 `k = j+1` 重排后发现：
      权重 `w(j) = (|j| ≤ N2) ? 2 : 1` **对 `j` 偶对称**，且 `w(k−1) − w(k)` 只在
      `|·| ≤ N2` 这个区间指示函数的**两端**非零 ⇒
      **`A(i+1) = A(i) + t'[i+N+1] − t'[i−N] + t'[i+N2+1] − t'[i−N2]`，4 条指令**。
      **整数加法可结合 ⇒ 与直接求和逐位相同**（不是近似）。156 → 57 次加。
      三个实例（`N=3,N2=0` 亮度 / `N=2,N2=1` 色度 / `N=6,N2=1` 16 抽头）共用一个式子；
      ⚠️ **`N2 = 0` 是边界情形**（两端退化成 `k=0` 与 `k=1`），只测 `N2 ≥ 1` 会漏掉。
      判据 `dbl_wide_recurrence_matches_the_direct_sum`：**参照系必须是那份旧的直接
      求和本身** —— 递推写错会"从某个 `i` 起整段偏掉"，只有直接求和能钉住符号。
      **实测 −1.3%，32 轮里 22 轮更快**。验收全绿（含 **workspace 941 passed / 0 failed**）。

      ㊱ **否掉 AVX-512 + MC 纵向补宽 + 两处数组白写：−2.1%**（2026-10-05，第三十七刀）：
      ① **AVX-512 在目标机上没有价值** —— CPUID（`sysctl` 看不到）探到这颗
      i5-1030NG7（Ice Lake-Y）**avx512f/bw/vl/dq 全支持**，所以"`target-cpu=native`
      只快 1.7%"那条**只反映标量代码**（我们所有热内核都被钉在 `enable="avx2"` 上）。
      但**抗折叠微基准**（asm 屏障 + 4 条独立链 + `vpaddw` 参考链估主频 ≈1.47 GHz）
      测出 **512 位 `mullo+add` 只比 256 位快 1.13x**（客户端 512 位整数口 ≈ 两个
      256 位 uop + 降频）⇒ 不值得重写全部内核，**这条路关掉**。
      ⚠️ **C 微基准极易被 LLVM 折叠**（同一份三次改动得 1512/204/0.78 条/ns）。
      ② **MC 纵向补 8 宽 / 4 宽**：`mc_vert_rows_8bpc` 原来只有 16 宽 + 标量尾，
      而 4:2:0 色度**四成宽 < 16**（8 宽 33.7% / 4 宽 6.6%）⇒ 那些块的纵向整段标量；
      横向第二十九轮补过、**纵向漏了**。补后 `wu` 恒是 4 的倍数 ⇒ 标量尾永不进入。
      ③ **两处"每次调用先清 1 KB"的白写**：两个整块内核原本收 `[0usize; MAX_SB_SIZE]`
      行下标数组 ⇒ 一帧 7.6~20 万次调用 ≈ **88~200 MB 白写**；改成内核内部现算
      `clip(y0 + r − 3, lastY)`。**刀 3（整数相位整块化）实测没赚到**（+0.5%/11 轮）
      ⇒ **说明那 3.1% 不是函数调用开销**，成本模型错了。**实测 −2.1%（22/32 轮）**、
      **workspace 942 passed / 0 failed**。

      ㊲ **容器层的每包 `stat`：−1.6%**（2026-10-06，第三十八刀）：
      战场**不在解码器里**，是被 `sample` 的**调用树**（不是 top-of-stack 表）拽出来的：
      `stat$INODE64` 单独占 **整帧 1.5%**，顺着祖先链走回
      `Player::span_of → Mp4Demuxer::info → GrowingFileSource::len →  std::fs::metadata(路径) → stat(2)`。
      根因：**每个采样重建 4~6 次 `MediaInfo`**（`Vec<Track>` + 每轨字符串克隆）
      外加一次 `stat`，而这一整串**只需要轨道时基**。改法：`Player` 加
      `OnceLock<Vec<(u32, Timebase)>>` **只快照时基**（不碰 `frame_rate` 这类后续
      `moof` 解析可能变的字段 ⇒ 语义逐位不变）+ `current_len()` 从按路径 `stat`
      改成**缓存句柄 `fstat`**。**刀 2**：`mc_vertical_pass` 里 `intermediate.len() / wu`
      是**变量除数除法**（每预测块 ~25 周期 × 3 万块 ≈ 0.5 ms/帧），调用方本就知道
      ⇒ 传参。⚠️ 这条是**把九个热文件里所有非常量除法扫一遍**找出来的（全仓库只此一处）。
      ⚠️ **解析 `sample` 调用树的层级不是 `lstrip` 长度**（前缀是 `+`/`!`/`:`/`|` 与空格
      混排的图形）⇒ 要取**计数之前**的前缀长度再 `/2`。**刀 1 单独 −1.7%（15/20）**、
      两刀合计 −1.6%（窗口更脏）。

      ㊳ **去块 8 线合并：一次完整的否定实验（净 +0.3%，已全部回退）**（2026-10-06，第三十九刀）：
      去块是三个环路滤波里最大的（`AV1_NO_DEBLOCK` = **−10.3%**），内核一次只处理
      `MI_SIZE = 4` 条线。两个洞察让它看起来必然翻倍：**相邻两条边互不重叠**
      （滤波方向**垂直于**边：pass 0 的一条边只碰 4 个连续**行**、相邻边碰另外 4 行）
      ⇒ 可合批、行内顺序无关；**换 i16 通道**就能把 8 条线塞进同一个 `__m128i`
      ⇒ 窗口 `v[]` 的寄存器占用与 4 × i32 **完全相同**。内核 `deblock_edge8` 写出来并被
      `deblock_edge8_matches_edge4_bit_for_bit`（8/10bit × plane × fs{4,8} × 3 组阈值
      × 3 类数据 × **整块缓冲**）证明**与 4 线版逐位等价**。
      ⭐ **三种驱动的实测（本轮真正的产出）**：① 主行**顺手**把配对边的参数也算出来比一比
      + 真合并 **+3.4%**；② **永不合并**、但两条边参数都算完（分离实验）**+5.7%**；
      ③ 两条线各自 `collect_edges`（参数**各算一遍**）+ 双指针归并 **+0.3%**。
      **①−② = −2.3 点** ⇒ 内核确实在赚；**③ ≈ 0** ⇒ 修掉"参数算两遍"后内核那 2.3 点也没了
      ⇒ **8bit/u16 下去块内核不是 ALU 受限，是载入/存回受限**（掩码/滤波器的向量指令
      条数与通道数无关，翻倍的是产出，而 8×8 u16 转置 + 8 行各一次 16B 存更贵）。
      ⇒ 净 +0.3%（10/20）落在噪声里，按纪律**回退驱动接线并删除内核与单测**（那 200 行
      在 u8 路线下要按 u8 读重写，留着只是死代码）。
      ⚠️ **顺序因此钉死：`ME_PLANE_U8` 必须先做** —— u8 下 16 条线能塞进一个 `__m256i`
      （`vpmovzxbw`），**那时 load/store 才会跟着线数摊薄**。
      ⚠️ 两条方法论：**"顺手也算一下隔壁"要先问"隔壁自己会不会再算一遍"**（代价 +5.7%）；
      **分离实验 > 开关实验**（没有 ②，一次 +3.4% 的回归会被误判成"8 线内核不行"）。
      ⚠️ 还有一条工具教训：**改文件的脚本锚点必须唯一、并断言 `start < end`** ——
      收尾删除时用一个"早就在文件里出现过"的字符串当标记，`s[:start] + s[end:]` 把
      **整个内核区复制了一份**（14 个 `defined multiple times`）；修完用"与上一版逐字节
      相同 + workspace 测试数不变（942/0）"两条判据确认。**能用 Edit 就别写切片脚本。**

      ㊴ **`warp::block_warp` 的 AVX2 化：−3.1%**（2026-10-06，第四十刀）：
      **实测 −3.1%，32 轮里 27 轮更快**。猎物是**全仓库唯一一个完全没碰过 SIMD 的热内核**
      —— `warp.rs` 545 行里 `simd`/`avx2`/`target_feature` 出现次数都是 **0**，
      而 `block_warp` 占采样 **2.7%**：每 8×8 块 **1472 次 `imul` + 1472 次 `add`**
      （8 个输出的滤波器各不同，因为按亚像素相位查表；`imul` 吞吐 1 条/周期
      ⇒ 光乘法 ~1500 周期/块），再加 **184 次返回 `Result` 的 `filter_row()`**。
      **动手前先把值域算清**：抽头 ∈ `[-127,127]`、**`Σ|c| ≤ 222`**（193 行全扫）
      ⇒ 8bit 中间量 ≤ **7076**、10bit ≤ **28388**，装得进 `i16`；**12bit 会到 113612
      装不下 ⇒ 按位深回落**。核心手法：**相邻输出的源窗口只差一个样本** ⇒ 把两个输出的
      系数放进 256 位寄存器的两个 128 位道、源窗口用
      `_mm256_loadu2_m128i(src + 2p + 1, src + 2p)` 一次载入，`vpmaddwd` 出的 8 个 `i32`
      正好是两半的部分和，**4 组 `madd` + 3 次 `hadd`** 收出
      `[s0,s2,s4,s6,s1,s3,s5,s7]`，再向量取整 + `packs_epi32` + `pshufb` 摆序、
      **一次 16 字节存盘**（每 8 个输出 ≈ 20 条向量指令，原来 ≈128 条标量）。
      纵向先把 15×8 中间缓冲**转置**（两个 8×8 `i16` 转置）让每列的 8 个抽头连续
      ⇒ 复用同一套。`offs` 越界**不能靠下标 panic**（那是崩溃不是报错）：`sx`/`sy` 对坐标
      是**线性**的 ⇒ 极值必在角点，一次算出范围、越界就返回 **`Ok(false)`** 交给标量路径
      给精确报错。顺手把 `block_warp` 拆成**分派器 + `block_warp_scalar`**（后者既是回落
      路径、也是那条对拍单测的参照系）。
      ⚠️ **方法论**：那条逐位对拍单测**第一次跑就绿** —— 这正是最该怀疑的时候：若 6 组
      参数全不过 `warpValid`，循环体一次不执行、测试会**假绿**。所以加了
      `shears_ok >= 3` / `ran >= 40` 两个计数断言，并逐组断言 SIMD 返回 `Ok(true)`。
      **验收全绿**：24 帧逐字节、**7 条受控流 0 差**、真素材 60 帧三平面与 dav1d
      **逐像素一致**、**`ME_NO_SIMD` 开/关逐字节**、row-mt 逐字节、clippy 与 aarch64
      均 0 error、**workspace 943 passed / 0 failed**。
      ⚠️ 工具坑：**`sample` 的 top-of-stack 表是 `<符号>  (in <库>)  <计数>`，计数在
      行尾** —— 用"行首数字"的正则去解析会得到**空表**（这轮踩了一次）。

      ㊵ **CDEF 那次整帧 memcpy：一次"设计被逐字节验证、性能却崩了"的否定实验**（2026-10-06，第四十一刀）：
      **实测 +14.2%（0/28 轮更快）**，67.06 → 76.64 ms/帧（**+9.58 ms/帧**），**已完整回退**。
      **起因**：采样里 `Plane::clone` ← `cdef::apply` 那条链单独占整帧 **1.3%** ——
      `cdef::apply` 一上来就 `let mut cdef = frame.clone();`（1080p 一帧 **6.2 MB**）。
      **推理**：规范里 `CdefFrame` 是"先把 `CurrFrame` 逐块拷过去再就地滤波"，但
      CDEF 其实会把**可见区每一个样本**都写进 `CdefFrame`（要么 `cdef_filter` 滤波写，
      要么 `cdef_block` 的两个早退分支 —— `idx < 0` / 四个 4×4 全 skip —— 原样搬），
      所以那 6.2 MB 的**可见区部分根本不必先拷**；只有 **padding** 必须逐字节相同
      （那里有"帧右/下边界超块伸出区"重建出来的像素，会被超分上采样读到）。
      **改法**：`CurrFrame::new` + 只拷 padding（新增 `Plane::copy_padding_from`），
      两个早退分支改成逐块搬（新增 `cdef::copy_block`）。
      ⭐ **推理是对的** —— 改完 24 帧 `diff -r` **逐字节相同**，单测
      `copy_padding_from_touches_only_padding` 也过。**但性能崩了 +14.2%，0/28 轮更快。**
      **根因（量化对得上）**：CDEF 的 scan 是**逐 8×8 块**走的，而 `skip` 块（四个 4×4
      全 skip）占比很高 ⇒ 每帧约 **1.6 万个 skip 块 × 3 个平面 × 最多 8 行
      ≈ 38 万次** `set_row` 调用，每次只搬 **16~128 字节**、且每样本带一次 `clamp`，
      单次调用 ~20~40 周期 ⇒ 8~15 M 周期 ≈ 5~10 ms/帧，**秒杀**那 6.2 MB 大块 memcpy
      （≈7 GB/s ⇒ 0.9 ms/帧）。
      ⭐ **教训（可推广）：「少做事」要看粒度。** 总量少 ≠ 更快 ——
      这台机器上"一次 6.2 MB 的 memcpy"**比**"只拷不滤波的那 60%、但按 8 样本一段拷"
      **更便宜**。要赢必须把拷贝**聚成长串**（重排 `apply` 的扫描），而那样一来
      上限也只有 1.3%。**与第三十九刀（去块 8 线）同源：先问"省下来的是哪一档粒度"。**
      ⚠️ **另记一条**：`[profile.release]` **没有**开 `debug-assertions`（只有
      `[profile.test]` 开），所以热路径上的 `debug_assert!` 在发布版**不花钱** ——
      这一轮专门去核对过，别再怀疑它。
      ⚠️ **方法论补丁**：`ME_NO_SIMD` / 逐字节相同这类判据**只能证明"没算错"，
      证明不了"没变慢"** —— 设计推理被逐字节验证通过、性能却反向的改动，**必须实测**。

      ㊶ **PGO：−3.9%，24 轮里 21 轮更快，且逐字节相同**（2026-10-06，第四十二刀）：
      本轮最大的一刀，而且**不改一行语义** —— 先把 `cargo build --release` 的产物当
      基线，按 LLVM 的标准三趟（`-Cprofile-generate` 插桩构建 → 用真素材 1500 帧跑
      训练负载 → `llvm-profdata merge` → `-Cprofile-use` 重建）做，结果
      **与基线输出逐字节相同**（`diff -r` 24 帧），CPU 时间 **−3.9%**。
      本仓库特别吃 PGO 的原因：热路径形状**高度倾斜** ——
      `read_symbol_inner` / `decode_partition` / `decode_block` 这类"读一个符号 →
      一大串位域判断"的代码冷分支远多于热分支；环路滤波/MC 的驱动层有大量
      `filter_size == 4 / >= 8 / >= 16`、`plane == 0` 这种**几乎恒定**的判断，
      PGO 会把它们折成直线码。`lto = "thin"` + `codegen-units = 1` 已在
      `Cargo.toml`（"不跑训练也能拿"的部分），PGO 是叠在它们之上。
      落库为 **`tools/pgo.sh`**（`tools/pgo.sh <素材>`；`PGO_FRAMES` 可调，默认 1500；
      产物**复制回 `target/release/zuvrust`**）。
      ⚠️ **两个坑**：① 脚本里 `echo "…（$FRAMES 帧 × $INPUT）"` —— 变量后面紧跟**全角
      括号**，本机 zsh 把全角字符当成变量名的一部分 ⇒ `set -u` 下直接 "unbound
      variable"（**`$VAR` 后面接多字节字符一律写 `${VAR}`**）。② **PGO 与
      `-C target-cpu` 叠加**要一起定，别一边开 PGO 一边忘了另一边的 flags
      （本仓库**没有**全局 `target-cpu`，`.cargo/config.toml` 不存在，所以脚本与
      普通构建的 flags 本来就一致 —— 这一点要留在注释里，免得后人加了一边忘了另一边）。
      ⚠️ **改了热路径代码要重跑**：profile 记的是"上一版代码的执行频次"，结构变化大了
      旧 profile 的价值会衰减（不会算错，只会少赚）。

      ㊷ **熵解码的两笔"每符号诊断税"：−1.2%~−1.9%（语法隔离口径）**（2026-10-06，第四十三刀）：
      `read_symbol_inner` 是**每符号一次**的路径，而真素材实测**一帧 43.4 万个符号**
      （`AV1_TRACE_SYM` 数的：`--count=2` 共 867,730 个）⇒ 那里每多一条指令，
      一帧就是 43 万条。原来无条件做了两件事：
      ① **trace 脚手架** —— 查 3 个静态开关（`trace_sym` / `trace_sym_limit` /
      `in_traced_frame`）、读 `trace_n`、读 `symbol_range`/`symbol_value`/`label`/`tag`
      四个字段做快照、`trace_n += 1`；
      ② **越界诊断环形缓冲** —— 每符号无条件写一条 `RecentSym`（6 个字段含
      `&'static str` + `i64` ⇒ 48 字节）+ 取模 + 计数器递增。
      改法：两个总开关（`AV1_TRACE_SYM` / `AV1_RECENT`）**各只查一次**并缓存成局部量，
      其余全部落到分支里（`record_recent` 默认关；它只在越界报错时被读，
      报错正文现在会提示"加 `AV1_RECENT=1` 重跑即可拿到"）。
      ⭐ **实测口径很关键**：这个函数只占**整帧 3.2%**、却占**语法阶段 11%** ⇒
      用 `AV1_SYNTAX_ONLY=1` 隔离语法重测，信噪比高约 3 倍：
      **语法隔离 −1.9%（16/24）与 −1.2%（26/48）两次；默认全流程 +0.5%（10/24，噪声）**
      —— 与机制预测吻合（削掉该函数约 20% 的 uop ⇒ 整帧预期 −0.6%，低于这台机器的
      测量地板，所以"全流程测不出来"是**预期内**的，不是"没效果"）。
      ⚠️ **这一轮真正值钱的教训：改完必须反汇编对比热路径。**
      第一版改完**源码看起来干净得多**，但 `objdump` 一对比发现新版本该函数反而多出
      47 条指令（prologue 多了一轮栈溢出/重载）；根因是 **`trace_id = self.trace_n`
      和 `smb_before = self.symbol_max_bits` 两处"小读"漏了门控**，仍是无条件读。
      把它们也门控掉之后 fast path 才真正短下来（省掉 `trace_n` 读、`smb_before` 读、
      以及那笔 48 字节写入，代价只多一次 `OnceLock` load）。
      ⇒ **"源码里挪进了 if" ≠ "机器码里挪进了分支"**；对**每符号/每像素**级的内核，
      静态指令数是唯一能在几秒钟内拿到反馈的判据（性能测量要跑 5~10 分钟一轮）。
      **验收全绿**：24 帧与改动前**逐字节相同**、**`me-decode` 400 passed / 0 failed**。

      ㊸ **修掉"AV1+AAC 播放时音频跳帧"（fMP4 跨轨比较用了各自轨道的 tick）+ 出流改"音频优先"**（2026-10-06）：
      **症状**：AV1+AAC 的 1080p 素材播放时音频断断续续/成串跳（H.264 硬解快、余量大，不明显）。
      **复现**（`stream --video=frames --audio=pcm`，逐包记录到达时刻与 pts）：25 秒里
      音频只到内容 1.96s、视频到 3.47s；音频以 ~0.85s 一簇、每约 5 秒来一次，
      中间**11.8 秒一个音频包都没有** ⇒ 宿主的音频队列必然饿死。
      **根因**：`me-container/src/mp4.rs::pump_fragment` 把同一 `moof` 里的采样
      `sort_by_key(|s| s.decode_time)` 后入队，而 `decode_time`（`tfdt`/`stts`）是
      **各轨自己时基的 tick** —— 本素材视频 16000、音频 48000，按原始 tick 比大小
      等于"按 tick 数对齐"：音频在输出序里被推到 `16000/48000 = 1/3` 的速度。
      非分片路径 `pump_progressive` 的跨轨归并同理（两条都修）。
      **修法**：比较前换算到**公共时间轴（微秒）**（`Mp4Track::timebase().ticks_to_us`），
      同轨再用原始 tick 兜底 ⇒ 轨内顺序严格不变、跨轨按真实时间交错。
      **配套（同一症状的另一半）**：`me-cli/src/stream.rs` 的帧路径原来"读一个解一个"，
      音频出厂速度被视频解码**卡在同一节拍**（1080p AV1 软解 ~80ms/帧 > 33ms 实时）⇒
      宿主那几十毫秒的音频余量一眨眼就干。改成**音频优先**：视频采样先攒进队列
      （上限 150 帧 / 24MB），音频到了立刻解、立刻发（读包本身很便宜）；宿主自带背压
      （`MAX_AUDIO_AHEAD_SEC = 4` 秒）会自然限流。`PlayerConfig` 的缓冲窗口
      1 秒 → **6 秒**，否则引擎读不到"视频采样后面那段音频"、那 4 秒余量永远填不满。
      **复测**：25 秒里音频到 8.94s、**领先视频 3.41s**（修复前落后 1.4s）；
      交错粒度回到"每帧"；remux 产物顺序与源文件一致（V×31 起、之后 1~2 音频/视频帧）。
      **验收全绿**：全工作区测试（`me-decode` 400 / `me-container` 133 / …）、
      20 帧解码输出与改动前**逐字节相同**、`decode --audio` 整条音轨完整
      （lastPts 1228.16s ≈ 文件时长）、remux 往返正常。回填产物是 **PGO 版**
      （⚠️ `cargo build --release` 会覆盖 `target/release/zuvrust` 上的 PGO 产物，
      改完要按 `tools/pgo.sh` 的第三趟重建，别把 −3.9% 丢掉）。
      ⚠️ **仍存的物理上限**：这台 Intel 机上 1080p AV1 软解只有 ~12 fps（< 30 fps 实时），
      音频长期仍会吃紧 —— 根治只能靠解码提速（`内部优化记录` 那一长串刀）。

      ㊹ **CDEF 整帧 memcpy 改成逐块搬 —— 设计逐字节正确，性能 +14.2%，已完整回退**（2026-10-06，第四十四刀）：
      CDEF 的 `frame.clone()`（1080p 6.2 MB）单占整帧 1.3%；原想"可见区必被写满、
      只拷 padding + 对 skip 块逐块搬"。改完 24 帧 `diff -r` 逐字节相同、单测也过，
      但实测 **67.06 → 76.64 ms/帧（+9.58 ms，0/28 轮更快）**：skip 块在真素材里
      占比很高，逐 8×8 块搬要付几十万次小拷贝（每次 16~128 字节 + 每样本 clamp），
      而 6.2 MB 一次 memcpy 在 ~7 GB/s 下只要 0.9 ms。⇒ **「少做事」要看粒度**；
      回退后二进制与基线 md5 相同。详见 `内部优化记录` 二十五。

      ㊺ **反变换 8/10bit 走 8 路 i32 通道 —— −10.1%**（2026-10-22，第四十五刀）：
      **重新采样**（1080p 真素材、单线程、主线程 7762 样本）显示 `vt_forward_1d`
      已是**整帧第一热点 14.5%**（旧文档的 4.7% 来自另一份采样）—— 旧内核每条线
      只装 4 个 i64。**值域先行**：反量化钳位 |t| ≤ 2^(7+bd)，蝴蝶和
      ≤ 2^(20+bd) ⇒ 8bit **2^28**、10bit **2^30** 都装得进 i32，12bit **2^32** 不行。
      **改法**：8/10bit 且边长 ≥8 的块走 **8 路 i32**；12bit 与 4 宽/4 高的块仍走 i64。
      1D 内核保持一份实现（`simd.rs` 的 `vt_*` 用 `const I32: bool` 参数化，编译期
      折叠），新增 `vt_transpose8`（8×8 i32）与两个 8 线驱动；i32 只在列趟之后
      扩回 i64（纯位宽转换）。
      **实测**（同一二进制、`ME_NO_VT32=1` 关 i32；CPU 时间 / 100 帧 / 12 轮换序）：
      中位 **6.73s vs 7.49s，−10.1%（6/6 轮更快）**；采样里 `vt_forward_1d`
      **14.5% → ~5%**。PGO 重训后旧/新 PGO 对照：**76.2 → 67.1 ms/帧（−12.1%，8/8）**。
      **验收全绿**：24/60 帧与改前**逐字节相同**、`ME_NO_SIMD` / row-mt 顺序 /
      row-mt 并行**逐字节相同**、真素材 60 帧三平面与 dav1d **逐像素一致**、
      `me-decode` **476 passed / 0 failed**、四个非本机架构编译通过。
      **下一刀候选**：CDEF 合计约 **25%**（`cdef_filter` 自身 9.6% + `cdef_pair16`
      5.8% + `cdef_quad8` 3.7% + `dir_accum` 3.0% + `apply` 3.2%）。

      ㊻ **残差回写前的预测块拷贝按行切片 —— −4.7%**（2026-10-22，第四十六刀）：
      `add_residual` 每块先把预测从平面拷进连续的 `pred` 缓冲，原来是逐像素
      `Plane::get(x, y)` —— 每次都要在 u8/u16 两种存储之间分支 + 做边界断言。
      改成**按平面分派一次** + 整行切片：u16 直接 `copy_from_slice`，u8 逐样本
      加宽到 u16（LLVM 可向量化）。输出逐字节相同。
      **实测**（cut45 PGO vs cut46 PGO，CPU 时间 / 100 帧 / 8 轮换序）：
      中位 **7.03s vs 6.705s，−4.7%（8/8 轮更快）**；按同口径折算约 64 ms/帧。
      **验收**：24/60 帧、`ME_NO_SIMD`、row-mt 并行逐字节相同；
      workspace **1026 passed / 0 failed**。

      ㊼ **CDEF 候选偏移/抽头按帧预计算 —— 约 +1.2%，已回退**（2026-10-22，第四十七刀，否定实验）：
      `cdef_filter` 自身占 9.6%，SIMD 分支每块重算 12 个候选的 `offs`/`taps`
      （1080p 一帧约 9.7 万块）。加 `CdefTables`（`offs[plane][dir][12]` +
      `taps[tap_sel][12]`，约 4.6 KB）在 `apply` 里一次填好，输出逐字节相同；
      但实测 **6.405s → 6.480s（约 +1.2%，2/6 轮更快）**，已完整回退。
      猜测：12 项循环全是常量、已被编译器展开得很好，换表查址反而多一层
      load/cache 压力。**「少算」不等于「更快」**（与第三十九/四十一刀同源）。

      ㊽ **CDEF 右/下边界块也走 SIMD —— 约 −1~2%**（2026-10-23，第四十八刀）：
      采样里 `cdef::apply` 闭包自身是最大单项，反汇编定位到标量候选循环。临时
      计数器显示：标量只占 `cdef_filter` 调用的 **2.5%**（约 2214/90000），却
      约占整帧 **10%** —— 全是帧右/下边界块（每个像素 20 个候选 + 边界检查）。
      **改法**：SIMD 条件放宽到右/下边界（只保留 `x0>=2 && y0>=2` 与缓冲可寻址）；
      内核读平面 padding，越界候选只污染最右/最下 1~2 行/列的输出，随后只对
      `x_border = coded_w-2-x0` / `y_border = coded_h-2-y0` 两条边带用标量重算。
      左/上边界仍整套标量（无负向 padding）。`ME_NO_CDEF_EDGE=1` 回旧行为。
      **实测**（同一二进制、8 轮换序，CPU/100 帧）：中位 **7.43s vs 7.585s，
      −2.0%（7/8 轮更快）**；PGO 重训后两版对照 −0.7%（7/8）、同二进制复测
      −1.2%（4/6）⇒ 保守记约 **−1~2%**，折算约 **63~64 ms/帧**。
      **验收**：1920 宽 24/60 帧逐字节相同、`ME_NO_SIMD` / row-mt 并行逐字节相同；
      646 宽（非 8 倍数）素材的边界 SIMD 与旧标量路径逐字节相同（与 dav1d 的差异
      仍是已知的右边缘残差）；CDEF 6 项单测通过。⚠️ "两阈值都为 0 就早退"试过，
      计数器显示该流 **0 次命中**，已撤掉。

      ㊾ **去块 `filter_strength` 的常量快路径 —— 约 −0.7%**（2026-10-23，第四十九刀）：
      `filter_strength` 每条边随机读 `seg_ids` / `ref_frames` / `y_modes` /
      `delta_lfs`，再走分段与 ref/mode delta；`lvl==0` 时还要为另一侧再调一次。
      没有 delta_lf、没有 ref/mode delta、分段也不调 LF 的帧里，`lvl` 只跟
      `(plane, pass)` 有关（真素材正是这一档）。现在命中这三个条件就直接返回
      `lf_derive(lf, lf.level[i])` 的常量，grid 的随机读整段省掉。
      **实测**（同一二进制、8 轮换序，CPU/100 帧）：中位 **7.085s vs 7.135s，
      约 −0.7%（7/8 轮更快）**。顺带试过 `nv12_frame` 去清零，A/B 持平
      （bzero 不来自它，大块分配走惰性零页）⇒ 已回退。

      ㊿ **整数相位 MC 补 4 宽尾段 —— 约 −0.7%**（2026-10-23，第五十刀）：
      `mc_shift_rows` 只按 8 宽跑，`n=4`（色度/窄块）与 12/20 宽块的尾部全落
      标量 `round2_i32` 循环。补一段 4 宽内核：`loadl_epi64` 载 4 个 u16 →
      `cvtepu16_epi32` 零扩展 → 同一个 `post_round` 移位 → 128 位存 4 个 i32。
      4 宽与 12/20 宽的块整块走 SIMD，标量尾消失。
      **实测**（同一二进制、8 轮换序，CPU/100 帧）：中位 **6.81s vs 6.855s，
      约 −0.7%（5/8 轮更快）**。

      51. **i32 残差不再扩宽，直接加回预测 —— −2.7%**（2026-10-23，第五十一刀）：
      第四十五刀之后 i32 反变换算完又会把 `w·h` 个 i32 逐个扩宽成 i64 写进
      `residual`，最终加法再读回来转 i32——一写一读全是白费。现在
      `inverse_transform_2d_into` 返回 `bool`（true = 结果在 `residual32`），
      `inverse_transform_add` 直接读 i32；非翻转块按行取连续切片，内层
      `clip1(p + r)` 可被 LLVM 向量化，翻转类型走同一份带 flip 映射的标量循环。
      `debug_inverse_only` 在自己的诊断副本上转回 i64，对外契约不变。
      **实测**（同一二进制、8 轮换序，CPU/100 帧）：中位 **6.07s vs 6.24s，
      −2.7%（7/8 轮更快）**。

      52. **两次否定：CDEF 左/上边界 scratch SIMD、NV12 输出向量化 —— 均持平，已回退**（2026-10-23）：
      CDEF 用带 2 像素边框的临时缓冲把左/上边块也送进 SIMD（源/目标坐标拆成
      `sx0/sy0`），24/60/646 帧逐字节相同但 8 轮 A/B 4/8、中位 6.70 vs 6.695s；
      NV12 的 u16→u8 亮度与 4:2:0 UV 交错 AVX2 化同样逐字节相同但 8 轮 2/8、
      中位 6.645 vs 6.64s。两处都已回退，二进制与 cut51 md5 相同。
      **下一步真正有量级的是 `ME_PLANE_U8`**（71 处 `px16` 需迁移；当时开关会
      panic，已于 2026-12-28 完成，见下）。

    - **ME_PLANE_U8 试验：暂停并回退（2026-10-23，`68f6e90`）**：混合架构
      （重建 u16 / 滤镜 u8）做到逐字节正确，CDEF 亮度/色度也写了原生 u8 内核，
      但最好状态仍约 9.0s/100 帧 vs u16 6.4~7.4s（约 1.2× 慢），且新增分支让
      u16 默认路径慢约 1%。已回退到 cut51 源码；u8 实现保留在
      `e7a15b4..0cc990e`。若重启必须把重建也切 u8（多轮大改）。

    - **ME_PLANE_U8 完成并默认开启（2026-12-28）**：采用"重建期 u16、
      进滤镜链前整帧收窄 u8，之后全链路 u8"的最终方案——重建预测/残差内核保持
      u16 不变（避免把最热的变换、预测内核全部重写带来的回归风险），
      `decode_frame_wrapup` 入口一次 SIMD 收窄后，去块、CDEF、上采样、环路恢复、
      颗粒合成、参考帧存储与 NV12 输出全部走 u8；10/12bit 仍保持 u16。
      `ME_PLANE_U8=0` 可退回旧 u16 路径用于对拍。主要改动：
      * `simd.rs` 新增 u8 去块（`deblock_edge4_u8` / `deblock_edge8_h_u8`）、
        u8 运动补偿横向/纵向内核（`mc_*_u8`）、u8↔u16 收紧/扩宽、u8 CDEF
        方向与成对内核、u8 复合平均、u8 矩形拷贝等 AVX2 内核；`deblock.rs`、
        `cdef.rs`、`inter.rs`、`warp.rs`、`intra.rs`、`parallel.rs`、`upscale.rs`、
        `grain.rs` 接入 u8 平面；`lr.rs` 暂保留整帧 u16 桥接（内核尚只吃 u16，
        桥接后输出仍为 u8，已验证逐字节一致且整体仍有净收益，后续可再原生化）。
      * 顺带修复一个既有子 8×8 色度预测缺陷：`inter.rs` 判断 `someUseIntra`
        时用 `bsize < BLOCK_8X8` 枚举序，漏掉了枚举号排在后面的
        `BLOCK_4X16` / `BLOCK_16X4`（同样是子 8×8）。在混合帧内/帧间邻块的
        4×16/16×4 块上会跳过色度预测、把残差加到池化残留像素上；改为按
        宽高 `< 8` 判断后，`feat_420` 48 帧 u8/u16/dav1d 三者逐字节一致。
      * 验证结果（2026-12-28，`vm` 2 核）：`cargo test -p me-decode --features video`
        494 passed；`av1_1080_100.mp4` 100 帧默认 u8 与 `ME_PLANE_U8=0` 均与
        dav1d 逐字节一致；`lr_grain_30.mp4` 30 帧 u8==u16；合成特性流
        `feat_420.mp4` 48 帧 u8==u16==dav1d；对齐后的 4:4:4 / 10bit / 灰度合成流
        u8==u16 且 0 报错；`ME_NO_SIMD=1` 与默认逐字节一致；`lr4.mp4` 前 9 帧
        u8==u16（帧 6/8 与 dav1d 的既有差异与帧 10 既有算术越界属原解码器问题，
        未在本轮引入）。
      * 性能/内存（交替多轮中位，wall/RSS）：1080p 100 帧 **1983ms / 73.2MB**
        vs u16 **2041ms / 100.2MB** vs 基线 **2063ms / 100.2MB**（约 −3.8% 时间、
        −27% 峰值 RSS）；`lr_grain_30` 30 帧 **1059ms / 71.2MB** vs u16
        **1083ms / 97.6MB**；`feat_420` 48 帧 **175ms / 15.6MB** vs u16
        **180ms / 17.0MB**。

    - **已知问题：帧右边界超块伸出区（`coded 宽不是 8 的倍数`时）**：当
      `FrameWidth % 8 != 0`，`MiCols*4 > FrameWidth`，最后一列超块会伸到帧右边界以外。
      参考实现里那块像素是**重建出来的**（帧缓冲的 border 承接），2026-10-03 起我们
      也一样重建了（见下一条），于是去块/CDEF 在最后一列超块上的偏差从约 0.7% 降到
      **0.55%（`aom_640_sr_fix12`：Y 1257 点、max 3、只落在最右 20 列、U/V 逐像素一致）**，
      **但没清零**（剩下的嫌疑在右边缘的滤波/上采样取址）。隔离实验：**非超分**的
      `plain_646`（非 8 的倍数）同样差、而 `plain_640`（8 的倍数）逐像素一致 ——
      与超分无关。此前所有用例的宽度恰好都是 8 的倍数（640 / 1920），所以这个边界
      问题一直没暴露。
    - **真素材逐像素一致（2026-10-03）**：B 站 ASMR 1080p（1920×1080、sb128、B 金字塔）
      **60 帧与 dav1d 全平面逐像素一致**（曾长期停在 Y 39 / U 260 / V 379 点、max 1）。
      两层根因都不是"预测的像素运算"，而是两处**边界语义**：
      1. **CFL 的 `lumaAvg`**（色度）：§7.11.5 的 `MaxLumaW/MaxLumaH` 是**块自身的范围、
         ＊不钳帧＊**（§7.12.3 `transform_block` 原文 `MaxLumaW = startX + stepX * 4`）——
         帧底那块 32×32 亮度变换块整个探出到 y=1088，参考解码器**真的重建并累加**
         帧外那 8 行；我们当年把 MaxLuma 钳到帧内、又裁掉了帧外像素的写回
         （注释写的"裁掉等价"是错的）⇒ `lumaAvg` 偏 4（Q3），帧底色度块**连可见行**
         一起被拉偏 ±1，且沿参考链跨帧传染。
      2. **warp 的取整**（亮度）：规范 §4.7 的 `Round2` 与 dav1d 的 `FILTER_WARP_RND`
         都是"加半再**算术右移**"，我们当时默认走的是 `Round2Signed`（远离零取整），
         只在**恰好半格**时不同 —— 真素材就是撞上了那几处。
      验证：`AV1_WARP_SIGNED=1` 回旧行为 ⇒ Y 恰好回到 39 点、U/V 仍 0（因果干净）；
      13 条受控流与 384 条单测全过、row-mt 串并行逐字节相同。
      定位方法与新插桩见 `内部回归记录` 的"收尾"一节与
      `tools/av1ref/README.md`。
      ⚠️ **覆盖盲区**：13 条受控流**既没有** "≥64×64 + DIFFWTD + 亚像素 MV"、
      **也完全没有 warp 块**（试过平移/缩放/旋转三组参数都造不出来）—— 这两层只有
      真素材对拍抓得到，受控流只保证"不退化"。
  - 序列头与帧头末尾都带**位偏移硬校验**（`trailing_bits` / `byte_alignment` /
    帧头 OBU 的 `trailing_bits`）：少读或多读一位，填充位里就会混进真实数据。
    真素材 5.5 万帧 × 3 万瓦片全过，说明整段位长没有系统性偏差。
  - 实测（MacBookAir9,1 / i5-1030NG7）：`VTIsHardwareDecodeSupported('av01') = false`、
    `VTDecompressionSessionCreate` 返回 `-12906 kVTCouldNotFindVideoDecoderErr`
    —— Intel 机的 VideoToolbox **连软件兜底都没有**，所以 AV1 在 Intel 机上只能靠自研软解。
  - 采样形态：**AV1 的采样不做任何转换**（OBU 流原样送进解码层）。以前
    `decode`/`stream` 把 AV1 采样也按 H.264 做了 Annex-B→AVCC 转换，症状是
    **一帧都不解、进程还退出 0**（现在统一走 `convert::to_decoder_sample`）。
- **AAC 解码器的瞬态丢样已修（2026-09-27）**：`EightShort` 紧跟 `LongStop` 的瞬态对
  附近会丢掉 **448 个样本**（输出纯零）—— 根因是长↔短窗过渡窗的**平坦段写成了 0**：
  短序列只占 `[448,1600)`，`LONG_START` 的 `[1024,1472)` 与 `LONG_STOP` 的 `[576,1024)`
  这两段没有任何短块提供能量，必须由本帧把信号原样送过去（窗口值 1.0）。
  现在：`afconvert` 的素材与参考解码结果，稳态帧逐样本最大差 ≤ ±110、**整段 rms 差
  0.1%~0.8%**（对齐 2112 样本预热后）；纯静音素材与修复前**一个样本都不差**（说明改动
  只落在过渡帧上）。滤波器组另有一条"完美重建"自校验单测（纯合成频谱，不依赖样例文件）。
  **验证口径**：要按"逐帧 rms + 最大差"比，不能只看"逐频率分量误差 <1%" —— 448 个样本
  被清零在频谱上不显眼。

## 八、合并吞吐（2026-12-09）

合并（`mux` / `remux`）是宿主最常走的一条路，此前**没有基准**，只能凭感觉。
这一轮先补基准再动刀，三处改动全部**产物逐字节不变**（改前/改后 sha256 相同）。

### 8.1 怎么量

`crates/me-cli/examples/gen_bench.rs` 生成可重复的合成输入（不进产物）：

```bash
cargo run --release -p me-cli --example gen_bench -- /tmp/zuvrust-bench 600 8000
# → video.m4s 137 MB（600 s / 30 fps / 8 KB 一帧）+ audio.m4s 5 MB（43 帧每秒）
```

口径按本仓库既有纪律：**同一台机器上改前/改后两个二进制交替各跑 N 轮**，
比 `user+sys`（CPU 时间）的配对值 —— 墙钟在这台机器上波动 20% 以上，不可用。
实测 5 轮配对（`mux out.mp4 video.m4s audio.m4s`）：

| 轮次 | 改前 CPU | 改后 CPU |
|---|---|---|
| 1 | 2.16 s | 0.85 s |
| 2 | 1.92 s | 0.79 s |
| 3 | 2.06 s | 0.88 s |
| 4 | 2.04 s | 0.79 s |
| 5 | 1.90 s | 0.86 s |

配对中位 **2.04 → 0.85 s（2.4 倍）**，5/5 轮方向一致、区间不重叠。
其它容器同样受益：`.mkv` 1.57 → 0.83 s（1.9 倍），`.ts` 0.87 → 0.80 s（读缓存）。

### 8.2 三刀

1. **渐进式 MP4 的载荷暂存加 `BufWriter`（1 MiB）** —— `mp4.rs` 的 `ProgPayload`
   原来是裸 `File`，逐采样 `write_all` ⇒ **一帧一次 write syscall**（43800 帧）。
   实测 sys 0.95 s → 0.30 s。这是单笔最大的一刀，也是唯一"纯 I/O 层"的。
2. **进度行先判节流再构造** —— `mux.rs` 的主循环原来每帧都调 `progress_line()`
   建一个 `serde_json::Value`（Map + 若干 String 分配），而节流后 200 ms 才真正输出
   一次。改成 `reporter.due()` 先判断。user 1.45 s → 1.13 s。
3. **Annex-B → 长度前缀只扫一遍** —— `convert.rs` 的 `annexb_to_avcc` 原来
   `split_annexb` 拆成 `Vec<&[u8]>` 再逐个拷贝；调用方（mp4/mkv 的 `convert_sample`）
   还**先 split 一次做校验**，同一帧扫两遍、分配三个 Vec。现在：
   - 新增 `annexb_to_avcc_checked`：单次扫描、边扫边写，顺带报告"有没有 NAL"；
   - 起始码查找用 **SWAR**（一次比较 8 字节找 `0x00`），不再逐字节；
   - `write_packet` 从 1.1 s → 0.35 s。
4. **合并路径的读缓存** —— `mux.rs` 的 `CachedSource`：解封装器每取一条采样就
   `read_at` 一次，裸 `FileSource` 等于一帧一次 `pread`。1 MiB 顺序窗口把 syscall
   从 43800 次压到几百次。**只作用于 `mux_to_file`**，`probe` / 播放 / 下载的
   `ReadAt` 语义不变（那里可能有并发随机读，加缓存反而有害）。

### 8.3 剩下的瓶颈

`.mp4` 的 CPU 里还有 **~0.3 s 是收尾把暂存载荷拷进产物**（143 MB 读 + 写）。
根因是渐进式 MP4 的 `moov` 必须前置，而采样表大小要等全部采样写完才知道，
所以载荷只能先落临时文件。要消掉它得"预留 moov 空间 + 溢出降级"，会改变产物结构
（多一个 `free` 盒）并引入一条难测的降级路径 —— **这一轮没做**，留待有明确需求时再评估。
`.mkv` / `.ts` 没有这个二次拷贝，所以它们的 0.8 s 已经接近"读一遍 + 写一遍"的下限。

### 8.4 不标准输入的对拍

单次扫描与 SWAR 是**逐字节等价**的重写，所以验收不是"跑通了"，而是**与旧实现逐字节相同**：

- `single_pass_scan_matches_reference_on_every_short_combination`：穷举长度 ≤ 9 的
  `{00, 01, AA}` 全部组合（**11.8 万条**，含 3/4 字节起始码、连续起始码、空 NAL、
  末尾只剩起始码、完全没有起始码）× 4 种 `nal_len`，逐条与"`split_annexb` + 逐个拷"的
  参照实现比对；同时断言 `any` 与 `split_annexb(...).is_empty()` 一致。
- `single_pass_scan_matches_reference_on_random_data`：2 万条随机数据（字节分布刻意偏向
  `0x00`/`0x01`，命中起始码的概率远高于真实码流）× 4 种 `nal_len`。
- `find_zero_finds_every_zero`：穷举 8 字节的 `{00, 01, FF}` 组合 × 全部起点，
  逐个断言"第一个 0 的位置"—— SWAR 漏一个 0 就等于丢一个起始码。
- `cached_source_reads_exactly_like_the_raw_source` / `..._streams_sequentially...`：
  4000 次随机读 + 顺序流式读，与裸 `Cursor` 比**返回值与内容**；覆盖命中窗口、
  跨窗口边界、比窗口大的请求、末尾短读、越界。

端到端另有一组"不标准但真实"的用例（`me-cli/src/mux.rs`）：

| 用例 | 为什么真实 |
|---|---|
| 一帧里 3 个 NAL（SPS+PPS+IDR，3/4 字节起始码混用） | TS 源转封装的常态 |
| 一帧 1.5 MiB（超过 1 MiB 读缓存窗口） | 4K / 高码率的 I 帧 |
| 采样时长为 0 + 起点 12.5 s | 分片输入的 `mvhd` 常是 0，HLS 分片不从 0 开始 |
| 截断的输入 | 下载中断 / 磁盘满 —— 必须明确报错且**不留半截产物** |

⚠️ 截断那条同时覆盖 `CachedSource` 的短读：缓存窗口要如实返回"只读到这么多"，
不能补齐、也不能假装成功。
