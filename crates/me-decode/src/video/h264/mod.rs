//! **自研 H.264 软解**（进行中）。
//!
//! ## 为什么必须有它
//!
//! [`crate::lib`] 的后端策略是"硬解优先，自研软解兜底"，而 H.264 是**覆盖面最广**
//! 的那个编码：`ME_DECODE=software`（宿主「设置 → 视频 → 解码方式 → 仅软解」）
//! 这一档以前在 H.264 上是死路 —— 硬解起不来（老机器、无 GPU 的容器、
//! 驱动不认这张卡）就彻底没得播。AV1 那条路已经证明"自研软解"是可行的
//! （[`crate::video`]），H.264 补齐之后，**两个最主流的编码都有兜底**。
//!
//! ## 与硬解共用同一套"共识层"
//!
//! 参数集与切片头的解析**不在这里重写** —— [`crate::h264`] 那份是照 §7.3 逐字段
//! 写的、三个硬解后端（VideoToolbox / VA-API / Media Foundation）已经在用，
//! 而且它已经把"引擎不支持什么"用 [`crate::h264::Sps::check_supported`] 说死了
//! （8 位 4:2:0、逐行帧、滑动窗口参考帧标记）。软解**沿用同一口径**：
//! 支持面与硬解完全一致，用户切到软解不会突然多出或少掉某种素材。
//!
//! ## 分层（照 H.264 的解析顺序，与 AV1 那套"逐层对拍"同一个做法）
//!
//! | 层 | 内容 | 状态 |
//! |---|---|---|
//! | NAL / 访问单元 | AVCC 长度前缀切分、类型分类、参数集按 id 注册（含中途更新）| [`nal`] ✅ |
//! | 参数集 / 切片头 | §7.3.2 / §7.3.3 全字段 + §8.2.1 POC + §8.2.4/8.2.5 参考帧列表 | [`crate::h264`] ✅（硬解共用的那份）|
//! | 像素容器 | 三平面（紧 stride）+ 裁剪 + 紧凑 NV12 输出 | [`frame`] ✅ |
//! | 熵层·CAVLC | §9.2 `coeff_token` / `level` / `run_before` / `total_zeros` | [`cavlc`] ✅（表由 [`cavlc_tables`] 自动抄自规范，脚本带前缀码/Kraft/条数三重自检）|
//! | 熵层·CABAC | §9.3 算术解码器 + §9.3.1 上下文初始化 + 残差/宏块层（I/P/B 切片）| [`cabac`] / [`cabac_mb`] ✅ |
//! | 宏块层（**I 切片**）| §7.3.4 `mb_type` / `mb_pred` / `coded_block_pattern` / `mb_qp_delta` / `residual()` + `nC` 推导（§9.2.1 第 4~7 步）+ `I_PCM` | [`mb`] ✅ **真实 IDR 切片上「恰好停在 `rbsp_trailing_bits`」已过**（两枚夹具见 [`mb`] 的单测）|
//! | 宏块层（**P 切片**，CAVLC）| `mb_skip_run` / `mb_type` 表 7-13 / `sub_mb_type` 表 7-14 / `ref_idx` / `mvd` | [`mb::decode_p_slice`] ✅ |
//! | 宏块层（**B 切片**，CAVLC + CABAC）| `mb_type` 表 7-14、L0/L1/Bi、空间/时间 direct、多参考帧、显式/隐式加权 | [`mb::decode_b_slice`] / [`cabac_mb::decode_b_slice`] ✅ |
//! | 帧内预测 | §8.3 `I_16x16` 四种 / `I_NxN`（4×4 / 8×8 各九种）/ 色度四种 + 参考样本低通 | [`intra`] ✅（**纯函数**，单测钉住方向模式、DC 的三种回退、8×8 的参考滤波）|
//! | 反变换 | §8.5 反扫描 + 反量化 + 4×4/8×8 整数变换 + `Intra16x16`/色度 DC 的 Hadamard | [`transform`] ✅ |
//! | 重建接线 | 取参考样本（宏块级 + **块级**可用性）→ 预测 → 加残差 → 写回 | [`reconstruct`] ✅ 能出帧（`ME_DECODE=software` 已跑通）|
//! | 去块滤波 | §8.7 遍历顺序、阈值（表 8-16/8-17）、`bS < 4` 与 `bS == 4` 两套滤波器、亮度与色度、逐位置帧间 `bS` | [`deblock`] ✅ |
//! | 帧间预测（**P 切片**）| §8.4.1 运动矢量预测（按 ref 匹配数分支）、§8.4.2 六抽头 + 双线性亚像素插值、加权预测 | [`inter`] ✅ 单参考列表 |
//! | 参考帧管理 | 滑动窗口标记、POC（type 0 / 2）、按 POC 输出重排 | [`H264Decoder::decode_picture`] ✅ |
//! | 帧间预测（B 切片）| 双向预测、空间/时间 direct（L0/L1 推导）、显式/隐式双向加权 | [`inter`] / [`reconstruct`] ✅ |
//! | §8.7 去块的帧间 bS | `bS = 2/1` 两档（非零系数、运动矢量/参考索引差异）| [`deblock`] ✅（逐 4×4 位置；色度按对应亮度边）|
//!
//! ## 现状：I 切片已经**逐样本等于 ffmpeg 的原生解码器**（2026-10-06）
//!
//! `ME_DECODE=software zuvrust decode <片> --count=N --out=…` 在 libx264 编的
//! CAVLC 流上跑通，输出紧凑 NV12。判据是 `tools/h264ref/`：把同一个访问单元
//! 用 **ffmpeg 自带的 h264 解码器**解成 NV12，**逐样本**比。
//!
//! | 覆盖 | 用例 | 结果 |
//! |---|---|---|
//! | 帧内三种模式 | `nodeblock_flat` / `_quad` / `_grad` / `_moving` | **0 差异** |
//! | AC 系数 + 多个 QP | `nodeblock_detail`（crf 18）/ `_qp12` / `_qp30` | **0 差异** |
//! | 色度残差（`cbp_chroma != 0`）| `nodeblock_color` | **0 差异** |
//! | 盘面预测 | `nodeblock_diag` | **0 差异** |
//! | 8×8 变换（`transform_size_8x8_flag`）| `nodeblock_detail_8x8` | **0 差异** |
//! | 高频纹理 | `nodeblock_noise` | **0 差异** |
//! | **§8.7 去块** | `deblock_grad` / `_quad` / `_detail` / `_color` / `_noise` | **0 差异**（对照**含去块**的参考帧）|
//! | §8.7 去块 + 8×8 变换 | `deblock_detail_8x8` / `deblock_color_8x8` / `deblock_grad_8x8` | **0 差异** |
//! | CABAC I/P | `cabac_p_*`（5 组 × 6 帧，含去块）| **0 差异** |
//! | 帧间（含去块）| `inter_grad` / `inter_detail` | **0 差异**（`inter_color` 的色度插值、`inter_moving` 的 CAVLC 参考索引仍是既有遗留）|
//!
//! 回归测试 [`mb::tests::a_real_i_slice_reconstructs_bit_exactly_like_the_reference`]
//! 把两枚**真实访问单元 + 参考 NV12** 固化进 `testdata/`，任何机器上 `cargo test` 都能跑，
//! 覆盖"切片头 → CAVLC → 宏块层 → 预测 → 变换 → 色度 → 去块 → NV12"整条链。
//!
//! ### 两条踩过很多次的坑（写在这里，别再犯）
//!
//! 1. **规范 PDF 的文字层在"数字"上不可信**：`2^5` 会被抽成 `25`、表 8-16/8-17 的
//!    矩阵根本抽不出来。凡是从文字层抄的数字，一律用 `pymupdf` 渲染成图**再看一遍**
//!    （`tools/gen_h264_cavlc_tables.py` 那套抽取脚本 + 渲染复核是同一件事的两面）。
//! 2. **`x264-params deblock=0:0` 不是"关掉去块"**，它只是"用 QP 推导的默认强度"。
//!    拿"没去块"的参照只能在**解码侧** `-skip_loop_filter all`（`make_cases.py` 会把
//!    那份落到 `<name>.refnoflt/`）。开发去块那一层时靠它把"预测+变换"和"去块"分开验。
//!
//! ## CABAC（2026-12-29）：I / P 切片**逐样本等于 FFmpeg**
//!
//! | 层 | 状态 |
//! |---|---|
//! | §9.3.1 算术解码器（`decode_decision` / `bypass` / `terminate`）| ✅ 与 FFmpeg 的 C 实现**逐 bin 一致**（用它当参照跑同一段码流对拍）|
//! | §9.3.1.1 上下文初始化 | ✅ 表按规范生成；公式是 `((m * SliceQPY) >> 4) + n` |
//! | I 切片宏块层（mb_type / 帧内模式 / cbp / qp_delta）| ✅ 与 CAVLC 解码同一内容的语法逐项一致 |
//! | I 切片残差（I16 DC / 4×4 AC / 色度）| ✅ **逐样本等于 FFmpeg**：平坦、渐变、噪声，QP 0 / 27 / 30，16×16 ~ 64×48 全 0 差异 |
//! | P 切片（skip / mb_type / ref_idx / mvd / 16×8 / 8×16 / 残差）| ✅ `cabac_p_{grad,moving,detail,color,noise}` 各 6 帧，`--noflt` 对拍全 0 差异 |
//! | B 切片（CAVLC + CABAC：L0/L1/Bi、8×8、多参考、显式/隐式加权、空间/时间 direct、去块）| ✅ 对拍 FFmpeg 逐样本 0 差异 |
//!
//! CABAC 现在**默认启用**（软解按 PPS 的 `entropy_coding_mode_flag` 选择 CAVLC 或 CABAC）。
//!
//! ### 已经踩过、值得记下来的五个坑
//!
//! 1. **上下文初值公式**：是 `((m * SliceQPY) >> 4) + n`，**不是**
//!    `((m * (SliceQPY − 26)) >> 8) + n`。后者在 QP=26 附近才碰巧接近，别的 QP 上
//!    整组上下文都错，症状是"前几个 bin 看着对，越往后越错，最后读不到
//!    `end_of_slice_flag`"。
//! 2. **`condTermFlag` 的"未加权"那几处**：`mb_type` / `mb_skip_flag` /
//!    `intra_chroma_pred_mode` / `transform_size_8x8_flag` 的左邻与上邻**各算 1**；
//!    `coded_block_pattern` / `cbf` / `ref_idx` 才是 `A + 2B`。写成 2 倍会让
//!    第二行第一个宏块开始错位。
//! 3. **邻居不可用时的默认值不是 0**：DC 块的 `cbf` 按 `b_intra`（=1）算；
//!    亮度 `coded_block_pattern` 按 `0xF`（四位全 1）算 —— 对应实现里邻居 cbp
//!    记成 `-1` 的那套写法。按 0 算，第一个宏块的上下文就偏 3。
//! 4. **`I_PCM` 之后算术解码器要重启**（对齐 → 原始样本 → `codIRange = 510`），
//!    不是继续用旧状态。
//! 5. **"邻居不可用"不等于"没有系数"**：`coded_block_flag` 的左/上邻居在
//!    画面外或还没解到时按 **1** 算（实现里是 `non_zero_count = -1`）。而且
//!    **当前宏块自己也算"没解到"**（它要整块解完才打 `decoded` 标记）——
//!    必须把"同一宏块内、已经按块顺序解过的邻居"和"别的宏块、还没解到"区分开，
//!    否则宏块内所有邻居恒为 1，第 4 个块的上下文从 95 变 96，从那里开始整片错。
//! 6. **当前宏块的 MVD 缓存要按分区逐步可见**：`mvd_abs_get` 不能因为
//!    `decoded[addr] == false` 就把当前宏块已解的 8×8/16×8/8×16 分区当成不可用；
//!    否则同一宏块内后续分区的 `amvd` 恒为 0，MVD 上下文会错位。
//! 7. **16×8 / 8×16 的 MVP 不是中位数**：先看方向邻居（16×8 上块看上方、下块看
//!    左侧；8×16 左块看左侧、右块看上右对角），ref 相同时直接采用，否则才退回
//!    带 ref 匹配计数的三邻居中位数。
//!
//! 8. **跳过宏块的 `QPY` 也是当前切片的 QP**：`skip_macroblock` 以前建 `MbInfo` 时
//!    走 `..Default::default()` 把 `qp_y` 留成 26；它不影响预测像素（所以 `--noflt`
//!    对拍看不出来），但去块滤波的 α/β 会按 26 算，跳过宏块的边被过度滤波
//!    （QP 14 的流上会凭空多滤出 1 阶差异）。现在由调用方把当前 `qp_y` 传进去。
//!
//! ## 现状（2026-11-05）：P 切片已经能出画
//!
//! `ME_DECODE=software` 现在能解 **CAVLC 的 I/P 切片**（Baseline / 一部分 Main）。
//! 验收口径与 I 切片一样是**逐样本对比 FFmpeg 的原生解码器**（`--skip_loop_filter
//! all` 跳过参考侧的去块，这样能把"帧间预测/变换"与"去块"分开验）：
//!
//! | 用例 | 结果 |
//! |---|---|
//! | `partitions=none`（只 16×16）+ 运动 | 前两帧 **0 差异**，之后亮度差 ≤1 |
//! | `partitions=all`（含 8×8 子分区）| 前几帧 **0 差异**，个别宏块差几个样本 |
//! | 16×8 / 8×16 分区 | 能解，**个别宏块的 MV 与参考不一致**（见下）|
//! | 色度 | 帧间时**最多差 1–2**（插值取整口径），I 帧 **0 差异** |
//!
//! ### 三条已经踩过、别再犯的坑
//!
//! 1. **运动矢量预测不是"对可用邻居取中位数"**：要先数**参考索引与当前相同的
//!    邻居个数**（0 / 1 / ≥2 三种分支，见 [`inter::predict_mv`]）。写错的表现
//!    不是崩，而是"整块偏 5～20 个像素"。
//! 2. **跳过宏块（`mb_skip_run`）走的是 §8.4.1.1，不是 §8.4.1.3**：左或上邻居
//!    **不可用**就整体归零；左/上邻居是**帧内**则按 0 参与但不归零。两种"没有 MV"
//!    必须分开记（网格里 `-1` = 不可用、`-2` = 帧内），否则跳过的平坦区会被
//!    邻居的 MV 一路带走。
//! 3. **P 切片的循环不能"末宏块之后再读一个 `mb_skip_run`"**：那几位是
//!    `rbsp_trailing_bits`，症状是"多读了 1 位"。
//!
//! ### 已知限制
//!
//! **一张图拆成多个切片时还不通**：x264 在 320×240 以上会按高度自动切 3 个切片，
//! 实测第二个切片（`first_mb_in_slice > 0`）从第 7 个宏块起语法错位
//! （症状是 `QPY` 越界）。单切片素材（本项目全部回归用例）正常。
//! 排查入口：`H264_TRACE_MB=1` 会打出每个切片的 `first_mb`，配合
//! `H264_TRACE_MVP=1` / `H264_DUMP_MV=1` 定位。
//!
//! ## B 切片（2026-12-29）：CAVLC / CABAC 全链路**逐样本等于 FFmpeg**
//!
//! 覆盖 `B_L0_16x16` / `B_L1_16x16` / `B_Bi_16x16` / 16×8 / 8×16 / 8×8、空间 direct、
//! 多参考帧（`ref_idx_l0/l1 >= 2`）、`weighted_bipred_idc` 0/1/2（含隐式时域距离加权）、
//! CAVLC 与 CABAC 的 8×8 变换（`transform_size_8x8_flag`）以及 B 切片的去块 bS。
//!
//! | 用例组 | 结果 |
//! |---|---|
//! | `/tmp/bcases`（6 个 96×64：CAVLC/CABAC × moving/detail/color）| 12 帧 **0 差异** |
//! | `/tmp/bcases_more`（6 个 128×96：`8x8` / `ref3` / `weighted` × CAVLC/CABAC）| 12 帧 **0 差异** |
//! | 既有 I/P 回归集（`/tmp/h264cases_full`、`/tmp/h264cases2`）| 全部 **0 差异** |
//!
//! 踩过的关键坑：
//!
//! 1. **CABAC 8×8 亮度块不读 `coded_block_flag`**：4:2:0 下 `cat == 5`（`CAT_LUMA8`）
//!    时 CBP 已说明该 8×8 块有系数，直接进入显著系数图；多读一位会让 CABAC 从
//!    第一个 8×8 块起整段错位（I 帧整帧花屏）。
//! 2. **CAVLC P 切片也要读 `transform_size_8x8_flag`**：`CBP` 之后、`mb_qp_delta` 之前，
//!    只要 `dct8x8_allowed && (cbp & 15) && !IS_INTRA`；P_8x8 的 `allow_t8` 初值为 true，
//!    四个 `sub_mb_type` 只要出现非 0（非 16×16）就置 false。
//! 3. **CAVLC 8×8 去块 bS 按 CBP 组位判残差**：8×8 变换时四个 4×4 子块共享一个
//!    “有残差”判定，不能逐 4×4 读 `tc.luma_get`。
//! 4. **隐式双向加权 `weighted_bipred_idc == 2`**：按 §8.4.2.3 由当前帧与 L0/L1
//!    参考帧的 POC 距离推导 `w0/w1`（`logWD=5`、`w0+w1=64`，对称参考走 32/32）；
//!    单向预测继续走原有显式/恒等权重。
//! 5. **8×8 参考样本滤波的右上可用性**：`p[0..7]` 与右上 `p[8..15]` 分开判断，
//!    右上不可用时 `p′[8..15]` 直接取原始 `p[7]`（不是滤波后的 `p′[7]`）。
//!
//! ### 时间 direct（`direct_spatial_mv_pred_flag == 0`）
//!
//! 按 §8.4.1.2.2 从 `RefPicList1[0]` 的同位 4×4 块推导：参考索引按画面身份
//! （frame_num / 长期索引）映射到当前 RefPicList0，再按 POC 距离做 MV 缩放
//! （`mvL0 = scale * mvCol`、`mvL1 = mvL0 - mvCol`，L1 参考索引恒为 0）。
//! 空间 direct 的 `colZeroFlag` 按**每个 8×8 象限**分别判断（同位帧为 8×16 /
//! 16×8 分区时各象限可能一边为零一边不为零），且去块 bS 比较参考帧时用
//! 画面身份而不是原始 ref_idx（重复补齐槽位指向同一画面）。
//!
//! ### 已知限制
//!
//! - **多切片**：`first_mb_in_slice > 0` 的后续切片上下文/邻居可用性仍需单独验证。
//!
//! ## 下一步
//!
//! 1. **多切片**：`first_mb_in_slice > 0` 的后续切片上下文/邻居可用性需要单独验证。
//! 2. 完成 H.264 后按用户要求转向其他解码器。
//!
//! ## 诊断开关
//!
//! | 开关 | 作用 |
//! |---|---|
//! | `H264_TRACE_FRAME=1` | 每帧一行：`poc / frame_num / 切片数 / MB 数 / 是否有残差` |
//! | `H264_TRACE_MB=1` | 逐宏块：`addr / mb_type / qp / cbp / 预测模式` |

pub mod cabac;
pub mod cabac_mb;
pub mod cabac_tables;
pub mod cavlc;
pub mod cavlc_tables;
pub mod deblock;
pub mod frame;
pub mod inter;
pub mod intra;
pub mod mb;
pub mod nal;
pub mod reconstruct;
pub mod transform;

use me_core::{MediaError, Result};

use crate::h264::{self, Pps, SliceHeader, Sps};
use crate::VideoDecoder;
use crate::VideoFrame;

use frame::FrameBuf;

/// 自研 H.264 软解器。
pub struct H264Decoder {
    /// 初始化配置（`avcC` 原文 + NAL 长度前缀宽度）——喂进来的采样是 AVCC。
    cfg: h264::Config,
    /// 按 id 索引的参数集（码流中途可以更新）。
    ps: nal::ParamSets,
    /// 已解码待输出的图（按 POC 重排的输出顺序缓冲）。
    ready: Vec<ReadyPic>,
    /// 显示顺序缓冲的容量（`max_num_reorder_frames`）。
    reorder: usize,
    /// 吃过的采样数 / 解出的图数（诊断用）。
    samples: u64,
    pictures: u64,
    /// 短期参考帧，**最近解码的在前**（滑动窗口维护，MSB 还没做 MMCO）。
    refs: Vec<RefFrame>,
    /// 参考帧上限（`max_num_ref_frames`）。
    max_refs: usize,
    /// 长期参考帧索引上限（`MaxLongTermFrameIdx`）；`None` 表示 -1（没有长期参考帧）。
    max_long_term_frame_idx: Option<u32>,
    /// 上一张参考图的 `frame_num`（§8.2.5.3 frame_num 跳号推断用）。
    prev_ref_frame_num: Option<u32>,
    /// §8.2.5.3 推断出的不存在的短期参考帧占用的 DPB 槽位数
    gap_placeholders: usize,
    /// POC 推导需要的"上一张参考图的 lsb/msb"（§8.2.1.1）。
    poc: PocState,
}

/// 一张短期参考帧。
struct RefFrame {
    frame: FrameBuf,
    frame_num: u32,
    poc: i32,
    /// `Some(idx)` = 长期参考帧（LongTermFrameIdx）；`None` = 短期参考帧
    long_term_frame_idx: Option<u32>,
    /// 该帧解码后的 4×4 运动信息（B 切片 direct 读同位帧用，存放的是去块前语法值）
    motion: mb::MotionSnapshot,
}

/// §8.2.1.1（`pic_order_cnt_type == 0`）要的上一次状态。
#[derive(Default, Clone, Copy)]
struct PocState {
    prev_msb: i32,
    prev_lsb: i32,
}

/// 一张已经解完、等着按显示顺序吐出去的图。
struct ReadyPic {
    frame: FrameBuf,
    poc: i32,
    pts_us: i64,
}

impl H264Decoder {
    /// 用 `avcC` 打开（`config` 就是容器给的解码器初始化数据）。
    pub fn open(config: &[u8]) -> Result<Self> {
        let cfg = h264::Config::parse(config)?;
        let mut ps = nal::ParamSets::new();
        ps.load_from_avcc(config)?;
        let reorder = cfg.sps.max_num_reorder_frames() as usize;
        let max_refs = cfg.sps.max_num_ref_frames.max(1) as usize;
        tracing::info!(
            "H.264 自研软解：{}×{}（编码 {}×{}）、重排深度 {}、{}",
            cfg.sps.width(),
            cfg.sps.height(),
            cfg.sps.coded_width(),
            cfg.sps.coded_height(),
            reorder,
            profile_name(cfg.sps.profile_idc)
        );
        Ok(Self {
            cfg,
            ps,
            ready: Vec::new(),
            reorder,
            samples: 0,
            pictures: 0,
            refs: Vec::new(),
            max_refs,
            max_long_term_frame_idx: None,
            prev_ref_frame_num: None,
            gap_placeholders: 0,
            poc: PocState::default(),
        })
    }

    /// 打开时的"进度说明"（日志/诊断用，与 AV1 的 `decode_outlook` 同角色）。
    pub fn outlook(&self) -> String {
        format!(
            "自研 H.264 软解：{}×{} {}、重排深度 {}",
            self.cfg.sps.width(),
            self.cfg.sps.height(),
            profile_name(self.cfg.sps.profile_idc),
            self.reorder
        )
    }

    /// 把 `ready` 里的图全部按 POC 升序吐出（IDR 开始新 CVS / flush 时用）。
    fn drain_ready(&mut self) -> Vec<VideoFrame> {
        let mut out = Vec::new();
        while !self.ready.is_empty() {
            let Some(idx) = (0..self.ready.len()).min_by_key(|&i| self.ready[i].poc) else {
                break;
            };
            let pic = self.ready.remove(idx);
            out.push(VideoFrame {
                width: pic.frame.disp_w as u32,
                height: pic.frame.disp_h as u32,
                pts_us: pic.pts_us,
                nv12: pic.frame.to_nv12(),
            });
        }
        out
    }

    /// 按显示顺序吐出已经能确定的图（POC 最小的先出）。
    ///
    /// 现在还没被调用：调用点在 [`Self::decode_picture`] 重建完之后（见抬头那张表）。
    fn take_ready(&mut self) -> Vec<VideoFrame> {
        let mut out = Vec::new();
        while self.ready.len() > self.reorder {
            let Some(idx) = (0..self.ready.len()).min_by_key(|&i| self.ready[i].poc) else {
                break;
            };
            let pic = self.ready.remove(idx);
            out.push(VideoFrame {
                width: pic.frame.disp_w as u32,
                height: pic.frame.disp_h as u32,
                pts_us: pic.pts_us,
                nv12: pic.frame.to_nv12(),
            });
        }
        out
    }
}

impl VideoDecoder for H264Decoder {
    fn decode(&mut self, sample: &[u8], pts_us: i64) -> Result<Vec<VideoFrame>> {
        if sample.is_empty() {
            return Err(MediaError::Bitstream("H.264 采样是空的".into()));
        }
        self.samples += 1;
        let nals = h264::split_avcc_sample(sample, self.cfg.nal_length_size)?;
        let mut slices: Vec<Slice> = Vec::new();
        for nal in nals {
            match nal::nal_type(nal) {
                nal::NAL_SPS => {
                    self.ps.put_sps(nal)?;
                }
                nal::NAL_PPS => {
                    self.ps.put_pps(nal)?;
                }
                nal::NAL_SEI | nal::NAL_AUD | nal::NAL_FILLER => {}
                nal::NAL_END_SEQUENCE | nal::NAL_END_STREAM => {}
                t if h264::is_vcl(t) => slices.push(Slice::parse(nal, &self.ps)?),
                other => {
                    return Err(MediaError::Unsupported(format!(
                        "H.264 的这个 NAL 类型还没接：{other}（SVC/MVC 的扩展切片在 14/20/21）"
                    )))
                }
            }
        }
        if slices.is_empty() {
            // 只有参数集/SEI 的采样是正常的（fMP4 的 avcC 之后常跟着一条），不是错误
            return Ok(Vec::new());
        }
        self.pictures += 1;
        let pics = self.decode_picture(&slices, pts_us)?;
        Ok(pics)
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        // 冲刷：把攒着等重排的图按 POC 顺序全部吐出（输入读完了，不会再有更小的 POC）
        let mut out = Vec::new();
        while !self.ready.is_empty() {
            let Some(idx) = (0..self.ready.len()).min_by_key(|&i| self.ready[i].poc) else {
                break;
            };
            let pic = self.ready.remove(idx);
            out.push(VideoFrame {
                width: pic.frame.disp_w as u32,
                height: pic.frame.disp_h as u32,
                pts_us: pic.pts_us,
                nv12: pic.frame.to_nv12(),
            });
        }
        Ok(out)
    }

    fn backend(&self) -> &'static str {
        "self-h264"
    }
}

/// 采样里的一条切片：解析好的头 + **NAL 头 + 去竞争字节后的负载**。
///
/// 熵层（[`cavlc::Cavlc::new`]）与 `more_rbsp_data()` 读的都是后一条缓冲 ——
/// 与切片头解析走 [`nal::rbsp_of_nal`] 同一份，三处拼一条流。
struct Slice {
    header: SliceHeader,
    raw: Vec<u8>,
    sps: Sps,
    pps: Pps,
}

impl Slice {
    fn parse(nal: &[u8], ps: &nal::ParamSets) -> Result<Self> {
        let pps_id = nal::read_slice_pps_id(nal)?;
        let pps = ps.pps(pps_id)?.clone();
        let sps = ps.sps(pps.sps_id)?.clone();
        let header = h264::parse_slice_header(nal, &sps, &pps)?;
        header.check_supported()?;
        // `H264_TRACE_SLICE=1`：把切片头里影响重建与去块的字段打出来。
        // 排查"QP 不对 / 去块该不该跑 / 加权预测开没开"时，这三类是第一个要看的东西。
        if slice_trace() {
            tracing::info!(
                "slice: type={} idr={} first_mb={} frame_num={} poc_lsb={} qp_delta={} \
                 (QPY0={}) deblock_idc={} a_c0_off2={} beta_off2={} cabac_idc={} \
                 ref_l0={} ref_l1={} sdmv={}",
                header.slice_type,
                header.idr,
                header.first_mb_in_slice,
                header.frame_num,
                header.pic_order_cnt_lsb,
                header.slice_qp_delta,
                26 + pps.pic_init_qp_minus26 + header.slice_qp_delta,
                header.disable_deblocking_filter_idc,
                header.slice_alpha_c0_offset_div2,
                header.slice_beta_offset_div2,
                header.cabac_init_idc,
                header.num_ref_idx_l0_active,
                header.num_ref_idx_l1_active,
                header.direct_spatial_mv_pred_flag,
            );
            tracing::info!(
                "  PPS: entropy={} deblock_present={} constrained_intra={} pic_init_qp={} \
                 chroma_off={}/{} t8={} weighted_pred={} weighted_bipred={} \
                 ref_l0_def={} slice_groups={} profile={}",
                pps.entropy_coding_mode_flag,
                pps.deblocking_filter_control_present_flag,
                pps.constrained_intra_pred_flag,
                pps.pic_init_qp_minus26,
                pps.chroma_qp_index_offset,
                pps.second_chroma_qp_index_offset,
                pps.transform_8x8_mode_flag,
                pps.weighted_pred_flag,
                pps.weighted_bipred_idc,
                pps.num_ref_idx_l0_default_active_minus1,
                pps.num_slice_groups_minus1,
                sps.profile_idc,
            );
        }
        Ok(Self {
            header,
            raw: nal::rbsp_of_nal(nal),
            sps,
            pps,
        })
    }
}

/// `H264_TRACE_SLICE=1` 时打切片头摘要（热路径上只读一次环境变量）。
fn slice_trace() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("H264_TRACE_SLICE").is_ok_and(|v| v != "0"))
}

impl H264Decoder {
    /// 解一张图（一个访问单元里的全部切片）。
    fn decode_picture(&mut self, slices: &[Slice], pts_us: i64) -> Result<Vec<VideoFrame>> {
        let first = slices[0].header.clone();
        let sps = &slices[0].sps;
        // IDR 会重置 POC 为 0；旧 CVS 里还没吐出的图必须**先**按旧 POC 顺序吐完，
        // 否则新图的小 POC 会插到旧图前面，显示顺序整段错位。
        let mut flushed_before_idr = if first.idr {
            self.drain_ready()
        } else {
            Vec::new()
        };
        // 一张图的所有切片必须同属一帧
        for s in slices {
            if s.header.frame_num != first.frame_num {
                return Err(MediaError::Bitstream(format!(
                    "同一个访问单元里的切片 frame_num 不一致（{} vs {}）",
                    s.header.frame_num, first.frame_num
                )));
            }
        }
        if std::env::var("H264_TRACE_MB").is_ok_and(|v| v != "0") {
            for s in slices {
                eprintln!(
                    "切片: first_mb={} type={} frame_num={} poc={} nref={} override={} l0mod={:?} mmco={:?} cabac_init={} qp_delta={} deblock={} offset={} 字节={}",
                    s.header.first_mb_in_slice,
                    s.header.slice_type,
                    s.header.frame_num,
                    s.header.pic_order_cnt_lsb,
                    s.header.num_ref_idx_l0_active,
                    s.header.dec_ref_pic_marking.adaptive,
                    s.header.l0_mod,
                    s.header.dec_ref_pic_marking.ops,
                    s.header.cabac_init_idc,
                    s.header.slice_qp_delta,
                    s.header.disable_deblocking_filter_idc,
                    s.header.slice_data_bit_offset,
                    s.raw.len()
                );
            }
        }
        // §8.2.5.3：frame_num 跳号时，缺失的帧按「不存在的短期参考帧」处理，
        // 会按滑动窗口顶掉 DPB 里最老的短期参考帧（不产生输出画面）。
        self.handle_frame_num_gaps(&first, sps);
        let poc = self.compute_poc(&first, sps);
        // 参考帧列表要在解码切片数据之前建好：B 切片的 direct 模式读同位帧运动信息，
        // 解码宏块层也要用到（L1 默认排序依赖当前 POC）。
        let l0_idx = if first.is_p() || first.is_b() {
            self.build_ref_list_idx(&first, sps, poc, 0)?
        } else {
            Vec::new()
        };
        let l1_idx = if first.is_b() {
            self.build_ref_list_idx(&first, sps, poc, 1)?
        } else {
            Vec::new()
        };
        let col_snapshot: Option<mb::MotionSnapshot> =
            l1_idx.first().map(|&i| self.refs[i].motion.clone());
        let col_poc = l1_idx.first().map(|&i| self.refs[i].poc).unwrap_or(0);
        let l0_direct_refs: Vec<mb::DirectRef> = l0_idx
            .iter()
            .map(|&i| {
                let r = &self.refs[i];
                mb::DirectRef {
                    frame_num: r.frame_num,
                    poc: r.poc,
                    long_term_frame_idx: r.long_term_frame_idx,
                }
            })
            .collect();
        let direct_ctx = mb::DirectCtx {
            col: col_snapshot.as_ref(),
            spatial: first.direct_spatial_mv_pred_flag,
            cur_poc: poc,
            col_poc,
            l0_refs: &l0_direct_refs,
        };

        let mut info = mb::PictureInfo::new(
            sps.coded_width() as usize / 16,
            sps.coded_height() as usize / 16,
        );
        info.pic_index = self.pictures;
        for s in slices {
            let cabac = s.pps.entropy_coding_mode_flag;
            if s.header.is_i() {
                if cabac {
                    cabac_mb::decode_i_slice(&s.header, &s.sps, &s.pps, &s.raw, &mut info)?;
                } else {
                    mb::decode_i_slice(&s.header, &s.sps, &s.pps, &s.raw, &mut info)?;
                }
            } else if s.header.is_p() {
                if cabac {
                    cabac_mb::decode_p_slice(&s.header, &s.sps, &s.pps, &s.raw, &mut info)?;
                } else {
                    mb::decode_p_slice(&s.header, &s.sps, &s.pps, &s.raw, &mut info)?;
                }
            } else if s.header.is_b() {
                if cabac {
                    cabac_mb::decode_b_slice(
                        &s.header, &s.sps, &s.pps, &s.raw, &mut info, &direct_ctx,
                    )?;
                } else {
                    mb::decode_b_slice(
                        &s.header, &s.sps, &s.pps, &s.raw, &mut info, &direct_ctx,
                    )?;
                }
            } else {
                return Err(MediaError::Unsupported(format!(
                    "不支持的切片类型 slice_type = {}",
                    s.header.slice_type
                )));
            }
        }

        // 诊断：把每个 4×4 块的 MV 打出来（与参考解码器的运动矢量对拍）
        if std::env::var("H264_DUMP_MV").is_ok_and(|v| v != "0") {
            let pic = self.pictures;
            for addr in 0..info.mb.len() {
                let mb = &info.mb[addr];
                if let Some(it) = &mb.inter {
                    for y4 in 0..4 {
                        for x4 in 0..4 {
                            let e = it.mv[y4][x4];
                            eprintln!(
                                "MV {pic} {} {} {} {} {} {}",
                                addr,
                                x4,
                                y4,
                                e.mv.x,
                                e.mv.y,
                                e.ref_idx
                            );
                        }
                    }
                }
            }
        }

        let mut frame = FrameBuf::for_sps(sps);
        let refs0: Vec<&FrameBuf> = l0_idx.iter().map(|&i| &self.refs[i].frame).collect();
        let refs1: Vec<&FrameBuf> = l1_idx.iter().map(|&i| &self.refs[i].frame).collect();
        let ref_pocs0: Vec<i32> = l0_idx.iter().map(|&i| self.refs[i].poc).collect();
        let ref_pocs1: Vec<i32> = l1_idx.iter().map(|&i| self.refs[i].poc).collect();
        // 本帧两张参考列表每一项的「画面身份」：去块 bS 要按画面身份比对参考
        // 帧相等（重复补齐的槽位指向同一张参考帧，不能把 ref_idx 直接拿来比）；
        // 时间 direct 映射同位帧参考索引也用同一份身份表。
        let l0_ids: Vec<mb::RefId> = l0_idx
            .iter()
            .map(|&i| {
                let r = &self.refs[i];
                mb::RefId {
                    frame_num: r.frame_num,
                    long_term_frame_idx: r.long_term_frame_idx,
                }
            })
            .collect();
        let l1_ids: Vec<mb::RefId> = l1_idx
            .iter()
            .map(|&i| {
                let r = &self.refs[i];
                mb::RefId {
                    frame_num: r.frame_num,
                    long_term_frame_idx: r.long_term_frame_idx,
                }
            })
            .collect();
        let mut motion = info.motion_snapshot();
        motion.ref_ids_l0 = l0_ids.clone();
        motion.ref_ids_l1 = l1_ids.clone();
        reconstruct::reconstruct_picture(
            &mut frame,
            &mut info,
            sps,
            &slices[0].pps,
            &refs0,
            &refs1,
            &first,
            &ref_pocs0,
            &ref_pocs1,
            poc,
        )?;
        drop(refs0);
        drop(refs1);
        // §8.7：去块滤波在整张图重建完成之后做（所以帧内预测读的是去块前样本）
        deblock::deblock_picture(&mut frame, &mut info, &slices[0].pps, &first, &l0_ids, &l1_ids)?;

        // 参考帧管理（§8.2.5）：IDR 清空 DPB；非 IDR 按 adaptive_ref_pic_marking
        // 的 MMCO 指令或滑动窗口维护 DPB，然后把当前图登记为参考帧。
        if first.is_reference() {
            let mut current_long_term_idx = None;
            if first.idr {
                self.refs.clear();
                self.max_long_term_frame_idx = None;
                self.gap_placeholders = 0;
                // IDR 的 dec_ref_pic_marking.long_term_reference=1：当前图成为
                // long_term_frame_idx = 0 的长期参考帧。
                if first.dec_ref_pic_marking.long_term_reference {
                    current_long_term_idx = Some(0);
                }
            } else if first.dec_ref_pic_marking.adaptive {
                for op in &first.dec_ref_pic_marking.ops {
                    self.apply_mmco(*op, &first, sps, &mut current_long_term_idx)?;
                }
            }
            if !first.idr && !first.dec_ref_pic_marking.adaptive {
                // 滑动窗口：DPB 满时把最老的短期参考帧标为不再参考（长期帧保留）
                self.slide_window_for_new_ref();
            }
            self.refs.insert(
                0,
                RefFrame {
                    frame: frame.clone(),
                    frame_num: first.frame_num,
                    poc,
                    long_term_frame_idx: current_long_term_idx,
                    motion,
                },
            );
            // 自适应标记由码流负责腾位；这里只做兜底，避免坏流把 DPB 撑爆
            while self.refs.len() + self.gap_placeholders > self.max_refs {
                if !self.evict_oldest_short_term() {
                    break;
                }
            }
            self.prev_ref_frame_num = Some(first.frame_num);
        }

        // 显示顺序：POC 小的先出。没有 B 帧时 reorder = 0，这里就是"解一张出一张"。
        self.ready.push(ReadyPic {
            frame,
            poc,
            pts_us,
        });
        flushed_before_idr.extend(self.take_ready());
        Ok(flushed_before_idr)
    }

    /// §8.2.5.3：非 IDR 参考图发现 frame_num 跳号时，为每个缺失的 frame_num
    /// 按滑动窗口腾出一个短期参考帧槽位（缺失帧本身不输出，也不进入参考列表）。
    fn handle_frame_num_gaps(&mut self, h: &SliceHeader, sps: &Sps) {
        if h.idr || !h.is_reference() || !sps.gaps_in_frame_num_value_allowed_flag {
            return;
        }
        let max_pic_num = 1u32 << sps.log2_max_frame_num;
        let mask = max_pic_num - 1;
        let Some(prev) = self.prev_ref_frame_num else {
            return;
        };
        let expected = (prev + 1) & mask;
        if h.frame_num == expected {
            return;
        }
        let missing = (h.frame_num.wrapping_sub(expected)) & mask;
        for _ in 0..missing {
            self.slide_window_for_new_ref();
            self.gap_placeholders += 1;
        }
    }

    /// 为一张即将插入的参考帧腾位：DPB 满时移除最老的短期参考帧
    /// （长期参考帧不参与滑动窗口淘汰）。
    fn slide_window_for_new_ref(&mut self) {
        while self.refs.len() + self.gap_placeholders >= self.max_refs {
            if !self.evict_oldest_short_term() {
                break;
            }
        }
    }

    /// 淘汰最老的短期参考帧；不存在短期参考帧时再淘汰一个不存在的帧占位。
    fn evict_oldest_short_term(&mut self) -> bool {
        if let Some(pos) = self
            .refs
            .iter()
            .rposition(|r| r.long_term_frame_idx.is_none())
        {
            self.refs.remove(pos);
            return true;
        }
        if self.gap_placeholders > 0 {
            self.gap_placeholders -= 1;
            return true;
        }
        false
    }

    /// 按 §8.2.5.1/§8.2.5.2 执行一条 MMCO 指令（8.2.5.2.1~8.2.5.2.6）。
    fn apply_mmco(
        &mut self,
        op: h264::Mmco,
        h: &SliceHeader,
        sps: &Sps,
        current_long_term_idx: &mut Option<u32>,
    ) -> Result<()> {
        let max_pic_num = 1u32 << sps.log2_max_frame_num;
        let mask = max_pic_num - 1;
        match op {
            h264::Mmco::MarkShortUnused {
                difference_of_pic_nums_minus1,
            } => {
                let pic_num = h
                    .frame_num
                    .wrapping_sub(difference_of_pic_nums_minus1 + 1)
                    & mask;
                // 短期参考帧按 frame_num 匹配；被标记未使用的帧立即移出 DPB
                if let Some(pos) = self
                    .refs
                    .iter()
                    .position(|r| r.long_term_frame_idx.is_none() && r.frame_num == pic_num)
                {
                    self.refs.remove(pos);
                }
            }
            h264::Mmco::MarkLongUnused { long_term_pic_num } => {
                if let Some(pos) = self
                    .refs
                    .iter()
                    .position(|r| r.long_term_frame_idx == Some(long_term_pic_num))
                {
                    self.refs.remove(pos);
                }
            }
            h264::Mmco::MarkShortLong {
                difference_of_pic_nums_minus1,
                long_term_frame_idx,
            } => {
                let pic_num = h
                    .frame_num
                    .wrapping_sub(difference_of_pic_nums_minus1 + 1)
                    & mask;
                let Some(pos) = self
                    .refs
                    .iter()
                    .position(|r| r.long_term_frame_idx.is_none() && r.frame_num == pic_num)
                else {
                    return Err(MediaError::Bitstream(format!(
                        "MMCO 3 要转长期参考的短期帧（frame_num={pic_num}）不在 DPB 里"
                    )));
                };
                // 同一个 long_term_frame_idx 只能指向一张图：先把旧的同索引帧移走
                if let Some(old) = self
                    .refs
                    .iter()
                    .position(|r| r.long_term_frame_idx == Some(long_term_frame_idx))
                {
                    self.refs.remove(old);
                }
                let pos = self
                    .refs
                    .iter()
                    .position(|r| r.long_term_frame_idx.is_none() && r.frame_num == pic_num)
                    .unwrap();
                self.refs[pos].long_term_frame_idx = Some(long_term_frame_idx);
            }
            h264::Mmco::SetMaxLongTermFrameIdx {
                max_long_term_frame_idx_plus1,
            } => {
                let max = if max_long_term_frame_idx_plus1 == 0 {
                    None
                } else {
                    Some(max_long_term_frame_idx_plus1 - 1)
                };
                self.max_long_term_frame_idx = max;
                if let Some(limit) = max {
                    self.refs
                        .retain(|r| r.long_term_frame_idx.map_or(true, |idx| idx <= limit));
                } else {
                    self.refs.retain(|r| r.long_term_frame_idx.is_none());
                }
            }
            h264::Mmco::MarkAllUnused => {
                self.refs.clear();
                self.gap_placeholders = 0;
                self.max_long_term_frame_idx = None;
            }
            h264::Mmco::MarkCurrentLong {
                long_term_frame_idx,
            } => {
                // 当前图还没入 DPB；先移掉复用了同一索引的旧长期帧
                if let Some(old) = self
                    .refs
                    .iter()
                    .position(|r| r.long_term_frame_idx == Some(long_term_frame_idx))
                {
                    self.refs.remove(old);
                }
                *current_long_term_idx = Some(long_term_frame_idx);
            }
        }
        Ok(())
    }

    /// §8.2.4.2 参考帧列表初始化 + §7.3.3.1 重排（`ref_pic_list_modification`）。
    ///
    /// 返回的是 `self.refs` 下标列表，长度 = 切片头 active 数；比 DPB 实际有的帧多出来
    /// 的槽位按规范回退到初始列表首项，业务层拿 `ref_idx` 直接索引是安全的。
    /// `list`：0 = L0，1 = L1（只在 B 切片有意义）。
    fn build_ref_list_idx(
        &self,
        h: &SliceHeader,
        sps: &Sps,
        cur_poc: i32,
        list: usize,
    ) -> Result<Vec<usize>> {
        let active = if list == 0 {
            h.num_ref_idx_l0_active as usize
        } else {
            h.num_ref_idx_l1_active as usize
        };
        if active == 0 {
            return Err(MediaError::Bitstream(format!(
                "num_ref_idx_l{}_active = 0",
                if list == 0 { "0" } else { "1" }
            )));
        }
        let max_frame_num = 1u32 << sps.log2_max_frame_num;
        let mask = max_frame_num - 1;
        let mut shorts: Vec<usize> = (0..self.refs.len())
            .filter(|&i| self.refs[i].long_term_frame_idx.is_none())
            .collect();
        let mut longs: Vec<usize> = (0..self.refs.len())
            .filter(|&i| self.refs[i].long_term_frame_idx.is_some())
            .collect();
        if h.is_b() {
            // §8.2.4.2.3：B 切片短期帧按当前 POC 分组排序：
            // L0 先 ≤POC 降序、再 >POC 升序；L1 先 >POC 升序、再 ≤POC 降序。
            shorts.sort_by_key(|&i| {
                let poc = self.refs[i].poc as i64;
                if list == 1 {
                    if self.refs[i].poc > cur_poc {
                        (0u8, poc)
                    } else {
                        (1u8, -poc)
                    }
                } else if self.refs[i].poc <= cur_poc {
                    (0u8, -poc)
                } else {
                    (1u8, poc)
                }
            });
        } else {
            // P 切片：短期参考按 FrameNumWrap 降序（同等再按 POC 降序）
            let max_fn = max_frame_num as i32;
            shorts.sort_by_key(|&i| {
                let r = &self.refs[i];
                let wrap = if r.frame_num > h.frame_num {
                    r.frame_num as i32 - max_fn
                } else {
                    r.frame_num as i32
                };
                (-wrap, -r.poc)
            });
        }
        // §8.2.4.2：长期参考帧统一排在短期参考帧之后，按 LongTermPicNum 升序。
        longs.sort_by_key(|&i| {
            (self.refs[i].long_term_frame_idx.unwrap_or(0), self.refs[i].frame_num)
        });
        let mut order = shorts;
        order.extend(longs);
        // §8.2.4.2.3：B 切片的 List1 与 List0 默认列表完全相同时，交换 List1 前两项。
        if h.is_b() && list == 1 && order.len() > 1 {
            let mut l0_shorts: Vec<usize> = (0..self.refs.len())
                .filter(|&i| self.refs[i].long_term_frame_idx.is_none())
                .collect();
            l0_shorts.sort_by_key(|&i| {
                let poc = self.refs[i].poc as i64;
                if self.refs[i].poc <= cur_poc {
                    (0u8, -poc)
                } else {
                    (1u8, poc)
                }
            });
            let mut l0_longs: Vec<usize> = (0..self.refs.len())
                .filter(|&i| self.refs[i].long_term_frame_idx.is_some())
                .collect();
            l0_longs.sort_by_key(|&i| {
                (
                    self.refs[i].long_term_frame_idx.unwrap_or(0),
                    self.refs[i].frame_num,
                )
            });
            let mut list0 = l0_shorts;
            list0.extend(l0_longs);
            if list0 == order {
                order.swap(0, 1);
            }
        }
        let default_ref = order.first().copied();
        if default_ref.is_none() && !h.l0_mod.is_empty() {
            return Err(MediaError::Bitstream(
                "P 切片需要参考帧，但 DPB 里一个参考帧都没有".into(),
            ));
        }
        let mut slots: Vec<Option<usize>> = (0..active)
            .map(|i| order.get(i).copied())
            .collect();
        let mods = if list == 0 { &h.l0_mod } else { &h.l1_mod };
        if !mods.is_empty() {
            let mut pred = h.frame_num;
            let mut index = 0usize;
            for m in mods {
                let target = match *m {
                    h264::RefListMod::ShortTerm { negative, abs_diff } => {
                        let abs = abs_diff + 1;
                        if abs > max_frame_num {
                            return Err(MediaError::Bitstream(
                                "参考帧列表重排的 abs_diff_pic_num 溢出".into(),
                            ));
                        }
                        if negative {
                            pred = pred.wrapping_sub(abs) & mask;
                        } else {
                            pred = pred.wrapping_add(abs) & mask;
                        }
                        self.refs
                            .iter()
                            .position(|r| {
                                r.long_term_frame_idx.is_none() && r.frame_num == pred
                            })
                            .ok_or_else(|| {
                                MediaError::Bitstream(format!(
                                    "参考帧列表重排指向了不存在的短期帧（frame_num={pred}）"
                                ))
                            })?
                    }
                    h264::RefListMod::LongTerm { long_term_pic_num } => self
                        .refs
                        .iter()
                        .position(|r| r.long_term_frame_idx == Some(long_term_pic_num))
                        .ok_or_else(|| {
                            MediaError::Bitstream(format!(
                                "参考帧列表重排指向了不存在的长期帧（long_term_pic_num={long_term_pic_num}）"
                            ))
                        })?,
                };
                if index >= active {
                    break;
                }
                let mut i = index;
                while i + 1 < active {
                    if slots[i] == Some(target) {
                        break;
                    }
                    i += 1;
                }
                while i > index {
                    slots[i] = slots[i - 1];
                    i -= 1;
                }
                slots[index] = Some(target);
                index += 1;
            }
        }
        let mut out = Vec::with_capacity(active);
        for s in slots {
            let idx = s.or(default_ref).ok_or_else(|| {
                MediaError::Bitstream("切片需要参考帧，但 DPB 里一个参考帧都没有".into())
            })?;
            out.push(idx);
        }
        Ok(out)
    }

    /// §8.2.1 的 POC 推导。
    ///
    /// 只实现到了 `pic_order_cnt_type` 0 与 2 —— 这是现实里几乎全部素材的形态
    /// （x264 默认 type 0，关掉 B 帧后常见 type 2）。type 1 需要
    /// `offset_for_ref_frame[]` 的累计，等真碰到再补。
    fn compute_poc(&mut self, h: &SliceHeader, sps: &Sps) -> i32 {
        if h.idr {
            self.poc = PocState::default();
            return 0;
        }
        match sps.pic_order_cnt_type {
            0 => {
                let max_lsb = 1i32 << sps.log2_max_pic_order_cnt_lsb;
                let lsb = h.pic_order_cnt_lsb as i32;
                let (prev_msb, prev_lsb) = (self.poc.prev_msb, self.poc.prev_lsb);
                let mut msb = prev_msb;
                if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                    msb = prev_msb + max_lsb;
                } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                    msb = prev_msb - max_lsb;
                }
                if h.is_reference() {
                    self.poc.prev_msb = msb;
                    self.poc.prev_lsb = lsb;
                }
                msb + lsb
            }
            // 帧编码：`PicOrderCnt = 2 * frame_num`（§8.2.1.2 的化简）
            2 => 2 * h.frame_num as i32,
            other => {
                let _ = other;
                2 * h.frame_num as i32
            }
        }
    }
}

/// `profile_idc` 的人话名字（日志/错误文案用）。
fn profile_name(profile_idc: u8) -> &'static str {
    match profile_idc {
        66 => "Baseline",
        77 => "Main",
        88 => "Extended",
        100 => "High",
        110 => "High 10",
        122 => "High 4:2:2",
        244 => "High 4:4:4",
        44 => "CAVLC 4:4:4",
        _ => "未知 profile",
    }
}
