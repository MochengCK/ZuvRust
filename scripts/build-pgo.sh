#!/usr/bin/env bash
#
# 带 PGO（Profile-Guided Optimization）的发布构建。
#
# 只用于**原生可运行**且**启用 video 模块**的构建：
#   ① 用 -C profile-generate 编一份 instrumented 二进制（放在 target/pgo-instrument）；
#   ② 用 scripts/pgo-corpus 下的小训练流跑一遍 `zuvrust stream` 采集 profile；
#   ③ llvm-profdata merge 合并；
#   ④ 用 -C profile-use 编正式的 release 产物（输出位置与 build-modules.sh 一致）。
#
# 训练流默认来自 scripts/pgo-corpus/*.mp4，可用 PGO_CORPUS_DIR 覆盖。
# 交叉编译（--target / --zigbuild）无法在本机运行训练，不在本脚本支持范围内。
#
# 用法：
#   ./scripts/build-pgo.sh --modules=audio,video,mux
#
# 依赖：`rustup component add llvm-tools-preview`（提供 llvm-profdata），
# 或通过环境变量 LLVM_PROFDATA 指定 llvm-profdata 的绝对路径。
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"

MODULES=""
for arg in "$@"; do
  case "$arg" in
    --modules=*) MODULES="${arg#--modules=}" ;;
    -h|--help)
      awk 'NR > 1 && /^set -euo pipefail/ { exit } NR > 1 { print }' "$0"
      exit 0
      ;;
    *)
      echo "未知参数：${arg}（PGO 构建只支持 --modules=...）" >&2
      exit 2
      ;;
  esac
done

if [ -z "${MODULES}" ]; then
  echo "必须指定 --modules=...（且必须包含 video）" >&2
  exit 2
fi
if [ "${MODULES}" = "all" ]; then
  MODULES="audio,video,mux,net"
fi
case ",${MODULES// /}," in
  *,video,*) ;;
  *)
    echo "!! PGO 训练依赖 video 模块（用 stream 解码训练流采 profile），当前模块：${MODULES}" >&2
    exit 2
    ;;
esac

# ── 路径：写进 RUSTFLAGS 的路径必须是宿主原生路径 ─────────────────────────────
# Windows 的 Git Bash 里 $(pwd) 是 /d/a/... 形式，原生 rustc.exe 读不懂；
# 用 cygpath -m 转成 D:/a/...（保留正斜杠，避免转义问题）。
BASE_TARGET="${CARGO_TARGET_DIR:-${ROOT}/target}"
case "${BASE_TARGET}" in
  /*) ;;
  *) BASE_TARGET="${ROOT}/${BASE_TARGET}" ;;
esac
if command -v cygpath >/dev/null 2>&1; then
  BASE_TARGET_FLAG="$(cygpath -m "${BASE_TARGET}")"
else
  BASE_TARGET_FLAG="${BASE_TARGET}"
fi

PROFILE_DIR="${BASE_TARGET}/pgo-profile"
PROFILE_FLAG="${BASE_TARGET_FLAG}/pgo-profile"
INSTRUMENT_DIR="${BASE_TARGET}/pgo-instrument"

BIN_EXT=""
case "${RUNNER_OS:-}" in
  Windows*) BIN_EXT=".exe" ;;
esac
if [ -z "${BIN_EXT}" ]; then
  case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) BIN_EXT=".exe" ;;
  esac
fi

# ── 定位 llvm-profdata ───────────────────────────────────────────────────────
find_llvm_profdata() {
  if [ -n "${LLVM_PROFDATA:-}" ]; then
    printf '%s\n' "${LLVM_PROFDATA}"
    return 0
  fi
  local sysroot host cand
  sysroot="$(rustc --print sysroot)"
  if command -v cygpath >/dev/null 2>&1; then
    sysroot="$(cygpath -u "${sysroot}")"
  fi
  host="$(rustc -vV | sed -n 's/^host: //p')"
  for cand in \
    "${sysroot}/lib/rustlib/${host}/bin/llvm-profdata" \
    "${sysroot}/lib/rustlib/${host}/bin/llvm-profdata.exe" \
    "${sysroot}/bin/llvm-profdata" \
    "${sysroot}/bin/llvm-profdata.exe"; do
    if [ -x "${cand}" ]; then
      printf '%s\n' "${cand}"
      return 0
    fi
  done
  cand="$(find "${sysroot}" -type f \( -name 'llvm-profdata' -o -name 'llvm-profdata.exe' \) 2>/dev/null | head -n 1 || true)"
  if [ -n "${cand}" ]; then
    printf '%s\n' "${cand}"
    return 0
  fi
  if command -v llvm-profdata >/dev/null 2>&1; then
    command -v llvm-profdata
    return 0
  fi
  return 1
}

PROFDATA="$(find_llvm_profdata || true)"
if [ -z "${PROFDATA}" ]; then
  echo "!! 找不到 llvm-profdata。请先执行：rustup component add llvm-tools-preview" >&2
  echo "   或设置 LLVM_PROFDATA=/path/to/llvm-profdata" >&2
  exit 1
fi
echo "llvm-profdata: ${PROFDATA}"

# ── 训练流 ───────────────────────────────────────────────────────────────────
CORPUS="${PGO_CORPUS_DIR:-${ROOT}/scripts/pgo-corpus}"
if [ ! -d "${CORPUS}" ]; then
  echo "!! 找不到 PGO 训练流目录：${CORPUS}" >&2
  exit 1
fi
shopt -s nullglob
STREAMS=("${CORPUS}"/*.mp4)
shopt -u nullglob
if [ "${#STREAMS[@]}" -eq 0 ]; then
  echo "!! 训练流目录里没有 *.mp4：${CORPUS}" >&2
  exit 1
fi

rm -rf "${PROFILE_DIR}"
mkdir -p "${PROFILE_DIR}"
trap 'rm -rf "${PROFILE_DIR}"' EXIT

# ── ① 构建 instrumented 二进制 ───────────────────────────────────────────────
echo "── ① 构建 PGO instrumented 版本（模块：${MODULES}）"
CARGO_TARGET_DIR="${INSTRUMENT_DIR}" \
RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-C profile-generate=${PROFILE_FLAG}" \
  "${ROOT}/scripts/build-modules.sh" --release --modules="${MODULES}"

INSTR_BIN="${INSTRUMENT_DIR}/release/zuvrust${BIN_EXT}"
if [ ! -x "${INSTR_BIN}" ]; then
  echo "!! 找不到 instrumented 产物：${INSTR_BIN}" >&2
  exit 1
fi

# ── ② 采集 profile ───────────────────────────────────────────────────────────
echo "── ② 用训练流采集 profile（${#STREAMS[@]} 条）"
for f in "${STREAMS[@]}"; do
  echo "  训练: $(basename "${f}")"
  # 固定单线程 + 不限速 + 强制软解，确保每次训练都完整解码完整条流；stdout 是帧数据，丢弃即可。
  # 必须显式关掉硬解（ME_DECODE=software）：PGO 训练目标是自研 AV1 软解热路径，且
  # macOS arm64 CI runner 上 VideoToolbox 可能起不了 AV1 会话（OSStatus -12906），
  # 默认 auto 会直接报错导致训练中断。
  ME_THREADS=1 ME_NO_PACE=1 ME_DECODE=software "${INSTR_BIN}" stream "${f}" --video=frames --no-progress >/dev/null
done

shopt -s nullglob
PROFRAWS=("${PROFILE_DIR}"/*.profraw)
shopt -u nullglob
if [ "${#PROFRAWS[@]}" -eq 0 ]; then
  echo "!! 训练完成但没有生成 .profraw：${PROFILE_DIR}" >&2
  exit 1
fi

# ── ③ 合并 profile ───────────────────────────────────────────────────────────
echo "── ③ 合并 profile（${#PROFRAWS[@]} 个 .profraw）"
MERGED="${PROFILE_DIR}/merged.profdata"
"${PROFDATA}" merge -o "${MERGED}" "${PROFRAWS[@]}"
if [ ! -s "${MERGED}" ]; then
  echo "!! profile 合并失败或结果为空：${MERGED}" >&2
  exit 1
fi
ls -lh "${MERGED}"

# ── ④ 构建 profile-use 发布产物 ──────────────────────────────────────────────
echo "── ④ 构建 PGO profile-use 发布版本（模块：${MODULES}）"
RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-C profile-use=${PROFILE_FLAG}/merged.profdata" \
  "${ROOT}/scripts/build-modules.sh" --release --modules="${MODULES}"

echo "✅ PGO 发布构建完成：${BASE_TARGET}/release/zuvrust${BIN_EXT}"
