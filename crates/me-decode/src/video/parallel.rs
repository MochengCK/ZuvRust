//! 帧内**数据并行**的小工具（自研软解里唯一需要线程的地方）。
//!
//! ## 为什么只有滤波器能并行
//!
//! 熵解码是**一条算术流**（每个符号的解码依赖前一个符号的自适应状态），
//! 所以"按块重建"这件事天生是串行的；帧间预测又依赖已经重建好的参考帧。
//! 真正天然无依赖的是三级环路滤波之后的那几段：
//!
//! | 阶段 | 读 | 写 | 能不能并行 |
//! |---|---|---|---|
//! | 去块 | 就地 | 就地 | ✗ 相邻块会互相读（规范顺序要求） |
//! | CDEF | `CurrFrame`（去块后） | `CdefFrame`（另一份缓冲） | ✓ 每个 64×64 组独立 |
//! | 环路恢复 | `CdefFrame` / `CurrFrame` | **第三份**输出缓冲 | ✓ 每个 4×4 块独立 |
//! | 上采样 | 输入一份 | 另一份 | ✓ 行独立 |
//!
//! 也就是说：**只要读写不是同一份缓冲，就能按行切**。这里的做法就是
//! "把输出缓冲按行切成 N 段、每段一个线程"，而不是去动解码主循环。
//!
//! ## 为什么用 `unsafe` 的共享写句柄
//!
//! 输出缓冲是一整块 `Vec<u16>`（带 `stride`），而写入位置由"这个块在平面里的
//! 坐标"决定 —— 想用安全的 `split_at_mut` 表达，就得把几乎所有滤波函数的签名
//! 从 `&mut CurrFrame` 改成"行切片"，那是一次大改。这里改用显式的
//! [`RowsSink`]（裸指针 + 行区间）并**只允许写自己那段行**：
//! 每个 worker 拿到的 `[y0, y1)` 互不相交，写入的块也必然落在自己那段里
//! （调用方按 MI 行切分，块的像素行是这个范围的子集）。不变量写在 `RowsSink` 上。

/// 物理核心数（不是 SMT 逻辑线程数）。
///
/// AV1 的并行阶段是纯 AVX2 计算型任务：在 4 核 8 线程这类低压 CPU 上按逻辑
/// 线程数开 8 个 worker 会让超线程互相抢执行单元和功耗预算，实测反而比 4 个
/// worker 慢（应用内播放从 ~27fps 回到 ~29fps、引擎 CPU 从 147% 降到 130%）。
fn physical_cores() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        let mut phys = None::<String>;
        let mut cores = std::collections::HashSet::new();
        let mut any = false;
        for line in text.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let (k, v) = (k.trim(), v.trim());
                if k == "physical id" {
                    phys = Some(v.to_string());
                } else if k == "core id" {
                    if let Some(p) = &phys {
                        cores.insert((p.clone(), v.to_string()));
                        any = true;
                    }
                }
            }
        }
        if any && !cores.is_empty() {
            return Some(cores.len());
        }
        return None;
    }
    #[cfg(all(target_os = "windows", target_pointer_width = "64"))]
    {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Slpi {
            processor_mask: usize,
            relationship: u32,
            _pad: u32,
            _data: [u64; 2],
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetLogicalProcessorInformation(buffer: *mut Slpi, length: *mut u32) -> i32;
        }
        let mut len: u32 = 0;
        // SAFETY: 传入空指针只查询所需字节数（预期返回 0 + ERROR_INSUFFICIENT_BUFFER）。
        unsafe {
            GetLogicalProcessorInformation(std::ptr::null_mut(), &mut len);
        }
        if len == 0 {
            return None;
        }
        let n = (len as usize) / std::mem::size_of::<Slpi>();
        if n == 0 {
            return None;
        }
        let mut buf = vec![Slpi { processor_mask: 0, relationship: 0, _pad: 0, _data: [0; 2] }; n];
        let mut got = len;
        // SAFETY: 缓冲区按查询得到的字节数分配，长度随调用以字节计。
        let ok = unsafe { GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut got) };
        if ok == 0 {
            return None;
        }
        let count = (got as usize) / std::mem::size_of::<Slpi>();
        // Relationship == RelationProcessorCore (0) 的条目每个物理核心一条。
        let cores = buf[..count.min(n)].iter().filter(|i| i.relationship == 0).count();
        return (cores > 0).then_some(cores);
    }
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn sysctlbyname(
                name: *const i8,
                oldp: *mut std::ffi::c_void,
                oldlenp: *mut usize,
                newp: *const std::ffi::c_void,
                newlen: usize,
            ) -> i32;
        }
        let mut val: u32 = 0;
        let mut sz = std::mem::size_of::<u32>();
        // SAFETY: `hw.physicalcpu` 是只读整数 sysctl，缓冲区大小与类型匹配。
        let rc = unsafe {
            sysctlbyname(
                b"hw.physicalcpu\0".as_ptr() as *const i8,
                &mut val as *mut _ as *mut std::ffi::c_void,
                &mut sz,
                std::ptr::null(),
                0,
            )
        };
        return (rc == 0 && val > 0).then_some(val as usize);
    }
    #[allow(unreachable_code)]
    None
}

/// 线程数：默认取**物理核心数**（拿不到时退回机器并行度），可用 `ME_THREADS=n` 覆盖
/// （1 = 退回串行，便于对拍）。
pub(crate) fn worker_count() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Some(v) = std::env::var("ME_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
            return v.max(1);
        }
        physical_cores()
            .or_else(|| std::thread::available_parallelism().map(|n| n.get()).ok())
            .unwrap_or(1)
            .max(1)
    })
}

// ── 常驻工作线程池 ─────────────────────────────────────────────────────────
//
// 去块（两趟）/ CDEF / 环路恢复每帧都要跑一次并行阶段。之前每趟都用
// `std::thread::scope` 现起 N-1 条 OS 线程，1080p 一帧要起二十多条线程；
// 在 4 核 8 线程的低功耗本上，线程创建与回收本身就把并行收益吃光了
// （实测 8 线程甚至比单线程慢）。这里改成整个进程常驻 N-1 个 helper，
// 每次只投递一批任务并用 Condvar 唤醒；调用线程也参与干活，等所有任务
// 都结束后才返回。
//
// 任务闭包会借用调用栈上的帧/网格/语法状态。为了把闭包交给 `'static`
// 的常驻线程，这里在 `run_jobs` 内把生命周期擦成 `'static`；安全性由
// "返回前必须等 `remaining == 0`，期间所有闭包都已执行并释放"保证。

type BoxJob = Box<dyn FnOnce() -> me_core::Result<()> + Send + 'static>;

struct Batch {
    queue: std::sync::Mutex<std::collections::VecDeque<BoxJob>>,
    remaining: std::sync::atomic::AtomicUsize,
    first_err: std::sync::Mutex<Option<me_core::MediaError>>,
    done_lock: std::sync::Mutex<()>,
    done: std::sync::Condvar,
}

impl Batch {
    fn new(jobs: Vec<BoxJob>) -> Self {
        let n = jobs.len();
        Self {
            queue: std::sync::Mutex::new(jobs.into()),
            remaining: std::sync::atomic::AtomicUsize::new(n),
            first_err: std::sync::Mutex::new(None),
            done_lock: std::sync::Mutex::new(()),
            done: std::sync::Condvar::new(),
        }
    }

    fn record(&self, err: me_core::MediaError) {
        let mut slot = self
            .first_err
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(err);
        }
    }

    fn work(&self) {
        loop {
            let job = {
                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                q.pop_front()
            };
            let Some(job) = job else { break };
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)) {
                Ok(Ok(())) => {}
                Ok(Err(e)) => self.record(e),
                Err(_) => self.record(me_core::MediaError::Bitstream(
                    "并行解码任务发生 panic".into(),
                )),
            }
            if self
                .remaining
                .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
                == 1
            {
                let _g = self.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                self.done.notify_all();
            }
        }
    }

    fn wait(&self) {
        let mut g = self.done_lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.remaining.load(std::sync::atomic::Ordering::Acquire) != 0 {
            g = self.done.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct WakeState {
    generation: u64,
    batch: Option<std::sync::Arc<Batch>>,
}

static WAKE: std::sync::OnceLock<(
    std::sync::Mutex<WakeState>,
    std::sync::Condvar,
)> = std::sync::OnceLock::new();
static HELPERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
static RUN_GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn init_pool() -> usize {
    let helpers = worker_count().saturating_sub(1);
    WAKE.get_or_init(|| {
        (
            std::sync::Mutex::new(WakeState {
                generation: 0,
                batch: None,
            }),
            std::sync::Condvar::new(),
        )
    });
    for i in 0..helpers {
        let _ = std::thread::Builder::new()
            .name(format!("av1-par-{i}"))
            .spawn(worker_loop);
    }
    helpers
}

fn worker_loop() {
    let (wake, cv) = WAKE.get().expect("线程池应当先初始化");
    let mut seen = 0u64;
    loop {
        let batch = {
            let mut g = wake.lock().unwrap_or_else(|e| e.into_inner());
            while g.generation == seen {
                g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            seen = g.generation;
            g.batch.clone()
        };
        if let Some(b) = batch {
            b.work();
        }
    }
}

/// 在常驻线程池上跑一批互不重叠的并行任务；任一任务出错或 panic 时
/// 等其余任务跑完再返回第一条错误。单任务/单线程时直接在当前线程执行。
pub(crate) fn run_jobs<'a, F>(jobs: Vec<F>) -> me_core::Result<()>
where
    F: FnOnce() -> me_core::Result<()> + Send + 'a,
{
    let n = jobs.len();
    if n == 0 {
        return Ok(());
    }
    if n == 1 || worker_count() <= 1 {
        let mut first_err: Option<me_core::MediaError> = None;
        for job in jobs {
            if let Err(e) = job() {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        return match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        };
    }

    let _gate = RUN_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let _helpers = *HELPERS.get_or_init(init_pool);
    let boxed: Vec<BoxJob> = jobs
        .into_iter()
        .map(|f| {
            let b: Box<dyn FnOnce() -> me_core::Result<()> + Send + 'a> = Box::new(f);
            // SAFETY: `run_jobs` 在返回前会等本批全部任务执行完并丢弃闭包，
            // 因而擦除后的 `'static` 闭包不可能比它借用的数据活得更久。
            unsafe { std::mem::transmute::<_, BoxJob>(b) }
        })
        .collect();
    let batch = std::sync::Arc::new(Batch::new(boxed));
    {
        let (wake, cv) = WAKE.get().expect("线程池应当先初始化");
        let mut g = wake.lock().unwrap_or_else(|e| e.into_inner());
        g.generation = g.generation.wrapping_add(1);
        g.batch = Some(std::sync::Arc::clone(&batch));
        cv.notify_all();
    }
    batch.work();
    batch.wait();
    let err = batch
        .first_err
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// 输出平面的样本宽度（8bit 走 `ME_PLANE_U8` 时是 u8，重建期是 u16）。
#[derive(Clone, Copy)]
enum SinkPtr {
    U8(*mut u8),
    U16(*mut u16),
}

/// **只写自己那段行**的输出缓冲句柄。
///
/// 由调用方保证：不同 worker 的 `[y0, y1)` 不重叠，且所有写入的 `y` 落在
/// `[y0, y1)` 之内，写出的 `x` 落在 `[0, w)` 之内。
pub(crate) struct RowsSink {
    ptr: SinkPtr,
    stride: usize,
    cap_rows: usize,
    y0: usize,
    y1: usize,
    bit_depth: u8,
}

// SAFETY: 见类型文档 —— 每个 worker 只碰自己那段行的 `[0, stride)` 列，区域互不相交。
unsafe impl Send for RowsSink {}
unsafe impl Sync for RowsSink {}

impl RowsSink {
    /// 从**整块平面缓冲**的基址建一个"只管 `[y0, y1)` 行"的写句柄。
    ///
    /// 注意 `set()` 用的是**绝对行号**，所以句柄必须持平面缓冲的**基址**
    /// （而不是某段的切片起点）—— 这条踩过坑：指向切片起点时，偏移会被重复
    /// 计算一次（写第 544 行实际落在第 1088 行），多线程下直接段错误。
    ///
    /// # Safety
    /// 调用方必须保证：
    /// 1. `base .. base + len` 是一块有效的可写缓冲，`len == stride * cap_rows`；
    /// 2. 同一块缓冲上**任意两个 `RowsSink` 的 `[y0, y1)` 互不重叠**，
    ///    且所有写入的 `y` 都落在自己的 `[y0, y1)` 内。
    pub(crate) unsafe fn from_base(
        base: *mut u16,
        len: usize,
        stride: usize,
        y0: usize,
        y1: usize,
        bit_depth: u8,
    ) -> Self {
        let cap_rows = len / stride.max(1);
        debug_assert!(y1 <= cap_rows && y0 <= y1, "RowsSink 的行区间不合法");
        Self {
            ptr: SinkPtr::U16(base),
            stride,
            cap_rows,
            y0,
            y1,
            bit_depth,
        }
    }

    /// [`Self::from_base`] 的 u8 平面版（`ME_PLANE_U8`）。
    ///
    /// # Safety
    /// 同 [`Self::from_base`]，只是缓冲元素是 u8。
    pub(crate) unsafe fn from_base_u8(
        base: *mut u8,
        len: usize,
        stride: usize,
        y0: usize,
        y1: usize,
        bit_depth: u8,
    ) -> Self {
        let cap_rows = len / stride.max(1);
        debug_assert!(y1 <= cap_rows && y0 <= y1, "RowsSink 的行区间不合法");
        Self {
            ptr: SinkPtr::U8(base),
            stride,
            cap_rows,
            y0,
            y1,
            bit_depth,
        }
    }

    /// 写一个样本。`x`/`y` 是**平面坐标**（不是相对本段的）。
    #[inline(always)]
    pub(crate) fn set(&self, x: usize, y: usize, v: i32) {
        debug_assert!(y >= self.y0 && y < self.y1, "RowsSink 写到别人那段行了");
        debug_assert!(y < self.cap_rows && x < self.stride, "RowsSink 写到平面缓冲外了");
        let max = (1i32 << self.bit_depth) - 1;
        // SAFETY: 见 `from_base` 的不变量。
        unsafe {
            let i = y * self.stride + x;
            match self.ptr {
                SinkPtr::U8(p) => *p.add(i) = v.clamp(0, max) as u8,
                SinkPtr::U16(p) => *p.add(i) = v.clamp(0, max) as u16,
            }
        }
    }

    /// 一次写**连续一段**样本（SIMD 路径用：整块滤波后按行落盘）。
    ///
    /// 与 [`Self::set`] 同一套不变量，只是把"逐样本函数调用"换成一次起址 + 内层循环
    /// —— CDEF 一行 8 个像素逐次调 `set` 的话，边界比较与钳位会各做 8 遍。
    #[inline]
    pub(crate) fn set_row(&self, x: usize, y: usize, vals: &[i32]) {
        debug_assert!(y >= self.y0 && y < self.y1, "RowsSink 写到别人那段行了");
        debug_assert!(y < self.cap_rows && x + vals.len() <= self.stride, "RowsSink 写出行容量外了");
        let max = (1i32 << self.bit_depth) - 1;
        // SAFETY: 见 `from_base` 的不变量。
        unsafe {
            let i0 = y * self.stride + x;
            match self.ptr {
                SinkPtr::U8(p) => {
                    let base = p.add(i0);
                    for (i, v) in vals.iter().enumerate() {
                        *base.add(i) = (*v).clamp(0, max) as u8;
                    }
                }
                SinkPtr::U16(p) => {
                    let base = p.add(i0);
                    for (i, v) in vals.iter().enumerate() {
                        *base.add(i) = (*v).clamp(0, max) as u16;
                    }
                }
            }
        }
    }
    /// **直接写的 `(基址, 步长, 允许行区间)`**（CDEF 的 SIMD 内核按**绝对行号**直接落盘用）。
    ///
    /// # Safety
    /// 调用方必须保证所有写入落在 `[y0, y1)` 行内、`x` 在 `[0, stride)` 内
    /// （debug 构建下 `direct` 的使用点会断言）。
    #[inline]
    pub(crate) fn direct(&self) -> (*mut u16, isize, usize, usize) {
        match self.ptr {
            SinkPtr::U16(p) => (p, self.stride as isize, self.y0, self.y1),
            SinkPtr::U8(_) => panic!("direct() 只能用于 u16 平面；u8 请用 direct_u8()"),
        }
    }

    /// [`Self::direct`] 的 u8 平面版。
    #[inline]
    pub(crate) fn direct_u8(&self) -> (*mut u8, isize, usize, usize) {
        match self.ptr {
            SinkPtr::U8(p) => (p, self.stride as isize, self.y0, self.y1),
            SinkPtr::U16(_) => panic!("direct_u8() 只能用于 u8 平面"),
        }
    }

    /// 同 [`Self::set_row`]，但样本是 **i16**（CDEF/LR 内核产出）。
    #[inline]
    pub(crate) fn set_row_i16(&self, x: usize, y: usize, vals: &[i16]) {
        debug_assert!(y >= self.y0 && y < self.y1, "RowsSink 写到别人那段行了");
        debug_assert!(y < self.cap_rows && x + vals.len() <= self.stride, "RowsSink 写出行容量外了");
        debug_assert!(
            vals.iter().all(|v| *v >= 0 && i32::from(*v) < (1i32 << self.bit_depth)),
            "set_row_i16 拿到越界样本（调用方应当已钳位）"
        );
        // SAFETY: 见 `from_base` 的不变量；`i16` 与 `u16` 是同一块内存的两种读法
        //（值是 0..2^bd，最高位恒为 0）。
        unsafe {
            let i0 = y * self.stride + x;
            match self.ptr {
                SinkPtr::U16(p) => {
                    let base = p.add(i0) as *mut i16;
                    std::ptr::copy_nonoverlapping(vals.as_ptr(), base, vals.len());
                }
                SinkPtr::U8(p) => {
                    let base = p.add(i0);
                    for (i, v) in vals.iter().enumerate() {
                        *base.add(i) = *v as u8;
                    }
                }
            }
        }
    }
}

/// 按"每个 worker 的行区间"把一帧的**所有平面**切成互不重叠的写句柄。
///
/// `ranges[k][p]` = 第 k 个 worker 在第 p 个平面里的**结束行**（闭开区间的上界；
/// 下界由"上一个 worker 的结束行"接力得到，所以调用方只要保证单调递增即可）。
/// 返回 `sinks[worker][plane]`。
pub(crate) fn split_frame_rows(
    planes: &mut [super::intra::Plane],
    ranges: &[Vec<usize>],
) -> Vec<Vec<RowsSink>> {
    let workers = ranges.len();
    let mut out: Vec<Vec<RowsSink>> =
        (0..workers).map(|_| Vec::with_capacity(planes.len())).collect();
    for (p, plane) in planes.iter_mut().enumerate() {
        let stride = plane.stride;
        let cap_rows = plane.sample_count() / stride; // 含底部的 border padding
        let bd = plane.bit_depth;
        let len = plane.sample_count();
        let mut cursor = 0usize;
        for (k, r) in ranges.iter().enumerate() {
            let end = r[p].min(cap_rows).max(cursor);
            // SAFETY: 各 worker 的行区间由 `cursor` 接力得到，两两不重叠；
            // `base`/`len` 是**整块**平面缓冲（`set` 用绝对行号，必须给基址）。
            let sink = if plane.is_u8() {
                unsafe {
                    RowsSink::from_base_u8(
                        plane.px8_mut().as_mut_ptr(),
                        len,
                        stride,
                        cursor,
                        end,
                        bd,
                    )
                }
            } else {
                unsafe {
                    RowsSink::from_base(plane.px16_mut().as_mut_ptr(), len, stride, cursor, end, bd)
                }
            };
            out[k].push(sink);
            cursor = end;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::intra::Plane;

    /// `split_frame_rows` 给的写句柄必须"各管自己那段行、合起来覆盖整帧"。
    #[test]
    fn split_frame_rows_covers_every_row_exactly_once() {
        let mut planes = vec![Plane::new_u16(8, 4, 8), Plane::new_u16(4, 2, 8)];
        // 两个 worker：luma 行 [0,3) / [3,4)；色度行 [0,1) / [1,2)
        let ranges = vec![vec![3usize, 1usize], vec![4usize, 2usize]];
        let sinks = split_frame_rows(&mut planes, &ranges);
        assert_eq!(sinks.len(), 2);
        assert_eq!(sinks[0].len(), 2);
        // 各写一个样本：写进各自那段行的第 0 行
        sinks[0][0].set(0, 0, 10);
        sinks[1][0].set(0, 3, 20);
        sinks[0][1].set(0, 0, 30);
        sinks[1][1].set(0, 1, 40);
        let luma = &planes[0];
        assert_eq!(luma.px16()[0], 10);
        assert_eq!(luma.px16()[3 * luma.stride], 20);
        let chroma = &planes[1];
        assert_eq!(chroma.px16()[0], 30);
        assert_eq!(chroma.px16()[1 * chroma.stride], 40);
    }

    /// 写值仍然照位深钳位（并行只是换了写路径，语义不能变）。
    #[test]
    fn rows_sink_clamps_to_bit_depth() {
        let mut planes = vec![Plane::new_u16(4, 2, 8)];
        let ranges = vec![vec![2usize]];
        let sinks = split_frame_rows(&mut planes, &ranges);
        sinks[0][0].set(1, 0, 300);
        sinks[0][0].set(2, 1, -5);
        assert_eq!(planes[0].px16()[1], 255);
        assert_eq!(planes[0].px16()[planes[0].stride + 2], 0);
    }

    /// 线程数：`ME_THREADS` 只是覆盖，取值必须至少 1。
    #[test]
    fn worker_count_is_at_least_one() {
        assert!(worker_count() >= 1);
    }

    /// 常驻线程池：每个任务恰好执行一次，并允许闭包借用调用栈上的数据。
    #[test]
    fn run_jobs_runs_every_job_once_and_borrows_locals() {
        let data: Vec<usize> = (0..64).collect();
        let sum = std::sync::atomic::AtomicUsize::new(0);
        let jobs: Vec<_> = data
            .iter()
            .map(|&v| {
                let sum = &sum;
                move || -> me_core::Result<()> {
                    sum.fetch_add(v, std::sync::atomic::Ordering::Relaxed);
                    Ok(())
                }
            })
            .collect();
        run_jobs(jobs).unwrap();
        assert_eq!(
            sum.load(std::sync::atomic::Ordering::Relaxed),
            data.iter().sum::<usize>()
        );
    }

    /// 某个任务失败时仍要等其余任务结束再返回错误（闭包借用的数据不能被提前释放）。
    #[test]
    fn run_jobs_waits_for_all_jobs_before_returning_error() {
        let done = std::sync::atomic::AtomicBool::new(false);
        let jobs: Vec<_> = (0..2usize)
            .map(|i| {
                let done = &done;
                move || -> me_core::Result<()> {
                    if i == 0 {
                        return Err(me_core::MediaError::Bitstream("boom".into()));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(30));
                    done.store(true, std::sync::atomic::Ordering::SeqCst);
                    Ok(())
                }
            })
            .collect();
        let err = run_jobs(jobs).unwrap_err();
        assert!(err.to_string().contains("boom"));
        assert!(done.load(std::sync::atomic::Ordering::SeqCst));
    }

    /// 某个任务 panic 不能带走常驻线程，也不能漏掉其它任务。
    #[test]
    fn run_jobs_survives_panic_and_runs_next_batch() {
        let ok = std::sync::atomic::AtomicUsize::new(0);
        let jobs: Vec<_> = (0..8usize)
            .map(|i| {
                let ok = &ok;
                move || -> me_core::Result<()> {
                    if i == 3 {
                        panic!("boom");
                    }
                    ok.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Ok(())
                }
            })
            .collect();
        let err = run_jobs(jobs).unwrap_err();
        assert!(err.to_string().contains("panic"));
        assert_eq!(ok.load(std::sync::atomic::Ordering::Relaxed), 7);

        let jobs: Vec<_> = (0..4usize)
            .map(|i| move || -> me_core::Result<()> {
                assert!(i < 4);
                Ok(())
            })
            .collect();
        run_jobs(jobs).unwrap();
    }
}
