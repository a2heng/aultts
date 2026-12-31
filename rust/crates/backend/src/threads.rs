//! Shared explicit rayon thread pools for the V6 engine.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::ThreadPool;

static WANT_THREADS: AtomicUsize = AtomicUsize::new(0);
static POOLS: OnceLock<Mutex<Vec<(usize, Arc<ThreadPool>)>>> = OnceLock::new();

/// 运行时线程数：0=自动（min(4, 逻辑核)），1 表示直接串行，2/4/8 设置均支持；
/// 但实际有效并行度上限 4（8 核大小核真机实测 8 线程受小核拖尾与 barrier 开销
/// 反而退化，见 docs/efficient_inference.md §9.2.1）。
pub fn set_threads(n: usize) {
    WANT_THREADS.store(n, Ordering::Relaxed);
}

pub fn threads() -> usize {
    let n = WANT_THREADS.load(Ordering::Relaxed);
    if n > 0 {
        return n.max(1);
    }
    #[cfg(target_arch = "wasm32")]
    {
        return 1;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(4)
            .min(4)
            .max(1)
    }
}

/// 实际参与 Rayon 池/后端并行的有效线程数：统一封顶 4。
pub fn effective_threads() -> usize {
    threads().min(4).max(1)
}

/// 整机 render 使用的唯一线程池大小：不超过有效线程数（封顶4）。
/// 用户显式选 1/2/4 路时严格按所选执行（不再被字数阈值覆盖掉 4 路）；
/// 自动模式仅极短文本（<32 字）限 2 线程，较长文本用满 4 线程。
pub fn render_threads(n_chars: usize) -> usize {
    let want = WANT_THREADS.load(Ordering::Relaxed);
    let n = effective_threads();
    if n <= 1 {
        1
    } else if want == 0 && n_chars < 32 {
        n.min(2)
    } else {
        n
    }
}

fn pool_for(n: usize) -> Arc<ThreadPool> {
    let n = n.max(1);
    let slot = POOLS.get_or_init(|| Mutex::new(Vec::new()));
    let mut g = slot.lock().unwrap();
    if let Some((_, p)) = g.iter().find(|(cnt, _)| *cnt == n) {
        return p.clone();
    }
    let p = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("build rayon pool"),
    );
    g.push((n, p.clone()));
    p
}

/// 在指定线程数的显式线程池中执行（同一 n 复用同一池）。
pub fn with_threads_n<F, R>(n: usize, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    #[cfg(target_arch = "wasm32")]
    {
        let _ = n;
        f()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        pool_for(n).install(f)
    }
}

/// 在目标线程池中执行一次完整推理（1/2/4/8 线程统一走显式线程池，
/// 避免 iSTFT 等内部 rayon 并行在 1 线程时回落到默认全局池）。
pub fn with_threads<F, R>(f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    with_threads_n(effective_threads(), f)
}
