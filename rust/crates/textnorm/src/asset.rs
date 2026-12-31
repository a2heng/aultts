//! 统一资产读取接口：桌面/测试读目录，Android 直接读 APK assets（不落盘）。

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// 资产字节缓冲：支持零拷贝借用 Android Stored asset 映射内存（带 guard 生命周期），
/// 或单份对齐堆内存。权重解析直接借用其中的 f32/i8，避免二次复制。
pub struct MappedBytes {
    ptr: *const u8,
    len: usize,
    _backing: MappedBacking,
}

enum MappedBacking {
    /// 常数/外部映射内存（guard Drop 负责释放 AAsset 等句柄）
    Borrowed(Option<Box<dyn Send + Sync>>),
    /// 单份对齐堆内存
    Aligned(AlignedBuf),
    /// 普通 Vec（通常 malloc 已 4-byte 对齐；零拷贝复用原 Vec）
    Vec(Vec<u8>),
}

unsafe impl Send for MappedBytes {}
unsafe impl Sync for MappedBytes {}

struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    fn new_zeroed(len: usize) -> Self {
        let align = 16;
        let size = len.max(1);
        let ptr = unsafe {
            alloc_zeroed(Layout::from_size_align_unchecked(size, align))
        };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(Layout::from_size_align(size, align).unwrap());
        }
        Self { ptr, len }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let align = 16;
        let size = self.len.max(1);
        unsafe {
            dealloc(self.ptr, Layout::from_size_align_unchecked(size, align));
        }
    }
}

impl MappedBytes {
    /// 从 Vec<u8> 接管；若指针非 4 字节对齐则复制到对齐缓冲（通常不发生）。
    pub fn from_vec(v: Vec<u8>) -> Self {
        let len = v.len();
        if len == 0 || (v.as_ptr() as usize) % 4 == 0 {
            let ptr = v.as_ptr();
            return Self { ptr, len, _backing: MappedBacking::Vec(v) };
        }
        let ab = AlignedBuf::new_zeroed(len);
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), ab.ptr, len); }
        Self { ptr: ab.ptr as *const u8, len, _backing: MappedBacking::Aligned(ab) }
    }

    /// 借用外部映射缓冲区（APK Stored asset 的 mmap 指针）；guard 需保证指针生命周期。
    pub unsafe fn from_raw(
        ptr: *const u8, len: usize, guard: Option<Box<dyn Send + Sync>>,
    ) -> Self {
        Self { ptr, len, _backing: MappedBacking::Borrowed(guard) }
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn as_ptr(&self) -> *const u8 { self.ptr }
}

/// 仅按文件名读取运行时资产（模型权重、词典、FST）。
pub trait AssetSource: Send + Sync {
    fn read(&self, name: &str) -> Result<Vec<u8>, String>;

    /// 读取权重/二进制资产：默认单份 Vec（无额外拷贝）；Android Stored asset
    /// 可直接返回 AAsset_getBuffer 的映射指针（零拷贝）。
    fn read_mapped(&self, name: &str) -> Result<MappedBytes, String> {
        self.read(name).map(MappedBytes::from_vec)
    }

    fn exists(&self, name: &str) -> bool;

    fn read_string(&self, name: &str) -> Result<String, String> {
        let raw = self.read(name)?;
        String::from_utf8(raw).map_err(|e| format!("{name}: invalid UTF-8: {e}"))
    }
}

/// 目录资产源（CLI / 测试 / 桌面工具）。
pub struct DirSource {
    base: PathBuf,
}

impl DirSource {
    pub fn new(base: impl AsRef<Path>) -> Self {
        Self { base: base.as_ref().to_path_buf() }
    }
}

impl AssetSource for DirSource {
    fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let path = self.base.join(name);
        std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))
    }

    fn exists(&self, name: &str) -> bool {
        self.base.join(name).is_file()
    }
}

pub type SharedSource = Arc<dyn AssetSource>;

pub fn shared_dir(base: impl AsRef<Path>) -> SharedSource {
    Arc::new(DirSource::new(base))
}
