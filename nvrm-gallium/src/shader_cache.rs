// SPDX-License-Identifier: MIT
//! Process-wide in-memory NAK shader cache backed by Mesa's `disk_cache`
//! (`nvrm_shader_cache.c`).

use core::mem::{MaybeUninit, size_of};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use nv_rm_core::conv::usize_from_u32;
use nvrm_logic::state::{ShaderCacheBlob, shader_cache_driver_flags};
use nvrm_sys::{
    _mesa_blake3_compute, BLAKE3_HEX_LEN, CACHE_KEY_SIZE, blob, blob_init, blob_write_bytes,
    blob_write_uint32, disk_cache, disk_cache_compute_key, disk_cache_create, disk_cache_destroy,
    disk_cache_get, disk_cache_put_nocopy, disk_cache_remove, mesa_shader_stage, nak_debug_flags,
    nak_fs_key, nak_shader_info, nir_serialize, nir_shader, nvrm_mesa_blob_finish,
    nvrm_mesa_disk_cache_build_id_hex,
};

use crate::diag::{c_free, c_malloc, fatal, log_err};
use crate::screen::NvrmScreen;

/// Fixed `nak_fs_key` used for every fragment shader (`nvrm_nak_fs_key`).
pub(crate) const NAK_FS_KEY: nak_fs_key = nak_fs_key {
    force_sample_shading: false,
    zs_self_dep: false,
    uses_underestimate: false,
    pad: 0,
};

/// Static symbol inside this DSO passed to `disk_cache_get_function_identifier` (`dladdr`).
static DSO_BUILD_ID_ANCHOR: u8 = 0;

/// 32-byte BLAKE3 shader cache key.
pub(crate) type CacheKey = [u8; usize_from_u32(CACHE_KEY_SIZE)];

/// Immutable compiled NAK shader binary shared across `NvrmShader` instances via `Arc`.
pub(crate) struct ShaderBin {
    pub(crate) info: nak_shader_info,
    pub(crate) code: Vec<u8>,
    pub(crate) tex_units: u32,
    pub(crate) image_units: u32,
    pub(crate) cbuf_mask: u32,
    pub(crate) uses_desc: bool,
}

// SAFETY: `ShaderBin` is completely immutable once constructed (`nak_shader_info` is plain data).
unsafe impl Send for ShaderBin {}
// SAFETY: `ShaderBin` is immutable after creation.
unsafe impl Sync for ShaderBin {}

/// Per-screen shader cache: in-memory hash table + optional Mesa `disk_cache`.
pub(crate) struct ShaderCache {
    bins: Mutex<HashMap<CacheKey, Arc<ShaderBin>>>,
    pub(crate) disk: *mut disk_cache,
}

// SAFETY: `bins` is `Mutex`-protected and Mesa's `disk_cache` is internally thread-safe.
unsafe impl Send for ShaderCache {}
// SAFETY: `bins` is `Mutex`-protected and Mesa's `disk_cache` is internally thread-safe.
unsafe impl Sync for ShaderCache {}

impl ShaderCache {
    pub(crate) fn empty() -> Self {
        Self {
            bins: Mutex::new(HashMap::new()),
            disk: core::ptr::null_mut(),
        }
    }

    /// Initializes the Mesa `disk_cache` from this library's build ID and hardware flags.
    pub(crate) fn init(&mut self, screen: &NvrmScreen) {
        let mut cache_id = [0i8; usize_from_u32(BLAKE3_HEX_LEN)];
        let dso_ptr = (&raw const DSO_BUILD_ID_ANCHOR)
            .cast::<core::ffi::c_void>()
            .cast_mut();
        // SAFETY: `dso_ptr` is an address inside this DSO; `cache_id` has length `BLAKE3_HEX_LEN`.
        let has_id = unsafe { nvrm_mesa_disk_cache_build_id_hex(dso_ptr, cache_id.as_mut_ptr()) };
        if !has_id {
            log_err(format_args!(
                "no build id in the driver library: no shader disk cache, no program binaries"
            ));
            return;
        }
        // SAFETY: `screen.nak` is a live NAK compiler.
        let nak_flags_raw = unsafe { nak_debug_flags(screen.nak) };
        let nak_flags = u16::try_from(nak_flags_raw).unwrap_or(u16::MAX);
        let flags = shader_cache_driver_flags(
            screen.info.cls_eng3d,
            screen.info.sm,
            screen.info.max_warps_per_mp,
            nak_flags,
        );

        #[cfg(target_os = "android")]
        {
            self.disk = Self::init_android_disk_cache(cache_id.as_ptr(), flags);
            if !self.disk.is_null() {
                return;
            }
        }

        // SAFETY: `"nvrm"` and `cache_id` are valid NUL-terminated C strings.
        self.disk = unsafe { disk_cache_create(c"nvrm".as_ptr(), cache_id.as_ptr(), flags) };
    }

    #[cfg(target_os = "android")]
    fn init_android_disk_cache(cache_id: *const core::ffi::c_char, flags: u64) -> *mut disk_cache {
        use crate::diag::{android_dir_writable_by_self, log_info, log_warn};
        use core::sync::atomic::{AtomicBool, Ordering};
        use nvrm_logic::state::android_code_cache_dir;
        use nvrm_sys::{disk_cache_create_with_path, nvrm_mesa_disk_cache_path_init_failed};
        use std::ffi::CString;

        static LOGGED: AtomicBool = AtomicBool::new(false);
        let tmpdir = std::env::var("TMPDIR").ok();
        let code_cache = tmpdir
            .as_deref()
            .and_then(android_code_cache_dir)
            .filter(|dir| android_dir_writable_by_self(dir));

        if let Some(dir) = code_cache {
            let path = format!("{dir}/nvrm_shader_cache");
            if let Ok(cpath) = CString::new(path.as_str()) {
                // SAFETY: all string pointers are NUL-terminated for the call.
                let dc = unsafe {
                    disk_cache_create_with_path(c"nvrm".as_ptr(), cache_id, flags, cpath.as_ptr())
                };
                if !LOGGED.swap(true, Ordering::Relaxed) {
                    // SAFETY: `dc` is null or a live `disk_cache`.
                    let failed =
                        dc.is_null() || unsafe { nvrm_mesa_disk_cache_path_init_failed(dc) };
                    if failed {
                        log_warn(format_args!(
                            "shader cache at {path} could not be opened (or MESA_SHADER_CACHE_DISABLE is set): compiled shaders are kept in memory for this process only"
                        ));
                    } else {
                        log_info(format_args!("shader cache at {path}"));
                    }
                }
                return dc;
            }
        } else if !LOGGED.swap(true, Ordering::Relaxed) {
            let td = tmpdir.as_deref().unwrap_or("unset");
            log_info(format_args!(
                "no application code_cache directory (TMPDIR {td}): compiled shaders are kept in memory for this process only"
            ));
        }
        core::ptr::null_mut()
    }

    /// Destroys the disk cache (draining background writes) and clears the in-memory table.
    pub(crate) fn fini(&mut self) {
        if !self.disk.is_null() {
            // SAFETY: `self.disk` was created by `disk_cache_create*` and is destroyed once.
            unsafe { disk_cache_destroy(self.disk) };
            self.disk = core::ptr::null_mut();
        }
        if let Ok(mut map) = self.bins.lock() {
            map.clear();
        }
    }

    /// Computes the BLAKE3 shader cache key for `nir` (`nvrm_shader_cache_key`).
    ///
    /// # Safety
    /// `nir` must be a live, exclusively owned `nir_shader`.
    pub(crate) unsafe fn compute_key(&self, nir: *mut nir_shader) -> CacheKey {
        let mut b = MaybeUninit::<blob>::zeroed();
        // SAFETY: initializing a fresh stack `blob`.
        unsafe { blob_init(b.as_mut_ptr()) };
        // SAFETY: `blob_init` initialized `b`.
        let mut b = unsafe { b.assume_init() };
        // SAFETY: valid `blob` and 4-byte slice.
        unsafe { blob_write_bytes(&raw mut b, b"NAK1".as_ptr().cast(), 4) };
        // SAFETY: `nir` is live (caller).
        let stage = unsafe { (*nir).info.stage() };
        // SAFETY: valid `blob`.
        unsafe { blob_write_uint32(&raw mut b, u32::try_from(stage).unwrap_or(0)) };
        // SAFETY: valid `blob` (`robust2_modes = 0`).
        unsafe { blob_write_uint32(&raw mut b, 0) };
        let fs_key = NAK_FS_KEY;
        // SAFETY: valid `blob` and `fs_key`.
        unsafe {
            blob_write_bytes(
                &raw mut b,
                (&raw const fs_key).cast(),
                size_of::<nak_fs_key>(),
            );
        }

        // Clear `source_blake3` temporarily so identical NIR from different GLSL strings shares
        // one cache entry.
        // SAFETY: `nir` is exclusively owned for this call.
        let saved_src = unsafe { (*nir).info.source_blake3 };
        // SAFETY: `nir` is exclusively owned for this call.
        unsafe { (*nir).info.source_blake3 = [0; 32] };
        // SAFETY: `b` and `nir` are live; `strip = true`.
        unsafe { nir_serialize(&raw mut b, nir, true) };
        // SAFETY: restoring saved `source_blake3`.
        unsafe { (*nir).info.source_blake3 = saved_src };

        if b.out_of_memory {
            fatal(format_args!(
                "out of memory serializing a shader for its cache key"
            ));
        }

        let mut key: CacheKey = [0u8; usize_from_u32(CACHE_KEY_SIZE)];
        if self.disk.is_null() {
            // SAFETY: `b.data` has `b.size` bytes and `key` is 32 bytes.
            unsafe { _mesa_blake3_compute(b.data.cast(), b.size, key.as_mut_ptr()) };
        } else {
            // SAFETY: `self.disk`, `b.data`, and `key` are valid.
            unsafe { disk_cache_compute_key(self.disk, b.data.cast(), b.size, key.as_mut_ptr()) };
        }
        // SAFETY: `b` was initialized by `blob_init`.
        unsafe { nvrm_mesa_blob_finish(&raw mut b) };
        key
    }

    /// Looks up `key` in the in-memory table, falling back to the Mesa `disk_cache`.
    pub(crate) fn find(
        &self,
        expected_sm: u8,
        key: &CacheKey,
        stage: mesa_shader_stage,
    ) -> Option<Arc<ShaderBin>> {
        if let Ok(map) = self.bins.lock()
            && let Some(bin) = map.get(key)
        {
            return Some(Arc::clone(bin));
        }
        if self.disk.is_null() {
            return None;
        }
        let mut size = 0usize;
        // SAFETY: `self.disk` is live; `key` is `CACHE_KEY_SIZE` bytes.
        let data = unsafe { disk_cache_get(self.disk, key.as_ptr(), &raw mut size) };
        if data.is_null() {
            return None;
        }
        // SAFETY: `disk_cache_get` returned a C-heap buffer of `size` bytes.
        let slice = unsafe { core::slice::from_raw_parts(data.cast::<u8>(), size) };
        let parsed = decode_shader_bin(slice, expected_sm, stage);
        // SAFETY: `data` came from `disk_cache_get` (`malloc`).
        unsafe { c_free(data) };

        let Some(bin) = parsed else {
            // SAFETY: `self.disk` is live; drop damaged entry so compilation replaces it.
            unsafe { disk_cache_remove(self.disk, key.as_ptr()) };
            return None;
        };
        Some(self.insert_mem(*key, bin).0)
    }

    /// Inserts `bin` into the in-memory table and writes it asynchronously to `disk_cache`.
    pub(crate) fn add(&self, key: CacheKey, bin: Arc<ShaderBin>) -> Arc<ShaderBin> {
        let (canonical, inserted) = self.insert_mem(key, bin);
        if inserted && !self.disk.is_null() {
            let encoded = encode_shader_bin(&canonical);
            let buf = c_malloc(encoded.len());
            if buf.is_null() {
                fatal(format_args!(
                    "out of memory serializing a shader for the disk cache"
                ));
            }
            // SAFETY: `buf` is freshly allocated with `encoded.len()` bytes.
            unsafe {
                core::ptr::copy_nonoverlapping(encoded.as_ptr(), buf.cast::<u8>(), encoded.len());
            }
            // SAFETY: `disk_cache_put_nocopy` takes ownership of `buf` (`malloc` buffer).
            unsafe {
                disk_cache_put_nocopy(
                    self.disk,
                    key.as_ptr(),
                    buf,
                    encoded.len(),
                    core::ptr::null_mut(),
                );
            }
        }
        canonical
    }

    fn insert_mem(&self, key: CacheKey, bin: Arc<ShaderBin>) -> (Arc<ShaderBin>, bool) {
        let Ok(mut map) = self.bins.lock() else {
            return (bin, false);
        };
        if let Some(existing) = map.get(&key) {
            return (Arc::clone(existing), false);
        }
        map.insert(key, Arc::clone(&bin));
        (bin, true)
    }
}

fn encode_shader_bin(bin: &ShaderBin) -> Vec<u8> {
    let info_len = size_of::<nak_shader_info>();
    // SAFETY: `nak_shader_info` is a plain-data C struct compiled with `-Wpadded` error in NAK;
    // reading its raw byte representation is well-defined and deterministic.
    let info_bytes =
        unsafe { core::slice::from_raw_parts((&raw const bin.info).cast::<u8>(), info_len) };
    let blob = ShaderCacheBlob {
        info_bytes: info_bytes.to_vec(),
        code: bin.code.clone(),
        tex_units: bin.tex_units,
        image_units: bin.image_units,
        cbuf_mask: bin.cbuf_mask,
        uses_desc: bin.uses_desc,
    };
    blob.encode()
}

fn decode_shader_bin(
    data: &[u8],
    expected_sm: u8,
    expected_stage: mesa_shader_stage,
) -> Option<Arc<ShaderBin>> {
    let info_len = size_of::<nak_shader_info>();
    let parsed = ShaderCacheBlob::decode(data, info_len)?;
    let mut info = MaybeUninit::<nak_shader_info>::zeroed();
    // SAFETY: `parsed.info_bytes.len() == size_of::<nak_shader_info>()`.
    unsafe {
        core::ptr::copy_nonoverlapping(
            parsed.info_bytes.as_ptr(),
            info.as_mut_ptr().cast::<u8>(),
            info_len,
        );
    }
    // SAFETY: initialized by exact byte copy of a valid serialized `nak_shader_info`.
    let info = unsafe { info.assume_init() };
    if info.stage != expected_stage || info.sm != expected_sm || parsed.code.is_empty() {
        return None;
    }
    Some(Arc::new(ShaderBin {
        info,
        code: parsed.code,
        tex_units: parsed.tex_units,
        image_units: parsed.image_units,
        cbuf_mask: parsed.cbuf_mask,
        uses_desc: parsed.uses_desc,
    }))
}
