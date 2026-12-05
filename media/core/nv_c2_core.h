/* SPDX-License-Identifier: MIT
 * Generated from codec2/src/abi.rs by media/gen-c2-header.py (cbindgen); do not edit.
 * The ownership and threading contract of every entry is documented in codec2/src/abi.rs. */

#ifndef NV_C2_CORE_H
#define NV_C2_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
typedef struct NvVideoDevice NvVideoDevice;
typedef struct NvC2Store NvC2Store;
typedef struct NvC2Decoder NvC2Decoder;

/**
 * Return status for `nv_c2_decoder_{queue,drain,flush}`: call completed normally.
 */
#define NVC2_STATUS_OK 0

/**
 * Return status for `nv_c2_decoder_{queue,drain}`: DPB or output pool temporarily full.
 */
#define NVC2_STATUS_AGAIN 1

/**
 * Return status for `nv_c2_decoder_{queue,drain,flush}`: terminal session failure.
 */
#define NVC2_STATUS_ERROR -1

/**
 * Return status for `nv_c2_store_open`: store opened with at least one supported decoder.
 */
#define NVC2_STORE_OK 0

/**
 * Return status for `nv_c2_store_open`: GPU has no supported NVDEC decoders (capability gap).
 */
#define NVC2_STORE_NO_NVDEC 3

/**
 * Return status for `nv_c2_store_open`: device open, ABI check, or caps query failed.
 */
#define NVC2_STORE_ERROR -1

/**
 * Return status for `nv_c2_store_verify_xml_file`: XML matches live caps; start service.
 */
#define NVC2_STARTUP_START 0

/**
 * Return status for `nv_c2_store_verify_xml_file`: no-decoder XML matches; log reason and exit 0.
 */
#define NVC2_STARTUP_EXIT_NO_NVDEC 1

/**
 * Return status for `nv_c2_store_verify_xml_file`: XML missing or stale; log error and exit 1.
 */
#define NVC2_STARTUP_FAIL -1

/**
 * Route check produced no log message (property unchanged).
 */
#define NVC2_ROUTE_LOG_NONE 0

/**
 * Route check produced an informational log message (`ALOGI`).
 */
#define NVC2_ROUTE_LOG_INFO 1

/**
 * Route check produced an error log message (`ALOGE`).
 */
#define NVC2_ROUTE_LOG_ERROR 2

/**
 * `C2_OK` (`0`).
 */
#define NVC2_C2_OK 0

/**
 * `C2_BAD_STATE` (`EPERM = 1`).
 */
#define NVC2_C2_BAD_STATE 1

/**
 * `C2_NOT_FOUND` (`ENOENT = 2`).
 */
#define NVC2_C2_NOT_FOUND 2

/**
 * `C2_BAD_INDEX` (`ENXIO = 6`).
 */
#define NVC2_C2_BAD_INDEX 6

/**
 * `C2_BLOCKING` (`EWOULDBLOCK = 11`).
 */
#define NVC2_C2_BLOCKING 11

/**
 * `C2_NO_MEMORY` (`ENOMEM = 12`).
 */
#define NVC2_C2_NO_MEMORY 12

/**
 * `C2_CORRUPTED` (`EFAULT = 14`).
 */
#define NVC2_C2_CORRUPTED 14

/**
 * `C2_BAD_VALUE` (`EINVAL = 22`).
 */
#define NVC2_C2_BAD_VALUE 22

/**
 * `C2_OMITTED` (`ENOSYS = 38`).
 */
#define NVC2_C2_OMITTED 38

/**
 * `C2_TIMED_OUT` (`ETIMEDOUT = 110`).
 */
#define NVC2_C2_TIMED_OUT 110

/**
 * Minimum input buffer size advertised to Codec2 (`2 MiB`).
 */
#define NVC2_MIN_INPUT_BUFFER_SIZE 2097152

/**
 * `BufferUsage::VIDEO_DECODER` (`1 << 22`).
 */
#define NVC2_GRALLOC_USAGE_VIDEO_DECODER 4194304

/**
 * Copy-out `sync_file` wait timeout in milliseconds.
 */
#define NVC2_COPY_FENCE_TIMEOUT_MS 2000

/**
 * Store component rank.
 */
#define NVC2_COMPONENT_RANK 16

/**
 * Struct size table returned by `nv_c2_abi_sizes` for C-header ABI tests.
 */
struct NvC2AbiSizes {
  /**
   * `sizeof(NvC2Caps)`.
   */
  size_t caps;
  /**
   * `sizeof(NvC2CodecEntry)`.
   */
  size_t codec_entry;
  /**
   * `sizeof(NvC2StoreInfo)`.
   */
  size_t store_info;
  /**
   * `sizeof(NvC2ProfileLevelList)`.
   */
  size_t profile_level_list;
  /**
   * `sizeof(NvC2PixelFormatList)`.
   */
  size_t pixel_format_list;
  /**
   * `sizeof(NvC2ColorAspects)`.
   */
  size_t color_aspects;
  /**
   * `sizeof(NvC2HdrStatic)`.
   */
  size_t hdr_static;
  /**
   * `sizeof(NvC2BlockFetchParams)`.
   */
  size_t block_fetch_params;
  /**
   * `sizeof(NvC2GrallocHandle)`.
   */
  size_t gralloc_handle;
  /**
   * `sizeof(NvC2Target)`.
   */
  size_t target;
  /**
   * `sizeof(NvC2OutputBuffer)`.
   */
  size_t output_buffer;
  /**
   * `sizeof(NvC2Picture)`.
   */
  size_t picture;
  /**
   * `sizeof(NvC2HdrMetadata)`.
   */
  size_t hdr_metadata;
  /**
   * `sizeof(NvC2Output)`.
   */
  size_t output;
  /**
   * `sizeof(NvC2DecoderConfig)`.
   */
  size_t decoder_config;
  /**
   * `sizeof(NvC2PoolCallbacks)`.
   */
  size_t pool_callbacks;
};

/**
 * Metadata reported when opening an `NvC2Store`.
 */
struct NvC2StoreInfo {
  /**
   * NVDEC engine class (`0` if unsupported).
   */
  uint32_t nvdec_class;
  /**
   * Usable NVDEC engine count.
   */
  uint32_t nvdec_engines;
  /**
   * Number of supported decoders advertised by this store.
   */
  size_t codec_count;
  /**
   * NUL-terminated GPU name.
   */
  char name[64];
};

/**
 * Validated GPU capabilities for one codec, plus even-aligned 4:2:0 display bounds.
 */
struct NvC2Caps {
  /**
   * `enum NvVideoCodec`.
   */
  uint32_t codec;
  /**
   * Non-zero when supported.
   */
  uint32_t supported;
  /**
   * Maximum coded width.
   */
  uint32_t max_width;
  /**
   * Maximum coded height.
   */
  uint32_t max_height;
  /**
   * Minimum coded width.
   */
  uint32_t min_width;
  /**
   * Minimum coded height.
   */
  uint32_t min_height;
  /**
   * Supported luma bit-depth bitmask.
   */
  uint32_t bit_depth_mask;
  /**
   * Non-zero when 4:2:0 only.
   */
  uint32_t chroma_420_only;
  /**
   * Codec-specific maximum level indication.
   */
  uint32_t max_level;
  /**
   * Even-aligned minimum display width.
   */
  uint32_t min_even_width;
  /**
   * Even-aligned minimum display height.
   */
  uint32_t min_even_height;
  /**
   * Even-aligned maximum display width.
   */
  uint32_t max_even_width;
  /**
   * Even-aligned maximum display height.
   */
  uint32_t max_even_height;
};

/**
 * One advertised Codec2 decoder entry. `name` and `mime` point to static NUL-terminated strings.
 */
struct NvC2CodecEntry {
  /**
   * `enum NvVideoCodec`.
   */
  uint32_t codec;
  /**
   * Component name (`c2.nvprolapse.<x>.decoder`).
   */
  const char *name;
  /**
   * MIME type.
   */
  const char *mime;
  /**
   * Validated GPU capabilities.
   */
  struct NvC2Caps caps;
  /**
   * `C2PortActualDelayTuning` output delay.
   */
  uint32_t actual_output_delay;
  /**
   * True for reordering codecs (H.264/HEVC).
   */
  bool reorders;
  /**
   * True when out-of-band CSD is passed at session creation.
   */
  bool uses_csd_at_create;
};

/**
 * Configuration for `nv_c2_decoder_create`.
 */
struct NvC2DecoderConfig {
  /**
   * `enum NvVideoCodec`.
   */
  uint32_t codec;
  /**
   * Initial maximum coded width.
   */
  uint32_t max_width;
  /**
   * Initial maximum coded height.
   */
  uint32_t max_height;
  /**
   * Expected luma bit depth (8 or 10).
   */
  uint32_t bit_depth;
  /**
   * Extra output slots beyond the DPB.
   */
  uint32_t extra_output_slots;
  /**
   * Optional out-of-band codec config pointer (may be null when `codec_config_len == 0`).
   */
  const uint8_t *codec_config;
  /**
   * Byte length of `codec_config`.
   */
  size_t codec_config_len;
};

/**
 * Destination dma-buf layout passed between the output pool and `nv_video_copy_out`.
 */
struct NvC2Target {
  /**
   * Plane 0 (Y) and plane 1 (`CbCr` / Cb) dma-buf fds.
   */
  int dmabuf_fd[2];
  /**
   * Plane 0 and plane 1 byte offsets.
   */
  uint64_t offset[2];
  /**
   * Plane 0 and plane 1 byte pitches.
   */
  uint32_t pitch[2];
  /**
   * DRM format modifier (`0` = LINEAR).
   */
  uint64_t modifier;
  /**
   * `enum NvVideoFormat` (`0` = inherit picture format).
   */
  uint32_t format;
  /**
   * Buffer width in pixels.
   */
  uint32_t width;
  /**
   * Buffer height in pixels.
   */
  uint32_t height;
  /**
   * Acquire `sync_file` fd (`-1` if none).
   */
  int acquire_fence_fd;
  /**
   * Cr plane dma-buf fd (planar YUV420P only).
   */
  int cr_dmabuf_fd;
  /**
   * Cr plane pitch in bytes.
   */
  uint32_t cr_pitch;
  /**
   * Cr plane byte offset.
   */
  uint64_t cr_offset;
};

/**
 * Destination output buffer supplied by the front's pool callback.
 */
struct NvC2OutputBuffer {
  /**
   * Target dma-buf layout.
   */
  struct NvC2Target target;
  /**
   * Front-owned opaque buffer cookie.
   */
  uint64_t cookie;
};

/**
 * Output buffer pool callbacks supplied by C/C++ during `nv_c2_decoder_{queue,drain}`.
 */
struct NvC2PoolCallbacks {
  /**
   * Opaque context pointer passed back to `fetch` and `discard`.
   */
  void *user_data;
  /**
   * Fetch an output buffer of at least `width x height` in `format`.
   * Returns `0` on success, `-EAGAIN` when no buffer is free, `-ENOMEM` on OOM, or another
   * negative errno on fatal pool failure.
   */
  int (*fetch)(void *user_data,
               uint32_t width,
               uint32_t height,
               uint32_t format,
               struct NvC2OutputBuffer *out);
  /**
   * Return a fetched buffer that was not copied into.
   */
  void (*discard)(void *user_data, const struct NvC2OutputBuffer *buf);
};

/**
 * Decoded picture metadata returned in [`NvC2Output`].
 */
struct NvC2Picture {
  /**
   * Opaque picture identifier.
   */
  uint64_t id;
  /**
   * Input unit timestamp / frame index.
   */
  uint64_t timestamp;
  /**
   * Coded width in pixels.
   */
  uint32_t width;
  /**
   * Coded height in pixels.
   */
  uint32_t height;
  /**
   * Display crop left offset.
   */
  uint32_t crop_left;
  /**
   * Display crop top offset.
   */
  uint32_t crop_top;
  /**
   * Display crop width.
   */
  uint32_t crop_width;
  /**
   * Display crop height.
   */
  uint32_t crop_height;
  /**
   * Luma bit depth (8 or 10).
   */
  uint32_t bit_depth;
  /**
   * ISO/IEC 23091-2 colour primaries.
   */
  uint32_t color_primaries;
  /**
   * ISO/IEC 23091-2 transfer characteristics.
   */
  uint32_t transfer;
  /**
   * ISO/IEC 23091-2 matrix coefficients.
   */
  uint32_t matrix;
  /**
   * Non-zero when full range.
   */
  uint32_t full_range;
  /**
   * Non-zero for keyframes.
   */
  uint32_t keyframe;
};

/**
 * Coded HDR static metadata returned in [`NvC2Output`].
 */
struct NvC2HdrMetadata {
  /**
   * Non-zero when mastering display fields are valid.
   */
  uint32_t has_mastering_display;
  /**
   * Coded display primary X coordinates.
   */
  uint16_t display_primaries_x[3];
  /**
   * Coded display primary Y coordinates.
   */
  uint16_t display_primaries_y[3];
  /**
   * Coded white point X coordinate.
   */
  uint16_t white_point_x;
  /**
   * Coded white point Y coordinate.
   */
  uint16_t white_point_y;
  /**
   * Coded maximum luminance.
   */
  uint32_t max_luminance;
  /**
   * Coded minimum luminance.
   */
  uint32_t min_luminance;
  /**
   * Non-zero when content light level fields are valid.
   */
  uint32_t has_content_light_level;
  /**
   * Maximum content light level in cd/m^2.
   */
  uint32_t max_content_light_level;
  /**
   * Maximum frame-average light level in cd/m^2.
   */
  uint32_t max_pic_average_light_level;
};

/**
 * One completed output unit returned by `nv_c2_decoder_{queue,drain,flush}`.
 */
struct NvC2Output {
  /**
   * Input unit frame index.
   */
  uint64_t index;
  /**
   * True when no picture was produced for this unit.
   */
  bool empty;
  /**
   * True when the input unit failed bitstream decoding.
   */
  bool corrupt;
  /**
   * True for the end-of-stream marker output.
   */
  bool eos;
  /**
   * True on the first picture with a new display crop size.
   */
  bool size_changed;
  /**
   * Destination buffer (valid when `!empty`).
   */
  struct NvC2OutputBuffer buffer;
  /**
   * Copy-out `sync_file` release fence owned by the receiver (`-1` if none).
   */
  int release_fence;
  /**
   * Decoded picture metadata (valid when `!empty`).
   */
  struct NvC2Picture picture;
  /**
   * Coded HDR static metadata (valid when `!empty`).
   */
  struct NvC2HdrMetadata hdr;
};

/**
 * Supported `C2Config::profile_t` and `C2Config::level_t` lists for one codec.
 */
struct NvC2ProfileLevelList {
  /**
   * Supported `C2Config::profile_t` values (`0..profile_count`).
   */
  uint32_t profiles[8];
  /**
   * Number of valid entries in `profiles`.
   */
  size_t profile_count;
  /**
   * Supported `C2Config::level_t` values (`0..level_count`).
   */
  uint32_t levels[32];
  /**
   * Number of valid entries in `levels`.
   */
  size_t level_count;
  /**
   * Default `C2Config::profile_t`.
   */
  uint32_t default_profile;
  /**
   * Default `C2Config::level_t`.
   */
  uint32_t default_level;
};

/**
 * Supported HAL pixel formats for one codec.
 */
struct NvC2PixelFormatList {
  /**
   * Supported `HAL_PIXEL_FORMAT_*` values (`0..count`).
   */
  uint32_t formats[4];
  /**
   * Number of valid entries in `formats`.
   */
  size_t count;
};

/**
 * Codec2 color aspects (`C2Color::{range,primaries,transfer,matrix}_t`).
 */
struct NvC2ColorAspects {
  /**
   * `C2Color::range_t`.
   */
  uint32_t range;
  /**
   * `C2Color::primaries_t`.
   */
  uint32_t primaries;
  /**
   * `C2Color::transfer_t`.
   */
  uint32_t transfer;
  /**
   * `C2Color::matrix_t`.
   */
  uint32_t matrix;
};

/**
 * HDR static metadata in Codec2 units (`C2HdrStaticMetadataStruct`).
 */
struct NvC2HdrStatic {
  /**
   * True when either mastering display or content light levels were declared.
   */
  bool present;
  /**
   * Red primary `(x, y)`.
   */
  float red[2];
  /**
   * Green primary `(x, y)`.
   */
  float green[2];
  /**
   * Blue primary `(x, y)`.
   */
  float blue[2];
  /**
   * White point `(x, y)`.
   */
  float white[2];
  /**
   * Maximum display mastering luminance in cd/m^2.
   */
  float max_luminance;
  /**
   * Minimum display mastering luminance in cd/m^2.
   */
  float min_luminance;
  /**
   * Maximum content light level in cd/m^2.
   */
  float max_cll;
  /**
   * Maximum frame-average light level in cd/m^2.
   */
  float max_fall;
};

/**
 * Parameters for `C2BlockPool::fetchGraphicBlock`.
 */
struct NvC2BlockFetchParams {
  /**
   * Aligned block width in pixels.
   */
  uint32_t block_width;
  /**
   * Even-aligned block height in pixels.
   */
  uint32_t block_height;
  /**
   * Android `HAL_PIXEL_FORMAT_*` value.
   */
  uint32_t hal_format;
  /**
   * True when `C2MemoryUsage::CPU_READ` must be requested.
   */
  bool cpu_read;
  /**
   * True when the fetched block is Android YV12 written as `NV_VIDEO_FORMAT_YUV420P`.
   */
  bool is_yv12;
};

/**
 * Fields extracted from `cros_gralloc_handle` for layout validation.
 */
struct NvC2GrallocHandle {
  /**
   * `cros_gralloc_handle::magic`.
   */
  uint32_t magic;
  /**
   * `native_handle_t::numFds`.
   */
  uint32_t num_fds;
  /**
   * `cros_gralloc_handle::num_planes`.
   */
  uint32_t num_planes;
  /**
   * Buffer width in pixels.
   */
  uint32_t width;
  /**
   * Buffer height in pixels.
   */
  uint32_t height;
  /**
   * Plane 0 and plane 1 dma-buf fds.
   */
  int fds[2];
  /**
   * Plane 0 and plane 1 byte strides.
   */
  uint32_t strides[2];
  /**
   * Plane 0 and plane 1 byte offsets.
   */
  uint32_t offsets[2];
  /**
   * DRM format modifier.
   */
  uint64_t format_modifier;
  /**
   * Total allocated byte size.
   */
  uint64_t total_size;
};

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/**
 * Return the Rust-side sizes of every exported `#[repr(C)]` struct for C ABI tests.
 */
struct NvC2AbiSizes nv_c2_abi_sizes(void);

/**
 * Open the GPU device, verify ABI version, and query every supported codec.
 *
 * Ownership: on `NVC2_STORE_OK` (0) or `NVC2_STORE_NO_NVDEC` (3), `*out_store` receives a
 * heap-allocated handle that the caller must release once with [`nv_c2_store_close`]. On
 * `NVC2_STORE_ERROR` (-1), `*out_store` is set to null and `err_buf` receives a NUL-terminated
 * diagnostic message.
 *
 * # Safety
 * `out_store` must be a valid writable pointer; if `out_info` is non-null it must be writable;
 * if `err_buf` is non-null it must be writable for `err_cap` bytes.
 */
int nv_c2_store_open(NvC2Store **out_store,
                     struct NvC2StoreInfo *out_info,
                     char *err_buf,
                     size_t err_cap);

/**
 * Destroy an [`NvC2Store`] returned by [`nv_c2_store_open`] (no-op on null).
 *
 * Ownership: consumes `store`. All decoders created from `store`'s device must be destroyed first.
 *
 * # Safety
 * `store` must be null or a pointer previously returned by [`nv_c2_store_open`] and not yet freed.
 */
void nv_c2_store_close(NvC2Store *store);

/**
 * Return the underlying `NvVideoDevice*` owned by `store` (borrows `store`'s lifetime).
 *
 * # Safety
 * `store` must be null or a live pointer returned by [`nv_c2_store_open`].
 */
NvVideoDevice *nv_c2_store_device(const NvC2Store *store);

/**
 * Return the number of supported codecs advertised by `store`.
 *
 * # Safety
 * `store` must be null or a live pointer returned by [`nv_c2_store_open`].
 */
size_t nv_c2_store_count(const NvC2Store *store);

/**
 * Copy the `index`-th supported codec entry into `*out`, returning `true` when in bounds.
 *
 * # Safety
 * `store` must be null or live; `out` must be null or writable.
 */
bool nv_c2_store_entry(const NvC2Store *store, size_t index, struct NvC2CodecEntry *out);

/**
 * Look up a supported codec entry by component `name` (`c2.nvprolapse.<x>.decoder`).
 *
 * # Safety
 * `store` must be null or live; `name` must be null or a NUL-terminated C string; `out` must be
 * null or writable.
 */
bool nv_c2_store_find(const NvC2Store *store, const char *name, struct NvC2CodecEntry *out);

/**
 * Read `xml_path` and verify it against the live GPU caps in `store`.
 *
 * Returns `NVC2_STARTUP_START` (0), `NVC2_STARTUP_EXIT_NO_NVDEC` (1), or `NVC2_STARTUP_FAIL` (-1).
 * On `EXIT_NO_NVDEC` or `FAIL`, writes the NUL-terminated diagnostic message into `msg_buf`.
 *
 * # Safety
 * `store` must be null or live; `xml_path` must be a valid NUL-terminated C string; if `msg_buf`
 * is non-null it must be writable for `msg_cap` bytes.
 */
int nv_c2_store_verify_xml_file(const NvC2Store *store,
                                const char *xml_path,
                                char *msg_buf,
                                size_t msg_cap);

/**
 * Create a stateful decoder handle on `dev` with configuration `cfg`.
 *
 * Ownership: on success returns a non-null [`NvC2Decoder`] handle that the caller must destroy
 * once with [`nv_c2_decoder_destroy`]; `dev` must outlive the decoder. On failure returns null,
 * writes the diagnostic text to `err_buf`, and (when `out_c2_status` is non-null) writes the
 * corresponding `c2_status_t`.
 *
 * # Safety
 * `dev` must be a live `NvVideoDevice*` that outlives the returned decoder; `cfg` must be a valid
 * readable pointer; if `cfg->codec_config_len > 0`, `cfg->codec_config` must point to that many
 * readable bytes; `out_c2_status` (if non-null) must be writable; `err_buf` (if non-null) must be
 * writable for `err_cap` bytes.
 */
NvC2Decoder *nv_c2_decoder_create(NvVideoDevice *dev,
                                  const struct NvC2DecoderConfig *cfg,
                                  int32_t *out_c2_status,
                                  char *err_buf,
                                  size_t err_cap);

/**
 * Destroy an [`NvC2Decoder`] handle returned by [`nv_c2_decoder_create`] (no-op on null).
 *
 * # Safety
 * `decoder` must be null or a pointer previously returned by [`nv_c2_decoder_create`] and not
 * yet freed.
 */
void nv_c2_decoder_destroy(NvC2Decoder *decoder);

/**
 * Submit one input unit to `decoder` and expose any emitted outputs via `*out_ptr` / `*out_len`.
 *
 * Lifetime: `*out_ptr` borrows internal preallocated storage owned by `decoder` and remains valid
 * until the next `nv_c2_decoder_{queue,drain,flush,destroy}` call on this decoder.
 *
 * # Safety
 * `decoder` must be live (single-threaded); `pool`, `out_ptr`, and `out_len` must be valid
 * pointers; if `len > 0`, `data` must point to `len` readable bytes.
 */
int nv_c2_decoder_queue(NvC2Decoder *decoder,
                        const uint8_t *data,
                        size_t len,
                        uint64_t index,
                        bool eos,
                        bool codec_config,
                        const struct NvC2PoolCallbacks *pool,
                        const struct NvC2Output **out_ptr,
                        size_t *out_len);

/**
 * Drain ready display-order pictures from `decoder` into buffers supplied by `pool`.
 *
 * Lifetime: `*out_ptr` borrows internal storage of `decoder` until the next decoder call.
 *
 * # Safety
 * `decoder` must be live (single-threaded); `pool`, `out_ptr`, and `out_len` must be valid.
 */
int nv_c2_decoder_drain(NvC2Decoder *decoder,
                        const struct NvC2PoolCallbacks *pool,
                        const struct NvC2Output **out_ptr,
                        size_t *out_len);

/**
 * Flush pending units and reset reference state on `decoder`.
 *
 * Lifetime: `*out_ptr` borrows internal storage of `decoder` until the next decoder call.
 *
 * # Safety
 * `decoder` must be live (single-threaded); `out_ptr` and `out_len` must be valid.
 */
int nv_c2_decoder_flush(NvC2Decoder *decoder, const struct NvC2Output **out_ptr, size_t *out_len);

/**
 * Return the NUL-terminated error message for `decoder` (borrowed until the next decoder call).
 *
 * # Safety
 * `decoder` must be null or a live `NvC2Decoder*`.
 */
const char *nv_c2_decoder_last_error(const NvC2Decoder *decoder);

/**
 * Return the `c2_status_t` corresponding to `decoder`'s terminal error (`NVC2_C2_OK` if healthy).
 *
 * # Safety
 * `decoder` must be null or a live `NvC2Decoder*`.
 */
int32_t nv_c2_decoder_fatal_c2_status(const NvC2Decoder *decoder);

/**
 * Compute supported `C2Config::profile_t` and `C2Config::level_t` lists for `caps`.
 *
 * # Safety
 * `caps` and `out` must be valid non-null pointers.
 */
bool nv_c2_profiles_and_levels(const struct NvC2Caps *caps, struct NvC2ProfileLevelList *out);

/**
 * Compute supported HAL pixel formats for `caps`.
 *
 * # Safety
 * `caps` and `out` must be valid non-null pointers.
 */
bool nv_c2_pixel_formats(const struct NvC2Caps *caps, struct NvC2PixelFormatList *out);

/**
 * Compute `C2StreamMaxBufferSizeInfo::input` from configured max picture dimensions.
 */
uint32_t nv_c2_max_input_size(uint32_t max_width, uint32_t max_height);

/**
 * Compute expected luma bit depth from configured profile and pixel format.
 */
uint32_t nv_c2_bit_depth_hint(uint32_t profile, uint32_t pixel_format);

/**
 * Compute initial session max dimensions (minimum 16x16).
 *
 * # Safety
 * `out_width` and `out_height` must be valid non-null writable pointers.
 */
bool nv_c2_initial_max_size(uint32_t max_width,
                            uint32_t max_height,
                            uint32_t size_width,
                            uint32_t size_height,
                            uint32_t *out_width,
                            uint32_t *out_height);

/**
 * Map ISO/IEC 23091-2 picture colour code points into `C2Color` values.
 */
struct NvC2ColorAspects nv_c2_map_color_aspects(uint32_t full_range,
                                                uint32_t primaries,
                                                uint32_t transfer,
                                                uint32_t matrix);

/**
 * Clamp user-supplied default color aspects into `*_OTHER` ceilings.
 */
struct NvC2ColorAspects nv_c2_clamp_color_aspects(struct NvC2ColorAspects aspects);

/**
 * Convert coded HDR static metadata into Codec2 units (`C2HdrStaticMetadataStruct`).
 *
 * # Safety
 * `meta` must be null or a valid readable pointer.
 */
struct NvC2HdrStatic nv_c2_hdr_static(uint32_t codec, const struct NvC2HdrMetadata *meta);

/**
 * Compare two [`NvC2HdrStatic`] values field-by-field (exact IEEE-754 bit equality).
 *
 * # Safety
 * `a` and `b` must be null or valid readable pointers.
 */
bool nv_c2_hdr_static_equal(const struct NvC2HdrStatic *a, const struct NvC2HdrStatic *b);

/**
 * Compute `fetchGraphicBlock` arguments for a decoded picture.
 *
 * # Safety
 * `out` must be a valid non-null writable pointer.
 */
bool nv_c2_fetch_block_params(uint32_t width,
                              uint32_t height,
                              uint32_t nv_format,
                              bool is_cpu_client,
                              struct NvC2BlockFetchParams *out);

/**
 * Validate a minigbm `cros_gralloc_handle` and fill `*out_target`.
 *
 * On failure returns `false` and writes the diagnostic message into `err_buf`.
 *
 * # Safety
 * `handle` and `out_target` must be valid pointers; if `err_buf` is non-null it must be writable
 * for `err_cap` bytes.
 */
bool nv_c2_validate_gralloc_target(const struct NvC2GrallocHandle *handle,
                                   uint32_t nv_format,
                                   bool is_yv12,
                                   struct NvC2Target *out_target,
                                   char *err_buf,
                                   size_t err_cap);

/**
 * Evaluate `persist.waydroid.nvidia_video_decode` (`prop_value`) and report state transitions.
 *
 * Returns `true` when hardware decoding is routed to `c2.nvprolapse.*`. When the property value
 * changed since the previous call, writes the diagnostic message to `log_buf` and sets
 * `*out_log_level` to `NVC2_ROUTE_LOG_INFO` or `NVC2_ROUTE_LOG_ERROR` (otherwise `NONE`).
 *
 * # Safety
 * `prop_value` must be null or a valid NUL-terminated C string; if `log_buf` is non-null it must
 * be writable for `log_cap` bytes; if `out_log_level` is non-null it must be writable.
 */
bool nv_c2_route_check(const char *prop_value, char *log_buf, size_t log_cap, int *out_log_level);

/**
 * Wait on a `sync_file` release fence fd within `timeout_ms` and unconditionally close `fd`.
 *
 * Returns `0` when `fd < 0` or the fence signalled, `-1` on timeout or poll error.
 */
int nv_c2_wait_fence(int fd, int timeout_ms);

/**
 * Map a `C2BlockPool::fetchGraphicBlock` error status to a pool callback errno (`-EAGAIN`,
 * `-ENOMEM`, or `-EIO`).
 */
int nv_c2_pool_errno_for_c2_status(int32_t status);

/**
 * Map a `GetCodec2BlockPool` or component-level `c2_status_t` failure into the fatal status
 * reported by `Listener::onError_nb`.
 */
int32_t nv_c2_fatal_status_for_c2_error(int32_t status);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  /* NV_C2_CORE_H */
