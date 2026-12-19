/* SPDX-License-Identifier: MIT */
#ifndef NV_FRAMEGEN_H
#define NV_FRAMEGEN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NV_FRAMEGEN_ABI_VERSION 1u

typedef enum nv_fg_mode_t {
    NV_FG_MODE_OFF           = 0,
    NV_FG_MODE_AUTO          = 1,
    NV_FG_MODE_SMOOTH_MOTION = 2,
    NV_FG_MODE_OPTICAL_FLOW  = 3,
    NV_FG_MODE_3X            = 4,
    NV_FG_MODE_4X            = 5,
} nv_fg_mode_t;

typedef enum nv_fg_upscale_t {
    NV_FG_UPSCALE_OFF   = 0,
    NV_FG_UPSCALE_SGSR1 = 1,
} nv_fg_upscale_t;

typedef enum nv_fg_hud_t {
    NV_FG_HUD_OFF      = 0,
    NV_FG_HUD_COMPACT  = 1,
    NV_FG_HUD_DETAILED = 2,
} nv_fg_hud_t;

#define NV_FG_ACTION_PASSTHROUGH    0u
#define NV_FG_ACTION_PROCESSED_ONLY 1u
#define NV_FG_ACTION_INTERPOLATED   2u

#define NV_FG_BYPASS_NONE       0u
#define NV_FG_BYPASS_OFF        1u
#define NV_FG_BYPASS_UI_APP     2u
#define NV_FG_BYPASS_HIGH_FPS   3u
#define NV_FG_BYPASS_SCENE_CUT  4u
#define NV_FG_BYPASS_WARMUP     5u
#define NV_FG_BYPASS_STATIC     6u

#define NV_FG_BACKEND_NONE          0u
#define NV_FG_BACKEND_SMOOTH_MOTION 1u
#define NV_FG_BACKEND_OPTICAL_FLOW  2u

#define NV_FG_FLAG_IS_UI_APP    (1u << 0)

typedef struct nv_fg_config_t {
    uint32_t mode;
    uint32_t upscale;
    uint32_t hud;
    float    sharpness;
    float    display_hz;
    uint32_t auto_bypass_pct;
} nv_fg_config_t;

typedef struct nv_fg_dmabuf_t {
    uint64_t buffer_id;
    int32_t  prime_fd;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t offset;
    uint32_t drm_format;
    uint64_t modifier;
} nv_fg_dmabuf_t;

typedef struct nv_fg_frame_result_t {
    int32_t  status;
    uint32_t action;
    uint32_t gen_count;
    uint32_t gen_slots[3];
    int32_t  gen_fences[3];
    uint64_t gen_delays_ns[3];
    uint32_t real_slot;
    int32_t  real_fence;
    uint64_t real_delay_ns;
    uint32_t bypass_reason;
} nv_fg_frame_result_t;

typedef struct nv_fg_stats_t {
    float    real_fps;
    float    presented_fps;
    float    flow_gpu_us;
    float    upscale_gpu_us;
    uint32_t active_multiplier;
    uint32_t active_backend;
    uint32_t bypass_reason;
    uint64_t real_frames;
    uint64_t generated_frames;
    uint64_t scene_cuts;
} nv_fg_stats_t;

typedef struct nv_fg_ctx nv_fg_ctx_t;

/* Returns NV_FRAMEGEN_ABI_VERSION. Thread-safe. */
uint32_t nv_fg_abi_version(void);

/* Creates a new framegen context. Caller owns the handle and frees it with nv_fg_destroy.
 * Returns NULL on invalid config or initialization failure. */
nv_fg_ctx_t *nv_fg_create(const nv_fg_config_t *config);

/* Destroys a context created by nv_fg_create. NULL is a no-op. */
void nv_fg_destroy(nv_fg_ctx_t *ctx);

/* Updates runtime configuration. Returns 0 on success or negative errno. */
int32_t nv_fg_set_config(nv_fg_ctx_t *ctx, const nv_fg_config_t *config);

/* Displays a transient in-window toast message (UTF-8 NUL-terminated).
 * If duration_ms == 0, defaults to 2500 ms. Returns 0 or negative errno. */
int32_t nv_fg_show_toast(nv_fg_ctx_t *ctx, const char *text, uint32_t duration_ms);

/* Registers the caller-owned output dma-buf ring (fetches dup'd O_CLOEXEC fds internally).
 * Replaces any previous ring and resets history. Returns 0 or negative errno. */
int32_t nv_fg_register_output_ring(
    nv_fg_ctx_t *ctx,
    const nv_fg_dmabuf_t *slots,
    uint32_t slot_count);

/* Evicts a cached input dma-buf by buffer_id. Returns 0 or negative errno. */
int32_t nv_fg_evict_input(nv_fg_ctx_t *ctx, uint64_t buffer_id);

/* Resets temporal optical-flow / Smooth Motion history. Returns 0 or negative errno. */
int32_t nv_fg_reset_history(nv_fg_ctx_t *ctx);

/* Processes one incoming frame.
 * Ownership:
 *   - input->prime_fd is borrowed (dup'd internally with O_CLOEXEC if cached).
 *   - acquire_fence_fd is borrowed (dup'd internally with O_CLOEXEC if >= 0).
 *   - Caller owns returned out->gen_fences[i] (>= 0) and out->real_fence (>= 0) and must close them.
 * Returns 0 on success (with out->status == 0) or negative errno. */
int32_t nv_fg_process_frame(
    nv_fg_ctx_t *ctx,
    const nv_fg_dmabuf_t *input,
    int32_t acquire_fence_fd,
    uint64_t present_time_ns,
    uint32_t flags,
    nv_fg_frame_result_t *out);

/* Copies live performance and backend statistics into *out. Returns 0 or negative errno. */
int32_t nv_fg_get_stats(nv_fg_ctx_t *ctx, nv_fg_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* NV_FRAMEGEN_H */
