/* SPDX-License-Identifier: MIT */
/* Interfaces bound by gralloc/gen-gralloc-bindings.py for gralloc-sys. */

#define _GNU_SOURCE

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <linux/dma-buf.h>

#ifdef __ANDROID__
#include <android/log.h>
#include <drm/drm_fourcc.h>
#include <sys/system_properties.h>
#else
#include <drm_fourcc.h>
#endif

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>

#include "gbm_mesa_wrapper.h"
#include "gbm_mesa_wrapper_map_flags.h"
#include "gbm_mesa_wrapper_layout.h"
#include "gbm_mesa_wrapper_alloc_flags.h"

/* Macros whose expansions use sizeof or casts that bindgen does not fold directly. */
enum gralloc_sys_consts_u32 {
    GRALLOC_SYS_DMA_BUF_IOCTL_SYNC = DMA_BUF_IOCTL_SYNC,
    GRALLOC_SYS_VK_API_VERSION_1_1 = VK_API_VERSION_1_1,
    GRALLOC_SYS_VK_QUEUE_FAMILY_EXTERNAL = VK_QUEUE_FAMILY_EXTERNAL,
    GRALLOC_SYS_VK_QUEUE_FAMILY_IGNORED = VK_QUEUE_FAMILY_IGNORED,
};

enum gralloc_sys_drm_formats {
    GRALLOC_SYS_DRM_FORMAT_R8 = DRM_FORMAT_R8,
    GRALLOC_SYS_DRM_FORMAT_RGB565 = DRM_FORMAT_RGB565,
    GRALLOC_SYS_DRM_FORMAT_XRGB8888 = DRM_FORMAT_XRGB8888,
    GRALLOC_SYS_DRM_FORMAT_ARGB8888 = DRM_FORMAT_ARGB8888,
    GRALLOC_SYS_DRM_FORMAT_XBGR8888 = DRM_FORMAT_XBGR8888,
    GRALLOC_SYS_DRM_FORMAT_ABGR8888 = DRM_FORMAT_ABGR8888,
    GRALLOC_SYS_DRM_FORMAT_ABGR2101010 = DRM_FORMAT_ABGR2101010,
    GRALLOC_SYS_DRM_FORMAT_ABGR16161616F = DRM_FORMAT_ABGR16161616F,
    GRALLOC_SYS_DRM_FORMAT_NV12 = DRM_FORMAT_NV12,
    GRALLOC_SYS_DRM_FORMAT_P010 = DRM_FORMAT_P010,
};

static const uint64_t GRALLOC_SYS_DRM_FORMAT_MOD_LINEAR = DRM_FORMAT_MOD_LINEAR;
static const uint64_t GRALLOC_SYS_DRM_FORMAT_MOD_INVALID = DRM_FORMAT_MOD_INVALID;

_Static_assert(VK_WHOLE_SIZE == UINT64_MAX, "VK_WHOLE_SIZE must equal u64::MAX");
