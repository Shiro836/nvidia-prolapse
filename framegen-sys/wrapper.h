/* SPDX-License-Identifier: MIT */
/* Interfaces bound by framegen/gen-framegen-bindings.py for framegen-sys. */

#define _GNU_SOURCE

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#ifdef __ANDROID__
#include <android/log.h>
#include <drm/drm_fourcc.h>
#else
#include <drm_fourcc.h>
#endif

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "nv_framegen.h"

enum framegen_sys_consts_u32 {
    FRAMEGEN_SYS_VK_API_VERSION_1_1 = VK_API_VERSION_1_1,
    FRAMEGEN_SYS_VK_API_VERSION_1_2 = VK_API_VERSION_1_2,
    FRAMEGEN_SYS_VK_API_VERSION_1_3 = VK_API_VERSION_1_3,
    FRAMEGEN_SYS_VK_QUEUE_FAMILY_EXTERNAL = VK_QUEUE_FAMILY_EXTERNAL,
    FRAMEGEN_SYS_VK_QUEUE_FAMILY_IGNORED = VK_QUEUE_FAMILY_IGNORED,
};

enum framegen_sys_drm_formats {
    FRAMEGEN_SYS_DRM_FORMAT_XRGB8888 = DRM_FORMAT_XRGB8888,
    FRAMEGEN_SYS_DRM_FORMAT_ARGB8888 = DRM_FORMAT_ARGB8888,
    FRAMEGEN_SYS_DRM_FORMAT_XBGR8888 = DRM_FORMAT_XBGR8888,
    FRAMEGEN_SYS_DRM_FORMAT_ABGR8888 = DRM_FORMAT_ABGR8888,
};

static const uint64_t FRAMEGEN_SYS_DRM_FORMAT_MOD_LINEAR = DRM_FORMAT_MOD_LINEAR;
static const uint64_t FRAMEGEN_SYS_DRM_FORMAT_MOD_INVALID = DRM_FORMAT_MOD_INVALID;

_Static_assert(VK_WHOLE_SIZE == UINT64_MAX, "VK_WHOLE_SIZE must equal u64::MAX");
