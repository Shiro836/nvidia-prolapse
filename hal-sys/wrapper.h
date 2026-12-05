/* SPDX-License-Identifier: MIT */
/* Interfaces bound by hal/gen-hal-bindings.py for hal-sys. */

#define _GNU_SOURCE
#define VK_NO_PROTOTYPES
#define VK_USE_PLATFORM_ANDROID_KHR

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#ifdef __ANDROID__
#include <android/hardware_buffer.h>
#include <android/log.h>
#include <drm/drm_fourcc.h>
#include <sys/system_properties.h>
#else
#include <android/hardware_buffer.h>
#include <drm_fourcc.h>
#endif

#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>

#include <hardware/hardware.h>
#include <hardware/hwvulkan.h>
#include <hardware/gralloc_usage.h>
#include <vulkan/vk_android_native_buffer.h>
#include <cros_gralloc_handle.h>
#include "nvhal_ahb.h"

/* Macros whose expansions use casts or multi-token expressions bindgen does not fold directly. */
enum hal_sys_consts_u32 {
    HAL_SYS_HARDWARE_MODULE_TAG = HARDWARE_MODULE_TAG,
    HAL_SYS_HARDWARE_DEVICE_TAG = HARDWARE_DEVICE_TAG,
    HAL_SYS_HARDWARE_HAL_API_VERSION = HARDWARE_HAL_API_VERSION,
    HAL_SYS_HWVULKAN_MODULE_API_VERSION_0_1 = HWVULKAN_MODULE_API_VERSION_0_1,
    HAL_SYS_HWVULKAN_DEVICE_API_VERSION_0_1 = HWVULKAN_DEVICE_API_VERSION_0_1,
    HAL_SYS_HWVULKAN_DISPATCH_MAGIC = HWVULKAN_DISPATCH_MAGIC,
    HAL_SYS_VK_API_VERSION_1_0 = VK_API_VERSION_1_0,
    HAL_SYS_VK_API_VERSION_1_1 = VK_API_VERSION_1_1,
    HAL_SYS_VK_API_VERSION_1_2 = VK_API_VERSION_1_2,
    HAL_SYS_VK_API_VERSION_1_3 = VK_API_VERSION_1_3,
    HAL_SYS_VK_API_VERSION_1_4 = VK_API_VERSION_1_4,
    HAL_SYS_VK_QUEUE_FAMILY_IGNORED = VK_QUEUE_FAMILY_IGNORED,
    HAL_SYS_VK_QUEUE_FAMILY_EXTERNAL = VK_QUEUE_FAMILY_EXTERNAL,
    HAL_SYS_VK_QUEUE_FAMILY_FOREIGN_EXT = VK_QUEUE_FAMILY_FOREIGN_EXT,
    HAL_SYS_VK_REMAINING_MIP_LEVELS = VK_REMAINING_MIP_LEVELS,
    HAL_SYS_VK_REMAINING_ARRAY_LAYERS = VK_REMAINING_ARRAY_LAYERS,
    HAL_SYS_VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID = VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID,
    HAL_SYS_VK_STRUCTURE_TYPE_SWAPCHAIN_IMAGE_CREATE_INFO_ANDROID = VK_STRUCTURE_TYPE_SWAPCHAIN_IMAGE_CREATE_INFO_ANDROID,
    HAL_SYS_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENTATION_PROPERTIES_ANDROID = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENTATION_PROPERTIES_ANDROID,
    HAL_SYS_CROS_GRALLOC_HANDLE_NUM_INTS_TOTAL = CROS_GRALLOC_HANDLE_NUM_INTS_TOTAL,
    HAL_SYS_NATIVE_HANDLE_T_SIZE = sizeof(native_handle_t),
    HAL_SYS_VK_HEADER_VERSION = VK_HEADER_VERSION,
    HAL_SYS_VK_USE_64_BIT_PTR_DEFINES = VK_USE_64_BIT_PTR_DEFINES,
};

enum hal_sys_drm_formats {
    HAL_SYS_DRM_FORMAT_R8 = DRM_FORMAT_R8,
    HAL_SYS_DRM_FORMAT_RGB565 = DRM_FORMAT_RGB565,
    HAL_SYS_DRM_FORMAT_XRGB8888 = DRM_FORMAT_XRGB8888,
    HAL_SYS_DRM_FORMAT_ARGB8888 = DRM_FORMAT_ARGB8888,
    HAL_SYS_DRM_FORMAT_XBGR8888 = DRM_FORMAT_XBGR8888,
    HAL_SYS_DRM_FORMAT_ABGR8888 = DRM_FORMAT_ABGR8888,
    HAL_SYS_DRM_FORMAT_ABGR2101010 = DRM_FORMAT_ABGR2101010,
    HAL_SYS_DRM_FORMAT_XBGR2101010 = DRM_FORMAT_XBGR2101010,
    HAL_SYS_DRM_FORMAT_ABGR16161616F = DRM_FORMAT_ABGR16161616F,
    HAL_SYS_DRM_FORMAT_XBGR16161616F = DRM_FORMAT_XBGR16161616F,
    HAL_SYS_DRM_FORMAT_NV12 = DRM_FORMAT_NV12,
    HAL_SYS_DRM_FORMAT_P010 = DRM_FORMAT_P010,
};

static const uint64_t HAL_SYS_DRM_FORMAT_MOD_LINEAR = DRM_FORMAT_MOD_LINEAR;
static const uint64_t HAL_SYS_DRM_FORMAT_MOD_INVALID = DRM_FORMAT_MOD_INVALID;

static const uint64_t HAL_SYS_GRALLOC1_CONSUMER_USAGE_GPU_TEXTURE = GRALLOC1_CONSUMER_USAGE_GPU_TEXTURE;
static const uint64_t HAL_SYS_GRALLOC1_CONSUMER_USAGE_HWCOMPOSER = GRALLOC1_CONSUMER_USAGE_HWCOMPOSER;
static const uint64_t HAL_SYS_GRALLOC1_PRODUCER_USAGE_GPU_RENDER_TARGET = GRALLOC1_PRODUCER_USAGE_GPU_RENDER_TARGET;
static const uint64_t HAL_SYS_GRALLOC1_PRODUCER_USAGE_PROTECTED = GRALLOC1_PRODUCER_USAGE_PROTECTED;

/* Layout assertions pinned on every shipped target (LP64 and LP32). */
#ifdef __LP64__
_Static_assert(sizeof(hwvulkan_module_t) == 248, "hwvulkan_module_t must be 248 B on LP64");
_Static_assert(VK_USE_64_BIT_PTR_DEFINES == 1, "LP64 targets use pointer-typed non-dispatchable handles");
#else
_Static_assert(sizeof(hwvulkan_module_t) == 128, "hwvulkan_module_t must be 128 B on LP32");
_Static_assert(VK_USE_64_BIT_PTR_DEFINES == 0, "LP32 targets use uint64_t non-dispatchable handles");
#endif
_Static_assert(sizeof(AHardwareBuffer_Desc) == 40, "AHardwareBuffer_Desc must be 40 B");
_Static_assert(sizeof(struct cros_gralloc_handle) == 152, "cros_gralloc_handle must be 152 B");
_Static_assert(VK_WHOLE_SIZE == UINT64_MAX, "VK_WHOLE_SIZE must equal u64::MAX");
#ifndef __ANDROID__
_Static_assert(RTLD_DEFAULT == (void *)0, "glibc RTLD_DEFAULT must be NULL");
#endif
