/* SPDX-License-Identifier: MIT */
/* Interfaces bound by tests/vulkan/gen-vk-test-bindings.py for vk-test-sys. */

#define _GNU_SOURCE
#define VK_NO_PROTOTYPES
#define VK_USE_PLATFORM_ANDROID_KHR

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <linux/sync_file.h>

#ifdef __ANDROID__
#include <android/hardware_buffer.h>
#include <drm/drm_fourcc.h>
#include <media/NdkMediaCodec.h>
#include <media/NdkMediaExtractor.h>
#include <media/NdkMediaFormat.h>
#else
#include <android/hardware_buffer.h>
#include <drm_fourcc.h>
#define EGL_EGL_PROTOTYPES 0
#define EGL_EGLEXT_PROTOTYPES 0
#include <EGL/egl.h>
#include <EGL/eglext.h>
#define GL_GLEXT_PROTOTYPES 0
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>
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
enum vk_test_sys_consts_u32 {
    VK_TEST_SYS_HWVULKAN_DISPATCH_MAGIC = HWVULKAN_DISPATCH_MAGIC,
    VK_TEST_SYS_VK_API_VERSION_1_0 = VK_API_VERSION_1_0,
    VK_TEST_SYS_VK_API_VERSION_1_1 = VK_API_VERSION_1_1,
    VK_TEST_SYS_VK_API_VERSION_1_2 = VK_API_VERSION_1_2,
    VK_TEST_SYS_VK_API_VERSION_1_3 = VK_API_VERSION_1_3,
    VK_TEST_SYS_VK_API_VERSION_1_4 = VK_API_VERSION_1_4,
    VK_TEST_SYS_VK_QUEUE_FAMILY_IGNORED = VK_QUEUE_FAMILY_IGNORED,
    VK_TEST_SYS_VK_QUEUE_FAMILY_EXTERNAL = VK_QUEUE_FAMILY_EXTERNAL,
    VK_TEST_SYS_VK_QUEUE_FAMILY_FOREIGN_EXT = VK_QUEUE_FAMILY_FOREIGN_EXT,
    VK_TEST_SYS_VK_REMAINING_MIP_LEVELS = VK_REMAINING_MIP_LEVELS,
    VK_TEST_SYS_VK_REMAINING_ARRAY_LAYERS = VK_REMAINING_ARRAY_LAYERS,
    VK_TEST_SYS_VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID = VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID,
    VK_TEST_SYS_VK_STRUCTURE_TYPE_SWAPCHAIN_IMAGE_CREATE_INFO_ANDROID = VK_STRUCTURE_TYPE_SWAPCHAIN_IMAGE_CREATE_INFO_ANDROID,
    VK_TEST_SYS_VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENTATION_PROPERTIES_ANDROID = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENTATION_PROPERTIES_ANDROID,
    VK_TEST_SYS_CROS_GRALLOC_HANDLE_NUM_INTS_TOTAL = CROS_GRALLOC_HANDLE_NUM_INTS_TOTAL,
    VK_TEST_SYS_NATIVE_HANDLE_T_SIZE = sizeof(native_handle_t),
    VK_TEST_SYS_SYNC_IOC_FILE_INFO = SYNC_IOC_FILE_INFO,
    VK_TEST_SYS_DMA_HEAP_IOCTL_ALLOC = DMA_HEAP_IOCTL_ALLOC,
    VK_TEST_SYS_DMA_BUF_IOCTL_SYNC = DMA_BUF_IOCTL_SYNC,
};

enum vk_test_sys_drm_formats {
    VK_TEST_SYS_DRM_FORMAT_R8 = DRM_FORMAT_R8,
    VK_TEST_SYS_DRM_FORMAT_GR88 = DRM_FORMAT_GR88,
    VK_TEST_SYS_DRM_FORMAT_RGB565 = DRM_FORMAT_RGB565,
    VK_TEST_SYS_DRM_FORMAT_BGR888 = DRM_FORMAT_BGR888,
    VK_TEST_SYS_DRM_FORMAT_XRGB8888 = DRM_FORMAT_XRGB8888,
    VK_TEST_SYS_DRM_FORMAT_ARGB8888 = DRM_FORMAT_ARGB8888,
    VK_TEST_SYS_DRM_FORMAT_XBGR8888 = DRM_FORMAT_XBGR8888,
    VK_TEST_SYS_DRM_FORMAT_ABGR8888 = DRM_FORMAT_ABGR8888,
    VK_TEST_SYS_DRM_FORMAT_ARGB2101010 = DRM_FORMAT_ARGB2101010,
    VK_TEST_SYS_DRM_FORMAT_ABGR2101010 = DRM_FORMAT_ABGR2101010,
    VK_TEST_SYS_DRM_FORMAT_XBGR16161616F = DRM_FORMAT_XBGR16161616F,
    VK_TEST_SYS_DRM_FORMAT_ABGR16161616F = DRM_FORMAT_ABGR16161616F,
    VK_TEST_SYS_DRM_FORMAT_NV12 = DRM_FORMAT_NV12,
    VK_TEST_SYS_DRM_FORMAT_YVU420 = DRM_FORMAT_YVU420,
    VK_TEST_SYS_DRM_FORMAT_P010 = DRM_FORMAT_P010,
};

static const uint64_t VK_TEST_SYS_DRM_FORMAT_MOD_LINEAR = DRM_FORMAT_MOD_LINEAR;
static const uint64_t VK_TEST_SYS_DRM_FORMAT_MOD_INVALID = DRM_FORMAT_MOD_INVALID;
static const uint8_t VK_TEST_SYS_DRM_FORMAT_MOD_VENDOR_NVIDIA = DRM_FORMAT_MOD_VENDOR_NVIDIA;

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
