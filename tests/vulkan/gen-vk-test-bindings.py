#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate tests/vulkan/vk-test-sys/src/<target>.rs: bindings of Vulkan 1.4, Android HAL/AHB/ANB/MediaCodec,
Linux sync/dma-heap, and host EGL/GLES3 for probe and test crates.

    tests/vulkan/gen-vk-test-bindings.py           write the bindings of every target
    tests/vulkan/gen-vk-test-bindings.py --check   exit 1 when a committed file differs
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRATE = Path(__file__).resolve().parent / "vk-test-sys"
WRAPPER = CRATE / "wrapper.h"
HAL_DIR = ROOT / "hal"
BINDGEN_VERSION = "0.73.2"
RUST_TARGET = "1.99.1"

# Target key -> (output module, clang target, Android triple or None)
TARGETS = {
    "host": ("x86_64_linux_gnu", "x86_64-unknown-linux-gnu", None),
    "host32": ("i686_linux_gnu", "i686-unknown-linux-gnu", None),
    "android": ("x86_64_linux_android", "x86_64-linux-android33", "x86_64-linux-android"),
    "android32": ("i686_linux_android", "i686-linux-android33", "i686-linux-android"),
}

ALLOWLIST_TYPES = [
    # Android HAL / hwvulkan / native_handle / minigbm / AHB
    "hw_module_t",
    "hw_module_methods_t",
    "hw_device_t",
    "hwvulkan_module_t",
    "hwvulkan_device_t",
    "hwvulkan_dispatch_t",
    "native_handle_t",
    "buffer_handle_t",
    "cros_gralloc_handle",
    "AHardwareBuffer",
    "AHardwareBuffer_Desc",
    "AHardwareBuffer_Format",
    "AHardwareBuffer_UsageFlags",
    "nvhal_ahb_fns",
    "VkNativeBufferANDROID",
    "VkNativeBufferUsage2ANDROID",
    "VkSwapchainImageCreateInfoANDROID",
    "VkPhysicalDevicePresentationPropertiesANDROID",
    "VkSwapchainImageUsageFlagBitsANDROID",
    "VkSwapchainImageUsageFlagsANDROID",
    # Linux ioctl / sync / dma-heap / dma-buf
    "sync_file_info",
    "dma_heap_allocation_data",
    "dma_buf_sync",
    "vk_test_sys_consts_u32",
    "vk_test_sys_drm_formats",
    # Vulkan enums / flags / structs
    "VkResult",
    "VkFormat",
    "VkStructureType",
    "VkBool32",
    "VkDeviceSize",
    "VkDeviceAddress",
    "VkFlags",
    "VkFlags64",
    "VkObjectType",
    "VkDescriptorType",
    "VkPipelineBindPoint",
    "VkPipelineStageFlagBits",
    "VkPipelineStageFlagBits2",
    "VkShaderStageFlagBits",
    "VkImageUsageFlagBits",
    "VkImageCreateFlagBits",
    "VkImageLayout",
    "VkImageTiling",
    "VkImageType",
    "VkImageAspectFlagBits",
    "VkImageViewType",
    "VkFormatFeatureFlagBits",
    "VkFormatFeatureFlagBits2",
    "VkMemoryPropertyFlagBits",
    "VkMemoryAllocateFlagBits",
    "VkExternalMemoryHandleTypeFlagBits",
    "VkExternalMemoryFeatureFlagBits",
    "VkExternalFenceHandleTypeFlagBits",
    "VkExternalFenceFeatureFlagBits",
    "VkExternalSemaphoreHandleTypeFlagBits",
    "VkExternalSemaphoreFeatureFlagBits",
    "VkFenceImportFlagBits",
    "VkSemaphoreImportFlagBits",
    "VkQueueFlagBits",
    "VkQueueGlobalPriorityKHR",
    "VkDriverId",
    "VkSampleCountFlagBits",
    "VkSharingMode",
    "VkComponentSwizzle",
    "VkSamplerYcbcrModelConversion",
    "VkSamplerYcbcrRange",
    "VkChromaLocation",
    "VkSamplerAddressMode",
    "VkBufferUsageFlagBits",
    "VkDescriptorPoolCreateFlagBits",
    "VkCommandPoolCreateFlagBits",
    "VkCommandBufferLevel",
    "VkCommandBufferUsageFlagBits",
    "VkSubpassContents",
    "VkAttachmentLoadOp",
    "VkAttachmentStoreOp",
    "VkPrimitiveTopology",
    "VkPolygonMode",
    "VkCullModeFlagBits",
    "VkFrontFace",
    "VkColorComponentFlagBits",
    "VkQueryType",
    "VkQueryResultFlagBits",
    "VkAccessFlagBits",
    "VkAccessFlagBits2",
    "VkFilter",
    "VkSemaphoreType",
    "VkTimeDomainKHR",
    # Vulkan structs
    "VkPhysicalDeviceProperties",
    "VkPhysicalDeviceProperties2",
    "VkPhysicalDeviceDriverProperties",
    "VkPhysicalDeviceDrmPropertiesEXT",
    "VkPhysicalDeviceIDProperties",
    "VkPhysicalDeviceFeatures",
    "VkPhysicalDeviceFeatures2",
    "VkPhysicalDeviceVulkan11Features",
    "VkPhysicalDeviceVulkan12Features",
    "VkPhysicalDeviceTimelineSemaphoreFeatures",
    "VkPhysicalDeviceSynchronization2Features",
    "VkPhysicalDevicePrivateDataFeatures",
    "VkPhysicalDeviceCopyMemoryIndirectFeaturesKHR",
    "VkPhysicalDeviceMemoryProperties",
    "VkQueueFamilyProperties",
    "VkDeviceQueueGlobalPriorityCreateInfoKHR",
    "VkDeviceQueueInfo2",
    "VkExportFenceCreateInfo",
    "VkExportSemaphoreCreateInfo",
    "VkExportMemoryAllocateInfo",
    "VkMemoryDedicatedAllocateInfo",
    "VkMemoryDedicatedRequirements",
    "VkMemoryAllocateFlagsInfo",
    "VkImportMemoryFdInfoKHR",
    "VkMemoryGetFdInfoKHR",
    "VkMemoryFdPropertiesKHR",
    "VkFenceGetFdInfoKHR",
    "VkImportFenceFdInfoKHR",
    "VkSemaphoreGetFdInfoKHR",
    "VkImportSemaphoreFdInfoKHR",
    "VkSemaphoreTypeCreateInfo",
    "VkTimelineSemaphoreSubmitInfo",
    "VkSemaphoreWaitInfo",
    "VkSemaphoreSignalInfo",
    "VkImportAndroidHardwareBufferInfoANDROID",
    "VkMemoryGetAndroidHardwareBufferInfoANDROID",
    "VkExternalMemoryImageCreateInfo",
    "VkExternalMemoryBufferCreateInfo",
    "VkExternalFormatANDROID",
    "VkImageFormatListCreateInfo",
    "VkImageDrmFormatModifierExplicitCreateInfoEXT",
    "VkImageDrmFormatModifierListCreateInfoEXT",
    "VkImageDrmFormatModifierPropertiesEXT",
    "VkImageSwapchainCreateInfoKHR",
    "VkBindImageMemoryInfo",
    "VkBindImageMemorySwapchainInfoKHR",
    "VkDrmFormatModifierPropertiesListEXT",
    "VkDrmFormatModifierPropertiesList2EXT",
    "VkDrmFormatModifierPropertiesEXT",
    "VkDrmFormatModifierProperties2EXT",
    "VkFormatProperties",
    "VkFormatProperties2",
    "VkFormatProperties3",
    "VkPhysicalDeviceExternalImageFormatInfo",
    "VkPhysicalDeviceImageDrmFormatModifierInfoEXT",
    "VkExternalImageFormatProperties",
    "VkImageFormatProperties",
    "VkImageFormatProperties2",
    "VkPhysicalDeviceImageFormatInfo2",
    "VkPhysicalDeviceExternalBufferInfo",
    "VkExternalBufferProperties",
    "VkPhysicalDeviceExternalFenceInfo",
    "VkExternalFenceProperties",
    "VkPhysicalDeviceExternalSemaphoreInfo",
    "VkExternalSemaphoreProperties",
    "VkAndroidHardwareBufferUsageANDROID",
    "VkAndroidHardwareBufferPropertiesANDROID",
    "VkAndroidHardwareBufferFormatPropertiesANDROID",
    "VkAndroidHardwareBufferFormatProperties2ANDROID",
    "VkImageMemoryRequirementsInfo2",
    "VkImagePlaneMemoryRequirementsInfo",
    "VkMemoryRequirements",
    "VkMemoryRequirements2",
    "VkBufferDeviceAddressInfo",
    "VkCopyMemoryIndirectCommandKHR",
    "VkCopyMemoryIndirectInfoKHR",
    "VkCalibratedTimestampInfoKHR",
    "VkPrivateDataSlotCreateInfo",
    "VkEventCreateInfo",
    "VkSamplerCreateInfo",
    "VkSamplerYcbcrConversionCreateInfo",
    "VkSamplerYcbcrConversionInfo",
    "VkRenderPassCreateInfo",
    "VkRenderPassBeginInfo",
    "VkFramebufferCreateInfo",
    "VkGraphicsPipelineCreateInfo",
    "VkComputePipelineCreateInfo",
    "VkBindSparseInfo",
    "VkDependencyInfo",
    "VkImageMemoryBarrier2",
    "VkCopyImageToBufferInfo2",
    "VkBufferImageCopy2",
    "VkClearAttachment",
    "VkClearRect",
    # Vulkan function pointer typedefs
    "PFN_vkVoidFunction",
    "PFN_vk_icdNegotiateLoaderICDInterfaceVersion",
    "PFN_vkGetInstanceProcAddr",
    "PFN_vkGetDeviceProcAddr",
    "PFN_vkCreateInstance",
    "PFN_vkDestroyInstance",
    "PFN_vkEnumerateInstanceExtensionProperties",
    "PFN_vkEnumeratePhysicalDevices",
    "PFN_vkEnumerateDeviceExtensionProperties",
    "PFN_vkCreateDevice",
    "PFN_vkDestroyDevice",
    "PFN_vkGetPhysicalDeviceProperties",
    "PFN_vkGetPhysicalDeviceProperties2",
    "PFN_vkGetPhysicalDeviceMemoryProperties",
    "PFN_vkGetPhysicalDeviceImageFormatProperties",
    "PFN_vkGetPhysicalDeviceImageFormatProperties2",
    "PFN_vkGetPhysicalDeviceFormatProperties",
    "PFN_vkGetPhysicalDeviceFormatProperties2",
    "PFN_vkGetPhysicalDeviceExternalBufferProperties",
    "PFN_vkGetPhysicalDeviceExternalFenceProperties",
    "PFN_vkGetPhysicalDeviceExternalSemaphoreProperties",
    "PFN_vkGetPhysicalDeviceFeatures",
    "PFN_vkGetPhysicalDeviceFeatures2",
    "PFN_vkGetPhysicalDeviceQueueFamilyProperties",
    "PFN_vkGetDeviceQueue",
    "PFN_vkGetDeviceQueue2",
    "PFN_vkCreateCommandPool",
    "PFN_vkDestroyCommandPool",
    "PFN_vkAllocateCommandBuffers",
    "PFN_vkFreeCommandBuffers",
    "PFN_vkResetCommandBuffer",
    "PFN_vkBeginCommandBuffer",
    "PFN_vkEndCommandBuffer",
    "PFN_vkCreateImage",
    "PFN_vkDestroyImage",
    "PFN_vkBindImageMemory",
    "PFN_vkBindImageMemory2",
    "PFN_vkGetImageMemoryRequirements",
    "PFN_vkGetImageMemoryRequirements2",
    "PFN_vkGetImageSubresourceLayout",
    "PFN_vkGetImageDrmFormatModifierPropertiesEXT",
    "PFN_vkCreateImageView",
    "PFN_vkDestroyImageView",
    "PFN_vkAllocateMemory",
    "PFN_vkFreeMemory",
    "PFN_vkMapMemory",
    "PFN_vkUnmapMemory",
    "PFN_vkGetMemoryFdKHR",
    "PFN_vkGetMemoryFdPropertiesKHR",
    "PFN_vkCreateBuffer",
    "PFN_vkDestroyBuffer",
    "PFN_vkGetBufferMemoryRequirements",
    "PFN_vkBindBufferMemory",
    "PFN_vkGetBufferDeviceAddress",
    "PFN_vkCreateFence",
    "PFN_vkDestroyFence",
    "PFN_vkGetFenceStatus",
    "PFN_vkResetFences",
    "PFN_vkWaitForFences",
    "PFN_vkGetFenceFdKHR",
    "PFN_vkImportFenceFdKHR",
    "PFN_vkCreateSemaphore",
    "PFN_vkDestroySemaphore",
    "PFN_vkGetSemaphoreFdKHR",
    "PFN_vkImportSemaphoreFdKHR",
    "PFN_vkSignalSemaphore",
    "PFN_vkWaitSemaphores",
    "PFN_vkCreateEvent",
    "PFN_vkDestroyEvent",
    "PFN_vkCreateSampler",
    "PFN_vkDestroySampler",
    "PFN_vkCreateSamplerYcbcrConversion",
    "PFN_vkDestroySamplerYcbcrConversion",
    "PFN_vkCreateRenderPass",
    "PFN_vkDestroyRenderPass",
    "PFN_vkCreateFramebuffer",
    "PFN_vkDestroyFramebuffer",
    "PFN_vkCreateShaderModule",
    "PFN_vkDestroyShaderModule",
    "PFN_vkCreateDescriptorSetLayout",
    "PFN_vkDestroyDescriptorSetLayout",
    "PFN_vkCreatePipelineLayout",
    "PFN_vkDestroyPipelineLayout",
    "PFN_vkCreateGraphicsPipelines",
    "PFN_vkCreateComputePipelines",
    "PFN_vkDestroyPipeline",
    "PFN_vkCreateDescriptorPool",
    "PFN_vkDestroyDescriptorPool",
    "PFN_vkAllocateDescriptorSets",
    "PFN_vkUpdateDescriptorSets",
    "PFN_vkCreateQueryPool",
    "PFN_vkDestroyQueryPool",
    "PFN_vkGetQueryPoolResults",
    "PFN_vkCreatePrivateDataSlot",
    "PFN_vkDestroyPrivateDataSlot",
    "PFN_vkSetPrivateData",
    "PFN_vkGetPrivateData",
    "PFN_vkGetCalibratedTimestampsKHR",
    "PFN_vkQueueSubmit",
    "PFN_vkQueueBindSparse",
    "PFN_vkQueueWaitIdle",
    "PFN_vkDeviceWaitIdle",
    "PFN_vkCmdPipelineBarrier",
    "PFN_vkCmdPipelineBarrier2",
    "PFN_vkCmdSetEvent",
    "PFN_vkCmdWaitEvents",
    "PFN_vkCmdBeginRenderPass",
    "PFN_vkCmdEndRenderPass",
    "PFN_vkCmdBindPipeline",
    "PFN_vkCmdBindDescriptorSets",
    "PFN_vkCmdPushConstants",
    "PFN_vkCmdDraw",
    "PFN_vkCmdDispatch",
    "PFN_vkCmdClearColorImage",
    "PFN_vkCmdClearAttachments",
    "PFN_vkCmdCopyBuffer",
    "PFN_vkCmdCopyImage",
    "PFN_vkCmdBlitImage",
    "PFN_vkCmdCopyBufferToImage",
    "PFN_vkCmdCopyImageToBuffer",
    "PFN_vkCmdCopyImageToBuffer2",
    "PFN_vkCmdFillBuffer",
    "PFN_vkCmdCopyMemoryIndirectKHR",
    "PFN_vkCmdResetQueryPool",
    "PFN_vkCmdWriteTimestamp",
    "PFN_vkGetSwapchainGrallocUsageANDROID",
    "PFN_vkGetSwapchainGrallocUsage2ANDROID",
    "PFN_vkAcquireImageANDROID",
    "PFN_vkQueueSignalReleaseImageANDROID",
    "PFN_vkGetAndroidHardwareBufferPropertiesANDROID",
    "PFN_vkGetMemoryAndroidHardwareBufferANDROID",
]

HOST_ONLY_TYPES = [
    # EGL / GLES3 (used by gralloc lock-test on host / host32)
    "EGLDisplay",
    "EGLContext",
    "EGLSurface",
    "EGLConfig",
    "EGLint",
    "EGLenum",
    "EGLBoolean",
    "EGLClientBuffer",
    "EGLDeviceEXT",
    "EGLImageKHR",
    "PFNEGLGETPROCADDRESSPROC",
    "PFNEGLINITIALIZEPROC",
    "PFNEGLBINDAPIPROC",
    "PFNEGLCREATECONTEXTPROC",
    "PFNEGLMAKECURRENTPROC",
    "PFNEGLDESTROYCONTEXTPROC",
    "PFNEGLTERMINATEPROC",
    "PFNEGLGETERRORPROC",
    "PFNEGLQUERYDEVICESEXTPROC",
    "PFNEGLQUERYDEVICESTRINGEXTPROC",
    "PFNEGLGETPLATFORMDISPLAYEXTPROC",
    "PFNEGLCREATEIMAGEKHRPROC",
    "PFNEGLDESTROYIMAGEKHRPROC",
    "PFNEGLQUERYDMABUFFORMATSEXTPROC",
    "GLenum",
    "GLuint",
    "GLint",
    "GLsizei",
    "GLfloat",
    "GLubyte",
    "GLchar",
    "GLbitfield",
    "GLeglImageOES",
    "PFNGLCREATESHADERPROC",
    "PFNGLSHADERSOURCEPROC",
    "PFNGLCOMPILESHADERPROC",
    "PFNGLGETSHADERIVPROC",
    "PFNGLGETSHADERINFOLOGPROC",
    "PFNGLCREATEPROGRAMPROC",
    "PFNGLATTACHSHADERPROC",
    "PFNGLLINKPROGRAMPROC",
    "PFNGLGETPROGRAMIVPROC",
    "PFNGLUSEPROGRAMPROC",
    "PFNGLGETUNIFORMLOCATIONPROC",
    "PFNGLUNIFORM4FVPROC",
    "PFNGLGENTEXTURESPROC",
    "PFNGLBINDTEXTUREPROC",
    "PFNGLDELETETEXTURESPROC",
    "PFNGLGENFRAMEBUFFERSPROC",
    "PFNGLBINDFRAMEBUFFERPROC",
    "PFNGLDELETEFRAMEBUFFERSPROC",
    "PFNGLFRAMEBUFFERTEXTURE2DPROC",
    "PFNGLCHECKFRAMEBUFFERSTATUSPROC",
    "PFNGLVIEWPORTPROC",
    "PFNGLENABLEPROC",
    "PFNGLDISABLEPROC",
    "PFNGLSCISSORPROC",
    "PFNGLCLEARCOLORPROC",
    "PFNGLCLEARPROC",
    "PFNGLDRAWARRAYSPROC",
    "PFNGLFINISHPROC",
    "PFNGLGETERRORPROC",
    "PFNGLGETSTRINGPROC",
    "PFNGLPIXELSTOREIPROC",
    "PFNGLREADPIXELSPROC",
    "PFNGLEGLIMAGETARGETTEXTURE2DOESPROC",
]

HOST_ONLY_VARS = [
    "EGL_NONE",
    "EGL_OPENGL_ES_API",
    "EGL_CONTEXT_MAJOR_VERSION",
    "EGL_PLATFORM_DEVICE_EXT",
    "EGL_DRM_RENDER_NODE_FILE_EXT",
    "EGL_LINUX_DMA_BUF_EXT",
    "EGL_WIDTH",
    "EGL_HEIGHT",
    "EGL_LINUX_DRM_FOURCC_EXT",
    "EGL_DMA_BUF_PLANE0_FD_EXT",
    "EGL_DMA_BUF_PLANE0_OFFSET_EXT",
    "EGL_DMA_BUF_PLANE0_PITCH_EXT",
    "EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT",
    "EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT",
    "GL_NO_ERROR",
    "GL_VERTEX_SHADER",
    "GL_FRAGMENT_SHADER",
    "GL_COMPILE_STATUS",
    "GL_LINK_STATUS",
    "GL_TEXTURE_2D",
    "GL_FRAMEBUFFER",
    "GL_COLOR_ATTACHMENT0",
    "GL_FRAMEBUFFER_COMPLETE",
    "GL_SCISSOR_TEST",
    "GL_COLOR_BUFFER_BIT",
    "GL_TRIANGLES",
    "GL_PACK_ALIGNMENT",
    "GL_RGBA",
    "GL_UNSIGNED_BYTE",
    "GL_RENDERER",
    "GL_VERSION",
]

ANDROID_ONLY_TYPES = [
    "media_status_t",
    "AMediaCodec",
    "AMediaCodecBufferInfo",
    "AMediaExtractor",
    "AMediaFormat",
]

ANDROID_ONLY_FUNCTIONS = [
    "AMediaExtractor_new",
    "AMediaExtractor_delete",
    "AMediaExtractor_setDataSourceFd",
    "AMediaExtractor_getTrackCount",
    "AMediaExtractor_getTrackFormat",
    "AMediaExtractor_selectTrack",
    "AMediaExtractor_readSampleData",
    "AMediaExtractor_getSampleTime",
    "AMediaExtractor_advance",
    "AMediaFormat_delete",
    "AMediaFormat_getInt32",
    "AMediaFormat_getInt64",
    "AMediaFormat_getString",
    "AMediaFormat_getBuffer",
    "AMediaCodec_createCodecByName",
    "AMediaCodec_createDecoderByType",
    "AMediaCodec_delete",
    "AMediaCodec_configure",
    "AMediaCodec_start",
    "AMediaCodec_stop",
    "AMediaCodec_dequeueInputBuffer",
    "AMediaCodec_getInputBuffer",
    "AMediaCodec_queueInputBuffer",
    "AMediaCodec_dequeueOutputBuffer",
    "AMediaCodec_getOutputBuffer",
    "AMediaCodec_releaseOutputBuffer",
    "AMediaCodec_getOutputFormat",
    "AHardwareBuffer_allocate",
    "AHardwareBuffer_release",
]

ANDROID_ONLY_VARS = [
    "AMEDIA_OK",
    "AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM",
    "AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED",
    "AMEDIAFORMAT_KEY_MIME",
    "AMEDIAFORMAT_KEY_WIDTH",
    "AMEDIAFORMAT_KEY_HEIGHT",
    "AMEDIAFORMAT_KEY_HDR_STATIC_INFO",
]

ALLOWLIST_VARS = [
    "DMA_BUF_SYNC_READ",
    "DMA_BUF_SYNC_WRITE",
    "DMA_BUF_SYNC_RW",
    "DMA_BUF_SYNC_START",
    "DMA_BUF_SYNC_END",
    "HWVULKAN_HARDWARE_MODULE_ID",
    "HWVULKAN_DEVICE_0",
    "DRV_MAX_PLANES",
    "DRV_MAX_FDS",
    "CROS_GRALLOC_MAGIC",
    "NVHAL_TEST_AHB_FNS_SYMBOL",
    "NVHAL_AHB_FORMAT_B8G8R8A8_UNORM",
    "VK_TEST_SYS_.*",
    "VK_TRUE",
    "VK_FALSE",
    "VK_UUID_SIZE",
    "VK_MAX_EXTENSION_NAME_SIZE",
    "VK_MAX_MEMORY_TYPES",
    "VK_MAX_PHYSICAL_DEVICE_NAME_SIZE",
    "VK_SUBPASS_EXTERNAL",
    "VK_ANDROID_NATIVE_BUFFER_EXTENSION_NAME",
    "VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME",
    "VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT",
    "VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT",
    "VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT",
    "VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT",
    "VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT",
    "VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT",
    "VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT",
    "VK_ACCESS_2_MEMORY_WRITE_BIT",
    "VK_ACCESS_2_MEMORY_READ_BIT",
]


def find_ndk() -> Path:
    env_ndk = os.environ.get("NDK")
    candidates = []
    if env_ndk:
        candidates.append(Path(env_ndk) / "toolchains/llvm/prebuilt/linux-x86_64")
    candidates.append(Path("/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64"))
    candidates.append(ROOT / "build/android-work/ndk/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64")
    for path in candidates:
        if (path / "lib/libclang.so").exists() and (path / "bin/clang").exists():
            return path
    sys.exit("gen-vk-test-bindings: no NDK toolchain found")


def find_bindgen() -> Path:
    env_tool = os.environ.get("BINDGEN")
    if env_tool:
        p = Path(env_tool)
        if p.exists():
            return p
    for candidate in [
        Path.home() / ".cargo/bin/bindgen",
        ROOT / "build/nak-tools/bin/bindgen",
        Path(shutil.which("bindgen") or "/nonexistent"),
    ]:
        if candidate.exists():
            return candidate
    sys.exit("gen-vk-test-bindings: bindgen not found")


def pinned_env(ndk: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("BINDGEN_EXTRA_CLANG_ARGS")}
    env["LIBCLANG_PATH"] = str(ndk / "lib")
    env["CLANG_PATH"] = str(ndk / "bin/clang")
    env["RUSTUP_TOOLCHAIN"] = RUST_TARGET
    return env


def target_clang_args(ndk: Path, target: str) -> list[str]:
    _, clang_target, triple = TARGETS[target]
    args = [
        f"--target={clang_target}",
        f"-I{HAL_DIR}/src",
        f"-I{HAL_DIR}/include/android",
        f"-I{HAL_DIR}/include/minigbm",
    ]
    if triple:
        args += [
            f"--sysroot={ndk}/sysroot",
            "-isystem", f"{ndk}/sysroot/usr/include/{triple}",
            "-D__ANDROID_API__=33",
            "-D_FILE_OFFSET_BITS=64",
        ]
    else:
        args += [
            f"-I{HAL_DIR}/include/host",
            "-I/usr/include/libdrm",
        ]
        if target == "host32":
            args += ["-D_FILE_OFFSET_BITS=64"]
    return args


def generate(tool: Path, ndk: Path, target: str) -> tuple[str, str]:
    module, clang_target, triple = TARGETS[target]
    command = [
        str(tool),
        str(WRAPPER),
        "--rust-target", RUST_TARGET,
        "--rust-edition", "2024",
        "--use-core",
        "--no-doc-comments",
        "--no-prepend-enum-name",
        "--default-enum-style", "consts",
        "--raw-line", "// SPDX-License-Identifier: MIT",
        "--raw-line", f"// Generated by tests/vulkan/gen-vk-test-bindings.py for {clang_target}; do not edit.",
    ]
    types = list(ALLOWLIST_TYPES)
    funcs = []
    vars_list = list(ALLOWLIST_VARS)
    if triple:
        types += ANDROID_ONLY_TYPES
        funcs += ANDROID_ONLY_FUNCTIONS
        vars_list += ANDROID_ONLY_VARS
    else:
        types += HOST_ONLY_TYPES
        vars_list += HOST_ONLY_VARS
    for name in types:
        command += ["--allowlist-type", name]
    for name in funcs:
        command += ["--allowlist-function", name]
    for name in vars_list:
        command += ["--allowlist-var", name]
    command += ["--", *target_clang_args(ndk, target)]
    run = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, env=pinned_env(ndk))
    if run.returncode != 0:
        sys.exit(f"gen-vk-test-bindings: bindgen failed for {target}:\n{run.stderr}")
    return module, run.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    args = parser.parse_args()
    ndk = find_ndk()
    tool = find_bindgen()
    version = subprocess.run([tool, "--version"], capture_output=True, text=True, check=True).stdout.split()
    if version != ["bindgen", BINDGEN_VERSION]:
        sys.exit(f"gen-vk-test-bindings: need bindgen {BINDGEN_VERSION}, found {' '.join(version)}")
    stale = []
    for target in sorted(TARGETS):
        module, text = generate(tool, ndk, target)
        path = CRATE / f"src/{module}.rs"
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(text)
            print(f"wrote {path.relative_to(ROOT)}", flush=True)
    if stale:
        sys.exit("gen-vk-test-bindings: stale " + ", ".join(stale) + "; run tests/vulkan/gen-vk-test-bindings.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
