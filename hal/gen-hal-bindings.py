#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate hal-sys/src/<target>.rs: bindings of Android hwvulkan/ANB/AHB/minigbm ABIs,
Vulkan 1.4 ICD types, POSIX/Android syscalls, and per-target VkStructureType byte sizes.

    hal/gen-hal-bindings.py           write the bindings of every target
    hal/gen-hal-bindings.py --check   exit 1 when a committed file differs
"""
import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "hal-sys"
WRAPPER = CRATE / "wrapper.h"
HAL_DIR = ROOT / "hal"
VKXML_DEFAULT = Path("/usr/share/vulkan/registry/vk.xml")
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
    # POSIX / Linux types
    "Dl_info",
    "pollfd",
    "stat",
    "timespec",
    "mode_t",
    "hal_sys_consts_u32",
    "hal_sys_drm_formats",
    # Vulkan enums / flags / base structs
    "VkResult",
    "VkFormat",
    "VkStructureType",
    "VkBool32",
    "VkDeviceSize",
    "VkDeviceAddress",
    "VkFlags",
    "VkFlags64",
    "VkBaseInStructure",
    "VkBaseOutStructure",
    "VkObjectType",
    "VkDebugReportObjectTypeEXT",
    "VkDescriptorType",
    "VkPipelineBindPoint",
    "VkPipelineStageFlagBits",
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
    "VkExternalMemoryHandleTypeFlagBits",
    "VkExternalMemoryFeatureFlagBits",
    "VkExternalFenceHandleTypeFlagBits",
    "VkExternalSemaphoreHandleTypeFlagBits",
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
    "VkBufferUsageFlagBits",
    "VkDescriptorPoolCreateFlagBits",
    "VkCommandBufferLevel",
    "VkSubpassContents",
    "VkRenderingFlagBits",
    "VkQueryType",
    "VkQueryResultFlagBits",
    "VkAccessFlagBits",
    "VkFilter",
    # Vulkan structs inspected or constructed directly (not just via PFN_vk* params)
    "VkPhysicalDeviceDriverProperties",
    "VkDeviceQueueGlobalPriorityCreateInfoKHR",
    "VkExportFenceCreateInfo",
    "VkExportSemaphoreCreateInfo",
    "VkExportMemoryAllocateInfo",
    "VkMemoryDedicatedAllocateInfo",
    "VkDedicatedAllocationMemoryAllocateInfoNV",
    "VkMemoryDedicatedRequirements",
    "VkMemoryAllocateFlagsInfo",
    "VkMemoryPriorityAllocateInfoEXT",
    "VkMemoryOpaqueCaptureAddressAllocateInfo",
    "VkImportMemoryFdInfoKHR",
    "VkImportAndroidHardwareBufferInfoANDROID",
    "VkExternalMemoryImageCreateInfo",
    "VkExternalMemoryBufferCreateInfo",
    "VkExternalFormatANDROID",
    "VkImageFormatListCreateInfo",
    "VkImageStencilUsageCreateInfo",
    "VkImageViewUsageCreateInfo",
    "VkImageViewASTCDecodeModeEXT",
    "VkImageDrmFormatModifierExplicitCreateInfoEXT",
    "VkImageDrmFormatModifierListCreateInfoEXT",
    "VkImageSwapchainCreateInfoKHR",
    "VkBindImageMemorySwapchainInfoKHR",
    "VkBindImageMemoryDeviceGroupInfo",
    "VkBindMemoryStatusKHR",
    "VkDrmFormatModifierPropertiesListEXT",
    "VkDrmFormatModifierPropertiesList2EXT",
    "VkDrmFormatModifierProperties2EXT",
    "VkFormatProperties3",
    "VkPhysicalDeviceExternalImageFormatInfo",
    "VkPhysicalDeviceImageDrmFormatModifierInfoEXT",
    "VkExternalImageFormatProperties",
    "VkAndroidHardwareBufferUsageANDROID",
    "VkAndroidHardwareBufferFormatPropertiesANDROID",
    "VkAndroidHardwareBufferFormatProperties2ANDROID",
    "VkAndroidHardwareBufferFormatResolvePropertiesANDROID",
    "VkImagePlaneMemoryRequirementsInfo",
    "VkWriteDescriptorSetInlineUniformBlock",
    "VkPipelineLibraryCreateInfoKHR",
    # Vulkan ICD and HAL function pointer typedefs
    "PFN_vkVoidFunction",
    "PFN_vk_icdNegotiateLoaderICDInterfaceVersion",
    "PFN_vkGetInstanceProcAddr",
    "PFN_vkGetDeviceProcAddr",
    "PFN_vkCreateInstance",
    "PFN_vkDestroyInstance",
    "PFN_vkEnumerateInstanceExtensionProperties",
    "PFN_vkEnumerateInstanceLayerProperties",
    "PFN_vkEnumerateInstanceVersion",
    "PFN_vkEnumeratePhysicalDevices",
    "PFN_vkEnumeratePhysicalDeviceGroups",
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
    "PFN_vkGetPhysicalDeviceFeatures",
    "PFN_vkGetPhysicalDeviceFeatures2",
    "PFN_vkGetPhysicalDeviceQueueFamilyProperties",
    "PFN_vkGetDeviceQueue",
    "PFN_vkGetDeviceQueue2",
    "PFN_vkAllocateCommandBuffers",
    "PFN_vkFreeCommandBuffers",
    "PFN_vkCreateCommandPool",
    "PFN_vkDestroyCommandPool",
    "PFN_vkBeginCommandBuffer",
    "PFN_vkEndCommandBuffer",
    "PFN_vkCreateImage",
    "PFN_vkDestroyImage",
    "PFN_vkBindImageMemory",
    "PFN_vkBindImageMemory2",
    "PFN_vkGetImageMemoryRequirements",
    "PFN_vkGetImageMemoryRequirements2",
    "PFN_vkGetImageSparseMemoryRequirements",
    "PFN_vkGetImageSparseMemoryRequirements2",
    "PFN_vkGetImageSubresourceLayout",
    "PFN_vkGetImageSubresourceLayout2",
    "PFN_vkGetImageDrmFormatModifierPropertiesEXT",
    "PFN_vkCreateImageView",
    "PFN_vkDestroyImageView",
    "PFN_vkGetImageOpaqueCaptureDescriptorDataEXT",
    "PFN_vkAllocateMemory",
    "PFN_vkFreeMemory",
    "PFN_vkMapMemory",
    "PFN_vkUnmapMemory",
    "PFN_vkGetMemoryFdPropertiesKHR",
    "PFN_vkImportSemaphoreFdKHR",
    "PFN_vkImportFenceFdKHR",
    "PFN_vkQueueSubmit",
    "PFN_vkQueueSubmit2",
    "PFN_vkQueueBindSparse",
    "PFN_vkCreateFence",
    "PFN_vkDestroyFence",
    "PFN_vkGetFenceStatus",
    "PFN_vkResetFences",
    "PFN_vkWaitForFences",
    "PFN_vkGetFenceFdKHR",
    "PFN_vkCreateSemaphore",
    "PFN_vkDestroySemaphore",
    "PFN_vkGetSemaphoreFdKHR",
    "PFN_vkCreateBuffer",
    "PFN_vkDestroyBuffer",
    "PFN_vkGetBufferMemoryRequirements",
    "PFN_vkBindBufferMemory",
    "PFN_vkBindBufferMemory2",
    "PFN_vkCreateBufferView",
    "PFN_vkDestroyBufferView",
    "PFN_vkCreateSamplerYcbcrConversion",
    "PFN_vkCreateDescriptorSetLayout",
    "PFN_vkDestroyDescriptorSetLayout",
    "PFN_vkCreatePipelineLayout",
    "PFN_vkDestroyPipelineLayout",
    "PFN_vkCreateShaderModule",
    "PFN_vkDestroyShaderModule",
    "PFN_vkCreateGraphicsPipelines",
    "PFN_vkCreateComputePipelines",
    "PFN_vkDestroyPipeline",
    "PFN_vkCreateDescriptorPool",
    "PFN_vkDestroyDescriptorPool",
    "PFN_vkAllocateDescriptorSets",
    "PFN_vkFreeDescriptorSets",
    "PFN_vkUpdateDescriptorSets",
    "PFN_vkUpdateDescriptorSetWithTemplate",
    "PFN_vkCreateQueryPool",
    "PFN_vkDestroyQueryPool",
    "PFN_vkGetQueryPoolResults",
    "PFN_vkCmdResetQueryPool",
    "PFN_vkCmdWriteTimestamp",
    "PFN_vkCmdBindPipeline",
    "PFN_vkCmdBindShadersEXT",
    "PFN_vkCmdBindDescriptorSets",
    "PFN_vkCmdBindDescriptorSets2",
    "PFN_vkCmdPushConstants",
    "PFN_vkCmdPushConstants2",
    "PFN_vkCmdPushDescriptorSet",
    "PFN_vkCmdPushDescriptorSet2",
    "PFN_vkCmdPushDescriptorSetWithTemplate",
    "PFN_vkCmdPushDescriptorSetWithTemplate2",
    "PFN_vkCmdSetDescriptorBufferOffsetsEXT",
    "PFN_vkCmdSetDescriptorBufferOffsets2EXT",
    "PFN_vkCmdBindDescriptorBufferEmbeddedSamplersEXT",
    "PFN_vkCmdBindDescriptorBufferEmbeddedSamplers2EXT",
    "PFN_vkCmdBeginConditionalRenderingEXT",
    "PFN_vkCmdEndConditionalRenderingEXT",
    "PFN_vkCmdDispatch",
    "PFN_vkCmdDispatchBase",
    "PFN_vkCmdDispatchIndirect",
    "PFN_vkCmdBlitImage",
    "PFN_vkCmdBlitImage2",
    "PFN_vkCmdClearColorImage",
    "PFN_vkCmdClearDepthStencilImage",
    "PFN_vkCmdCopyBuffer",
    "PFN_vkCmdCopyBuffer2",
    "PFN_vkCmdCopyBufferToImage",
    "PFN_vkCmdCopyBufferToImage2",
    "PFN_vkCmdCopyImage",
    "PFN_vkCmdCopyImage2",
    "PFN_vkCmdCopyImageToBuffer",
    "PFN_vkCmdCopyImageToBuffer2",
    "PFN_vkCmdResolveImage",
    "PFN_vkCmdResolveImage2",
    "PFN_vkCmdFillBuffer",
    "PFN_vkCmdUpdateBuffer",
    "PFN_vkCmdPipelineBarrier",
    "PFN_vkCmdPipelineBarrier2",
    "PFN_vkCmdWaitEvents",
    "PFN_vkCmdWaitEvents2",
    "PFN_vkCmdSetEvent2",
    "PFN_vkCmdBeginRenderPass",
    "PFN_vkCmdBeginRenderPass2",
    "PFN_vkCmdEndRenderPass",
    "PFN_vkCmdEndRenderPass2",
    "PFN_vkCmdBeginRendering",
    "PFN_vkCmdEndRendering",
    "PFN_vkCmdDraw",
    "PFN_vkCmdDrawIndexed",
    "PFN_vkCmdDrawIndirect",
    "PFN_vkCmdDrawIndexedIndirect",
    "PFN_vkCmdDrawIndirectCount",
    "PFN_vkCmdDrawIndexedIndirectCount",
    "PFN_vkCmdDrawMultiEXT",
    "PFN_vkCmdDrawMultiIndexedEXT",
    "PFN_vkCmdClearAttachments",
    "PFN_vkCmdExecuteCommands",
    "PFN_vkCopyImageToImage",
    "PFN_vkCopyImageToMemory",
    "PFN_vkCopyMemoryToImage",
    "PFN_vkTransitionImageLayout",
    "PFN_vkCmdCopyMemoryToImageIndirectNV",
    "PFN_vkCmdCopyMemoryToImageIndirectKHR",
    "PFN_vkCmdCopyMemoryToImageKHR",
    "PFN_vkCmdCopyImageToMemoryKHR",
    "PFN_vkWriteResourceDescriptorsEXT",
    "PFN_vkGetImageOpaqueCaptureDataEXT",
    "PFN_vkCmdBindSamplerHeapEXT",
    "PFN_vkCmdBindResourceHeapEXT",
    "PFN_vkCmdPushDataEXT",
    "PFN_vkSetDebugUtilsObjectNameEXT",
    "PFN_vkSetDebugUtilsObjectTagEXT",
    "PFN_vkDebugMarkerSetObjectNameEXT",
    "PFN_vkDebugMarkerSetObjectTagEXT",
    "PFN_vkSetPrivateData",
    "PFN_vkGetPrivateData",
    "PFN_vkDestroyPrivateDataSlot",
    "PFN_vkGetDeviceImageMemoryRequirements",
    "PFN_vkGetDeviceImageSparseMemoryRequirements",
    "PFN_vkGetDeviceImageSubresourceLayout",
    "PFN_vkGetDeviceBufferMemoryRequirements",
    "PFN_vkGetSwapchainGrallocUsageANDROID",
    "PFN_vkGetSwapchainGrallocUsage2ANDROID",
    "PFN_vkAcquireImageANDROID",
    "PFN_vkQueueSignalReleaseImageANDROID",
    "PFN_vkGetAndroidHardwareBufferPropertiesANDROID",
    "PFN_vkGetMemoryAndroidHardwareBufferANDROID",
]

ALLOWLIST_FUNCTIONS = [
    "clock_gettime",
    "close",
    "dladdr",
    "dlclose",
    "dlerror",
    "dlopen",
    "dlsym",
    "fcntl",
    "fstat",
    "lseek",
    "mkdir",
    "mmap",
    "munmap",
    "open",
    "poll",
    "pthread_atfork",
    "write",
    "__errno",
    "__errno_location",
    "__system_property_get",
]

ALLOWLIST_VARS = [
    # POSIX / Linux / Android constants
    "EAGAIN",
    "EEXIST",
    "EINTR",
    "EINVAL",
    "EIO",
    "EMFILE",
    "ENOENT",
    "FD_CLOEXEC",
    "F_DUPFD_CLOEXEC",
    "F_GETFD",
    "F_SETFD",
    "MAP_SHARED",
    "O_CLOEXEC",
    "O_CREAT",
    "O_EXCL",
    "O_WRONLY",
    "POLLERR",
    "POLLIN",
    "POLLNVAL",
    "CLOCK_MONOTONIC",
    "PROP_VALUE_MAX",
    "PROT_READ",
    "RTLD_LOCAL",
    "RTLD_NOW",
    "SEEK_END",
    "SEEK_SET",
    "ANDROID_LOG_DEBUG",
    "ANDROID_LOG_ERROR",
    "ANDROID_LOG_INFO",
    "ANDROID_LOG_WARN",
    # hwvulkan / gralloc / minigbm / AHB constants
    "HWVULKAN_HARDWARE_MODULE_ID",
    "HWVULKAN_DEVICE_0",
    "DRV_MAX_PLANES",
    "DRV_MAX_FDS",
    "CROS_GRALLOC_MAGIC",
    "GRALLOC_USAGE_HW_TEXTURE",
    "GRALLOC_USAGE_HW_RENDER",
    "GRALLOC_USAGE_HW_COMPOSER",
    "GRALLOC_USAGE_PROTECTED",
    "NVHAL_TEST_AHB_FNS_SYMBOL",
    "NVHAL_AHB_FORMAT_B8G8R8A8_UNORM",
    "NVHAL_AHB_FORMAT_IMPLEMENTATION_DEFINED",
    "HAL_SYS_.*",
    # Vulkan constants & extension names
    "VK_TRUE",
    "VK_FALSE",
    "VK_MAX_EXTENSION_NAME_SIZE",
    "VK_MAX_MEMORY_TYPES",
    "VK_MAX_PHYSICAL_DEVICE_NAME_SIZE",
    "VK_ANDROID_NATIVE_BUFFER_SPEC_VERSION",
    "VK_ANDROID_NATIVE_BUFFER_EXTENSION_NAME",
    "VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_SPEC_VERSION",
    "VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME",
    "VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME",
    "VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT",
    "VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT",
    "VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT",
    "VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT",
    "VK_FORMAT_FEATURE_2_DISJOINT_BIT",
    "VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT",
    "VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT",
]

OPTIONAL_EXT_MACROS = [
    ("HAS_DEVICE_ADDRESS_COMMANDS", "VK_KHR_device_address_commands"),
    ("HAS_COPY_MEMORY_INDIRECT", "VK_KHR_copy_memory_indirect"),
    ("HAS_DESCRIPTOR_HEAP", "VK_EXT_descriptor_heap"),
    ("HAS_MAINTENANCE6", "VK_KHR_maintenance6"),
    ("HAS_EXTERNAL_FORMAT_RESOLVE", "VK_ANDROID_external_format_resolve"),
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
    sys.exit("gen-hal-bindings: no NDK toolchain found (tried $NDK, /opt/android-ndk, build/android-work)")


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
    sys.exit("gen-hal-bindings: bindgen not found; set BINDGEN or install in ~/.cargo/bin")


def pinned_env(ndk: Path) -> dict[str, str]:
    env = {name: value for name, value in os.environ.items() if not name.startswith("BINDGEN_EXTRA_CLANG_ARGS")}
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


def vkxml_stypes(xml_path: Path) -> list[tuple[str, str]]:
    """Return sorted (struct_name, sType_enum_name) pairs from vk.xml (api vulkan)."""
    root = ET.parse(xml_path).getroot()
    out: list[tuple[str, str]] = []
    seen_st: set[str] = set()
    for t in root.find("types"):
        api = t.get("api")
        if api is not None and "vulkan" not in api.split(","):
            continue
        if t.get("category") != "struct" or t.get("alias"):
            continue
        name = t.get("name")
        for m in t.findall("member"):
            mapi = m.get("api")
            if mapi is not None and "vulkan" not in mapi.split(","):
                continue
            if m.find("name").text == "sType" and m.get("values"):
                st = m.get("values")
                if st not in seen_st:
                    seen_st.add(st)
                    out.append((name, st))
                break
    return sorted(out)


def header_struct_set(vk_inc: Path) -> tuple[set[str], set[str], set[str]]:
    """Parse vulkan_core.h + vulkan_android.h for non-beta sType enums, defined structs, and ext macros."""
    txt = ""
    for fn in ("vulkan_core.h", "vulkan_android.h"):
        p = vk_inc / fn
        if p.exists():
            txt += p.read_text()
    enums: set[str] = set()
    macros: set[str] = set()
    beta = False
    for line in txt.splitlines():
        ls = line.strip()
        if ls.startswith("#ifdef VK_ENABLE_BETA_EXTENSIONS"):
            beta = True
        elif ls.startswith("#endif"):
            beta = False
        else:
            em = re.match(r"(VK_STRUCTURE_TYPE_\w+)\s*=", ls)
            if em and not beta:
                enums.add(em.group(1))
            dm = re.match(r"#define\s+(VK_\w+)\s+1\b", ls)
            if dm and not beta:
                macros.add(dm.group(1))
    structs = set(re.findall(r"\}\s*(Vk\w+)\s*;", txt))
    return structs, enums, macros


def compute_stype_sizes(
    ndk: Path, target: str, stypes: list[tuple[str, str]]
) -> tuple[list[tuple[int, int]], dict[str, bool]]:
    """Compile a tiny object with the target clang and read exact (sType, sizeof) pairs from .rodata."""
    _, _, triple = TARGETS[target]
    vk_inc = (ndk / "sysroot/usr/include/vulkan") if triple else Path("/usr/include/vulkan")
    structs, enums, macros = header_struct_set(vk_inc)
    # Also include the ANB structs from hal/include/android/vulkan/vk_android_native_buffer.h
    anb_pairs = [
        ("VkNativeBufferANDROID", "VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID"),
        ("VkSwapchainImageCreateInfoANDROID", "VK_STRUCTURE_TYPE_SWAPCHAIN_IMAGE_CREATE_INFO_ANDROID"),
        (
            "VkPhysicalDevicePresentationPropertiesANDROID",
            "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENTATION_PROPERTIES_ANDROID",
        ),
    ]
    lines = [
        "#define _GNU_SOURCE",
        "#define VK_NO_PROTOTYPES",
        "#define VK_USE_PLATFORM_ANDROID_KHR",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <vulkan/vulkan.h>",
        "#include <vulkan/vk_android_native_buffer.h>",
        '__attribute__((section(".nvhal_stypes"), used)) const int64_t nvhal_stypes[][2] = {',
    ]
    count = 0
    for sname, st_enum in stypes:
        if sname in structs and st_enum in enums:
            lines.append(f"    {{ (int64_t)(int32_t){st_enum}, (int64_t)sizeof({sname}) }},")
            count += 1
    for sname, st_enum in anb_pairs:
        lines.append(f"    {{ (int64_t)(int32_t){st_enum}, (int64_t)sizeof({sname}) }},")
        count += 1
    lines.append("};")

    clang = ndk / "bin/clang"
    objcopy = ndk / "bin/llvm-objcopy"
    with tempfile.TemporaryDirectory() as td:
        c_path = Path(td) / "stypes.c"
        o_path = Path(td) / "stypes.o"
        bin_path = Path(td) / "stypes.bin"
        c_path.write_text("\n".join(lines) + "\n")
        cmd = [str(clang), "-O2", "-c", *target_clang_args(ndk, target), str(c_path), "-o", str(o_path)]
        run = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if run.returncode != 0:
            sys.exit(f"gen-hal-bindings: clang stype probe failed for {target}:\n{run.stderr}")
        subprocess.run(
            [str(objcopy), f"--dump-section=.nvhal_stypes={bin_path}", str(o_path)],
            check=True,
            capture_output=True,
        )
        raw = bin_path.read_bytes()
    expected = count * 16
    if len(raw) != expected:
        sys.exit(f"gen-hal-bindings: unexpected .nvhal_stypes size {len(raw)} (expected {expected})")
    by_stype: dict[int, int] = {}
    for i in range(count):
        st_val, sz_val = struct.unpack_from("<qq", raw, i * 16)
        if st_val in by_stype and by_stype[st_val] != sz_val:
            sys.exit(f"gen-hal-bindings: conflicting sizeof for sType {st_val}: {by_stype[st_val]} vs {sz_val}")
        by_stype[st_val] = sz_val
    flags = {const_name: (macro in macros) for const_name, macro in OPTIONAL_EXT_MACROS}
    return sorted(by_stype.items()), flags


def generate(tool: Path, ndk: Path, target: str, stypes: list[tuple[str, str]]) -> tuple[str, str]:
    module, clang_target, _ = TARGETS[target]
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
        "--raw-line", f"// Generated by hal/gen-hal-bindings.py for {clang_target}; do not edit.",
    ]
    for name in ALLOWLIST_TYPES:
        command += ["--allowlist-type", name]
    for name in ALLOWLIST_FUNCTIONS:
        command += ["--allowlist-function", name]
    for name in ALLOWLIST_VARS:
        command += ["--allowlist-var", name]
    command += ["--", *target_clang_args(ndk, target)]
    run = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, env=pinned_env(ndk))
    if run.returncode != 0:
        sys.exit(f"gen-hal-bindings: bindgen failed for {target}:\n{run.stderr}")

    pairs, flags = compute_stype_sizes(ndk, target, stypes)
    extra = ["\n// Target header extension feature flags."]
    for const_name, val in sorted(flags.items()):
        extra.append(f"pub const {const_name}: bool = {'true' if val else 'false'};")
    extra.append(
        "\n// Sorted (VkStructureType, sizeof(VkStruct)) table for this target's Vulkan headers."
    )
    extra.append("pub const STYPE_SIZES: &[(VkStructureType, usize)] = &[")
    for st_val, sz_val in pairs:
        extra.append(f"    ({st_val}, {sz_val}),")
    extra.append("];\n")
    return module, run.stdout + "\n".join(extra)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    parser.add_argument("--xml", type=Path, default=VKXML_DEFAULT, help="path to vk.xml")
    parser.add_argument(
        "--target",
        choices=sorted(TARGETS),
        action="append",
        help="only this target (repeatable; default: all targets)",
    )
    args = parser.parse_args()
    ndk = find_ndk()
    tool = find_bindgen()
    version = subprocess.run([tool, "--version"], capture_output=True, text=True, check=True).stdout.split()
    if version != ["bindgen", BINDGEN_VERSION]:
        sys.exit(f"gen-hal-bindings: need bindgen {BINDGEN_VERSION}, found {' '.join(version)}")
    stypes = vkxml_stypes(args.xml)
    stale = []
    for target in args.target or sorted(TARGETS):
        module, text = generate(tool, ndk, target, stypes)
        path = CRATE / f"src/{module}.rs"
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(text)
            print(f"wrote {path.relative_to(ROOT)}", flush=True)
    if stale:
        sys.exit("gen-hal-bindings: stale " + ", ".join(stale) + "; run hal/gen-hal-bindings.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
