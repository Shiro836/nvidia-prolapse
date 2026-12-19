#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate framegen-sys/src/<target>.rs from framegen-sys/wrapper.h.

    framegen/gen-framegen-bindings.py           write bindings for every target
    framegen/gen-framegen-bindings.py --check   exit 1 if a committed file differs
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "framegen-sys"
WRAPPER = CRATE / "wrapper.h"
INCLUDE_DIR = ROOT / "framegen/include"
RUST_TARGET = "1.99.1"

TARGETS = {
    "host": ("x86_64_linux_gnu", "x86_64-unknown-linux-gnu", None),
    "host32": ("i686_linux_gnu", "i686-unknown-linux-gnu", None),
    "android": ("x86_64_linux_android", "x86_64-linux-android33", "x86_64-linux-android"),
    "android32": ("i686_linux_android", "i686-linux-android33", "i686-linux-android"),
}

ALLOWLIST_TYPES = [
    # nv_framegen.h C ABI
    "nv_fg_mode_t",
    "nv_fg_upscale_t",
    "nv_fg_hud_t",
    "nv_fg_config_t",
    "nv_fg_dmabuf_t",
    "nv_fg_frame_result_t",
    "nv_fg_stats_t",
    "nv_fg_ctx_t",
    "framegen_sys_consts_u32",
    "framegen_sys_drm_formats",
    # Vulkan core + compute + dma-buf + sync_fd + timeline + query + WSI + timing + Reflex
    "VkResult",
    "VkFormat",
    "VkStructureType",
    "VkBool32",
    "VkDeviceSize",
    "VkFlags",
    "VkFlags64",
    "VkInstance",
    "VkPhysicalDevice",
    "VkDevice",
    "VkQueue",
    "VkImage",
    "VkImageView",
    "VkSampler",
    "VkDeviceMemory",
    "VkBuffer",
    "VkCommandPool",
    "VkCommandBuffer",
    "VkFence",
    "VkSemaphore",
    "VkShaderModule",
    "VkDescriptorSetLayout",
    "VkDescriptorPool",
    "VkDescriptorSet",
    "VkPipelineLayout",
    "VkPipeline",
    "VkPipelineCache",
    "VkQueryPool",
    "VkSurfaceKHR",
    "VkSwapchainKHR",
    "VkAllocationCallbacks",
    "VkApplicationInfo",
    "VkInstanceCreateInfo",
    "VkPhysicalDeviceProperties",
    "VkPhysicalDeviceProperties2",
    "VkPhysicalDeviceSubgroupProperties",
    "VkSubgroupFeatureFlagBits",
    "VkPhysicalDeviceLimits",
    "VkPhysicalDeviceFeatures2",
    "VkPhysicalDeviceVulkan12Features",
    "VkPhysicalDeviceMemoryProperties",
    "VkMemoryType",
    "VkExtensionProperties",
    "VkQueueFamilyProperties",
    "VkDeviceQueueCreateInfo",
    "VkDeviceCreateInfo",
    "VkExtent2D",
    "VkExtent3D",
    "VkOffset3D",
    "VkClearColorValue",
    "VkImageCreateInfo",
    "VkImageViewCreateInfo",
    "VkImageViewType",
    "VkComponentMapping",
    "VkComponentSwizzle",
    "VkImageSubresourceRange",
    "VkImageSubresourceLayers",
    "VkImageCopy",
    "VkImageBlit",
    "VkBufferImageCopy",
    "VkSamplerCreateInfo",
    "VkFilter",
    "VkSamplerMipmapMode",
    "VkSamplerAddressMode",
    "VkCompareOp",
    "VkBorderColor",
    "VkExternalMemoryImageCreateInfo",
    "VkImageDrmFormatModifierExplicitCreateInfoEXT",
    "VkImageDrmFormatModifierListCreateInfoEXT",
    "VkImageDrmFormatModifierPropertiesEXT",
    "VkSubresourceLayout",
    "VkImageSubresource",
    "VkMemoryRequirements",
    "VkMemoryRequirements2",
    "VkImageMemoryRequirementsInfo2",
    "VkMemoryAllocateInfo",
    "VkExportMemoryAllocateInfo",
    "VkMemoryDedicatedAllocateInfo",
    "VkImportMemoryFdInfoKHR",
    "VkMemoryGetFdInfoKHR",
    "VkMemoryFdPropertiesKHR",
    "VkBufferCreateInfo",
    "VkMappedMemoryRange",
    "VkCommandPoolCreateInfo",
    "VkCommandBufferAllocateInfo",
    "VkCommandBufferBeginInfo",
    "VkMemoryBarrier",
    "VkImageMemoryBarrier",
    "VkBufferMemoryBarrier",
    "VkSubmitInfo",
    "VkTimelineSemaphoreSubmitInfo",
    "VkFenceCreateInfo",
    "VkSemaphoreCreateInfo",
    "VkSemaphoreTypeCreateInfo",
    "VkSemaphoreType",
    "VkSemaphoreSignalInfo",
    "VkSemaphoreWaitInfo",
    "VkExportSemaphoreCreateInfo",
    "VkImportSemaphoreFdInfoKHR",
    "VkSemaphoreGetFdInfoKHR",
    "VkShaderModuleCreateInfo",
    "VkDescriptorSetLayoutBinding",
    "VkDescriptorSetLayoutCreateInfo",
    "VkDescriptorPoolSize",
    "VkDescriptorPoolCreateInfo",
    "VkDescriptorSetAllocateInfo",
    "VkDescriptorImageInfo",
    "VkDescriptorBufferInfo",
    "VkWriteDescriptorSet",
    "VkDescriptorType",
    "VkPushConstantRange",
    "VkPipelineLayoutCreateInfo",
    "VkPipelineShaderStageCreateInfo",
    "VkComputePipelineCreateInfo",
    "VkPipelineBindPoint",
    "VkShaderStageFlagBits",
    "VkQueryPoolCreateInfo",
    "VkQueryType",
    "VkQueryResultFlagBits",
    "VkQueueFlagBits",
    "VkImageUsageFlagBits",
    "VkImageCreateFlagBits",
    "VkImageType",
    "VkImageTiling",
    "VkSharingMode",
    "VkImageLayout",
    "VkSampleCountFlagBits",
    "VkExternalMemoryHandleTypeFlagBits",
    "VkExternalSemaphoreHandleTypeFlagBits",
    "VkSemaphoreImportFlagBits",
    "VkMemoryPropertyFlagBits",
    "VkImageAspectFlagBits",
    "VkBufferUsageFlagBits",
    "VkCommandPoolCreateFlagBits",
    "VkCommandBufferLevel",
    "VkCommandBufferUsageFlagBits",
    "VkAccessFlagBits",
    "VkPipelineStageFlagBits",
    "VkFenceCreateFlagBits",
    "VkBaseInStructure",
    "VkBaseOutStructure",
    # WSI / Smooth Motion shim structs (host + shared KHR)
    "VkColorSpaceKHR",
    "VkPresentModeKHR",
    "VkSurfaceTransformFlagBitsKHR",
    "VkCompositeAlphaFlagBitsKHR",
    "VkSurfaceCapabilitiesKHR",
    "VkSurfaceCapabilities2KHR",
    "VkPhysicalDeviceSurfaceInfo2KHR",
    "VkSurfaceFormatKHR",
    "VkSurfaceFormat2KHR",
    "VkSwapchainCreateInfoKHR",
    "VkAcquireNextImageInfoKHR",
    "VkPresentInfoKHR",
    "VkPresentIdKHR",
    "VkPresentId2KHR",
    "VkPhysicalDevicePresentIdFeaturesKHR",
    "VkPhysicalDevicePresentWaitFeaturesKHR",
    "VkPresentWait2InfoKHR",
    "VkReleaseSwapchainImagesInfoKHR",
    "VkReleaseSwapchainImagesInfoEXT",
    "VkSwapchainTimingPropertiesEXT",
    "VkPhysicalDevicePresentTimingFeaturesEXT",
    "VkPresentTimingSurfaceCapabilitiesEXT",
    "VkSetPresentConfigNV",
    "VkLatencySleepModeInfoNV",
    "VkLatencySleepInfoNV",
    "VkSetLatencyMarkerInfoNV",
    "VkGetLatencyMarkerInfoNV",
    "VkLatencyTimingsFrameReportNV",
    "VkExternalComputeQueueDeviceCreateInfoNV",
    # Vulkan PFNs
    "PFN_vkVoidFunction",
    "PFN_vkGetInstanceProcAddr",
    "PFN_vkGetDeviceProcAddr",
    "PFN_vkCreateInstance",
    "PFN_vkDestroyInstance",
    "PFN_vkEnumeratePhysicalDevices",
    "PFN_vkGetPhysicalDeviceProperties",
    "PFN_vkGetPhysicalDeviceProperties2",
    "PFN_vkGetPhysicalDeviceFeatures",
    "PFN_vkGetPhysicalDeviceFeatures2",
    "PFN_vkEnumerateDeviceExtensionProperties",
    "PFN_vkGetPhysicalDeviceQueueFamilyProperties",
    "PFN_vkGetPhysicalDeviceMemoryProperties",
    "PFN_vkCreateDevice",
    "PFN_vkDestroyDevice",
    "PFN_vkGetDeviceQueue",
    "PFN_vkDeviceWaitIdle",
    "PFN_vkQueueWaitIdle",
    "PFN_vkQueueSubmit",
    "PFN_vkCreateImage",
    "PFN_vkDestroyImage",
    "PFN_vkCreateImageView",
    "PFN_vkDestroyImageView",
    "PFN_vkCreateSampler",
    "PFN_vkDestroySampler",
    "PFN_vkGetImageMemoryRequirements",
    "PFN_vkGetImageMemoryRequirements2",
    "PFN_vkGetImageSubresourceLayout",
    "PFN_vkGetImageDrmFormatModifierPropertiesEXT",
    "PFN_vkAllocateMemory",
    "PFN_vkFreeMemory",
    "PFN_vkBindImageMemory",
    "PFN_vkGetMemoryFdKHR",
    "PFN_vkGetMemoryFdPropertiesKHR",
    "PFN_vkCreateBuffer",
    "PFN_vkDestroyBuffer",
    "PFN_vkGetBufferMemoryRequirements",
    "PFN_vkBindBufferMemory",
    "PFN_vkMapMemory",
    "PFN_vkUnmapMemory",
    "PFN_vkFlushMappedMemoryRanges",
    "PFN_vkInvalidateMappedMemoryRanges",
    "PFN_vkCreateCommandPool",
    "PFN_vkDestroyCommandPool",
    "PFN_vkAllocateCommandBuffers",
    "PFN_vkFreeCommandBuffers",
    "PFN_vkResetCommandBuffer",
    "PFN_vkBeginCommandBuffer",
    "PFN_vkEndCommandBuffer",
    "PFN_vkCmdPipelineBarrier",
    "PFN_vkCmdClearColorImage",
    "PFN_vkCmdCopyImage",
    "PFN_vkCmdBlitImage",
    "PFN_vkCmdCopyBufferToImage",
    "PFN_vkCmdCopyImageToBuffer",
    "PFN_vkCmdBindPipeline",
    "PFN_vkCmdBindDescriptorSets",
    "PFN_vkCmdPushConstants",
    "PFN_vkCmdDispatch",
    "PFN_vkCmdResetQueryPool",
    "PFN_vkCmdWriteTimestamp",
    "PFN_vkCreateQueryPool",
    "PFN_vkDestroyQueryPool",
    "PFN_vkGetQueryPoolResults",
    "PFN_vkCreateFence",
    "PFN_vkDestroyFence",
    "PFN_vkWaitForFences",
    "PFN_vkResetFences",
    "PFN_vkCreateSemaphore",
    "PFN_vkDestroySemaphore",
    "PFN_vkSignalSemaphore",
    "PFN_vkSignalSemaphoreKHR",
    "PFN_vkWaitSemaphores",
    "PFN_vkImportSemaphoreFdKHR",
    "PFN_vkGetSemaphoreFdKHR",
    "PFN_vkCreateShaderModule",
    "PFN_vkDestroyShaderModule",
    "PFN_vkCreateDescriptorSetLayout",
    "PFN_vkDestroyDescriptorSetLayout",
    "PFN_vkCreateDescriptorPool",
    "PFN_vkDestroyDescriptorPool",
    "PFN_vkAllocateDescriptorSets",
    "PFN_vkUpdateDescriptorSets",
    "PFN_vkCreatePipelineLayout",
    "PFN_vkDestroyPipelineLayout",
    "PFN_vkCreateComputePipelines",
    "PFN_vkDestroyPipeline",
    "PFN_vkDestroySurfaceKHR",
    "PFN_vkGetPhysicalDeviceSurfaceSupportKHR",
    "PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
    "PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR",
    "PFN_vkGetPhysicalDeviceSurfaceFormatsKHR",
    "PFN_vkGetPhysicalDeviceSurfaceFormats2KHR",
    "PFN_vkGetPhysicalDeviceSurfacePresentModesKHR",
    "PFN_vkCreateSwapchainKHR",
    "PFN_vkDestroySwapchainKHR",
    "PFN_vkGetSwapchainImagesKHR",
    "PFN_vkAcquireNextImageKHR",
    "PFN_vkAcquireNextImage2KHR",
    "PFN_vkQueuePresentKHR",
    "PFN_vkGetSwapchainStatusKHR",
    "PFN_vkWaitForPresentKHR",
    "PFN_vkWaitForPresent2KHR",
    "PFN_vkReleaseSwapchainImagesEXT",
    "PFN_vkGetSwapchainTimingPropertiesEXT",
    "PFN_vkSetLatencySleepModeNV",
    "PFN_vkLatencySleepNV",
    "PFN_vkSetLatencyMarkerNV",
    "PFN_vkGetLatencyTimingsNV",
]

ALLOWLIST_FUNCTIONS = [
    "close",
    "dlerror",
    "dlopen",
    "dlsym",
    "fcntl",
    "pthread_atfork",
    "__errno",
    "__errno_location",
]

ALLOWLIST_VARS = [
    "NV_FRAMEGEN_ABI_VERSION",
    "NV_FG_.*",
    "FRAMEGEN_SYS_.*",
    "EAGAIN",
    "ECONNREFUSED",
    "ECONNRESET",
    "EINTR",
    "EINVAL",
    "EIO",
    "ENODEV",
    "ENOENT",
    "ENOMEM",
    "ENOSYS",
    "EPIPE",
    "ETIMEDOUT",
    "F_DUPFD_CLOEXEC",
    "O_CLOEXEC",
    "RTLD_LOCAL",
    "RTLD_GLOBAL",
    "RTLD_NOW",
    "ANDROID_LOG_DEBUG",
    "ANDROID_LOG_ERROR",
    "ANDROID_LOG_INFO",
    "ANDROID_LOG_WARN",
    "VK_TRUE",
    "VK_FALSE",
    "VK_MAX_PHYSICAL_DEVICE_NAME_SIZE",
    "VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME",
    "VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME",
    "VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME",
    "VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME",
    "VK_KHR_SWAPCHAIN_EXTENSION_NAME",
    "VK_KHR_SURFACE_EXTENSION_NAME",
]


def find_ndk() -> Path:
    env_ndk = os.environ.get("NDK")
    candidates = []
    if env_ndk:
        candidates.append(Path(env_ndk) / "toolchains/llvm/prebuilt/linux-x86_64")
    candidates.append(ROOT / "build/android-work/ndk/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64")
    candidates.append(Path("/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64"))
    for path in candidates:
        if (path / "lib/libclang.so").exists() and (path / "bin/clang").exists():
            return path
    sys.exit("gen-framegen-bindings: no NDK toolchain found")


def find_bindgen() -> Path:
    if os.environ.get("BINDGEN"):
        return Path(os.environ["BINDGEN"])
    candidates = [
        ROOT / "build/nak-tools/bin/bindgen",
        Path.home() / ".cargo/bin/bindgen",
    ]
    for c in candidates:
        if c.exists():
            return c
    which = shutil.which("bindgen")
    if which:
        return Path(which)
    sys.exit("gen-framegen-bindings: bindgen not found")


def pinned_env(ndk: Path) -> dict[str, str]:
    env = {name: value for name, value in os.environ.items() if not name.startswith("BINDGEN_EXTRA_CLANG_ARGS")}
    env["LIBCLANG_PATH"] = str(ndk / "lib")
    env["CLANG_PATH"] = str(ndk / "bin/clang")
    env["RUSTUP_TOOLCHAIN"] = RUST_TARGET
    return env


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
        "--raw-line", f"// Generated by framegen/gen-framegen-bindings.py for {clang_target}; do not edit.",
    ]
    for name in ALLOWLIST_TYPES:
        command += ["--allowlist-type", name]
    for name in ALLOWLIST_FUNCTIONS:
        command += ["--allowlist-function", name]
    for name in ALLOWLIST_VARS:
        command += ["--allowlist-var", name]
    command += ["--", f"--target={clang_target}", f"-I{INCLUDE_DIR}"]
    if triple:
        command += [
            f"--sysroot={ndk}/sysroot",
            "-isystem", f"{ndk}/sysroot/usr/include/{triple}",
            "-D__ANDROID_API__=33",
            "-D_FILE_OFFSET_BITS=64",
        ]
    else:
        command += ["-I/usr/include/libdrm"]
        if target == "host32":
            command += ["-D_FILE_OFFSET_BITS=64"]
    run = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, env=pinned_env(ndk))
    if run.returncode != 0:
        sys.exit(f"gen-framegen-bindings: bindgen failed for {target}:\n{run.stderr}")
    return module, run.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    parser.add_argument("--target", choices=sorted(TARGETS), action="append")
    args = parser.parse_args()
    ndk = find_ndk()
    tool = find_bindgen()
    stale = []
    for target in args.target or sorted(TARGETS):
        module, text = generate(tool, ndk, target)
        path = CRATE / f"src/{module}.rs"
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(text)
            print(f"generated {path.relative_to(ROOT)}")
    if stale:
        sys.exit("gen-framegen-bindings: stale " + ", ".join(stale))
    return 0


if __name__ == "__main__":
    sys.exit(main())
