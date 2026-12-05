#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate gralloc-sys/src/<target>.rs: bindings of minigbm's gbm_mesa wrapper ABI,
Vulkan ICD types, DRM fourcc constants, and Linux dma-buf sync structs.

    gralloc/gen-gralloc-bindings.py           write the bindings of every target
    gralloc/gen-gralloc-bindings.py --check   exit 1 when a committed file differs
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "gralloc-sys"
WRAPPER = CRATE / "wrapper.h"
INCLUDE_DIR = ROOT / "gralloc/include"
BINDGEN_VERSION = "0.72.1"
RUST_TARGET = "1.99.1"

# Target key -> (output module, clang target, Android triple or None)
TARGETS = {
    "host": ("x86_64_linux_gnu", "x86_64-unknown-linux-gnu", None),
    "host32": ("i686_linux_gnu", "i686-unknown-linux-gnu", None),
    "android": ("x86_64_linux_android", "x86_64-linux-android", "x86_64-linux-android"),
    "android32": ("i686_linux_android", "i686-linux-android", "i686-linux-android"),
}

ALLOWLIST_TYPES = [
    # minigbm gbm_mesa wrapper ABI
    "gbm_device",
    "gbm_bo",
    "alloc_args",
    "gbm_ops",
    "gbm_map_flags_ops",
    "gbm_layout_ops",
    "gbm_alloc_flags_ops",
    # Linux dma-buf sync ioctl and POSIX stat
    "dma_buf_sync",
    "stat",
    "gralloc_sys_consts_u32",
    "gralloc_sys_drm_formats",
    # Vulkan core/ICD/DRM-modifier structs and enums used by gralloc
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
    "VkDeviceMemory",
    "VkBuffer",
    "VkCommandPool",
    "VkCommandBuffer",
    "VkFence",
    "VkAllocationCallbacks",
    "VkApplicationInfo",
    "VkInstanceCreateInfo",
    "VkPhysicalDeviceProperties",
    "VkPhysicalDeviceProperties2",
    "VkPhysicalDeviceDrmPropertiesEXT",
    "VkExtensionProperties",
    "VkQueueFamilyProperties",
    "VkPhysicalDeviceMemoryProperties",
    "VkMemoryType",
    "VkDeviceQueueCreateInfo",
    "VkDeviceCreateInfo",
    "VkFormatProperties2",
    "VkDrmFormatModifierPropertiesList2EXT",
    "VkDrmFormatModifierProperties2EXT",
    "VkImageFormatListCreateInfoKHR",
    "VkPhysicalDeviceExternalImageFormatInfo",
    "VkPhysicalDeviceImageDrmFormatModifierInfoEXT",
    "VkPhysicalDeviceImageFormatInfo2",
    "VkExternalImageFormatProperties",
    "VkImageFormatProperties2",
    "VkExtent3D",
    "VkExternalMemoryImageCreateInfo",
    "VkImageDrmFormatModifierListCreateInfoEXT",
    "VkImageDrmFormatModifierExplicitCreateInfoEXT",
    "VkImageCreateInfo",
    "VkMemoryRequirements",
    "VkMemoryRequirements2",
    "VkImageMemoryRequirementsInfo2",
    "VkImagePlaneMemoryRequirementsInfo",
    "VkExportMemoryAllocateInfo",
    "VkMemoryDedicatedAllocateInfo",
    "VkMemoryAllocateInfo",
    "VkImportMemoryFdInfoKHR",
    "VkImageDrmFormatModifierPropertiesEXT",
    "VkImageSubresource",
    "VkSubresourceLayout",
    "VkMemoryGetFdInfoKHR",
    "VkMemoryFdPropertiesKHR",
    "VkBufferCreateInfo",
    "VkMappedMemoryRange",
    "VkCommandPoolCreateInfo",
    "VkCommandBufferAllocateInfo",
    "VkCommandBufferBeginInfo",
    "VkImageMemoryBarrier",
    "VkBufferMemoryBarrier",
    "VkBufferImageCopy",
    "VkSubmitInfo",
    "VkFenceCreateInfo",
    "VkImageSubresourceRange",
    "VkImageSubresourceLayers",
    "VkOffset3D",
    "VkQueueFlagBits",
    "VkImageUsageFlagBits",
    "VkImageCreateFlagBits",
    "VkImageType",
    "VkImageTiling",
    "VkSharingMode",
    "VkImageLayout",
    "VkSampleCountFlagBits",
    "VkExternalMemoryHandleTypeFlagBits",
    "VkExternalMemoryFeatureFlagBits",
    "VkMemoryPropertyFlagBits",
    "VkImageAspectFlagBits",
    "VkBufferUsageFlagBits",
    "VkCommandPoolCreateFlagBits",
    "VkCommandBufferLevel",
    "VkCommandBufferUsageFlagBits",
    "VkAccessFlagBits",
    "VkPipelineStageFlagBits",
    # Vulkan ICD and device function pointer typedefs
    "PFN_vk_icdNegotiateLoaderICDInterfaceVersion",
    "PFN_vkGetInstanceProcAddr",
    "PFN_vkGetDeviceProcAddr",
    "PFN_vkCreateInstance",
    "PFN_vkDestroyInstance",
    "PFN_vkEnumeratePhysicalDevices",
    "PFN_vkGetPhysicalDeviceProperties",
    "PFN_vkGetPhysicalDeviceProperties2",
    "PFN_vkEnumerateDeviceExtensionProperties",
    "PFN_vkGetPhysicalDeviceQueueFamilyProperties",
    "PFN_vkGetPhysicalDeviceMemoryProperties",
    "PFN_vkCreateDevice",
    "PFN_vkGetPhysicalDeviceFormatProperties2",
    "PFN_vkGetPhysicalDeviceImageFormatProperties2",
    "PFN_vkCreateImage",
    "PFN_vkDestroyImage",
    "PFN_vkGetImageMemoryRequirements",
    "PFN_vkGetImageMemoryRequirements2",
    "PFN_vkGetImageSubresourceLayout",
    "PFN_vkGetImageDrmFormatModifierPropertiesEXT",
    "PFN_vkAllocateMemory",
    "PFN_vkFreeMemory",
    "PFN_vkBindImageMemory",
    "PFN_vkGetMemoryFdKHR",
    "PFN_vkGetMemoryFdPropertiesKHR",
    "PFN_vkGetDeviceQueue",
    "PFN_vkCreateBuffer",
    "PFN_vkDestroyBuffer",
    "PFN_vkGetBufferMemoryRequirements",
    "PFN_vkBindBufferMemory",
    "PFN_vkMapMemory",
    "PFN_vkUnmapMemory",
    "PFN_vkFlushMappedMemoryRanges",
    "PFN_vkInvalidateMappedMemoryRanges",
    "PFN_vkCreateCommandPool",
    "PFN_vkAllocateCommandBuffers",
    "PFN_vkResetCommandBuffer",
    "PFN_vkBeginCommandBuffer",
    "PFN_vkEndCommandBuffer",
    "PFN_vkCmdPipelineBarrier",
    "PFN_vkCmdCopyImageToBuffer",
    "PFN_vkCmdCopyBufferToImage",
    "PFN_vkQueueSubmit",
    "PFN_vkCreateFence",
    "PFN_vkWaitForFences",
    "PFN_vkResetFences",
]

ALLOWLIST_FUNCTIONS = [
    "close",
    "dlerror",
    "dlopen",
    "dlsym",
    "fcntl",
    "fstat",
    "ioctl",
    "lseek",
    "mmap",
    "munmap",
    "pthread_atfork",
    "__errno",
    "__errno_location",
    "__system_property_get",
]

ALLOWLIST_VARS = [
    # POSIX / Linux constants
    "EAGAIN",
    "EBUSY",
    "EFBIG",
    "EINTR",
    "EINVAL",
    "EIO",
    "ENODEV",
    "ENOMEM",
    "FD_CLOEXEC",
    "F_DUPFD_CLOEXEC",
    "F_GETFD",
    "F_SETFD",
    "MAP_SHARED",
    "PROP_VALUE_MAX",
    "PROT_READ",
    "PROT_WRITE",
    "RTLD_LOCAL",
    "RTLD_NOW",
    "SEEK_END",
    "S_IFCHR",
    "S_IFMT",
    "ANDROID_LOG_DEBUG",
    "ANDROID_LOG_ERROR",
    "ANDROID_LOG_INFO",
    # gbm_mesa wrapper extensions
    "GBM_MAP_FLAGS_OPS_VERSION",
    "GBM_MAP_FLAG_READ",
    "GBM_MAP_FLAG_WRITE",
    "GBM_LAYOUT_OPS_VERSION",
    "GBM_ALLOC_FLAGS_OPS_VERSION",
    "GBM_ALLOC_FLAG_CPU_READ_OFTEN",
    # dma-buf sync
    "DMA_BUF_SYNC_READ",
    "DMA_BUF_SYNC_WRITE",
    "DMA_BUF_SYNC_START",
    "DMA_BUF_SYNC_END",
    # DRM fourccs & modifiers
    "DRM_FORMAT_R8",
    "DRM_FORMAT_RGB565",
    "DRM_FORMAT_XRGB8888",
    "DRM_FORMAT_ARGB8888",
    "DRM_FORMAT_XBGR8888",
    "DRM_FORMAT_ABGR8888",
    "DRM_FORMAT_ABGR2101010",
    "DRM_FORMAT_ABGR16161616F",
    "DRM_FORMAT_NV12",
    "DRM_FORMAT_P010",
    "DRM_FORMAT_MOD_VENDOR_NVIDIA",
    "GRALLOC_SYS_.*",
    # Vulkan constants & extension names
    "VK_TRUE",
    "VK_FALSE",
    "VK_MAX_PHYSICAL_DEVICE_NAME_SIZE",
    "VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT",
    "VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT",
    "VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT",
    "VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT",
    "VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT",
    "VK_FORMAT_FEATURE_2_DISJOINT_BIT",
    "VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME",
    "VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME",
    "VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME",
    "VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME",
    "VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME",
    "VK_KHR_FORMAT_FEATURE_FLAGS_2_EXTENSION_NAME",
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
    sys.exit("gen-gralloc-bindings: no NDK toolchain found (tried $NDK, build/android-work, /opt/android-ndk)")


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
        "--raw-line", f"// Generated by gralloc/gen-gralloc-bindings.py for {clang_target}; do not edit.",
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
        sys.exit(f"gen-gralloc-bindings: bindgen failed for {target}:\n{run.stderr}")
    return module, run.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    parser.add_argument("--target", choices=sorted(TARGETS), action="append",
                        help="only this target (repeatable; default: all targets)")
    args = parser.parse_args()
    ndk = find_ndk()
    tool = Path(os.environ.get("BINDGEN", ROOT / "build/nak-tools/bin/bindgen"))
    if not tool.exists():
        sys.exit(f"gen-gralloc-bindings: no {tool}; set BINDGEN or build nak-tools")
    version = subprocess.run([tool, "--version"], capture_output=True, text=True, check=True).stdout.split()
    if version != ["bindgen", BINDGEN_VERSION]:
        sys.exit(f"gen-gralloc-bindings: need bindgen {BINDGEN_VERSION}, found {' '.join(version)}")
    stale = []
    for target in args.target or sorted(TARGETS):
        module, text = generate(tool, ndk, target)
        path = CRATE / f"src/{module}.rs"
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(text)
    if stale:
        sys.exit("gen-gralloc-bindings: stale " + ", ".join(stale) + "; run gralloc/gen-gralloc-bindings.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
