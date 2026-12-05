# nvidia-prolapse

An open-source, Rust-based userspace GPU driver stack for running NVIDIA GPUs natively inside Android containers on Linux (such as [Waydroid](https://github.com/waydroid/waydroid)).

Instead of forwarding graphics over a socket or trying to load NVIDIA's proprietary glibc libraries inside Android's bionic environment, **nvidia-prolapse** runs Mesa's open-source Vulkan driver (NVK/NAK) and an open-source OpenGL ES driver directly inside Android, backed by a Rust driver layer that talks straight to your host's `/dev/nvidia*` kernel module.

**No proprietary NVIDIA userspace libraries run inside the container.**

> Looking to install this on your Linux desktop? Most users should install **[waydroid-nvidia](https://github.com/Shiro836/waydroid-nvidia)**, which packages and ships this driver stack with a prebuilt Android vendor image, installer, and Arch AUR package.

## How it works

```
Android apps (Vulkan / OpenGL ES / MediaCodec)
  ├── Vulkan  ──▶ Rust Vulkan HAL (vulkan.nvidia.so: ANB/AHB, ASTC/ETC2 emulation)
  │                 └── Mesa NVK + NAK ──▶ Rust nvkmd backend (nvkmd-rm)
  ├── GLES    ──▶ ANGLE (default, over Vulkan)  OR  Rust Gallium driver (nvrm-gallium, opt-in)
  ├── Gralloc ──▶ Rust gralloc wrapper (libgbm_mesa_wrapper.so) + minigbm
  └── Video   ──▶ Android Codec2 service (minimal C++ HIDL shim + Rust codec2 & NVDEC core)
                          │
                          ▼
         Rust RM backend (libnv_bionic_native.so)
                          │
                          ▼
        Host Linux NVIDIA kernel module (/dev/nvidia*)
```

Every custom driver component we maintain is written in Rust. C and C++ remain only where third-party or Android interfaces require them (Mesa/ANGLE/minigbm themselves, Android's C++ Codec2/HIDL service shim, and tiny Mesa header inline wrappers).

## Supported hardware & drivers

- **GPUs:** Consumer and workstation NVIDIA GPUs from **Maxwell through Blackwell** (GTX 900 / 1000, RTX 2000 / 3000 / 4000 / 5000 series; verified across GTX TITAN X, GTX 1080 Ti, RTX 2080 Ti, RTX 3060 Ti, RTX 4060 Ti, RTX 5060 Ti, and RTX 5090).
  - Pre-Maxwell (Kepler and older) and datacenter-only GPUs (A100/H100/B200/etc.) are out of scope.
  - Hardware video decoding (NVDEC: H.264, HEVC, HEVC 10-bit, VP9, VP9 10-bit, and AV1 where supported by hardware) requires **Turing (RTX 2000 / GTX 1600) or newer**; older GPUs run cleanly without hardware video decode.
- **Host kernel modules:** Supports both NVIDIA's open and closed kernel modules across driver branches **550 through 621** via exact per-version ABI profiles.
- **Android targets:** `x86_64` and 32-bit `i686` (`x86_64-linux-android` and `i686-linux-android`, Android 13 / API 33), plus host Linux `x86_64` for development and testing.

## Repository layout

Each Rust component is split into raw C bindings (`*-sys`), pure `unsafe`-free logic (`*-logic`), and a small FFI boundary crate:

| Path | What it does |
|---|---|
| `rm/`, `rm-core/`, `rm-abi/`, `rm-sys/`, `nv-ffi/` | Shared Rust RM backend (`libnv_bionic_native.so`) that talks to `/dev/nvidia*` via NVIDIA's RM ioctl interface, plus shared panic guards and ABI profiles |
| `video/` | Pure-Rust NVDEC hardware video bitstream and frame management (H.264, HEVC, VP9, AV1) |
| `nvkmd-rm/`, `nvkmd-rm-logic/`, `nvkmd-sys/`, `nvkmd-harness/` | Rust implementation of Mesa NVK's `nvkmd` kernel-driver interface |
| `nvrm-gallium/`, `nvrm-logic/`, `nvrm-sys/` | Rust Gallium OpenGL ES driver (`libgallium_dri_nvrm.so`), opt-in alternative to ANGLE |
| `hal/`, `hal-logic/`, `hal-sys/` | Android Vulkan HAL (`vulkan.nvidia.so`) handling native/hardware buffers, sync fences, and compute-based ASTC & ETC2 texture emulation |
| `gralloc/`, `gralloc-logic/`, `gralloc-sys/` | Gralloc wrapper (`libgbm_mesa_wrapper.so`) and patches for `minigbm` |
| `codec2/`, `codec2-logic/`, `codec2-sys/`, `media/` | Android Codec2 hardware video decoder service, capability XML generator (`nvc2-xmlgen`), and minimal C++ Codec2/HIDL glue |
| `mesa/` | Pinned Mesa (NVK/NAK/NIL) build scripts, patch stack, and GL/Vulkan tests |
| `libdrm/`, `android/` | Source-built bionic `libdrm` and pinned Android build inputs (NDK, AOSP headers, link stubs) |
| `tests/`, `tools/` | Rust Vulkan/HAL/gralloc/media test harnesses and build/profiling utilities |

## Building & testing

Dependencies are vendored in `vendor/` for offline, reproducible Cargo builds.

To build the entire stack for host Linux and Android (`x86_64` and `i686`):

```sh
./build.sh
```

To run the Rust test suite and lints:

```sh
cargo fmt --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo deny check
```

To build and run the Vulkan and HAL hardware tests on a local NVIDIA GPU:

```sh
python3 tests/vulkan/build.py
python3 tests/vulkan/run.py --target all --rust-profile release --run
```

## Contributing

- **Rust coding standard:** Every crate in the workspace follows [RUST.md](RUST.md).
- **Adding a new NVIDIA driver version:** When NVIDIA releases a new kernel module version, see [docs/adding-driver-version.md](docs/adding-driver-version.md) to generate and verify its ABI profile with `rm/tools/driver-profile.py`.

## License

MIT — see [LICENSE](LICENSE). Third-party components (Mesa, minigbm, libdrm, AOSP headers) keep their respective upstream licenses.
