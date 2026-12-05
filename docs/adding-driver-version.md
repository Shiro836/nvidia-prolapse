# Adding an NVIDIA driver version

The RM backend selects wire layouts and constants by exact driver version match (`rm/src/compat_data.rs`). It never interpolates across branches or point releases. Each supported release is measured by compiling the public headers of [`NVIDIA/open-gpu-kernel-modules`](https://github.com/NVIDIA/open-gpu-kernel-modules) for both `-m32` and `-m64` and asserting every struct size, field offset, field length, and constant matches across both ABIs.

## Prerequisites

- Python 3.10+
- `cc` (GCC or Clang) with 32-bit multilib C headers (`-m32` and `-m64`), `objcopy`, and `readelf`
- A clean git clone of `NVIDIA/open-gpu-kernel-modules` (a sparse clone of the header directories is enough)

Sparse-cloning only the header trees keeps the download small:

```sh
git clone --filter=blob:none --no-checkout \
  https://github.com/NVIDIA/open-gpu-kernel-modules.git /tmp/ogkm
git -C /tmp/ogkm sparse-checkout init --cone
git -C /tmp/ogkm sparse-checkout set \
  src/common/sdk/nvidia/inc \
  src/common/inc \
  src/nvidia/arch/nvalloc/unix/include \
  kernel-open/common/inc \
  src/nvidia-modeset/kapi/interface \
  src/nvidia-modeset/interface \
  kernel-open/nvidia-drm \
  src/common/unix/common/inc
```

## 1. Check for unprofiled upstream releases

```sh
rm/tools/driver-profile.py check-upstream
```

## 2. Probe the exact release tag

Run the compiler probe against a clean OGKM checkout at the exact tag (pass `--checkout` to detach-checkout the tag automatically, or check out the tag manually first):

```sh
rm/tools/driver-profile.py probe --ogkm /tmp/ogkm --tag <VERSION> --checkout
```

This discovers struct members from DWARF info, compiles and dumps `.measure` for both `-m32` and `-m64`, asserts `m32 == m64`, writes `rm/tools/profiles/<VERSION>/probe.tsv` and `rm/tools/profiles/<VERSION>/meta.json`, and prints the diff against canonical (`615.71.09`) and existing profiles.

Inspect the printed diff carefully:
- If the tag matches an existing profile, no struct or constant changed.
- If a struct gained, moved, resized, or removed a field, or a constant changed, check `rm/src/compat.rs` to verify how `pack`/`unpack` and `require_constant` handle it and add a targeted unit test for the changed layout.

## 3. Apply profiles to `compat_data.rs`

```sh
rm/tools/driver-profile.py apply
```

This rebuilds `rm/src/compat_data.rs` and `rm/tools/compat-provenance.json` from the historical tags plus every checked-in directory under `rm/tools/profiles/`.

## 4. Update tests and verify

1. Update the exact membership counts and version list in `rm/src/compat.rs` tests.
2. Re-verify every checked-in profile against the pinned OGKM commit and confirm generated files are in sync:

```sh
rm/tools/driver-profile.py apply --check
rm/tools/driver-profile.py verify --ogkm /tmp/ogkm --all --checkout
```

3. Run the workspace checks:

```sh
cargo fmt --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked
cargo deny check
```
