# vulkan.nvidia.so: the Android Vulkan HAL over NVIDIA's own Vulkan ICD (Rust cdylib).
#
#   out/host/vulkan.nvidia.so      glibc/x86_64, dlopens /usr/lib/libEGL_nvidia.so.0 (or $NVHAL_ICD)
#   out/android/vulkan.nvidia.so   NDK r30, API 33, x86_64 (/vendor_extra/lib64/hw/)
#   out/android32/vulkan.nvidia.so NDK r30, API 33, i686 (/vendor_extra/lib/hw/)
#   out/host32/vulkan.nvidia.so    glibc/i686 (when i686-unknown-linux-gnu target is installed)
#
# `make` builds host + android + android32 and runs `check` (exported-symbol contract).
# `make coverage` checks every VkImage-carrying command in vk.xml against the Rust intercept tables.
# `make test` runs the host real-GPU tests; `make hal-fence-check` verifies sync_fd export ordering.

.DEFAULT_GOAL := all
NDK      ?= /opt/android-ndk
TC       := $(NDK)/toolchains/llvm/prebuilt/linux-x86_64
NDK_CC   := $(TC)/bin/x86_64-linux-android33-clang
NDK_CC32 := $(TC)/bin/i686-linux-android33-clang
READELF  := $(TC)/bin/llvm-readelf
HOSTCC   ?= gcc
HOSTCXX  ?= g++
CARGO    ?= cargo
PYTHON   := python3 -I
VKXML    ?= /usr/share/vulkan/registry/vk.xml
HOST_VKINC ?= /usr/include/vulkan
NDK_VKINC  := $(TC)/sysroot/usr/include/vulkan
GEN_HDRS := --header-dir $(HOST_VKINC) --header-dir $(NDK_VKINC)

RUST_TARGET_DIR := out/rust-target
RUST_SRCS := Cargo.toml build.rs vulkan.nvidia.ver src/etc2_decoder.comp tools/astc-luts-gen.cpp \
             $(wildcard src/*.rs) \
             ../hal-logic/Cargo.toml $(wildcard ../hal-logic/src/*.rs) \
             ../hal-sys/Cargo.toml $(wildcard ../hal-sys/src/*.rs)

# ---- Mesa (ASTC/ETC2 decoder inputs and CPU test references) ----
MESA     ?= ../build/mesa-git
MESA_SHA := 0b97dcdd9424fce130054e1972a610b765644003
MESA_TAG := mesa-25.2.0
MESA_URL := https://gitlab.freedesktop.org/mesa/mesa.git
GLSLANG  ?= glslangValidator
SPIRV_VAL ?= spirv-val
ETC2_REF_DEPS := $(wildcard test/etc2-ref/*.h test/etc2-ref/util/*.h) out/gen/mesa/src/mesa/main/texcompress_etc.c \
                 out/gen/mesa/src/util/format/texcompress_etc_tmp.h

# Extract pinned Mesa files directly from the git object store.
out/gen/mesa/%: | out/gen
	@mkdir -p $(dir $@)
	@git -C $(MESA) cat-file -e $(MESA_SHA):$* 2>/dev/null || { echo "Mesa $(MESA_TAG) ($(MESA_SHA)) is not in $(MESA)." \
	    "Remedy: git clone --filter=blob:none --no-checkout $(MESA_URL) $(MESA) && git -C $(MESA) fetch origin" \
	    "$(MESA_TAG) (or set MESA=<a clone that has $(MESA_SHA)>)" >&2; exit 1; }
	git -C $(MESA) show $(MESA_SHA):$* > $@.tmp && mv $@.tmp $@

HERE       := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
PREFIX_MAP := -ffile-prefix-map=$(HERE)=hal

.PHONY: all host android android32 host32 check coverage test test32 driver-check syncfd-check hal-fence-check clean
all: host android android32 check
host: out/host/vulkan.nvidia.so out/host/anb-roundtrip out/host/ahb-roundtrip out/host/ext-duplicates \
      out/host/ext-duplicates-asan out/host/loader-pd out/host/astc-roundtrip out/host/etc2-roundtrip out/host/ahb-yuv
android: out/android/vulkan.nvidia.so out/android/ext-duplicates
android32: out/android32/vulkan.nvidia.so out/android32/ext-duplicates
host32: out/host32/vulkan.nvidia.so out/host32/anb-roundtrip out/host32/ahb-roundtrip out/host32/ext-duplicates \
        out/host32/ext-duplicates-asan out/host32/loader-pd out/host32/astc-roundtrip out/host32/etc2-roundtrip

out/host out/android out/android32 out/host32 out/gen:
	mkdir -p $@

# VkImage coverage gate against vk.xml + Rust registry table check.
coverage: tools/vkimage-coverage.py tools/image-hidden-exts.txt src/lib.rs src/imgxlate.rs $(VKXML) | out/gen
	$(PYTHON) tools/vkimage-coverage.py --xml $(VKXML) --hal-rs src/lib.rs --hal-rs src/imgxlate.rs \
	    --hidden tools/image-hidden-exts.txt $(GEN_HDRS) --rust-out out/gen/registry_check.rs --report

out/host/vulkan.nvidia.so: $(RUST_SRCS) Makefile | out/host
	MESA="$(abspath $(MESA))" GLSLANG="$(GLSLANG)" SPIRV_VAL="$(SPIRV_VAL)" HOSTCXX="$(HOSTCXX)" \
	    $(CARGO) build --offline --locked --release -p hal --manifest-path ../Cargo.toml \
	    --target-dir $(RUST_TARGET_DIR)
	cp -f $(RUST_TARGET_DIR)/release/libvulkan_nvidia.so $@

out/android/vulkan.nvidia.so: $(RUST_SRCS) Makefile | out/android
	MESA="$(abspath $(MESA))" GLSLANG="$(GLSLANG)" SPIRV_VAL="$(SPIRV_VAL)" HOSTCXX="$(HOSTCXX)" \
	    CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER="$(NDK_CC)" \
	    $(CARGO) build --offline --locked --release -p hal --manifest-path ../Cargo.toml \
	    --target x86_64-linux-android --target-dir $(RUST_TARGET_DIR)
	cp -f $(RUST_TARGET_DIR)/x86_64-linux-android/release/libvulkan_nvidia.so $@

out/android32/vulkan.nvidia.so: $(RUST_SRCS) Makefile | out/android32
	MESA="$(abspath $(MESA))" GLSLANG="$(GLSLANG)" SPIRV_VAL="$(SPIRV_VAL)" HOSTCXX="$(HOSTCXX)" \
	    CARGO_TARGET_I686_LINUX_ANDROID_LINKER="$(NDK_CC32)" \
	    $(CARGO) build --offline --locked --release -p hal --manifest-path ../Cargo.toml \
	    --target i686-linux-android --target-dir $(RUST_TARGET_DIR)
	cp -f $(RUST_TARGET_DIR)/i686-linux-android/release/libvulkan_nvidia.so $@

out/host32/vulkan.nvidia.so: $(RUST_SRCS) Makefile | out/host32
	MESA="$(abspath $(MESA))" GLSLANG="$(GLSLANG)" SPIRV_VAL="$(SPIRV_VAL)" HOSTCXX="$(HOSTCXX)" \
	    CARGO_TARGET_I686_UNKNOWN_LINUX_GNU_LINKER="$(HOSTCC)" RUSTFLAGS="-Clink-arg=-m32" \
	    $(CARGO) build --offline --locked --release -p hal --manifest-path ../Cargo.toml \
	    --target i686-unknown-linux-gnu --target-dir $(RUST_TARGET_DIR)
	cp -f $(RUST_TARGET_DIR)/i686-unknown-linux-gnu/release/libvulkan_nvidia.so $@

TEST_CFLAGS := -std=c11 -D_GNU_SOURCE -DVK_NO_PROTOTYPES -DVK_USE_PLATFORM_ANDROID_KHR -O1 -g $(PREFIX_MAP) -Wall -Wextra -Werror \
               -Isrc -Iinclude/host -Iinclude/android -Iinclude/minigbm

out/android32/ext-duplicates: test/ext-duplicates.c $(wildcard include/android/*/*.h) | out/android32
	$(NDK_CC32) $(TEST_CFLAGS) -o $@ test/ext-duplicates.c -ldl

out/host32/anb-roundtrip: test/anb-roundtrip.c include/minigbm/cros_gralloc_handle.h $(wildcard include/android/*/*.h) | out/host32
	$(HOSTCC) -m32 $(TEST_CFLAGS) -o $@ test/anb-roundtrip.c -ldl
out/host32/loader-pd: test/loader-pd.c $(wildcard include/android/*/*.h) | out/host32
	$(HOSTCC) -m32 $(TEST_CFLAGS) -o $@ test/loader-pd.c -ldl
out/host32/ahb-roundtrip: test/ahb-roundtrip.c src/nvhal_ahb.h include/host/android/hardware_buffer.h \
                          include/minigbm/cros_gralloc_handle.h | out/host32
	$(HOSTCC) -m32 $(TEST_CFLAGS) -rdynamic -o $@ test/ahb-roundtrip.c -ldl
out/host32/ext-duplicates: test/ext-duplicates.c $(wildcard include/android/*/*.h) | out/host32
	$(HOSTCC) -m32 $(TEST_CFLAGS) -o $@ test/ext-duplicates.c -ldl
out/host32/ext-duplicates-asan: test/ext-duplicates.c $(wildcard include/android/*/*.h) | out/host32
	$(HOSTCC) -m32 $(TEST_CFLAGS) -fsanitize=address -fno-omit-frame-pointer -o $@ test/ext-duplicates.c -ldl
out/host32/astc-ref.o: test/astc-ref.cpp $(wildcard test/astc-ref/*.h test/astc-ref/util/*.h) \
                       out/gen/mesa/src/mesa/main/texcompress_astc.cpp | out/host32
	$(HOSTCXX) -m32 -std=c++17 -O1 -g $(PREFIX_MAP) -Itest/astc-ref -Iout/gen/mesa/src/mesa/main -c -o $@ test/astc-ref.cpp
out/host32/astc-roundtrip: test/astc-roundtrip.c out/host32/astc-ref.o out/gen/astc_sample_spv.h \
                           $(wildcard include/android/*/*.h) | out/host32
	$(HOSTCC) -m32 $(TEST_CFLAGS) -Iout/gen -o $@ test/astc-roundtrip.c out/host32/astc-ref.o -ldl -lstdc++
out/host32/etc2-ref.o: test/etc2-ref.c $(ETC2_REF_DEPS) | out/host32
	$(HOSTCC) -m32 $(ETC2_REF_CFLAGS) -c -o $@ test/etc2-ref.c
out/host32/etc2-roundtrip: test/etc2-roundtrip.c out/host32/etc2-ref.o out/gen/etc2_sample_spv.h \
                           $(wildcard include/android/*/*.h) | out/host32
	$(HOSTCC) -m32 $(TEST_CFLAGS) -Iout/gen -o $@ test/etc2-roundtrip.c out/host32/etc2-ref.o -ldl

out/host/anb-roundtrip: test/anb-roundtrip.c include/minigbm/cros_gralloc_handle.h $(wildcard include/android/*/*.h) | out/host
	$(HOSTCC) $(TEST_CFLAGS) -o $@ test/anb-roundtrip.c -ldl

out/host/loader-pd: test/loader-pd.c $(wildcard include/android/*/*.h) | out/host
	$(HOSTCC) $(TEST_CFLAGS) -o $@ test/loader-pd.c -ldl

out/host/syncfd-probe: test/syncfd-probe.c | out/host
	$(HOSTCC) $(TEST_CFLAGS) -o $@ test/syncfd-probe.c -ldl
out/host/vk-first-wait: test/vk-first-wait.c $(wildcard include/android/*/*.h) | out/host
	$(HOSTCC) $(TEST_CFLAGS) -o $@ test/vk-first-wait.c -ldl -lpthread

# ASTC emulation pixel test reference (Mesa CPU decoder + test sampling shader).
out/gen/astc_sample_spv.h: test/astc-sample.comp | out/gen
	$(GLSLANG) -V -S comp -x -o $@ $<
out/host/astc-ref.o: test/astc-ref.cpp $(wildcard test/astc-ref/*.h test/astc-ref/util/*.h) \
                     out/gen/mesa/src/mesa/main/texcompress_astc.cpp | out/host
	$(HOSTCXX) -std=c++17 -O1 -g $(PREFIX_MAP) -Itest/astc-ref -Iout/gen/mesa/src/mesa/main -c -o $@ test/astc-ref.cpp
out/host/astc-roundtrip: test/astc-roundtrip.c out/host/astc-ref.o out/gen/astc_sample_spv.h \
                         $(wildcard include/android/*/*.h) | out/host
	$(HOSTCC) $(TEST_CFLAGS) -Iout/gen -o $@ test/astc-roundtrip.c out/host/astc-ref.o -ldl -lstdc++

# ETC2/EAC emulation pixel test reference (Mesa CPU decoder + test sampling shader).
ETC2_REF_CFLAGS := -std=c11 -O1 -g $(PREFIX_MAP) -Wall -Wextra -Werror -Itest/etc2-ref -Iout/gen/mesa/src \
                   -Iout/gen/mesa/src/mesa/main
out/gen/etc2_sample_spv.h: test/etc2-sample.comp | out/gen
	$(GLSLANG) -V -S comp -x -o $@ $<
out/host/etc2-ref.o: test/etc2-ref.c $(ETC2_REF_DEPS) | out/host
	$(HOSTCC) $(ETC2_REF_CFLAGS) -c -o $@ test/etc2-ref.c
out/host/etc2-roundtrip: test/etc2-roundtrip.c out/host/etc2-ref.o out/gen/etc2_sample_spv.h \
                         $(wildcard include/android/*/*.h) | out/host
	$(HOSTCC) $(TEST_CFLAGS) -Iout/gen -o $@ test/etc2-roundtrip.c out/host/etc2-ref.o -ldl

# -rdynamic: the HAL finds the fake AHardwareBuffer table (nvhal_test_ahb_fns) with dlsym(RTLD_DEFAULT).
out/host/ahb-roundtrip: test/ahb-roundtrip.c src/nvhal_ahb.h include/host/android/hardware_buffer.h \
                        include/minigbm/cros_gralloc_handle.h | out/host
	$(HOSTCC) $(TEST_CFLAGS) -rdynamic -o $@ test/ahb-roundtrip.c -ldl

out/gen/ahb_yuv_spv.h: test/ahb-yuv.comp | out/gen
	$(GLSLANG) -V --target-env vulkan1.1 -o out/gen/ahb-yuv.spv $<
	$(SPIRV_VAL) --target-env vulkan1.1 out/gen/ahb-yuv.spv
	$(GLSLANG) -V --target-env vulkan1.1 --vn ahb_yuv_spv -o $@ $<
out/host/ahb-yuv: test/ahb-yuv.c out/gen/ahb_yuv_spv.h src/nvhal_ahb.h include/host/android/hardware_buffer.h \
                  include/minigbm/cros_gralloc_handle.h | out/host
	$(HOSTCC) $(TEST_CFLAGS) -Iout/gen -rdynamic -o $@ test/ahb-yuv.c -ldl -lm

out/host/ext-duplicates: test/ext-duplicates.c $(wildcard include/android/*/*.h) | out/host
	$(HOSTCC) $(TEST_CFLAGS) -o $@ test/ext-duplicates.c -ldl
out/host/ext-duplicates-asan: test/ext-duplicates.c $(wildcard include/android/*/*.h) | out/host
	$(HOSTCC) $(TEST_CFLAGS) -fsanitize=address -fno-omit-frame-pointer -o $@ test/ext-duplicates.c -ldl
out/android/ext-duplicates: test/ext-duplicates.c $(wildcard include/android/*/*.h) | out/android
	$(NDK_CC) $(TEST_CFLAGS) -o $@ test/ext-duplicates.c -ldl

check: out/android/vulkan.nvidia.so out/android32/vulkan.nvidia.so out/host/vulkan.nvidia.so tools/check-exports.py
	$(PYTHON) tools/check-exports.py --readelf $(READELF) --allow-needed liblog.so,libdl.so,libc.so \
	    out/android/vulkan.nvidia.so
	$(PYTHON) tools/check-exports.py --readelf $(READELF) --allow-needed liblog.so,libdl.so,libc.so --hmi-size 128 \
	    out/android32/vulkan.nvidia.so
	$(PYTHON) tools/check-exports.py --readelf $(READELF) --allow-needed libgcc_s.so.1,libc.so.6,ld-linux-x86-64.so.2 \
	    out/host/vulkan.nvidia.so
	@if rustup target list --installed 2>/dev/null | grep -qx i686-unknown-linux-gnu; then \
	    $(MAKE) out/host32/vulkan.nvidia.so && \
	    $(PYTHON) tools/check-exports.py --readelf $(READELF) --allow-needed libgcc_s.so.1,libc.so.6,ld-linux.so.2 --hmi-size 128 \
	        out/host32/vulkan.nvidia.so; \
	fi

VKFW_MODES := sem-export fence-export hal-seq hal-seq-m1first fence-import-cpu no-import sem-export-warm fence-export-warm \
              hal-seq-warm mq-fresh-g1 mq-warm-g0-use-g1 mq-warm-g1-use-g1 mq-warm-g0-use-g15 mq-fresh-c0 mq-warm-g0-use-c0 \
              mq-warm-all-use-c0 mq-warm-all-use-g1 warm-qidle warm-didle warm-thread warm-q2 sem-warm sem-warm-sem-export
VKFW_ICD ?= /usr/lib/libEGL_nvidia.so.0
DRIVER_CHECK_ROUNDS ?= 10
HAL_FENCE_ROUNDS ?= 20

driver-check: out/host/vk-first-wait
	@fail=0; for m in $(VKFW_MODES); do \
	    out=$$(DISPLAY= WAYLAND_DISPLAY= ./out/host/vk-first-wait --icd $(VKFW_ICD) --mode $$m --rounds $(DRIVER_CHECK_ROUNDS) \
	        --fills 60 --timestamps); rc=$$?; echo "$$out" | tail -1; [ $$rc -eq 0 ] || fail=1; done; exit $$fail

syncfd-check: out/host/syncfd-probe
	DISPLAY= WAYLAND_DISPLAY= ./out/host/syncfd-probe --icd $(VKFW_ICD)

hal-fence-check: out/host/vulkan.nvidia.so out/host/vk-first-wait
	@fail=0; run() { out=$$(DISPLAY= WAYLAND_DISPLAY= ./out/host/vk-first-wait --hal out/host/vulkan.nvidia.so \
	        --rounds $(HAL_FENCE_ROUNDS) --fills 60 --timestamps "$$@"); rc=$$?; echo "$$out" | tail -1 | sed "s/\$$/ [$$*]/"; \
	        [ $$rc -eq 0 ] || fail=1; }; \
	    for m in $(VKFW_MODES); do run --mode $$m; done; \
	    run --mode sem-export --no-fence-ext --no-anb; run --mode sem-warm-sem-export --no-fence-ext --no-anb; exit $$fail

test: out/host/vulkan.nvidia.so out/host/anb-roundtrip out/host/ahb-roundtrip out/host/ext-duplicates-asan \
      out/host/loader-pd out/host/astc-roundtrip out/host/etc2-roundtrip out/host/ahb-yuv
	DISPLAY= WAYLAND_DISPLAY= ASAN_OPTIONS=detect_leaks=0 ./out/host/ext-duplicates-asan --hal out/host/vulkan.nvidia.so --dup 3
	DISPLAY= WAYLAND_DISPLAY= ASAN_OPTIONS=detect_leaks=0 ./out/host/ext-duplicates-asan --icd /usr/lib/libEGL_nvidia.so.0 --dup 3
	DISPLAY= WAYLAND_DISPLAY= ./out/host/anb-roundtrip out/host/vulkan.nvidia.so
	DISPLAY= WAYLAND_DISPLAY= ./out/host/anb-roundtrip out/host/vulkan.nvidia.so --api 1.0
	DISPLAY= WAYLAND_DISPLAY= ./out/host/anb-roundtrip out/host/vulkan.nvidia.so --linear
	DISPLAY= WAYLAND_DISPLAY= ./out/host/ahb-roundtrip out/host/vulkan.nvidia.so
	DISPLAY= WAYLAND_DISPLAY= ./out/host/ahb-roundtrip out/host/vulkan.nvidia.so --linear
	DISPLAY= WAYLAND_DISPLAY= ./out/host/ahb-roundtrip out/host/vulkan.nvidia.so --api 1.0
	DISPLAY= WAYLAND_DISPLAY= ./out/host/ahb-yuv out/host/vulkan.nvidia.so
	DISPLAY= WAYLAND_DISPLAY= ./out/host/loader-pd out/host/vulkan.nvidia.so
	DISPLAY= WAYLAND_DISPLAY= ./out/host/astc-roundtrip out/host/vulkan.nvidia.so
	DISPLAY= WAYLAND_DISPLAY= ./out/host/astc-roundtrip out/host/vulkan.nvidia.so --api 1.0
	DISPLAY= WAYLAND_DISPLAY= ./out/host/etc2-roundtrip out/host/vulkan.nvidia.so
	DISPLAY= WAYLAND_DISPLAY= ./out/host/etc2-roundtrip out/host/vulkan.nvidia.so --api 1.0

ICD32 ?= /usr/lib32/libEGL_nvidia.so.0
test32: out/host32/vulkan.nvidia.so out/host32/anb-roundtrip out/host32/ahb-roundtrip out/host32/ext-duplicates-asan \
        out/host32/loader-pd out/host32/astc-roundtrip out/host32/etc2-roundtrip
	DISPLAY= WAYLAND_DISPLAY= ASAN_OPTIONS=detect_leaks=0 ./out/host32/ext-duplicates-asan --hal out/host32/vulkan.nvidia.so --dup 3
	DISPLAY= WAYLAND_DISPLAY= ASAN_OPTIONS=detect_leaks=0 ./out/host32/ext-duplicates-asan --icd $(ICD32) --dup 3
	DISPLAY= WAYLAND_DISPLAY= ./out/host32/anb-roundtrip out/host32/vulkan.nvidia.so
	DISPLAY= WAYLAND_DISPLAY= ./out/host32/anb-roundtrip out/host32/vulkan.nvidia.so --api 1.0
	DISPLAY= WAYLAND_DISPLAY= ./out/host32/anb-roundtrip out/host32/vulkan.nvidia.so --linear
	DISPLAY= WAYLAND_DISPLAY= ./out/host32/ahb-roundtrip out/host32/vulkan.nvidia.so
	DISPLAY= WAYLAND_DISPLAY= ./out/host32/ahb-roundtrip out/host32/vulkan.nvidia.so --linear
	DISPLAY= WAYLAND_DISPLAY= ./out/host32/ahb-roundtrip out/host32/vulkan.nvidia.so --api 1.0
	DISPLAY= WAYLAND_DISPLAY= ./out/host32/loader-pd out/host32/vulkan.nvidia.so
	DISPLAY= WAYLAND_DISPLAY= ./out/host32/astc-roundtrip out/host32/vulkan.nvidia.so
	DISPLAY= WAYLAND_DISPLAY= ./out/host32/astc-roundtrip out/host32/vulkan.nvidia.so --api 1.0
	DISPLAY= WAYLAND_DISPLAY= ./out/host32/etc2-roundtrip out/host32/vulkan.nvidia.so
	DISPLAY= WAYLAND_DISPLAY= ./out/host32/etc2-roundtrip out/host32/vulkan.nvidia.so --api 1.0

clean:
	rm -rf out
