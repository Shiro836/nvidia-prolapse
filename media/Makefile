# media/ — NVDEC hardware decoding for Android (Codec2 vendor HAL)
#
#   make test           -> Rust codec2-logic + codec2 unit tests, C ABI layout check, XML validation
#   make xmlgen         -> out/host/nvc2-xmlgen (Rust binary linked against GNU libnv_bionic_native)
#   make xmlgen-android -> out/android/nvc2-xmlgen (bionic ELF64, dynamic-linking libnv_bionic_native.so)
#   make realtest       -> Rust codec2 core on the real GPU, one codec
#   make realtest-all   -> every codec and output layout against ffmpeg-generated streams
#   make smoke          -> tiny committed streams with pinned hashes (media gate; no ffmpeg)
#   make c2-smoke       -> out/android/c2_smoke (bionic, MediaCodec ByteBuffer client for the guest)
#   make android        -> out/android/libcodec2.a (x86_64-linux-android staticlib)
#   make android-c2     -> out/android/c2obj/*.o (Codec2 thin C++ shim, compile check)
#
# nv_video.h is the backend's fixed ABI (rm/video/nv_video.h); core/nv_c2_core.h is generated
# from codec2/src/abi.rs by media/gen-c2-header.py.

R        := ..
NDK      ?= $(R)/build/android-work/ndk/android-ndk-r29
NDK_BIN  := $(NDK)/toolchains/llvm/prebuilt/linux-x86_64/bin
NDK_CXX  ?= $(NDK_BIN)/x86_64-linux-android33-clang++
NDK_CC   := $(patsubst %++,%,$(NDK_CXX))
HOST_CC  ?= cc
HOST_CXX ?= g++
CARGO    ?= cargo
NV_VIDEO_INC ?= $(R)/rm/video
NV_VIDEO_LIB ?=
NV_VIDEO_ANDROID_LIB ?=

RUST_TARGET_DIR := $(CURDIR)/out/rust-target
MEDIA_TEST_TARGET_DIR := $(CURDIR)/out/rust-tests-target
HOST_STATICLIB  := $(RUST_TARGET_DIR)/release/libcodec2.a
ANDROID_STATICLIB := $(RUST_TARGET_DIR)/x86_64-linux-android/release-staticlib/libcodec2.a

WARN := -Wall -Wextra -Werror
CXXFLAGS_COMMON := -std=c++17 -O2 -g $(WARN) -Icore -I$(NV_VIDEO_INC)
CORE_HDRS := core/nv_c2_core.h $(NV_VIDEO_INC)/nv_video.h
RUST_SRCS := $(wildcard $(R)/codec2/src/*.rs $(R)/codec2/src/bin/*.rs $(R)/codec2/Cargo.toml \
             $(R)/codec2-logic/src/*.rs $(R)/codec2-logic/Cargo.toml \
             $(R)/codec2-sys/src/*.rs $(R)/codec2-sys/Cargo.toml)
MEDIA_TEST_SRCS := $(wildcard tests-rs/Cargo.toml tests-rs/src/*.rs tests-rs/src/bin/*.rs)

all: test

$(HOST_STATICLIB): $(RUST_SRCS) Makefile
	@mkdir -p $(RUST_TARGET_DIR)
	$(CARGO) build --offline --manifest-path $(R)/Cargo.toml --target-dir $(RUST_TARGET_DIR) \
		--release -p codec2 --lib

out/host/abi_test: $(HOST_STATICLIB) core/nv_c2_core.h test/abi_test.c Makefile
	@mkdir -p $(@D)
	$(HOST_CC) -std=c11 -O2 -g $(WARN) -Wl,--gc-sections -Icore -o $@ test/abi_test.c $(HOST_STATICLIB) -lpthread -ldl -lm

test: out/host/abi_test
	@mkdir -p out/host
	NVC2_WRITE_TEST_XML_DIR=$(CURDIR)/out/host $(CARGO) test --offline --manifest-path $(R)/Cargo.toml \
		--target-dir $(RUST_TARGET_DIR) -p codec2-logic -p codec2
	./out/host/abi_test
	python3 -I test/validate_xml.py out/host/media_codecs_c2.xml
	python3 -I test/validate_xml.py --no-decoders out/host/media_codecs_c2.none.xml
	python3 -I test/validate_xml.py --no-decoders out/host/media_codecs_c2.unsupported.xml

# Linker flags forwarded into rustc for dynamic linking against libnv_bionic_native.so.
XMLGEN_HOST_RUSTFLAGS = $(foreach f,$(NV_VIDEO_LIB),-C link-arg=$(f))
XMLGEN_ANDROID_RUSTFLAGS = $(foreach f,$(NV_VIDEO_ANDROID_LIB),-C link-arg=$(f))

xmlgen: out/host/nvc2-xmlgen
out/host/nvc2-xmlgen: $(RUST_SRCS) Makefile
	@test -n "$(NV_VIDEO_LIB)" || { echo "NV_VIDEO_LIB= the GNU build of the nv_video backend (libnv_bionic_native GNU)"; exit 1; }
	@mkdir -p $(@D) $(RUST_TARGET_DIR)
	RUSTFLAGS="$(XMLGEN_HOST_RUSTFLAGS)" $(CARGO) build --offline --manifest-path $(R)/Cargo.toml \
		--target-dir $(RUST_TARGET_DIR) --release -p codec2 --bin nvc2-xmlgen
	install -m 0755 $(RUST_TARGET_DIR)/release/nvc2-xmlgen $@

# Bionic build of nvc2-xmlgen for the release's install-time gate (packaging/native/build-gate.py):
# run through the image's linker64 against the shipped libnv_bionic_native.so, no compiler on the user's host.
#   make xmlgen-android NV_VIDEO_ANDROID_LIB="-L<dir of the x86_64-linux-android release lib> -lnv_bionic_native"
xmlgen-android: out/android/nvc2-xmlgen
out/android/nvc2-xmlgen: $(RUST_SRCS) Makefile
	@test -n "$(NV_VIDEO_ANDROID_LIB)" || { echo "NV_VIDEO_ANDROID_LIB= the x86_64 Android build of the nv_video backend"; exit 1; }
	@mkdir -p $(@D) $(RUST_TARGET_DIR)
	CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER="$(NDK_CC)" \
	RUSTFLAGS="$(XMLGEN_ANDROID_RUSTFLAGS)" $(CARGO) build --offline --manifest-path $(R)/Cargo.toml \
		--target-dir $(RUST_TARGET_DIR) --release --target x86_64-linux-android -p codec2 --bin nvc2-xmlgen
	install -m 0755 $(RUST_TARGET_DIR)/x86_64-linux-android/release/nvc2-xmlgen $@

# Real GPU: the Rust codec2 core on the GNU nv_video backend, compared byte for byte with
# an FFmpeg software-decoder reference or pinned hashes.
realtest: out/host/real_codec_test
	./out/host/real_codec_test $(CODEC) $(STREAM) $(REF) $(W) $(H) $(POOL)
out/host/real_codec_test: $(RUST_SRCS) $(MEDIA_TEST_SRCS) Makefile
	@test -n "$(NV_VIDEO_LIB)" || { echo "NV_VIDEO_LIB= the GNU build of the nv_video backend"; exit 1; }
	@mkdir -p $(@D) $(MEDIA_TEST_TARGET_DIR)
	RUSTFLAGS="$(XMLGEN_HOST_RUSTFLAGS)" $(CARGO) build --offline --locked --manifest-path $(R)/Cargo.toml \
		--target-dir $(MEDIA_TEST_TARGET_DIR) --release -p media-tests --bin real_codec_test
	install -m 0755 $(MEDIA_TEST_TARGET_DIR)/release/real_codec_test $@

realtest-all: out/host/real_codec_test
	bash test/run-real-tests.sh

smoke: out/host/real_codec_test
	bash test/decode-smoke.sh

c2-smoke: out/android/c2_smoke
out/android/c2_smoke: $(MEDIA_TEST_SRCS) Makefile
	@mkdir -p $(@D) $(MEDIA_TEST_TARGET_DIR)
	CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER="$(NDK_CC)" \
	RUSTFLAGS="-C link-arg=-lmediandk -C link-arg=-llog" \
	$(CARGO) build --offline --locked --manifest-path $(R)/Cargo.toml \
		--target-dir $(MEDIA_TEST_TARGET_DIR) --release --target x86_64-linux-android \
		-p media-tests --bin c2_smoke
	install -m 0755 $(MEDIA_TEST_TARGET_DIR)/x86_64-linux-android/release/c2_smoke $@

android: out/android/libcodec2.a
out/android/libcodec2.a: $(RUST_SRCS) Makefile
	@mkdir -p $(@D) $(RUST_TARGET_DIR)
	CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER="$(NDK_CC)" \
	$(CARGO) build --offline --manifest-path $(R)/Cargo.toml --target-dir $(RUST_TARGET_DIR) \
		--profile release-staticlib --target x86_64-linux-android -p codec2 --lib
	cp $(ANDROID_STATICLIB) $@

# Codec2 thin C++ shim, compile check (link needs the vendor Codec2 libraries built by vndk/build.sh).
HWDEPS := $(R)/build/android-work/deps
AV     ?= $(R)/build/media-c2/av
C2_INC := -isystem $(R)/android/libcxx-override -Icore -I$(NV_VIDEO_INC) \
          -isystem $(AV)/media/codec2/core/include -isystem $(AV)/media/codec2/vndk/include \
          -isystem $(AV)/media/codec2/components/base/include -isystem $(AV)/media/libstagefright/foundation/include \
          -isystem $(R)/build/minigbm/cros_gralloc -isystem $(R)/build/minigbm \
          -isystem $(HWDEPS)/aosp_system_core/libcutils/include -isystem $(HWDEPS)/aosp_system_core/libutils/include \
          -isystem $(HWDEPS)/aosp_system_core/libsystem/include -isystem $(HWDEPS)/android_system_logging/liblog/include \
          -isystem $(HWDEPS)/aosp_frameworks_native/libs/nativewindow/include \
          -isystem $(HWDEPS)/aosp_frameworks_native/libs/nativebase/include \
          -isystem $(HWDEPS)/aosp_frameworks_native/libs/arect/include -isystem $(HWDEPS)/aosp_libbase/include \
          -isystem $(HWDEPS)/aosp_libhardware/include
C2_FLAGS := -std=c++17 -O2 -g -fPIC -fno-exceptions -D__ANDROID_VNDK__ -DANDROID -Wall -Wextra -Werror \
            -Wno-unused-parameter -Wno-invalid-specialization $(C2_INC)
android-c2: out/android/c2obj/NvC2Component.o out/android/c2obj/SimpleC2Interface.o
out/android/c2obj/NvC2Component.o: c2/NvC2Component.cpp c2/NvC2Component.h $(CORE_HDRS) Makefile
	@mkdir -p $(@D)
	$(NDK_CXX) $(C2_FLAGS) -c $< -o $@
out/android/c2obj/SimpleC2Interface.o: $(AV)/media/codec2/components/base/SimpleC2Interface.cpp Makefile
	@mkdir -p $(@D)
	$(NDK_CXX) $(C2_FLAGS) -Wno-error -c $< -o $@

clean:
	rm -rf out

.PHONY: all test xmlgen xmlgen-android realtest realtest-all smoke c2-smoke android android-c2 clean
