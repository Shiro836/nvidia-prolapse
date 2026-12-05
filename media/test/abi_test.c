/* SPDX-License-Identifier: MIT
 * C-header ABI check for media/core/nv_c2_core.h against libcodec2.a (RUST.md §4).
 */
#include "nv_c2_core.h"

#include <stddef.h>
#include <stdio.h>

#define CHECK_SIZE(field, type)                                                              \
    do {                                                                                     \
        if (s.field != sizeof(struct type)) {                                                \
            fprintf(stderr, "ABI size mismatch for %s: C=%zu Rust=%zu\n", #type,             \
                    sizeof(struct type), s.field);                                           \
            fail++;                                                                          \
        }                                                                                    \
    } while (0)

int main(void)
{
    int fail = 0;
    const struct NvC2AbiSizes s = nv_c2_abi_sizes();

    CHECK_SIZE(caps, NvC2Caps);
    CHECK_SIZE(codec_entry, NvC2CodecEntry);
    CHECK_SIZE(store_info, NvC2StoreInfo);
    CHECK_SIZE(profile_level_list, NvC2ProfileLevelList);
    CHECK_SIZE(pixel_format_list, NvC2PixelFormatList);
    CHECK_SIZE(color_aspects, NvC2ColorAspects);
    CHECK_SIZE(hdr_static, NvC2HdrStatic);
    CHECK_SIZE(block_fetch_params, NvC2BlockFetchParams);
    CHECK_SIZE(gralloc_handle, NvC2GrallocHandle);
    CHECK_SIZE(target, NvC2Target);
    CHECK_SIZE(output_buffer, NvC2OutputBuffer);
    CHECK_SIZE(picture, NvC2Picture);
    CHECK_SIZE(hdr_metadata, NvC2HdrMetadata);
    CHECK_SIZE(output, NvC2Output);
    CHECK_SIZE(decoder_config, NvC2DecoderConfig);
    CHECK_SIZE(pool_callbacks, NvC2PoolCallbacks);

    if (nv_c2_max_input_size(320, 240) != NVC2_MIN_INPUT_BUFFER_SIZE) {
        fprintf(stderr, "nv_c2_max_input_size mismatch\n");
        fail++;
    }
    if (nv_c2_wait_fence(-1, NVC2_COPY_FENCE_TIMEOUT_MS) != 0) {
        fprintf(stderr, "nv_c2_wait_fence(-1) mismatch\n");
        fail++;
    }
    if (fail != 0) {
        fprintf(stderr, "abi_test: %d check(s) FAILED\n", fail);
        return 1;
    }
    printf("abi_test: all 16 struct sizes and C ABI checks passed\n");
    return 0;
}
