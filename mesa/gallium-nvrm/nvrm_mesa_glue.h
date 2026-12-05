/* SPDX-License-Identifier: MIT
 *
 * Non-inline wrappers around Mesa header static-inline functions and macros
 * that cannot be called directly across the C ABI from Rust. Contains no
 * driver state, logic, or policy.
 */
#ifndef NVRM_MESA_GLUE_H
#define NVRM_MESA_GLUE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nv_device_info.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/blob.h"
#include "util/disk_cache.h"
#include "util/mesa-blake3.h"
#include "util/u_queue.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

/* nv_device_info.h */
void nvrm_mesa_dev_info_init_shared_mem_sizes(struct nv_device_info *info);

/* util/u_cpu_detect.h */
unsigned nvrm_mesa_nr_cpus(void);

/* util/disk_cache.h + util/mesa-blake3.h + util/hex.h + util/disk_cache_os.h */
bool nvrm_mesa_disk_cache_build_id_hex(void *fn, char out[BLAKE3_HEX_LEN]);
bool nvrm_mesa_disk_cache_path_init_failed(const struct disk_cache *cache);

/* util/u_queue.h */
bool nvrm_mesa_util_queue_is_initialized(const struct util_queue *queue);
void nvrm_mesa_util_queue_fence_init(struct util_queue_fence *fence);
void nvrm_mesa_util_queue_fence_destroy(struct util_queue_fence *fence);
void nvrm_mesa_util_queue_fence_wait(struct util_queue_fence *fence);
bool nvrm_mesa_util_queue_fence_is_signalled(struct util_queue_fence *fence);

/* util/u_inlines.h */
bool nvrm_mesa_pipe_reference(struct pipe_reference *ptr, struct pipe_reference *reference);
void nvrm_mesa_pipe_resource_reference(struct pipe_resource **dst, struct pipe_resource *src);
void nvrm_mesa_pipe_sampler_view_reference(struct pipe_sampler_view **dst,
                                           struct pipe_sampler_view *src);
void nvrm_mesa_pipe_so_target_reference(struct pipe_stream_output_target **dst,
                                        struct pipe_stream_output_target *src);
void nvrm_mesa_pipe_vertex_buffer_reference(struct pipe_vertex_buffer *dst,
                                            const struct pipe_vertex_buffer *src);
void nvrm_mesa_pipe_vertex_buffer_unreference(struct pipe_vertex_buffer *dst);
struct pipe_resource *nvrm_mesa_pipe_buffer_create(struct pipe_screen *screen,
                                                   unsigned bind,
                                                   enum pipe_resource_usage usage,
                                                   unsigned size);
void nvrm_mesa_u_default_resource_release(struct pipe_context *pipe, struct pipe_resource *pres);
void nvrm_mesa_u_default_sampler_view_release(struct pipe_context *pctx,
                                              struct pipe_sampler_view *view);

/* util/format/u_format.h + util/format_srgb.h + util/format/format_utils.h */
enum pipe_format nvrm_mesa_format_get_depth_only(enum pipe_format format);
unsigned nvrm_mesa_format_get_num_planes(enum pipe_format format);
uint8_t nvrm_mesa_linear_float_to_srgb_8unorm(float x);
uint8_t nvrm_mesa_float_to_unorm8(float x);

/* util/blob.h */
void nvrm_mesa_blob_finish(struct blob *blob);

/* compiler/nir/nir.h + compiler/nir/nir_builder.h */
void nvrm_mesa_nir_log_shader(nir_shader *shader, bool error);
bool nvrm_mesa_nir_shader_instructions_pass(nir_shader *shader, nir_instr_pass_cb pass,
                                            nir_metadata preserved, void *cb_data);
bool nvrm_mesa_nir_shader_intrinsics_pass(nir_shader *shader, nir_intrinsic_pass_cb pass,
                                          nir_metadata preserved, void *cb_data);
void nvrm_mesa_nir_foreach_shader_in_var(nir_shader *shader,
                                         void (*cb)(nir_variable *var, void *data),
                                         void *data);
void nvrm_mesa_nir_set_cursor_before_instr(nir_builder *b, nir_instr *instr);
nir_def *nvrm_mesa_nir_imm_int(nir_builder *b, int x);
nir_def *nvrm_mesa_nir_imm_zero(nir_builder *b, unsigned num_components, unsigned bit_size);
nir_def *nvrm_mesa_nir_iadd(nir_builder *b, nir_def *x, nir_def *y);
nir_def *nvrm_mesa_nir_iadd_imm(nir_builder *b, nir_def *x, uint64_t y);
nir_def *nvrm_mesa_nir_imul_imm(nir_builder *b, nir_def *x, uint64_t y);
nir_def *nvrm_mesa_nir_isub(nir_builder *b, nir_def *x, nir_def *y);
nir_def *nvrm_mesa_nir_iand(nir_builder *b, nir_def *x, nir_def *y);
nir_def *nvrm_mesa_nir_ult(nir_builder *b, nir_def *x, nir_def *y);
nir_def *nvrm_mesa_nir_uge(nir_builder *b, nir_def *x, nir_def *y);
nir_def *nvrm_mesa_nir_u2u64(nir_builder *b, nir_def *x);
nir_def *nvrm_mesa_nir_u2uN(nir_builder *b, nir_def *x, unsigned bit_size);
nir_def *nvrm_mesa_nir_pack_64_2x32_split(nir_builder *b, nir_def *lo, nir_def *hi);
nir_def *nvrm_mesa_nir_channel(nir_builder *b, nir_def *v, unsigned c);
nir_def *nvrm_mesa_nir_ldc_nv(nir_builder *b, unsigned num_components, unsigned bit_size,
                              nir_def *index, nir_def *offset,
                              enum gl_access_qualifier access,
                              unsigned align_mul, unsigned align_offset);
nir_def *nvrm_mesa_nir_load_global(nir_builder *b, unsigned num_components, unsigned bit_size,
                                   nir_def *addr, enum gl_access_qualifier access,
                                   unsigned align_mul, unsigned align_offset);
void nvrm_mesa_nir_store_global(nir_builder *b, nir_def *val, nir_def *addr,
                                unsigned write_mask, enum gl_access_qualifier access,
                                unsigned align_mul, unsigned align_offset);
nir_def *nvrm_mesa_nir_global_atomic(nir_builder *b, unsigned bit_size,
                                     nir_def *addr, nir_def *data, nir_atomic_op op);
nir_def *nvrm_mesa_nir_global_atomic_swap(nir_builder *b, unsigned bit_size,
                                          nir_def *addr, nir_def *cmp, nir_def *data,
                                          nir_atomic_op op);
bool nvrm_mesa_nir_src_is_const(nir_src src);
uint64_t nvrm_mesa_nir_src_as_uint(nir_src src);
int nvrm_mesa_nir_tex_src_index(const nir_tex_instr *tex, nir_tex_src_type src_type);
enum gl_access_qualifier nvrm_mesa_nir_intrin_access(const nir_intrinsic_instr *intr);
unsigned nvrm_mesa_nir_intrin_align_mul(const nir_intrinsic_instr *intr);
unsigned nvrm_mesa_nir_intrin_align_offset(const nir_intrinsic_instr *intr);
unsigned nvrm_mesa_nir_intrin_write_mask(const nir_intrinsic_instr *intr);
nir_atomic_op nvrm_mesa_nir_intrin_atomic_op(const nir_intrinsic_instr *intr);
enum glsl_sampler_dim nvrm_mesa_nir_intrin_image_dim(const nir_intrinsic_instr *intr);
bool nvrm_mesa_nir_intrin_has_range_base(const nir_intrinsic_instr *intr);
int nvrm_mesa_nir_intrin_range_base(const nir_intrinsic_instr *intr);

#endif
