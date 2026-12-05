/* SPDX-License-Identifier: MIT
 *
 * Non-inline wrappers around Mesa header static-inline functions and macros
 * that cannot be called directly across the C ABI from Rust. Contains no
 * driver state, logic, or policy.
 */
#include "nvrm_mesa_glue.h"

#include "util/disk_cache_os.h"
#include "util/format/format_utils.h"
#include "util/format/u_format.h"
#include "util/format_srgb.h"
#include "util/hex.h"
#include "util/u_cpu_detect.h"
#include "util/u_inlines.h"

/* nv_device_info.h: nv_device_info_init_shared_mem_sizes */
void nvrm_mesa_dev_info_init_shared_mem_sizes(struct nv_device_info *info) { nv_device_info_init_shared_mem_sizes(info); }

/* util/u_cpu_detect.h: util_get_cpu_caps */
unsigned nvrm_mesa_nr_cpus(void) { return util_get_cpu_caps()->nr_cpus; }

/* util/disk_cache.h: disk_cache_get_function_identifier, util/mesa-blake3.h, util/hex.h */
bool nvrm_mesa_disk_cache_build_id_hex(void *fn, char out[BLAKE3_HEX_LEN])
{
   blake3_hasher ctx;
   unsigned char digest[BLAKE3_KEY_LEN];
   _mesa_blake3_init(&ctx);
   if (!disk_cache_get_function_identifier(fn, &ctx))
      return false;
   _mesa_blake3_final(&ctx, digest);
   mesa_bytes_to_hex(out, digest, BLAKE3_KEY_LEN);
   return true;
}

/* util/disk_cache_os.h: struct disk_cache::path_init_failed */
bool nvrm_mesa_disk_cache_path_init_failed(const struct disk_cache *cache) { return cache->path_init_failed; }

/* util/u_queue.h */
bool nvrm_mesa_util_queue_is_initialized(const struct util_queue *queue) { return util_queue_is_initialized(queue); }
void nvrm_mesa_util_queue_fence_init(struct util_queue_fence *fence) { util_queue_fence_init(fence); }
void nvrm_mesa_util_queue_fence_destroy(struct util_queue_fence *fence) { util_queue_fence_destroy(fence); }
void nvrm_mesa_util_queue_fence_wait(struct util_queue_fence *fence) { util_queue_fence_wait(fence); }
bool nvrm_mesa_util_queue_fence_is_signalled(struct util_queue_fence *fence) { return util_queue_fence_is_signalled(fence); }

/* util/u_inlines.h */
bool nvrm_mesa_pipe_reference(struct pipe_reference *ptr, struct pipe_reference *reference) { return pipe_reference(ptr, reference); }
void nvrm_mesa_pipe_resource_reference(struct pipe_resource **dst, struct pipe_resource *src) { pipe_resource_reference(dst, src); }
void nvrm_mesa_pipe_sampler_view_reference(struct pipe_sampler_view **dst, struct pipe_sampler_view *src) { pipe_sampler_view_reference(dst, src); }
void nvrm_mesa_pipe_so_target_reference(struct pipe_stream_output_target **dst, struct pipe_stream_output_target *src) { pipe_so_target_reference(dst, src); }
void nvrm_mesa_pipe_vertex_buffer_reference(struct pipe_vertex_buffer *dst, const struct pipe_vertex_buffer *src) { pipe_vertex_buffer_reference(dst, src); }
void nvrm_mesa_pipe_vertex_buffer_unreference(struct pipe_vertex_buffer *dst) { pipe_vertex_buffer_unreference(dst); }
struct pipe_resource *nvrm_mesa_pipe_buffer_create(struct pipe_screen *screen, unsigned bind, enum pipe_resource_usage usage, unsigned size) { return pipe_buffer_create(screen, bind, usage, size); }
void nvrm_mesa_u_default_resource_release(struct pipe_context *pipe, struct pipe_resource *pres) { u_default_resource_release(pipe, pres); }
void nvrm_mesa_u_default_sampler_view_release(struct pipe_context *pctx, struct pipe_sampler_view *view) { u_default_sampler_view_release(pctx, view); }

/* util/format/u_format.h, util/format_srgb.h, util/format/format_utils.h */
enum pipe_format nvrm_mesa_format_get_depth_only(enum pipe_format format) { return util_format_get_depth_only(format); }
unsigned nvrm_mesa_format_get_num_planes(enum pipe_format format) { return util_format_get_num_planes(format); }
uint8_t nvrm_mesa_linear_float_to_srgb_8unorm(float x) { return util_format_linear_float_to_srgb_8unorm(x); }
uint8_t nvrm_mesa_float_to_unorm8(float x) { return (uint8_t)_mesa_float_to_unorm(x, 8); }

/* util/blob.h */
void nvrm_mesa_blob_finish(struct blob *blob) { blob_finish(blob); }

/* compiler/nir/nir.h + compiler/nir/nir_builder.h */
void nvrm_mesa_nir_log_shader(nir_shader *shader, bool error) { if (error) nir_log_shadere(shader); else nir_log_shaderi(shader); }
bool nvrm_mesa_nir_shader_instructions_pass(nir_shader *shader, nir_instr_pass_cb pass, nir_metadata preserved, void *cb_data) { return nir_shader_instructions_pass(shader, pass, preserved, cb_data); }
bool nvrm_mesa_nir_shader_intrinsics_pass(nir_shader *shader, nir_intrinsic_pass_cb pass, nir_metadata preserved, void *cb_data) { return nir_shader_intrinsics_pass(shader, pass, preserved, cb_data); }
void nvrm_mesa_nir_foreach_shader_in_var(nir_shader *shader, void (*cb)(nir_variable *var, void *data), void *data) { nir_foreach_shader_in_variable(var, shader) cb(var, data); }
void nvrm_mesa_nir_set_cursor_before_instr(nir_builder *b, nir_instr *instr) { b->cursor = nir_before_instr(instr); }
nir_def *nvrm_mesa_nir_imm_int(nir_builder *b, int x) { return nir_imm_int(b, x); }
nir_def *nvrm_mesa_nir_imm_zero(nir_builder *b, unsigned num_components, unsigned bit_size) { return nir_imm_zero(b, num_components, bit_size); }
nir_def *nvrm_mesa_nir_iadd(nir_builder *b, nir_def *x, nir_def *y) { return nir_iadd(b, x, y); }
nir_def *nvrm_mesa_nir_iadd_imm(nir_builder *b, nir_def *x, uint64_t y) { return nir_iadd_imm(b, x, y); }
nir_def *nvrm_mesa_nir_imul_imm(nir_builder *b, nir_def *x, uint64_t y) { return nir_imul_imm(b, x, y); }
nir_def *nvrm_mesa_nir_isub(nir_builder *b, nir_def *x, nir_def *y) { return nir_isub(b, x, y); }
nir_def *nvrm_mesa_nir_iand(nir_builder *b, nir_def *x, nir_def *y) { return nir_iand(b, x, y); }
nir_def *nvrm_mesa_nir_ult(nir_builder *b, nir_def *x, nir_def *y) { return nir_ult(b, x, y); }
nir_def *nvrm_mesa_nir_uge(nir_builder *b, nir_def *x, nir_def *y) { return nir_uge(b, x, y); }
nir_def *nvrm_mesa_nir_u2u64(nir_builder *b, nir_def *x) { return nir_u2u64(b, x); }
nir_def *nvrm_mesa_nir_u2uN(nir_builder *b, nir_def *x, unsigned bit_size) { return nir_u2uN(b, x, bit_size); }
nir_def *nvrm_mesa_nir_pack_64_2x32_split(nir_builder *b, nir_def *lo, nir_def *hi) { return nir_pack_64_2x32_split(b, lo, hi); }
nir_def *nvrm_mesa_nir_channel(nir_builder *b, nir_def *v, unsigned c) { return nir_channel(b, v, c); }
nir_def *nvrm_mesa_nir_ldc_nv(nir_builder *b, unsigned num_components, unsigned bit_size, nir_def *index, nir_def *offset, enum gl_access_qualifier access, unsigned align_mul, unsigned align_offset) { return nir_ldc_nv(b, num_components, bit_size, index, offset, .access = access, .align_mul = align_mul, .align_offset = align_offset); }
nir_def *nvrm_mesa_nir_load_global(nir_builder *b, unsigned num_components, unsigned bit_size, nir_def *addr, enum gl_access_qualifier access, unsigned align_mul, unsigned align_offset) { return nir_build_load_global(b, num_components, bit_size, addr, .access = access, .align_mul = align_mul, .align_offset = align_offset); }
void nvrm_mesa_nir_store_global(nir_builder *b, nir_def *val, nir_def *addr, unsigned write_mask, enum gl_access_qualifier access, unsigned align_mul, unsigned align_offset) { nir_build_store_global(b, val, addr, .write_mask = write_mask, .access = access, .align_mul = align_mul, .align_offset = align_offset); }
nir_def *nvrm_mesa_nir_global_atomic(nir_builder *b, unsigned bit_size, nir_def *addr, nir_def *data, nir_atomic_op op) { return nir_global_atomic(b, bit_size, addr, data, .atomic_op = op); }
nir_def *nvrm_mesa_nir_global_atomic_swap(nir_builder *b, unsigned bit_size, nir_def *addr, nir_def *cmp, nir_def *data, nir_atomic_op op) { return nir_global_atomic_swap(b, bit_size, addr, cmp, data, .atomic_op = op); }
bool nvrm_mesa_nir_src_is_const(nir_src src) { return nir_src_is_const(src); }
uint64_t nvrm_mesa_nir_src_as_uint(nir_src src) { return nir_src_as_uint(src); }
int nvrm_mesa_nir_tex_src_index(const nir_tex_instr *tex, nir_tex_src_type src_type) { return nir_tex_instr_src_index(tex, src_type); }
enum gl_access_qualifier nvrm_mesa_nir_intrin_access(const nir_intrinsic_instr *intr) { return nir_intrinsic_access(intr); }
unsigned nvrm_mesa_nir_intrin_align_mul(const nir_intrinsic_instr *intr) { return nir_intrinsic_align_mul(intr); }
unsigned nvrm_mesa_nir_intrin_align_offset(const nir_intrinsic_instr *intr) { return nir_intrinsic_align_offset(intr); }
unsigned nvrm_mesa_nir_intrin_write_mask(const nir_intrinsic_instr *intr) { return nir_intrinsic_write_mask(intr); }
nir_atomic_op nvrm_mesa_nir_intrin_atomic_op(const nir_intrinsic_instr *intr) { return nir_intrinsic_atomic_op(intr); }
enum glsl_sampler_dim nvrm_mesa_nir_intrin_image_dim(const nir_intrinsic_instr *intr) { return nir_intrinsic_image_dim(intr); }
bool nvrm_mesa_nir_intrin_has_range_base(const nir_intrinsic_instr *intr) { return nir_intrinsic_has_range_base(intr); }
int nvrm_mesa_nir_intrin_range_base(const nir_intrinsic_instr *intr) { return nir_intrinsic_range_base(intr); }
