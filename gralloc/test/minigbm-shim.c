/* SPDX-License-Identifier: MIT
 * Thin C wrapper over minigbm's host-compiled drv.h / gbm_mesa_driver C/C++ internals
 * for the Rust import-lock-test binary. Kept in C because minigbm's struct driver,
 * struct bo, struct drv_import_fd_data and BO_USE_* / BO_MAP_* macros live inside
 * patched third-party C/C++ sources (build/minigbm).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdint.h>
#include <string.h>
#include <sys/mman.h>

#include "drv.h"

struct mg_layout {
	uint32_t width;
	uint32_t height;
	uint32_t format;
	uint32_t num_planes;
	uint32_t strides[4];
	uint32_t offsets[4];
	uint64_t modifier;
	uint64_t use_flags;
	uint64_t total_size;
};

uint64_t mg_use_hw_video_decoder(void)
{
	return BO_USE_HW_VIDEO_DECODER;
}

struct driver *mg_drv_create(int fd)
{
	return drv_create(fd);
}

void mg_drv_destroy(struct driver *drv)
{
	drv_destroy(drv);
}

struct bo *mg_bo_create(struct driver *drv, uint32_t width, uint32_t height, uint32_t format,
			uint64_t use_flags, struct mg_layout *out_layout, int out_fds[4])
{
	struct bo *bo = drv_bo_create(drv, width, height, format, use_flags);
	if (!bo)
		return NULL;
	memset(out_layout, 0, sizeof(*out_layout));
	out_layout->width = width;
	out_layout->height = height;
	out_layout->format = format;
	out_layout->use_flags = use_flags;
	out_layout->num_planes = (uint32_t)drv_bo_get_num_planes(bo);
	out_layout->modifier = drv_bo_get_format_modifier(bo);
	out_layout->total_size = drv_bo_get_total_size(bo);
	for (uint32_t p = 0; p < out_layout->num_planes && p < 4; p++) {
		out_layout->strides[p] = drv_bo_get_plane_stride(bo, p);
		out_layout->offsets[p] = drv_bo_get_plane_offset(bo, p);
		out_fds[p] = drv_bo_get_plane_fd(bo, p);
	}
	return bo;
}

struct bo *mg_bo_import(struct driver *drv, const struct mg_layout *layout, const int fds[4])
{
	struct drv_import_fd_data data;
	memset(&data, 0, sizeof(data));
	for (uint32_t p = 0; p < layout->num_planes && p < DRV_MAX_PLANES && p < 4; p++) {
		data.fds[p] = fds[p];
		data.strides[p] = layout->strides[p];
		data.offsets[p] = layout->offsets[p];
	}
	data.format_modifier = layout->modifier;
	data.width = layout->width;
	data.height = layout->height;
	data.format = layout->format;
	data.use_flags = layout->use_flags;
	return drv_bo_import(drv, &data);
}

void *mg_bo_map(struct bo *bo, uint32_t width, uint32_t height, int read_write,
		struct mapping **out_mapping)
{
	struct rectangle rect = { 0, 0, width, height };
	uint32_t flags = read_write ? BO_MAP_READ_WRITE : BO_MAP_READ;
	void *addr = drv_bo_map(bo, &rect, flags, out_mapping, 0);
	return addr == MAP_FAILED ? NULL : addr;
}

void mg_bo_unmap(struct bo *bo, struct mapping *mapping)
{
	drv_bo_unmap(bo, mapping);
}

void mg_bo_destroy(struct bo *bo)
{
	drv_bo_destroy(bo);
}
