/* SPDX-License-Identifier: MIT */
/* The Mesa Gallium, NIR, NAK, NIL, MME and libdrm interfaces used by nvrm-gallium,
 * for mesa/gen-nvrm-bindings.py. */
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <unistd.h>
#include <xf86drm.h>

#include "nvrm_mesa_glue.h"

#include "nak.h"
#include "nil.h"
#include "mme_builder.h"
#include "frontend/winsys_handle.h"
#include "drm-uapi/drm_fourcc.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_serialize.h"
#include "nir/tgsi_to_nir.h"
#include "util/cache_ops.h"
#include "util/format/u_format.h"
#include "util/log.h"
#include "util/os_file.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "util/u_blitter.h"
#include "util/u_debug.h"
#include "util/u_framebuffer.h"
#include "util/u_sample_positions.h"
#include "util/u_screen.h"
#include "util/u_transfer.h"
#include "util/u_upload_mgr.h"
#include "util/vma.h"

/* NVIDIA hardware class IDs referenced by nvrm. */
#include "cl906f.h"
#include "cl9097.h"
#include "cl90b5.h"
#include "cl90c0.h"
#include "cla097.h"
#include "cla0c0.h"
#include "clb097.h"
#include "clb0c0.h"
#include "clb197.h"
#include "clb1c0.h"
#include "clc097.h"
#include "clc197.h"
#include "clc1b5.h"
#include "clc397.h"
#include "clc3c0.h"
#include "clc597.h"
#include "clc5c0.h"
#include "clc6c0.h"
#include "clc797.h"
#include "clc86f.h"
#include "clcab5.h"
#include "clcb97.h"
#include "clcbc0.h"
#include "clcd97.h"
#include "clcdc0.h"
#include "clce97.h"
