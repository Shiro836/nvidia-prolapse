# SPDX-License-Identifier: MIT
# nvrm: Rust Gallium driver over the native RM backend (nv_rm.h), NAK and nil.
nvrm_rust_lib = get_option('nvrm-rust-lib')
if nvrm_rust_lib == ''
  error('nvrm-rust-lib must name libnvrm_gallium.a, the Rust nvrm Gallium driver')
endif

files_libnvrm = files(
  'nvrm_mesa_glue.c',
  'nvrm_mesa_glue.h',
  'nvrm_public.h',
)

libnvrm = static_library(
  'nvrm',
  files_libnvrm,
  include_directories : [
    inc_src, inc_include, inc_gallium, inc_gallium_aux,
    include_directories('../../../nouveau/vulkan/nvkmd/rm'),
  ],
  gnu_symbol_visibility : 'hidden',
  dependencies : [
    dep_libdrm, idep_mesautil, idep_nir_headers, idep_nvidia_headers,
    idep_nak, idep_nil, idep_nouveau_mme,
  ],
)

driver_nvrm = declare_dependency(
  compile_args : '-DGALLIUM_NVRM',
  link_with : [libnvrm],
  dependencies : [
    dep_libdrm, idep_mesautil, idep_nir_headers, idep_nvidia_headers,
    idep_nak, idep_nil, idep_nouveau_mme,
  ],
  link_args : [
    nvrm_rust_lib,
    '-Wl,--exclude-libs,libnvrm_gallium.a',
    '-lnv_bionic_native',
  ],
)
