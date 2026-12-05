// SPDX-License-Identifier: MIT
//! Host stock EGL/GLES3 verifier (`EGL_EXT_platform_device` + `EGL_EXT_image_dma_buf_import`)
//! loaded dynamically from `libEGL.so.1` and `libGLESv2.so.2`.

use std::ffi::{CStr, c_char, c_void};
use std::mem::zeroed;
use std::os::fd::RawFd;
use std::ptr;

use nv_rm_core::conv::const_u32_from_usize;
use vk_probes::dl::DynLib;
use vk_test_sys::{
    EGL_CONTEXT_MAJOR_VERSION, EGL_DMA_BUF_PLANE0_FD_EXT, EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,
    EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT, EGL_DMA_BUF_PLANE0_OFFSET_EXT,
    EGL_DMA_BUF_PLANE0_PITCH_EXT, EGL_DRM_RENDER_NODE_FILE_EXT, EGL_HEIGHT, EGL_LINUX_DMA_BUF_EXT,
    EGL_LINUX_DRM_FOURCC_EXT, EGL_NONE, EGL_OPENGL_ES_API, EGL_PLATFORM_DEVICE_EXT, EGL_WIDTH,
    EGLBoolean, EGLConfig, EGLContext, EGLDeviceEXT, EGLDisplay, EGLImageKHR, EGLSurface, EGLenum,
    EGLint, GL_COLOR_ATTACHMENT0, GL_COLOR_BUFFER_BIT, GL_COMPILE_STATUS, GL_FRAGMENT_SHADER,
    GL_FRAMEBUFFER, GL_FRAMEBUFFER_COMPLETE, GL_LINK_STATUS, GL_NO_ERROR, GL_PACK_ALIGNMENT,
    GL_RENDERER, GL_RGBA, GL_SCISSOR_TEST, GL_TEXTURE_2D, GL_TRIANGLES, GL_UNSIGNED_BYTE,
    GL_VERSION, GL_VERTEX_SHADER, GLbitfield, GLenum, GLfloat, GLint, GLsizei, GLubyte, GLuint,
    PFNEGLCREATEIMAGEKHRPROC, PFNEGLDESTROYIMAGEKHRPROC, PFNEGLGETPLATFORMDISPLAYEXTPROC,
    PFNEGLQUERYDEVICESEXTPROC, PFNEGLQUERYDEVICESTRINGEXTPROC, PFNEGLQUERYDMABUFFORMATSEXTPROC,
    PFNGLEGLIMAGETARGETTEXTURE2DOESPROC, VK_TEST_SYS_DRM_FORMAT_ABGR8888,
    VK_TEST_SYS_DRM_FORMAT_ABGR16161616F, VK_TEST_SYS_DRM_FORMAT_RGB565,
};

use crate::patterns::{Colour, LockFormat, Scene};
use crate::sys_info::fatal;

type EglGetProcAddressFn = unsafe extern "C" fn(*const c_char) -> Option<unsafe extern "C" fn()>;
type EglInitializeFn = unsafe extern "C" fn(EGLDisplay, *mut EGLint, *mut EGLint) -> EGLBoolean;
type EglBindApiFn = unsafe extern "C" fn(EGLenum) -> EGLBoolean;
type EglCreateContextFn =
    unsafe extern "C" fn(EGLDisplay, EGLConfig, EGLContext, *const EGLint) -> EGLContext;
type EglMakeCurrentFn =
    unsafe extern "C" fn(EGLDisplay, EGLSurface, EGLSurface, EGLContext) -> EGLBoolean;
type EglDestroyContextFn = unsafe extern "C" fn(EGLDisplay, EGLContext) -> EGLBoolean;
type EglTerminateFn = unsafe extern "C" fn(EGLDisplay) -> EGLBoolean;
type EglGetErrorFn = unsafe extern "C" fn() -> EGLint;

type GlGetStringFn = unsafe extern "C" fn(GLenum) -> *const GLubyte;
type GlGetErrorFn = unsafe extern "C" fn() -> GLenum;
type GlCreateShaderFn = unsafe extern "C" fn(GLenum) -> GLuint;
type GlShaderSourceFn = unsafe extern "C" fn(GLuint, GLsizei, *const *const c_char, *const GLint);
type GlCompileShaderFn = unsafe extern "C" fn(GLuint);
type GlGetShaderivFn = unsafe extern "C" fn(GLuint, GLenum, *mut GLint);
type GlGetShaderInfoLogFn = unsafe extern "C" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char);
type GlCreateProgramFn = unsafe extern "C" fn() -> GLuint;
type GlAttachShaderFn = unsafe extern "C" fn(GLuint, GLuint);
type GlLinkProgramFn = unsafe extern "C" fn(GLuint);
type GlGetProgramivFn = unsafe extern "C" fn(GLuint, GLenum, *mut GLint);
type GlUseProgramFn = unsafe extern "C" fn(GLuint);
type GlGetUniformLocationFn = unsafe extern "C" fn(GLuint, *const c_char) -> GLint;
type GlUniform4fvFn = unsafe extern "C" fn(GLint, GLsizei, *const GLfloat);
type GlGenTexturesFn = unsafe extern "C" fn(GLsizei, *mut GLuint);
type GlBindTextureFn = unsafe extern "C" fn(GLenum, GLuint);
type GlDeleteTexturesFn = unsafe extern "C" fn(GLsizei, *const GLuint);
type GlGenFramebuffersFn = unsafe extern "C" fn(GLsizei, *mut GLuint);
type GlBindFramebufferFn = unsafe extern "C" fn(GLenum, GLuint);
type GlDeleteFramebuffersFn = unsafe extern "C" fn(GLsizei, *const GLuint);
type GlFramebufferTexture2DFn = unsafe extern "C" fn(GLenum, GLenum, GLenum, GLuint, GLint);
type GlCheckFramebufferStatusFn = unsafe extern "C" fn(GLenum) -> GLenum;
type GlViewportFn = unsafe extern "C" fn(GLint, GLint, GLsizei, GLsizei);
type GlEnableFn = unsafe extern "C" fn(GLenum);
type GlDisableFn = unsafe extern "C" fn(GLenum);
type GlScissorFn = unsafe extern "C" fn(GLint, GLint, GLsizei, GLsizei);
type GlClearColorFn = unsafe extern "C" fn(GLfloat, GLfloat, GLfloat, GLfloat);
type GlClearFn = unsafe extern "C" fn(GLbitfield);
type GlDrawArraysFn = unsafe extern "C" fn(GLenum, GLint, GLsizei);
type GlFinishFn = unsafe extern "C" fn();
type GlPixelStoreiFn = unsafe extern "C" fn(GLenum, GLint);
type GlReadPixelsFn =
    unsafe extern "C" fn(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, *mut c_void);

unsafe fn egl_proc<T: Copy>(get_proc: EglGetProcAddressFn, name: &CStr) -> Option<T> {
    // SAFETY: `name` is NUL-terminated; caller guarantees `T` matches the EGL/GL extension proc.
    let fp = unsafe { get_proc(name.as_ptr()) }?;
    // SAFETY: `Option<fn>` is non-null (`fp`) and `T` is the exact `extern "C" fn` type.
    Some(unsafe { std::mem::transmute_copy(&fp) })
}

struct GlFns {
    get_string: GlGetStringFn,
    get_error: GlGetErrorFn,
    create_shader: GlCreateShaderFn,
    shader_source: GlShaderSourceFn,
    compile_shader: GlCompileShaderFn,
    get_shaderiv: GlGetShaderivFn,
    get_shader_log: GlGetShaderInfoLogFn,
    create_program: GlCreateProgramFn,
    attach_shader: GlAttachShaderFn,
    link_program: GlLinkProgramFn,
    get_programiv: GlGetProgramivFn,
    use_program: GlUseProgramFn,
    get_uniform_loc: GlGetUniformLocationFn,
    uniform_4fv: GlUniform4fvFn,
    gen_textures: GlGenTexturesFn,
    bind_texture: GlBindTextureFn,
    delete_textures: GlDeleteTexturesFn,
    gen_fbs: GlGenFramebuffersFn,
    bind_fb: GlBindFramebufferFn,
    delete_fbs: GlDeleteFramebuffersFn,
    fb_tex2d: GlFramebufferTexture2DFn,
    check_fb: GlCheckFramebufferStatusFn,
    viewport: GlViewportFn,
    enable: GlEnableFn,
    disable: GlDisableFn,
    scissor: GlScissorFn,
    clear_color: GlClearColorFn,
    clear: GlClearFn,
    draw_arrays: GlDrawArraysFn,
    finish: GlFinishFn,
    pixel_storei: GlPixelStoreiFn,
    read_pixels: GlReadPixelsFn,
}

impl GlFns {
    fn load(lib: &DynLib) -> Option<Self> {
        macro_rules! sym {
            ($name:expr) => {{
                // SAFETY: symbol signature matches `<GLES3/gl3.h>`.
                unsafe { lib.dlsym_fn($name) }?
            }};
        }
        Some(Self {
            get_string: sym!(c"glGetString"),
            get_error: sym!(c"glGetError"),
            create_shader: sym!(c"glCreateShader"),
            shader_source: sym!(c"glShaderSource"),
            compile_shader: sym!(c"glCompileShader"),
            get_shaderiv: sym!(c"glGetShaderiv"),
            get_shader_log: sym!(c"glGetShaderInfoLog"),
            create_program: sym!(c"glCreateProgram"),
            attach_shader: sym!(c"glAttachShader"),
            link_program: sym!(c"glLinkProgram"),
            get_programiv: sym!(c"glGetProgramiv"),
            use_program: sym!(c"glUseProgram"),
            get_uniform_loc: sym!(c"glGetUniformLocation"),
            uniform_4fv: sym!(c"glUniform4fv"),
            gen_textures: sym!(c"glGenTextures"),
            bind_texture: sym!(c"glBindTexture"),
            delete_textures: sym!(c"glDeleteTextures"),
            gen_fbs: sym!(c"glGenFramebuffers"),
            bind_fb: sym!(c"glBindFramebuffer"),
            delete_fbs: sym!(c"glDeleteFramebuffers"),
            fb_tex2d: sym!(c"glFramebufferTexture2D"),
            check_fb: sym!(c"glCheckFramebufferStatus"),
            viewport: sym!(c"glViewport"),
            enable: sym!(c"glEnable"),
            disable: sym!(c"glDisable"),
            scissor: sym!(c"glScissor"),
            clear_color: sym!(c"glClearColor"),
            clear: sym!(c"glClear"),
            draw_arrays: sym!(c"glDrawArrays"),
            finish: sym!(c"glFinish"),
            pixel_storei: sym!(c"glPixelStorei"),
            read_pixels: sym!(c"glReadPixels"),
        })
    }
}

/// Imported dma-buf `EGLImage` + `GL_TEXTURE_2D` + FBO handle.
#[derive(Debug)]
pub struct GlImg {
    img: EGLImageKHR,
    tex: GLuint,
    fbo: GLuint,
}

/// Stock EGL/GLES3 context bound to the NVIDIA render node.
#[expect(
    missing_debug_implementations,
    reason = "holds raw EGL/GL handles and function tables"
)]
pub struct GlVerifier {
    _egl_lib: DynLib,
    _gles_lib: DynLib,
    dpy: EGLDisplay,
    ctx: EGLContext,
    prog: GLuint,
    make_current: EglMakeCurrentFn,
    destroy_context: EglDestroyContextFn,
    terminate: EglTerminateFn,
    egl_get_error: EglGetErrorFn,
    create_image: <PFNEGLCREATEIMAGEKHRPROC as OptionFn>::Fn,
    destroy_image: <PFNEGLDESTROYIMAGEKHRPROC as OptionFn>::Fn,
    image_target_tex: <PFNGLEGLIMAGETARGETTEXTURE2DOESPROC as OptionFn>::Fn,
    gl: GlFns,
    /// `GL_RENDERER` string.
    pub renderer: String,
    /// `GL_VERSION` string.
    pub version: String,
    /// Formatted dma-buf support summary (`AB24:yes RG16:yes AB4H:yes`).
    pub dmabuf_formats: String,
}

trait OptionFn {
    type Fn: Copy;
}
impl<F: Copy> OptionFn for Option<F> {
    type Fn = F;
}

impl GlVerifier {
    /// Initializes an EGL/GLES3 surfaceless context on the `EGLDeviceEXT` matching `want_rdev`.
    pub fn open(want_rdev: u64) -> Option<Self> {
        let egl_lib = DynLib::open("libEGL.so.1").ok()?;
        let gles_lib = DynLib::open("libGLESv2.so.2").ok()?;
        let gl = GlFns::load(&gles_lib)?;

        // SAFETY: EGL core function signatures match `<EGL/egl.h>`.
        let get_proc: EglGetProcAddressFn = unsafe { egl_lib.dlsym_fn(c"eglGetProcAddress") }?;
        // SAFETY: matches `<EGL/egl.h>`.
        let egl_init: EglInitializeFn = unsafe { egl_lib.dlsym_fn(c"eglInitialize") }?;
        // SAFETY: matches `<EGL/egl.h>`.
        let bind_api: EglBindApiFn = unsafe { egl_lib.dlsym_fn(c"eglBindAPI") }?;
        // SAFETY: matches `<EGL/egl.h>`.
        let create_ctx: EglCreateContextFn = unsafe { egl_lib.dlsym_fn(c"eglCreateContext") }?;
        // SAFETY: matches `<EGL/egl.h>`.
        let make_current: EglMakeCurrentFn = unsafe { egl_lib.dlsym_fn(c"eglMakeCurrent") }?;
        // SAFETY: matches `<EGL/egl.h>`.
        let destroy_context: EglDestroyContextFn =
            unsafe { egl_lib.dlsym_fn(c"eglDestroyContext") }?;
        // SAFETY: matches `<EGL/egl.h>`.
        let terminate: EglTerminateFn = unsafe { egl_lib.dlsym_fn(c"eglTerminate") }?;
        // SAFETY: matches `<EGL/egl.h>`.
        let egl_get_error: EglGetErrorFn = unsafe { egl_lib.dlsym_fn(c"eglGetError") }?;

        // SAFETY: extension procs match `<EGL/eglext.h>`.
        let qd: <PFNEGLQUERYDEVICESEXTPROC as OptionFn>::Fn =
            unsafe { egl_proc(get_proc, c"eglQueryDevicesEXT") }?;
        // SAFETY: matches `<EGL/eglext.h>`.
        let qs: <PFNEGLQUERYDEVICESTRINGEXTPROC as OptionFn>::Fn =
            unsafe { egl_proc(get_proc, c"eglQueryDeviceStringEXT") }?;
        // SAFETY: matches `<EGL/eglext.h>`.
        let gpd: <PFNEGLGETPLATFORMDISPLAYEXTPROC as OptionFn>::Fn =
            unsafe { egl_proc(get_proc, c"eglGetPlatformDisplayEXT") }?;

        let mut devs: [EGLDeviceEXT; 16] = [ptr::null_mut(); 16];
        let mut ndevs: EGLint = 0;
        // SAFETY: `devs` holds 16 slots.
        if unsafe { qd(16, devs.as_mut_ptr(), &raw mut ndevs) } == 0 {
            return None;
        }
        let mut dpy: EGLDisplay = ptr::null_mut();
        for dev in devs.into_iter().take(usize::try_from(ndevs).unwrap_or(0)) {
            // SAFETY: `dev` came from `eglQueryDevicesEXT`.
            let node = unsafe {
                qs(
                    dev,
                    i32::try_from(EGL_DRM_RENDER_NODE_FILE_EXT).unwrap_or(0),
                )
            };
            if node.is_null() {
                continue;
            }
            let mut st: libc::stat = {
                // SAFETY: plain C struct.
                unsafe { zeroed() }
            };
            // SAFETY: `node` is a NUL-terminated path returned by EGL.
            if unsafe { libc::stat(node, &raw mut st) } != 0 || st.st_rdev != want_rdev {
                continue;
            }
            // SAFETY: `dev` is a valid `EGLDeviceEXT`.
            dpy = unsafe { gpd(EGL_PLATFORM_DEVICE_EXT, dev, ptr::null()) };
            if !dpy.is_null() {
                break;
            }
        }
        if dpy.is_null() {
            return None;
        }
        let mut maj: EGLint = 0;
        let mut min: EGLint = 0;
        // SAFETY: `dpy` is non-null.
        if unsafe { egl_init(dpy, &raw mut maj, &raw mut min) } == 0 {
            return None;
        }
        // SAFETY: selects OpenGL ES API for current thread.
        let _bound: EGLBoolean = unsafe { bind_api(EGL_OPENGL_ES_API) };
        let ca = [
            i32::try_from(EGL_CONTEXT_MAJOR_VERSION).unwrap_or(0),
            3,
            i32::try_from(EGL_NONE).unwrap_or(0),
        ];
        // SAFETY: `dpy` is initialized.
        let ctx = unsafe { create_ctx(dpy, ptr::null_mut(), ptr::null_mut(), ca.as_ptr()) };
        if ctx.is_null() {
            return None;
        }
        // SAFETY: binds surfaceless ES3 context.
        if unsafe { make_current(dpy, ptr::null_mut(), ptr::null_mut(), ctx) } == 0 {
            return None;
        }

        // SAFETY: extension procs match `<EGL/eglext.h>` and `<GLES2/gl2ext.h>`.
        let create_image: <PFNEGLCREATEIMAGEKHRPROC as OptionFn>::Fn =
            unsafe { egl_proc(get_proc, c"eglCreateImageKHR") }?;
        // SAFETY: matches `<EGL/eglext.h>`.
        let destroy_image: <PFNEGLDESTROYIMAGEKHRPROC as OptionFn>::Fn =
            unsafe { egl_proc(get_proc, c"eglDestroyImageKHR") }?;
        // SAFETY: matches `<GLES2/gl2ext.h>`.
        let image_target_tex: <PFNGLEGLIMAGETARGETTEXTURE2DOESPROC as OptionFn>::Fn =
            unsafe { egl_proc(get_proc, c"glEGLImageTargetTexture2DOES") }?;

        let dmabuf_formats = query_dmabuf_formats(get_proc, dpy);
        let prog = compile_program(&gl)?;
        let renderer = gl_string(&gl, GL_RENDERER);
        let version = gl_string(&gl, GL_VERSION);

        Some(Self {
            _egl_lib: egl_lib,
            _gles_lib: gles_lib,
            dpy,
            ctx,
            prog,
            make_current,
            destroy_context,
            terminate,
            egl_get_error,
            create_image,
            destroy_image,
            image_target_tex,
            gl,
            renderer,
            version,
            dmabuf_formats,
        })
    }

    /// Imports `fd` as an `EGLImageKHR` -> `GL_TEXTURE_2D` -> FBO colour attachment.
    ///
    /// # Errors
    /// Returns a diagnostic message when `eglCreateImageKHR`, texture targeting, or FBO setup fails.
    pub fn import_dmabuf(
        &self,
        fd: RawFd,
        width: u32,
        height: u32,
        fmt: LockFormat,
        stride: u32,
        modifier: u64,
    ) -> Result<GlImg, String> {
        let mod_lo = i32::from_ne_bytes(
            u32::try_from(modifier & 0xffff_ffff)
                .unwrap_or(0)
                .to_ne_bytes(),
        );
        let mod_hi = i32::from_ne_bytes(u32::try_from(modifier >> 32).unwrap_or(0).to_ne_bytes());
        let attrs: [EGLint; 17] = [
            i32::try_from(EGL_WIDTH).unwrap_or(0),
            i32::try_from(width).unwrap_or(0),
            i32::try_from(EGL_HEIGHT).unwrap_or(0),
            i32::try_from(height).unwrap_or(0),
            i32::try_from(EGL_LINUX_DRM_FOURCC_EXT).unwrap_or(0),
            i32::from_ne_bytes(fmt.drm.to_ne_bytes()),
            i32::try_from(EGL_DMA_BUF_PLANE0_FD_EXT).unwrap_or(0),
            fd,
            i32::try_from(EGL_DMA_BUF_PLANE0_OFFSET_EXT).unwrap_or(0),
            0,
            i32::try_from(EGL_DMA_BUF_PLANE0_PITCH_EXT).unwrap_or(0),
            i32::try_from(stride).unwrap_or(0),
            i32::try_from(EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT).unwrap_or(0),
            mod_lo,
            i32::try_from(EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT).unwrap_or(0),
            mod_hi,
            i32::try_from(EGL_NONE).unwrap_or(0),
        ];
        // SAFETY: `self.dpy` is live and `attrs` is `EGL_NONE`-terminated.
        let img = unsafe {
            (self.create_image)(
                self.dpy,
                ptr::null_mut(),
                EGL_LINUX_DMA_BUF_EXT,
                ptr::null_mut(),
                attrs.as_ptr(),
            )
        };
        if img.is_null() {
            // SAFETY: reads thread-local EGL error code.
            let err = unsafe { (self.egl_get_error)() };
            return Err(format!("eglCreateImageKHR(dma-buf): 0x{err:x}"));
        }
        // SAFETY: drain pending GL errors before target upload.
        while unsafe { (self.gl.get_error)() } != GL_NO_ERROR {}

        let mut tex: GLuint = 0;
        // SAFETY: GL context is current.
        unsafe { (self.gl.gen_textures)(1, &raw mut tex) };
        // SAFETY: `tex` is valid.
        unsafe { (self.gl.bind_texture)(GL_TEXTURE_2D, tex) };
        // SAFETY: `img` is a valid `EGLImageKHR`.
        unsafe { (self.image_target_tex)(GL_TEXTURE_2D, img) };
        // SAFETY: checks GL error from `glEGLImageTargetTexture2DOES`.
        let err = unsafe { (self.gl.get_error)() };
        if err != GL_NO_ERROR {
            // SAFETY: clean up `tex`.
            unsafe { (self.gl.delete_textures)(1, &raw const tex) };
            // SAFETY: clean up `img`.
            let _ok: EGLBoolean = unsafe { (self.destroy_image)(self.dpy, img) };
            return Err(format!(
                "glEGLImageTargetTexture2DOES(GL_TEXTURE_2D): 0x{err:x}"
            ));
        }

        let mut fbo: GLuint = 0;
        // SAFETY: GL context is current.
        unsafe { (self.gl.gen_fbs)(1, &raw mut fbo) };
        // SAFETY: `fbo` is valid.
        unsafe { (self.gl.bind_fb)(GL_FRAMEBUFFER, fbo) };
        // SAFETY: attaches `tex` as colour attachment 0.
        unsafe { (self.gl.fb_tex2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0) };
        // SAFETY: checks FBO completeness.
        let status = unsafe { (self.gl.check_fb)(GL_FRAMEBUFFER) };
        if status != GL_FRAMEBUFFER_COMPLETE {
            // SAFETY: clean up FBO/tex/img.
            unsafe { (self.gl.bind_fb)(GL_FRAMEBUFFER, 0) };
            // SAFETY: clean up FBO.
            unsafe { (self.gl.delete_fbs)(1, &raw const fbo) };
            // SAFETY: clean up tex.
            unsafe { (self.gl.delete_textures)(1, &raw const tex) };
            // SAFETY: clean up img.
            let _ok: EGLBoolean = unsafe { (self.destroy_image)(self.dpy, img) };
            return Err(format!("FBO incomplete 0x{status:x}"));
        }
        Ok(GlImg { img, tex, fbo })
    }

    /// Destroys a [`GlImg`] created on `self`.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "consumes GlImg handle so callers cannot reuse destroyed EGL/GL objects"
    )]
    pub fn unimport(&self, g: GlImg) {
        // SAFETY: GL context is current.
        unsafe { (self.gl.bind_fb)(GL_FRAMEBUFFER, 0) };
        // SAFETY: `g.fbo` is live.
        unsafe { (self.gl.delete_fbs)(1, &raw const g.fbo) };
        // SAFETY: `g.tex` is live.
        unsafe { (self.gl.delete_textures)(1, &raw const g.tex) };
        // SAFETY: `g.img` is live.
        let _ok: EGLBoolean = unsafe { (self.destroy_image)(self.dpy, g.img) };
    }

    /// Renders `scene.rect_a` (scissored red clear) and `scene.rect_a2` (blue shader triangle).
    pub fn render_scene(&self, g: &GlImg, scene: Scene) -> GLenum {
        let w = GLsizei::try_from(scene.width).unwrap_or(0);
        let h = GLsizei::try_from(scene.height).unwrap_or(0);
        // SAFETY: GL context is current and `g.fbo` is complete.
        unsafe { (self.gl.bind_fb)(GL_FRAMEBUFFER, g.fbo) };
        // SAFETY: sets viewport.
        unsafe { (self.gl.viewport)(0, 0, w, h) };
        // SAFETY: enables scissor test.
        unsafe { (self.gl.enable)(GL_SCISSOR_TEST) };

        if !scene.rect_a.is_empty() {
            let red = Colour::Red.rgba_f32();
            // SAFETY: sets scissor rect.
            unsafe {
                (self.gl.scissor)(
                    GLint::try_from(scene.rect_a.x0).unwrap_or(0),
                    GLint::try_from(scene.rect_a.y0).unwrap_or(0),
                    GLsizei::try_from(scene.rect_a.x1 - scene.rect_a.x0).unwrap_or(0),
                    GLsizei::try_from(scene.rect_a.y1 - scene.rect_a.y0).unwrap_or(0),
                );
            }
            // SAFETY: sets clear colour.
            unsafe { (self.gl.clear_color)(red[0], red[1], red[2], red[3]) };
            // SAFETY: clears scissored colour buffer.
            unsafe { (self.gl.clear)(GL_COLOR_BUFFER_BIT) };
        }
        if !scene.rect_a2.is_empty() {
            let blue = Colour::Blue.rgba_f32();
            // SAFETY: sets scissor rect.
            unsafe {
                (self.gl.scissor)(
                    GLint::try_from(scene.rect_a2.x0).unwrap_or(0),
                    GLint::try_from(scene.rect_a2.y0).unwrap_or(0),
                    GLsizei::try_from(scene.rect_a2.x1 - scene.rect_a2.x0).unwrap_or(0),
                    GLsizei::try_from(scene.rect_a2.y1 - scene.rect_a2.y0).unwrap_or(0),
                );
            }
            // SAFETY: binds linked shader program.
            unsafe { (self.gl.use_program)(self.prog) };
            // SAFETY: queries `col` uniform location.
            let loc = unsafe { (self.gl.get_uniform_loc)(self.prog, c"col".as_ptr()) };
            // SAFETY: uploads `blue` vec4.
            unsafe { (self.gl.uniform_4fv)(loc, 1, blue.as_ptr()) };
            // SAFETY: draws fullscreen triangle.
            unsafe { (self.gl.draw_arrays)(GL_TRIANGLES, 0, 3) };
        }
        // SAFETY: restores scissor state.
        unsafe { (self.gl.disable)(GL_SCISSOR_TEST) };
        // SAFETY: waits for GPU rendering completion.
        unsafe { (self.gl.finish)() };
        // SAFETY: returns accumulated GL error.
        unsafe { (self.gl.get_error)() }
    }

    /// Reads `RGBA8` pixels from the bound FBO of `g` into `dst`.
    pub fn read_rgba8(&self, g: &GlImg, width: u32, height: u32, dst: &mut [u8]) -> GLenum {
        // SAFETY: ensures `g.fbo` is bound before reading pixels.
        unsafe { (self.gl.bind_fb)(GL_FRAMEBUFFER, g.fbo) };
        // SAFETY: sets pack alignment to 1 byte.
        unsafe { (self.gl.pixel_storei)(GL_PACK_ALIGNMENT, 1) };
        // SAFETY: `dst` has at least `width * height * 4` bytes.
        unsafe {
            (self.gl.read_pixels)(
                0,
                0,
                GLsizei::try_from(width).unwrap_or(0),
                GLsizei::try_from(height).unwrap_or(0),
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                dst.as_mut_ptr().cast::<c_void>(),
            );
        }
        // SAFETY: returns accumulated GL error.
        unsafe { (self.gl.get_error)() }
    }
}

impl Drop for GlVerifier {
    fn drop(&mut self) {
        // SAFETY: unbinds current context.
        let _mc: EGLBoolean = unsafe {
            (self.make_current)(self.dpy, ptr::null_mut(), ptr::null_mut(), ptr::null_mut())
        };
        // SAFETY: destroys context.
        let _dc: EGLBoolean = unsafe { (self.destroy_context)(self.dpy, self.ctx) };
        // SAFETY: terminates display.
        let _term: EGLBoolean = unsafe { (self.terminate)(self.dpy) };
    }
}

fn gl_string(gl: &GlFns, name: GLenum) -> String {
    // SAFETY: `glGetString` returns a static NUL-terminated string or null.
    let p = unsafe { (gl.get_string)(name) };
    if p.is_null() {
        return String::new();
    }
    // SAFETY: non-null static C string from GL.
    unsafe { CStr::from_ptr(p.cast::<c_char>()) }
        .to_string_lossy()
        .into_owned()
}

fn query_dmabuf_formats(get_proc: EglGetProcAddressFn, dpy: EGLDisplay) -> String {
    // SAFETY: extension proc matches `<EGL/eglext.h>`.
    let Some(qf) = (unsafe {
        egl_proc::<<PFNEGLQUERYDMABUFFORMATSEXTPROC as OptionFn>::Fn>(
            get_proc,
            c"eglQueryDmaBufFormatsEXT",
        )
    }) else {
        return String::new();
    };
    let mut fmts = [0_i32; 128];
    let mut nf: EGLint = 0;
    // SAFETY: `fmts` holds 128 entries.
    if unsafe { qf(dpy, 128, fmts.as_mut_ptr(), &raw mut nf) } == 0 {
        return String::new();
    }
    let count = usize::try_from(nf).unwrap_or(0).min(fmts.len());
    let want = [
        VK_TEST_SYS_DRM_FORMAT_ABGR8888,
        VK_TEST_SYS_DRM_FORMAT_RGB565,
        VK_TEST_SYS_DRM_FORMAT_ABGR16161616F,
    ];
    let mut parts = Vec::with_capacity(want.len());
    for fourcc in want {
        let has = fmts[..count]
            .iter()
            .any(|&f| u32::from_ne_bytes(f.to_ne_bytes()) == fourcc);
        let tag = fourcc.to_le_bytes();
        let name = std::str::from_utf8(&tag).unwrap_or("????");
        parts.push(format!("{name}:{}", if has { "yes" } else { "no" }));
    }
    parts.join(" ")
}

fn compile_shader(gl: &GlFns, ty: GLenum, src: &CStr) -> GLuint {
    // SAFETY: creates GL shader object.
    let sh = unsafe { (gl.create_shader)(ty) };
    let ptr = src.as_ptr();
    // SAFETY: `ptr` is a NUL-terminated GLSL source string.
    unsafe { (gl.shader_source)(sh, 1, &raw const ptr, ptr::null()) };
    // SAFETY: compiles shader.
    unsafe { (gl.compile_shader)(sh) };
    let mut ok: GLint = 0;
    // SAFETY: queries compile status.
    unsafe { (gl.get_shaderiv)(sh, GL_COMPILE_STATUS, &raw mut ok) };
    if ok == 0 {
        let mut log = [c_char::default(); 512];
        // SAFETY: reads compile info log into `log`.
        unsafe {
            (gl.get_shader_log)(
                sh,
                GLsizei::try_from(const { const_u32_from_usize(512) }).unwrap_or(512),
                ptr::null_mut(),
                log.as_mut_ptr(),
            );
        }
        // SAFETY: `glGetShaderInfoLog` NUL-terminates `log`.
        let msg = unsafe { CStr::from_ptr(log.as_ptr()) }.to_string_lossy();
        fatal(format_args!("shader: {msg}"));
    }
    sh
}

fn compile_program(gl: &GlFns) -> Option<GLuint> {
    let vs = c"#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0,
                float((gl_VertexID & 2) << 1) - 1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}
";
    let fs = c"#version 300 es
precision highp float;
uniform vec4 col;
out vec4 o;
void main() { o = col; }
";
    // SAFETY: creates GL program object.
    let prog = unsafe { (gl.create_program)() };
    let vsh = compile_shader(gl, GL_VERTEX_SHADER, vs);
    let fsh = compile_shader(gl, GL_FRAGMENT_SHADER, fs);
    // SAFETY: attaches vertex shader.
    unsafe { (gl.attach_shader)(prog, vsh) };
    // SAFETY: attaches fragment shader.
    unsafe { (gl.attach_shader)(prog, fsh) };
    // SAFETY: links shader program.
    unsafe { (gl.link_program)(prog) };
    let mut ok: GLint = 0;
    // SAFETY: queries link status.
    unsafe { (gl.get_programiv)(prog, GL_LINK_STATUS, &raw mut ok) };
    (ok != 0).then_some(prog)
}
