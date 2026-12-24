/* For the OpenGL programs of the kit, with cc -include lost.h: ends the program with exit 3 if the GPU context was lost.
 * Without this, OpenGL goes on after a hang and only the pictures are wrong. The context is created as before, but it reports a reset. */
#define GL_GLEXT_PROTOTYPES
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>

static void lost_check(void) {
   void (*finish)(void) = (void (*)(void))eglGetProcAddress("glFinish");
   GLenum (*status)(void) = (GLenum (*)(void))eglGetProcAddress("glGetGraphicsResetStatusARB");
   if (!eglGetCurrentContext()) return;
   if (finish) finish();
   const GLenum s = status ? status() : ~0u;
   if (!s) return;
   fflush(NULL); fprintf(stderr, "LOST: the GPU context was lost (0x%x)\n", s); _exit(3);
}

static EGLContext lost_create(EGLDisplay d, EGLConfig c, EGLContext share, const EGLint *a) {
   EGLint b[32], n = 0;
   for (; a[n] != EGL_NONE && n < 28; n += 2) { b[n] = a[n]; b[n + 1] = a[n + 1]; }
   b[n] = EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY; b[n + 1] = EGL_LOSE_CONTEXT_ON_RESET; b[n + 2] = EGL_NONE;
   atexit(lost_check);
   return eglCreateContext(d, c, share, b);
}
#define eglCreateContext lost_create
