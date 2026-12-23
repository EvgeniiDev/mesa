// Surfaceless desktop OpenGL context with the compatibility profile, and a framebuffer to draw into.
#define GL_GLEXT_PROTOTYPES
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(2); } while (0)

static void context(void) {
   EGLDisplay d = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
   if (!eglInitialize(d, NULL, NULL) || !eglBindAPI(EGL_OPENGL_API)) DIE("no EGL display");
   const EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 0, EGL_CONTEXT_OPENGL_PROFILE_MASK,
                       EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT, EGL_NONE};
   EGLContext c = eglCreateContext(d, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, a);
   if (!c || !eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, c)) DIE("no OpenGL 4.0 with compatibility");
   printf("%s, %s\n", glGetString(GL_RENDERER), glGetString(GL_VERSION));
}

static GLuint framebuffer(int w, int h, int samples, GLenum color, GLenum depth) {
   GLuint f, r[2];
   glGenFramebuffers(1, &f); glBindFramebuffer(GL_FRAMEBUFFER, f); glGenRenderbuffers(2, r);
   for (int i = 0; i < (depth ? 2 : 1); i++) {
      glBindRenderbuffer(GL_RENDERBUFFER, r[i]);
      glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, i ? depth : color, w, h);
      GLenum at = !i ? GL_COLOR_ATTACHMENT0 : depth == GL_DEPTH24_STENCIL8 ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT;
      glFramebufferRenderbuffer(GL_FRAMEBUFFER, at, GL_RENDERBUFFER, r[i]);
   }
   if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) DIE("framebuffer incomplete");
   return f;
}

static GLuint program(const char *fs) {
   const char *src[] = {"#version 400 compatibility\nvoid main() { gl_Position = gl_Vertex; gl_FrontColor = gl_Color; }\n", fs};
   GLuint p = glCreateProgram(); GLint ok;
   for (int i = 0; i < 2; i++) {
      GLuint s = glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
      glShaderSource(s, 1, &src[i], NULL); glCompileShader(s); glAttachShader(p, s);
   }
   glLinkProgram(p); glGetProgramiv(p, GL_LINK_STATUS, &ok);
   if (!ok) DIE("program doesn't link");
   return p;
}
