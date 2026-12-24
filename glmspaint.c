// What does it cost a program that turns GL_MULTISAMPLE off and on for every widget, as Qt's OpenGL painter does?
// Its painter turns it on for smooth shapes and off for everything else. This draws a 1920x1080 window full of widgets, each with
// a rectangle and a line of text with it off, and a smooth rounded box with it on in between: two switches per widget.
// Build: cc -O2 -Wall -o glmspaint glmspaint.c -lEGL -lOpenGL -lgbm -lm      Run: ./glmspaint image|window [seconds per line (0.4)]
//   image    a multisampled image with depth and stencil that is resolved at the end, like QOpenGLWidget
//   window   the multisampled buffers of an EGL window (GBM, never shown), like QOpenGLWindow
//   never    multisampling stays on, for comparison       paint    as described above
// Line: name, samples, widgets, switches between draws, ms per frame, ms of processor time per frame.
// Then it checks that nothing is lost at the switches: a point in the rectangle, box and text of each widget has the right colour.
#include "glctx.h"
#include <fcntl.h>
#include <math.h>
#include <gbm.h>
#define W 1920
#define H 1080
#define CORNERS 64
#define GLYPHS 24

static EGLDisplay dpy;
static EGLSurface surface;
static struct gbm_surface *gbm;
static struct gbm_bo *shown;

static double now(clockid_t c) { struct timespec t; clock_gettime(c, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }

// Nothing is drawn yet, so this only means that there is no such window: exit 77
#define NO(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(77); } while (0)
static void window(void) {
   const char *node = getenv("NODE") ?: "/dev/dri/renderD128";
   int fd = open(node, O_RDWR | O_CLOEXEC);
   struct gbm_device *dev = fd < 0 ? NULL : gbm_create_device(fd);
   if (!dev) NO("no GBM device for %s", node);
   dpy = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, dev, NULL);
   if (!eglInitialize(dpy, NULL, NULL) || !eglBindAPI(EGL_OPENGL_API)) NO("no EGL display for GBM");
   const EGLint want[] = {EGL_SURFACE_TYPE, EGL_WINDOW_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8,
                          EGL_BLUE_SIZE, 8, EGL_DEPTH_SIZE, 24, EGL_STENCIL_SIZE, 8, EGL_SAMPLES, 4, EGL_NONE};
   EGLConfig configs[256], config = NULL; EGLint n = 0, format = 0;
   eglChooseConfig(dpy, want, configs, 256, &n);
   for (int i = 0; i < n && !config; i++) {
      eglGetConfigAttrib(dpy, configs[i], EGL_NATIVE_VISUAL_ID, &format);
      if (format == GBM_FORMAT_XRGB8888 || format == GBM_FORMAT_ARGB8888) config = configs[i];
   }
   if (!config) NO("no EGL window with 4 samples");
   gbm = gbm_surface_create(dev, W, H, format, GBM_BO_USE_RENDERING);
   surface = eglCreatePlatformWindowSurface(dpy, config, gbm, NULL);
   const EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 0, EGL_CONTEXT_OPENGL_PROFILE_MASK,
                       EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT, EGL_NONE};
   EGLContext c = eglCreateContext(dpy, config, EGL_NO_CONTEXT, a);
   if (!surface || !c || !eglMakeCurrent(dpy, surface, surface, c)) NO("no window: EGL 0x%x", eglGetError());
   GLint samples = 0; glGetIntegerv(GL_SAMPLES, &samples);
   if (samples != 4) NO("the window has %d samples", samples);
   printf("%s, %s\n", glGetString(GL_RENDERER), glGetString(GL_VERSION));
}

static void swap(void) {
   if (!eglSwapBuffers(dpy, surface)) DIE("eglSwapBuffers: 0x%x", eglGetError());
   struct gbm_bo *bo = gbm_surface_lock_front_buffer(gbm);
   if (!bo) DIE("no front buffer");
   if (shown) gbm_surface_release_buffer(gbm, shown);
   shown = bo;
}

static void box(float x, float y, float w, float h) {
   const float v[] = {x, y, x + w, y, x, y + h, x + w, y + h};
   glVertexPointer(2, GL_FLOAT, 0, v); glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

static void rounded(float x, float y, float w, float h, float r) {
   float v[CORNERS + 2][2] = {{x + w / 2, y + h / 2}};
   for (int i = 0; i < CORNERS; i++) {
      const int q = i / (CORNERS / 4);
      const double a = q * M_PI / 2 + (i % (CORNERS / 4)) * M_PI / 2 / (CORNERS / 4 - 1);
      v[i + 1][0] = (q == 0 || q == 3 ? x + w - r : x + r) + r * cos(a);
      v[i + 1][1] = (q < 2 ? y + h - r : y + r) + r * sin(a);
   }
   memcpy(v[CORNERS + 1], v[1], sizeof v[1]);
   glVertexPointer(2, GL_FLOAT, 0, v); glDrawArrays(GL_TRIANGLE_FAN, 0, CORNERS + 2);
}

static void text(float x, float y) {
   float v[GLYPHS * 6][2], t[GLYPHS * 6][2];
   static const float c[6][2] = {{0, 0}, {1, 0}, {0, 1}, {0, 1}, {1, 0}, {1, 1}};
   for (int i = 0; i < GLYPHS * 6; i++) {
      v[i][0] = x + 13 * (i / 6) + 12 * c[i % 6][0]; v[i][1] = y + 18 * c[i % 6][1];
      t[i][0] = c[i % 6][0]; t[i][1] = c[i % 6][1];
   }
   glEnable(GL_TEXTURE_2D); glEnableClientState(GL_TEXTURE_COORD_ARRAY);
   glVertexPointer(2, GL_FLOAT, 0, v); glTexCoordPointer(2, GL_FLOAT, 0, t); glDrawArrays(GL_TRIANGLES, 0, GLYPHS * 6);
   glDisable(GL_TEXTURE_2D); glDisableClientState(GL_TEXTURE_COORD_ARRAY);
}

#define COLUMNS 5
static void widget(int i, int n, float *x, float *y) { *x = 20 + 380 * (i % COLUMNS); *y = 10 + (H - 20) / ((n + COLUMNS - 1) / COLUMNS) * (i / COLUMNS); }

static void frame(bool paint, int n, GLuint from, GLuint to) {
   glBindFramebuffer(GL_FRAMEBUFFER, from);
   glClearColor(0.9, 0.9, 0.9, 1); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
   for (int i = 0; i < n; i++) {
      float x, y; widget(i, n, &x, &y);
      if (paint) glDisable(GL_MULTISAMPLE);
      glColor4f(0, 0, 1, 1); box(x, y, 360, 40);
      if (paint) glEnable(GL_MULTISAMPLE);
      glColor4f(1, 0, 0, 1); rounded(x + 5, y + 5, 350, 30, 8);
      if (paint) glDisable(GL_MULTISAMPLE);
      glColor4f(0, 1, 0, 1); text(x + 20, y + 11);
   }
   glEnable(GL_MULTISAMPLE);
   if (to) {
      glBindFramebuffer(GL_DRAW_FRAMEBUFFER, to);
      glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
      glFlush();
   }
}

static unsigned wrong(int n, GLuint to) {
   static uint8_t p[H][W][4];
   unsigned bad = 0;
   glBindFramebuffer(GL_FRAMEBUFFER, to);
   glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, p);
   for (int i = 0; i < n; i++) {
      float x, y; widget(i, n, &x, &y);
      // the rectangle beside the box, the box beside the text, the middle of a letter, and the empty gap
      const int at[][2] = {{x + 2, y + 20}, {x + 14, y + 20}, {x + 26, y + 20}, {x + 370, y + 20}};
      static const uint8_t want[][3] = {{0, 0, 255}, {255, 0, 0}, {0, 255, 0}, {230, 230, 230}};
      for (int k = 0; k < 4; k++)
         for (int c = 0; c < 3; c++)
            if (abs(p[H - 1 - at[k][1]][at[k][0]][c] - want[k][c]) > 2) { bad++; break; }
   }
   return bad;
}

int main(int argc, char **argv) {
   const bool win = argc > 1 && !strcmp(argv[1], "window");
   const double seconds = argc > 2 ? atof(argv[2]) : 0.4;
   setvbuf(stdout, NULL, _IOLBF, 0);
   if (win) window(); else context();
   GLuint t; glGenTextures(1, &t); glBindTexture(GL_TEXTURE_2D, t);
   static uint8_t letter[18][12];
   for (int y = 0; y < 18; y++) for (int x = 0; x < 12; x++) letter[y][x] = x > 2 && x < 9 && y > 2 && y < 15 ? 255 : 0;
   glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
   glTexImage2D(GL_TEXTURE_2D, 0, GL_ALPHA8, 12, 18, 0, GL_ALPHA, GL_UNSIGNED_BYTE, letter);
   glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
   glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
   glEnableClientState(GL_VERTEX_ARRAY); glViewport(0, 0, W, H);
   glMatrixMode(GL_PROJECTION); glOrtho(0, W, H, 0, -1, 1); glMatrixMode(GL_MODELVIEW);
   GLuint to = 0, from = 0;
   if (!win) { to = framebuffer(W, H, 0, GL_RGBA8, 0); from = framebuffer(W, H, 4, GL_RGBA8, GL_DEPTH24_STENCIL8); }
   unsigned bad = 0;
   static const int widgets[] = {10, 60};
   for (unsigned s = 0; s < 2; s++) for (int paint = 0; paint < 2; paint++) {
      const int n = widgets[s];
      if (seconds > 0) { for (int i = 0; i < 8; i++) { frame(paint, n, from, to); if (win) swap(); } glFinish(); }
      double a = now(CLOCK_MONOTONIC), c = now(CLOCK_PROCESS_CPUTIME_ID); int frames = 0;
      do {
         for (int i = 0; i < (seconds > 0 ? 4 : 1); i++, frames++) { frame(paint, n, from, to); if (win) swap(); }
         glFinish();
      } while (now(CLOCK_MONOTONIC) - a < seconds * 1e3);
      a = now(CLOCK_MONOTONIC) - a; c = now(CLOCK_PROCESS_CPUTIME_ID) - c;
      printf("%s_%-6s 4x %3d widgets %3d switches  %8.3f ms  %8.3f ms processor\n", win ? "window" : "image", paint ? "paint" : "never", n,
             paint ? 2 * n : 0, a / frames, c / frames);
      frame(paint, n, from, to);
      const unsigned w = wrong(n, to);
      printf("%s %s_%s %d widgets: %u of %d points wrong\n", w ? "FAIL" : "PASS", win ? "window" : "image", paint ? "paint" : "never", n, w, 4 * n);
      bad += !!w;
      if (win) swap();
   }
   if (glGetError()) DIE("OpenGL error");
   return !!bad;
}
