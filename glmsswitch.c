// What does glDisable(GL_MULTISAMPLE) in the middle of a frame cost? Times a frame of OBJECTS filled shapes with an outline each,
// in a multisampled 1920x1080 image with depth, then the resolve. No window or sound.
// Build: cc -O2 -Wall -o glmsswitch glmsswitch.c -lEGL -lOpenGL -lm      Run: ./glmsswitch [seconds per line (0.4)]
//   never      multisampling stays on
//   all_off    it is off for the whole frame
//   state      off before each object and on after it, but nothing is drawn while it is on
//   overlay    all shapes with it on, then all outlines with it off: one switch
//   each       shape with it on, its outline with it off, and so on: two switches per object
// Line: name, samples, objects, size in pixels, switches between draws, ms per frame, ms of processor time per frame
#include "glctx.h"
#include <math.h>
#define W 1920
#define H 1080
#define CORNERS 200
enum how {NEVER, ALL_OFF, STATE, OVERLAY, EACH};
static const char *names[] = {"never", "all_off", "state", "overlay", "each"};

static double now(clockid_t c) { struct timespec t; clock_gettime(c, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }

static void place(int i, int n, int size) {
   const int columns = ceil(sqrt(n * (double)W / H)), rows = (n + columns - 1) / columns;
   glLoadIdentity();
   glTranslatef(-1 + (2.0f * (i % columns) + 1) / columns, -1 + (2.0f * (i / columns) + 1) / rows, 0.8f - 1.6f * i / n);
   glScalef((float)size / W, (float)size / H, 1);
}
static void shape(void) { glColor3f(0.2f, 0.5f, 0.9f); glDrawArrays(GL_TRIANGLE_FAN, 0, CORNERS + 2); }
static void outline(void) { glColor3f(1, 1, 1); glDrawArrays(GL_LINE_STRIP, 1, CORNERS + 1); }

static void frame(enum how how, int n, int size, GLuint from, GLuint to) {
   glBindFramebuffer(GL_FRAMEBUFFER, from);
   glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
   (how == ALL_OFF ? glDisable : glEnable)(GL_MULTISAMPLE);
   for (int i = 0; i < n; i++) {
      place(i, n, size);
      if (how == STATE) glDisable(GL_MULTISAMPLE);
      shape();
      if (how == EACH) glDisable(GL_MULTISAMPLE);
      if (how != OVERLAY) outline();
      if (how == EACH || how == STATE) glEnable(GL_MULTISAMPLE);
   }
   if (how == OVERLAY) {
      glDisable(GL_MULTISAMPLE);
      for (int i = 0; i < n; i++) { place(i, n, size); outline(); }
   }
   glBindFramebuffer(GL_DRAW_FRAMEBUFFER, to);
   glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
   glFlush();
}

int main(int argc, char **argv) {
   const double seconds = argc > 1 ? atof(argv[1]) : 0.4;
   setvbuf(stdout, NULL, _IOLBF, 0);
   context();
   static float v[CORNERS + 2][3];
   for (int i = 1; i < CORNERS + 2; i++) {
      const double a = 2 * M_PI * (i - 1) / CORNERS;
      v[i][0] = cos(a); v[i][1] = sin(a); v[i][2] = -0.001f;
   }
   GLuint b; glGenBuffers(1, &b); glBindBuffer(GL_ARRAY_BUFFER, b);
   glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
   glVertexPointer(3, GL_FLOAT, 0, NULL); glEnableClientState(GL_VERTEX_ARRAY);
   glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LEQUAL); glViewport(0, 0, W, H);
   static const struct {int samples, n, size; bool all;} sets[] = {{4, 100, 90, true}, {2, 100, 90, false}, {4, 10, 90, false}, {4, 10, 700, true}};
   for (unsigned s = 0; s < sizeof sets / sizeof *sets; s++) {
      const int n = sets[s].n, size = sets[s].size;
      GLuint to = framebuffer(W, H, 0, GL_RGBA8, 0), from = framebuffer(W, H, sets[s].samples, GL_RGBA8, GL_DEPTH24_STENCIL8);
      for (enum how how = NEVER; how <= EACH; how++) {
         if (!sets[s].all && how != NEVER && how != EACH) continue;
         if (seconds > 0) { for (int i = 0; i < 8; i++) frame(how, n, size, from, to); glFinish(); }
         double t = now(CLOCK_MONOTONIC), c = now(CLOCK_PROCESS_CPUTIME_ID); int frames = 0;
         do {
            for (int i = 0; i < (seconds > 0 ? 4 : 1); i++, frames++) frame(how, n, size, from, to);
            glFinish();
         } while (now(CLOCK_MONOTONIC) - t < seconds * 1e3);
         t = now(CLOCK_MONOTONIC) - t; c = now(CLOCK_PROCESS_CPUTIME_ID) - c;
         printf("switch_%-8s %dx %3d objects %3d px %3d switches  %8.3f ms  %8.3f ms processor\n", names[how], sets[s].samples, n, size,
                how == EACH ? 2 * n - 1 : how == OVERLAY, t / frames, c / frames);
      }
   }
   if (glGetError()) DIE("OpenGL error");
   return 0;
}
