// gldepth: does an OpenGL ES driver leave hidden fragments out, and only those?
// Build: cc -O2 -Wall -o gldepth gldepth.c -lEGL -lGLESv2 -lm      Run: ./gldepth pictures | speed [SIZE (2048)]
//
// Picture cases: 16 boxes at mixed depths, drawn in mixed order. The program works out for every pixel which box is in front.
//   order_plain      ordinary shader                        order_holes     the shader cuts holes with discard
//   order_any        the shader writes its own depth, against the order of the boxes
//   order_greater, order_less   the same with the promise that the depth only grows or only shrinks
// Culling cases: one box behind what is in the depth image, one in front of it. Their shader notes in a buffer that it ran.
//   cull_early_*     with early_fragment_tests: only the box in front may note it
//   cull_late_*      without: both have to
//   *_colour, *_depthonly       with a colour image, and with depth only
// Cover cases: a box whose shader counts in a buffer, then a nearer opaque box on top of it in the same pass. The first box was in
// front when it was drawn, so its shader has to have run exactly once for every pixel, although nothing of it can be seen.
//   cover_early_*, cover_late_*   with and without early_fragment_tests
// Cut cases: a triangle in perspective with holes cut by an interpolated value, as in an alpha-tested shadow map. The depth
// image has to be the same with and without a colour image.
//   cut_inside       the triangle is inside the picture     cut_clipped     it reaches behind the eye
// Speed: 32 layers that each cover the whole picture, against one layer. If hidden layers are left out before their shader
// runs, 32 layers take little longer than one; if not, up to 32 times as long.
//   cheap, heavy, holes         a trivial shader, a long one, a long one with a discard that never happens
//
// Exit: 0 all PASS, 1 a FAIL, 2 can't run
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define N 512
#define BOXES 16
#define LAYERS 32
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(2); } while (0)
#define HEAD "#version 310 es\n%sprecision highp float; precision highp int;\n"
static unsigned char px[N * N * 4];
static int failed;

static GLuint prog(const char *v, const char *f) {
   GLuint p = glCreateProgram(); const char *src[2] = {v, f}; char log[2000]; GLint ok;
   for (int i = 0; i < 2; i++) {
      GLuint s = glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
      glShaderSource(s, 1, &src[i], NULL); glCompileShader(s); glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
      if (!ok) { glGetShaderInfoLog(s, sizeof log, NULL, log); DIE("shader: %s\n%s", log, src[i]); }
      glAttachShader(p, s); glDeleteShader(s);
   }
   glLinkProgram(p); glGetProgramiv(p, GL_LINK_STATUS, &ok);
   if (!ok) { glGetProgramInfoLog(p, sizeof log, NULL, log); DIE("link: %s", log); }
   return p;
}
static GLuint tex(GLenum format, int size) {
   GLuint t; glGenTextures(1, &t); glBindTexture(GL_TEXTURE_2D, t); glTexStorage2D(GL_TEXTURE_2D, 1, format, size, size);
   glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
   return t;
}
static GLuint fbo(GLuint colour, GLuint depth) {
   GLuint f; glGenFramebuffers(1, &f); glBindFramebuffer(GL_FRAMEBUFFER, f);
   if (colour) glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colour, 0);
   if (depth) glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth, 0);
   if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) DIE("framebuffer incomplete");
   return f;
}
static void clear(int colour, float depth) {
   const float black[4] = {0, 0, 0, 0};
   if (colour) glClearBufferfv(GL_COLOR, 0, black);
   glDepthMask(1); glClearBufferfv(GL_DEPTH, 0, &depth);
}
static void result(const char *name, int ok, const char *text) {
   const GLenum e = glGetError(); if (e) DIE("%s: OpenGL error %#x", name, e);
   printf("%-22s %s  %s\n", name, ok ? "PASS" : "FAIL", text); fflush(stdout); failed |= !ok;
}

// ---- pictures ----
enum { PLAIN, HOLES, ANY, GREATER, LESS_ };
// In units of 1/8192. The last four bits are the box's number, so no two boxes are ever equally deep.
static int box_z(int kind, int i) { const int r = (i * 11 + 5) % BOXES; return kind == ANY ? 16 * (400 - 8 * r) + i : kind == LESS_ ? 16 * (100 + 6 * r) + i : 16 * (20 + 6 * r) + i; }
static int bump(int x, int y, int i) { return (x * 3 + y * 5 + i * 37) % 61; }
static void order(const char *name, int kind) {
   char v[1200], f[1200], text[200]; long wrong = 0, hidden = 0;
   if (kind >= GREATER && !strstr((const char *)glGetString(GL_EXTENSIONS), "GL_EXT_conservative_depth")) { printf("%-22s NOT RUN  no conservative depth\n", name); return; }
   snprintf(v, sizeof v, HEAD "uniform vec4 box; uniform float z; void main() { vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1);\n"
      "  gl_Position = vec4(mix(box.xy, box.zw, c) / 256.0 - 1.0, z * 2.0 - 1.0, 1.0); }", "");
   snprintf(f, sizeof f, HEAD "%suniform int i; out vec4 c;\nvoid main() { int x = int(gl_FragCoord.x), y = int(gl_FragCoord.y), b = (x * 3 + y * 5 + i * 37) %% 61;\n"
      "  c = vec4(float(i + 1) / 255.0, 0.5, 0.0, 1.0); %s }", kind >= GREATER ? "#extension GL_EXT_conservative_depth : require\n" : "",
      kind == GREATER ? "layout(depth_greater) out float gl_FragDepth;\n" : kind == LESS_ ? "layout(depth_less) out float gl_FragDepth;\n" : "",
      kind == HOLES ? "if (b < 25) discard;" : kind == ANY ? "gl_FragDepth = float(16 * b + i) / 8192.0;" :
      kind == GREATER ? "gl_FragDepth = gl_FragCoord.z + float(16 * b) / 8192.0;" : kind == LESS_ ? "gl_FragDepth = gl_FragCoord.z - float(16 * b) / 8192.0;" : "");
   const GLuint p = prog(v, f), colour = tex(GL_RGBA8, N), depth = tex(GL_DEPTH_COMPONENT32F, N), fb = fbo(colour, depth);
   int box[BOXES][4];
   glViewport(0, 0, N, N); clear(1, 1); glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LESS); glUseProgram(p);
   for (int i = 0; i < BOXES; i++) {
      box[i][0] = (i * 53) % 200; box[i][1] = (i * 91) % 190; box[i][2] = box[i][0] + 150 + (i * 29) % 160; box[i][3] = box[i][1] + 140 + (i * 67) % 170;
      glUniform4f(glGetUniformLocation(p, "box"), box[i][0], box[i][1], box[i][2], box[i][3]);
      glUniform1f(glGetUniformLocation(p, "z"), box_z(kind, i) / 8192.0f); glUniform1i(glGetUniformLocation(p, "i"), i);
      glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
   }
   glDisable(GL_DEPTH_TEST); glReadPixels(0, 0, N, N, GL_RGBA, GL_UNSIGNED_BYTE, px);
   for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
      int best = 8192, who = 0;
      for (int i = 0; i < BOXES; i++) {
         if (x < box[i][0] || x >= box[i][2] || y < box[i][1] || y >= box[i][3]) continue;
         const int b = bump(x, y, i), z = kind == ANY ? 16 * b + i : box_z(kind, i) + (kind == GREATER ? 16 * b : kind == LESS_ ? -16 * b : 0);
         if (kind == HOLES && b < 25) continue;
         hidden += who != 0; if (z < best) { best = z; who = i + 1; }
      }
      wrong += px[4 * (y * N + x)] != who;
   }
   snprintf(text, sizeof text, "%ld of %d pixels wrong, %ld fragments behind or in front of another", wrong, N * N, hidden);
   glDeleteFramebuffers(1, &fb); glDeleteTextures(1, &colour); glDeleteTextures(1, &depth); glDeleteProgram(p);
   result(name, !wrong && hidden, text);
}

static void cull(const char *name, int early, int with_colour) {
   char v[900], f[900], text[200]; const unsigned none[4] = {0}; unsigned got[4]; GLuint buf;
   snprintf(v, sizeof v, HEAD "uniform int n; out float id; void main() { vec2 p = vec2(float((gl_VertexID << 1) & 2) * 2.0 - 1.0, float(gl_VertexID & 2) * 2.0 - 1.0);\n"
      "  id = float(n); gl_Position = vec4(p, n == 1 ? 0.6 : -0.6, 1.0); }", "");
   snprintf(f, sizeof f, HEAD "%sin float id; out vec4 c; layout(std430, binding = 0) buffer Ran { uint ran[4]; };\n"
      "void main() { ran[uint(id + 0.5)] = 1u; c = vec4(1.0); }", "", early ? "layout(early_fragment_tests) in;\n" : "");
   const GLuint p = prog(v, f), depth = tex(GL_DEPTH_COMPONENT24, N), colour = with_colour ? tex(GL_RGBA8, N) : 0, fb = fbo(colour, depth);
   glViewport(0, 0, N, N); clear(with_colour, 0.5f); glFinish();
   glGenBuffers(1, &buf); glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf); glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof none, none, GL_DYNAMIC_COPY);
   glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LESS); glDepthMask(0); glEnable(GL_SCISSOR_TEST); glUseProgram(p);
   for (int i = 1; i <= 2; i++) { glUniform1i(glGetUniformLocation(p, "n"), i); glScissor(i == 1 ? 50 : 300, 70, 130, 90); glDrawArrays(GL_TRIANGLES, 0, 3); }   // 1 is behind, 2 in front
   glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT); glFinish(); glDisable(GL_SCISSOR_TEST); glDisable(GL_DEPTH_TEST); glDepthMask(1);
   const unsigned *m = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, GL_MAP_READ_BIT); if (!m) DIE("can't read the buffer");
   memcpy(got, m, sizeof got); glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
   glDeleteBuffers(1, &buf); glDeleteFramebuffers(1, &fb); glDeleteTextures(1, &depth); if (colour) glDeleteTextures(1, &colour); glDeleteProgram(p);
   snprintf(text, sizeof text, "the shader ran for the box behind: %s (%s), in front: %s (yes)", got[1] ? "yes" : "no", early ? "no" : "yes", got[2] ? "yes" : "no");
   result(name, got[1] == (early ? 0u : 1u) && got[2] == 1u, text);
}

static void cover(const char *name, int early, int with_colour) {
   enum { X = 60, Y = 70, W = 230, H = 190 };   // no multiple of a tile
   char f[900], text[200]; GLuint buf; long none = 0, more = 0, wrong = 0; static unsigned zero[W * H];
   const char *v = "#version 310 es\nuniform float z; void main() { gl_Position = vec4(float((gl_VertexID << 1) & 2) * 2.0 - 1.0, float(gl_VertexID & 2) * 2.0 - 1.0, z, 1.0); }";
   snprintf(f, sizeof f, HEAD "%sout vec4 c; layout(std430, binding = 0) buffer Ran { uint n[]; };\n"
      "void main() { ivec2 p = ivec2(gl_FragCoord.xy) - ivec2(%d, %d); atomicAdd(n[p.y * %d + p.x], 1u); c = vec4(1.0, 0.0, 0.0, 1.0); }", "", early ? "layout(early_fragment_tests) in;\n" : "", X, Y, W);
   const GLuint writes = prog(v, f), covers = prog(v, "#version 310 es\nprecision highp float; out vec4 c; void main() { c = vec4(0.0, 1.0, 0.0, 1.0); }");
   const GLuint depth = tex(GL_DEPTH_COMPONENT32F, N), colour = with_colour ? tex(GL_RGBA8, N) : 0, fb = fbo(colour, depth);
   glGenBuffers(1, &buf); glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf); glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof zero, zero, GL_DYNAMIC_COPY);
   glViewport(0, 0, N, N); clear(with_colour, 1); glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LESS); glEnable(GL_SCISSOR_TEST); glScissor(X, Y, W, H);
   glUseProgram(writes); glUniform1f(glGetUniformLocation(writes, "z"), 0.5f); glDrawArrays(GL_TRIANGLES, 0, 3);
   glUseProgram(covers); glUniform1f(glGetUniformLocation(covers, "z"), -0.5f); glDrawArrays(GL_TRIANGLES, 0, 3);
   glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT); glFinish(); glDisable(GL_SCISSOR_TEST); glDisable(GL_DEPTH_TEST);
   const unsigned *m = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, sizeof zero, GL_MAP_READ_BIT); if (!m) DIE("can't read the buffer");
   for (int k = 0; k < W * H; k++) { none += !m[k]; more += m[k] > 1; }
   glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
   if (with_colour) {
      glReadPixels(0, 0, N, N, GL_RGBA, GL_UNSIGNED_BYTE, px);
      for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { const int in = x >= X && x < X + W && y >= Y && y < Y + H; wrong += px[4 * (y * N + x)] != 0 || px[4 * (y * N + x) + 1] != (in ? 255 : 0); }
   }
   glDeleteBuffers(1, &buf); glDeleteFramebuffers(1, &fb); glDeleteTextures(1, &depth); if (colour) glDeleteTextures(1, &colour); glDeleteProgram(writes); glDeleteProgram(covers);
   snprintf(text, sizeof text, "of %d pixels under the nearer box the shader missed %ld and ran more than once for %ld; %ld pixels wrong", W * H, none, more, wrong);
   result(name, !none && !more && !wrong, text);
}

static void cut(const char *name, int clipped) {
   static unsigned char depth_px[2][N * N]; char v[1200], f[900], r[600], text[200]; long differ = 0, drawn[2] = {0, 0}, holes = 0;
   snprintf(v, sizeof v, HEAD "out vec2 u; void main() { vec4 p[3] = %s;\n"
      "  vec2 t[3] = vec2[3](vec2(0.0, 0.0), vec2(9.0, 1.0), vec2(2.0, 7.0)); u = t[gl_VertexID]; gl_Position = p[gl_VertexID]; }", "",
      clipped ? "vec4[3](vec4(-0.9, -0.8, 0.1, 1.0), vec4(3.0, -2.5, 2.0, 4.0), vec4(0.4, 1.5, -1.5, -0.5))"
              : "vec4[3](vec4(-0.9, -0.8, 0.1, 1.0), vec4(3.6, -3.4, 2.0, 4.0), vec4(0.2, 1.8, 0.4, 2.0))");
   snprintf(f, sizeof f, HEAD "in vec2 u; out vec4 c; void main() { if (fract(u.x) + fract(u.y) < 0.8) discard; c = vec4(1.0); }", "");
   snprintf(r, sizeof r, HEAD "precision highp sampler2D; uniform sampler2D t; out vec4 c; void main() { c = vec4(texelFetch(t, ivec2(gl_FragCoord.xy), 0).r, 0.0, 0.0, 1.0); }", "");
   const GLuint p = prog(v, f), read = prog("#version 310 es\nvoid main() { gl_Position = vec4(float((gl_VertexID << 1) & 2) * 2.0 - 1.0, float(gl_VertexID & 2) * 2.0 - 1.0, 0.0, 1.0); }", r);
   glViewport(0, 0, N, N);
   for (int i = 0; i < 2; i++) {   // first with a colour image, then without
      const GLuint z = tex(GL_DEPTH_COMPONENT32F, N), c = i ? 0 : tex(GL_RGBA8, N), out = tex(GL_RGBA8, N), fb = fbo(c, z);
      clear(!i, 1); glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LESS); glUseProgram(p); glDrawArrays(GL_TRIANGLES, 0, 3); glFinish(); glDisable(GL_DEPTH_TEST);
      const GLuint g = fbo(out, 0); glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, z); glUseProgram(read); glDrawArrays(GL_TRIANGLES, 0, 3);
      glReadPixels(0, 0, N, N, GL_RGBA, GL_UNSIGNED_BYTE, px);
      for (int k = 0; k < N * N; k++) { depth_px[i][k] = px[4 * k]; drawn[i] += px[4 * k] != 255; }
      glDeleteFramebuffers(1, &fb); glDeleteFramebuffers(1, &g); glDeleteTextures(1, &z); glDeleteTextures(1, &out); if (c) glDeleteTextures(1, &c);
   }
   for (int k = 0; k < N * N; k++) differ += depth_px[0][k] != depth_px[1][k];
   for (int k = 1; k < N * N - 1; k++) holes += depth_px[0][k] == 255 && depth_px[0][k - 1] != 255;
   glDeleteProgram(p); glDeleteProgram(read);
   snprintf(text, sizeof text, "%ld of %d depth pixels differ; drawn with colour %ld, without %ld", differ, N * N, drawn[0], drawn[1]);
   result(name, !differ && drawn[0] > 1000 && holes > 100, text);
}

// ---- speed ----
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static int cmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double frames(GLuint p, int layers, int back_to_front, double budget) {   // median time of a frame in ms
   double t[400]; int n = 0; const double start = now();
   glUseProgram(p); glUniform1i(glGetUniformLocation(p, "layers"), layers); glUniform1i(glGetUniformLocation(p, "turned"), back_to_front);
   glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LESS);
   do {
      const double a = now(); clear(1, 1); glDrawArraysInstanced(GL_TRIANGLES, 0, 3, layers); glFinish(); t[n++] = now() - a;
   } while (n < 400 && (n < 5 || now() - start < budget));
   glDisable(GL_DEPTH_TEST); qsort(t, n, sizeof *t, cmp); return t[n / 2];
}
static void speed(int size) {
   static const struct { const char *name; int rounds, holes; } kinds[] = {{"cheap", 0, 0}, {"heavy", 300, 0}, {"holes", 300, 1}};
   const GLuint colour = tex(GL_RGBA8, size), depth = tex(GL_DEPTH_COMPONENT32F, size), fb = fbo(colour, depth); (void)fb;
   glViewport(0, 0, size, size);
   for (int k = 0; k < 3; k++) {
      char v[900], f[900];
      snprintf(v, sizeof v, HEAD "uniform int layers, turned; flat out int id; void main() { int i = turned != 0 ? layers - 1 - gl_InstanceID : gl_InstanceID; id = i;\n"
         "  gl_Position = vec4(float((gl_VertexID << 1) & 2) * 2.0 - 1.0, float(gl_VertexID & 2) * 2.0 - 1.0, float(i + 1) / 40.0 * 2.0 - 1.0, 1.0); }", "");
      snprintf(f, sizeof f, HEAD "flat in int id; uniform float lim; out vec4 c; void main() { float a = gl_FragCoord.x * 0.001 + gl_FragCoord.y * 0.002 + float(id);\n"
         "  for (int i = 0; i < %d; i++) a = fract(a * 1.37 + 0.11);\n  %s c = vec4(float(id + 1) / 255.0, a, 0.0, 1.0); }", "", kinds[k].rounds, kinds[k].holes ? "if (a < lim) discard;" : "");
      const GLuint p = prog(v, f); glUseProgram(p); if (kinds[k].holes) glUniform1f(glGetUniformLocation(p, "lim"), -1.0f);
      if (!k) frames(p, LAYERS, 0, 150);   // warm up
      const double one = frames(p, 1, 0, 200);
      for (int o = 0; o < 2; o++) {
         const double many = frames(p, LAYERS, o, 300); char name[64], text[200]; long wrong = 0;
         glReadPixels(0, 0, size < N ? size : N, size < N ? size : N, GL_RGBA, GL_UNSIGNED_BYTE, px);
         const int n = size < N ? size * size : N * N; for (int i = 0; i < n; i++) wrong += px[4 * i] != 1;
         snprintf(name, sizeof name, "speed_%s_%s", kinds[k].name, o ? "back" : "front");
         snprintf(text, sizeof text, "%.3f ms for %d layers, %.3f ms for one, %.1f times; %ld pixels wrong", many, LAYERS, one, many / one, wrong);
         result(name, !wrong, text);
      }
      glDeleteProgram(p);
   }
}

int main(int argc, char **argv) {
   const char *what = argc > 1 ? argv[1] : ""; const int size = argc > 2 ? atoi(argv[2]) : 2048;
   if ((strcmp(what, "pictures") && strcmp(what, "speed")) || size < 64 || size > 4096) DIE("usage: gldepth pictures | speed [SIZE]");
   EGLDisplay d = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, NULL, NULL);
   if (!eglInitialize(d, NULL, NULL)) DIE("no EGL display");
   eglBindAPI(EGL_OPENGL_ES_API);
   const EGLint ca[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_SURFACE_TYPE, 0, EGL_NONE}, xa[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE};
   EGLConfig c; EGLint n = 0; if (!eglChooseConfig(d, ca, &c, 1, &n) || !n) DIE("no EGL config");
   EGLContext x = eglCreateContext(d, c, EGL_NO_CONTEXT, xa); if (!x || !eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, x)) DIE("no OpenGL ES 3.1 context");
   const char *r = (const char *)glGetString(GL_RENDERER); printf("driver: %s | %s\n", r, glGetString(GL_VERSION));
   if (strstr(r, "llvmpipe") && !getenv("ALLOW_SOFTWARE")) DIE("this is a software renderer");
   GLuint vao; glGenVertexArrays(1, &vao); glBindVertexArray(vao);
   if (*what == 's') speed(size);
   else {
      order("order_plain", PLAIN); order("order_holes", HOLES); order("order_any", ANY); order("order_greater", GREATER); order("order_less", LESS_);
      cull("cull_early_colour", 1, 1); cull("cull_early_depthonly", 1, 0); cull("cull_late_colour", 0, 1); cull("cull_late_depthonly", 0, 0);
      cover("cover_early_colour", 1, 1); cover("cover_early_depthonly", 1, 0); cover("cover_late_colour", 0, 1); cover("cover_late_depthonly", 0, 0);
      cut("cut_inside", 0); cut("cut_clipped", 1);
   }
   printf("done: %s\n", failed ? "FAIL" : "PASS"); return failed;
}
