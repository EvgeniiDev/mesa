// SPDX-License-Identifier: MIT
/*
 * m5-statistics: OpenGL pipeline statistics queries on Macs with an M5.
 *
 *   cc m5-statistics.c -o m5-statistics -lEGL -lGL -lm
 *   ./m5-statistics
 *
 * It opens no window, plays no sound, writes no file and needs no root.
 *
 *   --driver TEXT   end at once if the driver's version does not contain TEXT
 *   --any-gpu       run on something else than an M5 (to check this program)
 *
 * Every case clears a framebuffer of 120x100 pixels, draws while a query is active, reads the
 * picture back and compares each pixel, and compares the number that was counted. The colours
 * change from case to case, so a picture that was left over from an earlier case is wrong, too.
 * With GL_RASTERIZER_DISCARD, only the clear must be in the picture.
 *
 * Exit status: 0 every case passed, 1 at least one FAIL, 2 nothing was tested, 3 a case took longer
 * than a minute, 77 no FAIL, but at least one SKIP.
 */
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define EGL_NO_X11
#define MESA_EGL_NO_X11_HEADERS
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glcorearb.h>

#ifndef EGL_PLATFORM_SURFACELESS_MESA
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#endif

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

/* All functions come from eglGetProcAddress(), so any libGL will do. */
#define FUNCTIONS(F)                                                                               \
   F(PFNGLATTACHSHADERPROC, AttachShader)                                                          \
   F(PFNGLBEGINQUERYINDEXEDPROC, BeginQueryIndexed)                                                \
   F(PFNGLBEGINTRANSFORMFEEDBACKPROC, BeginTransformFeedback)                                      \
   F(PFNGLBINDBUFFERPROC, BindBuffer)                                                              \
   F(PFNGLBINDBUFFERRANGEPROC, BindBufferRange)                                                    \
   F(PFNGLBINDFRAMEBUFFERPROC, BindFramebuffer)                                                    \
   F(PFNGLBINDRENDERBUFFERPROC, BindRenderbuffer)                                                  \
   F(PFNGLBINDVERTEXARRAYPROC, BindVertexArray)                                                    \
   F(PFNGLBLITFRAMEBUFFERPROC, BlitFramebuffer)                                                    \
   F(PFNGLBUFFERDATAPROC, BufferData)                                                              \
   F(PFNGLCHECKFRAMEBUFFERSTATUSPROC, CheckFramebufferStatus)                                      \
   F(PFNGLCLEARBUFFERFVPROC, ClearBufferfv)                                                        \
   F(PFNGLCOMPILESHADERPROC, CompileShader)                                                        \
   F(PFNGLCREATEPROGRAMPROC, CreateProgram)                                                        \
   F(PFNGLCREATESHADERPROC, CreateShader)                                                          \
   F(PFNGLDELETEQUERIESPROC, DeleteQueries)                                                        \
   F(PFNGLDISABLEPROC, Disable)                                                                    \
   F(PFNGLDRAWARRAYSPROC, DrawArrays)                                                              \
   F(PFNGLDRAWARRAYSINSTANCEDPROC, DrawArraysInstanced)                                            \
   F(PFNGLDRAWBUFFERSPROC, DrawBuffers)                                                            \
   F(PFNGLDRAWELEMENTSINSTANCEDPROC, DrawElementsInstanced)                                        \
   F(PFNGLENABLEPROC, Enable)                                                                      \
   F(PFNGLENDQUERYINDEXEDPROC, EndQueryIndexed)                                                    \
   F(PFNGLENDTRANSFORMFEEDBACKPROC, EndTransformFeedback)                                          \
   F(PFNGLFRAMEBUFFERRENDERBUFFERPROC, FramebufferRenderbuffer)                                    \
   F(PFNGLGENBUFFERSPROC, GenBuffers)                                                              \
   F(PFNGLGENFRAMEBUFFERSPROC, GenFramebuffers)                                                    \
   F(PFNGLGENQUERIESPROC, GenQueries)                                                              \
   F(PFNGLGENRENDERBUFFERSPROC, GenRenderbuffers)                                                  \
   F(PFNGLGENVERTEXARRAYSPROC, GenVertexArrays)                                                    \
   F(PFNGLGETBUFFERSUBDATAPROC, GetBufferSubData)                                                  \
   F(PFNGLGETERRORPROC, GetError)                                                                  \
   F(PFNGLGETINTEGERVPROC, GetIntegerv)                                                            \
   F(PFNGLGETPROGRAMINFOLOGPROC, GetProgramInfoLog)                                                \
   F(PFNGLGETPROGRAMIVPROC, GetProgramiv)                                                          \
   F(PFNGLGETQUERYIVPROC, GetQueryiv)                                                              \
   F(PFNGLGETQUERYOBJECTUI64VPROC, GetQueryObjectui64v)                                            \
   F(PFNGLGETSHADERINFOLOGPROC, GetShaderInfoLog)                                                  \
   F(PFNGLGETSHADERIVPROC, GetShaderiv)                                                            \
   F(PFNGLGETSTRINGPROC, GetString)                                                                \
   F(PFNGLGETSTRINGIPROC, GetStringi)                                                              \
   F(PFNGLGETUNIFORMLOCATIONPROC, GetUniformLocation)                                              \
   F(PFNGLLINKPROGRAMPROC, LinkProgram)                                                            \
   F(PFNGLPATCHPARAMETERIPROC, PatchParameteri)                                                    \
   F(PFNGLPAUSETRANSFORMFEEDBACKPROC, PauseTransformFeedback)                                      \
   F(PFNGLPIXELSTOREIPROC, PixelStorei)                                                            \
   F(PFNGLPRIMITIVERESTARTINDEXPROC, PrimitiveRestartIndex)                                        \
   F(PFNGLREADBUFFERPROC, ReadBuffer)                                                              \
   F(PFNGLREADPIXELSPROC, ReadPixels)                                                              \
   F(PFNGLRENDERBUFFERSTORAGEMULTISAMPLEPROC, RenderbufferStorageMultisample)                      \
   F(PFNGLRESUMETRANSFORMFEEDBACKPROC, ResumeTransformFeedback)                                    \
   F(PFNGLSHADERSOURCEPROC, ShaderSource)                                                          \
   F(PFNGLTRANSFORMFEEDBACKVARYINGSPROC, TransformFeedbackVaryings)                                \
   F(PFNGLUNIFORM1IPROC, Uniform1i)                                                                \
   F(PFNGLUNIFORM4FPROC, Uniform4f)                                                                \
   F(PFNGLUSEPROGRAMPROC, UseProgram)                                                              \
   F(PFNGLVIEWPORTPROC, Viewport)

#define DECLARE(type, name) static type gl##name;
FUNCTIONS(DECLARE)

/* -- Results ------------------------------------------------------------------------------------ */

static unsigned passed, failed, skipped;
static char current[256] = "the start";

static void
write_all(const char *text)
{
   size_t left = strlen(text);
   while (left) {
      const ssize_t n = write(STDOUT_FILENO, text, left);
      if (n <= 0)
         return;
      text += n;
      left -= (size_t)n;
   }
}

/* Only calls that are allowed in a signal handler */
static void
on_signal(int sig)
{
   write_all(sig == SIGALRM ? "HANG  more than a minute in: " : "CRASH in: ");
   write_all(current);
   write_all("\nNO TOTAL, the program ended early\n");
   if (sig == SIGALRM)
      _exit(3);
   signal(sig, SIG_DFL);
   raise(sig);
}

static void
begin_case(const char *draw, const char *what)
{
   snprintf(current, sizeof(current), "%s / %s", draw, what);
   alarm(60);
}

static void
end_case(bool ok, const char *text)
{
   alarm(0);
   printf("%s  %s: %s\n", ok ? "PASS" : "FAIL", current, text);
   if (ok)
      passed++;
   else
      failed++;
}

static void
skip_case(const char *draw, const char *what, const char *why)
{
   printf("SKIP  %s / %s: %s\n", draw, what, why);
   skipped++;
}

static void
nothing_tested(const char *format, ...)
{
   va_list args;
   va_start(args, format);
   printf("NOTHING TESTED: ");
   vprintf(format, args);
   printf("\n");
   va_end(args);
   exit(2);
}

/* Text that grows by printf */
struct text {
   char s[3072];
   size_t len;
};

static void
add(struct text *t, const char *format, ...)
{
   va_list args;
   va_start(args, format);
   const int n = vsnprintf(t->s + t->len, sizeof(t->s) - t->len, format, args);
   va_end(args);
   if (n > 0) {
      t->len += (size_t)n;
      if (t->len >= sizeof(t->s))
         t->len = sizeof(t->s) - 1;
   }
}

/* -- Shaders ------------------------------------------------------------------------------------ */

/*
 * The small draws all make the same picture: each instance fills a rectangle of 30x20 pixels with
 * two triangles, 0 1 2 and 1 2 3. The rectangle can be in one of three rows. Its corners:
 *
 *   2---3
 *   | \ |
 *   0---1
 *
 * The triangles have opposite windings, which does not matter without culling. With one winding,
 * llvmpipe draws them as a rectangle and leaves them out of CLIPPING_OUTPUT_PRIMITIVES.
 */
#define WIDTH 120
#define HEIGHT 100
#define RECT_X 20
#define RECT_STEP_X 50
#define RECT_W 30
#define RECT_Y 10
#define RECT_STEP_Y 30
#define RECT_H 20

#define STR_(x) #x
#define STR(x) STR_(x)

static const char vs_place[] =
   "uniform int row;\n"
   "vec4 place(int corner) {\n"
   "   vec2 p = vec2(" STR(RECT_X) " + " STR(RECT_STEP_X) " * gl_InstanceID,\n"
   "                 " STR(RECT_Y) " + " STR(RECT_STEP_Y) " * row);\n"
   "   p += vec2(corner & 1, corner >> 1) * vec2(" STR(RECT_W) ", " STR(RECT_H) ");\n"
   "   return vec4(p / vec2(" STR(WIDTH) ", " STR(HEIGHT) ") * 2.0 - 1.0, 0.0, 1.0);\n"
   "}\n"
   /* 0 1 2 3 4 5 becomes 0 1 2 1 2 3 */
   "int corner_of(int v) { return v < 3 ? v : v - 2; }\n";

static const char vs_plain[] =
   "void main() { gl_Position = place(corner_of(gl_VertexID)); }\n";

static const char vs_indexed[] =
   "void main() { gl_Position = place(gl_VertexID); }\n";

/* Every second vertex is an adjacent one. If one of them is drawn, the picture is wrong. */
static const char vs_adjacency[] =
   "void main() {\n"
   "   bool adjacent = (gl_VertexID & 1) != 0;\n"
   "   gl_Position = adjacent ? vec4(0.95, 0.95, 0.0, 1.0) : place(corner_of(gl_VertexID >> 1));\n"
   "}\n";

/*
 * Draw number i has one triangle. It covers pixel i, and parts of the pixels to the right of it and
 * above it, which later draws paint over. So each pixel shows whether its own draw is there.
 */
#define MANY_DRAWS (WIDTH * HEIGHT)
#define MANY_DRAWS_NAME "12000 draws"
static const char vs_many[] =
   "uniform int salt;\n"
   "flat out vec4 many_colour;\n"
   "void main() {\n"
   "   int i = gl_VertexID / 3, k = gl_VertexID - 3 * i;\n"
   "   int y = i / " STR(WIDTH) ", x = i - " STR(WIDTH) " * y;\n"
   "   vec2 p = vec2(x + (k == 1 ? 2 : 0), y + (k == 2 ? 2 : 0));\n"
   "   gl_Position = vec4(p / vec2(" STR(WIDTH) ", " STR(HEIGHT) ") * 2.0 - 1.0, 0.0, 1.0);\n"
   "   many_colour = vec4((i * 37 + salt) & 255, (i * 101 + salt) & 255, (salt * 61) & 255, 255) /\n"
   "                 255.0;\n"
   "}\n";

static const char fs_small[] =
   "uniform vec4 colour;\n"
   "layout(location = 0) out vec4 out0;\n"
   "layout(location = 1) out vec4 out1;\n"
   "void main() { out0 = colour; out1 = vec4(1.0 - colour.rgb, 1.0); }\n";

static const char fs_many[] =
   "flat in vec4 many_colour;\n"
   "layout(location = 0) out vec4 out0;\n"
   "layout(location = 1) out vec4 out1;\n"
   "void main() { out0 = many_colour; out1 = vec4(1.0 - many_colour.rgb, 1.0); }\n";

/* Cuts each triangle into two, so the picture stays the same. */
static const char gs_split[] =
   "layout(triangles) in;\n"
   "layout(triangle_strip, max_vertices = 4) out;\n"
   "void main() {\n"
   "   vec4 a = gl_in[0].gl_Position, b = gl_in[1].gl_Position, c = gl_in[2].gl_Position;\n"
   "   gl_Position = a; EmitVertex();\n"
   "   gl_Position = b; EmitVertex();\n"
   "   gl_Position = (a + c) * 0.5; EmitVertex();\n"
   "   gl_Position = c; EmitVertex();\n"
   "   EndPrimitive();\n"
   "}\n";

/* One point for each triangle, in stream 1 only: nothing is drawn. */
static const char vs_stream[] =
   "flat out int id;\n"
   "void main() { id = 100 + 10 * gl_InstanceID + gl_VertexID / 3; gl_Position = vec4(0.0); }\n";

static const char gs_stream[] =
   "layout(triangles) in;\n"
   "layout(points, max_vertices = 1) out;\n"
   "flat in int id[];\n"
   "layout(stream = 1) out vec4 captured;\n"
   "void main() {\n"
   "   captured = vec4(id[0]) + vec4(0.0, 0.25, 0.5, 0.75);\n"
   "   EmitStreamVertex(1);\n"
   "   EndStreamPrimitive(1);\n"
   "}\n";

/* With all levels 2, a patch becomes 6 triangles that have 7 vertices. */
#define PATCH_TRIANGLES 6
#define PATCH_VERTICES 7
static const char tcs[] =
   "layout(vertices = 3) out;\n"
   "void main() {\n"
   "   gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
   "   gl_TessLevelInner[0] = 2.0;\n"
   "   gl_TessLevelOuter[0] = 2.0;\n"
   "   gl_TessLevelOuter[1] = 2.0;\n"
   "   gl_TessLevelOuter[2] = 2.0;\n"
   "}\n";

static const char tes[] =
   "layout(triangles, equal_spacing) in;\n"
   "void main() {\n"
   "   gl_Position = gl_TessCoord.x * gl_in[0].gl_Position +\n"
   "                 gl_TessCoord.y * gl_in[1].gl_Position +\n"
   "                 gl_TessCoord.z * gl_in[2].gl_Position;\n"
   "}\n";

static void
attach(GLuint program, GLenum stage, const char *helpers, const char *source)
{
   const char *const parts[] = {"#version 400 core\n", helpers, source};
   const GLuint shader = glCreateShader(stage);
   GLint ok = 0;
   glShaderSource(shader, ARRAY_SIZE(parts), parts, NULL);
   glCompileShader(shader);
   glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
   if (!ok) {
      char log[2048] = "";
      glGetShaderInfoLog(shader, sizeof(log), NULL, log);
      nothing_tested("a shader does not compile: %s\n%s", log, source);
   }
   glAttachShader(program, shader);
}

struct shaders {
   const char *vs_helpers, *vs, *tcs, *tes, *gs, *fs, *captured;
};

static GLuint
create_program(const struct shaders *s)
{
   const GLuint program = glCreateProgram();
   GLint ok = 0;
   attach(program, GL_VERTEX_SHADER, s->vs_helpers ? s->vs_helpers : "", s->vs);
   if (s->tcs)
      attach(program, GL_TESS_CONTROL_SHADER, "", s->tcs);
   if (s->tes)
      attach(program, GL_TESS_EVALUATION_SHADER, "", s->tes);
   if (s->gs)
      attach(program, GL_GEOMETRY_SHADER, "", s->gs);
   attach(program, GL_FRAGMENT_SHADER, "", s->fs);
   if (s->captured)
      glTransformFeedbackVaryings(program, 1, &s->captured, GL_INTERLEAVED_ATTRIBS);
   glLinkProgram(program);
   glGetProgramiv(program, GL_LINK_STATUS, &ok);
   if (!ok) {
      char log[2048] = "";
      glGetProgramInfoLog(program, sizeof(log), NULL, log);
      nothing_tested("a program does not link: %s", log);
   }
   return program;
}

/* -- Pictures ----------------------------------------------------------------------------------- */

/* One attachment without multisampling, or two with 4 samples */
enum target { ONE_ATTACHMENT, TWO_ATTACHMENTS_MSAA, NUM_TARGETS };

static GLuint framebuffers[NUM_TARGETS], resolve_framebuffer;

static GLuint
create_framebuffer(unsigned attachments, unsigned samples)
{
   static const GLenum buffers[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
   GLuint framebuffer;
   glGenFramebuffers(1, &framebuffer);
   glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
   for (unsigned i = 0; i < attachments; ++i) {
      GLuint renderbuffer;
      glGenRenderbuffers(1, &renderbuffer);
      glBindRenderbuffer(GL_RENDERBUFFER, renderbuffer);
      glRenderbufferStorageMultisample(GL_RENDERBUFFER, (GLsizei)samples, GL_RGBA8, WIDTH, HEIGHT);
      glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_RENDERBUFFER,
                                renderbuffer);
   }
   glDrawBuffers((GLsizei)attachments, buffers);
   if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
      nothing_tested("the framebuffer with %u attachments and %u samples is not complete",
                     attachments, samples);
   return framebuffer;
}

struct colour {
   uint8_t c[4];
};

/* The number of the case. The colours depend on it, and those of one case differ from those of the
 * case before by much more than the tolerance of check_picture(). */
static unsigned salt;

static struct colour
draw_colour(unsigned row)
{
   return (struct colour){{(uint8_t)(salt * 29 + row * 70), (uint8_t)(200 - row * 60), 40, 255}};
}

static struct colour
clear_colour(void)
{
   return (struct colour){{(uint8_t)(salt * 43 + 90), 20, (uint8_t)(120 + salt % 3 * 40), 255}};
}

static struct colour
many_colour(unsigned i)
{
   return (struct colour){
      {(uint8_t)(i * 37 + salt), (uint8_t)(i * 101 + salt), (uint8_t)(salt * 61), 255}};
}

/* What the shaders write to the second attachment */
static struct colour
second(struct colour c)
{
   return (struct colour){
      {(uint8_t)(255 - c.c[0]), (uint8_t)(255 - c.c[1]), (uint8_t)(255 - c.c[2]), 255}};
}

static void
begin_picture(enum target target)
{
   salt++;
   glBindFramebuffer(GL_FRAMEBUFFER, framebuffers[target]);
   glViewport(0, 0, WIDTH, HEIGHT);
   for (int i = 0; i < (target == TWO_ATTACHMENTS_MSAA ? 2 : 1); ++i) {
      const struct colour c = i ? second(clear_colour()) : clear_colour();
      const GLfloat value[4] = {c.c[0] / 255.0f, c.c[1] / 255.0f, c.c[2] / 255.0f, 1.0f};
      glClearBufferfv(GL_COLOR, i, value);
   }
}

/* Which picture is right: rows is a mask of the rows that have rectangles, MANY is the picture of
 * the many draws. */
#define MANY 0x100u

static struct colour
right_pixel(unsigned rows, unsigned x, unsigned y)
{
   if (rows == MANY)
      return many_colour(y * WIDTH + x);

   for (unsigned row = 0; row < 3; ++row) {
      const unsigned y0 = RECT_Y + RECT_STEP_Y * row;
      if (!(rows & (1u << row)) || y < y0 || y >= y0 + RECT_H)
         continue;
      for (unsigned instance = 0; instance < 2; ++instance) {
         const unsigned x0 = RECT_X + RECT_STEP_X * instance;
         if (x >= x0 && x < x0 + RECT_W)
            return draw_colour(row);
      }
   }
   return clear_colour();
}

static bool
check_picture(struct text *t, enum target target, unsigned rows)
{
   static struct colour pixels[HEIGHT][WIDTH];
   bool ok = true;
   for (int attachment = 0; attachment < (target == TWO_ATTACHMENTS_MSAA ? 2 : 1); ++attachment) {
      glBindFramebuffer(GL_FRAMEBUFFER, framebuffers[target]);
      if (target == TWO_ATTACHMENTS_MSAA) {
         glReadBuffer(GL_COLOR_ATTACHMENT0 + (GLenum)attachment);
         glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resolve_framebuffer);
         glBlitFramebuffer(0, 0, WIDTH, HEIGHT, 0, 0, WIDTH, HEIGHT, GL_COLOR_BUFFER_BIT,
                           GL_NEAREST);
         glBindFramebuffer(GL_READ_FRAMEBUFFER, resolve_framebuffer);
      }
      memset(pixels, 0xa5, sizeof(pixels));
      glReadPixels(0, 0, WIDTH, HEIGHT, GL_RGBA, GL_UNSIGNED_BYTE, pixels);

      unsigned wrong = 0, first_x = 0, first_y = 0;
      for (unsigned y = 0; y < HEIGHT; ++y) {
         for (unsigned x = 0; x < WIDTH; ++x) {
            struct colour want = right_pixel(rows, x, y);
            if (attachment)
               want = second(want);
            bool same = true;
            for (unsigned c = 0; c < 4; ++c)
               same &= abs(pixels[y][x].c[c] - want.c[c]) <= 1;
            if (!same && !wrong++) {
               first_x = x;
               first_y = y;
            }
         }
      }
      if (wrong) {
         struct colour want = right_pixel(rows, first_x, first_y);
         if (attachment)
            want = second(want);
         const struct colour got = pixels[first_y][first_x];
         add(t, "; picture%s WRONG in %u of %u pixels, the first at %u,%u is %u,%u,%u,%u, right %u,%u,%u,%u",
             target == TWO_ATTACHMENTS_MSAA ? attachment ? " of attachment 1" : " of attachment 0" : "",
             wrong, WIDTH * HEIGHT, first_x, first_y, got.c[0], got.c[1], got.c[2], got.c[3],
             want.c[0], want.c[1], want.c[2], want.c[3]);
         ok = false;
      }
   }
   if (ok)
      add(t, target == TWO_ATTACHMENTS_MSAA ? "; both pictures right" : "; picture right");
   return ok;
}

static bool
check_errors(struct text *t)
{
   bool ok = true;
   for (unsigned i = 0; i < 8; ++i) {
      const GLenum error = glGetError();
      if (error == GL_NO_ERROR)
         break;
      add(t, "; GL ERROR 0x%x", error);
      ok = false;
   }
   return ok;
}

/* -- Queries ------------------------------------------------------------------------------------ */

enum counter {
   VERTICES, PRIMITIVES, VS_RUNS, PATCHES, TES_RUNS, GS_RUNS, GS_PRIMITIVES, CLIP_IN, CLIP_OUT,
   GENERATED,
   NUM_COUNTERS
};

static const struct {
   GLenum target;
   const char *name;
} counters[NUM_COUNTERS] = {
   [VERTICES] = {GL_VERTICES_SUBMITTED, "VERTICES_SUBMITTED"},
   [PRIMITIVES] = {GL_PRIMITIVES_SUBMITTED, "PRIMITIVES_SUBMITTED"},
   [VS_RUNS] = {GL_VERTEX_SHADER_INVOCATIONS, "VERTEX_SHADER_INVOCATIONS"},
   [PATCHES] = {GL_TESS_CONTROL_SHADER_PATCHES, "TESS_CONTROL_SHADER_PATCHES"},
   [TES_RUNS] = {GL_TESS_EVALUATION_SHADER_INVOCATIONS, "TESS_EVALUATION_SHADER_INVOCATIONS"},
   [GS_RUNS] = {GL_GEOMETRY_SHADER_INVOCATIONS, "GEOMETRY_SHADER_INVOCATIONS"},
   [GS_PRIMITIVES] = {GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED, "GEOMETRY_SHADER_PRIMITIVES_EMITTED"},
   [CLIP_IN] = {GL_CLIPPING_INPUT_PRIMITIVES, "CLIPPING_INPUT_PRIMITIVES"},
   [CLIP_OUT] = {GL_CLIPPING_OUTPUT_PRIMITIVES, "CLIPPING_OUTPUT_PRIMITIVES"},
   [GENERATED] = {GL_PRIMITIVES_GENERATED, "PRIMITIVES_GENERATED"},
};

static bool is_m5, has_statistics, has_overflow;

/* Why the driver cannot count this, or NULL */
static const char *
cannot_count(GLenum target)
{
   const bool overflow =
      target == GL_TRANSFORM_FEEDBACK_OVERFLOW || target == GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW;
   const bool old =
      target == GL_PRIMITIVES_GENERATED || target == GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN;
   if (overflow && !has_overflow)
      return "the driver has no GL_ARB_transform_feedback_overflow_query";
   if (!overflow && !old && !has_statistics)
      return "the driver has no GL_ARB_pipeline_statistics_query";

   GLint bits = 0;
   glGetQueryiv(target, GL_QUERY_COUNTER_BITS, &bits);
   return bits ? NULL : "the driver says that this counter has 0 bits";
}

/* The right result, where the OpenGL specification leaves it open with more than one number */
enum rule {
   NOT_CHECKED,
   ONLY,    /* lo */
   EITHER,  /* lo or hi */
   BETWEEN, /* lo to hi */
   OURS,    /* hi on M5, lo or hi on another GPU */
};

struct range {
   enum rule rule;
   uint64_t lo, hi;
   const char *why;
};

#define EXACT(n) {ONLY, (n), (n), NULL}
#define OPEN_EITHER(lo, hi, why) {EITHER, (lo), (hi), (why)}
#define OPEN_BETWEEN(lo, hi, why) {BETWEEN, (lo), (hi), (why)}

/* Two numbers are open in the specification, but not in our driver, so these are exact. */
#define CLIP_OUT_IS(n)                                                                             \
   {ONLY, (n), (n), "OpenGL allows more, our driver counts one for each primitive"}
#define RUNS_ARE(n) {ONLY, (n), (n), "OpenGL allows others, our driver counts one for each vertex"}
#define CLIP_DISCARDED(n) {OURS, 0, (n), "OpenGL allows 0 with discard, our driver counts them"}

static void
add_number(struct text *t, uint64_t value, const struct range *r)
{
   const bool only_hi = r->rule == ONLY || (r->rule == OURS && is_m5);
   add(t, "%llu, right %llu", (unsigned long long)value,
       (unsigned long long)(only_hi ? r->hi : r->lo));
   if (!only_hi)
      add(t, " %s %llu", r->rule == BETWEEN ? "to" : "or", (unsigned long long)r->hi);
   if (r->why)
      add(t, " (%s)", r->why);
}

static bool
in_range(uint64_t value, const struct range *r)
{
   if (r->rule == BETWEEN)
      return value >= r->lo && value <= r->hi;
   if (r->rule == OURS && is_m5)
      return value == r->hi;
   return value == r->lo || value == r->hi;
}

/* -- Draws with the picture of two rectangles --------------------------------------------------- */

struct program {
   GLuint id;
   GLint row, colour, salt;
};

static struct program plain, indexed, adjacency, split, split_indexed, tess, many, stream;

static struct program
get_program(const struct shaders *s)
{
   const GLuint id = create_program(s);
   return (struct program){
      .id = id,
      .row = glGetUniformLocation(id, "row"),
      .colour = glGetUniformLocation(id, "colour"),
      .salt = glGetUniformLocation(id, "salt"),
   };
}

/* Draw with GL_RASTERIZER_DISCARD. It is off for the clear, which would be discarded, too. */
static bool discard;

#define RESTART 0xffff
enum index_kind { NO_INDICES, INDICES, INDICES_RESTART, NUM_INDEX_KINDS };
static GLuint index_buffers[NUM_INDEX_KINDS];

struct draw {
   const char *name;
   const struct program *program;
   GLenum mode;
   GLsizei count;
   enum index_kind indices;
   enum target target;
   struct range right[NUM_COUNTERS];
};

static void
do_draw(const struct draw *d, unsigned row)
{
   const struct colour c = draw_colour(row);
   glUseProgram(d->program->id);
   glUniform1i(d->program->row, (GLint)row);
   glUniform4f(d->program->colour, c.c[0] / 255.0f, c.c[1] / 255.0f, c.c[2] / 255.0f, 1.0f);
   if (d->mode == GL_PATCHES)
      glPatchParameteri(GL_PATCH_VERTICES, 3);

   if (d->indices == NO_INDICES) {
      glDrawArraysInstanced(d->mode, 0, d->count, 2);
      return;
   }
   glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, index_buffers[d->indices]);
   if (d->indices == INDICES_RESTART) {
      glEnable(GL_PRIMITIVE_RESTART);
      glPrimitiveRestartIndex(RESTART);
   }
   glDrawElementsInstanced(d->mode, d->count, GL_UNSIGNED_SHORT, NULL, 2);
   glDisable(GL_PRIMITIVE_RESTART);
}

/* One case: these draws, one in each row, with the counters of the mask active. right has the sum
 * for all draws. */
static void
draw_case(const char *name, const char *what, const struct draw *const *draws, unsigned num_draws,
          unsigned mask, const struct range *right)
{
   GLuint queries[NUM_COUNTERS] = {0};
   uint64_t values[NUM_COUNTERS] = {0};
   struct text t = {{0}, 0};
   unsigned rows = 0, num_queries = 0;
   bool ok = true;

   begin_case(name, what);
   begin_picture(draws[0]->target);
   glGenQueries(NUM_COUNTERS, queries);
   for (unsigned i = 0; i < NUM_COUNTERS; ++i) {
      if (mask & (1u << i))
         glBeginQueryIndexed(counters[i].target, 0, queries[i]);
   }
   if (discard)
      glEnable(GL_RASTERIZER_DISCARD);
   for (unsigned i = 0; i < num_draws; ++i) {
      const unsigned row = num_draws == 1 ? 1 : i;
      do_draw(draws[i], row);
      rows |= discard ? 0 : 1u << row;
   }
   glDisable(GL_RASTERIZER_DISCARD);
   for (unsigned i = 0; i < NUM_COUNTERS; ++i) {
      if (mask & (1u << i))
         glEndQueryIndexed(counters[i].target, 0);
   }

   /* The picture first, so that a dropped batch cannot hide behind the wait for a query. */
   struct text picture = {{0}, 0};
   ok &= check_picture(&picture, draws[0]->target, rows);

   for (unsigned i = 0; i < NUM_COUNTERS; ++i) {
      if (!(mask & (1u << i)))
         continue;
      GLuint64 value = UINT64_MAX;
      glGetQueryObjectui64v(queries[i], GL_QUERY_RESULT, &value);
      values[i] = value;
      ok &= in_range(value, &right[i]);
      num_queries++;
   }
   for (unsigned i = 0, n = 0; i < NUM_COUNTERS; ++i) {
      if (!(mask & (1u << i)))
         continue;
      if (num_queries == 1) {
         add_number(&t, values[i], &right[i]);
         continue;
      }
      add(&t, "%s%s ", n++ ? "; " : "", counters[i].name);
      if (in_range(values[i], &right[i]))
         add(&t, "%llu ok", (unsigned long long)values[i]);
      else
         add_number(&t, values[i], &right[i]);
   }
   if (!num_queries)
      add(&t, "no query is active");
   add(&t, "%s", picture.s);
   ok &= check_errors(&t);
   glDeleteQueries(NUM_COUNTERS, queries);
   end_case(ok, t.s);
}

/* The draw without a query, with each counter alone, and with all of them at once */
static void
draw_cases(const char *name, const struct draw *const *draws, unsigned num_draws,
           const struct range *right)
{
   unsigned all = 0;
   draw_case(name, "no query", draws, num_draws, 0, right);
   for (unsigned i = 0; i < NUM_COUNTERS; ++i) {
      if (right[i].rule == NOT_CHECKED)
         continue;
      const char *why = cannot_count(counters[i].target);
      if (why) {
         skip_case(name, counters[i].name, why);
         continue;
      }
      draw_case(name, counters[i].name, draws, num_draws, 1u << i, right);
      all |= 1u << i;
   }
   if (all)
      draw_case(name, "all at once", draws, num_draws, all, right);
   else
      skip_case(name, "all at once", "the driver has none of these counters");
}

/* -- Many draws --------------------------------------------------------------------------------- */

static double
seconds(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Memory that is still free, in MiB, or -1 */
static long
free_memory(void)
{
   long kib = -1024;
   char line[128];
   FILE *f = fopen("/proc/meminfo", "r");
   if (!f)
      return -1;
   while (fgets(line, sizeof(line), f)) {
      if (sscanf(line, "MemAvailable: %ld kB", &kib) == 1)
         break;
   }
   fclose(f);
   return kib / 1024;
}

static void
many_draws_case(const char *name, enum target target, bool count)
{
   const struct range right = EXACT(3 * MANY_DRAWS);
   const char *what = count ? counters[VERTICES].name : "no query";
   const char *why = count ? cannot_count(counters[VERTICES].target) : NULL;
   if (why) {
      skip_case(name, what, why);
      return;
   }

   struct text t = {{0}, 0};
   GLuint query = 0;
   bool ok = true;
   begin_case(name, what);
   begin_picture(target);
   glUseProgram(many.id);
   glUniform1i(many.salt, (GLint)(salt & 255));
   glGenQueries(1, &query);
   const long before = free_memory();
   const double start = seconds();
   if (count)
      glBeginQueryIndexed(counters[VERTICES].target, 0, query);
   if (discard)
      glEnable(GL_RASTERIZER_DISCARD);
   for (GLint i = 0; i < MANY_DRAWS; ++i)
      glDrawArrays(GL_TRIANGLES, 3 * i, 3);
   glDisable(GL_RASTERIZER_DISCARD);
   if (count)
      glEndQueryIndexed(counters[VERTICES].target, 0);
   const long after = free_memory();

   struct text picture = {{0}, 0};
   ok &= check_picture(&picture, target, discard ? 0 : MANY);
   if (count) {
      GLuint64 value = UINT64_MAX;
      glGetQueryObjectui64v(query, GL_QUERY_RESULT, &value);
      ok &= in_range(value, &right);
      add_number(&t, value, &right);
   } else {
      add(&t, "no query is active");
   }
   add(&t, "%s", picture.s);
   ok &= check_errors(&t);
   glDeleteQueries(1, &query);
   add(&t, "; took %.2f s, free memory before %ld MiB, after the draws %ld MiB", seconds() - start,
       before, after);
   end_case(ok, t.s);
}

/* -- Transform feedback of stream 1 ------------------------------------------------------------- */

enum feedback { FEEDBACK_OFF, FEEDBACK_PAUSED, FEEDBACK_TOO_SMALL, FEEDBACK_FITS };

#define NUM_POINTS 4
#define NOT_WRITTEN (-1.0f)

static GLuint feedback_buffer;

static void
stream_case(const char *name, enum feedback feedback, const char *what, GLenum target, GLuint index,
            uint64_t expected)
{
   const char *why = cannot_count(target);
   if (why) {
      skip_case(name, what, why);
      return;
   }

   const unsigned room = feedback == FEEDBACK_TOO_SMALL ? NUM_POINTS - 1 : NUM_POINTS;
   const unsigned captured =
      feedback == FEEDBACK_OFF || feedback == FEEDBACK_PAUSED ? 0 : room;
   const struct range right = EXACT(expected);
   float data[NUM_POINTS][4];
   struct text t = {{0}, 0};
   GLuint query = 0;
   GLuint64 value = UINT64_MAX;
   bool ok = true;

   begin_case(name, what);
   begin_picture(ONE_ATTACHMENT);
   for (unsigned i = 0; i < NUM_POINTS * 4; ++i)
      data[i / 4][i % 4] = NOT_WRITTEN;
   glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, feedback_buffer);
   glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, sizeof(data), data, GL_STATIC_READ);
   glBindBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, feedback_buffer, 0,
                     (GLsizeiptr)(room * sizeof(data[0])));

   glUseProgram(stream.id);
   if (feedback != FEEDBACK_OFF)
      glBeginTransformFeedback(GL_POINTS);
   if (feedback == FEEDBACK_PAUSED)
      glPauseTransformFeedback();
   glGenQueries(1, &query);
   glBeginQueryIndexed(target, index, query);
   glDrawArraysInstanced(GL_TRIANGLES, 0, 6, 2);
   glEndQueryIndexed(target, index);
   if (feedback == FEEDBACK_PAUSED)
      glResumeTransformFeedback();
   if (feedback != FEEDBACK_OFF)
      glEndTransformFeedback();

   /* Nothing is drawn, but the clear must be there. */
   struct text picture = {{0}, 0};
   ok &= check_picture(&picture, ONE_ATTACHMENT, 0);
   glGetQueryObjectui64v(query, GL_QUERY_RESULT, &value);
   ok &= in_range(value, &right);
   add_number(&t, value, &right);

   glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof(data), data);
   unsigned wrong = 0;
   for (unsigned i = 0; i < NUM_POINTS * 4; ++i) {
      const unsigned point = i / 4, component = i % 4;
      const float want = point < captured
                            ? (float)(100 + 10 * (point / 2) + point % 2) + 0.25f * (float)component
                            : NOT_WRITTEN;
      if (data[point][component] != want && !wrong++)
         add(&t, "; captured data WRONG, the first at point %u component %u is %g, right %g", point,
             component, (double)data[point][component], (double)want);
   }
   if (wrong)
      ok = false;
   else
      add(&t, "; captured data right (%u points)", captured);
   add(&t, "%s", picture.s);
   ok &= check_errors(&t);
   glDeleteQueries(1, &query);
   end_case(ok, t.s);
}

static void
stream_cases(const char *name, enum feedback feedback, unsigned written, bool overflow)
{
   stream_case(name, feedback, "PRIMITIVES_GENERATED of stream 1", GL_PRIMITIVES_GENERATED, 1,
               NUM_POINTS);
   stream_case(name, feedback, "TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN of stream 1",
               GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, 1, written);
   stream_case(name, feedback, "TRANSFORM_FEEDBACK_STREAM_OVERFLOW of stream 1",
               GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW, 1, overflow);
   stream_case(name, feedback, "TRANSFORM_FEEDBACK_OVERFLOW", GL_TRANSFORM_FEEDBACK_OVERFLOW, 0,
               overflow);
}

/* -- Start -------------------------------------------------------------------------------------- */

static bool
has_word(const char *list, const char *word)
{
   const size_t len = strlen(word);
   for (const char *s = list; s && (s = strstr(s, word)); s += len) {
      if ((s == list || s[-1] == ' ') && (s[len] == ' ' || !s[len]))
         return true;
   }
   return false;
}

static bool
start_context(EGLDisplay display)
{
   static const EGLint versions[][2] = {{4, 6}, {4, 5}, {4, 3}, {4, 0}};
   EGLint major, minor;
   if (display == EGL_NO_DISPLAY || !eglInitialize(display, &major, &minor))
      return false;
   if (!eglBindAPI(EGL_OPENGL_API))
      return false;

   /* Without a surface, any config will do. */
   EGLConfig config = NULL;
   if (!has_word(eglQueryString(display, EGL_EXTENSIONS), "EGL_KHR_no_config_context")) {
      static const EGLint attribs[] = {EGL_SURFACE_TYPE, 0, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                                       EGL_NONE};
      EGLint num = 0;
      if (!eglChooseConfig(display, attribs, &config, 1, &num) || !num)
         return false;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(versions); ++i) {
      const EGLint attribs[] = {EGL_CONTEXT_MAJOR_VERSION,
                                versions[i][0],
                                EGL_CONTEXT_MINOR_VERSION,
                                versions[i][1],
                                EGL_CONTEXT_OPENGL_PROFILE_MASK,
                                EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                                EGL_NONE};
      const EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, attribs);
      if (context != EGL_NO_CONTEXT)
         return eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context);
   }
   return false;
}

static void
start_egl(void)
{
   const char *extensions = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
   if (!has_word(extensions, "EGL_EXT_platform_base"))
      nothing_tested("EGL has no EGL_EXT_platform_base");
   PFNEGLGETPLATFORMDISPLAYEXTPROC get_display =
      (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");

   if (has_word(extensions, "EGL_MESA_platform_surfaceless") &&
       start_context(get_display(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL)))
      return;

   PFNEGLQUERYDEVICESEXTPROC query_devices =
      (PFNEGLQUERYDEVICESEXTPROC)eglGetProcAddress("eglQueryDevicesEXT");
   EGLDeviceEXT devices[16];
   EGLint num = 0;
   if (has_word(extensions, "EGL_EXT_platform_device") && query_devices &&
       query_devices(ARRAY_SIZE(devices), devices, &num)) {
      for (EGLint i = 0; i < num; ++i) {
         if (start_context(get_display(EGL_PLATFORM_DEVICE_EXT, devices[i], NULL)))
            return;
      }
   }
   nothing_tested("no OpenGL 4.0 context without a window (EGL error 0x%x)", eglGetError());
}

static void
load_functions(void)
{
#define LOAD(type, name)                                                                           \
   if (!(gl##name = (type)eglGetProcAddress("gl" #name)))                                          \
      nothing_tested("there is no gl" #name);
   FUNCTIONS(LOAD)
}

int
main(int argc, char **argv)
{
   const char *driver = NULL;
   bool any_gpu = false;
   for (int i = 1; i < argc; ++i) {
      if (!strcmp(argv[i], "--any-gpu")) {
         any_gpu = true;
      } else if (!strcmp(argv[i], "--driver") && i + 1 < argc) {
         driver = argv[++i];
      } else {
         fprintf(stderr, "usage: %s [--driver TEXT] [--any-gpu]\n", argv[0]);
         return 2;
      }
   }

   /* Keep the lines that are done if the program ends early. */
   setvbuf(stdout, NULL, _IOLBF, 0);
   signal(SIGALRM, on_signal);
   signal(SIGSEGV, on_signal);
   signal(SIGBUS, on_signal);
   signal(SIGILL, on_signal);
   signal(SIGFPE, on_signal);
   signal(SIGABRT, on_signal);
   alarm(60);

   start_egl();
   load_functions();

   const char *renderer = (const char *)glGetString(GL_RENDERER);
   const char *version = (const char *)glGetString(GL_VERSION);
   const char *use_llvm = getenv("DRAW_USE_LLVM");
   printf("GPU:     %s\n", renderer ? renderer : "(none)");
   printf("Driver:  %s, %s\n", version ? version : "(none)",
          (const char *)glGetString(GL_VENDOR));
   printf("Setting: DRAW_USE_LLVM=%s\n", use_llvm ? use_llvm : "(not set)");
   if (!renderer || !version)
      nothing_tested("the driver has no name");
   if (driver && !strstr(version, driver))
      nothing_tested("this is not the driver that you asked for, its version has no \"%s\"", driver);
   is_m5 = strstr(renderer, "Apple M5") != NULL;
   if (!any_gpu && !is_m5)
      nothing_tested("this is not an M5 (--any-gpu runs the cases anyway)");

   GLint num_extensions = 0, gl_major = 0, gl_minor = 0;
   glGetIntegerv(GL_MAJOR_VERSION, &gl_major);
   glGetIntegerv(GL_MINOR_VERSION, &gl_minor);
   has_statistics = has_overflow = gl_major * 10 + gl_minor >= 46;
   glGetIntegerv(GL_NUM_EXTENSIONS, &num_extensions);
   for (GLint i = 0; i < num_extensions; ++i) {
      const char *name = (const char *)glGetStringi(GL_EXTENSIONS, (GLuint)i);
      has_statistics |= !strcmp(name, "GL_ARB_pipeline_statistics_query");
      has_overflow |= !strcmp(name, "GL_ARB_transform_feedback_overflow_query");
   }

   GLuint vertex_array;
   glGenVertexArrays(1, &vertex_array);
   glBindVertexArray(vertex_array);
   glPixelStorei(GL_PACK_ALIGNMENT, 1);
   framebuffers[ONE_ATTACHMENT] = create_framebuffer(1, 0);
   framebuffers[TWO_ATTACHMENTS_MSAA] = create_framebuffer(2, 4);
   resolve_framebuffer = create_framebuffer(1, 0);

   static const GLushort indices[] = {0, 1, 2, 1, 2, 3};
   static const GLushort restart_indices[] = {0, 1, 2, RESTART, 1, 2, 3};
   glGenBuffers(NUM_INDEX_KINDS, index_buffers);
   glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, index_buffers[INDICES]);
   glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);
   glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, index_buffers[INDICES_RESTART]);
   glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(restart_indices), restart_indices, GL_STATIC_DRAW);
   glGenBuffers(1, &feedback_buffer);

   plain = get_program(&(struct shaders){.vs_helpers = vs_place, .vs = vs_plain, .fs = fs_small});
   indexed =
      get_program(&(struct shaders){.vs_helpers = vs_place, .vs = vs_indexed, .fs = fs_small});
   adjacency =
      get_program(&(struct shaders){.vs_helpers = vs_place, .vs = vs_adjacency, .fs = fs_small});
   split = get_program(&(struct shaders){
      .vs_helpers = vs_place, .vs = vs_plain, .gs = gs_split, .fs = fs_small});
   split_indexed = get_program(&(struct shaders){
      .vs_helpers = vs_place, .vs = vs_indexed, .gs = gs_split, .fs = fs_small});
   tess = get_program(&(struct shaders){
      .vs_helpers = vs_place, .vs = vs_plain, .tcs = tcs, .tes = tes, .fs = fs_small});
   many = get_program(&(struct shaders){.vs = vs_many, .fs = fs_many});
   stream = get_program(
      &(struct shaders){.vs = vs_stream, .gs = gs_stream, .fs = fs_small, .captured = "captured"});
   struct text setup = {{0}, 0};
   if (!check_errors(&setup))
      nothing_tested("the setup failed%s", setup.s);

   /* Each draw has two instances with two triangles or patches. */
#define SHARED OPEN_BETWEEN(8, 12, "OpenGL lets the driver reuse shared vertices")

   static const struct draw draws[] = {
      {
         "triangles", &plain, GL_TRIANGLES, 6, NO_INDICES, ONE_ATTACHMENT,
         {
            [VERTICES] = EXACT(12), [PRIMITIVES] = EXACT(4), [VS_RUNS] = RUNS_ARE(12),
            [CLIP_IN] = EXACT(4), [CLIP_OUT] = CLIP_OUT_IS(4), [GENERATED] = EXACT(4),
         },
      },
      {
         "indices", &indexed, GL_TRIANGLES, 6, INDICES, ONE_ATTACHMENT,
         {
            [VERTICES] = EXACT(12), [PRIMITIVES] = EXACT(4), [VS_RUNS] = SHARED,
            [CLIP_IN] = EXACT(4), [CLIP_OUT] = CLIP_OUT_IS(4), [GENERATED] = EXACT(4),
         },
      },
      {
         "primitive restart", &indexed, GL_TRIANGLES, 7, INDICES_RESTART, ONE_ATTACHMENT,
         {
            [VERTICES] = EXACT(12), [PRIMITIVES] = EXACT(4), [VS_RUNS] = SHARED,
            [CLIP_IN] = EXACT(4), [CLIP_OUT] = CLIP_OUT_IS(4), [GENERATED] = EXACT(4),
         },
      },
      {
         "two attachments, 4x MSAA", &plain, GL_TRIANGLES, 6, NO_INDICES, TWO_ATTACHMENTS_MSAA,
         {
            [VERTICES] = EXACT(12), [PRIMITIVES] = EXACT(4), [VS_RUNS] = RUNS_ARE(12),
            [CLIP_IN] = EXACT(4), [CLIP_OUT] = CLIP_OUT_IS(4), [GENERATED] = EXACT(4),
         },
      },
      {
         "geometry shader", &split, GL_TRIANGLES, 6, NO_INDICES, ONE_ATTACHMENT,
         {
            [VERTICES] = EXACT(12), [PRIMITIVES] = EXACT(4), [VS_RUNS] = RUNS_ARE(12),
            [GS_RUNS] = EXACT(4), [GS_PRIMITIVES] = EXACT(8),
            [CLIP_IN] = EXACT(8), [CLIP_OUT] = CLIP_OUT_IS(8), [GENERATED] = EXACT(8),
         },
      },
      {
         "geometry shader, indices", &split_indexed, GL_TRIANGLES, 6, INDICES, ONE_ATTACHMENT,
         {
            [VERTICES] = EXACT(12), [PRIMITIVES] = EXACT(4), [VS_RUNS] = SHARED,
            [GS_RUNS] = EXACT(4), [GS_PRIMITIVES] = EXACT(8),
            [CLIP_IN] = EXACT(8), [CLIP_OUT] = CLIP_OUT_IS(8), [GENERATED] = EXACT(8),
         },
      },
      {
         "geometry shader, primitive restart", &split_indexed, GL_TRIANGLES, 7, INDICES_RESTART,
         ONE_ATTACHMENT,
         {
            [VERTICES] = EXACT(12), [PRIMITIVES] = EXACT(4), [VS_RUNS] = SHARED,
            [GS_RUNS] = EXACT(4), [GS_PRIMITIVES] = EXACT(8),
            [CLIP_IN] = EXACT(8), [CLIP_OUT] = CLIP_OUT_IS(8), [GENERATED] = EXACT(8),
         },
      },
      {
         "adjacency", &adjacency, GL_TRIANGLES_ADJACENCY, 12, NO_INDICES, ONE_ATTACHMENT,
         {
            [VERTICES] = OPEN_EITHER(12, 24, "OpenGL leaves open if adjacent vertices count"),
            [PRIMITIVES] = EXACT(4),
            [VS_RUNS] = OPEN_BETWEEN(12, 24, "OpenGL needs no run for adjacent vertices"),
            /* The driver adds a geometry shader of its own, which must not show. */
            [GS_RUNS] = EXACT(0), [GS_PRIMITIVES] = EXACT(0),
            [CLIP_IN] = EXACT(4), [CLIP_OUT] = CLIP_OUT_IS(4), [GENERATED] = EXACT(4),
         },
      },
      {
         "tessellation", &tess, GL_PATCHES, 6, NO_INDICES, ONE_ATTACHMENT,
         {
            [VERTICES] = EXACT(12), [PRIMITIVES] = EXACT(4), [VS_RUNS] = RUNS_ARE(12),
            [PATCHES] = {ONLY, 4, 4, "2 patches in each of 2 instances"},
            [TES_RUNS] = OPEN_BETWEEN(4 * PATCH_VERTICES, 4 * 3 * PATCH_TRIANGLES,
                                      "OpenGL lets the driver reuse shared vertices"),
            [CLIP_IN] = EXACT(4 * PATCH_TRIANGLES),
            [CLIP_OUT] = CLIP_OUT_IS(4 * PATCH_TRIANGLES),
            [GENERATED] = EXACT(4 * PATCH_TRIANGLES),
         },
      },
      {
         "tessellation, 2 vertices left over", &tess, GL_PATCHES, 8, NO_INDICES, ONE_ATTACHMENT,
         {
            [VERTICES] = OPEN_EITHER(12, 16, "OpenGL leaves open if vertices left over count"),
            [PRIMITIVES] = OPEN_EITHER(4, 6, "OpenGL leaves open if an incomplete patch counts"),
            [VS_RUNS] = OPEN_BETWEEN(12, 16, "OpenGL needs no run for vertices left over"),
            [PATCHES] = {ONLY, 4, 4, "2 patches in each of 2 instances"},
            [TES_RUNS] = OPEN_BETWEEN(4 * PATCH_VERTICES, 4 * 3 * PATCH_TRIANGLES,
                                      "OpenGL lets the driver reuse shared vertices"),
            [CLIP_IN] = EXACT(4 * PATCH_TRIANGLES),
            [CLIP_OUT] = CLIP_OUT_IS(4 * PATCH_TRIANGLES),
            [GENERATED] = EXACT(4 * PATCH_TRIANGLES),
         },
      },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(draws); ++i) {
      const struct draw *d = &draws[i];
      draw_cases(d->name, &d, 1, d->right);
   }

   /* On M5, the GPU counts the first and the last of these draws, and the CPU the second. */
   static const struct range mixed_right[NUM_COUNTERS] = {
      [VERTICES] = EXACT(36), [PRIMITIVES] = EXACT(12), [VS_RUNS] = RUNS_ARE(36),
      [CLIP_IN] = EXACT(16), [CLIP_OUT] = CLIP_OUT_IS(16), [GENERATED] = EXACT(16),
   };
   const struct draw *const mixed[] = {&draws[0], &draws[4], &draws[0]};
   draw_cases("without, with, without geometry shader", mixed, ARRAY_SIZE(mixed), mixed_right);

   many_draws_case(MANY_DRAWS_NAME, ONE_ATTACHMENT, false);
   many_draws_case(MANY_DRAWS_NAME, ONE_ATTACHMENT, true);
   many_draws_case(MANY_DRAWS_NAME ", two attachments, 4x MSAA", TWO_ATTACHMENTS_MSAA,
                   false);
   many_draws_case(MANY_DRAWS_NAME ", two attachments, 4x MSAA", TWO_ATTACHMENTS_MSAA,
                   true);

   stream_cases("stream 1, feedback off", FEEDBACK_OFF, 0, false);
   stream_cases("stream 1, feedback paused", FEEDBACK_PAUSED, 0, false);
   stream_cases("stream 1, room for 3 of 4 points", FEEDBACK_TOO_SMALL, NUM_POINTS - 1, true);
   stream_cases("stream 1, room for 4 points", FEEDBACK_FITS, NUM_POINTS, false);

   /* M5 leaves out draws that are discarded, but has to count them. */
   static const struct draw discard_draws[] = {
      {
         "discard", &plain, GL_TRIANGLES, 6, NO_INDICES, ONE_ATTACHMENT,
         {
            [VERTICES] = EXACT(12), [PRIMITIVES] = EXACT(4), [VS_RUNS] = RUNS_ARE(12),
            [CLIP_IN] = CLIP_DISCARDED(4), [CLIP_OUT] = CLIP_DISCARDED(4), [GENERATED] = EXACT(4),
         },
      },
      {
         "discard, indices", &indexed, GL_TRIANGLES, 6, INDICES, ONE_ATTACHMENT,
         {
            [VERTICES] = EXACT(12), [PRIMITIVES] = EXACT(4), [VS_RUNS] = SHARED,
            [CLIP_IN] = CLIP_DISCARDED(4), [CLIP_OUT] = CLIP_DISCARDED(4), [GENERATED] = EXACT(4),
         },
      },
      {
         "discard, primitive restart", &indexed, GL_TRIANGLES, 7, INDICES_RESTART, ONE_ATTACHMENT,
         {
            [VERTICES] = EXACT(12), [PRIMITIVES] = EXACT(4), [VS_RUNS] = SHARED,
            [CLIP_IN] = CLIP_DISCARDED(4), [CLIP_OUT] = CLIP_DISCARDED(4), [GENERATED] = EXACT(4),
         },
      },
      {
         "discard, two attachments, 4x MSAA", &plain, GL_TRIANGLES, 6, NO_INDICES,
         TWO_ATTACHMENTS_MSAA,
         {
            [VERTICES] = EXACT(12), [PRIMITIVES] = EXACT(4), [VS_RUNS] = RUNS_ARE(12),
            [CLIP_IN] = CLIP_DISCARDED(4), [CLIP_OUT] = CLIP_DISCARDED(4), [GENERATED] = EXACT(4),
         },
      },
   };
   discard = true;
   for (unsigned i = 0; i < ARRAY_SIZE(discard_draws); ++i) {
      const struct draw *d = &discard_draws[i];
      draw_cases(d->name, &d, 1, d->right);
   }
   many_draws_case(MANY_DRAWS_NAME ", discard", ONE_ATTACHMENT, false);
   many_draws_case(MANY_DRAWS_NAME ", discard", ONE_ATTACHMENT, true);
   discard = false;

   /* M5 draws this framebuffer one attachment at a time, but the draw counts once. In the range of
    * the other tessellation cases, twice as many runs of the evaluation shader would be right. */
   static const struct draw tess_two_attachments = {
      "tessellation, two attachments, 4x MSAA", &tess, GL_PATCHES, 6, NO_INDICES,
      TWO_ATTACHMENTS_MSAA,
      {
         [VERTICES] = EXACT(12), [PRIMITIVES] = EXACT(4), [VS_RUNS] = RUNS_ARE(12),
         [TES_RUNS] = RUNS_ARE(4 * PATCH_VERTICES), [CLIP_IN] = EXACT(4 * PATCH_TRIANGLES),
         [CLIP_OUT] = CLIP_OUT_IS(4 * PATCH_TRIANGLES), [GENERATED] = EXACT(4 * PATCH_TRIANGLES),
      },
   };
   const struct draw *const tess_two = &tess_two_attachments;
   draw_cases(tess_two->name, &tess_two, 1, tess_two->right);

   printf("TOTAL: %u cases, %u PASS, %u FAIL, %u SKIP\n", passed + failed + skipped, passed, failed,
          skipped);
   return failed ? 1 : skipped ? 77 : 0;
}
