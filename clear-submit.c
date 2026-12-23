// SPDX-License-Identifier: MIT
/*
 * clear-submit: OpenGL clears that make the driver start a new render, on Macs with an Apple GPU.
 *
 *   cc clear-submit.c -o clear-submit -lEGL
 *   ./clear-submit --driver git-1234567890 --address-0     the driver that has the fix
 *   ./clear-submit                                         any other driver, to compare
 *
 * It opens no window, plays no sound, writes no file and needs no root.
 *
 *   --driver TEXT   end at once if the driver's version does not contain TEXT
 *   --address-0     on M1 and M2, also run the case in which a driver without the fix makes the GPU
 *                   read from address 0. That can disturb the desktop, so only use it with a driver
 *                   that has the fix. It needs --driver. The other chips run the case anyway
 *   --any-gpu       run on something else than an Apple GPU, with all cases (to check this program)
 *
 * One glClear() can take two ways in the driver. A buffer that the render has not used yet is cleared
 * at the start of the render. The others are cleared by a draw. If the clear itself ends the render,
 * a driver without the fix loses the first kind. This program ends the render in three ways:
 *
 *   1. glBeginConditionalRender() waits for a query that is in the same render
 *   2. a pass to the depth buffer alone goes on in the render of a framebuffer that also has a
 *      colour, until that colour is bound as a texture
 *   3. only on M5: the clear is the draw that has no room in a render with 524,288 triangles
 *
 * Every case has a partner in which nothing ends the render. Each case is a process of its own with
 * new images, because a driver without the fix can end the program (abort). Every pixel of colour,
 * depth and stencil is compared.
 *
 * Exit status: 0 every case passed, 1 at least one FAIL, 2 nothing was tested, 3 a case took longer
 * than a minute, 77 no FAIL, but at least one SKIP.
 */
#define _DEFAULT_SOURCE
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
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

/* All functions come from eglGetProcAddress(), so libGL is not needed. */
#define FUNCTIONS(F)                                                                               \
   F(PFNGLATTACHSHADERPROC, AttachShader)                                                          \
   F(PFNGLBEGINCONDITIONALRENDERPROC, BeginConditionalRender)                                      \
   F(PFNGLBEGINQUERYPROC, BeginQuery)                                                              \
   F(PFNGLBINDFRAMEBUFFERPROC, BindFramebuffer)                                                    \
   F(PFNGLBINDTEXTUREPROC, BindTexture)                                                            \
   F(PFNGLBINDVERTEXARRAYPROC, BindVertexArray)                                                    \
   F(PFNGLCHECKFRAMEBUFFERSTATUSPROC, CheckFramebufferStatus)                                      \
   F(PFNGLCLEARPROC, Clear)                                                                        \
   F(PFNGLCLEARCOLORPROC, ClearColor)                                                              \
   F(PFNGLCLEARDEPTHPROC, ClearDepth)                                                              \
   F(PFNGLCLEARSTENCILPROC, ClearStencil)                                                          \
   F(PFNGLCOLORMASKPROC, ColorMask)                                                                \
   F(PFNGLCOMPILESHADERPROC, CompileShader)                                                        \
   F(PFNGLCREATEPROGRAMPROC, CreateProgram)                                                        \
   F(PFNGLCREATESHADERPROC, CreateShader)                                                          \
   F(PFNGLDEPTHFUNCPROC, DepthFunc)                                                                \
   F(PFNGLDISABLEPROC, Disable)                                                                    \
   F(PFNGLDRAWARRAYSPROC, DrawArrays)                                                              \
   F(PFNGLDRAWBUFFERPROC, DrawBuffer)                                                              \
   F(PFNGLENABLEPROC, Enable)                                                                      \
   F(PFNGLENDCONDITIONALRENDERPROC, EndConditionalRender)                                          \
   F(PFNGLENDQUERYPROC, EndQuery)                                                                  \
   F(PFNGLFINISHPROC, Finish)                                                                      \
   F(PFNGLFRAMEBUFFERTEXTURE2DPROC, FramebufferTexture2D)                                          \
   F(PFNGLGENFRAMEBUFFERSPROC, GenFramebuffers)                                                    \
   F(PFNGLGENQUERIESPROC, GenQueries)                                                              \
   F(PFNGLGENTEXTURESPROC, GenTextures)                                                            \
   F(PFNGLGENVERTEXARRAYSPROC, GenVertexArrays)                                                    \
   F(PFNGLGETERRORPROC, GetError)                                                                  \
   F(PFNGLGETPROGRAMINFOLOGPROC, GetProgramInfoLog)                                                \
   F(PFNGLGETPROGRAMIVPROC, GetProgramiv)                                                          \
   F(PFNGLGETQUERYOBJECTUIVPROC, GetQueryObjectuiv)                                                \
   F(PFNGLGETSHADERINFOLOGPROC, GetShaderInfoLog)                                                  \
   F(PFNGLGETSHADERIVPROC, GetShaderiv)                                                            \
   F(PFNGLGETSTRINGPROC, GetString)                                                                \
   F(PFNGLGETUNIFORMLOCATIONPROC, GetUniformLocation)                                              \
   F(PFNGLLINKPROGRAMPROC, LinkProgram)                                                            \
   F(PFNGLPIXELSTOREIPROC, PixelStorei)                                                            \
   F(PFNGLREADBUFFERPROC, ReadBuffer)                                                              \
   F(PFNGLREADPIXELSPROC, ReadPixels)                                                              \
   F(PFNGLSCISSORPROC, Scissor)                                                                    \
   F(PFNGLSHADERSOURCEPROC, ShaderSource)                                                          \
   F(PFNGLTEXPARAMETERIPROC, TexParameteri)                                                        \
   F(PFNGLTEXSTORAGE2DPROC, TexStorage2D)                                                          \
   F(PFNGLUNIFORM1IPROC, Uniform1i)                                                                \
   F(PFNGLUNIFORM2FPROC, Uniform2f)                                                                \
   F(PFNGLUNIFORM4FPROC, Uniform4f)                                                                \
   F(PFNGLUSEPROGRAMPROC, UseProgram)                                                              \
   F(PFNGLVIEWPORTPROC, Viewport)

#define DECLARE(type, name) static type gl##name;
FUNCTIONS(DECLARE)

/* -- Results ------------------------------------------------------------------------------------ */

/* How a case ends. CAUGHT_SIGNAL + n: signal n ended it. */
enum { PASS = 0, FAIL = 1, NO_START = 2, CAUGHT_SIGNAL = 64 };

enum chip { OTHER_GPU, M1_M2, M3_M4_A18, M5, M6 };

/* What the process of a case tells the one that started it */
static struct {
   enum chip chip;
   size_t len;
   char text[2048];
} *report;

static void
add(const char *format, ...)
{
   va_list args;
   va_start(args, format);
   const int n =
      vsnprintf(report->text + report->len, sizeof(report->text) - report->len, format, args);
   va_end(args);
   if (n > 0) {
      report->len += (size_t)n;
      if (report->len >= sizeof(report->text))
         report->len = sizeof(report->text) - 1;
   }
}

/* Ends the process of a case. */
static void
cannot_start(const char *format, ...)
{
   va_list args;
   va_start(args, format);
   vsnprintf(report->text, sizeof(report->text), format, args);
   va_end(args);
   _exit(NO_START);
}

/* No default action, so that an abort() leaves no core dump */
static void
on_signal(int sig)
{
   _exit(CAUGHT_SIGNAL + sig);
}

/* -- The scene ---------------------------------------------------------------------------------- */

enum { COLOUR = 1, DEPTH = 2, STENCIL = 4 };

#define MAX_SIZE 1024
static int width = 120, height = 100;

/* The small draw fills this rectangle. */
#define RECT_X 20
#define RECT_Y 10
#define RECT_W 30
#define RECT_H 20

struct pixel {
   uint8_t colour[4];
   float depth;
   uint8_t stencil;
};

/* What a pixel has before the draw, after the draw, and after the clear. No value is 0 or 1. The ones
 * of the clear depend on the case. */
static const struct pixel before = {{200, 100, 50, 230}, 0.75f, 0x35};
static const struct pixel drawn = {{30, 160, 220, 180}, 0.5f, 0x35};
static struct pixel cleared;

static GLuint colour_texture, both, only_depth;

static GLuint
create_texture(GLenum format)
{
   GLuint texture;
   glGenTextures(1, &texture);
   glBindTexture(GL_TEXTURE_2D, texture);
   glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
   glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
   glTexStorage2D(GL_TEXTURE_2D, 1, format, width, height);
   return texture;
}

/* New images. Their contents are undefined. */
static void
create_images(void)
{
   const GLuint depth_stencil = create_texture(GL_DEPTH32F_STENCIL8);
   colour_texture = create_texture(GL_RGBA8);
   glGenFramebuffers(1, &only_depth);
   glGenFramebuffers(1, &both);
   for (unsigned i = 0; i < 2; ++i) {
      glBindFramebuffer(GL_FRAMEBUFFER, i ? both : only_depth);
      glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D,
                             depth_stencil, 0);
      if (i)
         glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colour_texture,
                                0);
      glDrawBuffer(i ? GL_COLOR_ATTACHMENT0 : GL_NONE);
      glReadBuffer(i ? GL_COLOR_ATTACHMENT0 : GL_NONE);
      if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
         cannot_start("framebuffer %u is not complete", i);
   }
   glViewport(0, 0, width, height);
}

static void
clear(unsigned buffers, const struct pixel *p)
{
   glClearColor(p->colour[0] / 255.0f, p->colour[1] / 255.0f, p->colour[2] / 255.0f,
                p->colour[3] / 255.0f);
   glClearDepth(p->depth);
   glClearStencil(p->stencil);
   glClear((buffers & COLOUR ? GL_COLOR_BUFFER_BIT : 0) | (buffers & DEPTH ? GL_DEPTH_BUFFER_BIT : 0) |
           (buffers & STENCIL ? GL_STENCIL_BUFFER_BIT : 0));
}

static bool
in_rectangle(int x, int y)
{
   return x >= RECT_X && x < RECT_X + RECT_W && y >= RECT_Y && y < RECT_Y + RECT_H;
}

/* The colour of the small triangle at a pixel */
static void
triangle_colour(int x, int y, uint8_t c[4])
{
   c[0] = (uint8_t)(x * 37 + y * 11);
   c[1] = (uint8_t)(x * 101 + y * 59);
   c[2] = (uint8_t)((x >> 8) * 64 + y * 5);
   c[3] = 255;
}

static uint8_t got_colour[MAX_SIZE * MAX_SIZE][4], got_stencil[MAX_SIZE * MAX_SIZE];
static float got_depth[MAX_SIZE * MAX_SIZE];

/* The values of one buffer, as numbers that can be compared and printed */
struct values {
   float v[4];
};

static struct values
values_of(unsigned buffer, const struct pixel *p)
{
   if (buffer == COLOUR)
      return (struct values){{p->colour[0], p->colour[1], p->colour[2], p->colour[3]}};
   return (struct values){{buffer == DEPTH ? p->depth : p->stencil, 0, 0, 0}};
}

static bool
same(unsigned buffer, struct values a, struct values b)
{
   const float tolerance = buffer == COLOUR ? 1.0f : buffer == DEPTH ? 1e-6f : 0.0f;
   for (unsigned i = 0; i < 4; ++i) {
      if (!(fabsf(a.v[i] - b.v[i]) <= tolerance))
         return false;
   }
   return true;
}

static void
print_values(unsigned buffer, struct values a)
{
   if (buffer == COLOUR)
      add("%g %g %g %g", a.v[0], a.v[1], a.v[2], a.v[3]);
   else
      add(buffer == DEPTH ? "%.6g" : "%g", a.v[0]);
}

/* What the picture has to be: the draw changed the buffers `draw`, the clear the buffers `clears`.
 * Buffers in `unknown` had no contents before that. */
struct picture {
   unsigned draw, clears, unknown;
   int triangle_rows; /* the draw was not the rectangle but small triangles in these rows */
};

/* Compare every pixel of every buffer, and say what a wrong one looks like. */
static bool
check_picture(const struct picture *p)
{
   static const char *const names[] = {[COLOUR] = "colour", [DEPTH] = "depth", [STENCIL] = "stencil"};
   const size_t pixels = (size_t)width * (size_t)height;
   memset(got_colour, 0xee, sizeof(got_colour));
   memset(got_stencil, 0xee, sizeof(got_stencil));
   for (size_t i = 0; i < pixels; ++i)
      got_depth[i] = -1.0f;
   glBindFramebuffer(GL_FRAMEBUFFER, both);
   glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, got_colour);
   glReadPixels(0, 0, width, height, GL_DEPTH_COMPONENT, GL_FLOAT, got_depth);
   glReadPixels(0, 0, width, height, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, got_stencil);

   bool ok = true;
   for (unsigned buffer = COLOUR; buffer <= STENCIL; buffer <<= 1) {
      const bool clears = p->clears & buffer;
      if (!clears && (p->unknown & buffer))
         continue; /* undefined where the draw was not */

      size_t wrong = 0, zero = 0, old = 0, first = 0;
      struct values first_got = {{0}}, first_right = {{0}};
      for (size_t i = 0; i < pixels; ++i) {
         const int x = (int)(i % (size_t)width), y = (int)(i / (size_t)width);
         struct pixel g, was = before;
         memcpy(g.colour, got_colour[i], sizeof(g.colour));
         g.depth = got_depth[i];
         g.stencil = got_stencil[i];
         if ((p->draw & buffer) && p->triangle_rows && y < p->triangle_rows)
            triangle_colour(x, y, was.colour);
         else if ((p->draw & buffer) && !p->triangle_rows && in_rectangle(x, y))
            was = drawn;

         const struct values got = values_of(buffer, &g);
         const struct values right = values_of(buffer, clears ? &cleared : &was);
         if (same(buffer, got, right))
            continue;
         if (!wrong++) {
            first = i;
            first_got = got;
            first_right = right;
         }
         zero += same(buffer, got, (struct values){{0}});
         old += !(p->unknown & buffer) && same(buffer, got, values_of(buffer, &was));
      }
      add("%s%s ", report->len ? ", " : "", names[buffer]);
      if (!wrong) {
         add("right");
         continue;
      }
      ok = false;
      add("WRONG in %zu of %zu pixels, at %zu,%zu it is ", wrong, pixels, first % (size_t)width,
          first / (size_t)width);
      print_values(buffer, first_got);
      add(" and has to be ");
      print_values(buffer, first_right);
      if (zero == wrong)
         add(" (all of them are 0)");
      else if (old == wrong)
         add(" (all of them are as before the clear)");
   }
   return ok;
}

static bool
check_errors(void)
{
   const GLenum error = glGetError();
   if (error)
      add(", OpenGL error 0x%x", error);
   return !error;
}

/* Give every buffer the contents `before`, and make sure that they are there. This also lets the
 * driver finish with that render, so the case starts with nothing in flight. */
static void
fill(void)
{
   glBindFramebuffer(GL_FRAMEBUFFER, both);
   clear(COLOUR | DEPTH | STENCIL, &before);
   glFinish();
   if (!check_picture(&(struct picture){0}) || !check_errors()) {
      char text[sizeof(report->text)];
      memcpy(text, report->text, sizeof(text));
      cannot_start("the contents before the case are wrong: %.1500s", text);
   }
   report->len = 0;
   report->text[0] = '\0';
}

/* -- Drawing ------------------------------------------------------------------------------------ */

#define STR_(x) #x
#define STR(x) STR_(x)

/* A rectangle. With offset.x = 10 it is far outside of the picture. The depth is 0.5. */
static const char vs_rectangle[] =
   "uniform vec2 offset;\n"
   "uniform vec2 size;\n"
   "void main() {\n"
   "   vec2 p = vec2(" STR(RECT_X) ", " STR(RECT_Y) ") +\n"
   "            vec2(gl_VertexID & 1, gl_VertexID >> 1) * vec2(" STR(RECT_W) ", " STR(RECT_H) ");\n"
   "   gl_Position = vec4(p / size * 2.0 - 1.0 + offset, 0.0, 1.0);\n"
   "}\n";

static const char fs_colour[] =
   "uniform vec4 colour;\n"
   "layout(location = 0) out vec4 out0;\n"
   "void main() { out0 = colour; }\n";

static const char fs_texture[] =
   "uniform sampler2D image;\n"
   "layout(location = 0) out vec4 out0;\n"
   "void main() { out0 = texelFetch(image, ivec2(gl_FragCoord.xy), 0); }\n";

/*
 * Triangle number i covers pixel i, and parts of the pixels to the right of it and above it, which
 * later triangles paint over. These are the draws of m5-primitive-limit.c, which ran on an M5 Max
 * with the same amount in one render.
 */
#define TRIANGLE_SIZE 1024
#define ROWS_PER_DRAW 32
#define TRIANGLES_PER_DRAW (ROWS_PER_DRAW * TRIANGLE_SIZE)
static const char vs_triangles[] =
   "flat out vec4 triangle;\n"
   "void main() {\n"
   "   int i = gl_VertexID / 3, k = gl_VertexID - 3 * i;\n"
   "   int y = i / " STR(TRIANGLE_SIZE) ", x = i - " STR(TRIANGLE_SIZE) " * y;\n"
   "   vec2 p = vec2(x + (k == 1 ? 2 : 0), y + (k == 2 ? 2 : 0));\n"
   "   gl_Position = vec4(p / " STR(TRIANGLE_SIZE) ".0 * 2.0 - 1.0, 0.0, 1.0);\n"
   "   triangle = vec4((x * 37 + y * 11) & 255, (x * 101 + y * 59) & 255,\n"
   "                   ((x >> 8) * 64 + y * 5) & 255, 255) / 255.0;\n"
   "}\n";

static const char fs_triangles[] =
   "flat in vec4 triangle;\n"
   "layout(location = 0) out vec4 out0;\n"
   "void main() { out0 = triangle; }\n";

static GLuint
create_program(const char *vs, const char *fs)
{
   const GLuint program = glCreateProgram();
   GLint ok = 0;
   char log[1024] = "";
   for (unsigned i = 0; i < 2; ++i) {
      const char *const parts[] = {"#version 420 core\n", i ? fs : vs};
      const GLuint shader = glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
      glShaderSource(shader, ARRAY_SIZE(parts), parts, NULL);
      glCompileShader(shader);
      glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
      if (!ok) {
         glGetShaderInfoLog(shader, sizeof(log), NULL, log);
         cannot_start("a shader does not compile: %s", log);
      }
      glAttachShader(program, shader);
   }
   glLinkProgram(program);
   glGetProgramiv(program, GL_LINK_STATUS, &ok);
   if (!ok) {
      glGetProgramInfoLog(program, sizeof(log), NULL, log);
      cannot_start("a program does not link: %s", log);
   }
   return program;
}

/* Draw the rectangle to the buffers `buffers`, and leave the state as a clear needs it. */
static void
draw_rectangle(GLuint program, unsigned buffers, bool outside)
{
   const GLboolean colour = buffers & COLOUR ? GL_TRUE : GL_FALSE;
   glUseProgram(program);
   glUniform2f(glGetUniformLocation(program, "offset"), outside ? 10.0f : 0.0f, 0.0f);
   glUniform2f(glGetUniformLocation(program, "size"), (float)width, (float)height);
   glUniform4f(glGetUniformLocation(program, "colour"), drawn.colour[0] / 255.0f,
               drawn.colour[1] / 255.0f, drawn.colour[2] / 255.0f, drawn.colour[3] / 255.0f);
   glColorMask(colour, colour, colour, colour);
   if (buffers & DEPTH) {
      glEnable(GL_DEPTH_TEST);
      glDepthFunc(GL_ALWAYS);
   }
   glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
   glDisable(GL_DEPTH_TEST);
   glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
}

/* -- Cases -------------------------------------------------------------------------------------- */

struct test {
   const char *name;
   int (*run)(const struct test *);
   unsigned clears;      /* the buffers that the clear names */
   unsigned draw;        /* the buffer that the draw before it writes */
   bool no_contents;     /* nothing was ever written to the images before the draw */
   enum { NO_QUERY, TRUE_CONDITION, FALSE_CONDITION } condition;
   bool texture;         /* clear_depth_only(): the colour is bound as a texture */
   unsigned draws;       /* clear_after_triangles(): so many draws */
   bool only_m5;         /* the way to end the render exists only there */
   bool reads_address_0; /* on M1 and M2, without the fix */
};

/* Draw, in a query or not. Then clear, under the condition that the query counted something or not. */
static int
clear_after_draw(const struct test *t)
{
   const GLuint program = create_program(vs_rectangle, fs_colour);
   GLuint query, samples = 0;
   glGenQueries(1, &query);
   if (!t->no_contents)
      fill();

   glBindFramebuffer(GL_FRAMEBUFFER, both);
   if (t->condition != NO_QUERY)
      glBeginQuery(GL_SAMPLES_PASSED, query);
   draw_rectangle(program, t->draw, t->condition == FALSE_CONDITION);
   if (t->condition != NO_QUERY)
      glEndQuery(GL_SAMPLES_PASSED);
   if (t->condition == FALSE_CONDITION)
      draw_rectangle(program, t->draw, false);

   if (t->condition != NO_QUERY)
      glBeginConditionalRender(query, GL_QUERY_WAIT);
   clear(t->clears, &cleared);
   if (t->condition != NO_QUERY)
      glEndConditionalRender();

   bool ok = check_picture(&(struct picture){
      .draw = t->draw,
      .clears = t->condition == FALSE_CONDITION ? 0 : t->clears,
      .unknown = t->no_contents ? COLOUR | DEPTH | STENCIL : 0,
   });
   if (t->condition != NO_QUERY) {
      glGetQueryObjectuiv(query, GL_QUERY_RESULT, &samples);
      const GLuint right = t->condition == TRUE_CONDITION ? RECT_W * RECT_H : 0;
      add("; the query counted %u samples%s", samples, samples == right ? "" : ", WRONG");
      ok &= samples == right;
   }
   return check_errors() && ok ? PASS : FAIL;
}

/*
 * Draw colour and depth, then clear depth and stencil in a framebuffer that has only these. The driver
 * goes on in the same render, as long as the colour is not bound as a texture. To bind it without
 * another draw, a draw is left out by a condition: its query has counted nothing, long before.
 */
static int
clear_depth_only(const struct test *t)
{
   const GLuint plain = create_program(vs_rectangle, fs_colour);
   const GLuint textured = create_program(vs_rectangle, fs_texture);
   const GLuint other_texture = create_texture(GL_RGBA8);
   GLuint query, samples = 1;
   glGenQueries(1, &query);
   glBindFramebuffer(GL_FRAMEBUFFER, both);
   glBeginQuery(GL_SAMPLES_PASSED, query);
   draw_rectangle(plain, COLOUR, true);
   glEndQuery(GL_SAMPLES_PASSED);
   glGetQueryObjectuiv(query, GL_QUERY_RESULT, &samples);
   if (samples)
      cannot_start("a draw outside of the picture counts %u samples", samples);
   fill();

   glBindFramebuffer(GL_FRAMEBUFFER, both);
   draw_rectangle(plain, t->draw, false);

   glBindFramebuffer(GL_FRAMEBUFFER, only_depth);
   glBindTexture(GL_TEXTURE_2D, t->texture ? colour_texture : other_texture);
   glBeginConditionalRender(query, GL_QUERY_WAIT);
   draw_rectangle(textured, DEPTH, false);
   glEndConditionalRender();
   clear(t->clears, &cleared);

   const bool ok = check_picture(&(struct picture){.draw = t->draw, .clears = t->clears});
   return check_errors() && ok ? PASS : FAIL;
}

/*
 * On M5, a render takes 524,288 triangles. If they are all drawn, the two of a clear by a draw have no
 * room, and the driver has to start a new render. It never makes a render with more than that, with
 * the fix or without it.
 */
static int
clear_after_triangles(const struct test *t)
{
   const GLuint program = create_program(vs_triangles, fs_triangles);
   fill();

   glBindFramebuffer(GL_FRAMEBUFFER, both);
   glUseProgram(program);
   glEnable(GL_SCISSOR_TEST);
   glScissor(0, 0, width, (GLsizei)(t->draws * ROWS_PER_DRAW));
   for (unsigned i = 0; i < t->draws; ++i)
      glDrawArrays(GL_TRIANGLES, (GLint)(3 * TRIANGLES_PER_DRAW * i), 3 * TRIANGLES_PER_DRAW);
   glDisable(GL_SCISSOR_TEST);
   clear(t->clears, &cleared);

   const bool ok = check_picture(&(struct picture){
      .draw = t->draw, .clears = t->clears, .triangle_rows = (int)(t->draws * ROWS_PER_DRAW)});
   return check_errors() && ok ? PASS : FAIL;
}

#define ALL (COLOUR | DEPTH | STENCIL)

/* The same clears with a query and without one */
#define CLEARS(how, when)                                                                          \
   {how "depth", clear_after_draw, DEPTH, COLOUR, .condition = when},                              \
   {how "stencil", clear_after_draw, STENCIL, COLOUR, .condition = when},                          \
   {how "depth and stencil", clear_after_draw, DEPTH | STENCIL, COLOUR, .condition = when},        \
   {how "colour", clear_after_draw, COLOUR, COLOUR, .condition = when},                            \
   {how "colour and depth", clear_after_draw, COLOUR | DEPTH, COLOUR, .condition = when},          \
   {how "colour and stencil", clear_after_draw, COLOUR | STENCIL, COLOUR, .condition = when},      \
   {how "colour, depth and stencil", clear_after_draw, ALL, COLOUR, .condition = when},            \
   {how "depth and stencil, depth was drawn", clear_after_draw, DEPTH | STENCIL, DEPTH,            \
    .condition = when},                                                                            \
   {how "new colour, depth was drawn", clear_after_draw, COLOUR, DEPTH, .no_contents = true,       \
    .condition = when},                                                                            \
   {how "new colour and depth, depth was drawn", clear_after_draw, COLOUR | DEPTH, DEPTH,          \
    .no_contents = true, .condition = when, .reads_address_0 = when == TRUE_CONDITION}

static const struct test tests[] = {
   CLEARS("no query / ", NO_QUERY),
   CLEARS("waits for a query / ", TRUE_CONDITION),
   {"waits for a query that counts nothing / colour, depth and stencil", clear_after_draw, ALL, COLOUR,
    .condition = FALSE_CONDITION},
   {"depth-only framebuffer, another texture / depth and stencil", clear_depth_only, DEPTH | STENCIL,
    COLOUR | DEPTH, .texture = false},
   {"depth-only framebuffer, its colour as a texture / depth and stencil", clear_depth_only,
    DEPTH | STENCIL, COLOUR | DEPTH, .texture = true},
   {"491520 triangles / colour, depth and stencil", clear_after_triangles, ALL, COLOUR, .draws = 15,
    .only_m5 = true},
   {"524288 triangles / depth and stencil", clear_after_triangles, DEPTH | STENCIL, COLOUR,
    .draws = 16, .only_m5 = true},
   {"524288 triangles / colour, depth and stencil", clear_after_triangles, ALL, COLOUR, .draws = 16,
    .only_m5 = true},
};

/* -- Start -------------------------------------------------------------------------------------- */

static bool
has_word(const char *list, const char *word)
{
   const size_t len = strlen(word);
   for (const char *p = list; p && (p = strstr(p, word)); p += len) {
      if ((p == list || p[-1] == ' ') && (p[len] == ' ' || p[len] == '\0'))
         return true;
   }
   return false;
}

static bool
start_context(EGLDisplay display)
{
   static const EGLint versions[][2] = {{4, 6}, {4, 5}, {4, 3}, {4, 2}};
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
      cannot_start("EGL has no EGL_EXT_platform_base");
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
   cannot_start("no OpenGL 4.2 context without a window (EGL error 0x%x)", eglGetError());
}

static void
start_opengl(void)
{
   start_egl();
#define LOAD(type, name)                                                                           \
   if (!(gl##name = (type)eglGetProcAddress("gl" #name)))                                          \
      cannot_start("there is no gl" #name);
   FUNCTIONS(LOAD)
}

/* "Apple M5 Max (G17C B1)" is an M5. The A18 Pro is a G17P. */
static enum chip
chip_of(const char *renderer)
{
   const char *g = strstr(renderer, "(G");
   if (strncmp(renderer, "Apple ", 6) || !g || strlen(g) < 5)
      return OTHER_GPU;
   switch (atoi(g + 2)) {
   case 13:
   case 14:
      return M1_M2;
   case 15:
   case 16:
      return M3_M4_A18;
   case 17:
      return g[4] == 'P' ? M3_M4_A18 : M5;
   case 18:
      return M6;
   default:
      return OTHER_GPU;
   }
}

static const char *wanted_driver;

/* Which GPU and driver is this? */
static int
first_look(const struct test *unused)
{
   (void)unused;
   const char *renderer = (const char *)glGetString(GL_RENDERER);
   const char *version = (const char *)glGetString(GL_VERSION);
   if (!renderer || !version)
      cannot_start("the driver has no name");
   printf("GPU:     %s\nDriver:  %s, %s\n", renderer, version, (const char *)glGetString(GL_VENDOR));
   if (wanted_driver && !strstr(version, wanted_driver))
      cannot_start("this is not the driver that you asked for, its version has no \"%s\"",
                   wanted_driver);
   report->chip = chip_of(renderer);
   return PASS;
}

static int
run_test(const struct test *t)
{
   if (t->run == clear_after_triangles)
      width = height = TRIANGLE_SIZE;
   const unsigned salt = (unsigned)(t - tests);
   cleared = (struct pixel){
      {(uint8_t)(90 + salt), (uint8_t)(40 + 2 * salt), (uint8_t)(150 - salt), 120},
      0.25f + (float)salt / 1024.0f,
      (uint8_t)(0x5a + salt),
   };

   GLuint vertex_array;
   glGenVertexArrays(1, &vertex_array);
   glBindVertexArray(vertex_array);
   glPixelStorei(GL_PACK_ALIGNMENT, 1);
   create_images();
   return t->run(t);
}

/* Run a function in a process of its own, and return how it ended, or -1 if it takes too long. */
static int
run_alone(int (*function)(const struct test *), const struct test *t)
{
   report->len = 0;
   report->text[0] = '\0';
   fflush(stdout);
   const pid_t child = fork();
   if (child < 0) {
      add("fork: %s", strerror(errno));
      return NO_START;
   }
   if (!child) {
      static const int signals[] = {SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP};
      prctl(PR_SET_PDEATHSIG, SIGKILL);
      for (unsigned i = 0; i < ARRAY_SIZE(signals); ++i)
         signal(signals[i], on_signal);
      start_opengl();
      const int result = function(t);
      fflush(stdout);
      _exit(result);
   }

   const struct timespec nap = {.tv_nsec = 2000000};
   struct timespec start, now;
   clock_gettime(CLOCK_MONOTONIC, &start);
   for (bool killed = false;;) {
      int status;
      const pid_t done = waitpid(child, &status, WNOHANG);
      if (done == child)
         return killed                ? -1
                : WIFSIGNALED(status) ? CAUGHT_SIGNAL + WTERMSIG(status)
                                      : WEXITSTATUS(status);
      clock_gettime(CLOCK_MONOTONIC, &now);
      const double seconds =
         (double)(now.tv_sec - start.tv_sec) + (double)(now.tv_nsec - start.tv_nsec) * 1e-9;
      if (seconds > 60.0 && !killed) {
         killed = true;
         kill(child, SIGKILL);
      }
      if (seconds > 65.0)
         return -1;
      nanosleep(&nap, NULL);
   }
}

int
main(int argc, char **argv)
{
   bool any_gpu = false, address_0 = false;
   for (int i = 1; i < argc; ++i) {
      if (!strcmp(argv[i], "--any-gpu")) {
         any_gpu = true;
      } else if (!strcmp(argv[i], "--address-0")) {
         address_0 = true;
      } else if (!strcmp(argv[i], "--driver") && i + 1 < argc && argv[i + 1][0]) {
         wanted_driver = argv[++i];
      } else {
         fprintf(stderr, "usage: %s [--driver TEXT [--address-0]] [--any-gpu]\n", argv[0]);
         return 2;
      }
   }
   if (address_0 && !wanted_driver) {
      fprintf(stderr, "--address-0 is only for a driver that has the fix. Name it with --driver.\n");
      return 2;
   }

   setvbuf(stdout, NULL, _IOLBF, 0);
   report = mmap(NULL, sizeof(*report), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
   if (report == MAP_FAILED) {
      perror("mmap");
      return 2;
   }

   const int look = run_alone(first_look, NULL);
   if (look != PASS) {
      printf("NOTHING TESTED: %s\n", look == NO_START ? report->text : "OpenGL does not start");
      return 2;
   }
   const enum chip chip = report->chip;
   if (chip == OTHER_GPU && !any_gpu) {
      printf("NOTHING TESTED: this is not an Apple GPU (--any-gpu runs the cases anyway)\n");
      return 2;
   }

   unsigned passed = 0, failed = 0, skipped = 0, other_chips = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      const struct test *t = &tests[i];
      if (t->only_m5 && chip != M5 && !any_gpu) {
         other_chips++;
         continue;
      }
      if (t->reads_address_0 && chip == M1_M2 && !address_0) {
         printf("SKIP  %s: without the fix, the GPU would read from address 0 (see --address-0)\n",
                t->name);
         skipped++;
         continue;
      }

      const int result = run_alone(run_test, t);
      if (result < 0) {
         printf("HANG  %s: more than a minute\nNO TOTAL, the program ended early\n", t->name);
         return 3;
      }
      if (result >= CAUGHT_SIGNAL)
         printf("FAIL  %s: ended by signal %d (%s)\n", t->name, result - CAUGHT_SIGNAL,
                strsignal(result - CAUGHT_SIGNAL));
      else
         printf("%s  %s: %s%s\n", result == PASS ? "PASS" : "FAIL", t->name,
                result == NO_START ? "the case did not start: " : "", report->text);
      if (result == PASS)
         passed++;
      else
         failed++;
   }

   if (other_chips)
      printf("%u more cases are only for M5\n", other_chips);
   printf("TOTAL: %u cases, %u PASS, %u FAIL, %u SKIP\n", passed + failed + skipped, passed, failed,
          skipped);
   return failed ? 1 : skipped ? 77 : 0;
}
