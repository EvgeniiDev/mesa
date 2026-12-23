// SPDX-License-Identifier: MIT
/*
 * m5-primitive-limit: many triangles in one render on Macs with an M5.
 *
 *   cc m5-primitive-limit.c -o m5-primitive-limit -lEGL -lGL -lm
 *   ./m5-primitive-limit --driver git-1234567890
 *
 * ONLY FOR A DRIVER THAT HAS THE FIX. On M5, a render with too many triangles can stop the GPU until
 * the Mac restarts. The driver has to start a new render before that. Without the fix it does not,
 * if a program changes the framebuffer between the draws, which is what this program does.
 *
 *   --driver git-SHA   the driver that has the fix. The program ends at once without this option, or
 *                      if another driver is loaded
 *   --software         run on Mesa's software renderer and on nothing else (to check this program)
 *   --amount PERCENT   draw only this part of the triangles, 1 to 100
 *
 * It opens no window, plays no sound, writes no file and needs no root.
 *
 * There are three cases, each with two amounts of triangles, the smaller one first. Each amount is
 * drawn twice: into one framebuffer after the other, where the limit always worked, and then with
 * changes of the framebuffer between the draws. Every pixel is compared with the colour that it must
 * have, and the two pictures with each other.
 *
 *   1. two framebuffers in turn
 *   2. one framebuffer with two 4x multisampled attachments, which the driver draws one at a time
 *   3. tessellation, into layer 0 of a framebuffer with two layers
 *
 * No framebuffer has a depth buffer, and in case 3 no draw goes to layer 1. Both would end the render
 * for another reason, and a driver without the fix would pass, too.
 *
 * On M5 the program also asks the driver to report why it ends a render (AURORA_MESA_DEBUG=perf). It
 * counts these reports after the draws and before the last of them go to the GPU. If there are too
 * few, the limit does not act, and the program ends without sending the rest.
 *
 * It stops at the first FAIL, because the GPU may be in a bad state then.
 *
 * Exit status: 0 every case passed, 1 a FAIL, 2 nothing was tested, 3 a case took longer than a
 * minute.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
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
   F(PFNGLBINDFRAMEBUFFERPROC, BindFramebuffer)                                                    \
   F(PFNGLBINDRENDERBUFFERPROC, BindRenderbuffer)                                                  \
   F(PFNGLBINDTEXTUREPROC, BindTexture)                                                            \
   F(PFNGLBINDVERTEXARRAYPROC, BindVertexArray)                                                    \
   F(PFNGLBLITFRAMEBUFFERPROC, BlitFramebuffer)                                                    \
   F(PFNGLCHECKFRAMEBUFFERSTATUSPROC, CheckFramebufferStatus)                                      \
   F(PFNGLCLEARBUFFERFVPROC, ClearBufferfv)                                                        \
   F(PFNGLCOMPILESHADERPROC, CompileShader)                                                        \
   F(PFNGLCREATEPROGRAMPROC, CreateProgram)                                                        \
   F(PFNGLCREATESHADERPROC, CreateShader)                                                          \
   F(PFNGLDISABLEPROC, Disable)                                                                    \
   F(PFNGLDRAWARRAYSPROC, DrawArrays)                                                              \
   F(PFNGLDRAWBUFFERSPROC, DrawBuffers)                                                            \
   F(PFNGLENABLEPROC, Enable)                                                                      \
   F(PFNGLFINISHPROC, Finish)                                                                      \
   F(PFNGLFRAMEBUFFERRENDERBUFFERPROC, FramebufferRenderbuffer)                                    \
   F(PFNGLFRAMEBUFFERTEXTUREPROC, FramebufferTexture)                                              \
   F(PFNGLFRAMEBUFFERTEXTURELAYERPROC, FramebufferTextureLayer)                                    \
   F(PFNGLGENFRAMEBUFFERSPROC, GenFramebuffers)                                                    \
   F(PFNGLGENRENDERBUFFERSPROC, GenRenderbuffers)                                                  \
   F(PFNGLGENTEXTURESPROC, GenTextures)                                                            \
   F(PFNGLGENVERTEXARRAYSPROC, GenVertexArrays)                                                    \
   F(PFNGLGETERRORPROC, GetError)                                                                  \
   F(PFNGLGETPROGRAMINFOLOGPROC, GetProgramInfoLog)                                                \
   F(PFNGLGETPROGRAMIVPROC, GetProgramiv)                                                          \
   F(PFNGLGETSHADERINFOLOGPROC, GetShaderInfoLog)                                                  \
   F(PFNGLGETSHADERIVPROC, GetShaderiv)                                                            \
   F(PFNGLGETSTRINGPROC, GetString)                                                                \
   F(PFNGLGETUNIFORMLOCATIONPROC, GetUniformLocation)                                              \
   F(PFNGLLINKPROGRAMPROC, LinkProgram)                                                            \
   F(PFNGLPATCHPARAMETERIPROC, PatchParameteri)                                                    \
   F(PFNGLPIXELSTOREIPROC, PixelStorei)                                                            \
   F(PFNGLREADBUFFERPROC, ReadBuffer)                                                              \
   F(PFNGLREADPIXELSPROC, ReadPixels)                                                              \
   F(PFNGLRENDERBUFFERSTORAGEMULTISAMPLEPROC, RenderbufferStorageMultisample)                      \
   F(PFNGLSCISSORPROC, Scissor)                                                                    \
   F(PFNGLSHADERSOURCEPROC, ShaderSource)                                                          \
   F(PFNGLTEXIMAGE3DPROC, TexImage3D)                                                              \
   F(PFNGLTEXPARAMETERIPROC, TexParameteri)                                                        \
   F(PFNGLUNIFORM1IPROC, Uniform1i)                                                                \
   F(PFNGLUNIFORM4FPROC, Uniform4f)                                                                \
   F(PFNGLUSEPROGRAMPROC, UseProgram)                                                              \
   F(PFNGLVIEWPORTPROC, Viewport)

#define DECLARE(type, name) static type gl##name;
FUNCTIONS(DECLARE)

/* -- What the driver writes -------------------------------------------------------------------- */

/* With real hardware, stderr goes to a file in memory, which holds the reports of the driver. */
static int log_file = -1;
static off_t log_seen;

#define LIMIT_REPORT "G17G primitive budget"

/* Passes the new lines on, but not the many reports about speed. Returns how many have this text. */
static unsigned
read_log(const char *text)
{
   char line[1024];
   size_t len = 0;
   unsigned found = 0;
   char c;
   if (log_file < 0)
      return 0;
   while (pread(log_file, &c, 1, log_seen) == 1) {
      log_seen++;
      if (c != '\n') {
         if (len < sizeof(line) - 1)
            line[len++] = c;
         continue;
      }
      line[len] = '\0';
      len = 0;
      found += strstr(line, text) != NULL;
      if (line[0] && !strstr(line, "MESA: warning: "))
         printf("      the driver says: %s\n", line);
   }
   return found;
}

/* -- Results ----------------------------------------------------------------------------------- */

static bool software;
static unsigned passed;
static char current[256] = "the start";

static void
write_all(const char *text, size_t left)
{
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
   static const char hang[] = "HANG  more than a minute in: ";
   static const char crash[] = "CRASH in: ";
   static const char end[] = "\nNO TOTAL, the program ended early\n";
   if (sig == SIGALRM)
      write_all(hang, sizeof(hang) - 1);
   else
      write_all(crash, sizeof(crash) - 1);
   write_all(current, strlen(current));
   write_all(end, sizeof(end) - 1);
   if (log_file >= 0) {
      static const char title[] = "The last that the driver said: ...";
      char last[512];
      const off_t size = lseek(log_file, 0, SEEK_END);
      const off_t start = size > (off_t)sizeof(last) ? size - (off_t)sizeof(last) : 0;
      const ssize_t n = pread(log_file, last, sizeof(last), start);
      if (n > 0) {
         write_all(title, sizeof(title) - 1);
         write_all(last, (size_t)n);
      }
   }
   if (sig == SIGALRM)
      _exit(3);
   signal(sig, SIG_DFL);
   raise(sig);
}

/* The line is there before the case starts. sync() puts the output on the disk, in case that only the
 * power button helps after this. */
static void
begin_case(const char *draws, const char *how)
{
   snprintf(current, sizeof(current), "%s / %s", draws, how);
   printf("START %s\n", current);
   if (!software) {
      usleep(200 * 1000);
      sync();
   }
   alarm(60);
}

/* _exit() because the normal end waits for the GPU. */
static void
stop(void)
{
   printf("STOPPED at the first FAIL. Good cases before it: %u\n", passed);
   fflush(stdout);
   _exit(1);
}

static void
end_case(bool ok, const char *text)
{
   read_log(LIMIT_REPORT);
   alarm(ok ? 0 : 60);
   printf("%s  %s: %s\n", ok ? "PASS" : "FAIL", current, text);
   if (!ok)
      stop();
   passed++;
}

static void
nothing_tested(const char *format, ...)
{
   va_list args;
   read_log(LIMIT_REPORT);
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

static double
seconds(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* -- Draws ------------------------------------------------------------------------------------- */

#define SIZE 1024

#define STR_(x) #x
#define STR(x) STR_(x)

/*
 * Small triangles: triangle i covers pixel i, and parts of the pixels to the right of it and above
 * it, which later triangles paint over. So each pixel shows whether its own triangle is there. One
 * draw fills 32 rows. The scissor cuts off what the last row spills into the row above.
 */
#define ROWS_PER_DRAW 32
#define TRIANGLES_PER_DRAW (ROWS_PER_DRAW * SIZE)

static const char vs_small[] =
   "uniform int salt;\n"
   "flat out vec4 colour0;\n"
   "flat out vec4 colour1;\n"
   "vec4 colour(int x, int y, int salt) {\n"
   "   return vec4((x * 37 + y * 11 + salt * 29) & 255, (x * 101 + y * 59 + salt * 71) & 255,\n"
   "               ((x >> 8) * 64 + y * 5 + salt * 61) & 255, 255) / 255.0;\n"
   "}\n"
   "void main() {\n"
   "   int i = gl_VertexID / 3, k = gl_VertexID - 3 * i;\n"
   "   int y = i / " STR(SIZE) ", x = i - " STR(SIZE) " * y;\n"
   "   vec2 p = vec2(x + (k == 1 ? 2 : 0), y + (k == 2 ? 2 : 0));\n"
   "   gl_Position = vec4(p / " STR(SIZE) ".0 * 2.0 - 1.0, 0.0, 1.0);\n"
   "   colour0 = colour(x, y, salt);\n"
   "   colour1 = colour(x, y, salt + 1);\n"
   "}\n";

/* The second output goes nowhere if the framebuffer has one attachment. */
static const char fs_small[] =
   "flat in vec4 colour0;\n"
   "flat in vec4 colour1;\n"
   "layout(location = 0) out vec4 out0;\n"
   "layout(location = 1) out vec4 out1;\n"
   "void main() { out0 = colour0; out1 = colour1; }\n";

/*
 * Tessellation: each draw has two patches, which fill a square of 256x256 pixels in one colour. With
 * all levels 64, the most there is, a patch becomes 6 * 32 * 32 triangles. No shader writes gl_Layer,
 * so everything goes to layer 0.
 */
#define SQUARE 256
#define SQUARES_PER_ROW (SIZE / SQUARE)
#define LEVEL 64
#define PATCHES_PER_DRAW 2
#define TESS_TRIANGLES_PER_DRAW (PATCHES_PER_DRAW * 6 * (LEVEL / 2) * (LEVEL / 2))

static const char vs_patch[] =
   "uniform int square;\n"
   "void main() {\n"
   /* 0 1 2 3 4 5 becomes the corners 0 1 2 1 2 3 */
   "   int corner = gl_VertexID < 3 ? gl_VertexID : gl_VertexID - 2;\n"
   "   vec2 p = vec2(square % " STR(SQUARES_PER_ROW) ", square / " STR(SQUARES_PER_ROW) ");\n"
   "   p = (p + vec2(corner & 1, corner >> 1)) * " STR(SQUARE) ".0;\n"
   "   gl_Position = vec4(p / " STR(SIZE) ".0 * 2.0 - 1.0, 0.0, 1.0);\n"
   "}\n";

static const char tcs[] =
   "layout(vertices = 3) out;\n"
   "void main() {\n"
   "   gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
   "   gl_TessLevelInner[0] = " STR(LEVEL) ".0;\n"
   "   gl_TessLevelOuter[0] = " STR(LEVEL) ".0;\n"
   "   gl_TessLevelOuter[1] = " STR(LEVEL) ".0;\n"
   "   gl_TessLevelOuter[2] = " STR(LEVEL) ".0;\n"
   "}\n";

static const char tes[] =
   "layout(triangles, equal_spacing) in;\n"
   "void main() {\n"
   "   gl_Position = gl_TessCoord.x * gl_in[0].gl_Position +\n"
   "                 gl_TessCoord.y * gl_in[1].gl_Position +\n"
   "                 gl_TessCoord.z * gl_in[2].gl_Position;\n"
   "}\n";

static const char fs_patch[] =
   "uniform vec4 colour;\n"
   "layout(location = 0) out vec4 out0;\n"
   "void main() { out0 = colour; }\n";

static void
attach(GLuint program, GLenum stage, const char *source)
{
   const char *const parts[] = {"#version 400 core\n", source};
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

static GLuint
link_program(GLuint program)
{
   GLint ok = 0;
   glLinkProgram(program);
   glGetProgramiv(program, GL_LINK_STATUS, &ok);
   if (!ok) {
      char log[2048] = "";
      glGetProgramInfoLog(program, sizeof(log), NULL, log);
      nothing_tested("a program does not link: %s", log);
   }
   return program;
}

static GLuint small_program, patch_program;
static GLint salt_uniform, square_uniform, colour_uniform;

static void
create_programs(void)
{
   small_program = glCreateProgram();
   attach(small_program, GL_VERTEX_SHADER, vs_small);
   attach(small_program, GL_FRAGMENT_SHADER, fs_small);
   link_program(small_program);
   salt_uniform = glGetUniformLocation(small_program, "salt");

   patch_program = glCreateProgram();
   attach(patch_program, GL_VERTEX_SHADER, vs_patch);
   attach(patch_program, GL_TESS_CONTROL_SHADER, tcs);
   attach(patch_program, GL_TESS_EVALUATION_SHADER, tes);
   attach(patch_program, GL_FRAGMENT_SHADER, fs_patch);
   link_program(patch_program);
   square_uniform = glGetUniformLocation(patch_program, "square");
   colour_uniform = glGetUniformLocation(patch_program, "colour");
}

/* -- Pictures ---------------------------------------------------------------------------------- */

struct colour {
   uint8_t c[4];
};

/* Every case makes two pictures: of two framebuffers, of two attachments, or of two layers. The
 * colours of a picture depend on its salt, and each amount has its own two. */
enum content { SMALL_TRIANGLES, PATCHES, ONLY_THE_CLEAR };

struct picture {
   enum content content;
   unsigned draws, salt;
};

/* Nothing that is drawn has alpha 0. */
static struct colour
clear_colour(unsigned salt)
{
   return (struct colour){{(uint8_t)(salt * 43 + 90), 20, (uint8_t)(salt * 97), 0}};
}

static struct colour
small_colour(unsigned x, unsigned y, unsigned salt)
{
   return (struct colour){{(uint8_t)(x * 37 + y * 11 + salt * 29),
                           (uint8_t)(x * 101 + y * 59 + salt * 71),
                           (uint8_t)((x >> 8) * 64 + y * 5 + salt * 61), 255}};
}

static struct colour
square_colour(unsigned square, unsigned salt)
{
   return (struct colour){
      {(uint8_t)(square * 20 + salt * 29), (uint8_t)(200 - square * 15), (uint8_t)(salt * 61), 255}};
}

static struct colour
right_pixel(const struct picture *p, unsigned x, unsigned y)
{
   if (p->content == SMALL_TRIANGLES && y < p->draws * ROWS_PER_DRAW)
      return small_colour(x, y, p->salt);
   if (p->content == PATCHES) {
      const unsigned square = y / SQUARE * SQUARES_PER_ROW + x / SQUARE;
      if (square < p->draws)
         return square_colour(square, p->salt);
   }
   return clear_colour(p->salt);
}

/* What the GPU made: of the draws one after the other, and of those that change the framebuffer */
enum way { ONE_AFTER_THE_OTHER, CHANGING, NUM_WAYS };
static struct colour pixels[NUM_WAYS][2][SIZE][SIZE];

static GLuint resolve_framebuffer;

/* Reads what is in the framebuffer and compares it. */
static bool
check_picture(struct text *t, enum way way, unsigned i, const struct picture *p, GLuint framebuffer,
              unsigned attachment, bool multisampled)
{
   glDisable(GL_SCISSOR_TEST);
   glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
   glReadBuffer(GL_COLOR_ATTACHMENT0 + attachment);
   if (multisampled) {
      glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resolve_framebuffer);
      glBlitFramebuffer(0, 0, SIZE, SIZE, 0, 0, SIZE, SIZE, GL_COLOR_BUFFER_BIT, GL_NEAREST);
      glBindFramebuffer(GL_READ_FRAMEBUFFER, resolve_framebuffer);
      glReadBuffer(GL_COLOR_ATTACHMENT0);
   }
   memset(pixels[way][i], 0xa5, sizeof(pixels[way][i]));
   glReadPixels(0, 0, SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, pixels[way][i]);

   unsigned wrong = 0, different = 0, first_x = 0, first_y = 0;
   for (unsigned y = 0; y < SIZE; ++y) {
      for (unsigned x = 0; x < SIZE; ++x) {
         const struct colour want = right_pixel(p, x, y), got = pixels[way][i][y][x];
         bool same = true;
         for (unsigned c = 0; c < 4; ++c)
            same &= abs(got.c[c] - want.c[c]) <= 1;
         if (!same && !wrong++) {
            first_x = x;
            first_y = y;
         }
         if (way == CHANGING)
            different += memcmp(&got, &pixels[ONE_AFTER_THE_OTHER][i][y][x], sizeof(got)) != 0;
      }
   }
   if (wrong) {
      const struct colour want = right_pixel(p, first_x, first_y);
      const struct colour got = pixels[way][i][first_y][first_x];
      add(t, "picture %u WRONG in %u of %u pixels, the first at %u,%u is %u,%u,%u,%u, right %u,%u,%u,%u; ",
          i + 1, wrong, SIZE * SIZE, first_x, first_y, got.c[0], got.c[1], got.c[2], got.c[3],
          want.c[0], want.c[1], want.c[2], want.c[3]);
   }
   if (different)
      add(t, "picture %u has %u pixels that are not the same as one after the other; ", i + 1,
          different);
   return !wrong && !different;
}

static bool
check_errors(struct text *t)
{
   bool ok = true;
   for (unsigned i = 0; i < 8; ++i) {
      const GLenum error = glGetError();
      if (error == GL_NO_ERROR)
         break;
      add(t, "GL ERROR 0x%x; ", error);
      ok = false;
   }
   return ok;
}

/* -- Framebuffers ------------------------------------------------------------------------------ */

static void
check_framebuffer(const char *what)
{
   if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
      nothing_tested("a framebuffer is not complete: %s", what);
}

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
      glRenderbufferStorageMultisample(GL_RENDERBUFFER, (GLsizei)samples, GL_RGBA8, SIZE, SIZE);
      glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_RENDERBUFFER,
                                renderbuffer);
   }
   glDrawBuffers((GLsizei)attachments, buffers);
   check_framebuffer(attachments == 2 ? "two attachments" : "one attachment");
   return framebuffer;
}

/* A texture with two layers, and framebuffers for both layers together and for each alone */
struct layers {
   GLuint both, alone[2];
};

static struct layers
create_layers(void)
{
   struct layers l;
   GLuint texture;
   glGenTextures(1, &texture);
   glBindTexture(GL_TEXTURE_2D_ARRAY, texture);
   glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, SIZE, SIZE, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
   glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAX_LEVEL, 0);
   glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);

   glGenFramebuffers(1, &l.both);
   glBindFramebuffer(GL_FRAMEBUFFER, l.both);
   glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, texture, 0);
   check_framebuffer("two layers");
   glGenFramebuffers(2, l.alone);
   for (GLint i = 0; i < 2; ++i) {
      glBindFramebuffer(GL_FRAMEBUFFER, l.alone[i]);
      glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, texture, 0, i);
      check_framebuffer("one layer");
   }
   return l;
}

/* -- Cases ------------------------------------------------------------------------------------- */

/* The most triangles that the driver may put in one render. With tessellation it is less. */
#define LIMIT_SMALL (512 * 1024)
#define LIMIT_TESSELLATED (32 * 1024)

static void
clear(GLuint framebuffer, unsigned attachment, unsigned salt)
{
   const struct colour c = clear_colour(salt);
   const GLfloat value[4] = {c.c[0] / 255.0f, c.c[1] / 255.0f, c.c[2] / 255.0f, c.c[3] / 255.0f};
   glDisable(GL_SCISSOR_TEST);
   glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
   glClearBufferfv(GL_COLOR, (GLint)attachment, value);
}

static void
draw(GLuint framebuffer, const struct picture *p, unsigned i)
{
   glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
   if (p->content == PATCHES) {
      const struct colour c = square_colour(i, p->salt);
      glUseProgram(patch_program);
      glUniform1i(square_uniform, (GLint)i);
      glUniform4f(colour_uniform, c.c[0] / 255.0f, c.c[1] / 255.0f, c.c[2] / 255.0f, 1.0f);
      glDrawArrays(GL_PATCHES, 0, 3 * PATCHES_PER_DRAW);
      return;
   }
   glUseProgram(small_program);
   glUniform1i(salt_uniform, (GLint)p->salt);
   glEnable(GL_SCISSOR_TEST);
   glScissor(0, 0, SIZE, (GLsizei)(p->draws * ROWS_PER_DRAW));
   glDrawArrays(GL_TRIANGLES, (GLint)(3 * TRIANGLES_PER_DRAW * i), 3 * TRIANGLES_PER_DRAW);
}

/* Call this after the draws and before anything that sends them: if the driver ended too few renders,
 * the one that it still holds has too many triangles, and must not reach the GPU. */
static void
check_limit(struct text *t, unsigned needed)
{
   if (software)
      return;
   const unsigned ended = read_log(LIMIT_REPORT);
   if (ended < needed) {
      add(t, "the limit does not act, it ended %u renders and has to end %u or more. The rest of the "
             "draws was NOT sent to the GPU",
          ended, needed);
      end_case(false, t->s);
   }
   add(t, "the limit ended %u renders (%u or more is right); ", ended, needed);
}

/* One of the three cases. The first two pictures are those of a framebuffer each. */
struct limit_case {
   const char *name, *names[NUM_WAYS];
   enum content content[2];
   unsigned triangles_per_draw, limit;
   bool multisampled;
   /* The framebuffers that are drawn to one after the other */
   GLuint alone[2];
   /* Those that change: two framebuffers, or one that the driver draws in parts */
   GLuint changing[2];
   unsigned num_changing;
   /* Where to clear and read the pictures after that */
   GLuint result[2];
   unsigned result_attachment[2];
};

static void
run_case(const struct limit_case *k, unsigned draws)
{
   static unsigned salt = 1;
   const unsigned triangles = draws * k->triangles_per_draw;
   const struct picture pictures[2] = {
      {k->content[0], draws, salt},
      {k->content[1], draws, salt + 1},
   };
   salt += 2;

   unsigned drawn = 0;
   for (unsigned i = 0; i < 2; ++i)
      drawn += pictures[i].content != ONLY_THE_CLEAR;
   /* The fewest renders that can hold the triangles of one picture, without the last one, which is
    * still open after the draws */
   const unsigned needed = drawn * ((triangles + k->limit - 1) / k->limit - 1);

   char name[160];
   snprintf(name, sizeof(name), "%s, %u triangles%s", k->name, triangles, drawn == 2 ? " each" : "");

   for (enum way way = ONE_AFTER_THE_OTHER; way < NUM_WAYS; ++way) {
      struct text t = {{0}, 0};
      const double start = seconds();
      const GLuint *result = way == CHANGING ? k->result : k->alone;
      bool ok = true;

      begin_case(name, k->names[way]);
      read_log(LIMIT_REPORT);
      if (way == ONE_AFTER_THE_OTHER) {
         for (unsigned i = 0; i < 2; ++i) {
            clear(k->alone[i], 0, pictures[i].salt);
            for (unsigned n = 0; n < draws && pictures[i].content != ONLY_THE_CLEAR; ++n)
               draw(k->alone[i], &pictures[i], n);
         }
      } else {
         for (unsigned i = 0; i < 2; ++i)
            clear(k->result[i], k->result_attachment[i], pictures[i].salt);
         for (unsigned n = 0; n < draws; ++n) {
            for (unsigned i = 0; i < k->num_changing; ++i)
               draw(k->changing[i], &pictures[i], n);
         }
      }
      ok &= check_errors(&t);
      check_limit(&t, needed);

      for (unsigned i = 0; i < 2; ++i)
         ok &= check_picture(&t, way, i, &pictures[i], result[i],
                             way == CHANGING ? k->result_attachment[i] : 0, k->multisampled);
      ok &= check_errors(&t);
      if (ok)
         add(&t, way == CHANGING ? "both pictures right and the same as one after the other; "
                                 : "both pictures right; ");
      add(&t, "took %.2f s", seconds() - start);
      end_case(ok, t.s);
   }
}

/* -- Start ------------------------------------------------------------------------------------- */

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

/* Makes the driver report why it ends a render, and keeps the reports. The driver must do the draws
 * when it is called and not later in a thread of its own, or the count would be too early. */
static void
start_log(void)
{
   setenv("AURORA_MESA_DEBUG", "perf", 1);
   setenv("GALLIUM_THREAD", "0", 1);
   setenv("mesa_glthread", "false", 1);
   unsetenv("MESA_LOG");
   unsetenv("MESA_LOG_LEVEL");
   unsetenv("MESA_LOG_FILE");
   unsetenv("MESA_LOG_FILE_AUTO");
   log_file = memfd_create("driver-log", 0);
   if (log_file < 0 || dup2(log_file, STDERR_FILENO) < 0)
      nothing_tested("no place for the reports of the driver");
}

/* git- and at least 7 digits */
static bool
names_a_commit(const char *driver)
{
   if (strncmp(driver, "git-", 4))
      return false;
   size_t digits = 0;
   for (const char *s = driver + 4; *s; ++s, ++digits) {
      if (!isxdigit((unsigned char)*s))
         return false;
   }
   return digits >= 7;
}

int
main(int argc, char **argv)
{
   const char *driver = NULL;
   unsigned amount = 100;
   for (int i = 1; i < argc; ++i) {
      if (!strcmp(argv[i], "--software")) {
         software = true;
      } else if (!strcmp(argv[i], "--driver") && i + 1 < argc) {
         driver = argv[++i];
      } else if (!strcmp(argv[i], "--amount") && i + 1 < argc) {
         char *end = NULL;
         const unsigned long value = strtoul(argv[++i], &end, 10);
         amount = end && !*end && value <= 100 ? (unsigned)value : 0;
      } else {
         amount = 0;
      }
      if (!amount) {
         fprintf(stderr, "usage: %s --driver git-SHA [--amount 1..100]\n       %s --software "
                         "[--amount 1..100]\n", argv[0], argv[0]);
         return 2;
      }
   }

   /* Keep the lines that are done if the program ends early. */
   setvbuf(stdout, NULL, _IOLBF, 0);
   if (!software && !driver)
      nothing_tested("name the driver that has the fix with --driver git-SHA. Without the fix, this "
                     "program could stop the GPU until a restart");
   if (driver && !names_a_commit(driver))
      nothing_tested("\"%s\" is not git- with the first digits of a commit", driver);
   signal(SIGALRM, on_signal);
   signal(SIGSEGV, on_signal);
   signal(SIGBUS, on_signal);
   signal(SIGILL, on_signal);
   signal(SIGFPE, on_signal);
   signal(SIGABRT, on_signal);
   alarm(60);

   if (!software)
      start_log();
   start_egl();
   load_functions();

   const char *renderer = (const char *)glGetString(GL_RENDERER);
   const char *version = (const char *)glGetString(GL_VERSION);
   const char *use_llvm = getenv("DRAW_USE_LLVM");
   printf("GPU:     %s\n", renderer ? renderer : "(none)");
   printf("Driver:  %s, %s\n", version ? version : "(none)",
          (const char *)glGetString(GL_VENDOR));
   printf("Setting: DRAW_USE_LLVM=%s, amount %u%%\n", use_llvm ? use_llvm : "(not set)", amount);
   if (!renderer || !version)
      nothing_tested("the driver has no name");
   if (driver && !strstr(version, driver))
      nothing_tested("this is not the driver that you asked for, its version has no \"%s\"", driver);
   if (software && !strstr(renderer, "llvmpipe") && !strstr(renderer, "softpipe"))
      nothing_tested("this is not the software renderer");
   if (!software && !strstr(renderer, "Apple M5"))
      nothing_tested("this is not an M5");

   GLuint vertex_array;
   glGenVertexArrays(1, &vertex_array);
   glBindVertexArray(vertex_array);
   glPixelStorei(GL_PACK_ALIGNMENT, 1);
   glPatchParameteri(GL_PATCH_VERTICES, 3);
   glViewport(0, 0, SIZE, SIZE);
   create_programs();
   resolve_framebuffer = create_framebuffer(1, 0);

   struct limit_case plain = {
      .name = "two framebuffers",
      .names = {"one after the other", "in turn"},
      .content = {SMALL_TRIANGLES, SMALL_TRIANGLES},
      .triangles_per_draw = TRIANGLES_PER_DRAW,
      .limit = LIMIT_SMALL,
      .num_changing = 2,
   };
   struct limit_case multisampled = {
      .name = "two attachments, 4x MSAA",
      .names = {"as two framebuffers, one after the other", "in one framebuffer"},
      .content = {SMALL_TRIANGLES, SMALL_TRIANGLES},
      .triangles_per_draw = TRIANGLES_PER_DRAW,
      .limit = LIMIT_SMALL,
      .multisampled = true,
      .num_changing = 1,
      .result_attachment = {0, 1},
   };
   struct limit_case tessellated = {
      .name = "two layers, tessellation",
      .names = {"framebuffer with layer 0 only", "framebuffer with both layers"},
      .content = {PATCHES, ONLY_THE_CLEAR},
      .triangles_per_draw = TESS_TRIANGLES_PER_DRAW,
      .limit = LIMIT_TESSELLATED,
      .num_changing = 1,
   };
   for (unsigned i = 0; i < 2; ++i) {
      plain.alone[i] = create_framebuffer(1, 0);
      plain.changing[i] = plain.result[i] = create_framebuffer(1, 0);
      multisampled.alone[i] = create_framebuffer(1, 4);
   }
   multisampled.changing[0] = multisampled.result[0] = multisampled.result[1] =
      create_framebuffer(2, 4);
   const struct layers one = create_layers(), both = create_layers();
   tessellated.changing[0] = both.both;
   for (unsigned i = 0; i < 2; ++i) {
      tessellated.alone[i] = one.alone[i];
      tessellated.result[i] = both.alone[i];
   }

   struct text setup = {{0}, 0};
   if (!check_errors(&setup))
      nothing_tested("the setup failed: %s", setup.s);

   /* Does the driver report at all? */
   clear(resolve_framebuffer, 0, 0);
   glFinish();
   if (!software && !read_log("Gallium flush"))
      nothing_tested("the driver does not report why it ends a render, so this program could not see "
                     "whether the limit acts");
   alarm(0);

   /* 1.5 and 2 times the limit, and with tessellation 2.25 and 4.5 times. 128K triangles with
    * tessellation in one render are known to be too many. */
   static const unsigned small_draws[] = {24, 32}, tessellated_draws[] = {6, 12};
   const struct {
      const struct limit_case *limit_case;
      const unsigned *draws;
   } cases[] = {{&plain, small_draws}, {&multisampled, small_draws},
                {&tessellated, tessellated_draws}};
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned step = 0; step < 2; ++step) {
         const unsigned draws = cases[i].draws[step] * amount / 100;
         run_case(cases[i].limit_case, draws ? draws : 1);
      }
   }

   printf("TOTAL: %u cases, all PASS\n", passed);
   return 0;
}
