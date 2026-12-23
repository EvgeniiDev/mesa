/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * aurora-gl-multisample-off: draws into multisampled images with GL_MULTISAMPLE
 * off, checked sample by sample. Needs the GPU, run it by hand. It also builds
 * alone: cc aurora_gl_multisample_off.c -lEGL
 *
 * OpenGL 4.6, 14.3.1: "If MULTISAMPLE is disabled, multisample rasterization of
 * all primitives is equivalent to single-sample (fragment-center)
 * rasterization, except that the fragment coverage value is set to full
 * coverage." So every sample must be equal to the pixel of the same picture in
 * an image with one sample. glDrawPixels and glBitmap cover whole pixels, so
 * for them that is also true with GL_MULTISAMPLE on. The last case checks that
 * triangles then still have smooth edges.
 *
 * A shader doesn't notice the samples either: gl_SampleID is zero,
 * gl_SampleMaskIn has only bit 0, and gl_SampleMask is ignored, just as in an
 * image with one sample.
 *
 * M5 and M6 don't draw triangles as lines yet (mesa#4128). A case that may be
 * empty is skipped if nothing arrives in either image.
 *
 * With the name of a case, it draws only that one. "list" prints the names.
 *
 * Exit status: 0 pass, 1 fail, 2 error, 77 skipped (no OpenGL 3.2 with
 * compatibility).
 */
#define GL_GLEXT_PROTOTYPES
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>

#define SIZE 256

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s failed: EGL 0x%x\n", #cond, eglGetError());       \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define FUNCTIONS(F)                                                           \
   F(AttachShader) F(Begin) F(BindFramebuffer) F(BindTexture) F(Bitmap)        \
   F(CheckFramebufferStatus) F(Clear) F(ClearColor) F(Color3f)                 \
   F(CompileShader) F(CreateProgram) F(CreateShader) F(DeleteFramebuffers)     \
   F(DeleteProgram) F(DeleteShader) F(DeleteTextures) F(Disable)               \
   F(DrawPixels) F(Enable) F(End)                                              \
   F(FramebufferTexture2D) F(GenFramebuffers) F(GenTextures) F(GetError)       \
   F(GetIntegerv) F(GetProgramiv) F(GetString) F(GetUniformLocation)           \
   F(LineWidth) F(LinkProgram) F(PixelStorei) F(PointSize) F(PolygonMode)      \
   F(ReadPixels)                                                               \
   F(ShaderSource) F(TexImage2D) F(TexImage2DMultisample) F(Uniform1i)         \
   F(UseProgram) F(Vertex2f) F(Vertex3f) F(Viewport) F(WindowPos2i)

#define DECLARE(name) __typeof__(gl##name) *name;
static struct {
   FUNCTIONS(DECLARE)
} gl;

struct image {
   GLuint fbo, color, depth;
   unsigned samples;
};

static struct image
create_image(unsigned samples, bool depth)
{
   struct image image = {.samples = samples};
   const GLenum target = samples ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D;
   gl.GenFramebuffers(1, &image.fbo);
   gl.BindFramebuffer(GL_FRAMEBUFFER, image.fbo);
   for (unsigned i = 0; i < 1 + depth; ++i) {
      GLuint *texture = i ? &image.depth : &image.color;
      const GLenum format = i ? GL_DEPTH_COMPONENT32F : GL_RGBA8;
      gl.GenTextures(1, texture);
      gl.BindTexture(target, *texture);
      if (samples) {
         gl.TexImage2DMultisample(target, samples, format, SIZE, SIZE, GL_TRUE);
      } else {
         gl.TexImage2D(target, 0, format, SIZE, SIZE, 0,
                       i ? GL_DEPTH_COMPONENT : GL_RGBA,
                       i ? GL_FLOAT : GL_UNSIGNED_BYTE, NULL);
      }
      gl.FramebufferTexture2D(GL_FRAMEBUFFER,
                              i ? GL_DEPTH_ATTACHMENT : GL_COLOR_ATTACHMENT0,
                              target, *texture, 0);
      gl.BindTexture(target, 0);
   }
   CHECK(gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
   return image;
}

static void
delete_image(struct image *image)
{
   gl.DeleteFramebuffers(1, &image->fbo);
   gl.DeleteTextures(1, &image->color);
   gl.DeleteTextures(1, &image->depth);
}

static GLuint
create_program(const char *vertex, const char *head, const char *body)
{
   GLuint program = gl.CreateProgram();
   for (unsigned i = 0; i < 2; ++i) {
      const char *source[] = {i ? head : vertex, i ? body : ""};
      GLuint s = gl.CreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
      gl.ShaderSource(s, 2, source, NULL);
      gl.CompileShader(s);
      gl.AttachShader(program, s);
      gl.DeleteShader(s);
   }
   gl.LinkProgram(program);
   GLint ok;
   gl.GetProgramiv(program, GL_LINK_STATUS, &ok);
   CHECK(ok);
   return program;
}

static void
vertex(float r, float g, float b, float x, float y, float z)
{
   gl.Color3f(r, g, b);
   gl.Vertex3f(x, y, z);
}

/* A near triangle, and then a far one that it covers in part */
static void
triangles(void)
{
   gl.Begin(GL_TRIANGLES);
   vertex(1, 0, 0, -0.71, -0.63, -0.5);
   vertex(1, 1, 0, 0.52, -0.37, -0.5);
   vertex(1, 0, 1, -0.23, 0.81, -0.5);
   vertex(0, 1, 0, 0.87, 0.77, 0.5);
   vertex(0, 1, 1, -0.93, 0.29, 0.5);
   vertex(0, 0, 1, 0.31, -0.89, 0.5);
   gl.End();
}

static void
lines(void)
{
   gl.Begin(GL_LINES);
   for (unsigned i = 0; i < 12; ++i) {
      vertex(1, 1, 0, -0.9 + 0.15 * i, -0.87, 0);
      vertex(0, 1, 1, 0.83 - 0.11 * i, 0.91, 0);
   }
   gl.End();
}

static void
wide_lines(void)
{
   gl.LineWidth(4);
   lines();
   gl.LineWidth(1);
}

static void
edges(void)
{
   gl.PolygonMode(GL_FRONT_AND_BACK, GL_LINE);
   triangles();
   gl.PolygonMode(GL_FRONT_AND_BACK, GL_FILL);
}

static void
points(void)
{
   gl.PointSize(7);
   gl.Begin(GL_POINTS);
   for (unsigned i = 0; i < 40; ++i)
      vertex(1, 0.5, 0, -0.9 + 0.0453 * i, -0.8 + 0.0391 * i, 0);
   gl.End();
}

static void
pixels(void)
{
   static uint8_t image[64][64][4];
   for (unsigned y = 0; y < 64; ++y) {
      for (unsigned x = 0; x < 64; ++x) {
         const uint8_t rgba[4] = {4 * x, 4 * y, 255, 255};
         memcpy(image[y][x], rgba, 4);
      }
   }
   gl.WindowPos2i(33, 47);
   gl.DrawPixels(64, 64, GL_RGBA, GL_UNSIGNED_BYTE, image);
}

static void
bitmap(void)
{
   static uint8_t image[64][8];
   for (unsigned y = 0; y < 64; ++y)
      memset(image[y], y & 4 ? 0xcc : 0x33, sizeof(image[y]));
   gl.Color3f(1, 1, 1);
   gl.WindowPos2i(131, 119);
   gl.Bitmap(64, 64, 0, 0, 0, 0, &image[0][0]);
}

static void
triangles_with(const char *body)
{
   const GLuint program = create_program(
      "#version 150 compatibility\n"
      "out vec3 color;\n"
      "void main() { gl_Position = gl_Vertex; color = gl_Color.rgb; }\n",
      "#version 150 compatibility\n"
      "#extension GL_ARB_gpu_shader5 : require\n"
      "#extension GL_ARB_sample_shading : require\n"
      "in vec3 color; out vec4 result;\n",
      body);
   gl.UseProgram(program);
   triangles();
   gl.UseProgram(0);
   gl.DeleteProgram(program);
}

static void
sample_id(void)
{
   triangles_with("void main() {\n"
                  "   result = vec4(color * (1.0 - 0.25 * gl_SampleID), 1);\n"
                  "}\n");
}

static void
sample_mask_in(void)
{
   triangles_with("void main() {\n"
                  "   result = vec4(gl_SampleMaskIn[0] == 1 ? color\n"
                  "                                         : 1 - color, 1);\n"
                  "}\n");
}

static void
sample_mask(void)
{
   triangles_with("void main() {\n"
                  "   result = vec4(color, 1);\n"
                  "   gl_SampleMask[0] = 1;\n"
                  "}\n");
}

/* gl_SampleID makes the shader run once per sample, and that changes what the
 * other two are. */
static void
all_variables(void)
{
   triangles_with("void main() {\n"
                  "   if ((int(gl_FragCoord.x) / 4 + gl_SampleID) % 4 == 0)\n"
                  "      discard;\n"
                  "   result = vec4(color * (1.0 - 0.25 * gl_SampleID), 1);\n"
                  "   if (gl_SampleMaskIn[0] != 1)\n"
                  "      result.rgb = 1 - result.rgb;\n"
                  "   gl_SampleMask[0] = 1;\n"
                  "}\n");
}

/* The triangles between two draws with GL_MULTISAMPLE on, in one pass. Those
 * cover whole pixels, so they are right in both kinds of image. */
static void
between(void)
{
   const bool on = true, off = false;
   for (unsigned i = 0; i < 3; ++i) {
      const bool multisample = i == 1 ? off : on;
      (multisample ? gl.Enable : gl.Disable)(GL_MULTISAMPLE);
      if (i == 1) {
         triangles();
         continue;
      }
      const float x = i ? 0.75 : -1.0;
      gl.Color3f(0.5, 0.5, i);
      gl.Begin(GL_TRIANGLE_STRIP);
      gl.Vertex2f(x, -1);
      gl.Vertex2f(x + 0.25, -1);
      gl.Vertex2f(x, 1);
      gl.Vertex2f(x + 0.25, 1);
      gl.End();
   }
}

static const struct {
   const char *name;
   void (*draw)(void);
   bool multisample;
   bool depth;
   /* Edges must differ from the picture with one sample. */
   bool smooth;
   bool may_be_empty;
} cases[] = {
   {"triangles, off", triangles, false, true},
   {"lines, off", lines, false},
   {"wide lines, off", wide_lines, false},
   {"triangles as lines, off", edges, false, true, .may_be_empty = true},
   {"points, off", points, false},
   {"glDrawPixels, off", pixels, false},
   {"glDrawPixels, on", pixels, true},
   {"glBitmap, off", bitmap, false},
   {"glBitmap, on", bitmap, true},
   {"triangles, off between on", between, true, true},
   {"gl_SampleID, off", sample_id, false, true},
   {"gl_SampleMaskIn, off", sample_mask_in, false, true},
   {"gl_SampleMask, off", sample_mask, false, true},
   {"all three and discard, off", all_variables, false, true},
   {"triangles, on", triangles, true, true, true},
};

typedef uint8_t picture[SIZE][SIZE][4];

static void
draw(const struct image *image, unsigned i)
{
   gl.BindFramebuffer(GL_FRAMEBUFFER, image->fbo);
   gl.Enable(GL_DEPTH_TEST);
   gl.Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
   (cases[i].multisample ? gl.Enable : gl.Disable)(GL_MULTISAMPLE);
   cases[i].draw();
   gl.Disable(GL_DEPTH_TEST);
}

static void
read(const struct image *image, picture out)
{
   gl.BindFramebuffer(GL_FRAMEBUFFER, image->fbo);
   gl.ReadPixels(0, 0, SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, out);
}

/* Whether the case is right or was skipped */
static bool
test(unsigned i, unsigned samples, GLuint fetch)
{
   static const uint8_t empty[4] = {0, 0, 0, 255};
   static picture want, got;
   const bool depth = cases[i].depth;
   struct image one = create_image(0, depth), copy = create_image(0, false);
   struct image many = create_image(samples, depth);
   draw(&one, i);
   draw(&many, i);
   read(&one, want);

   unsigned drawn = 0, wrong = 0;
   for (unsigned s = 0; s < samples; ++s) {
      gl.BindFramebuffer(GL_FRAMEBUFFER, copy.fbo);
      gl.UseProgram(fetch);
      gl.Uniform1i(gl.GetUniformLocation(fetch, "number"), s);
      gl.BindTexture(GL_TEXTURE_2D_MULTISAMPLE, many.color);
      gl.Begin(GL_TRIANGLES);
      gl.Vertex2f(-1, -1);
      gl.Vertex2f(3, -1);
      gl.Vertex2f(-1, 3);
      gl.End();
      gl.BindTexture(GL_TEXTURE_2D_MULTISAMPLE, 0);
      gl.UseProgram(0);
      read(&copy, got);

      for (unsigned p = 0; p < SIZE * SIZE; ++p) {
         const uint8_t *a = want[p / SIZE][p % SIZE];
         const uint8_t *b = got[p / SIZE][p % SIZE];
         bool same = true;
         for (unsigned c = 0; c < 4; ++c)
            same &= abs(a[c] - b[c]) <= 1;
         drawn += !!memcmp(a, empty, 4);
         wrong += !same;
      }
   }
   CHECK(gl.GetError() == GL_NO_ERROR);
   /* Each case draws on a part of the image and leaves the rest as it was
    * cleared. Without both parts in the image with one sample, nothing has
    * arrived there, and then an equal picture proves nothing. */
   const bool usable = drawn && drawn < samples * SIZE * SIZE;
   const bool ok =
      usable && (cases[i].smooth ? wrong && wrong < drawn / 10 : !wrong);
   const bool skipped = cases[i].may_be_empty && !drawn && !wrong;
   printf("%s %ux %-26s %6u samples drawn, %6u different%s\n",
          skipped ? "SKIP" : ok ? "PASS" : "FAIL", samples, cases[i].name,
          drawn, wrong, usable ? "" : ", nothing to compare with");
   fflush(stdout);
   delete_image(&one);
   delete_image(&copy);
   delete_image(&many);
   return ok || skipped;
}

int
main(int argc, char **argv)
{
   const unsigned num_cases = sizeof(cases) / sizeof(cases[0]);
   const char *only = argc > 1 ? argv[1] : NULL;
   if (only && !strcmp(only, "list")) {
      for (unsigned i = 0; i < num_cases; ++i)
         puts(cases[i].name);
      return 0;
   }

   EGLDisplay dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                          EGL_DEFAULT_DISPLAY, NULL);
   CHECK(eglInitialize(dpy, NULL, NULL) && eglBindAPI(EGL_OPENGL_API));
   const EGLint attribs[] = {
      EGL_CONTEXT_MAJOR_VERSION,
      3,
      EGL_CONTEXT_MINOR_VERSION,
      2,
      EGL_CONTEXT_OPENGL_PROFILE_MASK,
      EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT,
      EGL_NONE,
   };
   EGLContext ctx =
      eglCreateContext(dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, attribs);
   if (ctx == EGL_NO_CONTEXT) {
      puts("SKIP: no OpenGL 3.2 with compatibility");
      return 77;
   }
   CHECK(eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx));
#define LOAD(name)                                                             \
   gl.name = (__typeof__(gl.name))eglGetProcAddress("gl" #name);               \
   CHECK(gl.name);
   FUNCTIONS(LOAD)
   printf("%s, %s\n", gl.GetString(GL_RENDERER), gl.GetString(GL_VERSION));

   gl.Viewport(0, 0, SIZE, SIZE);
   gl.ClearColor(0, 0, 0, 1);
   gl.Disable(GL_DITHER);
   gl.PixelStorei(GL_UNPACK_ALIGNMENT, 1);
   gl.LineWidth(1);
   const GLuint fetch = create_program(
      "#version 150 compatibility\n"
      "void main() { gl_Position = gl_Vertex; }\n",
      "#version 150 compatibility\n",
      "uniform sampler2DMS image; uniform int number; out vec4 color;\n"
      "void main() {\n"
      "   color = texelFetch(image, ivec2(gl_FragCoord.xy), number);\n"
      "}\n");

   GLint max_samples;
   gl.GetIntegerv(GL_MAX_SAMPLES, &max_samples);
   unsigned failed = 0, count = 0;
   for (unsigned samples = 2; samples <= 4; samples *= 2) {
      if (samples > max_samples)
         continue;
      for (unsigned i = 0; i < num_cases; ++i) {
         if (only && strcmp(only, cases[i].name))
            continue;
         failed += !test(i, samples, fetch);
         ++count;
      }
   }
   printf("%s: %u of %u cases failed\n", failed || !count ? "FAIL" : "PASS",
          failed, count);
   return failed || !count;
}
