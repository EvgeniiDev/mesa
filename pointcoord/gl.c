/* Points that read gl_PointCoord together with other inputs, in OpenGL. Each case checks every pixel.
 * cc gl.c -lEGL   ./a.out [case]   exit 0 right, 1 wrong */
#define GL_GLEXT_PROTOTYPES
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>
#define SIZE 64
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s failed\n", #c); exit(2); } } while (0)
#define FUNCTIONS(F) F(CreateShader) F(ShaderSource) F(CompileShader) F(CreateProgram) F(AttachShader) F(LinkProgram) \
   F(GetProgramiv) F(UseProgram) F(GenFramebuffers) F(BindFramebuffer) F(GenTextures) F(BindTexture) F(TexImage2D) \
   F(TexParameteri) F(FramebufferTexture2D) F(CheckFramebufferStatus) F(Viewport) F(Clear) F(ClearColor) F(Begin) F(End) \
   F(Vertex2f) F(Color3f) F(PointSize) F(Enable) F(Disable) F(TexEnvi) F(PointParameteri) F(ReadPixels) F(GetError) F(GetString)
#define DECLARE(n) __typeof__(gl##n) *n;
static struct { FUNCTIONS(DECLARE) } gl;

/* The first shader is the smallest one that shows it. */
static const struct { const char *name, *q, *body; int need; } cases[] = {
   {"gl_PointCoord alone", "", "o = vec4(gl_PointCoord, 0, 1);", 3},
   {"gl_PointCoord and an input", "", "o = vec4(gl_PointCoord, c.b, 1);", 7},
   {"gl_PointCoord and a flat input", "flat", "o = vec4(gl_PointCoord, c.b, 1);", 7},
   {"gl_PointCoord and a noperspective input", "noperspective", "o = vec4(gl_PointCoord, c.b, 1);", 7},
   {"gl_PointCoord, an input and gl_FragCoord.z", "", "o = vec4(gl_PointCoord, c.b + gl_FragCoord.z - 0.5, 1);", 7},
   {"gl_PointCoord.y alone", "", "o = vec4(0, gl_PointCoord.y, 0, 1);", 2},
   {"gl_PointCoord.y and an input", "", "o = vec4(0, gl_PointCoord.y, c.b, 1);", 6},
   {"gl_TexCoord[0].y with GL_COORD_REPLACE", "", "o = vec4(0, gl_TexCoord[0].y, 0, 1);", 2},
   {"gl_TexCoord[0] with GL_COORD_REPLACE and an input", "", "o = vec4(gl_TexCoord[0].xy + gl_TexCoord[0].zw - vec2(0, 1), c.b, 1);", 7},
   {"an input alone", "", "o = vec4(0, 0, c.b, 1);", 4},
   {"GL_COORD_REPLACE without shaders", NULL, NULL, 7},
};

static GLuint
program(const char *q, const char *body)
{
   char vs[512], fs[512];
   snprintf(vs, sizeof(vs), "#version 150 compatibility\n%s out vec4 c;\nvoid main() { gl_Position = gl_Vertex; c = gl_Color; }\n", q);
   snprintf(fs, sizeof(fs), "#version 150 compatibility\n%s in vec4 c; out vec4 o;\nvoid main() { %s }\n", q, body);
   const char *s[] = {vs, fs};
   GLuint p = gl.CreateProgram();
   for (int i = 0; i < 2; ++i) {
      GLuint sh = gl.CreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
      gl.ShaderSource(sh, 1, &s[i], NULL);
      gl.CompileShader(sh);
      gl.AttachShader(p, sh);
   }
   gl.LinkProgram(p);
   GLint ok;
   gl.GetProgramiv(p, GL_LINK_STATUS, &ok);
   CHECK(ok);
   return p;
}

int
main(int argc, char **argv)
{
   EGLDisplay d = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
   CHECK(eglInitialize(d, NULL, NULL) && eglBindAPI(EGL_OPENGL_API));
   const EGLint a[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2, EGL_CONTEXT_OPENGL_PROFILE_MASK,
                       EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT, EGL_NONE};
   EGLContext c = eglCreateContext(d, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, a);
   CHECK(c != EGL_NO_CONTEXT && eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, c));
#define LOAD(n) gl.n = (__typeof__(gl.n))eglGetProcAddress("gl" #n); CHECK(gl.n);
   FUNCTIONS(LOAD)
   printf("OpenGL: %s\n", gl.GetString(GL_VERSION));

   GLuint fbo, tex[2];
   gl.GenFramebuffers(1, &fbo);
   gl.GenTextures(2, tex);
   gl.BindTexture(GL_TEXTURE_2D, tex[0]);
   gl.TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, SIZE, SIZE, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
   gl.BindFramebuffer(GL_FRAMEBUFFER, fbo);
   gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0);
   CHECK(gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
   /* The sprite: its texel at s, t has the color s, t, 1. */
   static unsigned char sprite[16][16][4];
   for (int y = 0; y < 16; ++y)
      for (int x = 0; x < 16; ++x)
         memcpy(sprite[y][x], (unsigned char[]){(x + 0.5) / 16 * 255 + 0.5, (y + 0.5) / 16 * 255 + 0.5, 255, 255}, 4);
   gl.BindTexture(GL_TEXTURE_2D, tex[1]);
   gl.TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, sprite);
   gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
   gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
   gl.Viewport(0, 0, SIZE, SIZE);
   gl.ClearColor(0, 0, 0, 1);
   gl.PointSize(16);
   gl.Enable(GL_POINT_SPRITE);

   /* Offscreen images are upside down in OpenGL. So the driver counts y from the top with the lower left
    * origin, like Vulkan, and from the bottom with the default one. */
   int failed = 0, count = 0;
   const int n = sizeof(cases) / sizeof(cases[0]);
   for (int j = 0; j < 2 * n; ++j) {
      const int i = j % n, lower = j < n;
      char name[100];
      snprintf(name, sizeof(name), "%s%s", cases[i].name, lower ? ", lower left origin" : "");
      if (argc > 1 && !strcmp(argv[1], "list"))
         count += puts(name) >= 0;
      if (argc > 1 && strcmp(argv[1], name))
         continue;
      gl.PointParameteri(GL_POINT_SPRITE_COORD_ORIGIN, lower ? GL_LOWER_LEFT : GL_UPPER_LEFT);
      gl.Clear(GL_COLOR_BUFFER_BIT);
      gl.TexEnvi(GL_POINT_SPRITE, GL_COORD_REPLACE, !cases[i].body || strstr(cases[i].body, "gl_TexCoord"));
      if (cases[i].body) {
         gl.UseProgram(program(cases[i].q, cases[i].body));
      } else {
         gl.Enable(GL_TEXTURE_2D);
      }
      gl.Begin(GL_POINTS);
      for (int p = 0; p < 3; ++p) {
         gl.Color3f(1, 1, 0.25 * (p + 1));
         gl.Vertex2f(-0.5 + 0.5 * p, -0.25);
      }
      gl.End();
      gl.UseProgram(0);
      gl.Disable(GL_TEXTURE_2D);
      static unsigned char got[SIZE][SIZE][4];
      gl.ReadPixels(0, 0, SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, got);
      CHECK(gl.GetError() == GL_NO_ERROR);
      int wrong = 0, flipped = 0;   /* flipped: the same with y counted from the other side */
      for (int y = 0; y < SIZE; ++y) {
         for (int x = 0; x < SIZE; ++x) {
            int p = (x - 8) / 16, sx = (x - 8) % 16, sy = y - 16;
            double want[3] = {0};
            if (x >= 8 && p < 3 && sy >= 0 && sy < 16) {
               want[0] = (sx + 0.5) / 16;
               want[1] = lower ? (sy + 0.5) / 16 : 1 - (sy + 0.5) / 16;
               want[2] = 0.25 * (p + 1);
            }
            for (int f = 0; f < 2; ++f) {
               int bad = 0;
               for (int k = 0; k < 3; ++k)
                  bad |= abs(got[y][x][k] - (int)((cases[i].need >> k & 1) * want[k] * 255 + 0.5)) > 2;
               *(f ? &flipped : &wrong) += bad;
               want[1] = want[2] > 0 ? 1 - want[1] : 0;
            }
         }
      }
      printf("%s %s: %d pixels wrong%s\n", wrong ? "FAIL" : "PASS", name, wrong, wrong && !flipped ? ", upside down" : "");
      fflush(stdout);
      failed += wrong > 0;
      ++count;
   }
   return failed || !count;
}
