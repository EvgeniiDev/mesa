// Draws triangles, lines and points into multisampled images with one state at a time. Under a simulated chip there is no picture:
// the driver's messages before each line tell whether the draw went out.
// Build: cc -O2 -Wall -o msmatrix msmatrix.c -lEGL -lOpenGL
#include "glctx.h"
#define HEAD "#version 400 compatibility\nout vec4 color;\nvoid main() { color = vec4(gl_Color.rgb, 0.5);"
static const struct state {const char *name; GLenum color, depth; const char *fs;} states[] = {
   {"plain", GL_RGBA8, 0, HEAD "}"},
   {"depth buffer, no test", GL_RGBA8, GL_DEPTH_COMPONENT32F, HEAD "}"},
   {"depth test", GL_RGBA8, GL_DEPTH_COMPONENT32F, HEAD "}"},
   {"depth and stencil", GL_RGBA8, GL_DEPTH24_STENCIL8, HEAD "}"},
   {"RGBA16F", GL_RGBA16F, 0, HEAD "}"},
   {"RGB10_A2", GL_RGB10_A2, 0, HEAD "}"},
   {"blend", GL_RGBA8, 0, HEAD "}"},
   {"blend, depth test", GL_RGBA8, GL_DEPTH_COMPONENT32F, HEAD "}"},
   {"colour mask", GL_RGBA8, 0, HEAD "}"},
   {"sample mask 1", GL_RGBA8, 0, HEAD "}"},
   {"alpha to coverage", GL_RGBA8, 0, HEAD "}"},
   {"discard", GL_RGBA8, 0, HEAD " if ((int(gl_FragCoord.x) & 1) != 0) discard; }"},
   {"discard, depth test", GL_RGBA8, GL_DEPTH_COMPONENT32F, HEAD " if ((int(gl_FragCoord.x) & 1) != 0) discard; }"},
   {"per sample", GL_RGBA8, 0, HEAD " color.r = gl_SampleID * 0.25; }"},
   {"depth write", GL_RGBA8, GL_DEPTH_COMPONENT32F, HEAD " gl_FragDepth = 0.25; }"},
};
int main(void) {
   setvbuf(stdout, NULL, _IOLBF, 0);
   context();
   static const struct {const char *name; GLenum mode;} prims[] = {{"triangles", GL_TRIANGLES}, {"lines", GL_LINES}, {"points", GL_POINTS}};
   for (int samples = 1; samples <= 4; samples *= 2)
      for (unsigned s = 0; s < sizeof states / sizeof *states; s++)
         for (unsigned p = 0; p < 3; p++) {
            const struct state *st = &states[s];
#define HAS(x) (strstr(st->name, x) != NULL)
            framebuffer(256, 256, samples == 1 ? 0 : samples, st->color, st->depth);
            glViewport(0, 0, 256, 256); glDisable(GL_DITHER); glPointSize(7);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
            if (HAS("depth test") || HAS("stencil") || HAS("depth write")) glEnable(GL_DEPTH_TEST);
            if (HAS("stencil")) { glEnable(GL_STENCIL_TEST); glStencilOp(GL_KEEP, GL_KEEP, GL_INCR); }
            if (HAS("blend")) { glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA); }
            if (HAS("colour mask")) glColorMask(1, 0, 1, 1);
            if (HAS("sample mask")) { glEnable(GL_SAMPLE_MASK); glSampleMaski(0, 1); }
            if (HAS("alpha to")) glEnable(GL_SAMPLE_ALPHA_TO_COVERAGE);
            glUseProgram(program(st->fs)); glColor3f(1, 0.5f, 0.25f);
            glBegin(prims[p].mode);
            for (int i = 0; i < 6; i++) glVertex3f(-0.7f + 0.27f * i, i % 2 ? 0.6f : -0.5f, 0.1f * i);
            glEnd(); glFinish();
            glDisable(GL_DEPTH_TEST); glDisable(GL_STENCIL_TEST); glDisable(GL_BLEND); glColorMask(1, 1, 1, 1);
            glDisable(GL_SAMPLE_MASK); glDisable(GL_SAMPLE_ALPHA_TO_COVERAGE);
            printf("DREW %dx|%s|%s\n", samples, prims[p].name, st->name);
         }
   return glGetError() ? 2 : 0;
}
