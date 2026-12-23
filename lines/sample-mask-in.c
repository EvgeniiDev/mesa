// mesa#4101 tells the compiler that the sample mask which the API sets, and the sample positions, are the same for a whole draw.
// Does that change a picture? This draws a triangle with shaders that read gl_SampleMaskIn or gl_SamplePosition, with 1, 2 and 4
// samples and several glSampleMaski() masks, reads every sample back, and prints a checksum of each picture. No window or sound.
// Build: cc -O2 -Wall -o sample-mask-in sample-mask-in.c -lEGL -lOpenGL      Run: ./sample-mask-in [OTHER FOLDER]
//   OTHER    the output of another driver: a picture whose line isn't in there is saved in FOLDER (which must exist)
// It also checks what must be true with any driver: samples that the mask leaves out keep the color of the clear, some of the others
// get another one, and inside the triangle gl_SampleMaskIn is all samples, or all that are in the mask.
// Exit: 0 all checks passed   1 one didn't   2 error
#include "glctx.h"
#define SIZE 128

static const struct { const char *name, *body; } shaders[] = {
   {"mask", "gl_FragColor = vec4((uvec4(gl_SampleMaskIn[0]) >> uvec4(0, 1, 2, 3)) & 1u);"},
   {"mask in a condition", "if (gl_SampleMaskIn[0] == 1) gl_FragColor = vec4(1, 0, 0, 1);"
                           "else if (bitCount(gl_SampleMaskIn[0]) > 1) gl_FragColor = vec4(gl_Color.rg, 1, 1);"
                           "else gl_FragColor = vec4(0, 1, 0, 1);"},
   {"mask in a loop", "float f = 0; for (int i = 0; i < gl_SampleMaskIn[0]; i++) f += gl_Color.r * 0.05; gl_FragColor = vec4(f, gl_Color.g, 0, 1);"},
   {"mask per sample", "gl_FragColor = vec4((gl_SampleMaskIn[0] >> gl_SampleID) & 1, gl_SampleID / 3.0, gl_Color.r, 1);"},
   {"mask to output mask", "gl_FragColor = vec4(gl_Color.rgb, 1); gl_SampleMask[0] = gl_SampleMaskIn[0] & 6 | 1;"},
   {"sample position", "gl_FragColor = vec4(gl_SamplePosition, gl_Color.r, 1);"},
};
static const unsigned masks[] = {~0u, 0x1, 0x2, 0x5, 0xa, 0xe};   // the first one: without GL_SAMPLE_MASK
static const uint8_t cleared[4] = {128, 64, 191, 64};

static GLuint image(int samples, GLuint *texture) {
   const GLenum target = samples > 1 ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D;
   GLuint f;
   glGenFramebuffers(1, &f); glBindFramebuffer(GL_FRAMEBUFFER, f);
   glGenTextures(1, texture); glBindTexture(target, *texture);
   if (samples > 1) glTexImage2DMultisample(target, samples, GL_RGBA8, SIZE, SIZE, GL_TRUE);
   else {
      glTexImage2D(target, 0, GL_RGBA8, SIZE, SIZE, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
      glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST); glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
   }
   glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, target, *texture, 0);
   if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) DIE("framebuffer incomplete");
   return f;
}

int main(int argc, char **argv) {
   static char other[1 << 16];
   if (argc == 3) {
      FILE *f = fopen(argv[1], "r");
      if (!f) DIE("can't read %s", argv[1]);
      other[fread(other, 1, sizeof(other) - 1, f)] = 0; fclose(f);
   }
   context();
   glViewport(0, 0, SIZE, SIZE); glDisable(GL_DITHER);
   const GLuint fetch = program("#version 400 compatibility\nuniform sampler2DMS image; uniform int number;\n"
                                "void main() { gl_FragColor = texelFetch(image, ivec2(gl_FragCoord.xy), number); }\n");
   GLuint programs[sizeof shaders / sizeof *shaders], unused;
   for (unsigned i = 0; i < sizeof shaders / sizeof *shaders; i++) {
      char text[1024]; snprintf(text, sizeof text, "#version 400 compatibility\nvoid main() { %s }\n", shaders[i].body);
      programs[i] = program(text);
   }
   const GLuint copy = image(1, &unused);
   unsigned bad = 0, count = 0;
   for (int samples = 1; samples <= 4; samples *= 2) {
      GLuint texture; const GLuint target = image(samples, &texture);
      GLint got = 0; glGetIntegerv(GL_SAMPLES, &got);
      if (samples > 1 && got != samples) { printf("SKIP %dx: the driver gives %d samples\n", samples, got); continue; }
      for (unsigned m = 0; m < sizeof masks / sizeof *masks; m++) for (unsigned i = 0; i < sizeof shaders / sizeof *shaders; i++) {
         static uint8_t p[4][SIZE][SIZE][4];
         glBindFramebuffer(GL_FRAMEBUFFER, target);
         glClearColor(cleared[0] / 255.0f, cleared[1] / 255.0f, cleared[2] / 255.0f, cleared[3] / 255.0f); glClear(GL_COLOR_BUFFER_BIT);
         if (m) { glEnable(GL_SAMPLE_MASK); glSampleMaski(0, masks[m]); }
         glUseProgram(programs[i]);
         glBegin(GL_TRIANGLES);
         glColor3f(1, 0, 0); glVertex2f(-0.93, -0.81); glColor3f(0, 1, 0); glVertex2f(0.89, -0.47); glColor3f(0.5, 0, 1); glVertex2f(-0.27, 0.91);
         glEnd();
         glDisable(GL_SAMPLE_MASK);
         for (int s = 0; s < samples; s++) {
            if (samples > 1) {
               glBindFramebuffer(GL_FRAMEBUFFER, copy); glUseProgram(fetch); glUniform1i(glGetUniformLocation(fetch, "number"), s);
               glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, texture); glRecti(-1, -1, 1, 1);
            }
            glReadPixels(0, 0, SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, p[s]);
         }
         const unsigned all = (1u << samples) - 1, api = samples > 1 ? masks[m] & all : all;
         unsigned drawn[4] = {0}; uint64_t hash = 0xcbf29ce484222325; const char *wrong = NULL; char inside[32] = "";
         for (int s = 0; s < samples; s++) {
            for (int k = 0; k < SIZE * SIZE; k++) drawn[s] += !!memcmp(p[s][k / SIZE][k % SIZE], cleared, 4);
            for (unsigned k = 0; k < sizeof p[s]; k++) hash = (hash ^ (&p[s][0][0][0])[k]) * 0x100000001b3;
            // "mask to output mask" may leave out more
            if (!(api >> s & 1) && drawn[s]) wrong = "drawn into a sample that the mask leaves out";
            if ((api >> s & 1) && !drawn[s] && i != 4) wrong = "a sample is missing";
            if (i == 0 && (api >> s & 1)) {
               const uint8_t *c = p[s][SIZE / 2][SIZE / 2]; unsigned v = 0;
               for (int k = 0; k < 4; k++) v |= (c[k] > 127) << k;
               snprintf(inside, sizeof inside, ", 0x%x inside", v);
               if (v != all && v != api) wrong = "gl_SampleMaskIn is wrong inside";
            }
         }
         char line[256], set[16] = "none"; if (m) snprintf(set, sizeof set, "0x%x", masks[m]);
         snprintf(line, sizeof line, "%dx, mask %-4s, %-20s %016llx, %u %u %u %u samples drawn%s%s%s", samples, set, shaders[i].name,
                  (unsigned long long)hash, drawn[0], drawn[1], drawn[2], drawn[3], inside, wrong ? ", WRONG: " : "", wrong ?: "");
         printf("%s\n", line); count++; bad += !!wrong;
         if (argc == 3 && !strstr(other, line)) for (int s = 0; s < samples; s++) {
            char path[4096]; snprintf(path, sizeof path, "%s/%dx-%s-%u-%d.pam", argv[2], samples, set, i, s);
            FILE *f = fopen(path, "wb"); if (!f) DIE("can't write %s", path);
            fprintf(f, "P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", SIZE, SIZE); fwrite(p[s], 1, sizeof p[s], f); fclose(f);
         }
      }
   }
   if (glGetError()) DIE("OpenGL error");
   printf("%s: %u of %u pictures fail a check\n", bad ? "FAIL" : "PASS", bad, count);
   return !!bad;
}
