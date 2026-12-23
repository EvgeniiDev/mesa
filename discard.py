# Adds cases with a plain GLSL discard to aurora_gl_multisample_off.c (stdin to stdout). They cover whole pixels, so every
# sample must be equal to the picture with one sample although GL_MULTISAMPLE is on.
import sys
s = sys.stdin.read()
f = r'''static void
quad(float x0, float y0, float x1, float y1, float z)
{
   gl.Begin(GL_TRIANGLE_STRIP);
   vertex(0, 0, 1, x0, y0, z);
   vertex(0, 0, 1, x1, y0, z);
   vertex(0, 0, 1, x0, y1, z);
   vertex(0, 0, 1, x1, y1, z);
   gl.End();
}

static void
quad_with(const char *body)
{
   const GLuint program = create_program(
      "#version 400 compatibility\n"
      "void main() { gl_Position = gl_Vertex; }\n",
      "#version 400 compatibility\n"
      "uniform sampler2D black; out vec4 color;\n",
      body);
   gl.UseProgram(program);
   quad(-0.75, -0.875, 0.5, 0.75, -0.5);
   gl.UseProgram(0);
   gl.DeleteProgram(program);
}

/* A blue one shows where samples are left out. With a depth buffer it comes
 * afterwards and is farther away. */
static void
flat_with(const char *body)
{
   quad(-0.875, -0.25, 0.875, 0.875, 0.5);
   quad_with(body);
}

static void
deep_with(const char *body)
{
   quad_with(body);
   quad(-0.875, -0.25, 0.875, 0.875, 0.5);
}

static const char plain[] =
   "void main() {\n"
   "   if ((int(gl_FragCoord.x) & 4) != 0) discard;\n"
   "   color = vec4(1, 1, 0, 1);\n"
   "}\n";
static const char branch[] =
   "void main() {\n"
   "   color = vec4(1, 1, 0, 1);\n"
   "   if (gl_FragCoord.y > 100) {\n"
   "      vec4 t = textureLod(black, gl_FragCoord.xy / 64, 0);\n"
   "      if (t.r < 0.5 && (int(gl_FragCoord.x) & 4) != 0) discard;\n"
   "      color = t + vec4(1, 0, 0, 1);\n"
   "   }\n"
   "}\n";
/* Up to 12 turns, and none at all in the lowest rows */
static const char loop[] =
   "void main() {\n"
   "   color = vec4(1, 1, 0, 1);\n"
   "   for (int i = 0; i < int(gl_FragCoord.y) / 16 - 1; ++i) {\n"
   "      vec4 t = textureLod(black, gl_FragCoord.xy / (i + 9), 0);\n"
   "      if (t.r < 0.5 && int(gl_FragCoord.x) % 16 == i) discard;\n"
   "      color.g = color.g * 0.875 + t.g;\n"
   "   }\n"
   "}\n";
static void plain_flat(void) { flat_with(plain); }
static void plain_deep(void) { deep_with(plain); }
static void branch_deep(void) { deep_with(branch); }
static void loop_flat(void) { flat_with(loop); }
static void loop_deep(void) { deep_with(loop); }

/* One draw for each half of the samples. A sample that should be gone is red. */
static void
by_sample(void)
{
   quad_with("void main() {\n"
             "   int odd = (int(gl_FragCoord.x) / 4 + gl_SampleID) & 1;\n"
             "   if (odd == 1) discard;\n"
             "   color = vec4(odd, 1 - odd, 0, 1);\n"
             "}\n");
   quad_with("void main() {\n"
             "   int odd = (int(gl_FragCoord.x) / 4 + gl_SampleID) & 1;\n"
             "   if (odd == 0) discard;\n"
             "   color = vec4(1 - odd, odd, 0, 1);\n"
             "}\n");
}

'''
a = 'static const struct {\n   const char *name;'
b = '   {"triangles, on", triangles'
assert s.count(a) == 1 and s.count(b) == 1
s = s.replace(a, f + a).replace(b, '''   {"discard", plain_flat, true},
   {"discard, depth", plain_deep, true, true},
   {"discard in a branch", branch_deep, true, true},
   {"discard per sample", by_sample, true},
   {"discard in a loop", loop_flat, true},
   {"discard in a loop, depth", loop_deep, true, true},
''' + b)
sys.stdout.write(s)
