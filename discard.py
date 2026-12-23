# Adds a case with a plain GLSL discard to aurora_gl_multisample_off.c (stdin to stdout).
import sys
s = sys.stdin.read()
f = r'''static void
discard_with(const char *shader)
{
   const char *sources[] = {
      "#version 150 compatibility\n"
      "void main() { gl_Position = gl_Vertex; }\n",
      shader,
   };
   GLuint program = gl.CreateProgram();
   for (unsigned i = 0; i < 2; ++i) {
      GLuint s = gl.CreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
      gl.ShaderSource(s, 1, &sources[i], NULL);
      gl.CompileShader(s);
      gl.AttachShader(program, s);
   }
   gl.LinkProgram(program);
   gl.UseProgram(program);
   triangles();
   gl.UseProgram(0);
}

static void
discards(void)
{
   discard_with("#version 150 compatibility\n"
                "out vec4 color;\n"
                "void main() {\n"
                "   if ((int(gl_FragCoord.x) & 4) != 0) discard;\n"
                "   color = vec4(1, 1, 0, 1);\n"
                "}\n");
}

static void
branch_discards(void)
{
   discard_with("#version 400 compatibility\n"
                "uniform sampler2D image;\n"
                "out vec4 color;\n"
                "void main() {\n"
                "   color = vec4(1, 1, 0, 1);\n"
                "   if (gl_FragCoord.y > 100) {\n"
                "      vec4 t = textureLod(image, gl_FragCoord.xy / 64, 0);\n"
                "      if (t.r < 0.5 && (int(gl_FragCoord.x) & 4) != 0) discard;\n"
                "      color = t + vec4(1, 0, 0, 1);\n"
                "   }\n"
                "}\n");
}

static void
sample_discards(void)
{
   discard_with("#version 400 compatibility\n"
                "out vec4 color;\n"
                "void main() {\n"
                "   if ((((int(gl_FragCoord.x) >> 2) + gl_SampleID) & 1) != 0) discard;\n"
                "   color = vec4(1, 1, 0, 1);\n"
                "}\n");
}

'''
a = 'static const struct {\n   const char *name;'
b = '   {"triangles, on", triangles'
assert s.count(a) == 1 and s.count(b) == 1
s = s.replace(a, f + a).replace(b, '   {"discard, depth", discards, true, true},\n   {"discard, no depth", discards, true},\n   {"discard in a branch", branch_discards, true, true},\n   {"discard per sample", sample_discards, true},\n' + b)
sys.stdout.write(s)
