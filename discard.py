# Adds a case with a plain GLSL discard to aurora_gl_multisample_off.c (stdin to stdout).
import sys
s = sys.stdin.read()
f = r'''static void
discards(void)
{
   static const char *sources[] = {
      "#version 150 compatibility\n"
      "void main() { gl_Position = gl_Vertex; }\n",
      "#version 150 compatibility\n"
      "out vec4 color;\n"
      "void main() {\n"
      "   if ((int(gl_FragCoord.x) & 4) != 0) discard;\n"
      "   color = vec4(1, 1, 0, 1);\n"
      "}\n",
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

'''
a = 'static const struct {\n   const char *name;'
b = '   {"triangles, on", triangles'
assert s.count(a) == 1 and s.count(b) == 1
s = s.replace(a, f + a).replace(b, '   {"GLSL discard, off", discards, false, true},\n' + b)
sys.stdout.write(s)
