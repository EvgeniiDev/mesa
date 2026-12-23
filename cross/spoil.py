# Imitates hardware that decides once per pixel what a triangle covers, but gives each sample its own depth, in the crossing cases
# of aurora_gl_multisample_off.c. OpenGL allows that, so they must still pass.   spoil.py < in > out
import sys
s = sys.stdin.read()
def one(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
one('''/* Two triangles in the same place, but sloped the other way around */
static void
cross(void)
{
''', '''static bool many;
static void
cross_samples(void)
{
   for (unsigned i = 0; i < 2; ++i) {
      const float slope = i ? -1 : 1;
      char body[4096];
      snprintf(body, sizeof(body),
               "const vec3 a = vec3(-0.83, -0.71, %f), b = vec3(0.79, -0.43, %f), c = vec3(-0.17, 0.87, %f);\\n"
               "out vec4 result;\\n"
               "float side(vec2 p, vec2 q, vec2 r) { return (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x); }\\n"
               "void main() {\\n"
               "   vec2 pixel = (floor(gl_FragCoord.xy) + 0.5) / 128.0 - 1.0;\\n"
               "   vec2 at = (floor(gl_FragCoord.xy) + gl_SamplePosition) / 128.0 - 1.0;\\n"
               "   if (side(a.xy, b.xy, pixel) < 0 || side(b.xy, c.xy, pixel) < 0 || side(c.xy, a.xy, pixel) < 0)\\n"
               "      discard;\\n"
               "   vec3 w = vec3(side(b.xy, c.xy, at), side(c.xy, a.xy, at), side(a.xy, b.xy, at)) / side(a.xy, b.xy, c.xy);\\n"
               "   gl_FragDepth = 0.5 + 0.5 * dot(w, vec3(a.z, b.z, c.z));\\n"
               "   result = vec4(%d, 0.5, %d, 1);\\n"
               "}\\n", -0.61 * slope, 0.67 * slope, 0.23 * slope, i ? 0 : 1, i ? 1 : 0);
      const GLuint program = create_program(
         "#version 150 compatibility\\nvoid main() { gl_Position = gl_Vertex; }\\n",
         "#version 150 compatibility\\n#extension GL_ARB_sample_shading : require\\n", body);
      gl.StencilFunc(GL_ALWAYS, 1 + i, 0xff);
      gl.UseProgram(program);
      gl.Enable(GL_MULTISAMPLE);
      gl.Begin(GL_TRIANGLES);
      gl.Vertex3f(-1, -1, 0);
      gl.Vertex3f(3, -1, 0);
      gl.Vertex3f(-1, 3, 0);
      gl.End();
      gl.Disable(GL_MULTISAMPLE);
      gl.UseProgram(0);
      gl.DeleteProgram(program);
   }
}

/* Two triangles in the same place, but sloped the other way around */
static void
cross(void)
{
   GLint used;
   gl.GetIntegerv(GL_CURRENT_PROGRAM, &used);
   if (many && !used) {
      cross_samples();
      return;
   }
''')
one('''   num_ends = 0;
   cases[i].draw();
''', '''   num_ends = 0;
   many = image->samples;
   cases[i].draw();
''')
sys.stdout.write(s)
