# Spoils aurora_gl_multisample_off.c on purpose, to see what the test notices.   spoil.py WHAT < in > out
# Only the picture with several samples is changed: the lines start later, are moved, or are drawn with multisampling on.
import sys
what, s = sys.argv[1], sys.stdin.read()
def one(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
one('''static void
lines(void)
{
   gl.Begin(GL_LINES);
   for (unsigned i = 0; i < 12; ++i) {
      vertex(1, 1, 0, -0.9 + 0.15 * i, -0.87, 0);
      vertex(0, 1, 1, 0.83 - 0.11 * i, 0.91, 0);
   }
''', '''static float cut, aside;
static unsigned leave_out;
static void
lines(void)
{
   gl.Begin(GL_LINES);
   for (unsigned i = 0; i < 12 - leave_out; ++i) {
      const float x0 = -0.9 + 0.15 * i, x1 = 0.83 - 0.11 * i, t = cut / 227.84;
      vertex(1 - t, 1, t, x0 + t * (x1 - x0) + aside / 128, -0.87 + t * 1.78, 0);
      vertex(0, 1, 1, x1 + aside / 128, 0.91, 0);
   }
''')
one('''   num_ends = 0;
   cases[i].draw();
''', {'nothing': '''   num_ends = 0;
   cases[i].draw();
''', 'cut': '''   num_ends = 0;
   cut = image->samples ? %s : 0;
   cases[i].draw();
''' % (sys.argv[2] if what == 'cut' else 0), 'aside': '''   num_ends = 0;
   aside = image->samples ? 1 : 0;
   cases[i].draw();
''', 'missing': '''   num_ends = 0;
   leave_out = image->samples ? 1 : 0;
   cases[i].draw();
''', 'on': '''   num_ends = 0;
   gl.Enable(GL_MULTISAMPLE);
   cases[i].draw();
''', 'width': '''   num_ends = 0;
   if (image->samples && cases[i].draw == wide_lines) { gl.LineWidth(3); lines(); gl.LineWidth(1); }
   else cases[i].draw();
'''}[what])
sys.stdout.write(s)
