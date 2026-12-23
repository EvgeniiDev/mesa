# Lets a test program of mesa#4082 or mesa#4093 draw a single case: ./program list, ./program "name of a case". stdin to stdout.
import sys
s = sys.stdin.read()
def sub(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)
sub('int\nmain(void)\n{\n', '''int
main(int argc, char **argv)
{
   if (argc > 1 && !strcmp(argv[1], "list")) {
      for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
         puts(cases[i].name);
      return 0;
   }
''')
skip = '         if (argc > 1 && strcmp(argv[1], cases[i].name))\n            continue;\n'
if 'NUM_CASES' in s:
    sub('         if (!programs.cases[i]) {\n', skip + '         if (!programs.cases[i]) {\n')
    # A case of its own compiles only its own shader.
    sub('      if (multiply && !advanced)\n', '      if ((multiply && !advanced) || (argc > 1 && strcmp(argv[1], cases[i].name)))\n')
else:
    sub('         failed += !test(i, samples, fetch);\n', skip + '         failed += !test(i, samples, fetch);\n')
sys.stdout.write(s)
