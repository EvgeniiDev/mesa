# Trial: on M6, let points into multisampled images under the conditions that lines have.
import sys
p = sys.argv[1]
s = open(p).read()
a = "batch->reduced_prim == MESA_PRIM_LINES || per_pixel_points) &&"
assert s.count(a) == 1
s = s.replace(a, "batch->reduced_prim == MESA_PRIM_LINES ||\n           batch->reduced_prim == MESA_PRIM_POINTS || per_pixel_points) &&")
open(p, "w").write(s)
