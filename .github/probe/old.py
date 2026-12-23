# Probe only: October's driver (0acd8afe2b4) with 4x reloads kept in the tile, as its message describes, and with the dump.
import re
p = 'src/asahi/lib/agx_bg_eot.c'; s = open(p).read(); d = open('/tmp/probe/dump.inc').read().replace('PROBE_BINARY', 'bin.binary').replace('PROBE_BIN ', 'bin.info.')
mark = '\n   res->info = bin.info;\n'; assert s.count(mark) == 1
s = s.replace('\n      ralloc_free(shader);\n      ralloc_free(res);\n      return NULL;\n   }\n', '\n      ralloc_free(shader);\n      ralloc_free(res);\n      return NULL;\n   }\n' + d, 1)
assert 'AURORA_PROBE_PROGRAMS' in s; open(p, 'w').write(s)
p = 'src/asahi/lib/agx_chip.h'; s = open(p).read(); a = 'if (chip == AGX_CHIP_G17P && chip_id == 0x6040 && samples == 2)'; assert s.count(a) == 1
open(p, 'w').write(s.replace(a, 'if (samples > 1)'))
