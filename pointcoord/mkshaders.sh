#!/bin/bash
# name, qualifier, color, which channels count -> shaders.h
: > shaders.h; list=''; n=0
while IFS='|' read -r name q body need; do
   v=(); [[ $q = none ]] || v=("-DQ=$q"); vq="-DQ=$q"; [[ $q = none ]] && vq=-DQ=
   glslangValidator -V --quiet "$vq" --vn "vs$n" -o v.h p.vert && glslangValidator -V --quiet "${v[@]}" "-DBODY=$body" --vn "fs$n" -o f.h p.frag || exit 1
   cat v.h f.h >> shaders.h; list+="   {\"$name\", vs$n, sizeof(vs$n), fs$n, sizeof(fs$n), $need},"$'\n'; n=$((n + 1))
done <<'T'
gl_PointCoord alone|none|vec4(gl_PointCoord, 0, 1)|3
gl_PointCoord and an input||vec4(gl_PointCoord, c.b, 1)|7
gl_PointCoord and a flat input|flat|vec4(gl_PointCoord, c.b, 1)|7
gl_PointCoord and a noperspective input|noperspective|vec4(gl_PointCoord, c.b, 1)|7
gl_PointCoord, an input and gl_FragCoord.z||vec4(gl_PointCoord, c.b + gl_FragCoord.z - 0.5, 1)|7
gl_PointCoord.y alone|none|vec4(0, gl_PointCoord.y, 0, 1)|2
gl_PointCoord.y and an input||vec4(0, gl_PointCoord.y, c.b, 1)|6
an input alone||vec4(0, 0, c.b, 1)|4
T
printf 'static const struct { const char *name; const uint32_t *vs; size_t vsize; const uint32_t *fs; size_t fsize; int need; } cases[] = {\n%s};\n' "$list" >> shaders.h; rm -f v.h f.h
