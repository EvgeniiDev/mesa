#!/bin/bash
# Prints the shaders of draw-state.glsl as C arrays.
cd "$(dirname "$0")" || exit 1
d=$(mktemp -d); trap 'rm -r "${d:?}"' EXIT
# one NAME STAGE DEFINES...
one() {
   local name=$1 stage=$2; shift 2
   glslangValidator -V -g0 --target-env vulkan1.1 -S "$stage" "${@/#/-D}" -o "$d/$name.spv" draw-state.glsl >&2 &&
      spirv-val --target-env vulkan1.1 "$d/$name.spv" && echo "static const uint32_t $name[] = {" &&
      od -An -v -tx4 -w32 "$d/$name.spv" | sed 's/ \([0-9a-f]*\)/0x\1,/g; s/^/   /' && echo "};"
}
one vert vert VERT=1 && one vert_size vert VERT_SIZE=1 && one to_lines geom TO_LINES=1 && one to_points geom TO_POINTS=1 &&
   one tesc tesc TESC=1 && one tese_triangles tese TESE=triangles && one tese_isolines tese TESE=isolines ISOLINES=1 &&
   one tese_points tese TESE=triangles,point_mode && one frag frag FRAG=1
