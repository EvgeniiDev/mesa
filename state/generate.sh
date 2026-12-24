#!/bin/bash
# Writes vk-draw-state.c, a single file with its shaders in it, from vk-draw-state.in.c and draw-state.glsl.
cd "$(dirname "$0")" || exit 1
shaders=$(bash shaders.sh) || exit 1
while IFS= read -r line; do
   if [ "$line" = "@SHADERS@" ]; then
      printf '%s\n%s\n' "/* The shaders of draw-state.glsl, compiled by shaders.sh */" "$shaders"
   else
      printf '%s\n' "$line"
   fi
done < vk-draw-state.in.c > "${1:-vk-draw-state.c}"
