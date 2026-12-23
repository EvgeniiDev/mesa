#!/bin/bash
# Probe only: dump.sh NAME SHIM ICD TEST OUT   what the driver makes of a loaded wide multisample pass, on a simulated GPU
name=$1 shim=$2 icd=$3 test=$4 out=$5
[ -f "$shim" ] && [ -f "$icd" ] && [ -x "$test" ] || { echo "missing: shim=$shim icd=$icd test=$test"; exit 1; }
export VK_DRIVER_FILES=$icd VK_ICD_FILENAMES=$icd LD_PRELOAD_SHIM=$shim AURORA_PROBE_PROGRAMS=1 AURORA_PROBE_KEEP_LOADS=1 MESA_SHADER_CACHE_DISABLE=true
n=0
for chip in g16s g17p g15s; do for samples in 4 2; do for f in "rgba32f 1" "rgba16f,rgba16f 2" "rgba16f,r32f 2" "rgba8 1"; do for w in none clear; do
  t=$chip-${samples}x-${f% *}-$w; bytes=; [ "$w" = none ] && [ "$samples" = 4 ] && [ "${f% *}" != rgba8 ] && bytes=all
  mkdir -p "$out/$t"
  LD_PRELOAD=$shim ASAHI_SHIM_CHIP=$chip ASAHI_SHIM_DUMP_SUBMIT=$out/$t ASAHI_SHIM_DUMP_BYTES=$bytes timeout 60 "$test" $f $samples load $w 1 > "$out/$t/log" 2>&1
  echo "$name $t exit $? programs $(grep -c '^PROGRAM' "$out/$t/log")"; n=$((n + 1))
  for b in "$out/$t"/bytes-*; do [ -e "$b" ] || continue; [ "$(stat -c %s "$b")" -gt 67108864 ] && rm "$b"; done
  tar -C "$out" --zstd -cf "$out/$t.tar.zst" "$t" && grep -hE '^PROGRAM|device:' "$out/$t/log" | cut -c1-220 > "$out/$t.txt"; rm -r "${out:?}/${t:?}"
done; done; done; done
grep -h '^PROGRAM' "$out"/g16s-4x-rgba32f-none.txt | cut -c1-140 | head -5
echo "$n runs"; du -sh "$out"
