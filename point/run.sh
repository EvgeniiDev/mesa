#!/bin/bash
# Are points right that read gl_PointCoord?
#   ./run.sh          mesa#4108 and #4120. About a minute.
#   ./run.sh risk     Point sprites and mesa#4121. Needs its own yes on M5 and M6: a GPU fault is possible (README.txt). A few seconds.
# Brings its own Mesa in three builds: before, after, origin. Installs nothing. No root, window or sound.
# Stops by itself at the first GPU event in the kernel log and at the first program that hangs. Writes only out-point/.
# Exit: 0 right   1 a picture is wrong   2 STOPPED (please don't repeat it)   4 couldn't start
cd "$(dirname "$(readlink -f "$0")")" || exit 4
case "$#,${1-}" in 0,) mode=normal drivers="before after";; 1,risk) mode=risk drivers="after origin";; *) echo "usage: ./run.sh [risk]"; exit 4;; esac
b=out-point/$(uname -r)-$(cut -c1-8 /proc/sys/kernel/random/boot_id); o=$b/$mode
if grep -qs STOPPED "$b"/*/RESULT; then echo "POINT NOT RUN: this kit already stopped once since the Mac started ($b). Please don't repeat it."; exit 4; fi
for l in out-point/*/*/log.txt; do   # a run without an end: the Mac may have hung
   [[ ! -e $l ]] || grep -qsE 'END:|STOPPED|NOT RUN' "${l%log.txt}RESULT" || { echo "POINT NOT RUN: an earlier run didn't finish (${l%/log.txt}). Its last case: $(grep '^###' "$l" | tail -1)"
      echo "If the Mac hung there, please don't repeat it. If somebody just stopped the script, move that folder away and start again."; exit 4; }
done
mkdir -p "$o" || exit 4; rm -f "${o:?}"/{log.txt,cases.txt,RESULT}
# What must not get into the results: names, home folders, network addresses, serial numbers
hide=(-E -e 's/\b([0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b/(address)/Ig' -e 's/\b[0-9]{1,3}(\.[0-9]{1,3}){3}\b/(address)/g'
   -e 's/\b([0-9a-f]{1,4}:){4,7}[0-9a-f]{1,4}\b|\b[0-9a-f]{1,4}(:[0-9a-f]{1,4})*::[0-9a-f:]*/(address)/Ig'
   -e 's/(serial[a-z _-]*[:= ] *)[^ ,;]+/\1(hidden)/Ig' -e 's,/home/[^/ ]+,(home),g')
for n in "$(uname -n)" "$(id -un)" "$(tr -d '\0' 2>/dev/null < /proc/device-tree/serial-number)"; do
   [[ ${#n} -lt 2 || $n = root ]] || hide+=(-e "s/\b$(sed 's/[^A-Za-z0-9_-]/\\&/g' <<< "$n")\b/(name)/g")
done 2>/dev/null
say() { sed "${hide[@]}" <<< "POINT $*" | tee -a "$o/RESULT"; }
for v in $(env | grep -oE '^(MESA_|GALLIUM_|GBM_|LIBGL_|EGL_|__EGL|VK_|AGX_|HK_|BRL_|ASAHI_|AURORA_|LD_LIBRARY_PATH|LD_PRELOAD)[A-Z_a-z0-9]*'); do unset "$v"; done

# The kernel log since the start of this run: only lines that name a GPU or memory event
bad='out of memory|oom[-_ ]kill|killed process [0-9]+ .*total-vm|fail[- ]stop|gpu (fault|timeout|wedged|recovery)|agx.*fault|dart.*fault|firmware (crash|panic)|channel .* timed out|device wedged|no (completion-)?stamp progress|GPU work of a client failed|fw event tag=|refused (a )?submission|deadline exceeded|fw event ([0-9]+ w=|fault_info=|conflicting)|kick timeout site=|channel error (engine=|ack)|ContextKill of the timed|GPU firmware [(]|GPU cores still on|watchdog gave up|fault_info=|ChannelError|recovery (gen|record|exceeded|phase)'
cursor=$(journalctl -q -k -b -n 0 --show-cursor --no-pager 2>/dev/null | sed -n 's/^-- cursor: //p')
[[ -n $cursor ]] || { say "NOT RUN: this user can't read the kernel log"; exit 4; }
events() { journalctl -q -k -b --no-pager --no-hostname -o short-monotonic --after-cursor "$cursor" 2>/dev/null | grep -vi 'firmware crash storage' | sed 's/default/dflt/Ig' | grep -iE "$bad"; }

run() {   # driver, program, case
   env LD_LIBRARY_PATH="$PWD/$1:$PWD/lib" __EGL_VENDOR_LIBRARY_FILENAMES="$PWD/lib/egl.json" VK_DRIVER_FILES="$PWD/$1/icd.json" MESA_SHADER_CACHE_DISABLE=true timeout -k 5 20 "./$2" "$3" 2>&1
}
group() {   # driver, name of the group, program, cases...: each case is a program run of its own, so a fault has a name
   local k=$1 g=$2 p=$3 c rc e; shift 3
   for c in "$@"; do
      echo "### $k, $g, $c" | tee -a "$o/log.txt"; sync "$o/log.txt"   # before the run: if the Mac hangs, this is the last line
      run "$k" "$p" "$c" > "$o/case.txt"; rc=$?
      { echo "exit $rc"; sed "${hide[@]}" "$o/case.txt"; } >> "$o/log.txt"
      sleep 0.3; e=$(events | head -3)   # the kernel may write a little later
      [[ -z $e ]] || { say "STOPPED: a GPU event in the kernel log with $k in \"$c\" ($g). Please don't repeat it."; say "$e"; exit 2; }
      case $rc in
      0) echo "$k|$g|right" >> "$o/cases.txt";;
      124|137) say "STOPPED: \"$c\" ($g) hung with $k. Please don't repeat it."; exit 2;;
      1) if grep -q '^FAIL.*, upside down$' "$o/case.txt"; then echo "$k|$g|upside down" >> "$o/cases.txt"; continue; fi;&
      *) echo "$k|$g|wrong" >> "$o/cases.txt"; say "$k WRONG: $g, $c: $(grep -E '^FAIL' "$o/case.txt" | grep -oE '[0-9]+ pixels wrong.*' || echo "exit $rc, $(tail -1 "$o/case.txt")")";;
      esac
   done
}
for k in $drivers; do
   id=$(run $k gl list | head -1)   # draws nothing
   [[ $id = *"git-$(cut -c1-10 $k/COMMIT)"* ]] || { say "NOT RUN: $k isn't the Mesa of this kit: $id"; exit 4; }
   say "$k: $id"
done
k=${drivers##* }   # the last one
new='GL_COORD_REPLACE' low='lower left origin$'
mapfile -t all < <(run $k gl list | grep -v '^OpenGL:'); pick() { printf '%s\n' "${all[@]}" | grep "$@"; }
mapfile -t vk < <(run $k vk list | grep -v '^Vulkan:')
mapfile -t lower < <(pick "$low" | grep -v $new); mapfile -t lowernew < <(pick "$low" | grep $new)
mapfile -t upper < <(pick -v "$low" | grep -v $new); mapfile -t uppernew < <(pick -v "$low" | grep $new)
[[ ${#vk[@]},${#lower[@]},${#lowernew[@]},${#upper[@]},${#uppernew[@]} = 8,8,3,8,3 ]] || { say "NOT RUN: the programs don't start: $(run $k vk list | tail -1)"; exit 4; }
dev=$(run $k vk list | head -1); say "$(uname -r) | $dev | $(date -u +%FT%TZ)"
n() { grep -cxF "$1" "$o/cases.txt"; }
row() {   # group, number of cases, drivers...
   local g=$1 m=$2 k u s=; shift 2
   for k in "$@"; do s+=", $k $(n "$k|$g|right") of $m"; u=$(n "$k|$g|upside down"); [[ $u = 0 ]] || s+=" ($u upside down)"; done
   say "$(printf '%-37s' "$g") right:${s#,}"
}
if [[ $mode = normal ]]; then
   for k in before after; do group $k Vulkan vk "${vk[@]}"; group $k "OpenGL, lower left origin" gl "${lower[@]}"; done
   for k in before after; do group $k "OpenGL, default origin" gl "${upper[@]}"; done
else
   # New on M5: a point coordinate with 3 or 4 components
   group after "OpenGL sprites, lower left origin" gl "${lowernew[@]}"
   # New on M5 and M6: the object type 2. Only the driver "origin" can write it there.
   group origin "OpenGL, default origin" gl "${upper[@]}"; group origin "OpenGL sprites, default origin" gl "${uppernew[@]}"
fi
sleep 2; e=$(events | head -3); [[ -z $e ]] || { say "STOPPED: a GPU event in the kernel log after the last case. Please don't repeat it."; say "$e"; exit 2; }
rm -f "$o/case.txt"
wrong() { say "END: a picture of \"$1\" is $2"; exit 1; }
if [[ $mode = normal ]]; then
   row Vulkan 8 before after; row "OpenGL, lower left origin" 8 before after; row "OpenGL, default origin" 8 before after
   say "LEFT OUT: point sprites and mesa#4121. They need their own yes on M5 and M6 (README.txt)"
   ! grep -q '^after|.*|wrong$' "$o/cases.txt" || wrong after WRONG
   ! grep -q '^after|.*lower left.*|upside down$' "$o/cases.txt" || wrong after "upside down"
   if grep -q '^after|.*|upside down$' "$o/cases.txt"; then
      [[ $dev =~ \(G(17[GSCD]|18) ]] || wrong after "upside down"
      say "END: \"after\" is right. Only the default origin is upside down, as expected here (mesa#4109)"; exit 0
   fi
else
   row "OpenGL sprites, lower left origin" 3 after; row "OpenGL, default origin" 8 origin; row "OpenGL sprites, default origin" 3 origin
   for k in after origin; do ! grep -q "^$k|.*|wrong$" "$o/cases.txt" || wrong $k WRONG; ! grep -q "^$k|.*|upside down$" "$o/cases.txt" || wrong $k "upside down"; done
fi
say "END: all pictures are right"
