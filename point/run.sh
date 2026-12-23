#!/bin/bash
# Are points right that read gl_PointCoord (mesa#4106, #4107, #4109)? ./run.sh
# Brings its own Mesa in two builds, before and after (README.txt). Installs nothing. No root, window or sound. About a minute.
# Stops by itself at the first GPU event in the kernel log and at the first program that hangs. Writes only out-point/.
# Exit: 0 all pictures of "after" are right   1 one is wrong   2 STOPPED (please don't repeat it)   4 couldn't start
cd "$(dirname "$(readlink -f "$0")")" || exit 4
o=out-point/$(uname -r)-$(cut -c1-8 /proc/sys/kernel/random/boot_id); mkdir -p "$o" || exit 4; rm -f "${o:?}"/{log.txt,cases.txt,RESULT}
say() { echo "POINT $*" | tee -a "$o/RESULT"; }
for v in $(env | grep -oE '^(MESA_|GALLIUM_|GBM_|LIBGL_|EGL_|__EGL|VK_|AGX_|HK_|BRL_|ASAHI_|AURORA_|LD_LIBRARY_PATH|LD_PRELOAD)[A-Z_a-z0-9]*'); do unset "$v"; done

# The kernel log since the start of this run: only lines that name a GPU or memory event
bad='out of memory|oom[-_ ]kill|killed process [0-9]+ .*total-vm|fail[- ]stop|gpu (fault|timeout|wedged|recovery)|agx.*fault|dart.*fault|firmware (crash|panic)|channel .* timed out|device wedged|no (completion-)?stamp progress|GPU work of a client failed|fw event tag=|refused (a )?submission|deadline exceeded|fw event ([0-9]+ w=|fault_info=|conflicting)|kick timeout site=|channel error (engine=|ack)|ContextKill of the timed|GPU firmware [(]|GPU cores still on|watchdog gave up|fault_info=|ChannelError|recovery (gen|record|exceeded|phase)'
cursor=$(journalctl -q -k -b -n 0 --show-cursor --no-pager 2>/dev/null | sed -n 's/^-- cursor: //p')
[[ -n $cursor ]] || { say "NOT RUN: this user can't read the kernel log"; exit 4; }
events() { journalctl -q -k -b --no-pager -o short-monotonic --after-cursor "$cursor" 2>/dev/null | grep -vi 'firmware crash storage' | sed 's/default/dflt/Ig' | grep -iE "$bad"; }

run() {   # driver, program, case
   env LD_LIBRARY_PATH="$PWD/$1:$PWD/lib" __EGL_VENDOR_LIBRARY_FILENAMES="$PWD/lib/egl.json" VK_DRIVER_FILES="$PWD/$1/icd.json" MESA_SHADER_CACHE_DISABLE=true timeout -k 5 20 "./$2" "$3" 2>&1
}
group() {   # driver, name of the group, program, cases...: each case is a program run of its own, so a fault has a name
   local k=$1 g=$2 p=$3 c rc e; shift 3
   for c in "$@"; do
      echo "### $k, $g, $c" | tee -a "$o/log.txt"; sync "$o/log.txt"   # before the run: if the Mac hangs, this is the last line
      run "$k" "$p" "$c" > "$o/case.txt"; rc=$?
      { echo "exit $rc"; cat "$o/case.txt"; } >> "$o/log.txt"
      sleep 0.3; e=$(events | head -3)   # the kernel may write a little later
      [[ -z $e ]] || { say "STOPPED: a GPU event in the kernel log with $k in \"$c\" ($g). Please don't repeat it."; say "$e"; exit 2; }
      case $rc in
      0) echo "$k|$g|right" >> "$o/cases.txt";;
      124|137) say "STOPPED: \"$c\" ($g) hung with $k. Please don't repeat it."; exit 2;;
      *) echo "$k|$g|wrong" >> "$o/cases.txt"; say "$k WRONG: $g, $c: $(grep -E '^FAIL' "$o/case.txt" | grep -oE '[0-9]+ pixels wrong.*' || echo "exit $rc, $(tail -1 "$o/case.txt")")";;
      esac
   done
}
for k in before after; do
   id=$(run $k gl "an input alone, lower left origin" | head -1)
   [[ $id = *"git-$(cut -c1-10 $k/COMMIT)"* ]] || { say "NOT RUN: $k isn't the Mesa of this kit: $id"; exit 4; }
   say "$k: $id"
done
mapfile -t vk < <(run after vk list | grep -v '^Vulkan:'); mapfile -t lower < <(run after gl list | grep 'lower left origin$'); mapfile -t upper < <(run after gl list | grep -v '^OpenGL:\|lower left origin$')
[[ ${#vk[@]} = 8 && ${#lower[@]} = 11 && ${#upper[@]} = 11 ]] || { say "NOT RUN: the programs don't start: $(run after vk list | tail -1)"; exit 4; }
say "$(uname -r) | $(run after vk list | head -1) | $(date -u +%FT%TZ)"
# The default origin comes last: "after" then uses a value in the draw record that no M5 or M6 has seen.
for k in before after; do group $k Vulkan vk "${vk[@]}"; group $k "OpenGL, lower left origin" gl "${lower[@]}"; done
for k in before after; do group $k "OpenGL, default origin" gl "${upper[@]}"; done
sleep 2; e=$(events | head -3); [[ -z $e ]] || { say "STOPPED: a GPU event in the kernel log after the last case. Please don't repeat it."; say "$e"; exit 2; }
rm -f "$o/case.txt"; n() { grep -cxF "$1" "$o/cases.txt"; }
while IFS='|' read -r g t; do say "$(printf '%-26s before %2d of %2d right, after %2d of %2d' "$g" "$(n "before|$g|right")" "$t" "$(n "after|$g|right")" "$t")"; done <<'T'
Vulkan|8
OpenGL, lower left origin|11
OpenGL, default origin|11
T
if grep -q '^after|.*|wrong$' "$o/cases.txt"; then say "END: a picture of \"after\" is WRONG"; exit 1; fi
say "END: all pictures of \"after\" are right"
