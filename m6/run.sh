#!/bin/bash
# OpenGL in multisampled images on M6: checks mesa#4082, mesa#4083 and mesa#4093.   ./run.sh   See README.md.
cd "$(dirname "$(readlink -f "$0")")" || exit 4
o=result; rm -rf "${o:?}"; mkdir $o || exit 4
# What must not get into the results: names, home folders, network addresses, serial numbers
hide=(-E -e 's/\b([0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b/(address)/Ig' -e 's/\b[0-9]{1,3}(\.[0-9]{1,3}){3}\b/(address)/g'
   -e 's/\b([0-9a-f]{1,4}:){4,7}[0-9a-f]{1,4}\b|\b[0-9a-f]{1,4}(:[0-9a-f]{1,4})*::[0-9a-f:]*/(address)/Ig'
   -e 's/(serial[a-z _-]*[:= ] *)[^ ,;]+/\1(hidden)/Ig' -e 's,/home/[^/ ]+,(home),g')
for n in "$(uname -n)" "$(id -un)" "$(tr -d '\0' 2>/dev/null < /proc/device-tree/serial-number)"; do
   [[ ${#n} -lt 2 || $n = root ]] || hide+=(-e "s/\b$(sed 's/[^A-Za-z0-9_-]/\\&/g' <<< "$n")\b/(name)/g")
done 2>/dev/null
say() { sed "${hide[@]}" <<< "$*" | tee -a $o/RESULT.txt; }
for v in $(env | grep -oE '^(MESA_|GALLIUM_|LIBGL_|EGL_|__EGL|AGX_|ASAHI_|AURORA_|LD_LIBRARY_PATH|LD_PRELOAD)[A-Z_a-z0-9]*'); do unset "$v"; done

# Only lines that name a GPU event, since the start of this run
bad='gpu (fault|timeout|wedged|recovery)|agx.*fault|dart.*fault|firmware (crash|panic)|channel .* timed out|device wedged|no (completion-)?stamp progress|GPU work of a client failed|refused (a )?submission|deadline exceeded|kick timeout|channel error|GPU firmware [(]|GPU cores still on|fault_(info|addr)|fail-stop|ChannelError|recovery (gen|record|exceeded|phase)|watchdog gave up'
cursor=$(journalctl -q -k -b -n 1 --show-cursor --no-pager 2>/dev/null | sed -n 's/^-- cursor: //p')
events() { [[ -z $cursor ]] || journalctl -q -k -b --no-pager --no-hostname -o short-monotonic --after-cursor "$cursor" 2>/dev/null | grep -vi 'firmware crash storage' | sed 's/default/dflt/Ig' | grep -iE "$bad"; }

run() {   # driver, seconds, program...
   local k=$1 most=$2; shift 2
   env LD_LIBRARY_PATH="$PWD/$k:$PWD/lib" __EGL_VENDOR_LIBRARY_FILENAMES="$PWD/lib/egl.json" MESA_SHADER_CACHE_DISABLE=true timeout -k 5 "$most" "$@" 2>&1
}
group() {   # driver, name of the group, program, cases...: each case is a program run of its own, so a fault has a name
   local k=$1 g=$2 p=$3 c rc e; shift 3
   for c in "$@"; do
      echo "### $k, $g, $c" | tee -a $o/log.txt; sync $o/log.txt   # before the run: if the Mac hangs, this is the last line
      run $k 20 ./$p "$c" > $o/case.txt; rc=$?
      { echo "exit $rc"; sed "${hide[@]}" $o/case.txt; } >> $o/log.txt
      grep -E '^(PASS|FAIL) [24]x' $o/case.txt | sed "s/^/$k $g /" >> $o/cases.txt
      sleep 0.3; e=$(events | head -3)   # the kernel may write a little later
      [[ -z $e ]] || { say "STOPPED: a GPU event in the kernel log with the $k driver in \"$c\" ($g). Please don't repeat it."; say "$e"; stopped=2; return 1; }
      case $rc in 0|1) ;; 124|137) say "STOPPED: \"$c\" ($g) hung with the $k driver. Please don't repeat it."; stopped=2; return 1;;
      *) say "\"$c\" ($g) ended early with the $k driver (exit $rc): $(tail -1 $o/case.txt)"; for s in 2x 4x; do echo "$k $g FAIL $s $c: ended early"; done >> $o/cases.txt;; esac
   done
}
need=$(cat lib/GLIBC) have=$(getconf GNU_LIBC_VERSION | grep -oE '[0-9.]+$')
[[ $(uname -m) = aarch64 && $(printf '%s\n' "$need" "$have" | sort -V | head -1) = "$need" ]] || { say "NOT RUN: this needs a 64-bit Arm Linux with glibc $need or newer, here is $(uname -m) with glibc $have"; exit 4; }
mapfile -t off < <(run after 5 ./multisample-off list | grep -v 'glBitmap\|discard'); mapfile -t discard < <(run after 5 ./multisample-off list | grep 'glBitmap\|discard' | grep -v loop)
mapfile -t loops < <(run after 5 ./multisample-off list | grep loop)
mapfile -t prims < <(run after 5 ./multisample-primitives list | grep -v discard); mapfile -t primsd < <(run after 5 ./multisample-primitives list | grep discard)
[[ ${#off[@]} = 10 && ${#discard[@]} = 7 && ${#loops[@]} = 2 && ${#prims[@]} = 22 && ${#primsd[@]} = 3 ]] || { say "NOT RUN: the test programs don't start: $(run after 5 ./multisample-off list | tail -1)"; exit 4; }
for k in before after; do
   run $k 20 ./multisample-off "triangles, on" > $o/case.txt; id=$(grep -m1 'Mesa' $o/case.txt)
   [[ $id = *"git-$(cut -c1-10 $k/COMMIT)"* ]] || { say "NOT RUN: the $k driver didn't start: $(tail -1 $o/case.txt)"; exit 4; }
   say "$k: $id"
done
say "Linux $(uname -r), $(date -u +%F)"
[[ -n $cursor ]] || say "This user can't read the kernel log. Please look at it yourself afterwards (sudo journalctl -k -b) for GPU faults."
stopped=0
for k in before after; do   # the draws that may cause a GPU fault come last
   group $k 4082 multisample-off "${off[@]}" && group $k 4093 multisample-primitives "${prims[@]}" &&
      group $k 4083 multisample-off "${discard[@]}" && group $k 4093 multisample-primitives "${primsd[@]}" &&
      group $k 4083 multisample-off "${loops[@]}" || break
done
if ((!stopped)); then sleep 2; e=$(events | head -3); [[ -z $e ]] || { say "STOPPED: a GPU event in the kernel log after the last case. Please don't repeat it."; say "$e"; stopped=2; }; fi
rm -f $o/case.txt
grep '^after .* FAIL ' $o/cases.txt | sed 's/^after /WRONG with the changes: mesa#/' | tee -a $o/RESULT.txt
all=0
while read -r pr total what; do
   n=$(grep -c "^after $pr PASS " $o/cases.txt); [[ $n = "$total" ]] || all=1
   say "$(printf 'mesa#%s %-34s before %3d of %3d right, with the changes %3d of %3d' "$pr" "$what" "$(grep -c "^before $pr PASS " $o/cases.txt)" "$total" "$n" "$total")"
done <<'T'
4082 20 GL_MULTISAMPLE off
4083 18 discard and glBitmap
4093 102 points and lines
T
if ((stopped)); then all=$stopped; say "END: stopped early"; elif ((all)); then say "END: something is wrong with the changes"; else say "END: everything is right with the changes"; fi
exit $all
