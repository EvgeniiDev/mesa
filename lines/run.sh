#!/bin/bash
# OpenGL lines, wireframes and sample masks: checks mesa#4082, mesa#4132, mesa#4142 (Vulkan) and mesa#4101 on M1 to M6, and what a switch of GL_MULTISAMPLE costs.
#   ./run.sh   See README.md.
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
for v in $(env | grep -oE '^(MESA_|GALLIUM_|GBM_|LIBGL_|EGL_|__EGL|VK_|AGX_|HK_|BRL_|ASAHI_|AURORA_|LD_LIBRARY_PATH|LD_PRELOAD)[A-Z_a-z0-9]*'); do unset "$v"; done

# Only lines that name a GPU event, since the start of this run
bad='gpu (fault|timeout|wedged|recovery)|agx.*fault|dart.*fault|firmware (crash|panic)|channel .* timed out|device wedged|no (completion-)?stamp progress|GPU work of a client failed|refused (a )?submission|deadline exceeded|kick timeout|channel error|GPU firmware [(]|GPU cores still on|fault_(info|addr)|fail-stop|ChannelError|recovery (gen|record|exceeded|phase)|watchdog gave up'
cursor=$(journalctl -q -k -b -n 1 --show-cursor --no-pager 2>/dev/null | sed -n 's/^-- cursor: //p')
events() { [[ -z $cursor ]] || journalctl -q -k -b --no-pager --no-hostname -o short-monotonic --after-cursor "$cursor" 2>/dev/null | grep -vi 'firmware crash storage' | sed 's/default/dflt/Ig' | grep -iE "$bad"; }

run() {   # driver, seconds, program...
   local k=$1 most=$2; shift 2
   env LD_LIBRARY_PATH="$PWD/$k:$PWD/lib" GBM_BACKENDS_PATH="$PWD/$k" __EGL_VENDOR_LIBRARY_FILENAMES="$PWD/lib/egl.json" VK_DRIVER_FILES="$PWD/$k/icd.json" VK_LOADER_LAYERS_DISABLE='~implicit~' MESA_SHADER_CACHE_DISABLE=true timeout -k 5 "$most" "$@" 2>&1
}
try() {   # driver, title, seconds, program...: output in case.txt, exit status in rc. Fails if the Mac should not go on
   local k=$1 title=$2 most=$3 e; shift 3
   echo "### $k, $title" | tee -a $o/log.txt; sync $o/log.txt   # before the run: if the Mac hangs, this is the last line
   run "$k" "$most" "$@" > $o/case.txt; rc=$?
   { echo "exit $rc"; sed "${hide[@]}" $o/case.txt; } >> $o/log.txt
   sleep 0.3; e=$(events | head -3)   # the kernel may write a little later
   [[ -z $e ]] || { say "STOPPED: a GPU event in the kernel log in \"$title\" ($k). Please don't repeat it."; say "$e"; stopped=2; return 1; }
   ! failed || { say "STOPPED: \"$title\" ($k) $how. Please don't repeat it."; stopped=2; return 1; }
}
failed() {   # Did the last program end in a way after which nothing more may be drawn? Exit 0 and 1 are results, 77 is "this driver can't do that", 127 is a missing library
   how=''
   case $rc in
      0|1|77|127) ! grep -qE "$lost" $o/case.txt || how="lost the GPU: $(grep -m1 -E "$lost" $o/case.txt)";;
      124|137) how="hung";;
      *) how="ended with an error (exit $rc): $(grep -m1 -E "^LOST|^vk[A-Z].*: -[0-9]+$|$lost" $o/case.txt || tail -1 $o/case.txt)";;
   esac
   [[ -n $how ]]
}
lost='SUBMIT.* failed|batch failed after submission|the kernel refused|no kernel queue|quarantining|wait failed|DEVICE_LOST|GPU abort'   # what the drivers say then
group() {   # driver, pull request, program, cases...: each case is a program run of its own, so a fault has a name
   local k=$1 g=$2 p=$3 c dir=(); shift 3
   [[ $k != after ]] || dir=("$o/pictures")   # wrong pictures of the new driver are kept
   for c in "$@"; do
      try "$k" "$g, $c" 20 ./$p "$c" "${dir[@]}" || return 1
      grep -E '^(PASS|FAIL) [124]x' $o/case.txt | sed "s/^/$k $g /" >> $o/cases.txt
      ((rc <= 1)) || say "\"$c\" (mesa#$g, $k) was not tested (exit $rc): $(tail -1 $o/case.txt)"
   done
}
masks() {   # mesa#4101 alone: is every picture the same as without it?
   local k
   for k in before uniform; do
      try $k "4101, all pictures" 30 ./sample-mask-in || return 1
      grep -E '^[124]x, ' $o/case.txt > $o/masks-$k.txt; masks_end[$k]="$(tail -1 $o/case.txt)"
      ((rc <= 1)) || { say "\"sample-mask-in\" (mesa#4101, $k) was not tested (exit $rc): $(tail -1 $o/case.txt)"; return 0; }
   done
   ! cmp -s $o/masks-before.txt $o/masks-uniform.txt || return 0
   mkdir $o/pictures/{before,uniform}
   try uniform "4101, save what differs" 30 ./sample-mask-in $o/masks-before.txt $o/pictures/uniform && try before "4101, save what differs" 30 ./sample-mask-in $o/masks-uniform.txt $o/pictures/before
}
vulkan() {   # the last program must have used the Vulkan driver of this kit
   local id; id=$(grep -m1 '^Vulkan: ' $o/case.txt); say "$1: $id"
   [[ $id = *"git-$(cut -c1-10 "$1/COMMIT")"* ]] || { say "The results for mesa#4142 don't count: the Vulkan driver \"$1\" didn't start"; vulkan_ok=0; }
}
vulkan_ok=1
declare -A masks_end
need=$(cat lib/GLIBC) have=$(getconf GNU_LIBC_VERSION | grep -oE '[0-9.]+$')
[[ $(uname -m) = aarch64 && $(printf '%s\n' "$need" "$have" | sort -V | head -1) = "$need" ]] || { say "NOT RUN: this needs a 64-bit Arm Linux with glibc $need or newer, here is $(uname -m) with glibc $have"; exit 4; }
NODE=''; for d in /dev/dri/renderD*; do [[ $(readlink /sys/class/drm/"${d##*/}"/device/driver) =~ (aurora|asahi|agx) ]] && NODE=$d; done; export NODE=${NODE:-/dev/dri/renderD128}
mkdir $o/pictures $o/times; touch $o/cases.txt
mapfile -t off < <(./multisample-off list); mapfile -t fill < <(./polygon-mode list)   # needs no driver
mapfile -t wide < <(LD_LIBRARY_PATH=$PWD/lib ./wide-edges list)
[[ ${#off[@]} = 21 && ${#fill[@]} = 17 && ${#wide[@]} = 6 ]] || { say "NOT RUN: the test programs don't start (${#off[@]}, ${#fill[@]} and ${#wide[@]} cases): $(./multisample-off list 2>&1 | tail -1)"; exit 4; }
for k in after moved uniform before; do
   run $k 20 ./multisample-off "triangles, on" > $o/case.txt; rc=$?; sleep 0.3; e=$(events | head -3)
   { echo "### $k, first draw"; echo "exit $rc"; sed "${hide[@]}" $o/case.txt; } >> $o/log.txt
   id=$(grep -m1 'Mesa' $o/case.txt)   # GL_RENDERER and GL_VERSION, which ends with the commit of the build
   [[ -z $e ]] || { say "STOPPED: the first draw (\"triangles, on\", $k) made a GPU event. Please don't repeat it."; say "$e"; exit 2; }
   if failed && { [[ -n $id ]] || ((rc != 2)); }; then say "STOPPED: the first draw (\"triangles, on\", $k) $how. Please don't repeat it."; exit 2; fi   # exit 2 without that line: no context, nothing drawn
   [[ $id = *"git-$(cut -c1-10 $k/COMMIT)"* ]] || { say "NOT RUN: the driver \"$k\" didn't start: $(tail -1 $o/case.txt)"; exit 4; }
   say "$k: $id"
done
say "Linux $(uname -r), $(date -u +%F), load $(cut -d' ' -f1-3 /proc/loadavg)"
[[ -n $cursor ]] || say "This user can't read the kernel log. Please look at it yourself afterwards (sudo journalctl -k -b) for GPU faults."
stopped=0
times() {   # three rounds, the drivers in turns, so a change of the clock hits all of them. A driver that refuses draws would fill the log.
   local i k what f skip=''
   for i in 1 2 3; do for k in before moved after; do for what in "glmsswitch 0.4" "glmspaint image 0.4" "glmspaint window 0.4"; do
      [[ $skip != *"$what;"* ]] || continue
      f=$o/times/$k-$i-${what//[ .]/_}.txt
      MESA_LOG=null try $k "times, $what" 60 ./$what || return 1
      sed "${hide[@]}" $o/case.txt > "$f"
      if ((rc == 1)); then grep '^FAIL ' "$f" | sed "s/^/$k times /" >> $o/cases.txt
      elif ((rc)); then say "no times of \"$what\": not tested with $k (exit $rc): $(tail -1 "$f")"; skip+="$what;"; rm -f $o/times/*-"${what//[ .]/_}".txt; fi
   done; done; done
}
group after 4082 multisample-off "${off[@]}" && group after 4132 polygon-mode "${fill[@]}" && group after 4142 wide-edges "${wide[@]}" && vulkan after && group moved 4082 multisample-off "${off[@]}" &&
   group before 4082 multisample-off "${off[@]}" && group before 4132 polygon-mode "${fill[@]}" && group before 4142 wide-edges "${wide[@]}" && vulkan before && masks && times
if ((!stopped)); then sleep 2; e=$(events | head -3); [[ -z $e ]] || { say "STOPPED: a GPU event in the kernel log after the last case. Please don't repeat it."; say "$e"; stopped=2; }; fi
rm -f $o/case.txt; rmdir $o/pictures/* $o/pictures $o/times 2>/dev/null
grep -E '^after ([0-9]*|times) FAIL ' $o/cases.txt | sed -e 's/^after times /WRONG: times: /' -e 's/^after /WRONG: mesa#/' | tee -a $o/RESULT.txt
all=0 missing=0
tested() { grep -cE "^$1 $2 (PASS|FAIL) " $o/cases.txt; }   # driver, pull request
for n in "after 4082 42" "moved 4082 42" "before 4082 42" "after 4132 51" "before 4132 51" "after 4142 12" "before 4142 12"; do
   read -r k g n <<< "$n"; [[ $(tested $k $g) = "$n" ]] || { missing=1; say "mesa#$g with \"$k\": only $(tested $k $g) of $n pictures were tested"; }
done
[[ $vulkan_ok = 1 ]] || missing=1
[[ $(find $o/times -type f 2>/dev/null | wc -l) = 27 ]] || { missing=1; say "The times are not complete"; }
right() { grep -c "^$1 $2 PASS " $o/cases.txt; }   # driver, pull request
! grep -qE '^after ([0-9]+|times) FAIL ' $o/cases.txt || all=1
say "$(printf 'mesa#4082 GL_MULTISAMPLE off   right of 42: before %2d, moved %2d, after %2d' "$(right before 4082)" "$(right moved 4082)" "$(right after 4082)")"
say "$(printf 'mesa#4132 edges and corners    right of 51: before %2d,           after %2d' "$(right before 4132)" "$(right after 4132)")"
say "$(printf 'mesa#4142 wide edges, Vulkan   right of 12: before %2d,           after %2d' "$(right before 4142)" "$(right after 4142)")"
if [[ -s $o/masks-before.txt && -s $o/masks-uniform.txt ]]; then
   n=$(wc -l < $o/masks-before.txt) same=$(grep -cxFf $o/masks-before.txt $o/masks-uniform.txt); [[ $n = "$(wc -l < $o/masks-uniform.txt)" && $n = "$same" ]] || all=1
   say "$(printf 'mesa#4101 gl_SampleMaskIn     same as before: %d of %d pictures.  Checks: before %s; with it %s' "$same" "$n" "${masks_end[before]}" "${masks_end[uniform]}")"
   [[ ${masks_end[before]} = PASS* && ${masks_end[uniform]} = PASS* ]] || all=1
else missing=1; say "mesa#4101 gl_SampleMaskIn     not compared"; fi
# The middle of the three times of each line
[[ ! -d $o/times ]] || awk '/ switches +[0-9.]+ ms +[0-9.]+ ms processor/ {
      k = FILENAME; sub(/.*\//, "", k); sub(/-.*/, "", k); l = $0; sub(/ switches .*/, "", l); n = split($0, f, " +"); switches[l] = f[n - 6]
      if (!(l in seen)) { seen[l] = 1; order[++lines] = l }
      i = ++got[k, l]; ms[k, l, i] = f[n - 4] + 0; cpu[k, l, i] = f[n - 2] + 0 }
   function mid(a, k, l,   x, y, z) { x = a[k, l, 1]; y = a[k, l, 2]; z = a[k, l, 3]; return x > y ? (y > z ? y : x > z ? z : x) : (x > z ? x : y > z ? z : y) }
   END { for (i = 1; i <= lines; i++) { l = order[i]; if (got["before", l] < 3 || got["moved", l] < 3 || got["after", l] < 3) continue
      if (!head++) print "ms for one frame, and ms of processor time in it (middle of three)       before           moved           after"
      printf "%-62s", l " switches"
      split("before moved after", d, " "); for (j = 1; j <= 3; j++) printf "  %6.3f (%.3f)", mid(ms, d[j], l), mid(cpu, d[j], l)
      if (switches[l] + 0) printf "  per switch: moved %+.4f, after %+.4f", (mid(ms, "moved", l) - mid(ms, "before", l)) / switches[l], (mid(ms, "after", l) - mid(ms, "before", l)) / switches[l]
      print "" } }' $o/times/*.txt | tee -a $o/RESULT.txt
for k in before moved after; do
   ! grep -q "^$k times FAIL " $o/cases.txt || say "The window of widgets is drawn wrong with \"$k\", so its times mean nothing."
done
if ((stopped)); then all=$stopped; say "END: stopped early"; elif ((all)); then say "END: something is wrong"; elif ((missing)); then all=3; say "END: not everything was tested"; else say "END: everything is right"; fi
exit $all
