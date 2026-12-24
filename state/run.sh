#!/bin/bash
# Vulkan state after a change: checks mesa#4175 (repairs mesa#4166) and the change for mesa#4183 with two drivers.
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
for v in $(env | grep -oE '^(MESA_|VK_|AGX_|HK_|BRL_|ASAHI_|AURORA_|LD_LIBRARY_PATH|LD_PRELOAD)[A-Z_a-z0-9]*'); do unset "$v"; done

# Only lines that name a GPU event, since the start of this run
bad='gpu (fault|timeout|wedged|recovery)|agx.*fault|dart.*fault|firmware (crash|panic)|channel .* timed out|device wedged|no (completion-)?stamp progress|GPU work of a client failed|refused (a )?submission|deadline exceeded|kick timeout|channel error|GPU firmware [(]|GPU cores still on|fault_(info|addr)|fail-stop|ChannelError|recovery (gen|record|exceeded|phase)|watchdog gave up'
cursor=$(journalctl -q -k -b -n 1 --show-cursor --no-pager 2>/dev/null | sed -n 's/^-- cursor: //p')
events() { [[ -z $cursor ]] || journalctl -q -k -b --no-pager --no-hostname -o short-monotonic --after-cursor "$cursor" 2>/dev/null | grep -vi 'firmware crash storage' | sed 's/default/dflt/Ig' | grep -iE "$bad"; }

need=$(cat lib/GLIBC) have=$(getconf GNU_LIBC_VERSION | grep -oE '[0-9.]+$')
[[ $(uname -m) = aarch64 && $(printf '%s\n' "$need" "$have" | sort -V | head -1) = "$need" ]] || { say "NOT RUN: this needs a 64-bit Arm Linux with glibc $need or newer, here is $(uname -m) with glibc $have. Please build src/vk-draw-state.c instead, see README.md"; exit 4; }
say "Linux $(uname -r), $(date -u +%F)"
[[ -n $cursor ]] || say "This user can't read the kernel log. Please look at it yourself afterwards (sudo journalctl -k -b) for GPU faults."

declare -A rc
check() {   # name, folder with the driver or - for the installed one, which has its own libraries
   local k=$1 libs='' e
   [[ $2 = - ]] || libs=$PWD/$2:$PWD/lib
   mkdir "$o/$k"; echo "### $k" >> $o/log.txt; sync $o/log.txt   # before the run: if the Mac hangs, this is the last line
   env LD_LIBRARY_PATH="$libs" MESA_SHADER_CACHE_DISABLE=true timeout -k 5 40 ./vk-draw-state "$2" "$o/$k" > $o/case.txt 2>&1; rc[$k]=$?
   { sed "${hide[@]}" $o/case.txt; echo "exit ${rc[$k]}"; } >> $o/log.txt
   sleep 0.5; e=$(events | head -3)   # the kernel may write a little later
   [[ -z $e ]] || { say "STOPPED: a GPU event in the kernel log with \"$k\". Please don't repeat it."; say "$e"; exit 2; }
   # The program ends itself if a picture takes 10 seconds or the device is lost. After that, or any other error once the
   # GPU is in use, nothing more may be drawn. Without the line "GPU: " the driver didn't start and nothing was drawn.
   if ((rc[$k] >= 124 && rc[$k] != 126 && rc[$k] != 127)); then say "STOPPED: \"$k\" hung or crashed (exit ${rc[$k]}). Please don't repeat it."; exit 2; fi
   if [[ ${rc[$k]} != 0 && ${rc[$k]} != 1 && ${rc[$k]} != 77 ]] && grep -qE '^GPU: |^ERROR: .*: -4$' $o/case.txt; then
      say "STOPPED: \"$k\" ended with an error, the GPU may hang. Please don't repeat it."; say "$(grep -m1 '^ERROR: ' $o/case.txt) (exit ${rc[$k]})"; exit 2
   fi
   say "$k: $(grep -m1 '^GPU: ' $o/case.txt)"
   if grep -q '^mesa#' $o/case.txt; then grep '^mesa#' $o/case.txt | while IFS= read -r l; do say "   $l"; done
   else say "   $(tail -1 $o/case.txt) (exit ${rc[$k]})"; fi
}
own() { grep -q "git-$(cut -c1-10 "$1/COMMIT")" $o/case.txt || { say "NOT RUN: the driver \"$1\" didn't start"; exit 4; }; }
check before before; own before
check after after; own after
check installed -
if ((rc[after] == 1)); then say "END: something is wrong with \"after\""; exit 1
elif ((rc[after] != 0 || rc[before] > 1)); then say "END: not everything could be tested"; exit 3
else say "END: with \"after\" everything is right"; exit 0; fi
