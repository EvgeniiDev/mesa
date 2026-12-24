#!/bin/bash
# Checks what run.sh does when a program hangs, crashes or loses the GPU, with stand-ins for the programs. Draws nothing.
#   ./test-run.sh [run.sh]
set -uo pipefail
script=$(readlink -f "${1:-$(dirname "$0")/run.sh}") t=$(mktemp -d) || exit 1; trap 'rm -rf "${t:?}"' EXIT
mkdir -p "$t"/kit/{before,moved,uniform,after,lib} "$t/bin"; echo 2.0 > "$t/kit/lib/GLIBC"; for d in before moved uniform after; do echo "${d}0123456789" > "$t/kit/$d/COMMIT"; done
printf '#!/bin/sh\n[ "$1" = -m ] && echo aarch64 || echo test-computer\n' > "$t/bin/uname"
printf '#!/bin/sh\necho "-- cursor: x"\n' > "$t/bin/journalctl"   # a kernel log without any GPU event
printf '#!/bin/sh\n' > "$t/bin/sync"
sed 's/sleep 0\.3/sleep 0/; s/sleep 2;/sleep 0;/; s/timeout -k 5 "\$most"/timeout -k 1 1/' "$script" > "$t/kit/run.sh"
cat > "$t/kit/stand-in" <<'P'
#!/bin/bash
p=${0##*/} case=${1:-}
if [[ $case = list ]]; then
   case $p in multisample-off) echo "triangles, on"; printf 'case %d\n' {2..21};; polygon-mode) printf 'case %d\n' {1..17};; wide-edges) printf 'case %d\n' {1..6};; esac
   exit
fi
k=${LD_LIBRARY_PATH%%:*} k=${k##*/}; IFS= read -r commit < "$k/COMMIT"; id="git-${commit:0:10}"
echo "$k $p" >> "$LOG"
[[ $p != wide-edges ]] && echo "stand-in, Mesa ($id)" || echo "Vulkan: stand-in ($id)"
if [[ "$k $p" = "$WHO" && $case != "triangles, on" || "first $k $p" = "$WHO" ]]; then
   echo "$k $p fails now" >> "$LOG"
   case $HOW in
      hang) exec sleep 9;;                                                                    # nothing comes back
      gives-up) echo "the GPU didn't finish in 10 seconds" >&2; exit 2;;                      # the program's own limit
      lost) [[ $p != wide-edges ]] || { echo "vkQueueWaitIdle(queue): -4" >&2; exit 2; }      # the device is lost
            echo "FAIL 2x something"; echo "LOST: the GPU context was lost (0x8253)" >&2; exit 3;;
      says-so) echo "FAIL 2x something"; echo "DRM_IOCTL_ASAHI_SUBMIT compute failed: Input/output error" >&2; exit 1;;   # only the driver's words
      crash) kill -SEGV $$;;
      cannot) echo "SKIP: this driver can't do that"; exit 77;;
      library) exit 127;;
      wrong) echo "FAIL 2x something"; echo "FAIL 4x something"; exit 1;;
   esac
fi
case $p in
   multisample-off|wide-edges) echo "PASS 2x x"; echo "PASS 4x x";;
   polygon-mode) echo "PASS 1x x"; echo "PASS 2x x"; echo "PASS 4x x";;
   sample-mask-in) echo "1x, mask"; echo "2x, mask"; echo "PASS: 0 of 2 pictures fail a check";;
   *) echo "a  4x  10 objects  90 px   1 switches     1.000 ms     1.000 ms processor";;
esac
P
for p in multisample-off polygon-mode wide-edges sample-mask-in glmsswitch glmspaint; do cp "$t/kit/stand-in" "$t/kit/$p"; done
chmod +x "$t"/bin/* "$t"/kit/{run.sh,multisample-off,polygon-mode,wide-edges,sample-mask-in,glmsswitch,glmspaint}
try() {   # who, how, the exit status, the last line. After a stop, nothing more may have been started
   local c=$t/$BASHPID out s last=yes; cp -r "$t/kit" "$c"
   out=$(PATH=$t/bin:$PATH WHO=$1 HOW=$2 LOG=$c/log "$c/run.sh" 2>&1); s=$?
   [[ $3 != 2 || $(tail -1 "$c/log") = "${1#first } fails now" ]] || last=no
   if [[ $s = "$3" && $last = yes && $(tail -1 <<< "$out") = "$4"* ]] && { [[ $3 != 2 ]] || grep -q '^STOPPED: ' <<< "$out"; }; then echo "ok    $1, $2: exit $s, $(grep -vc 'fails now' "$c/log") started, $(grep -m1 '^STOPPED' <<< "$out" || tail -1 <<< "$out")" | cut -c1-200
   else echo "WRONG $1, $2: exit $s instead of $3, last started: $(tail -1 "$c/log"), last line: $(tail -1 <<< "$out")"; fi
   rm -rf "${c:?}"
}
wait_for_one() { while (($(jobs -r | wc -l) >= ${JOBS:-4})); do wait -n; done; }
{
   try nobody nothing 0 "END: everything is right" &
   for how in hang gives-up lost says-so crash; do
      for who in "first after multisample-off" "first before multisample-off"; do wait_for_one; try "$who" $how 2 STOPPED & done
      for who in "after multisample-off" "after polygon-mode" "after wide-edges" "moved multisample-off" "before multisample-off" "before polygon-mode" "before wide-edges" "uniform sample-mask-in" "before glmspaint"; do
         wait_for_one; try "$who" $how 2 "END: stopped early" &
      done
   done
   for who in "after wide-edges" "before wide-edges" "before multisample-off" "uniform sample-mask-in" "before glmspaint"; do for how in cannot library; do wait_for_one; try "$who" $how 3 "END: not everything was tested" & done; done
   wait_for_one; try "before polygon-mode" wrong 3 "END: not" & wait_for_one; try "after multisample-off" wrong 1 "END: something is wrong" &
   wait
} | sort > "$t/out"
cat "$t/out"; echo "$(grep -c ^ok "$t/out") right, $(grep -c ^WRONG "$t/out") wrong"; ! grep -q ^WRONG "$t/out"
