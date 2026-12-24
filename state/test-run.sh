#!/bin/bash
# Checks what run.sh does when a program fails, with a stand-in for vk-draw-state. Draws nothing.
#   ./test-run.sh [run.sh]
set -uo pipefail
script=$(readlink -f "${1:-$(dirname "$0")/run.sh}") t=$(mktemp -d) || exit 1; trap 'rm -rf "${t:?}"' EXIT
mkdir -p "$t"/{bin,before,after,lib}; echo 2.0 > "$t/lib/GLIBC"; echo aaaaaaaaaaaaaaaa > "$t/before/COMMIT"; echo bbbbbbbbbbbbbbbb > "$t/after/COMMIT"
printf '#!/bin/sh\n[ "$1" = -m ] && echo aarch64 || echo test-computer\n' > "$t/bin/uname"
printf '#!/bin/sh\necho "-- cursor: x"\n' > "$t/bin/journalctl"   # a kernel log without any GPU event
sed 's/sleep 0\.5/sleep 0/; s/timeout -k 5 40/timeout -k 1 1/' "$script" > "$t/run.sh"
cat > "$t/vk-draw-state" <<'P'
#!/bin/bash
k=$1; [[ $k != - ]] || k=installed
echo "$k" >> started
how=right; [[ $k != "$WHO" ]] || how=$HOW
gpu="GPU: stand-in (git-$(cut -c1-10 "$1/COMMIT" 2>/dev/null))"
case $how in
   nothing) echo "ERROR: no libvulkan_aurora.so in this folder"; exit 2;;
   early) echo "ERROR: vkCreateDevice(gpu, &info, NULL, &dev): -4"; exit 2;;
esac
echo "$gpu"
case $how in
   hang) echo "ERROR: the GPU didn't finish a picture in 10 seconds. Please don't repeat this, and look at the kernel log"; exit 2;;
   lost) echo "ERROR: vkQueueSubmit(queue, 1, &info, fence): -4"; echo "MESA: a line after it"; exit 2;;
   memory) echo "ERROR: vkEndCommandBuffer(cb): -2"; exit 2;;
   crash) kill -SEGV $$;;
   endless) sleep 9;;
esac
w=RIGHT s=0; [[ $how != wrong ]] || w=WRONG s=1; [[ $how != unknown ]] || w="NOT TESTED" s=77
echo "mesa#4166 size of corners: $w: 0"; echo "mesa#4183 state after a change: $w: 0"; exit $s
P
chmod +x "$t"/{bin/*,run.sh,vk-draw-state}
bad=0
try() {   # who fails, how, the exit status, how many programs may start, the start of the last message
   local out s n; rm -f "$t/started"
   out=$(PATH=$t/bin:$PATH WHO=$1 HOW=$2 "$t/run.sh" 2>&1); s=$?; n=$(wc -l < "$t/started")
   if [[ $s = "$3" && $n = "$4" ]] && grep -q "^$5" <<< "$out"; then echo "ok    $1 $2: exit $s, $n started"
   else echo "WRONG $1 $2: exit $s instead of $3, $n started instead of $4"; sed 's/^/      /' <<< "$out"; bad=1; fi
}
try nobody - 0 3 END
i=0
for who in before after installed; do
   i=$((i + 1))
   for how in hang lost early memory crash endless; do try $who $how 2 $i "STOPPED: \"$who\""; done
done
try before nothing 4 1 "NOT RUN"; try after nothing 4 2 "NOT RUN"; try installed nothing 0 3 END
try before wrong 0 3 END; try after wrong 1 3 END; try before unknown 3 3 "END: not"; try after unknown 3 3 "END: not"; try installed wrong 0 3 END
exit $bad
