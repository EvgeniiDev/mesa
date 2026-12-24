#!/bin/bash
# Checks what run.sh does when the GPU is lost without a line in the kernel log, with stand-ins for deqp-runner and dEQP. Draws nothing.
#   ./test-run.sh [run.sh]
set -uo pipefail
script=$(readlink -f "${1:-$(dirname "$0")/run.sh}") t=$(mktemp -d) || exit 1; trap 'rm -rf "${t:?}"' EXIT
mkdir -p "$t"/kit/{new,old,lib,parts/01,modules/gles2,modules/gles3,modules/gles31} "$t/bin"; echo git-new > "$t/kit/new/IS"; echo git-old > "$t/kit/old/IS"; : > "$t/klog"
for s in gles3 gles31; do for i in {1..60}; do echo "dEQP-${s^^}.functional.texture.plain_$i"; ((i % 4)) || echo "dEQP-${s^^}.functional.texture.rgb32_$i"; done > "$t/kit/parts/01/$s.txt"; done   # 30 cases with RGB32
printf '#!/bin/sh\necho "libEGL.so.1 (libc6,AArch64) => /usr/lib/libEGL.so.1"; echo "libGLESv2.so.2 (libc6,AArch64) => /usr/lib/libGLESv2.so.2"\n' > "$t/bin/ldconfig"
cp "$script" "$t/kit/run.sh"
cat > "$t/kit/deqp-runner" <<'P'
#!/bin/bash
while [[ ${1:-} ]]; do case $1 in --output) out=$2;; esac; shift; done
k=${LD_LIBRARY_PATH%%:*} k=${k##*/}; echo "$k" >> started; mkdir -p "$out"; how=ok; [[ $k != "$WHO" ]] || how=$HOW
[[ $how != words ]] || echo "DRM_IOCTL_ASAHI_SUBMIT compute failed: Input/output error" > "$out/c1.r1.log"
[[ $how != late ]] || echo "aurora: the kernel refused batch 3 twice (Input/output error); its work is lost" > "$out/c1.r1.log"
cat parts/01/*.txt | awk -v k="$k" -v how="$how" '{ r = "Pass"; if (/rgb32/ && k == "old" && ++n > 6) r = "Fail"; s = 0.1
   if (NR > 100) { if (how == "crash") r = "Crash"; if (how == "fail") r = "Fail"; if (how == "hang") { r = "Timeout"; s = 60 } if (how == "missing") exit }
   if (how == "late" && /rgb32/) r = "Fail"; print $0 "," r "," s }' > "$out/results.csv"
[[ $how != dies ]] || kill -SEGV $$
echo "Pass: 1, Duration: 1"
P
cat > "$t/kit/deqp" <<'P'
#!/bin/bash
k=${LD_LIBRARY_PATH%%:*} k=${k##*/}
for a; do case $a in --deqp-log-filename=*) f=${a#*=};; --deqp-case=*) c=${a#*=};; esac; done
if [[ $c = *info* ]]; then echo "$(cat "$k/IS") llvmpipe" > "$f"; exit; fi
[[ -x ./${0##*/} ]] || { echo "FATAL ERROR: Failed to open file: './gles31/x.test'"; kill -KILL $$; }   # as the real one
cd ../.. || exit 9; echo "alone $k" >> started
if [[ "alone $k" = "$WHO" ]]; then echo "fails now" >> started; case $HOW in crash) kill -SEGV $$;; words) echo "aurora: no kernel queue for this context: Input/output error" >&2; echo "  Fail (x)"; exit 1;; hang) exec sleep 9;; nothing) exit 0;; file) echo "FATAL ERROR: Failed to open file: './gles31/x.test'"; kill -KILL $$;; esac; fi
[[ $k = new ]] && echo "  Pass (x)" || { echo "  Fail (x)"; exit 1; }
P
for s in gles2 gles3 gles31; do cp "$t/kit/deqp" "$t/kit/modules/$s/deqp-$s"; done; chmod +x "$t"/bin/* "$t"/kit/{run.sh,deqp-runner} "$t"/kit/modules/*/*
sed -i 's/timeout -k 2 60/timeout -k 1 1/; s/^   sleep 2; e=/   sleep 0; e=/; s/         sleep 1; e=/         sleep 0.2; e=/' "$t/kit/run.sh"
try() {   # who, how, exit status, what was started in this order, the last line
   local c=$t/$BASHPID out s got; cp -r "$t/kit" "$c"
   out=$(cd "$c" && PATH=$t/bin:$PATH KLOG=$t/klog WHO=$1 HOW=$2 ./run.sh both 5 2>&1); s=$?; got=$(uniq -c "$c/started" | awk '{ n = $1; $1 = ""; printf "%s%s", $0, (n > 1 ? " x" n : "") }')
   if [[ $s = "$3" && $got = " $4" && $(tail -1 <<< "$out") = "DEQP $5"* ]]; then echo "ok    $1, $2: exit $s, started$got | $(tail -1 <<< "$out")"
   else echo "WRONG $1, $2: exit $s instead of $3, started$got instead of $4 | $(tail -1 <<< "$out")"; fi | cut -c1-330
   rm -rf "${c:?}"
}
{
   try nobody - 0 "new old alone new x24 alone old x24 alone new x24 alone old x24 alone new x24 alone old x24" "END: 1 of 1 parts compared, 24 cases differ, 0 of them got worse" &
   for how in crash fail words late hang missing dies; do
      try new $how 2 "new" STOPPED &
      try old $how 2 "new old" STOPPED &
   done; wait
   try "alone new" file 0 "new old alone new fails now" "END: 1 of 1 parts compared, 24 cases differ, 0 of them got worse" &
   for how in crash words hang nothing; do
      try "alone new" $how 2 "new old alone new fails now" STOPPED &
      try "alone old" $how 2 "new old alone new x24 alone old fails now" STOPPED &
   done; wait
} | sort > "$t/out"
cat "$t/out"; echo "$(grep -c ^ok "$t/out") right, $(grep -c ^WRONG "$t/out") wrong"; ! grep -q ^WRONG "$t/out"
