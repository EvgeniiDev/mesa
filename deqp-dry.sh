#!/bin/bash
# Tries deqp-run.sh with the software renderer: normal | signal | fault | hang | stall | one | whole
set -u
dnf install -y -q mesa-dri-drivers mesa-libEGL libglvnd-egl libglvnd-gles procps-ng python3 zstd libpng > /tmp/dnf 2>&1 || tail -5 /tmp/dnf
ls /usr/lib64/libEGL.so /usr/lib64/libGLESv2.so 2>&1 | sed 's/^/developer names: /'
mkdir -p lists old new lib; tar -I zstd -xf deqp-gles-arm64.tar.zst || exit 9
for s in gles2 gles3 gles31; do zstd -dcf mustpass/$s-main.txt.zst > lists/$s-main.txt; done
python3 deqp-lists.py lists parts; cat parts/*/*.txt | sha256sum
cp deqp-run.sh run.sh; chmod +x run.sh deqp-runner modules/*/deqp-gles*
mv /usr/lib64/libpng16.so.16* /tmp/; cp -L /tmp/libpng16.so.16 lib/   # the kit brings its own
cp /usr/lib64/libEGL_mesa.so.0 old/; cp /usr/lib64/libEGL_mesa.so.0 new/; echo llvmpipe | tee old/IS > new/IS
echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_mesa.so.0"}}' > lib/egl.json
export KLOG=/tmp/klog; : > $KLOG
short() { for d in parts/*; do case $d in parts/0[1-3]) for f in "$d"/*; do head -"$1" "$f" > /tmp/f; cp /tmp/f "$f"; done;; *) rm -r "$d";; esac; done; }
try() { echo "##### $*"; "$@"; echo "----- exit $?, $((SECONDS - s0)) s"; s0=$SECONDS; }; s0=0
# Nobody collects the ended ones in this container (state Z), so count them apart
left() { sleep 1; ps -eo stat=,comm= | awk '/deqp|sleep/ {if ($1 ~ /^Z/) z++; else {n++; print "STILL RUNNING:", $0}} END {print n + 0, "left running,", z + 0, "ended but not collected"}'; }
case $1 in
normal)
   short 120; s0=$SECONDS
   try ./run.sh; try ./run.sh compare
   try ./run.sh old; try ./run.sh new; try ./run.sh both
   echo "##### one result made worse, one better, by hand"; f=$(ls out-deqp/*/new/02.csv); sed -i '0,/,Pass/s//,Fail/' "$f"; f=${f/new/old}; sed -i '0,/,Skip/s//,Fail/' "$f"
   try ./run.sh compare; try ./run.sh both; ls -R out-deqp | head -40; du -sh out-deqp;;
signal)
   short 400; s0=$SECONDS
   ./run.sh both & sleep 12; kill -TERM $!; s=$SECONDS; wait $!; echo "----- exit $?, $((SECONDS - s)) s after the signal"; left
   try ./run.sh old 1; try ./run.sh compare;;
fault)
   short 400
   ./run.sh both & sleep 8; echo "[ 12.3] drm_aurora 2300000000.gpu: GPU fault at 0x123" >> $KLOG; s=$SECONDS; wait $!; echo "----- exit $?, $((SECONDS - s)) s after the line"; left; : > $KLOG
   s0=$SECONDS; echo 'git-9a8cca6b83' > new/IS; try ./run.sh new;;
hang|stall)   # hang: the program can be ended, stall: something of it stays
   short 400; mv modules/gles2/deqp-gles2 modules/gles2/real; s0=$SECONDS; [ $1 = hang ] && e=exec || e=''
   printf '#!/bin/bash\ncase "$*" in *info*) exec "$(dirname "$0")/real" "$@";; esac\n"$(dirname "$0")/real" "$@" | head -40\n%s sleep 1000\n' "$e" > modules/gles2/deqp-gles2; chmod +x modules/gles2/deqp-gles2
   try ./run.sh new 6; left; ls out-deqp/*/new; tail -5 out-deqp/*/new/part/log.txt;;
one)   # a single case hangs, and all others go on
   short 400; mv modules/gles2/deqp-gles2 modules/gles2/real; s0=$SECONDS; c=$(sed -n 7p parts/02/gles2.txt); echo "hangs: $c"
   printf '#!/bin/bash\n"$(dirname "$0")/real" "$@" | awk -v c="%s" '"'{ print; fflush() } index(\$0, \"Test case\") && index(\$0, c) { exit 1 }'"' && exit 0\nexec sleep 1000\n' "$c" > modules/gles2/deqp-gles2; chmod +x modules/gles2/deqp-gles2; cat modules/gles2/deqp-gles2
   try ./run.sh new 8; left; grep -h Crash out-deqp/*/new/part/out/results.csv; try ./run.sh compare;;
whole)
   s0=$SECONDS; try ./run.sh old 18; ls -la out-deqp/*/old | head -30;;
esac
tail -n 15 out-deqp/*/*/stopped-*.txt 2>/dev/null | cut -c1-300 || true
