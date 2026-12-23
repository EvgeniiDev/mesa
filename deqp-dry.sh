#!/bin/bash
# Tries deqp-run.sh with the software renderer in Mesa's test image: normal | stops | whole
set -u
(apt-get update -q && apt-get install -y -q libegl-mesa0 libgl1-mesa-dri libgles2 libegl1 procps python3) > /tmp/apt 2>&1 || tail -5 /tmp/apt
mkdir -p lists modules old new lib
for s in gles2 gles3 gles31; do zstd -dcf /deqp-gles/mustpass/$s-main.txt.zst > lists/$s-main.txt; cp -r /deqp-gles/modules/$s modules/; done
python3 deqp-lists.py lists parts; cat parts/*/*.txt | sha256sum
cp deqp-run.sh run.sh; chmod +x run.sh; cp "$(readlink -f "$(command -v deqp-runner)")" deqp-runner
cp /usr/lib/aarch64-linux-gnu/libEGL_mesa.so.0 old/; cp old/libEGL_mesa.so.0 new/; echo llvmpipe | tee old/IS > new/IS
echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_mesa.so.0"}}' > lib/egl.json
export KLOG=/tmp/klog; : > $KLOG
short() { for d in parts/*; do case $d in parts/0[1-3]) for f in "$d"/*; do head -"$1" "$f" > /tmp/f; cp /tmp/f "$f"; done;; *) rm -r "$d";; esac; done; }
try() { echo "##### $*"; "$@"; echo "----- exit $?"; }
case $1 in
normal)
   short 120
   try ./run.sh; try ./run.sh compare
   try ./run.sh old; try ./run.sh new; try ./run.sh both
   echo "##### one result made worse, one better, by hand"; f=$(ls out-deqp/*/new/02.csv); sed -i '0,/,Pass/s//,Fail/' "$f"; f=${f/new/old}; sed -i '0,/,Skip/s//,Fail/' "$f"
   try ./run.sh compare; try ./run.sh both; ls -R out-deqp | head -40; du -sh out-deqp;;
stops)
   short 400
   echo "##### SIGTERM after 8 s"; ./run.sh both & sleep 8; kill -TERM $!; s=$SECONDS; wait $!; echo "----- exit $?, $((SECONDS - s)) s after the signal"; pgrep -l deqp || echo "nothing left running"
   try ./run.sh old 1
   echo "##### a GPU fault in the kernel log"; rm -rf out-deqp; ./run.sh both & sleep 6; echo "[ 12.3] drm_aurora 2300000000.gpu: GPU fault at 0x123" >> $KLOG; s=$SECONDS; wait $!; echo "----- exit $?, $((SECONDS - s)) s after the line"; pgrep -l deqp || echo "nothing left running"; : > $KLOG
   echo "##### a hang"; rm -rf out-deqp; mv modules/gles2/deqp-gles2 modules/gles2/real
   printf '#!/bin/bash\ncase "$*" in *info*) exec "$(dirname "$0")/real" "$@";; esac\n"$(dirname "$0")/real" "$@" | head -40\nsleep 1000\n' > modules/gles2/deqp-gles2; chmod +x modules/gles2/deqp-gles2
   try ./run.sh new; pgrep -l deqp || echo "nothing left running"
   echo "##### another driver than the kit's"; echo 'git-9a8cca6b83' > new/IS; try ./run.sh new;;
whole)
   try ./run.sh old 18; ls -la out-deqp/*/old | head -30;;
esac
