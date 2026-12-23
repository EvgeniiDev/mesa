#!/usr/bin/env bash
# One-off: what the driver makes of a mesh shader that stores its vertices in a
# loop, without and with the change to nir_opt_varyings.
set -uo pipefail
export CC="ccache clang" CXX="ccache clang++" CCACHE_BASEDIR="${CCACHE_BASEDIR:-$PWD}" CCACHE_COMPILERCHECK=content CCACHE_NAMESPACE=mesa-asahi
meson setup build -Dgallium-drivers=aurora -Dvulkan-drivers=aurora -Dplatforms=wayland,x11 -Dbuild-tests=true -Dtools=drm-shim > setup.log 2>&1 || { tail -30 setup.log; exit 1; }
a=$PWD/build/src/aurora; out=$PWD/build/meson-logs
clang -O1 -Iinclude -o meshw .github/ci/mesh/meshw.c -lvulkan || exit 1
one() {
  ninja -C build src/compiler/nir/nir_tests src/aurora/vulkan/libvulkan_aurora.so src/aurora/drm-shim/libasahi_noop_drm_shim.so "src/aurora/vulkan/aurora_devenv_icd.$(uname -m).json" > $out/build-$1.log 2>&1 || { grep -A8 "error:\|FAILED" $out/build-$1.log | head -60; exit 1; }
  echo "=== $1: unit tests"
  build/src/compiler/nir/nir_tests --gtest_filter='*opt_varyings*' > $out/unit-$1.txt 2>&1; echo "exit $?"
  grep -a "mesh_loop.*\(OK\|FAILED\)\|OK \].*mesh_loop\|FAILED \].*mesh_loop\|PASSED\|FAILED TEST" $out/unit-$1.txt | sort -u
  for chip in g17p g16s g17s; do for k in vert mesh mesh80; do
    f=$out/$1-$chip-$k.txt
    VK_DRIVER_FILES=$(ls $a/vulkan/aurora_devenv_icd.*.json) VK_LOADER_LAYERS_DISABLE='~all~' LD_PRELOAD=$a/drm-shim/libasahi_noop_drm_shim.so ASAHI_SHIM_CHIP=$chip \
      MESA_SHADER_CACHE_DISABLE=true AGX_MESA_DEBUG=shaders timeout 100 ./meshw $k > $f 2>&1
    echo "$1 $chip $k: exit $?, $(grep -a DEVICE $f), $(grep -ac 'PIPELINE DONE' $f) done, $(grep -ac PATCHED $f) patched; modes: $(grep -ao 'interp_mode=[a-zA-Z_]*' $f | sort | uniq -c | tr -s ' \n' ' ')"
  done; done
}
python3 - <<'P'
p='src/compiler/nir/nir_opt_varyings.c'; s=open(p).read(); a='linkage->producer_stage == MESA_SHADER_MESH) &&\n          !nir_scalar'
assert s.count(a)==1; open(p,'w').write(s.replace(a,'false) &&\n          !nir_scalar'))
P
one without
sed -i 's/^           false) &&$/           linkage->producer_stage == MESA_SHADER_MESH) \&\&/' src/compiler/nir/nir_opt_varyings.c
grep -n -A2 "MESA_SHADER_GEOMETRY ||$" src/compiler/nir/nir_opt_varyings.c
one with
rm -f $out/build-*.log
exit 1 # keeps the logs
