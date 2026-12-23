#!/usr/bin/env bash
# One-off: the unit tests of nir_opt_varyings in three states of the change.
set -uo pipefail
export CC="ccache clang" CXX="ccache clang++" CCACHE_BASEDIR="${CCACHE_BASEDIR:-$PWD}" CCACHE_COMPILERCHECK=content CCACHE_NAMESPACE=mesa-asahi
meson setup build -Dgallium-drivers=aurora -Dvulkan-drivers=aurora -Dplatforms=wayland,x11 -Dbuild-tests=true -Dtools=drm-shim > setup.log 2>&1 || { tail -30 setup.log; exit 1; }
f=src/compiler/nir/nir_opt_varyings.c; cp $f good.c
one() { ninja -C build src/compiler/nir/nir_tests > build.log 2>&1 || { grep -A8 "error:\|FAILED" build.log | head -60; exit 1; }; echo "=== $1"
  build/src/compiler/nir/nir_tests --gtest_filter='*opt_varyings*' > unit.txt 2>&1; echo "exit $?"; grep -a "OK \].*mesh_loop\|FAILED  \].*mesh_loop\|PASSED\|FAILED TEST" unit.txt | sort -u; grep -a -A2 "Which is" unit.txt | grep -a "Which is" | head -12; }
edit() { cp good.c $f; python3 - "$1" "$2" <<'P'
import sys
p='src/compiler/nir/nir_opt_varyings.c'; s=open(p).read(); a,b=sys.argv[1:]; assert s.count(a)==1,s.count(a); open(p,'w').write(s.replace(a,b))
P
}
one "with the change"
edit $'linkage->producer_stage == MESA_SHADER_MESH) &&\n          !nir_scalar_is_const(value)' $'false) &&\n          !nir_scalar_is_const(value)' && one "without the change"
edit $'linkage->producer_stage == MESA_SHADER_MESH) &&\n          !nir_scalar_is_const(value)' $'linkage->producer_stage == MESA_SHADER_MESH)' && one "with the change, but constants count as different"
