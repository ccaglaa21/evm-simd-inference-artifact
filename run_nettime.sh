#!/bin/sh
# run_nettime.sh: three complete runs of the timed network contracts on three builds of this machine: the vector
# build, the scalar fallback build of run_views.sh and the auto-vectorized build of run_autovec.sh.
#
#   program               path   output files in /out
#   mnist_swar_codecopy   S      <machine>_run<r>_net_S_<build>.txt
#   mnist_codecopy        N      <machine>_run<r>_net_N_<build>.txt
#   mnist_codecopy16      N16    <machine>_run<r>_net_N16_<build>.txt
#   mnist_matmul          M      <machine>_run<r>_net_M_<build>.txt
#
# <machine> is x86 or arm64, <r> is 1, 2, 3 and <build> is avx2 or neon, scalar, autovec. Each program is run
# with NET_TIMING=1 (see experiments/net_timing.hpp): it first passes its gas checks and then times one call
# with batches of 1, 2, 4, 8 and 16 images. The files of run_views.sh and run_autovec.sh are not touched.
#
# Usage (on the host):
#   mkdir -p outputs/net_runs
#   docker run --rm -m 6g -v "$PWD/outputs/net_runs:/out" evmone-simd sh /work/evmone/run_nettime.sh
#
# Checks. Every run must end with the line that all checks passed, and the output of a program without its
# TIME block must be the same in all nine runs. Exit status 1 otherwise.
cd "${ROOT:-/work/evmone}" || exit 1
OUT=${OUT:-/out}
mkdir -p "$OUT"
if [ "$(uname -m)" = "x86_64" ]; then
  P=x86; V=avx2
  VEC_FLAGS="-march=native -mavx2 -mfma -O3 -DSIMDPP_ARCH_X86_AVX2"
  FB_FLAGS="-O3 -fno-tree-vectorize -fno-tree-slp-vectorize"
  AV_FLAGS="-O3"
else
  P=arm64; V=neon
  VEC_FLAGS="-O3 -DSIMDPP_ARCH_ARM_NEON"
  FB_FLAGS="-O3 -fno-tree-vectorize -fno-tree-slp-vectorize -DEVMONE_NO_NEON"
  AV_FLAGS="-O3 -DEVMONE_NO_NEON"
fi
PROGS="mnist_swar_codecopy:S mnist_codecopy:N mnist_codecopy16:N16 mnist_matmul:M"
det() { awk '/^TIME OF THE NETWORK CONTRACT/{exit} {print}' "$1"; }   # everything before the TIME block
FAIL=0
for pp in $PROGS; do n=${pp%%:*}; g++ -O2 -std=c++17 -I evmc/include "$n.cpp" -o "$n" -ldl || exit 1; done
three() {   # build name
  for pp in $PROGS; do n=${pp%%:*}; path=${pp##*:}
    for r in 1 2 3; do
      f="$OUT/${P}_run${r}_net_${path}_$1.txt"
      NET_TIMING=1 ./"$n" > "$f" 2>&1; rc=$?
      echo "$n run $r rc=$rc | $(grep -c '^NETTIME' "$f") time line"; [ "$rc" = "0" ] && grep -q '^NETTIME' "$f" || FAIL=1
    done
  done
}
rebuild() {   # flags, directory: build a second library and put it in place of the vector library
  sed -i "s/add_compile_options($VEC_FLAGS)/add_compile_options($1)/" CMakeLists.txt
  if grep -q "add_compile_options($1)" CMakeLists.txt && cmake -S . -B "$2" -DCMAKE_BUILD_TYPE=Release > "$OUT/rebuild_net.log" 2>&1 && \
     cmake --build "$2" --target evmone -j2 >> "$OUT/rebuild_net.log" 2>&1; then
    cp "$2/lib/libevmone.so" build/lib/libevmone.so; rm -rf "$2" "$OUT/rebuild_net.log"; ok=1
  else echo "BUILD FAIL (see rebuild_net.log)"; FAIL=1; ok=0; fi
  sed -i "s/add_compile_options($1)/add_compile_options($VEC_FLAGS)/" CMakeLists.txt
  [ "$ok" = "1" ]
}
echo "== vector build ($V) =="
three "$V"
cp build/lib/libevmone.so /tmp/libevmone_vec.so
echo "== scalar fallback build =="
rebuild "$FB_FLAGS" build_noavx2 && three scalar
cp /tmp/libevmone_vec.so build/lib/libevmone.so
echo "== auto-vectorized build =="
rebuild "$AV_FLAGS" build_autovec && three autovec
cp /tmp/libevmone_vec.so build/lib/libevmone.so
echo "== outputs without the TIME block: the nine files of every program =="
for pp in $PROGS; do n=${pp%%:*}; path=${pp##*:}; REF="$OUT/${P}_run1_net_${path}_${V}.txt"; SAME=1
  for b in "$V" scalar autovec; do for r in 1 2 3; do
    f="$OUT/${P}_run${r}_net_${path}_$b.txt"
    if [ -f "$f" ] && [ "$(det "$f")" = "$(det "$REF")" ]; then :; else echo "DIFFERENT   $(basename "$f")"; SAME=0; FAIL=1; fi
  done; done
  [ "$SAME" = "1" ] && echo "identical   $n (Path $path): nine files, sha256 $(det "$REF" | sha256sum | cut -d' ' -f1)"
done
[ "$FAIL" = "0" ] && echo "*** NETWORK TIMING COMPLETE: the nine files of every program agree ***" || echo "*** INSPECT: a run failed or the files differ ***"
exit $FAIL
