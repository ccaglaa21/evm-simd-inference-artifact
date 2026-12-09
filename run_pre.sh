#!/bin/sh
# run_pre.sh: three complete runs of the precompile measurement on three builds of this machine: the vector build,
# the scalar fallback build of run_views.sh and the auto-vectorized build of run_autovec.sh.
#
#   program            what it measures                                                 output files in /out
#   pre_bench          time of XMATMUL and of the reference precompile on the same      <machine>_run<r>_pre_<build>.txt
#                      nineteen shapes, next to the reference step
#   mnist_matmul       network contract of Path M (one XMATMUL per layer), timed        <machine>_run<r>_prenet_M_<build>.txt
#   mnist_precompile   network contract of Path P (one precompile call per layer)       <machine>_run<r>_prenet_P_<build>.txt
#
# <machine> is x86 or arm64, <r> is 1, 2, 3 and <build> is avx2 or neon, scalar, autovec. The precompile is the
# function evmone_xmatmul_precompile of the patched library (xprecompile.patch), so it is rebuilt with every build.
#
# Usage (on the host):
#   mkdir -p outputs/pre_runs
#   docker run --rm -m 6g -v "$PWD/outputs/pre_runs:/out" evmone-simd sh /work/evmone/run_pre.sh
#
# Checks. Every run must pass the checks of its program, and the output of a program without its TIME tables must
# be the same in all nine runs. Exit status 1 otherwise.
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
PROGS="pre_bench:bench mnist_matmul:M mnist_precompile:P"
det() { awk '/^TIME/{exit} {print}' "$1" | grep -v 'med='; }   # everything before the first TIME table, without the timing lines
name() { case "$1" in bench) echo "pre";; *) echo "prenet_$1";; esac; }
FAIL=0
for pp in $PROGS; do n=${pp%%:*}; g++ -O2 -std=c++17 -I evmc/include "$n.cpp" -o "$n" -ldl || exit 1; done
three() {   # build name
  for pp in $PROGS; do n=${pp%%:*}; path=${pp##*:}
    for r in 1 2 3; do
      f="$OUT/${P}_run${r}_$(name "$path")_$1.txt"
      NET_TIMING=1 ./"$n" > "$f" 2>&1; rc=$?
      echo "$n run $r rc=$rc"; [ "$rc" = "0" ] && grep -q '^NETTIME\|^TIME OF ONE REPETITION' "$f" || FAIL=1
    done
  done
}
rebuild() {   # flags, directory: build a second library and put it in place of the vector library
  sed -i "s/add_compile_options($VEC_FLAGS)/add_compile_options($1)/" CMakeLists.txt
  if grep -q "add_compile_options($1)" CMakeLists.txt && cmake -S . -B "$2" -DCMAKE_BUILD_TYPE=Release > "$OUT/rebuild_pre.log" 2>&1 && \
     cmake --build "$2" --target evmone -j2 >> "$OUT/rebuild_pre.log" 2>&1; then
    cp "$2/lib/libevmone.so" build/lib/libevmone.so; rm -rf "$2" "$OUT/rebuild_pre.log"; ok=1
  else echo "BUILD FAIL (see rebuild_pre.log)"; FAIL=1; ok=0; fi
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
for pp in $PROGS; do n=${pp%%:*}; path=${pp##*:}; REF="$OUT/${P}_run1_$(name "$path")_${V}.txt"; SAME=1
  for b in "$V" scalar autovec; do for r in 1 2 3; do
    f="$OUT/${P}_run${r}_$(name "$path")_$b.txt"
    if [ -f "$f" ] && [ "$(det "$f")" = "$(det "$REF")" ]; then :; else echo "DIFFERENT   $(basename "$f")"; SAME=0; FAIL=1; fi
  done; done
  [ "$SAME" = "1" ] && echo "identical   $n: nine files, sha256 $(det "$REF" | sha256sum | cut -d' ' -f1)"
done
[ "$FAIL" = "0" ] && echo "*** PRECOMPILE RUNS COMPLETE: the nine files of every program agree ***" || echo "*** INSPECT: a run failed or the files differ ***"
exit $FAIL
