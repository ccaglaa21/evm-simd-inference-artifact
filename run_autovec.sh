#!/bin/sh
# run_autovec.sh: three complete runs of the timed experiments on a fifth build of this machine: the default
# compile options of evmone (Release, -O3) with the auto-vectorizer of the compiler left on and without the
# hand-written vector paths. The scalar fallback build of run_views.sh switches the auto-vectorizer off; this
# build shows what the compiler reaches on its own from the scalar code of the added instructions.
#
#   program           output files in /out
#   price_bench       <machine>_run<r>_price_autovec.txt
#   gram_views        <machine>_run<r>_gram_autovec.txt
#   rowmacc_scaling   <machine>_run<r>_autovec.txt
#
# <machine> is x86 or arm64 and <r> is 1, 2, 3. The files of run_views.sh have other names and are not touched.
#
# Usage (on the host):
#   mkdir -p outputs/autovec_runs
#   docker run --rm -m 6g -v "$PWD/outputs/autovec_runs:/out" -v "$PWD/outputs/scaling_runs:/ref:ro" \
#       evmone-simd sh /work/evmone/run_autovec.sh
# A subset of the programs can be chosen with -e PROGS="price_bench".
#
# Build. On x86-64 the option line of the vector build (-march=native -mavx2 -mfma -O3 and the AVX2 backend of
# libsimdpp) is replaced by -O3; the build then uses the default instruction set level of evmone (x86-64-v2), so
# __AVX2__ is not defined and every added instruction runs its scalar code. On AArch64 the line becomes
# -O3 -DEVMONE_NO_NEON, which switches the hand-written NEON path off. -fopt-info-vec-optimized only makes the
# compiler list the loops that it vectorized; the list is written to <machine>_autovec_loops.txt.
#
# Checks. The gas tables and the check lines of the three files of every program must agree with each other
# and, when the reference directory is mounted at /ref, with the first vector-build file of run_views.sh.
# Exit status 1 if a run fails or the files do not agree.
cd "${ROOT:-/work/evmone}" || exit 1
OUT=${OUT:-/out}
REF=${REF:-/ref}
PROGS=${PROGS:-price_bench gram_views rowmacc_scaling}
mkdir -p "$OUT"
if [ "$(uname -m)" = "x86_64" ]; then
  P=x86; V=avx2; VPAT="ymm"
  VEC_FLAGS="-march=native -mavx2 -mfma -O3 -DSIMDPP_ARCH_X86_AVX2"
  AV_FLAGS="-O3 -fopt-info-vec-optimized"
else
  P=arm64; V=neon; VPAT="sqadd"
  VEC_FLAGS="-O3 -DSIMDPP_ARCH_ARM_NEON"
  AV_FLAGS="-O3 -DEVMONE_NO_NEON -fopt-info-vec-optimized"
fi
det() { awk '/^TIME/{s=1} /^$/{s=0} !s' "$1" | grep -v 'med='; }   # gas tables and check lines only
tag() { case "$1" in price_bench) echo "price_";; gram_views) echo "gram_";; *) echo "";; esac; }
FAIL=0
for n in $PROGS; do g++ -O2 -std=c++17 -I evmc/include "$n.cpp" -o "$n" -ldl || exit 1; done
echo "== building the auto-vectorized library (build_autovec): $AV_FLAGS =="
sed -i "s/add_compile_options($VEC_FLAGS)/add_compile_options($AV_FLAGS)/" CMakeLists.txt
if grep -q "add_compile_options($AV_FLAGS)" CMakeLists.txt && \
   cmake -S . -B build_autovec -DCMAKE_BUILD_TYPE=Release > "$OUT/rebuild_autovec.log" 2>&1 && \
   cmake --build build_autovec --target evmone -j2 >> "$OUT/rebuild_autovec.log" 2>&1; then
  cp build/lib/libevmone.so /tmp/libevmone_vec.so
  cp build_autovec/lib/libevmone.so build/lib/libevmone.so
  {
    echo "Auto-vectorized build of $(uname -m): add_compile_options($AV_FLAGS), $(g++ --version | head -n 1)"
    echo "$VPAT instructions: auto-vectorized library $(objdump -d build_autovec/lib/libevmone.so | grep -c "$VPAT"), vector library $(objdump -d /tmp/libevmone_vec.so | grep -c "$VPAT")"
    echo "Loops that the compiler vectorized in the file of the added instructions (lib/evmone/instructions.hpp): $(grep 'optimized: ' "$OUT/rebuild_autovec.log" | grep -c 'instructions.hpp')"
    echo "Loops that the compiler vectorized in all files of the library: $(grep -c 'optimized: ' "$OUT/rebuild_autovec.log")"
    echo ""
    grep 'optimized: ' "$OUT/rebuild_autovec.log" | grep 'instructions.hpp' | sed 's|.*/lib/evmone/||' | sort | uniq -c
  } > "$OUT/${P}_autovec_loops.txt"
  head -n 4 "$OUT/${P}_autovec_loops.txt"
  rm -rf build_autovec "$OUT/rebuild_autovec.log"
  echo "== auto-vectorized build: three runs of $PROGS =="
  for n in $PROGS; do
    for r in 1 2 3; do
      ./"$n" > "$OUT/${P}_run${r}_$(tag "$n")autovec.txt" 2>&1; rc=$?
      echo "$n run $r rc=$rc"; [ "$rc" = "0" ] || FAIL=1
    done
  done
  cp /tmp/libevmone_vec.so build/lib/libevmone.so
else
  echo "BUILD FAIL (see rebuild_autovec.log)"; FAIL=1
fi
sed -i "s/add_compile_options($AV_FLAGS)/add_compile_options($VEC_FLAGS)/" CMakeLists.txt
echo "== gas tables and check lines =="
for n in $PROGS; do
  T=$(tag "$n"); FIRST="$OUT/${P}_run1_${T}autovec.txt"; SAME=1
  for r in 1 2 3; do
    f="$OUT/${P}_run${r}_${T}autovec.txt"
    if [ -f "$f" ] && [ "$(det "$f")" = "$(det "$FIRST")" ]; then :; else echo "DIFFERENT   $(basename "$f")"; SAME=0; FAIL=1; fi
  done
  [ "$SAME" = "1" ] && echo "identical   $n: three files, sha256 $(det "$FIRST" | sha256sum | cut -d' ' -f1)"
  R="$REF/${P}_run1_${T}${V}.txt"
  if [ -f "$R" ]; then
    if [ -f "$FIRST" ] && [ "$(det "$FIRST")" = "$(det "$R")" ]; then echo "identical   $n: auto-vectorized build and the vector build of run_views.sh"
    else echo "DIFFERENT   $n: auto-vectorized build against $(basename "$R")"; FAIL=1; fi
  else
    echo "no reference file $(basename "$R") in $REF; comparison with the vector build skipped"
  fi
done
[ "$FAIL" = "0" ] && echo "*** AUTOVEC RUNS COMPLETE: the files of every program agree ***" || echo "*** INSPECT: a run failed or the files differ ***"
exit $FAIL
