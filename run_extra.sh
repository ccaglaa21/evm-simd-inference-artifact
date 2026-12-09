#!/bin/sh
# run_extra.sh: three complete runs of the additional timed cases (experiments/price_extra.cpp) and two further
# builds of this machine.
#
#   part                      what it measures                                              output files in /out
#   extra cases               XMACC_V and XMATMUL with a partial last group, next to the    <machine>_run<r>_extra_<build>.txt
#                             reference step, on the vector build and the scalar fallback
#                             build (on x86-64 also on the native scalar build)
#   standard instructions     the cases of standard instructions on an unpatched evmone     <machine>_run<r>_std_unpatched.txt
#                             and on the patched vector build, same compile options          <machine>_run<r>_std_patched.txt
#   native scalar build       x86-64 only: price_bench, gram_views and rowmacc_scaling on   <machine>_run<r>_price_native.txt,
#                             a scalar build compiled for the native instruction set          <machine>_run<r>_gram_native.txt, <machine>_run<r>_native.txt
#
# <machine> is x86 or arm64, <r> is 1, 2, 3 and <build> is avx2 or neon, scalar, native.
#
# Builds. The scalar fallback build is the one of run_views.sh. The native scalar build replaces the option line of
# the vector build by -march=native -O3 -fno-tree-vectorize -fno-tree-slp-vectorize -U__AVX2__: the compiler may use
# the instruction set of the machine in the code that it generates, the auto-vectorizer is off, and the hand-written
# AVX2 paths and the AVX2 backend of libsimdpp are not compiled in (they are selected by __AVX2__ and by
# SIMDPP_ARCH_X86_AVX2). The unpatched library is built from the pinned commit without the patches of the artifact,
# with the option line of the vector build without the libsimdpp definition.
#
# Usage (on the host):
#   mkdir -p outputs/extra_runs
#   docker run --rm -m 6g -v "$PWD/outputs/extra_runs:/out" evmone-simd sh /work/evmone/run_extra.sh
#
# Checks. Every run must pass the checks of its program, and the gas tables and check lines of a program must be the
# same in all of its files (for the standard instructions: the same on the unpatched and on the patched library).
# Exit status 1 otherwise.
cd "${ROOT:-/work/evmone}" || exit 1
OUT=${OUT:-/out}
mkdir -p "$OUT"
if [ "$(uname -m)" = "x86_64" ]; then
  P=x86; V=avx2
  VEC_FLAGS="-march=native -mavx2 -mfma -O3 -DSIMDPP_ARCH_X86_AVX2"
  FB_FLAGS="-O3 -fno-tree-vectorize -fno-tree-slp-vectorize"
  NAT_FLAGS="-march=native -O3 -fno-tree-vectorize -fno-tree-slp-vectorize -U__AVX2__"
  UNP_FLAGS="-march=native -mavx2 -mfma -O3"
else
  P=arm64; V=neon
  VEC_FLAGS="-O3 -DSIMDPP_ARCH_ARM_NEON"
  FB_FLAGS="-O3 -fno-tree-vectorize -fno-tree-slp-vectorize -DEVMONE_NO_NEON"
  NAT_FLAGS=""
  UNP_FLAGS="-O3"
fi
det() { awk '/^TIME/{s=1} /^$/{s=0} !s' "$1" | grep -v 'med='; }   # gas tables and check lines only
FAIL=0
for n in price_extra price_bench gram_views rowmacc_scaling; do g++ -O2 -std=c++17 -I evmc/include "$n.cpp" -o "$n" -ldl || exit 1; done
run() {   # program, output file, environment assignments
  prog=$1; f=$2; shift 2
  env "$@" ./"$prog" > "$f" 2>&1; rc=$?
  echo "$prog -> $(basename "$f") rc=$rc"; [ "$rc" = "0" ] || FAIL=1
}
rebuild() {   # flags, directory: build a second library and put it in place of the vector library
  sed -i "s/add_compile_options($VEC_FLAGS)/add_compile_options($1)/" CMakeLists.txt
  if grep -q "add_compile_options($1)" CMakeLists.txt && cmake -S . -B "$2" -DCMAKE_BUILD_TYPE=Release > "$OUT/rebuild_extra.log" 2>&1 && \
     cmake --build "$2" --target evmone -j2 >> "$OUT/rebuild_extra.log" 2>&1; then
    cp "$2/lib/libevmone.so" build/lib/libevmone.so; rm -rf "$2" "$OUT/rebuild_extra.log"; ok=1
  else echo "BUILD FAIL (see rebuild_extra.log)"; FAIL=1; ok=0; fi
  sed -i "s/add_compile_options($1)/add_compile_options($VEC_FLAGS)/" CMakeLists.txt
  [ "$ok" = "1" ]
}
cp build/lib/libevmone.so /tmp/libevmone_vec.so

echo "== unpatched evmone at the pinned commit, option line $UNP_FLAGS =="
rm -rf /tmp/unp && git -c advice.detachedHead=false clone -q . /tmp/unp && for s in $(git config --file .gitmodules --get-regexp path | awk '{print $2}'); do rm -rf "/tmp/unp/$s"; cp -r "$s" "/tmp/unp/$s"; done && \
  sed -i "s/^project(evmone LANGUAGES CXX C)\$/project(evmone LANGUAGES CXX C)\nadd_compile_options($UNP_FLAGS)/" /tmp/unp/CMakeLists.txt
if grep -q "^add_compile_options($UNP_FLAGS)" /tmp/unp/CMakeLists.txt && \
   cmake -S /tmp/unp -B /tmp/unp/build -DCMAKE_BUILD_TYPE=Release > "$OUT/rebuild_unpatched.log" 2>&1 && \
   cmake --build /tmp/unp/build --target evmone -j2 >> "$OUT/rebuild_unpatched.log" 2>&1; then
  cp /tmp/unp/build/lib/libevmone.so /tmp/libevmone_unp.so; rm -f "$OUT/rebuild_unpatched.log"
  for r in 1 2 3; do
    run price_extra "$OUT/${P}_run${r}_std_unpatched.txt" ONLY_STD=1 EVMONE_LIB=/tmp/libevmone_unp.so
    run price_extra "$OUT/${P}_run${r}_std_patched.txt" ONLY_STD=1 EVMONE_LIB=/tmp/libevmone_vec.so
  done
else echo "BUILD FAIL (see rebuild_unpatched.log)"; FAIL=1; fi
rm -rf /tmp/unp

echo "== vector build ($V): extra cases =="
for r in 1 2 3; do run price_extra "$OUT/${P}_run${r}_extra_$V.txt" X=1; done
echo "== scalar fallback build: extra cases =="
rebuild "$FB_FLAGS" build_noavx2 && for r in 1 2 3; do run price_extra "$OUT/${P}_run${r}_extra_scalar.txt" X=1; done
cp /tmp/libevmone_vec.so build/lib/libevmone.so
BUILDS="$V scalar"
if [ -n "$NAT_FLAGS" ]; then
  echo "== native scalar build ($NAT_FLAGS) =="
  if rebuild "$NAT_FLAGS" build_native; then
    echo "ymm instructions: native scalar library $(objdump -d build/lib/libevmone.so | grep -c ymm), vector library $(objdump -d /tmp/libevmone_vec.so | grep -c ymm)"
    for r in 1 2 3; do
      run price_extra "$OUT/${P}_run${r}_extra_native.txt" X=1
      run price_bench "$OUT/${P}_run${r}_price_native.txt" X=1
      run gram_views "$OUT/${P}_run${r}_gram_native.txt" X=1
      run rowmacc_scaling "$OUT/${P}_run${r}_native.txt" X=1
    done
    BUILDS="$V scalar native"
  fi
  cp /tmp/libevmone_vec.so build/lib/libevmone.so
fi

echo "== gas tables and check lines =="
same() {   # label, reference file, files
  label=$1; REF=$2; shift 2; SAME=1; N=0
  for f in "$@"; do N=$((N + 1)); if [ -f "$f" ] && [ "$(det "$f")" = "$(det "$REF")" ]; then :; else echo "DIFFERENT   $(basename "$f")"; SAME=0; FAIL=1; fi; done
  [ "$SAME" = "1" ] && echo "identical   $label: $N files, sha256 $(det "$REF" | sha256sum | cut -d' ' -f1)"
}
L=""; for b in $BUILDS; do for r in 1 2 3; do L="$L $OUT/${P}_run${r}_extra_$b.txt"; done; done
same "price_extra, extra cases" "$OUT/${P}_run1_extra_$V.txt" $L
L=""; for b in unpatched patched; do for r in 1 2 3; do L="$L $OUT/${P}_run${r}_std_$b.txt"; done; done
same "price_extra, standard instructions on the unpatched and the patched library" "$OUT/${P}_run1_std_unpatched.txt" $L
if [ -n "$NAT_FLAGS" ]; then
  for t in price_ gram_ ""; do L=""; for r in 1 2 3; do L="$L $OUT/${P}_run${r}_${t}native.txt"; done
    same "native scalar build, ${t:-rowmacc_scaling}" "$OUT/${P}_run1_${t}native.txt" $L; done
fi
[ "$FAIL" = "0" ] && echo "*** EXTRA RUNS COMPLETE: the files of every part agree ***" || echo "*** INSPECT: a run failed or the files differ ***"
exit $FAIL
