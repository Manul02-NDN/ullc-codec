#!/usr/bin/env bash
# Verifies that normative object files (ullc_normative) contain ZERO floating-point
# arithmetic or int<->float conversion instructions on ARM64 and x86_64, while permitting
# integer SIMD instructions (NEON / SSE2 / AVX2) and register moves for memcpy/memset.

set -euo pipefail

OBJ_ROOT="${1:-build/CMakeFiles/ullc_normative.dir}"

if [ ! -d "$OBJ_ROOT" ]; then
  echo "[check_no_fp] Object directory not found: $OBJ_ROOT" >&2
  exit 1
fi

OBJDUMP=""
for cand in llvm-objdump objdump "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/llvm-objdump"; do
  if command -v "$cand" >/dev/null 2>&1 || [ -x "$cand" ]; then
    OBJDUMP="$cand"
    break
  fi
done

if [ -z "$OBJDUMP" ]; then
  echo "[check_no_fp] Neither llvm-objdump nor objdump found" >&2
  exit 1
fi

# ARM64 scalar/vector FP mnemonics + x86_64 scalar/packed SSE/AVX/x87 FP mnemonics
FP_REGEX='^[[:space:]]*[0-9a-f]+:.*[[:space:]](fadd|fsub|fmul|fdiv|fmadd|fmsub|fnmul|fnmadd|fneg|fabs|fsqrt|fcvt[a-z]*|scvtf|ucvtf|fcmp[a-z]*|fccmp[a-z]*|fcsel|frint[a-z]*|fmin[a-z]*|fmax[a-z]*|v?(add|sub|mul|div|sqrt|min|max|rcp|rsqrt|cmp|ucomi|comi)(ss|sd|ps|pd)|v?cvtsi2s(s|d)|v?cvtt?s(s|d)2si|v?cvtps2pd|v?cvtpd2ps|v?fmadd[0-9]+(ss|sd|ps|pd)|fld|fstp?|faddp|fmulp|fsubp|fdivp)\b'

found_objs=0
failed=0

while IFS= read -r -d '' obj; do
  found_objs=$((found_objs + 1))
  disasm="$("$OBJDUMP" -d "$obj")"
  if printf '%s\n' "$disasm" | grep -E -n "$FP_REGEX" >/tmp/ullc_fp_hits.txt 2>/dev/null; then
    echo "[FAIL] Floating-point instruction(s) detected in normative object: $obj" >&2
    head -n 20 /tmp/ullc_fp_hits.txt >&2
    failed=1
  else
    echo "[PASS] Zero FP instructions in $(basename "$obj")"
  fi
done < <(find "$OBJ_ROOT" -type f \( -name "*.o" -o -name "*.obj" \) -print0)

rm -f /tmp/ullc_fp_hits.txt

if [ "$found_objs" -eq 0 ]; then
  echo "[check_no_fp] No object files found under $OBJ_ROOT" >&2
  exit 1
fi

if [ "$failed" -ne 0 ]; then
  exit 1
fi

echo "[OK] Checked $found_objs normative object file(s) — strictly integer-only."
