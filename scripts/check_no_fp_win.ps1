param(
    [Parameter(Mandatory = $true)]
    [string]$ObjDir
)

$ErrorActionPreference = "Stop"

# Locate llvm-objdump.exe or Visual Studio dumpbin.exe
$llvmObjdump = Get-Command "llvm-objdump.exe" -ErrorAction SilentlyContinue
$dumpbin     = Get-Command "dumpbin.exe" -ErrorAction SilentlyContinue

if (-not $dumpbin -and -not $llvmObjdump) {
    $cands = Get-ChildItem -Path "${env:ProgramFiles(x86)}\Microsoft Visual Studio","${env:ProgramFiles}\Microsoft Visual Studio" -Filter "dumpbin.exe" -Recurse -ErrorAction SilentlyContinue |
             Where-Object { $_.FullName -match "Hostx64\\x64\\dumpbin\.exe$" } |
             Select-Object -First 1
    if ($cands) { $dumpbin = $cands.FullName }
}

if (-not $dumpbin -and -not $llvmObjdump) {
    Write-Error "[FAIL] Neither dumpbin.exe nor llvm-objdump.exe found in PATH or Visual Studio."
    exit 1
}

$objs = Get-ChildItem -Path $ObjDir -Filter "*.obj" -Recurse
if ($objs.Count -lt 7) {
    Write-Error "[FAIL] Expected >= 7 normative .obj files in $ObjDir, found $($objs.Count)"
    exit 1
}

# Forbidden x87 / SSE / AVX scalar & packed floating-point arithmetic, comparisons & conversions
# (matching scripts/check_no_fp.sh: raw 128-bit memcpy/load register moves `movups`/`movdqu` and integer SIMD `pshufb`/`pxor` are permitted)
$fpRegex = '(?i)\b(v?(add|sub|mul|div|sqrt|rsqrt|rcp|min|max|cmp|ucomi|comi|fma\d*|fnma\d*|fms\d*)(ss|sd|ps|pd)|v?(cvtsi2s[sd]|cvtt?s[sd]2si|cvtps2pd|cvtpd2ps|cvtdq2p[sd]|cvttp[sd]2dq|cvtp[sd]2dq)|v?(movss|movsd)|fld\w*|fstp?\w*|faddp?|fsubr?p?|fmulp?|fdivr?p?)\b'

$checked = 0
foreach ($obj in $objs) {
    if ($llvmObjdump) {
        $asm = & $llvmObjdump.Source -d --no-show-raw-insn $obj.FullName
    } else {
        $asm = & $dumpbin /NOLOGO /DISASM:NOBYTES $obj.FullName
    }

    $hits = @()
    $hasPshufb = $false
    foreach ($line in $asm) {
        if ($line -match '^\s*[0-9A-Fa-f]+:\s+(\S+.*)$') {
            $ins = $Matches[1]
            if ($ins -match '\bpshufb\b') { $hasPshufb = $true }
            if ($ins -match $fpRegex) {
                $hits += $line.Trim()
            }
        }
    }

    if ($hits.Count -gt 0) {
        Write-Host "[FAIL] Floating-point instruction(s) detected in $($obj.Name):" -ForegroundColor Red
        $hits | Select-Object -First 10 | ForEach-Object { Write-Host "  $_" }
        exit 1
    }
    if ($obj.Name -match "gf256_ew_rlc") {
        Write-Host "[PASS] Zero FP instructions in $($obj.Name) (SSSE3 pshufb verified=$hasPshufb)"
    } else {
        Write-Host "[PASS] Zero FP instructions in $($obj.Name)"
    }
    $checked++
}

Write-Host "[OK] Checked $checked normative Windows x64 object file(s) — strictly integer-only."
