# Builds the llama2.c reference programs on Windows with Zig's C compiler.
#
#   bin\run.exe          Karpathy's run.c, unchanged except for the MinGW fix below.
#   bin\brettai_ref.exe  run.c + dump hooks + brettai_ref.c (prints JSON token IDs, activations, RNG values).
#
# Prerequisites: `winget install zig.zig`, and git (to clone llama2.c).
#
# Two small patches are applied to a *copy* of the sources in .\build (the clone stays pristine):
#   win-mingw.patch  llama2.c's win.c defines clock_gettime(), but Zig's MinGW headers already provide it,
#                    which is a "redefinition" compile error. The patch deletes win.c's copy.
#   dump.patch       adds BRETTAI_DUMP_HOOK(...) calls inside forward(), all behind #ifdef BRETTAI_DUMP,
#                    so run.exe (built without the define) behaves exactly like the original.
#
# Compiler flags, and why:
#   -O2                  optimized, but NOT -Ofast / -ffast-math: fast-math lets the compiler reorder float
#                        additions, which changes rounding. We want run.c's plain left-to-right sums,
#                        because BrettAI's C# loops add in that same order.
#   -ffp-contract=off    don't fuse a*b+c into one FMA instruction (FMA rounds once instead of twice,
#                        giving slightly different results than C#'s separate multiply and add).
#   -mcpu=baseline       generic x86-64, no AVX/FMA, for the same reason.
#   -Wno-incompatible-pointer-types  win.c passes uint32_t* where Windows expects DWORD*; harmless on x64.

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if (-not (Test-Path 'llama2.c')) {
    git clone --depth 1 https://github.com/karpathy/llama2.c
}

New-Item -ItemType Directory -Force build, bin | Out-Null
Copy-Item llama2.c/run.c, llama2.c/win.c, llama2.c/win.h build/ -Force

# Apply the patches to the copies. Inside a git repository, `git apply` resolves paths from the
# repository root, so we run it there and point --directory at our build folder.
$repoRoot = (Resolve-Path "$PSScriptRoot/../..").Path
git -C $repoRoot apply --directory=tools/llama2c/build tools/llama2c/win-mingw.patch tools/llama2c/dump.patch
if ($LASTEXITCODE -ne 0) { throw 'git apply failed' }

$flags = @('-O2', '-ffp-contract=off', '-target', 'x86_64-windows-gnu', '-mcpu=baseline', '-Wno-incompatible-pointer-types', '-Ibuild')

zig cc @flags -o bin/run.exe build/run.c build/win.c
zig cc @flags -o bin/brettai_ref.exe brettai_ref.c build/win.c

Write-Host 'Built bin\run.exe and bin\brettai_ref.exe'
