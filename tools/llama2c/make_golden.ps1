# Regenerates the llama2.c golden reference files in tests/golden/llama2c/ using bin\brettai_ref.exe.
# Run build.ps1 first, and download the models into models/ (see README).
#
# Requires PowerShell 7+ (pwsh) for UTF-8 file output without a byte-order mark.

$ErrorActionPreference = 'Stop'
# brettai_ref.exe writes UTF-8; tell PowerShell so it doesn't decode the output with the console code page.
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
Set-Location $repo   # relative paths below keep machine-specific folders out of the golden files
$ref = Join-Path $PSScriptRoot 'bin/brettai_ref.exe'
$models = 'models'
$tokenizer = 'models/tokenizer.bin'
$out = Join-Path $repo 'tests/golden/llama2c'
New-Item -ItemType Directory -Force $out | Out-Null

# Prompts go through a temp file ("@file") so non-ASCII text reaches the C program as UTF-8.
$tmp = New-Item -ItemType Directory -Force (Join-Path ([IO.Path]::GetTempPath()) 'brettai-golden')
function Get-PromptArg([string] $text) {
    $file = Join-Path $tmp ("prompt-" + [guid]::NewGuid() + ".txt")
    [IO.File]::WriteAllText($file, $text, [Text.UTF8Encoding]::new($false))
    return "@$file"
}

function Save-Json([string] $name, [string[]] $jsonLines) {
    $path = Join-Path $out $name
    [IO.File]::WriteAllText($path, ($jsonLines -join "`n") + "`n", [Text.UTF8Encoding]::new($false))
    Write-Host "wrote $path"
}

# ---- 1. Tokenizer: run.c encode() (with BOS, as generate() calls it) for a set of prompts ----
$prompts = @(
    'Once upon a time',
    '',
    'Hello, world!',
    'x',
    '  two leading spaces',
    "Line one`nLine two",
    'Tom''s dog said "hi" (twice).',
    'The year 2024 had 366 days.',
    'café naïve façade',
    '日本語のテキスト',
    'emoji 😀 test 🦙',
    'Lily and Ben played in the park. They saw a big, red ball!'
)
$encoded = @()
foreach ($p in $prompts) {
    $encoded += (& $ref encode 'models/stories15M.bin' $tokenizer (Get-PromptArg $p))
}
Save-Json 'encode.json' (@('[') + (($encoded | ForEach-Object { "  $_" }) -join ",`n") + @(']'))

# ---- 2. Generation: run.c generate() token ids ----
function Save-Generation([string] $name, [string] $model, [string] $prompt, [int] $steps, [string] $temperature, [string] $topp, [string] $seed) {
    $json = & $ref generate "models/$model" $tokenizer (Get-PromptArg $prompt) $steps $temperature $topp $seed
    Save-Json $name @($json)
}
Save-Generation 'stories15M_greedy.json'        'stories15M.bin' 'Once upon a time' 200 0   0.9 1
Save-Generation 'stories15M_greedy_empty.json'  'stories15M.bin' ''                 256 0   0.9 1
Save-Generation 'stories15M_topp_seed42.json'   'stories15M.bin' 'Once upon a time' 256 0.8 0.9 42
Save-Generation 'stories15M_mult_seed7.json'    'stories15M.bin' 'Lily and Ben'     256 1.0 1.0 7
if (Test-Path (Join-Path $models 'stories42M.bin')) {
    Save-Generation 'stories42M_greedy.json'    'stories42M.bin' 'Once upon a time' 200 0   0.9 1
}
if (Test-Path (Join-Path $models 'stories110M.bin')) {
    Save-Generation 'stories110M_greedy.json'   'stories110M.bin' 'Once upon a time' 200 0  0.9 1
}

# ---- 3. RNG sequence ----
Save-Json 'rng.json' @(& $ref rng 42 10)

Remove-Item -Recurse -Force $tmp
