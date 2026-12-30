$ErrorActionPreference = 'Stop'

$dataRoot = Join-Path (Split-Path (Split-Path $PSScriptRoot)) 'data'
$cremaRoot = Join-Path $dataRoot 'raw\crema_d'
$ravdessRoot = Join-Path $dataRoot 'raw\ravdess'
$ravdessExtracted = Join-Path $ravdessRoot 'audio_speech'

New-Item -ItemType Directory -Force -Path $cremaRoot | Out-Null
New-Item -ItemType Directory -Force -Path $ravdessRoot | Out-Null

$cremaRepo = Join-Path $cremaRoot 'repository'
Get-ChildItem -LiteralPath $cremaRoot -Filter '*.parquet' -File -ErrorAction SilentlyContinue |
    Where-Object Length -eq 0 |
    Remove-Item -Force

if ((Test-Path -LiteralPath $cremaRepo) -and -not (Test-Path -LiteralPath (Join-Path $cremaRepo '.git'))) {
    $resolvedRepo = [System.IO.Path]::GetFullPath($cremaRepo)
    $resolvedData = [System.IO.Path]::GetFullPath($dataRoot)
    if (-not $resolvedRepo.StartsWith($resolvedData, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove unexpected path: $resolvedRepo"
    }
    Remove-Item -LiteralPath $resolvedRepo -Recurse -Force
}

if (-not (Test-Path -LiteralPath (Join-Path $cremaRepo '.git'))) {
    $env:GIT_LFS_SKIP_SMUDGE = '1'
    & git clone --depth 1 --filter=blob:none --sparse 'https://gitlab.com/cs-cooper-lab/crema-d-mirror.git' $cremaRepo
    if ($LASTEXITCODE -ne 0) { throw 'CREMA-D repository clone failed.' }
    & git -C $cremaRepo sparse-checkout set AudioWAV docs
    if ($LASTEXITCODE -ne 0) { throw 'CREMA-D sparse checkout setup failed.' }
    & git -C $cremaRepo checkout
    if ($LASTEXITCODE -ne 0) { throw 'CREMA-D checkout failed.' }
    Remove-Item Env:GIT_LFS_SKIP_SMUDGE -ErrorAction SilentlyContinue
}

& git -C $cremaRepo lfs pull --include='AudioWAV/**'
if ($LASTEXITCODE -ne 0) { throw 'CREMA-D AudioWAV LFS download failed.' }

$cremaCount = (Get-ChildItem -LiteralPath (Join-Path $cremaRepo 'AudioWAV') -Filter '*.wav' -File).Count
if ($cremaCount -lt 7000) { throw "CREMA-D WAV file count is incomplete: $cremaCount" }

$downloads = @(
    @{
        Url = 'https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1'
        Output = Join-Path $ravdessRoot 'Audio_Speech_Actors_01-24.zip'
    }
)

foreach ($item in $downloads) {
    Write-Host "Downloading $($item.Output)"
    & curl.exe --location --fail --retry 5 --retry-delay 3 --continue-at - --output $item.Output $item.Url
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed: $($item.Url)"
    }
}

$ravdessZip = Join-Path $ravdessRoot 'Audio_Speech_Actors_01-24.zip'
$ravdessMd5 = (Get-FileHash -LiteralPath $ravdessZip -Algorithm MD5).Hash.ToLowerInvariant()
if ($ravdessMd5 -ne 'bc696df654c87fed845eb13823edef8a') {
    throw "RAVDESS checksum mismatch: $ravdessMd5"
}

if (-not (Test-Path -LiteralPath $ravdessExtracted)) {
    Expand-Archive -LiteralPath $ravdessZip -DestinationPath $ravdessExtracted
}

$manifest = Join-Path $dataRoot 'download_manifest.sha256'
Get-ChildItem -LiteralPath $dataRoot -Recurse -File |
    Where-Object { $_.Name -ne 'download_manifest.sha256' -and $_.FullName -notmatch '[\\/]\.git[\\/]' } |
    Sort-Object FullName |
    ForEach-Object {
        $hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        $relative = [System.IO.Path]::GetRelativePath($dataRoot, $_.FullName).Replace('\', '/')
        "$hash  $relative"
    } | Set-Content -LiteralPath $manifest -Encoding UTF8

Write-Host 'Dataset download and verification completed.'
