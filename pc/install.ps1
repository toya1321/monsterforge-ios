# MonsterForge PC installer: ComfyUI portable (NVIDIA, CUDA 13) + Pixal3D / TRELLIS.2 models
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$cu = Join-Path $root "ComfyUI_windows_portable"
$tmp = Join-Path $root "_download"
New-Item -ItemType Directory -Force $tmp | Out-Null

function Get-File($url, $out) {
    if (Test-Path $out) { Write-Host "  済み: $(Split-Path -Leaf $out)"; return }
    Write-Host "  ダウンロード: $(Split-Path -Leaf $out)"
    $part = "$out.part"
    & curl.exe -L --fail --retry 5 --retry-delay 5 -C - -o $part $url
    if ($LASTEXITCODE -ne 0) { throw "ダウンロードに失敗しました: $url" }
    Move-Item -Force $part $out
}

Write-Host "=== MonsterForge PC セットアップ ===" -ForegroundColor Cyan
try { $gpu = (& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader) 2>$null } catch { $gpu = $null }
if ($gpu) { Write-Host "GPU: $gpu" } else { Write-Host "!! NVIDIAのGPUが見つかりません(ドライバを最新にしてください)" -ForegroundColor Yellow }
$free = (Get-PSDrive (Split-Path -Qualifier $root).TrimEnd(':')).Free / 1GB
Write-Host ("空き容量: {0:N0} GB (必要: 約30GB)" -f $free)
if ($free -lt 25) { Write-Host "!! 空き容量が足りない可能性があります" -ForegroundColor Yellow }

# 1. ComfyUI portable
if (-not (Test-Path (Join-Path $cu "ComfyUI\main.py"))) {
    Write-Host "`n[1/4] ComfyUI (ポータブル版) を入れます" -ForegroundColor Cyan
    Get-File "https://www.7-zip.org/a/7zr.exe" (Join-Path $tmp "7zr.exe")
    Get-File "https://github.com/Comfy-Org/ComfyUI/releases/latest/download/ComfyUI_windows_portable_nvidia.7z" (Join-Path $tmp "ComfyUI_windows_portable_nvidia.7z")
    Write-Host "  展開中(数分かかります)..."
    & (Join-Path $tmp "7zr.exe") x -y "-o$root" (Join-Path $tmp "ComfyUI_windows_portable_nvidia.7z") | Out-Null
    if (-not (Test-Path (Join-Path $cu "ComfyUI\main.py"))) { throw "ComfyUIの展開に失敗しました" }
} else {
    Write-Host "`n[1/4] ComfyUI は入っています" -ForegroundColor Cyan
}
$py = Join-Path $cu "python_embeded\python.exe"

# 2. python packages the rigger needs (normally already included)
Write-Host "`n[2/4] 部品の確認" -ForegroundColor Cyan
# Windows PowerShell treats anything a program writes to stderr as an error under "Stop" (a failed import,
# pip's warnings): run these checks with errors allowed and look at the exit code only
function Ensure-Py($mod, $pkg) {
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $py -s -c "import $mod" 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  インストール: $pkg"
        & $py -s -m pip install $pkg.Split(" ") 2>&1 | ForEach-Object { "$_" } | Select-String -NotMatch "^WARNING|^\[notice\]" | Out-Host
        & $py -s -c "import $mod" 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) { Write-Host "  !! $pkg を入れられませんでした(その機能は簡易版で動きます)" -ForegroundColor Yellow }
    } else { Write-Host "  済み: $pkg" }
    $ErrorActionPreference = $old
}
Ensure-Py "numpy, scipy, PIL" "numpy scipy pillow"
Ensure-Py "skimage" "scikit-image"
Ensure-Py "onnxruntime" "onnxruntime"
Ensure-Py "xatlas" "xatlas"   # game model: UV layout
# body-part recognition (DWPose, Apache-2.0)
$dw = Join-Path $root "models\dwpose\dw-ll_ucoco_384.onnx"
if (-not (Test-Path $dw)) {
    New-Item -ItemType Directory -Force -Path (Split-Path $dw) | Out-Null
    Get-File "https://huggingface.co/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx" $dw
}
# what is in the picture (WD ViT Tagger v3, Apache-2.0)
$wd = Join-Path $root "models\wdtagger"
New-Item -ItemType Directory -Force -Path $wd | Out-Null
foreach ($f in @("model.onnx", "selected_tags.csv")) {
    Get-File "https://huggingface.co/SmilingWolf/wd-vit-tagger-v3/resolve/main/$f" (Join-Path $wd $f)
}

# 3. models
Write-Host "`n[3/4] AIモデルのダウンロード(合計 約15GB。途中で止まっても再実行で続きから)" -ForegroundColor Cyan
$hf = "https://huggingface.co/Comfy-Org"
$models = @(
    @("vae", "trellis_2_texture_vae_bf16.safetensors", "$hf/Pixal3D/resolve/main/vae/trellis_2_texture_vae_bf16.safetensors"),
    @("vae", "trellis_2_shape_vae_bf16.safetensors", "$hf/Pixal3D/resolve/main/vae/trellis_2_shape_vae_bf16.safetensors"),
    @("clip_vision", "dino_v3_L_naf_fp32.safetensors", "$hf/Pixal3D/resolve/main/clip_vision/dino_v3_L_naf_fp32.safetensors"),
    @("background_removal", "birefnet.safetensors", "$hf/BiRefNet/resolve/main/background_removal/birefnet.safetensors"),
    @("geometry_estimation", "moge_2_vitl_normal_fp16.safetensors", "$hf/MoGe/resolve/main/geometry_estimation/moge_2_vitl_normal_fp16.safetensors"),
    @("diffusion_models", "pixal3d_int8_convrot.safetensors", "$hf/Pixal3D/resolve/main/diffusion_models/pixal3d_int8_convrot.safetensors"),
    @("diffusion_models", "pixal3d_multiview_int8_convrot.safetensors", "$hf/Pixal3D/resolve/main/diffusion_models/pixal3d_multiview_int8_convrot.safetensors"),
    @("upscale_models", "RealESRGAN_x4plus_anime_6B.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth")
)
$ans = if (Test-Path (Join-Path $cu "ComfyUI\models\diffusion_models\pixal3d_int8_convrot.safetensors")) { "n" } else { Read-Host "TRELLIS.2 (1枚用のもう一つのAI, +4.9GB) も入れますか? [y/N]" }
if ($ans -match '^[yY]') {
    $models += ,@("diffusion_models", "trellis_2_int8_convrot.safetensors", "$hf/TRELLIS.2/resolve/main/diffusion_models/trellis_2_int8_convrot.safetensors")
}
$ans2 = if (Test-Path (Join-Path $cu "ComfyUI\models\checkpoints\animagine-xl-4.0-opt.safetensors")) { "y" } else { Read-Host "顔をアニメ調3Dゲームの質感に描き直すAI (Animagine XL 4.0 + ControlNet, 約9.5GB) を入れますか? [Y/n]" }
if ($ans2 -notmatch '^[nN]') {
    $models += ,@("checkpoints", "animagine-xl-4.0-opt.safetensors", "https://huggingface.co/cagliostrolab/animagine-xl-4.0/resolve/main/animagine-xl-4.0-opt.safetensors")
    $models += ,@("controlnet", "xinsir_union_promax.safetensors", "https://huggingface.co/xinsir/controlnet-union-sdxl-1.0/resolve/main/diffusion_pytorch_model_promax.safetensors")
}
foreach ($m in $models) {
    $dir = Join-Path $cu ("ComfyUI\models\" + $m[0])
    New-Item -ItemType Directory -Force $dir | Out-Null
    Get-File $m[2] (Join-Path $dir $m[1])
}

# 4. MonsterForge.exe (small launcher compiled with the C# compiler that ships with Windows) + desktop shortcut
Write-Host "`n[4/4] アプリ(MonsterForge.exe)を作成" -ForegroundColor Cyan
$csc = Get-ChildItem "$env:WINDIR\Microsoft.NET\Framework64\v4*\csc.exe" -ErrorAction SilentlyContinue | Select-Object -Last 1
$exe = Join-Path $root "MonsterForge.exe"
if ($csc) {
    & $csc.FullName /nologo /codepage:65001 /target:winexe /optimize "/out:$exe" "/win32icon:$(Join-Path $root 'app\icon.ico')" /r:System.Windows.Forms.dll (Join-Path $root "launcher.cs") | Out-Null
}
$target = if (Test-Path $exe) { $exe } else { Join-Path $cu "python_embeded\pythonw.exe" }
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut((Join-Path ([Environment]::GetFolderPath("Desktop")) "MonsterForge PC.lnk"))
$lnk.TargetPath = $target
if ($target -notlike "*MonsterForge.exe") { $lnk.Arguments = "-s `"$(Join-Path $root 'monsterforge_pc.py')`" --window" }
$lnk.WorkingDirectory = $root
$lnk.IconLocation = (Join-Path $root "app\icon.ico")
$lnk.Save()

Remove-Item -Recurse -Force (Join-Path $tmp "ComfyUI_windows_portable_nvidia.7z") -ErrorAction SilentlyContinue
Write-Host "`n完了! デスクトップの「MonsterForge PC」(またはこのフォルダの MonsterForge.exe)で起動します。" -ForegroundColor Green
