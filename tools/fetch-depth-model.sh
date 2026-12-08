#!/bin/bash
# Downloads Apple's Core ML build of Depth Anything V2 (small, Float16, Apache-2.0) into App/Models.
# Not kept in git (about 50 MB); CI fetches it before building.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=App/Models/DepthAnythingV2SmallF16.mlpackage
BASE=https://huggingface.co/apple/coreml-depth-anything-v2-small/resolve/main/DepthAnythingV2SmallF16.mlpackage
if [ -f "$DEST/Data/com.apple.CoreML/weights/weight.bin" ]; then echo "model present"; exit 0; fi
mkdir -p "$DEST/Data/com.apple.CoreML/weights"
curl -fsSL "$BASE/Manifest.json" -o "$DEST/Manifest.json"
curl -fsSL "$BASE/Data/com.apple.CoreML/model.mlmodel" -o "$DEST/Data/com.apple.CoreML/model.mlmodel"
curl -fsSL "$BASE/Data/com.apple.CoreML/weights/weight.bin" -o "$DEST/Data/com.apple.CoreML/weights/weight.bin"
du -sh "$DEST"
