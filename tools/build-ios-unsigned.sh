#!/bin/bash
# Builds an unsigned arm64 IPA for SideStore re-signing (same approach as dead-city-japan-ios).
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Darwin ]]; then echo 'requires macOS + Xcode' >&2; exit 1; fi
command -v xcodegen >/dev/null || brew install xcodegen
mkdir -p build/stage/Payload
xcodegen generate
xcodebuild -project MonsterForge.xcodeproj -scheme MonsterForge -configuration Release \
  -destination 'generic/platform=iOS' -sdk iphoneos -derivedDataPath "$PWD/build/DerivedData" \
  CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY= DEVELOPMENT_TEAM= \
  ARCHS=arm64 ONLY_ACTIVE_ARCH=NO build 2>&1 | tee build/xcodebuild.log | grep -E "error:|warning: .*deprecated|BUILD" || true
test "${PIPESTATUS[0]}" -eq 0
APP="$PWD/build/DerivedData/Build/Products/Release-iphoneos/MonsterForge.app"
test -d "$APP"
find "$APP" -type d -name _CodeSignature -prune -exec rm -rf {} +
find "$APP" -name embedded.mobileprovision -delete
xcrun lipo "$APP/MonsterForge" -verify_arch arm64
ditto "$APP" build/stage/Payload/MonsterForge.app
OUT="$PWD/build/MonsterForge-unsigned.ipa"
(cd build/stage && zip -qry "$OUT" Payload)
unzip -tq "$OUT"
shasum -a 256 "$OUT" > build/SHA256SUMS.txt
echo "IPA: $OUT"
