#!/bin/bash
# ONNX Runtime 1.22.2 (MIT) static libraries + C headers, prebuilt as an xcframework
# (huggingface.co/csukuangfj/ios-onnxruntime). Used to run TripoSR on device and in the CLI.
set -euo pipefail
cd "$(dirname "$0")/../Vendor/ort"
B=https://huggingface.co/csukuangfj/ios-onnxruntime/resolve/main/1.22.2/onnxruntime.xcframework
for h in onnxruntime_c_api.h onnxruntime_float16.h cpu_provider_factory.h coreml_provider_factory.h; do
  [ -f include/$h ] || curl -sSfL -o include/$h "$B/Headers/$h"
done
get() { mkdir -p "$2"; [ -f "$2/libonnxruntime.a" ] || curl -sSfL -o "$2/libonnxruntime.a" "$B/$1/onnxruntime.a"; }
case "${1:-all}" in
  macos) get macos-arm64_x86_64 macos ;;
  ios) get ios-arm64 ios; get ios-arm64_x86_64-simulator sim ;;
  *) get macos-arm64_x86_64 macos; get ios-arm64 ios; get ios-arm64_x86_64-simulator sim ;;
esac
ls -la include */libonnxruntime.a
