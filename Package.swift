// swift-tools-version:5.9
import PackageDescription
import Foundation

// The same MonsterCore sources are compiled into the iOS app (see project.yml).
// This package only exists so CI can run the generator on macOS and validate its output.
// ONNX Runtime (static, MIT) is fetched by tools/fetch-ort.sh into Vendor/ort.
let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().path
let package = Package(
    name: "MonsterForge",
    platforms: [.macOS(.v13)],
    targets: [
        .target(name: "COrt", path: "Vendor/ort", sources: ["shim.c"], publicHeadersPath: "include",
                linkerSettings: [.unsafeFlags(["-L\(root)/Vendor/ort/macos"]), .linkedLibrary("onnxruntime"),
                                 .linkedLibrary("c++"), .linkedFramework("CoreML"), .linkedFramework("Foundation")]),
        .executableTarget(name: "mfcli", dependencies: ["COrt"], path: "Sources", sources: ["MonsterCore", "CLI"],
                          swiftSettings: [.unsafeFlags(["-Ounchecked"])])
    ]
)
