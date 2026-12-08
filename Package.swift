// swift-tools-version:5.9
import PackageDescription

// The same MonsterCore sources are compiled into the iOS app (see project.yml).
// This package only exists so CI can run the generator on macOS and validate its output.
let package = Package(
    name: "MonsterForge",
    platforms: [.macOS(.v13)],
    dependencies: [
        .package(url: "https://github.com/microsoft/onnxruntime-swift-package-manager", from: "1.20.0")
    ],
    targets: [
        .executableTarget(name: "mfcli", dependencies: [.product(name: "onnxruntime", package: "onnxruntime-swift-package-manager")],
                          path: "Sources", sources: ["MonsterCore", "CLI"],
                          swiftSettings: [.unsafeFlags(["-Ounchecked"])])
    ]
)
