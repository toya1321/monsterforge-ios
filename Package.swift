// swift-tools-version:5.9
import PackageDescription

// The same MonsterCore sources are compiled into the iOS app (see project.yml).
// This package only exists so CI can run the generator on macOS and validate its output.
let package = Package(
    name: "MonsterForge",
    platforms: [.macOS(.v13)],
    targets: [
        .executableTarget(name: "mfcli", path: "Sources", sources: ["MonsterCore", "CLI"],
                          swiftSettings: [.unsafeFlags(["-Ounchecked"])])
    ]
)
