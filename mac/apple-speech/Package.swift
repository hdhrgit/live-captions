// swift-tools-version:6.0
// Apple speech server for captions-dvr: streams audio from the relay into
// macOS 26's on-device SpeechAnalyzer (SpeechTranscriber) and streams the
// results back. Build: swift build -c release (Xcode 26 or its Command Line
// Tools, macOS 26 SDK). Install: ./install.sh
import PackageDescription

let package = Package(
    name: "apple-speech",
    platforms: [.macOS("26.0")],
    targets: [
        .executableTarget(name: "apple-speech", path: "Sources/apple-speech")
    ],
    swiftLanguageModes: [.v5]
)
