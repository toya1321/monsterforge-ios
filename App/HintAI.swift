import Foundation
#if canImport(FoundationModels)
import FoundationModels
#endif

/// Reads the free-text note about the picture with Apple's on-device language model (Apple
/// Intelligence, iOS 26+) and turns it into the keywords the rigger understands.
/// Returns nil when the model is not available (older iOS, Apple Intelligence off, …).
enum HintAI {
    static func interpret(_ text: String) async -> String? {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return nil }
        #if canImport(FoundationModels)
        if #available(iOS 26.0, *) {
            return await interpret26(t)
        }
        #endif
        return nil
    }

    static var available: Bool {
        #if canImport(FoundationModels)
        if #available(iOS 26.0, *) {
            if case .available = SystemLanguageModel.default.availability { return true }
        }
        #endif
        return false
    }
}

#if canImport(FoundationModels)
@available(iOS 26.0, *)
@Generable
struct MonsterParts {
    @Guide(description: "The monster has wings")
    var hasWings: Bool
    @Guide(description: "The text explicitly says it has no wings")
    var saysNoWings: Bool
    @Guide(description: "The monster has tentacles")
    var hasTentacles: Bool
    @Guide(description: "The monster has a tail")
    var hasTail: Bool
    @Guide(description: "The monster has arms or hands")
    var hasArms: Bool
    @Guide(description: "The text explicitly says it has no arms")
    var saysNoArms: Bool
    @Guide(description: "The text explicitly says it has no legs")
    var saysNoLegs: Bool
    @Guide(description: "How it walks: one of biped, quadruped, insect, none. Use none if the text does not say.")
    var gait: String
}

@available(iOS 26.0, *)
extension HintAI {
    static func interpret26(_ text: String) async -> String? {
        guard case .available = SystemLanguageModel.default.availability else { return nil }
        let session = LanguageModelSession(instructions: """
            You read a short note (usually Japanese) describing a monster picture and report which body \
            parts it has. Only report what the note says or clearly implies; when unsure, answer false or none.
            """)
        do {
            let r = try await session.respond(to: text, generating: MonsterParts.self).content
            var k: [String] = []
            if r.saysNoWings { k.append("翼なし") } else if r.hasWings { k.append("翼") }
            if r.hasTentacles { k.append("触手") }
            if r.hasTail { k.append("尻尾") }
            if r.saysNoArms { k.append("腕なし") } else if r.hasArms { k.append("腕") }
            if r.saysNoLegs { k.append("脚なし") }
            switch r.gait.lowercased() {
            case "biped": k.append("二足")
            case "quadruped": k.append("4本足")
            case "insect": k.append("6本足")
            default: break
            }
            return k.isEmpty ? nil : k.joined(separator: " ")
        } catch {
            return nil
        }
    }
}
#endif
