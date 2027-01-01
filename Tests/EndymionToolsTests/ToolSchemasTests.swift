import Foundation
import Testing
@testable import EndymionTools

@Suite("Endymion Tool Catalog & Strict Validation", .timeLimit(.minutes(1)))
struct ToolSchemasTests {
    private let decoder = ToolArgumentDecoder()

    @Test("Tool catalog exposes 7 tools offline and 8 tools online, omitting fetch_latest_docs offline")
    func catalogOfflineVsOnline() throws {
        let offlineSpecs = EndymionToolCatalog.toolSpecs(includeOnlineTools: false)
        let onlineSpecs = EndymionToolCatalog.toolSpecs(includeOnlineTools: true)

        #expect(offlineSpecs.count == 7)
        #expect(onlineSpecs.count == 8)
        #expect(JSONSerialization.isValidJSONObject(offlineSpecs))
        #expect(JSONSerialization.isValidJSONObject(onlineSpecs))

        let offlineNames = try offlineSpecs.map { spec -> String in
            #expect(spec["type"] as? String == "function")
            let fn = try #require(spec["function"] as? [String: any Sendable])
            let params = try #require(fn["parameters"] as? [String: any Sendable])
            #expect(params["type"] as? String == "object")
            #expect(params["additionalProperties"] as? Bool == false)
            return try #require(fn["name"] as? String)
        }

        let onlineNames = try onlineSpecs.map { spec -> String in
            let fn = try #require(spec["function"] as? [String: any Sendable])
            return try #require(fn["name"] as? String)
        }

        #expect(!offlineNames.contains(EndymionToolName.fetchLatestDocs.rawValue))
        #expect(onlineNames.contains(EndymionToolName.fetchLatestDocs.rawValue))
        #expect(Set(onlineNames) == Set(EndymionToolName.allCases.map(\.rawValue)))
    }

    @Test("Every JSON schema stays in exact lockstep with its decoder allowed and required keys")
    func schemaDecoderKeyParity() throws {
        let pairs: [(EndymionToolName, Set<String>, Set<String>)] = [
            (.readLearnerProfile, ReadLearnerProfileArguments.allowedJSONKeys, ReadLearnerProfileArguments.requiredJSONKeys),
            (.updateLearnerPreference, UpdateLearnerPreferenceArguments.allowedJSONKeys, UpdateLearnerPreferenceArguments.requiredJSONKeys),
            (.getConceptState, GetConceptStateArguments.allowedJSONKeys, GetConceptStateArguments.requiredJSONKeys),
            (.recordLearningEvent, RecordLearningEventArguments.allowedJSONKeys, RecordLearningEventArguments.requiredJSONKeys),
            (.searchStudySources, SearchStudySourcesArguments.allowedJSONKeys, SearchStudySourcesArguments.requiredJSONKeys),
            (.emitVisualArtifact, EmitVisualArtifactArguments.allowedJSONKeys, EmitVisualArtifactArguments.requiredJSONKeys),
            (.verifyCodeSnippet, VerifyCodeSnippetArguments.allowedJSONKeys, VerifyCodeSnippetArguments.requiredJSONKeys),
            (.fetchLatestDocs, FetchLatestDocsArguments.allowedJSONKeys, FetchLatestDocsArguments.requiredJSONKeys)
        ]

        for (toolName, allowedKeys, requiredKeys) in pairs {
            let schema = EndymionToolCatalog.schema(for: toolName)
            #expect(schema.toolName == toolName)
            #expect(Set(schema.function.parameters.properties.keys) == allowedKeys)
            #expect(Set(schema.function.parameters.required) == requiredKeys)
            #expect(schema.function.parameters.additionalProperties == false)

            // Verify Codable round-trip preserves exact schema structure.
            let encoded = try JSONEncoder().encode(schema)
            let roundTripped = try JSONDecoder().decode(ToolJSONSchema.self, from: encoded)
            #expect(roundTripped == schema)
        }
    }

    @Test("Valid payloads decode cleanly across all 8 typed tools")
    func validPayloadsDecodeAllEightTools() throws {
        let readCall = try decoder.decodeCall(name: "read_learner_profile", argumentsJSON: "{}")
        #expect(readCall == .readLearnerProfile(ReadLearnerProfileArguments()))

        let updateCall = try decoder.decodeCall(
            name: "update_learner_preference",
            argumentsJSON: """
            {"field":"pacing_mode","value":"socratic","reason":"Learner requested more check-in questions"}
            """
        )
        #expect(updateCall == .updateLearnerPreference(
            UpdateLearnerPreferenceArguments(
                field: .pacingMode,
                value: "socratic",
                reason: "Learner requested more check-in questions"
            )
        ))

        let conceptCall = try decoder.decodeCall(
            name: "get_concept_state",
            argumentsJSON: #"{"concept_query":"raft split brain"}"#
        )
        #expect(conceptCall == .getConceptState(GetConceptStateArguments(conceptQuery: "raft split brain")))

        let eventCall = try decoder.decodeCall(
            name: "record_learning_event",
            argumentsJSON: """
            {
                "concept_id": "mutex-vs-semaphore",
                "phase": "active_check",
                "outcome": "misconception",
                "learner_confidence": 3,
                "misconception": "Assumed binary semaphore enforces ownership",
                "analogy_that_clicked": "Bathroom key with owner badge vs token basket"
            }
            """
        )
        #expect(eventCall == .recordLearningEvent(
            RecordLearningEventArguments(
                conceptID: "mutex-vs-semaphore",
                phase: .activeCheck,
                outcome: .misconception,
                learnerConfidence: 3,
                misconception: "Assumed binary semaphore enforces ownership",
                analogyThatClicked: "Bathroom key with owner badge vs token basket"
            )
        ))

        // Omit top_k to verify default of 5.
        let searchCall = try decoder.decodeCall(
            name: "search_study_sources",
            argumentsJSON: #"{"query":"Swift actors reentrancy","domain":"concurrency"}"#
        )
        #expect(searchCall == .searchStudySources(
            SearchStudySourcesArguments(
                query: "Swift actors reentrancy",
                domain: "concurrency",
                toolVersion: nil,
                topK: 5
            )
        ))

        let artifactCall = try decoder.decodeCall(
            name: "emit_visual_artifact",
            argumentsJSON: """
            {"kind":"memory_layout","title":"Stack vs Heap","body":"[sp] -> frame 0\\n[heap] -> box"}
            """
        )
        if case .emitVisualArtifact(let args) = artifactCall {
            #expect(args.artifact == VisualArtifact(
                kind: .memoryLayout,
                title: "Stack vs Heap",
                body: "[sp] -> frame 0\n[heap] -> box"
            ))
        } else {
            Issue.record("Expected emitVisualArtifact case")
        }

        let verifyCall = try decoder.decodeCall(
            name: "verify_code_snippet",
            argumentsJSON: #"{"language":"swift","code":"print(42)","expected_output":"42"}"#
        )
        #expect(verifyCall == .verifyCodeSnippet(
            VerifyCodeSnippetArguments(language: .swift, code: "print(42)", expectedOutput: "42")
        ))

        let docsCall = try decoder.decodeCall(
            name: "fetch_latest_docs",
            argumentsJSON: """
            {"url_or_query":"https://docs.swift.org/swift-book/","tool_name":"Swift","tool_version":"6.2"}
            """,
            includeOnlineTools: true
        )
        #expect(docsCall == .fetchLatestDocs(
            FetchLatestDocsArguments(
                urlOrQuery: "https://docs.swift.org/swift-book/",
                toolName: "Swift",
                toolVersion: "6.2"
            )
        ))
    }

    @Test("Unknown JSON keys are strictly rejected with actionable retry guidance")
    func unknownKeysRejected() throws {
        do {
            _ = try decoder.decode(ReadLearnerProfileArguments.self, fromJSON: #"{"extra":true}"#)
            Issue.record("Expected unknown key to fail decoding")
        } catch let error as ToolArgumentError {
            #expect(error == .unknownKeys(tool: .readLearnerProfile, keys: ["extra"], allowedKeys: []))
            #expect(error.retryPromptMessage.contains("extra"))
            #expect(error.retryPromptMessage.contains("read_learner_profile"))
        }

        do {
            _ = try decoder.decode(
                VerifyCodeSnippetArguments.self,
                fromJSON: #"{"language":"python","code":"print(1)","timeout":99}"#
            )
            Issue.record("Expected unknown key 'timeout' to fail decoding")
        } catch let error as ToolArgumentError {
            #expect(error == .unknownKeys(
                tool: .verifyCodeSnippet,
                keys: ["timeout"],
                allowedKeys: ["code", "expected_output", "language"]
            ))
            #expect(error.retryPromptMessage.contains("timeout"))
        }
    }

    @Test("Invalid learnerConfidence values (0, 4, -1) are rejected while 1...3 and nil pass")
    func learnerConfidenceBounds() throws {
        for invalid in [0, 4, -1, 99] {
            let json = """
            {"concept_id":"wal","phase":"active_check","outcome":"correct","learner_confidence":\(invalid)}
            """
            do {
                _ = try decoder.decode(RecordLearningEventArguments.self, fromJSON: json)
                Issue.record("Expected learner_confidence=\(invalid) to fail validation")
            } catch let error as ToolArgumentError {
                guard case .validationFailed(let tool, let field, _) = error else {
                    Issue.record("Unexpected error: \(error)")
                    continue
                }
                #expect(tool == .recordLearningEvent)
                #expect(field == "learner_confidence")
            }
        }

        for valid in [1, 2, 3] {
            let json = """
            {"concept_id":"wal","phase":"active_check","outcome":"correct","learner_confidence":\(valid)}
            """
            let decoded = try decoder.decode(RecordLearningEventArguments.self, fromJSON: json)
            #expect(decoded.learnerConfidence == valid)
        }

        let omitted = try decoder.decode(
            RecordLearningEventArguments.self,
            fromJSON: #"{"concept_id":"wal","phase":"diagnose_prior","outcome":"partial"}"#
        )
        #expect(omitted.learnerConfidence == nil)
    }

    @Test("top_k outside 1...20 is rejected while boundary values 1 and 20 pass")
    func topKBounds() throws {
        for invalid in [-1, 0, 21, 100] {
            let json = #"{"query":"b-tree","top_k":\#(invalid)}"#
            #expect(throws: ToolArgumentError.self) {
                try decoder.decode(SearchStudySourcesArguments.self, fromJSON: json)
            }
        }

        let minArgs = try decoder.decode(SearchStudySourcesArguments.self, fromJSON: #"{"query":"b-tree","top_k":1}"#)
        let maxArgs = try decoder.decode(SearchStudySourcesArguments.self, fromJSON: #"{"query":"b-tree","top_k":20}"#)
        #expect(minArgs.topK == 1)
        #expect(maxArgs.topK == 20)
    }

    @Test("Disallowed learner profile field is rejected with the full allowed enum list")
    func invalidLearnerPreferenceFieldRejected() throws {
        let json = #"{"field":"vark_style","value":"visual","reason":"invalid axis"}"#
        do {
            _ = try decoder.decode(UpdateLearnerPreferenceArguments.self, fromJSON: json)
            Issue.record("Expected invalid learner preference field to fail")
        } catch let error as ToolArgumentError {
            guard case .invalidEnumValue(let tool, let field, let allowed) = error else {
                Issue.record("Expected invalidEnumValue, got \(error)")
                return
            }
            #expect(tool == .updateLearnerPreference)
            #expect(field == "field")
            #expect(Set(allowed) == Set(LearnerPreferenceField.allCases.map(\.rawValue)))
            #expect(error.retryPromptMessage.contains("pacing_mode"))
        }
    }

    @Test("update_learner_preference validates discrete enum values per field matching EndymionMemory")
    func learnerPreferenceValueValidationPerField() throws {
        let validCases: [(LearnerPreferenceField, [String])] = [
            (.abstractionDirection, ["bottom_up", "top_down"]),
            (.pacingMode, ["socratic", "guided", "rapid_review"]),
            (.depthTarget, ["practical_intuition", "engineering_implementation", "cs_rigor_and_proofs"]),
            (.cognitiveBudget, ["short", "deep_focus"]),
            (.anchorDomains, ["[\"Swift/iOS\", \"Git\"]"]),
            (.effectiveAnalogies, ["Cache line as a 64-byte shopping cart"])
        ]

        for (field, values) in validCases {
            for value in values {
                let args = UpdateLearnerPreferenceArguments(
                    field: field,
                    value: value,
                    reason: "Observed during session"
                )
                try args.validate()
            }
        }

        let invalidCases: [(String, String)] = [
            ("abstraction_direction", "sideways"),
            ("pacing_mode", "turbo"),
            ("depth_target", "phd_thesis"),
            ("cognitive_budget", "unlimited")
        ]

        for (fieldName, badValue) in invalidCases {
            let json = #"{"field":"\#(fieldName)","value":"\#(badValue)","reason":"test"}"#
            do {
                _ = try decoder.decode(UpdateLearnerPreferenceArguments.self, fromJSON: json)
                Issue.record("Expected invalid value '\(badValue)' for field '\(fieldName)' to fail validation")
            } catch let error as ToolArgumentError {
                guard case .validationFailed(let tool, let field, let reason) = error else {
                    Issue.record("Expected validationFailed, got \(error)")
                    continue
                }
                #expect(tool == .updateLearnerPreference)
                #expect(field == "value")
                #expect(reason.contains(fieldName))
            }
        }

        // Schema documents allowed enum values for Qwen 3.5.
        let schema = EndymionToolCatalog.schema(for: .updateLearnerPreference)
        let valueDescription = try #require(schema.function.parameters.properties["value"]?.description)
        #expect(valueDescription.contains("bottom_up"))
        #expect(valueDescription.contains("rapid_review"))
        #expect(valueDescription.contains("cs_rigor_and_proofs"))
        #expect(valueDescription.contains("deep_focus"))
    }

    @Test("Blank code, title, or body fail strict validate() checks")
    func blankRequiredContentRejected() throws {
        #expect(throws: ToolArgumentError.self) {
            try decoder.decode(
                VerifyCodeSnippetArguments.self,
                fromJSON: #"{"language":"swift","code":"   \n\t  "}"#
            )
        }
        #expect(throws: ToolArgumentError.self) {
            try decoder.decode(
                EmitVisualArtifactArguments.self,
                fromJSON: #"{"kind":"mermaid","title":"   ","body":"graph TD; A-->B"}"#
            )
        }
        #expect(throws: ToolArgumentError.self) {
            try decoder.decode(
                EmitVisualArtifactArguments.self,
                fromJSON: #"{"kind":"mermaid","title":"Cache States","body":"\n  "}"#
            )
        }
    }

    @Test("Missing required keys and null required keys are rejected")
    func missingAndNullRequiredKeysRejected() throws {
        do {
            _ = try decoder.decode(GetConceptStateArguments.self, fromJSON: "{}")
            Issue.record("Expected missing required key error")
        } catch let error as ToolArgumentError {
            #expect(error == .missingRequiredKeys(tool: .getConceptState, keys: ["concept_query"]))
        }

        do {
            _ = try decoder.decode(GetConceptStateArguments.self, fromJSON: #"{"concept_query":null}"#)
            Issue.record("Expected null required key error")
        } catch let error as ToolArgumentError {
            #expect(error == .missingRequiredKeys(tool: .getConceptState, keys: ["concept_query"]))
        }
    }

    @Test("fetch_latest_docs is blocked by decodeCall when includeOnlineTools is false")
    func fetchLatestDocsBlockedOffline() throws {
        let json = #"{"url_or_query":"https://docs.swift.org/","tool_name":"Swift","tool_version":"6.2"}"#
        do {
            _ = try decoder.decodeCall(
                name: EndymionToolName.fetchLatestDocs.rawValue,
                argumentsJSON: json,
                includeOnlineTools: false
            )
            Issue.record("Expected offline block for fetch_latest_docs")
        } catch let error as ToolArgumentError {
            #expect(error == .toolDisabledOffline(tool: .fetchLatestDocs))
        }
    }
}
