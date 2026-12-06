// captions-dvr Apple speech server (macOS 26, SpeechAnalyzer + SpeechTranscriber).
//
//   POST /v1/stream?locale=en-US[&translate=en][&finalize=<s>][&volatile=0|1][&fast=0|1]
//        finalize=5: text left open (not final) for 5 s is finalized then
//        (SpeechAnalyzer.finalize(through:)), so long sentences come in pieces
//        body: 16 kHz mono s16le PCM, raw, until the client closes
//        -> 200 application/x-ndjson, one line per result:
//           {"final":true,"text":"...","start":1.2,"end":3.48,"words":[["Hello",1.2,1.52],...]}
//           times in seconds from the start of this connection's audio;
//           with translate=en (and a locale in another language): "text" is
//           the English translation (Translation framework, on device),
//           "source_text" the transcript, "translate_ms" the time it took,
//           or "translate_error" and the transcript as "text";
//           {"error":"..."} and the connection closes on failure.
//   GET /health -> {"ok":true,"backend":"apple","api":1,"sessions":N,...}
//
//   apple-speech --install [zh-CN,ko,...]   download the speech models for APPLE_LOCALE
//                                        (en-US) and the listed languages, and exit
//
// Environment: PORT (8098), APPLE_LOCALE (en-US), MAX_SESSIONS (128: a Mac mini M4 kept up with 160),
// VOLATILE (1: volatile results too), FAST (0: 1 = .fastResults),
// OVERLOAD_LAG (15: new streams get 503 while most streams with results are
// this many seconds of audio behind), FINISH_TIMEOUT (5: s a closed stream may
// take to finish its audio before it is cancelled).
// One SpeechAnalyzer per connection, torn down when the connection ends; its
// slot is free as soon as the client closes.

import AVFoundation
import CoreMedia
import Foundation
import Network
import Speech
import Translation

let env = ProcessInfo.processInfo.environment
let port = UInt16(env["PORT"] ?? "8098") ?? 8098
let localeID = env["APPLE_LOCALE"] ?? "en-US"
let maxSessions = Int(env["MAX_SESSIONS"] ?? "128") ?? 128
let defaultVolatile = (env["VOLATILE"] ?? "1") == "1"
let defaultFast = (env["FAST"] ?? "0") == "1"
let overloadLag = Double(env["OVERLOAD_LAG"] ?? "15") ?? 15
let finishTimeout = Double(env["FINISH_TIMEOUT"] ?? "5") ?? 5
let api = 2              // 2: locale= any language, translate=en
let version = "0.2"
// Languages whose translation to English /health reports.
let translateLangs = (env["TRANSLATE_LANGS"] ?? "ar,de,es,fa,fr,he,hi,it,ja,ko,pt,ru,tr,uk,zh")
    .split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }

func log(_ s: String) {
    let f = ISO8601DateFormatter()
    print("\(f.string(from: Date())) \(s)")
}

func r3(_ x: Double) -> Double { x.isFinite ? (x * 1000).rounded() / 1000 : 0 }

// ------------------------------------------------------------ registry ---

final class Registry: @unchecked Sendable {
    private let lock = NSLock()
    private var next = 0
    private var sessions: [Int: StreamSession] = [:]
    var installed: [String] = []
    var modelError: String? = nil
    var catalog: [String: Any] = [:]   // speech + translation languages, for /health

    func add(_ s: StreamSession) -> Int? {
        lock.lock(); defer { lock.unlock() }
        if sessions.count >= maxSessions { return nil }
        next += 1
        sessions[next] = s
        return next
    }

    func remove(_ id: Int) {
        lock.lock(); defer { lock.unlock() }
        sessions.removeValue(forKey: id)
    }

    func snapshot() -> [StreamSession] {
        lock.lock(); defer { lock.unlock() }
        return Array(sessions.values)
    }

    /// Most streams that have produced results are more than overloadLag
    /// seconds of audio behind: the Mac can't keep up, so new streams are
    /// refused (the relay then uses its chunked backend) instead of making
    /// every stream later. Streams without results yet (silence) don't count.
    func overloaded() -> Bool {
        let lags = snapshot().filter { $0.lastResultEnd > 0 }.map { $0.resultLag }
        return lags.count >= 4 && lags.filter { $0 > overloadLag }.count * 2 > lags.count
    }
}

/// A flag set once from any thread.
final class Once: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func set() { lock.lock(); value = true; lock.unlock() }
    var isSet: Bool { lock.lock(); defer { lock.unlock() }; return value }
}

let registry = Registry()

// ------------------------------------------------------------- model ---

func makeTranscriber(_ locale: Locale, volatile: Bool, fast: Bool) -> SpeechTranscriber {
    var reporting: Set<SpeechTranscriber.ReportingOption> = []
    if volatile { reporting.insert(.volatileResults) }
    if fast { reporting.insert(.fastResults) }
    return SpeechTranscriber(locale: locale, transcriptionOptions: [], reportingOptions: reporting,
                             attributeOptions: [.audioTimeRange])
}

func makeDictation(_ locale: Locale, volatile: Bool, fast: Bool) -> DictationTranscriber {
    var reporting: Set<DictationTranscriber.ReportingOption> = []
    if volatile { reporting.insert(.volatileResults) }
    if fast { reporting.insert(.frequentFinalization) }
    return DictationTranscriber(locale: locale, contentHints: [], transcriptionOptions: [.punctuation],
                                reportingOptions: reporting, attributeOptions: [.audioTimeRange])
}

/// The recognizer for a language: SpeechTranscriber where it has the
/// locale, else DictationTranscriber (more languages, the dictation model);
/// nil if neither does.
struct Recognizer {
    let module: any SpeechModule
    let engine: String      // "speech" | "dictation"
    let locale: Locale
    let results: AsyncThrowingStream<(AttributedString, CMTimeRange, Bool), Error>
}

func recognizer(_ id: String, volatile: Bool, fast: Bool) async -> Recognizer? {
    let want = Locale(identifier: id)
    if let loc = await SpeechTranscriber.supportedLocale(equivalentTo: want) {
        let t = makeTranscriber(loc, volatile: volatile, fast: fast)
        let results = AsyncThrowingStream<(AttributedString, CMTimeRange, Bool), Error> { cont in
            let task = Task {
                do {
                    for try await r in t.results { cont.yield((r.text, r.range, r.isFinal)) }
                    cont.finish()
                } catch { cont.finish(throwing: error) }
            }
            cont.onTermination = { _ in task.cancel() }
        }
        return Recognizer(module: t, engine: "speech", locale: loc, results: results)
    }
    if let loc = await DictationTranscriber.supportedLocale(equivalentTo: want) {
        let t = makeDictation(loc, volatile: volatile, fast: fast)
        let results = AsyncThrowingStream<(AttributedString, CMTimeRange, Bool), Error> { cont in
            let task = Task {
                do {
                    for try await r in t.results { cont.yield((r.text, r.range, r.isFinal)) }
                    cont.finish()
                } catch { cont.finish(throwing: error) }
            }
            cont.onTermination = { _ in task.cancel() }
        }
        return Recognizer(module: t, engine: "dictation", locale: loc, results: results)
    }
    return nil
}

func fail(_ msg: String) -> NSError {
    NSError(domain: "apple-speech", code: 1, userInfo: [NSLocalizedDescriptionKey: msg])
}

/// Downloads the speech model for a recognizer's locale if it isn't installed yet.
func ensureModel(_ rec: Recognizer) async throws {
    let name = "\(rec.locale.identifier) (\(rec.engine))"
    if let request = try await AssetInventory.assetInstallationRequest(supporting: [rec.module]) {
        log("downloading the speech model for \(name) ...")
        let progress = request.progress
        let ticker = Task {
            while !Task.isCancelled {
                log(String(format: "  %.0f%%", progress.fractionCompleted * 100))
                try? await Task.sleep(for: .seconds(5))
            }
        }
        defer { ticker.cancel() }
        try await request.downloadAndInstall()
        log("speech model for \(name) installed")
    } else {
        log("speech model for \(name) already installed")
    }
}

func availability(_ src: Locale.Language, _ dst: Locale.Language) async -> String {
    switch await LanguageAvailability().status(from: src, to: dst) {
    case .installed: return "installed"
    case .supported: return "supported (not downloaded)"
    case .unsupported: return "unsupported"
    @unknown default: return "unknown"
    }
}

/// Which languages each recognizer and the translator have, for /health.
func refreshCatalog() async {
    let speech = await SpeechTranscriber.supportedLocales.map { $0.identifier(.bcp47) }.sorted()
    let dictation = await DictationTranscriber.supportedLocales.map { $0.identifier(.bcp47) }.sorted()
    let speechInstalled = await SpeechTranscriber.installedLocales.map { $0.identifier(.bcp47) }.sorted()
    let dictationInstalled = await DictationTranscriber.installedLocales.map { $0.identifier(.bcp47) }.sorted()
    var translation: [String: String] = [:]
    for code in translateLangs {
        translation[code] = await availability(Locale.Language(identifier: code), Locale.Language(identifier: "en"))
    }
    registry.installed = speechInstalled
    registry.catalog = ["speech": speech, "dictation": dictation, "speech_installed": speechInstalled,
                        "dictation_installed": dictationInstalled, "translation_to_en": translation]
}

// ------------------------------------------------------------- stream ---

/// One connection: PCM in, one SpeechAnalyzer, JSON lines out.
final class StreamSession: @unchecked Sendable {
    let conn: NWConnection
    let queue: DispatchQueue
    let peer: String
    let volatile: Bool
    let fast: Bool
    let localeID: String
    let translateTo: String?
    let finalizeAfter: Double          // s of open text after which it is finalized (0: never)
    var finalizedTo = 0.0              // finalize(through:) asked up to here (s)
    var engine = ""
    var lang = ""
    var translator: TranslationSession?
    var translateMs: [Double] = []
    var id = 0
    let inFormat = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
    var outFormat: AVAudioFormat!
    var converter: AVAudioConverter?
    var analyzer: SpeechAnalyzer?
    var input: AsyncStream<AnalyzerInput>.Continuation?
    var resultsTask: Task<Void, Never>?
    var carry = Data()                 // audio not yet handed to the analyzer
    var samplesIn: Int64 = 0           // samples handed to the analyzer
    var finals = 0
    var lastEnd = 0.0                  // end of the last final result (s)
    var lastResultEnd = 0.0            // end of the last result, volatile or final (s)
    var opened = Date()
    private let stateLock = NSLock()
    private var done = false

    init(conn: NWConnection, queue: DispatchQueue, volatile: Bool, fast: Bool, locale: String, translateTo: String?,
         finalizeAfter: Double = 0) {
        self.conn = conn
        self.queue = queue
        self.volatile = volatile
        self.fast = fast
        self.localeID = locale
        self.translateTo = translateTo
        self.finalizeAfter = finalizeAfter
        if case let .hostPort(host, _) = conn.endpoint { peer = "\(host)" } else { peer = "\(conn.endpoint)" }
    }

    var audioSeconds: Double { Double(samplesIn) / 16000 }
    /// How far the recognizer's results trail the audio received (s).
    var resultLag: Double { max(0, audioSeconds - lastResultEnd) }

    func start(initial: Data) {
        Task {
            do {
                try await setUp()
            } catch {
                log("#\(id) \(peer): analyzer failed to start: \(error)")
                sendLine(["error": "analyzer failed to start: \(error)"])
                finish(clean: false)
                return
            }
            log("#\(id) \(peer): stream open, \(lang) (\(engine))\(translator != nil ? " -> \(translateTo!)" : ""), "
                + "\(outFormat!), volatile \(volatile), fast \(fast)")
            queue.async {
                self.feed(initial)
                self.receive()
            }
        }
    }

    func setUp() async throws {
        guard let rec = await recognizer(localeID, volatile: volatile, fast: fast) else {
            throw fail("no recognizer for \(localeID) on this Mac (SpeechTranscriber nor DictationTranscriber)")
        }
        engine = rec.engine
        lang = rec.locale.identifier(.bcp47)
        try await ensureModel(rec)
        if let target = translateTo, rec.locale.language.languageCode != Locale.Language(identifier: target).languageCode {
            let src = rec.locale.language, dst = Locale.Language(identifier: target)
            let status = await availability(src, dst)
            guard status == "installed" else {
                throw fail("translation \(src.minimalIdentifier) -> \(target) is \(status); download it in System Settings > "
                           + "General > Language & Region > Translation Languages")
            }
            translator = TranslationSession(installedSource: src, target: dst)
        }
        guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [rec.module]) else {
            throw fail("no audio format for \(lang) (model not installed?)")
        }
        outFormat = format
        if format != inFormat {
            converter = AVAudioConverter(from: inFormat, to: format)
        }
        let analyzer = SpeechAnalyzer(modules: [rec.module])
        // Bounded: if the analyzer falls behind, the oldest audio waiting is dropped.
        let (stream, continuation) = AsyncStream.makeStream(of: AnalyzerInput.self,
                                                            bufferingPolicy: .bufferingNewest(300))
        self.analyzer = analyzer
        self.input = continuation
        try await analyzer.prepareToAnalyze(in: format)
        resultsTask = Task { [weak self] in
            do {
                for try await (text, range, isFinal) in rec.results {
                    await self?.emit(text, range, isFinal)
                }
            } catch {
                log("results ended: \(error)")
                self?.sendLine(["error": "results: \(error)"])
                self?.finish(clean: false)
            }
        }
        try await analyzer.start(inputSequence: stream)
    }

    func emit(_ text: AttributedString, _ range: CMTimeRange, _ isFinal: Bool) async {
        let plain = String(text.characters)
        let start = range.start.seconds
        let end = range.end.seconds
        var words: [[Any]] = []
        for run in text.runs {
            guard let r = run[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self] else { continue }
            let w = String(text[run.range].characters).trimmingCharacters(in: .whitespaces)
            if w.isEmpty { continue }
            words.append([w, r3(r.start.seconds), r3(r.end.seconds)])
        }
        if !isFinal && finalizeAfter > 0 && end.isFinite && start.isFinite {
            // Open text this old (news read without pauses stays open for
            // 10-20 s): close it now so it can be translated and shown. Done
            // off the results loop, which must keep draining.
            let from = max(start, finalizedTo)
            if end - from >= finalizeAfter, let analyzer {
                let through = end - 0.3
                finalizedTo = through
                Task { try? await analyzer.finalize(through: CMTime(seconds: through, preferredTimescale: 16000)) }
            }
        }
        if end.isFinite && end > lastResultEnd { lastResultEnd = end }
        if isFinal {
            finals += 1
            if end.isFinite { lastEnd = end }
        }
        var line: [String: Any] = ["final": isFinal, "text": plain, "start": r3(start), "end": r3(end), "lang": lang]
        if !words.isEmpty { line["words"] = words }
        if isFinal, let translator, !plain.trimmingCharacters(in: .whitespaces).isEmpty {
            let t0 = Date()
            do {
                let response = try await translator.translate(plain)
                let ms = Date().timeIntervalSince(t0) * 1000
                translateMs.append(ms)
                if translateMs.count > 200 { translateMs.removeFirst(100) }
                line["source_text"] = plain
                line["text"] = response.targetText
                line["translate_ms"] = Int(ms)
            } catch {
                line["translate_error"] = "\(error)"
            }
        }
        sendLine(line)
    }

    func sendLine(_ obj: [String: Any]) {
        guard var data = try? JSONSerialization.data(withJSONObject: obj) else { return }
        data.append(0x0A)
        conn.send(content: data, completion: .contentProcessed { _ in })
    }

    func receive() {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, error in
            guard let self else { return }
            if let data, !data.isEmpty { self.feed(data) }
            if isComplete || error != nil {
                self.finish(clean: error == nil)
            } else {
                self.receive()
            }
        }
    }

    /// Hands the analyzer audio in pieces of 0.1 s or more (on self.queue).
    func feed(_ data: Data) {
        carry.append(data)
        let n = carry.count / 2
        if n < 1600 { return }
        let bytes = n * 2
        guard let buf = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: AVAudioFrameCount(n)) else { return }
        buf.frameLength = AVAudioFrameCount(n)
        _ = carry.withUnsafeBytes { raw in
            memcpy(buf.int16ChannelData![0], raw.baseAddress!, bytes)
        }
        carry = Data(carry.dropFirst(bytes))
        let startTime = CMTime(value: samplesIn, timescale: 16000)
        samplesIn += Int64(n)
        guard let input else { return }
        if converter == nil {
            input.yield(AnalyzerInput(buffer: buf, bufferStartTime: startTime))
        } else if let out = convert(buf) {
            // Same rate: keep the exact timeline; resampled: contiguous input.
            if outFormat.sampleRate == inFormat.sampleRate {
                input.yield(AnalyzerInput(buffer: out, bufferStartTime: startTime))
            } else {
                input.yield(AnalyzerInput(buffer: out))
            }
        }
    }

    func convert(_ buf: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        guard let converter else { return buf }
        let ratio = outFormat.sampleRate / inFormat.sampleRate
        let capacity = AVAudioFrameCount(Double(buf.frameLength) * ratio + 64)
        guard let out = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: capacity) else { return nil }
        var given = false
        var error: NSError?
        let status = converter.convert(to: out, error: &error) { _, inputStatus in
            if given {
                inputStatus.pointee = .noDataNow
                return nil
            }
            given = true
            inputStatus.pointee = .haveData
            return buf
        }
        if status == .error {
            log("#\(id): conversion failed: \(String(describing: error))")
            return nil
        }
        return out
    }

    /// Ends the session once. Its slot is freed at once. On a clean close
    /// the analyzer finishes the audio it has (final results still go out if
    /// the client listens), for at most FINISH_TIMEOUT s and only if it is
    /// not far behind; otherwise it is cancelled. (Waiting for overloaded
    /// analyzers to finish kept 320 closed streams registered for 8+ minutes,
    /// and new streams timed out.)
    func finish(clean: Bool) {
        stateLock.lock()
        if done { stateLock.unlock(); return }
        done = true
        stateLock.unlock()
        registry.remove(id)
        let analyzer = self.analyzer
        let behind = resultLag
        input?.finish()
        Task {
            if let analyzer {
                if clean && behind < overloadLag {
                    let finished = Once()
                    Task {
                        try? await analyzer.finalizeAndFinishThroughEndOfInput()
                        finished.set()
                    }
                    let deadline = Date().addingTimeInterval(finishTimeout)
                    while !finished.isSet && Date() < deadline {
                        try? await Task.sleep(nanoseconds: 100_000_000)
                    }
                    if !finished.isSet {
                        log("#\(self.id) \(self.peer): finishing took over \(Int(finishTimeout)) s, cancelled")
                        await analyzer.cancelAndFinishNow()
                    }
                } else {
                    await analyzer.cancelAndFinishNow()
                }
            }
            self.resultsTask?.cancel()
            self.conn.cancel()
            log("#\(self.id) \(self.peer): stream closed after \(Int(self.audioSeconds)) s of audio, \(self.finals) finals"
                + (behind >= overloadLag ? ", \(Int(behind)) s behind (cancelled)" : ""))
        }
    }

    func status() -> [String: Any] {
        let ms = translateMs.sorted()
        return ["id": id, "peer": peer, "lang": lang, "engine": engine, "translate": translateTo ?? "",
         "translate_ms_p50": ms.isEmpty ? 0 : ms[ms.count / 2], "audio_s": r3(audioSeconds), "finals": finals,
         "lag_s": r3(max(0, audioSeconds - lastEnd)), "result_lag_s": r3(resultLag),
         "age_s": r3(Date().timeIntervalSince(opened))]
    }
}

// --------------------------------------------------------------- http ---

final class Client: @unchecked Sendable {
    let conn: NWConnection
    let queue: DispatchQueue
    var head = Data()

    init(_ conn: NWConnection) {
        self.conn = conn
        self.queue = DispatchQueue(label: "apple-speech.conn")
    }

    func start() {
        conn.start(queue: queue)
        readHead()
    }

    func readHead() {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { data, _, isComplete, error in
            if let data { self.head.append(data) }
            if let end = self.head.range(of: Data("\r\n\r\n".utf8)) {
                let text = String(decoding: self.head[self.head.startIndex..<end.lowerBound], as: UTF8.self)
                let rest = Data(self.head[end.upperBound...])
                self.route(text, rest)
                return
            }
            if isComplete || error != nil || self.head.count > 16384 {
                self.conn.cancel()
                return
            }
            self.readHead()
        }
    }

    func reply(_ code: Int, _ obj: [String: Any]) {
        let body = (try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])) ?? Data()
        let reason = [200: "OK", 404: "Not Found", 503: "Service Unavailable"][code] ?? "Error"
        var out = Data("HTTP/1.1 \(code) \(reason)\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n".utf8)
        out.append(body)
        conn.send(content: out, completion: .contentProcessed { _ in self.conn.cancel() })
    }

    func route(_ head: String, _ rest: Data) {
        let first = head.split(separator: "\r\n", maxSplits: 1).first.map(String.init) ?? ""
        let parts = first.split(separator: " ")
        guard parts.count >= 2 else { return reply(404, ["error": "bad request"]) }
        let method = String(parts[0])
        let comps = URLComponents(string: "http://x" + parts[1])
        let path = comps?.path ?? ""
        var q: [String: String] = [:]
        for item in comps?.queryItems ?? [] { q[item.name] = item.value ?? "" }

        if method == "GET" && path == "/health" {
            let sessions = registry.snapshot()
            var h: [String: Any] = [
                "ok": registry.modelError == nil, "backend": "apple", "api": api, "version": version,
                "locale": localeID, "installed": registry.installed,
                "sessions": sessions.count, "max_sessions": maxSessions,
                "overloaded": registry.overloaded(), "overload_lag_s": overloadLag,
                "streams": sessions.map { $0.status() },
                "os": ProcessInfo.processInfo.operatingSystemVersionString,
            ]
            if let e = registry.modelError { h["error"] = e }
            for (k, v) in registry.catalog { h[k] = v }
            return reply(200, h)
        }
        if method == "POST" && path == "/v1/stream" {
            if let e = registry.modelError { return reply(503, ["error": e]) }
            if registry.overloaded() {
                return reply(503, ["error": "overloaded: most streams are over \(Int(overloadLag)) s behind (OVERLOAD_LAG)"])
            }
            let volatile = q["volatile"].map { $0 == "1" } ?? defaultVolatile
            let fast = q["fast"].map { $0 == "1" } ?? defaultFast
            let session = StreamSession(conn: conn, queue: queue, volatile: volatile, fast: fast,
                                        locale: q["locale"] ?? q["lang"] ?? localeID,
                                        translateTo: q["translate"].flatMap { $0.isEmpty ? nil : $0 },
                                        finalizeAfter: Double(q["finalize"] ?? "") ?? 0)
            guard let id = registry.add(session) else {
                return reply(503, ["error": "busy: \(maxSessions) streams already (MAX_SESSIONS)"])
            }
            session.id = id
            let headers = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
            conn.send(content: Data(headers.utf8), completion: .contentProcessed { _ in })
            session.start(initial: rest)
            return
        }
        reply(404, ["error": "not found"])
    }
}

// --------------------------------------------------------------- main ---

@main
struct AppleSpeech {
    static func main() async throws {
        setvbuf(stdout, nil, _IOLBF, 0)

        log("apple-speech \(version) on \(ProcessInfo.processInfo.operatingSystemVersionString)")
        guard SpeechTranscriber.isAvailable else {
            log("SpeechTranscriber is not available on this Mac (needs macOS 26 on supported hardware)")
            exit(1)
        }
        if let i = CommandLine.arguments.firstIndex(of: "--install") {
            // The default locale, then any listed: "--install zh-CN,ko,ru".
            var ids = [localeID]
            if i + 1 < CommandLine.arguments.count {
                ids += CommandLine.arguments[i + 1].split(separator: ",").map(String.init)
            }
            var failed = false
            for id in ids {
                guard let rec = await recognizer(id, volatile: false, fast: false) else {
                    log("\(id): no recognizer on this Mac (SpeechTranscriber nor DictationTranscriber)")
                    failed = true
                    continue
                }
                do {
                    try await ensureModel(rec)
                } catch {
                    log("\(id): speech model download failed: \(error)")
                    failed = true
                }
                if rec.locale.language.languageCode?.identifier != "en" {
                    let t = await availability(rec.locale.language, Locale.Language(identifier: "en"))
                    log("\(id): translation to English: \(t)"
                        + (t == "installed" ? "" : "  -> System Settings > General > Language & Region > Translation Languages"))
                }
            }
            await refreshCatalog()
            log("speech (SpeechTranscriber) installed: \((registry.catalog["speech_installed"] as? [String] ?? []).joined(separator: ", "))")
            log("dictation (DictationTranscriber) installed: \((registry.catalog["dictation_installed"] as? [String] ?? []).joined(separator: ", "))")
            exit(failed ? 1 : 0)
        }
        if let rec = await recognizer(localeID, volatile: false, fast: false) {
            do {
                try await ensureModel(rec)
            } catch {
                registry.modelError = "speech model for \(localeID) not available: \(error)"
                log(registry.modelError!)
            }
        } else {
            registry.modelError = "no recognizer for \(localeID)"
            log(registry.modelError!)
        }
        await refreshCatalog()
        Task {
            while true {   // new downloads (e.g. a translation language) show up in /health
                try? await Task.sleep(for: .seconds(60))
                await refreshCatalog()
            }
        }

        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        let listener = try NWListener(using: params, on: NWEndpoint.Port(rawValue: port)!)
        listener.newConnectionHandler = { conn in Client(conn).start() }
        listener.stateUpdateHandler = { state in
            switch state {
            case .ready: log("listening on port \(port), locale \(localeID), up to \(maxSessions) streams")
            case .failed(let error):
                log("listener failed: \(error)")
                exit(1)
            default: break
            }
        }
        listener.start(queue: DispatchQueue(label: "apple-speech.listener"))
        while true {
            try await Task.sleep(for: .seconds(3600))
        }
    }
}
