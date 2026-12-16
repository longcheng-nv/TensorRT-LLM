// dsv41-sound mono-16k.wav (built by install_media.sh).
// Report the time span of consecutive strong windows, not precise onsets.
// An empty array means no reliable label (including clips shorter than 2 s).
import Foundation
import CoreMedia
import SoundAnalysis

struct Event: Encodable {
    let start: Double
    let end: Double
    let label: String
    let confidence: Double
}

final class Observer: NSObject, SNResultsObserving {
    var failure: Error?
    private var windows = 0
    private var run = 0
    private var first = 0.0, last = 0.0, sum = 0.0
    private var label = ""
    private(set) var events: [Event] = []

    func finishRun() {
        if run >= 2 || (windows == 1 && run == 1) {
            events.append(Event(start: first, end: last, label: label,
                                confidence: (sum * 1000 / Double(run)).rounded() / 1000))
        }
        run = 0
        sum = 0
    }

    func request(_ request: SNRequest, didProduce result: SNResult) {
        guard let result = result as? SNClassificationResult else { return }
        windows += 1
        guard let top = result.classifications.first, top.confidence >= 0.65 else {
            finishRun()
            return
        }
        if label != top.identifier || result.timeRange.start.seconds >= last { finishRun() }
        if run == 0 { first = result.timeRange.start.seconds }
        label = top.identifier
        last = result.timeRange.end.seconds
        sum += top.confidence
        run += 1
    }

    func request(_ request: SNRequest, didFailWithError error: Error) { failure = error }
}

guard CommandLine.arguments.count == 2 else {
    fputs("Usage: dsv41-sound mono-16k.wav\n", stderr)
    exit(2)
}
do {
    let file = URL(fileURLWithPath: CommandLine.arguments[1])
    let analyzer = try SNAudioFileAnalyzer(url: file)
    let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
    request.windowDuration = CMTime(seconds: 2, preferredTimescale: 16000)
    request.overlapFactor = 0.5
    let observer = Observer()
    try analyzer.add(request, withObserver: observer)
    analyzer.analyze()
    if let error = observer.failure { throw error }
    observer.finishRun()
    FileHandle.standardOutput.write(try JSONEncoder().encode(observer.events))
} catch {
    fputs("SoundAnalysis: \(error.localizedDescription)\n", stderr)
    exit(1)
}
