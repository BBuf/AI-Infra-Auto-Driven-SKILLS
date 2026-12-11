import Foundation
import Vision
import ImageIO
import CryptoKit

// Pixel coordinates use a top-left origin in the upright source screenshot.
struct Line: Codable {
    let text: String
    let confidence: Float
    let x, y, width, height: Double
    var centerY: Double { y + height / 2 }
    var key: String {
        text.precomposedStringWithCanonicalMapping.filter { !$0.isWhitespace }
    }
}

struct Page: Codable {
    let file: String
    let sha256: String
    let width, height: Int
    let tileCount: Int
    let lines: [Line]
}

struct Boundary: Codable {
    let status: String
    let shiftPixels: Double?
    let matchedLineIndices: [Int]  // zero-based indices in the current page
}

struct PageRecord: Codable {
    let image: Page
    let boundary: Boundary
}

struct Failure: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

func readLines(_ image: CGImage, top: Int) throws -> [Line] {
    let w = Double(image.width), h = Double(image.height)
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    request.usesLanguageCorrection = false  // Keep CUDA names and code as seen.
    request.minimumTextHeight = 0.002
    try VNImageRequestHandler(cgImage: image).perform([request])
    var lines: [Line] = []
    for observation in request.results ?? [] {
        guard let candidate = observation.topCandidates(1).first else { continue }
        let box = observation.boundingBox
        lines.append(Line(text: candidate.string, confidence: candidate.confidence,
                          x: box.minX * w, y: Double(top) + (1 - box.maxY) * h,
                          width: box.width * w, height: box.height * h))
    }
    return lines
}

struct Strip {
    let top, bottom: Int
    let lines: [Line]
}

// Prefer a gap between text rows as the ownership boundary in the shared pixels.
func seam(_ a: Strip, _ b: Strip) -> Double {
    let middle = (a.bottom + b.top) / 2
    let lines = (a.lines + b.lines).filter {
        $0.y <= Double(a.bottom) && $0.y + $0.height >= Double(b.top)
    }
    let radius = min(120, (a.bottom - b.top) / 3)
    for distance in 0...radius {
        for candidate in [Double(middle - distance), Double(middle + distance)] {
            if !lines.contains(where: { candidate >= $0.y - 2 && candidate <= $0.y + $0.height + 2 }) {
                return candidate
            }
        }
    }
    return Double(middle)
}

func sameInk(_ a: Line, _ b: Line) -> Bool {
    let yIntersection = min(a.y + a.height, b.y + b.height) - max(a.y, b.y)
    let xIntersection = min(a.x + a.width, b.x + b.width) - max(a.x, b.x)
    return yIntersection >= 0.55 * min(a.height, b.height) &&
        xIntersection >= 0.72 * min(a.width, b.width)
}

func recognize(_ url: URL) throws -> Page {
    let data = try Data(contentsOf: url, options: [.mappedIfSafe])
    guard let source = CGImageSourceCreateWithData(data as CFData, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        throw Failure("无法读取图片 " + url.lastPathComponent)
    }
    // Vision downscales very tall images. Work at screenshot resolution and
    // read enough beyond every seam to see partially cut glyphs in full.
    let tileHeight = 1600
    var strips: [Strip] = []
    if image.height <= 2100 {
        strips = [Strip(top: 0, bottom: image.height, lines: try readLines(image, top: 0))]
    } else {
        let lastStart = image.height - tileHeight
        // Two views of interior rows also recover text missed in just one strip.
        let steps = Int(ceil(Double(lastStart) / Double(tileHeight / 2)))
        for step in 0...steps {
            let top = lastStart * step / steps
            let rect = CGRect(x: 0, y: top, width: image.width, height: tileHeight)
            let lines: [Line] = try autoreleasepool {
                guard let crop = image.cropping(to: rect) else { throw Failure("无法切分长截图") }
                return try readLines(crop, top: top)
            }
            strips.append(Strip(top: top, bottom: top + tileHeight, lines: lines))
        }
    }
    let seams = zip(strips, strips.dropFirst()).map { seam($0.0, $0.1) }
    var lines: [Line] = []
    var extra: [Line] = []
    for (i, strip) in strips.enumerated() {
        let lower = i == 0 ? 0 : seams[i - 1]
        let upper = i == strips.count - 1 ? Double(image.height) : seams[i]
        for line in strip.lines {
            if line.centerY >= lower && line.centerY < upper {
                lines.append(line)
            } else {
                extra.append(line)
            }
        }
    }
    // Keep text recognized only in a neighboring strip. Compare actual pixel
    // positions here, so two identical replies on different rows stay separate.
    for line in extra where !lines.contains(where: { sameInk(line, $0) }) {
        lines.append(line)
    }
    // Align observations on the same visual row before reading left to right.
    lines.sort { $0.centerY < $1.centerY }
    var readingOrder: [Line] = []
    var row: [Line] = []
    for line in lines {
        if let first = row.first,
           line.centerY - first.centerY > 0.42 * min(first.height, line.height) {
            readingOrder += row.sorted { $0.x < $1.x }
            row = []
        }
        row.append(line)
    }
    readingOrder += row.sorted { $0.x < $1.x }
    let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    return Page(file: url.lastPathComponent, sha256: hash, width: image.width,
                height: image.height, tileCount: strips.count, lines: readingOrder)
}

func overlap(previous: Page?, current: Page) -> Boundary {
    func result(_ status: String, _ shift: Double? = nil, _ indices: [Int] = []) -> Boundary {
        Boundary(status: status, shiftPixels: shift, matchedLineIndices: indices)
    }
    guard !current.lines.isEmpty else { return result("blank") }
    guard let previous = previous else { return result("first") }
    if previous.sha256 == current.sha256 {
        return result("identicalImage", 0, Array(current.lines.indices))
    }
    guard current.width == previous.width, current.height == previous.height,
          !previous.lines.isEmpty else { return result("unverified") }

    let oldByText = Dictionary(grouping: previous.lines.indices, by: { previous.lines[$0].key })
    let newByText = Dictionary(grouping: current.lines.indices, by: { current.lines[$0].key })
    let xTolerance = max(4, Double(current.width) * 0.012)
    let heights = current.lines.map(\.height).sorted()
    let tolerance = max(3, min(14, heights[heights.count / 2] * 0.42))

    // Distinct, well-spaced anchors must agree on both text and translation.
    // Short replies and repeated names alone cannot establish an overlap.
    var anchors: [(shift: Double, keyLength: Int, newY: Double)] = []
    for (key, indices) in newByText where key.count >= 4 && indices.count == 1 {
        guard let old = oldByText[key], old.count == 1 else { continue }
        let a = previous.lines[old[0]], b = current.lines[indices[0]]
        let shift = a.centerY - b.centerY
        if shift > tolerance * 2 && abs(a.x - b.x) <= xTolerance {
            anchors.append((shift, key.count, b.centerY))
        }
    }
    let sorted = anchors.sorted { $0.shift < $1.shift }
    var candidates: [(score: Int, shift: Double)] = []
    for i in sorted.indices {
        let cluster = sorted[i...].prefix { $0.shift - sorted[i].shift <= tolerance * 1.5 }
        guard cluster.count >= 2 else { continue }
        let score = cluster.reduce(0) { $0 + min($1.keyLength, 50) }
        let ys = cluster.map { $0.newY }
        guard score >= 12, (ys.max()! - ys.min()!) >= tolerance * 2.5 else { continue }
        candidates.append((score, cluster[cluster.startIndex + cluster.count / 2].shift))
    }
    guard let best = candidates.max(by: { $0.score < $1.score }) else { return result("unverified") }
    // Two plausible scroll distances indicate repetitive content. Retain both pages.
    if candidates.contains(where: {
        abs($0.shift - best.shift) > 2 * tolerance && Double($0.score) >= Double(best.score) * 0.8
    }) { return result("unverified") }

    var matched: [Int] = []
    var usedOld: Set<Int> = []
    var hasUnmatchedOverlap = false
    for i in current.lines.indices {
        let b = current.lines[i]
        let oldY = b.centerY + best.shift
        guard oldY < Double(previous.height) else { continue }
        let matches = (oldByText[b.key] ?? []).filter {
            let a = previous.lines[$0]
            return !usedOld.contains($0) && abs(a.centerY - oldY) <= tolerance &&
                abs(a.x - b.x) <= xTolerance
        }
        if matches.count == 1 {
            usedOld.insert(matches[0])
            matched.append(i)
        } else if oldY + b.height / 2 < Double(previous.height) - tolerance {
            hasUnmatchedOverlap = true
        }
    }
    // Preserve whole pages if an overlapping area has different OCR text.
    // This avoids moving uncertain lines to the wrong position or hiding messages.
    if hasUnmatchedOverlap { return result("ambiguousText", best.shift) }
    return result("aligned", best.shift, matched)
}

func run() throws -> Bool {
    let args = Array(CommandLine.arguments.dropFirst())
    if args.count == 2 && ["--lines", "--page"].contains(args[0]) {
        let page = try recognize(URL(fileURLWithPath: args[1]))
        let json = try args[0] == "--page" ? JSONEncoder().encode(page) : JSONEncoder().encode(page.lines.map(\.text))
        FileHandle.standardOutput.write(json + Data([10]))
        return true
    }
    guard args.count >= 3, ["--output", "--from-pages"].contains(args[0]) else {
        throw Failure("用法  swift transcribe.swift --output 目录 旧截图.png [新截图.png ...]  或  --lines/--page 截图.png")
    }
    let fm = FileManager.default
    let directory = URL(fileURLWithPath: args[1], isDirectory: true)
    try fm.createDirectory(at: directory, withIntermediateDirectories: true)
    let transcript = directory.appendingPathComponent("transcript.txt")
    let metadata = directory.appendingPathComponent("ocr.json")
    for url in [transcript, metadata] where fm.fileExists(atPath: url.path) {
        throw Failure("目标文件已存在，请使用新的输出目录。文件路径 " + url.path)
    }
    var records: [PageRecord] = []
    var sections: [String] = []
    for path in args.dropFirst(2) {
        let url = URL(fileURLWithPath: path)
        let page: Page = try autoreleasepool {
            if args[0] == "--from-pages" {
                return try JSONDecoder().decode(Page.self, from: Data(contentsOf: url))
            }
            return try recognize(url)
        }
        let boundary = overlap(previous: records.last?.image, current: page)
        let omit = Set(boundary.matchedLineIndices)
        var section = ["〔第 \(records.count + 1) 屏 · \(page.file)〕"]
        switch boundary.status {
        case "blank": section.append("〔未识别到文字，请核对原图。〕")
        case "unverified", "ambiguousText":
            section.append("〔与上一屏的衔接待核对。本屏保留全部文字，可能重复或有缺口。〕")
        case "identicalImage": section.append("〔与上一张图片完全相同。〕")
        default: break
        }
        section += page.lines.enumerated().compactMap { omit.contains($0.offset) ? nil : $0.element.text }
        sections.append(section.joined(separator: "\n"))
        records.append(PageRecord(image: page, boundary: boundary))
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let json = try encoder.encode(records)
    let text = sections.joined(separator: "\n\n") + "\n"
    // Exclusive writes keep concurrent invocations from replacing a prior result.
    try text.data(using: .utf8)!.write(to: transcript, options: .withoutOverwriting)
    do { try json.write(to: metadata, options: .withoutOverwriting) }
    catch { try? fm.removeItem(at: transcript); throw error }
    return records.contains { !$0.image.lines.isEmpty }
}

do {
    if try !run() {
        FileHandle.standardError.write(Data("所有截图均未识别到文字。\n".utf8))
        exit(2)
    }
} catch {
    FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
    exit(1)
}
