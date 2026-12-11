import AppKit
import CoreGraphics
import CoreImage
import CoreMedia
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

let help = """
capture list
capture bands IMAGE HEADER_END BODY_TOP BODY_END HEADER.png BODY.png
capture check
capture shot WINDOW_ID OUTPUT.png [--rect X,Y,W,H] [--mode auto|window|display|native]
capture scroll WINDOW_ID X Y PIXELS
capture native-scroll WINDOW_ID X Y PIXELS
capture surfaces
capture menu-shot WINDOW_ID OUTPUT.png
capture dismiss-menu WINDOW_ID
capture point WINDOW_ID click|right|shift-click X Y
capture clipboard-version

Coordinates are normalized to the exact WeChat window, measured from its upper left.
Positive scroll pixels request older messages. The window must already be in front.
Auto captures just the window. For windows that also allow legacy sharing it can
retry a blank frame with a display stream filtered to that one window and crop.
Native mode opens WeChat’s Control-Command-A screenshot editor, reads the selected
pane from its preview, and dismisses that editor with Escape.
Existing outputs are never replaced.
"""
let wechatID = "com.tencent.xinWeChat"
struct Failure: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

struct Window {
    let id: CGWindowID
    let pid: pid_t
    let layer: Int
    let title: String
    let bounds: CGRect
    let alpha: Double
    let sharingState: UInt32?

    init?(_ row: [String: Any]) {
        guard let number = row[kCGWindowNumber as String] as? NSNumber,
              let owner = row[kCGWindowOwnerPID as String] as? NSNumber,
              let rect = row[kCGWindowBounds as String] as? [String: CGFloat],
              let x = rect["X"], let y = rect["Y"], let w = rect["Width"], let h = rect["Height"]
        else { return nil }
        id = number.uint32Value
        pid = owner.int32Value
        layer = (row[kCGWindowLayer as String] as? NSNumber)?.intValue ?? 0
        title = row[kCGWindowName as String] as? String ?? ""
        bounds = CGRect(x: x, y: y, width: w, height: h)
        alpha = (row[kCGWindowAlpha as String] as? NSNumber)?.doubleValue ?? 1
        sharingState = (row[kCGWindowSharingState as String] as? NSNumber)?.uint32Value
    }

    var isWeChat: Bool {
        layer == 0 && alpha > 0 && NSRunningApplication(processIdentifier: pid)?.bundleIdentifier == wechatID
    }

    var isWeChatSurface: Bool {
        [0, 3, 8, 21, 25, 27, 28, 29, 30, 101].contains(layer) && alpha > 0 &&
            NSRunningApplication(processIdentifier: pid)?.bundleIdentifier == wechatID
    }
}

func windows() throws -> [Window] {
    guard let rows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements],
                                                kCGNullWindowID) as? [[String: Any]]
    else { throw Failure("Cannot read on-screen window geometry.") }
    return rows.compactMap(Window.init)
}

func window(_ id: CGWindowID) throws -> Window {
    guard let found = try windows().first(where: { $0.id == id && $0.isWeChat }) else {
        throw Failure("The selected window is no longer an on-screen WeChat window.")
    }
    return found
}

func shareableContent() async throws -> SCShareableContent {
    guard CGPreflightScreenCaptureAccess() else {
        throw Failure("macOS has not granted this host Screen Recording access.")
    }
    return try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
}

func shareableWindow(_ w: Window, in content: SCShareableContent) -> SCWindow? {
    content.windows.first {
        $0.windowID == w.id && $0.owningApplication?.processID == w.pid &&
            $0.owningApplication?.bundleIdentifier == wechatID
    }
}

// The Dock can expose a transparent layer-20 window covering an entire display.
// Ignore it for PID-targeted scrolling only when the point is well inside usable
// desktop space. Small Dock or menu windows still count as actual obstructions.
func isDockBackdrop(_ w: Window, over region: CGRect) -> Bool {
    guard w.layer == Int(CGWindowLevelForKey(.dockWindow)),
          NSRunningApplication(processIdentifier: w.pid)?.bundleIdentifier?.lowercased() == "com.apple.dock"
    else { return false }
    return NSScreen.screens.contains { screen in
        guard let number = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber
        else { return false }
        let bounds = CGDisplayBounds(number.uint32Value)
        let usable = screen.visibleFrame
        let usableTopLeft = CGRect(x: bounds.minX + usable.minX - screen.frame.minX,
                                   y: bounds.minY + screen.frame.maxY - usable.maxY,
                                   width: usable.width, height: usable.height)
        return w.bounds.contains(bounds.insetBy(dx: 2, dy: 2)) &&
            usableTopLeft.insetBy(dx: 100, dy: 100).contains(region)
    }
}

func requireVisible(_ expected: Window, region: CGRect, foreground: Bool, allowMenu: Bool = false) throws {
    let ordered = try windows()
    guard let index = ordered.firstIndex(where: { $0.id == expected.id }),
          (allowMenu ? ordered[index].isWeChatSurface : ordered[index].isWeChat), ordered[index].pid == expected.pid,
          ordered[index].bounds == expected.bounds else {
        throw Failure("The WeChat window changed. Re-select its ID and crop.")
    }
    if foreground && NSWorkspace.shared.frontmostApplication?.processIdentifier != expected.pid {
        throw Failure("Bring the WeChat conversation to the foreground before scrolling.")
    }
    let covered = ordered[..<index].contains { above in
        guard above.alpha > 0, above.bounds.intersects(region) else { return false }
        return !(foreground && isDockBackdrop(above, over: region))
    }
    if covered {
        throw Failure("Another window overlaps the selected region. Uncover the conversation first.")
    }
}

func normalized(_ s: String) throws -> CGFloat {
    guard let n = Double(s), n.isFinite, (0...1).contains(n) else {
        throw Failure("Window coordinates must be finite numbers between 0 and 1.")
    }
    return CGFloat(n)
}

func readRect(_ s: String) throws -> CGRect {
    let v = try s.components(separatedBy: ",").map(normalized)
    guard v.count == 4, v[2] > 0, v[3] > 0,
          v[0] + v[2] <= 1.0000001, v[1] + v[3] <= 1.0000001 else {
        throw Failure("Use a positive X,Y,W,H crop wholly within the selected window.")
    }
    return CGRect(x: v[0], y: v[1], width: v[2], height: v[3])
}

func project(_ r: CGRect, into b: CGRect) -> CGRect {
    CGRect(x: b.minX + r.minX * b.width, y: b.minY + r.minY * b.height,
           width: r.width * b.width, height: r.height * b.height)
}

final class FirstFrame: NSObject, SCStreamOutput {
    let ready = DispatchSemaphore(value: 0)
    private(set) var image: CGImage?
    func stream(_ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer,
                of type: SCStreamOutputType) {
        guard image == nil, type == .screen, sample.isValid,
              let info = CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false)
                as? [[SCStreamFrameInfo: Any]],
              let status = info.first?[.status] as? NSNumber,
              status.intValue == SCFrameStatus.complete.rawValue,
              let pixelBuffer = sample.imageBuffer else { return }
        let ci = CIImage(cvPixelBuffer: pixelBuffer)
        image = CIContext().createCGImage(ci, from: ci.extent)
        if image != nil { ready.signal() }
    }
}

func captureShot(_ w: Window, _ rect: CGRect, displayCrop: Bool) async throws -> CGImage {
    let region = project(rect, into: w.bounds)
    if displayCrop { try requireVisible(w, region: region, foreground: false) }
    let content = try await shareableContent()
    guard let target = shareableWindow(w, in: content) else {
        throw Failure("The selected WeChat window is unavailable to ScreenCaptureKit.")
    }
    let display = content.displays.max {
        func area(_ d: SCDisplay) -> CGFloat {
            let r = CGDisplayBounds(d.displayID).intersection(region)
            return r.isNull ? 0 : r.width * r.height
        }
        return area($0) < area($1)
    }
    guard let display = display, CGDisplayBounds(display.displayID).intersects(region) else {
        throw Failure("The requested crop does not intersect a connected display.")
    }
    let config = SCStreamConfiguration()
    let filter: SCContentFilter
    let sourceSize: CGSize
    if displayCrop {
        let bounds = CGDisplayBounds(display.displayID)
        guard bounds.contains(region) else { throw Failure("Keep the full crop on one display.") }
        // A compositor allowlist excludes other windows even if an overlay appears mid-frame.
        filter = SCContentFilter(display: display, including: [target])
        config.sourceRect = region.offsetBy(dx: -bounds.minX, dy: -bounds.minY)
        sourceSize = region.size
    } else {
        filter = SCContentFilter(desktopIndependentWindow: target)
        // Public since macOS 14. Check at runtime to also build with the macOS 13 SDK.
        if config.responds(to: NSSelectorFromString("setIgnoreShadowsSingleWindow:")) {
            config.setValue(true, forKey: "ignoreShadowsSingleWindow")
        }
        sourceSize = w.bounds.size
    }
    let mode = CGDisplayCopyDisplayMode(display.displayID)
    let scale = mode.map { CGFloat($0.pixelWidth) / CGFloat(max(1, $0.width)) } ?? 1
    config.width = max(1, Int((sourceSize.width * scale).rounded()))
    config.height = max(1, Int((sourceSize.height * scale).rounded()))
    config.pixelFormat = kCVPixelFormatType_32BGRA
    config.showsCursor = false
    config.queueDepth = 3
    let stream = SCStream(filter: filter, configuration: config, delegate: nil)
    let output = FirstFrame()
    try stream.addStreamOutput(output, type: .screen, sampleHandlerQueue: DispatchQueue(label: "wechat.ocr.frame"))
    try await stream.startCapture()
    let received = await withCheckedContinuation { done in
        DispatchQueue.global().async { done.resume(returning: output.ready.wait(timeout: .now() + 4) == .success) }
    }
    try await stream.stopCapture()
    guard received, let image = output.image else {
        throw Failure("No complete frame from WeChat. Check Screen Recording access and the window.")
    }
    if displayCrop {
        try requireVisible(w, region: region, foreground: false)
        return image
    }
    guard try windows().contains(where: {
        $0.id == w.id && $0.pid == w.pid && $0.layer == w.layer && $0.bounds == w.bounds
    }) else {
        throw Failure("The selected WeChat window moved or resized during capture.")
    }
    let size = CGRect(x: 0, y: 0, width: image.width, height: image.height)
    guard let crop = image.cropping(to: project(rect, into: size).integral.intersection(size)) else {
        throw Failure("The requested crop has no visible pixels.")
    }
    return crop
}

func hasContent(_ image: CGImage) -> Bool {
    let n = 96
    var bytes = [UInt8](repeating: 0, count: n*n)
    return bytes.withUnsafeMutableBytes { buf in
        guard let context = CGContext(data: buf.baseAddress, width: n, height: n, bitsPerComponent: 8,
                                      bytesPerRow: n, space: CGColorSpaceCreateDeviceGray(),
                                      bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
        context.draw(image, in: CGRect(x: 0, y: 0, width: n, height: n))
        let v = buf.bindMemory(to: UInt8.self)
        let mean = Double(v.reduce(0) { $0 + Int($1) }) / Double(v.count)
        return v.reduce(0) { $0 + (abs(Double($1)-mean) > 10 ? 1 : 0) } >= 12
    }
}

func writePNG(_ image: CGImage, to path: String) throws {
    let data = NSMutableData()
    guard let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil)
    else { throw Failure("Cannot encode image.") }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else { throw Failure("PNG encoding failed.") }
    try (data as Data).write(to: URL(fileURLWithPath: path), options: .withoutOverwriting)
}

func movePointer(to point: CGPoint) throws {
    guard let event = CGEvent(mouseEventSource: nil, mouseType: .mouseMoved,
                              mouseCursorPosition: point, mouseButton: .left) else {
        throw Failure("Cannot park the screenshot magnifier.")
    }
    event.post(tap: .cghidEventTap)
}

func nativeKey(_ key: CGKeyCode, flags: CGEventFlags, pid: pid_t) throws {
    guard NSWorkspace.shared.frontmostApplication?.processIdentifier == pid,
          CGPreflightPostEventAccess() else {
        throw Failure("Bring WeChat to the foreground and enable Accessibility for the host app.")
    }
    for down in [true, false] {
        guard let event = CGEvent(keyboardEventSource: nil, virtualKey: key, keyDown: down) else {
            throw Failure("Cannot create screenshot shortcut event.")
        }
        event.flags = flags
        event.post(tap: .cghidEventTap)
        usleep(35000)
    }
}

func nativeOverlay(_ win: Window, pid: pid_t, display: CGRect) -> Bool {
    win.pid == pid && win.alpha > 0 && win.layer > Int(CGWindowLevelForKey(.normalWindow)) &&
        win.bounds.insetBy(dx: -2, dy: -2).contains(display) &&
        display.insetBy(dx: -2, dy: -2).contains(win.bounds)
}

func parkPoint(in bounds: CGRect, awayFrom pane: CGRect) -> CGPoint {
    // Prefer a left or right gutter so the native magnifier misses the chat.
    let inset = min(32, min(bounds.width, bounds.height) * 0.04)
    let inside = bounds.insetBy(dx: inset, dy: inset)
    let y = inside.minY + inside.height * 0.15
    let left = pane.minX - inside.minX, right = inside.maxX - pane.maxX
    if max(left, right) > 160 {
        return CGPoint(x: left >= right ? inside.minX : inside.maxX, y: y)
    }
    // A detached chat may fill the screen. Keep the cursor near the composer.
    return CGPoint(x: right > left ? inside.maxX : inside.minX, y: inside.maxY)
}

func nativeShot(_ main: Window, _ rect: CGRect) async throws -> CGImage {
    guard CGPreflightScreenCaptureAccess(), CGPreflightPostEventAccess() else {
        throw Failure("Native capture needs Screen Recording and Accessibility for the host app.")
    }
    let region = project(rect, into: main.bounds)
    let displays = try await shareableContent().displays.map { CGDisplayBounds($0.displayID) }
    guard let display = displays.first(where: { $0.contains(region) }) else {
        throw Failure("Keep the entire chat pane on one display.")
    }
    let before = try windows()
    guard let index = before.firstIndex(where: { $0.id == main.id && $0.pid == main.pid }),
          NSWorkspace.shared.frontmostApplication?.processIdentifier == main.pid else {
        throw Failure("Bring the selected WeChat conversation to the foreground.")
    }
    if before.contains(where: { w in displays.contains { nativeOverlay(w, pid: main.pid, display: $0) } }) {
        throw Failure("An existing WeChat screenshot session is open. Finish or cancel it first.")
    }
    // WindowServer may advertise a transparent display-sized Dock backdrop.
    // A real foreign window (or another WeChat conversation) overlapping this pane is unsafe.
    for w in before[..<index] where w.alpha > 0 && w.bounds.intersects(region) {
        if w.pid == main.pid && w.layer > 0 { continue }
        if w.layer == Int(CGWindowLevelForKey(.dockWindow)) && w.bounds == display &&
            NSRunningApplication(processIdentifier: w.pid)?.bundleIdentifier?.lowercased() == "com.apple.dock" { continue }
        throw Failure("Another window covers the requested conversation. Uncover it first.")
    }
    let oldIDs = Set(before.map(\.id))
    try movePointer(to: parkPoint(in: main.bounds.intersection(display), awayFrom: region))
    try await Task.sleep(nanoseconds: 180_000_000)
    try nativeKey(0, flags: [.maskControl, .maskCommand], pid: main.pid)
    var created: Window?
    for _ in 0..<30 {
        let hits = try windows().filter { !oldIDs.contains($0.id) && nativeOverlay($0, pid: main.pid, display: display) }
        guard hits.count <= 1 else { throw Failure("Cannot identify a unique new WeChat screenshot editor.") }
        if let hit = hits.first { created = hit; break }
        try await Task.sleep(nanoseconds: 80_000_000)
    }
    guard let overlay = created else {
        throw Failure("WeChat did not open its screenshot editor. Check its Control-Command-A shortcut and WeChat’s Screen Recording access.")
    }
    func closeEditor() async throws {
        let visible = try windows()
        guard let n = visible.firstIndex(where: { $0.id == overlay.id && nativeOverlay($0, pid: main.pid, display: display) }) else { return }
        guard NSWorkspace.shared.frontmostApplication?.processIdentifier == main.pid,
              !visible[..<n].contains(where: { $0.pid == main.pid && $0.bounds.intersects(display) && $0.alpha > 0 })
        else { throw Failure("The active editor changed; close the native screenshot preview manually.") }
        try nativeKey(53, flags: [], pid: main.pid)
        for _ in 0..<20 {
            if try !windows().contains(where: { $0.id == overlay.id }) { return }
            try await Task.sleep(nanoseconds: 70_000_000)
        }
        throw Failure("The native screenshot preview did not close.")
    }
    let image: CGImage
    do {
        try movePointer(to: parkPoint(in: display, awayFrom: region))
        try await Task.sleep(nanoseconds: 360_000_000)
        let crop = CGRect(x: (region.minX - overlay.bounds.minX) / overlay.bounds.width,
                          y: (region.minY - overlay.bounds.minY) / overlay.bounds.height,
                          width: region.width / overlay.bounds.width, height: region.height / overlay.bounds.height)
        image = try await captureShot(overlay, crop, displayCrop: false)
        guard try window(main.id).bounds == main.bounds else {
            throw Failure("The chat window changed while WeChat opened its preview.")
        }
    } catch {
        try await closeEditor()
        throw error
    }
    try await closeEditor()
    return image
}

func scroll(_ w: Window, x: CGFloat, y: CGFloat, delta: Int32, physical: Bool) throws {
    let point = CGPoint(x: w.bounds.minX + x*w.bounds.width, y: w.bounds.minY + y*w.bounds.height)
    guard x > 0, y > 0, x < 1, y < 1, delta != 0, abs(Int(delta)) <= 4000 else {
        throw Failure("Choose an interior chat point and a nonzero scroll delta of up to 4000 pixels.")
    }
    guard CGPreflightPostEventAccess() else { throw Failure("macOS has not granted this host permission to post scroll events (Accessibility).") }
    try requireVisible(w, region: CGRect(origin: point, size: CGSize(width: 1, height: 1)), foreground: true)
    guard let event = CGEvent(scrollWheelEvent2Source: nil, units: .pixel, wheelCount: 1,
                              wheel1: delta, wheel2: 0, wheel3: 0) else { throw Failure("Cannot create scroll event.") }
    event.location = point
    if physical {
        try movePointer(to: point)
        usleep(50000)
        try requireVisible(w, region: CGRect(origin: point, size: CGSize(width: 1, height: 1)), foreground: true)
        event.post(tap: .cghidEventTap)
        return
    }
    event.setIntegerValueField(.mouseEventWindowUnderMousePointer, value: Int64(w.id))
    event.setIntegerValueField(.mouseEventWindowUnderMousePointerThatCanHandleThisEvent, value: Int64(w.id))
    event.postToPid(w.pid)
}

// Split the header and message area from the same frame. CGImage cropping
// uses pixel offsets from the upper left, including when the offset is zero.
func splitBands(_ args: [String]) throws {
    guard args.count == 7,
          let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: args[1]) as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        throw Failure("Expected bands IMAGE HEADER_END BODY_TOP BODY_END HEADER.png BODY.png")
    }
    let headerEnd = try normalized(args[2]), bodyTop = try normalized(args[3])
    let bodyEnd = try normalized(args[4])
    guard headerEnd > 0, headerEnd <= bodyTop, bodyTop < bodyEnd else {
        throw Failure("Invalid header or message region.")
    }
    let height = CGFloat(image.height)
    for (top, bottom, path) in [(CGFloat(0), headerEnd, args[5]), (bodyTop, bodyEnd, args[6])] {
        let y0 = (top * height).rounded(), y1 = (bottom * height).rounded()
        guard y1 > y0, let crop = image.cropping(to: CGRect(x: 0, y: y0,
                width: CGFloat(image.width), height: y1 - y0)) else {
            throw Failure("Empty image band.")
        }
        try writePNG(crop, to: path)
    }
}

func run(_ args: [String]) async throws {
    guard let cmd = args.first else { throw Failure(help) }
    if cmd == "bands" { try splitBands(args); return }
    if cmd == "--help" || cmd == "-h" { print(help); return }
    if cmd == "clipboard-version", args.count == 1 {
        print(NSPasteboard.general.changeCount)
        return
    }
    if cmd == "surfaces", args.count == 1 {
        let front = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let rows: [[String: Any]] = try windows().filter(\.isWeChatSurface).map { w in
            ["id": w.id, "title": w.title, "x": w.bounds.minX, "y": w.bounds.minY,
             "width": w.bounds.width, "height": w.bounds.height, "frontmost": w.pid == front,
             "layer": w.layer]
        }
        print(String(decoding: try JSONSerialization.data(withJSONObject: rows), as: UTF8.self))
        return
    }
    if cmd == "check", args.count == 1 {
        let flags = ["screenRecording": CGPreflightScreenCaptureAccess(), "postScrollEvents": CGPreflightPostEventAccess()]
        print(String(decoding: try JSONEncoder().encode(flags), as: UTF8.self))
        return
    }
    if cmd == "list", args.count == 1 {
        let front = NSWorkspace.shared.frontmostApplication?.processIdentifier
        // A legacy Core Graphics sharing value does not establish ScreenCaptureKit availability.
        let content = try? await shareableContent()
        let rows: [[String: Any]] = try windows().filter(\.isWeChat).map { w in
            ["id": w.id, "title": w.title, "x": w.bounds.minX, "y": w.bounds.minY,
             "width": w.bounds.width, "height": w.bounds.height, "frontmost": w.pid == front,
             "shareable": content.map { shareableWindow(w, in: $0) != nil } as Any]
        }
        print(String(decoding: try JSONSerialization.data(withJSONObject: rows), as: UTF8.self))
        return
    }
    guard args.count >= 2, let id = CGWindowID(args[1]) else { throw Failure(help) }
    if cmd == "menu-shot" || cmd == "dismiss-menu" || cmd == "point" {
        guard let w = try windows().first(where: { $0.id == id && $0.isWeChatSurface }),
              NSWorkspace.shared.frontmostApplication?.processIdentifier == w.pid else {
            throw Failure("The selected WeChat surface is no longer in front.")
        }
        if cmd == "dismiss-menu" {
            guard args.count == 2, (120...360).contains(w.bounds.width),
                  w.bounds.height > 80 else { throw Failure(help) }
            try requireVisible(w, region: CGRect(x: w.bounds.midX, y: w.bounds.midY, width: 1, height: 1),
                               foreground: true, allowMenu: true)
            try nativeKey(53, flags: [], pid: w.pid)
            for _ in 0..<12 {
                if try !windows().contains(where: { $0.id == w.id }) { return }
                try await Task.sleep(nanoseconds: 50_000_000)
            }
            throw Failure("The previously identified menu did not dismiss.")
        } else if cmd == "menu-shot" {
            guard args.count == 3, (120...360).contains(w.bounds.width),
                  !FileManager.default.fileExists(atPath: args[2]) else { throw Failure(help) }
            let image = try await captureShot(w, CGRect(x: 0, y: 0, width: 1, height: 1), displayCrop: false)
            guard hasContent(image) else { throw Failure("Empty menu screenshot.") }
            try writePNG(image, to: args[2])
        } else {
            guard args.count == 5, CGPreflightPostEventAccess(),
                  ["click", "right", "shift-click"].contains(args[2]) else { throw Failure(help) }
            let x = try normalized(args[3]), y = try normalized(args[4])
            guard x > 0, x < 1, y > 0, y < 1 else { throw Failure("Point must be inside the target surface.") }
            let p = CGPoint(x: w.bounds.minX + x*w.bounds.width, y: w.bounds.minY + y*w.bounds.height)
            let region = CGRect(origin: p, size: CGSize(width: 1, height: 1))
            try requireVisible(w, region: region, foreground: true, allowMenu: true)
            try movePointer(to: p)
            let right = args[2] == "right"
            let kinds: [CGEventType] = right ? [.rightMouseDown, .rightMouseUp] : [.leftMouseDown, .leftMouseUp]
            try requireVisible(w, region: region, foreground: true, allowMenu: true)
            for kind in kinds {
                guard let e = CGEvent(mouseEventSource: nil, mouseType: kind, mouseCursorPosition: p,
                                      mouseButton: right ? .right : .left) else { throw Failure("Cannot create click.") }
                e.flags = args[2] == "shift-click" ? .maskShift : []
                e.setIntegerValueField(.mouseEventClickState, value: 1)
                e.post(tap: .cghidEventTap)
                usleep(45000)
            }
        }
        return
    }
    if ["scroll", "native-scroll"].contains(cmd), args.count == 5, let delta = Int32(args[4]) {
        let w = try window(id)
        if cmd == "scroll" {
            let content = try await shareableContent()
            guard shareableWindow(w, in: content) != nil else {
                throw Failure("The selected WeChat window is unavailable to ScreenCaptureKit.")
            }
        }
        try scroll(w, x: normalized(args[2]), y: normalized(args[3]), delta: delta, physical: cmd == "native-scroll")
        return
    }
    guard cmd == "shot", args.count >= 3, args.count % 2 == 1 else { throw Failure(help) }
    var rect = CGRect(x: 0, y: 0, width: 1, height: 1)
    var mode = "auto"
    for i in stride(from: 3, to: args.count, by: 2) {
        switch args[i] {
        case "--rect": rect = try readRect(args[i+1])
        case "--mode" where ["auto", "window", "display", "native"].contains(args[i+1]): mode = args[i+1]
        default: throw Failure(help)
        }
    }
    guard !FileManager.default.fileExists(atPath: args[2]) else { throw Failure("Output already exists.") }
    let w = try window(id)
    if mode == "native" {
        let image = try await nativeShot(w, rect)
        guard hasContent(image) else { throw Failure("WeChat’s native screenshot preview is blank.") }
        try writePNG(image, to: args[2])
        return
    }
    let canUseDisplay = w.sharingState == CGWindowSharingType.readOnly.rawValue ||
        w.sharingState == CGWindowSharingType.readWrite.rawValue
    if mode == "display" && !canUseDisplay {
        throw Failure("Use the single-window ScreenCaptureKit mode for this window.")
    }
    var image: CGImage?
    if mode != "display" {
        let candidate = try await captureShot(w, rect, displayCrop: false)
        if hasContent(candidate) { image = candidate }
        else if mode == "window" || !canUseDisplay {
            throw Failure("Window image is blank or has no usable contrast.")
        }
    }
    if image == nil { image = try await captureShot(w, rect, displayCrop: true) }
    guard let output = image, hasContent(output) else { throw Failure("The selected capture region is blank.") }
    try writePNG(output, to: args[2])
}

do { try await run(Array(CommandLine.arguments.dropFirst())) }
catch { FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8)); exit(1) }
