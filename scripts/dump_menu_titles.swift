import AppKit
import ApplicationServices
import Foundation

/// Menu-bar titles of a running app. Skips the Window menu and Open Recent, which name documents.
let skipMenus = [
    "window", "윈도우", "창", "ventana", "fenêtre", "fenster",
    "open recent", "최근 사용 열기", "최근 사용", "recent items",
]

func copyValue(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
    var value: CFTypeRef?
    guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success else {
        return nil
    }
    return value
}

func title(of element: AXUIElement) -> String {
    copyValue(element, kAXTitleAttribute as String) as? String ?? ""
}

func children(of element: AXUIElement) -> [AXUIElement] {
    guard let value = copyValue(element, kAXChildrenAttribute as String) else { return [] }
    return value as? [AXUIElement] ?? []
}

func usable(_ text: String) -> Bool {
    if text.count < 2 || text.count > 40 { return false }
    if text.contains("/") || text.contains("\n") { return false }
    return text.contains(where: { $0.isLetter })
}

func walk(_ element: AXUIElement, into out: inout [String], depth: Int, skipping: Bool) {
    if depth > 3 { return }
    let name = title(of: element)
    let folded = name.folding(options: [.caseInsensitive, .diacriticInsensitive], locale: .current)
    let skip = skipping || skipMenus.contains(where: { folded == $0 || folded.hasPrefix($0) })
    if !skip && usable(name) && !out.contains(name) {
        out.append(name)
    }
    if skip && depth > 0 { return }
    for child in children(of: element) {
        walk(child, into: &out, depth: depth + 1, skipping: skip)
    }
}

let wanted = CommandLine.arguments.dropFirst()
let running = NSWorkspace.shared.runningApplications
var result: [[String: Any]] = []
for app in running {
    let bundle = app.bundleURL?.deletingPathExtension().lastPathComponent ?? ""
    let name = app.localizedName ?? bundle
    guard wanted.contains(bundle) || wanted.contains(name) else { continue }
    let ax = AXUIElementCreateApplication(app.processIdentifier)
    guard let bar = copyValue(ax, kAXMenuBarAttribute as String) else { continue }
    let menu = bar as! AXUIElement
    var items: [String] = []
    walk(menu, into: &items, depth: 0, skipping: false)
    result.append(["app": name, "items": items])
}
let data = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted])
FileHandle.standardOutput.write(data)
print()
