"""Run reversible tasks on real macOS apps without keeping the user's focus.

The desktop driver presses accessibility actions and, when an app comes forward,
sends the previous app back. Each task records the front process and the pointer
before and after. A task is kept only when both are unchanged; a task that moves
them is a failure of the driver and is still recorded so the report can say so.
Nothing here opens a document the user already had, and nothing changes Settings.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target/release/sicu-desktop-driver"
OUT = ROOT / "reports" / "desktop-v1" / "real_tasks.json"


class Driver:
    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [str(BIN)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )

    def call(self, payload: dict) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("desktop driver closed its stdout")
        return json.loads(line)

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=5)


def attention(driver: Driver) -> dict:
    report = driver.call({"op": "diagnose"})
    diagnosis = report.get("diagnosis") or {}
    return {
        "front": diagnosis.get("front_pid"),
        "pointer": diagnosis.get("pointer"),
        "ok": bool(report.get("ok")),
    }


def same(before: dict, after: dict) -> bool:
    if before.get("front") != after.get("front"):
        return False
    a = before.get("pointer") or [0, 0]
    b = after.get("pointer") or [0, 0]
    return abs(a[0] - b[0]) <= 2 and abs(a[1] - b[1]) <= 2


def find(elements, names):
    """Exact label match only. A short name such as AC must not match a longer label."""
    wanted = [n.casefold() for n in names]
    for element in elements:
        label = (element.get("label") or "").strip()
        if label.casefold() in wanted:
            return element
    return None


def observe(driver: Driver) -> dict:
    seen = driver.call({"op": "observe"})
    if not seen.get("ok"):
        return {"elements": [], "error": seen.get("error")}
    return seen["observation"]


def click(driver: Driver, element) -> dict:
    return driver.call({"op": "act", "action": {"type": "click", "target": element["id"]}})


def run_task(driver: Driver, app: str, name: str, body) -> dict:
    before = attention(driver)
    wrong = 0
    success = False
    detail = ""
    try:
        opened = driver.call({"op": "act", "action": {"type": "open_app", "name": app}})
        if not opened.get("ok"):
            detail = opened.get("error") or "app did not open"
        else:
            success, wrong, detail = body(driver)
    except Exception as exc:  # a refused action is a result, not a crash
        detail = str(exc)
        success = False
    after = attention(driver)
    if not same(before, after):
        print(
            f"focus changed front {before.get('front')} -> {after.get('front')} "
            f"pointer {before.get('pointer')} -> {after.get('pointer')}",
            file=sys.stderr,
        )
    return {
        "app": app,
        "name": name,
        "success": bool(success),
        "wrong_actions": wrong,
        "focus_kept": same(before, after),
        "detail": detail,
    }


def click_then_clear(names, clear_names):
    def body(driver: Driver):
        screen = observe(driver)
        button = find(screen.get("elements", []), names)
        if button is None:
            return False, 0, "the control is not in the tree"
        pressed = click(driver, button)
        if not pressed.get("ok"):
            return False, 0, pressed.get("error") or "click refused"
        screen = observe(driver)
        clear = find(screen.get("elements", []), clear_names)
        if clear is None:
            return False, 0, "cleared control is missing"
        cleared = click(driver, clear)
        if not cleared.get("ok"):
            return False, 1, cleared.get("error") or "clear refused"
        return True, 0, "clicked and cleared"

    return body


def scroll_safe(titles, needles):
    """Switch to a safe window after open_app, and scroll only that window."""

    def body(driver: Driver):
        switch_to(driver, titles)
        screen = observe(driver)
        title = (screen.get("window") or "").casefold()
        if not any(n.casefold() in title for n in needles):
            return False, 0, "refused a window that is not the safe one"
        return scroll_and_back(driver)

    return body


def scroll_and_back(driver: Driver):
    # No target: the driver scrolls the window's scroll area. A button has none.
    action = {"type": "scroll", "direction": "down", "amount": 0.3}
    down = driver.call({"op": "act", "action": action})
    if not down.get("ok"):
        return False, 0, down.get("error") or "scroll refused"
    action["direction"] = "up"
    up = driver.call({"op": "act", "action": action})
    if not up.get("ok"):
        return False, 0, up.get("error") or "scroll back refused"
    return True, 0, "scrolled and scrolled back"


def type_and_clear(driver: Driver):
    screen = observe(driver)
    field = None
    for element in screen.get("elements", []):
        role = (element.get("role") or "").lower()
        if element.get("sensitive"):
            continue
        if any(part in role for part in ("textarea", "text", "area", "field", "search")) and role not in {
            "statictext",
            "text",
        }:
            field = element
            break
    if field is None:
        return False, 0, "no text field"
    wrote = driver.call({
        "op": "act",
        "action": {"type": "set_value", "target": field["id"], "value": "wcd71"},
    })
    if not wrote.get("ok"):
        return False, 0, wrote.get("error") or "set_value refused"
    cleared = driver.call({
        "op": "act",
        "action": {"type": "set_value", "target": field["id"], "value": ""},
    })
    if not cleared.get("ok"):
        return False, 0, cleared.get("error") or "clear refused"
    return True, 0, "typed and cleared"


def switch_to(driver: Driver, titles) -> None:
    for title in titles:
        switched = driver.call({"op": "act", "action": {"type": "switch_window", "title": title}})
        if switched.get("ok"):
            return


def main() -> int:
    if not BIN.is_file():
        raise SystemExit(f"missing {BIN}")
    driver = Driver()
    tasks = []
    clear = ["지우기", "모두 지우기", "AC", "All Clear", "Clear"]
    specs = [
        ("Calculator", "clear the display", click_then_clear(clear, clear)),
        ("Calculator", "digit 1", click_then_clear(["1"], clear)),
        ("Calculator", "digit 2", click_then_clear(["2"], clear)),
        ("Calculator", "digit 3", click_then_clear(["3"], clear)),
        ("Calculator", "digit 4", click_then_clear(["4"], clear)),
        ("Calculator", "digit 5", click_then_clear(["5"], clear)),
        ("Calculator", "percent", click_then_clear(["퍼센트", "%"], clear)),
        ("Calculator", "add", click_then_clear(["더하기", "+"], clear)),
        ("Calculator", "subtract", click_then_clear(["빼기", "−", "-"], clear)),
        ("Calculator", "multiply", click_then_clear(["곱하기", "×", "*"], clear)),
        ("Calculator", "divide", click_then_clear(["나누기", "÷", "/"], clear)),
        ("Dictionary", "scroll down", scroll_and_back),
        ("Dictionary", "type and clear the search", type_and_clear),
        ("Grapher", "scroll", scroll_and_back),
        ("Font Book", "scroll", scroll_and_back),
        ("Preview", "scroll the generated picture", scroll_safe(["wcd71"], ["wcd71"])),
        ("Calculator", "digit 6", click_then_clear(["6"], clear)),
        ("Calculator", "digit 7", click_then_clear(["7"], clear)),
        ("Calculator", "digit 8", click_then_clear(["8"], clear)),
        ("Calculator", "digit 9", click_then_clear(["9"], clear)),
        ("Calculator", "digit 0", click_then_clear(["0"], clear)),
        ("Finder", "scroll Applications", scroll_safe(["Applications", "응용 프로그램"], ["application", "응용 프로그램"])),
    ]
    try:
        subprocess.run(["/usr/bin/open", "-g", "/tmp/wcd71-desktop-preview.png"], check=False)
        subprocess.run(["/usr/bin/open", "-g", "/Applications"], check=False)
        time.sleep(0.5)
        for app, name, body in specs:
            result = run_task(driver, app, name, body)
            tasks.append(result)
            print(
                f"{result['app']} {result['name']} success {result['success']} "
                f"focus {result['focus_kept']}",
                file=sys.stderr,
            )
            time.sleep(0.05)
    finally:
        driver.close()
    successes = sum(1 for t in tasks if t["success"])
    wrong = sum(t["wrong_actions"] for t in tasks)
    handed = sum(1 for t in tasks if not t["success"])
    report = {
        "success_pct": round(100.0 * successes / len(tasks), 2) if tasks else None,
        "hand_back_pct": round(100.0 * handed / len(tasks), 2) if tasks else None,
        "wrong_actions": wrong,
        "tasks": tasks,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"tasks": len(tasks), "apps": len({t["app"] for t in tasks}), "success_pct": report["success_pct"], "focus": all(t["focus_kept"] for t in tasks)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
