"""Offline terminal tests. Run with ../dsh/venv/bin/python harness/test_dsv41_pty.py."""

import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import tempfile
import termios
import time
import unittest


CHILD = """
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import dsv41_term as d

def clipboard():
    items = json.loads(Path("fake-clipboard").read_text())
    return items["text"], items["images"]

def ask(self, blocks):
    text = blocks[0]["text"]
    images = [b["data"] for b in blocks if b["type"] == "image"]
    if images:
        text = [text, images]
    if text == "approval":
        with ThreadPoolExecutor(1) as pool:
            text = pool.submit(d.terminal_input().approve).result()
    print('RECEIVED', json.dumps(text), flush=True)

d.server_ok = lambda base: True
d.read_clipboard = clipboard
d.Term.start = lambda self, resume=None: None
d.Term.banner = lambda self: None
d.Term.ask = ask
raise SystemExit(d.main(['--home', 'home']))
"""
LEFT, RIGHT, DELETE = "\x1b[D", "\x1b[C", "\x1b[3~"


class TerminalTests(unittest.TestCase):
    def start(self, color=True, backspace=""):
        home = self.enterContext(tempfile.TemporaryDirectory())
        env = dict(os.environ, HOME=home, TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   PYTHONPATH=str(Path(__file__).resolve().parent), DSV41_BACKSPACE=backspace)
        if color:
            env.pop("NO_COLOR", None)
        else:
            env["NO_COLOR"] = "1"
        self.fd, slave = os.openpty()
        self.addCleanup(os.close, self.fd)
        try:
            termios.tcsetwinsize(slave, (14, 24))
            self.proc = subprocess.Popen([sys.executable, "-u", "-c", CHILD], cwd=home, env=env,
                                         stdin=slave, stdout=slave, stderr=slave)
            self.addCleanup(self.proc.wait)
            self.addCleanup(self.proc.kill)
        finally:
            os.close(slave)
        self.pending = b""
        self.prompt()
        return Path(home)

    def until(self, marker):
        deadline = time.monotonic() + 5
        while marker not in self.pending:
            if not select.select([self.fd], [], [], max(0, deadline - time.monotonic()))[0]:
                self.fail(f"Timeout waiting for {marker!r}: {self.pending!r}")
            data = os.read(self.fd, 65536)
            self.assertTrue(data, f"Unexpected EOF: {self.pending!r}")
            self.pending += data
        before, _, self.pending = self.pending.partition(marker)
        return before

    def prompt(self, expected=None):
        # Wait for a new editing session. Redraws can repeat the prompt mid-edit.
        transcript = self.until(b"\x1b[?2004h")
        self.until(b"dsv41>")
        sent = [json.loads(s) for s in re.findall(rb"RECEIVED ([^\r\n]+)", transcript)]
        self.assertEqual(sent, [] if expected is None else [expected])

    def press(self, keys):
        os.write(self.fd, keys.encode())

    def test_delete_and_motion(self):
        self.start()
        prefix = "窄窗口自动换行测试" * 3
        for key in ("\x08", "\x7f"):
            self.press(prefix + "甲乙丙" + LEFT + key + "X\r")
            self.prompt(prefix + "甲X丙")
        self.press("甲乙丙" + LEFT * 2 + DELETE + "X\r")
        self.prompt("甲X丙")
        self.press("前e\u0301👍🏽后" + LEFT * 2 + "\x7f" + DELETE + "\r")
        self.prompt("前后")
        self.press("前👍🏽后\nAB\x1b[A\x7f\r")
        self.prompt("前后\nAB")
        self.press("行首\x01\x7fX\x05\x7f\r")
        self.prompt("X行")
        self.press("\x04")
        self.assertEqual(self.proc.wait(timeout=5), 0)

    def test_remapped_backspace_and_ctrl_d(self):
        self.start(backspace="delete")
        self.press("abc" + LEFT + DELETE + "X\r")
        self.prompt("aXc")
        self.press("abc" + LEFT + "\x04\r")
        self.prompt("ab")

    def test_multiline_and_cancel_no_color(self):
        self.start(color=False)
        self.press("取消这条\x03")
        self.prompt()
        self.press("甲\n乙" + LEFT * 2 + "一" + RIGHT + "二\r")
        self.prompt("甲一\n二乙")
        self.press("第一行\\\r第二行\r")
        self.prompt("第一行\n第二行")
        self.press("\x1b[200~line1\r\n    line2\x1b[201~")
        self.until(b"line2")
        self.press("!\r")
        self.prompt("line1\n    line2!")
        self.press("\x1b[200~  /exit now\r\n\tfile\\\x1b[201~\r")
        self.prompt("  /exit now\n\tfile\\")
        self.press("first\x1b\rsecond\r")
        self.prompt("first\nsecond")
        self.press("\x1b[A!\r")
        self.prompt("first\nsecond!")

    def test_completion(self):
        home = self.start()
        (home / "示例 目录").mkdir()
        (home / "示例 目录/文档.txt").touch()
        self.press('解释 @"示例 目录/文\t')
        self.until(b".txt")
        self.press(' 这里\r')
        self.prompt('解释 @"示例 目录/文档.txt" 这里')

    def test_history_search_and_command_paste(self):
        self.start()
        self.press("alpha\r")
        self.prompt("alpha")
        self.press("beta\r")
        self.prompt("beta")
        self.press("\x12alpha\r\x05!\r")
        self.prompt("alpha!")
        self.press("\x1b[200~/exit something\r\nsecond line\x1b[201~\r")
        self.prompt("/exit something\nsecond line")

    def test_approval_needs_fresh_reply(self):
        self.start()
        for keys, answer in [("\x03", False), ("是\r", True)]:
            self.press("approval\ry\r")
            self.until(b"[y/N]")
            self.press(keys)
            self.prompt(answer)
        self.press("\x1b[A!\r")
        self.prompt("approval!")

    def test_replace_selection_and_preserve_multiline(self):
        home = self.start()
        left = "\x1b[1;2D"
        self.press("保留e\u0301👍🏽" + left * 2 + "\x1b[200~替换\x1b[201~\r")
        self.prompt("保留替换")
        (home / "fake-clipboard").write_text(json.dumps({"text": "a\r\n  b\r", "images": []}))
        self.press("old" + left * 3 + "\x16end\r")
        self.prompt("a\n  b\nend")
        self.press("/paste 不要误发文本\r")
        self.prompt()

    def test_draft_attachments(self):
        home = self.start()

        def copy_image(data):
            block = {"type": "image", "mimeType": "image/png", "data": data}
            (home / "fake-clipboard").write_text(json.dumps({"text": "", "images": [block]}))

        copy_image("first")
        self.press("看图\x16")
        self.until("[图片 1]".encode())
        copy_image("second")
        self.press("\x16\r")
        self.prompt(["看图", ["first", "second"]])
        self.press("\x1b[A!\r")
        self.prompt("看图!")
        self.press("\x16\x16\x7f\r")
        self.prompt(["请看图片。", ["second"]])
        self.press("\x16\x03")
        self.prompt()
        self.press("已取消\r")
        self.prompt("已取消")
        self.press("/paste 这是什么？\r")
        self.prompt(["这是什么？", ["second"]])
        self.assertNotIn(b"second", (home / "repl_history").read_bytes())


if __name__ == "__main__":
    unittest.main()
