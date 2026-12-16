"""Offline tests of prompt handling, using temporary files only."""

import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from prompt_toolkit.document import Document

import dsv41_term as term
from dsv41_input import PromptCompleter, PromptHistory


class InputTests(unittest.TestCase):
    def setUp(self):
        self.ws = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cwd = str(self.ws)
        self.enterContext(patch.object(term, "out"))

    def test_quoted_range_and_code_whitespace(self):
        (self.ws / "多 行.txt").write_text("不应发送\n第二行\n第三行\n也不发送\n")
        line = '    看 @"多 行.txt":2-3\n    缩进保留  \n'
        blocks, _ = term.build_input(line, cwd=self.cwd)
        self.assertEqual(blocks[0]["text"], line)
        self.assertEqual(blocks[1]["text"].splitlines()[1:-1], ["第二行", "第三行"])

    def test_drag_and_relative_img(self):
        path = self.ws / "图片 1.png"
        path.write_bytes(b"test")
        blocks, _ = term.build_input("看" + str(path).replace(" ", "\\ "), cwd=self.cwd)
        self.assertEqual(blocks[0]["text"], f'看"{path}"')
        self.assertEqual(blocks[1]["type"], "image")
        t = SimpleNamespace(cwd=self.cwd, send=Mock())
        term.Term.command(t, '/img "图片 1.png" 这个是什么？')
        t.send.assert_called_once_with("这个是什么？", [str(path)])
        (self.ws / "a.png").touch()
        term.Term.command(t, "/img a.png")
        t.send.assert_called_with("", [str(self.ws / "a.png")])

    def test_bad_attachment_does_not_run_a_turn(self):
        t = SimpleNamespace(cwd=self.cwd, ask=Mock())
        term.Term.send(t, "测试", [self.cwd])
        t.ask.assert_not_called()
        term.Term.send(t, "正常输入")
        t.ask.assert_called_once()

    def test_pasted_image_paths(self):
        image = self.ws / "a #1 中文.jpg"
        image.write_bytes(b"test")
        for name in (str(image), image.as_uri()):
            with self.subTest(name=name):
                blocks, _ = term.build_input(f"看这张图\n{name}\n", cwd=self.cwd)
                self.assertEqual(blocks[0]["text"], f'看这张图\n"{image}"\n')
                self.assertEqual(blocks[1]["type"], "image")

    def test_mixed_finder_clipboard(self):
        a, b, c = [self.ws / name for name in ("a b.png", "例.txt", "c.jpg")]
        for p in (a, b, c):
            p.write_bytes(b"test")
        data = json.dumps([{"path": str(p)} for p in (a, b, c)])
        with patch.object(subprocess, "check_output", return_value=data):
            text, images = term.read_clipboard()
        self.assertEqual(text, str(b))
        self.assertEqual(images, [term.image_block(str(a)), term.image_block(str(c))])

    def test_copy_last_answer_only(self):
        t = SimpleNamespace(cwd=self.cwd, ask=Mock(return_value="答案\n abc"), h=Mock())
        with patch.object(subprocess, "run") as pbcopy:
            term.Term.send(t, "question")
            pbcopy.assert_not_called()
            term.Term.command(t, "/copy")
            self.assertEqual(pbcopy.call_args.args[0], ["pbcopy"])
            self.assertEqual(pbcopy.call_args.kwargs["input"], "答案\n abc".encode())
            term.Term.command(t, "/new")
            term.Term.command(t, "/copy")
            pbcopy.assert_called_once()

    def test_completions_in_git(self):
        subprocess.run(["git", "init", "-q"], cwd=self.cwd, check=True)
        (self.ws / "中文 文档.md").touch()
        editor = PromptCompleter(term.Completer(self.cwd).matches)

        def matches(text):
            return [(c.text, c.start_position) for c in editor.get_completions(Document(text), None)]

        self.assertEqual(matches("查找 @中文"), [('@"中文 文档.md"', -3)])
        self.assertEqual(matches("/he"), [("/help", -3)])
        self.assertEqual(matches("user@中文"), [])
        self.assertEqual(matches("请看 /he"), [])

    def test_multiline_history_shared_between_windows(self):
        path = self.ws / "repl_history"
        a, b = PromptHistory(path), PromptHistory(path)
        self.assertEqual(list(b.load_history_strings()), [])
        a.store_string("第一行\n  第二行")
        b.store_string("another")
        self.assertEqual(list(a.load_history_strings()), ["another", "第一行\n  第二行"])
        self.assertEqual(path.stat().st_mode & 0o077, 0)

    def test_redirected_input_is_not_approval(self):
        lines = io.StringIO("y\n一\\\n  二\n三\n")
        client = Mock()
        client.next_request.side_effect = [SimpleNamespace(id=1, method="approval/request", payload={}), EOFError()]
        with patch("sys.stdin", lines), patch("sys.stdout", io.StringIO()):
            term.Term._approvals(None, SimpleNamespace(client=client))
            client.respond.assert_called_once_with(1, {"outcome": "rejected"})
            self.assertEqual(term.Term.read_plain(), "y")
            self.assertEqual(term.Term.read_plain(), "一\n  二")
            self.assertEqual(term.Term.read_plain(), "三")

    def test_special_file_is_not_opened(self):
        os.mkfifo(self.ws / "pipe")
        with patch("dsv41_term.read_text", side_effect=AssertionError("would block")):
            blocks, _ = term.build_input("@pipe", cwd=self.cwd)
        self.assertEqual(blocks, [{"type": "text", "text": "@pipe"}])


if __name__ == "__main__":
    unittest.main()
