"""Interactive dsv41 prompt. No model or Harness runtime required."""

from __future__ import annotations

import fcntl
import os
import re
import readline  # Initialize libedit before prompt_toolkit puts the terminal in raw mode.
import subprocess
import sys
import termios
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.application import get_app
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.cursor_shapes import CursorShape
from prompt_toolkit.enums import DEFAULT_BUFFER
from prompt_toolkit.filters import Condition, has_focus, has_selection
from prompt_toolkit.history import DummyHistory, History
from prompt_toolkit.input.typeahead import clear_typeahead
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import ColorDepth
from wcwidth import grapheme_boundary_before, iter_graphemes


class PromptHistory(History):
    """Use macOS libedit only as a codec for the existing private history file."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        readline.set_auto_history(False)
        readline.set_history_length(2000)

    def load_history_strings(self):
        readline.clear_history()
        try:
            readline.read_history_file(self.path)
        except OSError:
            return
        for i in range(readline.get_current_history_length(), 0, -1):
            entry = readline.get_history_item(i)
            if entry:
                yield entry

    def store_string(self, string):
        if not string.strip() or "\0" in string:
            return
        try:
            # Multiple dsv41 windows share this file. Merge at write time, not
            # from the snapshot taken when this window opened.
            with os.fdopen(os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600), "r+b") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                readline.clear_history()
                if os.fstat(f.fileno()).st_size:
                    readline.read_history_file(self.path)
                readline.add_history(string)
                readline.write_history_file(self.path)
        except OSError:
            pass  # The current session's in-memory history is still available.


class PromptCompleter(Completer):
    # Keep the entire quoted path, including spaces, while descending into a directory.
    TOKEN = re.compile(r'(?:^/\w*|(?<!\S)@(?:"[^"\n]*|(?:\\.|[^\s"\\])*))\Z')

    def __init__(self, matches):
        self.matches = matches

    def get_completions(self, document, complete_event):
        m = self.TOKEN.search(document.text_before_cursor)
        if m:
            token = m.group()
            for hit in self.matches(token):
                yield Completion(hit, start_position=-len(token))


def align_cursor(buf):
    """Vertical movement and history search can land inside a grapheme."""
    pos = buf.cursor_position
    if 0 < pos < len(buf.text):
        start = grapheme_boundary_before(buf.text, pos + 1)
        if start < pos:
            buf.cursor_position = start + len(next(iter_graphemes(buf.text, start)))


def editing_keys(editor):
    keys = KeyBindings()
    focused = has_focus(DEFAULT_BUFFER)
    editing = focused & ~has_selection

    # The VT parser maps both BS (0x08) and DEL (0x7f) to Backspace.
    # Move and erase by grapheme, even across newlines in a pasted prompt.
    @keys.add("left", filter=editing)
    @keys.add("c-b", filter=editing)
    def left(event):
        buf = event.current_buffer
        buf.cursor_position = grapheme_boundary_before(buf.text, buf.cursor_position)

    @keys.add("right", filter=editing)
    @keys.add("c-f", filter=editing)
    def right(event):
        buf = event.current_buffer
        buf.cursor_position += len(next(iter_graphemes(buf.text, buf.cursor_position), ""))

    @keys.add("s-left", filter=focused)
    @keys.add("s-right", filter=focused)
    def select(event):
        buf = event.current_buffer
        if buf.selection_state is None:
            buf.start_selection()
            buf.selection_state.enter_shift_mode()
        move = left if event.key_sequence[0].key == Keys.ShiftLeft else right
        move(event)
        if buf.cursor_position == buf.selection_state.original_cursor_position:
            buf.exit_selection()

    @keys.add(Keys.BracketedPaste, filter=focused)
    @keys.add("c-v", filter=focused)
    def paste(event):
        editor.notice = ""
        if event.key_sequence[0].key == Keys.BracketedPaste:
            text = event.data
        else:
            try:
                text, images = editor.read_clipboard()
            except (OSError, ValueError, subprocess.SubprocessError):
                editor.notice = "读取剪贴板失败"
                return
            editor.images.extend(images)
            if not text and not images:
                editor.notice = "无可粘贴内容"
        if text:
            buf = event.current_buffer
            if buf.selection_state:
                buf.cut_selection()
            buf.insert_text(text.replace("\r\n", "\n").replace("\r", "\n"))

    @keys.add("backspace", filter=editing)
    def backspace(event):
        buf = event.current_buffer
        if not buf.cursor_position and editor.images:
            editor.images.pop()
            return
        buf.delete_before_cursor(buf.cursor_position - grapheme_boundary_before(buf.text, buf.cursor_position))

    @keys.add("c-d", filter=editing & Condition(lambda: bool(get_app().current_buffer.text)))
    def delete(event):
        buf = event.current_buffer
        buf.delete(len(next(iter_graphemes(buf.text, buf.cursor_position), "")))

    # Some terminal profiles send the forward-delete sequence for the physical Backspace key.
    keys.add("delete", filter=editing)(backspace if os.environ.get("DSV41_BACKSPACE") == "delete" else delete)

    @keys.add("c-j", filter=focused)
    @keys.add("escape", "enter", filter=focused)
    def newline(event):
        event.current_buffer.insert_text("\n")

    @keys.add("enter", filter=focused)
    def submit(event):
        buf = event.current_buffer
        # Only a typed suffix continues the line. A pasted trailing backslash is literal.
        typed_slash = event.previous_key_sequence and event.previous_key_sequence[-1].key == "\\"
        if typed_slash and buf.document.is_cursor_at_the_end and buf.text.endswith("\\") and not buf.text.endswith("\\\\"):
            buf.delete_before_cursor()
            buf.insert_text("\n")
        else:
            buf.validate_and_handle()

    return keys


class Editor:
    """Keep clipboard images attached to one draft, outside the text and its history."""

    def __init__(self, history_path: Path, matches, color: bool, read_clipboard):
        self.read_clipboard = read_clipboard
        self.images: list[dict] = []
        self.notice = ""
        self.style = "bold ansicyan" if color else ""
        self.session = PromptSession(
            self.message, multiline=True, prompt_continuation=lambda width, line, wrap: "" if wrap else "... ",
            key_bindings=editing_keys(self), history=PromptHistory(history_path),
            completer=PromptCompleter(matches), complete_while_typing=False, complete_in_thread=True,
            color_depth=None if color else ColorDepth.DEPTH_1_BIT, cursor=CursorShape.BEAM,
        )
        self.session.default_buffer.on_cursor_position_changed += align_cursor

    def message(self):
        info = f"[图片 {len(self.images)}] " if self.images else ""
        if self.notice:
            info += f"[{self.notice}] "
        return [(self.style, "dsv41> " + info)]

    def read(self) -> tuple[str, list[dict]]:
        try:
            return self.session.prompt(), self.images
        finally:
            self.images = []
            self.notice = ""


def approve() -> bool:
    """Require a fresh response, separate from queued prompts and their history."""
    session = PromptSession(history=DummyHistory())
    clear_typeahead(session.input)
    termios.tcflush(sys.stdin, termios.TCIFLUSH)
    try:
        answer = session.prompt("  允许这一次？[y/N] ", handle_sigint=False)
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in ("y", "yes", "是")
