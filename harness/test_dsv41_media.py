"""Offline dsv41 media tests. No model weights or external services required."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import dsv41_media as media
import dsv41_term as term


class MediaInputTests(unittest.TestCase):
    def setUp(self):
        self.ws = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.ws / "项目 会议.M4A"
        self.path.touch()
        self.enterContext(patch.object(term, "out"))

    def test_finder_paths_and_mentions(self):
        with patch.object(subprocess, "check_output", return_value=json.dumps([{"path": str(self.path)}])):
            text, images = term.read_clipboard()
        self.assertFalse(images)
        self.assertEqual(text, str(self.path).replace(" ", "\\ "))
        for line in [text, f"分析{text}，请总结", f'"{self.path}"总结', f"看\n{self.path}\n", self.path.as_uri(),
                     f"{self.path.as_uri()} 总结", f"{self.path} 总结", f"分析{self.path.as_uri()}，请总结",
                     '@"项目 会议.M4A" 请总结', f'@"项目 会议.M4A" {text}']:
            with self.subTest(line=line), patch.object(media, "media_blocks", return_value=([], ["ok"])) as prepare:
                blocks, notes = term.build_input(line, cwd=str(self.ws))
                self.assertEqual(prepare.call_count, 1)
                self.assertEqual(prepare.call_args.args[:2], ([str(self.path)], 0))
                self.assertEqual(notes, ["ok"])
                if "总结" in line:
                    self.assertIn("总结", blocks[0]["text"])

    def test_multiple_adjacent_paths(self):
        a, b = self.ws / "a.mp4", self.ws / "b.wav"
        a.touch()
        b.touch()
        with patch.object(media, "media_blocks", return_value=([], [])) as prepare:
            blocks, _ = term.build_input(f"比较{a}和{b}，是否一致？")
            self.assertEqual(prepare.call_args.args[0], [str(a), str(b)])
            self.assertIn("是否一致？", blocks[0]["text"])

    def test_image_limits_are_checked_before_reading(self):
        path = self.ws / "huge.png"
        with path.open("wb") as f:
            f.truncate(51 * 1024**2)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("oversized image")):
            with self.assertRaisesRegex(ValueError, "50 MiB"):
                term.image_block(str(path))
            with self.assertRaisesRegex(ValueError, "20 张"):
                term.build_input("", [str(path)], pasted=[{}] * 20)

    def test_commands_and_bad_file(self):
        t = SimpleNamespace(cwd=str(self.ws), send=Mock(), ask=Mock())
        for command in ("/audio", "/video"):
            self.assertTrue(term.Term.command(t, command + ' "项目 会议.M4A" 总结'))
            t.send.assert_called_with("总结", media_paths=[str(self.path)])
        with patch.object(media, "probe", side_effect=media.MediaError("bad file")):
            term.Term.send(t, "总结", media_paths=[str(self.path)])
            term.Term.send(t, "总结", [str(self.path)])
            t.ask.assert_not_called()

    def test_media_cli_passes_files_only_to_first_prompt(self):
        with patch.object(term, "server_ok", return_value=True), patch.object(term, "Term") as cls, \
                patch.object(media, "media_blocks", return_value=([{"type": "text", "text": "摘要"}], [])) as prepare:
            t = cls.return_value
            t.cwd = str(self.ws)
            self.assertEqual(term.main(["--home", str(self.ws), "--audio", self.path.name, "-p", "问", "-p", "追问"]), 0)
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(prepare.call_args.args[0], [str(self.path)])
            self.assertEqual(t.ask.call_count, 2)
            self.assertEqual(t.ask.call_args.args[0], [{"type": "text", "text": "追问"}])

    def test_frame_budget_includes_pasted_and_regular_images(self):
        image = self.ws / "a.jpg"
        image.write_bytes(b"jpeg")
        video = media.MediaInfo(40, True, False)
        with patch.dict(os.environ, DSV41_VIDEO_FRAMES="8"), patch.object(media, "probe", return_value=video), \
                patch.object(media, "sample_frames", return_value=[(3.25, b"jpeg")]) as sample:
            blocks, notes = term.build_input("问题", [str(image)], pasted=[{}] * 18, extra_media=["a.mov"])
            self.assertEqual(sample.call_args.args[-1], 1)
            self.assertIn("无音轨", notes[-1])
            self.assertIn("00:00:03.250", blocks[-2]["text"])
            self.assertEqual(blocks[-1]["mimeType"], "image/jpeg")
            with self.assertRaisesRegex(media.MediaError, "额度"):
                term.build_input("问题", pasted=[{}] * 19, extra_media=["a.mp4", "b.mp4"])

    def test_transcription_failure_preserves_video_only(self):
        with patch.object(media, "transcribe", side_effect=media.MediaError("offline")), \
                patch.object(media, "sample_frames", return_value=[(0.0, b"jpeg")]), patch.object(media, "probe") as probe:
            probe.return_value = media.MediaInfo(5, True, True)
            blocks, notes = media.media_blocks(["x.mp4"], 0, Mock())
            self.assertIn("仅分析画面", notes[0])
            self.assertIn("音轨未转写", blocks[0]["text"])
            probe.return_value = media.MediaInfo(5, False, True)
            with self.assertRaisesRegex(media.MediaError, "转写失败"):
                media.media_blocks(["x.wav"], 0, Mock())

    def test_no_automatic_remote_fetch(self):
        with patch.object(media, "media_blocks") as prepare:
            term.build_input("https://example.com/demo.mp4\nfile://remote/test.wav")
            prepare.assert_not_called()


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg and ffprobe")
class AudioTests(unittest.TestCase):
    def setUp(self):
        self.ws = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.recognize = self.enterContext(patch.object(media, "_recognize"))
        self.recognize.return_value = {"result": {"language": "zh"}, "transcription": [
            {"text": "测试一段语音", "offsets": {"from": 100, "to": 800}},
        ]}
        self.enterContext(patch.dict(os.environ, DSV41_MEDIA_DIR=str(self.ws), DSV41_AUDIO_SECONDS="3600",
                                     DSV41_TRANSCRIPT_CHARS="48000"))

    def fixture(self, name, *args):
        path = self.ws / name
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *args, path], check=True, timeout=15)
        return path

    def test_silence_is_not_transcribed(self):
        path = self.fixture("空 白.wav", "-f", "lavfi", "-i", "anullsrc", "-t", "1")
        blocks, notes = media.media_blocks([str(path)], 0, Mock())
        self.recognize.assert_not_called()
        self.assertIn("未识别出语音", notes[0])
        self.assertIn("dBFS", blocks[0]["text"])

    def test_long_flac_with_only_signal_in_last_chunk(self):
        # A long silence followed by a tone can make input seeking miss the tail entirely.
        path = self.fixture("tail.flac", "-f", "lavfi", "-i", "sine=sample_rate=22050:duration=3.5",
                            "-af", "adelay=601500:all=1")
        blocks, notes = media.media_blocks([str(path)], 0, Mock())
        self.recognize.assert_called_once()
        self.assertIn("00:10:00.100", blocks[0]["text"])
        self.assertNotIn("提前结束", notes[0])

    def test_chunk_timing_limits_and_cleanup(self):
        path = self.fixture("test.flac", "-f", "lavfi", "-i", "sine=duration=3")
        with patch.object(media, "CHUNK_SECONDS", 1), patch.dict(os.environ, DSV41_AUDIO_SECONDS="2"):
            blocks, notes = media.media_blocks([str(path)], 0, Mock())
        self.assertEqual(self.recognize.call_count, 2)
        self.assertIn("[00:00:01.100–00:00:01.800] 测试一段语音", blocks[0]["text"])
        self.assertIn("仅处理前 2 秒", notes[0])
        for call in self.recognize.call_args_list:
            self.assertFalse(call.args[0].exists())
        with patch.dict(os.environ, DSV41_TRANSCRIPT_CHARS="34"):
            blocks, notes = media.media_blocks([str(path)], 0, Mock())
        self.assertIn("截断", notes[0])
        self.assertNotIn("测试一段语音", blocks[0]["text"])

    def test_sound_analysis_is_optional_and_uses_media_timestamps(self):
        path = self.fixture("long.wav", "-f", "lavfi", "-i", "sine=duration=5")
        (self.ws / "dsv41-sound").touch()
        self.enterContext(patch.dict(os.environ, DSV41_SOUND_EVENTS="1"))
        self.enterContext(patch.object(media, "CHUNK_SECONDS", 3))
        run = media._run

        def with_classifier(cmd, timeout):
            if Path(cmd[0]).name == "dsv41-sound":
                return SimpleNamespace(stdout=b'[{"start":0,"end":2,"label":"music","confidence":0.82}]')
            return run(cmd, timeout)

        with patch.object(media, "_run", side_effect=with_classifier):
            blocks, _ = media.media_blocks([str(path)], 0, Mock())
            self.assertIn("[00:00:03.000–00:00:05.000] music", blocks[0]["text"])
        with patch.object(media, "_sound_events", side_effect=media.MediaError("failed")):
            blocks, notes = media.media_blocks([str(path)], 0, Mock())
            self.assertIn("测试一段语音", blocks[0]["text"])
            self.assertIn("声音分类失败", notes[0])

    def test_delayed_audio_uses_container_time_and_keeps_tail(self):
        path = self.fixture("delayed.mp4", "-f", "lavfi", "-i", "color=s=64x64:r=1:d=5",
                            "-itsoffset", "2", "-f", "lavfi", "-i", "sine=duration=1.5", "-c:v", "mpeg4", "-c:a", "aac")
        info = media.probe(path)
        self.assertAlmostEqual(info.audio_start, 2, delta=0.1)
        text, _ = media.transcribe(path, info, 20, 1000, Mock())
        self.assertIn(media.stamp(info.audio_start + 0.1), text)
        self.assertIn("已解码 1.5 秒", text)


if __name__ == "__main__":
    unittest.main()
