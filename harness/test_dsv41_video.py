"""Offline media regression tests using small, synthetic FFmpeg fixtures."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from dsv41_video import MediaError, probe, sample_frames


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg and ffprobe")
class VideoTests(unittest.TestCase):
    def fixture(self, name, *args):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / name
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", *args, path],
                       check=True, timeout=15)
        return path

    def dimensions(self, data):
        self.assertTrue(data.startswith(b"\xff\xd8"))
        return subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=width,height",
                                        "-of", "csv=p=0", "pipe:0"], input=data, timeout=5).strip()

    def test_silent_video_uses_real_pts_across_full_duration(self):
        path = self.fixture("测试 视频.mp4", "color=s=960x540:r=1:d=20", "-c:v", "mpeg4")
        info = probe(path)
        self.assertTrue(info.video)
        self.assertFalse(info.audio)
        self.assertEqual(sample_frames(path, info, 0), [])
        frames = sample_frames(path, info, 3)
        # Seeks at 3.33, 10 and 16.67 seconds land on the next whole-second frame.
        self.assertEqual([sec for sec, _ in frames], [4, 10, 17])
        self.assertEqual(self.dimensions(frames[0][1]), b"768,432")

    def test_two_frame_portrait_is_not_upscaled(self):
        path = self.fixture("short.mp4", "color=s=64x96:r=1:d=2", "-c:v", "mpeg4")
        frames = sample_frames(path, probe(path), 8)
        self.assertEqual([sec for sec, _ in frames], [0, 1])
        self.assertEqual(self.dimensions(frames[0][1]), b"64,96")

    def test_cover_art_is_not_a_video_track(self):
        path = self.fixture("album.m4a", "sine=sample_rate=16000:duration=1", "-f", "lavfi", "-i",
                            "color=s=64x64:r=1:d=1", "-c:a", "aac", "-c:v", "mjpeg", "-disposition:v", "attached_pic")
        info = probe(path)
        self.assertTrue(info.audio)
        self.assertEqual((info.sample_rate, info.channels), (16000, 1))
        self.assertFalse(info.video)
        self.assertEqual(sample_frames(path, info, 3), [])

    def test_reject_invalid_media(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "broken.mp4"
        path.write_bytes(b"broken")
        with self.assertRaises(MediaError):
            probe(path)


if __name__ == "__main__":
    unittest.main()
