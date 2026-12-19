#!/usr/bin/env python3
"""Check the local media client without loading a model or executing FFmpeg."""
import argparse
from base64 import b64decode
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import muse_chat as client


class Media(unittest.TestCase):
    def test_parts(self):
        with tempfile.TemporaryDirectory() as d:
            cases = (("a.mp4", b"\x00\x00\x00\x18ftypisom", "video/mp4"),
                     ("a.webm", b"\x1a\x45\xdf\xa3", "video/webm"),
                     ("a.mkv", b"\x1a\x45\xdf\xa3", "video/x-matroska"),
                     ("a.png", b"\x89PNG\r\n\x1a\n", "image/png"),
                     ("a.jpg", b"\xff\xd8\xff", "image/jpeg"))
            for name, data, mime in cases:
                with self.subTest(mime=mime):
                    p = Path(d) / name
                    p.write_bytes(data)
                    kind = mime.split("/")[0]
                    url = (client.video_url if kind == "video" else client.image_url)(p)
                    prefix, code = url.split(",", 1)
                    self.assertEqual(prefix, "data:" + mime + ";base64")
                    self.assertEqual(b64decode(code), data)
                    part = kind + "_url"
                    self.assertEqual(client.user_turn("test", **{kind: url}),
                                     {"role": "user", "content": [{"type": part, part: {"url": url}},
                                                                   {"type": "text", "text": "test"}]})
            with self.assertRaises(ValueError):
                client.video_url(p)
            with self.assertRaises(ValueError):
                client.user_turn("test", "image", "video")
            self.assertEqual(client.user_turn("text"), {"role": "user", "content": "text"})

    def test_command(self):
        a = argparse.Namespace(server="server", model="target", mmproj="proj", draft=None,
                               batch=2048, effort="low", chat=False)
        self.assertNotIn("--video-ffmpeg-dir", client.command(a, "socket"))
        a.video_ffmpeg_dir = Path("local tools")
        argv = client.command(a, "socket")
        self.assertEqual(argv[argv.index("--video-ffmpeg-dir")+1], str(a.video_ffmpeg_dir))
        self.assertIn("--no-cache-prompt", argv)
        self.assertIn("--no-context-shift", argv)

    def test_invalid(self):
        def reject(fragment, *args):
            argv = ["muse_chat.py", "--server", __file__, "--model", __file__, *args]
            error = io.StringIO()
            with patch.object(sys, "argv", argv), redirect_stderr(error), self.assertRaises(SystemExit) as caught:
                client.main()
            self.assertEqual(caught.exception.code, 2)
            self.assertIn(fragment, error.getvalue())
        reject("--mmproj", "--video", "clip", "text")
        reject("--mmproj", "--mmproj", __file__, "--video", "clip", "--serve", "8095")
        reject("--image", "--video", "clip", "--image", "photo", "text")
        with tempfile.TemporaryDirectory() as d:
            reject("Missing ffmpeg", "--video-ffmpeg-dir", d, "--mmproj", __file__, "--video", "clip", "text")
        with patch.object(client.shutil, "which", return_value="ffmpeg"):
            reject("Expected an MP4", "--mmproj", __file__, "--video", __file__, "text")


if __name__ == "__main__":
    unittest.main()
