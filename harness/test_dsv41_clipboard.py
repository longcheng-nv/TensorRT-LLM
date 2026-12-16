"""macOS clipboard integration tests. Only use private, uniquely named pasteboards."""

import base64
import json
from pathlib import Path
import subprocess
import sys
import unittest


HERE = Path(__file__).resolve().parent
JPEG = HERE / "testdata" / "corn.jpeg"
JXA = ["osascript", "-l", "JavaScript"]
FIXTURE = r"""
ObjC.import('AppKit')
function run(argv) {
    const pb = $.NSPasteboard.pasteboardWithUniqueName
    pb.clearContents
    const type = argv[0]
    if (type === 'files') {
        const files = $.NSMutableArray.alloc.init
        for (const path of argv.slice(1)) files.addObject($.NSURL.fileURLWithPath(path))
        pb.writeObjects(files)
    } else if (type !== 'empty') {
        // Multiple representations of the same item must not create duplicate attachments.
        const item = $.NSPasteboardItem.alloc.init
        item.setStringForType('第一行\n    second\t', 'public.utf8-plain-text')
        if (type !== 'text') {
            let data = $.NSData.dataWithContentsOfFile(argv[1])
            if (type === 'public.tiff') data = $.NSImage.alloc.initWithData(data).TIFFRepresentation
            if (type === 'public.png') {
                data = $.NSBitmapImageRep.imageRepWithData(data).representationUsingTypeProperties($.NSBitmapImageFileTypePNG, $({}))
            }
            item.setDataForType(data, type)
        }
        const items = $.NSMutableArray.alloc.init
        items.addObject(item)
        pb.writeObjects(items)
    }
    return ObjC.unwrap(pb.name)
}
"""
RELEASE = """ObjC.import('AppKit')
function run(argv) { $.NSPasteboard.pasteboardWithName(argv[0]).releaseGlobally }
"""


@unittest.skipUnless(sys.platform == "darwin", "requires macOS AppKit")
class ClipboardTests(unittest.TestCase):
    def read(self, kind, *paths):
        board = subprocess.check_output([*JXA, "-e", FIXTURE, kind, *paths], text=True, timeout=10).strip()
        self.assertTrue(board)
        self.addCleanup(subprocess.check_call, [*JXA, "-e", RELEASE, board], timeout=10)
        return json.loads(subprocess.check_output([*JXA, HERE / "dsv41_clipboard.js", board], timeout=10))

    def test_empty_and_plain_text(self):
        self.assertEqual(self.read("empty"), [])
        self.assertEqual(self.read("text"), [{"text": "第一行\n    second\t"}])

    def test_finder_paths(self):
        paths = ["/private/tmp/一 号 100%.png", "/private/tmp/二#号.jpeg"]
        self.assertEqual(self.read("files", *paths), [{"path": p} for p in paths])

    def test_image_representations(self):
        for kind in ("public.jpeg", "public.tiff", "public.png"):
            with self.subTest(kind=kind):
                image, = self.read(kind, JPEG)
                self.assertEqual(image["type"], "image")
                data = base64.b64decode(image["data"], validate=True)
                if kind == "public.jpeg":
                    self.assertEqual(image["mimeType"], "image/jpeg")
                    self.assertEqual(data, JPEG.read_bytes())
                else:
                    self.assertEqual(image["mimeType"], "image/png")
                    self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
