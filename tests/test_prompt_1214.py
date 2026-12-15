"""Offline 1214 prompt and KV checks. No weights, image fetching or generation."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepinfer_mac.engine import DEFAULT_MODEL_DIR, IMAGE_TOKEN, LLM, build_chat, encode_conversation


@pytest.fixture(scope="module")
def root():
    path = Path(os.getenv("DSV41_TOKENIZER", DEFAULT_MODEL_DIR / "tokenizer.json")).expanduser()
    if not path.is_file():
        pytest.skip("Set DSV41_TOKENIZER to the V4.1 tokenizer.json")
    return path.parent


def _image(i):
    return {"type": "image_url", "image_url": {"url": f"https://example.invalid/{i}.png"}}


def _text(text):
    return {"type": "text", "text": text}


# Golden literal spans from 1214 encode_case + tokenize_prompt. The final line
# break before the image block may merge into the last BPE token of the text.
@pytest.mark.parametrize("text, expected", [
    ("<｜image｜>", [30, 28217, 10253, 28217, 4697]),
    ("<｜Assistant｜> <think>", [30, 28217, 88031, 28217, 32, 818, 37947, 4697]),
    ("Explain <think>, ｜DSML｜ and <｜ref｜>.",
     [65106, 818, 37947, 27594, 223, 28217, 10525, 7398, 28217, 305, 818, 28217, 5044, 28217, 109471]),
])
def test_interleaved_literal_controls(root, text, expected):
    msg = {"role": "user", "content": [_image(1), _text(text), _image(2)]}
    ids, images, conv = build_chat(root, [msg])
    assert ids == [0, 128803, 129264, 271, *expected, 129264, 128804, 128822]
    assert images == [_image(1)["image_url"], _image(2)["image_url"]]
    raw_ids, sources = encode_conversation(conv.conversation, root, raw_sources=True)
    assert raw_ids == ids
    assert [s.url for s in sources] == [img["url"] for img in images]


@pytest.mark.parametrize("with_images", [False, True])
def test_grounding_is_limited_to_assistant_and_tool_arguments(root, with_images):
    text = "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜"
    call = {"id": "c1", "type": "function", "function": {
        "name": "lookup", "arguments": json.dumps({"target": text}, ensure_ascii=False),
    }}
    ids, images, _ = build_chat(root, [
        {"role": "user", "content": [_text(text), _image(1)] if with_images else text},
        {"role": "assistant", "content": "<｜box｜>1,2<｜/box｜>", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": [_text(text), _image(2)] if with_images else text},
    ])
    assert all(ids.count(t) == 1 for t in (129275, 129276, 129277, 129278))
    assert 128821 not in ids
    assert ids.count(128825) == 6  # DSML template markers only
    assert ids.count(129264) == len(images) == (2 if with_images else 0)


def test_reserved_image_token_in_text(root):
    with pytest.raises(ValueError, match="Reserved token"):
        build_chat(root, [{"role": "user", "content": [_text(IMAGE_TOKEN), _image(0)]}])


def test_kv_cache_changes_with_checkpoint(tmp_path):
    def fingerprint():
        engine = SimpleNamespace(root=tmp_path, args=SimpleNamespace(n_activated_experts=6),
                                 bounded_replay=True, keep_tokens=140)
        return LLM._kv_fingerprint(engine)

    legacy = fingerprint()
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"revision": "a" * 40}))
    old = fingerprint()
    assert old == fingerprint()
    source.write_text(json.dumps({"revision": "b" * 40}))
    assert len({legacy, old, fingerprint()}) == 3
