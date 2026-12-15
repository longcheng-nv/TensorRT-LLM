"""No network or checkpoint needed for conversion safety tests."""
import json

import pytest

from deepinfer_mac.convert import hf, remote
from deepinfer_mac.doctor import check_outputs, conversion_status


def test_old_progress_never_counts_as_1214(tmp_path):
    (tmp_path / "progress.log").write_text("globals\nL-0\n")
    for check in (remote.Converter, conversion_status):
        with pytest.raises(ValueError, match="missing source"):
            check(tmp_path)
    for key in ("repo", "revision", "index_sha256"):
        source = {**remote.source_info(), key: "1017"}
        (tmp_path / "source.json").write_text(json.dumps(source))
        with pytest.raises(ValueError, match="wrong model"):
            remote.Converter(tmp_path)


@pytest.fixture
def local_config(monkeypatch):
    config = {"n_layers": 40, "n_mtp_layers": 3, "engram_layer_ids": [1, 14],
              "engram_num_embeddings": [384006168, 384016682], "dim": 5120, "vocab_size": 129280,
              "n_routed_experts": 384, "dspark_n_routed_experts": 128}
    monkeypatch.setattr(remote.Converter, "_small", lambda self, name: json.dumps(config).encode())


def test_index_and_resume(tmp_path, monkeypatch, local_config):
    c = remote.Converter(tmp_path)
    c.write_meta()
    remote.check_source(tmp_path)
    assert hf.REVISION in hf.url("config.json") and hf.REPO in hf.url("config.json")
    assert len(c.idx) == 96085
    assert len({m["shard"] for m in c.idx.values()}) == 48
    assert c.idx["vision.blocks.0.norm1.weight"]["shard"].startswith("model-00003-")
    assert len(c.tasks()) == 2748
    (tmp_path / "progress.log").write_text("globals\n")
    assert remote.Converter(tmp_path).done == {"globals"}
    assert conversion_status(tmp_path)[:2] == (1, len(c.tasks()))
    with pytest.raises(FileNotFoundError):
        check_outputs(tmp_path)
    monkeypatch.setattr(remote, "INDEX", tmp_path / "layout.json")
    with pytest.raises(ValueError, match="bad tensor index"):
        remote.check_source(tmp_path)


def test_download_failure_reaches_caller(tmp_path, monkeypatch, local_config):
    c = remote.Converter(tmp_path)

    def fail(*args):
        raise IOError("unavailable")

    monkeypatch.setattr(c, "download", fail)
    with pytest.raises(RuntimeError, match="failed to download globals"):
        c.run(limit=1)
    assert not (tmp_path / "progress.log").exists()


def test_unexpected_range_rejected(monkeypatch):
    class Response:
        status_code = 206
        headers = {"Content-Range": "bytes 9-12/42"}

        def close(self):
            pass

        def raise_for_status(self):
            pass

    monkeypatch.setattr(hf._session(), "get", lambda *args, **kwargs: Response())
    with pytest.raises(IOError, match="unexpected Range"):
        hf.get_range("sample", 0, 4, retries=1)
