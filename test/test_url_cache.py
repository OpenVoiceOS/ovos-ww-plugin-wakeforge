"""A model URL is cached under a key of the full URL, not of its file name."""
import os
from os.path import join

import pytest
from requests import HTTPError

from ovos_ww_plugin_wakeforge import WakeForgeHotwordPlugin


class _Response:
    def __init__(self, content):
        self.content = content
        self.closed = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed += 1

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield self.content


def test_same_file_name_different_urls(tmp_path, monkeypatch):
    bodies = {"http://hub/alexa/best_f1.onnx": b"ALEXA-HEAD", "http://hub/jarvis/best_f1.onnx": b"JARVIS-HEAD"}
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr("ovos_ww_plugin_wakeforge.requests.get", lambda url, **kwargs: _Response(bodies[url]))
    paths = {url: WakeForgeHotwordPlugin.download_model(url) for url in bodies}
    assert paths["http://hub/alexa/best_f1.onnx"] != paths["http://hub/jarvis/best_f1.onnx"]
    for url, body in bodies.items():
        assert open(paths[url], "rb").read() == body
        assert paths[url].endswith("best_f1.onnx")


def test_cached_url_is_not_fetched_again(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr("ovos_ww_plugin_wakeforge.requests.get",
                        lambda url, **kwargs: calls.append(url) or _Response(b"X"))
    url = "http://hub/alexa/best_f1.onnx"
    assert WakeForgeHotwordPlugin.download_model(url) == WakeForgeHotwordPlugin.download_model(url)
    assert calls == [url]


def test_old_flat_cache_file_is_not_reused(tmp_path, monkeypatch):
    flat = join(tmp_path, "wakeforge", "best_f1.onnx")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr("ovos_ww_plugin_wakeforge.requests.get", lambda url, **kwargs: _Response(b"RIGHT"))

    os.makedirs(join(tmp_path, "wakeforge"))
    open(flat, "wb").write(b"UNKNOWN-MODEL")
    path = WakeForgeHotwordPlugin.download_model("http://hub/alexa/best_f1.onnx")
    assert open(path, "rb").read() == b"RIGHT"
    assert open(flat, "rb").read() == b"UNKNOWN-MODEL"


class _CutShort(_Response):
    def iter_content(self, chunk_size):
        yield b"abc"
        raise ConnectionError("connection reset")


def test_download_cut_short_leaves_no_file(tmp_path, monkeypatch):
    url = "http://hub/alexa/best_f1.onnx"
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr("ovos_ww_plugin_wakeforge.requests.get", lambda url, **kwargs: _CutShort(b""))
    with pytest.raises(ConnectionError):
        WakeForgeHotwordPlugin.download_model(url)
    assert os.listdir(join(tmp_path, "wakeforge", os.listdir(join(tmp_path, "wakeforge"))[0])) == []

    monkeypatch.setattr("ovos_ww_plugin_wakeforge.requests.get", lambda url, **kwargs: _Response(b"FULL"))
    assert open(WakeForgeHotwordPlugin.download_model(url), "rb").read() == b"FULL"


def test_request_has_a_timeout(tmp_path, monkeypatch):
    seen = {}

    def fake_get(url, **kwargs):
        seen.update(kwargs)
        return _Response(b"X")

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr("ovos_ww_plugin_wakeforge.requests.get", fake_get)
    WakeForgeHotwordPlugin.download_model("http://hub/alexa/best_f1.onnx")
    assert seen.get("timeout") == 30


class _NotFound(_Response):
    def raise_for_status(self):
        raise HTTPError("404 Client Error")


@pytest.mark.parametrize("response, error", [(_CutShort(b""), ConnectionError), (_NotFound(b""), HTTPError)])
def test_a_failed_download_closes_the_response(tmp_path, monkeypatch, response, error):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr("ovos_ww_plugin_wakeforge.requests.get", lambda url, **kwargs: response)
    with pytest.raises(error):
        WakeForgeHotwordPlugin.download_model("http://hub/alexa/best_f1.onnx")
    assert response.closed == 1
