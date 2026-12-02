"""A model URL is cached under a key of the full URL, not of its file name."""
import os
from os.path import join

from ovos_ww_plugin_wakeforge import WakeForgeHotwordPlugin


class _Response:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass


def test_same_file_name_different_urls(tmp_path, monkeypatch):
    bodies = {"http://hub/alexa/best_f1.onnx": b"ALEXA-HEAD", "http://hub/jarvis/best_f1.onnx": b"JARVIS-HEAD"}
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr("ovos_ww_plugin_wakeforge.requests.get", lambda url: _Response(bodies[url]))
    paths = {url: WakeForgeHotwordPlugin.download_model(url) for url in bodies}
    assert paths["http://hub/alexa/best_f1.onnx"] != paths["http://hub/jarvis/best_f1.onnx"]
    for url, body in bodies.items():
        assert open(paths[url], "rb").read() == body
        assert paths[url].endswith("best_f1.onnx")


def test_cached_url_is_not_fetched_again(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr("ovos_ww_plugin_wakeforge.requests.get",
                        lambda url: calls.append(url) or _Response(b"X"))
    url = "http://hub/alexa/best_f1.onnx"
    assert WakeForgeHotwordPlugin.download_model(url) == WakeForgeHotwordPlugin.download_model(url)
    assert calls == [url]


def test_old_flat_cache_file_is_not_reused(tmp_path, monkeypatch):
    flat = join(tmp_path, "wakeforge", "best_f1.onnx")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr("ovos_ww_plugin_wakeforge.requests.get", lambda url: _Response(b"RIGHT"))

    os.makedirs(join(tmp_path, "wakeforge"))
    open(flat, "wb").write(b"UNKNOWN-MODEL")
    path = WakeForgeHotwordPlugin.download_model("http://hub/alexa/best_f1.onnx")
    assert open(path, "rb").read() == b"RIGHT"
    assert open(flat, "rb").read() == b"UNKNOWN-MODEL"
