# ovos-ww-plugin-wakeforge

<!-- agent-hint
covers: what the plugin does, how to install it, the mycroft.conf block, a Python example and the page list
source: pyproject.toml, ovos_ww_plugin_wakeforge/__init__.py, ovos_ww_plugin_wakeforge/zeroshot.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://openvoiceos.org) wake-word plugin runs ready wake-word models, models that you train with [wakeforge](https://github.com/TigreGotico/wakeforge), and wake words that you type as IPA phones. It runs on `onnxruntime` and `numpy`, without PyTorch.

Try it in your browser: the [WakeHuBERT wake words Space](https://huggingface.co/spaces/OpenVoiceOS/wakehubert-wakewords-space) runs the ready models, and the [WakePhoneHuBERT Space](https://huggingface.co/spaces/TigreGotico/wakephonehubert-space) spots a word that you type.

## Install

```bash
uv pip install --prerelease=allow ovos-ww-plugin-wakeforge
```

Use `--prerelease=allow`, because the ready models on Hugging Face and the zero-shot engine are in prereleases only. Run the command in the environment that runs OpenVoiceOS, then restart OpenVoiceOS. The first load of a ready model needs internet access.

## Configuration

Add this to `mycroft.conf`:

```json
{
  "listener": {
    "wake_word": "hey_jarvis"
  },
  "hotwords": {
    "hey_jarvis": {
      "module": "ovos-ww-plugin-wakeforge",
      "model": "wakehubert_hey_jarvis",
      "listen": true
    }
  }
}
```

| Key | Default | Effect |
| :--- | :--- | :--- |
| `model` | required | A ready model name, or a path or URL of a classifier ONNX file. |
| `featurizer` | from the model | Path, URL or name of the feature extractor. A model that names its featurizer does not need this key. |
| `threshold` | from the model, else `0.5` | The score that a detection needs. A higher value gives fewer false activations and fewer detections. |
| `debounce_sec` | `2.0` for a ready or calibrated model, else `1.0` | The shortest time between two detections, in seconds. |

[Configuration](docs/configuration.md) lists all the keys. To use IPA phones in place of a model, see [Zero-shot wake words](docs/zero-shot.md).

## Example

This script runs a ready model on a WAV file (16 kHz, mono, 16-bit):

```python
import wave

from ovos_ww_plugin_wakeforge import WakeForgeHotwordPlugin

engine = WakeForgeHotwordPlugin("hey_mycroft", {"model": "wakehubert_hey_mycroft"})

with wave.open("clip.wav", "rb") as clip:
    audio = clip.readframes(clip.getnframes())
pcm = bytes(64000) + audio + bytes(32000)  # 2 s of silence before, 1 s after

for start in range(0, len(pcm), 2048):
    engine.update(pcm[start:start + 2048])
    if engine.found_wake_word():
        print(f"detected at {start / 32000:.2f} s")
```

The test suite feeds `test/clips/hey_mycroft.wav` to the model in this way and expects one detection.

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Configuration](docs/configuration.md) | All the keys, their defaults and the error messages |
| [Ready models](docs/models.md) | The ready models by language, streaming models and downloads |
| [Your own models](docs/own-models.md) | Models that you train, and the featurizers by name |
| [Zero-shot wake words](docs/zero-shot.md) | A wake word from IPA phones, with no training |
| [Comparison demo](docs/demo.md) | A live test next to three other engines |
| [Use from Python](docs/python.md) | The classes and functions |
| [OpenVoiceOS manual: wake-word plugins](https://openvoiceos.github.io/beta-technical-manual/wake-word-plugins/) | How wake words work in OpenVoiceOS |

## Credits

Developed by [TigreGótico](https://tigregotico.pt) for
[OpenVoiceOS](https://openvoiceos.org).

[![NGI0 Commons Fund](./ngi.png)](https://nlnet.nl/project/OpenVoiceOS)

This project was funded through the [NGI0 Commons Fund](https://nlnet.nl/commonsfund),
a fund established by [NLnet](https://nlnet.nl) with financial support from the
European Commission's [Next Generation Internet](https://ngi.eu) programme, under
the aegis of [DG Communications Networks, Content and Technology](https://commission.europa.eu/about-european-commission/departments-and-executive-agencies/communications-networks-content-and-technology_en)
under grant agreement No [101135429](https://cordis.europa.eu/project/id/101135429).

---

## License

Apache-2.0
