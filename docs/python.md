# Use from Python

<!-- agent-hint
covers: the engine classes and the functions for the ready-model list
source: ovos_ww_plugin_wakeforge/__init__.py, ovos_ww_plugin_wakeforge/zeroshot.py
generated: no
verify: python3 docs/check_examples.py
see: configuration.md, zero-shot.md
-->

Both engines are `HotWordEngine` classes of `ovos-plugin-manager`, so you can run them without a listener. The [README](../README.md) has an example with a WAV file.

## Engines

| Class | Module |
| :--- | :--- |
| `WakeForgeHotwordPlugin` | `ovos_ww_plugin_wakeforge` |
| `WakePhoneHuBERTZeroShotPlugin` | `ovos_ww_plugin_wakeforge.zeroshot` |

Make an engine with a wake-word name and a config dictionary. The dictionary holds the keys of [Configuration](configuration.md) or [Zero-shot wake words](zero-shot.md). If the dictionary is empty, the engine reads the `hotwords` section with the wake-word name from `mycroft.conf`.

```python
from ovos_ww_plugin_wakeforge.zeroshot import WakePhoneHuBERTZeroShotPlugin

engine = WakePhoneHuBERTZeroShotPlugin("hey jarvis", {"ipa": "h eɪ dʒ ɑːɹ v ɪ s"})
print(engine.thresholds)
```

| Member | Use |
| :--- | :--- |
| `update(chunk)` | Takes 16-bit mono PCM bytes at 16 kHz. The chunk can hold any whole number of samples. |
| `found_wake_word()` | Returns `True` if the wake word fired after the last call, and then resets the engine. Call it after each `update`: two detections in one chunk give one `True`. |
| `reset()` | Clears the audio and the scores that count towards a detection. `last_score` keeps its value, and the debounce time continues. |
| `last_score` | The score of the last block, or `None` before the first block. |
| `threshold` | The threshold of a `WakeForgeHotwordPlugin`. |
| `thresholds` | The thresholds of a `WakePhoneHuBERTZeroShotPlugin`, one for each pronunciation. |

## Ready-model list

```python
from ovos_ww_plugin_wakeforge import download_listed_model, model_entries, model_names

print(model_names())
entry = model_entries()["wakehubert_alexa"]
print(download_listed_model(entry))
```

| Function | Result |
| :--- | :--- |
| `model_names(revision)` | The names of the ready models, sorted |
| `model_entries(revision)` | The entries of the model list, by name |
| `download_listed_model(entry, revision)` | The local path of the model, after the SHA-256 check |

`revision` is optional in all three. The default is the pinned revision.

---

[← Prev](demo.md) · [Home](index.md)
