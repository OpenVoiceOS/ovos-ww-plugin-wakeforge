# Configuration

<!-- agent-hint
covers: the config keys and defaults of ovos-ww-plugin-wakeforge, the listener settings and the errors
source: ovos_ww_plugin_wakeforge/__init__.py, ovos_ww_plugin_wakeforge/inference.py, ovos_ww_plugin_wakeforge/pretrained.py
generated: no
verify: python3 docs/check_examples.py
see: models.md, own-models.md, zero-shot.md
-->

This page lists the keys of the `ovos-ww-plugin-wakeforge` engine. Put them in the section of your wake word under `hotwords` in `mycroft.conf`.

```json
{
  "listener": {
    "wake_word": "hey_jarvis"
  },
  "hotwords": {
    "hey_jarvis": {
      "module": "ovos-ww-plugin-wakeforge",
      "model": "wakehubert_hey_jarvis",
      "threshold": 0.3,
      "listen": true
    }
  }
}
```

`module` and `listen` are keys of the listener, not of the plugin. The listener (`ovos-dinkum-listener`) loads the wake word that `listener.wake_word` names. For a second wake word, set `"active": true` and `"listen": true` in its section.

The keys of the `ovos-ww-plugin-wakeforge-zeroshot` engine are in [Zero-shot wake words](zero-shot.md).

## Model keys

| Key | Default | Effect |
| :--- | :--- | :--- |
| `model` | required | A [ready model](models.md) name, or a path or URL of a classifier ONNX file (the head). |
| `featurizer` | from the model metadata | Path, URL or [name](own-models.md) of the feature extractor. A name in the model metadata has priority over this key. |
| `models_revision` | pinned, `MODELS_REVISION` in the source | Hugging Face revision of the ready-model repository. |
| `featurizer_revision` | from the model metadata, else pinned | Hugging Face revision of a named featurizer. The plugin pins `wakehubert-tiny`, `wakehubert-tiny-int8` and `wakephonehubert-int8`. The short names `wakehubert` and `wakehubert-int8` have the same pin. Another featurizer comes from the default branch of its repository. |

## Detection keys

The defaults of these keys depend on the model. A head with a `default_threshold` value in its ONNX metadata is a calibrated head.

| Key | Ready model or calibrated head | Other head |
| :--- | :--- | :--- |
| `threshold` | from the model list or the metadata | `0.5` |
| `smoothing` | `max` | `ema` |
| `window_size` | `1` | `5` |
| `patience` | `1` | `3` |
| `debounce_sec` | `2.0` | `1.0` |

| Key | Effect |
| :--- | :--- |
| `threshold` | The smoothed score that a detection needs, from 0 to 1. A higher value gives fewer false activations and fewer detections. |
| `smoothing` | `ema` (exponential moving average), `mean` or `max` of the block scores. |
| `window_size` | The number of block scores that `mean` and `max` use. |
| `patience` | The number of blocks in sequence that must reach the threshold. |
| `debounce_sec` | The shortest time between two detections, in seconds. |

| Key | Default | Effect |
| :--- | :--- | :--- |
| `ema_alpha` | `0.3` | The weight of the last score in `ema` smoothing. A higher value reacts faster. |
| `block_ms` | `80` | The length of the audio block that gets one score. With a named featurizer, the plugin rounds it up to a whole number of featurizer hops. |

## Run keys

| Key | Default | Effect |
| :--- | :--- | :--- |
| `onnx_threads` | `1` | The number of threads of each ONNX session. |
| `isolated_windows` | `true` | Named featurizer and batch head only. The featurizer reads each window on its own, as it read the training clips. `false` also gives it the earlier audio that each frame depends on. Streamed features replace isolated windows. |
| `agc` | `false` | With isolated windows, sets the peak of each window to 0.5, with a gain from 0.25 to 4. It helps when the microphone gain is too high or too low. |
| `streaming_features` | `true` for a model trained on streamed features, else `false` | Named featurizer and batch head only. The featurizer keeps its state between blocks and computes only the frames of the last block. You cannot use it with `agc`. |
| `head_skip_below` | not set | Named featurizer and batch head only. While the last score is below this value, the plugin scores only every other block. See below. |

A batch head scores a whole window of frames. All the ready models are batch heads.

### `head_skip_below`

With this key the plugin repeats the last score for a skipped block. A detection whose score increases in one block can come one block later. A value above `threshold` counts as `threshold`.

With isolated windows, a skipped block runs neither the featurizer nor the head. With streamed features, or with `isolated_windows` set to `false`, the featurizer runs on every block. For other model types the plugin logs a warning and scores every block.

## Keys for a custom featurizer or a streaming head

| Key | Default | Effect |
| :--- | :--- | :--- |
| `streaming` | `false` | Set `true` for a stateful (GRU) head with a custom featurizer. With a named featurizer, the plugin reads the head type from the ONNX file. |
| `gru_window` | `100` for a streaming head | The number of frames that the head reads. A named featurizer takes it from the streaming head itself. For a batch head on a named featurizer, the default is the `window_frames` metadata, or 1.5 s of frames. |
| `hidden_dim` | `128` | The GRU hidden size of a streaming head. A named featurizer takes it from the head itself. |
| `vad` | not set | Path or URL of a VAD ONNX file that adds one feature channel. Custom featurizer and batch head only. A named featurizer does not accept it. |

## Errors

| Cause | What the plugin raises |
| :--- | :--- |
| No `model` key | `ValueError`: the plugin needs a `model` path. |
| The model is not a file and not a ready model at `models_revision` | `ValueError`: `Model not found: <name>` |
| No featurizer in the model metadata and none in the config | `ValueError`: the plugin needs both paths. |
| A ready-model download fails and the file is not in the local cache | `RuntimeError` that names the model and the revision |
| The SHA-256 of a ready model is wrong | `ValueError` that shows both values |
| A featurizer that cannot run on a live stream | `ValueError`: the featurizer is not streamable. |
| `vad` with a named featurizer | `ValueError` |
| `agc` with streamed features | `ValueError` |

---

[← Prev](index.md) · [Home](index.md) · [Next →](models.md)
