# Your own models

<!-- agent-hint
covers: how to run a model that you train, and the featurizers that the plugin knows by name
source: ovos_ww_plugin_wakeforge/__init__.py, ovos_ww_plugin_wakeforge/pretrained.py
generated: no
verify: python3 docs/check_examples.py
see: configuration.md, models.md
-->

This page shows how to run a model that you trained with [wakeforge](https://github.com/TigreGotico/wakeforge). A model has two parts: a featurizer that turns audio into features, and a head that gives the score.

```json
{
  "listener": {
    "wake_word": "hey_jarvis"
  },
  "hotwords": {
    "hey_jarvis": {
      "module": "ovos-ww-plugin-wakeforge",
      "featurizer": "~/hey_jarvis/featurizer.onnx",
      "model": "~/hey_jarvis/model.onnx",
      "listen": true
    }
  }
}
```

## Steps

1. Export the featurizer and the head as ONNX files with wakeforge.
2. Set `featurizer` and `model`. Each value is a local path or a URL.
3. If the head names a known featurizer in its metadata (`pretrained_featurizer` or `featurizer`), leave out `featurizer`.
4. If the head has no `default_threshold` metadata, set `threshold` for your model.
5. Restart OpenVoiceOS.

A head with `default_threshold` metadata gets the same [detection defaults](configuration.md) as a ready model.

## URL files

The plugin keeps a downloaded URL file in `${XDG_DATA_HOME}/wakeforge/`, in a folder named from the URL. Without `XDG_DATA_HOME`, this is `~/.local/share/wakeforge/`. It does not download the file again while it is there. If the file at the URL changes, delete the folder.

## Head types

| Head and featurizer | What the plugin does |
| :--- | :--- |
| Batch head, named featurizer | Scores the last window of frames. See `isolated_windows` and `streaming_features`. |
| Streaming head, named featurizer | Sends each frame of a block to the head, which keeps its own state. |
| Batch head, custom featurizer | Runs the featurizer on each block, and the head scores the last 50 frames. |
| Streaming head, custom featurizer | Needs `"streaming": true`. |

## Named featurizers

Each name below is a repository `TigreGotico/<name>` on Hugging Face. Add `-int8` to the name for the int8 file. `wakehubert` and `wakehubert-int8` are short names of `wakehubert-tiny` and `wakehubert-tiny-int8`.

| Name | License | float32 runs live | int8 runs live |
| :--- | :--- | :--- | :--- |
| `wakehubert-tiny` | apache-2.0 | yes | yes |
| `wakehubert-mel-tcn-deep` | apache-2.0 | yes | yes |
| `wakehubert-mel-tcn-wide` | apache-2.0 | yes | yes |
| `wakehubert-mel-gru` | apache-2.0 | no | no |
| `wakehubert-mel-bigru` | apache-2.0 | no | no |
| `wakehubert-mel-attn` | apache-2.0 | yes | no |
| `wakehubert-mixconv` | apache-2.0 | yes | yes |
| `wakewav-mel-tcn` | cc-by-sa-3.0 | yes | yes |
| `wakewav-mel-tcn-wide` | cc-by-sa-3.0 | yes | yes |
| `wakewav-mel-gru` | cc-by-sa-3.0 | no | no |
| `wakewav-mel-bigru` | cc-by-sa-3.0 | no | no |
| `wakexeus-mel-tcn` | cc-by-nc-sa-4.0 | yes | yes |
| `wakexeus-mel-tcn-wide` | cc-by-nc-sa-4.0 | yes | yes |
| `wakexeus-mel-gru` | cc-by-nc-sa-4.0 | no | no |
| `wakexeus-mel-bigru` | cc-by-nc-sa-4.0 | no | no |

The plugin refuses a featurizer that cannot run live, and one whose `config.json` does not say that it is streaming. A `cc-by-nc-sa-4.0` featurizer is for non-commercial use only, and the plugin logs a warning.

The plugin also knows `wakephonehubert-int8`, from [TigreGotico/wakephonehubert](https://huggingface.co/TigreGotico/wakephonehubert). It adds a voice-activity head and an IPA phone head to the WakeHuBERT trunk. A head that names it in its metadata needs only the `model` key.

`streaming_features` needs a stream graph in the featurizer repository. The plugin pins the graph of `wakehubert` and `wakehubert-int8`. For a featurizer with no graph, the plugin raises an error.

---

[← Prev](models.md) · [Home](index.md) · [Next →](zero-shot.md)
