# Ready models

<!-- agent-hint
covers: the ready models by language, streaming models, similar words, downloads and revisions
source: ovos_ww_plugin_wakeforge/__init__.py, test/test_models.py
generated: no
verify: python3 docs/check_examples.py
see: configuration.md, zero-shot.md
-->

A ready model needs no training. Set `model` to its name, and the plugin downloads it from [OpenVoiceOS/wakehubert-wakewords](https://huggingface.co/OpenVoiceOS/wakehubert-wakewords) on the first load.

## Models by language

The language of each model is the `language` field of the model list.

| Language | Ready models |
| :--- | :--- |
| pt-PT | none |
| pt-BR | none |
| es-CO (model language `es`) | `wakehubert_despierta` |
| fr-FR | none |
| it-IT (model language `it`) | `wakehubert_sveglia` |
| de-DE (model language `de`) | `wakehubert_aufwachen` |
| nl-NL (model language `nl`) | `wakehubert_hey_stemcom`, `wakehubert_wakker_worden` |
| da-DK | none |
| kab | none |
| hi-IN | none |
| bn-IN | none |
| mwr | none |
| en | `wakehubert_alexa`, `wakehubert_android`, `wakehubert_computer`, `wakehubert_hello_nabu`, `wakehubert_hey_chatterbox`, `wakehubert_hey_computer`, `wakehubert_hey_floyd`, `wakehubert_hey_jarvis`, `wakehubert_hey_k9`, `wakehubert_hey_marvin`, `wakehubert_hey_mycroft`, `wakehubert_hey_potato`, `wakehubert_hey_rhasspy`, `wakehubert_hey_robin`, `wakehubert_hey_scout`, `wakehubert_hey_ziggy`, `wakehubert_home_assistant`, `wakehubert_jarvis`, `wakehubert_marvin`, `wakehubert_okay_nabu`, `wakehubert_sheila`, `wakehubert_stop`, `wakehubert_wake_up` |

For a language with no ready model, use [zero-shot wake words](zero-shot.md) or [train a model](own-models.md).

To print the models with their language and default threshold, set `REV` to the value of `MODELS_REVISION` in `ovos_ww_plugin_wakeforge/__init__.py`:

```bash
curl -sL "https://huggingface.co/OpenVoiceOS/wakehubert-wakewords/resolve/$REV/models.json" \
  | jq -r '.models[] | [.name, .language, .default_threshold] | @tsv'
```

The [model card](https://huggingface.co/OpenVoiceOS/wakehubert-wakewords) gives the test results and the training data of the models.

## Calibration

Each ready model has its own default threshold. All ready models but `wakehubert_computer` are calibrated. The calibration is part of the model, so its score is the probability that the window holds the wake word. `wakehubert_computer` is not calibrated, and it runs on the float32 `wakehubert` featurizer. The other ready models run on `wakehubert-int8`.

## Streaming models

A model with the suffix `_streaming` was trained on streamed features. The featurizer keeps its state between 80 ms blocks and computes only the frames of the last block. The model metadata selects this, so `model` is the only key that you need. A streaming model is a batch head, so do not set the `streaming` key for it.

The streaming models are `wakehubert_alexa_streaming`, `wakehubert_hey_jarvis_streaming` and `wakehubert_hey_mycroft_streaming`.

```json
{
  "listener": {
    "wake_word": "hey_jarvis"
  },
  "hotwords": {
    "hey_jarvis": {
      "module": "ovos-ww-plugin-wakeforge",
      "model": "wakehubert_hey_jarvis_streaming",
      "listen": true
    }
  }
}
```

## Similar words

Some models also fire on a word that sounds like their wake word. The test suite records these cases on its synthetic test clips:

| Model word | Also fires on |
| :--- | :--- |
| `android` | `hey_floyd` |
| `computer` | `hey_computer` |
| `hello_nabu` | `hey_marvin`, `okay_nabu` |
| `hey_computer` | `computer` |
| `hey_jarvis` | `hey_chatterbox` |
| `hey_marvin` | `hey_rhasspy`, `hey_robin`, `marvin`, `okay_nabu` |
| `hey_robin` | `hey_marvin`, `hey_rhasspy`, `okay_nabu` |
| `jarvis` | `hey_jarvis` |
| `marvin` | `hey_marvin` |
| `okay_nabu` | `hey_k9`, `hey_marvin`, `hey_rhasspy` |
| `sheila` | `computer` |

## Downloads and revisions

The plugin downloads ready models and featurizers into the Hugging Face cache. It pins the revision of the model repository, and it compares each ready model with the SHA-256 value in the model list. After the first load, the files come from the cache. A first load with no network and an empty cache raises an error.

To use another revision of the model repository, set `models_revision`. The [WakeHuBERT Space](https://huggingface.co/spaces/OpenVoiceOS/wakehubert-wakewords-space) reads the model list from the main branch, so it can show a model that the pinned revision does not have.

---

[← Prev](configuration.md) · [Home](index.md) · [Next →](own-models.md)
