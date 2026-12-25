# ovos-ww-plugin-wakeforge documentation

<!-- agent-hint
covers: the reading order of the pages
source: pyproject.toml, test/test_models.py
generated: no
verify: python3 docs/check_examples.py
see: ../README.md
-->

This plugin detects wake words for OpenVoiceOS: it has ready models for 28 wake words, and it also takes your own models or IPA phones.

To install it and set it up, see the [README](../README.md).

| Page | What you get there |
| :--- | :--- |
| [Configuration](configuration.md) | All the keys of the trained-model engine, their defaults and the error messages |
| [Ready models](models.md) | The ready models by language, streaming models, similar words and downloads |
| [Your own models](own-models.md) | How to run a model that you train, and the featurizers that the plugin knows by name |
| [Zero-shot wake words](zero-shot.md) | How to set a wake word from its IPA phones |
| [Comparison demo](demo.md) | How to compare a ready model with three other engines on your microphone |
| [Use from Python](python.md) | How to run the engines in your own code |
