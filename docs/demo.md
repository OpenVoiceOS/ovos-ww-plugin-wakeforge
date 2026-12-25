# Comparison demo

<!-- agent-hint
covers: the ovos-wakeforge-demo command, its engines and its options
source: ovos_ww_plugin_wakeforge/demo.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: models.md, python.md
-->

`ovos-wakeforge-demo` runs a ready model next to three other wake-word engines on the same audio, so that you can compare them.

```bash
uv pip install --prerelease=allow "ovos-ww-plugin-wakeforge[demo]"
ovos-wakeforge-demo --wakeword hey_mycroft
```

![The demo panel has a microphone level meter, one probability bar for each of four engines and a list of recent detections.](demo.svg)

The image shows the layout of the panel. Its scores and trigger marks are an example: the demo takes each trigger mark from the model or the option that it uses.

## Engines

| Engine | What it runs |
| :--- | :--- |
| `wakehubert` | This plugin with the ready model of the word |
| `openwakeword` | The openWakeWord library with its model for the word |
| `microwakeword` | The pymicro-wakeword library with its model for the word |
| `precise-onnx` | The OVOS precise-onnx plugin, for `hey_mycroft` only |

An engine that has no model for the word, or that cannot load, appears in the list `not loaded` with the reason. The demo hears the microphone in 80 ms blocks. After a detection, it ignores the detections of that engine for 2 s. Press Ctrl+C to quit.

## Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--wakeword` | `alexa` | The word to test. The choices are the ready model names without the `wakehubert_` prefix. |
| `--threshold` | from the model | Trigger probability of the `wakehubert` engine, from 0 to 1. |
| `--oww-threshold` | `0.5` | Threshold of openWakeWord. |
| `--mww-cutoff` | from the model | Probability cutoff of microWakeWord. |
| `--precise-sensitivity` | `0.5` | Sensitivity of precise-onnx. |
| `--agc` | off | Levels each WakeHuBERT window. A `_streaming` model does not load with it. |
| `--only` | all engines | Comma-separated engine names. |
| `--device` | system default | Input device name or index. `python -m sounddevice` lists them. |
| `--file` | microphone | Scores a 16 kHz WAV file and prints the detection times of each engine. |

The command needs the list of ready models when it starts, also for `--help`. The first run downloads the list from Hugging Face.

---

[← Prev](zero-shot.md) · [Home](index.md) · [Next →](python.md)
