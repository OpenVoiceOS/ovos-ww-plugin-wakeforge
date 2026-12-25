# AGENTS.md

`ovos-ww-plugin-wakeforge` is an OpenVoiceOS wake-word plugin with two `opm.wake_word` entry points: one for trained ONNX models and one for wake words given as IPA phones.

## Map

| Path | Content |
| :--- | :--- |
| `ovos_ww_plugin_wakeforge/__init__.py` | `WakeForgeHotwordPlugin`, config keys, ready-model download |
| `ovos_ww_plugin_wakeforge/zeroshot.py` | `WakePhoneHuBERTZeroShotPlugin`, IPA phones, CTC keyword score |
| `ovos_ww_plugin_wakeforge/pretrained.py` | named featurizers, window and stream scoring |
| `ovos_ww_plugin_wakeforge/inference.py` | ONNX runtime and smoothing, copied from wakeforge with local additions |
| `ovos_ww_plugin_wakeforge/demo.py` | `ovos-wakeforge-demo` |
| `test/` | tests and audio clips, with stand-in models in `conftest.py` |
| `docs/` | user pages, and `check_examples.py` that compares them with the source |
| `inventory.json` | list of the Hugging Face files that the plugin reads |

## Commands

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e ".[test]"
.venv/bin/pytest test -v             # .github/workflows/build_tests.yml
ruff check .                         # .github/workflows/lint.yml
python3 docs/check_examples.py       # docs against source, standard library only
```

The tests download models from Hugging Face, so they need a network.

Other workflows on a pull request: `opm-check.yml`, `license_check.yml`, `pip_audit.yml`, `release-preview.yml`, `repo-health.yml`, `conventional-label.yml`.

## Rules that tests enforce

Registry and models:

- The names, repositories, variants, licenses and context lengths of the featurizer registry in `pretrained.py` must equal those of wakeforge (`test_pretrained_wakeforge_parity.py`). The test does not compare the pinned revisions.
- The ready models at `MODELS_REVISION` must be the models in `_METADATA` (`test_models.py`). Change both together.
- `MODELS_REVISION` and the `wakehubert` revisions must be full commit hashes (`test_models.py`).

Runtime:

- `demo.py` imports the `demo` extra only inside functions (`test_demo.py`).
- The ONNX session options must select exact int8 on x86 (`test_x64_int8_precision.py`).
- Zero-shot scores must equal the scores of the evaluation code (`test_zeroshot.py`).

## Releases

`release_workflow.yml` runs when a pull request to `dev` merges. It writes `version.py` and `CHANGELOG.md`. Do not edit them. Open pull requests against `dev`.
