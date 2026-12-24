# Zero-shot wake words

<!-- agent-hint
covers: the ovos-ww-plugin-wakeforge-zeroshot engine, its keys, phones and thresholds
source: ovos_ww_plugin_wakeforge/zeroshot.py, test/test_zeroshot.py
generated: no
verify: python3 docs/check_examples.py
see: configuration.md, models.md
-->

The `ovos-ww-plugin-wakeforge-zeroshot` engine detects a wake word from its IPA phones. It needs no recordings and no trained model.

```json
{
  "listener": {
    "wake_word": "hey_jarvis"
  },
  "hotwords": {
    "hey_jarvis": {
      "module": "ovos-ww-plugin-wakeforge-zeroshot",
      "ipa": "h eɪ dʒ ɑːɹ v ɪ s",
      "listen": true
    }
  }
}
```

The listener (`ovos-dinkum-listener`) loads the wake word that `listener.wake_word` names. For another wake word, set `"active": true` and `"listen": true` in its section.

## Steps

1. Install the plugin as the [README](../README.md) shows.
2. Get the phones of your wake word with eSpeak NG:

   ```bash
   espeak-ng -q --ipa -v en-us "hey jarvis"
   ```

3. Put the phones in `ipa`. The plugin does not need eSpeak NG.
4. Restart OpenVoiceOS. The first load downloads the WakePhoneHuBERT featurizer.
5. Say the wake word. If it does not fire, or fires too often, set `threshold`.

## How to write the phones

The phone table is the table of an eSpeak-based model (`wav2vec2-xlsr-53-espeak-cv-ft`). Write the phones as eSpeak NG prints them.

Separators and letters:

- A space, `.`, `|` or `‿` can separate phones. The separators are optional.
- The plugin drops stress marks and tie bars. `hˈeɪ dʒˈɑːɹvɪs` and `h eɪ dʒ ɑːɹ v ɪ s` give the same phones.
- The plugin reads the ASCII letter `g` as the IPA letter `ɡ`.
- A character that is not in the table raises an error that names it.

`ipa` can be a list of pronunciations. The word fires when one of them reaches its threshold.

## How detection works

Every 80 ms the plugin reads the last 1.5 s of audio and scores each pronunciation against the phone output of WakePhoneHuBERT. The score is 0 for a perfect match, and lower for a worse match. The word fires when one pronunciation reaches its threshold in `confirm_blocks` windows in sequence.

## Keys

| Key | Default | Effect |
| :--- | :--- | :--- |
| `ipa` | required | The phones of the wake word, as a string or a list of strings. |
| `threshold` | from the number of phones | The score that fires the wake word, for all pronunciations. A value nearer to 0 gives fewer false activations and fewer detections. |
| `confirm_blocks` | `2` | The number of 80 ms windows in sequence that must reach the threshold. An integer of 1 or more. |
| `debounce_sec` | `2.0` | The shortest time between two detections, in seconds. |
| `featurizer_revision` | pinned | Hugging Face revision of `TigreGotico/wakephonehubert`. The plugin checks the SHA-256 of the file at the pinned revision only. |
| `onnx_threads` | `1` | The number of threads of the ONNX session. |

## Default threshold

The default is -0.05 for each phone above three, and it stops at -0.29 from nine phones. A word of five phones gets -0.10, and a word of seven phones gets -0.20. With three phones the default is 0, which needs a perfect match. With one or two phones the default is above 0, and the word never fires.

The rule comes from tests on English speech (the `default_threshold` function in `zeroshot.py` describes them). For another language, test your word and set `threshold`.

## Choose a phrase

Use a phrase of six phones or more, ideally two words. Short single words are unreliable: use a [ready model](models.md) or [train one](own-models.md).

---

[← Prev](own-models.md) · [Home](index.md) · [Next →](demo.md)
