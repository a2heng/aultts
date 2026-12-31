# M2 frontend runtime tables

Compiled into the Rust frontend and read by the Python frontend. No training
data or experiment files live here; these are runtime model resources only.

| file | purpose |
|---|---|
| `zh_pinyin_phone_map.tsv` | pinyin base -> IDS v3 phone sequence |
| `zh_standard_char_readings.tsv` | normative single-character readings (PinyinGate) |
| `zh_g2pw_gate.tsv` | runtime word/reading overrides (longest match; optional boundary flag) |
| `zh_neutral_tone.tsv` | neutral-tone word list / rules |
| `zh_erhua.tsv` | erhua word list / rules |
| `en_phone_lexicon_ipa.tsv` | English known-word IPA lexicon |
| `en_overrides.tsv` | English whole-word overrides |
| `en_spell.txt` | English abbreviation spelling rules |
