# Third-party notices

aultts bundles the following third-party runtime material under permissive licenses:

- **WeTextProcessing** (Apache-2.0) — text normalization FSTs (`weights/*_tagger.fst`, `*_verbalizer.fst`), via `wetext`.
- **OpenCC** (Apache-2.0) — traditional-to-simplified character table (`t2s.tsv`).
- **Unicode Unihan / mozillazg/pinyin-data** (Unicode License / MIT) — standard character readings.
- **mozillazg/phrase-pinyin-data** (MIT) — runtime pronunciation table entries.
- **CMUdict** (BSD-2-Clause, Carnegie Mellon University) — English pronunciation lexicon.
- Chinese neutral-tone and erhua word lists follow the publicly published Putonghua Proficiency Test syllabus (normative language data).

Python inference uses PyTorch, NumPy and soundfile; the Android app uses AndroidX.
Rust dependencies are listed in `rust/Cargo.lock`. Their license texts are available
from their respective upstream projects. See `LICENSES/Apache-2.0.txt` for Apache-2.0.
