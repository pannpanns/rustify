# Rustify 0.2.4

## Fixes

- **Reliable Google (Free) lyric translation:** Switched to batched `POST translate_a/t` (with `clients5.google.com` and `POST translate_a/single` fallbacks) and repeated `q=` parameters for exact 1-to-1 line alignment — avoiding HTTP 429 rate limits and newline merge mismatches.
- **Fewer API calls:** Duplicate lyric lines (such as repeating choruses) are deduplicated before calling any translation engine.
- **Retry on toggle:** Turning **Translate** / **Auto-translate lyrics** back on now retries any previously failed or empty translation entries without clearing valid cached songs.
