//! Lyric auto-translation with local disk cache and selectable engines
//! (Google free endpoint, Gemini, OpenAI, or DeepL).

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

const GOOGLE_BATCH_MAX_LINES: usize = 30;
const GOOGLE_BATCH_MAX_BYTES: usize = 2800;
const LLM_BATCH_MAX_LINES: usize = 60;
const DEEPL_BATCH_MAX_LINES: usize = 50;

pub const TRANSLATE_LANGUAGES: &[(&str, &str)] = &[
    ("id", "Indonesian"),
    ("en", "English"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("zh-CN", "Chinese (Simplified)"),
    ("zh-TW", "Chinese (Traditional)"),
    ("ms", "Malay"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
    ("tl", "Filipino"),
    ("it", "Italian"),
    ("nl", "Dutch"),
    ("tr", "Turkish"),
];

pub fn language_index(code: &str) -> usize {
    let trimmed = code.trim();
    TRANSLATE_LANGUAGES
        .iter()
        .position(|(c, _)| c.eq_ignore_ascii_case(trimmed))
        .unwrap_or(0)
}

pub fn language_code(index: usize) -> &'static str {
    TRANSLATE_LANGUAGES.get(index).map_or("id", |(c, _)| *c)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TranslateProvider {
    #[default]
    Google,
    Gemini,
    OpenAi,
    DeepL,
}

impl TranslateProvider {
    pub const ALL: [Self; 4] = [Self::Google, Self::Gemini, Self::OpenAi, Self::DeepL];

    pub fn label(self) -> &'static str {
        match self {
            Self::Google => "Google (Free)",
            Self::Gemini => "Gemini",
            Self::OpenAi => "OpenAI",
            Self::DeepL => "DeepL",
        }
    }

    pub fn index(self) -> usize {
        match self {
            Self::Google => 0,
            Self::Gemini => 1,
            Self::OpenAi => 2,
            Self::DeepL => 3,
        }
    }

    pub fn from_index(index: usize) -> Self {
        Self::ALL.get(index).copied().unwrap_or(Self::Google)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranslateConfig {
    pub provider: TranslateProvider,
    pub target_lang: String,
    pub api_key: String,
}

impl TranslateConfig {
    /// Falls back to the free Google endpoint when an API-key engine has no key configured.
    pub fn effective_provider(&self) -> TranslateProvider {
        if self.provider != TranslateProvider::Google && self.api_key.trim().is_empty() {
            TranslateProvider::Google
        } else {
            self.provider
        }
    }

    pub fn normalized_lang(&self) -> &str {
        let lang = self.target_lang.trim();
        if lang.is_empty() { "id" } else { lang }
    }
}

fn is_translatable(line: &str) -> bool {
    line.chars().any(char::is_alphanumeric)
}

fn lang_display_name(code: &str) -> &str {
    match code.to_ascii_lowercase().as_str() {
        "id" => "Indonesian",
        "en" => "English",
        "ja" => "Japanese",
        "ko" => "Korean",
        "zh" | "zh-cn" => "Simplified Chinese",
        "zh-tw" => "Traditional Chinese",
        "ms" => "Malay",
        "es" => "Spanish",
        "fr" => "French",
        "de" => "German",
        "pt" => "Portuguese",
        "ru" => "Russian",
        "ar" => "Arabic",
        "hi" => "Hindi",
        "th" => "Thai",
        "vi" => "Vietnamese",
        "tl" | "fil" => "Filipino",
        "it" => "Italian",
        "nl" => "Dutch",
        "tr" => "Turkish",
        _ => code,
    }
}

fn deepl_target_lang(code: &str) -> String {
    match code.trim().to_ascii_lowercase().as_str() {
        "zh-cn" => "ZH-HANS".into(),
        "zh-tw" => "ZH-HANT".into(),
        "en" => "EN-US".into(),
        "pt" => "PT-BR".into(),
        "" => "ID".into(),
        other => other.to_ascii_uppercase(),
    }
}

fn clean_translation(original: &str, translated: &str) -> String {
    let trimmed = translated.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case(original.trim()) {
        String::new()
    } else {
        trimmed.to_owned()
    }
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    const FNV_PRIME: u64 = 0x1000_0000_01b3;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn cache_hash(provider: TranslateProvider, lang: &str, lines: &[String]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    hash = fnv1a_update(hash, provider.label().as_bytes());
    hash = fnv1a_update(hash, &[0]);
    hash = fnv1a_update(hash, lang.as_bytes());
    hash = fnv1a_update(hash, &[0]);
    for line in lines {
        hash = fnv1a_update(hash, line.as_bytes());
        hash = fnv1a_update(hash, b"\n");
    }
    hash
}

fn cache_path(hash: u64) -> PathBuf {
    crate::user_data::data_dir()
        .join("translations")
        .join(format!("{hash:016x}.json"))
}

fn read_cache(hash: u64, expected_len: usize) -> Option<Vec<String>> {
    let raw = fs::read_to_string(cache_path(hash)).ok()?;
    let values: Vec<String> = serde_json::from_str(&raw).ok()?;
    (values.len() == expected_len).then_some(values)
}

fn write_cache(hash: u64, values: &[String]) {
    let path = cache_path(hash);
    let Some(dir) = path.parent() else { return };
    if fs::create_dir_all(dir).is_err() {
        return;
    }
    if let Ok(json) = serde_json::to_string(values) {
        let _ = fs::write(path, json);
    }
}

fn parse_google_response(val: &Value) -> Option<String> {
    let segments = val.get(0)?.as_array()?;
    let mut out = String::new();
    for seg in segments {
        if let Some(text) = seg.get(0).and_then(Value::as_str) {
            out.push_str(text);
        }
    }
    Some(out)
}

fn strip_code_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let after_lang = rest
            .split_once('\n')
            .map_or(rest, |(_, body)| body);
        return after_lang
            .trim()
            .strip_suffix("```")
            .unwrap_or(after_lang)
            .trim();
    }
    trimmed
}

fn parse_json_string_array(raw: &str, expected_len: usize) -> Option<Vec<String>> {
    let cleaned = strip_code_fences(raw);
    let direct: Option<Vec<String>> = serde_json::from_str(cleaned).ok();
    let parsed = match direct {
        Some(v) => v,
        None => {
            let start = cleaned.find('[')?;
            let end = cleaned.rfind(']')?;
            if end < start {
                return None;
            }
            serde_json::from_str(&cleaned[start..=end]).ok()?
        }
    };
    (parsed.len() == expected_len).then_some(parsed)
}

fn chunk_lines(lines: &[String], max_lines: usize, max_bytes: Option<usize>) -> Vec<&[String]> {
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut bytes = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        let add = line.len() + 1;
        let count = idx - start;
        let over_lines = count >= max_lines;
        let over_bytes = max_bytes.is_some_and(|cap| count > 0 && bytes + add > cap);
        if over_lines || over_bytes {
            chunks.push(&lines[start..idx]);
            start = idx;
            bytes = 0;
        }
        bytes += add;
    }
    if start < lines.len() {
        chunks.push(&lines[start..]);
    }
    chunks
}

fn llm_prompt(batch: &[String], lang: &str) -> String {
    let target = lang_display_name(lang);
    let input = serde_json::to_string(batch).unwrap_or_else(|_| "[]".into());
    format!(
        "Translate each song lyric line in the following JSON array naturally into {target}. \
Keep the exact same number of items and order. Preserve poetic meaning and tone. \
If a line is already in {target}, keep it unchanged. \
Respond with ONLY a valid JSON array of strings, with no extra commentary.\n{input}"
    )
}

async fn google_request(client: &reqwest::Client, text: &str, lang: &str) -> Option<String> {
    let resp = client
        .get("https://translate.googleapis.com/translate_a/single")
        .query(&[
            ("client", "gtx"),
            ("sl", "auto"),
            ("tl", lang),
            ("dt", "t"),
            ("q", text),
        ])
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val: Value = resp.json().await.ok()?;
    parse_google_response(&val)
}

async fn translate_google(client: &reqwest::Client, lines: &[String], lang: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(lines.len());
    for batch in chunk_lines(lines, GOOGLE_BATCH_MAX_LINES, Some(GOOGLE_BATCH_MAX_BYTES)) {
        let joined = batch.join("\n");
        if let Some(translated) = google_request(client, &joined, lang).await {
            let parts: Vec<&str> = translated.split('\n').collect();
            if parts.len() == batch.len() {
                out.extend(parts.into_iter().map(str::to_owned));
                continue;
            }
        }
        for line in batch {
            let one = google_request(client, line, lang).await.unwrap_or_default();
            out.push(one);
        }
    }
    out
}

async fn gemini_batch(
    client: &reqwest::Client,
    batch: &[String],
    lang: &str,
    api_key: &str,
) -> Option<Vec<String>> {
    let prompt = llm_prompt(batch, lang);
    let body = json!({
        "contents": [{
            "parts": [{ "text": prompt }]
        }],
        "generationConfig": {
            "temperature": 0.2
        }
    });
    let resp = client
        .post("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent")
        .header("x-goog-api-key", api_key)
        .json(&body)
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val: Value = resp.json().await.ok()?;
    let text = val
        .pointer("/candidates/0/content/parts/0/text")
        .and_then(Value::as_str)?;
    parse_json_string_array(text, batch.len())
}

async fn openai_batch(
    client: &reqwest::Client,
    batch: &[String],
    lang: &str,
    api_key: &str,
) -> Option<Vec<String>> {
    let prompt = llm_prompt(batch, lang);
    let body = json!({
        "model": "gpt-4o-mini",
        "temperature": 0.2,
        "messages": [{
            "role": "user",
            "content": prompt
        }]
    });
    let resp = client
        .post("https://api.openai.com/v1/chat/completions")
        .bearer_auth(api_key)
        .json(&body)
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val: Value = resp.json().await.ok()?;
    let text = val
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)?;
    parse_json_string_array(text, batch.len())
}

async fn deepl_batch(
    client: &reqwest::Client,
    batch: &[String],
    lang: &str,
    api_key: &str,
) -> Option<Vec<String>> {
    let url = if api_key.ends_with(":fx") {
        "https://api-free.deepl.com/v2/translate"
    } else {
        "https://api.deepl.com/v2/translate"
    };
    let body = json!({
        "text": batch,
        "target_lang": deepl_target_lang(lang),
    });
    let resp = client
        .post(url)
        .header("Authorization", format!("DeepL-Auth-Key {api_key}"))
        .json(&body)
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val: Value = resp.json().await.ok()?;
    let items = val.get("translations")?.as_array()?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(item.get("text")?.as_str()?.to_owned());
    }
    (out.len() == batch.len()).then_some(out)
}

/// Translates every lyric line into `config.target_lang`, preserving index alignment.
/// Lines that are empty, non-alphanumeric, or already match the source text produce `""`.
pub async fn translate_lines(lines: &[String], config: &TranslateConfig) -> Vec<String> {
    if lines.is_empty() {
        return Vec::new();
    }
    let lang = config.normalized_lang();
    let provider = config.effective_provider();
    let hash = cache_hash(provider, lang, lines);
    if let Some(cached) = read_cache(hash, lines.len()) {
        return cached;
    }

    let mut indices = Vec::new();
    let mut texts = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if is_translatable(line) {
            indices.push(idx);
            texts.push(line.clone());
        }
    }
    let mut result = vec![String::new(); lines.len()];
    if texts.is_empty() {
        return result;
    }

    let Ok(client) = crate::proxy::client_builder()
        .timeout(Duration::from_secs(20))
        .build()
    else {
        return result;
    };

    let key = config.api_key.trim();
    let mut used_fallback = false;
    let translated_texts = match provider {
        TranslateProvider::Google => translate_google(&client, &texts, lang).await,
        TranslateProvider::Gemini => {
            let mut out = Vec::with_capacity(texts.len());
            for batch in chunk_lines(&texts, LLM_BATCH_MAX_LINES, None) {
                if let Some(part) = gemini_batch(&client, batch, lang, key).await {
                    out.extend(part);
                } else {
                    used_fallback = true;
                    out.extend(translate_google(&client, batch, lang).await);
                }
            }
            out
        }
        TranslateProvider::OpenAi => {
            let mut out = Vec::with_capacity(texts.len());
            for batch in chunk_lines(&texts, LLM_BATCH_MAX_LINES, None) {
                if let Some(part) = openai_batch(&client, batch, lang, key).await {
                    out.extend(part);
                } else {
                    used_fallback = true;
                    out.extend(translate_google(&client, batch, lang).await);
                }
            }
            out
        }
        TranslateProvider::DeepL => {
            let mut out = Vec::with_capacity(texts.len());
            for batch in chunk_lines(&texts, DEEPL_BATCH_MAX_LINES, None) {
                if let Some(part) = deepl_batch(&client, batch, lang, key).await {
                    out.extend(part);
                } else {
                    used_fallback = true;
                    out.extend(translate_google(&client, batch, lang).await);
                }
            }
            out
        }
    };

    let mut any_non_empty = false;
    for (idx, translated) in indices.into_iter().zip(translated_texts.into_iter()) {
        let cleaned = clean_translation(&lines[idx], &translated);
        if !cleaned.is_empty() {
            any_non_empty = true;
        }
        result[idx] = cleaned;
    }

    if any_non_empty && !used_fallback {
        write_cache(hash, &result);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_key_falls_back_to_google() {
        let cfg = TranslateConfig {
            provider: TranslateProvider::Gemini,
            target_lang: "id".into(),
            api_key: "   ".into(),
        };
        assert_eq!(cfg.effective_provider(), TranslateProvider::Google);

        let with_key = TranslateConfig {
            api_key: "AIza-test".into(),
            ..cfg
        };
        assert_eq!(with_key.effective_provider(), TranslateProvider::Gemini);
    }

    #[test]
    fn parses_google_segments() {
        let val: Value = serde_json::from_str(
            r#"[ [ ["Halo\n", "Hello\n", null, null, 1], ["Dunia", "World", null, null, 1] ], null, "en" ]"#,
        )
        .unwrap();
        assert_eq!(parse_google_response(&val).as_deref(), Some("Halo\nDunia"));
    }

    #[test]
    fn parses_plain_and_fenced_json_arrays() {
        assert_eq!(
            parse_json_string_array(r#"["Halo", "Dunia"]"#, 2),
            Some(vec!["Halo".into(), "Dunia".into()])
        );
        assert_eq!(
            parse_json_string_array("```json\n[\"Satu\", \"Dua\"]\n```", 2),
            Some(vec!["Satu".into(), "Dua".into()])
        );
        assert_eq!(parse_json_string_array(r#"["Only one"]"#, 2), None);
    }

    #[test]
    fn deduplicates_identical_lines() {
        assert_eq!(clean_translation("Aku cinta kamu", "aku cinta kamu"), "");
        assert_eq!(clean_translation("Hello", "  Halo  "), "Halo");
        assert_eq!(clean_translation("♪", "   "), "");
    }

    #[test]
    fn cache_hash_is_stable_and_sensitive() {
        let lines = vec!["Hello".into(), "World".into()];
        let h1 = cache_hash(TranslateProvider::Google, "id", &lines);
        let h2 = cache_hash(TranslateProvider::Google, "id", &lines);
        let h3 = cache_hash(TranslateProvider::Gemini, "id", &lines);
        let h4 = cache_hash(TranslateProvider::Google, "en", &lines);
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
        assert_ne!(h1, h4);
    }

    #[test]
    fn language_selector_round_trips_and_maps_deepl() {
        for (i, (code, _)) in TRANSLATE_LANGUAGES.iter().enumerate() {
            assert_eq!(language_index(code), i);
            assert_eq!(language_code(i), *code);
        }
        assert_eq!(language_index("unknown"), 0);
        assert_eq!(language_code(999), "id");
        assert_eq!(deepl_target_lang("zh-CN"), "ZH-HANS");
        assert_eq!(deepl_target_lang("zh-tw"), "ZH-HANT");
        assert_eq!(deepl_target_lang("en"), "EN-US");
        assert_eq!(deepl_target_lang("pt"), "PT-BR");
        assert_eq!(deepl_target_lang("id"), "ID");
    }
}
