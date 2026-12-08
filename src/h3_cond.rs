//! Bare tokenization and modality tagging for MiniMax-H3-Image conditioning.
//!
//! MiniMax-H3-Image feeds raw prompt tokens into the 50-layer Qwen3-VL-32B
//! language tower with chat templates, BOS and EOS disabled.

use std::error::Error;
use std::path::Path;

use tokenizers::Tokenizer;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Modality tag values expected by the H3 DiT AdaLN router.
pub const TOKEN_TAG_VISUAL: i32 = 0;
pub const TOKEN_TAG_TEXT: i32 = 1;

/// Tokenized bare conditioning prompt ready for the 50-layer language tower.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H3ConditioningTokens {
    pub token_ids: Vec<u32>,
    pub token_tags: Vec<i32>,
}

/// Tokenizes a text prompt with `add_special_tokens = false` and assigns
/// `TOKEN_TAG_TEXT` (1) to every token.
pub fn encode_bare_text_prompt(tokenizer: &Tokenizer, prompt: &str) -> Result<H3ConditioningTokens> {
    if prompt.is_empty() {
        return Err("H3 conditioning prompt must not be empty".into());
    }
    let encoding = tokenizer.encode(prompt, false)?;
    let token_ids = encoding.get_ids().to_vec();
    if token_ids.is_empty() {
        return Err("H3 conditioning prompt tokenized to zero tokens".into());
    }
    let token_tags = vec![TOKEN_TAG_TEXT; token_ids.len()];
    Ok(H3ConditioningTokens {
        token_ids,
        token_tags,
    })
}

/// Loads `tokenizer.json` from a file or tokenizer directory and runs bare
/// text tokenization.
pub fn tokenize_h3_prompt_from_path(
    tokenizer_path: &Path,
    prompt: &str,
) -> Result<H3ConditioningTokens> {
    let file = if tokenizer_path.is_dir() {
        tokenizer_path.join("tokenizer.json")
    } else {
        tokenizer_path.to_path_buf()
    };
    let tokenizer = Tokenizer::from_file(&file)
        .map_err(|e| format!("Load {}: {e}", file.display()))?;
    encode_bare_text_prompt(&tokenizer, prompt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn synthetic_tokenizer() -> Tokenizer {
        let json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<bos>": 0, "<eos>": 1, "red": 2, "sphere": 3},
                "unk_token": "<eos>"
            },
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "<eos>", "type_id": 0}}
                ],
                "pair": [
                    {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "<eos>", "type_id": 0}}
                ],
                "special_tokens": {
                    "<bos>": {"id": "<bos>", "ids": [0], "tokens": ["<bos>"]},
                    "<eos>": {"id": "<eos>", "ids": [1], "tokens": ["<eos>"]}
                }
            }
        }"#;
        Tokenizer::from_str(json).unwrap()
    }

    #[test]
    fn bare_tokenization_skips_bos_eos_and_sets_text_tags() {
        let tok = synthetic_tokenizer();
        let with_special = tok.encode("red sphere", true).unwrap();
        assert_eq!(with_special.get_ids(), &[0, 2, 3, 1]);

        let bare = encode_bare_text_prompt(&tok, "red sphere").unwrap();
        assert_eq!(bare.token_ids, vec![2, 3]);
        assert_eq!(bare.token_tags, vec![TOKEN_TAG_TEXT, TOKEN_TAG_TEXT]);
    }

    #[test]
    fn bare_tokenization_rejects_empty_prompt() {
        let tok = synthetic_tokenizer();
        assert!(encode_bare_text_prompt(&tok, "").is_err());
    }
}
