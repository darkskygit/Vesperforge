use std::{
    env, fs, io,
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

use serde::Deserialize;
use serde_json::{Value, json};
use tokenizers::Tokenizer;
use vesperforge::{
    text::TextModel,
    vision::{self, Vision},
};

const MAX_NEW_TOKENS: usize = 120;
const CACHE_LIMIT: u64 = 4 << 30;

unsafe extern "C" {
    fn vf_bench_set_cache_limit(limit: u64) -> bool;
}

#[derive(Deserialize)]
struct Request {
    cases: Vec<Case>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum CaseKind {
    Text,
    ImageAb,
    ImageBa,
}

impl CaseKind {
    fn label(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::ImageAb => "image_ab",
            Self::ImageBa => "image_ba",
        }
    }

    fn image_count(self) -> usize {
        match self {
            Self::Text => 0,
            Self::ImageAb | Self::ImageBa => 2,
        }
    }
}

#[derive(Deserialize)]
struct Case {
    kind: CaseKind,
    input_ids: Vec<u32>,
    expected: Vec<String>,
    #[serde(default)]
    image_paths: Vec<PathBuf>,
    eos_ids: Vec<u32>,
}

fn score(output: &str, expected: &[String], glm: bool) -> (bool, Vec<bool>) {
    let visible = if glm {
        output
            .rsplit_once("</think>")
            .map_or(output, |(_, tail)| tail)
    } else {
        output
    };
    let trimmed = visible.trim();
    let fenced = trimmed
        .strip_prefix("```")
        .and_then(|rest| rest.strip_suffix("```"));
    let json = fenced.map_or(trimmed, |body| {
        body.get(..4)
            .filter(|prefix| prefix.eq_ignore_ascii_case("json"))
            .map_or(body, |_| &body[4..])
            .trim()
    });
    match serde_json::from_str::<Vec<String>>(json) {
        Ok(values) if values.len() == expected.len() => (
            fenced.is_none(),
            values
                .iter()
                .zip(expected)
                .map(|(got, want)| got == want)
                .collect(),
        ),
        _ => (false, vec![false; expected.len()]),
    }
}

fn run_case(
    model: &TextModel,
    tokenizer: &Tokenizer,
    vision: Option<&Vision>,
    case: &Case,
    glm: bool,
) -> Result<Value, &'static str> {
    if case.input_ids.is_empty()
        || case.expected.is_empty()
        || case.eos_ids.is_empty()
        || case.image_paths.len() != case.kind.image_count()
    {
        return Err("invalid_case_shape");
    }
    let images = case
        .image_paths
        .iter()
        .map(|path| {
            vision
                .ok_or("vision_missing")?
                .encode(path)
                .map_err(|_| "image_encode")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let prepared = (!images.is_empty())
        .then(|| vision::prepare_prompt(&case.input_ids, &images))
        .transpose()
        .map_err(|_| "image_placeholder")?;
    let context = prepared
        .as_ref()
        .map_or(case.input_ids.len(), |item| item.token_ids.len());
    let limit = context.checked_add(MAX_NEW_TOKENS).ok_or("context_limit")?;
    let mut session = model.session(limit).map_err(|_| "context_limit")?;
    let start = Instant::now();
    let mut token = match prepared {
        Some(item) => session.prefill_with_vision(&item.token_ids, &item.spans),
        None => session.prefill(&case.input_ids),
    }
    .map_err(|_| "prefill")?
    .token_id;
    let prefill_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut generated = Vec::new();
    let mut stopped_at_eos = false;
    for step in 0..MAX_NEW_TOKENS {
        if case.eos_ids.contains(&token) {
            stopped_at_eos = true;
            break;
        }
        generated.push(token);
        if step + 1 < MAX_NEW_TOKENS {
            token = session.decode_greedy(token).map_err(|_| "decode")?;
        }
    }
    let decode_seconds = start.elapsed().as_secs_f64();
    let output = tokenizer
        .decode(&generated, true)
        .map_err(|_| "tokenizer_decode")?;
    let (strict, matched) = score(&output, &case.expected, glm);
    Ok(json!({
        "case": case.kind.label(),
        "status": "scored",
        "runtime_prompt_tokens": context,
        "generated_tokens": generated.len(),
        "strict_format": strict,
        "slot_correct": matched,
        "pp_seconds": prefill_seconds,
        "tg_seconds": decode_seconds,
        "image_slots": images.len(),
        "stopped_at_eos": stopped_at_eos,
    }))
}

fn check() -> Result<bool, &'static str> {
    let options: Vec<_> = env::args_os().skip(1).collect();
    let [flag, model_path] = options.as_slice() else {
        return Err("usage");
    };
    if flag != "--model" {
        return Err("usage");
    }
    let request: Request = serde_json::from_reader(io::stdin().lock()).map_err(|_| "input_json")?;
    if request.cases.is_empty() || request.cases.len() > 3 {
        return Err("case_count");
    }
    let model_path = Path::new(model_path);
    let config: Value = serde_json::from_slice(
        &fs::read(model_path.join("config.json")).map_err(|_| "model_load")?,
    )
    .map_err(|_| "model_load")?;
    let glm = config["model_type"] == "glm5_next";
    let tokenizer =
        Tokenizer::from_file(model_path.join("tokenizer.json")).map_err(|_| "tokenizer_load")?;
    if !unsafe { vf_bench_set_cache_limit(CACHE_LIMIT) } {
        return Err("cache_limit");
    }
    let vision = request
        .cases
        .iter()
        .any(|case| !case.image_paths.is_empty())
        .then(|| Vision::load(model_path))
        .transpose()
        .map_err(|_| "vision_load")?;
    let model = TextModel::load(model_path).map_err(|_| "model_load")?;
    let mut all_admitted = true;
    for case in &request.cases {
        match run_case(&model, &tokenizer, vision.as_ref(), case, glm) {
            Ok(metrics) => println!("{metrics}"),
            Err(code) => {
                all_admitted = false;
                println!(
                    "{}",
                    json!({"case": case.kind.label(), "status": "failed", "code": code})
                );
            }
        }
    }
    Ok(all_admitted)
}

fn main() -> ExitCode {
    std::panic::set_hook(Box::new(|_| eprintln!("checker_panic")));
    match check() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(code) => {
            println!("{}", json!({"status": "failed", "code": code}));
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::score;

    #[test]
    fn scores_order_and_fences_without_exposing_values() {
        let expected = vec!["red".to_owned(), "blue".to_owned()];
        assert_eq!(
            score(r#"["red","blue"]"#, &expected, false),
            (true, vec![true, true])
        );
        assert_eq!(
            score(r#"["blue","red"]"#, &expected, false),
            (true, vec![false, false])
        );
        assert_eq!(
            score("```JSON\n[\"red\",\"blue\"]\n```", &expected, false),
            (false, vec![true, true])
        );
        assert_eq!(
            score(r#"["red"]"#, &expected, false),
            (false, vec![false, false])
        );
    }

    #[test]
    fn glm_scores_only_the_visible_answer() {
        let expected = ["blue".to_owned()];
        let output = "[\"red\"]</think>\n[\"blue\"]";
        assert_eq!(score(output, &expected, true), (true, vec![true]));
        assert_eq!(score(output, &expected, false), (false, vec![false]));
        assert_eq!(
            score("[\"blue\"]</think>", &expected, true),
            (false, vec![false])
        );
        assert_eq!(
            score("Guess </think>\n```json\n[\"blue\"]\n```", &expected, true),
            (false, vec![true])
        );
    }
}
