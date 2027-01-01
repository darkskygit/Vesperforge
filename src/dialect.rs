//! Dialect tool-call XML and ReplaySeg retention rules.
//!
//! One [`Dialect`] per checkpoint family owns three things that must agree bit for bit
//! between turns:
//!
//! * the control-token IDs that delimit reasoning, tool calls and turn ends (resolved from
//!   the tokenizer, never from rendered text);
//! * the deterministic rendering of tools, tool calls, tool results and history turns;
//! * the replay rule for assistant turns: a turn whose content and tool calls are
//!   structurally equal (`item_hash`) to what this server generated is spliced back as the
//!   exact generated token IDs ([`ReplaySeg`]), so the next request shares the full prefix
//!   with the cached state instead of diverging at a re-serialized JSON key order.
//!
//! Families:
//!
//! | `model_type` | checkpoint | dialect |
//! |---|---|---|
//! | `qwen4_moe` | Qwen4-35B-A3B | [`DialectKind::Qwen4`] |
//! | `qwen4_exp` | Qwen3.8-Flash-Next | [`DialectKind::Qwen38`] |
//! | `qwen3_5` | Qwen3.8-27B | [`DialectKind::Qwen38`] |
//! | `glm5_next` | GLM-5.3-Flash | [`DialectKind::Glm53`] |
//! | `deepseek_v41` | DeepSeek-V4.1-Flash | [`DialectKind::DeepSeek41`] |
//! | `bailing_hybrid` | Ling-3.2-air / Ling-3.2-flash | [`DialectKind::Bailing`] |
//! | `inkling2_loop` | Inkling 2 Mini | [`DialectKind::Inkling2`] |
//!
//! Nothing here limits context length: every position and length is a `usize`.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::protocol::{ReplaySeg, ReplaySegKind, ThinkingRetention};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DialectError(pub String);

impl fmt::Display for DialectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DialectError {}

fn error(message: impl Into<String>) -> DialectError {
    DialectError(message.into())
}

/// Wire family of a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DialectKind {
    /// Qwen4 root encoder: no separators around think or between tool calls; tool results
    /// are one `tool` turn each, restored to call order.
    Qwen4,
    /// Qwen3.8 Flash-Next and 27B templates: newline-framed think, `\n` between calls and
    /// tool results grouped in one `user` turn in the order given.
    Qwen38,
    /// GLM-5.3: `<arg_key>/<arg_value>` control tokens, no turn-end token after assistant
    /// turns, observations restored to call order, generation starts inside think.
    Glm53,
    /// DeepSeek-V4.1 (`1017`): DSML tool-call framing (`<｜DSML｜ calls>`), `<tool_result>`
    /// blocks inside `<｜User｜>`, `<｜System｜>` / `<｜User｜>` / `<｜Assistant｜>` roles,
    /// `<｜end▁of▁sentence｜>` turn end, and `<｜begin▁of▁sentence｜>` prompt prefix.
    DeepSeek41,
    /// Bailing V3 (`Ling-3.2-air` / `Ling-3.2-flash`): `<role>SYSTEM/HUMAN/ASSISTANT/OBSERVATION</role>`
    /// framing, `<|role_end|>` turn end, `<tool_call>name\n<arg_key>...</arg_key>\n<arg_value>...</arg_value>\n</tool_call>`
    /// tool calls, and optional unclosed `<think>` before `<tool_call>`.
    Bailing,
    /// Inkling 2 message records with individual reasoning, text and tool content tags.
    Inkling2,
    /// ERNIE 5.5 typed role, reasoning and tool records.
    Ernie55,
    /// Mistral 5 V15 wire format with Tekken v15 control tokens.
    Mistral5,
}

impl DialectKind {
    /// Map a checkpoint `config.json` `model_type` (top level or `text_config`).
    pub fn from_model_type(model_type: &str) -> Option<Self> {
        match model_type {
            "qwen4_moe" | "qwen4_moe_text" => Some(Self::Qwen4),
            "qwen4_exp" | "qwen4_exp_text" | "qwen3_5" | "qwen3_5_text" => Some(Self::Qwen38),
            "glm5_next" => Some(Self::Glm53),
            "deepseek_v41" | "deepseek_v41_text" | "deepseek_v41_flash" | "deepseek41" => {
                Some(Self::DeepSeek41)
            }
            "bailing_moe_v3_vl" | "bailing_hybrid" | "bailing_moe_v3" => Some(Self::Bailing),
            "inkling2_loop" | "inkling2_loop_text" => Some(Self::Inkling2),
            "ernie5_5_moe" => Some(Self::Ernie55),
            "nemochonk" | "mistral5" => Some(Self::Mistral5),
            _ => None,
        }
    }

    /// Detect a dialect from chat-template markers when `model_type` is absent.
    pub fn from_template(template: &str) -> Option<Self> {
        if template.contains("<｜DSML｜ calls>")
            || template.contains("｜DSML｜")
            || template.contains("<!effort=")
        {
            Some(Self::DeepSeek41)
        } else if template.contains("<|role_end|>")
            && (template.contains("<role>ASSISTANT</role>") || template.contains("<role>HUMAN</role>"))
        {
            Some(Self::Bailing)
        } else if template.contains("<|message_model|>") && template.contains("<|content_model_end_sampling|>") {
            Some(Self::Inkling2)
        } else {
            None
        }
    }

    /// Extra literal stop sequences that must terminate generation even when emitted as text.
    pub fn literal_stop_strings(self) -> &'static [&'static str] {
        match self {
            Self::Bailing => &["<|role_end|>"],
            _ => &[],
        }
    }

    /// Detect a dialect from optional `model_type` and chat template text.
    pub fn detect(model_type: Option<&str>, template: Option<&str>) -> Option<Self> {
        model_type
            .and_then(Self::from_model_type)
            .or_else(|| template.and_then(Self::from_template))
    }
}

/// Head of the DeepSeek-V4.1 tool block up to the tool schemas.
pub const DEEPSEEK41_TOOLS_HEAD: &str = "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n";

/// Dedicated control-token IDs of one tokenizer. Ordinary BPE pieces that spell the same
/// text never match these IDs, which is what keeps code samples such as a literal
/// `<tool_call>` in a reply from opening a call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlIds {
    pub think_open: u32,
    pub think_close: u32,
    pub tool_open: u32,
    pub tool_close: u32,
    /// GLM only: `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`.
    pub arg_key_open: Option<u32>,
    pub arg_key_close: Option<u32>,
    pub arg_value_open: Option<u32>,
    pub arg_value_close: Option<u32>,
    /// Qwen `<|im_start|>` / GLM role markers.
    pub turn_start: Option<u32>,
    /// Qwen `<|im_end|>`.
    pub turn_end: Option<u32>,
    pub role_system: Option<u32>,
    pub role_user: Option<u32>,
    pub role_assistant: Option<u32>,
    pub role_observation: Option<u32>,
    /// GLM `[gMASK]<sop>` prompt prefix.
    pub prompt_prefix: Vec<u32>,
    /// IDs that end generation (EOS and generation-config stops).
    pub stop: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inkling2: Option<Inkling2ControlIds>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<VisionControlIds>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deepseek41: Option<DeepSeek41ControlIds>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mistral5: Option<Mistral5ControlIds>,
}

/// Dedicated Tekken v15 control token IDs for the Mistral 5 dialect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mistral5ControlIds {
    pub bos: u32,
    pub eos: u32,
    pub inst_open: u32,
    pub inst_close: u32,
    pub tools_open: u32,
    pub tools_close: u32,
    pub tool_results_open: u32,
    pub tool_results_close: u32,
    pub tool_args: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<u32>,
    pub system_open: u32,
    pub system_close: u32,
    pub model_settings_open: u32,
    pub model_settings_close: u32,
}

/// DeepSeek-V4.1 grounding markers. The assistant may generate them, so only assistant text
/// and tool call arguments encode them as their IDs. The order follows the official encoder.
pub const DEEPSEEK41_GROUNDING_TOKENS: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

/// Split `text` at DeepSeek-V4.1 grounding markers. `emit` gets each run of plain text with
/// `None` and each marker with its index in [`DEEPSEEK41_GROUNDING_TOKENS`].
pub fn split_deepseek41_grounding(text: &str, mut emit: impl FnMut(&str, Option<usize>)) {
    let mut done = 0;
    for (at, _) in text.match_indices("<｜") {
        if at < done {
            continue;
        }
        let Some(index) = DEEPSEEK41_GROUNDING_TOKENS.iter().position(|token| text[at..].starts_with(token)) else {
            continue;
        };
        if at > done {
            emit(&text[done..at], None);
        }
        let end = at + DEEPSEEK41_GROUNDING_TOKENS[index].len();
        emit(&text[at..end], Some(index));
        done = end;
    }
    if done < text.len() {
        emit(&text[done..], None);
    }
}

/// DeepSeek-V4.1 IDs that the template spells inside text: `｜DSML｜` and the grounding
/// markers. A tokenizer without one of them renders that spelling as text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepSeek41ControlIds {
    pub dsml: Option<u32>,
    pub grounding: [Option<u32>; 8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionControlIds {
    pub vision_start: u32,
    pub vision_end: u32,
    pub image_pad: u32,
    pub video_start: u32,
    pub video_end: u32,
    pub video_pad: u32,
}

/// Default Qwen3-VL / Qwen3.5 / Qwen4 vision control token IDs.
pub const QWEN_VISION_CONTROL_IDS: VisionControlIds = VisionControlIds {
    vision_start: 248053,
    vision_end: 248054,
    image_pad: 248056,
    video_start: 248053,
    video_end: 248054,
    video_pad: 248057,
};

/// Default Ling-3.2 (Bailing V3 VL) vision control token IDs.
pub const BAILING_VISION_CONTROL_IDS: VisionControlIds = VisionControlIds {
    vision_start: 157158,
    vision_end: 157159,
    image_pad: 157157,
    video_start: 157160,
    video_end: 157161,
    video_pad: 156909,
};

/// Returns the default vision control token IDs for dialects that support native vision.
const DEEPSEEK41_VISION_CONTROL_IDS: VisionControlIds = VisionControlIds {
    vision_start: 129_264,
    vision_end: 129_264,
    image_pad: 129_264,
    video_start: 129_264,
    video_end: 129_264,
    video_pad: 129_264,
};

pub fn default_vision_control_ids(kind: DialectKind) -> Option<VisionControlIds> {
    match kind {
        DialectKind::Qwen4 | DialectKind::Qwen38 => Some(QWEN_VISION_CONTROL_IDS),
        DialectKind::Bailing => Some(BAILING_VISION_CONTROL_IDS),
        DialectKind::DeepSeek41 => Some(DEEPSEEK41_VISION_CONTROL_IDS),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inkling2ControlIds {
    pub text: u32,
    pub tool_text: u32,
    pub tool_error: u32,
    pub xml: u32,
    pub eos: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<u32>,
}

impl ControlIds {
    /// Resolve every control token through the tokenizer's special-token table.
    pub fn resolve(
        kind: DialectKind,
        lookup: impl Fn(&str) -> Option<u32>,
        stop: &[u32],
    ) -> Result<Self, DialectError> {
        let need = |token: &str| lookup(token).ok_or_else(|| error(format!("tokenizer lacks control token {token}")));
        let (think_open, think_close, tool_open, tool_close) = match kind {
            DialectKind::Ernie55 => {
                use crate::ernie55_chat::Control::*;
                for control in crate::ernie55_chat::Control::ALL {
                    if need(control.spelling())? != control as u32 {
                        return Err(error(format!("wrong ID for {}", control.spelling())));
                    }
                }
                (ThinkOpen as u32, ThinkClose as u32, CallOpen as u32, CallClose as u32)
            }
            DialectKind::DeepSeek41 => (need("<think>")?, need("</think>")?, u32::MAX, u32::MAX),
            DialectKind::Inkling2 => {
                let end = need("<|end_message|>")?;
                (need("<|content_thinking|>")?, end, need("<|content_invoke_tool_json|>")?, end)
            }
            DialectKind::Bailing => (
                lookup("<think>").unwrap_or(u32::MAX),
                lookup("</think>").unwrap_or(u32::MAX),
                lookup("<tool_call>").unwrap_or(u32::MAX),
                lookup("</tool_call>").unwrap_or(u32::MAX),
            ),
            DialectKind::Mistral5 => (
                need("[THINK]")?,
                need("[/THINK]")?,
                need("[TOOL_CALLS]")?,
                u32::MAX,
            ),
            _ => (
                need("<think>")?,
                need("</think>")?,
                need("<tool_call>")?,
                need("</tool_call>")?,
            ),
        };
        let mut stop_vec = stop.to_vec();
        if kind == DialectKind::Bailing && stop_vec.is_empty()
            && let Some(role_end) = lookup("<|role_end|>")
        {
            stop_vec.push(role_end);
        }
        let mut ids = Self {
            think_open,
            think_close,
            tool_open,
            tool_close,
            arg_key_open: None,
            arg_key_close: None,
            arg_value_open: None,
            arg_value_close: None,
            turn_start: None,
            turn_end: None,
            role_system: None,
            role_user: None,
            role_assistant: None,
            role_observation: None,
            prompt_prefix: Vec::new(),
            stop: stop_vec,
            inkling2: None,
            vision: None,
            deepseek41: None,
            mistral5: None,
        };
        match kind {
            DialectKind::Qwen4 | DialectKind::Qwen38 => {
                ids.turn_start = Some(need("<|im_start|>")?);
                ids.turn_end = Some(need("<|im_end|>")?);
                let d = QWEN_VISION_CONTROL_IDS;
                ids.vision = Some(VisionControlIds {
                    vision_start: lookup("<|vision_start|>").unwrap_or(d.vision_start),
                    vision_end: lookup("<|vision_end|>").unwrap_or(d.vision_end),
                    image_pad: lookup("<|image_pad|>").unwrap_or(d.image_pad),
                    video_start: lookup("<|vision_start|>").unwrap_or(d.video_start),
                    video_end: lookup("<|vision_end|>").unwrap_or(d.video_end),
                    video_pad: lookup("<|video_pad|>").unwrap_or(d.video_pad),
                });
            }
            DialectKind::Glm53 => {
                ids.arg_key_open = Some(need("<arg_key>")?);
                ids.arg_key_close = Some(need("</arg_key>")?);
                ids.arg_value_open = Some(need("<arg_value>")?);
                ids.arg_value_close = Some(need("</arg_value>")?);
                ids.role_system = Some(need("<|system|>")?);
                ids.role_user = Some(need("<|user|>")?);
                ids.role_assistant = Some(need("<|assistant|>")?);
                ids.role_observation = Some(need("<|observation|>")?);
                ids.prompt_prefix = vec![need("[gMASK]")?, need("<sop>")?];
            }
            DialectKind::DeepSeek41 => {
                ids.role_system = Some(need("<｜System｜>")?);
                ids.role_user = Some(need("<｜User｜>")?);
                ids.role_assistant = Some(need("<｜Assistant｜>")?);
                ids.turn_end = Some(
                    lookup("<｜end▁of▁sentence｜>")
                        .or_else(|| stop.first().copied())
                        .ok_or_else(|| error("tokenizer lacks control token <｜end▁of▁sentence｜>"))?,
                );
                ids.prompt_prefix = vec![need("<｜begin▁of▁sentence｜>")?];
                ids.deepseek41 = Some(DeepSeek41ControlIds {
                    dsml: lookup("｜DSML｜"),
                    grounding: DEEPSEEK41_GROUNDING_TOKENS.map(&lookup),
                });
            }
            DialectKind::Bailing => {
                ids.arg_key_open = lookup("<arg_key>");
                ids.arg_key_close = lookup("</arg_key>");
                ids.arg_value_open = lookup("<arg_value>");
                ids.arg_value_close = lookup("</arg_value>");
                ids.turn_end = lookup("<|role_end|>").or_else(|| ids.stop.first().copied());
                let d = BAILING_VISION_CONTROL_IDS;
                ids.vision = Some(VisionControlIds {
                    vision_start: lookup("<|vision_start|>").unwrap_or(d.vision_start),
                    vision_end: lookup("<|vision_end|>").unwrap_or(d.vision_end),
                    image_pad: lookup("<|image_pad|>").unwrap_or(d.image_pad),
                    video_start: lookup("<|video_start|>").unwrap_or(d.video_start),
                    video_end: lookup("<|video_end|>").unwrap_or(d.video_end),
                    video_pad: lookup("<|video_pad|>").unwrap_or(d.video_pad),
                });
            }
            DialectKind::Ernie55 => {
                use crate::ernie55_chat::{Control, STOP_IDS};
                ids.turn_start = Some(Control::Start as u32);
                ids.turn_end = Some(Control::End as u32);
                ids.prompt_prefix.push(Control::Mask as u32);
                if !ids.stop.iter().copied().eq(STOP_IDS) {
                    return Err(error("ERNIE 5.5 requires its mask and end-of-message stop IDs"));
                }
            }
            DialectKind::Inkling2 => {
                let eos = need("<|content_model_end_sampling|>")?;
                if eos != crate::inkling2_loader::EOS_TOKEN_ID {
                    return Err(error("unexpected Inkling 2 EOS token ID"));
                }
                let image = lookup("<|content_image|>");
                let image_pad = lookup("<|unused_200054|>").unwrap_or(200054);
                ids.inkling2 = Some(Inkling2ControlIds {
                    text: need("<|content_text|>")?,
                    tool_text: need("<|content_invoke_tool_text|>")?,
                    tool_error: need("<|content_tool_error|>")?,
                    xml: need("<|content_xml|>")?,
                    eos,
                    image,
                });
                ids.role_system = Some(need("<|message_system|>")?);
                ids.role_user = Some(need("<|message_user|>")?);
                ids.role_assistant = Some(need("<|message_model|>")?);
                ids.role_observation = Some(need("<|message_tool|>")?);
                ids.turn_end = Some(ids.think_close);
                if let Some(content_image) = image {
                    let end_message = ids.turn_end.unwrap();
                    ids.vision = Some(VisionControlIds {
                        vision_start: content_image,
                        vision_end: end_message,
                        image_pad,
                        video_start: content_image,
                        video_end: end_message,
                        video_pad: image_pad,
                    });
                }
                ids.prompt_prefix = vec![need("<|begin_of_text|>")?];
                if !ids.stop.contains(&eos) {
                    ids.stop.push(eos);
                }
            }
            DialectKind::Mistral5 => {
                let bos = need("<s>")?;
                let eos = need("</s>")?;
                ids.mistral5 = Some(Mistral5ControlIds {
                    bos,
                    eos,
                    inst_open: need("[INST]")?,
                    inst_close: need("[/INST]")?,
                    tools_open: need("[AVAILABLE_TOOLS]")?,
                    tools_close: need("[/AVAILABLE_TOOLS]")?,
                    tool_results_open: need("[TOOL_RESULTS]")?,
                    tool_results_close: need("[/TOOL_RESULTS]")?,
                    tool_args: need("[ARGS]")?,
                    tool_call_id: lookup("[CALL_ID]"),
                    system_open: need("[SYSTEM_PROMPT]")?,
                    system_close: need("[/SYSTEM_PROMPT]")?,
                    model_settings_open: need("[MODEL_SETTINGS]")?,
                    model_settings_close: need("[/MODEL_SETTINGS]")?,
                });
                ids.turn_end = Some(eos);
                ids.prompt_prefix = vec![bos];
                if !ids.stop.contains(&eos) {
                    ids.stop.push(eos);
                }
            }
        }
        if ids.stop.is_empty() {
            return Err(error("a dialect needs at least one stop token"));
        }
        Ok(ids)
    }

    /// Whether `id` is any structural control token of this dialect.
    pub fn is_control(&self, id: u32) -> bool {
        (self.think_open != u32::MAX && id == self.think_open)
            || (self.think_close != u32::MAX && id == self.think_close)
            || (self.tool_open != u32::MAX && id == self.tool_open)
            || (self.tool_close != u32::MAX && id == self.tool_close)
            || [
                self.arg_key_open, self.arg_key_close, self.arg_value_open, self.arg_value_close,
                self.turn_start, self.turn_end, self.role_system, self.role_user,
                self.role_assistant, self.role_observation,
            ]
            .contains(&Some(id))
            || self.stop.contains(&id)
            || self.inkling2.as_ref().is_some_and(|extra| {
                [extra.text, extra.tool_text, extra.tool_error, extra.xml, extra.eos].contains(&id)
                    || self.prompt_prefix.contains(&id)
            })
            || self.mistral5.as_ref().is_some_and(|m5| {
                [
                    m5.bos,
                    m5.eos,
                    m5.inst_open,
                    m5.inst_close,
                    m5.tools_open,
                    m5.tools_close,
                    m5.tool_results_open,
                    m5.tool_results_close,
                    m5.tool_args,
                    m5.system_open,
                    m5.system_close,
                    m5.model_settings_open,
                    m5.model_settings_close,
                ]
                .contains(&id)
                    || m5.tool_call_id == Some(id)
            })
    }
}

/// Text encoder used for rendered (non-replayed) pieces.
///
/// `encode_text` must encode control-token spellings inside `text` as ordinary text: the
/// renderer inserts every structural control token as an ID itself.
pub trait Codec {
    fn encode_text(&self, text: &str) -> Vec<u32>;
    fn try_encode_text(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.encode_text(text))
    }
    fn decode(&self, ids: &[u32]) -> String;
}

// ---------------------------------------------------------------------------------------
// Canonical JSON and hashing.

/// Compact JSON with object keys sorted (by UTF-8 bytes) at every depth.
pub fn canonical_json(value: &Value) -> String {
    let mut out = String::new();
    write_json(&mut out, value, JsonStyle::Canonical);
    out
}

/// `json.dumps(value, ensure_ascii=False)` spelling (`", "` and `": "` separators) with
/// sorted keys: the form templates render for non-string tool arguments and tool schemas.
pub fn template_json(value: &Value) -> String {
    let mut out = String::new();
    write_json(&mut out, value, JsonStyle::Template);
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JsonStyle {
    Canonical,
    Template,
}

fn write_json(out: &mut String, value: &Value, style: JsonStyle) {
    let (comma, colon) = match style {
        JsonStyle::Canonical => (",", ":"),
        JsonStyle::Template => (", ", ": "),
    };
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(comma);
                }
                out.push_str(&Value::String((*key).clone()).to_string());
                out.push_str(colon);
                write_json(out, &map[key.as_str()], style);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(comma);
                }
                write_json(out, item, style);
            }
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// Parse tool arguments and return their canonical form. Arguments must be a JSON object.
pub fn canonical_arguments(arguments_json: &str) -> Result<String, DialectError> {
    let value: Value = serde_json::from_str(arguments_json)
        .map_err(|e| error(format!("tool arguments are not JSON: {e}")))?;
    if !value.is_object() {
        return Err(error("tool arguments must be a JSON object"));
    }
    Ok(canonical_json(&value))
}

pub fn canonical_args_sha256(arguments_json: &str) -> Result<[u8; 32], DialectError> {
    Ok(sha256(canonical_arguments(arguments_json)?.as_bytes()))
}

fn tagged_hash(tag: &str, parts: &[&[u8]]) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(tag.len() + 1 + parts.iter().map(|p| p.len() + 1).sum::<usize>());
    bytes.extend_from_slice(tag.as_bytes());
    for part in parts {
        bytes.push(0);
        bytes.extend_from_slice(part);
    }
    sha256(&bytes)
}

pub fn reasoning_item_hash(text: &str) -> [u8; 32] {
    tagged_hash("reasoning", &[text.trim().as_bytes()])
}

/// Hash of an assistant turn's whole visible text (every content segment of the turn
/// carries the same hash, so the client may return the text as one message).
pub fn content_item_hash(text: &str) -> [u8; 32] {
    tagged_hash("content", &[text.trim().as_bytes()])
}

/// Hash of a tool call: name plus canonical argument digest. The call ID is not rendered
/// into prompts, so it does not take part in structural equality.
pub fn tool_call_item_hash(name: &str, canonical_args_sha256: &[u8; 32]) -> [u8; 32] {
    tagged_hash("tool_call", &[name.as_bytes(), canonical_args_sha256])
}

pub fn end_item_hash() -> [u8; 32] {
    tagged_hash("end", &[])
}

pub use crate::sha256::sha256_bytes as sha256;

// ---------------------------------------------------------------------------------------
// History model.

/// A function tool as declared by the request (`{"type":"function","name",...}` or the Chat
/// `{"type":"function","function":{...}}` form; both normalize to the same value).
#[derive(Clone, Debug, PartialEq)]
pub struct ToolDef {
    pub name: String,
    /// Canonical tool object (`name`, optional `description`, `parameters`).
    pub canonical: Value,
}

impl ToolDef {
    pub fn from_value(tool: &Value) -> Result<Self, DialectError> {
        let function = tool.get("function").unwrap_or(tool);
        let name = function.get("name").and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| error("a tool needs a non-empty name"))?;
        let mut object = Map::new();
        object.insert("name".into(), Value::String(name.into()));
        if let Some(description) = function.get("description") {
            object.insert("description".into(), description.clone());
        }
        object.insert(
            "parameters".into(),
            function.get("parameters").cloned().unwrap_or_else(|| serde_json::json!({"type":"object","properties":{}})),
        );
        // Round-trip through the canonical string so every nested map is sorted the same.
        let canonical = serde_json::from_str(&canonical_json(&Value::Object(object)))
            .map_err(|e| error(e.to_string()))?;
        Ok(Self { name: name.into(), canonical })
    }

    /// JSON Schema of the named parameter, if declared.
    pub fn parameter_schema(&self, key: &str) -> Option<&Value> {
        let root = self.canonical.get("parameters")?;
        let object = crate::grammar::resolve_schema_alias(root, root).ok()?;
        let property = object.get("properties")?.get(key)?;
        crate::grammar::resolve_schema_alias(root, property).ok()
    }
}

/// Canonicalize a request's tool list. Tool order is kept (it is part of the prompt);
/// key order inside every tool is not.
pub fn canonical_tools(tools: &[Value]) -> Result<Vec<ToolDef>, DialectError> {
    let defs: Vec<ToolDef> = tools.iter().map(ToolDef::from_value).collect::<Result<_, _>>()?;
    for (i, def) in defs.iter().enumerate() {
        if defs[..i].iter().any(|earlier| earlier.name == def.name) {
            return Err(error(format!("duplicate tool name {}", def.name)));
        }
    }
    Ok(defs)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallItem {
    pub call_id: String,
    pub name: String,
    pub arguments_json: String,
}

/// One assistant turn as the client returns it, plus the segments this server recorded
/// when it generated the turn (empty when the turn came from elsewhere).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AssistantTurn {
    pub reasoning: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ToolCallItem>,
    pub replay: Vec<ReplaySeg>,
}

/// Formats per-pair midpoint timestamps matching Qwen3-VL / Qwen4 `processing_qwen4.py`.
/// Odd frame counts duplicate the final frame index to complete the last temporal pair.
pub fn video_pair_timestamps(frame_count: usize, fps: f64) -> Vec<String> {
    let pairs = frame_count.div_ceil(2);
    let mut out = Vec::with_capacity(pairs);
    for k in 0..pairs {
        let i0 = 2 * k;
        let i1 = (2 * k + 1).min(frame_count - 1);
        let t = (i0 as f64 + i1 as f64) / (2.0 * fps);
        out.push(format!("<{t:.1} seconds>"));
    }
    out
}

/// Structured ordered content part inside a user message or tool response.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContentPart {
    Text(String),
    Image { index: usize, rows: usize },
    Video { index: usize, pair_rows: usize, timestamps: Vec<String> },
}

/// Token offset, embedding row slice, and row count of one rendered vision placeholder span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaPlacement {
    pub image_index: usize,
    pub offset: usize,
    pub first_row: usize,
    pub rows: usize,
}

/// Returns true when `text` contains a literal vision control marker string for `kind`.
pub fn contains_literal_vision_marker_for_dialect(kind: DialectKind, text: &str) -> bool {
    if kind == DialectKind::DeepSeek41 {
        return text.contains("<｜deepseek_image｜>");
    }
    if kind == DialectKind::Inkling2 {
        const INKLING2_MARKERS: [&str; 3] = [
            "<|unused_200054|>",
            "<|content_image|>",
            "<|end_message|>",
        ];
        return INKLING2_MARKERS.iter().any(|m| text.contains(m));
    }
    const COMMON: [&str; 4] = [
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ];
    if COMMON.iter().any(|m| text.contains(m)) {
        return true;
    }
    if kind == DialectKind::Bailing {
        const BAILING_EXTRA: [&str; 2] = ["<|video_start|>", "<|video_end|>"];
        return BAILING_EXTRA.iter().any(|m| text.contains(m));
    }
    false
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HistoryItem {
    System(String),
    User(String),
    UserParts(Vec<ContentPart>),
    Assistant(AssistantTurn),
    ToolResult { call_id: String, output: String },
    ToolResultParts { call_id: String, parts: Vec<ContentPart> },
    ToolError { call_id: String, output: String },
}

/// What happens to reasoning of turns before the last real user query.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryReasoning {
    /// Keep every recorded reasoning segment (template default for all four families).
    #[default]
    Preserve,
    /// Qwen `preserve_thinking=false` / GLM `clear_thinking=true`.
    ClearBeforeLastUser,
}

#[derive(Clone, Debug, Default)]
pub struct RenderOptions {
    pub tools: Vec<ToolDef>,
    pub history_reasoning: HistoryReasoning,
    /// Open a think block in the generation prefix.
    pub thinking: bool,
}

/// Rendered prompt and its provenance.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PromptPlan {
    pub ids: Vec<u32>,
    /// Tokens spliced from recorded generation segments.
    pub replayed_tokens: usize,
    /// Turns that replayed verbatim / were re-rendered.
    pub replayed_turns: usize,
    pub rendered_turns: usize,
    /// Index where the generation prefix (turn-start anchor) begins.
    pub turn_start: usize,
    /// The generation prefix leaves the model inside an open think block.
    pub starts_in_reasoning: bool,
    /// Prompt tokens from the opening think marker, kept for replay.
    pub reasoning_prefix: Vec<u32>,
    /// Retention applied to each assistant turn, in order.
    pub retention: Vec<ThinkingRetention>,
    /// Ordered image placeholder spans emitted into `ids`.
    pub media: Vec<MediaPlacement>,
}

/// Token builder: text is buffered and encoded only at control-token or replay seams, so
/// the encoder sees exactly the text runs between dedicated IDs.
struct Pieces<'a> {
    codec: &'a dyn Codec,
    ids: Vec<u32>,
    text: String,
    replayed: usize,
}

impl<'a> Pieces<'a> {
    fn new(codec: &'a dyn Codec) -> Self {
        Self { codec, ids: Vec::new(), text: String::new(), replayed: 0 }
    }

    fn flush(&mut self) {
        if !self.text.is_empty() {
            let text = std::mem::take(&mut self.text);
            self.ids.extend(self.codec.encode_text(&text));
        }
    }

    fn ctrl(&mut self, id: u32) {
        self.flush();
        self.ids.push(id);
    }

    fn text(&mut self, text: &str) {
        self.text.push_str(text);
    }

    fn replay(&mut self, ids: &[u32]) {
        self.flush();
        self.ids.extend_from_slice(ids);
        self.replayed += ids.len();
    }

    fn len(&mut self) -> usize {
        self.flush();
        self.ids.len()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dialect {
    pub kind: DialectKind,
    pub ids: ControlIds,
}

impl Dialect {
    pub fn new(kind: DialectKind, ids: ControlIds) -> Result<Self, DialectError> {
        match kind {
            DialectKind::Glm53 => {
                if ids.arg_key_open.is_none() || ids.arg_value_open.is_none() || ids.role_assistant.is_none() {
                    return Err(error("GLM dialect needs arg_key/arg_value and role control tokens"));
                }
            }
            DialectKind::Qwen4 | DialectKind::Qwen38 => {
                if ids.turn_start.is_none() || ids.turn_end.is_none() {
                    return Err(error("Qwen dialects need <|im_start|> and <|im_end|>"));
                }
            }
            DialectKind::DeepSeek41 => {
                if ids.role_system.is_none()
                    || ids.role_user.is_none()
                    || ids.role_assistant.is_none()
                    || ids.turn_end.is_none()
                    || ids.prompt_prefix.is_empty()
                {
                    return Err(error("DeepSeek41 dialect needs BOS, role, and turn-end control tokens"));
                }
            }
            DialectKind::Ernie55 => {
                if !ids.stop.iter().copied().eq(crate::ernie55_chat::STOP_IDS) {
                    return Err(error("ERNIE 5.5 requires its mask and end-of-message stop IDs"));
                }
            }
            DialectKind::Bailing => {
                if ids.stop.is_empty() {
                    return Err(error("Bailing dialect needs at least one stop token"));
                }
            }
            DialectKind::Inkling2 => {
                if ids.inkling2.is_none() || ids.role_system.is_none() || ids.role_user.is_none()
                    || ids.role_assistant.is_none() || ids.role_observation.is_none()
                    || ids.turn_end.is_none() || ids.prompt_prefix.is_empty() {
                    return Err(error("Inkling 2 dialect needs BOS, role, and content control tokens"));
                }
            }
            DialectKind::Mistral5 => {
                if ids.mistral5.is_none() || ids.prompt_prefix.is_empty() || ids.stop.is_empty() {
                    return Err(error("Mistral 5 dialect needs Tekken v15 control tokens"));
                }
            }
        }
        Ok(Self { kind, ids })
    }

    /// Match a think opener in a prompt rendered by an external template.
    pub fn literal_reasoning_prefix(&self, tokens: &[u32], codec: &dyn Codec) -> Vec<u32> {
        if self.kind != DialectKind::Bailing || self.ids.think_open != u32::MAX {
            return Vec::new();
        }
        let open = codec.encode_text("<think>");
        let close = codec.encode_text("</think>");
        let last = |marker: &[u32]| (!marker.is_empty())
            .then(|| tokens.windows(marker.len()).rposition(|part| part == marker)).flatten();
        let Some(start) = last(&open) else { return Vec::new() };
        if last(&close).is_some_and(|end| end >= start)
            || !codec.decode(&tokens[start + open.len()..]).trim().is_empty()
        {
            return Vec::new();
        }
        tokens[start..].to_vec()
    }

    pub fn literal_stop_strings(&self) -> &'static [&'static str] {
        self.kind.literal_stop_strings()
    }

    /// Map a DeepSeek-V4.1 `1017` `reasoning_effort` string (`none`/`minimal`/`low`/`medium`/
    /// `high`/`xhigh`/`max` or integer `1..=100`) to its numeric reasoning budget.
    pub fn effort_budget(effort: &str) -> Result<u8, DialectError> {
        match effort {
            "none" | "medium" | "high" | "xhigh" => Ok(75),
            "minimal" | "low" => Ok(50),
            "max" => Ok(100),
            other => match other.parse::<u8>() {
                Ok(n) if (1..=100).contains(&n) => Ok(n),
                _ => Err(error(format!("invalid reasoning_effort: {other}"))),
            },
        }
    }

    /// Reasoning retention of an assistant turn.
    pub fn retention(&self, policy: HistoryReasoning, after_last_user: bool) -> ThinkingRetention {
        match (policy, after_last_user) {
            (_, true) | (HistoryReasoning::Preserve, _) => ThinkingRetention::Keep,
            (HistoryReasoning::ClearBeforeLastUser, false) => match self.kind {
                DialectKind::Glm53 | DialectKind::Bailing | DialectKind::Ernie55 => ThinkingRetention::EmptyPair,
                DialectKind::Qwen4
                | DialectKind::Qwen38
                | DialectKind::DeepSeek41
                | DialectKind::Inkling2
                | DialectKind::Mistral5 => ThinkingRetention::Drop,
            },
        }
    }

    /// Tool declaration block (system prompt text plus control IDs where the official
    /// template spells a control token).
    fn tools_block(&self, out: &mut Pieces<'_>, tools: &[ToolDef]) {
        match self.kind {
            DialectKind::Qwen4 | DialectKind::Qwen38 => {
                out.text("# Tools\n\nYou have access to the following functions:\n\n<tools>");
                for tool in tools {
                    out.text("\n");
                    out.text(&template_json(&serde_json::json!({"type":"function","function":tool.canonical})));
                }
                out.text("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n");
                out.ctrl(self.ids.tool_open);
                out.text("\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n");
                out.ctrl(self.ids.tool_close);
                out.text("\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within ");
                out.ctrl(self.ids.tool_open);
                out.ctrl(self.ids.tool_close);
                out.text(" XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
            }
            DialectKind::Glm53 => {
                out.text("\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
                for tool in tools {
                    out.text("\n");
                    out.text(&template_json(&tool.canonical));
                }
                out.text("\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n");
                out.ctrl(self.ids.tool_open);
                out.text("{function-name}");
                out.ctrl(self.ids.arg_key_open.expect("GLM ids"));
                out.text("{arg-key-1}");
                out.ctrl(self.ids.arg_key_close.expect("GLM ids"));
                out.ctrl(self.ids.arg_value_open.expect("GLM ids"));
                out.text("{arg-value-1}");
                out.ctrl(self.ids.arg_value_close.expect("GLM ids"));
                out.text("...");
                out.ctrl(self.ids.tool_close);
            }
            DialectKind::DeepSeek41 => {
                self.ds41_template(out, DEEPSEEK41_TOOLS_HEAD);
                for (i, tool) in tools.iter().enumerate() {
                    if i > 0 {
                        out.text("\n");
                    }
                    out.text(&template_json(&tool.canonical));
                }
                out.text("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
            }
            DialectKind::Bailing => {
                out.text("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
                for tool in tools {
                    out.text("\n");
                    out.text(&template_json(&serde_json::json!({"type":"function","function":tool.canonical})));
                }
                out.text("\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\nIf you need to use a function, for each function call, output the function name and arguments within the following XML format:\n");
                Self::ctrl_or_text(out, Some(self.ids.tool_open), "<tool_call>");
                out.text("{function-name}\n");
                Self::ctrl_or_text(out, self.ids.arg_key_open, "<arg_key>");
                out.text("{arg-key-1}");
                Self::ctrl_or_text(out, self.ids.arg_key_close, "</arg_key>");
                out.text("\n");
                Self::ctrl_or_text(out, self.ids.arg_value_open, "<arg_value>");
                out.text("{arg-value-1}");
                Self::ctrl_or_text(out, self.ids.arg_value_close, "</arg_value>");
                out.text("\n");
                Self::ctrl_or_text(out, self.ids.arg_key_open, "<arg_key>");
                out.text("{arg-key-2}");
                Self::ctrl_or_text(out, self.ids.arg_key_close, "</arg_key>");
                out.text("\n");
                Self::ctrl_or_text(out, self.ids.arg_value_open, "<arg_value>");
                out.text("{arg-value-2}");
                Self::ctrl_or_text(out, self.ids.arg_value_close, "</arg_value>");
                out.text("\n...\n");
                Self::ctrl_or_text(out, Some(self.ids.tool_close), "</tool_call>");
                out.text("\n");
            }
            DialectKind::Ernie55 => unreachable!("ERNIE 5.5 takes typed chat messages"),
            DialectKind::Mistral5 => unreachable!("Mistral 5 renders tools before the first user turn"),
            DialectKind::Inkling2 => {
                self.role(out, "system");
                out.text("tool_declare");
                out.ctrl(self.inkling2_ids().xml);
                let specs = tools.iter().map(|tool| serde_json::json!({
                    "description": tool.canonical["description"].as_str().unwrap_or(""),
                    "name": tool.name,
                    "parameters": tool.canonical["parameters"].as_object().cloned().unwrap_or_default(),
                    "type": "function",
                })).collect();
                out.text(&canonical_json(&Value::Array(specs)));
                self.end_turn(out);
            }
        }
    }

    pub(crate) fn inkling2_ids(&self) -> &Inkling2ControlIds {
        self.ids.inkling2.as_ref().expect("Inkling 2 control tokens")
    }

    pub(crate) fn mistral5_ids(&self) -> &Mistral5ControlIds {
        self.ids.mistral5.as_ref().expect("Mistral 5 control tokens")
    }

    fn ctrl_or_text(out: &mut Pieces<'_>, id: Option<u32>, fallback: &str) {
        match id {
            Some(tok) if tok != u32::MAX => out.ctrl(tok),
            _ => out.text(fallback),
        }
    }

    /// Render template text whose `｜DSML｜`, `<think>` and `</think>` spellings are control
    /// tokens in the official encoder.
    fn ds41_template(&self, out: &mut Pieces<'_>, text: &str) {
        let dsml = self.ids.deepseek41.and_then(|ids| ids.dsml);
        let mut rest = text;
        while !rest.is_empty() {
            let next = [("｜DSML｜", dsml), ("<think>", Some(self.ids.think_open)), ("</think>", Some(self.ids.think_close))]
                .into_iter()
                .filter_map(|(spelling, id)| rest.find(spelling).map(|at| (at, spelling, id)))
                .min_by_key(|&(at, _, _)| at);
            let Some((at, spelling, id)) = next else {
                out.text(rest);
                break;
            };
            out.text(&rest[..at]);
            Self::ctrl_or_text(out, id, spelling);
            rest = &rest[at + spelling.len()..];
        }
    }

    /// Assistant text: grounding markers it may generate keep their IDs, everything else is text.
    fn ds41_assistant_text(&self, out: &mut Pieces<'_>, text: &str) {
        let Some(ids) = self.ids.deepseek41 else {
            out.text(text);
            return;
        };
        split_deepseek41_grounding(text, |piece, marker| match marker {
            Some(index) => Self::ctrl_or_text(out, ids.grounding[index], piece),
            None => out.text(piece),
        });
    }

    fn dsml_invoke(&self, out: &mut Pieces<'_>, call: &ToolCallItem) -> Result<(), DialectError> {
        let value: Value = serde_json::from_str(&call.arguments_json)
            .map_err(|e| error(format!("tool call {} arguments: {e}", call.call_id)))?;
        let args = value.as_object().ok_or_else(|| error("tool arguments must be a JSON object"))?;
        let mut keys: Vec<&String> = args.keys().collect();
        keys.sort();
        self.ds41_template(out, "<｜DSML｜ invoke name=\"");
        out.text(&call.name);
        out.text("\">\n");
        for (i, key) in keys.iter().enumerate() {
            if i > 0 {
                out.text("\n");
            }
            let arg = &args[key.as_str()];
            let (is_str, rendered) = match arg {
                Value::String(text) => ("true", text.clone()),
                other => ("false", template_json(other)),
            };
            self.ds41_template(out, "<｜DSML｜ parameter name=\"");
            self.ds41_assistant_text(out, key);
            out.text(&format!("\" string=\"{is_str}\">"));
            self.ds41_assistant_text(out, &rendered);
            self.ds41_template(out, "</｜DSML｜ parameter>");
        }
        self.ds41_template(out, "\n</｜DSML｜ invoke>");
        Ok(())
    }

    /// Render one tool call in its canonical wire form (control IDs plus text).
    fn tool_call(&self, out: &mut Pieces<'_>, call: &ToolCallItem) -> Result<(), DialectError> {
        if self.kind == DialectKind::Ernie55 {
            out.ctrl(self.ids.tool_open);
            crate::ernie55_chat::render_invocation(call, |text| out.text(text)).map_err(error)?;
            out.ctrl(self.ids.tool_close);
            return Ok(());
        }
        if self.kind == DialectKind::Mistral5 {
            let m5 = self.mistral5_ids();
            let args = canonical_arguments(&call.arguments_json)?;
            out.ctrl(self.ids.tool_open);
            out.text(&call.name);
            out.ctrl(m5.tool_args);
            out.text(&args);
            return Ok(());
        }
        if self.kind == DialectKind::DeepSeek41 {
            self.ds41_template(out, "<｜DSML｜ calls>\n");
            self.dsml_invoke(out, call)?;
            self.ds41_template(out, "\n</｜DSML｜ calls>");
            return Ok(());
        }
        let value: Value = serde_json::from_str(&call.arguments_json)
            .map_err(|e| error(format!("tool call {} arguments: {e}", call.call_id)))?;
        let args = value.as_object().ok_or_else(|| error("tool arguments must be a JSON object"))?;
        if self.kind == DialectKind::Inkling2 {
            self.role(out, "assistant");
            out.text(&call.name);
            out.ctrl(self.ids.tool_open);
            out.text(&inkling2_call_head(&call.name));
            out.text(&canonical_json(&value));
            out.text("}");
            self.end_turn(out);
            return Ok(());
        }
        let mut keys: Vec<&String> = args.keys().collect();
        keys.sort();
        let render = |value: &Value| match value {
            Value::String(text) => text.clone(),
            other => template_json(other),
        };
        if self.kind == DialectKind::Bailing {
            Self::ctrl_or_text(out, Some(self.ids.tool_open), "<tool_call>");
            out.text(&call.name);
            for key in keys {
                out.text("\n");
                Self::ctrl_or_text(out, self.ids.arg_key_open, "<arg_key>");
                out.text(key);
                Self::ctrl_or_text(out, self.ids.arg_key_close, "</arg_key>");
                out.text("\n");
                Self::ctrl_or_text(out, self.ids.arg_value_open, "<arg_value>");
                out.text(&render(&args[key.as_str()]));
                Self::ctrl_or_text(out, self.ids.arg_value_close, "</arg_value>");
            }
            out.text("\n");
            Self::ctrl_or_text(out, Some(self.ids.tool_close), "</tool_call>");
            return Ok(());
        }
        out.ctrl(self.ids.tool_open);
        match self.kind {
            DialectKind::Qwen4 | DialectKind::Qwen38 => {
                out.text(&format!("\n<function={}>\n", call.name));
                for key in keys {
                    out.text(&format!("<parameter={key}>\n{}\n</parameter>\n", render(&args[key.as_str()])));
                }
                out.text("</function>\n");
            }
            DialectKind::Glm53 => {
                out.text(&call.name);
                for key in keys {
                    out.ctrl(self.ids.arg_key_open.expect("GLM ids"));
                    out.text(key);
                    out.ctrl(self.ids.arg_key_close.expect("GLM ids"));
                    out.ctrl(self.ids.arg_value_open.expect("GLM ids"));
                    out.text(&render(&args[key.as_str()]));
                    out.ctrl(self.ids.arg_value_close.expect("GLM ids"));
                }
            }
            DialectKind::DeepSeek41
            | DialectKind::Bailing
            | DialectKind::Inkling2
            | DialectKind::Ernie55
            | DialectKind::Mistral5 => unreachable!(),
        }
        out.ctrl(self.ids.tool_close);
        Ok(())
    }

    /// Canonical wire IDs of a single tool call (used by tests and the grammar).
    pub fn render_tool_call(&self, codec: &dyn Codec, call: &ToolCallItem) -> Result<Vec<u32>, DialectError> {
        let mut out = Pieces::new(codec);
        self.tool_call(&mut out, call)?;
        out.flush();
        Ok(out.ids)
    }

    fn role(&self, out: &mut Pieces<'_>, role: &str) {
        match self.kind {
            DialectKind::Qwen4 | DialectKind::Qwen38 => {
                out.ctrl(self.ids.turn_start.expect("Qwen ids"));
                out.text(role);
                out.text("\n");
            }
            DialectKind::Glm53 => {
                let id = match role {
                    "system" => self.ids.role_system,
                    "user" => self.ids.role_user,
                    "assistant" => self.ids.role_assistant,
                    _ => self.ids.role_observation,
                };
                out.ctrl(id.expect("GLM ids"));
                if role != "assistant" && role != "observation" {
                    out.text("\n");
                }
            }
            DialectKind::DeepSeek41 => {
                let id = match role {
                    "system" => self.ids.role_system,
                    "user" => self.ids.role_user,
                    _ => self.ids.role_assistant,
                };
                out.ctrl(id.expect("DeepSeek41 ids"));
            }
            DialectKind::Inkling2 => {
                let id = match role {
                    "system" => self.ids.role_system,
                    "user" => self.ids.role_user,
                    "assistant" => self.ids.role_assistant,
                    _ => self.ids.role_observation,
                };
                out.ctrl(id.expect("Inkling 2 role token"));
            }
            DialectKind::Ernie55 => unreachable!("ERNIE 5.5 takes typed chat messages"),
            DialectKind::Mistral5 => unreachable!("Mistral 5 renders explicit turn control tags"),
            DialectKind::Bailing => {
                let tag = match role {
                    "system" => "<role>SYSTEM</role>",
                    "user" => "<role>HUMAN</role>",
                    "assistant" => "<role>ASSISTANT</role>",
                    _ => "<role>OBSERVATION</role>",
                };
                out.text(tag);
            }
        }
    }

    fn end_turn(&self, out: &mut Pieces<'_>) {
        if self.kind == DialectKind::Bailing {
            Self::ctrl_or_text(out, self.ids.turn_end, "<|role_end|>");
            return;
        }
        if let Some(end) = self.ids.turn_end {
            out.ctrl(end);
            if !matches!(self.kind, DialectKind::DeepSeek41 | DialectKind::Inkling2) {
                out.text("\n");
            }
        }
    }

    /// Render the prompt for the next generation from a full history.
    pub fn assemble(
        &self,
        history: &[HistoryItem],
        options: &RenderOptions,
        codec: &dyn Codec,
    ) -> Result<PromptPlan, DialectError> {
        self.assemble_with_effort(history, options, None, codec)
    }

    /// Render the prompt with a dialect-specific `reasoning_effort` value.
    pub fn assemble_with_effort(
        &self,
        history: &[HistoryItem],
        options: &RenderOptions,
        reasoning_effort: Option<&str>,
        codec: &dyn Codec,
    ) -> Result<PromptPlan, DialectError> {
        self.assemble_with_tool_mode(history, options, reasoning_effort, None, codec)
    }

    pub fn assemble_with_tool_mode(
        &self, history: &[HistoryItem], options: &RenderOptions, reasoning_effort: Option<&str>,
        parallel_tool_calls: Option<bool>, codec: &dyn Codec,
    ) -> Result<PromptPlan, DialectError> {
        if self.kind == DialectKind::Ernie55 {
            let rendered = self.render_ernie55(history, options, reasoning_effort, parallel_tool_calls)?;
            use crate::ernie55_chat::Control;
            let ids = rendered.encode_with(|text| codec.try_encode_text(text)).map_err(error)?;
            let starts_in_reasoning = rendered.generation_prefix == [Control::ThinkOpen];
            let reasoning_prefix = if starts_in_reasoning { vec![Control::ThinkOpen as u32] } else { vec![] };
            let turn_start = ids.iter().rposition(|&id| id == Control::Start as u32)
                .expect("ERNIE assistant header");
            return Ok(PromptPlan {
                ids,
                starts_in_reasoning,
                reasoning_prefix,
                turn_start,
                rendered_turns: history.iter().filter(|item| matches!(item, HistoryItem::Assistant(_))).count(),
                ..PromptPlan::default()
            });
        }
        if self.kind == DialectKind::Inkling2 {
            return self.assemble_inkling2(history, options, reasoning_effort, codec);
        }
        if self.kind == DialectKind::Mistral5 {
            return self.assemble_mistral5(history, options, reasoning_effort, None, codec);
        }
        let mut out = Pieces::new(codec);
        let mut plan = PromptPlan::default();
        out.ids.extend_from_slice(&self.ids.prompt_prefix);

        let budget = match reasoning_effort {
            Some(effort) if self.kind == DialectKind::DeepSeek41 => Self::effort_budget(effort)?,
            _ => 75,
        };
        let ds_thinking = options.thinking && reasoning_effort != Some("none");

        // System turn (the first system item, if any) with the tool block.
        let system = history.iter().find_map(|item| match item {
            HistoryItem::System(text) => Some(text.as_str()),
            _ => None,
        });
        match self.kind {
            DialectKind::DeepSeek41 => {
                if ds_thinking || system.is_some() || !options.tools.is_empty() {
                    self.role(&mut out, "system");
                    if ds_thinking {
                        out.text(&format!(
                            "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                        ));
                    }
                    if let Some(system) = system {
                        out.text(system);
                    }
                    if !options.tools.is_empty() {
                        out.text("\n\n");
                        self.tools_block(&mut out, &options.tools);
                    }
                }
            }
            DialectKind::Bailing => {
                self.role(&mut out, "system");
                let has_thinking_inst = system.is_some_and(|s| {
                    s.contains("detailed thinking on") || s.contains("detailed thinking off")
                });
                if let Some(system) = system {
                    out.text(system);
                    if (!options.tools.is_empty() || !has_thinking_inst)
                        && !system.is_empty()
                        && !system.ends_with('\n')
                    {
                        out.text("\n");
                    }
                }
                if !options.tools.is_empty() {
                    self.tools_block(&mut out, &options.tools);
                }
                if !has_thinking_inst {
                    out.text(if options.thinking {
                        "detailed thinking on"
                    } else {
                        "detailed thinking off"
                    });
                }
                self.end_turn(&mut out);
            }
            _ => {
                if system.is_some() || !options.tools.is_empty() {
                    self.role(&mut out, "system");
                    match self.kind {
                        DialectKind::Glm53 => {
                            if !options.tools.is_empty() {
                                self.tools_block(&mut out, &options.tools);
                            }
                            if let Some(system) = system {
                                out.text(system);
                            }
                        }
                        _ => {
                            if let Some(system) = system {
                                out.text(system.trim());
                                if !options.tools.is_empty() {
                                    out.text("\n\n");
                                }
                            }
                            if !options.tools.is_empty() {
                                self.tools_block(&mut out, &options.tools);
                            }
                            self.end_turn(&mut out);
                        }
                    }
                }
            }
        }

        let last_user = history
            .iter()
            .rposition(|item| matches!(item, HistoryItem::User(_) | HistoryItem::UserParts(_)));
        // Call order of the assistant turn that tool results answer, for reordering.
        let history_has_media = history.iter().any(|item| match item {
            HistoryItem::UserParts(parts) | HistoryItem::ToolResultParts { parts, .. } => parts
                .iter()
                .any(|p| matches!(p, ContentPart::Image { .. } | ContentPart::Video { .. })),
            _ => false,
        });
        let mut pending_calls: Vec<String> = Vec::new();
        let mut i = 0;
        while i < history.len() {
            match &history[i] {
                HistoryItem::System(_) => {}
                HistoryItem::User(text) => {
                    if self.kind == DialectKind::DeepSeek41
                        && history_has_media
                        && contains_literal_vision_marker_for_dialect(self.kind, text)
                    {
                        return Err(error(
                            "Literal vision control markers are not allowed in text content",
                        ));
                    }
                    self.role(&mut out, "user");
                    out.text(text);
                    if self.kind != DialectKind::DeepSeek41 {
                        self.end_turn(&mut out);
                    }
                }
                HistoryItem::UserParts(parts) => {
                    self.role(&mut out, "user");
                    self.push_content_parts(&mut out, parts, &mut plan.media, history_has_media)?;
                    if self.kind != DialectKind::DeepSeek41 {
                        self.end_turn(&mut out);
                    }
                }
                HistoryItem::Assistant(turn) => {
                    let after_last_user = last_user.is_none_or(|user| i > user);
                    // The chat-mode template renders no reasoning for any assistant turn.
                    let retention = if self.kind == DialectKind::DeepSeek41 && !ds_thinking {
                        ThinkingRetention::Drop
                    } else {
                        self.retention(options.history_reasoning, after_last_user)
                    };
                    plan.retention.push(retention);
                    if self.assistant(&mut out, turn, retention)? {
                        plan.replayed_turns += 1;
                    } else {
                        plan.rendered_turns += 1;
                    }
                    pending_calls = turn.tool_calls.iter().map(|call| call.call_id.clone()).collect();
                }
                HistoryItem::ToolResult { .. }
                | HistoryItem::ToolResultParts { .. }
                | HistoryItem::ToolError { .. } => {
                    let start = i;
                    while i + 1 < history.len()
                        && matches!(
                            history[i + 1],
                            HistoryItem::ToolResult { .. }
                                | HistoryItem::ToolResultParts { .. }
                                | HistoryItem::ToolError { .. }
                        )
                    {
                        i += 1;
                    }
                    enum ToolBody<'a> {
                        Text(&'a str),
                        Parts(&'a [ContentPart]),
                    }
                    let mut results: Vec<(&str, ToolBody<'_>)> = history[start..=i]
                        .iter()
                        .map(|item| match item {
                            HistoryItem::ToolResult { call_id, output }
                            | HistoryItem::ToolError { call_id, output } => {
                                (call_id.as_str(), ToolBody::Text(output.as_str()))
                            }
                            HistoryItem::ToolResultParts { call_id, parts } => {
                                (call_id.as_str(), ToolBody::Parts(parts.as_slice()))
                            }
                            _ => unreachable!(),
                        })
                        .collect();
                    for (call_id, _) in &results {
                        if !pending_calls.iter().any(|id| id == call_id) {
                            return Err(error(format!("tool result {call_id} answers no preceding call")));
                        }
                    }
                    if self.kind != DialectKind::Qwen38 {
                        results.sort_by_key(|(call_id, _)| pending_calls.iter().position(|id| id == call_id));
                    }
                    let has_parts = results.iter().any(|(_, b)| matches!(b, ToolBody::Parts(_)));
                    if self.kind == DialectKind::DeepSeek41 && history_has_media {
                        for (_, body) in &results {
                            if let ToolBody::Text(s) = body
                                && contains_literal_vision_marker_for_dialect(self.kind, s)
                            {
                                return Err(error(
                                    "Literal vision control markers are not allowed in text content",
                                ));
                            }
                        }
                    }
                    if !has_parts {
                        let text_results: Vec<(&str, &str)> = results
                            .into_iter()
                            .map(|(cid, b)| match b {
                                ToolBody::Text(s) => (cid, s),
                                ToolBody::Parts(_) => unreachable!(),
                            })
                            .collect();
                        self.tool_results(&mut out, &text_results);
                    } else {
                        match self.kind {
                            DialectKind::Qwen4 => {
                                for (_, body) in results {
                                    self.role(&mut out, "tool");
                                    match body {
                                        ToolBody::Text(s) => out.text(s),
                                        ToolBody::Parts(parts) => {
                                            self.push_content_parts(&mut out, parts, &mut plan.media, history_has_media)?;
                                        }
                                    }
                                    out.text("\n");
                                    self.end_turn(&mut out);
                                }
                            }
                            DialectKind::Qwen38 => {
                                self.role(&mut out, "user");
                                for (idx, (_, body)) in results.into_iter().enumerate() {
                                    if idx > 0 {
                                        out.text("\n");
                                    }
                                    out.text("<tool_response>\n");
                                    match body {
                                        ToolBody::Text(s) => out.text(s),
                                        ToolBody::Parts(parts) => {
                                            self.push_content_parts(&mut out, parts, &mut plan.media, history_has_media)?;
                                        }
                                    }
                                    out.text("\n</tool_response>");
                                }
                                self.end_turn(&mut out);
                            }
                            DialectKind::Bailing => {
                                self.role(&mut out, "observation");
                                for (_, body) in results {
                                    out.text("\n<tool_response>\n");
                                    match body {
                                        ToolBody::Text(s) => out.text(s),
                                        ToolBody::Parts(parts) => {
                                            self.push_content_parts(&mut out, parts, &mut plan.media, history_has_media)?;
                                        }
                                    }
                                    out.text("\n</tool_response>");
                                }
                                self.end_turn(&mut out);
                            }
                            DialectKind::DeepSeek41 => {
                                self.role(&mut out, "user");
                                for (idx, (_, body)) in results.into_iter().enumerate() {
                                    if idx > 0 {
                                        out.text("\n\n");
                                    }
                                    out.text("<tool_result>");
                                    match body {
                                        ToolBody::Text(s) => out.text(s),
                                        ToolBody::Parts(parts) => {
                                            self.push_content_parts(&mut out, parts, &mut plan.media, history_has_media)?;
                                        }
                                    }
                                    out.text("</tool_result>");
                                }
                            }
                            _ => {
                                return Err(error(
                                    "Multimodal tool responses are not supported on this checkpoint",
                                ));
                            }
                        }
                    }
                }
            }
            i += 1;
        }

        plan.turn_start = out.len();
        self.role(&mut out, "assistant");
        let mut reasoning_start = None;
        if self.kind == DialectKind::DeepSeek41 {
            if ds_thinking {
                reasoning_start = Some(out.len());
                out.ctrl(self.ids.think_open);
                plan.starts_in_reasoning = true;
            } else {
                out.ctrl(self.ids.think_close);
            }
        } else if self.kind == DialectKind::Bailing {
            out.text("\n");
            if options.thinking {
                reasoning_start = Some(out.len());
            }
            Self::ctrl_or_text(&mut out, Some(self.ids.think_open), "<think>");
            if options.thinking {
                plan.starts_in_reasoning = true;
            } else {
                Self::ctrl_or_text(&mut out, Some(self.ids.think_close), "</think>");
            }
        } else if options.thinking || self.kind == DialectKind::Glm53 {
            reasoning_start = Some(out.len());
            out.ctrl(self.ids.think_open);
            if self.kind == DialectKind::Qwen38 {
                out.text("\n");
            }
            plan.starts_in_reasoning = true;
        }
        out.flush();
        if let Some(start) = reasoning_start {
            plan.reasoning_prefix = out.ids[start..].to_vec();
        }
        plan.replayed_tokens = out.replayed;
        plan.ids = out.ids;
        Ok(plan)
    }

    pub fn render_ernie55(
        &self, history: &[HistoryItem], options: &RenderOptions, effort: Option<&str>, parallel_tool_calls: Option<bool>,
    ) -> Result<crate::ernie55_chat::RenderedChat, DialectError> {
        use crate::ernie55_chat::{RenderOptions, Thinking, render_chat};
        let thinking = match (options.thinking, effort) {
            (false, _) | (_, Some("none")) => Thinking::Off,
            (_, Some("minimal" | "low")) => Thinking::Low,
            (_, Some("medium")) => Thinking::Medium,
            (_, None | Some("high" | "xhigh" | "max")) => Thinking::High,
            (_, Some(effort)) => return Err(error(format!("invalid reasoning_effort: {effort}"))),
        };
        let tools: Vec<_> = options.tools.iter().map(|tool| serde_json::json!({
            "type": "function", "function": tool.canonical,
        })).collect();
        let mut history = history.to_vec();
        if options.history_reasoning == HistoryReasoning::ClearBeforeLastUser
            && let Some(last_user) = history.iter().rposition(|item| matches!(item, HistoryItem::User(_)))
        {
            for item in &mut history[..last_user] {
                if let HistoryItem::Assistant(turn) = item {
                    turn.reasoning = Some(String::new());
                }
            }
        }
        render_chat(&history, &RenderOptions {
            thinking, tools: &tools, parallel_tool_calls, ..Default::default()
        }).map_err(error)
    }

    /// Render a prompt with explicit reasoning effort and optional structured output JSON schema.
    pub fn assemble_with_model_settings(
        &self,
        history: &[HistoryItem],
        options: &RenderOptions,
        reasoning_effort: Option<&str>,
        json_schema: Option<&Value>,
        codec: &dyn Codec,
    ) -> Result<PromptPlan, DialectError> {
        if self.kind == DialectKind::Mistral5 {
            return self.assemble_mistral5(history, options, reasoning_effort, json_schema, codec);
        }
        self.assemble_with_effort(history, options, reasoning_effort, codec)
    }

    fn assemble_mistral5(
        &self,
        history: &[HistoryItem],
        options: &RenderOptions,
        reasoning_effort: Option<&str>,
        json_schema: Option<&Value>,
        codec: &dyn Codec,
    ) -> Result<PromptPlan, DialectError> {
        let m5 = *self.mistral5_ids();
        let effort = match (options.thinking, reasoning_effort.map(str::trim)) {
            (false, None | Some("none" | "off")) => None,
            (false, Some(other)) => {
                return Err(error(format!("invalid reasoning_effort: {other}")));
            }
            (true, None) => Some("high"),
            (true, Some("none" | "off")) => None,
            (true, Some("low" | "high" | "max")) => reasoning_effort.map(str::trim),
            (true, Some(other)) => {
                return Err(error(format!("invalid reasoning_effort: {other}")));
            }
        };

        let mut out = Pieces::new(codec);
        let mut plan = PromptPlan::default();
        out.ctrl(m5.bos);

        let last_user = history
            .iter()
            .rposition(|item| matches!(item, HistoryItem::User(_) | HistoryItem::UserParts(_)));
        let mut first_user_emitted = false;
        let mut pending_calls: Vec<String> = Vec::new();
        let mut i = 0;

        while i < history.len() {
            match &history[i] {
                HistoryItem::System(text) => {
                    out.ctrl(m5.system_open);
                    out.text(text);
                    out.ctrl(m5.system_close);
                }
                HistoryItem::User(text) => {
                    if !first_user_emitted {
                        self.mistral5_first_user_prefix(&mut out, options, effort, json_schema);
                        first_user_emitted = true;
                    }
                    out.ctrl(m5.inst_open);
                    out.text(text);
                    out.ctrl(m5.inst_close);
                }
                HistoryItem::UserParts(parts) => {
                    if !first_user_emitted {
                        self.mistral5_first_user_prefix(&mut out, options, effort, json_schema);
                        first_user_emitted = true;
                    }
                    out.ctrl(m5.inst_open);
                    for part in parts {
                        match part {
                            ContentPart::Text(text) => out.text(text),
                            ContentPart::Image { .. } | ContentPart::Video { .. } => {
                                return Err(error(
                                    "Multimodal inputs are not supported in Mistral 5 text prompts",
                                ));
                            }
                        }
                    }
                    out.ctrl(m5.inst_close);
                }
                HistoryItem::Assistant(turn) => {
                    let after_last_user = last_user.is_none_or(|user| i > user);
                    let retention = self.retention(options.history_reasoning, after_last_user);
                    plan.retention.push(retention);
                    if self.mistral5_assistant(&mut out, turn, retention)? {
                        plan.replayed_turns += 1;
                    } else {
                        plan.rendered_turns += 1;
                    }
                    pending_calls = turn.tool_calls.iter().map(|call| call.call_id.clone()).collect();
                }
                HistoryItem::ToolResult { .. }
                | HistoryItem::ToolResultParts { .. }
                | HistoryItem::ToolError { .. } => {
                    let start = i;
                    while i + 1 < history.len()
                        && matches!(
                            history[i + 1],
                            HistoryItem::ToolResult { .. }
                                | HistoryItem::ToolResultParts { .. }
                                | HistoryItem::ToolError { .. }
                        )
                    {
                        i += 1;
                    }
                    let mut results: Vec<(&str, &str)> = Vec::new();
                    for item in &history[start..=i] {
                        match item {
                            HistoryItem::ToolResult { call_id, output }
                            | HistoryItem::ToolError { call_id, output } => {
                                results.push((call_id.as_str(), output.as_str()));
                            }
                            HistoryItem::ToolResultParts { .. } => {
                                return Err(error(
                                    "Multimodal tool responses are not supported on Mistral 5",
                                ));
                            }
                            _ => unreachable!(),
                        }
                    }
                    for (call_id, _) in &results {
                        if !pending_calls.is_empty() && !pending_calls.iter().any(|id| id == call_id) {
                            return Err(error(format!(
                                "tool result {call_id} answers no preceding call"
                            )));
                        }
                    }
                    if !pending_calls.is_empty() {
                        results.sort_by_key(|(call_id, _)| {
                            pending_calls.iter().position(|id| id == call_id)
                        });
                    }
                    for (_, output) in results {
                        out.ctrl(m5.tool_results_open);
                        out.text(output);
                        out.ctrl(m5.tool_results_close);
                    }
                }
            }
            i += 1;
        }

        plan.turn_start = out.len();
        plan.starts_in_reasoning = false;
        plan.replayed_tokens = out.replayed;
        plan.ids = out.ids;
        Ok(plan)
    }

    fn mistral5_first_user_prefix(
        &self,
        out: &mut Pieces<'_>,
        options: &RenderOptions,
        effort: Option<&str>,
        json_schema: Option<&Value>,
    ) {
        let m5 = *self.mistral5_ids();
        if !options.tools.is_empty() {
            let specs: Vec<Value> = options
                .tools
                .iter()
                .map(|tool| {
                    serde_json::json!({
                        "type": "function",
                        "function": tool.canonical,
                    })
                })
                .collect();
            out.ctrl(m5.tools_open);
            out.text(&template_json(&Value::Array(specs)));
            out.ctrl(m5.tools_close);
        }
        let mut settings = Map::new();
        if let Some(schema) = json_schema {
            settings.insert("json_schema".into(), schema.clone());
        }
        if let Some(effort) = effort {
            settings.insert("reasoning_effort".into(), Value::String(effort.into()));
        }
        if !settings.is_empty() {
            out.ctrl(m5.model_settings_open);
            out.text(&template_json(&Value::Object(settings)));
            out.ctrl(m5.model_settings_close);
        }
    }

    fn mistral5_assistant(
        &self,
        out: &mut Pieces<'_>,
        turn: &AssistantTurn,
        retention: ThinkingRetention,
    ) -> Result<bool, DialectError> {
        let m5 = *self.mistral5_ids();
        let reasoning_seg = turn.replay.iter().find(|seg| seg.kind == ReplaySegKind::Reasoning);
        let reasoning_text = turn.reasoning.as_deref().unwrap_or("");
        let has_reasoning = turn
            .reasoning
            .as_deref()
            .is_some_and(|text| !text.trim().is_empty())
            || reasoning_seg.is_some();

        if retention == ThinkingRetention::Keep && has_reasoning {
            match reasoning_seg {
                Some(seg) if seg.item_hash == reasoning_item_hash(reasoning_text) => {
                    out.replay(&seg.token_ids);
                }
                _ => {
                    out.ctrl(self.ids.think_open);
                    out.text(reasoning_text);
                    out.ctrl(self.ids.think_close);
                }
            }
        }

        if self.replay_matches(turn) {
            let mut ended = false;
            for seg in &turn.replay {
                match &seg.kind {
                    ReplaySegKind::Reasoning => {}
                    ReplaySegKind::Content | ReplaySegKind::ToolCall { .. } => {
                        out.replay(&seg.token_ids);
                    }
                    ReplaySegKind::End => {
                        out.replay(&seg.token_ids);
                        ended = true;
                    }
                }
            }
            if !ended {
                out.ctrl(m5.eos);
            }
            return Ok(true);
        }

        if !turn.content.is_empty() {
            out.text(&turn.content);
        }
        for call in &turn.tool_calls {
            self.tool_call(out, call)?;
        }
        out.ctrl(m5.eos);
        Ok(false)
    }

    fn assemble_inkling2(
        &self,
        history: &[HistoryItem],
        options: &RenderOptions,
        effort: Option<&str>,
        codec: &dyn Codec,
    ) -> Result<PromptPlan, DialectError> {
        let effort = match effort.map(str::trim) {
            None => if options.thinking { "0.9" } else { "0" },
            Some("high") => "0.9",
            Some("none" | "off") => "0",
            Some("minimal") => "0.1",
            Some("low") => "0.2",
            Some("medium") => "0.7",
            Some("xhigh" | "max") => "0.99",
            Some(other) => return Err(error(format!("invalid reasoning_effort: {other}"))),
        };
        let mut out = Pieces::new(codec);
        out.ids.extend_from_slice(&self.ids.prompt_prefix);
        if !options.tools.is_empty() {
            self.tools_block(&mut out, &options.tools);
        }
        let mut plan = PromptPlan::default();
        let text = self.inkling2_ids().text;
        let last_user = history
            .iter()
            .rposition(|item| matches!(item, HistoryItem::User(_) | HistoryItem::UserParts(_)));
        let effort_index = history.iter().position(|item| !matches!(item, HistoryItem::System(_)))
            .unwrap_or(history.len());
        let effort_message = format!("Thinking effort level: {effort}");
        let mut names = std::collections::HashMap::new();
        for (i, item) in history.iter().enumerate() {
            if i == effort_index {
                self.inkling2_message(&mut out, "system", "", text, &effort_message);
            }
            match item {
                HistoryItem::System(body) => self.inkling2_message(&mut out, "system", "", text, body),
                HistoryItem::User(body) => self.inkling2_message(&mut out, "user", "", text, body),
                HistoryItem::UserParts(parts) => {
                    self.inkling2_parts(&mut out, "user", "", parts, &mut plan.media)?;
                }
                HistoryItem::Assistant(turn) => {
                    let retention = self.retention(options.history_reasoning, last_user.is_none_or(|user| i > user));
                    plan.retention.push(retention);
                    if self.inkling2_assistant(&mut out, turn, retention)? {
                        plan.replayed_turns += 1;
                    } else {
                        plan.rendered_turns += 1;
                    }
                    names.extend(turn.tool_calls.iter().map(|call| (call.call_id.as_str(), call.name.as_str())));
                }
                HistoryItem::ToolResult { call_id, output } | HistoryItem::ToolError { call_id, output } => {
                    let name = names.get(call_id.as_str())
                        .ok_or_else(|| error(format!("tool result {call_id} answers no preceding call")))?;
                    let tag = if matches!(item, HistoryItem::ToolError { .. }) {
                        self.inkling2_ids().tool_error
                    } else {
                        text
                    };
                    self.inkling2_message(&mut out, "tool", name, tag, output);
                }
                HistoryItem::ToolResultParts { call_id, parts } => {
                    let name = names.get(call_id.as_str())
                        .ok_or_else(|| error(format!("tool result {call_id} answers no preceding call")))?;
                    self.inkling2_parts(&mut out, "tool", name, parts, &mut plan.media)?;
                }
            }
        }
        if effort_index == history.len() {
            self.inkling2_message(&mut out, "system", "", text, &effort_message);
        }
        plan.turn_start = out.len();
        plan.replayed_tokens = out.replayed;
        plan.ids = out.ids;
        Ok(plan)
    }

    fn inkling2_message(&self, out: &mut Pieces<'_>, role: &str, name: &str, kind: u32, body: &str) {
        self.role(out, role);
        out.text(name);
        out.ctrl(kind);
        out.text(body);
        self.end_turn(out);
    }

    fn inkling2_parts(
        &self,
        out: &mut Pieces<'_>,
        role: &str,
        name: &str,
        parts: &[ContentPart],
        media: &mut Vec<MediaPlacement>,
    ) -> Result<(), DialectError> {
        let text_tag = self.inkling2_ids().text;
        let has_media = parts
            .iter()
            .any(|p| matches!(p, ContentPart::Image { .. } | ContentPart::Video { .. }));
        for part in parts {
            match part {
                ContentPart::Text(body) => {
                    if has_media && contains_literal_vision_marker_for_dialect(self.kind, body) {
                        return Err(error(
                            "Literal vision control markers are not allowed in text content",
                        ));
                    }
                    self.inkling2_message(out, role, name, text_tag, body);
                }
                ContentPart::Image { index, rows } => {
                    let image_tag = self.inkling2_ids().image.ok_or_else(|| {
                        error("Inkling 2 tokenizer lacks <|content_image|> control token")
                    })?;
                    let image_pad = self.ids.vision.map_or(200054, |v| v.image_pad);
                    self.role(out, role);
                    out.text(name);
                    out.ctrl(image_tag);
                    let offset = out.ids.len();
                    media.push(MediaPlacement {
                        image_index: *index,
                        offset,
                        first_row: 0,
                        rows: *rows,
                    });
                    out.ids.extend(std::iter::repeat_n(image_pad, *rows));
                    self.end_turn(out);
                }
                ContentPart::Video { .. } => {
                    return Err(error("Video inputs are not supported on Inkling 2 checkpoints"));
                }
            }
        }
        Ok(())
    }

    fn inkling2_assistant(
        &self, out: &mut Pieces<'_>, turn: &AssistantTurn, retention: ThinkingRetention,
    ) -> Result<bool, DialectError> {
        let reasoning = turn.reasoning.as_deref().unwrap_or("");
        let keep = retention == ThinkingRetention::Keep;
        let replay = self.replay_matches(turn);
        let hash = reasoning_item_hash(reasoning);
        let mut recorded = turn.replay.iter().filter(|seg| seg.kind == ReplaySegKind::Reasoning).peekable();
        let reuse_reasoning = recorded.peek().is_some() && recorded.all(|seg| seg.item_hash == hash);
        if keep && !reasoning.is_empty() && !(replay && reuse_reasoning) {
            self.inkling2_message(out, "assistant", "", self.ids.think_open, reasoning);
        }
        let eos = self.inkling2_ids().eos;
        if replay {
            let mut ended = false;
            for seg in &turn.replay {
                match seg.kind {
                    ReplaySegKind::Reasoning if keep && reuse_reasoning => out.replay(&seg.token_ids),
                    ReplaySegKind::Content | ReplaySegKind::ToolCall { .. } => out.replay(&seg.token_ids),
                    ReplaySegKind::End if seg.token_ids == [eos] => {
                        out.replay(&seg.token_ids);
                        ended = true;
                    }
                    _ => {}
                }
            }
            if !ended {
                out.ctrl(eos);
            }
        } else {
            if !turn.content.is_empty() || (turn.tool_calls.is_empty() && (!keep || reasoning.is_empty())) {
                self.inkling2_message(out, "assistant", "", self.inkling2_ids().text, &turn.content);
            }
            for call in &turn.tool_calls {
                self.tool_call(out, call)?;
            }
            out.ctrl(eos);
        }
        Ok(replay)
    }

    fn push_content_parts(
        &self,
        out: &mut Pieces<'_>,
        parts: &[ContentPart],
        media: &mut Vec<MediaPlacement>,
        history_has_media: bool,
    ) -> Result<(), DialectError> {
        let vision = self
            .ids
            .vision
            .or_else(|| default_vision_control_ids(self.kind))
            .unwrap_or(QWEN_VISION_CONTROL_IDS);
        let has_media = history_has_media
            || parts
                .iter()
                .any(|p| matches!(p, ContentPart::Image { .. } | ContentPart::Video { .. }));
        for (idx, part) in parts.iter().enumerate() {
            if self.kind == DialectKind::DeepSeek41 && idx > 0 {
                out.text("\n\n");
            }
            match part {
                ContentPart::Text(text) => {
                    if (self.kind != DialectKind::DeepSeek41 || has_media)
                        && contains_literal_vision_marker_for_dialect(self.kind, text)
                    {
                        return Err(error(
                            "Literal vision control markers are not allowed in text content",
                        ));
                    }
                    out.text(text);
                }
                ContentPart::Image { index, rows } => {
                    if self.kind == DialectKind::DeepSeek41 {
                        out.flush();
                        let offset = out.ids.len();
                        media.push(MediaPlacement {
                            image_index: *index,
                            offset,
                            first_row: 0,
                            rows: *rows,
                        });
                        out.ids.extend(std::iter::repeat_n(vision.image_pad, *rows));
                    } else if matches!(
                        self.kind,
                        DialectKind::Qwen4 | DialectKind::Qwen38 | DialectKind::Bailing
                    ) {
                        out.ctrl(vision.vision_start);
                        let offset = out.ids.len();
                        media.push(MediaPlacement {
                            image_index: *index,
                            offset,
                            first_row: 0,
                            rows: *rows,
                        });
                        out.ids.extend(std::iter::repeat_n(vision.image_pad, *rows));
                        out.ctrl(vision.vision_end);
                    } else {
                        return Err(error(
                            "Image inputs are not supported on this checkpoint",
                        ));
                    }
                }
                ContentPart::Video { index, pair_rows, timestamps } => {
                    if !matches!(
                        self.kind,
                        DialectKind::Qwen4 | DialectKind::Qwen38 | DialectKind::Bailing
                    ) {
                        return Err(error(
                            "Video inputs are only supported on Qwen and Bailing checkpoints",
                        ));
                    }
                    let wrap_outer_video = self.kind == DialectKind::Bailing
                        && (vision.video_start != vision.vision_start
                            || vision.video_end != vision.vision_end);
                    if wrap_outer_video {
                        out.ctrl(vision.video_start);
                    }
                    for (k, ts) in timestamps.iter().enumerate() {
                        out.text(ts);
                        out.ctrl(vision.vision_start);
                        let offset = out.ids.len();
                        media.push(MediaPlacement {
                            image_index: *index,
                            offset,
                            first_row: k * *pair_rows,
                            rows: *pair_rows,
                        });
                        out.ids.extend(std::iter::repeat_n(vision.video_pad, *pair_rows));
                        out.ctrl(vision.vision_end);
                    }
                    if wrap_outer_video {
                        out.ctrl(vision.video_end);
                    }
                }
            }
        }
        Ok(())
    }

    fn tool_results(&self, out: &mut Pieces<'_>, results: &[(&str, &str)]) {
        match self.kind {
            DialectKind::Qwen4 => {
                for (_, output) in results {
                    self.role(out, "tool");
                    out.text(output);
                    out.text("\n");
                    self.end_turn(out);
                }
            }
            DialectKind::Qwen38 => {
                self.role(out, "user");
                for (i, (_, output)) in results.iter().enumerate() {
                    if i > 0 {
                        out.text("\n");
                    }
                    out.text("<tool_response>\n");
                    out.text(output);
                    out.text("\n</tool_response>");
                }
                self.end_turn(out);
            }
            DialectKind::Glm53 => {
                self.role(out, "observation");
                for (_, output) in results {
                    out.text("<tool_response>");
                    out.text(output);
                    out.text("</tool_response>");
                }
            }
            DialectKind::DeepSeek41 => {
                self.role(out, "user");
                for (i, (_, output)) in results.iter().enumerate() {
                    if i > 0 {
                        out.text("\n\n");
                    }
                    out.text("<tool_result>");
                    out.text(output);
                    out.text("</tool_result>");
                }
            }
            DialectKind::Bailing => {
                self.role(out, "observation");
                for (_, output) in results {
                    out.text("\n<tool_response>\n");
                    out.text(output);
                    out.text("\n</tool_response>");
                }
                self.end_turn(out);
            }
            DialectKind::Inkling2 => unreachable!("Inkling 2 renders tool results in message order"),
            DialectKind::Ernie55 => unreachable!("ERNIE 5.5 takes typed chat messages"),
            DialectKind::Mistral5 => unreachable!("Mistral 5 renders tool results directly"),
        }
    }

    /// Render one assistant turn. Returns true when content and tool calls replayed the
    /// recorded token IDs verbatim.
    fn assistant(
        &self,
        out: &mut Pieces<'_>,
        turn: &AssistantTurn,
        retention: ThinkingRetention,
    ) -> Result<bool, DialectError> {
        self.role(out, "assistant");
        let reasoning_seg = turn.replay.iter().find(|seg| seg.kind == ReplaySegKind::Reasoning);
        let reasoning_text = turn.reasoning.as_deref().unwrap_or("");
        let has_reasoning = turn.reasoning.as_deref().is_some_and(|text| !text.trim().is_empty())
            || reasoning_seg.is_some();
        match retention {
            ThinkingRetention::Keep if has_reasoning => {
                match reasoning_seg {
                    Some(seg) if seg.item_hash == reasoning_item_hash(reasoning_text) => {
                        if self.kind == DialectKind::Bailing {
                            out.text("\n");
                        }
                        out.replay(&seg.token_ids);
                    }
                    _ => self.render_reasoning(out, reasoning_text),
                }
            }
            ThinkingRetention::Keep | ThinkingRetention::Drop => {
                if self.kind == DialectKind::DeepSeek41 {
                    out.ctrl(self.ids.think_close);
                } else if self.kind == DialectKind::Bailing {
                    out.text("\n");
                    Self::ctrl_or_text(out, Some(self.ids.think_open), "<think>");
                    Self::ctrl_or_text(out, Some(self.ids.think_close), "</think>");
                }
            }
            ThinkingRetention::EmptyPair => {
                if self.kind == DialectKind::Bailing {
                    out.text("\n");
                    Self::ctrl_or_text(out, Some(self.ids.think_open), "<think>");
                    Self::ctrl_or_text(out, Some(self.ids.think_close), "</think>");
                } else {
                    out.ctrl(self.ids.think_open);
                    out.ctrl(self.ids.think_close);
                }
            }
        }
        let kept = retention == ThinkingRetention::Keep && has_reasoning;
        if self.replay_matches(turn) && !(self.kind == DialectKind::Qwen38 && !kept && has_reasoning) {
            for seg in &turn.replay {
                match &seg.kind {
                    ReplaySegKind::Reasoning => {}
                    ReplaySegKind::Content | ReplaySegKind::ToolCall { .. } => out.replay(&seg.token_ids),
                    ReplaySegKind::End if self.ids.turn_end.is_some() => {
                        out.replay(&seg.token_ids);
                        if !matches!(self.kind, DialectKind::DeepSeek41 | DialectKind::Bailing) {
                            out.text("\n");
                        }
                    }
                    ReplaySegKind::End => {}
                }
            }
            if !turn.replay.iter().any(|seg| seg.kind == ReplaySegKind::End) {
                self.end_turn(out);
            }
            return Ok(true);
        }
        // Canonical re-render.
        let content = match self.kind {
            DialectKind::Qwen38 => turn.content.trim_start_matches('\n'),
            DialectKind::Bailing => {
                let c = turn.content.trim_start_matches('\n');
                if !turn.tool_calls.is_empty() {
                    c.trim_end_matches('\n')
                } else {
                    c
                }
            }
            _ => turn.content.as_str(),
        };
        if self.kind == DialectKind::Qwen38 && kept {
            out.text("\n\n");
        }
        if self.kind == DialectKind::DeepSeek41 {
            self.ds41_assistant_text(out, content);
            if !turn.tool_calls.is_empty() {
                self.ds41_template(out, "\n\n<｜DSML｜ calls>\n");
                for (i, call) in turn.tool_calls.iter().enumerate() {
                    if i > 0 {
                        out.text("\n");
                    }
                    self.dsml_invoke(out, call)?;
                }
                self.ds41_template(out, "\n</｜DSML｜ calls>");
            }
        } else {
            out.text(content);
            for (i, call) in turn.tool_calls.iter().enumerate() {
                if self.kind == DialectKind::Qwen38 {
                    if i > 0 {
                        out.text("\n");
                    } else if !content.trim().is_empty() {
                        out.text("\n\n");
                    }
                } else if self.kind == DialectKind::Bailing
                    && ((i == 0 && !content.is_empty()) || i > 0)
                {
                    out.text("\n");
                }
                self.tool_call(out, call)?;
            }
        }
        self.end_turn(out);
        Ok(false)
    }

    fn render_reasoning(&self, out: &mut Pieces<'_>, text: &str) {
        if self.kind == DialectKind::Bailing {
            out.text("\n");
            Self::ctrl_or_text(out, Some(self.ids.think_open), "<think>");
            out.text(text.trim_matches('\n'));
            Self::ctrl_or_text(out, Some(self.ids.think_close), "</think>");
            return;
        }
        out.ctrl(self.ids.think_open);
        if self.kind == DialectKind::Qwen38 {
            out.text("\n");
            out.text(text.trim_matches('\n'));
            out.text("\n");
        } else if self.kind == DialectKind::DeepSeek41 {
            self.ds41_assistant_text(out, text);
        } else {
            out.text(text);
        }
        out.ctrl(self.ids.think_close);
    }

    /// Every content and tool-call segment is structurally equal to the client's items.
    pub fn replay_matches(&self, turn: &AssistantTurn) -> bool {
        let mut calls = turn.tool_calls.iter();
        let mut saw_content = false;
        let content_hash = content_item_hash(&turn.content);
        for seg in &turn.replay {
            match &seg.kind {
                ReplaySegKind::Reasoning | ReplaySegKind::End => {}
                ReplaySegKind::Content => {
                    if seg.item_hash != content_hash {
                        return false;
                    }
                    saw_content = true;
                }
                ReplaySegKind::ToolCall { name, .. } => {
                    let Some(call) = calls.next() else { return false };
                    let Ok(digest) = canonical_args_sha256(&call.arguments_json) else { return false };
                    if call.name != *name || seg.item_hash != tool_call_item_hash(&call.name, &digest) {
                        return false;
                    }
                }
            }
        }
        !turn.replay.is_empty()
            && calls.next().is_none()
            && (saw_content || if self.kind == DialectKind::Inkling2 {
                turn.content.is_empty()
            } else {
                turn.content.trim().is_empty()
            })
    }
}

pub(crate) fn inkling2_call_head(name: &str) -> String {
    format!("{{\"name\":{},\"args\":", Value::String(name.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn sha256_known_answers() {
        assert_eq!(hex(&sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let million = vec![b'a'; 1_000_000];
        assert_eq!(hex(&sha256(&million)), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }

    #[test]
    fn canonical_json_sorts_keys_at_every_depth() {
        let a = canonical_arguments(r#"{"b":1,"a":{"y":[{"q":1,"p":2}],"x":"007"}}"#).unwrap();
        let b = canonical_arguments(r#"{ "a" : {"x":"007","y":[{"p":2,"q":1}]}, "b" : 1 }"#).unwrap();
        assert_eq!(a, b);
        assert_eq!(a, r#"{"a":{"x":"007","y":[{"p":2,"q":1}]},"b":1}"#);
        assert_eq!(template_json(&serde_json::json!({"unit":"℃"})), "{\"unit\": \"℃\"}");
        assert!(canonical_arguments("[1]").is_err());
    }

    #[test]
    fn bailing_replays_a_multi_token_think_opening() {
        use crate::protocol::{ReplaySegKind, StopReason};
        use crate::stream_parser::{ParserConfig, StreamParser};

        struct Bytes;
        impl Codec for Bytes {
            fn encode_text(&self, text: &str) -> Vec<u32> {
                text.bytes().map(u32::from).collect()
            }

            fn decode(&self, ids: &[u32]) -> String {
                String::from_utf8(ids.iter().map(|&id| id as u8).collect()).unwrap()
            }
        }
        let codec = Bytes;
        let kind = DialectKind::Bailing;
        let dialect = Dialect::new(kind, ControlIds::resolve(kind, |_| None, &[256]).unwrap()).unwrap();
        let options = RenderOptions { thinking: true, ..Default::default() };
        let plan = dialect.assemble(&[HistoryItem::User("hello".into())], &options, &codec).unwrap();
        let opener = codec.encode_text("<think>");
        assert!(plan.starts_in_reasoning);
        assert!(plan.ids.ends_with(&opener));
        assert_eq!(plan.reasoning_prefix, opener);
        assert_eq!(dialect.literal_reasoning_prefix(&plan.ids, &codec), opener);
        assert!(dialect.literal_reasoning_prefix(&codec.encode_text("<think>x</think>"), &codec).is_empty());

        let mut parser = StreamParser::new(ParserConfig {
            dialect: dialect.clone(), tools: Vec::new(), starts_in_reasoning: plan.starts_in_reasoning,
            reasoning_prefix: plan.reasoning_prefix, parallel_tool_calls: true,
            tools_enabled: false, call_id_prefix: "call".into(),
        });
        for byte in b"check</think>answer" {
            parser.push(u32::from(*byte), std::slice::from_ref(byte));
        }
        let outcome = parser.finish(None, StopReason::EndTurn);
        assert_eq!(outcome.reasoning, "check");
        assert_eq!(outcome.content, "answer");
        let replay = outcome.replay.iter().find(|seg| seg.kind == ReplaySegKind::Reasoning).unwrap();
        assert!(replay.token_ids.starts_with(&opener));
        let history = [
            HistoryItem::User("hello".into()),
            HistoryItem::Assistant(AssistantTurn {
                reasoning: Some(outcome.reasoning), content: outcome.content,
                replay: outcome.replay, ..Default::default()
            }),
            HistoryItem::User("continue".into()),
        ];
        let plan = dialect.assemble(&history, &options, &codec).unwrap();
        assert_eq!(plan.replayed_turns, 1);
        assert!(plan.ids.windows(opener.len()).any(|ids| ids == opener));
    }

    #[test]
    fn model_types_and_templates_map_to_dialects() {
        assert_eq!(DialectKind::from_model_type("qwen4_moe"), Some(DialectKind::Qwen4));
        assert_eq!(DialectKind::from_model_type("qwen4_exp"), Some(DialectKind::Qwen38));
        assert_eq!(DialectKind::from_model_type("qwen3_5"), Some(DialectKind::Qwen38));
        assert_eq!(DialectKind::from_model_type("glm5_next"), Some(DialectKind::Glm53));
        assert_eq!(DialectKind::from_model_type("deepseek_v41"), Some(DialectKind::DeepSeek41));
        assert_eq!(DialectKind::from_model_type("deepseek_v41_text"), Some(DialectKind::DeepSeek41));
        assert_eq!(DialectKind::from_model_type("deepseek_v41_flash"), Some(DialectKind::DeepSeek41));
        assert_eq!(DialectKind::from_model_type("deepseek41"), Some(DialectKind::DeepSeek41));
        assert_eq!(DialectKind::detect(Some("deepseek41"), None), Some(DialectKind::DeepSeek41));
        assert_eq!(DialectKind::from_template("<｜DSML｜ calls>"), Some(DialectKind::DeepSeek41));
        assert_eq!(DialectKind::from_template("<!effort=75!>"), Some(DialectKind::DeepSeek41));
        assert_eq!(DialectKind::detect(None, Some("<｜DSML｜ calls>")), Some(DialectKind::DeepSeek41));
        assert_eq!(DialectKind::from_model_type("bailing_hybrid"), Some(DialectKind::Bailing));
        assert_eq!(DialectKind::from_model_type("bailing_moe_v3_vl"), Some(DialectKind::Bailing));
        assert_eq!(DialectKind::from_model_type("bailing_moe_v3"), Some(DialectKind::Bailing));
        assert_eq!(
            DialectKind::from_template("<role>SYSTEM</role>hi<|role_end|><role>ASSISTANT</role>"),
            Some(DialectKind::Bailing)
        );
        assert_eq!(DialectKind::Bailing.literal_stop_strings(), &["<|role_end|>"]);
        assert_eq!(DialectKind::from_model_type("llama"), None);
    }

    #[test]
    fn qwen_content_parts_emit_media_placements_for_user_and_tool_and_block_injection() {
        struct StubCodec;
        impl Codec for StubCodec {
            fn encode_text(&self, text: &str) -> Vec<u32> {
                text.bytes().map(u32::from).collect()
            }
            fn decode(&self, ids: &[u32]) -> String {
                ids.iter().filter_map(|&b| u8::try_from(b).ok()).map(char::from).collect()
            }
        }
        let codec = StubCodec;
        let ids = ControlIds::resolve(
            DialectKind::Qwen4,
            |tok| match tok {
                "<|im_start|>" => Some(151644),
                "<|im_end|>" => Some(151645),
                "<think>" => Some(151667),
                "</think>" => Some(151668),
                "<tool_call>" => Some(151657),
                "</tool_call>" => Some(151658),
                _ => None,
            },
            &[151645],
        )
        .unwrap();
        let dialect = Dialect::new(DialectKind::Qwen4, ids).unwrap();
        let history = vec![
            HistoryItem::UserParts(vec![
                ContentPart::Text("describe ".into()),
                ContentPart::Image { index: 0, rows: 4 },
            ]),
            HistoryItem::Assistant(AssistantTurn {
                reasoning: None,
                content: String::new(),
                tool_calls: vec![ToolCallItem {
                    call_id: "c1".into(),
                    name: "screenshot".into(),
                    arguments_json: "{}".into(),
                }],
                replay: Vec::new(),
            }),
            HistoryItem::ToolResultParts {
                call_id: "c1".into(),
                parts: vec![
                    ContentPart::Text("captured ".into()),
                    ContentPart::Image { index: 1, rows: 6 },
                ],
            },
        ];
        let plan = dialect.assemble(&history, &RenderOptions::default(), &codec).unwrap();
        assert_eq!(plan.media.len(), 2);
        assert_eq!(plan.media[0].image_index, 0);
        assert_eq!(plan.media[0].rows, 4);
        assert_eq!(plan.ids[plan.media[0].offset - 1], 248053);
        assert_eq!(&plan.ids[plan.media[0].offset..plan.media[0].offset + 4], &[248056; 4]);
        assert_eq!(plan.ids[plan.media[0].offset + 4], 248054);

        assert_eq!(plan.media[1].image_index, 1);
        assert_eq!(plan.media[1].rows, 6);
        assert_eq!(plan.ids[plan.media[1].offset - 1], 248053);
        assert_eq!(&plan.ids[plan.media[1].offset..plan.media[1].offset + 6], &[248056; 6]);
        assert_eq!(plan.ids[plan.media[1].offset + 6], 248054);

        // Literal vision control markers in text must be rejected, while Bailing-only
        // <|video_start|>/<|video_end|> text is allowed on Qwen.
        let injected = vec![HistoryItem::UserParts(vec![
            ContentPart::Text("hello <|image_pad|> world".into()),
        ])];
        assert!(dialect.assemble(&injected, &RenderOptions::default(), &codec).is_err());
        let qwen_ok = vec![HistoryItem::UserParts(vec![
            ContentPart::Text("literal <|video_start|> marker".into()),
            ContentPart::Image { index: 0, rows: 2 },
        ])];
        assert!(dialect.assemble(&qwen_ok, &RenderOptions::default(), &codec).is_ok());

        // Golden processing_qwen4.py timestamp expansion for 4 frames and 3 frames at fps=24.
        assert_eq!(
            video_pair_timestamps(4, 24.0),
            vec!["<0.0 seconds>".to_owned(), "<0.1 seconds>".to_owned()]
        );
        assert_eq!(
            video_pair_timestamps(3, 24.0),
            vec!["<0.0 seconds>".to_owned(), "<0.1 seconds>".to_owned()]
        );
        for frame_count in [4usize, 3] {
            let timestamps = video_pair_timestamps(frame_count, 24.0);
            let video_history = vec![HistoryItem::UserParts(vec![
                ContentPart::Text("watch ".into()),
                ContentPart::Video { index: 0, pair_rows: 4, timestamps: timestamps.clone() },
            ])];
            let vplan = dialect
                .assemble(&video_history, &RenderOptions::default(), &codec)
                .unwrap();
            assert_eq!(vplan.media.len(), 2);
            for (k, placement) in vplan.media.iter().enumerate() {
                assert_eq!(placement.image_index, 0);
                assert_eq!(placement.first_row, k * 4);
                assert_eq!(placement.rows, 4);
                assert_eq!(vplan.ids[placement.offset - 1], 248053);
                assert_eq!(&vplan.ids[placement.offset..placement.offset + 4], &[248057; 4]);
                assert_eq!(vplan.ids[placement.offset + 4], 248054);
            }
            let ts0_tokens = codec.encode_text(&timestamps[0]);
            let ts1_tokens = codec.encode_text(&timestamps[1]);
            let p0_start = vplan.media[0].offset - 1;
            let p1_start = vplan.media[1].offset - 1;
            assert_eq!(&vplan.ids[p0_start - ts0_tokens.len()..p0_start], ts0_tokens.as_slice());
            assert_eq!(&vplan.ids[p1_start - ts1_tokens.len()..p1_start], ts1_tokens.as_slice());
        }
    }

    #[test]
    fn bailing_dialect_renders_image_and_video_control_tokens() {
        struct StubCodec;
        impl Codec for StubCodec {
            fn encode_text(&self, text: &str) -> Vec<u32> {
                text.bytes().map(u32::from).collect()
            }
            fn decode(&self, ids: &[u32]) -> String {
                ids.iter().filter_map(|&id| u8::try_from(id).ok().map(char::from)).collect()
            }
        }
        let codec = StubCodec;
        let ids = ControlIds::resolve(DialectKind::Bailing, |_| None, &[156895]).unwrap();
        let dialect = Dialect::new(DialectKind::Bailing, ids).unwrap();
        let timestamps = video_pair_timestamps(4, 24.0);
        let history = vec![
            HistoryItem::UserParts(vec![
                ContentPart::Text("inspect ".into()),
                ContentPart::Image { index: 0, rows: 4 },
                ContentPart::Video { index: 1, pair_rows: 3, timestamps: timestamps.clone() },
            ]),
            HistoryItem::Assistant(AssistantTurn {
                reasoning: None,
                content: String::new(),
                tool_calls: vec![ToolCallItem {
                    call_id: "c1".into(),
                    name: "frame".into(),
                    arguments_json: "{}".into(),
                }],
                replay: Vec::new(),
            }),
            HistoryItem::ToolResultParts {
                call_id: "c1".into(),
                parts: vec![ContentPart::Image { index: 2, rows: 2 }],
            },
        ];
        let plan = dialect
            .assemble(&history, &RenderOptions::default(), &codec)
            .unwrap();
        // 1 image + 2 video pair blocks + 1 tool-result image = 4 placements.
        assert_eq!(plan.media.len(), 4);
        assert_eq!(plan.ids[plan.media[0].offset - 1], 157158);
        assert_eq!(&plan.ids[plan.media[0].offset..plan.media[0].offset + 4], &[157157; 4]);
        assert_eq!(plan.ids[plan.media[0].offset + 4], 157159);

        // Video outer <|video_start|> (157160) appears once before the first timestamp,
        // each frame pair uses <|vision_start|> (157158) ... <|vision_end|> (157159),
        // and outer <|video_end|> (157161) appears once after the final pair.
        assert_eq!(plan.ids.iter().filter(|&&id| id == 157160).count(), 1);
        assert_eq!(plan.ids.iter().filter(|&&id| id == 157161).count(), 1);
        assert_eq!(plan.ids.iter().filter(|&&id| id == 157158).count(), 4);
        assert_eq!(plan.ids.iter().filter(|&&id| id == 157159).count(), 4);
        let ts0 = codec.encode_text(&timestamps[0]);
        let pair0_vis_start = plan.media[1].offset - 1;
        assert_eq!(plan.ids[pair0_vis_start - ts0.len() - 1], 157160);
        assert_eq!(&plan.ids[pair0_vis_start - ts0.len()..pair0_vis_start], ts0.as_slice());
        for (k, placement) in plan.media[1..3].iter().enumerate() {
            assert_eq!(placement.first_row, k * 3);
            assert_eq!(placement.rows, 3);
            assert_eq!(plan.ids[placement.offset - 1], 157158);
            assert_eq!(&plan.ids[placement.offset..placement.offset + 3], &[156909; 3]);
            assert_eq!(plan.ids[placement.offset + 3], 157159);
        }
        assert_eq!(plan.ids[plan.media[2].offset + 4], 157161);

        assert_eq!(plan.ids[plan.media[3].offset - 1], 157158);
        assert_eq!(&plan.ids[plan.media[3].offset..plan.media[3].offset + 2], &[157157; 2]);
        assert_eq!(plan.ids[plan.media[3].offset + 2], 157159);

        // Literal <|video_start|> in text must be rejected.
        let injected = vec![HistoryItem::UserParts(vec![
            ContentPart::Text("bad <|video_start|>".into()),
        ])];
        assert!(dialect.assemble(&injected, &RenderOptions::default(), &codec).is_err());
    }

    #[test]
    fn inkling2_dialect_renders_six_multimodal_golden_cases() {
        struct StubCodec;
        impl Codec for StubCodec {
            fn encode_text(&self, text: &str) -> Vec<u32> {
                text.bytes().map(u32::from).collect()
            }
            fn decode(&self, ids: &[u32]) -> String {
                ids.iter().filter_map(|&id| u8::try_from(id).ok().map(char::from)).collect()
            }
        }
        let codec = StubCodec;
        const BOS: u32 = 200000;
        const MSG_SYS: u32 = 200001;
        const MSG_USER: u32 = 200002;
        const MSG_MODEL: u32 = 200003;
        const MSG_TOOL: u32 = 200004;
        const END_MSG: u32 = 200005;
        const EOS: u32 = crate::inkling2_loader::EOS_TOKEN_ID;
        const CONTENT_TEXT: u32 = 200010;
        const CONTENT_THINK: u32 = 200011;
        const CONTENT_TOOL_JSON: u32 = 200012;
        const CONTENT_TOOL_TEXT: u32 = 200013;
        const CONTENT_TOOL_ERR: u32 = 200014;
        const CONTENT_XML: u32 = 200015;
        const CONTENT_IMG: u32 = 200016;
        const IMG_PAD: u32 = 200054;
        let lookup = |tok: &str| -> Option<u32> {
            match tok {
                "<|begin_of_text|>" => Some(BOS),
                "<|message_system|>" => Some(MSG_SYS),
                "<|message_user|>" => Some(MSG_USER),
                "<|message_model|>" => Some(MSG_MODEL),
                "<|message_tool|>" => Some(MSG_TOOL),
                "<|end_message|>" => Some(END_MSG),
                "<|content_model_end_sampling|>" => Some(EOS),
                "<|content_text|>" => Some(CONTENT_TEXT),
                "<|content_thinking|>" => Some(CONTENT_THINK),
                "<|content_invoke_tool_json|>" => Some(CONTENT_TOOL_JSON),
                "<|content_invoke_tool_text|>" => Some(CONTENT_TOOL_TEXT),
                "<|content_tool_error|>" => Some(CONTENT_TOOL_ERR),
                "<|content_xml|>" => Some(CONTENT_XML),
                "<|content_image|>" => Some(CONTENT_IMG),
                "<|unused_200054|>" => Some(IMG_PAD),
                _ => None,
            }
        };
        let ids = ControlIds::resolve(DialectKind::Inkling2, lookup, &[EOS]).unwrap();
        let dialect = Dialect::new(DialectKind::Inkling2, ids).unwrap();

        // 1. User image-only.
        let p1 = dialect
            .assemble(
                &[HistoryItem::UserParts(vec![ContentPart::Image { index: 0, rows: 3 }])],
                &RenderOptions::default(),
                &codec,
            )
            .unwrap();
        assert_eq!(p1.media.len(), 1);
        let m = p1.media[0];
        assert_eq!(p1.ids[m.offset - 2], MSG_USER);
        assert_eq!(p1.ids[m.offset - 1], CONTENT_IMG);
        assert_eq!(&p1.ids[m.offset..m.offset + 3], &[IMG_PAD; 3]);
        assert_eq!(p1.ids[m.offset + 3], END_MSG);

        // 2. User text + image + text (3 independent message frames).
        let p2 = dialect
            .assemble(
                &[HistoryItem::UserParts(vec![
                    ContentPart::Text("hi".into()),
                    ContentPart::Image { index: 0, rows: 2 },
                    ContentPart::Text("bye".into()),
                ])],
                &RenderOptions::default(),
                &codec,
            )
            .unwrap();
        assert_eq!(p2.media.len(), 1);
        assert_eq!(p2.ids.iter().filter(|&&id| id == MSG_USER).count(), 3);
        assert_eq!(p2.ids.iter().filter(|&&id| id == CONTENT_IMG).count(), 1);
        let m = p2.media[0];
        assert_eq!(p2.ids[m.offset - 2], MSG_USER);
        assert_eq!(p2.ids[m.offset - 1], CONTENT_IMG);
        assert_eq!(&p2.ids[m.offset..m.offset + 2], &[IMG_PAD; 2]);
        assert_eq!(p2.ids[m.offset + 2], END_MSG);

        // 3. User multi-image.
        let p3 = dialect
            .assemble(
                &[HistoryItem::UserParts(vec![
                    ContentPart::Image { index: 0, rows: 2 },
                    ContentPart::Image { index: 1, rows: 4 },
                ])],
                &RenderOptions::default(),
                &codec,
            )
            .unwrap();
        assert_eq!(p3.media.len(), 2);
        assert_eq!(p3.ids.iter().filter(|&&id| id == CONTENT_IMG).count(), 2);
        assert_eq!(&p3.ids[p3.media[0].offset..p3.media[0].offset + 2], &[IMG_PAD; 2]);
        assert_eq!(&p3.ids[p3.media[1].offset..p3.media[1].offset + 4], &[IMG_PAD; 4]);

        // 4. Tool image-only with tool name.
        let tool_call_turn = HistoryItem::Assistant(AssistantTurn {
            reasoning: Some("plan".into()),
            content: String::new(),
            tool_calls: vec![ToolCallItem {
                call_id: "call_1".into(),
                name: "cam".into(),
                arguments_json: "{}".into(),
            }],
            replay: Vec::new(),
        });
        let p4 = dialect
            .assemble(
                &[
                    HistoryItem::User("snap".into()),
                    tool_call_turn.clone(),
                    HistoryItem::ToolResultParts {
                        call_id: "call_1".into(),
                        parts: vec![ContentPart::Image { index: 0, rows: 2 }],
                    },
                ],
                &RenderOptions::default(),
                &codec,
            )
            .unwrap();
        assert_eq!(p4.media.len(), 1);
        let m = p4.media[0];
        // Frame: <|message_tool|> "cam" <|content_image|> 200054*2 <|end_message|>
        let name_bytes = codec.encode_text("cam");
        assert_eq!(p4.ids[m.offset - 1], CONTENT_IMG);
        assert_eq!(&p4.ids[m.offset - 1 - name_bytes.len()..m.offset - 1], name_bytes.as_slice());
        assert_eq!(p4.ids[m.offset - 2 - name_bytes.len()], MSG_TOOL);
        assert_eq!(p4.ids[m.offset + 2], END_MSG);

        // 5. Tool text + image.
        let p5 = dialect
            .assemble(
                &[
                    HistoryItem::User("snap".into()),
                    tool_call_turn.clone(),
                    HistoryItem::ToolResultParts {
                        call_id: "call_1".into(),
                        parts: vec![
                            ContentPart::Text("ok".into()),
                            ContentPart::Image { index: 0, rows: 3 },
                        ],
                    },
                ],
                &RenderOptions::default(),
                &codec,
            )
            .unwrap();
        assert_eq!(p5.media.len(), 1);
        assert_eq!(p5.ids.iter().filter(|&&id| id == MSG_TOOL).count(), 2);
        assert_eq!(p5.ids[p5.media[0].offset - 1], CONTENT_IMG);
        assert_eq!(p5.ids[p5.media[0].offset + 3], END_MSG);

        // 6. ClearBeforeLastUser with trailing UserParts drops prior assistant reasoning.
        let p6 = dialect
            .assemble(
                &[
                    HistoryItem::User("first".into()),
                    HistoryItem::Assistant(AssistantTurn {
                        reasoning: Some("secret_thought".into()),
                        content: "answer".into(),
                        tool_calls: Vec::new(),
                        replay: Vec::new(),
                    }),
                    HistoryItem::UserParts(vec![
                        ContentPart::Text("follow".into()),
                        ContentPart::Image { index: 0, rows: 2 },
                    ]),
                ],
                &RenderOptions {
                    history_reasoning: HistoryReasoning::ClearBeforeLastUser,
                    ..Default::default()
                },
                &codec,
            )
            .unwrap();
        assert_eq!(p6.retention, vec![ThinkingRetention::Drop]);
        assert!(!p6.ids.contains(&CONTENT_THINK));

        // Video is rejected on Inkling-2, literal markers are rejected when media is present,
        // and pure-text literal <|unused_200054|> passes without drift.
        assert!(dialect
            .assemble(
                &[HistoryItem::UserParts(vec![ContentPart::Video {
                    index: 0,
                    pair_rows: 2,
                    timestamps: vec!["<0.0 seconds>".into()],
                }])],
                &RenderOptions::default(),
                &codec,
            )
            .is_err());
        assert!(dialect
            .assemble(
                &[HistoryItem::UserParts(vec![
                    ContentPart::Text("inject <|unused_200054|>".into()),
                    ContentPart::Image { index: 0, rows: 2 },
                ])],
                &RenderOptions::default(),
                &codec,
            )
            .is_err());
        assert!(dialect
            .assemble(
                &[HistoryItem::User("reading source <|unused_200054|> ok".into())],
                &RenderOptions::default(),
                &codec,
            )
            .is_ok());
    }

    #[test]
    fn deepseek41_dialect_renders_multimodal_user_tool_and_injection_cases() {
        struct StubCodec;
        impl Codec for StubCodec {
            fn encode_text(&self, text: &str) -> Vec<u32> {
                text.bytes().map(u32::from).collect()
            }
            fn decode(&self, ids: &[u32]) -> String {
                ids.iter().filter_map(|&id| u8::try_from(id).ok().map(char::from)).collect()
            }
        }
        let codec = StubCodec;
        const BOS: u32 = 10000;
        const EOS: u32 = 10001;
        const SYS: u32 = 10002;
        const USR: u32 = 10003;
        const AST: u32 = 10004;
        const THINK_OPEN: u32 = 10005;
        const THINK_CLOSE: u32 = 10006;
        const IMG_PAD: u32 = 129264;
        let lookup = |tok: &str| -> Option<u32> {
            match tok {
                "<｜begin▁of▁sentence｜>" => Some(BOS),
                "<｜end▁of▁sentence｜>" => Some(EOS),
                "<｜System｜>" => Some(SYS),
                "<｜User｜>" => Some(USR),
                "<｜Assistant｜>" => Some(AST),
                "<think>" => Some(THINK_OPEN),
                "</think>" => Some(THINK_CLOSE),
                _ => None,
            }
        };
        let ids = ControlIds::resolve(DialectKind::DeepSeek41, lookup, &[EOS]).unwrap();
        let dialect = Dialect::new(DialectKind::DeepSeek41, ids).unwrap();

        // 1. User text + image + text joined by "\n\n" with exact flushed media offset and no outer control tokens.
        let p1 = dialect
            .assemble(
                &[HistoryItem::UserParts(vec![
                    ContentPart::Text("hello".into()),
                    ContentPart::Image { index: 0, rows: 4 },
                    ContentPart::Text("world".into()),
                ])],
                &RenderOptions::default(),
                &codec,
            )
            .unwrap();
        assert_eq!(p1.media.len(), 1);
        let m = p1.media[0];
        assert_eq!(&p1.ids[m.offset..m.offset + 4], &[IMG_PAD; 4]);
        let before = codec.decode(&p1.ids[m.offset - 7..m.offset]);
        assert_eq!(before, "hello\n\n");
        let after = codec.decode(&p1.ids[m.offset + 4..m.offset + 11]);
        assert_eq!(after, "\n\nworld");

        // 2. Multi-image joined by "\n\n".
        let p2 = dialect
            .assemble(
                &[HistoryItem::UserParts(vec![
                    ContentPart::Image { index: 0, rows: 4 },
                    ContentPart::Image { index: 1, rows: 5 },
                ])],
                &RenderOptions::default(),
                &codec,
            )
            .unwrap();
        assert_eq!(p2.media.len(), 2);
        let gap = codec.decode(&p2.ids[p2.media[0].offset + 4..p2.media[1].offset]);
        assert_eq!(gap, "\n\n");
        assert_eq!(&p2.ids[p2.media[1].offset..p2.media[1].offset + 5], &[IMG_PAD; 5]);

        // 3. ToolResultParts renders inside <｜User｜><tool_result>...</tool_result> with "\n\n" join.
        let tool_turn = HistoryItem::Assistant(AssistantTurn {
            reasoning: None,
            content: String::new(),
            tool_calls: vec![ToolCallItem {
                call_id: "c1".into(),
                name: "snap".into(),
                arguments_json: "{}".into(),
            }],
            replay: Vec::new(),
        });
        let p3 = dialect
            .assemble(
                &[
                    HistoryItem::User("go".into()),
                    tool_turn,
                    HistoryItem::ToolResultParts {
                        call_id: "c1".into(),
                        parts: vec![
                            ContentPart::Text("cap".into()),
                            ContentPart::Image { index: 0, rows: 4 },
                        ],
                    },
                ],
                &RenderOptions::default(),
                &codec,
            )
            .unwrap();
        assert_eq!(p3.media.len(), 1);
        let tm = p3.media[0];
        let tool_prefix = codec.decode(&p3.ids[tm.offset - 18..tm.offset]);
        assert_eq!(tool_prefix, "<tool_result>cap\n\n");
        let tool_suffix = codec.decode(&p3.ids[tm.offset + 4..tm.offset + 18]);
        assert_eq!(tool_suffix, "</tool_result>");

        // 4. Literal "<｜deepseek_image｜>" is rejected when media is present, allowed in pure text.
        assert!(contains_literal_vision_marker_for_dialect(
            DialectKind::DeepSeek41,
            "raw <｜deepseek_image｜> marker"
        ));
        let injected = [HistoryItem::UserParts(vec![
            ContentPart::Text("bad <｜deepseek_image｜>".into()),
            ContentPart::Image { index: 0, rows: 4 },
        ])];
        assert!(dialect.assemble(&injected, &RenderOptions::default(), &codec).is_err());
        let cross_turn_injected = [
            HistoryItem::User("earlier <｜deepseek_image｜>".into()),
            HistoryItem::UserParts(vec![ContentPart::Image { index: 0, rows: 4 }]),
        ];
        assert!(dialect.assemble(&cross_turn_injected, &RenderOptions::default(), &codec).is_err());
        let pure_text = [HistoryItem::UserParts(vec![
            ContentPart::Text("literal <｜deepseek_image｜> ok".into()),
        ])];
        assert!(dialect.assemble(&pure_text, &RenderOptions::default(), &codec).is_ok());
    }
}
