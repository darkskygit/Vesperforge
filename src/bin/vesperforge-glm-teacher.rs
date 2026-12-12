use std::{
    env, fs,
    io::{self, Write},
    os::unix::fs::FileTypeExt,
    path::Path,
    process::ExitCode,
    time::Instant,
};

use serde::Deserialize;
use serde_json::json;
use vesperforge::text::TextModel;

#[allow(dead_code)]
#[path = "../chat.rs"]
mod chat;

#[allow(dead_code)]
#[path = "../glm_wired.rs"]
mod glm_wired;

unsafe extern "C" {
    fn vf_bench_set_cache_limit(bytes: u64) -> bool;
    fn vf_glm_schedule_counts(out: *mut u64);
    fn vf_glm_router_counts(out: *mut u64);
    fn vf_glm_moe_counts(out: *mut u64);
    fn vf_glm_conv_tail_counts(out: *mut u64);
    fn vf_glm_root_audit(out: *mut u64);
    fn vf_glm_g6_counts(out: *mut u64);
    fn vf_glm_sparse_prefill_counts(out: *mut u64);
    fn vf_glm_indexed_prefill_counts(out: *mut u64);
    fn vf_glm_long_indexed_prefill_counts(out: *mut u64);
    fn vf_glm_kda_prefill_counts(out: *mut u64);
}

#[derive(Deserialize)]
struct Teacher {
    prompt: Vec<u32>,
    steps: usize,
    forced: Option<Vec<u32>>,
}

fn run() -> Result<(), &'static str> {
    if !fs::metadata("/dev/fd/1").is_ok_and(|meta| meta.file_type().is_fifo()) {
        return Err("output_requires_pipe");
    }
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [model, wired_gib] = args.as_slice() else {
        return Err("usage");
    };
    let model = Path::new(model);
    let wired_gib = wired_gib
        .to_str()
        .and_then(|v| v.parse().ok())
        .ok_or("wired_gib")?;
    let input: Teacher = serde_json::from_reader(io::stdin().lock()).map_err(|_| "input")?;
    if input.prompt.is_empty()
        || !(1..=16).contains(&input.steps)
        || input
            .forced
            .as_ref()
            .is_some_and(|ids| ids.len() != input.steps)
    {
        return Err("input_shape");
    }
    if !unsafe { vf_bench_set_cache_limit(4 << 30) } {
        return Err("cache_limit");
    }
    let wired = glm_wired::Budget::for_checkpoint(
        wired_gib,
        model,
        vesperforge::load_policy::ModelLoad::Plain,
        vesperforge::quant_convert::Target::Auto,
        1,
        None,
    )
    .and_then(|budget| {
        budget.enter_observed(|admission| {
            eprintln!("glm_wired_limits {}", json!(admission));
        })
    })
    .map_err(|error| {
        eprintln!("GLM wired admission: {error}");
        "glm_wired"
    })?;
    let weights = TextModel::load(model).map_err(|_| "model_load")?;
    let context = input
        .prompt
        .len()
        .checked_add(input.steps)
        .ok_or("context")?;
    let mut session = weights.session(context).map_err(|_| "session")?;
    let mut chunks = Vec::new();
    let mut seen = 0;
    let start = Instant::now();
    let mut out = session
        .prefill_with_progress(&input.prompt, |done| {
            chunks.push(done - seen);
            seen = done;
        })
        .map_err(|_| "prefill")?;
    let pp_seconds = start.elapsed().as_secs_f64();
    let mut decode_seconds = 0.0;
    let mut stdout = io::BufWriter::new(io::stdout().lock());

    for pos in 0..=input.steps {
        stdout
            .write_all(&out.token_id.to_le_bytes())
            .map_err(|_| "output")?;
        for &logit in &out.logits {
            stdout
                .write_all(&logit.to_bits().to_le_bytes())
                .map_err(|_| "output")?;
        }
        if pos < input.steps {
            let token = input.forced.as_ref().map_or(out.token_id, |ids| ids[pos]);
            let start = Instant::now();
            out = session.decode(token).map_err(|_| "decode")?;
            decode_seconds += start.elapsed().as_secs_f64();
        }
    }
    let mut counts = [0_u64; 8];
    let mut router = [[0_u64; 8]; 5];
    let mut moe_counts = [0_u64; 4];
    let mut conv_tail = [0_u64; 4];
    let mut root_audit = [0_u64; 17];
    let mut g6_counts = [0_u64; 9];
    let mut sparse_prefill = [0_u64; 3];
    let mut indexed_prefill = [0_u64; 3];
    let mut long_indexed_prefill = [0_u64; 4];
    let mut kda_prefill = [0_u64; 2];
    unsafe {
        vf_glm_schedule_counts(counts.as_mut_ptr());
        vf_glm_router_counts(router.as_mut_ptr().cast());
        vf_glm_moe_counts(moe_counts.as_mut_ptr());
        vf_glm_conv_tail_counts(conv_tail.as_mut_ptr());
        vf_glm_root_audit(root_audit.as_mut_ptr());
        vf_glm_g6_counts(g6_counts.as_mut_ptr());
        vf_glm_sparse_prefill_counts(sparse_prefill.as_mut_ptr());
        vf_glm_indexed_prefill_counts(indexed_prefill.as_mut_ptr());
        vf_glm_long_indexed_prefill_counts(long_indexed_prefill.as_mut_ptr());
        vf_glm_kda_prefill_counts(kda_prefill.as_mut_ptr());
    };
    let scope = wired.finish().ok();
    let receipt = json!({
        "vocab": weights.vocab_size(),
        "steps": input.steps,
        "wired": scope,
        "counts": counts,
        "glm_router_by_width": router,
        "moe_counts": moe_counts,
        "conv_tail": conv_tail,
        "root_audit": root_audit,
        "g6_counts": g6_counts,
        "sparse_prefill": sparse_prefill,
        "indexed_prefill": indexed_prefill,
        "long_indexed_prefill": long_indexed_prefill,
        "kda_prefill": kda_prefill,
        "forced": input.forced.is_some(),
        "input_tokens": input.prompt.len(),
        "prefill_chunk_sizes": chunks,
        "pp_seconds": pp_seconds,
        "teacher_decode_call_seconds": decode_seconds,
    });
    serde_json::to_writer(&mut stdout, &receipt).map_err(|_| "output")?;
    stdout.flush().map_err(|_| "output")
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(code) => {
            eprintln!("{code}");
            ExitCode::FAILURE
        }
    }
}
