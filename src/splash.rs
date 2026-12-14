//! Splash's server (inco.ai's Apple-silicon engine): the Python wrapper
//! that serves HTTP, and the native Metal engine it runs as a child.
//!
//! The wrapper is the process to attach to — `python3 -m server.server
//! <model-dir> --model OWNER/REPO:VARIANT --binary …/splash --port 8000
//! --serve-record …` — or the `splash serve` CLI that execs it. The native
//! engine (`…/splash serve-native <resolved-dir> auto auto`) holds the
//! Metal memory but serves no HTTP, so it is never detected as a model of
//! its own.
//!
//! `/status` is the one document the adapter reads: it carries the
//! per-request rows (`active_requests`: id, phase, prompt and generated
//! token counts), the scheduler counters, the DFlash2 draft/accept totals,
//! the KV pages in use, the prefix-cache hit ratio and the context limit.
//! `/metrics` exports the same numbers in Prometheus text under the
//! `splash_` namespace and is the fallback when `/status` is refused.
//!
//! Speculation is DFlash2: a trained draft per model family. The draft and
//! accept counters are lifetime totals; the spec panel's deltas come from
//! subtracting the previous sample. Decode batches stand in for verify
//! steps — every decode command verifies one draft block per lane.

use crate::observe::{http_get, http_get_json, HttpAuth, LiveStats, SpecMetrics};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Port `serve` binds when started without `--port`.
pub const DEFAULT_PORT: u16 = 8000;

/// The process that serves HTTP: the `-m server.server` wrapper, or the
/// `splash serve` CLI form. Not `serve-native`, the engine child.
pub fn is_server(cmdline: &str) -> bool {
    let toks: Vec<&str> = cmdline.split_whitespace().collect();
    // The wrapper: `-m server.server <model-dir> --model NAME …` with the
    // native engine's path (`--binary`) or the record file
    // (`--serve-record`) beside it. The module name alone is another
    // app's; one of these two flags is what makes it Splash's.
    if let Some(i) = toks.iter().position(|t| *t == "server.server") {
        let run_as_module = toks.get(i.wrapping_sub(1)) == Some(&"-m");
        let splashy = toks
            .iter()
            .any(|t| matches!(*t, "--binary" | "--serve-record" | "--model"));
        return run_as_module && splashy;
    }
    // `splash serve …`: the binary named `splash` serving. `serve-native`
    // is the engine child and must not match.
    matches!(toks.as_slice(), [bin, "serve", ..] if bin_basename(bin) == Some("splash"))
}

/// The native engine child: `…/engine/splash serve-native <dir> auto auto`.
/// It holds the Metal memory but serves no HTTP; the wrapper is the
/// process to attach to, so this is excluded from detection.
pub fn is_engine(cmdline: &str) -> bool {
    let toks: Vec<&str> = cmdline.split_whitespace().collect();
    matches!(toks.as_slice(), [bin, "serve-native", ..] if bin_basename(bin) == Some("splash"))
}

fn bin_basename(tok: &str) -> Option<&str> {
    Path::new(tok)
        .file_name()
        .and_then(|f| f.to_str())
        .filter(|n| !n.is_empty())
}

/// The `--model` value in full: `OWNER/REPO:VARIANT`, the name the API
/// reports and the store directory is named after. The generic command-line
/// parse cuts it to a file stem; Splash's id is the whole value.
pub fn serve_model_name(cmdline: &str) -> Option<String> {
    let toks: Vec<&str> = cmdline.split_whitespace().collect();
    for (i, t) in toks.iter().enumerate() {
        if let Some(v) = t.strip_prefix("--model=") {
            if !v.is_empty() {
                return Some(v.to_string());
            }
        } else if *t == "--model" {
            if let Some(v) = toks.get(i + 1) {
                if !v.starts_with('-') {
                    return Some(v.to_string());
                }
            }
        }
    }
    None
}

/// The wrapper's positional model directory: the tokens between
/// `server.server` and the next `--flag`, joined — the path can hold
/// spaces ("Application Support"), and the joined command line has lost
/// the argv boundaries. Only a directory that exists.
pub fn model_dir(cmdline: &str) -> Option<PathBuf> {
    let toks: Vec<&str> = cmdline.split_whitespace().collect();
    let start = toks.iter().position(|t| *t == "server.server")? + 1;
    let mut parts: Vec<&str> = Vec::new();
    for t in toks.get(start..).unwrap_or(&[]) {
        if t.starts_with("--") {
            break;
        }
        parts.push(t);
    }
    if parts.is_empty() {
        return None;
    }
    let path = PathBuf::from(parts.join(" "));
    path.is_dir().then_some(path)
}

/// The model's directory in Splash's store, for a server that only named
/// the model (`OWNER/REPO:VARIANT`): the store keeps the converted weights
/// under `~/Library/Application Support/Splash/models/<name>`, and its
/// `config.json` feeds the architecture panels.
pub fn store_dir(name: &str) -> Option<PathBuf> {
    if name.is_empty() {
        return None;
    }
    let home = crate::settings::home()?;
    let dir = home
        .join("Library/Application Support/Splash/models")
        .join(name);
    dir.is_dir().then_some(dir)
}

/// One `/metrics` scrape: the counters and gauges the fallback path needs.
/// `/status` carries the same numbers in JSON and is preferred; this is
/// what a Prometheus-only reader gets.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scrape {
    /// `splash_decode_output_tokens_total`, the lifetime generated tokens.
    pub decode_tokens_total: u64,
    pub drafted_tokens_total: u64,
    pub accepted_draft_tokens_total: u64,
    /// `splash_scheduler_decode_batches_total`: decode commands, one
    /// verify cycle each — the spec panel's step counter.
    pub decode_batches_total: u64,
    pub completed_total: u64,
    /// `splash_decode_tokens_per_second`, the engine's aggregate rate.
    pub decode_tps: f64,
    pub prefill_tps: f64,
    /// `splash_cache_token_hit_ratio`, the prefix cache's engine-level hit
    /// fraction. `saw_cache_ratio` says whether the series was there.
    pub cache_hit_ratio: f64,
    pub saw_cache_ratio: bool,
    /// `splash_kv_pages_active`: KV pages the in-flight requests hold.
    pub kv_pages_active: u64,
}

/// Parse `/metrics`. `None` unless it carries Splash's series names, so
/// other servers' `/metrics` (vLLM, llama.cpp, …) never match. The names
/// are namespaced `splash_`; labelled series are split on `{` before the
/// name is matched (the ones read here are unlabelled).
pub fn parse_metrics(body: &str) -> Option<Scrape> {
    let mut s = Scrape::default();
    let mut saw_decode = false;
    for line in body.lines() {
        let Some((head, value)) = line.split_once(' ') else {
            continue;
        };
        let value = value.trim_start();
        let Ok(value) = value.parse::<f64>() else {
            continue;
        };
        if !value.is_finite() {
            continue;
        }
        match head.split('{').next().unwrap_or(head) {
            "splash_decode_output_tokens_total" => {
                s.decode_tokens_total = value.max(0.0) as u64;
                saw_decode = true;
            }
            "splash_drafted_tokens_total" => {
                s.drafted_tokens_total = value.max(0.0) as u64;
            }
            "splash_accepted_draft_tokens_total" => {
                s.accepted_draft_tokens_total = value.max(0.0) as u64;
            }
            "splash_scheduler_decode_batches_total" => {
                s.decode_batches_total = value.max(0.0) as u64;
            }
            "splash_requests_completed_total" => {
                s.completed_total = value.max(0.0) as u64;
            }
            "splash_decode_tokens_per_second" => s.decode_tps = value,
            "splash_prefill_tokens_per_second" => s.prefill_tps = value,
            "splash_cache_token_hit_ratio" => {
                s.cache_hit_ratio = value;
                s.saw_cache_ratio = true;
            }
            "splash_kv_pages_active" => s.kv_pages_active = value.max(0.0) as u64,
            _ => {}
        }
    }
    saw_decode.then_some(s)
}

/// One row of `/status`'s `active_requests`. `id` is a number in the
/// engine's JSON; it is kept as a string so the task hash has one form.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ActiveRequest {
    pub id: String,
    /// `queued`, `waiting_resources`, `waiting_prefix`, `prefill`,
    /// `decode` or `waiting_mask`.
    pub phase: String,
    pub prompt_tokens: usize,
    /// Prompt tokens encoded so far, cached ones included.
    pub prompt_processed: usize,
    pub generated_tokens: usize,
    pub age_ms: f64,
}

/// The `/status` document: everything the adapter reads, from the live
/// request rows to the aggregate counters. A field the engine leaves out
/// (it is unavailable mid-restart, and the docs say to tolerate that)
/// stays at its zero.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StatusBody {
    pub ready: bool,
    pub maximum_context_tokens: usize,
    /// Tokens one KV page holds (`memory_plan.model.kv_page_tokens`):
    /// with `kv_pages_active` it gives the live context occupancy.
    pub kv_page_tokens: usize,
    pub kv_pages_active: u64,
    pub submitted: u64,
    pub completed: u64,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub cache_hit_ratio: f64,
    pub drafted_tokens: u64,
    pub accepted_draft_tokens: u64,
    pub decode_batches: u64,
    pub decode_output_tokens: u64,
    pub active: Vec<ActiveRequest>,
}

pub fn parse_status(body: &str) -> Option<StatusBody> {
    let v: Value = serde_json::from_str(body).ok()?;
    // The schema key separates a Splash status from another server's JSON.
    v.get("schema_version")?;
    let active = v
        .get("active_requests")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|r| {
                    let phase = r.get("phase")?.as_str()?.to_string();
                    let id = match r.get("id") {
                        Some(Value::Number(n)) => n.to_string(),
                        Some(Value::String(s)) => s.clone(),
                        _ => return None,
                    };
                    let num = |k: &str| r.get(k).and_then(Value::as_u64).unwrap_or(0) as usize;
                    Some(ActiveRequest {
                        id,
                        phase,
                        prompt_tokens: num("prompt_tokens"),
                        prompt_processed: num("prompt_processed"),
                        generated_tokens: num("generated_tokens"),
                        age_ms: r.get("age_ms").and_then(Value::as_f64).unwrap_or(0.0),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let u64_at = |ptr: &str| v.pointer(ptr).and_then(Value::as_u64).unwrap_or(0).max(0) as u64;
    let f64_at = |ptr: &str| v.pointer(ptr).and_then(Value::as_f64).unwrap_or(0.0);
    Some(StatusBody {
        ready: v.get("ready").and_then(Value::as_bool).unwrap_or(false),
        maximum_context_tokens: u64_at("/maximum_context_tokens") as usize,
        kv_page_tokens: u64_at("/memory_plan/model/kv_page_tokens") as usize,
        kv_pages_active: u64_at("/kv/pages_active"),
        submitted: u64_at("/requests/submitted"),
        completed: u64_at("/requests/completed"),
        decode_tps: f64_at("/metrics/decode_tokens_per_second"),
        prefill_tps: f64_at("/metrics/prefill_tokens_per_second"),
        cache_hit_ratio: f64_at("/cache/token_hit_rate"),
        drafted_tokens: u64_at("/metrics/drafted_tokens"),
        accepted_draft_tokens: u64_at("/metrics/accepted_draft_tokens"),
        decode_batches: u64_at("/scheduler/decode_batches"),
        decode_output_tokens: u64_at("/metrics/decode_output_tokens"),
        active,
    })
}

/// The context window `/v1/models` reports for the served model:
/// `max_model_len` first (what the probe reads), then the aliases.
pub fn parse_models_context(body: &str) -> Option<usize> {
    let v: Value = serde_json::from_str(body).ok()?;
    v.get("data")?.as_array()?.iter().find_map(|m| {
        ["max_model_len", "context_length", "context_window"]
            .iter()
            .find_map(|k| m.get(*k).and_then(|w| w.as_u64()))
            .map(|n| n as usize)
    })
}

/// A stable hash of a request id, so the same request keeps the same
/// `id_task` across polls. Returns a positive i64 so the perf tracker
/// stores the sample; -1 is reserved for "no task".
fn stable_request_hash(id: &str) -> i64 {
    let h: u64 = id.bytes().fold(14695981039994658183u64, |acc, b| {
        (acc ^ (b as u64)).wrapping_mul(0x00000100000001B3)
    });
    (h % (i64::MAX as u64)) as i64
}

/// The method the spec panel is titled after: DFlash2 once the draft
/// counters have moved, and nothing before (the panel stays hidden).
fn spec_types_of(drafted: u64) -> String {
    if drafted > 0 {
        "dflash2".to_string()
    } else {
        String::new()
    }
}

/// Focused-sample tracker for `/status`: prefers a decode row, then a
/// prefill row, and replays the last focused row when idle so the request
/// log keeps its counters.
#[derive(Default)]
pub struct Tracker {
    last_focused: Option<ActiveRequest>,
    /// Decode-token total at the first `/metrics` fallback sample: later
    /// samples report the growth since this base, not the lifetime.
    metrics_base: Option<u64>,
}

impl Tracker {
    /// One `LiveStats` from the focused status row. `ctx` is what the
    /// poller knows so far (the probe's `/v1/models` or the checkpoint);
    /// the status's own limit wins when it is the larger.
    pub fn observe(&mut self, status: &StatusBody, ctx: usize) -> LiveStats {
        let n_slots = status.active.len();
        let slots_busy = status
            .active
            .iter()
            .filter(|r| r.phase == "decode" || r.phase == "prefill")
            .count();
        let ctx = ctx.max(status.maximum_context_tokens);
        let spec_types = spec_types_of(status.drafted_tokens);
        let cache_hit_override = Some(status.cache_hit_ratio as f32);

        // Prefer decode, then prefill. A queued or waiting row is not
        // computing yet; it waits for the next poll's focus.
        let focused = status
            .active
            .iter()
            .find(|r| r.phase == "decode")
            .or_else(|| status.active.iter().find(|r| r.phase == "prefill"));
        if let Some(row) = focused {
            self.last_focused = Some(row.clone());
            let busy = row.phase == "decode" || row.phase == "prefill";
            // The pages the request holds are the context it occupies;
            // the cached-prefix pages of older requests are not.
            let kv_tokens = (busy && status.kv_page_tokens > 0)
                .then(|| (status.kv_pages_active as usize).saturating_mul(status.kv_page_tokens));
            return LiveStats {
                ctx_max: ctx,
                prompt_tokens: row.prompt_tokens,
                prompt_processed: row.prompt_processed,
                prefill_tps: (row.phase == "prefill" && status.prefill_tps > 0.0)
                    .then(|| status.prefill_tps as f32),
                decoded: row.generated_tokens,
                decoded_present: true,
                cache_tokens: 0,
                cache_unknown: true,
                cache_hit_override,
                processing: busy,
                spec_types,
                id_task: stable_request_hash(&row.id),
                n_slots,
                slots_busy,
                kv_tokens,
                ..Default::default()
            };
        }

        // No focused row — idle. Reuse the last focused row so the log
        // keeps prompt and generated tokens on the finished request.
        let base = |id_task: i64| LiveStats {
            ctx_max: ctx,
            processing: false,
            n_slots,
            slots_busy,
            spec_types: spec_types.clone(),
            cache_tokens: 0,
            cache_unknown: true,
            cache_hit_override,
            decoded_present: true,
            id_task,
            ..Default::default()
        };
        match &self.last_focused {
            Some(row) => {
                let mut s = base(stable_request_hash(&row.id));
                s.prompt_tokens = row.prompt_tokens;
                s.prompt_processed = row.prompt_processed;
                s.decoded = row.generated_tokens;
                s
            }
            None => base(0),
        }
    }

    /// Build a blended sample from `/metrics` counters — the fallback when
    /// `/status` is refused or missing. The per-request rows are gone;
    /// what is left is the decode-token growth and the spec counters.
    pub fn observe_metrics(&mut self, scrape: &Scrape, ctx: usize) -> LiveStats {
        if self.metrics_base.is_none() {
            self.metrics_base = Some(scrape.decode_tokens_total);
        }
        let base = self.metrics_base.unwrap_or(0);
        let decoded = scrape.decode_tokens_total.saturating_sub(base) as usize;
        let processing = decoded > 0;
        let spec_types = spec_types_of(scrape.drafted_tokens_total);
        if !processing {
            if let Some(row) = &self.last_focused {
                return LiveStats {
                    ctx_max: ctx,
                    prompt_tokens: row.prompt_tokens,
                    prompt_processed: row.prompt_processed,
                    decoded: row.generated_tokens,
                    decoded_present: true,
                    processing: false,
                    spec_types,
                    id_task: stable_request_hash(&row.id),
                    ..Default::default()
                };
            }
        }
        LiveStats {
            ctx_max: ctx,
            decoded,
            decoded_present: true,
            processing,
            spec_types,
            cache_hit_override: scrape
                .saw_cache_ratio
                .then(|| scrape.cache_hit_ratio as f32),
            id_task: if processing { 1 } else { 0 },
            ..Default::default()
        }
    }
}

/// The cumulative DFlash2 counters from a `/status` document. The spec
/// panel subtracts the previous sample; `None` before the first draft.
pub fn spec_of_status(status: &StatusBody) -> Option<SpecMetrics> {
    if status.drafted_tokens == 0 {
        return None;
    }
    Some(SpecMetrics {
        draft_tokens: status.drafted_tokens,
        accepted: status.accepted_draft_tokens,
        verify_steps: status.decode_batches,
        n_decode: status.decode_output_tokens,
        tokens_predicted: status.decode_output_tokens,
        busy_secs: 0.0,
    })
}

/// The same counters from a `/metrics` scrape.
pub fn spec_of_scrape(scrape: &Scrape) -> Option<SpecMetrics> {
    if scrape.drafted_tokens_total == 0 {
        return None;
    }
    Some(SpecMetrics {
        draft_tokens: scrape.drafted_tokens_total,
        accepted: scrape.accepted_draft_tokens_total,
        verify_steps: scrape.decode_batches_total,
        n_decode: scrape.decode_tokens_total,
        tokens_predicted: scrape.decode_tokens_total,
        busy_secs: 0.0,
    })
}

/// Poll `/status` for the live document.
pub async fn poll_status(host: &str, port: u16, auth: &HttpAuth) -> Option<StatusBody> {
    let body = http_get_json(host, port, "/status", auth).await.ok()?;
    parse_status(&body)
}

/// Poll `/metrics` for the Prometheus fallback.
pub async fn poll_metrics(host: &str, port: u16, auth: &HttpAuth) -> Option<Scrape> {
    let body = http_get(host, port, "/metrics", auth).await.ok()?;
    parse_metrics(&body)
}

/// Poll `/v1/models` for the context window.
pub async fn poll_context(host: &str, port: u16, auth: &HttpAuth) -> Option<usize> {
    let body = http_get(host, port, "/v1/models", auth).await.ok()?;
    parse_models_context(&body)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The live Homebrew wrapper: interpreter, module, the model directory
    /// (with a space in it), `--model`, `--binary`, `--port`, `--serve-record`.
    const WRAPPER: &str = "/opt/homebrew/Cellar/splash/1.8.1/libexec/python/bin/python3 -u -P \
     -m server.server /Users/chris/Library/Application Support/Splash/models/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
     --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
     --binary /opt/homebrew/Cellar/splash/1.8.1/libexec/engine/splash \
     --port 8000 \
     --serve-record /Users/chris/Library/Application Support/Splash/runtime/serve-8000.json";

    const ENGINE: &str = "/opt/homebrew/Cellar/splash/1.8.1/libexec/engine/splash serve-native \
     /Users/chris/Library/Application Support/Splash/models/.resolved/fbcd869e auto auto";

    #[test]
    fn wrapper_is_the_server_and_engine_is_not() {
        assert!(is_server(WRAPPER));
        assert!(!is_engine(WRAPPER));
        assert!(is_engine(ENGINE));
        assert!(!is_server(ENGINE));
    }

    #[test]
    fn cli_serve_form_is_the_server() {
        assert!(is_server(
            "splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M"
        ));
        // The engine child and the agent launchers are not.
        assert!(!is_server("splash serve-native /models/qwen auto auto"));
        assert!(!is_server("splash opencode"));
        assert!(!is_server("splash claude"));
        // Another app's `-m server.server` without Splash's flags.
        assert!(!is_server("python3 -m server.server --workers 4"));
        // A bare `-m` run of the module token is not the wrapper.
        assert!(!is_server("python3 server.server --model x/y:Q4"));
    }

    #[test]
    fn model_name_is_the_full_id() {
        assert_eq!(
            serve_model_name(WRAPPER).as_deref(),
            Some("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M")
        );
        assert_eq!(
            serve_model_name("splash serve --model=org/Repo:Q4 --port 9000").as_deref(),
            Some("org/Repo:Q4")
        );
        assert_eq!(serve_model_name(ENGINE), None);
    }

    #[test]
    fn model_dir_joins_the_spaced_path() {
        // The directory exists on this Mac; the test only requires the
        // join to be right, so a missing directory still parses to None.
        let dir = model_dir(WRAPPER);
        if let Some(d) = &dir {
            assert_eq!(
                d.file_name().and_then(|f| f.to_str()),
                Some("Qwen4-35B-A3B-GGUF:UD-Q4_K_M")
            );
            assert!(d.to_string_lossy().contains("Application Support"));
        }
        // No positional (the CLI form): None.
        assert!(model_dir("splash serve --model org/repo:Q4").is_none());
    }

    #[test]
    fn metrics_scrape_reads_the_splash_series() {
        let body = std::fs::read_to_string("fixtures/splash-metrics.prom").unwrap();
        let s = parse_metrics(&body).expect("splash metrics");
        assert!(s.decode_tokens_total > 20_000);
        assert!(s.drafted_tokens_total > s.accepted_draft_tokens_total);
        assert!(s.decode_batches_total > 0);
        assert!(s.decode_tps > 0.0);
        assert!(s.saw_cache_ratio);
        assert!(s.cache_hit_ratio > 0.0 && s.cache_hit_ratio <= 1.0);
        // Another engine's metrics never match.
        assert!(parse_metrics("# HELP vllm:x\nvllm:x 1\n").is_none());
        assert!(parse_metrics("llamacpp:tokens_predicted_total 5").is_none());
    }

    #[test]
    fn status_reads_the_live_request() {
        let body = std::fs::read_to_string("fixtures/splash-status-active.json").unwrap();
        let st = parse_status(&body).expect("splash status");
        assert!(st.ready);
        assert_eq!(st.maximum_context_tokens, 1_048_576);
        assert_eq!(st.kv_page_tokens, 32);
        assert_eq!(st.active.len(), 1);
        let row = &st.active[0];
        assert_eq!(row.phase, "decode");
        assert_eq!(row.id, "50");
        assert_eq!(row.prompt_tokens, 33);
        assert!(row.generated_tokens > 100);
        assert!(st.drafted_tokens > 0);
        assert!(st.decode_batches > 0);
        // Not a Splash document.
        assert!(parse_status("{\"object\":\"list\",\"data\":[]}").is_none());
    }

    #[test]
    fn models_context_reads_the_limit() {
        let body = std::fs::read_to_string("fixtures/splash-v1-models.json").unwrap();
        assert_eq!(parse_models_context(&body), Some(1_048_576));
    }

    #[test]
    fn tracker_focuses_decode_over_prefill() {
        let mut t = Tracker::default();
        let st = StatusBody {
            maximum_context_tokens: 1048576,
            kv_page_tokens: 32,
            kv_pages_active: 7,
            drafted_tokens: 100,
            accepted_draft_tokens: 32,
            decode_batches: 20,
            decode_output_tokens: 50,
            cache_hit_ratio: 0.9,
            prefill_tps: 2400.0,
            active: vec![
                ActiveRequest {
                    id: "1".into(),
                    phase: "prefill".into(),
                    prompt_tokens: 500,
                    prompt_processed: 500,
                    generated_tokens: 0,
                    age_ms: 10.0,
                },
                ActiveRequest {
                    id: "2".into(),
                    phase: "decode".into(),
                    prompt_tokens: 33,
                    prompt_processed: 33,
                    generated_tokens: 165,
                    age_ms: 1200.0,
                },
            ],
            ..Default::default()
        };
        let s = t.observe(&st, 0);
        assert!(s.processing);
        assert_eq!(s.decoded, 165);
        assert_eq!(s.prompt_tokens, 33);
        assert_eq!(s.ctx_max, 1_048_576);
        assert_eq!(s.spec_types, "dflash2");
        assert_eq!(s.kv_tokens, Some(7 * 32));
        assert_eq!(s.slots_busy, 2);
        assert_eq!(s.n_slots, 2);
        assert_eq!(s.cache_hit_override, Some(0.9));
        let id = s.id_task;
        assert!(id > 0);

        // Idle replays the last focused row, not zeros.
        let idle = StatusBody {
            active: vec![],
            drafted_tokens: 100,
            ..Default::default()
        };
        let s = t.observe(&idle, 0);
        assert!(!s.processing);
        assert_eq!(s.decoded, 165);
        assert_eq!(s.prompt_tokens, 33);
        assert_eq!(s.id_task, id);
    }

    #[test]
    fn metrics_fallback_counts_the_growth() {
        let mut t = Tracker::default();
        let first = Scrape {
            decode_tokens_total: 1000,
            drafted_tokens_total: 500,
            accepted_draft_tokens_total: 160,
            decode_batches_total: 100,
            saw_cache_ratio: true,
            cache_hit_ratio: 0.87,
            ..Default::default()
        };
        let s = t.observe_metrics(&first, 4096);
        assert!(!s.processing); // base just latched: no growth yet
        assert_eq!(s.ctx_max, 4096);
        assert_eq!(s.spec_types, "dflash2");

        let later = Scrape {
            decode_tokens_total: 1120,
            ..first.clone()
        };
        let s = t.observe_metrics(&later, 4096);
        assert!(s.processing);
        assert_eq!(s.decoded, 120);
        assert_eq!(s.cache_hit_override, Some(0.87));
    }

    #[test]
    fn spec_counters_carry_the_dflash2_totals() {
        let st = StatusBody {
            drafted_tokens: 126_875,
            accepted_draft_tokens: 40_388,
            decode_batches: 18_801,
            decode_output_tokens: 59_237,
            ..Default::default()
        };
        let m = spec_of_status(&st).expect("spec");
        assert_eq!(m.draft_tokens, 126_875);
        assert_eq!(m.accepted, 40_388);
        assert_eq!(m.verify_steps, 18_801);
        assert_eq!(m.tokens_predicted, 59_237);
        // Before the first draft: nothing to show.
        assert!(spec_of_status(&StatusBody::default()).is_none());
        assert!(spec_of_scrape(&Scrape::default()).is_none());
    }
}
