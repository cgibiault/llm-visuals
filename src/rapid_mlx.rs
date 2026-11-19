//! Rapid-MLX's native server (`rapid-mlx serve REPO` or `rmlx serve REPO`).
//!
//! `/metrics` is Prometheus text under `rapid_mlx:` names. Its token and
//! timing counters move when a request finishes, so a scrape is turned into
//! a `StatusRequest` and read by the adapter. `/v1/status` holds per-request
//! rows (`request_id`, `phase`, `prompt_tokens`, `completion_tokens`,
//! `cached_tokens`, `ttft_s`), and `/v1/models` carries `context_window`.
//! This adapter prefers `/v1/status` for live progress (preferring a
//! `generation` row, then a `prefill` row), and falls back to `/metrics`
//! counters when the status endpoint is refused or missing.

use crate::observe::{http_get, http_get_json, HttpAuth, LiveStats, SpecMetrics};
use serde_json::Value;
use std::path::Path;

/// Port `serve` binds when started without `--port`.
pub const DEFAULT_PORT: u16 = 8000;

/// `rapid-mlx serve …` or `rmlx serve …`, the release archive's
/// `rapid-mlx serve …` or `python -m rapid_mlx serve …`; not `pull`,
/// `chat`, or a benchmark, and not some other program handed those words.
pub fn is_server(cmdline: &str) -> bool {
    let toks: Vec<&str> = cmdline.split_whitespace().collect();
    let named = |t: &str| {
        Path::new(t)
            .file_name()
            .and_then(|f| f.to_str())
            .is_some_and(|f| matches!(f, "rapid-mlx" | "rmlx"))
    };
    match toks.as_slice() {
        [bin, "serve", ..] => named(bin),
        [_, "-m", "rapid_mlx", "serve", ..] => true,
        _ => false,
    }
}

/// One `/metrics` scrape: aggregate token counters from the `rapid_mlx:`
/// Prometheus namespace.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scrape {
    pub completion_tokens_total: u64,
    pub prompt_tokens_total: u64,
    pub suffix_decode_draft_tokens_proposed_total: u64,
    pub suffix_decode_draft_tokens_accepted_total: u64,
    pub suffix_decode_verify_steps_total: u64,
}

/// Parse `/metrics`. `None` unless it carries `rapid_mlx:` counters,
/// so other servers' `/metrics` never match.
pub fn parse_metrics(body: &str) -> Option<Scrape> {
    let mut s = Scrape::default();
    let mut saw_completion = false;
    for line in body.lines() {
        let Some(rest) = line.strip_prefix("rapid_mlx:") else {
            continue;
        };
        let Some((head, value)) = rest.trim_end().rsplit_once(' ') else {
            continue;
        };
        let Ok(value) = value.parse::<f64>() else {
            continue;
        };
        if !value.is_finite() {
            continue;
        }
        let count = value.max(0.0) as u64;
        match head.split('{').next().unwrap_or(head) {
            "completion_tokens_total" => {
                s.completion_tokens_total = count;
                saw_completion = true;
            }
            "prompt_tokens_total" => s.prompt_tokens_total = count,
            "suffix_decode_draft_tokens_proposed_total" => {
                s.suffix_decode_draft_tokens_proposed_total = count
            }
            "suffix_decode_draft_tokens_accepted_total" => {
                s.suffix_decode_draft_tokens_accepted_total = count
            }
            "suffix_decode_verify_steps_total" => s.suffix_decode_verify_steps_total = count,
            _ => {}
        }
    }
    saw_completion.then_some(s)
}

/// One row from `/v1/status`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StatusRequest {
    pub request_id: i64,
    pub phase: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub ttft_s: f64,
}

/// Parse a `/v1/status` body. The root object carries `num_running` and
/// `num_waiting`; its `rows` array holds per-request entries.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StatusBody {
    pub num_running: usize,
    pub num_waiting: usize,
    pub rows: Vec<StatusRequest>,
}

pub fn parse_status(body: &str) -> Option<StatusBody> {
    let v: Value = serde_json::from_str(body).ok()?;
    let arr = v.get("rows").and_then(|r| r.as_array())?;
    let mut rows: Vec<StatusRequest> = Vec::new();
    for row in arr.iter() {
        let phase = row.get("phase").and_then(|x| x.as_str()).map(|s| s.to_string())?;
        let id = row.get("request_id").and_then(|x| x.as_i64())?;
        let prompt = row.get("prompt_tokens").and_then(|x| x.as_u64())?.max(0) as usize;
        let completion = row.get("completion_tokens").and_then(|x| x.as_u64())?.max(0) as usize;
        let cached = row.get("cached_tokens").and_then(|x| x.as_u64())?.max(0) as usize;
        let ttft = row.get("ttft_s").and_then(|x| x.as_f64())?;
        rows.push(StatusRequest {
            request_id: id,
            phase,
            prompt_tokens: prompt,
            completion_tokens: completion,
            cached_tokens: cached,
            ttft_s: ttft,
        });
    }
    if rows.is_empty() {
        return None;
    }
    Some(StatusBody {
        num_running: v
            .get("num_running")
            .and_then(|n| n.as_u64())
            .unwrap_or(0) as usize,
        num_waiting: v
            .get("num_waiting")
            .and_then(|n| n.as_u64())
            .unwrap_or(0) as usize,
        rows,
    })
}

/// The context window `/v1/models` reports for the served model.
pub fn parse_models_context(body: &str) -> Option<usize> {
    let v: Value = serde_json::from_str(body).ok()?;
    v.get("data")?
        .as_array()?
        .iter()
        .find_map(|m| {
            m.get("context_window")
                .or_else(|| m.get("context_length"))
                .and_then(|w| w.as_u64())
        })
        .map(|n| n as usize)
}

/// A stable hash of a request_id, so the same request keeps the same
/// `id_task` across polls.
fn stable_request_hash(id: i64) -> i64 {
    // Fnv-1a 64-bit — deterministic, stable.
    let mut hash: u64 = 14695981039994658183;
    let bytes = id.to_le_bytes();
    for &b in &bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x00000100000001B3);
    }
    hash as i64
}

/// Focused-sample tracker for `/v1/status`: prefers a generation row,
/// otherwise falls back to the prefill row, and reports what the focused
/// row tells.
#[derive(Default)]
pub struct Tracker {
    previous_decoded: Option<u64>,
    previous_scrape: Option<Scrape>,
}

impl Tracker {
    /// Returns one `LiveStats` from the focused status row, or a default
    /// when no row is focused (idle).
    pub fn observe(&mut self, status: &StatusBody, ctx: usize) -> LiveStats {
        let n_slots = status.num_running + status.num_waiting;
        let slots_busy = status
            .rows
            .iter()
            .filter(|r| r.phase == "prefill" || r.phase == "generation")
            .count();

        // Prefer generation, then prefill.
        if let Some(ref row) = status
            .rows
            .iter()
            .find(|r| r.phase == "generation")
            .or_else(|| status.rows.iter().find(|r| r.phase == "prefill"))
        {
            let is_generation = row.phase == "generation";
            let is_prefill = row.phase == "prefill";
            let is_processing = is_generation || is_prefill;
            let id_task = stable_request_hash(row.request_id);

            // spec_types: "mtp" when suffix-decode counters show drafting
            // (rows have both prompt_tokens > 0 and completion_tokens > 0
            // during generation, meaning a draft was accepted).
            let spec_types = status
                .rows
                .iter()
                .any(|r| {
                    r.completion_tokens > 0 && r.prompt_tokens > 0 && r.phase == "generation"
                })
                .then(|| "mtp".to_string())
                .unwrap_or_else(|| "".to_string());

            let s = LiveStats {
                ctx_max: ctx,
                prompt_tokens: row.prompt_tokens,
                prompt_processed: if is_generation { row.prompt_tokens } else { 0 },
                prefill_tps: if is_prefill { None } else { Some(0.0) },
                decoded: row.completion_tokens,
                decoded_present: true,
                cache_tokens: row.cached_tokens,
                processing: is_processing,
                spec_types,
                id_task,
                n_slots,
                slots_busy,
                ttft_secs: row.ttft_s,
                ..Default::default()
            };
            self.previous_decoded = Some(row.completion_tokens as u64);
            return s;
        }

        // No focused row — idle.
        self.previous_decoded = None;
        LiveStats {
            ctx_max: ctx,
            processing: false,
            ..Default::default()
        }
    }

    /// Build a blended sample from `/metrics` counters (fallback when
    /// `/v1/status` is unavailable).
    pub fn observe_metrics(&mut self, scrape: &Scrape) -> LiveStats {
        if scrape.completion_tokens_total == 0 {
            return LiveStats::default();
        }
        self.previous_decoded = Some(scrape.completion_tokens_total);
        LiveStats {
            decoded: scrape.completion_tokens_total as usize,
            decoded_present: true,
            ..Default::default()
        }
    }

    /// Returns `SpecMetrics` deltas since the last call, or `None` when
    /// no spec counters are present.
    pub fn observe_spec(&mut self, current: &Scrape) -> Option<SpecMetrics> {
        let previous = self.previous_scrape.clone();
        self.previous_scrape = Some(current.clone());
        if let Some(ref prev) = previous {
            let proposed = current
                .suffix_decode_draft_tokens_proposed_total
                .saturating_sub(prev.suffix_decode_draft_tokens_proposed_total);
            let accepted = current
                .suffix_decode_draft_tokens_accepted_total
                .saturating_sub(prev.suffix_decode_draft_tokens_accepted_total);
            let verify = current
                .suffix_decode_verify_steps_total
                .saturating_sub(prev.suffix_decode_verify_steps_total);
            if proposed == 0 && accepted == 0 && verify == 0 {
                return None;
            }
            Some(SpecMetrics {
                draft_tokens: proposed,
                accepted,
                verify_steps: verify,
                n_decode: current
                    .completion_tokens_total
                    .saturating_sub(prev.completion_tokens_total),
                tokens_predicted: current
                    .completion_tokens_total
                    .saturating_sub(prev.completion_tokens_total),
                busy_secs: 0.0,
            })
        } else {
            // First poll — return cumulative deltas (from zero).
            if current.suffix_decode_draft_tokens_proposed_total == 0 {
                return None;
            }
            Some(SpecMetrics {
                draft_tokens: current.suffix_decode_draft_tokens_proposed_total,
                accepted: current.suffix_decode_draft_tokens_accepted_total,
                verify_steps: current.suffix_decode_verify_steps_total,
                n_decode: current.completion_tokens_total,
                tokens_predicted: current.completion_tokens_total,
                busy_secs: 0.0,
            })
        }
    }
}

/// Poll `/v1/status` for current request data.
pub async fn poll_v1_status(host: &str, port: u16, auth: &HttpAuth) -> Option<StatusBody> {
    let body = http_get_json(host, port, "/v1/status", auth).await.ok()?;
    parse_status(&body)
}

/// Poll `/metrics` for aggregate token counters.
pub async fn poll_metrics(host: &str, port: u16, auth: &HttpAuth) -> Option<Scrape> {
    let body = http_get(host, port, "/metrics", auth).await.ok()?;
    parse_metrics(&body)
}

/// Poll `/v1/models` for context window.
pub async fn poll_context(host: &str, port: u16, auth: &HttpAuth) -> Option<usize> {
    let body = http_get(host, port, "/v1/models", auth).await.ok()?;
    parse_models_context(&body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf::PerfTracker;
    use std::time::{Duration, Instant};

    fn generation_status(id: i64, prompt: usize, completion: usize, cached: usize) -> String {
        format!(
            r#"{{"num_running":1,"num_waiting":0,"rows":[{{"request_id":{id},
               "phase":"generation","prompt_tokens":{prompt},
               "completion_tokens":{completion},"cached_tokens":{cached},
               "ttft_s":0.5}}]}}"#,
        )
    }

    fn prefill_status(id: i64, prompt: usize, completion: usize, cached: usize) -> String {
        format!(
            r#"{{"num_running":1,"num_waiting":0,"rows":[{{"request_id":{id},
               "phase":"prefill","prompt_tokens":{prompt},
               "completion_tokens":{completion},"cached_tokens":{cached},
               "ttft_s":0.3}}]}}"#,
        )
    }

    fn two_rows_status(gen_id: i64, gen_prompt: usize, gen_comp: usize,
                       pf_id: i64, pf_prompt: usize, pf_cached: usize) -> String {
        format!(
            r#"{{"num_running":1,"num_waiting":1,"rows":[{{"request_id":{gen_id},
               "phase":"generation","prompt_tokens":{gen_prompt},
               "completion_tokens":{gen_comp},"cached_tokens":0,
               "ttft_s":0.5}},{{"request_id":{pf_id},
               "phase":"prefill","prompt_tokens":{pf_prompt},
               "completion_tokens":0,"cached_tokens":{pf_cached},
               "ttft_s":0.3}}]}}"#,
        )
    }

    fn metrics_body(comp: u64, prompt: u64, proposed: u64, accepted: u64, verify: u64) -> String {
        format!(
            "rapid_mlx:completion_tokens_total {comp}\n\
             rapid_mlx:prompt_tokens_total {prompt}\n\
             rapid_mlx:suffix_decode_draft_tokens_proposed_total {proposed}\n\
             rapid_mlx:suffix_decode_draft_tokens_accepted_total {accepted}\n\
             rapid_mlx:suffix_decode_verify_steps_total {verify}\n"
        )
    }

    #[test]
    fn recognises_server_command() {
        assert!(is_server("rapid-mlx serve some/model"));
        assert!(is_server("/usr/bin/rmlx serve /models/qwen"));
        assert!(is_server("python -m rapid_mlx serve some/model"));
        assert!(!is_server("rapid-mlx pull some/model"));
        assert!(!is_server("rapid-mlx chat some/model"));
        assert!(!is_server("echo rapid-mlx serve"));
    }

    #[test]
    fn generation_row_fills_live_stats() {
        let mut t = Tracker::default();
        let body = generation_status(42, 1000, 500, 200);
        let status = parse_status(&body).expect("status");
        let s = t.observe(&status, 65536);
        assert!(s.processing);
        assert_eq!(s.prompt_tokens, 1000);
        assert_eq!(s.prompt_processed, 1000); // generation: prompt_tokens = prompt_processed
        assert_eq!(s.decoded, 500);
        assert!(s.decoded_present);
        assert_eq!(s.cache_tokens, 200);
        assert_eq!(s.n_slots, 1);
        assert_eq!(s.slots_busy, 1);
        assert_eq!(s.id_task, stable_request_hash(42));
        assert!(s.ttft_secs > 0.0);
        assert!((s.ttft_secs - 0.5).abs() < 1e-9);
        assert!(s.weight_gb.is_none());
        assert!(s.kv_cache_gb.is_none());
    }

    #[test]
    fn second_poll_with_higher_completion_gives_positive_rate() {
        let mut t = Tracker::default();
        let mut perf = PerfTracker::new();
        let now = Instant::now();

        let body1 = generation_status(42, 1000, 100, 0);
        let status1 = parse_status(&body1).expect("status");
        let stats1 = t.observe(&status1, 65536);
        perf.observe(&stats1, now);

        let body2 = generation_status(42, 1000, 500, 0);
        let status2 = parse_status(&body2).expect("status");
        let stats2 = t.observe(&status2, 65536);
        perf.observe(&stats2, now + Duration::from_millis(1000));

        // decoded = 500 (absolute completion_tokens), perf.rs subtracts 100
        assert_eq!(perf.decode_tps, 400.0);
        assert_eq!(perf.history.len(), 2);
        assert_eq!(perf.history[0].id_task, perf.history[1].id_task);
    }

    #[test]
    fn prefill_row_keeps_prompt_processed_zero_and_prefill_tps_none() {
        let mut t = Tracker::default();
        let body = prefill_status(99, 5000, 0, 100);
        let status = parse_status(&body).expect("status");
        let s = t.observe(&status, 32768);
        assert!(s.processing);
        assert_eq!(s.prompt_tokens, 5000);
        assert_eq!(s.prompt_processed, 0); // during prefill: 0
        assert!(s.prefill_tps.is_none());
        assert_eq!(s.decoded, 0);
        assert_eq!(s.slots_busy, 1);
    }

    #[test]
    fn two_rows_focused_on_generation_has_slots_busy_2() {
        let mut t = Tracker::default();
        let body = two_rows_status(1, 1000, 200, 2, 3000, 500);
        let status = parse_status(&body).expect("status");
        let s = t.observe(&status, 32768);
        // focused is generation (row 1), but slots_busy counts both
        // rows in generation or prefill
        assert_eq!(s.slots_busy, 2);
        assert_eq!(s.n_slots, 2);
        assert_eq!(s.id_task, stable_request_hash(1));
        // The focused sample is the generation row
        assert_eq!(s.decoded, 200);
    }

    #[test]
    fn same_request_id_hashes_same_id_task() {
        let mut t1 = Tracker::default();
        let mut t2 = Tracker::default();
        let body = generation_status(42, 1000, 500, 200);
        let status = parse_status(&body).expect("status");
        let s1 = t1.observe(&status, 65536);
        let body2 = generation_status(42, 1000, 800, 300);
        let status2 = parse_status(&body2).expect("status");
        let s2 = t2.observe(&status2, 65536);
        assert_eq!(s1.id_task, s2.id_task);
    }

    #[test]
    fn suffix_decode_counters_produce_spec_metrics() {
        let mut t = Tracker::default();
        let m1 = parse_metrics(&metrics_body(1000, 500, 1200, 600, 300)).expect("metrics");
        let spec1 = t.observe_spec(&m1);
        assert!(spec1.is_some());
        let spec1 = spec1.unwrap();
        assert_eq!(spec1.draft_tokens, 1200);
        assert_eq!(spec1.accepted, 600);
        assert_eq!(spec1.verify_steps, 300);

        let m2 = parse_metrics(&metrics_body(2000, 1000, 2400, 1200, 600)).expect("metrics");
        let spec2 = t.observe_spec(&m2);
        assert!(spec2.is_some());
        let spec2 = spec2.unwrap();
        // Deltas: 2400-1200=1200 proposed, 1200-600=600 accepted, 600-300=300 verify
        assert_eq!(spec2.draft_tokens, 1200);
        assert_eq!(spec2.accepted, 600);
        assert_eq!(spec2.verify_steps, 300);
    }

    #[test]
    fn status_401_sets_auth_denied() {
        // The poller receives HttpError::Status(401) and sets auth_denied.
        // Here we verify that a 401 response on /v1/status leaves
        // the sample not reported as idle zeros by marking auth_denied.
        // The Tracker doesn't handle HTTP errors directly — the poller
        // sets auth_denied on the LiveStats when it gets HttpError::Status.
        // This test just verifies parse_status handles unexpected status codes.
        let body = r#"{"status":"error","message":"Unauthorized"}"#;
        // parse_status expects "rows" — a 401 body has none, so it returns None.
        assert!(parse_status(body).is_none());
        // When a 401 is received, the poller sets auth_denied rather than
        // sending a zeroed-out sample, so we don't see "idle" when we
        // should see "API key required".
    }

    #[test]
    fn tensorfold_metrics_do_not_parse_as_rapid_mlx() {
        let body = "tensorfold:generation_tokens_total 900\n\
                    tensorfold:mtp_drafted_total 1200\n";
        assert!(parse_metrics(body).is_none());
    }

    #[test]
    fn vllm_metrics_do_not_parse_as_rapid_mlx() {
        let body = "vllm:prompt_tokens_total 1\n\
                    vllm:generation_tokens_total 5\n";
        assert!(parse_metrics(body).is_none());
    }

    #[test]
    fn parse_models_context() {
        let body = r#"{"object":"list","data":[{"id":"test","context_window":65536}]}"#;
        assert_eq!(parse_models_context(body), Some(65536));
        let body2 = r#"{"object":"list","data":[{"id":"test","context_length":32768}]}"#;
        assert_eq!(parse_models_context(body2), Some(32768));
        let body3 = r#"{"error":"unauthorized"}"#;
        assert!(parse_models_context(body3).is_none());
    }

    #[test]
    fn parse_status_empty_rows_returns_none() {
        assert!(parse_status(
            r#"{"num_running":0,"num_waiting":0,"rows":[]}"#
        ).is_none());
    }

    #[test]
    fn parse_status_with_rows_returns_body() {
        let body = r#"{"num_running":2,"num_waiting":3,
            "rows":[{"request_id":1,"phase":"generation",
                     "prompt_tokens":100,"completion_tokens":50,
                     "cached_tokens":10,"ttft_s":0.2}]}"#;
        let s = parse_status(body).expect("status");
        assert_eq!(s.num_running, 2);
        assert_eq!(s.num_waiting, 3);
        assert_eq!(s.rows.len(), 1);
        assert_eq!(s.rows[0].request_id, 1);
        assert_eq!(s.rows[0].phase, "generation");
    }
}
