//! Keybind-triggered fixed-duration frame-time benchmark logger (`F11`).
//!
//! Pressing `F11` while the game window has focus starts a fixed-duration capture
//! (10 seconds by default, configurable via `LARP_BENCH_SECS`) tagged with the arm
//! name from `LARP_BENCH_ARM`. During capture, every presented frame's exact
//! present-to-present interval is recorded without heap allocation on the present
//! path, and a compact top-center status banner shows the countdown. When the
//! window completes, a background thread writes per-frame frametimes to
//! `bench-<arm>-<epoch>.csv`, appends a summary row to `bench-summary.csv` inside
//! `LARP_BENCH_DIR` (or `.`), and logs the summary at INFO.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::overlay::{Band, Panel, Row, Span, Tone};

/// Virtual-key code for `F11` (unused by `larp` and the title).
const VK_F11: i32 = 0x7A;
/// Minimum interval between `GetAsyncKeyState` polls while idle.
const POLL_EVERY_MS: u64 = 50;
/// How often the on-screen countdown banner refreshes while recording.
const BANNER_REFRESH: Duration = Duration::from_millis(250);
/// How long the completion banner stays visible before auto-hiding.
const DONE_BANNER_TTL: Duration = Duration::from_secs(6);

/// Swap-chain presents counted on all paths (title + generated frames).
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// Records one swap-chain present (for FG output FPS accounting).
pub(crate) fn presented() {
    PRESENTS.fetch_add(1, Ordering::Relaxed);
}

/// Configuration loaded once from `LARP_BENCH_*` environment variables.
struct Config {
    arm: String,
    dir: PathBuf,
    duration: Duration,
}

fn parse_duration_secs(raw: Option<&str>) -> Duration {
    let secs = raw
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|s| s.clamp(1, 600))
        .unwrap_or(10);
    Duration::from_secs(secs)
}

fn sanitize_arm(raw: Option<&str>) -> String {
    let trimmed = raw.unwrap_or("").trim();
    if trimmed.is_empty() {
        return "default".to_string();
    }
    let clean: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        "default".to_string()
    } else {
        clean
    }
}

fn config() -> &'static Config {
    static CFG: OnceLock<Config> = OnceLock::new();
    CFG.get_or_init(|| {
        let arm = sanitize_arm(std::env::var("LARP_BENCH_ARM").ok().as_deref());
        let dir = std::env::var("LARP_BENCH_DIR")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let duration = parse_duration_secs(std::env::var("LARP_BENCH_SECS").ok().as_deref());
        tracing::info!(
            arm = %arm,
            dir = %dir.display(),
            secs = duration.as_secs(),
            "bench: F11 benchmark logger ready"
        );
        Config { arm, dir, duration }
    })
}

#[derive(Clone, Copy, Debug)]
struct SecondSample {
    prep_ms: f64,
    gpu_wait_ms: f64,
    draws: f64,
    busy_pct: Option<f64>,
    dropped: f64,
}

struct ActiveRun {
    started: Instant,
    last_banner: Instant,
    start_presents: u64,
    intervals_us: Vec<u32>,
    seconds: Vec<SecondSample>,
}

enum State {
    Idle,
    Recording(ActiveRun),
    ShowingBanner { until: Instant },
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static HELD: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<State> = Mutex::new(State::Idle);

/// Polls `F11` while our game window is focused, at most every [`POLL_EVERY_MS`].
fn poll_f11() -> bool {
    static START: OnceLock<Instant> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1;
    let last = LAST.load(Ordering::Relaxed);
    if last != 0 && now.saturating_sub(last) < POLL_EVERY_MS {
        return false;
    }
    LAST.store(now, Ordering::Relaxed);

    #[cfg(windows)]
    {
        use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
        use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
        let mut pid = 0u32;
        // SAFETY: read-only Win32 foreground window and key-state queries.
        let ours = unsafe {
            let window = GetForegroundWindow();
            !window.is_invalid()
                && GetWindowThreadProcessId(window, Some(&mut pid)) != 0
                && pid == std::process::id()
        };
        if !ours {
            HELD.store(false, Ordering::Relaxed);
            return false;
        }
        // SAFETY: plain read of the current async state of VK_F11.
        let down = unsafe { GetAsyncKeyState(VK_F11) } as u16 & 0x8000 != 0;
        let was = HELD.swap(down, Ordering::AcqRel);
        down && !was
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn fg_multiplier_if_streamline() -> Option<u32> {
    if crate::slfg::live() {
        let n = crate::slfg::shown_per_frame();
        if n > 1 {
            return Some(n);
        }
    }
    None
}

fn banner(title: String, detail: String, accent: Tone) -> Panel {
    Panel {
        columns: 56,
        rows: vec![
            Row {
                band: Band::Title,
                spans: vec![Span { column: 0, text: title, tone: accent }],
            },
            Row {
                band: Band::Plain,
                spans: vec![Span { column: 0, text: detail, tone: Tone::Value }],
            },
        ],
    }
    .fit(40)
}

/// Summary statistics computed over one completed benchmark window.
#[derive(Debug, Clone, PartialEq)]
struct Summary {
    epoch_secs: u64,
    arm: String,
    duration_s: f64,
    frames: usize,
    base_fps: f64,
    fg_fps: f64,
    fps_1pct_low: f64,
    fps_01pct_low: f64,
    ft_avg_ms: f64,
    ft_med_ms: f64,
    ft_p95_ms: f64,
    ft_p99_ms: f64,
    ft_max_ms: f64,
    prep_ms_avg: f64,
    gpu_wait_ms_avg: f64,
    draws_avg: f64,
    card_busy_pct_avg: f64,
    dropped_avg: f64,
}

fn percentile_ms(sorted_us: &[u32], q: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    let idx = (((sorted_us.len() - 1) as f64) * q).round() as usize;
    f64::from(sorted_us[idx.min(sorted_us.len() - 1)]) / 1000.0
}

fn low_fps(sorted_us: &[u32], slowest_fraction: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    let n = ((sorted_us.len() as f64) * slowest_fraction).ceil().max(1.0) as usize;
    let n = n.min(sorted_us.len());
    let tail = &sorted_us[sorted_us.len() - n..];
    let sum_us: u64 = tail.iter().map(|&v| u64::from(v)).sum();
    let avg_ms = (sum_us as f64) / (n as f64) / 1000.0;
    if avg_ms > 0.0 { 1000.0 / avg_ms } else { 0.0 }
}

fn compute_summary(
    arm: &str,
    epoch_secs: u64,
    elapsed_s: f64,
    intervals_us: &[u32],
    presents_delta: u64,
    slfg_mult: Option<u32>,
    seconds: &[SecondSample],
) -> Summary {
    let frames = intervals_us.len();
    let base_fps = if elapsed_s > 0.0 { frames as f64 / elapsed_s } else { 0.0 };
    let fg_fps = if let Some(mult) = slfg_mult {
        base_fps * f64::from(mult)
    } else if elapsed_s > 0.0 && presents_delta > 0 {
        presents_delta as f64 / elapsed_s
    } else {
        base_fps
    };

    let mut sorted = intervals_us.to_vec();
    sorted.sort_unstable();
    let sum_us: u64 = sorted.iter().map(|&v| u64::from(v)).sum();
    let ft_avg_ms = if frames > 0 { (sum_us as f64) / (frames as f64) / 1000.0 } else { 0.0 };
    let ft_med_ms = percentile_ms(&sorted, 0.50);
    let ft_p95_ms = percentile_ms(&sorted, 0.95);
    let ft_p99_ms = percentile_ms(&sorted, 0.99);
    let ft_max_ms = percentile_ms(&sorted, 1.00);
    let fps_1pct_low = low_fps(&sorted, 0.01);
    let fps_01pct_low = low_fps(&sorted, 0.001);

    let mean = |f: fn(&SecondSample) -> f64| -> f64 {
        if seconds.is_empty() {
            0.0
        } else {
            seconds.iter().map(f).sum::<f64>() / (seconds.len() as f64)
        }
    };
    let busy_vals: Vec<f64> = seconds.iter().filter_map(|s| s.busy_pct).collect();
    let card_busy_pct_avg = if busy_vals.is_empty() {
        0.0
    } else {
        busy_vals.iter().sum::<f64>() / (busy_vals.len() as f64)
    };

    Summary {
        epoch_secs,
        arm: arm.to_string(),
        duration_s: elapsed_s,
        frames,
        base_fps,
        fg_fps,
        fps_1pct_low,
        fps_01pct_low,
        ft_avg_ms,
        ft_med_ms,
        ft_p95_ms,
        ft_p99_ms,
        ft_max_ms,
        prep_ms_avg: mean(|s| s.prep_ms),
        gpu_wait_ms_avg: mean(|s| s.gpu_wait_ms),
        draws_avg: mean(|s| s.draws),
        card_busy_pct_avg,
        dropped_avg: mean(|s| s.dropped),
    }
}

const SUMMARY_HEADER: &str = "utc_epoch,arm,duration_s,frames,base_fps,fg_fps,fps_1pct_low,fps_01pct_low,ft_avg_ms,ft_med_ms,ft_p95_ms,ft_p99_ms,ft_max_ms,prep_ms_avg,gpu_wait_ms_avg,draws_avg,card_busy_pct_avg,dropped_avg,per_frame_csv";

fn write_results(dir: &Path, summary: &Summary, intervals_us: &[u32]) -> std::io::Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let file_name = format!("bench-{}-{}.csv", summary.arm, summary.epoch_secs);
    let frame_path = dir.join(&file_name);
    {
        let mut f = fs::File::create(&frame_path)?;
        writeln!(f, "frame_idx,dt_ms,inst_fps")?;
        for (i, &us) in intervals_us.iter().enumerate() {
            let ms = f64::from(us) / 1000.0;
            let fps = if ms > 0.0 { 1000.0 / ms } else { 0.0 };
            writeln!(f, "{},{:.3},{:.2}", i + 1, ms, fps)?;
        }
    }
    let summary_path = dir.join("bench-summary.csv");
    let need_header = !summary_path.exists()
        || fs::metadata(&summary_path).map(|m| m.len() == 0).unwrap_or(true);
    let mut sf = OpenOptions::new().create(true).append(true).open(&summary_path)?;
    if need_header {
        writeln!(sf, "{SUMMARY_HEADER}")?;
    }
    writeln!(
        sf,
        "{},{},{:.3},{},{:.2},{:.2},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{:.1},{:.1},{:.2},{}",
        summary.epoch_secs,
        summary.arm,
        summary.duration_s,
        summary.frames,
        summary.base_fps,
        summary.fg_fps,
        summary.fps_1pct_low,
        summary.fps_01pct_low,
        summary.ft_avg_ms,
        summary.ft_med_ms,
        summary.ft_p95_ms,
        summary.ft_p99_ms,
        summary.ft_max_ms,
        summary.prep_ms_avg,
        summary.gpu_wait_ms_avg,
        summary.draws_avg,
        summary.card_busy_pct_avg,
        summary.dropped_avg,
        file_name,
    )?;
    Ok(frame_path)
}

/// Called once per title present from `host::Meter::frame`.
pub(crate) fn frame(dt_us: Option<u32>) {
    // Lazily initialize config once so startup log confirms F11 is ready.
    let cfg = config();
    let pressed = poll_f11();
    if !pressed && !ACTIVE.load(Ordering::Relaxed) {
        return;
    }

    let now = Instant::now();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());

    if pressed {
        match &*state {
            State::Recording(_) => {
                *state = State::ShowingBanner { until: now + Duration::from_secs(2) };
                ACTIVE.store(true, Ordering::Release);
                crate::overlay::show_at_top(banner(
                    format!("BENCH [{}] CANCELLED", cfg.arm),
                    "Press F11 again when ready to record".to_string(),
                    Tone::Later,
                ));
                tracing::info!(arm = %cfg.arm, "bench: recording cancelled by F11");
                return;
            }
            State::Idle | State::ShowingBanner { .. } => {
                let run = ActiveRun {
                    started: now,
                    last_banner: now,
                    start_presents: PRESENTS.load(Ordering::Relaxed),
                    intervals_us: Vec::with_capacity(2048),
                    seconds: Vec::with_capacity(cfg.duration.as_secs() as usize + 2),
                };
                *state = State::Recording(run);
                ACTIVE.store(true, Ordering::Release);
                crate::overlay::show_at_top(banner(
                    format!("BENCH [{}] RECORDING  {:.1}s left", cfg.arm, cfg.duration.as_secs_f64()),
                    "frames: 0   F11 to cancel".to_string(),
                    Tone::Now,
                ));
                tracing::info!(
                    arm = %cfg.arm,
                    secs = cfg.duration.as_secs(),
                    "bench: started F11 capture"
                );
                return;
            }
        }
    }

    match &mut *state {
        State::Idle => {
            ACTIVE.store(false, Ordering::Release);
        }
        State::ShowingBanner { until } => {
            if now >= *until {
                *state = State::Idle;
                ACTIVE.store(false, Ordering::Release);
                crate::overlay::hide_top();
            }
        }
        State::Recording(run) => {
            if let Some(us) = dt_us {
                run.intervals_us.push(us);
            }
            let elapsed = now.saturating_duration_since(run.started);
            if elapsed >= cfg.duration {
                let elapsed_s = elapsed.as_secs_f64();
                let presents_delta = PRESENTS
                    .load(Ordering::Relaxed)
                    .saturating_sub(run.start_presents);
                let intervals_us = std::mem::take(&mut run.intervals_us);
                let seconds = std::mem::take(&mut run.seconds);
                let epoch_secs = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let summary = compute_summary(
                    &cfg.arm,
                    epoch_secs,
                    elapsed_s,
                    &intervals_us,
                    presents_delta,
                    fg_multiplier_if_streamline(),
                    &seconds,
                );
                let title = format!(
                    "BENCH [{}] SAVED ({:.1}s, {} frames)",
                    summary.arm, summary.duration_s, summary.frames
                );
                let detail = format!(
                    "{:.2} fps (FG {:.1}) | 1% {:.1} | med {:.1}ms | prep {:.1}ms",
                    summary.base_fps,
                    summary.fg_fps,
                    summary.fps_1pct_low,
                    summary.ft_med_ms,
                    summary.prep_ms_avg,
                );
                *state = State::ShowingBanner { until: now + DONE_BANNER_TTL };
                drop(state);
                crate::overlay::show_at_top(banner(title, detail, Tone::Now));

                tracing::info!(
                    arm = %summary.arm,
                    duration_s = format_args!("{:.2}", summary.duration_s),
                    frames = summary.frames,
                    base_fps = format_args!("{:.2}", summary.base_fps),
                    fg_fps = format_args!("{:.2}", summary.fg_fps),
                    fps_1pct_low = format_args!("{:.2}", summary.fps_1pct_low),
                    fps_01pct_low = format_args!("{:.2}", summary.fps_01pct_low),
                    ft_med_ms = format_args!("{:.2}", summary.ft_med_ms),
                    ft_p95_ms = format_args!("{:.2}", summary.ft_p95_ms),
                    ft_p99_ms = format_args!("{:.2}", summary.ft_p99_ms),
                    ft_max_ms = format_args!("{:.2}", summary.ft_max_ms),
                    prep_ms = format_args!("{:.2}", summary.prep_ms_avg),
                    draws = format_args!("{:.0}", summary.draws_avg),
                    card_busy_pct = format_args!("{:.1}", summary.card_busy_pct_avg),
                    dropped = format_args!("{:.2}", summary.dropped_avg),
                    "bench: completed F11 capture"
                );

                let dir = cfg.dir.clone();
                let _ = std::thread::Builder::new()
                    .name("larp-bench-io".into())
                    .spawn(move || {
                        if let Err(e) = write_results(&dir, &summary, &intervals_us) {
                            tracing::warn!(error = %e, dir = %dir.display(), "bench: failed writing CSV");
                        }
                    });
            } else if now.saturating_duration_since(run.last_banner) >= BANNER_REFRESH {
                run.last_banner = now;
                let left = cfg.duration.saturating_sub(elapsed).as_secs_f64();
                let n = run.intervals_us.len();
                let cur_fps = if elapsed.as_secs_f64() > 0.05 {
                    n as f64 / elapsed.as_secs_f64()
                } else {
                    0.0
                };
                let fg_str = match fg_multiplier_if_streamline() {
                    Some(m) => format!(" (FG {:.1})", cur_fps * f64::from(m)),
                    None => String::new(),
                };
                let title = format!("BENCH [{}] RECORDING  {:.1}s left", cfg.arm, left);
                let detail = format!("frames: {n}   avg: {cur_fps:.1} fps{fg_str}   F11 cancel");
                drop(state);
                crate::overlay::show_at_top(banner(title, detail, Tone::Now));
            }
        }
    }
}

/// Called once per second from `host::Meter::frame` with the last second's metrics.
pub(crate) fn second(
    prep_ms: f64,
    gpu_wait_ms: f64,
    draws: f64,
    busy_pct: Option<f64>,
    dropped: f64,
) {
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let State::Recording(run) = &mut *state {
        run.seconds.push(SecondSample {
            prep_ms,
            gpu_wait_ms,
            draws,
            busy_pct,
            dropped,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_duration_defaults_to_ten_and_clamps() {
        assert_eq!(parse_duration_secs(None), Duration::from_secs(10));
        assert_eq!(parse_duration_secs(Some("")), Duration::from_secs(10));
        assert_eq!(parse_duration_secs(Some("0")), Duration::from_secs(1));
        assert_eq!(parse_duration_secs(Some("15")), Duration::from_secs(15));
        assert_eq!(parse_duration_secs(Some("9999")), Duration::from_secs(600));
    }

    #[test]
    fn sanitize_arm_keeps_safe_filename_characters() {
        assert_eq!(sanitize_arm(None), "default");
        assert_eq!(sanitize_arm(Some(" arm-b ")), "arm-b");
        assert_eq!(sanitize_arm(Some("arm c/1")), "arm_c_1");
    }

    #[test]
    fn compute_summary_calculates_fps_percentiles_and_lows() {
        // 99 frames at 40ms (25 fps) + 1 hitch at 100ms (10 fps) over 4.06s.
        let mut intervals = vec![40_000u32; 99];
        intervals.push(100_000u32);
        let seconds = vec![
            SecondSample { prep_ms: 6.0, gpu_wait_ms: 0.0, draws: 5000.0, busy_pct: Some(92.0), dropped: 0.0 },
            SecondSample { prep_ms: 8.0, gpu_wait_ms: 1.0, draws: 6000.0, busy_pct: Some(96.0), dropped: 1.0 },
        ];
        let s = compute_summary("arm-b", 12345, 4.06, &intervals, 100, Some(2), &seconds);
        assert_eq!(s.frames, 100);
        assert!((s.base_fps - (100.0 / 4.06)).abs() < 0.01);
        assert!((s.fg_fps - (200.0 / 4.06)).abs() < 0.01);
        assert!((s.ft_med_ms - 40.0).abs() < 0.01);
        assert!((s.ft_max_ms - 100.0).abs() < 0.01);
        // Slowest 1% of 100 frames is 1 frame (100ms) -> 10.0 fps.
        assert!((s.fps_1pct_low - 10.0).abs() < 0.01);
        assert!((s.prep_ms_avg - 7.0).abs() < 0.01);
        assert!((s.draws_avg - 5500.0).abs() < 0.01);
        assert!((s.card_busy_pct_avg - 94.0).abs() < 0.01);
    }

    #[test]
    fn write_results_creates_per_frame_and_summary_csvs() {
        let dir = std::env::temp_dir().join(format!("larp-bench-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let intervals = vec![40_000u32, 42_000u32, 38_000u32];
        let s = compute_summary("arm-a", 1700000001, 0.12, &intervals, 6, Some(2), &[]);
        let frame_path = write_results(&dir, &s, &intervals).expect("write csv");
        assert!(frame_path.exists());
        let summary_text = fs::read_to_string(dir.join("bench-summary.csv")).expect("read summary");
        let lines: Vec<&str> = summary_text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], SUMMARY_HEADER);
        assert!(lines[1].contains(",arm-a,"));
        let _ = fs::remove_dir_all(&dir);
    }
}
