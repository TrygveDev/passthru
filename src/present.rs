//! The presenter thread: takes raw captured frames, decodes them on the GPU and shows them in
//! our own layer under gpui's, with optional frame generation ("smooth" in the controls).
//!
//! With smoothing off, every frame is uploaded, decoded and presented at once.
//!
//! With smoothing on: a 30 fps game on a 60 Hz card arrives as every picture twice.
//! Repeats are dropped, the time each picture was on screen is tracked,
//! and that time is filled with generated frames at the target rate, presented on whole
//! refreshes of the display. Interpolation needs the next real picture first, so the
//! picture runs one step behind: about +17 ms for 30 -> 60, +25 ms for
//! 30 -> 120, +8 ms for 60 -> 120 (plus up to one refresh to line up with the display).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rayon::prelude::*;
use windows::Win32::Foundation::{HANDLE, HWND, RECT};
use windows::Win32::Graphics::Dwm::{DWM_TIMING_INFO, DwmGetCompositionTimingInfo};
use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow};
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows::Win32::System::Threading::{
    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateEventW, CreateWaitableTimerExW, SetEvent, SetWaitableTimer,
    TIMER_ALL_ACCESS, WaitForMultipleObjects,
};
use windows::Win32::UI::WindowsAndMessaging::GetClientRect;

use crate::gpu::{Decoding, Frames, Gpu, Swap, Timer};
use crate::quality::{self, Governor, Plan, Quality, Work};
use crate::telemetry::{self, Ev, FrameKind};
use crate::upscale::Upscaler;
use crate::video::VideoShared;

/// Most frames made per picture (8 covers 30 fps -> 240, 15 fps -> 120).
const MAX_STEPS: u32 = 8;
/// Pictures held longer than this many card frames are a pause, not the game's frame rate.
const MAX_CADENCE: u32 = 4;
/// No frame for this long: show black (the UI says "No signal").
const SIGNAL_TIMEOUT: Duration = Duration::from_millis(1000);
/// Frames are presented this far into a refresh (a share of it) after a vblank, measured on
/// the real vblanks (`Vsync`). Test sessions at 240 Hz: presents 1-2.75 ms after a vblank
/// reach the screen at the next one 97-98% of the time; from 3 ms on DWM has already composed
/// it and they slip a refresh (21% at 3.25 ms, 50% at 3.5). Early in the refresh leaves the
/// most room for the scheduler's lateness and the draw.
const PRESENT_PHASE: f64 = 0.15;
/// The draw follows interpolation on the same GPU queue. Even if the usual
/// submission time has passed, we can still make this refresh when the GPU
/// will finish before composition. Keep the last 30% for the draw and DWM.
fn first_present(next: Instant, period: Duration, ready: Instant) -> Instant {
    let phase = period.mul_f64(PRESENT_PHASE);
    let overlap = period.mul_f64(0.70 - PRESENT_PHASE).min(Duration::from_millis(5));
    let mut at = next - period + phase;
    while at + overlap < ready {
        at += period;
    }
    // When estimating a deferred picture's original opportunity, the
    // reference vblank can be several refreshes ahead of that opportunity.
    while at + overlap >= ready + period {
        at -= period;
    }
    at
}
/// A new picture waits while a present is due within its GPU work plus this (see `run`).
const DEFER_MARGIN: Duration = Duration::from_millis(2);
/// How long every pair must have had a refresh to spare before the grid moves one earlier (see
/// `Grid`): at first and at least, at most (it backs off when moving proved too eager), and how
/// soon after moving a late pair counts as that move's fault.
const PATIENCE: Duration = Duration::from_millis(300);
const MOST_PATIENCE: Duration = Duration::from_secs(4);
const BLAME: Duration = Duration::from_secs(10);
/// More room than a step and this many refreshes is the game's hiccup, caught up at once.
const HICCUP: i64 = 3;
/// Captured frames that may wait for the presenter. Normally none or one does; but Present can
/// block for seconds while Windows isn't taking the window's frames, and with no limit every
/// captured frame piled up behind it (320 MB a second at 1440p60, some 750 at 4K60) and was
/// then played back late. Past this, new frames are dropped.
const BACKLOG: usize = 8;
/// The last of the wait before a present is spun, not slept: Windows' timers wake up to half a
/// millisecond late (0.27 ms at the median), and that's delay on every frame.
const SPIN: Duration = Duration::from_micros(400);
/// While a pair's GPU work runs, how often to look whether it's done: its time is what the next
/// pair's first frame is scheduled after, so seeing it late is delay too.
const FENCE_POLL: Duration = Duration::from_micros(100);
/// How long a pair's GPU work (motion and its generated frames) is assumed to take before
/// it has been measured.
const GPU_GUESS: Duration = Duration::from_millis(8);

/// A captured frame, either a native sample or packed NV12, YUY2 or top-down BGRA.
pub struct RawFrame {
    pub data: Vec<u8>,
    pub native: Option<crate::video::NativeSample>,
    pub w: u32,
    pub h: u32,
    pub decode: Decoding,
    pub at: Instant,
    /// The card frame's number (test sessions match it to `capture.csv`).
    pub seq: u64,
    /// Time spent copying it out of the capture buffer.
    pub copy_us: u32,
    /// The capture mode's frame rate.
    pub fps: f32,
}

/// A card frame without its pixels, kept with them until the presenter is done (test
/// sessions record it then).
#[derive(Clone, Copy)]
struct RawInfo {
    seq: u64,
    at: Instant,
    copy_us: u32,
    w: u32,
    h: u32,
    layout: crate::video::Layout,
    fps: f32,
}

impl RawFrame {
    fn info(&self) -> RawInfo {
        RawInfo {
            seq: self.seq,
            at: self.at,
            copy_us: self.copy_us,
            w: self.w,
            h: self.h,
            layout: self.decode.layout,
            fps: self.fps,
        }
    }
}

/// State shared with the capture thread and the UI.
pub struct Shared {
    /// Smoothing target in frames per second (0 = off).
    pub target: AtomicU32,
    /// Detected picture rate of the source while smoothing, as f32 bits (0 = unknown).
    pub content_fps: AtomicU32,
    /// The GPU layer is up and drawing the video (the UI then draws only the controls).
    pub ready: AtomicBool,
    /// The window to draw under, once it exists.
    pub hwnd: OnceLock<isize>,
    /// Print rate and pacing every few seconds.
    pub stats: AtomicBool,
    /// Whole-run summary after warm-up, for `--exit-after`.
    pub summary: Mutex<String>,
    /// Upscale with RTX Video Super Resolution when it's running.
    pub rtx: AtomicBool,
    /// How the last frame was scaled (a `Scaling`).
    pub scaling: AtomicU8,
    /// Measure motion with the optical flow hardware where available (an experiment, see
    /// `gpu::flow_method`), and whether it's in use: 0 not smoothing yet, 1 shader, 2 hardware.
    pub hw_flow: AtomicBool,
    pub flow_in_use: AtomicU8,
    /// The display's refresh rate in whole Hz (0 = not known yet).
    pub refresh_hz: AtomicU32,
    /// The window is hidden (Passthru waits in the tray): frames are dropped as they come,
    /// with no GPU work at all.
    pub paused: AtomicBool,
}

/// How the video is being scaled to the window.
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(u8)]
pub enum Scaling {
    /// Shown 1:1 or shrunk.
    NotUp = 0,
    /// Enlarged with the Lanczos shader.
    Lanczos = 1,
    /// Enlarged with RTX Video Super Resolution.
    Rtx = 2,
}

impl Shared {
    pub fn new(target: u32, stats: bool, rtx: bool, hw_flow: bool) -> Self {
        Shared {
            target: AtomicU32::new(target),
            content_fps: AtomicU32::new(0),
            ready: AtomicBool::new(false),
            hwnd: OnceLock::new(),
            stats: AtomicBool::new(stats),
            summary: Mutex::new(String::new()),
            rtx: AtomicBool::new(rtx),
            scaling: AtomicU8::new(Scaling::NotUp as u8),
            hw_flow: AtomicBool::new(hw_flow),
            flow_in_use: AtomicU8::new(0),
            refresh_hz: AtomicU32::new(0),
            paused: AtomicBool::new(false),
        }
    }

    pub fn scaling(&self) -> Scaling {
        match self.scaling.load(Ordering::Relaxed) {
            1 => Scaling::Lanczos,
            2 => Scaling::Rtx,
            _ => Scaling::NotUp,
        }
    }

    pub fn content_fps(&self) -> f32 {
        f32::from_bits(self.content_fps.load(Ordering::Relaxed))
    }
}

pub struct Presenter {
    tx: SyncSender<RawFrame>,
    spare: Spare,
    wake: Arc<Wake>,
}

/// What the presenter waits on between presents: a frame arriving, or a moment.
struct Wake {
    arrived: HANDLE,
    timer: HANDLE,
}

// SAFETY: event and timer handles may be used from any thread.
unsafe impl Send for Wake {}
unsafe impl Sync for Wake {}

impl Wake {
    fn new() -> Wake {
        unsafe {
            Wake {
                arrived: CreateEventW(None, false, false, None).expect("create an event"),
                // Windows 10 1803 and later; before that the ordinary timer (a tick late).
                timer: CreateWaitableTimerExW(None, None, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS.0)
                    .or_else(|_| CreateWaitableTimerExW(None, None, 0, TIMER_ALL_ACCESS.0))
                    .expect("create a timer"),
            }
        }
    }

    fn arrived(&self) {
        unsafe {
            let _ = SetEvent(self.arrived);
        }
    }

    /// Returns when a frame arrives, or after `left` at the latest (to the microsecond when
    /// that's within `SPIN`).
    fn wait(&self, left: Duration) {
        if left <= SPIN {
            let until = Instant::now() + left;
            while Instant::now() < until {
                std::hint::spin_loop();
            }
            return;
        }
        // Relative, in 100 ns.
        let due = -(((left - SPIN).as_nanos() / 100).max(1) as i64);
        unsafe {
            if SetWaitableTimer(self.timer, &due, 0, None, None, false).is_ok() {
                WaitForMultipleObjects(&[self.arrived, self.timer], false, 50);
            } else {
                std::thread::sleep(left.min(Duration::from_millis(1)));
            }
        }
    }
}

/// Frame buffers the presenter is done with, for the capture side to fill again. A 4K frame
/// is 12 MB: a fresh allocation that size comes straight from the OS, zeroed page by page,
/// which costs about a millisecond every frame before the copy even starts.
#[derive(Clone, Default)]
pub struct Spare(Arc<Mutex<Vec<Vec<u8>>>>);

impl Spare {
    /// Enough for the frame in flight, the one kept for comparison and one to swap, and for
    /// the frames queued for a test session's input video. Only as many as were ever in use
    /// at once are kept, so without recording it stays at three or four.
    const KEEP: usize = 12;

    pub fn take(&self) -> Vec<u8> {
        self.0.lock().unwrap().pop().unwrap_or_default()
    }

    pub fn give(&self, buf: Vec<u8>) {
        if buf.capacity() == 0 {
            return;
        }
        let mut spare = self.0.lock().unwrap();
        if spare.len() < Self::KEEP {
            spare.push(buf);
        }
    }
}

/// The shared state, for test sessions' system samples.
static SHARED: OnceLock<Arc<VideoShared>> = OnceLock::new();

/// The display's refresh rate, once the presenter knows it.
pub fn display_hz() -> Option<u32> {
    let hz = SHARED.get()?.gpu.refresh_hz.load(Ordering::Relaxed);
    (hz > 0).then_some(hz)
}

/// Display rate, smoothing target and detected game rate, for test sessions.
pub fn shared_numbers() -> (u32, u32, f32) {
    SHARED.get().map_or((0, 0, 0.0), |s| {
        (s.gpu.refresh_hz.load(Ordering::Relaxed), s.gpu.target.load(Ordering::Relaxed), s.gpu.content_fps())
    })
}

impl Presenter {
    pub fn spawn(shared: Arc<VideoShared>) -> Presenter {
        let _ = SHARED.set(shared.clone());
        let (tx, rx) = mpsc::sync_channel(BACKLOG);
        let spare = Spare::default();
        let theirs = spare.clone();
        let wake = Arc::new(Wake::new());
        let woken = wake.clone();
        std::thread::Builder::new()
            .name("present".into())
            .spawn(move || {
                use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoUninitialize};
                // Native Media Foundation samples arrive from another MTA thread.
                let com = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
                if com.is_err() {
                    crate::log::line("gpu: could not initialise COM on the presenter");
                    return;
                }
                crate::raise_thread_priority("Playback");
                if let Err(e) = run(&shared, rx, theirs, &woken) {
                    crate::log::line(&format!("gpu: {e:#}; falling back to the CPU path"));
                }
                shared.gpu.ready.store(false, Ordering::Release);
                unsafe { CoUninitialize() };
            })
            .expect("spawn present thread");
        Presenter { tx, spare, wake }
    }

    /// Never waits: a frame there's no room for is dropped, and its buffer filled again.
    pub fn push(&self, frame: RawFrame) {
        match self.tx.try_send(frame) {
            Ok(()) => self.wake.arrived(),
            Err(TrySendError::Full(frame)) => self.spare.give(frame.data),
            Err(TrySendError::Disconnected(_)) => {}
        }
    }

    /// An empty buffer to copy the next frame into (with room for one, after the first few).
    pub fn buffer(&self) -> Vec<u8> {
        let mut b = self.spare.take();
        b.clear();
        b
    }
}

/// True if two raw frames show the same picture: identical, or within 2 code values
/// everywhere (a little capture noise). Any real change, even a blinking cursor, differs.
pub fn same_picture(a: &[u8], b: &[u8]) -> bool {
    const CHUNK: usize = 1 << 16;
    if a.len() != b.len() {
        return false;
    }
    // Most moving pictures differ immediately. Check a few short strips on this thread
    // before waking workers. A possible repeat still gets the full noise-tolerant check.
    if a.len() >= CHUNK {
        // An odd divisor samples different columns even on power-of-two
        // strides. Row starts alone often hit a black border every time.
        for i in [8, 4, 12, 2, 6, 10, 14, 1, 3, 5, 7, 9, 11, 13, 15, 16] {
            let start = a.len() / 17 * i;
            if a[start..start + 64].iter().zip(&b[start..start + 64]).any(|(p, q)| p.abs_diff(*q) > 2) {
                return false;
            }
        }
    }
    a.par_chunks(CHUNK)
        .zip(b.par_chunks(CHUNK))
        .all(|(x, y)| x == y || x.iter().zip(y).all(|(p, q)| p.abs_diff(*q) <= 2))
}

/// Where each pair's frames go: an even grid, as early as the pictures allow.
///
/// Pictures don't come evenly (the 4K S: 16.67 ms apart, give or take 2). Showing each pair as
/// soon as it's ready passes that on: ready falls now this side of a refresh, now that, and a
/// step is one refresh or three instead of two (up to 12% of them in testing). So a pair follows
/// the last at an even step; the grid moves later only when one can't make it, and a refresh
/// earlier only once all of them for a while could have (or a hiccup would add delay for good:
/// 36.5 ms from arrival to screen in a 4K 30 -> 120 session where 31.5 was possible).
struct Grid {
    /// When the last pair's real picture is due.
    last: Option<Instant>,
    /// Fraction of a refresh left over from rounding the previous picture's deadline.
    phase: f64,
    /// The least room any pair had since `since`, in refreshes.
    spare: i64,
    since: Option<Instant>,
    patience: Duration,
    moved: Option<Instant>,
}

/// A pair's place on the grid.
#[derive(Debug, PartialEq)]
struct Place {
    first: Instant,
    /// Moved a refresh earlier where a step is only one refresh: leave a generated frame out.
    skip: bool,
    /// Moved a refresh earlier where only waiting held it back: this pair's real picture comes
    /// a refresh early (a step of several refreshes has one to give), so the next picture
    /// doesn't arrive just before it's due and wait behind it, and makes the earlier place.
    pull: bool,
}

impl Grid {
    fn new() -> Grid {
        Grid { last: None, phase: 0.0, spare: i64::MAX, since: None, patience: PATIENCE, moved: None }
    }

    /// The next pair starts afresh.
    fn forget(&mut self) {
        self.last = None;
        self.phase = 0.0;
        self.since = None;
    }

    /// Deadlines relative to the preceding real picture, including both endpoints. At
    /// 120 fps on 144 Hz, five steps take six refreshes. Rounding each step separately
    /// would lose that sixth refresh and put the entire wait between pairs.
    fn offsets(&mut self, steps: u32, step: f64, refresh: Option<Duration>) -> [Duration; MAX_STEPS as usize + 1] {
        let mut offsets = [Duration::ZERO; MAX_STEPS as usize + 1];
        let period = refresh.unwrap_or_else(|| Duration::from_secs_f64(step));
        let mut stride = (step / period.as_secs_f64()).max(1.0);
        // Keep exact multiples locked despite capture jitter and 59.94 vs 60 Hz.
        if (stride - stride.round()).abs() <= 0.02 * stride {
            stride = stride.round();
            self.phase = 0.0;
        }
        for i in 1..=steps {
            let at = self.phase + stride * i as f64;
            offsets[i as usize] = period * at.round() as u32;
        }
        let end = self.phase + stride * steps as f64;
        self.phase = end - end.round();
        offsets
    }

    /// Where a pair starts that can be shown from refresh `ready`, and could have been from
    /// `could` if it hadn't waited behind the last picture's present.
    fn place(&mut self, ready: Instant, could: Instant, every: Duration, refresh: Duration, now: Instant) -> Place {
        let at = |first| Place { first, skip: false, pull: false };
        let Some(last) = self.last else {
            self.since = None;
            return at(ready);
        };
        let even = last + every;
        let refreshes = |from: Instant| {
            let d = if even >= from { (even - from).as_secs_f64() } else { -(from - even).as_secs_f64() };
            (d / refresh.as_secs_f64()).round() as i64
        };
        let (room, room_if_prompt) = (refreshes(ready), refreshes(could));
        let step = refreshes(last).max(1);
        if room < 0 {
            // Can't make it: later from here on.
            if self.moved.take().is_some_and(|t| now.saturating_duration_since(t) < BLAME) {
                self.patience = (self.patience * 2).min(MOST_PATIENCE);
            }
            self.since = None;
            return at(ready);
        }
        if room_if_prompt > step.max(HICCUP) {
            // A whole step behind (the game dropped a frame and is back): catch up at once.
            self.since = None;
            return at(ready);
        }
        if self.moved.is_some_and(|t| now.saturating_duration_since(t) >= BLAME) {
            self.moved = None;
            self.patience = (self.patience / 2).max(PATIENCE);
        }
        let since = *self.since.get_or_insert_with(|| {
            self.spare = i64::MAX;
            now
        });
        self.spare = self.spare.min(room_if_prompt);
        let mut place = at(ready + refresh * room as u32);
        if now.saturating_duration_since(since) >= self.patience {
            let earlier = self.spare >= 1;
            self.since = None;
            if earlier && step == 1 {
                place.skip = true;
                self.moved = Some(now);
            } else if earlier && room >= 1 {
                place.first -= refresh;
                self.moved = Some(now);
            } else if earlier && step >= 2 {
                // It could have if it hadn't waited: the wait goes once the last picture's
                // present no longer falls just after the next one arrives.
                place.pull = true;
                self.moved = Some(now);
            }
        }
        place
    }
}

/// Card frame period and how long recent pictures were held.
struct Cadence {
    /// Card frame period in seconds, smoothed.
    period: f64,
    /// Card frames each recent picture lasted.
    history: VecDeque<u32>,
}

impl Cadence {
    fn new(fps: f32) -> Self {
        // Start close enough to plan the first pair even after a 60 -> 120 Hz switch.
        let fps = if fps.is_finite() && fps > 0.0 { fps as f64 } else { 60.0 };
        Cadence { period: (1.0 / fps).clamp(0.004, 0.05), history: VecDeque::new() }
    }

    /// A card frame arrived `dt` seconds after the previous one; false if that's a gap.
    fn frame(&mut self, dt: f64) -> bool {
        if dt > self.period * 3.0 {
            return false;
        }
        self.period += (dt.clamp(0.004, 0.05) - self.period) * 0.05;
        true
    }

    fn usual(&self) -> Option<u32> {
        let mut counts = [0; MAX_CADENCE as usize + 1];
        for &n in &self.history {
            counts[n as usize] += 1;
        }
        let mut median = self.history.len() / 2;
        for (n, count) in counts.into_iter().enumerate() {
            if median < count {
                return Some(n as u32);
            }
            median -= count;
        }
        None
    }

    /// A new picture after `n` card frames: how many card frames the previous one was really
    /// held. After a pause (a still scene), the move to this picture took one normal picture's
    /// time, not the whole pause.
    fn picture(&mut self, n: u32) -> u32 {
        let usual = self.usual().unwrap_or(n.min(MAX_CADENCE)).max(1);
        if n <= MAX_CADENCE {
            self.history.push_back(n);
            if self.history.len() > 15 {
                self.history.pop_front();
            }
        }
        if n <= MAX_CADENCE && n <= 2 * usual { n } else { usual.min(MAX_CADENCE) }
    }

    fn content_fps(&self) -> Option<f32> {
        self.usual().map(|m| (1.0 / (m as f64 * self.period)) as f32)
    }
}

/// The display's next vblank from now and its refresh period, from DWM. DWM's vblank time
/// may be the last one or the coming one, so only its phase is used. An estimate: `Vsync` has
/// the real ones once frames have been shown.
fn vblank() -> Option<(Instant, Duration)> {
    let mut info = DWM_TIMING_INFO { cbSize: std::mem::size_of::<DWM_TIMING_INFO>() as u32, ..Default::default() };
    unsafe { DwmGetCompositionTimingInfo(HWND::default(), &mut info).ok()? };
    // Sample the two clocks together so time spent in DWM doesn't shift the grid.
    let (now_qpc, freq) = qpc_now()?;
    let now = Instant::now();
    let period_qpc = info.qpcRefreshPeriod as i64;
    if period_qpc <= 0 {
        return None;
    }
    let phase = (now_qpc - info.qpcVBlank as i64).rem_euclid(period_qpc);
    let until = Duration::from_secs_f64((period_qpc - phase) as f64 / freq as f64);
    Some((now + until, Duration::from_secs_f64(period_qpc as f64 / freq as f64)))
}

fn qpc_now() -> Option<(i64, i64)> {
    let (mut now, mut freq) = (0i64, 0i64);
    unsafe {
        QueryPerformanceCounter(&mut now).ok()?;
        QueryPerformanceFrequency(&mut freq).ok()?;
    }
    (freq > 0).then_some((now, freq))
}

/// The display's vblanks as DXGI's frame statistics report them: when our frames were really
/// scanned out. DWM's estimate (`vblank`) can sit a couple of milliseconds off and drift, too
/// coarse to keep presents clear of the moment DWM picks up the next frame.
#[derive(Default)]
struct Vsync {
    /// (vblank count, its QPC time): where the measurement starts, and the latest.
    anchor: Option<(u32, i64)>,
    latest: Option<(u32, i64)>,
}

impl Vsync {
    /// Vblanks to measure over before the period is trusted (half a second at 240 Hz).
    const SPAN: u32 = 120;

    fn feed(&mut self, refresh: u32, qpc: i64) {
        if refresh == 0 || qpc <= 0 {
            return;
        }
        if let Some((r, q)) = self.latest {
            if refresh < r || qpc < q {
                // The count went back (a new swap chain or display): start over.
                *self = Vsync::default();
            } else if refresh == r {
                return;
            }
        }
        self.anchor.get_or_insert((refresh, qpc));
        self.latest = Some((refresh, qpc));
    }

    /// The next vblank after now and the refresh period: measured once there's enough to go
    /// on and it agrees with DWM's period (the display may have changed rate), else DWM's.
    fn next(&mut self) -> Option<(Instant, Duration)> {
        let dwm = vblank();
        let (Some((r0, q0)), Some((r1, q1))) = (self.anchor, self.latest) else { return dwm };
        if r1 - r0 < Self::SPAN {
            return dwm;
        }
        let (now_qpc, freq) = qpc_now()?;
        let now = Instant::now();
        let period = (q1 - q0) as f64 / (r1 - r0) as f64;
        if let Some((_, p)) = dwm
            && (period / freq as f64 / p.as_secs_f64() - 1.0).abs() > 0.02
        {
            self.anchor = self.latest;
            return dwm;
        }
        let k = ((now_qpc - q1) as f64 / period).floor() + 1.0;
        let until = (q1 as f64 + k * period - now_qpc as f64) / freq as f64;
        Some((now + Duration::from_secs_f64(until.max(0.0)), Duration::from_secs_f64(period / freq as f64)))
    }
}

/// Fits the frames still waiting from the last pair (ending with its real picture) in before
/// `first`, when the next pair wants to start, so the delay doesn't build up. They move closer
/// together, by whole refreshes, down to one refresh apart: motion speeds up for a moment. Only
/// if they don't fit even then are generated frames dropped (spread out; never the next one
/// due or the real picture). Returns when the next pair can start and how many were dropped.
///
/// Games that miss a frame deliver the next one early (held 3 card frames, then 1): test
/// sessions showed the whole queue thrown away each time before (a visible jump, and real
/// pictures skipped), 66 times in 100 s of play.
fn catch_up(queue: &mut VecDeque<Entry>, first: Instant, every: Duration, refresh: Duration) -> (Instant, u32) {
    let (Some(front), Some(back)) = (queue.front(), queue.back()) else {
        return (first, 0);
    };
    // On the even step, give or take: the vblank measured for each pair differs by microseconds.
    if back.at + every <= first + refresh / 2 {
        return (first, 0);
    }
    let front_at = front.at;
    let r = refresh.as_secs_f64();
    // Whole refreshes from the next frame due to `first`: each waiting frame needs one.
    let room = (first.saturating_duration_since(front_at).as_secs_f64() / r + 0.1).floor() as usize;
    let before = queue.len();
    if before > room.max(1) {
        // Spread the omissions across the motion instead of cutting out its middle.
        let removable = |e: &Entry| !matches!(e.what, Showing::Slot(_));
        let candidates = queue.iter().skip(1).filter(|e| removable(e)).count();
        let drop = (before - room.max(1)).min(candidates);
        let mut error = candidates / 2;
        let mut front = true;
        queue.retain(|e| {
            if std::mem::take(&mut front) || !removable(e) {
                return true;
            }
            error += drop;
            if error >= candidates {
                error -= candidates;
                return false;
            }
            true
        });
    }
    let n = queue.len() as u32;
    // Use all the available refreshes. With seven refreshes for four frames the
    // gaps should be 1, 2, 2, 2, not three short gaps and a four-refresh hold.
    let span = (room as u32).max(n);
    for (i, e) in queue.iter_mut().enumerate() {
        e.at = front_at + refresh * (span * i as u32 / n);
    }
    (first.max(front_at + refresh * n), before as u32 - n)
}

#[derive(Clone, Copy, PartialEq)]
enum Showing {
    Black,
    /// A real picture (decoded slot).
    Slot(usize),
    /// A generated frame (index into the output textures).
    Generated(usize),
    /// Interpolation time in the current pair. Needs a texture only once generated.
    Pending(f32),
}

/// A frame waiting for its time.
struct Entry {
    at: Instant,
    what: Showing,
    /// For real pictures, when they arrived (for latency).
    arrived: Option<Instant>,
}

/// Discard in-betweens whose successor is already due. Stop at the real
/// picture so a late wake-up still shows the endpoint of this pair.
fn skip_expired(queue: &mut VecDeque<Entry>, now: Instant) {
    while queue.get(1).is_some_and(|e| e.at <= now)
        && matches!(queue[0].what, Showing::Generated(_) | Showing::Pending(_))
    {
        queue.pop_front();
    }
}

/// A stalled presenter may still have both real pictures queued. Decoding
/// into either would change the picture under an old deadline, followed by
/// older generated frames. Restart directly on the incoming picture instead.
fn needs_restart(queue: &VecDeque<Entry>, slot: usize) -> bool {
    queue.iter().any(|e| e.what == Showing::Slot(slot))
}

/// Keep motion even when the grid gains or gives back one refresh. Longer
/// stalls start fresh, so they don't turn the first step into a jump.
fn interpolation_start(previous: Option<Instant>, first: Instant, interval: Duration, refresh: Duration) -> Instant {
    let nominal = first - interval;
    let Some(previous) = previous.filter(|&p| p < first) else { return nominal };
    let elapsed = first - previous;
    let delta = (elapsed.as_secs_f64() - interval.as_secs_f64()) / refresh.as_secs_f64();
    match delta.round() as i32 {
        -1 if interval > refresh => nominal + refresh,
        1 => nominal - refresh,
        _ => nominal,
    }
}

/// A redraw can still need the last frame. Reuse any other texture as soon as its
/// present has been submitted, even if an earlier pair still has frames in the queue.
fn free_output(showing: Showing, queue: &VecDeque<Entry>) -> Option<usize> {
    (0..crate::gpu::OUTS).find(|&i| {
        let frame = Showing::Generated(i);
        showing != frame && !queue.iter().any(|e| e.what == frame)
    })
}

/// What the next present is, for test sessions (`Video::draw` records it).
#[derive(Clone, Copy, Default)]
struct PresentMeta {
    due: Option<Instant>,
    arrived: Option<Instant>,
}

/// Rate and pacing counters for one stretch of time.
#[derive(Clone)]
struct Window {
    since: Instant,
    frames: u64,
    pictures: u64,
    presented: u64,
    generated: u64,
    /// Highest output texture count actually needed during this window.
    outputs: usize,
    lat_sum: Duration,
    lat_n: u64,
    lat_max: Duration,
    gap_max: Duration,
    last: Option<Instant>,
}

impl Window {
    fn new() -> Self {
        Window {
            since: Instant::now(),
            frames: 0,
            pictures: 0,
            presented: 0,
            generated: 0,
            outputs: 0,
            lat_sum: Duration::ZERO,
            lat_n: 0,
            lat_max: Duration::ZERO,
            gap_max: Duration::ZERO,
            last: None,
        }
    }

    fn present(&mut self, now: Instant, generated: bool, arrived: Option<Instant>) {
        self.presented += 1;
        if generated {
            self.generated += 1;
        }
        if let Some(a) = arrived {
            let l = now.saturating_duration_since(a);
            self.lat_sum += l;
            self.lat_n += 1;
            self.lat_max = self.lat_max.max(l);
        }
        if let Some(prev) = self.last {
            self.gap_max = self.gap_max.max(now - prev);
        }
        self.last = Some(now);
    }

    fn report(&self, label: &str, smoothing: bool) -> String {
        let secs = self.since.elapsed().as_secs_f64().max(1e-6);
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let smooth = if smoothing {
            format!(", {:.1} pictures/s, {:.1} generated/s", self.pictures as f64 / secs, self.generated as f64 / secs)
        } else {
            String::new()
        };
        format!(
            "{label}: source {:.2} fps, presented {:.2} fps{smooth}, arrival->present avg {:.2} ms max {:.2} ms, \
             longest gap {:.1} ms",
            self.frames as f64 / secs,
            self.presented as f64 / secs,
            ms(self.lat_sum) / self.lat_n.max(1) as f64,
            ms(self.lat_max),
            ms(self.gap_max),
        )
    }
}

struct Video<'a> {
    shared: &'a VideoShared,
    hwnd: HWND,
    gpu: Gpu,
    swap: Swap,
    frames: Option<Frames>,
    /// The hardware flow setting `frames` was made with.
    made_hw_flow: bool,
    showing: Showing,
    /// Slot the next decode goes into.
    next_slot: usize,
    /// Slot of the newest picture, if it has a pyramid (smoothing on).
    key: Option<usize>,
    queue: VecDeque<Entry>,
    last_raw: Option<(Vec<u8>, RawInfo)>,
    /// A new picture held back until the present due first has gone (see `run`).
    deferred: Option<RawFrame>,
    spare: Spare,
    last_decode: Option<Decoding>,
    last_at: Option<Instant>,
    since_new: u32,
    cadence: Cadence,
    client: (u32, u32),
    aspect: f32,
    window: Window,
    total: Option<Window>,
    started: Instant,
    /// The last pair's GPU work: a fence after it, when it was submitted, and its picture.
    pending: Option<(windows::Win32::Graphics::Direct3D11::ID3D11Query, Instant, u64)>,
    /// Test sessions: presents so far, the card frame in each slot, the picture and time of
    /// each generated frame, and what the next present is.
    presents: u64,
    /// The display's real vblanks, from what DXGI says about our presents.
    vsync: Vsync,
    slot_seq: [u64; 2],
    out_meta: [(u64, f32); crate::gpu::OUTS],
    meta: PresentMeta,
    /// How long a pair's GPU work takes (smoothed), and whether it's been measured yet.
    gpu_time: Duration,
    /// What the GPU says smoothing's work takes, the level that leaves room for, and the levels
    /// of the pair being made.
    timer: Timer<Work>,
    governor: Governor,
    plan: Plan,
    gpu_measured: bool,
    grid: Grid,
    /// Slots of the pair the motion field is for, while it has frames still to generate.
    pair: Option<(usize, usize)>,
    /// A recent vblank (or the coming one), the refresh period, and when they were read: for
    /// when frames reach the screen, for the FPS counter.
    refresh: Option<(Instant, Duration, Instant)>,
    /// RTX Video Super Resolution, while the video processor works.
    upscaler: Option<Upscaler>,
}

fn client_size(hwnd: HWND) -> (u32, u32) {
    let mut r = RECT::default();
    unsafe {
        let _ = GetClientRect(hwnd, &mut r);
    }
    ((r.right - r.left).max(1) as u32, (r.bottom - r.top).max(1) as u32)
}

fn monitor_size(hwnd: HWND) -> (u32, u32) {
    let mut info = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
    unsafe {
        let m = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        if !GetMonitorInfoW(m, &mut info).as_bool() {
            return (1, 1);
        }
    }
    let r = info.rcMonitor;
    ((r.right - r.left).max(1) as u32, (r.bottom - r.top).max(1) as u32)
}

/// The video's rectangle in the client area: fitted to the aspect, on whole pixels (at 1440p
/// in fullscreen it lands exactly 1:1 on the screen).
fn fit(client: (u32, u32), aspect: f32) -> [f32; 4] {
    let (vw, vh) = (client.0 as f32, client.1 as f32);
    let (w, h) =
        if vw / vh > aspect { ((vh * aspect).round(), vh.round()) } else { (vw.round(), (vw / aspect).round()) };
    [((vw - w) / 2.0).floor(), ((vh - h) / 2.0).floor(), w, h]
}

fn run(shared: &VideoShared, rx: Receiver<RawFrame>, spare: Spare, wake: &Wake) -> Result<()> {
    // Wait for the window.
    let hwnd = loop {
        if let Some(&h) = shared.gpu.hwnd.get() {
            break HWND(h as *mut _);
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let gpu = Gpu::new().context("starting Direct3D")?;
    let client = client_size(hwnd);
    let monitor = monitor_size(hwnd);
    let swap = Swap::new(&gpu, hwnd, client.0.max(monitor.0), client.1.max(monitor.1))?;
    let upscaler = Upscaler::new(&gpu)
        .inspect_err(|e| crate::log::line(&format!("upscale: no video processor ({e:#}); using Lanczos")))
        .ok();
    let timer = Timer::new(&gpu);
    let mut v = Video {
        shared,
        hwnd,
        gpu,
        swap,
        frames: None,
        made_hw_flow: false,
        showing: Showing::Black,
        next_slot: 0,
        key: None,
        queue: VecDeque::new(),
        last_raw: None,
        deferred: None,
        spare,
        last_decode: None,
        last_at: None,
        since_new: 0,
        cadence: Cadence::new(60.0),
        client,
        aspect: f32::from_bits(shared.aspect.load(Ordering::Relaxed)),
        window: Window::new(),
        total: None,
        started: Instant::now(),
        pending: None,
        presents: 0,
        vsync: Vsync::default(),
        slot_seq: [0; 2],
        out_meta: [(0, 0.0); crate::gpu::OUTS],
        meta: PresentMeta::default(),
        gpu_time: GPU_GUESS,
        gpu_measured: false,
        timer,
        governor: Governor::new(quality::forced()),
        plan: Plan { first: Quality::Light, rest: Quality::Light },
        grid: Grid::new(),
        pair: None,
        refresh: None,
        upscaler,
    };
    v.draw(None)?;
    shared.gpu.ready.store(true, Ordering::Release);
    let timing = vblank();
    v.refresh = timing.map(|(at, p)| (at, p, Instant::now()));
    v.note_refresh();
    match timing {
        Some((_, p)) => crate::log::line(&format!("gpu: drawing video on the GPU, display at {:.1} Hz", 1.0 / p.as_secs_f64())),
        None => crate::log::line("gpu: drawing video on the GPU, display timing unknown"),
    }
    // Frames that queued up while starting are stale.
    while rx.try_recv().is_ok() {}

    loop {
        if shared.gpu.paused.load(Ordering::Relaxed) {
            v.queue.clear();
            if let Some(raw) = v.deferred.take() {
                v.spare.give(raw.data);
            }
            match rx.recv_timeout(Duration::from_millis(250)) {
                Ok(raw) => v.spare.give(raw.data),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            }
            // Coming back, the next picture starts afresh (no stale cadence).
            v.last_at = None;
            continue;
        }
        let msg = if v.queue.front().is_some_and(|e| e.at <= Instant::now()) {
            // Service a due draw before accepting more GPU work, even if the
            // capture channel stayed full throughout a stall.
            None
        } else if v.queue.is_empty() {
            match rx.recv_timeout(Duration::from_millis(20)) {
                Ok(m) => Some(m),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            }
        } else {
            match rx.try_recv() {
                Ok(m) => Some(m),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => return Ok(()),
            }
        };
        if let Some(mut raw) = msg {
            // A blocked Present can leave several old captures waiting. Don't
            // play them back in slow motion. Keep ordinary jitter and short game
            // hitches intact, and restart motion across a genuine discontinuity.
            let stale = Duration::from_secs_f64(v.cadence.period);
            if raw.at.elapsed() > stale && !telemetry::on() {
                for newer in rx.try_iter().take(BACKLOG) {
                    v.spare.give(raw.data);
                    raw = newer;
                    v.last_at = None;
                    v.queue.clear();
                    if let Some(old) = v.deferred.take() {
                        v.spare.give(old.data);
                    }
                }
            }
            // A new picture's GPU work (upload, decode, motion: ~3 ms at 4K) goes in the queue
            // ahead of any present after it. A present due before that's done would miss its
            // vblank: at 30 -> 120 the pair's last frame is due just as the next picture
            // arrives, and 15% of them slipped a refresh (a steady stutter). So the picture
            // waits until that present has gone; its frames come after it anyway.
            if v.would_delay_present() {
                if let Some(older) = v.deferred.replace(raw) {
                    v.arrive(older)?;
                }
            } else {
                if let Some(older) = v.deferred.take() {
                    v.arrive(older)?;
                }
                v.arrive(raw)?;
            }
            continue;
        }
        if v.deferred.is_some() && !v.would_delay_present() {
            let raw = v.deferred.take().expect("checked");
            v.arrive(raw)?;
            continue;
        }
        v.watch()?;
        v.measure();
        if shared.gpu.target.load(Ordering::Relaxed) == 0 {
            v.queue.clear();
        }
        let Some(front) = v.queue.front() else {
            continue;
        };
        let now = Instant::now();
        if now >= front.at {
            v.present_front()?;
            if let Some(raw) = v.deferred.take() {
                v.arrive(raw)?;
            }
            continue;
        }
        let mut left = front.at - now;
        if v.pending.is_some() && left > SPIN {
            left = left.min(SPIN + FENCE_POLL);
        }
        wake.wait(left);
    }
}

impl Video<'_> {
    fn present_front(&mut self) -> Result<()> {
        skip_expired(&mut self.queue, Instant::now());
        // Skipping the precomputed output can expose a pending frame.
        if matches!(self.queue[0].what, Showing::Pending(_)) {
            self.generate(0, self.plan.rest)?;
        }
        let e = self.queue.pop_front().expect("non-empty");
        self.meta.due = Some(e.at);
        self.show(e.what, e.arrived)?;
        // Queue just the next frame so its work overlaps the wait for its draw.
        if matches!(self.queue.front().map(|e| e.what), Some(Showing::Pending(_))) {
            self.generate(0, self.plan.rest)?;
            unsafe { self.gpu.ctx.Flush() };
        }
        Ok(())
    }

    fn draw(&mut self, what: Option<Showing>) -> Result<()> {
        let what = what.unwrap_or(self.showing);
        let src = match (what, &self.frames) {
            (Showing::Slot(i), Some(f)) => Some(&f.slots[i].frame),
            (Showing::Generated(i), Some(f)) => Some(&f.outs[i]),
            _ => None,
        };
        let rect = fit(self.client, self.aspect);
        let (rw, rh) = (rect[2] as u32, rect[3] as u32);
        // Bigger on screen than it arrives: RTX Video Super Resolution if it's running, else
        // the present shader's Lanczos.
        let mut scaling = Scaling::NotUp;
        if let Some(t) = src
            && (rw > t.w || rh > t.h)
        {
            scaling = Scaling::Lanczos;
            if self.shared.gpu.rtx.load(Ordering::Relaxed)
                && let Some(up) = self.upscaler.as_mut()
            {
                match up.run(&self.gpu, t, rw, rh) {
                    Ok(Some(_)) => scaling = Scaling::Rtx,
                    Ok(None) => {}
                    Err(e) => {
                        crate::log::line(&format!("upscale: the video processor failed ({e:#}); using Lanczos"));
                        self.upscaler = None;
                    }
                }
            }
        }
        self.shared.gpu.scaling.store(scaling as u8, Ordering::Relaxed);
        let shown = if scaling == Scaling::Rtx { self.upscaler.as_ref().and_then(|u| u.output()) } else { src };
        let has_src = src.is_some();
        self.presents += 1;
        let mark = telemetry::marks().then_some((self.presents & 0xFFFF) as u32);
        let call = Instant::now();
        self.swap.show(&self.gpu, shown, rect, mark)?;
        let meta = std::mem::take(&mut self.meta);
        let stats = self.swap.frame_stats();
        if let Some((_, _, sync_refresh, sync_qpc)) = stats {
            self.vsync.feed(sync_refresh, sync_qpc);
        }
        if telemetry::on() {
            self.record_present(what, has_src, meta, call, stats);
        }
        self.showing = if has_src { what } else { Showing::Black };
        Ok(())
    }

    /// Test sessions: the present just made, and the latest present DXGI says reached the
    /// screen (and at which vblank).
    fn record_present(
        &self,
        what: Showing,
        has_src: bool,
        meta: PresentMeta,
        call: Instant,
        stats: Option<(u32, u32, u32, i64)>,
    ) {
        let done = Instant::now();
        let (kind, seq, t) = match what {
            _ if !has_src => (0, 0, 0.0),
            Showing::Slot(i) => (1, self.slot_seq[i], 1.0),
            Showing::Generated(i) => (2, self.out_meta[i].0, self.out_meta[i].1),
            Showing::Black | Showing::Pending(_) => (0, 0, 0.0),
        };
        telemetry::emit(Ev::Present(telemetry::PresentRec {
            n: self.presents,
            swap_count: self.swap.present_count(),
            kind,
            seq,
            t,
            due: meta.due,
            call,
            done,
            arrived: meta.arrived,
            queued: self.queue.len() as u32,
        }));
        if let Some((present_count, refresh, sync_refresh, sync_qpc)) = stats {
            telemetry::emit(Ev::Displayed { present_count, refresh, sync_refresh, sync_qpc });
        }
    }

    /// Presents and counts it.
    fn show(&mut self, what: Showing, arrived: Option<Instant>) -> Result<()> {
        self.meta.arrived = arrived;
        self.draw(Some(what))?;
        let now = Instant::now();
        let generated = matches!(what, Showing::Generated(_));
        self.window.present(now, generated, arrived);
        if let Some(t) = &mut self.total {
            t.present(now, generated, arrived);
        }
        if self.shared.meter.is_on() {
            let seen = self.on_screen(now);
            self.shared.meter.shown(seen, generated, arrived);
        }
        Ok(())
    }

    /// When a frame presented at `now` reaches the screen: the vblank at or after it. Frames
    /// are composed on vblanks, so this leaves out the scheduling noise of the present itself
    /// and keeps what the eye gets (a frame that misses a vblank shows a refresh late).
    fn on_screen(&mut self, now: Instant) -> Instant {
        if self.refresh.is_none_or(|(_, _, read)| now.saturating_duration_since(read) > Duration::from_millis(500)) {
            self.refresh = self.vsync.next().map(|(v, p)| (v, p, now));
        }
        self.note_refresh();
        let Some((v, p, _)) = self.refresh else {
            return now;
        };
        let p = p.as_secs_f64();
        if now <= v {
            v - Duration::from_secs_f64(((v - now).as_secs_f64() / p).floor() * p)
        } else {
            v + Duration::from_secs_f64(((now - v).as_secs_f64() / p).ceil() * p)
        }
    }

    /// Follows the window's size and the video's aspect, and goes black without a signal.
    fn watch(&mut self) -> Result<()> {
        let client = client_size(self.hwnd);
        let aspect = f32::from_bits(self.shared.aspect.load(Ordering::Relaxed));
        let lost = self.last_at.is_some_and(|t| t.elapsed() > SIGNAL_TIMEOUT) && self.showing != Showing::Black;
        if client != self.client || aspect != self.aspect || lost {
            self.client = client;
            self.aspect = aspect;
            self.swap.ensure(&self.gpu, client.0, client.1)?;
            if lost {
                telemetry::note("signal_lost", || "no frame for a second: showing black".into());
                self.queue.clear();
                self.grid.forget();
                self.key = None;
                self.draw(Some(Showing::Black))?;
            } else {
                self.draw(None)?;
            }
        }
        self.tick_stats();
        Ok(())
    }

    /// Publishes the display's refresh rate for the UI (the window may move to another display).
    fn note_refresh(&self) {
        if let Some((_, p, _)) = self.refresh {
            let hz = (1.0 / p.as_secs_f64()).round() as u32;
            self.shared.gpu.refresh_hz.store(hz, Ordering::Relaxed);
        }
    }

    fn tick_stats(&mut self) {
        let smoothing = self.shared.gpu.target.load(Ordering::Relaxed) > 0;
        if self.total.is_none() && self.started.elapsed() >= Duration::from_secs(2) {
            self.total = Some(Window::new());
        }
        if let Some(t) = &self.total
            && t.presented % 30 == 0
        {
            *self.shared.gpu.summary.lock().unwrap() = t.report("TOTAL", smoothing);
        }
        self.shared.meter.set_gpu(smoothing.then_some(self.gpu_time));
        if self.window.since.elapsed() >= Duration::from_secs(5) {
            if let Some((at, p)) = self.vsync.next() {
                self.refresh = Some((at, p, Instant::now()));
                self.note_refresh();
            }
            if self.shared.gpu.stats.load(Ordering::Relaxed) {
                eprintln!(
                    "{}, GPU {:.1} ms a pair",
                    self.window.report("5s", smoothing),
                    self.gpu_time.as_secs_f64() * 1000.0
                );
            }
            // A slow start or a hitch can need extra outputs briefly. Retire them
            // after a quiet window, keeping anything still visible or queued.
            if let Some(f) = &mut self.frames {
                let mut keep = self.window.outputs.max(2);
                for what in std::iter::once(self.showing).chain(self.queue.iter().map(|e| e.what)) {
                    if let Showing::Generated(i) = what {
                        keep = keep.max(i + 1);
                    }
                }
                f.outs.truncate(keep);
            }
            self.window = Window::new();
        }
    }

    /// A card frame that arrived at `at`: a new picture, a repeat, or not checked (None).
    fn count_frame(&mut self, at: Instant, checked: Option<bool>) {
        self.shared.meter.card_frame(at, checked);
        let picture = checked.unwrap_or(true);
        self.window.frames += 1;
        if picture {
            self.window.pictures += 1;
        }
        if let Some(t) = &mut self.total {
            t.frames += 1;
            if picture {
                t.pictures += 1;
            }
        }
    }

    /// Generate just this entry. Normally only two full-size outputs are live, the
    /// one showing and the next one, even when making seven frames per picture.
    fn generate(&mut self, index: usize, level: Quality) -> Result<()> {
        let Showing::Pending(t) = self.queue[index].what else { return Ok(()) };
        let Some(out) = free_output(self.showing, &self.queue) else {
            // Severely backlogged. Leave out an in-between frame rather than overwrite
            // a frame that's still due or allocate without limit.
            self.queue.remove(index);
            return Ok(());
        };
        let (a, b) = self.pair.expect("pending frame has motion");
        let f = self.frames.as_mut().expect("pending frame has textures");
        f.ensure_outs(&self.gpu, out + 1)?;
        self.window.outputs = self.window.outputs.max(out + 1);
        self.timer.time(&self.gpu, Work::Frame(level), || f.interpolate(&self.gpu, a, b, t, out, level));
        self.out_meta[out] = (self.slot_seq[b], t);
        self.queue[index].what = Showing::Generated(out);
        Ok(())
    }

    /// Picks up how long the last pair's GPU work took.
    fn measure(&mut self) {
        if telemetry::on()
            && let Some(f) = self.frames.as_mut()
        {
            for (seq, counts) in f.poll_counts(&self.gpu) {
                telemetry::emit(Ev::PairCounts { seq, counts });
            }
        }
        while let Some((work, took)) = self.timer.poll(&self.gpu) {
            self.governor.measured(work, took);
        }
        let Some((fence, at, seq)) = &self.pending else {
            return;
        };
        if !self.gpu.passed(fence) {
            return;
        }
        let took = at.elapsed();
        telemetry::emit(Ev::PairGpu { seq: *seq, gpu_us: took.as_micros() as u32 });
        // Quick to grow (a frame shown late costs more than a little delay), slow to shrink;
        // the first measurement replaces the guess (else the first seconds run late).
        // The first fence includes one-time texture allocation and cold shader
        // startup. Don't turn that spike into several seconds of queued frames.
        let took = if self.gpu_measured { took } else { took.min(GPU_GUESS) };
        let w = if !self.gpu_measured {
            1.0
        } else if took > self.gpu_time {
            0.5
        } else {
            // Recover within a few pairs after a slow fence. The grid itself
            // already filters capture jitter before moving a refresh earlier.
            0.25
        };
        self.gpu_measured = true;
        self.gpu_time = self.gpu_time.mul_f64(1.0 - w) + took.mul_f64(w);
        self.pending = None;
    }

    /// Keeps `data` as the last frame, for spotting repeats; the one it replaces is released.
    fn keep_raw(&mut self, data: Option<(Vec<u8>, RawInfo)>) {
        if let Some((old, info)) = std::mem::replace(&mut self.last_raw, data) {
            self.release(old, info);
        }
    }

    /// Save the comparison copy only after submitting time-critical GPU work.
    /// In particular, don't leave the GPU idle while copying a native 4K sample.
    fn keep_picture(&mut self, raw: RawFrame, locked: Option<crate::video::Locked>) -> Result<()> {
        let info = raw.info();
        let data = match locked {
            Some(pixels) => pixels.pack(raw.w, raw.h, raw.decode.layout, self.spare.take())?,
            None => raw.data,
        };
        self.keep_raw(Some((data, info)));
        Ok(())
    }

    /// Done with a card frame: in a test session it's recorded (the input video takes the
    /// buffer and gives it back when written), else it goes straight back for reuse.
    fn release(&mut self, data: Vec<u8>, info: RawInfo) {
        if !telemetry::on() {
            self.spare.give(data);
            return;
        }
        let spare = self.spare.clone();
        let format = (info.w, info.h, info.layout);
        let input = match telemetry::input_frame(data, format, info.fps, || Arc::new(move |b| spare.give(b))) {
            Ok(at) => Some(at),
            Err(data) => {
                self.spare.give(data);
                None
            }
        };
        telemetry::emit(Ev::Capture { seq: info.seq, at: info.at, copy_us: info.copy_us, w: info.w, h: info.h, input });
    }

    /// What to plan with for the GPU work a present waits for: what it takes, less the part
    /// that's clean edges (see `Governor::slack_used`).
    fn planned_gpu(&self) -> Duration {
        self.gpu_time.saturating_sub(self.governor.slack_used())
    }

    /// Whether a present is due before a new picture's GPU work would be done.
    fn would_delay_present(&self) -> bool {
        self.shared.gpu.target.load(Ordering::Relaxed) > 0
            && self.queue.front().is_some_and(|e| e.at < Instant::now() + self.planned_gpu() + DEFER_MARGIN)
    }

    /// Test sessions: what this card frame turned out to be.
    fn frame_kind(&self, seq: u64, at: Instant, kind: FrameKind, held: u32) {
        if telemetry::on() {
            telemetry::emit(Ev::Frame { seq, at, recv: Instant::now(), kind, held });
        }
    }

    fn take_slot(&mut self) -> usize {
        let s = self.next_slot;
        self.next_slot = 1 - s;
        s
    }

    fn arrive(&mut self, mut raw: RawFrame) -> Result<()> {
        let taken = Instant::now();
        let target = self.shared.gpu.target.load(Ordering::Relaxed);
        let rate_changed = self.last_raw.as_ref().is_some_and(|(_, prev)| prev.fps != raw.fps);
        let gap = rate_changed
            || self.last_at.is_none_or(|t| !self.cadence.frame(raw.at.saturating_duration_since(t).as_secs_f64()));
        if gap {
            self.cadence = Cadence::new(raw.fps);
            self.shared.gpu.content_fps.store(0, Ordering::Relaxed);
        }
        self.last_at = Some(raw.at);
        // Frame generation's textures exist only while it's on (several hundred megabytes at
        // 4K), so turning it on or off remakes them like a new format.
        let smoothing = target > 0;
        // So does switching how motion is measured.
        let hw_flow = self.shared.gpu.hw_flow.load(Ordering::Relaxed);
        let new_format = self.frames.as_ref().is_none_or(|f| {
            (f.w, f.h, f.layout, f.has_gen()) != (raw.w, raw.h, raw.decode.layout, smoothing)
        }) || (smoothing && self.made_hw_flow != hw_flow);
        if new_format {
            telemetry::note("frames", || {
                let fg = if smoothing { "on" } else { "off" };
                format!("{}x{} {:?}, frame generation {fg}", raw.w, raw.h, raw.decode.layout)
            });
            self.governor.reset();
            self.grid = Grid::new();
            self.pending = None;
            self.gpu_measured = false;
            self.gpu_time = GPU_GUESS;
            self.queue.clear();
            self.pair = None;
            self.key = None;
            self.showing = Showing::Black;
            self.frames = None;
            let method = crate::gpu::flow_method(hw_flow);
            let frames = Frames::with(&self.gpu, raw.w, raw.h, raw.decode.layout, smoothing, method)?;
            let in_use = if !smoothing { 0 } else if frames.hardware_flow() { 2 } else { 1 };
            self.shared.gpu.flow_in_use.store(in_use, Ordering::Relaxed);
            self.made_hw_flow = hw_flow;
            self.frames = Some(frames);
            let spare = self.spare.clone();
            telemetry::input_format((raw.w, raw.h, raw.decode.layout), raw.fps, || Arc::new(move |b| spare.give(b)));
        }
        let new_decode = self.last_decode != Some(raw.decode);
        self.last_decode = Some(raw.decode);
        // `client` may be stale if the window just changed; keep up before drawing.
        self.watch()?;

        let mut locked = match raw.native.as_ref().map(|sample| sample.lock()).transpose() {
            Ok(lock) => lock,
            Err(e) => {
                // The device can close while a sample is still in the queue.
                crate::log::line(&format!("video: dropping an unreadable sample ({e:#})"));
                return Ok(());
            }
        };
        // Packed samples can go straight to comparison and upload in either
        // mode. Save the repeat-detection copy while the GPU works.
        if let Some(pixels) = locked.as_ref()
            && pixels.packed(raw.w, raw.h, raw.decode.layout).is_none()
        {
            raw.data = pixels.pack(raw.w, raw.h, raw.decode.layout, self.spare.take())?;
            locked = None;
        }
        if target == 0 {
            // Straight through: decode and present now.
            self.queue.clear();
            self.grid.forget();
            self.key = None;
            let slot = self.take_slot();
            self.slot_seq[slot] = raw.seq;
            let f = self.frames.as_ref().expect("made above");
            let pixels = locked.as_ref().and_then(|p| p.packed(raw.w, raw.h, raw.decode.layout));
            f.upload(&self.gpu, pixels.unwrap_or(&raw.data))?;
            let meter = self.shared.meter.is_on();
            if !meter && !telemetry::on() {
                // UpdateSubresource has consumed the bytes. Don't hold up capture
                // if the swap chain blocks while the window is being moved.
                locked = None;
                raw.native = None;
            }
            f.decode(&self.gpu, slot, &raw.decode, false);
            self.frame_kind(raw.seq, raw.at, FrameKind::Passthrough, 0);
            self.show(Showing::Slot(slot), Some(raw.at))?;
            // For the FPS counter, whether the game's picture changed: checked after
            // presenting, so it adds no delay.
            if let Some(pixels) = locked {
                raw.data = pixels.pack(raw.w, raw.h, raw.decode.layout, self.spare.take())?;
            }
            let checked = if meter {
                let new = self.last_raw.as_ref().is_none_or(|prev| !same_picture(&prev.0, &raw.data));
                let info = raw.info();
                self.keep_raw(Some((raw.data, info)));
                Some(new)
            } else {
                self.keep_raw(None);
                let info = raw.info();
                self.release(raw.data, info);
                None
            };
            self.count_frame(raw.at, checked);
            return Ok(());
        }

        let restart = gap || new_format || new_decode || self.key.is_none();
        let pixels = locked.as_ref().and_then(|p| p.packed(raw.w, raw.h, raw.decode.layout)).unwrap_or(&raw.data);
        if !restart {
            self.since_new += 1;
            let repeat = self.last_raw.as_ref().is_some_and(|prev| same_picture(&prev.0, pixels));
            if repeat {
                self.frame_kind(raw.seq, raw.at, FrameKind::Repeat, self.since_new);
                self.count_frame(raw.at, Some(false));
                // Nothing waiting to be shown (a still picture): the screen holds this one,
                // as it does with smoothing off, so the counter counts it as a frame.
                if self.queue.is_empty() && self.shared.meter.is_on() {
                    let seen = self.on_screen(Instant::now());
                    self.shared.meter.shown(seen, false, None);
                }
                return self.keep_picture(raw, locked);
            }
        }
        self.count_frame(raw.at, Some(true));
        let restart = restart || needs_restart(&self.queue, self.next_slot);
        skip_expired(&mut self.queue, taken);
        // The last pair's frames still to be generated need its slots and motion, which this
        // picture is about to replace: make them now.
        if restart {
            self.queue.clear();
            self.pending = None;
            self.gpu_measured = false;
            self.gpu_time = self.gpu_time.min(GPU_GUESS);
        }
        while let Some(i) = self.queue.iter().position(|e| matches!(e.what, Showing::Pending(_))) {
            self.generate(i, self.plan.rest)?;
        }
        self.pair = None;
        let slot = self.take_slot();
        self.slot_seq[slot] = raw.seq;
        {
            let f = self.frames.as_ref().expect("made above");
            f.upload(&self.gpu, pixels)?;
            f.decode(&self.gpu, slot, &raw.decode, true);
        }
        let prev_key = self.key.replace(slot);
        let mut kind = FrameKind::Restart;
        let mut held_n = 0;
        let held = if restart {
            self.since_new = 0;
            None
        } else {
            let n = std::mem::take(&mut self.since_new);
            held_n = n;
            if n > MAX_CADENCE {
                kind = FrameKind::AfterStill;
            }
            let held = self.cadence.picture(n);
            if let Some(fps) = self.cadence.content_fps() {
                self.shared.gpu.content_fps.store(fps.to_bits(), Ordering::Relaxed);
            }
            // The first change after a still picture is usually a reaction to input (moving
            // through a menu, opening the map): show it now instead of a frame's time later,
            // and don't invent motion into it. Smoothing picks up again from the next one.
            if n > MAX_CADENCE { None } else { Some(held) }
        };
        let (Some(a), Some(held)) = (prev_key, held) else {
            self.frame_kind(raw.seq, raw.at, kind, held_n);
            if let Some(f) = &mut self.frames {
                f.forget_motion();
            }
            self.queue.clear();
            self.grid.forget();
            self.show(Showing::Slot(slot), Some(raw.at))?;
            return self.keep_picture(raw, locked);
        };

        // How many steps the picture's time splits into, no shorter than a refresh each.
        let span = held as f64 * self.cadence.period;
        let timing = self.vsync.next();
        if let Some((v, p)) = timing {
            self.refresh = Some((v, p, Instant::now()));
            self.note_refresh();
        }
        let refresh = timing.map_or(1.0 / 240.0, |(_, p)| p.as_secs_f64());
        // A little slack: 33.33 ms over 4.1667 ms refreshes measures as 7.99, which is 8.
        let by_refresh = (span / refresh + 0.25).floor().max(1.0) as u32;
        let steps = ((span * target as f64).round() as u32).clamp(1, MAX_STEPS).min(by_refresh);
        if steps <= 1 {
            self.frame_kind(raw.seq, raw.at, FrameKind::Single, held_n);
            // No motion was measured for this pair. The next pair mustn't
            // compare its velocity with a stale field from a different scene.
            self.frames.as_mut().expect("made above").forget_motion();
            self.queue.clear();
            self.grid.forget();
            self.show(Showing::Slot(slot), Some(raw.at))?;
            return self.keep_picture(raw, locked);
        }
        self.frame_kind(raw.seq, raw.at, FrameKind::Pair, held_n);
        let submitted = Instant::now();
        let was = self.governor.level();
        let pair = quality::Pair { frames: steps - 1, span, waited: self.gpu_time.as_secs_f64() };
        self.plan = self.governor.plan(&pair, submitted);
        let level = self.governor.level();
        if level != was {
            let why = if level > was { "the GPU has room" } else { "the GPU is busy" };
            crate::log::line(&format!("smoothing: {} quality ({why})", level.name()));
            telemetry::note("quality", || level.name().into());
        }
        self.shared.meter.set_quality(Some(level));
        let f = self.frames.as_mut().expect("made above");
        self.timer.time(&self.gpu, Work::Motion, || f.estimate(&self.gpu, a, slot));
        if telemetry::on() {
            f.request_counts(&self.gpu, raw.seq);
        }
        self.pair = Some((a, slot));

        // Line the frames up on refreshes: the first right after the next
        // vblank the GPU can make, or straight after what's still waiting from the previous
        // pair, so spacing stays even and nothing is dropped when a picture arrives a little
        // early.
        let now = Instant::now();
        let step = span / steps as f64;
        let offsets = self.grid.offsets(steps, step, timing.map(|(_, p)| p));
        let every = offsets[1];
        let end = steps as usize;
        let (first, first_index, skipped) = {
            let (mut first, skip, pull) = match timing {
                Some((next, period)) => {
                    let ready = now.max(submitted + self.gpu_time);
                    let at = first_present(next, period, ready);
                    // When would it have been ready without waiting behind a present?
                    let wait = taken.saturating_duration_since(raw.at + Duration::from_micros(raw.copy_us.into()));
                    let could = first_present(next, period, ready - wait);
                    let place = self.grid.place(at, could, every, period, now);
                    if place.skip {
                        telemetry::note("pacing", || format!("picture {}: a generated frame left out to take delay back", raw.seq));
                    }
                    if place.pull {
                        telemetry::note("pacing", || format!("picture {}: its real picture a refresh early to take delay back", raw.seq));
                    }
                    (place.first, place.skip, place.pull.then_some(period))
                }
                None => (now, false, None),
            };
            // Still busy with the last pair (the game's last picture came late and this one
            // early, or a slow pair pushed things later): fit what's waiting in before this pair.
            let refresh = timing.map_or(every, |(_, p)| p);
            let (start, dropped) = catch_up(&mut self.queue, first, every, refresh);
            first = start;
            let start_step = 1 + usize::from(skip);
            let at = |j: usize| first + (offsets[j] - offsets[start_step]);
            // Only shorten the final interval if it has a refresh to spare.
            let pull = pull.filter(|&p| offsets[end] - offsets[end - 1] >= p * 2).unwrap_or_default();
            let real_at = at(end) - pull;
            let previous = self.queue.back().map(|e| e.at).or(self.grid.last);
            let from = interpolation_start(previous, first, every, refresh);
            self.grid.last = Some(real_at);
            let first_index = self.queue.len();
            for j in start_step..end {
                // When some intervals are two refreshes and others one, motion should
                // advance twice as far across the long intervals.
                let t = (at(j) - from).as_secs_f32() / (real_at - from).as_secs_f32();
                self.queue.push_back(Entry { at: at(j), what: Showing::Pending(t), arrived: None });
            }
            self.queue.push_back(Entry { at: real_at, what: Showing::Slot(slot), arrived: Some(raw.at) });
            (first, first_index, dropped + u32::from(skip))
        };
        self.generate(first_index, self.plan.first)?;
        if self.pending.is_none()
            && let Ok(fence) = self.gpu.fence()
        {
            self.pending = Some((fence, submitted, raw.seq));
        } else {
            // Submit even if an older fence is still outstanding.
            unsafe { self.gpu.ctx.Flush() };
        }
        if telemetry::on() {
            telemetry::emit(Ev::Pair(telemetry::PairPlan {
                seq: raw.seq,
                at: now,
                held,
                steps,
                target,
                content_fps: self.shared.gpu.content_fps(),
                gpu_guess: self.gpu_time,
                first,
                every: offsets[end] / steps,
                skipped,
                backlog_cleared: false,
                refresh: timing.map(|(_, p)| p),
            }));
        }
        // A native 4K sample still needs a copy for the next repeat check.
        // Submit an already due frame before that copy can cost a refresh.
        if self.queue.front().is_some_and(|e| e.at <= Instant::now()) {
            self.present_front()?;
        }
        self.keep_picture(raw, locked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_can_still_make_the_current_refresh_after_its_normal_submit_time() {
        let start = Instant::now();
        let period = Duration::from_micros(4000);
        let next = start + period;
        let first = |us| first_present(next, period, start + Duration::from_micros(us));
        assert_eq!(first(2800), first(0));
        assert_eq!(first(2801), first(0) + period);
        assert_eq!(first(6801), first(0) + period * 2);
        assert_eq!(first_present(next + period * 3, period, start), first(0));
    }

    #[test]
    fn cadence_of_a_30fps_game_on_a_60hz_card() {
        let mut c = Cadence::new(60.0);
        for _ in 0..10 {
            assert!(c.frame(1.0 / 60.0));
            assert_eq!(c.picture(2), 2);
        }
        assert!((c.content_fps().unwrap() - 30.0).abs() < 0.5);
    }

    #[test]
    fn first_pair_uses_the_new_capture_rate() {
        let mut c = Cadence::new(120.0);
        assert!(c.frame(0.0085));
        assert_eq!(c.picture(2), 2);
        assert!((c.content_fps().unwrap() - 60.0).abs() < 0.1);
        assert_eq!(Cadence::new(0.0).period, 1.0 / 60.0);
    }

    #[test]
    fn a_pause_counts_as_one_picture() {
        let mut c = Cadence::new(60.0);
        for _ in 0..10 {
            c.picture(2);
        }
        // Still for 20 card frames, then moving again: the move took one picture's time.
        assert_eq!(c.picture(20), 2);
        // A dropped frame in a 30 fps game: held for 3.
        assert_eq!(c.picture(3), 3);
    }

    #[test]
    fn gaps_are_noticed() {
        let mut c = Cadence::new(60.0);
        assert!(c.frame(0.017));
        assert!(!c.frame(0.5));
    }

    #[test]
    fn fit_is_whole_pixels_and_centred() {
        assert_eq!(fit((2560, 1440), 16.0 / 9.0), [0.0, 0.0, 2560.0, 1440.0]);
        assert_eq!(fit((5120, 1440), 16.0 / 9.0), [1280.0, 0.0, 2560.0, 1440.0]);
        let r = fit((1001, 700), 16.0 / 9.0);
        assert_eq!(r[2], 1001.0);
        assert_eq!(r[3], 563.0);
    }

    fn waiting(start: Instant, spacing: Duration, kinds: &[bool]) -> VecDeque<Entry> {
        kinds
            .iter()
            .enumerate()
            .map(|(i, &real)| Entry {
                at: start + spacing * i as u32,
                what: if real { Showing::Slot(0) } else { Showing::Generated(i) },
                arrived: None,
            })
            .collect()
    }

    #[test]
    fn after_a_stall_skip_expired_intermediates_and_protect_both_slots() {
        let t = Instant::now();
        let r = Duration::from_millis(8);
        let mut q = waiting(t, r, &[false, false, false, true, false, true]);
        q[1].what = Showing::Pending(0.5);
        q[2].what = Showing::Pending(0.75);
        q[3].what = Showing::Slot(0);
        q[5].what = Showing::Slot(1);
        skip_expired(&mut q, t + r * 2);
        assert!(matches!(q[0].what, Showing::Pending(0.75)));
        skip_expired(&mut q, t + r * 5);
        assert!(matches!(q[0].what, Showing::Slot(0)));
        assert!(needs_restart(&q, 0) && needs_restart(&q, 1));
        q.pop_front();
        assert!(!needs_restart(&q, 0));
        skip_expired(&mut q, t + r * 5);
        assert_eq!(q.len(), 1);
        assert!(matches!(q[0].what, Showing::Slot(1)));
    }

    #[test]
    fn on_schedule_nothing_moves() {
        let t = Instant::now();
        let (r, every) = (Duration::from_micros(4167), Duration::from_micros(8333));
        let mut q = waiting(t, every, &[false, false, true]);
        let before: Vec<Instant> = q.iter().map(|e| e.at).collect();
        let (first, dropped) = catch_up(&mut q, t + every * 3, every, r);
        assert_eq!((first, dropped), (t + every * 3, 0));
        assert_eq!(q.iter().map(|e| e.at).collect::<Vec<_>>(), before);
    }

    #[test]
    fn interpolation_follows_a_one_refresh_shift_but_ignores_stalls() {
        let r = Duration::from_micros(4167);
        let first = Instant::now();
        let start = |gap| interpolation_start(Some(first - r * gap), first, r * 2, r);
        for gap in 1..=3 {
            assert_eq!(start(gap), first - r * gap);
        }
        assert_eq!(start(10), first - r * 2);
        assert_eq!(interpolation_start(None, first, r * 2, r), first - r * 2);
    }

    #[test]
    fn fractional_refreshes_stay_on_rate_across_picture_boundaries() {
        for (hz, target) in [(144, 120), (165, 120), (165, 60), (144, 60)] {
            let mut grid = Grid::new();
            let r = Duration::from_secs_f64(1.0 / hz as f64);
            let steps = target / 30;
            let mut elapsed = Duration::ZERO;
            for frame in 0..300 {
                let offsets = grid.offsets(steps, 1.0 / target as f64, Some(r));
                for i in 1..=steps {
                    let due = elapsed + offsets[i as usize];
                    let ideal = (frame * steps + i) as f64 / target as f64;
                    assert!((due.as_secs_f64() - ideal).abs() <= r.as_secs_f64() * 0.501);
                    let gap = offsets[i as usize] - offsets[i as usize - 1];
                    assert!(gap == r * (hz / target) || gap == r * hz.div_ceil(target));
                }
                elapsed += offsets[steps as usize];
            }
            assert_eq!(elapsed, r * (10 * hz));
        }
    }

    #[test]
    fn near_integer_rates_lock_and_a_restart_resets_the_fraction() {
        let mut grid = Grid::new();
        let r = Duration::from_secs_f64(1.0 / 240.0);
        for _ in 0..300 {
            assert_eq!(grid.offsets(4, 1.0 / 119.88, Some(r))[4], r * 8);
        }
        let r = Duration::from_secs_f64(1.0 / 144.0);
        let first = grid.offsets(4, 1.0 / 120.0, Some(r));
        assert_ne!(grid.phase, 0.0);
        grid.forget();
        assert_eq!(grid.offsets(4, 1.0 / 120.0, Some(r)), first);
    }

    #[test]
    fn pending_frames_only_need_a_texture_when_generated() {
        let mut q = waiting(Instant::now(), Duration::from_millis(4), &[false; 7]);
        for e in &mut q {
            e.what = Showing::Pending(0.5);
        }
        let mut showing = Showing::Slot(0);
        for i in 0..7 {
            let out = free_output(showing, &q).unwrap();
            assert_eq!(out, i % 2);
            q.front_mut().unwrap().what = Showing::Generated(out);
            assert_ne!(free_output(showing, &q), Some(out));
            showing = q.pop_front().unwrap().what;
        }
        let mut q = waiting(Instant::now(), Duration::from_millis(4), &[false; crate::gpu::OUTS]);
        assert_eq!(free_output(Showing::Black, &q), None);
        q.remove(3);
        assert_eq!(free_output(Showing::Black, &q), Some(3));
    }

    #[test]
    fn catch_up_spreads_shorter_intervals_and_omissions() {
        let t = Instant::now();
        let r = Duration::from_millis(4);
        let mut q = waiting(t, r * 2, &[false, false, false, true]);
        assert_eq!(catch_up(&mut q, t + r * 7, r * 2, r), (t + r * 7, 0));
        assert!(q.iter().map(|e| e.at).eq([t, t + r, t + r * 3, t + r * 5]));

        let mut q = waiting(t, r, &[false, false, false, false, false, false, false, true]);
        assert_eq!(catch_up(&mut q, t + r * 4, r, r), (t + r * 4, 4));
        assert!(q.iter().map(|e| e.what).eq([
            Showing::Generated(0), Showing::Generated(2), Showing::Generated(5), Showing::Slot(0)
        ]));
    }

    #[test]
    fn an_early_picture_squeezes_the_wait_instead_of_dropping_it() {
        // 120 on 240 Hz: three frames (the last one real) 2 refreshes apart, but the next pair
        // wants to start 4 refreshes after the first of them.
        let t = Instant::now();
        let (r, every) = (Duration::from_micros(4167), Duration::from_micros(8334));
        let mut q = waiting(t, every, &[false, false, true]);
        let (first, dropped) = catch_up(&mut q, t + r * 4, every, r);
        assert_eq!(dropped, 0, "all three still shown");
        assert_eq!(q.iter().map(|e| e.at).collect::<Vec<_>>(), [t, t + r, t + r * 2]);
        assert_eq!(first, t + r * 4, "the next pair still starts when it wanted to");
    }

    #[test]
    fn with_no_room_generated_frames_go_but_never_the_real_picture() {
        // 240 on 240 Hz: six waiting, a refresh apart, room for three.
        let t = Instant::now();
        let r = Duration::from_micros(4167);
        let mut q = waiting(t, r, &[false, false, false, false, false, true]);
        let (first, dropped) = catch_up(&mut q, t + r * 3, r, r);
        assert_eq!(dropped, 3);
        assert!(matches!(q.back().unwrap().what, Showing::Slot(_)), "the real picture stays");
        assert!(matches!(q.front().unwrap().what, Showing::Generated(0)), "the next one due stays");
        assert_eq!(first, t + r * 3);
    }

    #[test]
    fn duplicate_detection() {
        let a = vec![100u8; 4096];
        let mut b = a.clone();
        assert!(same_picture(&a, &b));
        b[100] = 102;
        assert!(same_picture(&a, &b), "noise within 2 levels");
        b[200] = 110;
        assert!(!same_picture(&a, &b));
        let a = vec![100u8; 1 << 18];
        let mut b = a.clone();
        b[a.len() / 2] += 2;
        assert!(same_picture(&a, &b));
        b[a.len() / 2] += 1;
        assert!(!same_picture(&a, &b));
        b[a.len() / 2] = 100;
        b[a.len() - 1] = 97;
        assert!(!same_picture(&a, &b), "a change outside the quick probes");
        assert!(!same_picture(&a, &b[1..]));
    }

    /// Runs a grid over pictures that could be shown from `ready` refreshes after each arrives
    /// (every 8 refreshes, four steps of two): the gaps between pairs, in refreshes.
    fn run_grid(ready: impl Fn(u32) -> u32, n: u32, step: u32) -> Vec<(i64, bool)> {
        let r = Duration::from_micros(4167);
        let t0 = Instant::now();
        let mut g = Grid::new();
        let mut out = vec![];
        for i in 0..n {
            let at = t0 + r * (8 * i + ready(i));
            let before = g.last;
            let place = g.place(at, at, r * step, r, t0 + r * (8 * i));
            if let Some(b) = before {
                let gap = (place.first.saturating_duration_since(b).as_secs_f64() / r.as_secs_f64()).round() as i64;
                out.push((gap, place.skip));
            }
            let steps = 8 / step - u32::from(place.skip);
            g.last = Some(place.first + r * step * (steps - 1) - if place.pull { r } else { Duration::ZERO });
        }
        out
    }

    #[test]
    fn a_wobbly_vblank_is_not_a_backlog() {
        let t0 = Instant::now();
        let r = Duration::from_micros(4167);
        let mut q = waiting(t0, r * 2, &[false, true]);
        let due: Vec<Instant> = q.iter().map(|e| e.at).collect();
        // The next pair on the even step, as a vblank measured 30 us early has it.
        let first = due[1] + r * 2 - Duration::from_micros(30);
        assert_eq!(catch_up(&mut q, first, r * 2, r), (first, 0));
        assert!(q.iter().map(|e| e.at).eq(due));
    }

    #[test]
    fn a_start_a_little_late_at_a_refresh_per_frame_is_taken_back() {
        // Two refreshes late at first (the GPU's time not measured yet): no hiccup, and not for good.
        let gaps = run_grid(|i| if i < 3 { 3 } else { 1 }, 300, 1);
        assert_eq!(gaps.iter().filter(|(_, skip)| *skip).count(), 2);
    }

    #[test]
    fn jitter_across_a_refresh_leaves_the_steps_even() {
        let gaps = run_grid(|i| 1 + (i * 7919 % 13 > 6) as u32, 900, 2);
        let uneven = gaps.iter().filter(|(g, _)| *g != 2).count();
        assert!(uneven <= 1, "{uneven} uneven steps of {}", gaps.len());
    }

    #[test]
    fn delay_after_a_late_picture_is_taken_back() {
        let gaps = run_grid(|i| if i == 10 { 2 } else { 1 }, 300, 2);
        assert_eq!(gaps.iter().filter(|(g, _)| *g == 3).count(), 1, "late once");
        assert_eq!(gaps.iter().filter(|(g, _)| *g == 1).count(), 1, "and back once");
        assert_eq!(gaps.iter().map(|(g, _)| g - 2).sum::<i64>(), 0);
    }

    #[test]
    fn delay_is_taken_back_on_a_display_with_a_refresh_per_frame() {
        // A step is one refresh: a generated frame is left out once.
        let gaps = run_grid(|i| if i == 10 { 2 } else { 1 }, 300, 1);
        assert_eq!(gaps.iter().filter(|(_, skip)| *skip).count(), 1);
    }

    /// 30 -> 120 at 240 Hz as the presenter runs it: a picture that arrives just before the
    /// last one's present waits for it (`would_delay_present`). Returns from arrival to the
    /// first frame of each pair, in milliseconds.
    fn run_waiting(n: u32, gpu_us: impl Fn(u32) -> u64) -> Vec<f64> {
        let r = Duration::from_micros(4167);
        let every = r * 2;
        let t0 = Instant::now();
        let on_refresh = |t: Instant| t0 + r * (t.saturating_duration_since(t0).as_micros() as u64).div_ceil(4167) as u32;
        let mut g = Grid::new();
        let mut out = vec![];
        for i in 0..n {
            let arrival = t0 + Duration::from_micros(33_333 * u64::from(i) + 700);
            let gpu = Duration::from_micros(gpu_us(i));
            let start = match g.last {
                Some(due) if due > arrival && due < arrival + gpu + DEFER_MARGIN => due,
                _ => arrival,
            };
            let place = g.place(on_refresh(start + gpu), on_refresh(arrival + gpu), every, r, start);
            out.push(place.first.saturating_duration_since(arrival).as_secs_f64() * 1000.0);
            g.last = Some(place.first + every * 3 - if place.pull { r } else { Duration::ZERO });
        }
        out
    }

    #[test]
    fn a_picture_waiting_behind_the_last_ones_present_does_not_hold_delay_up() {
        // The first pairs go by the 8 ms guess, before the GPU's time is measured; then 5 ms
        // (copy, GPU work and margin at 4K).
        let d = run_waiting(300, |i| if i < 3 { 8000 } else { 5000 });
        let late: Vec<f64> = d[150..].to_vec();
        let mean = late.iter().sum::<f64>() / late.len() as f64;
        // Two refreshes after arrival (the clocks drift it up to a little more before the next
        // move), not three behind the wait (12 ms and more, for good).
        assert!(mean < 9.5, "{mean:.1} ms from arrival to the first frame: {:?}", &d[..40]);
    }

    #[test]
    fn moving_earlier_too_eagerly_backs_off() {
        // One picture in 100 needs a refresh more.
        let gaps = run_grid(|i| if i % 100 == 99 { 2 } else { 1 }, 5000, 2);
        let uneven = gaps.iter().filter(|(g, _)| *g != 2).count();
        assert!(uneven <= 30, "{uneven} uneven steps");
    }

    #[test]
    fn a_stalled_screen_does_not_pile_up_frames() {
        let spare = Spare::default();
        let (tx, rx) = mpsc::sync_channel(BACKLOG);
        let presenter = Presenter { tx, spare: spare.clone(), wake: Arc::new(Wake::new()) };
        let decode = Decoding {
            layout: crate::video::Layout::Nv12,
            hdr: false,
            matrix: crate::convert::Matrix::Bt709,
            gamut_2020: false,
            full_range: false,
            white_nits: 203.0,
        };
        // A second of frames, with nothing taking them (Present is stuck).
        for seq in 0..60 {
            presenter.push(RawFrame {
                data: vec![0; 16],
                native: None,
                w: 4,
                h: 2,
                decode,
                at: Instant::now(),
                seq,
                copy_us: 0,
                fps: 60.0,
            });
        }
        let waiting: Vec<u64> = rx.try_iter().map(|f| f.seq).collect();
        assert!(waiting.len() <= 8, "{} frames piled up", waiting.len());
        assert!(waiting.iter().copied().eq(0..waiting.len() as u64), "out of order: {waiting:?}");
        assert!(spare.take().capacity() > 0, "dropped frames' buffers go back to be filled again");
    }
}
