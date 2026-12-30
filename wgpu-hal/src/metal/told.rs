//! mythics-engine patch: what Metal alone can tell of a frame.
//!
//! How long the graphics chip was at work ([`card_busy`]), from when each command buffer was
//! begun and ended, and when each picture was on the screen ([`shown`]). Both are said by
//! the system once it knows, on a thread of its own.

use core::sync::atomic::{AtomicU64, Ordering};
use core::time::Duration;

use parking_lot::{Condvar, Mutex};

#[link(name = "QuartzCore", kind = "framework")]
unsafe extern "C" {
    /// The clock the two are told by, in seconds.
    fn CACurrentMediaTime() -> f64;
}

/// Now, by the clock pictures are shown by.
pub fn now() -> f64 {
    // SAFETY: a call without arguments that reads a clock.
    unsafe { CACurrentMediaTime() }
}

struct Busy {
    until: f64,
    seconds: f64,
}

static BUSY: Mutex<Busy> = Mutex::new(Busy {
    until: 0.0,
    seconds: 0.0,
});

/// A command buffer ran from one moment to another. What runs side by side is counted once.
pub(super) fn ran(from: f64, until: f64) {
    if from <= 0.0 || until <= from {
        return;
    }
    let mut busy = BUSY.lock();
    let begun = from.max(busy.until);
    if until > begun {
        busy.seconds += until - begun;
        busy.until = until;
    }
}

/// The seconds the graphics chip was at work since the program began.
pub fn card_busy() -> f64 {
    BUSY.lock().seconds
}

/// What became of the pictures handed to the screen since it was last asked.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Shown {
    /// Pictures that were on the screen.
    pub shown: u32,
    /// Pictures handed over that never were: a newer one came first.
    pub skipped: u32,
    /// Seconds between one shown and the next: all of them, their squares, and the longest.
    pub apart: f64,
    pub apart_squared: f64,
    pub longest: f64,
    /// Seconds from being handed over to being on the screen, all of them.
    pub waited: f64,
    /// Seconds from when the picture's frame was begun ([`begin`]) to being on the screen, and
    /// how many pictures that is known of.
    pub since_begun: f64,
    pub begun: u32,
}

/// Frames whose beginnings are kept: more are never under way.
const KEPT: usize = 32;

struct Screen {
    last: f64,
    told: Shown,
    /// The newest frame whose picture was shown or passed over.
    done: u64,
    /// When each of the last frames was begun, by its number.
    begun: [(u64, f64); KEPT],
}

static SCREEN: Mutex<Screen> = Mutex::new(Screen {
    last: 0.0,
    told: Shown {
        shown: 0,
        skipped: 0,
        apart: 0.0,
        apart_squared: 0.0,
        longest: 0.0,
        waited: 0.0,
        since_begun: 0.0,
        begun: 0,
    },
    done: 0,
    begun: [(0, 0.0); KEPT],
});

/// Woken with every picture that was shown or passed over.
static A_PICTURE_IS_DONE: Condvar = Condvar::new();

/// The frame being drawn ([`drawing`]).
static DRAWING: AtomicU64 = AtomicU64::new(0);

/// Frame number `frame` begins: numbers go up by one, from one.
pub fn begin(frame: u64) {
    SCREEN.lock().begun[frame as usize % KEPT] = (frame, now());
}

/// The picture handed over next is this frame's.
pub fn drawing(frame: u64) {
    DRAWING.store(frame, Ordering::Relaxed);
}

/// The frame whose picture is being handed over.
pub(super) fn drawn_now() -> u64 {
    DRAWING.load(Ordering::Relaxed)
}

/// Waits until the picture of frame `frame` or of a later one has been shown or passed over, and
/// no longer than `at_most`. Says whether it has.
pub fn wait_until_seen(frame: u64, at_most: Duration) -> bool {
    let mut screen = SCREEN.lock();
    !A_PICTURE_IS_DONE
        .wait_while_for(&mut screen, |screen| screen.done < frame, at_most)
        .timed_out()
}

/// The picture of `frame`, handed over at `handed`, was shown at `at`; at nought it never was.
pub(super) fn was_shown(frame: u64, handed: f64, at: f64) {
    let mut screen = SCREEN.lock();
    screen.done = screen.done.max(frame);
    A_PICTURE_IS_DONE.notify_all();
    if at <= 0.0 {
        screen.told.skipped += 1;
        return;
    }
    let apart = at - screen.last;
    let begun = screen.begun[frame as usize % KEPT];
    if screen.last > 0.0 && apart > 0.0 {
        let told = &mut screen.told;
        told.shown += 1;
        told.apart += apart;
        told.apart_squared += apart * apart;
        told.longest = told.longest.max(apart);
        told.waited += at - handed;
        if begun.0 == frame && at > begun.1 {
            told.since_begun += at - begun.1;
            told.begun += 1;
        }
    }
    screen.last = screen.last.max(at);
}

/// [`Shown`] since this was last called.
pub fn shown() -> Shown {
    core::mem::take(&mut SCREEN.lock().told)
}
