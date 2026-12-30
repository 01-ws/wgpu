//! mythics-engine patch: what Metal alone can tell of a frame.
//!
//! How long the graphics chip was at work ([`card_busy`]), from when each command buffer was
//! begun and ended, and when each picture was on the screen ([`shown`]). Both are said by
//! the system once it knows, on a thread of its own.

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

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
}

/// One picture on its way to the screen, by [`now`]'s clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Picture {
    /// The frame it is of, as [`drawing`] was last told when it was handed over.
    pub of: u64,
    /// When it was handed over.
    pub handed: f64,
    /// When the chip had drawn it.
    pub drawn: f64,
    /// When it was on the screen; nought where it never was.
    pub shown: f64,
}

/// The pictures handed over, in their order, each with its number and whether the screen has
/// told of it. Those nobody asks for ([`pictures`]) are let go.
struct OnTheWay {
    next: u64,
    pictures: VecDeque<(u64, Picture, bool)>,
}

static ON_THE_WAY: Mutex<OnTheWay> = Mutex::new(OnTheWay {
    next: 0,
    pictures: VecDeque::new(),
});

/// The most pictures kept for who asks.
const KEPT: usize = 64;

/// A picture is handed over now: its number.
pub(super) fn handed_over(handed: f64) -> u64 {
    let mut way = ON_THE_WAY.lock();
    let number = way.next;
    way.next += 1;
    if way.pictures.len() >= KEPT {
        way.pictures.pop_front();
    }
    let picture = Picture {
        of: DRAWING.load(Ordering::Relaxed),
        handed,
        drawn: 0.0,
        shown: 0.0,
    };
    way.pictures.push_back((number, picture, false));
    number
}

fn of_picture(number: u64, tell: impl FnOnce(&mut (u64, Picture, bool))) {
    let mut way = ON_THE_WAY.lock();
    if let Some(picture) = way.pictures.iter_mut().find(|(of, ..)| *of == number) {
        tell(picture);
    }
}

/// The chip had drawn it.
pub(super) fn was_drawn(number: u64, at: f64) {
    of_picture(number, |(_, picture, _)| picture.drawn = at);
}

/// The pictures the screen has told of since this was last called, in their order.
pub fn pictures() -> Vec<Picture> {
    let mut way = ON_THE_WAY.lock();
    let mut told = Vec::new();
    while let Some((_, picture, true)) = way.pictures.front().copied() {
        told.push(picture);
        way.pictures.pop_front();
    }
    told
}

static DRAWING: AtomicU64 = AtomicU64::new(0);

/// The frame being drawn is this one: the picture handed over next is its.
pub fn drawing(frame: u64) {
    DRAWING.store(frame, Ordering::Relaxed);
}

struct Screen {
    last: f64,
    told: Shown,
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
    },
});

/// A picture handed over at `handed` was shown at `at`; at nought it never was.
pub(super) fn was_shown(number: u64, handed: f64, at: f64) {
    of_picture(number, |(_, picture, told)| {
        picture.shown = at;
        *told = true;
    });
    let mut screen = SCREEN.lock();
    if at <= 0.0 {
        screen.told.skipped += 1;
        return;
    }
    let apart = at - screen.last;
    if screen.last > 0.0 && apart > 0.0 {
        let told = &mut screen.told;
        told.shown += 1;
        told.apart += apart;
        told.apart_squared += apart * apart;
        told.longest = told.longest.max(apart);
        told.waited += at - handed;
    }
    screen.last = screen.last.max(at);
}

/// [`Shown`] since this was last called.
pub fn shown() -> Shown {
    core::mem::take(&mut SCREEN.lock().told)
}
