//! bevy-render-targets patch: submissions handed to the driver from a thread of their own.
//!
//! `vkQueueSubmit` is a call of 0.1 ms with the drivers of Windows. RADV takes 1 ms and more
//! for a frame of some fifty command buffers, and whoever submits stands still for it. What
//! a submission is made of is settled before the call: its command buffers are finished, its
//! semaphores chosen, its fence value given. So the call itself is made by another thread, in
//! the order the submissions came, and the renderer goes on.
//!
//! Whatever else touches the queue ([`HandOver::queue`]) first waits until every submission
//! given before it has gone: a present waits for a semaphore that has to be on its way, and a
//! wait for idle has to wait for all. An error of a submission is told to the next one, or to
//! whoever waits.
//!
//! Only with timeline semaphores. They may be waited for before the submission that signals
//! them is made; a fence of the pool may not.

use alloc::{collections::VecDeque, sync::Arc, vec::Vec};
use core::mem::MaybeUninit;
use std::thread::JoinHandle;

use ash::vk;
use parking_lot::{Condvar, Mutex, MutexGuard};

use super::SemaphoreList;

/// Whether submissions are handed over by a thread of their own. It costs the waking of a
/// thread, so it is on where the driver's call is a long one: on Linux.
pub static SUBMISSIONS_HAVE_A_THREAD: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(cfg!(target_os = "linux"));

/// All that `vkQueueSubmit` is told.
pub(super) struct Submission {
    pub queue: vk::Queue,
    pub commands: Vec<vk::CommandBuffer>,
    pub wait: SemaphoreList,
    pub signal: SemaphoreList,
}

impl Submission {
    /// # Safety
    ///
    /// As for `vkQueueSubmit`; the queue is the caller's alone.
    pub unsafe fn submit(mut self, device: &ash::Device, fence: vk::Fence) -> Result<(), vk::Result> {
        let info = vk::SubmitInfo::default().command_buffers(&self.commands);
        let mut timeline = MaybeUninit::uninit();
        let info =
            SemaphoreList::add_to_submit(&mut self.wait, &mut self.signal, info, &mut timeline);
        profiling::scope!("vkQueueSubmit");
        unsafe { device.queue_submit(self.queue, &[info], fence) }
    }
}

#[derive(Default)]
struct Line {
    waiting: VecDeque<Submission>,
    /// Submissions given, and submissions gone, since the device was made.
    given: u64,
    gone: u64,
    failed: Option<vk::Result>,
    closing: bool,
}

#[derive(Default)]
struct Shared {
    line: Mutex<Line>,
    came: Condvar,
    went: Condvar,
    /// Vulkan has one caller at a time on a queue.
    queue: Mutex<()>,
}

#[derive(Default)]
pub(super) struct HandOver {
    shared: Arc<Shared>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl HandOver {
    /// Gives a submission to the thread. `Err` is an earlier one's.
    ///
    /// # Safety
    ///
    /// As for `vkQueueSubmit`, until the submission has gone; `device` outlives this.
    pub unsafe fn give(
        &self,
        device: &ash::Device,
        submission: Submission,
    ) -> Result<(), vk::Result> {
        {
            let mut thread = self.thread.lock();
            if thread.is_none() {
                let shared = Arc::clone(&self.shared);
                let its_device = device.clone();
                let started = std::thread::Builder::new()
                    .name("vkQueueSubmit".into())
                    .spawn(move || shared.run(&its_device));
                match started {
                    Ok(started) => *thread = Some(started),
                    // No thread to be had: made here, after those before it. There are none.
                    Err(_) => {
                        let _queue = self.shared.queue.lock();
                        return unsafe { submission.submit(device, vk::Fence::null()) };
                    }
                }
            }
        }
        let mut line = self.shared.line.lock();
        if let Some(failed) = line.failed {
            return Err(failed);
        }
        line.given += 1;
        line.waiting.push_back(submission);
        drop(line);
        self.shared.came.notify_one();
        Ok(())
    }

    /// The queue, for a call of one's own: every submission given before this has gone, and
    /// none goes while the guard is held.
    pub fn queue(&self) -> Result<MutexGuard<'_, ()>, vk::Result> {
        let mut line = self.shared.line.lock();
        let given = line.given;
        while line.gone < given {
            self.shared.went.wait(&mut line);
        }
        if let Some(failed) = line.failed {
            return Err(failed);
        }
        drop(line);
        Ok(self.shared.queue.lock())
    }

    /// Lets what was given go and ends the thread. Before the device is destroyed.
    pub fn close(&self) {
        self.shared.line.lock().closing = true;
        self.shared.came.notify_all();
        if let Some(thread) = self.thread.lock().take() {
            let _ = thread.join();
        }
    }
}

impl Shared {
    fn run(&self, device: &ash::Device) {
        loop {
            let submission = {
                let mut line = self.line.lock();
                loop {
                    if let Some(submission) = line.waiting.pop_front() {
                        break submission;
                    }
                    if line.closing {
                        return;
                    }
                    self.came.wait(&mut line);
                }
            };
            let done = {
                let _queue = self.queue.lock();
                unsafe { submission.submit(device, vk::Fence::null()) }
            };
            let mut line = self.line.lock();
            line.gone += 1;
            if let Err(error) = done {
                // What comes after it waits for a semaphore it never signals.
                line.failed.get_or_insert(error);
                line.gone += line.waiting.len() as u64;
                line.waiting.clear();
            }
            drop(line);
            self.went.notify_all();
        }
    }
}
