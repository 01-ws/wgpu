use alloc::{sync::Arc, vec::Vec};
use std::time::{Duration, Instant};

use gpu_allocator::{d3d12::AllocationCreateDesc, MemoryLocation};
use parking_lot::Mutex;
use windows::Win32::Graphics::{Direct3D12, Dxgi};

use crate::{
    auxil::dxgi::{name::ObjectExt as _, result::HResult as _},
    dx12::conv,
    AllocationSizes,
};

#[derive(Debug)]
pub(crate) enum AllocationType {
    Buffer,
    Texture,
    AccelerationStructure,
}

#[derive(Debug)]
enum AllocationInner {
    /// This resource is suballocated from a heap.
    Placed {
        inner: gpu_allocator::d3d12::Allocation,
    },
    /// This resource is a committed resource and does not belong to a
    /// suballocated heap. We store an approximate size, so we can manage our counters
    /// correctly.
    ///
    /// This is only used for Intel Xe drivers, which have a bug that
    /// prevents suballocation from working correctly.
    Committed { size: u64 },
    /// bevy-render-targets patch: a committed upload buffer that goes back to the
    /// [`UploadPool`] when it is freed. `size` is the size of its pool class.
    Pooled { size: u64 },
}

/// bevy-render-targets patch: committed upload buffers kept for reuse.
///
/// Without suballocation (Intel Iris Xe) every buffer is a committed resource,
/// and creating or releasing one costs the driver close to 0.1 ms. wgpu-core
/// makes one staging buffer for every `Queue::write_buffer` and
/// `Queue::write_texture` and destroys it when its submission has finished:
/// about 500 a frame in a Bevy scene, which was most of the frame time.
///
/// Where buffers are placed in the allocator's heaps one is cheaper to make
/// and not free: a match of Mythics made and released fifty a frame on an RTX
/// 4090. They are kept there as well since 28 December 2026.
///
/// Only buffers created with [`crate::MemoryFlags::TRANSIENT`] come here.
/// wgpu-core sets that flag on its staging buffers and nothing else, writes
/// all of a staging buffer before it is used, and frees it only after the GPU
/// has finished with it, so one can be handed out again as it is.
#[derive(Default)]
struct UploadPool {
    /// Idle buffers of each size class with the time they came back, oldest
    /// first.
    classes: [Vec<(Direct3D12::ID3D12Resource, Instant)>; UploadPool::CLASSES],
    last_trim: Option<Instant>,
}

impl UploadPool {
    /// The smallest class. A committed buffer takes at least this much memory.
    const MIN_SHIFT: u32 = 16;
    /// The largest class (16 MiB). Larger buffers are not kept.
    const MAX_SHIFT: u32 = 24;
    const CLASSES: usize = (Self::MAX_SHIFT - Self::MIN_SHIFT + 1) as usize;
    /// How much idle memory one class may hold.
    const CLASS_BYTES: u64 = 64 << 20;
    /// An idle buffer nobody has asked for in this long is released.
    const MAX_IDLE: Duration = Duration::from_secs(5);
    const TRIM_INTERVAL: Duration = Duration::from_millis(50);
    /// Buffers released from one class in one trim, to spread the cost: releasing one takes
    /// the driver up to a tenth of a millisecond, and 64 at once, after a level's loading, were
    /// a frame 7 ms long every half second for some seconds.
    const TRIM_BATCH: usize = 3;

    /// The class size for a buffer of `size` bytes, if such buffers are pooled.
    fn class_size(size: u64) -> Option<u64> {
        let class = size.max(1 << Self::MIN_SHIFT).checked_next_power_of_two()?;
        (class <= 1 << Self::MAX_SHIFT).then_some(class)
    }

    fn index(class_size: u64) -> usize {
        (class_size.trailing_zeros() - Self::MIN_SHIFT) as usize
    }

    fn take(&mut self, class_size: u64) -> Option<Direct3D12::ID3D12Resource> {
        let (resource, _) = self.classes[Self::index(class_size)].pop()?;
        Some(resource)
    }

    /// Keeps `resource` for reuse. Buffers that are not kept are returned so
    /// the caller can release them without holding the pool's lock.
    fn put(
        &mut self,
        resource: Direct3D12::ID3D12Resource,
        class_size: u64,
    ) -> Vec<Direct3D12::ID3D12Resource> {
        let now = Instant::now();
        let mut released = Vec::new();

        let class = &mut self.classes[Self::index(class_size)];
        if (class.len() as u64) < (Self::CLASS_BYTES / class_size).max(4) {
            class.push((resource, now));
        } else {
            released.push(resource);
        }

        if self
            .last_trim
            .is_none_or(|last| now.duration_since(last) >= Self::TRIM_INTERVAL)
        {
            self.last_trim = Some(now);
            for class in &mut self.classes {
                let stale = class
                    .partition_point(|&(_, idle_since)| {
                        now.duration_since(idle_since) > Self::MAX_IDLE
                    })
                    .min(Self::TRIM_BATCH);
                released.extend(class.drain(..stale).map(|(resource, _)| resource));
            }
        }

        released
    }
}

#[derive(Debug)]
pub(crate) struct Allocation {
    inner: AllocationInner,
    ty: AllocationType,
    /// bevy-render-targets patch: memory the CPU reaches (an upload or read-back buffer),
    /// for [`live`]'s count.
    host: bool,
    /// bevy-render-targets patch: the label a GPU buffer was made with, kept only while
    /// `BRT_DX12_STATS` is set, for [`live`]'s tally of the buffers alive by label.
    label: Option<std::boxed::Box<str>>,
}

/// bevy-render-targets patch: what this backend holds, logged every few seconds when
/// `BRT_DX12_STATS` is set: buffers the CPU reaches and those it does not, textures, how many
/// have memory of their own, what the allocator reserved for what it placed, the command
/// allocators and lists made so far, and what Windows counts for the process on the GPU
/// (local) and in system memory (non-local).
pub(crate) mod live {
    use core::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed};

    pub(crate) static HOST_BUFFERS: AtomicI64 = AtomicI64::new(0);
    pub(crate) static HOST_BYTES: AtomicI64 = AtomicI64::new(0);
    pub(crate) static HOST_MADE: AtomicU64 = AtomicU64::new(0);
    pub(crate) static DEVICE_BUFFERS: AtomicI64 = AtomicI64::new(0);
    pub(crate) static DEVICE_BYTES: AtomicI64 = AtomicI64::new(0);
    pub(crate) static TEXTURES: AtomicI64 = AtomicI64::new(0);
    pub(crate) static TEXTURE_BYTES: AtomicI64 = AtomicI64::new(0);
    pub(crate) static OWN_MEMORY: AtomicI64 = AtomicI64::new(0);
    pub(crate) static ALLOCATORS_MADE: AtomicU64 = AtomicU64::new(0);
    pub(crate) static LISTS_MADE: AtomicU64 = AtomicU64::new(0);
    pub(crate) static ALLOCATORS_RELEASED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static LISTS_RELEASED: AtomicU64 = AtomicU64::new(0);
    pub(crate) static SUBMITS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static LISTS_SUBMITTED: AtomicU64 = AtomicU64::new(0);
    static LOGGED_AT_MS: AtomicU64 = AtomicU64::new(0);

    pub(crate) static T_LIST_RESET: AtomicU64 = AtomicU64::new(0);
    pub(crate) static T_LIST_CREATE: AtomicU64 = AtomicU64::new(0);
    pub(crate) static T_NAME: AtomicU64 = AtomicU64::new(0);
    pub(crate) static T_CLOSE: AtomicU64 = AtomicU64::new(0);
    pub(crate) static T_ALLOCATOR_RESET: AtomicU64 = AtomicU64::new(0);
    pub(crate) static T_EXECUTE: AtomicU64 = AtomicU64::new(0);
    pub(crate) static T_PRESENT: AtomicU64 = AtomicU64::new(0);

    /// Adds the time it lives to a counter, in nanoseconds.
    pub(crate) struct Timed(Option<(&'static AtomicU64, std::time::Instant)>);

    impl Timed {
        pub(crate) fn start(into: &'static AtomicU64) -> Self {
            Self(on().then(|| (into, std::time::Instant::now())))
        }
    }

    impl Drop for Timed {
        fn drop(&mut self) {
            if let Some((into, since)) = self.0.take() {
                into.fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
            }
        }
    }

    /// The timers since the last call, in milliseconds.
    pub(super) fn take_timers() -> std::string::String {
        [
            ("list reset", &T_LIST_RESET),
            ("list create", &T_LIST_CREATE),
            ("list name", &T_NAME),
            ("list close", &T_CLOSE),
            ("allocator reset", &T_ALLOCATOR_RESET),
            ("execute", &T_EXECUTE),
            ("present", &T_PRESENT),
        ]
        .iter()
        .map(|(name, timer)| std::format!("{name} {} ms", timer.swap(0, Relaxed) / 1_000_000))
        .collect::<std::vec::Vec<_>>()
        .join(", ")
    }

    pub(crate) fn allocators_released(count: u64) {
        ALLOCATORS_RELEASED.fetch_add(count, Relaxed);
    }

    pub(crate) fn lists_released(count: u64) {
        LISTS_RELEASED.fetch_add(count, Relaxed);
    }

    pub(crate) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("BRT_DX12_STATS").is_some())
    }

    pub(super) fn count(allocation: &super::Allocation, by: i64) {
        let size = allocation.size() as i64 * by;
        let (count, bytes) = match (&allocation.ty, allocation.host) {
            (super::AllocationType::Buffer, true) => (&HOST_BUFFERS, &HOST_BYTES),
            (super::AllocationType::Buffer, false) => (&DEVICE_BUFFERS, &DEVICE_BYTES),
            _ => (&TEXTURES, &TEXTURE_BYTES),
        };
        count.fetch_add(by, Relaxed);
        bytes.fetch_add(size, Relaxed);
        if allocation.host && by > 0 {
            HOST_MADE.fetch_add(1, Relaxed);
        }
        if matches!(allocation.inner, super::AllocationInner::Committed { .. }) {
            OWN_MEMORY.fetch_add(by, Relaxed);
        }
        if let Some(label) = &allocation.label {
            let mut labelled = LABELLED.lock();
            let entry = labelled.get_or_insert_with(Default::default).entry(std::string::String::from(&**label)).or_default();
            entry.0 += by;
            entry.1 += size;
        }
    }

    /// The GPU buffers alive by the label they were made with: how many, and their bytes.
    static LABELLED: parking_lot::Mutex<Option<std::collections::HashMap<std::string::String, (i64, i64)>>> =
        parking_lot::Mutex::new(None);

    /// The labels with the most buffers alive, most first.
    pub(super) fn labelled() -> std::string::String {
        let mut labelled: std::vec::Vec<_> =
            LABELLED.lock().as_ref().map(|all| all.iter().map(|(k, v)| (k.clone(), *v)).collect()).unwrap_or_default();
        labelled.sort_by(|a, b| b.1.0.cmp(&a.1.0));
        labelled.truncate(24);
        labelled
            .iter()
            .map(|(name, (count, bytes))| std::format!("{name}: {count} in {} MiB", bytes >> 20))
            .collect::<std::vec::Vec<_>>()
            .join(", ")
    }

    static NAMED: parking_lot::Mutex<Option<std::collections::HashMap<std::string::String, u32>>> =
        parking_lot::Mutex::new(None);

    /// Counts one list or pass by its label.
    pub(crate) fn named(kind: &str, label: Option<&str>) {
        let name = std::format!("{kind} {}", label.unwrap_or("-"));
        *NAMED.lock().get_or_insert_with(Default::default).entry(name).or_default() += 1;
    }

    /// The labels counted since the last call, most first.
    pub(super) fn take_named() -> std::string::String {
        let mut named: std::vec::Vec<_> =
            NAMED.lock().take().unwrap_or_default().into_iter().collect();
        named.sort_by(|a, b| b.1.cmp(&a.1));
        named.truncate(16);
        named.iter().map(|(name, count)| std::format!("{name}: {count}")).collect::<std::vec::Vec<_>>().join(", ")
    }

    /// True every five seconds, for one caller.
    pub(super) fn due() -> bool {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
        let last = LOGGED_AT_MS.load(Relaxed);
        now >= last + 5000 && LOGGED_AT_MS.compare_exchange(last, now, Relaxed, Relaxed).is_ok()
    }
}

impl Allocation {
    pub fn placed(inner: gpu_allocator::d3d12::Allocation, ty: AllocationType) -> Self {
        Self {
            inner: AllocationInner::Placed { inner },
            ty,
            host: false,
            label: None,
        }
    }

    pub fn none(ty: AllocationType, size: u64) -> Self {
        Self {
            inner: AllocationInner::Committed { size },
            ty,
            host: false,
            label: None,
        }
    }

    pub fn size(&self) -> u64 {
        match self.inner {
            AllocationInner::Placed { ref inner } => inner.size(),
            AllocationInner::Committed { size } | AllocationInner::Pooled { size } => size,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Allocator {
    inner: Arc<Mutex<gpu_allocator::d3d12::Allocator>>,
    /// bevy-render-targets patch: see [`UploadPool`].
    upload_pool: Arc<Mutex<UploadPool>>,
    device_memblock_size: u64,
    host_memblock_size: u64,
    pub memory_budget_thresholds: wgt::MemoryBudgetThresholds,
}

impl Allocator {
    pub(crate) fn new(
        raw: &Direct3D12::ID3D12Device,
        memory_hints: &wgt::MemoryHints,
        memory_budget_thresholds: wgt::MemoryBudgetThresholds,
    ) -> Result<Self, crate::DeviceError> {
        let allocation_sizes = AllocationSizes::from_memory_hints(memory_hints);
        let device_memblock_size = allocation_sizes.min_device_memblock_size;
        let host_memblock_size = allocation_sizes.min_host_memblock_size;

        let allocator_desc = gpu_allocator::d3d12::AllocatorCreateDesc {
            device: gpu_allocator::d3d12::ID3D12DeviceVersion::Device(raw.clone()),
            debug_settings: Default::default(),
            allocation_sizes: allocation_sizes.into(),
        };

        let allocator = gpu_allocator::d3d12::Allocator::new(&allocator_desc).inspect_err(|e| {
            log::error!("Failed to create d3d12 allocator, error: {e}");
        })?;

        Ok(Self {
            inner: Arc::new(Mutex::new(allocator)),
            upload_pool: Arc::default(),
            device_memblock_size,
            host_memblock_size,
            memory_budget_thresholds,
        })
    }

    pub(crate) fn generate_report(&self) -> wgt::AllocatorReport {
        let mut upstream = self.inner.lock().generate_report();

        let allocations = upstream
            .allocations
            .iter_mut()
            .map(|alloc| wgt::AllocationReport {
                name: core::mem::take(&mut alloc.name),
                offset: alloc.offset,
                size: alloc.size,
            })
            .collect();

        let blocks = upstream
            .blocks
            .iter()
            .map(|block| wgt::MemoryBlockReport {
                size: block.size,
                allocations: block.allocations.clone(),
            })
            .collect();

        wgt::AllocatorReport {
            allocations,
            blocks,
            total_allocated_bytes: upstream.total_allocated_bytes,
            total_reserved_bytes: upstream.total_capacity_bytes,
        }
    }
}

/// To allow us to construct buffers from both a `Device` and `CommandEncoder`
/// without needing each function to take a million arguments, we create a
/// borrowed context struct that contains the relevant members.
pub(crate) struct DeviceAllocationContext<'a> {
    pub(crate) raw: &'a Direct3D12::ID3D12Device,
    pub(crate) shared: &'a super::DeviceShared,
    pub(crate) mem_allocator: &'a Allocator,
    pub(crate) counters: &'a wgt::HalCounters,
}

impl<'a> From<&'a super::Device> for DeviceAllocationContext<'a> {
    fn from(device: &'a super::Device) -> Self {
        Self {
            raw: &device.raw,
            shared: &device.shared,
            mem_allocator: &device.mem_allocator,
            counters: &device.counters,
        }
    }
}

impl<'a> From<&'a super::CommandEncoder> for DeviceAllocationContext<'a> {
    fn from(encoder: &'a super::CommandEncoder) -> Self {
        Self {
            raw: &encoder.device,
            shared: &encoder.shared,
            mem_allocator: &encoder.mem_allocator,
            counters: &encoder.counters,
        }
    }
}

impl<'a> DeviceAllocationContext<'a> {
    ///////////////////////
    // Resource Creation //
    ///////////////////////

    pub(crate) fn create_buffer(
        &self,
        desc: &crate::BufferDescriptor,
    ) -> Result<(Direct3D12::ID3D12Resource, Allocation), crate::DeviceError> {
        let is_cpu_read = desc.usage.contains(wgt::BufferUses::MAP_READ);
        let is_cpu_write = desc.usage.contains(wgt::BufferUses::MAP_WRITE);

        let location = match (is_cpu_read, is_cpu_write) {
            (true, true) => MemoryLocation::CpuToGpu,
            (true, false) => MemoryLocation::GpuToCpu,
            (false, true) => MemoryLocation::CpuToGpu,
            (false, false) => MemoryLocation::GpuOnly,
        };

        let mut raw_desc = conv::map_buffer_descriptor(desc);

        // bevy-render-targets patch: wgpu-core's staging buffers are reused instead of created
        // and destroyed every frame (`UploadPool`), on every adapter.
        let pool_class = (location == MemoryLocation::CpuToGpu
            && desc.memory_flags.contains(crate::MemoryFlags::TRANSIENT))
        .then(|| UploadPool::class_size(raw_desc.Width))
        .flatten();
        if let Some(class_size) = pool_class {
            let allocation = Allocation {
                inner: AllocationInner::Pooled { size: class_size },
                ty: AllocationType::Buffer,
                host: true,
                label: None,
            };
            let pooled = self.mem_allocator.upload_pool.lock().take(class_size);
            if let Some(resource) = pooled {
                self.counters.buffer_memory.add(allocation.size() as isize);
                return Ok((resource, allocation));
            }
            raw_desc.Width = class_size;
        }

        let allocation_info =
            self.error_if_would_oom_on_resource_allocation(&raw_desc, location)?;

        // One that is kept has memory of its own: it stays for as long as it is asked for, and
        // would hold a block of the allocator's open for that long.
        let (resource, mut allocation) = if self.shared.private_caps.suballocation_supported
            && pool_class.is_none()
        {
            self.create_placed_buffer(desc, raw_desc, allocation_info, location)?
        } else {
            let (resource, allocation) = self.create_committed_buffer(raw_desc, location)?;
            match pool_class {
                Some(class_size) => (
                    resource,
                    Allocation {
                        inner: AllocationInner::Pooled { size: class_size },
                        ty: AllocationType::Buffer,
                        host: true,
                        label: None,
                    },
                ),
                None => (resource, allocation),
            }
        };

        if let Some(label) = desc.label {
            resource.set_name(label)?;
        }

        self.counters.buffer_memory.add(allocation.size() as isize);
        allocation.host = location != MemoryLocation::GpuOnly;
        if live::on() {
            if !allocation.host {
                allocation.label = Some(desc.label.unwrap_or("-").into());
            }
            live::count(&allocation, 1);
            self.log_live();
        }

        Ok((resource, allocation))
    }

    /// bevy-render-targets patch: [`live`]'s line.
    fn log_live(&self) {
        if !live::due() {
            return;
        }
        use core::sync::atomic::Ordering::Relaxed;
        let mib = |bytes: i64| bytes >> 20;
        let segment = |group| {
            self.shared
                .adapter
                .query_video_memory_info(group)
                .map(|info| (info.CurrentUsage >> 20, info.Budget >> 20))
                .unwrap_or_default()
        };
        let (local, local_budget) = segment(Dxgi::DXGI_MEMORY_SEGMENT_GROUP_LOCAL);
        let (non_local, non_local_budget) = segment(Dxgi::DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL);
        let report = self.mem_allocator.inner.lock().generate_report();
        log::warn!(
            "BRT_DX12_STATS: CPU buffers {} in {} MiB ({} made), GPU buffers {} in {} MiB, textures {} in {} MiB, {} with memory of their own; placed {} MiB in {} MiB of {} blocks; command allocators {} ({} made), lists {} ({} made), {} lists in {} submits; Windows: local {local} of {local_budget} MiB, non-local {non_local} of {non_local_budget} MiB",
            live::HOST_BUFFERS.load(Relaxed),
            mib(live::HOST_BYTES.load(Relaxed)),
            live::HOST_MADE.load(Relaxed),
            live::DEVICE_BUFFERS.load(Relaxed),
            mib(live::DEVICE_BYTES.load(Relaxed)),
            live::TEXTURES.load(Relaxed),
            mib(live::TEXTURE_BYTES.load(Relaxed)),
            live::OWN_MEMORY.load(Relaxed),
            report.total_allocated_bytes >> 20,
            report.total_capacity_bytes >> 20,
            report.blocks.len(),
            live::ALLOCATORS_MADE.load(Relaxed) - live::ALLOCATORS_RELEASED.load(Relaxed),
            live::ALLOCATORS_MADE.load(Relaxed),
            live::LISTS_MADE.load(Relaxed) - live::LISTS_RELEASED.load(Relaxed),
            live::LISTS_MADE.load(Relaxed),
            live::LISTS_SUBMITTED.load(Relaxed),
            live::SUBMITS.load(Relaxed),
        );
        log::warn!("BRT_DX12_BUFFERS: {}", live::labelled());
        log::warn!("BRT_DX12_NAMED: {}", live::take_named());
        log::warn!("BRT_DX12_TIMERS: {}", live::take_timers());
    }

    pub(crate) fn create_texture(
        &self,
        desc: &crate::TextureDescriptor,
        raw_desc: Direct3D12::D3D12_RESOURCE_DESC,
    ) -> Result<(Direct3D12::ID3D12Resource, Allocation), crate::DeviceError> {
        let location = MemoryLocation::GpuOnly;
        let allocation_info =
            self.error_if_would_oom_on_resource_allocation(&raw_desc, location)?;

        let (resource, allocation) = if self.shared.private_caps.suballocation_supported {
            self.create_placed_texture(desc, raw_desc, allocation_info, location)?
        } else {
            self.create_committed_texture(desc, raw_desc)?
        };

        if let Some(label) = desc.label {
            resource.set_name(label)?;
        }

        self.counters.texture_memory.add(allocation.size() as isize);
        if live::on() {
            live::count(&allocation, 1);
        }

        Ok((resource, allocation))
    }

    pub(crate) fn create_acceleration_structure(
        &self,
        desc: &crate::AccelerationStructureDescriptor,
        raw_desc: Direct3D12::D3D12_RESOURCE_DESC,
    ) -> Result<(Direct3D12::ID3D12Resource, Allocation), crate::DeviceError> {
        let location = MemoryLocation::GpuOnly;
        let allocation_info =
            self.error_if_would_oom_on_resource_allocation(&raw_desc, location)?;

        let (resource, allocation) = if self.shared.private_caps.suballocation_supported {
            self.create_placed_acceleration_structure(desc, raw_desc, allocation_info, location)?
        } else {
            self.create_committed_acceleration_structure(desc, raw_desc)?
        };

        if let Some(label) = desc.label {
            resource.set_name(label)?;
        }

        self.counters
            .acceleration_structure_memory
            .add(allocation.size() as isize);

        Ok((resource, allocation))
    }

    //////////////////////////
    // Resource Destruction //
    //////////////////////////

    pub(crate) fn free_resource(
        &self,
        resource: Direct3D12::ID3D12Resource,
        allocation: Allocation,
    ) {
        let counter = match allocation.ty {
            AllocationType::Buffer => &self.counters.buffer_memory,
            AllocationType::Texture => &self.counters.texture_memory,
            AllocationType::AccelerationStructure => &self.counters.acceleration_structure_memory,
        };
        counter.sub(allocation.size() as isize);
        if live::on() {
            live::count(&allocation, -1);
        }

        match allocation.inner {
            // bevy-render-targets patch: an upload buffer goes back to the pool. What the
            // pool does not keep is released here, outside its lock.
            AllocationInner::Pooled { size } => {
                let released = self.mem_allocator.upload_pool.lock().put(resource, size);
                drop(released);
            }
            AllocationInner::Placed { inner } => {
                // Make sure the resource is released before we free the allocation.
                drop(resource);
                match self.mem_allocator.inner.lock().free(inner) {
                    Ok(_) => (),
                    // TODO: Don't panic here
                    Err(e) => panic!("Failed to destroy dx12 {:?}, {e}", allocation.ty),
                };
            }
            AllocationInner::Committed { .. } => drop(resource),
        }
    }

    ///////////////////////////////
    // Placed Resource Creation ///
    ///////////////////////////////

    fn create_placed_buffer(
        &self,
        desc: &crate::BufferDescriptor<'_>,
        raw_desc: Direct3D12::D3D12_RESOURCE_DESC,
        allocation_info: Direct3D12::D3D12_RESOURCE_ALLOCATION_INFO,
        location: MemoryLocation,
    ) -> Result<(Direct3D12::ID3D12Resource, Allocation), crate::DeviceError> {
        let name = desc.label.unwrap_or("Unlabeled buffer");

        let mut allocator = self.mem_allocator.inner.lock();

        let allocation_desc = AllocationCreateDesc {
            name,
            location,
            size: allocation_info.SizeInBytes,
            alignment: allocation_info.Alignment,
            resource_category: gpu_allocator::d3d12::ResourceCategory::from(&raw_desc),
        };

        let allocation = allocator.allocate(&allocation_desc)?;
        let mut resource = None;
        unsafe {
            self.raw.CreatePlacedResource(
                allocation.heap(),
                allocation.offset(),
                &raw_desc,
                Direct3D12::D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut resource,
            )
        }
        .into_device_result("Placed buffer creation")?;

        let resource = resource.ok_or(crate::DeviceError::Unexpected)?;
        let wrapped_allocation = Allocation::placed(allocation, AllocationType::Buffer);

        Ok((resource, wrapped_allocation))
    }

    fn create_placed_texture(
        &self,
        desc: &crate::TextureDescriptor<'_>,
        raw_desc: Direct3D12::D3D12_RESOURCE_DESC,
        allocation_info: Direct3D12::D3D12_RESOURCE_ALLOCATION_INFO,
        location: MemoryLocation,
    ) -> Result<(Direct3D12::ID3D12Resource, Allocation), crate::DeviceError> {
        let name = desc.label.unwrap_or("Unlabeled texture");

        let mut allocator = self.mem_allocator.inner.lock();

        let allocation_desc = AllocationCreateDesc {
            name,
            location,
            size: allocation_info.SizeInBytes,
            alignment: allocation_info.Alignment,
            resource_category: gpu_allocator::d3d12::ResourceCategory::from(&raw_desc),
        };

        let allocation = allocator.allocate(&allocation_desc)?;
        let mut resource = None;
        unsafe {
            self.raw.CreatePlacedResource(
                allocation.heap(),
                allocation.offset(),
                &raw_desc,
                Direct3D12::D3D12_RESOURCE_STATE_COMMON,
                None, // clear value
                &mut resource,
            )
        }
        .into_device_result("Placed texture creation")?;

        let resource = resource.ok_or(crate::DeviceError::Unexpected)?;
        let wrapped_allocation = Allocation::placed(allocation, AllocationType::Texture);

        Ok((resource, wrapped_allocation))
    }

    fn create_placed_acceleration_structure(
        &self,
        desc: &crate::AccelerationStructureDescriptor<'_>,
        raw_desc: Direct3D12::D3D12_RESOURCE_DESC,
        allocation_info: Direct3D12::D3D12_RESOURCE_ALLOCATION_INFO,
        location: MemoryLocation,
    ) -> Result<(Direct3D12::ID3D12Resource, Allocation), crate::DeviceError> {
        let name = desc.label.unwrap_or("Unlabeled acceleration structure");

        let mut allocator = self.mem_allocator.inner.lock();

        let allocation_desc = AllocationCreateDesc {
            name,
            location,
            size: allocation_info.SizeInBytes,
            alignment: allocation_info.Alignment,
            resource_category: gpu_allocator::d3d12::ResourceCategory::from(&raw_desc),
        };

        let allocation = allocator.allocate(&allocation_desc)?;
        let mut resource = None;
        unsafe {
            self.raw.CreatePlacedResource(
                allocation.heap(),
                allocation.offset(),
                &raw_desc,
                Direct3D12::D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                None,
                &mut resource,
            )
        }
        .into_device_result("Placed acceleration structure creation")?;

        let resource = resource.ok_or(crate::DeviceError::Unexpected)?;
        let wrapped_allocation =
            Allocation::placed(allocation, AllocationType::AccelerationStructure);

        Ok((resource, wrapped_allocation))
    }

    /////////////////////////////////
    // Committed Resource Creation //
    /////////////////////////////////

    fn create_committed_buffer(
        &self,
        raw_desc: Direct3D12::D3D12_RESOURCE_DESC,
        location: MemoryLocation,
    ) -> Result<(Direct3D12::ID3D12Resource, Allocation), crate::DeviceError> {
        let is_uma = matches!(
            self.shared.private_caps.memory_architecture,
            crate::dx12::MemoryArchitecture::Unified { .. }
        );

        let heap_properties = Direct3D12::D3D12_HEAP_PROPERTIES {
            Type: Direct3D12::D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: match location {
                MemoryLocation::GpuOnly => Direct3D12::D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE,
                MemoryLocation::CpuToGpu => Direct3D12::D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
                MemoryLocation::GpuToCpu => Direct3D12::D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                _ => unreachable!(),
            },
            MemoryPoolPreference: match (is_uma, location) {
                // On dedicated GPUs, we only use L1 for GPU-only allocations.
                (false, MemoryLocation::GpuOnly) => Direct3D12::D3D12_MEMORY_POOL_L1,
                (_, _) => Direct3D12::D3D12_MEMORY_POOL_L0,
            },
            CreationNodeMask: 0,
            VisibleNodeMask: 0,
        };

        let mut resource = None;

        unsafe {
            self.raw.CreateCommittedResource(
                &heap_properties,
                if self.shared.private_caps.heap_create_not_zeroed {
                    Direct3D12::D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
                } else {
                    Direct3D12::D3D12_HEAP_FLAG_NONE
                },
                &raw_desc,
                Direct3D12::D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut resource,
            )
        }
        .into_device_result("Committed buffer creation")?;

        let resource = resource.ok_or(crate::DeviceError::Unexpected)?;
        let wrapped_allocation = Allocation::none(AllocationType::Buffer, raw_desc.Width);

        Ok((resource, wrapped_allocation))
    }

    fn create_committed_texture(
        &self,
        desc: &crate::TextureDescriptor,
        raw_desc: Direct3D12::D3D12_RESOURCE_DESC,
    ) -> Result<(Direct3D12::ID3D12Resource, Allocation), crate::DeviceError> {
        let heap_properties = Direct3D12::D3D12_HEAP_PROPERTIES {
            Type: Direct3D12::D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: Direct3D12::D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE,
            MemoryPoolPreference: match self.shared.private_caps.memory_architecture {
                crate::dx12::MemoryArchitecture::NonUnified => Direct3D12::D3D12_MEMORY_POOL_L1,
                crate::dx12::MemoryArchitecture::Unified { .. } => Direct3D12::D3D12_MEMORY_POOL_L0,
            },
            CreationNodeMask: 0,
            VisibleNodeMask: 0,
        };

        let mut resource = None;

        unsafe {
            self.raw.CreateCommittedResource(
                &heap_properties,
                if self.shared.private_caps.heap_create_not_zeroed {
                    Direct3D12::D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
                } else {
                    Direct3D12::D3D12_HEAP_FLAG_NONE
                },
                &raw_desc,
                Direct3D12::D3D12_RESOURCE_STATE_COMMON,
                None, // clear value
                &mut resource,
            )
        }
        .into_device_result("Committed texture creation")?;

        let resource = resource.ok_or(crate::DeviceError::Unexpected)?;
        let wrapped_allocation = Allocation::none(
            AllocationType::Texture,
            desc.format.theoretical_memory_footprint(desc.size),
        );

        Ok((resource, wrapped_allocation))
    }

    fn create_committed_acceleration_structure(
        &self,
        desc: &crate::AccelerationStructureDescriptor,
        raw_desc: Direct3D12::D3D12_RESOURCE_DESC,
    ) -> Result<(Direct3D12::ID3D12Resource, Allocation), crate::DeviceError> {
        let heap_properties = Direct3D12::D3D12_HEAP_PROPERTIES {
            Type: Direct3D12::D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: Direct3D12::D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE,
            MemoryPoolPreference: match self.shared.private_caps.memory_architecture {
                crate::dx12::MemoryArchitecture::NonUnified => Direct3D12::D3D12_MEMORY_POOL_L1,
                crate::dx12::MemoryArchitecture::Unified { .. } => Direct3D12::D3D12_MEMORY_POOL_L0,
            },
            CreationNodeMask: 0,
            VisibleNodeMask: 0,
        };

        let mut resource = None;

        unsafe {
            self.raw.CreateCommittedResource(
                &heap_properties,
                if self.shared.private_caps.heap_create_not_zeroed {
                    Direct3D12::D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
                } else {
                    Direct3D12::D3D12_HEAP_FLAG_NONE
                },
                &raw_desc,
                Direct3D12::D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                None,
                &mut resource,
            )
        }
        .into_device_result("Committed acceleration structure creation")?;

        let resource = resource.ok_or(crate::DeviceError::Unexpected)?;
        let wrapped_allocation = Allocation::none(AllocationType::AccelerationStructure, desc.size);

        Ok((resource, wrapped_allocation))
    }

    fn error_if_would_oom_on_resource_allocation(
        &self,
        desc: &Direct3D12::D3D12_RESOURCE_DESC,
        location: MemoryLocation,
    ) -> Result<Direct3D12::D3D12_RESOURCE_ALLOCATION_INFO, crate::DeviceError> {
        let allocation_info = unsafe {
            self.raw
                .GetResourceAllocationInfo(0, core::slice::from_ref(desc))
        };

        // Some versions of WARP return SizeInBytes == 0 for very large
        // allocations. Proceeding to attempt to allocate a zero-sized resource
        // will result in a device lost error, so it seems preferable to return
        // an out of memory error now.
        if allocation_info.SizeInBytes == 0 {
            return Err(crate::DeviceError::OutOfMemory);
        }

        let Some(threshold) = self
            .mem_allocator
            .memory_budget_thresholds
            .for_resource_creation
        else {
            return Ok(allocation_info);
        };

        let memory_segment_group = match location {
            MemoryLocation::Unknown => unreachable!(),
            MemoryLocation::GpuOnly => Dxgi::DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
            MemoryLocation::CpuToGpu | MemoryLocation::GpuToCpu => {
                match self.shared.private_caps.memory_architecture {
                    super::MemoryArchitecture::Unified { .. } => {
                        Dxgi::DXGI_MEMORY_SEGMENT_GROUP_LOCAL
                    }
                    super::MemoryArchitecture::NonUnified => {
                        Dxgi::DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL
                    }
                }
            }
        };

        let info = self
            .shared
            .adapter
            .query_video_memory_info(memory_segment_group)?;

        let memblock_size = match location {
            MemoryLocation::Unknown => unreachable!(),
            MemoryLocation::GpuOnly => self.mem_allocator.device_memblock_size,
            MemoryLocation::CpuToGpu | MemoryLocation::GpuToCpu => {
                self.mem_allocator.host_memblock_size
            }
        };

        if info
            .CurrentUsage
            .checked_add(allocation_info.SizeInBytes.max(memblock_size))
            .is_none_or(|usage| usage >= info.Budget / 100 * threshold as u64)
        {
            return Err(crate::DeviceError::OutOfMemory);
        }

        Ok(allocation_info)
    }
}
