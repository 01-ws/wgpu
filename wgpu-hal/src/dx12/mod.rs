/*!
# DirectX12 API internals.

Generally the mapping is straightforward.

## Resource transitions

D3D12 API matches WebGPU internal states very well. The only
caveat here is issuing a special UAV barrier whenever both source
and destination states match, and they are for storage sync.

## Memory

For now, all resources are created with "committed" memory.

## Sampler Descriptor Management

At most one descriptor heap of each type can be bound at once. This
means that the descriptors from all bind groups need to be present
in the same heap, and they need to be contiguous within that heap.
This is not a problem for the SRV/CBV/UAV heap as it can be sized into
the millions of entries. However the sampler heap is limited to 2048 entries.

In order to work around this limitation, we refer to samplers indirectly by index.
The entire sampler heap is bound at once and a buffer containing all sampler indexes
for that bind group is bound. The shader then uses the index to look up the sampler
in the heap. To help visualize this, the generated HLSL looks like this:

```wgsl
@group(0) @binding(2) var myLinearSampler: sampler;
@group(1) @binding(1) var myAnisoSampler: sampler;
@group(1) @binding(4) var myCompSampler: sampler;
```

```cpp
// These bindings alias the same descriptors. Depending on the type, the shader will use the correct one.
SamplerState nagaSamplerHeap[2048]: register(s0, space0);
SamplerComparisonState nagaComparisonSamplerHeap[2048]: register(s2048, space1);

StructuredBuffer<uint> nagaGroup0SamplerIndexArray : register(t0, space0);
StructuredBuffer<uint> nagaGroup1SamplerIndexArray : register(t1, space0);

// Indexes into group 0 index array
static const SamplerState myLinearSampler = nagaSamplerHeap[nagaGroup0SamplerIndexArray[0]];

// Indexes into group 1 index array
static const SamplerState myAnisoSampler = nagaSamplerHeap[nagaGroup1SamplerIndexArray[0]];
static const SamplerComparisonState myCompSampler = nagaComparisonSamplerHeap[nagaGroup1SamplerIndexArray[1]];
```

Without this transform we would need separate set of sampler descriptors for each unique combination of samplers
in a bind group. This results in a lot of duplication and makes it easy to hit the 2048 limit. With the transform
the limit is merely 2048 unique samplers in existence, which is much more reasonable.

## Resource binding

See [`crate::Device::create_pipeline_layout`] documentation for the structure
of the root signature corresponding to WebGPU pipeline layout.

Binding groups is mostly straightforward, with one big caveat:
all bindings have to be reset whenever the root signature changes.
This is the rule of D3D12, and we can do nothing to help it.

We detect this change at both [`crate::CommandEncoder::set_bind_group`]
and [`crate::CommandEncoder::set_render_pipeline`] with
[`crate::CommandEncoder::set_compute_pipeline`].

For this reason, in order avoid repeating the binding code,
we are binding everything in `CommandEncoder::update_root_elements`.
When the pipeline layout is changed, we reset all bindings.
Otherwise, we pass a range corresponding only to the current bind group.

!*/

#![expect(
    missing_debug_implementations,
    reason = "TODO: someone developing on Windows add Debug impls where possible"
)]

mod adapter;
mod command;
mod conv;
mod dcomp;
mod descriptor;
mod device;
mod device_creation;
mod instance;
mod pipeline_desc;
mod sampler;
mod shader_compilation;
mod suballocation;
mod types;
mod view;

use alloc::{borrow::ToOwned as _, string::String, sync::Arc, vec::Vec};
use core::{ffi, fmt, mem, ops::Deref, sync::atomic::AtomicU64};

use arrayvec::ArrayVec;
use hashbrown::HashMap;
use parking_lot::{Mutex, RwLock};
use suballocation::Allocator;
use windows::{
    core::{Free as _, Interface},
    Win32::{
        Foundation,
        Graphics::{
            Direct3D,
            Direct3D12::{self, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT},
            DirectComposition, Dxgi,
        },
        System::Threading,
    },
};

use self::dcomp::DCompLib;
use crate::auxil::{
    self,
    dxgi::{
        factory::{DxgiAdapter, DxgiFactory},
        result::HResult,
    },
};

#[derive(Debug)]
struct DynLib {
    inner: libloading::Library,
}

impl DynLib {
    unsafe fn new<P>(filename: P) -> Result<Self, libloading::Error>
    where
        P: AsRef<std::ffi::OsStr>,
    {
        unsafe { libloading::Library::new(filename) }.map(|inner| Self { inner })
    }

    unsafe fn get<T>(
        &self,
        symbol: &[u8],
    ) -> Result<libloading::Symbol<'_, T>, crate::DeviceError> {
        unsafe { self.inner.get(symbol) }.map_err(|e| match e {
            libloading::Error::GetProcAddress { .. } | libloading::Error::GetProcAddressUnknown => {
                crate::DeviceError::Unexpected
            }
            libloading::Error::IncompatibleSize
            | libloading::Error::CreateCString { .. }
            | libloading::Error::CreateCStringWithTrailing { .. } => crate::hal_internal_error(e),
            _ => crate::DeviceError::Unexpected, // could be unreachable!() but we prefer to be more robust
        })
    }
}

#[derive(Debug)]
struct D3D12Lib {
    lib: DynLib,
}

#[derive(Clone, Copy, Debug)]
pub enum CreateDeviceError {
    GetProcAddress,
    D3D12CreateDevice(windows_core::HRESULT),
    RetDeviceIsNull,
}

impl D3D12Lib {
    fn new() -> Result<Self, libloading::Error> {
        unsafe { DynLib::new("d3d12.dll").map(|lib| Self { lib }) }
    }

    fn create_device(
        &self,
        adapter: &DxgiAdapter,
        feature_level: Direct3D::D3D_FEATURE_LEVEL,
    ) -> Result<Direct3D12::ID3D12Device, CreateDeviceError> {
        // Calls windows::Win32::Graphics::Direct3D12::D3D12CreateDevice on d3d12.dll
        type Fun = extern "system" fn(
            padapter: *mut ffi::c_void,
            minimumfeaturelevel: Direct3D::D3D_FEATURE_LEVEL,
            riid: *const windows_core::GUID,
            ppdevice: *mut *mut ffi::c_void,
        ) -> windows_core::HRESULT;
        let func: libloading::Symbol<Fun> =
            unsafe { self.lib.get(c"D3D12CreateDevice".to_bytes()) }
                .map_err(|_| CreateDeviceError::GetProcAddress)?;

        let mut result__: Option<Direct3D12::ID3D12Device> = None;

        let res = (func)(
            adapter.as_raw(),
            feature_level,
            // TODO: Generic?
            &Direct3D12::ID3D12Device::IID,
            <*mut _>::cast(&mut result__),
        );

        if res.is_err() {
            return Err(CreateDeviceError::D3D12CreateDevice(res));
        }

        result__.ok_or(CreateDeviceError::RetDeviceIsNull)
    }

    fn serialize_root_signature(
        &self,
        version: Direct3D12::D3D_ROOT_SIGNATURE_VERSION,
        parameters: &[Direct3D12::D3D12_ROOT_PARAMETER],
        static_samplers: &[Direct3D12::D3D12_STATIC_SAMPLER_DESC],
        flags: Direct3D12::D3D12_ROOT_SIGNATURE_FLAGS,
    ) -> Result<D3DBlob, crate::DeviceError> {
        // Calls windows::Win32::Graphics::Direct3D12::D3D12SerializeRootSignature on d3d12.dll
        type Fun = extern "system" fn(
            prootsignature: *const Direct3D12::D3D12_ROOT_SIGNATURE_DESC,
            version: Direct3D12::D3D_ROOT_SIGNATURE_VERSION,
            ppblob: *mut *mut ffi::c_void,
            pperrorblob: *mut *mut ffi::c_void,
        ) -> windows_core::HRESULT;
        let func: libloading::Symbol<Fun> =
            unsafe { self.lib.get(c"D3D12SerializeRootSignature".to_bytes()) }?;

        let desc = Direct3D12::D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: parameters.len() as _,
            pParameters: parameters.as_ptr(),
            NumStaticSamplers: static_samplers.len() as _,
            pStaticSamplers: static_samplers.as_ptr(),
            Flags: flags,
        };

        let mut blob = None;
        let mut error = None::<Direct3D::ID3DBlob>;
        (func)(
            &desc,
            version,
            <*mut _>::cast(&mut blob),
            <*mut _>::cast(&mut error),
        )
        .ok()
        .into_device_result("Root signature serialization")?;

        if let Some(error) = error {
            let error = D3DBlob(error);
            log::error!(
                "Root signature serialization error: {:?}",
                unsafe { error.as_c_str() }.unwrap().to_str().unwrap()
            );
            return Err(crate::DeviceError::Unexpected); // could be hal_usage_error or hal_internal_error
        }

        blob.ok_or(crate::DeviceError::Unexpected)
    }

    fn debug_interface(&self) -> Result<Option<Direct3D12::ID3D12Debug>, crate::DeviceError> {
        // Calls windows::Win32::Graphics::Direct3D12::D3D12GetDebugInterface on d3d12.dll
        type Fun = extern "system" fn(
            riid: *const windows_core::GUID,
            ppvdebug: *mut *mut ffi::c_void,
        ) -> windows_core::HRESULT;
        let func: libloading::Symbol<Fun> =
            unsafe { self.lib.get(c"D3D12GetDebugInterface".to_bytes()) }?;

        let mut result__ = None;

        let res = (func)(&Direct3D12::ID3D12Debug::IID, <*mut _>::cast(&mut result__)).ok();

        if let Err(ref err) = res {
            match err.code() {
                Dxgi::DXGI_ERROR_SDK_COMPONENT_MISSING => return Ok(None),
                _ => {}
            }
        }

        res.into_device_result("GetDebugInterface")?;

        result__.ok_or(crate::DeviceError::Unexpected).map(Some)
    }

    /// bevy-render-targets patch: with `BRT_DX12_DRED` set, D3D12 keeps what each command
    /// list last ran and what lay at a faulting address, for [`log_removed_reason`] to print
    /// when the device is taken away. Before any device is made, as it has to be.
    pub(super) fn enable_removed_data(&self) {
        if std::env::var_os("BRT_DX12_DRED").is_none() {
            return;
        }
        type Fun = extern "system" fn(
            riid: *const windows_core::GUID,
            ppvdebug: *mut *mut ffi::c_void,
        ) -> windows_core::HRESULT;
        let Ok(func) = (unsafe { self.lib.get::<Fun>(c"D3D12GetDebugInterface".to_bytes()) }) else {
            return;
        };
        let mut settings: Option<Direct3D12::ID3D12DeviceRemovedExtendedDataSettings> = None;
        let found = (func)(
            &Direct3D12::ID3D12DeviceRemovedExtendedDataSettings::IID,
            <*mut _>::cast(&mut settings),
        );
        match (found.ok(), settings) {
            (Ok(()), Some(settings)) => unsafe {
                settings.SetAutoBreadcrumbsEnablement(Direct3D12::D3D12_DRED_ENABLEMENT_FORCED_ON);
                settings.SetPageFaultEnablement(Direct3D12::D3D12_DRED_ENABLEMENT_FORCED_ON);
                log::warn!("BRT_DX12_DRED: device removed extended data is on");
            },
            (found, _) => log::warn!("BRT_DX12_DRED: no device removed extended data ({found:?})"),
        }
    }

    /// Calls D3D12GetInterface to obtain a COM interface by CLSID and IID.
    ///
    /// This is used by the Independent Devices API to obtain `ID3D12SDKConfiguration1`.
    fn get_interface<T: Interface>(
        &self,
        clsid: &windows_core::GUID,
    ) -> Result<T, GetInterfaceError> {
        // Calls windows::Win32::Graphics::Direct3D12::D3D12GetInterface on d3d12.dll
        type Fun = extern "system" fn(
            rclsid: *const windows_core::GUID,
            riid: *const windows_core::GUID,
            ppvdebug: *mut *mut ffi::c_void,
        ) -> windows_core::HRESULT;
        let func: libloading::Symbol<Fun> =
            unsafe { self.lib.get(c"D3D12GetInterface".to_bytes()) }
                .map_err(|_| GetInterfaceError::GetProcAddress)?;

        let mut result__: Option<T> = None;

        let res = (func)(clsid, &T::IID, <*mut _>::cast(&mut result__));

        if res.is_err() {
            return Err(GetInterfaceError::D3D12GetInterface(res));
        }

        result__.ok_or(GetInterfaceError::RetIsNull)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum GetInterfaceError {
    GetProcAddress,
    D3D12GetInterface(windows_core::HRESULT),
    RetIsNull,
}

impl fmt::Display for GetInterfaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GetProcAddress => write!(f, "D3D12GetInterface not found in d3d12.dll"),
            Self::D3D12GetInterface(hr) => write!(f, "D3D12GetInterface failed: {hr}"),
            Self::RetIsNull => write!(f, "D3D12GetInterface returned null"),
        }
    }
}

impl core::error::Error for GetInterfaceError {}

#[derive(Debug)]
pub(super) struct DxgiLib {
    lib: DynLib,
}

impl DxgiLib {
    pub fn new() -> Result<Self, libloading::Error> {
        unsafe { DynLib::new("dxgi.dll").map(|lib| Self { lib }) }
    }

    /// Will error with crate::DeviceError::Unexpected if DXGI 1.3 is not available.
    pub fn debug_interface1(&self) -> Result<Option<Dxgi::IDXGIInfoQueue>, crate::DeviceError> {
        // Calls windows::Win32::Graphics::Dxgi::DXGIGetDebugInterface1 on dxgi.dll
        type Fun = extern "system" fn(
            flags: u32,
            riid: *const windows_core::GUID,
            pdebug: *mut *mut ffi::c_void,
        ) -> windows_core::HRESULT;
        let func: libloading::Symbol<Fun> =
            unsafe { self.lib.get(c"DXGIGetDebugInterface1".to_bytes()) }?;

        let mut result__ = None;

        let res = (func)(0, &Dxgi::IDXGIInfoQueue::IID, <*mut _>::cast(&mut result__)).ok();

        if let Err(ref err) = res {
            match err.code() {
                Dxgi::DXGI_ERROR_SDK_COMPONENT_MISSING => return Ok(None),
                _ => {}
            }
        }

        res.into_device_result("debug_interface1")?;

        result__.ok_or(crate::DeviceError::Unexpected).map(Some)
    }

    /// Will error with crate::DeviceError::Unexpected if DXGI 1.4 is not available.
    pub fn create_factory4(
        &self,
        factory_flags: Dxgi::DXGI_CREATE_FACTORY_FLAGS,
    ) -> Result<Dxgi::IDXGIFactory4, crate::DeviceError> {
        // Calls windows::Win32::Graphics::Dxgi::CreateDXGIFactory2 on dxgi.dll
        type Fun = extern "system" fn(
            flags: Dxgi::DXGI_CREATE_FACTORY_FLAGS,
            riid: *const windows_core::GUID,
            ppfactory: *mut *mut ffi::c_void,
        ) -> windows_core::HRESULT;
        let func: libloading::Symbol<Fun> =
            unsafe { self.lib.get(c"CreateDXGIFactory2".to_bytes()) }?;

        let mut result__ = None;

        (func)(
            factory_flags,
            &Dxgi::IDXGIFactory4::IID,
            <*mut _>::cast(&mut result__),
        )
        .ok()
        .into_device_result("create_factory4")?;

        result__.ok_or(crate::DeviceError::Unexpected)
    }

    /// Will error with crate::DeviceError::Unexpected if DXGI 1.3 is not available.
    pub fn create_factory_media(&self) -> Result<Dxgi::IDXGIFactoryMedia, crate::DeviceError> {
        // Calls windows::Win32::Graphics::Dxgi::CreateDXGIFactory1 on dxgi.dll
        type Fun = extern "system" fn(
            riid: *const windows_core::GUID,
            ppfactory: *mut *mut ffi::c_void,
        ) -> windows_core::HRESULT;
        let func: libloading::Symbol<Fun> =
            unsafe { self.lib.get(c"CreateDXGIFactory1".to_bytes()) }?;

        let mut result__ = None;

        // https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_3/nn-dxgi1_3-idxgifactorymedia
        (func)(&Dxgi::IDXGIFactoryMedia::IID, <*mut _>::cast(&mut result__))
            .ok()
            .into_device_result("create_factory_media")?;

        result__.ok_or(crate::DeviceError::Unexpected)
    }
}

/// Create a temporary "owned" copy inside a [`mem::ManuallyDrop`] without increasing the refcount or
/// moving away the source variable.
///
/// This is a common pattern when needing to pass interface pointers ("borrows") into Windows
/// structs.  Moving/cloning ownership is impossible/inconvenient because:
///
/// - The caller does _not_ assume ownership (and decrement the refcount at a later time);
/// - Unnecessarily increasing and decrementing the refcount;
/// - [`Drop`] destructors cannot run inside `union` structures (when the created structure is
///   implicitly dropped after a call).
///
/// See also <https://github.com/microsoft/windows-rs/pull/2361#discussion_r1150799401> and
/// <https://github.com/microsoft/windows-rs/issues/2386>.
///
/// # Safety
/// Performs a [`mem::transmute_copy()`] on a refcounted [`Interface`] type.  The returned
/// [`mem::ManuallyDrop`] should _not_ be dropped.
pub unsafe fn borrow_interface_temporarily<I: Interface>(src: &I) -> mem::ManuallyDrop<Option<I>> {
    unsafe { mem::transmute_copy(src) }
}

/// See [`borrow_interface_temporarily()`]
pub unsafe fn borrow_optional_interface_temporarily<I: Interface>(
    src: &Option<I>,
) -> mem::ManuallyDrop<Option<I>> {
    unsafe { mem::transmute_copy(src) }
}

struct D3DBlob(Direct3D::ID3DBlob);

impl Deref for D3DBlob {
    type Target = Direct3D::ID3DBlob;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl D3DBlob {
    unsafe fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.GetBufferPointer().cast(), self.GetBufferSize()) }
    }

    unsafe fn as_c_str(&self) -> Result<&ffi::CStr, ffi::FromBytesUntilNulError> {
        ffi::CStr::from_bytes_until_nul(unsafe { self.as_slice() })
    }
}

#[derive(Clone, Debug)]
pub struct Api;

impl crate::Api for Api {
    const VARIANT: wgt::Backend = wgt::Backend::Dx12;

    type Instance = Instance;
    type Surface = Surface;
    type Adapter = Adapter;
    type Device = Device;

    type Queue = Queue;
    type CommandEncoder = CommandEncoder;
    type CommandBuffer = CommandBuffer;

    type Buffer = Buffer;
    type Texture = Texture;
    type SurfaceTexture = Texture;
    type TextureView = TextureView;
    type Sampler = Sampler;
    type QuerySet = QuerySet;
    type Fence = Fence;

    type BindGroupLayout = BindGroupLayout;
    type BindGroup = BindGroup;
    type PipelineLayout = PipelineLayout;
    type ShaderModule = ShaderModule;
    type RenderPipeline = RenderPipeline;
    type ComputePipeline = ComputePipeline;
    type RayTracingPipeline = RayTracingPipeline;
    type PipelineCache = PipelineCache;

    type AccelerationStructure = AccelerationStructure;
}

crate::impl_dyn_resource!(
    Adapter,
    AccelerationStructure,
    BindGroup,
    BindGroupLayout,
    Buffer,
    CommandBuffer,
    CommandEncoder,
    ComputePipeline,
    Device,
    Fence,
    Instance,
    PipelineCache,
    PipelineLayout,
    QuerySet,
    Queue,
    RayTracingPipeline,
    RenderPipeline,
    Sampler,
    ShaderModule,
    Surface,
    Texture,
    TextureView
);

// Limited by D3D12's root signature size of 64. Each element takes 1 or 2 entries.
const MAX_ROOT_ELEMENTS: usize = 64;
/// See comment in [`Adapter::expose`].
/// You must change the math in the comment before you update this value.
const MAX_IMMEDIATE_SIZE: u32 = 128;
const MAX_IMMEDIATES: usize = MAX_IMMEDIATE_SIZE as usize / 4;
const ZERO_BUFFER_SIZE: wgt::BufferAddress = 256 << 10;

pub struct Instance {
    factory: DxgiFactory,
    factory_media: Option<Dxgi::IDXGIFactoryMedia>,
    // `device_factory` must be dropped before `library` because the COM
    // object's Release call goes through the d3d12.dll vtable.  If
    // `library` (which unloads d3d12.dll) is dropped first the Release
    // segfaults.
    device_factory: Arc<device_creation::DeviceFactory>,
    library: Arc<D3D12Lib>,
    dcomp_lib: Arc<DCompLib>,
    supports_allow_tearing: bool,
    presentation_system: wgt::Dx12SwapchainKind,
    _lib_dxgi: DxgiLib,
    flags: wgt::InstanceFlags,
    memory_budget_thresholds: wgt::MemoryBudgetThresholds,
    compiler_container: Arc<shader_compilation::CompilerContainer>,
    options: wgt::Dx12BackendOptions,
    telemetry: Option<crate::Telemetry>,
}

impl Instance {
    /// Get the raw DXGI factory associated with this instance.
    pub unsafe fn raw_factory4(&self) -> &Dxgi::IDXGIFactory4 {
        self.factory.deref()
    }

    pub unsafe fn create_surface_from_visual(&self, visual: *mut ffi::c_void) -> Surface {
        let visual = unsafe { DirectComposition::IDCompositionVisual::from_raw_borrowed(&visual) }
            .expect("COM pointer should not be NULL");
        Surface {
            factory: self.factory.clone(),
            factory_media: self.factory_media.clone(),
            target: SurfaceTarget::Visual(visual.to_owned()),
            supports_allow_tearing: self.supports_allow_tearing,
            swap_chain: RwLock::new(None),
            options: self.options.clone(),
            hdr_source: None,
        }
    }

    pub unsafe fn create_surface_from_surface_handle(
        &self,
        surface_handle: *mut ffi::c_void,
    ) -> Surface {
        // TODO: We're not given ownership, so we shouldn't call HANDLE::free(). This puts an extra burden on the caller to keep it alive.
        // https://learn.microsoft.com/en-us/windows/win32/api/handleapi/nf-handleapi-duplicatehandle could help us, even though DirectComposition is not in the list?
        // Or we make all these types owned, require an ownership transition, and replace SurfaceTargetUnsafe with SurfaceTarget.
        let surface_handle = Foundation::HANDLE(surface_handle);
        Surface {
            factory: self.factory.clone(),
            factory_media: self.factory_media.clone(),
            target: SurfaceTarget::SurfaceHandle(surface_handle),
            supports_allow_tearing: self.supports_allow_tearing,
            swap_chain: RwLock::new(None),
            options: self.options.clone(),
            hdr_source: None,
        }
    }

    pub unsafe fn create_surface_from_swap_chain_panel(
        &self,
        swap_chain_panel: *mut ffi::c_void,
    ) -> Surface {
        let swap_chain_panel =
            unsafe { types::ISwapChainPanelNative::from_raw_borrowed(&swap_chain_panel) }
                .expect("COM pointer should not be NULL");
        Surface {
            factory: self.factory.clone(),
            factory_media: self.factory_media.clone(),
            target: SurfaceTarget::SwapChainPanel(swap_chain_panel.to_owned()),
            supports_allow_tearing: self.supports_allow_tearing,
            swap_chain: RwLock::new(None),
            options: self.options.clone(),
            hdr_source: None,
        }
    }
}

unsafe impl Send for Instance {}
unsafe impl Sync for Instance {}

struct SwapChain {
    // TODO: Drop order frees the SWC before the raw image pointers...?
    raw: Dxgi::IDXGISwapChain3,
    // need to associate raw image pointers with the swapchain so they can be properly released
    // when the swapchain is destroyed
    resources: Vec<Direct3D12::ID3D12Resource>,
    /// Handle is freed in [`Self::release_resources()`]
    waitable: Option<Foundation::HANDLE>,
    acquired_count: usize,
    present_mode: wgt::PresentMode,
    format: wgt::TextureFormat,
    size: wgt::Extent3d,
}

enum SurfaceTarget {
    /// Borrowed, lifetime externally managed
    WndHandle(Foundation::HWND),
    /// `handle` is borrowed, lifetime externally managed
    VisualFromWndHandle {
        handle: Foundation::HWND,
        dcomp_state: Mutex<dcomp::DCompState>,
    },
    Visual(DirectComposition::IDCompositionVisual),
    /// Borrowed, lifetime externally managed
    SurfaceHandle(Foundation::HANDLE),
    SwapChainPanel(types::ISwapChainPanelNative),
}

pub struct Surface {
    factory: DxgiFactory,
    factory_media: Option<Dxgi::IDXGIFactoryMedia>,
    target: SurfaceTarget,
    supports_allow_tearing: bool,
    swap_chain: RwLock<Option<SwapChain>>,
    options: wgt::Dx12BackendOptions,
    /// HDR-info source for HWND-backed targets; `None` for composition /
    /// SwapChainPanel / surface-handle targets, which have no monitor identity.
    hdr_source: Option<auxil::dxgi::hdr::DxgiHdrSource>,
}

unsafe impl Send for Surface {}
unsafe impl Sync for Surface {}

impl Surface {
    pub fn swap_chain(&self) -> Option<Dxgi::IDXGISwapChain3> {
        Some(self.swap_chain.read().as_ref()?.raw.clone())
    }

    /// Returns the waitable handle associated with this swap chain, if any.
    /// Handle is only valid while the swap chain is alive.
    pub unsafe fn waitable_handle(&self) -> Option<Foundation::HANDLE> {
        self.swap_chain.read().as_ref()?.waitable
    }
}

#[derive(Debug, Clone, Copy)]
enum MemoryArchitecture {
    Unified {
        #[allow(unused)]
        cache_coherent: bool,
    },
    NonUnified,
}

#[derive(Debug, Clone, Copy)]
struct PrivateCapabilities {
    instance_flags: wgt::InstanceFlags,
    workarounds: Workarounds,
    #[allow(unused)]
    heterogeneous_resource_heaps: bool,
    memory_architecture: MemoryArchitecture,
    heap_create_not_zeroed: bool,
    casting_fully_typed_format_supported: bool,
    suballocation_supported: bool,
    shader_model: naga::back::hlsl::ShaderModel,
    max_sampler_descriptor_heap_size: u32,
    unrestricted_buffer_texture_copy_pitch_supported: bool,
}

impl PrivateCapabilities {
    fn texture_data_placement_alignment(&self) -> u64 {
        if self.unrestricted_buffer_texture_copy_pitch_supported {
            4
        } else {
            D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT.into()
        }
    }
}

#[derive(Default, Debug, Copy, Clone)]
struct Workarounds {
    // On WARP 1.0.13+, debug information in shaders in certain situations causes the device
    // to hang. https://github.com/gfx-rs/wgpu/issues/8368
    avoid_shader_debug_info: bool,
}

pub struct Adapter {
    raw: DxgiAdapter,
    device: Direct3D12::ID3D12Device,
    library: Arc<D3D12Lib>,
    dcomp_lib: Arc<DCompLib>,
    private_caps: PrivateCapabilities,
    presentation_timer: auxil::dxgi::time::PresentationTimer,
    memory_budget_thresholds: wgt::MemoryBudgetThresholds,
    compiler_container: Arc<shader_compilation::CompilerContainer>,
    options: wgt::Dx12BackendOptions,
}

unsafe impl Send for Adapter {}
unsafe impl Sync for Adapter {}

impl Adapter {
    pub fn as_raw(&self) -> &Dxgi::IDXGIAdapter3 {
        &self.raw
    }
}

struct Event(pub Foundation::HANDLE);
impl Event {
    pub fn create(manual_reset: bool, initial_state: bool) -> Result<Self, crate::DeviceError> {
        Ok(Self(
            unsafe { Threading::CreateEventA(None, manual_reset, initial_state, None) }
                .into_device_result("CreateEventA")?,
        ))
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe { Foundation::HANDLE::free(&mut self.0) }
    }
}

/// Helper structure for waiting for GPU.
struct Idler {
    fence: Direct3D12::ID3D12Fence,
}

#[derive(Debug, Clone)]
struct CommandSignatures {
    draw: Direct3D12::ID3D12CommandSignature,
    draw_indexed: Direct3D12::ID3D12CommandSignature,
    draw_mesh: Option<Direct3D12::ID3D12CommandSignature>,
    dispatch: Direct3D12::ID3D12CommandSignature,
}

struct DeviceShared {
    adapter: DxgiAdapter,
    zero_buffer: Direct3D12::ID3D12Resource,
    cmd_signatures: CommandSignatures,
    heap_views: descriptor::GeneralHeap,
    sampler_heap: sampler::SamplerHeap,
    private_caps: PrivateCapabilities,
}

unsafe impl Send for DeviceShared {}
unsafe impl Sync for DeviceShared {}

pub struct Device {
    raw: Direct3D12::ID3D12Device,
    present_queue: Direct3D12::ID3D12CommandQueue,
    idler: Idler,
    features: wgt::Features,
    shared: Arc<DeviceShared>,
    options: wgt::Dx12BackendOptions,
    // CPU only pools
    rtv_pool: Arc<Mutex<descriptor::CpuPool>>,
    /// bevy-render-targets patch: closed command lists and the command allocators, for any
    /// encoder (see `CommandPools`).
    command_pools: Arc<CommandPools>,
    dsv_pool: Mutex<descriptor::CpuPool>,
    srv_uav_pool: Mutex<descriptor::CpuPool>,
    // library
    library: Arc<D3D12Lib>,
    dcomp_lib: Arc<DCompLib>,
    #[cfg(feature = "renderdoc")]
    render_doc: auxil::renderdoc::RenderDoc,
    null_rtv_handle: descriptor::Handle,
    mem_allocator: Allocator,
    compiler_container: Arc<shader_compilation::CompilerContainer>,
    shader_cache: Mutex<ShaderCache>,
    counters: Arc<wgt::HalCounters>,
    limits: wgt::Limits,
}

impl Drop for Device {
    fn drop(&mut self) {
        self.rtv_pool.lock().free_handle(self.null_rtv_handle);
        if self
            .shared
            .private_caps
            .instance_flags
            .contains(wgt::InstanceFlags::VALIDATION)
        {
            auxil::dxgi::exception::unregister_exception_handler();
        }
    }
}

unsafe impl Send for Device {}
unsafe impl Sync for Device {}

pub struct Queue {
    raw: Direct3D12::ID3D12CommandQueue,
    temp_lists: Mutex<Vec<Option<Direct3D12::ID3D12CommandList>>>,
    idle_fence: Direct3D12::ID3D12Fence,
    idle_event: Event,
    idle_fence_value: AtomicU64,
    pending_waits: Mutex<Vec<(Direct3D12::ID3D12Fence, u64)>>,
    pending_signals: Mutex<Vec<(Direct3D12::ID3D12Fence, u64)>>,
}

impl Queue {
    pub fn as_raw(&self) -> &Direct3D12::ID3D12CommandQueue {
        &self.raw
    }

    /// Stage a `ID3D12CommandQueue::Wait(fence, value)` for the next
    /// [`crate::Queue::submit`]. The wait is enqueued before the
    /// submit's command lists, so subsequent GPU work observes the
    /// foreign signal at `value`.
    pub fn add_wait_fence(&self, fence: Direct3D12::ID3D12Fence, value: u64) {
        self.pending_waits.lock().push((fence, value));
    }

    /// Remove `fence` from the pending wait list if it is still present.
    /// Returns `true` if it was found and removed.
    pub fn remove_wait_fence(&self, fence: &Direct3D12::ID3D12Fence) -> bool {
        let target = fence.as_raw();
        let mut waits = self.pending_waits.lock();
        let before = waits.len();
        waits.retain(|(f, _)| f.as_raw() != target);
        waits.len() != before
    }

    /// Stage a `ID3D12CommandQueue::Signal(fence, value)` for the next
    /// [`crate::Queue::submit`]. The signal is enqueued after the
    /// submit's command lists complete, so a foreign API waiting on
    /// `(fence, value)` observes the wgpu work as done.
    pub fn add_signal_fence(&self, fence: Direct3D12::ID3D12Fence, value: u64) {
        self.pending_signals.lock().push((fence, value));
    }

    /// Remove `fence` from the pending signal list if it is still present.
    /// Returns `true` if it was found and removed.
    pub fn remove_signal_fence(&self, fence: &Direct3D12::ID3D12Fence) -> bool {
        let target = fence.as_raw();
        let mut signals = self.pending_signals.lock();
        let before = signals.len();
        signals.retain(|(f, _)| f.as_raw() != target);
        signals.len() != before
    }
}

unsafe impl Send for Queue {}
unsafe impl Sync for Queue {}

#[derive(Default)]
struct Temp {
    marker: Vec<u16>,
    barriers: Vec<Direct3D12::D3D12_RESOURCE_BARRIER>,
}

impl Temp {
    fn clear(&mut self) {
        self.marker.clear();
        self.barriers.clear();
    }
}

struct PassResolve {
    src: (Direct3D12::ID3D12Resource, u32),
    dst: (Direct3D12::ID3D12Resource, u32),
    format: Dxgi::Common::DXGI_FORMAT,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct SpecialConstants {
    /// The first vertex in an indirect draw call, _or_ the `x` of a compute dispatch.
    first_vertex_or_x: i32,
    /// The first instance in an indirect draw call, _or_ the `y` of a compute dispatch.
    first_instance_or_y: u32,
    /// Unused in an indirect draw call, _or_ the `z` of a compute dispatch.
    unused_or_z: u32,
}

impl SpecialConstants {
    fn from_indirect_draw_call_params(first_vertex: i32, first_instance: u32) -> Self {
        Self {
            first_vertex_or_x: first_vertex,
            first_instance_or_y: first_instance,
            unused_or_z: 0,
        }
    }

    fn from_compute_dispatch_params(workgroup_count: [u32; 3]) -> Self {
        Self {
            first_vertex_or_x: workgroup_count[0] as i32,
            first_instance_or_y: workgroup_count[1],
            unused_or_z: workgroup_count[2],
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum RootElement {
    Empty,
    Immediates,
    SpecialConstants(SpecialConstants),
    DescriptorTable(Direct3D12::D3D12_GPU_DESCRIPTOR_HANDLE),
    /// Descriptor table referring to the entire sampler heap.
    SamplerHeapDescriptorTable,
    /// Root descriptor for a uniform buffer binding that has a dynamic offset.
    DynamicUniformBuffer {
        address: Direct3D12::D3D12_GPU_DESCRIPTOR_HANDLE,
    },
    /// Root constants for storage buffer bindings with dynamic offsets.
    ///
    /// start..end is the range of values in [`PassState::dynamic_storage_buffer_offsets`]
    /// that will be used to update the root constants.
    DynamicStorageBufferOffsets {
        start: usize,
        end: usize,
    },
}

#[derive(Clone, Copy)]
enum PassKind {
    Render,
    Compute,
    Transfer,
}

struct PassState {
    has_label: bool,
    resolves: ArrayVec<PassResolve, { crate::MAX_COLOR_ATTACHMENTS }>,
    layout: PipelineLayoutShared,
    root_elements: [RootElement; MAX_ROOT_ELEMENTS],
    immediates: [u32; MAX_IMMEDIATES],
    dynamic_storage_buffer_offsets: Vec<u32>,
    dirty_root_elements: u64,
    vertex_buffers: [Direct3D12::D3D12_VERTEX_BUFFER_VIEW; crate::MAX_VERTEX_BUFFERS],
    dirty_vertex_buffers: usize,
    kind: PassKind,
}

// `root_elements` size must match `dirty_root_elements` bit size
const _: () = assert!(MAX_ROOT_ELEMENTS == u64::BITS as usize);

impl PassState {
    fn new() -> Self {
        PassState {
            has_label: false,
            resolves: ArrayVec::new(),
            layout: PipelineLayoutShared {
                signature: None,
                total_root_elements: 0,
                special_constants: None,
                immediates_info: None,
                sampler_heap_root_index: None,
            },
            root_elements: [RootElement::Empty; MAX_ROOT_ELEMENTS],
            immediates: [0; MAX_IMMEDIATES],
            dynamic_storage_buffer_offsets: Vec::new(),
            dirty_root_elements: 0,
            vertex_buffers: [Default::default(); crate::MAX_VERTEX_BUFFERS],
            dirty_vertex_buffers: 0,
            kind: PassKind::Transfer,
        }
    }

    fn clear(&mut self) {
        // careful about heap allocations!
        *self = Self::new();
    }
}

// Any state in this struct that may be dirty after an abandoned encoding must
// be reset for reused encoders in `begin_encoding`.
pub struct CommandEncoder {
    device: Direct3D12::ID3D12Device,
    shared: Arc<DeviceShared>,
    mem_allocator: Allocator,

    rtv_pool: Arc<Mutex<descriptor::CpuPool>>,
    temp_rtv_handles: Vec<descriptor::Handle>,

    intermediate_copy_bufs: Vec<Buffer>,

    null_rtv_handle: descriptor::Handle,
    list: Option<Direct3D12::ID3D12GraphicsCommandList>,
    /// bevy-render-targets patch: see `CommandPools`.
    command_pools: Arc<CommandPools>,
    /// bevy-render-targets patch: the allocator the open list is recorded on (see
    /// `AllocatorPool`).
    lease: Option<AllocatorLease>,
    pass: PassState,
    temp: Temp,

    /// If set, the end of the next render/compute pass will write a timestamp at
    /// the given pool & location.
    end_of_pass_timer_query: Option<(Direct3D12::ID3D12QueryHeap, u32)>,

    counters: Arc<wgt::HalCounters>,
}

unsafe impl Send for CommandEncoder {}
unsafe impl Sync for CommandEncoder {}

impl fmt::Debug for CommandEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandEncoder")
            .field("lease", &self.lease)
            .finish()
    }
}

#[derive(Debug)]
pub struct CommandBuffer {
    raw: Direct3D12::ID3D12GraphicsCommandList,
    /// bevy-render-targets patch: the allocator the list was recorded on is not reset
    /// until the list has come back (see `AllocatorPool`).
    lease: AllocatorLease,
}

impl crate::DynCommandBuffer for CommandBuffer {}

unsafe impl Send for CommandBuffer {}
unsafe impl Sync for CommandBuffer {}

#[derive(Debug)]
pub struct Buffer {
    resource: Direct3D12::ID3D12Resource,
    // While the allocation also has _a_ size, it may not
    // be the same as the original size of the buffer,
    // as the allocation size varies for assorted reasons.
    size: wgt::BufferAddress,
    allocation: suballocation::Allocation,
}

impl Buffer {
    pub unsafe fn raw_resource(&self) -> &Direct3D12::ID3D12Resource {
        &self.resource
    }
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl crate::DynBuffer for Buffer {}

impl crate::BufferBinding<'_, Buffer> {
    fn resolve_size(&self) -> wgt::BufferAddress {
        match self.size {
            Some(size) => size.get(),
            None => self.buffer.size - self.offset,
        }
    }

    // TODO: Return GPU handle directly?
    fn resolve_address(&self) -> wgt::BufferAddress {
        (unsafe { self.buffer.resource.GetGPUVirtualAddress() }) + self.offset
    }
}

#[derive(Debug)]
pub struct Texture {
    resource: Direct3D12::ID3D12Resource,
    format: wgt::TextureFormat,
    dimension: wgt::TextureDimension,
    size: wgt::Extent3d,
    mip_level_count: u32,
    sample_count: u32,
    allocation: suballocation::Allocation,
    /// Pins `PlaneSlice` for every view and copy derived from this texture,
    /// overriding the default aspect-based derivation. Used by cross-API
    /// importers wrapping one plane of a multi-plane DXGI resource as a
    /// single-plane wgpu texture.
    plane_slice_override: Option<u32>,
}

impl Texture {
    pub unsafe fn raw_resource(&self) -> &Direct3D12::ID3D12Resource {
        &self.resource
    }

    /// Pin the D3D12 plane slice for every view and copy derived from
    /// this texture. Pass `0` for the luma plane, `1` for chroma. The
    /// declared `TextureFormat` must be single-plane (e.g. `R8Unorm`,
    /// `Rg8Unorm`) and match the plane's texel layout.
    ///
    /// # Safety / aliasing
    ///
    /// The intended use is to wrap one plane of a multi-plane DXGI
    /// resource (e.g. NV12) as a single-plane wgpu texture, typically
    /// by calling [`Device::texture_from_raw`](Device::texture_from_raw)
    /// twice with two clones of the same `ID3D12Resource` and a
    /// different `plane_slice` on each. wgpu's state tracker treats
    /// these wrappers as independent textures: per-subresource state,
    /// hazard tracking, and resource-state barriers all assume
    /// non-aliased ownership and have no way to know the two wrappers
    /// alias the same underlying resource.
    ///
    /// The caller is responsible for ensuring that the underlying
    /// resource is not concurrently used by another wgpu texture
    /// wrapping a different plane in a way that would race or
    /// invalidate state tracking — in particular, do not submit work
    /// touching both wrappers in the same submission unless every
    /// access goes through `COPY_SRC` / `COPY_DST` on the wrapper that
    /// owns that plane's subresource, and do not destroy the wrappers
    /// concurrently with in-flight work that uses either of them.
    pub fn with_plane_slice(mut self, plane_slice: u32) -> Self {
        debug_assert!(
            !self.format.is_multi_planar_format(),
            "`with_plane_slice` expects a single-plane format wrapping a \
             multi-plane DXGI resource; got planar format `{:?}`",
            self.format,
        );
        self.plane_slice_override = Some(plane_slice);
        self
    }

    pub(super) fn plane_slice_override(&self) -> Option<u32> {
        self.plane_slice_override
    }
}

impl crate::DynTexture for Texture {}
impl crate::DynSurfaceTexture for Texture {}

impl core::borrow::Borrow<dyn crate::DynTexture> for Texture {
    fn borrow(&self) -> &dyn crate::DynTexture {
        self
    }
}

unsafe impl Send for Texture {}
unsafe impl Sync for Texture {}

impl Texture {
    fn array_layer_count(&self) -> u32 {
        match self.dimension {
            wgt::TextureDimension::D1 | wgt::TextureDimension::D3 => 1,
            wgt::TextureDimension::D2 => self.size.depth_or_array_layers,
        }
    }

    /// see <https://learn.microsoft.com/en-us/windows/win32/direct3d12/subresources#plane-slice>
    fn calc_subresource(&self, mip_level: u32, array_layer: u32, plane: u32) -> u32 {
        mip_level + (array_layer + plane * self.array_layer_count()) * self.mip_level_count
    }

    fn calc_subresource_for_copy(&self, base: &crate::TextureCopyBase) -> u32 {
        // Single-plane wrappers around a multi-plane resource report
        // `COLOR` aspect, which would otherwise resolve to plane 0.
        let plane = self
            .plane_slice_override
            .unwrap_or_else(|| match base.aspect {
                crate::FormatAspects::COLOR
                | crate::FormatAspects::DEPTH
                | crate::FormatAspects::PLANE_0 => 0,
                crate::FormatAspects::STENCIL | crate::FormatAspects::PLANE_1 => 1,
                crate::FormatAspects::PLANE_2 => 2,
                _ => unreachable!(),
            });
        self.calc_subresource(base.mip_level, base.array_layer, plane)
    }
}

#[derive(Debug)]
pub struct TextureView {
    raw_format: Dxgi::Common::DXGI_FORMAT,
    aspects: crate::FormatAspects,
    dimension: wgt::TextureViewDimension,
    texture: Direct3D12::ID3D12Resource,
    subresource_index: u32,
    mip_slice: u32,
    handle_srv: Option<descriptor::Handle>,
    handle_uav: Option<descriptor::Handle>,
    handle_rtv: Option<descriptor::Handle>,
    handle_dsv_ro: Option<descriptor::Handle>,
    handle_dsv_rw: Option<descriptor::Handle>,
}

impl crate::DynTextureView for TextureView {}

unsafe impl Send for TextureView {}
unsafe impl Sync for TextureView {}

#[derive(Debug)]
pub struct Sampler {
    index: sampler::SamplerIndex,
    desc: Direct3D12::D3D12_SAMPLER_DESC,
}

impl crate::DynSampler for Sampler {}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(Sampler: Send, Sync);

#[derive(Debug)]
pub struct QuerySet {
    raw: Direct3D12::ID3D12QueryHeap,
    raw_ty: Direct3D12::D3D12_QUERY_TYPE,
}

impl crate::DynQuerySet for QuerySet {}

unsafe impl Send for QuerySet {}
unsafe impl Sync for QuerySet {}

#[derive(Debug)]
pub struct Fence {
    raw: Direct3D12::ID3D12Fence,
}

impl crate::DynFence for Fence {}

unsafe impl Send for Fence {}
unsafe impl Sync for Fence {}

impl Fence {
    pub fn raw_fence(&self) -> &Direct3D12::ID3D12Fence {
        &self.raw
    }
}

#[derive(Debug)]
pub struct BindGroupLayout {
    /// Sorted list of entries.
    entries: Vec<wgt::BindGroupLayoutEntry>,
    cpu_heap_views: Option<descriptor::CpuHeap>,
    copy_counts: Vec<u32>, // all 1's
}

impl crate::DynBindGroupLayout for BindGroupLayout {}

#[derive(Debug, Clone, Copy)]
enum DynamicBuffer {
    Uniform(Direct3D12::D3D12_GPU_DESCRIPTOR_HANDLE),
    Storage,
}

#[derive(Debug)]
struct SamplerIndexBuffer {
    buffer: Direct3D12::ID3D12Resource,
    allocation: suballocation::Allocation,
}

#[derive(Debug)]
pub struct BindGroup {
    handle_views: Option<descriptor::DualHandle>,
    sampler_index_buffer: Option<SamplerIndexBuffer>,
    dynamic_buffers: Vec<DynamicBuffer>,
}

impl crate::DynBindGroup for BindGroup {}

bitflags::bitflags! {
    #[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
    struct TableTypes: u8 {
        const SRV_CBV_UAV = 1 << 0;
        const SAMPLERS = 1 << 1;
    }
}

// Element (also known as parameter) index into the root signature.
type RootIndex = u32;

#[derive(Debug)]
struct BindGroupInfo {
    base_root_index: RootIndex,
    tables: TableTypes,
    dynamic_storage_buffer_offsets: Option<DynamicStorageBufferOffsets>,
}

#[derive(Debug, Clone)]
struct ImmediatesInfo {
    root_index: RootIndex,
    size: u32,
}

#[derive(Debug, Clone)]
struct DynamicStorageBufferOffsets {
    root_index: RootIndex,
    range: core::ops::Range<usize>,
}

#[derive(Debug, Clone)]
struct PipelineLayoutShared {
    signature: Option<Direct3D12::ID3D12RootSignature>,
    total_root_elements: RootIndex,
    special_constants: Option<PipelineLayoutSpecialConstants>,
    immediates_info: Option<ImmediatesInfo>,
    sampler_heap_root_index: Option<RootIndex>,
}

unsafe impl Send for PipelineLayoutShared {}
unsafe impl Sync for PipelineLayoutShared {}

#[derive(Debug, Clone)]
struct PipelineLayoutSpecialConstants {
    root_index: RootIndex,
    indirect_cmd_signatures: Option<CommandSignatures>,
}

unsafe impl Send for PipelineLayoutSpecialConstants {}
unsafe impl Sync for PipelineLayoutSpecialConstants {}

#[derive(Debug)]
pub struct PipelineLayout {
    shared: PipelineLayoutShared,
    // Storing for each associated bind group, which tables we created
    // in the root signature. This is required for binding descriptor sets.
    bind_group_infos: [Option<BindGroupInfo>; crate::MAX_BIND_GROUPS],
    naga_options: naga::back::hlsl::Options,
}

impl crate::DynPipelineLayout for PipelineLayout {}

#[derive(Debug)]
pub struct ShaderModule {
    source: ShaderModuleSource,
    raw_name: Option<alloc::ffi::CString>,
    runtime_checks: wgt::ShaderRuntimeChecks,
}

impl crate::DynShaderModule for ShaderModule {}

#[derive(Default)]
pub struct ShaderCache {
    nr_of_shaders_compiled: u32,
    entries: HashMap<ShaderCacheKey, ShaderCacheValue>,
}

#[derive(PartialEq, Eq, Hash)]
pub(super) struct ShaderCacheKey {
    source: String,
    entry_point: String,
    stage: naga::ShaderStage,
    shader_model: naga::back::hlsl::ShaderModel,
}

pub(super) struct ShaderCacheValue {
    /// This is the value of [`ShaderCache::nr_of_shaders_compiled`]
    /// at the time the cache entry was last used.
    last_used: u32,
    shader: CompiledShader,
}

#[derive(Clone)]
pub(super) enum CompiledShader {
    Dxc(Direct3D::Dxc::IDxcBlob),
    Fxc(Direct3D::ID3DBlob),
    Precompiled(Vec<u8>),
}

impl CompiledShader {
    fn create_native_shader(&self) -> Direct3D12::D3D12_SHADER_BYTECODE {
        match self {
            CompiledShader::Dxc(shader) => Direct3D12::D3D12_SHADER_BYTECODE {
                pShaderBytecode: unsafe { shader.GetBufferPointer() },
                BytecodeLength: unsafe { shader.GetBufferSize() },
            },
            CompiledShader::Fxc(shader) => Direct3D12::D3D12_SHADER_BYTECODE {
                pShaderBytecode: unsafe { shader.GetBufferPointer() },
                BytecodeLength: unsafe { shader.GetBufferSize() },
            },
            CompiledShader::Precompiled(shader) => Direct3D12::D3D12_SHADER_BYTECODE {
                pShaderBytecode: shader.as_ptr().cast(),
                BytecodeLength: shader.len(),
            },
        }
    }
}

#[derive(Debug)]
pub struct RenderPipeline {
    raw: Direct3D12::ID3D12PipelineState,
    layout: PipelineLayoutShared,
    topology: Direct3D::D3D_PRIMITIVE_TOPOLOGY,
    vertex_strides: [Option<u32>; crate::MAX_VERTEX_BUFFERS],
}

impl crate::DynRenderPipeline for RenderPipeline {}

unsafe impl Send for RenderPipeline {}
unsafe impl Sync for RenderPipeline {}

#[derive(Debug)]
pub struct ComputePipeline {
    raw: Direct3D12::ID3D12PipelineState,
    layout: PipelineLayoutShared,
}

impl crate::DynComputePipeline for ComputePipeline {}

unsafe impl Send for ComputePipeline {}
unsafe impl Sync for ComputePipeline {}

#[derive(Debug)]
pub struct RayTracingPipeline {}

impl crate::DynRayTracingPipeline for RayTracingPipeline {}

#[derive(Debug)]
pub struct PipelineCache;

impl crate::DynPipelineCache for PipelineCache {}

#[derive(Debug)]
pub struct AccelerationStructure {
    resource: Direct3D12::ID3D12Resource,
    allocation: suballocation::Allocation,
}

impl crate::DynAccelerationStructure for AccelerationStructure {}

impl SwapChain {
    unsafe fn release_resources(mut self) -> Dxgi::IDXGISwapChain3 {
        if let Some(mut waitable) = self.waitable.take() {
            unsafe { Foundation::HANDLE::free(&mut waitable) };
        }
        self.raw
    }

    unsafe fn wait(
        &mut self,
        timeout: Option<core::time::Duration>,
    ) -> Result<bool, crate::SurfaceError> {
        let timeout_ms = match timeout {
            Some(duration) => duration.as_millis() as u32,
            None => Threading::INFINITE,
        };

        if let Some(waitable) = self.waitable {
            match unsafe { Threading::WaitForSingleObject(waitable, timeout_ms) } {
                Foundation::WAIT_ABANDONED | Foundation::WAIT_FAILED => {
                    Err(crate::SurfaceError::Lost)
                }
                Foundation::WAIT_OBJECT_0 => Ok(true),
                Foundation::WAIT_TIMEOUT => Ok(false),
                other => {
                    log::error!("Unexpected wait status: 0x{other:x?}");
                    Err(crate::SurfaceError::Lost)
                }
            }
        } else {
            Ok(true)
        }
    }
}

fn map_surface_color_space(
    color_space: wgt::SurfaceColorSpace,
) -> Dxgi::Common::DXGI_COLOR_SPACE_TYPE {
    use wgt::SurfaceColorSpace as Scs;
    match color_space {
        Scs::Srgb => Dxgi::Common::DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
        Scs::ExtendedSrgbLinear => Dxgi::Common::DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
        Scs::Bt2100Pq => Dxgi::Common::DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
        Scs::Auto
        | Scs::DisplayP3
        | Scs::Bt2100Hlg
        | Scs::ExtendedSrgb
        | Scs::ExtendedDisplayP3 => {
            unreachable!("`{color_space:?}` is never reported in the DX12 surface capabilities")
        }
    }
}

impl crate::Surface for Surface {
    type A = Api;

    unsafe fn configure(
        &self,
        device: &Device,
        config: &crate::SurfaceConfiguration,
    ) -> Result<(), crate::SurfaceError> {
        let mut flags = Dxgi::DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
        // We always set ALLOW_TEARING on the swapchain no matter
        // what kind of swapchain we want because ResizeBuffers
        // cannot change the swapchain's ALLOW_TEARING flag.
        //
        // This does not change the behavior of the swapchain, just
        // allow present calls to use tearing.
        if self.supports_allow_tearing {
            flags |= Dxgi::DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
        }

        // While `configure`s contract ensures that no work on the GPU's main queues
        // are in flight, we still need to wait for the present queue to be idle.
        unsafe { device.wait_for_present_queue_idle() }?;

        let non_srgb_format = auxil::dxgi::conv::map_texture_format_nosrgb(config.format);

        // The range for `SetMaximumFrameLatency` is 1-16 so the maximum latency requested should be 15 because we add 1.
        // https://learn.microsoft.com/en-us/windows/win32/api/dxgi/nf-dxgi-idxgidevice1-setmaximumframelatency
        debug_assert!(config.maximum_frame_latency <= 15);

        // Nvidia recommends to use 1-2 more buffers than the maximum latency
        // https://developer.nvidia.com/blog/advanced-api-performance-swap-chains/
        // For high latency extra buffers seems excessive, so go with a minimum of 3 and beyond that add 1.
        let swap_chain_buffer = (config.maximum_frame_latency + 1).min(16);

        let swap_chain = match self.swap_chain.write().take() {
            //Note: this path doesn't properly re-initialize all of the things
            Some(sc) => {
                let raw = unsafe { sc.release_resources() };
                let result = unsafe {
                    raw.ResizeBuffers(
                        swap_chain_buffer,
                        config.extent.width,
                        config.extent.height,
                        non_srgb_format,
                        flags,
                    )
                };
                if let Err(err) = result {
                    log::error!("ResizeBuffers failed: {err}");
                    return Err(crate::SurfaceError::Other("window is in use"));
                }
                raw
            }
            None => {
                let desc = Dxgi::DXGI_SWAP_CHAIN_DESC1 {
                    AlphaMode: auxil::dxgi::conv::map_acomposite_alpha_mode(
                        config.composite_alpha_mode,
                    ),
                    Width: config.extent.width,
                    Height: config.extent.height,
                    Format: non_srgb_format,
                    Stereo: false.into(),
                    SampleDesc: Dxgi::Common::DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    BufferUsage: Dxgi::DXGI_USAGE_RENDER_TARGET_OUTPUT,
                    BufferCount: swap_chain_buffer,
                    Scaling: Dxgi::DXGI_SCALING_STRETCH,
                    SwapEffect: Dxgi::DXGI_SWAP_EFFECT_FLIP_DISCARD,
                    Flags: flags.0 as u32,
                };
                let swap_chain1 = match self.target {
                    SurfaceTarget::Visual(_)
                    | SurfaceTarget::VisualFromWndHandle { .. }
                    | SurfaceTarget::SwapChainPanel(_) => {
                        profiling::scope!("IDXGIFactory2::CreateSwapChainForComposition");
                        unsafe {
                            self.factory.CreateSwapChainForComposition(
                                &device.present_queue,
                                &desc,
                                None,
                            )
                        }
                    }
                    SurfaceTarget::SurfaceHandle(handle) => {
                        profiling::scope!(
                            "IDXGIFactoryMedia::CreateSwapChainForCompositionSurfaceHandle"
                        );
                        unsafe {
                            self.factory_media
                                .as_ref()
                                .ok_or(crate::SurfaceError::Other("IDXGIFactoryMedia not found"))?
                                .CreateSwapChainForCompositionSurfaceHandle(
                                    &device.present_queue,
                                    Some(handle),
                                    &desc,
                                    None,
                                )
                        }
                    }
                    SurfaceTarget::WndHandle(hwnd) => {
                        profiling::scope!("IDXGIFactory2::CreateSwapChainForHwnd");
                        unsafe {
                            self.factory.CreateSwapChainForHwnd(
                                &device.present_queue,
                                hwnd,
                                &desc,
                                None,
                                None,
                            )
                        }
                    }
                };

                let swap_chain1 = swap_chain1.map_err(|err| {
                    log::error!("SwapChain creation error: {err}");
                    crate::SurfaceError::Other("swapchain creation")
                })?;

                match &self.target {
                    SurfaceTarget::WndHandle(_) | SurfaceTarget::SurfaceHandle(_) => {}
                    SurfaceTarget::VisualFromWndHandle {
                        handle,
                        dcomp_state,
                    } => {
                        let mut dcomp_state = dcomp_state.lock();
                        let dcomp_state =
                            unsafe { dcomp_state.get_or_init(&device.dcomp_lib, handle) }?;
                        // Set the new swap chain as the content for the backing visual
                        // and commit the changes to the composition visual tree.
                        {
                            profiling::scope!("IDCompositionVisual::SetContent");
                            unsafe { dcomp_state.visual.SetContent(&swap_chain1) }.map_err(
                                |err| {
                                    log::error!("IDCompositionVisual::SetContent failed: {err}");
                                    crate::SurfaceError::Other("IDCompositionVisual::SetContent")
                                },
                            )?;
                        }

                        // Commit the changes to the composition device.
                        {
                            profiling::scope!("IDCompositionDevice::Commit");
                            unsafe { dcomp_state.device.Commit() }.map_err(|err| {
                                log::error!("IDCompositionDevice::Commit failed: {err}");
                                crate::SurfaceError::Other("IDCompositionDevice::Commit")
                            })?;
                        }
                    }
                    SurfaceTarget::Visual(visual) => {
                        if let Err(err) = unsafe { visual.SetContent(&swap_chain1) } {
                            log::error!("Unable to SetContent: {err}");
                            return Err(crate::SurfaceError::Other(
                                "IDCompositionVisual::SetContent",
                            ));
                        }
                    }
                    SurfaceTarget::SwapChainPanel(swap_chain_panel) => {
                        if let Err(err) = unsafe { swap_chain_panel.SetSwapChain(&swap_chain1) } {
                            log::error!("Unable to SetSwapChain: {err}");
                            return Err(crate::SurfaceError::Other(
                                "ISwapChainPanelNative::SetSwapChain",
                            ));
                        }
                    }
                }

                swap_chain1.cast::<Dxgi::IDXGISwapChain3>().map_err(|err| {
                    log::error!("Unable to cast swapchain: {err}");
                    crate::SurfaceError::Other("swapchain cast to version 3")
                })?
            }
        };

        // Apply the color space unconditionally (even for sRGB) so that
        // reconfiguring away from HDR10 resets the swapchain's state.
        //
        // We deliberately skip `CheckColorSpaceSupport`: a color space reporting as
        // unsupported is not a failure. Windows composites in scRGB and tone-maps
        // the color space down to the output, so `SetColorSpace1` still presents
        // correctly even when the check returns false (as the MS docs note). This
        // lets an app configure e.g. BT.2100 PQ on an SDR output and let the
        // compositor map it.
        let color_space = map_surface_color_space(config.color_space);
        // SAFETY: `swap_chain` is a live `IDXGISwapChain3`; `color_space` is a
        // valid `DXGI_COLOR_SPACE_TYPE`.
        unsafe { swap_chain.SetColorSpace1(color_space) }.map_err(|err| {
            log::error!("SetColorSpace1 failed: {err}");
            crate::SurfaceError::Other("IDXGISwapChain3::SetColorSpace1")
        })?;

        match self.target {
            SurfaceTarget::WndHandle(wnd_handle) => {
                // Disable automatic Alt+Enter handling by DXGI.
                unsafe {
                    self.factory.MakeWindowAssociation(
                        wnd_handle,
                        Dxgi::DXGI_MWA_NO_WINDOW_CHANGES | Dxgi::DXGI_MWA_NO_ALT_ENTER,
                    )
                }
                .into_device_result("MakeWindowAssociation")?;
            }
            SurfaceTarget::Visual(_)
            | SurfaceTarget::VisualFromWndHandle { .. }
            | SurfaceTarget::SurfaceHandle(_)
            | SurfaceTarget::SwapChainPanel(_) => {}
        }

        unsafe { swap_chain.SetMaximumFrameLatency(config.maximum_frame_latency) }
            .into_device_result("SetMaximumFrameLatency")?;

        let waitable = match device.options.latency_waitable_object {
            wgt::Dx12UseFrameLatencyWaitableObject::None => None,
            wgt::Dx12UseFrameLatencyWaitableObject::Wait
            | wgt::Dx12UseFrameLatencyWaitableObject::DontWait => {
                Some(unsafe { swap_chain.GetFrameLatencyWaitableObject() })
            }
        };

        let mut resources = Vec::with_capacity(swap_chain_buffer as usize);
        for i in 0..swap_chain_buffer {
            let resource = unsafe { swap_chain.GetBuffer(i) }
                .into_device_result("Failed to get swapchain buffer")?;
            resources.push(resource);
        }

        let mut swapchain = self.swap_chain.write();
        *swapchain = Some(SwapChain {
            raw: swap_chain,
            resources,
            waitable,
            acquired_count: 0,
            present_mode: config.present_mode,
            format: config.format,
            size: config.extent,
        });

        Ok(())
    }

    unsafe fn unconfigure(&self, device: &Device) {
        if let Some(sc) = self.swap_chain.write().take() {
            unsafe {
                // While `unconfigure`s contract ensures that no work on the GPU's main queues
                // are in flight, we still need to wait for the present queue to be idle.

                // The major failure mode of this function is device loss,
                // which if we have lost the device, we should just continue
                // cleaning up, without error.
                let _ = device.wait_for_present_queue_idle();

                let _raw = sc.release_resources();
            }
        }
    }

    unsafe fn acquire_texture(
        &self,
        timeout: Option<core::time::Duration>,
        _fence: &Fence,
    ) -> Result<crate::AcquiredSurfaceTexture<Api>, crate::SurfaceError> {
        let mut swapchain = self.swap_chain.write();
        let sc = swapchain.as_mut().unwrap();

        match self.options.latency_waitable_object {
            wgt::Dx12UseFrameLatencyWaitableObject::None
            | wgt::Dx12UseFrameLatencyWaitableObject::DontWait => {}
            wgt::Dx12UseFrameLatencyWaitableObject::Wait => {
                unsafe { sc.wait(timeout) }?;
            }
        }

        let base_index = unsafe { sc.raw.GetCurrentBackBufferIndex() } as usize;
        let index = (base_index + sc.acquired_count) % sc.resources.len();
        sc.acquired_count += 1;

        let texture = Texture {
            resource: sc.resources[index].clone(),
            format: sc.format,
            dimension: wgt::TextureDimension::D2,
            size: sc.size,
            mip_level_count: 1,
            sample_count: 1,
            allocation: suballocation::Allocation::none(
                suballocation::AllocationType::Texture,
                sc.format.theoretical_memory_footprint(sc.size),
            ),
            plane_slice_override: None,
        };
        Ok(crate::AcquiredSurfaceTexture {
            texture,
            suboptimal: false,
        })
    }
    unsafe fn discard_texture(&self, _texture: Texture) {
        let mut swapchain = self.swap_chain.write();
        let sc = swapchain.as_mut().unwrap();
        sc.acquired_count -= 1;
    }
}

/// bevy-render-targets patch: why Windows took the device away, said once.
///
/// A failed call says only that the device is gone ("The GPU device instance has been
/// suspended"); the reason is the device's to give: hung, driver error, reset, out of memory.
/// With `BRT_DX12_DRED` set as the device was made ([`D3D12Lib::enable_removed_data`]) the
/// command lists that had not finished are listed with the last thing each ran, and what was
/// at a faulting address. `child` is anything of the device's: a list, a queue, a buffer.
pub(super) fn log_removed_reason<T: Interface>(child: &T) {
    static SAID: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
    let Ok(child) = child.cast::<Direct3D12::ID3D12DeviceChild>() else {
        return;
    };
    let mut device: Option<Direct3D12::ID3D12Device> = None;
    if unsafe { child.GetDevice(&mut device) }.is_err() {
        return;
    }
    let Some(device) = device else {
        return;
    };
    let Err(reason) = (unsafe { device.GetDeviceRemovedReason() }) else {
        // The device is there: the call failed for a reason of its own.
        return;
    };
    if SAID.swap(true, core::sync::atomic::Ordering::Relaxed) {
        return;
    }
    log::error!("device removed, reason: {reason}");
    let Ok(data) = device.cast::<Direct3D12::ID3D12DeviceRemovedExtendedData>() else {
        return;
    };
    let name = |narrow: *const u8, wide: windows_core::PCWSTR| -> String {
        if !wide.is_null() {
            unsafe { wide.to_string() }.unwrap_or_default()
        } else if !narrow.is_null() {
            unsafe { ffi::CStr::from_ptr(narrow.cast()) }.to_string_lossy().into_owned()
        } else {
            String::new()
        }
    };
    match unsafe { data.GetAutoBreadcrumbsOutput() } {
        Ok(output) => {
            let mut node = output.pHeadAutoBreadcrumbNode;
            let mut listed = 0;
            while !node.is_null() && listed < 64 {
                let at = unsafe { &*node };
                let done = if at.pLastBreadcrumbValue.is_null() {
                    0
                } else {
                    unsafe { *at.pLastBreadcrumbValue }
                };
                // A list that ran to its end is not where the GPU stopped.
                if done < at.BreadcrumbCount {
                    let history = if at.pCommandHistory.is_null() {
                        &[][..]
                    } else {
                        unsafe { core::slice::from_raw_parts(at.pCommandHistory, at.BreadcrumbCount as usize) }
                    };
                    let from = (done as usize).saturating_sub(4);
                    let to = (done as usize + 3).min(history.len());
                    let ops: Vec<i32> = history[from..to].iter().map(|op| op.0).collect();
                    log::error!(
                        "device removed: list {:?} on queue {:?} ran {done} of {} operations; operations {from} to {to} (D3D12_AUTO_BREADCRUMB_OP): {ops:?}",
                        name(at.pCommandListDebugNameA, at.pCommandListDebugNameW),
                        name(at.pCommandQueueDebugNameA, at.pCommandQueueDebugNameW),
                        at.BreadcrumbCount,
                    );
                    listed += 1;
                }
                node = at.pNext;
            }
            if listed == 0 {
                log::error!("device removed: no command list of this device was part way through");
            }
        }
        Err(err) => log::error!("device removed: no breadcrumbs ({err}); set BRT_DX12_DRED for them"),
    }
    if let Ok(fault) = unsafe { data.GetPageFaultAllocationOutput() } {
        if fault.PageFaultVA != 0 {
            log::error!("device removed: page fault at {:#x}", fault.PageFaultVA);
            for (what, head) in [
                ("existing", fault.pHeadExistingAllocationNode),
                ("freed", fault.pHeadRecentFreedAllocationNode),
            ] {
                let mut node = head;
                let mut listed = 0;
                while !node.is_null() && listed < 16 {
                    let at = unsafe { &*node };
                    log::error!(
                        "device removed: {what} there: {:?} (D3D12_DRED_ALLOCATION_TYPE {})",
                        name(at.ObjectNameA, at.ObjectNameW),
                        at.AllocationType.0,
                    );
                    listed += 1;
                    node = at.pNext;
                }
            }
        }
    }
}

/// bevy-render-targets patch: what the device's command encoders share: its closed command
/// lists and its command allocators.
///
/// wgpu-core opens a command list for every pass, and one more for the barriers before
/// it, and it pools its encoders and never has fewer again. Upstream gives each encoder an
/// allocator of its own and keeps the encoder's closed lists with it. That is the driver's
/// memory in the system's (D3D12's non-local segment), and it only grows:
///
/// - An allocator that has recorded anything holds 1 MiB at least on AMD's driver, and
///   keeps the memory of the biggest recording it ever had. A list holds 64 KiB and takes
///   0.1 ms to make, twice both under the D3D12 debug layer (RX 6850M XT, driver
///   32.0.21045).
/// - It is memory the system cannot page out, and when the system has no more of it to
///   give, AMD's driver resets the device (`DXGI_ERROR_DEVICE_RESET`, nothing in Windows'
///   log). On a device that has drawn nothing, 5,742 allocators with one empty list
///   recorded on each do it on a 16 GB machine (4,008 under the debug layer); in a flight
///   of the Atompunk Factory, with 2 to 3 GB of the machine's memory left, 2.2 GB did.
/// - A frame of many views makes hundreds of encoders: the Atompunk Factory at night draws
///   39 views in about 700 lists, 400 to 650 encoders stay pooled, and over a minute every
///   one of their allocators has had a big recording once. FSR frame generation did the
///   same with one big recording a frame (D3D12 debug layer: "Kernel memory failure",
///   message 834).
///
/// So the lists are in one pool ([`ListPool`]) and the allocators in another
/// ([`AllocatorPool`]), and an encoder owns neither.
#[derive(Default)]
struct CommandPools {
    lists: Mutex<ListPool>,
    allocators: Mutex<AllocatorPool>,
}

/// The device's closed command lists, kept for the next recording.
///
/// The pool keeps what the frames in flight use, however many that is. A limit of 1,024
/// was tried: with three frames of 700 lists in flight the lists that came back went over
/// it and were released, to be made again for the next frame, 1,200 a second and 40% of
/// the frame time on AMD's driver under the D3D12 debug layer.
///
/// What a stretch needed and the next does not is given back slowly: every `WINDOW` the
/// pool counts the lists nothing asked for in it, and releases half of them, one in every
/// `RELEASE_ONE_IN` that come back. The list longest idle is the next one used, so none
/// stays with an allocator the pool has released.
#[derive(Default)]
struct ListPool {
    idle: alloc::collections::VecDeque<Direct3D12::ID3D12GraphicsCommandList>,
    /// The fewest idle lists since the window began: those nothing asked for in it.
    least_idle: usize,
    window_began: Option<std::time::Instant>,
    /// Lists still to release of those the last window did not need.
    surplus: usize,
    /// Lists that came back since the last one released.
    returned: u32,
}

impl ListPool {
    const WINDOW: core::time::Duration = core::time::Duration::from_secs(5);
    const RELEASE_ONE_IN: u32 = 64;
    /// More idle lists than any frame has a use for: a recording that never ends its lists
    /// is a fault, and the pool does not keep them for it.
    const MAX_IDLE: usize = 16384;

    fn pop(&mut self) -> Option<Direct3D12::ID3D12GraphicsCommandList> {
        let list = self.idle.pop_front();
        self.least_idle = self.least_idle.min(self.idle.len());
        list
    }

    /// Takes a list back. The one the pool does not keep is returned, to be released
    /// outside the pool's lock.
    fn push(
        &mut self,
        list: Direct3D12::ID3D12GraphicsCommandList,
        now: std::time::Instant,
    ) -> Option<Direct3D12::ID3D12GraphicsCommandList> {
        match self.window_began {
            Some(began) if now.duration_since(began) < Self::WINDOW => {}
            Some(_) => {
                self.surplus = self.least_idle / 2;
                self.least_idle = self.idle.len();
                self.window_began = Some(now);
            }
            None => {
                self.least_idle = self.idle.len();
                self.window_began = Some(now);
            }
        }
        self.returned += 1;
        if self.surplus > 0 && self.returned >= Self::RELEASE_ONE_IN {
            self.surplus -= 1;
            self.returned = 0;
            return Some(list);
        }
        if self.idle.len() >= Self::MAX_IDLE {
            return Some(list);
        }
        self.idle.push_back(list);
        None
    }
}

/// One of the device's command allocators.
struct AllocatorSlot {
    raw: Direct3D12::ID3D12CommandAllocator,
    /// A list is being recorded on it: D3D12 allows one at a time.
    leased: bool,
    /// It is in `AllocatorPool::ready`.
    ready: bool,
    /// Lists recorded on it since its last reset.
    recorded: u32,
    /// Resets since it was made.
    resets: u32,
    /// Of those, the ones that have not come back: the GPU may still be running them, and
    /// the allocator cannot be reset before it has.
    outstanding: u32,
}

/// The device's command allocators, shared by its encoders one list at a time.
///
/// D3D12 asks two things of an allocator: one list recording on it at a time, and no reset
/// while the GPU may still run a list recorded on it. Nothing ties it to an encoder. So a
/// list takes an allocator for as long as it is recorded ([`AllocatorLease`]), the one last
/// used first, and the same few allocators record every encoder's lists one after another.
/// An allocator that has recorded `RETIRE_AFTER` lists takes no more until all of them
/// have come back; then it is reset, which is when its memory is used again.
///
/// The device then has the allocators its frames in flight fill, a few tens, where it had
/// one for every encoder wgpu-core ever pooled, and each holds what `RETIRE_AFTER` lists
/// took, not the biggest recording of any encoder.
#[derive(Default)]
struct AllocatorPool {
    slots: Vec<Option<AllocatorSlot>>,
    /// Indices of `slots` that are empty.
    free: Vec<u32>,
    /// The allocators that take another list, the one last used on top.
    ready: Vec<u32>,
    /// The fewest ready since the window began: those nothing recorded on in it.
    least_ready: usize,
    window_began: Option<std::time::Instant>,
}

impl AllocatorPool {
    /// Lists an allocator records before it waits for them to come back.
    const RETIRE_AFTER: u32 = 64;
    /// An allocator is released after this many resets, and the next list that finds none
    /// ready has a new one made: an allocator keeps the memory of the most it ever
    /// recorded, and this is how one that is always in use gives that back. A few tens of
    /// allocators reset every few frames: one is made every few seconds.
    const RELEASE_AFTER_RESETS: u32 = 256;
    /// Every window, half of the allocators nothing recorded on in it are released: an
    /// allocator does not shrink, so this is how a heavy stretch's memory comes back.
    const WINDOW: core::time::Duration = core::time::Duration::from_secs(5);

    /// An allocator to record one list on, if one is ready.
    fn lease(&mut self) -> Option<(u32, Direct3D12::ID3D12CommandAllocator)> {
        let index = self.ready.pop()?;
        self.least_ready = self.least_ready.min(self.ready.len());
        let slot = self.slots[index as usize].as_mut()?;
        slot.ready = false;
        slot.leased = true;
        Some((index, slot.raw.clone()))
    }

    /// Takes a new allocator, leased to the caller.
    fn insert(&mut self, raw: Direct3D12::ID3D12CommandAllocator) -> u32 {
        let slot = Some(AllocatorSlot {
            raw,
            leased: true,
            ready: false,
            recorded: 0,
            resets: 0,
            outstanding: 0,
        });
        match self.free.pop() {
            Some(index) => {
                self.slots[index as usize] = slot;
                index
            }
            None => {
                self.slots.push(slot);
                self.slots.len() as u32 - 1
            }
        }
    }

    /// The recording on `index` has ended. `kept`: its list is a command buffer now, and
    /// comes back with [`Self::list_back`].
    fn recorded(&mut self, index: u32, kept: bool) -> Option<Direct3D12::ID3D12CommandAllocator> {
        if let Some(slot) = self.slots[index as usize].as_mut() {
            slot.leased = false;
            slot.recorded += 1;
            slot.outstanding += kept as u32;
        }
        self.settle(index)
    }

    /// A list recorded on `index` has come back: the GPU is done with it.
    fn list_back(&mut self, index: u32) -> Option<Direct3D12::ID3D12CommandAllocator> {
        if let Some(slot) = self.slots[index as usize].as_mut() {
            slot.outstanding = slot.outstanding.saturating_sub(1);
        }
        self.settle(index)
    }

    /// Resets an allocator all of whose lists are back, and has it ready if it takes
    /// another list. An allocator that will not reset, or has been reset
    /// `RELEASE_AFTER_RESETS` times, is returned, for the caller to release.
    fn settle(&mut self, index: u32) -> Option<Direct3D12::ID3D12CommandAllocator> {
        let slot = self.slots[index as usize].as_mut()?;
        if slot.leased {
            return None;
        }
        if slot.outstanding == 0 && slot.recorded > 0 {
            let timed = suballocation::live::Timed::start(&suballocation::live::T_ALLOCATOR_RESET);
            let reset = unsafe { slot.raw.Reset() };
            drop(timed);
            slot.resets += 1;
            if let Err(e) = &reset {
                log::error!("ID3D12CommandAllocator::Reset() failed with {e}");
            }
            if reset.is_err() || slot.resets >= Self::RELEASE_AFTER_RESETS {
                if slot.ready {
                    self.ready.retain(|ready| *ready != index);
                }
                self.free.push(index);
                return self.slots[index as usize].take().map(|slot| slot.raw);
            }
            slot.recorded = 0;
        }
        if !slot.ready && (slot.outstanding == 0 || slot.recorded < Self::RETIRE_AFTER) {
            slot.ready = true;
            self.ready.push(index);
        }
        None
    }

    /// Once a window: half of the allocators nothing recorded on in it, for the caller to
    /// release.
    fn trim(&mut self, now: std::time::Instant) -> Vec<Direct3D12::ID3D12CommandAllocator> {
        let surplus = match self.window_began {
            Some(began) if now.duration_since(began) < Self::WINDOW => return Vec::new(),
            Some(_) => self.least_ready / 2,
            None => 0,
        };
        self.window_began = Some(now);
        // The ones nothing recorded on are at the bottom: the last used is taken first.
        let mut released = Vec::new();
        let mut kept = Vec::new();
        for index in self.ready.drain(..surplus.min(self.ready.len())) {
            match self.slots[index as usize].take() {
                Some(slot) if slot.outstanding == 0 => {
                    self.free.push(index);
                    released.push(slot.raw);
                }
                slot => {
                    self.slots[index as usize] = slot;
                    kept.push(index);
                }
            }
        }
        self.ready.splice(0..0, kept);
        self.least_ready = self.ready.len();
        released
    }
}

/// A list's hold on the allocator it is, or was, recorded on (see [`AllocatorPool`]).
/// Dropped when the list comes back, or with a recording that was given up.
struct AllocatorLease {
    pools: Arc<CommandPools>,
    index: u32,
    /// The list is still being recorded.
    recording: bool,
}

impl AllocatorLease {
    /// The list is closed and goes on as a command buffer.
    fn recorded(&mut self) {
        self.recording = false;
        self.pools.end_recording(self.index, true);
    }
}

impl Drop for AllocatorLease {
    fn drop(&mut self) {
        if self.recording {
            self.pools.end_recording(self.index, false);
        } else {
            let released = self.pools.allocators.lock().list_back(self.index);
            suballocation::live::allocators_released(released.is_some() as u64);
            drop(released);
        }
    }
}

impl fmt::Debug for AllocatorLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AllocatorLease")
            .field("index", &self.index)
            .field("recording", &self.recording)
            .finish()
    }
}

impl CommandPools {
    fn pop_list(&self) -> Option<Direct3D12::ID3D12GraphicsCommandList> {
        self.lists.lock().pop()
    }

    fn push_list(&self, list: Direct3D12::ID3D12GraphicsCommandList) {
        let released = self.lists.lock().push(list, std::time::Instant::now());
        suballocation::live::lists_released(released.is_some() as u64);
        drop(released);
    }

    /// An allocator to record one list on, and the hold on it.
    fn lease(
        self: &Arc<Self>,
        device: &Direct3D12::ID3D12Device,
    ) -> Result<(AllocatorLease, Direct3D12::ID3D12CommandAllocator), crate::DeviceError> {
        let pooled = self.allocators.lock().lease();
        let (index, raw) = match pooled {
            Some(pooled) => pooled,
            None => {
                suballocation::live::ALLOCATORS_MADE
                    .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                let raw: Direct3D12::ID3D12CommandAllocator = unsafe {
                    device.CreateCommandAllocator(Direct3D12::D3D12_COMMAND_LIST_TYPE_DIRECT)
                }
                .into_device_result("Command allocator creation")?;
                (self.allocators.lock().insert(raw.clone()), raw)
            }
        };
        let lease = AllocatorLease {
            pools: Arc::clone(self),
            index,
            recording: true,
        };
        Ok((lease, raw))
    }

    fn end_recording(&self, index: u32, kept: bool) {
        let released = {
            let mut allocators = self.allocators.lock();
            let unusable = allocators.recorded(index, kept);
            let mut released = allocators.trim(std::time::Instant::now());
            released.extend(unusable);
            released
        };
        suballocation::live::allocators_released(released.len() as u64);
        drop(released);
    }
}

impl crate::Queue for Queue {
    type A = Api;

    unsafe fn submit(
        &self,
        command_buffers: &[&CommandBuffer],
        _surface_textures: &[&Texture],
        (signal_fence, signal_value): (&Fence, crate::FenceValue),
    ) -> Result<(), crate::DeviceError> {
        let mut temp_lists = self.temp_lists.lock();
        temp_lists.clear();
        for cmd_buf in command_buffers {
            temp_lists.push(Some(cmd_buf.raw.clone().into()));
        }
        suballocation::live::SUBMITS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        suballocation::live::LISTS_SUBMITTED
            .fetch_add(temp_lists.len() as u64, core::sync::atomic::Ordering::Relaxed);

        // Drain caller-staged waits before ExecuteCommandLists so the
        // GPU queue blocks on each foreign signal before running our
        // command lists. D3D12 queue commands are FIFO - Wait calls
        // here gate everything submitted after them.
        {
            let mut waits = self.pending_waits.lock();
            for (fence, value) in waits.drain(..) {
                unsafe { self.raw.Wait(&fence, value) }.into_device_result("Wait pending fence")?;
            }
        }

        {
            profiling::scope!("ID3D12CommandQueue::ExecuteCommandLists");
            let timed = suballocation::live::Timed::start(&suballocation::live::T_EXECUTE);
            unsafe { self.raw.ExecuteCommandLists(&temp_lists) }
            drop(timed);
            log_removed_reason(&self.raw);
        }

        unsafe { self.raw.Signal(&signal_fence.raw, signal_value) }
            .into_device_result("Signal fence")?;

        // Drain caller-staged signals after our own Signal so each
        // additional fence value publishes once the submit completes.
        {
            let mut signals = self.pending_signals.lock();
            for (fence, value) in signals.drain(..) {
                unsafe { self.raw.Signal(&fence, value) }
                    .into_device_result("Signal pending fence")?;
            }
        }

        // Note the lack of synchronization here between the main Direct queue
        // and the dedicated presentation queue. This is automatically handled
        // by the D3D runtime by detecting uses of resources derived from the
        // swapchain. This automatic detection is why you cannot use a swapchain
        // as an UAV in D3D12.

        Ok(())
    }
    unsafe fn present(
        &self,
        surface: &Surface,
        _texture: Texture,
    ) -> Result<(), crate::SurfaceError> {
        let mut swapchain = surface.swap_chain.write();
        let sc = swapchain.as_mut().unwrap();
        sc.acquired_count -= 1;

        let (interval, flags) = match sc.present_mode {
            // We only allow immediate if ALLOW_TEARING is valid.
            wgt::PresentMode::Immediate => (0, Dxgi::DXGI_PRESENT_ALLOW_TEARING),
            wgt::PresentMode::Mailbox => (0, Dxgi::DXGI_PRESENT::default()),
            wgt::PresentMode::Fifo => (1, Dxgi::DXGI_PRESENT::default()),
            m => unreachable!("Cannot make surface with present mode {m:?}"),
        };

        profiling::scope!("IDXGISwapchain3::Present");
        let _timed = suballocation::live::Timed::start(&suballocation::live::T_PRESENT);
        unsafe { sc.raw.Present(interval, flags) }
            .ok()
            .into_device_result("Present")?;

        Ok(())
    }

    unsafe fn get_timestamp_period(&self) -> f32 {
        let frequency = unsafe { self.raw.GetTimestampFrequency() }.expect("GetTimestampFrequency");
        (1_000_000_000.0 / frequency as f64) as f32
    }

    unsafe fn wait_for_idle(&self) -> Result<(), crate::DeviceError> {
        let value = self
            .idle_fence_value
            .fetch_add(1, core::sync::atomic::Ordering::Relaxed)
            + 1;
        unsafe { self.raw.Signal(&self.idle_fence, value) }
            .into_device_result("Signal idle fence")?;
        unsafe {
            self.idle_fence
                .SetEventOnCompletion(value, self.idle_event.0)
        }
        .into_device_result("SetEventOnCompletion")?;
        unsafe { Threading::WaitForSingleObject(self.idle_event.0, Threading::INFINITE) };
        Ok(())
    }
}
#[derive(Debug)]
pub struct DxilPassthroughShader {
    pub shader: Vec<u8>,
}

#[derive(Debug)]
pub struct HlslPassthroughShader {
    pub shader: String,
}

#[derive(Debug)]
pub enum ShaderModuleSource {
    Naga(crate::NagaShader),
    DxilPassthrough(DxilPassthroughShader),
    HlslPassthrough(HlslPassthroughShader),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FeatureLevel {
    V11_0,
    V11_1,
    V12_0,
    V12_1,
    V12_2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ShaderModel {
    V5_1,
    V6_0,
    V6_1,
    V6_2,
    V6_3,
    V6_4,
    V6_5,
    V6_6,
    V6_7,
    V6_8,
    V6_9,
}
