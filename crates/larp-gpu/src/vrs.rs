//! Variable rate shading (D3D12 Tier 2).
//!
//! The console's `ID3D12GraphicsCommandList5` has `RSSetShadingRate` (slot 124,
//! newer 126) and `RSSetShadingRateImage` (slot 125, newer 127) with the same
//! `D3D12_SHADING_RATE` and `D3D12_SHADING_RATE_COMBINER` encodings as PC D3D12,
//! and a screen-space rate image of 8x8 pixel tiles.
//!
//! On a host with `D3D12_OPTIONS6::VariableShadingRateTier >= TIER_2`:
//! - The base rate and combiners go to `RSSetShadingRate`, with 4x rates clamped
//!   to 2x when `AdditionalShadingRatesSupported` is false.
//! - An `R8_UINT` rate image is bound as it is when the host's tile size is the
//!   console's (8x8) or the image is already sized for the host's tiles. When the
//!   host's tiles are larger (16x16 on NVIDIA), a small compute pass downsamples
//!   each `scale x scale` block of console tiles to one host tile, keeping the
//!   finest rate per axis so no region is shaded coarser than the title asked.
//!
//! Opt-in: `LARP_VRS=1` (or `on` / `true`). Unset, both calls are dropped as before.

use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8_UINT};
use windows::core::Interface;

use crate::host::{Host, HostList};
use crate::resource::HostTexture;

/// The console's screen-space shading-rate image tile size, in pixels.
pub(crate) const CONSOLE_TILE_SIZE: u32 = 8;

/// Whether `LARP_VRS` asks for variable rate shading (read once).
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opted_in(std::env::var_os("LARP_VRS").as_deref());
        tracing::info!(on, "vrs: variable rate shading (LARP_VRS)");
        on
    })
}

/// Whether shading rates are forwarded at all: `LARP_VRS` is on and the host
/// device has Tier 2. When not, the title's calls are dropped and its rate
/// image is never moved into `SHADING_RATE_SOURCE`.
pub(crate) fn active() -> bool {
    enabled() && crate::host::host().is_some_and(|h| h.vrs_caps().tier2())
}

/// `1`, `on` or `true` (trimmed, any case); anything else, or unset, is off.
fn opted_in(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true"))
}

/// Valid `D3D12_SHADING_RATE` bit patterns: `(log2(x) << 2) | log2(y)`.
pub(crate) const SHADING_RATE_1X1: u32 = 0x0;
pub(crate) const SHADING_RATE_1X2: u32 = 0x1;
pub(crate) const SHADING_RATE_2X1: u32 = 0x4;
pub(crate) const SHADING_RATE_2X2: u32 = 0x5;
pub(crate) const SHADING_RATE_2X4: u32 = 0x6;
pub(crate) const SHADING_RATE_4X2: u32 = 0x9;
pub(crate) const SHADING_RATE_4X4: u32 = 0xA;

/// Host device VRS capabilities queried from `D3D12_FEATURE_DATA_D3D12_OPTIONS6`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct VrsCaps {
    /// `D3D12_VARIABLE_SHADING_RATE_TIER` raw value (0 = unsupported, 1 = Tier 1, 2 = Tier 2).
    pub(crate) tier: u32,
    /// `ShadingRateImageTileSize` in pixels (8 on AMD, 16 on NVIDIA, 0 if unsupported).
    pub(crate) tile_size: u32,
    /// `AdditionalShadingRatesSupported` (enables 2x4, 4x2, 4x4).
    pub(crate) additional_rates: bool,
}

impl VrsCaps {
    /// Queries `D3D12_FEATURE_DATA_D3D12_OPTIONS6` from the host device.
    pub(crate) fn query(device: &ID3D12Device) -> Self {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS6::default();
        // SAFETY: `options` is a valid out-struct matching `D3D12_FEATURE_D3D12_OPTIONS6`.
        let ok = unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS6,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
                .is_ok()
        };
        if !ok {
            return Self::default();
        }
        Self {
            tier: options.VariableShadingRateTier.0 as u32,
            tile_size: options.ShadingRateImageTileSize,
            additional_rates: options.AdditionalShadingRatesSupported.as_bool(),
        }
    }

    /// Whether the host supports Tier 2 VRS (`VariableShadingRateTier >= TIER_2`).
    #[inline]
    pub(crate) const fn tier2(self) -> bool {
        self.tier >= D3D12_VARIABLE_SHADING_RATE_TIER_2.0 as u32
    }
}

/// Decodes a console/D3D12 shading rate enum value, clamping 4x axes down to 2x
/// when `additional_rates` is false, and falling back to 1x1 on unknown encodings.
pub(crate) const fn decode_shading_rate(raw: u32, additional_rates: bool) -> D3D12_SHADING_RATE {
    match raw {
        SHADING_RATE_1X1 => D3D12_SHADING_RATE_1X1,
        SHADING_RATE_1X2 => D3D12_SHADING_RATE_1X2,
        SHADING_RATE_2X1 => D3D12_SHADING_RATE_2X1,
        SHADING_RATE_2X2 => D3D12_SHADING_RATE_2X2,
        SHADING_RATE_2X4 => {
            if additional_rates {
                D3D12_SHADING_RATE_2X4
            } else {
                D3D12_SHADING_RATE_2X2
            }
        }
        SHADING_RATE_4X2 => {
            if additional_rates {
                D3D12_SHADING_RATE_4X2
            } else {
                D3D12_SHADING_RATE_2X2
            }
        }
        SHADING_RATE_4X4 => {
            if additional_rates {
                D3D12_SHADING_RATE_4X4
            } else {
                D3D12_SHADING_RATE_2X2
            }
        }
        _ => D3D12_SHADING_RATE_1X1,
    }
}

/// Decodes a single `D3D12_SHADING_RATE_COMBINER` enum value, defaulting unknown
/// values safely to `D3D12_SHADING_RATE_COMBINER_PASSTHROUGH`.
pub(crate) const fn decode_combiner(raw: u32) -> D3D12_SHADING_RATE_COMBINER {
    match raw {
        0 => D3D12_SHADING_RATE_COMBINER_PASSTHROUGH,
        1 => D3D12_SHADING_RATE_COMBINER_OVERRIDE,
        2 => D3D12_SHADING_RATE_COMBINER_MIN,
        3 => D3D12_SHADING_RATE_COMBINER_MAX,
        4 => D3D12_SHADING_RATE_COMBINER_SUM,
        _ => D3D12_SHADING_RATE_COMBINER_PASSTHROUGH,
    }
}

/// Decodes the optional 2-element combiner array for `RSSetShadingRate`.
/// Returns `None` when the host does not support Tier 2 VRS or when `raw` is `None`
/// (which D3D12 treats as `[PASSTHROUGH, PASSTHROUGH]`).
pub(crate) fn decode_combiners(
    raw: Option<[u32; 2]>,
    caps: VrsCaps,
) -> Option<[D3D12_SHADING_RATE_COMBINER; 2]> {
    if !caps.tier2() {
        return None;
    }
    raw.map(|[c0, c1]| [decode_combiner(c0), decode_combiner(c1)])
}

/// Validates that a host texture satisfies the D3D12 Tier 2 screen-space shading-rate
/// image contract (`2D`, `R8_UINT`, 1 mip, 1 slice, 1 sample, unknown layout, no
/// RT/DS/simultaneous/cross-adapter flags).
#[cfg(test)]
pub(crate) fn validate_rate_image_desc(
    desc: &D3D12_RESOURCE_DESC,
) -> Result<(u32, u32), &'static str> {
    validate_rate_image_desc_for(desc, false)
}

/// As [`validate_rate_image_desc`], additionally accepting `DXGI_FORMAT_R8_TYPELESS`
/// when `allow_typeless` is true (e.g. when the host downsamples via an explicit
/// `R8_UINT` SRV into an `R8_UINT` host shading-rate texture).
pub(crate) fn validate_rate_image_desc_for(
    desc: &D3D12_RESOURCE_DESC,
    allow_typeless: bool,
) -> Result<(u32, u32), &'static str> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        return Err("shading rate image is not a 2D texture");
    }
    let fmt_ok = desc.Format == DXGI_FORMAT_R8_UINT
        || (allow_typeless && desc.Format == DXGI_FORMAT_R8_TYPELESS);
    if !fmt_ok {
        return Err("shading rate image format is not R8_UINT");
    }
    if desc.MipLevels != 1 {
        return Err("shading rate image must have a single mip level");
    }
    if desc.DepthOrArraySize != 1 {
        return Err("shading rate image must have array size 1");
    }
    if desc.SampleDesc.Count != 1 {
        return Err("shading rate image cannot be multisampled");
    }
    if desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN {
        return Err("shading rate image must use D3D12_TEXTURE_LAYOUT_UNKNOWN");
    }
    if desc.Width == 0 || desc.Height == 0 || desc.Width > u64::from(u32::MAX) {
        return Err("shading rate image has invalid dimensions");
    }
    let forbidden = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0
        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0
        | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS.0
        | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER.0;
    if desc.Flags.0 & forbidden != 0 {
        return Err("shading rate image has forbidden resource flags");
    }
    Ok((desc.Width as u32, desc.Height))
}

/// Whether the downsample pass may read the image through an SRV: a rate image
/// may legally carry `DENY_SHADER_RESOURCE`, which forbids that.
fn shader_readable(desc: &D3D12_RESOURCE_DESC) -> bool {
    desc.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
}

/// Determines the integer downsample factor from console VRS tiles (8x8) to host
/// VRS tiles (e.g. 16x16 -> factor 2). Returns 1 when a direct 1:1 bind is valid.
pub(crate) const fn tile_downsample_factor(
    console_tile: u32,
    host_tile: u32,
    img_w: u32,
    img_h: u32,
    rt_size: Option<(u32, u32)>,
) -> u32 {
    if console_tile == 0 || host_tile == 0 || host_tile <= console_tile {
        return 1;
    }
    if let Some((rt_w, rt_h)) = rt_size
        && rt_w > 0
        && rt_h > 0
    {
        let host_w = rt_w.div_ceil(host_tile);
        let host_h = rt_h.div_ceil(host_tile);
        if img_w <= host_w.saturating_add(1) && img_h <= host_h.saturating_add(1) {
            return 1;
        }
    }
    if host_tile.is_multiple_of(console_tile) {
        host_tile / console_tile
    } else {
        1
    }
}

/// Conservatively combines a block of console `R8_UINT` shading-rate bytes into
/// one host tile byte by selecting the finest (minimum coarse shift) rate along
/// each axis, clamping to supported rates and guaranteeing a valid D3D12 encoding.
/// Mirrors `DOWNSAMPLE_HLSL` for CPU unit tests.
#[cfg(test)]
pub(crate) fn conservative_combine_rates(rates: &[u8], additional_rates: bool) -> u8 {
    if rates.is_empty() {
        return SHADING_RATE_1X1 as u8;
    }
    let max_shift: u8 = if additional_rates { 2 } else { 1 };
    let mut min_x = max_shift;
    let mut min_y = max_shift;
    for &raw in rates {
        let decoded = decode_shading_rate(u32::from(raw), additional_rates).0 as u8;
        let sx = (decoded >> 2) & 3;
        let sy = decoded & 3;
        if sx < min_x {
            min_x = sx;
        }
        if sy < min_y {
            min_y = sy;
        }
    }
    // 4x1 (sx=2, sy=0) and 1x4 (sx=0, sy=2) are not valid D3D12 shading rates.
    if min_x == 2 && min_y == 0 {
        min_x = 1;
    } else if min_y == 2 && min_x == 0 {
        min_y = 1;
    }
    (min_x << 2) | min_y
}

/// `RSSetShadingRate` onto `list`, when `LARP_VRS` is on and the host has Tier 2.
pub(crate) fn set_shading_rate(list: &HostList, base_rate: u32, combiners: Option<[u32; 2]>) {
    if !enabled() {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    let caps = host.vrs_caps();
    if !caps.tier2() {
        return;
    }
    let Ok(list5) = list.list.cast::<ID3D12GraphicsCommandList5>() else {
        return;
    };
    let rate = decode_shading_rate(base_rate, caps.additional_rates);
    let decoded = decode_combiners(combiners, caps);
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!(
            "VRS RATE {:#x} combiners {:?}",
            rate.0,
            decoded.map(|[a, b]| [a.0, b.0])
        )
    });
    // SAFETY: `list5` is an open direct graphics command list on a Tier 2 VRS device,
    // and `decoded` (when `Some`) is a 2-element array of valid `D3D12_SHADING_RATE_COMBINER`s.
    unsafe {
        list5.RSSetShadingRate(rate, decoded.as_ref().map(|c| c.as_ptr()));
    }
}

/// Binds a rate image [`set_shading_rate_image`] already validated (and, if it
/// had to, downsampled) onto `list` again, for a host list that continues the
/// title's after a cut or a foreign pass (`draw::State::set_again`): no
/// downsample pass, so no descriptor heap switch on the list.
pub(crate) fn rebind_shading_rate_image(list: &HostList, dst: &ID3D12Resource) {
    if !enabled() {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    if !host.vrs_caps().tier2() {
        return;
    }
    let Ok(list5) = list.list.cast::<ID3D12GraphicsCommandList5>() else {
        return;
    };
    list.keep(dst);
    // SAFETY: `dst` is a validated `R8_UINT` host shading-rate image kept alive until list finishes.
    unsafe { list5.RSSetShadingRateImage(Some(dst)) };
}

/// `RSSetShadingRateImage` onto `list`, when `LARP_VRS` is on and the host has
/// Tier 2. When the host's tiles are a multiple of the console's 8x8 (16x16 on
/// NVIDIA), the image is first downsampled on the GPU ([`downsample_rate_image`]).
///
/// Returns whether a downsample pass was recorded (the list's descriptor heap,
/// compute root signature and pipeline are then ours, not the title's), and
/// the resource bound, for [`rebind_shading_rate_image`].
pub(crate) fn set_shading_rate_image(
    list: &HostList,
    image: Option<&Arc<HostTexture>>,
    rt_size: Option<(u32, u32)>,
) -> (bool, Option<ID3D12Resource>) {
    if !enabled() {
        return (false, None);
    }
    let Some(host) = crate::host::host() else {
        return (false, None);
    };
    let caps = host.vrs_caps();
    if !caps.tier2() {
        return (false, None);
    }
    let Ok(list5) = list.list.cast::<ID3D12GraphicsCommandList5>() else {
        return (false, None);
    };
    let Some(tex) = image else {
        #[cfg(feature = "diagnostics")]
        crate::capture::op(std::ptr::from_ref(list) as usize, || {
            "VRS IMAGE null".to_owned()
        });
        // SAFETY: `list5` is an open direct graphics command list on a Tier 2 VRS device.
        unsafe { list5.RSSetShadingRateImage(None) };
        return (false, None);
    };
    // SAFETY: plain query on a live D3D12 resource.
    let desc = unsafe { tex.texture.GetDesc() };
    let allow_typeless =
        caps.tile_size > CONSOLE_TILE_SIZE && caps.tile_size.is_multiple_of(CONSOLE_TILE_SIZE);
    let (img_w, img_h) = match validate_rate_image_desc_for(&desc, allow_typeless) {
        Ok(dims) => dims,
        Err(why) => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    mips = desc.MipLevels,
                    flags = desc.Flags.0,
                    why,
                    "vrs: ignoring incompatible shading rate image (said once)"
                );
            });
            unsafe { list5.RSSetShadingRateImage(None) };
            return (false, None);
        }
    };
    let scale = tile_downsample_factor(CONSOLE_TILE_SIZE, caps.tile_size, img_w, img_h, rt_size);
    if scale == 1 {
        if desc.Format != DXGI_FORMAT_R8_UINT {
            unsafe { list5.RSSetShadingRateImage(None) };
            return (false, None);
        }
        list.keep(&tex.texture);
        #[cfg(feature = "diagnostics")]
        crate::capture::op(std::ptr::from_ref(list) as usize, || {
            format!("VRS IMAGE {img_w}x{img_h} (direct 1:1)")
        });
        // SAFETY: validated `R8_UINT` 2D shading-rate image kept alive until list finishes.
        unsafe { list5.RSSetShadingRateImage(Some(&tex.texture)) };
        return (false, Some(tex.texture.clone()));
    }
    if !shader_readable(&desc) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                width = img_w,
                height = img_h,
                "vrs: a rate image that denies shader reads cannot be downsampled; \
                 unbound instead (said once)"
            );
        });
        // SAFETY: an open direct list on a Tier 2 device.
        unsafe { list5.RSSetShadingRateImage(None) };
        return (false, None);
    }

    match downsample_rate_image(
        host,
        list,
        &list5,
        tex,
        img_w,
        img_h,
        scale,
        caps.additional_rates,
    ) {
        Some(dst) => (true, Some(dst)),
        None => {
            // If downsampling fails (e.g. out of memory), unbind the rate image rather
            // than binding a misaligned 8x8 image to a 16x16 tile rasterizer.
            unsafe { list5.RSSetShadingRateImage(None) };
            (false, None)
        }
    }
}

// ----- GPU Conservative Tile Downsample (8x8 -> 16x16 / 32x32) -----

const DOWNSAMPLE_HLSL: &str = r#"
Texture2D<uint> Src : register(t0);
RWTexture2D<uint> Dst : register(u0);
cbuffer Params : register(b0) {
    uint SrcW;
    uint SrcH;
    uint DstW;
    uint DstH;
    uint Scale;
    uint MaxShift;
};

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= DstW || tid.y >= DstH) return;
    uint minX = MaxShift;
    uint minY = MaxShift;
    uint baseX = tid.x * Scale;
    uint baseY = tid.y * Scale;
    for (uint dy = 0; dy < Scale; ++dy) {
        uint sy = min(baseY + dy, SrcH - 1);
        for (uint dx = 0; dx < Scale; ++dx) {
            uint sx = min(baseX + dx, SrcW - 1);
            uint raw = Src.Load(int3((int)sx, (int)sy, 0));
            uint rx = (raw >> 2) & 3u;
            uint ry = raw & 3u;
            bool valid = (raw == 0u || raw == 1u || raw == 4u || raw == 5u ||
                          raw == 6u || raw == 9u || raw == 10u);
            if (!valid) { rx = 0u; ry = 0u; }
            rx = min(rx, MaxShift);
            ry = min(ry, MaxShift);
            minX = min(minX, rx);
            minY = min(minY, ry);
        }
    }
    if (minX == 2u && minY == 0u) minX = 1u;
    if (minY == 2u && minX == 0u) minY = 1u;
    Dst[tid.xy] = (minX << 2) | minY;
}
"#;

/// SRV/UAV pairs in the downsample pass's descriptor heap, used round-robin:
/// enough that a pair is not rewritten while a list that names it is still
/// in flight (one pair per rate image bound, a few frames deep).
const DOWNSAMPLE_SLOTS: u32 = 1024;

/// Downsampled images kept for reuse, one per source image and size.
const DOWNSAMPLE_TARGETS: usize = 16;

struct DownsamplePass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    inc: u32,
    next: std::sync::atomic::AtomicU32,
    targets: Mutex<Vec<DownsampleTarget>>,
}

struct DownsampleTarget {
    /// The source image's host texture, by address: each source has its own
    /// target, so one source's downsample never overwrites what another
    /// list still has bound.
    source: usize,
    width: u32,
    height: u32,
    texture: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded; mutable `targets` is guarded by a `Mutex`.
unsafe impl Send for DownsamplePass {}
// SAFETY: as above.
unsafe impl Sync for DownsamplePass {}

fn downsample_pass(host: &Host) -> Option<&'static DownsamplePass> {
    static PASS: OnceLock<Option<DownsamplePass>> = OnceLock::new();
    PASS.get_or_init(|| make_downsample_pass(&host.device).ok())
        .as_ref()
}

fn make_downsample_pass(device: &ID3D12Device) -> windows::core::Result<DownsamplePass> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;

    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: valid UTF-8 HLSL source buffer and entry point strings.
    let compiled = unsafe {
        D3DCompile(
            DOWNSAMPLE_HLSL.as_ptr().cast(),
            DOWNSAMPLE_HLSL.len(),
            None,
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(err) = errors {
            let text = unsafe {
                std::slice::from_raw_parts(err.GetBufferPointer().cast::<u8>(), err.GetBufferSize())
            };
            tracing::warn!(
                "vrs: downsample compute shader failed to compile: {}",
                String::from_utf8_lossy(text)
            );
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;

    let ranges = [
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        },
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 1,
        },
    ];
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 6,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob: Option<ID3DBlob> = None;
    let mut sig_err: Option<ID3DBlob> = None;
    // SAFETY: valid root signature descriptor on stack.
    unsafe {
        D3D12SerializeRootSignature(
            &desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut sig_err),
        )?;
    }
    let sig_blob = sig_blob.ok_or_else(windows::core::Error::empty)?;
    let root: ID3D12RootSignature = unsafe {
        let bytes = std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        );
        device.CreateRootSignature(0, bytes)?
    };
    let pso: ID3D12PipelineState = unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?
    };
    let heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: DOWNSAMPLE_SLOTS * 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?
    };
    let inc =
        unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    Ok(DownsamplePass {
        root,
        pso,
        heap,
        inc,
        next: std::sync::atomic::AtomicU32::new(0),
        targets: Mutex::new(Vec::new()),
    })
}

fn target_texture(
    host: &Host,
    pass: &DownsamplePass,
    source: usize,
    width: u32,
    height: u32,
) -> Option<ID3D12Resource> {
    let mut targets = pass.targets.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(found) = targets
        .iter()
        .find(|t| t.source == source && t.width == width && t.height == height)
    {
        return Some(found.texture.clone());
    }
    let device10 = host.device10()?;
    let desc = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8_UINT,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        SamplerFeedbackMipRegion: Default::default(),
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: valid device10 creation in `SHADING_RATE_SOURCE` resting layout.
    let res = unsafe {
        device10.CreateCommittedResource3(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
            None,
            None,
            None,
            &mut texture,
        )
    };
    let texture = res.ok().and(texture)?;
    crate::host::name(&texture, || format!("vrs downsample {width}x{height}"));
    if targets.len() >= DOWNSAMPLE_TARGETS {
        targets.remove(0);
    }
    targets.push(DownsampleTarget {
        source,
        width,
        height,
        texture: texture.clone(),
    });
    Some(texture)
}

/// Builds the batched before/after `D3D12_TEXTURE_BARRIER` arrays for a VRS
/// compute downsample pass:
/// - `dst` transitions `SHADING_RATE_SOURCE -> UNORDERED_ACCESS` with
///   `SyncBefore: PIXEL_SHADING` (never `SYNC_ALL`) and back after `Dispatch`.
/// - `src` is only transitioned if `src_layout` does not already hold
///   `SHADER_RESOURCE`, using `SYNC_COMPUTE_SHADING` on the compute side.
fn build_downsample_barriers(
    src_raw: *mut core::ffi::c_void,
    src_layout: u32,
    dst_raw: *mut core::ffi::c_void,
) -> (Vec<D3D12_TEXTURE_BARRIER>, Vec<D3D12_TEXTURE_BARRIER>) {
    let sub = D3D12_BARRIER_SUBRESOURCE_RANGE {
        IndexOrFirstMipLevel: u32::MAX,
        ..Default::default()
    };
    let mut before = Vec::with_capacity(2);
    let mut after = Vec::with_capacity(2);
    // Layouts a direct list may read as `SHADER_RESOURCE` without a change
    // (COMMON, GENERIC_READ, SHADER_RESOURCE, DIRECT_QUEUE_COMMON /
    // GENERIC_READ / SHADER_RESOURCE).
    let src_already_srv = matches!(src_layout, 0 | 1 | 6 | 18 | 19 | 21);
    if !src_already_srv {
        let is_undef = src_layout == crate::barriers::LAYOUT_UNDEFINED;
        let (orig_sync, orig_access) = if is_undef {
            (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS)
        } else if src_layout == D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE.0 as u32 {
            (
                D3D12_BARRIER_SYNC_PIXEL_SHADING,
                D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
            )
        } else {
            (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON)
        };
        before.push(D3D12_TEXTURE_BARRIER {
            SyncBefore: orig_sync,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: orig_access,
            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            LayoutBefore: D3D12_BARRIER_LAYOUT(src_layout as i32),
            LayoutAfter: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            // SAFETY: caller keeps `src` alive across the barrier call.
            pResource: unsafe { std::mem::transmute_copy(&src_raw) },
            Subresources: sub,
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        });
        after.push(D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: orig_sync,
            AccessBefore: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            AccessAfter: orig_access,
            LayoutBefore: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            LayoutAfter: D3D12_BARRIER_LAYOUT(src_layout as i32),
            // SAFETY: caller keeps `src` alive across the barrier call.
            pResource: unsafe { std::mem::transmute_copy(&src_raw) },
            Subresources: sub,
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        });
    }
    before.push(D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_PIXEL_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
        AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        LayoutBefore: D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
        LayoutAfter: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        // SAFETY: caller keeps `dst` alive across the barrier call.
        pResource: unsafe { std::mem::transmute_copy(&dst_raw) },
        Subresources: sub,
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    });
    after.push(D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_PIXEL_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
        LayoutBefore: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        LayoutAfter: D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
        // SAFETY: caller keeps `dst` alive across the barrier call.
        pResource: unsafe { std::mem::transmute_copy(&dst_raw) },
        Subresources: sub,
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    });
    (before, after)
}

#[allow(clippy::too_many_arguments)]
fn downsample_rate_image(
    host: &Host,
    list: &HostList,
    list5: &ID3D12GraphicsCommandList5,
    src: &Arc<HostTexture>,
    src_w: u32,
    src_h: u32,
    scale: u32,
    additional_rates: bool,
) -> Option<ID3D12Resource> {
    let pass = downsample_pass(host)?;
    let dst_w = src_w.div_ceil(scale);
    let dst_h = src_h.div_ceil(scale);
    let dst = target_texture(host, pass, Arc::as_ptr(src) as usize, dst_w, dst_h)?;
    let src_layout = list
        .layout_now(src)
        .unwrap_or(D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE.0 as u32);
    let pair = pass.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % DOWNSAMPLE_SLOTS;
    record_downsample(
        &host.device,
        &list.list,
        &list.list7,
        pass,
        pair,
        Downsample {
            src: &src.texture,
            src_layout,
            src_size: (src_w, src_h),
            dst: &dst,
            scale,
            additional_rates,
        },
    );
    // SAFETY: an open direct list on a Tier 2 device; `dst` is kept below.
    unsafe { list5.RSSetShadingRateImage(Some(&dst)) };
    list.keep(&src.texture);
    list.keep(&dst);
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("VRS IMAGE {src_w}x{src_h} -> {dst_w}x{dst_h} (conservative {scale}x downsample)")
    });
    Some(dst)
}

/// One downsample: a source rate image in `src_layout` into `dst` (resting in
/// `SHADING_RATE_SOURCE`), `scale x scale` source tiles to one.
struct Downsample<'a> {
    src: &'a ID3D12Resource,
    src_layout: u32,
    src_size: (u32, u32),
    dst: &'a ID3D12Resource,
    scale: u32,
    additional_rates: bool,
}

/// Records `d` onto `list` with the SRV/UAV pair `pair` of the pass's heap:
/// views, barriers before, the dispatch, barriers after. The list is left with
/// the pass's descriptor heap, compute root signature and pipeline set.
fn record_downsample(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    pass: &DownsamplePass,
    pair: u32,
    d: Downsample<'_>,
) {
    let (src_w, src_h) = d.src_size;
    let dst_w = src_w.div_ceil(d.scale);
    let dst_h = src_h.div_ceil(d.scale);
    let base_idx = pair * 2;
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8_UINT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R8_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };
    let (before_barriers, after_barriers) =
        build_downsample_barriers(d.src.as_raw(), d.src_layout, d.dst.as_raw());

    // SAFETY: live device, heap, and textures; descriptor indices lie within `DOWNSAMPLE_SLOTS * 2`.
    unsafe {
        let cpu_start = pass.heap.GetCPUDescriptorHandleForHeapStart();
        let gpu_start = pass.heap.GetGPUDescriptorHandleForHeapStart();
        let srv_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu_start.ptr + (base_idx * pass.inc) as usize,
        };
        let uav_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu_start.ptr + ((base_idx + 1) * pass.inc) as usize,
        };
        let table_gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: gpu_start.ptr + u64::from(base_idx * pass.inc),
        };
        device.CreateShaderResourceView(d.src, Some(&srv_desc), srv_cpu);
        device.CreateUnorderedAccessView(d.dst, None, Some(&uav_desc), uav_cpu);

        let before_group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: before_barriers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: before_barriers.as_ptr(),
            },
        };
        list7.Barrier(&[before_group]);

        let params: [u32; 6] = [
            src_w,
            src_h,
            dst_w,
            dst_h,
            d.scale,
            if d.additional_rates { 2 } else { 1 },
        ];
        list.SetDescriptorHeaps(&[Some(pass.heap.clone())]);
        list.SetComputeRootSignature(&pass.root);
        list.SetPipelineState(&pass.pso);
        list.SetComputeRoot32BitConstants(0, 6, params.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, table_gpu);
        list.Dispatch(dst_w.div_ceil(8), dst_h.div_ceil(8), 1);

        let after_group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: after_barriers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: after_barriers.as_ptr(),
            },
        };
        list7.Barrier(&[after_group]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    fn valid_vrs_desc(width: u64, height: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: width,
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8_UINT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        }
    }

    /// The downsample pass on the real adapter: an 8x8-tile image of every
    /// byte value, through [`record_downsample`] as the host list records it,
    /// read back and compared with [`conservative_combine_rates`]. With the
    /// debug layer present, it must report no error.
    #[test]
    #[ignore = "requires a D3D12 adapter with enhanced barriers"]
    fn downsample_on_hardware_matches_the_cpu_combine() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;

        const W: u32 = 243;
        const H: u32 = 137;
        const PITCH: u32 = 256;
        let (dst_w, dst_h) = (W.div_ceil(2), H.div_ceil(2));

        let mut debug: Option<ID3D12Debug> = None;
        // SAFETY: plain queries; the layer is enabled before the device exists.
        if unsafe { D3D12GetDebugInterface(&mut debug) }.is_ok()
            && let Some(debug) = &debug
        {
            unsafe { debug.EnableDebugLayer() };
        }
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("a device");
        let device = device.expect("a device");
        let device10: ID3D12Device10 = device.cast().expect("ID3D12Device10");
        let messages = device.cast::<ID3D12InfoQueue>().ok();
        let pass = make_downsample_pass(&device).expect("the downsample pass");

        let texture = |w: u32, h: u32, flags, layout| {
            let desc = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8_UINT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: flags,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let mut t: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                device10.CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    layout,
                    None,
                    None,
                    None,
                    &mut t,
                )
            }
            .expect("a texture");
            t.expect("a texture")
        };
        let buffer = |kind, bytes: u64| {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let state = if kind == D3D12_HEAP_TYPE_UPLOAD {
                D3D12_RESOURCE_STATE_GENERIC_READ
            } else {
                D3D12_RESOURCE_STATE_COPY_DEST
            };
            let mut b: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut b,
                )
            }
            .expect("a buffer");
            b.expect("a buffer")
        };

        // Every byte value, so the invalid encodings are covered too.
        let rates: Vec<u8> = (0..W * H)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        let upload = buffer(D3D12_HEAP_TYPE_UPLOAD, u64::from(PITCH * H));
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, u64::from(PITCH * dst_h));
        // SAFETY: the mapped upload buffer holds `PITCH * H` bytes.
        unsafe {
            let mut at = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut at)).expect("map");
            for y in 0..H as usize {
                std::ptr::copy_nonoverlapping(
                    rates[y * W as usize..].as_ptr(),
                    at.cast::<u8>().add(y * PITCH as usize),
                    W as usize,
                );
            }
            upload.Unmap(0, None);
        }
        let src = texture(
            W,
            H,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_BARRIER_LAYOUT_COPY_DEST,
        );
        let dst = texture(
            dst_w,
            dst_h,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
        );

        let footprint = |resource: &ID3D12Resource, w: u32, h: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed for the copy call only.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8_UINT,
                        Width: w,
                        Height: h,
                        Depth: 1,
                        RowPitch: PITCH,
                    },
                },
            },
        };
        let subresource = |resource: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed for the copy call only.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let layout_barrier = |resource: &ID3D12Resource,
                              from,
                              to,
                              sync_before,
                              access_before,
                              sync_after,
                              access_after| {
            D3D12_TEXTURE_BARRIER {
                SyncBefore: sync_before,
                SyncAfter: sync_after,
                AccessBefore: access_before,
                AccessAfter: access_after,
                LayoutBefore: from,
                LayoutAfter: to,
                // SAFETY: borrowed for the barrier call only.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: u32::MAX,
                    ..Default::default()
                },
                Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            }
        };
        let barrier = |list7: &ID3D12GraphicsCommandList7, b: D3D12_TEXTURE_BARRIER| {
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pTextureBarriers: &b,
                },
            };
            // SAFETY: an open list; `b` names live textures.
            unsafe { list7.Barrier(&[group]) };
        };

        // SAFETY: plain creation and recording on live objects.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("a queue");
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("an allocator");
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .expect("a list");
            let list7: ID3D12GraphicsCommandList7 =
                list.cast().expect("ID3D12GraphicsCommandList7");

            list.CopyTextureRegion(&subresource(&src), 0, 0, 0, &footprint(&upload, W, H), None);
            barrier(
                &list7,
                layout_barrier(
                    &src,
                    D3D12_BARRIER_LAYOUT_COPY_DEST,
                    D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    D3D12_BARRIER_SYNC_PIXEL_SHADING,
                    D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
                ),
            );
            record_downsample(
                &device,
                &list,
                &list7,
                &pass,
                0,
                Downsample {
                    src: &src,
                    src_layout: D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE.0 as u32,
                    src_size: (W, H),
                    dst: &dst,
                    scale: 2,
                    additional_rates: true,
                },
            );
            barrier(
                &list7,
                layout_barrier(
                    &dst,
                    D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                    D3D12_BARRIER_SYNC_PIXEL_SHADING,
                    D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                ),
            );
            list.CopyTextureRegion(
                &footprint(&readback, dst_w, dst_h),
                0,
                0,
                0,
                &subresource(&dst),
                None,
            );
            list.Close().expect("close");
            queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
            let fence: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .expect("a fence");
            queue.Signal(&fence, 1).expect("signal");
            fence
                .SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())
                .expect("wait");
        }

        let mut got = vec![0u8; (dst_w * dst_h) as usize];
        // SAFETY: the mapped readback buffer holds `PITCH * dst_h` bytes.
        unsafe {
            let mut at = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut at)).expect("map");
            for y in 0..dst_h as usize {
                std::ptr::copy_nonoverlapping(
                    at.cast::<u8>().add(y * PITCH as usize),
                    got[y * dst_w as usize..].as_mut_ptr(),
                    dst_w as usize,
                );
            }
            readback.Unmap(0, None);
        }
        for y in 0..dst_h {
            for x in 0..dst_w {
                let block: Vec<u8> = [(0, 0), (1, 0), (0, 1), (1, 1)]
                    .iter()
                    .map(|(dx, dy)| {
                        let sx = (x * 2 + dx).min(W - 1);
                        let sy = (y * 2 + dy).min(H - 1);
                        rates[(sy * W + sx) as usize]
                    })
                    .collect();
                let want = conservative_combine_rates(&block, true);
                assert_eq!(
                    got[(y * dst_w + x) as usize],
                    want,
                    "tile ({x}, {y}) of {block:?}"
                );
            }
        }
        if let Some(queue) = messages {
            // SAFETY: plain reads of the debug layer's stored messages.
            unsafe {
                for i in 0..queue.GetNumStoredMessages() {
                    let mut size = 0;
                    queue.GetMessage(i, None, &mut size).expect("message size");
                    let mut bytes = vec![0u64; size.div_ceil(8)];
                    let message = bytes.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    queue
                        .GetMessage(i, Some(message), &mut size)
                        .expect("message");
                    let m = &*message;
                    let text = String::from_utf8_lossy(std::slice::from_raw_parts(
                        m.pDescription,
                        m.DescriptionByteLength,
                    ));
                    assert!(
                        m.Severity.0 > D3D12_MESSAGE_SEVERITY_ERROR.0,
                        "debug layer: {text}"
                    );
                }
            }
        }
    }

    #[test]
    fn opt_in_values() {
        use std::ffi::OsStr;
        for on in ["1", "on", "ON", "true", " 1 "] {
            assert!(opted_in(Some(OsStr::new(on))), "{on:?}");
        }
        for off in ["0", "off", "", "yes", "2"] {
            assert!(!opted_in(Some(OsStr::new(off))), "{off:?}");
        }
        assert!(!opted_in(None));
    }

    #[test]
    fn shading_rate_decode_and_clamp() {
        assert_eq!(
            decode_shading_rate(SHADING_RATE_1X1, false),
            D3D12_SHADING_RATE_1X1
        );
        assert_eq!(
            decode_shading_rate(SHADING_RATE_1X2, false),
            D3D12_SHADING_RATE_1X2
        );
        assert_eq!(
            decode_shading_rate(SHADING_RATE_2X1, false),
            D3D12_SHADING_RATE_2X1
        );
        assert_eq!(
            decode_shading_rate(SHADING_RATE_2X2, false),
            D3D12_SHADING_RATE_2X2
        );
        // Additional 4x rates preserved when supported, clamped to 2x2 otherwise.
        assert_eq!(
            decode_shading_rate(SHADING_RATE_2X4, true),
            D3D12_SHADING_RATE_2X4
        );
        assert_eq!(
            decode_shading_rate(SHADING_RATE_4X2, true),
            D3D12_SHADING_RATE_4X2
        );
        assert_eq!(
            decode_shading_rate(SHADING_RATE_4X4, true),
            D3D12_SHADING_RATE_4X4
        );
        assert_eq!(
            decode_shading_rate(SHADING_RATE_2X4, false),
            D3D12_SHADING_RATE_2X2
        );
        assert_eq!(
            decode_shading_rate(SHADING_RATE_4X2, false),
            D3D12_SHADING_RATE_2X2
        );
        assert_eq!(
            decode_shading_rate(SHADING_RATE_4X4, false),
            D3D12_SHADING_RATE_2X2
        );
        // Invalid/reserved bit patterns fall back safely to 1x1.
        for bogus in [0x2, 0x3, 0x7, 0x8, 0xB, 0xFF, u32::MAX] {
            assert_eq!(decode_shading_rate(bogus, true), D3D12_SHADING_RATE_1X1);
        }
    }

    #[test]
    fn combiner_decode_and_tier_gate() {
        let tier2 = VrsCaps {
            tier: 2,
            tile_size: 16,
            additional_rates: true,
        };
        let tier1 = VrsCaps {
            tier: 1,
            tile_size: 0,
            additional_rates: false,
        };
        assert!(tier2.tier2());
        assert!(!tier1.tier2());

        assert_eq!(
            decode_combiners(Some([1, 3]), tier2),
            Some([
                D3D12_SHADING_RATE_COMBINER_OVERRIDE,
                D3D12_SHADING_RATE_COMBINER_MAX
            ])
        );
        assert_eq!(
            decode_combiners(Some([2, 4]), tier2),
            Some([
                D3D12_SHADING_RATE_COMBINER_MIN,
                D3D12_SHADING_RATE_COMBINER_SUM
            ])
        );
        // Unknown combiner values clamp to PASSTHROUGH.
        assert_eq!(
            decode_combiners(Some([99, 0]), tier2),
            Some([
                D3D12_SHADING_RATE_COMBINER_PASSTHROUGH,
                D3D12_SHADING_RATE_COMBINER_PASSTHROUGH
            ])
        );
        // Null combiners stay None; Tier 1 always drops combiners.
        assert_eq!(decode_combiners(None, tier2), None);
        assert_eq!(decode_combiners(Some([1, 3]), tier1), None);
    }

    #[test]
    fn rate_image_desc_validation() {
        assert_eq!(
            validate_rate_image_desc(&valid_vrs_desc(240, 135)),
            Ok((240, 135))
        );

        let mut bad_fmt = valid_vrs_desc(240, 135);
        bad_fmt.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        assert!(validate_rate_image_desc(&bad_fmt).is_err());

        let mut bad_mips = valid_vrs_desc(240, 135);
        bad_mips.MipLevels = 2;
        assert!(validate_rate_image_desc(&bad_mips).is_err());

        let mut bad_rt = valid_vrs_desc(240, 135);
        bad_rt.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        assert!(validate_rate_image_desc(&bad_rt).is_err());

        let mut bad_sim = valid_vrs_desc(240, 135);
        bad_sim.Flags = D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
        assert!(validate_rate_image_desc(&bad_sim).is_err());
    }

    #[test]
    fn tile_downsample_factor_matches_amd_and_nvidia() {
        // 8x8 host tiles: bound as they are.
        assert_eq!(
            tile_downsample_factor(8, 8, 240, 135, Some((1920, 1080))),
            1
        );
        // 16x16 host tiles, an 8x8-tile image for 1080p (240x135): 2x.
        assert_eq!(
            tile_downsample_factor(8, 16, 240, 135, Some((1920, 1080))),
            2
        );
        // 16x16 host tiles, an image already sized for them (120x68 for 1080p): 1:1.
        assert_eq!(
            tile_downsample_factor(8, 16, 120, 68, Some((1920, 1080))),
            1
        );
        // Unknown target size on 16x16 host tiles: the 2x tile ratio.
        assert_eq!(tile_downsample_factor(8, 16, 240, 135, None), 2);
    }

    #[test]
    fn conservative_tile_combine_preserves_finest_detail_and_validity() {
        // Any 1x1 sub-tile forces 1x1 to avoid blurring fine edges.
        assert_eq!(
            conservative_combine_rates(
                &[
                    SHADING_RATE_2X2 as u8,
                    SHADING_RATE_1X1 as u8,
                    SHADING_RATE_4X4 as u8,
                    SHADING_RATE_2X2 as u8
                ],
                true
            ),
            SHADING_RATE_1X1 as u8
        );
        // 2x1 and 1x2 combine conservatively to 1x1 (min_x=0, min_y=0).
        assert_eq!(
            conservative_combine_rates(&[SHADING_RATE_2X1 as u8, SHADING_RATE_1X2 as u8], true),
            SHADING_RATE_1X1 as u8
        );
        // 4x2 and 2x4 combine to 2x2 (min_x=1, min_y=1).
        assert_eq!(
            conservative_combine_rates(&[SHADING_RATE_4X2 as u8, SHADING_RATE_2X4 as u8], true),
            SHADING_RATE_2X2 as u8
        );
        // Uniform 4x4 stays 4x4 when additional_rates=true, clamps to 2x2 when false.
        assert_eq!(
            conservative_combine_rates(&[SHADING_RATE_4X4 as u8; 4], true),
            SHADING_RATE_4X4 as u8
        );
        assert_eq!(
            conservative_combine_rates(&[SHADING_RATE_4X4 as u8; 4], false),
            SHADING_RATE_2X2 as u8
        );
        // Uniform 2x1 stays 2x1.
        assert_eq!(
            conservative_combine_rates(&[SHADING_RATE_2X1 as u8; 4], true),
            SHADING_RATE_2X1 as u8
        );
    }

    #[test]
    fn deny_shader_resource_is_valid_but_not_downsampled() {
        let mut desc = valid_vrs_desc(240, 135);
        assert!(shader_readable(&desc));
        desc.Flags = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
        assert_eq!(validate_rate_image_desc(&desc), Ok((240, 135)));
        assert!(!shader_readable(&desc));
    }

    #[test]
    fn typeless_r8_accepted_for_downsample_only() {
        let mut desc = valid_vrs_desc(240, 135);
        desc.Format = DXGI_FORMAT_R8_TYPELESS;
        assert!(validate_rate_image_desc(&desc).is_err());
        assert_eq!(validate_rate_image_desc_for(&desc, true), Ok((240, 135)));
    }

    #[test]
    fn downsample_barriers_are_batched_and_avoid_sync_all() {
        let src_ptr = 0x1000usize as *mut core::ffi::c_void;
        let dst_ptr = 0x2000usize as *mut core::ffi::c_void;
        // Source in SHADING_RATE_SOURCE (11): 2 batched barriers before, 2 after, no SYNC_ALL.
        let (before, after) = build_downsample_barriers(
            src_ptr,
            D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE.0 as u32,
            dst_ptr,
        );
        assert_eq!(before.len(), 2);
        assert_eq!(after.len(), 2);
        assert_eq!(before[0].SyncBefore, D3D12_BARRIER_SYNC_PIXEL_SHADING);
        assert_eq!(before[0].SyncAfter, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(before[1].SyncBefore, D3D12_BARRIER_SYNC_PIXEL_SHADING);
        assert_eq!(before[1].SyncAfter, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(after[0].SyncBefore, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(after[1].SyncAfter, D3D12_BARRIER_SYNC_PIXEL_SHADING);

        // Source already in SHADER_RESOURCE: only the target's barriers.
        let (before2, after2) = build_downsample_barriers(
            src_ptr,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32,
            dst_ptr,
        );
        assert_eq!(before2.len(), 1);
        assert_eq!(after2.len(), 1);
        assert_eq!(before2[0].SyncBefore, D3D12_BARRIER_SYNC_PIXEL_SHADING);
    }
}
