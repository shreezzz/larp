// b8f3f7979d6bbc50, compute: CS_WriteRasterClassificationResults_71bbdf9d_Wrapped.
// Sorts up to 1024 screen 16x16 tiles per thread group into 18 reachable classification lists
// (subset of classes 0..24) and scatters packed tile descriptors into table 0 +0x780.
//
// Improvements over the existing replacement:
//   1. Wave-size portable across Wave8 / Wave16 / Wave32 / Wave64 / Wave128:
//      - Removes `[WaveSize(32)]` and hardcoded 32-lane arithmetic; queries `WaveGetLaneCount()`
//        dynamically (`nwaves = min(1024u / wsize, 128u)`, `xch[18][129]` supports all D3D12
//        hardware wave sizes >= 8 including Intel SIMD8 with +1 stride padding against 32/64/128-way
//        LDS bank conflicts).
//      - Preserves vendor-safe wave numbering via `InterlockedAdd(wave_ctr, 1u, wave_idx)` so no
//        assumption is made about `SV_GroupIndex` <-> wave-lane mapping.
//   2. Removes `uint64_t` reciprocal division (eliminates the optional `Int64ShaderOps` DXIL
//      capability requirement) in favor of exact 32-bit unsigned division guarded by `width != 0u`.
//   3. Fuses the console-wave merge (`writer` pass) and 16-wave prefix sum into a single
//      per-host-wave exclusive prefix sum directly over `xch[18][129]`:
//      - Cuts GroupMemoryBarrierWithGroupSync count from 4 to 3.
//      - Eliminates `lds[929]` (0 800-dword clear, 0 `writer` pass; TGSM = 9,292 B, well within
//        the 32 KB D3D12 limit while remaining safe down to Wave8).
//   4. Exploits exact class reachability: each active thread produces at most 2 disjoint classes:
//      c0 in {0..6, 9..15} (14 classes) and optional c1 in {18..21} (4 classes); classes
//      {7, 8, 16, 17, 22, 23, 24} are statically unreachable.
//      - Replaces `uint below[25]` with 2 scalar ranks `below0` / `below1`.
//      - Counts only the 18 reachable classes (-28% wave ballot/prefix work).
//   5. Guards per-class base loading with `class_total != 0u` (fixes the `live0 == false` edge
//      case where a non-live thread 0 skipped prefix sums while later threads scattered, and
//      skips global `bv`/`fv` loads for empty classes) and hoists `first_c + group_base` once
//      per non-empty class instead of per active thread.
//   6. Uses `view_heap_layout.hlsli` for 1M and 2M descriptor-heap builds.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2]; // ud[1].x = table 0 (dw4), ud[1].y = table 1 (dw5), ud[1].z = Other(260)
};

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint MAX_BYTE     = 2147483584u;
static const uint MAX_ELEMENT  = 134217727u;
static const uint MAX_BIAS_IDX = 2097151u;

// 18 reachable classes x up to 128 host waves (Wave8/16/32/64/128 -> nwaves = 128/64/32/16/8).
// Stride 129 avoids 32/64/128-way LDS bank conflicts (18 * 129 * 4 = 9,288 B + 4 B counter).
groupshared uint wave_ctr;
groupshared uint xch[18][129];

uint list_word(uint table, uint b)
{
    return table_lists.Load(((table + b) >> 5u) << 2u);
}

uint view_shift(uint e)
{
    return view_shifts.Load(min(e, MAX_BIAS_IDX) << 2u);
}

[numthreads(1024, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint gidx : SV_GroupIndex)
{
    uint4 u = ud[1u];
    uint table0 = u.x;
    uint table1 = u.y;
    uint group  = group_id.x + u.z;

    // Vendor-safe dynamic host-wave numbering (zero assumption on SV_GroupIndex wave layout
    // or fixed wave width; supports Wave8/16/32/64/128).
    if (gidx == 0u)
        wave_ctr = 0u;
    GroupMemoryBarrierWithGroupSync(); // Barrier #1

    uint lane   = WaveGetLaneIndex();
    uint wsize  = WaveGetLaneCount();
    uint nwaves = min(1024u / wsize, 128u);
    uint wave_idx = 0u;
    if (WaveIsFirstLane())
        InterlockedAdd(wave_ctr, 1u, wave_idx);
    uint host_wave = min(WaveReadLaneFirst(wave_idx), 127u); // 0 .. nwaves - 1
    uint t         = (host_wave * wsize + lane) & 1023u;
    uint gid       = (group << 10u) + t;

    // Table 1 +0x60 (CBV): k.x = flags, k.y = count, k.z = width
    uint ce = list_word(table1, 96u);
    bool ce_heap = (ce >> 31u) != 0u;
    ByteAddressBuffer cv = ResourceDescriptorHeap[ce_heap ? HEAP_VIEW_SLOT : min(ce, NULL_SLOT)];
    uint4 k = cv.Load4(min(ce_heap ? (ce << 4u) : 0u, MAX_BYTE));
    uint count = k.y;
    uint width = k.z;

    RWBuffer<float4> words = ResourceDescriptorHeap[min(list_word(table0, 1920u), NULL_SLOT)];

    // Exact 32-bit tile coordinates (avoids uint64_t / Int64ShaderOps requirement).
    uint x = 0u, y = 0u;
    if (width != 0u)
    {
        y = gid / width;
        x = gid - y * width;
    }

    // Table 1 +0x0: screen tile edge bounds (+68, +72)
    uint se = list_word(table1, 0u);
    uint ss = view_shift(se);
    ByteAddressBuffer sv = ResourceDescriptorHeap[min(se, NULL_SLOT)];
    float2 edge = asfloat(sv.Load2(68u + ss));

    bool live = (width != 0u) && (edge.x > float(x << 4u)) && (edge.y > float(y << 4u)) && (gid < count);
    uint word = 0u;
    if (live)
        word = asuint(words[min((count << 1u) + gid, MAX_ELEMENT)].x);

    // Classify into compact indices k0 in 0..13 (classes 0..6, 9..15) and optional k1 in 14..17 (18..21).
    // Inactive threads hold sentinel 255u so wave ballot/prefix ops stay in straight-line uniform CFG
    // (avoids HLSL 2021 short-circuit `&&` splitting WavePrefixCountBits across divergent branches).
    bool has_c0 = live && ((word & 1u) != 0u);
    uint k0 = 255u;
    uint k1 = 255u;
    if (has_c0)
    {
        bool b10 = ((word >> 10u) & 1u) != 0u;
        bool b11 = ((word >> 11u) & 1u) != 0u;
        bool b13 = ((word >> 13u) & 1u) != 0u;
        bool a   = ((word & 0x200u) == 0u) && (((word & 16u) | ((k.x >> 8u) & 1u)) != 0u);
        uint c0;
        if ((word & 2u) == 0u)
        {
            c0 = b11 ? (b10 ? 15u : (a ? 12u : 10u)) : (b10 ? 6u : (a ? 3u : 1u));
        }
        else
        {
            c0 = b11 ? (a ? (b10 ? 14u : 11u) : (b10 ? 13u : 9u)) : (a ? (b10 ? 5u : 2u) : (b10 ? 4u : 0u));
        }
        k0 = (c0 >= 9u) ? (c0 - 2u) : c0;

        if ((word & 0x2004u) != 0u)
            k1 = 14u + ((word >> 6u) & 1u) + (b13 ? 2u : 0u);
    }

    // Per-wave counts & within-wave exclusive rank for the 18 reachable classes.
    uint below0 = 0u;
    uint below1 = 0u;
    bool first_lane = WaveIsFirstLane();

    [unroll]
    for (uint ki = 0u; ki < 14u; ++ki)
    {
        bool in_k = (k0 == ki);
        uint pre  = WavePrefixCountBits(in_k);
        if (in_k) below0 = pre;
        uint cnt  = WaveActiveCountBits(in_k);
        if (first_lane)
            xch[ki][host_wave] = cnt;
    }

    [unroll]
    for (uint ki = 14u; ki < 18u; ++ki)
    {
        bool in_k = (k1 == ki);
        uint pre  = WavePrefixCountBits(in_k);
        if (in_k) below1 = pre;
        uint cnt  = WaveActiveCountBits(in_k);
        if (first_lane)
            xch[ki][host_wave] = cnt;
    }

    GroupMemoryBarrierWithGroupSync(); // Barrier #2

    // 18 parallel threads compute dynamic nwaves exclusive prefix sums and preload
    // first_c + group_base once per non-empty class.
    if (t < 18u)
    {
        uint ki = t;
        uint class_total = 0u;
        [loop]
        for (uint hw = 0u; hw < nwaves; ++hw)
            class_total += xch[ki][hw];

        if (class_total != 0u)
        {
            uint c = (ki < 7u) ? ki : ((ki < 14u) ? (ki + 2u) : (ki + 4u));

            uint be = list_word(table1, 64u);
            uint bs = view_shift(be);
            RWByteAddressBuffer bv = ResourceDescriptorHeap[min(be, NULL_SLOT)];
            uint off   = group * 100u + (c << 2u);
            uint off_s = off + bs;
            uint group_base = bv.Load(min(off_s < bs ? off : off_s, MAX_BYTE));

            uint fe = list_word(table1, 32u);
            uint fs = view_shift(fe);
            RWByteAddressBuffer fv = ResourceDescriptorHeap[min(fe, NULL_SLOT)];
            uint first_c = fv.Load((c << 3u) + fs);

            uint sum = first_c + group_base;
            [loop]
            for (uint hw = 0u; hw < nwaves; ++hw)
            {
                uint n = xch[ki][hw];
                xch[ki][hw] = sum;
                sum += n;
            }
        }
    }

    GroupMemoryBarrierWithGroupSync(); // Barrier #3

    // Direct O(1) scatter (1 or 2 stores per active thread).
    if (has_c0)
    {
        uint value = (y << 8u) | x | (word << 16u);
        float4 vf  = asfloat(uint4(value, value, value, value));
        words[min(xch[k0][host_wave] + below0, MAX_ELEMENT)] = vf;
        if (k1 != 255u)
            words[min(xch[k1][host_wave] + below1, MAX_ELEMENT)] = vf;
    }
}
