// b1317a69b11072be, compute: 256-bucket 8-bit MSB radix histogram + exclusive prefix sum + scatter.
//
// Console program contract (from the 123-instruction RDNA2 SP3 listing, wave=32, [256, 1, 1]):
//   - Element indexing (0x1c, 0x58, 0x64, 0xa4): computes `v11 = (group << 8) + tid` where `group =
//     SV_GroupID.x + ud[2].z` (base group), i.e. `SV_DispatchThreadID.x`. `count = bufCount[ud[1].z]`
//     (table 0 +0x40). Each thread strides by +256 across `[v11, count)`.
//   - Intrinsic single-group (`group == 0`) contract in the original console SP3:
//       * 0x30 / 0x44: clears LDS at byte offset `v11 << 2` (only clears `hist[0..255]` when `group == 0`).
//       * 0xbc: accumulates histogram strictly into group-local LDS (`ds_add_u32`, zero global atomics).
//       * 0xdc / 0xe4 / 0x158: reads `LDS[v11 << 2]` and stores wave totals at `LDS[1028 + ((v11 >> 5) << 2)]`.
//       * 0x170..0x1c0: gates the entire 8-wave prefix scan (starting at 0) on `v11 == 0`, which is
//         only ever true in `group == 0 && tid == 0` (any `group > 0` skips the prefix scan completely).
//       * 0x1e4 / 0x1e8 / 0x250 / 0x264: writes bucket base offsets to `LDS[1280 + (v11 << 2)]` and
//         scatters directly to `bufOut[ds_add_rtn_u32(LDS[1280 + key*4], 1)]` with zero global/group offset.
//     Thus `group == 0` is an intrinsic precondition of the original shader itself (`SV_GroupID.x` and
//     `ud[2].z` appear in the root interface only because the console source used `SV_DispatchThreadID.x`).
//     This replacement explicitly enforces `if (group != 0u) return;` uniformly before any LDS or
//     buffer writes so hypothetical multi-group dispatches can never scatter into overlapping `bufOut`.
//   - Non-aliasing & synchronization contract: `bufIn` (table 0 +0x00, typed SRV `Buffer<float4>`)
//     and `bufOut` (table 0 +0x20, typed UAV `RWBuffer<float4>`) are distinct non-aliasing views.
//     All reads from `bufIn` and `bufCount` are read-only, and every store to `bufOut` occurs
//     strictly after the final LDS barrier (0x1f4 -> 0x264). Thus the console's 5 `s_barrier`
//     instructions order thread-group shared memory (TGSM) alone.
//
// Improvements over the translated DXIL:
//   1. Replaces the translator's 5 conservative device-scoped barriers
//      (`AllMemoryBarrierWithGroupSync`, DXIL barrier mode=11) with 4 TGSM-only
//      `GroupMemoryBarrierWithGroupSync` barriers (mode=9).
//   2. Hoists `bufIn` and `bufOut` descriptor-heap handles once outside both histogram and scatter
//      loops (the translation reloaded table_lists + createHandleFromHeap 3x per element).
//   3. Replaces the console's wave-32 DPP/permlanex16 scan + serial 7-iteration thread-0 sum with
//      a 100% wave-size-independent 16x16 two-level TGSM exclusive prefix sum (zero `Wave*` ops,
//      zero `SV_GroupIndex` wave-mapping assumptions) and removes the artificial 4096 loop cap.
//   4. Uniform early return when `group != 0u` or `count == 0u` (0 barriers, 0 TGSM traffic, and
//      no overlapping writes from any non-zero workgroup).
//   5. Preserves `MAX_ELEMENT` (134,217,727) clamping and uses `view_heap_layout.hlsli` (NULL_SLOT)
//      for 1M and 2M descriptor-heap builds.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3]; // ud[1].y = table 0 (dw5), ud[1].z = count_idx (dw6), ud[2].z = base_group (dw10)
};

ByteAddressBuffer table_lists : register(t252, space1);

static const uint MAX_ELEMENT = 134217727u;

groupshared uint hist[256];
groupshared uint block_sum[16];

uint table_slot(uint table_base, uint byte_off)
{
    return min(table_lists.Load(((table_base + byte_off) >> 5u) << 2u), NULL_SLOT);
}

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint table0    = ud[1].y;
    uint count_idx = ud[1].z;
    uint group     = gid.x + ud[2].z;

    // Enforce single-group (`group == 0`) ownership uniformly before any LDS
    // or UAV traffic while keeping `ud[2].z` (`Other(260)` base_group) live.
    if (group != 0u)
        return;

    // Hoist count load; uniform early-exit if there are no elements to sort.
    RWBuffer<float4> bufCount = ResourceDescriptorHeap[table_slot(table0, 64u)];
    uint count = asuint(bufCount[min(count_idx, MAX_ELEMENT)].x);
    if (count == 0u)
        return;

    // Hoist input & output buffer handles once outside both inner loops.
    Buffer<float4>   bufIn  = ResourceDescriptorHeap[table_slot(table0, 0u)];
    RWBuffer<float4> bufOut = ResourceDescriptorHeap[table_slot(table0, 32u)];

    // Step 1: Clear 256-bucket TGSM histogram.
    hist[tid] = 0u;
    GroupMemoryBarrierWithGroupSync(); // Barrier #1 (TGSM)

    // Step 2: Build 8-bit MSB histogram across strided elements (`group == 0`, so `idx0 == tid`).
    for (uint i = tid; i < count; i += 256u)
    {
        uint val = asuint(bufIn[min(i, MAX_ELEMENT)].x);
        InterlockedAdd(hist[val >> 24u], 1u);
    }
    GroupMemoryBarrierWithGroupSync(); // Barrier #2 (TGSM)

    // Step 3: Wave-independent 16x16 two-level TGSM exclusive prefix sum.
    if (tid < 16u)
    {
        uint base = tid << 4u;
        uint sum  = 0u;
        [unroll]
        for (uint j = 0u; j < 16u; ++j)
        {
            uint c = hist[base + j];
            hist[base + j] = sum;
            sum += c;
        }
        block_sum[tid] = sum;
    }
    GroupMemoryBarrierWithGroupSync(); // Barrier #3 (TGSM)

    uint blk = tid >> 4u;
    uint blk_prefix = 0u;
    [loop]
    for (uint b = 0u; b < blk; ++b)
        blk_prefix += block_sum[b];
    hist[tid] += blk_prefix;
    GroupMemoryBarrierWithGroupSync(); // Barrier #4 (TGSM)

    // Step 4: Scatter elements into sorted 8-bit MSB buckets.
    for (uint i = tid; i < count; i += 256u)
    {
        float vf = bufIn[min(i, MAX_ELEMENT)].x;
        uint key = asuint(vf) >> 24u;
        uint pos;
        InterlockedAdd(hist[key], 1u, pos);
        bufOut[min(pos, MAX_ELEMENT)] = float4(vf, vf, vf, vf);
    }
}
