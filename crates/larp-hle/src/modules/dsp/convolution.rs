//! Partitioned overlap-save frequency-domain convolution for mono 1024-sample
//! `chad.dll` reverb streams.

use super::fft::{
    CFFT_HALF, CFFT_LOG2, CFFT_SIZE, FFT_SIZE, FftPlan, HALF_BINS, IFFT_SCALE, Spectrum,
    bit_reverse_swap, c2r_pack, fft_plan, fft1024, pack_zero_padded_input, r2c_unpack,
};
use super::{BLOCK_SIZE, CONVOLUTION, StreamDesc};

const IR_SENTINEL: u32 = 0xFFFF_ACE1;

const _: () = assert!(HALF_BINS.is_multiple_of(16) && align_of::<Spectrum>() >= 32);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

fn convolve_partitions_scalar(
    dst: &mut Spectrum,
    ring: &[Spectrum],
    ir: &[Spectrum],
    head: usize,
) {
    let n = ir.len();
    let x0 = &ring[head];
    let h0 = &ir[0];
    for b in 0..HALF_BINS {
        dst.re[b] = x0.re[b] * h0.re[b] - x0.im[b] * h0.im[b];
        dst.im[b] = x0.re[b] * h0.im[b] + x0.im[b] * h0.re[b];
    }
    for k in 1..n {
        let x_part = &ring[ring_slot(head, n, k)];
        let ir_part = &ir[k];
        for b in 0..HALF_BINS {
            dst.re[b] += x_part.re[b] * ir_part.re[b] - x_part.im[b] * ir_part.im[b];
            dst.im[b] += x_part.re[b] * ir_part.im[b] + x_part.im[b] * ir_part.re[b];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convolve_init_1_avx2_fma(dst: &mut Spectrum, x0: &Spectrum, h0: &Spectrum) {
    use std::arch::x86_64::*;
    let mut b = 0usize;
    while b < HALF_BINS {
        // SAFETY: `Spectrum` is 32-byte aligned, `HALF_BINS` is a multiple of 16, and `b + 16 <= HALF_BINS`.
        unsafe {
            let xr0 = _mm256_load_ps(x0.re.as_ptr().add(b));
            let xi0 = _mm256_load_ps(x0.im.as_ptr().add(b));
            let hr0 = _mm256_load_ps(h0.re.as_ptr().add(b));
            let hi0 = _mm256_load_ps(h0.im.as_ptr().add(b));
            let acc_r0 = _mm256_fmsub_ps(xr0, hr0, _mm256_mul_ps(xi0, hi0));
            let acc_i0 = _mm256_fmadd_ps(xr0, hi0, _mm256_mul_ps(xi0, hr0));

            let xr1 = _mm256_load_ps(x0.re.as_ptr().add(b + 8));
            let xi1 = _mm256_load_ps(x0.im.as_ptr().add(b + 8));
            let hr1 = _mm256_load_ps(h0.re.as_ptr().add(b + 8));
            let hi1 = _mm256_load_ps(h0.im.as_ptr().add(b + 8));
            let acc_r1 = _mm256_fmsub_ps(xr1, hr1, _mm256_mul_ps(xi1, hi1));
            let acc_i1 = _mm256_fmadd_ps(xr1, hi1, _mm256_mul_ps(xi1, hr1));

            _mm256_store_ps(dst.re.as_mut_ptr().add(b), acc_r0);
            _mm256_store_ps(dst.im.as_mut_ptr().add(b), acc_i0);
            _mm256_store_ps(dst.re.as_mut_ptr().add(b + 8), acc_r1);
            _mm256_store_ps(dst.im.as_mut_ptr().add(b + 8), acc_i1);
        }
        b += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convolve_init_2_avx2_fma(
    dst: &mut Spectrum,
    x0: &Spectrum,
    h0: &Spectrum,
    x1: &Spectrum,
    h1: &Spectrum,
) {
    use std::arch::x86_64::*;
    let mut b = 0usize;
    while b < HALF_BINS {
        // SAFETY: `Spectrum` is 32-byte aligned, `HALF_BINS` is a multiple of 16, and `b + 16 <= HALF_BINS`.
        unsafe {
            let xr0 = _mm256_load_ps(x0.re.as_ptr().add(b));
            let xi0 = _mm256_load_ps(x0.im.as_ptr().add(b));
            let hr0 = _mm256_load_ps(h0.re.as_ptr().add(b));
            let hi0 = _mm256_load_ps(h0.im.as_ptr().add(b));
            let mut acc_r0 = _mm256_fmsub_ps(xr0, hr0, _mm256_mul_ps(xi0, hi0));
            let mut acc_i0 = _mm256_fmadd_ps(xr0, hi0, _mm256_mul_ps(xi0, hr0));

            let xr1 = _mm256_load_ps(x0.re.as_ptr().add(b + 8));
            let xi1 = _mm256_load_ps(x0.im.as_ptr().add(b + 8));
            let hr1 = _mm256_load_ps(h0.re.as_ptr().add(b + 8));
            let hi1 = _mm256_load_ps(h0.im.as_ptr().add(b + 8));
            let mut acc_r1 = _mm256_fmsub_ps(xr1, hr1, _mm256_mul_ps(xi1, hi1));
            let mut acc_i1 = _mm256_fmadd_ps(xr1, hi1, _mm256_mul_ps(xi1, hr1));

            let yr0 = _mm256_load_ps(x1.re.as_ptr().add(b));
            let yi0 = _mm256_load_ps(x1.im.as_ptr().add(b));
            let kr0 = _mm256_load_ps(h1.re.as_ptr().add(b));
            let ki0 = _mm256_load_ps(h1.im.as_ptr().add(b));
            acc_r0 = _mm256_fmadd_ps(yr0, kr0, acc_r0);
            acc_r0 = _mm256_fnmadd_ps(yi0, ki0, acc_r0);
            acc_i0 = _mm256_fmadd_ps(yr0, ki0, acc_i0);
            acc_i0 = _mm256_fmadd_ps(yi0, kr0, acc_i0);

            let yr1 = _mm256_load_ps(x1.re.as_ptr().add(b + 8));
            let yi1 = _mm256_load_ps(x1.im.as_ptr().add(b + 8));
            let kr1 = _mm256_load_ps(h1.re.as_ptr().add(b + 8));
            let ki1 = _mm256_load_ps(h1.im.as_ptr().add(b + 8));
            acc_r1 = _mm256_fmadd_ps(yr1, kr1, acc_r1);
            acc_r1 = _mm256_fnmadd_ps(yi1, ki1, acc_r1);
            acc_i1 = _mm256_fmadd_ps(yr1, ki1, acc_i1);
            acc_i1 = _mm256_fmadd_ps(yi1, kr1, acc_i1);

            _mm256_store_ps(dst.re.as_mut_ptr().add(b), acc_r0);
            _mm256_store_ps(dst.im.as_mut_ptr().add(b), acc_i0);
            _mm256_store_ps(dst.re.as_mut_ptr().add(b + 8), acc_r1);
            _mm256_store_ps(dst.im.as_mut_ptr().add(b + 8), acc_i1);
        }
        b += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convolve_acc_1_avx2_fma(dst: &mut Spectrum, x0: &Spectrum, h0: &Spectrum) {
    use std::arch::x86_64::*;
    let mut b = 0usize;
    while b < HALF_BINS {
        // SAFETY: `Spectrum` is 32-byte aligned, `HALF_BINS` is a multiple of 16, and `b + 16 <= HALF_BINS`.
        unsafe {
            let mut acc_r0 = _mm256_load_ps(dst.re.as_ptr().add(b));
            let mut acc_i0 = _mm256_load_ps(dst.im.as_ptr().add(b));
            let xr0 = _mm256_load_ps(x0.re.as_ptr().add(b));
            let xi0 = _mm256_load_ps(x0.im.as_ptr().add(b));
            let hr0 = _mm256_load_ps(h0.re.as_ptr().add(b));
            let hi0 = _mm256_load_ps(h0.im.as_ptr().add(b));
            acc_r0 = _mm256_fmadd_ps(xr0, hr0, acc_r0);
            acc_r0 = _mm256_fnmadd_ps(xi0, hi0, acc_r0);
            acc_i0 = _mm256_fmadd_ps(xr0, hi0, acc_i0);
            acc_i0 = _mm256_fmadd_ps(xi0, hr0, acc_i0);

            let mut acc_r1 = _mm256_load_ps(dst.re.as_ptr().add(b + 8));
            let mut acc_i1 = _mm256_load_ps(dst.im.as_ptr().add(b + 8));
            let xr1 = _mm256_load_ps(x0.re.as_ptr().add(b + 8));
            let xi1 = _mm256_load_ps(x0.im.as_ptr().add(b + 8));
            let hr1 = _mm256_load_ps(h0.re.as_ptr().add(b + 8));
            let hi1 = _mm256_load_ps(h0.im.as_ptr().add(b + 8));
            acc_r1 = _mm256_fmadd_ps(xr1, hr1, acc_r1);
            acc_r1 = _mm256_fnmadd_ps(xi1, hi1, acc_r1);
            acc_i1 = _mm256_fmadd_ps(xr1, hi1, acc_i1);
            acc_i1 = _mm256_fmadd_ps(xi1, hr1, acc_i1);

            _mm256_store_ps(dst.re.as_mut_ptr().add(b), acc_r0);
            _mm256_store_ps(dst.im.as_mut_ptr().add(b), acc_i0);
            _mm256_store_ps(dst.re.as_mut_ptr().add(b + 8), acc_r1);
            _mm256_store_ps(dst.im.as_mut_ptr().add(b + 8), acc_i1);
        }
        b += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convolve_acc_2_avx2_fma(
    dst: &mut Spectrum,
    x0: &Spectrum,
    h0: &Spectrum,
    x1: &Spectrum,
    h1: &Spectrum,
) {
    use std::arch::x86_64::*;
    let mut b = 0usize;
    while b < HALF_BINS {
        // SAFETY: `Spectrum` is 32-byte aligned, `HALF_BINS` is a multiple of 16, and `b + 16 <= HALF_BINS`.
        unsafe {
            let mut acc_r0 = _mm256_load_ps(dst.re.as_ptr().add(b));
            let mut acc_i0 = _mm256_load_ps(dst.im.as_ptr().add(b));
            let mut acc_r1 = _mm256_load_ps(dst.re.as_ptr().add(b + 8));
            let mut acc_i1 = _mm256_load_ps(dst.im.as_ptr().add(b + 8));

            let xr0 = _mm256_load_ps(x0.re.as_ptr().add(b));
            let xi0 = _mm256_load_ps(x0.im.as_ptr().add(b));
            let hr0 = _mm256_load_ps(h0.re.as_ptr().add(b));
            let hi0 = _mm256_load_ps(h0.im.as_ptr().add(b));
            acc_r0 = _mm256_fmadd_ps(xr0, hr0, acc_r0);
            acc_r0 = _mm256_fnmadd_ps(xi0, hi0, acc_r0);
            acc_i0 = _mm256_fmadd_ps(xr0, hi0, acc_i0);
            acc_i0 = _mm256_fmadd_ps(xi0, hr0, acc_i0);

            let xr1 = _mm256_load_ps(x0.re.as_ptr().add(b + 8));
            let xi1 = _mm256_load_ps(x0.im.as_ptr().add(b + 8));
            let hr1 = _mm256_load_ps(h0.re.as_ptr().add(b + 8));
            let hi1 = _mm256_load_ps(h0.im.as_ptr().add(b + 8));
            acc_r1 = _mm256_fmadd_ps(xr1, hr1, acc_r1);
            acc_r1 = _mm256_fnmadd_ps(xi1, hi1, acc_r1);
            acc_i1 = _mm256_fmadd_ps(xr1, hi1, acc_i1);
            acc_i1 = _mm256_fmadd_ps(xi1, hr1, acc_i1);

            let yr0 = _mm256_load_ps(x1.re.as_ptr().add(b));
            let yi0 = _mm256_load_ps(x1.im.as_ptr().add(b));
            let kr0 = _mm256_load_ps(h1.re.as_ptr().add(b));
            let ki0 = _mm256_load_ps(h1.im.as_ptr().add(b));
            acc_r0 = _mm256_fmadd_ps(yr0, kr0, acc_r0);
            acc_r0 = _mm256_fnmadd_ps(yi0, ki0, acc_r0);
            acc_i0 = _mm256_fmadd_ps(yr0, ki0, acc_i0);
            acc_i0 = _mm256_fmadd_ps(yi0, kr0, acc_i0);

            let yr1 = _mm256_load_ps(x1.re.as_ptr().add(b + 8));
            let yi1 = _mm256_load_ps(x1.im.as_ptr().add(b + 8));
            let kr1 = _mm256_load_ps(h1.re.as_ptr().add(b + 8));
            let ki1 = _mm256_load_ps(h1.im.as_ptr().add(b + 8));
            acc_r1 = _mm256_fmadd_ps(yr1, kr1, acc_r1);
            acc_r1 = _mm256_fnmadd_ps(yi1, ki1, acc_r1);
            acc_i1 = _mm256_fmadd_ps(yr1, ki1, acc_i1);
            acc_i1 = _mm256_fmadd_ps(yi1, kr1, acc_i1);

            _mm256_store_ps(dst.re.as_mut_ptr().add(b), acc_r0);
            _mm256_store_ps(dst.im.as_mut_ptr().add(b), acc_i0);
            _mm256_store_ps(dst.re.as_mut_ptr().add(b + 8), acc_r1);
            _mm256_store_ps(dst.im.as_mut_ptr().add(b + 8), acc_i1);
        }
        b += 16;
    }
}

/// Cache-friendly AVX2+FMA partitioned complex MAC: partition-outer / bin-inner
/// (unrolled 2 partitions per pass) so `dst` (8 KiB) stays L1D-resident while
/// `ring` and `ir` stream sequentially without 8 KiB L1D set-conflict thrashing.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convolve_partitions_avx2_fma(
    dst: &mut Spectrum,
    ring: &[Spectrum],
    ir: &[Spectrum],
    head: usize,
    active_ir: Option<&[u32]>,
) {
    let n = ir.len();
    // SAFETY: Caller ensures `head < n == ring.len() == ir.len()` and active indices `< n`.
    unsafe {
        if let Some(active) = active_ir {
            if active.is_empty() {
                *dst = Spectrum::ZERO;
                return;
            }
            let mut idx = if active.len() >= 2 {
                let k0 = *active.get_unchecked(0) as usize;
                let k1 = *active.get_unchecked(1) as usize;
                convolve_init_2_avx2_fma(
                    dst,
                    ring.get_unchecked(ring_slot(head, n, k0)),
                    ir.get_unchecked(k0),
                    ring.get_unchecked(ring_slot(head, n, k1)),
                    ir.get_unchecked(k1),
                );
                2
            } else {
                let k0 = *active.get_unchecked(0) as usize;
                convolve_init_1_avx2_fma(
                    dst,
                    ring.get_unchecked(ring_slot(head, n, k0)),
                    ir.get_unchecked(k0),
                );
                return;
            };
            while idx + 1 < active.len() {
                let k0 = *active.get_unchecked(idx) as usize;
                let k1 = *active.get_unchecked(idx + 1) as usize;
                convolve_acc_2_avx2_fma(
                    dst,
                    ring.get_unchecked(ring_slot(head, n, k0)),
                    ir.get_unchecked(k0),
                    ring.get_unchecked(ring_slot(head, n, k1)),
                    ir.get_unchecked(k1),
                );
                idx += 2;
            }
            if idx < active.len() {
                let k0 = *active.get_unchecked(idx) as usize;
                convolve_acc_1_avx2_fma(
                    dst,
                    ring.get_unchecked(ring_slot(head, n, k0)),
                    ir.get_unchecked(k0),
                );
            }
            return;
        }

        // Dense path: split ring into two branchless descending segments:
        // Segment 1: k in 0..=head, ring_idx = head - k
        // Segment 2: k in head+1..n, ring_idx = n + head - k
        let seg1_len = head + 1;
        let mut k = if seg1_len >= 2 {
            convolve_init_2_avx2_fma(
                dst,
                ring.get_unchecked(head),
                ir.get_unchecked(0),
                ring.get_unchecked(head - 1),
                ir.get_unchecked(1),
            );
            let mut k = 2usize;
            while k + 1 < seg1_len {
                convolve_acc_2_avx2_fma(
                    dst,
                    ring.get_unchecked(head - k),
                    ir.get_unchecked(k),
                    ring.get_unchecked(head - k - 1),
                    ir.get_unchecked(k + 1),
                );
                k += 2;
            }
            if k < seg1_len {
                convolve_acc_1_avx2_fma(dst, ring.get_unchecked(head - k), ir.get_unchecked(k));
                k += 1;
            }
            k
        } else {
            convolve_init_1_avx2_fma(dst, ring.get_unchecked(0), ir.get_unchecked(0));
            1
        };
        let mut r_idx = n;
        while k + 1 < n {
            convolve_acc_2_avx2_fma(
                dst,
                ring.get_unchecked(r_idx - 1),
                ir.get_unchecked(k),
                ring.get_unchecked(r_idx - 2),
                ir.get_unchecked(k + 1),
            );
            k += 2;
            r_idx -= 2;
        }
        if k < n {
            convolve_acc_1_avx2_fma(dst, ring.get_unchecked(r_idx - 1), ir.get_unchecked(k));
        }
    }
}

#[cfg(test)]
fn convolve_partitions(
    dst: &mut Spectrum,
    ring: &[Spectrum],
    ir: &[Spectrum],
    head: usize,
    active_ir: Option<&[u32]>,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA verified by runtime CPU feature detection.
        unsafe { convolve_partitions_avx2_fma(dst, ring, ir, head, active_ir) };
        return;
    }
    let _ = active_ir;
    convolve_partitions_scalar(dst, ring, ir, head);
}

/// AVX2+FMA 1024-point radix-2 DIT complex FFT over split SoA arrays.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fft1024_avx2_fma<const INVERSE: bool, const SKIP_STAGE0: bool>(
    buf: &mut Spectrum,
    plan: &FftPlan,
) {
    use std::arch::x86_64::*;
    let re = buf.re.as_mut_ptr();
    let im = buf.im.as_mut_ptr();
    // SAFETY: `buf.re` and `buf.im` are 32-byte aligned arrays of `CFFT_SIZE = 1024` f32s;
    // `plan.{fwd,inv}_twiddles.{re,im}` are 32-byte aligned arrays of `CFFT_SIZE` f32s.
    unsafe {
        // Stage 0: half = 1, step = 2, twiddle = 1.
        if !SKIP_STAGE0 {
            let sign_odd = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
            let mut i = 0usize;
            while i < CFFT_SIZE {
                let r = _mm256_load_ps(re.add(i));
                let u_r = _mm256_moveldup_ps(r);
                let v_r = _mm256_xor_ps(_mm256_movehdup_ps(r), sign_odd);
                _mm256_store_ps(re.add(i), _mm256_add_ps(u_r, v_r));

                let x = _mm256_load_ps(im.add(i));
                let u_i = _mm256_moveldup_ps(x);
                let v_i = _mm256_xor_ps(_mm256_movehdup_ps(x), sign_odd);
                _mm256_store_ps(im.add(i), _mm256_add_ps(u_i, v_i));
                i += 8;
            }
        }

        // Stage 1: half = 2, step = 4, twiddles = [1, ∓i].
        {
            let sign_re = if INVERSE {
                _mm256_setr_ps(0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 0.0)
            } else {
                _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0)
            };
            let sign_im = if INVERSE {
                _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0)
            } else {
                _mm256_setr_ps(0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 0.0)
            };
            let mut i = 0usize;
            while i < CFFT_SIZE {
                let r = _mm256_load_ps(re.add(i));
                let x = _mm256_load_ps(im.add(i));
                let ur = _mm256_shuffle_ps::<0x44>(r, r);
                let ui = _mm256_shuffle_ps::<0x44>(x, x);
                let r_mix = _mm256_blend_ps::<0x88>(r, x);
                let i_mix = _mm256_blend_ps::<0x88>(x, r);
                let tr = _mm256_xor_ps(_mm256_shuffle_ps::<0xEE>(r_mix, r_mix), sign_re);
                let ti = _mm256_xor_ps(_mm256_shuffle_ps::<0xEE>(i_mix, i_mix), sign_im);
                _mm256_store_ps(re.add(i), _mm256_add_ps(ur, tr));
                _mm256_store_ps(im.add(i), _mm256_add_ps(ui, ti));
                i += 8;
            }
        }

        let tw = if INVERSE { &plan.inv_twiddles } else { &plan.fwd_twiddles };

        // Stage 2: half = 4, step = 8. Process two 8-element blocks (16 floats) at once.
        {
            let wr128 = _mm_load_ps(tw.re.as_ptr().add(4));
            let wi128 = _mm_load_ps(tw.im.as_ptr().add(4));
            let wr = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(wr128), wr128);
            let wi = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(wi128), wi128);
            let mut i = 0usize;
            while i < CFFT_SIZE {
                let r0 = _mm256_load_ps(re.add(i));
                let r1 = _mm256_load_ps(re.add(i + 8));
                let i0 = _mm256_load_ps(im.add(i));
                let i1 = _mm256_load_ps(im.add(i + 8));

                let ur = _mm256_permute2f128_ps::<0x20>(r0, r1);
                let vr = _mm256_permute2f128_ps::<0x31>(r0, r1);
                let ui = _mm256_permute2f128_ps::<0x20>(i0, i1);
                let vi = _mm256_permute2f128_ps::<0x31>(i0, i1);

                let tr = _mm256_fmsub_ps(vr, wr, _mm256_mul_ps(vi, wi));
                let ti = _mm256_fmadd_ps(vr, wi, _mm256_mul_ps(vi, wr));

                let nr_u = _mm256_add_ps(ur, tr);
                let nr_v = _mm256_sub_ps(ur, tr);
                let ni_u = _mm256_add_ps(ui, ti);
                let ni_v = _mm256_sub_ps(ui, ti);

                _mm256_store_ps(re.add(i), _mm256_permute2f128_ps::<0x20>(nr_u, nr_v));
                _mm256_store_ps(re.add(i + 8), _mm256_permute2f128_ps::<0x31>(nr_u, nr_v));
                _mm256_store_ps(im.add(i), _mm256_permute2f128_ps::<0x20>(ni_u, ni_v));
                _mm256_store_ps(im.add(i + 8), _mm256_permute2f128_ps::<0x31>(ni_u, ni_v));
                i += 16;
            }
        }

        // Stages 3..CFFT_LOG2: `half` is a multiple of 8 (8, 16, ..., 512), 32-byte aligned.
        for stage in 3..CFFT_LOG2 {
            let half = 1usize << stage;
            let step = half << 1;
            let tw_re = tw.re.as_ptr().add(half);
            let tw_im = tw.im.as_ptr().add(half);
            let mut base = 0usize;
            while base < CFFT_SIZE {
                let mut k = 0usize;
                while k < half {
                    let a = base + k;
                    let b = a + half;
                    let ur = _mm256_load_ps(re.add(a));
                    let ui = _mm256_load_ps(im.add(a));
                    let vr = _mm256_load_ps(re.add(b));
                    let vi = _mm256_load_ps(im.add(b));
                    let wr = _mm256_load_ps(tw_re.add(k));
                    let wi = _mm256_load_ps(tw_im.add(k));

                    let tr = _mm256_fmsub_ps(vr, wr, _mm256_mul_ps(vi, wi));
                    let ti = _mm256_fmadd_ps(vr, wi, _mm256_mul_ps(vi, wr));

                    _mm256_store_ps(re.add(a), _mm256_add_ps(ur, tr));
                    _mm256_store_ps(im.add(a), _mm256_add_ps(ui, ti));
                    _mm256_store_ps(re.add(b), _mm256_sub_ps(ur, tr));
                    _mm256_store_ps(im.add(b), _mm256_sub_ps(ui, ti));
                    k += 8;
                }
                base += step;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn r2c_unpack_avx2_fma(src: &Spectrum, dst: &mut Spectrum, plan: &FftPlan) {
    use std::arch::x86_64::*;
    dst.re[0] = src.re[0] + src.im[0];
    dst.im[0] = 0.0;
    dst.re[CFFT_HALF] = src.re[CFFT_HALF];
    dst.im[CFFT_HALF] = -src.im[CFFT_HALF];
    // SAFETY: `k` runs in `1..=CFFT_HALF - 8` (`1..=504`), so both `k..k+8` and
    // `CFFT_SIZE - k - 7..=CFFT_SIZE - k` lie strictly within `0..CFFT_SIZE`.
    unsafe {
        let half = _mm256_set1_ps(0.5);
        let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        let mut k = 1usize;
        while k + 8 <= CFFT_HALF {
            let nk_lo = CFFT_SIZE - k - 7;
            let ar = _mm256_loadu_ps(src.re.as_ptr().add(k));
            let ai = _mm256_loadu_ps(src.im.as_ptr().add(k));
            let br = _mm256_permutevar8x32_ps(_mm256_loadu_ps(src.re.as_ptr().add(nk_lo)), rev);
            let bi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(src.im.as_ptr().add(nk_lo)), rev);

            let er = _mm256_mul_ps(half, _mm256_add_ps(ar, br));
            let ei = _mm256_mul_ps(half, _mm256_sub_ps(ai, bi));
            let dr = _mm256_mul_ps(half, _mm256_sub_ps(ar, br));
            let di = _mm256_mul_ps(half, _mm256_add_ps(ai, bi));

            let tr = _mm256_loadu_ps(plan.r2c_re.as_ptr().add(k));
            let ti = _mm256_loadu_ps(plan.r2c_im.as_ptr().add(k));
            let pr = _mm256_fmsub_ps(tr, dr, _mm256_mul_ps(ti, di));
            let pi = _mm256_fmadd_ps(tr, di, _mm256_mul_ps(ti, dr));

            _mm256_storeu_ps(dst.re.as_mut_ptr().add(k), _mm256_add_ps(er, pr));
            _mm256_storeu_ps(dst.im.as_mut_ptr().add(k), _mm256_add_ps(ei, pi));
            _mm256_storeu_ps(
                dst.re.as_mut_ptr().add(nk_lo),
                _mm256_permutevar8x32_ps(_mm256_sub_ps(er, pr), rev),
            );
            _mm256_storeu_ps(
                dst.im.as_mut_ptr().add(nk_lo),
                _mm256_permutevar8x32_ps(_mm256_sub_ps(pi, ei), rev),
            );
            k += 8;
        }
        while k < CFFT_HALF {
            let nk = CFFT_SIZE - k;
            let (ar, ai) = (src.re[k], src.im[k]);
            let (br, bi) = (src.re[nk], src.im[nk]);
            let er = 0.5 * (ar + br);
            let ei = 0.5 * (ai - bi);
            let dr = 0.5 * (ar - br);
            let di = 0.5 * (ai + bi);
            let (tr, ti) = (plan.r2c_re[k], plan.r2c_im[k]);
            let pr = tr * dr - ti * di;
            let pi = tr * di + ti * dr;
            dst.re[k] = er + pr;
            dst.im[k] = ei + pi;
            dst.re[nk] = er - pr;
            dst.im[nk] = pi - ei;
            k += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn c2r_pack_avx2_fma(buf: &mut Spectrum, plan: &FftPlan) {
    use std::arch::x86_64::*;
    buf.im[0] = buf.re[0];
    buf.re[CFFT_HALF] *= 2.0;
    buf.im[CFFT_HALF] *= -2.0;
    // SAFETY: `k` runs in `1..=CFFT_HALF - 8` (`1..=504`), so `k..k+8` and
    // `CFFT_SIZE - k - 7..=CFFT_SIZE - k` are disjoint and strictly in bounds.
    unsafe {
        let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        let mut k = 1usize;
        while k + 8 <= CFFT_HALF {
            let nk_lo = CFFT_SIZE - k - 7;
            let ar = _mm256_loadu_ps(buf.re.as_ptr().add(k));
            let ai = _mm256_loadu_ps(buf.im.as_ptr().add(k));
            let br = _mm256_permutevar8x32_ps(_mm256_loadu_ps(buf.re.as_ptr().add(nk_lo)), rev);
            let bi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(buf.im.as_ptr().add(nk_lo)), rev);

            let er = _mm256_add_ps(ar, br);
            let ei = _mm256_sub_ps(ai, bi);
            let dr = _mm256_sub_ps(ar, br);
            let di = _mm256_add_ps(ai, bi);

            let tr = _mm256_loadu_ps(plan.r2c_re.as_ptr().add(k));
            let ti = _mm256_loadu_ps(plan.r2c_im.as_ptr().add(k));
            let pr = _mm256_fmadd_ps(tr, dr, _mm256_mul_ps(ti, di));
            let pi = _mm256_fmsub_ps(tr, di, _mm256_mul_ps(ti, dr));

            _mm256_storeu_ps(buf.re.as_mut_ptr().add(k), _mm256_add_ps(er, pr));
            _mm256_storeu_ps(buf.im.as_mut_ptr().add(k), _mm256_add_ps(ei, pi));
            _mm256_storeu_ps(
                buf.re.as_mut_ptr().add(nk_lo),
                _mm256_permutevar8x32_ps(_mm256_sub_ps(er, pr), rev),
            );
            _mm256_storeu_ps(
                buf.im.as_mut_ptr().add(nk_lo),
                _mm256_permutevar8x32_ps(_mm256_sub_ps(pi, ei), rev),
            );
            k += 8;
        }
        while k < CFFT_HALF {
            let nk = CFFT_SIZE - k;
            let (ar, ai) = (buf.re[k], buf.im[k]);
            let (br, bi) = (buf.re[nk], buf.im[nk]);
            let er = ar + br;
            let ei = ai - bi;
            let dr = ar - br;
            let di = ai + bi;
            let (tr, ti) = (plan.r2c_re[k], plan.r2c_im[k]);
            let pr = tr * dr + ti * di;
            let pi = tr * di - ti * dr;
            buf.re[k] = er + pr;
            buf.im[k] = ei + pi;
            buf.re[nk] = er - pr;
            buf.im[nk] = pi - ei;
            k += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn output_gain_ramp_avx2_fma(
    fft_buf: &Spectrum,
    output: &mut [f32; BLOCK_SIZE],
    gain_start: f32,
    gain_step: f32,
) {
    use std::arch::x86_64::*;
    // SAFETY: `CFFT_HALF == 512` (multiple of 8), `BLOCK_SIZE == 1024`, and `fft_buf` is 32-byte aligned.
    unsafe {
        let scale = _mm256_set1_ps(IFFT_SCALE);
        let step16 = _mm256_set1_ps(gain_step * 16.0);
        let mut g_even = _mm256_mul_ps(
            scale,
            _mm256_fmadd_ps(
                _mm256_set1_ps(gain_step),
                _mm256_setr_ps(0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0),
                _mm256_set1_ps(gain_start),
            ),
        );
        let mut g_odd = _mm256_mul_ps(
            scale,
            _mm256_fmadd_ps(
                _mm256_set1_ps(gain_step),
                _mm256_setr_ps(1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0),
                _mm256_set1_ps(gain_start),
            ),
        );
        let d_scaled = _mm256_mul_ps(scale, step16);
        let re_ptr = fft_buf.re.as_ptr().add(CFFT_HALF);
        let im_ptr = fft_buf.im.as_ptr().add(CFFT_HALF);
        let out_ptr = output.as_mut_ptr();
        let mut j = 0usize;
        while j < CFFT_HALF {
            let even = _mm256_mul_ps(_mm256_load_ps(re_ptr.add(j)), g_even);
            let odd = _mm256_mul_ps(_mm256_load_ps(im_ptr.add(j)), g_odd);
            let lo = _mm256_unpacklo_ps(even, odd);
            let hi = _mm256_unpackhi_ps(even, odd);
            _mm256_storeu_ps(out_ptr.add(2 * j), _mm256_permute2f128_ps::<0x20>(lo, hi));
            _mm256_storeu_ps(out_ptr.add(2 * j + 8), _mm256_permute2f128_ps::<0x31>(lo, hi));
            g_even = _mm256_add_ps(g_even, d_scaled);
            g_odd = _mm256_add_ps(g_odd, d_scaled);
            j += 8;
        }
    }
}

/// Circular ring index `delay` partitions behind `head` (`0 <= delay < len`).
#[inline(always)]
fn ring_slot(head: usize, len: usize, delay: usize) -> usize {
    debug_assert!(head < len && delay < len);
    if head >= delay {
        head - delay
    } else {
        head + len - delay
    }
}

#[inline(always)]
fn ring_next(head: usize, len: usize) -> usize {
    debug_assert!(head < len);
    if head + 1 == len { 0 } else { head + 1 }
}

pub(super) struct ConvolutionState {
    ir_partitions: Vec<Spectrum>,
    /// Indices of non-zero IR partitions when the IR has any all-zero partition
    /// (`None` when all partitions are active, enabling the branchless dense path).
    active_ir: Option<Vec<u32>>,
    num_partitions: usize,
    ring: Vec<Spectrum>,
    ring_head: usize,
    fft_buf: Box<Spectrum>,
}

impl ConvolutionState {
    /// Parses a partitioned frequency-domain IR for mono 1024-sample convolution.
    pub(super) fn from_desc(desc: &StreamDesc) -> Option<Self> {
        let (kind, frames, channels, ir_floats, ir) = (
            desc.kind,
            desc.frames,
            desc.channels,
            desc.ir_floats,
            desc.ir,
        );
        if kind != CONVOLUTION || channels != 1 || frames != BLOCK_SIZE as u32 || ir.is_null() {
            return None;
        }
        let mut num_partitions = (ir_floats as usize) / FFT_SIZE;
        if num_partitions == 0 {
            return None;
        }
        // The title's IR is f32-aligned, the same contract as Command.input/output.
        debug_assert!(ir.is_aligned());
        // SAFETY: num_partitions * FFT_SIZE floats of the title's, per StreamDesc.
        let ir_slice = unsafe { std::slice::from_raw_parts(ir, num_partitions * FFT_SIZE) };
        if ir_slice[(num_partitions - 1) * FFT_SIZE].to_bits() == IR_SENTINEL {
            num_partitions -= 1;
        }
        if num_partitions == 0 {
            return None;
        }
        let mut ir_partitions = Vec::with_capacity(num_partitions);
        let mut active = Vec::with_capacity(num_partitions);
        for p in 0..num_partitions {
            let part = &ir_slice[p * FFT_SIZE..(p + 1) * FFT_SIZE];
            let mut spec = Spectrum::ZERO;
            let mut nonzero = false;
            for b in 0..HALF_BINS {
                let re = part[2 * b];
                let im = part[2 * b + 1];
                spec.re[b] = re;
                spec.im[b] = im;
                if re != 0.0 || im != 0.0 {
                    nonzero = true;
                }
            }
            if nonzero {
                active.push(p as u32);
            }
            ir_partitions.push(spec);
        }
        let active_ir = (active.len() < num_partitions).then_some(active);
        Some(Self {
            ir_partitions,
            active_ir,
            num_partitions,
            ring: vec![Spectrum::ZERO; num_partitions],
            ring_head: 0,
            fft_buf: Box::new(Spectrum::ZERO),
        })
    }

    fn process_scalar(&mut self, input: &[f32; BLOCK_SIZE], output: &mut [f32; BLOCK_SIZE], gains: [f32; 2]) {
        let plan = fft_plan();
        let n = self.num_partitions;
        let head = self.ring_head;
        let gain_start = gains[0];
        let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);

        pack_zero_padded_input(input, &mut self.fft_buf, plan);
        fft1024::<false, true>(&mut self.fft_buf, plan);
        r2c_unpack(&self.fft_buf, &mut self.ring[head], plan);

        convolve_partitions_scalar(&mut self.fft_buf, &self.ring[..n], &self.ir_partitions[..n], head);
        self.ring_head = ring_next(head, n);

        c2r_pack(&mut self.fft_buf, plan);
        bit_reverse_swap(&mut self.fft_buf, plan);
        fft1024::<true, false>(&mut self.fft_buf, plan);

        for j in 0..CFFT_HALF {
            let i0 = 2 * j;
            let i1 = i0 + 1;
            let g0 = gain_start + gain_step * (i0 as f32);
            let g1 = gain_start + gain_step * (i1 as f32);
            output[i0] = self.fft_buf.re[CFFT_HALF + j] * IFFT_SCALE * g0;
            output[i1] = self.fft_buf.im[CFFT_HALF + j] * IFFT_SCALE * g1;
        }
    }

    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        let input: &[f32; BLOCK_SIZE] = input[..BLOCK_SIZE].try_into().unwrap();
        let output: &mut [f32; BLOCK_SIZE] = (&mut output[..BLOCK_SIZE]).try_into().unwrap();

        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            let plan = fft_plan();
            let n = self.num_partitions;
            let head = self.ring_head;
            let gain_start = gains[0];
            let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);

            pack_zero_padded_input(input, &mut self.fft_buf, plan);
            // SAFETY: AVX2 and FMA verified by runtime CPU feature detection; `head < n`.
            unsafe {
                fft1024_avx2_fma::<false, true>(&mut self.fft_buf, plan);
                r2c_unpack_avx2_fma(&self.fft_buf, &mut self.ring[head], plan);
                convolve_partitions_avx2_fma(
                    &mut self.fft_buf,
                    &self.ring[..n],
                    &self.ir_partitions[..n],
                    head,
                    self.active_ir.as_deref(),
                );
                self.ring_head = ring_next(head, n);
                c2r_pack_avx2_fma(&mut self.fft_buf, plan);
                bit_reverse_swap(&mut self.fft_buf, plan);
                fft1024_avx2_fma::<true, false>(&mut self.fft_buf, plan);
                output_gain_ramp_avx2_fma(&self.fft_buf, output, gain_start, gain_step);
            }
            return;
        }

        self.process_scalar(input, output, gains);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use super::*;
    use crate::modules::dsp::test_desc;

    #[test]
    fn convolution_bin_scale_and_gain_ramp() {
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;

        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("mono 1024 convolution");

        let mut input = vec![0.0f32; BLOCK_SIZE];
        input[0] = 1.0;
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&input, &mut output, [0.25, 0.75]);

        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let gain = 0.25 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
            let expected = 2.0
                * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos()
                * IFFT_SCALE
                * gain;
            assert!(
                (sample - expected).abs() < 1e-5,
                "sample {i}: got {sample}, expected {expected}"
            );
        }
    }

    #[test]
    fn ir_sentinel_skips_final_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE] = f32::from_bits(IR_SENTINEL);
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("1 valid partition remains");
        assert_eq!(conv.num_partitions, 1);

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![1.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        let mut only_sentinel = vec![0.0f32; FFT_SIZE];
        only_sentinel[0] = f32::from_bits(IR_SENTINEL);
        let empty_desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &only_sentinel);
        assert!(ConvolutionState::from_desc(&empty_desc).is_none());
    }

    #[test]
    fn spectrum_ring_delays_by_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("2-partition convolution");

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let expected =
                2.0 * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos() * IFFT_SCALE;
            assert!(
                (sample - expected).abs() < 1e-5,
                "delayed sample {i}: got {sample}, expected {expected}"
            );
        }

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));
    }

    fn peak_and_rms_error(reference: &[f32], candidate: &[f32]) -> (f64, f64, f64, f64) {
        assert_eq!(reference.len(), candidate.len());
        let mut peak_err = 0.0f64;
        let mut peak_ref = 0.0f64;
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for (&r, &c) in reference.iter().zip(candidate) {
            let rf = f64::from(r);
            let cf = f64::from(c);
            let e = (rf - cf).abs();
            peak_err = peak_err.max(e);
            peak_ref = peak_ref.max(rf.abs());
            sq_err += e * e;
            sq_ref += rf * rf;
        }
        let n = reference.len().max(1) as f64;
        let rms_err = (sq_err / n).sqrt();
        let rms_ref = (sq_ref / n).sqrt().max(1e-12);
        (peak_err, peak_err / peak_ref.max(1e-12), rms_err, rms_err / rms_ref)
    }

    #[test]
    fn convolve_partitions_simd_matches_scalar() {
        // `XDspConnectWithMaximumStreamLimit` caps `ir_seconds <= 0x80` (128 s),
        // which at 48 kHz / 1024-sample blocks is 6,000 partitions.
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f32 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 40) as i32) as f32) / (1i32 << 23) as f32 - 1.0
        };
        for &(n, sparse) in &[
            (1usize, false),
            (2, false),
            (12, false),
            (64, false),
            (257, false),
            (257, true),
            (1024, false),
            (1024, true),
            (6000, false),
        ] {
            let scale = 1.0 / (n as f32).sqrt();
            let mut ring = vec![Spectrum::ZERO; n];
            let mut ir = vec![Spectrum::ZERO; n];
            let mut active = Vec::new();
            for k in 0..n {
                let zero_part = sparse && (k % 3 == 1);
                if !zero_part {
                    active.push(k as u32);
                }
                for b in 0..HALF_BINS {
                    ring[k].re[b] = next_f32();
                    ring[k].im[b] = next_f32();
                    if !zero_part {
                        ir[k].re[b] = next_f32() * scale;
                        ir[k].im[b] = next_f32() * scale;
                    }
                }
            }
            let active_ir = sparse.then_some(active.as_slice());
            let heads: &[usize] = if n == 1 { &[0] } else { &[0, n / 2, n - 1] };
            let mut worst_peak = 0.0f64;
            let mut worst_rel_peak = 0.0f64;
            let mut worst_rms = 0.0f64;
            let mut worst_rel_rms = 0.0f64;
            for &head in heads {
                let mut scalar = Spectrum::ZERO;
                let mut simd = Spectrum::ZERO;
                convolve_partitions_scalar(&mut scalar, &ring, &ir, head);
                convolve_partitions(&mut simd, &ring, &ir, head, active_ir);
                let (p_re, rp_re, r_re, rr_re) = peak_and_rms_error(&scalar.re, &simd.re);
                let (p_im, rp_im, r_im, rr_im) = peak_and_rms_error(&scalar.im, &simd.im);
                worst_peak = worst_peak.max(p_re).max(p_im);
                worst_rel_peak = worst_rel_peak.max(rp_re).max(rp_im);
                worst_rms = worst_rms.max(r_re).max(r_im);
                worst_rel_rms = worst_rel_rms.max(rr_re).max(rr_im);
            }
            eprintln!(
                "mac_parity n={n:4} sparse={sparse:<5}: peak={worst_peak:.3e} (rel {worst_rel_peak:.3e}), rms={worst_rms:.3e} (rel {worst_rel_rms:.3e})"
            );
            assert!(
                worst_rel_peak < 5e-5,
                "n={n} sparse={sparse} peak error too high: {worst_peak:.3e} (rel {worst_rel_peak:.3e})"
            );
            assert!(
                worst_rel_rms < 2e-5,
                "n={n} sparse={sparse} RMS error too high: {worst_rms:.3e} (rel {worst_rel_rms:.3e})"
            );
        }
    }

    /// End-to-end scalar vs AVX2+FMA parity across representative and maximum
    /// supported IR lengths (`12..=6000` partitions, up to `ir_seconds = 0x80`
    /// at 48 kHz) driven by real XMA2-decoded stereo audio blocks.
    #[test]
    fn convolution_long_ir_avx2_matches_scalar_on_xma_fixture() {
        // Valid 552-bit stereo XMA2 frame (512 samples/ch, 48 kHz; exercises
        // tile header, scale factors, vec4 + run-level coeffs, stereo transform,
        // IMDCT, and overlap-add). Decoded repeatedly to build a multi-block
        // 48 kHz audio fixture without shipping any external game assets.
        const XMA2_STEREO_FRAME: [u8; 69] = [
            4, 81, 0, 1, 226, 2, 0, 0, 255, 255, 254, 127, 255, 255, 65, 80, 84, 21, 5, 65, 80,
            84, 21, 5, 65, 80, 84, 21, 5, 65, 80, 84, 21, 5, 18, 73, 36, 146, 73, 36, 171, 65,
            80, 84, 21, 5, 65, 80, 84, 21, 5, 65, 80, 84, 21, 5, 65, 80, 84, 21, 5, 18, 73, 36,
            146, 73, 36, 171, 0,
        ];
        const XMA2_FRAME_BITS: usize = 552;

        let mut xma_dec = larp_formats::xma::Decoder::new(2, 48_000);
        let mut pcm_i16 = Vec::new();
        for _ in 0..24 {
            xma_dec
                .decode(&XMA2_STEREO_FRAME, XMA2_FRAME_BITS, &mut pcm_i16)
                .expect("valid XMA2 stereo frame");
        }
        // Extract the active stereo right channel as normalized f32 blocks.
        let xma_mono: Vec<f32> = pcm_i16
            .chunks_exact(2)
            .map(|lr| f32::from(lr[1]) / 32768.0)
            .collect();
        assert!(xma_mono.len() >= 12 * BLOCK_SIZE);
        assert!(xma_mono.iter().any(|&s| s.abs() > 0.05));

        let gain_schedule = [
            [1.0f32, 1.0],
            [0.25, 0.75],
            [0.9, 0.4],
            [0.6, 1.0],
        ];

        for &(num_partitions, sparse) in &[
            (12usize, false),
            (64, false),
            (257, false),
            (257, true),
            (1024, false),
            (6000, false),
        ] {
            // Exponentially decaying reverb IR (realistic hall tail + unit energy).
            let mut ir = make_random_ir(num_partitions, 0xD00D_0000 + num_partitions as u64);
            for p in 0..num_partitions {
                let decay = (-3.0 * (p as f32) / (num_partitions as f32)).exp();
                let slice = &mut ir[p * FFT_SIZE..(p + 1) * FFT_SIZE];
                if sparse && p % 4 == 2 {
                    slice.fill(0.0);
                } else {
                    for v in slice {
                        *v *= decay;
                    }
                }
            }
            if ir[(num_partitions - 1) * FFT_SIZE].to_bits() == IR_SENTINEL {
                ir[(num_partitions - 1) * FFT_SIZE] = 0.0;
            }

            let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
            let mut conv_simd = ConvolutionState::from_desc(&desc).expect("simd conv");
            let mut conv_scalar = ConvolutionState::from_desc(&desc).expect("scalar conv");

            // Pre-populate the entire delay ring with realistic XMA-derived spectra
            // so even a 6,000-partition IR exercises full accumulation across all
            // partitions on every processed block.
            let mut seed_blocks = Vec::with_capacity(8);
            for b in 0..8 {
                let src = &xma_mono[(b + 1) * BLOCK_SIZE..(b + 2) * BLOCK_SIZE];
                let mut spec = Spectrum::ZERO;
                let mut buf = Spectrum::ZERO;
                let plan = fft_plan();
                let block: &[f32; BLOCK_SIZE] = src.try_into().unwrap();
                pack_zero_padded_input(block, &mut buf, plan);
                fft1024::<false, true>(&mut buf, plan);
                r2c_unpack(&buf, &mut spec, plan);
                seed_blocks.push(spec);
            }
            for p in 0..num_partitions {
                conv_simd.ring[p] = seed_blocks[p % seed_blocks.len()].clone();
                conv_scalar.ring[p] = seed_blocks[p % seed_blocks.len()].clone();
            }
            conv_simd.ring_head = num_partitions / 2;
            conv_scalar.ring_head = num_partitions / 2;

            let mut all_scalar = Vec::with_capacity(8 * BLOCK_SIZE);
            let mut all_simd = Vec::with_capacity(8 * BLOCK_SIZE);
            let mut out_simd = [0.0f32; BLOCK_SIZE];
            let mut out_scalar = [0.0f32; BLOCK_SIZE];
            for b in 0..8 {
                let src: &[f32; BLOCK_SIZE] = xma_mono[(b + 2) * BLOCK_SIZE..(b + 3) * BLOCK_SIZE]
                    .try_into()
                    .unwrap();
                let gains = gain_schedule[b % gain_schedule.len()];
                conv_simd.process(src, &mut out_simd, gains);
                conv_scalar.process_scalar(src, &mut out_scalar, gains);
                all_simd.extend_from_slice(&out_simd);
                all_scalar.extend_from_slice(&out_scalar);
            }

            let (peak, rel_peak, rms, rel_rms) = peak_and_rms_error(&all_scalar, &all_simd);
            let snr_db = if rel_rms > 0.0 { -20.0 * rel_rms.log10() } else { f64::INFINITY };
            eprintln!(
                "e2e_xma_parity n={num_partitions:4} sparse={sparse:<5}: peak={peak:.3e} (rel {rel_peak:.3e}), rms={rms:.3e} (rel {rel_rms:.3e}, SNR={snr_db:.1} dB)"
            );
            assert!(
                rel_peak < 5e-5,
                "e2e n={num_partitions} sparse={sparse} peak error {peak:.3e} (rel {rel_peak:.3e})"
            );
            assert!(
                rel_rms < 2e-5,
                "e2e n={num_partitions} sparse={sparse} RMS error {rms:.3e} (rel {rel_rms:.3e})"
            );
        }
    }

    /// Upstream `origin/main` (`#1585`) split-SoA 2048-point radix-2 FFT and
    /// partitioned convolution, kept as both numerical oracle and release
    /// benchmark baseline.
    struct RefFftPlan {
        bit_rev: [u16; FFT_SIZE],
        fwd_re: Vec<f32>,
        fwd_im: Vec<f32>,
        inv_re: Vec<f32>,
        inv_im: Vec<f32>,
    }

    fn ref_fft_plan() -> &'static RefFftPlan {
        static PLAN: OnceLock<RefFftPlan> = OnceLock::new();
        PLAN.get_or_init(|| {
            const REF_LOG2: u32 = FFT_SIZE.trailing_zeros();
            let mut bit_rev = [0u16; FFT_SIZE];
            let shift = u16::BITS - REF_LOG2;
            for (i, slot) in bit_rev.iter_mut().enumerate() {
                *slot = (i as u16).reverse_bits() >> shift;
            }
            let mut fwd_re = Vec::with_capacity(FFT_SIZE - 1);
            let mut fwd_im = Vec::with_capacity(FFT_SIZE - 1);
            let mut inv_re = Vec::with_capacity(FFT_SIZE - 1);
            let mut inv_im = Vec::with_capacity(FFT_SIZE - 1);
            for stage in 0..REF_LOG2 {
                let half = 1usize << stage;
                let len = (half << 1) as f64;
                for k in 0..half {
                    let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                    let (sin, cos) = angle.sin_cos();
                    let (c, s) = (cos as f32, sin as f32);
                    fwd_re.push(c);
                    fwd_im.push(-s);
                    inv_re.push(c);
                    inv_im.push(s);
                }
            }
            RefFftPlan {
                bit_rev,
                fwd_re,
                fwd_im,
                inv_re,
                inv_im,
            }
        })
    }

    #[inline(always)]
    fn ref_fft_butterfly_block(
        are: &mut [f32],
        aim: &mut [f32],
        bre: &mut [f32],
        bim: &mut [f32],
        wr: &[f32],
        wi: &[f32],
    ) {
        let len = are
            .len()
            .min(aim.len())
            .min(bre.len())
            .min(bim.len())
            .min(wr.len())
            .min(wi.len());
        let are = &mut are[..len];
        let aim = &mut aim[..len];
        let bre = &mut bre[..len];
        let bim = &mut bim[..len];
        let wr = &wr[..len];
        let wi = &wi[..len];
        for k in 0..len {
            let (ar, ai) = (are[k], aim[k]);
            let (br, bi) = (bre[k], bim[k]);
            let (cr, ci) = (wr[k], wi[k]);
            let tr = br * cr - bi * ci;
            let ti = br * ci + bi * cr;
            are[k] = ar + tr;
            aim[k] = ai + ti;
            bre[k] = ar - tr;
            bim[k] = ai - ti;
        }
    }

    fn ref_fft(re: &mut [f32; FFT_SIZE], im: &mut [f32; FFT_SIZE], inverse: bool) {
        const REF_LOG2: u32 = FFT_SIZE.trailing_zeros();
        let plan = ref_fft_plan();
        for i in 0..FFT_SIZE {
            let j = plan.bit_rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let (tw_re, tw_im) = if inverse {
            (plan.inv_re.as_slice(), plan.inv_im.as_slice())
        } else {
            (plan.fwd_re.as_slice(), plan.fwd_im.as_slice())
        };
        for (rc, ic) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
            let (ar, br) = (rc[0], rc[1]);
            let (ai, bi) = (ic[0], ic[1]);
            rc[0] = ar + br;
            rc[1] = ar - br;
            ic[0] = ai + bi;
            ic[1] = ai - bi;
        }
        let (c0r, c0i, c1r, c1i) = (tw_re[1], tw_im[1], tw_re[2], tw_im[2]);
        for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
            let (t0r, t0i) = (rc[2] * c0r - ic[2] * c0i, rc[2] * c0i + ic[2] * c0r);
            let (t1r, t1i) = (rc[3] * c1r - ic[3] * c1i, rc[3] * c1i + ic[3] * c1r);
            let (a0r, a0i, a1r, a1i) = (rc[0], ic[0], rc[1], ic[1]);
            rc[0] = a0r + t0r;
            ic[0] = a0i + t0i;
            rc[2] = a0r - t0r;
            ic[2] = a0i - t0i;
            rc[1] = a1r + t1r;
            ic[1] = a1i + t1i;
            rc[3] = a1r - t1r;
            ic[3] = a1i - t1i;
        }
        for stage in 2..REF_LOG2 {
            let half = 1usize << stage;
            let step = half << 1;
            let wr = &tw_re[(half - 1)..(half - 1 + half)];
            let wi = &tw_im[(half - 1)..(half - 1 + half)];
            for (rc, ic) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
                let (are, bre) = rc.split_at_mut(half);
                let (aim, bim) = ic.split_at_mut(half);
                ref_fft_butterfly_block(are, aim, bre, bim, wr, wi);
            }
        }
    }

    struct ReferenceConvolution {
        ir_re: Vec<f32>,
        ir_im: Vec<f32>,
        num_partitions: usize,
        ring_re: Vec<f32>,
        ring_im: Vec<f32>,
        ring_head: usize,
        fft_re: Box<[f32; FFT_SIZE]>,
        fft_im: Box<[f32; FFT_SIZE]>,
    }

    impl ReferenceConvolution {
        fn new(ir_slice: &[f32]) -> Self {
            let num_partitions = ir_slice.len() / FFT_SIZE;
            let mut ir_re = Vec::with_capacity(num_partitions * HALF_BINS);
            let mut ir_im = Vec::with_capacity(num_partitions * HALF_BINS);
            for p in 0..num_partitions {
                let part = &ir_slice[p * FFT_SIZE..(p + 1) * FFT_SIZE];
                for b in 0..HALF_BINS {
                    ir_re.push(part[2 * b]);
                    ir_im.push(part[2 * b + 1]);
                }
            }
            Self {
                ir_re,
                ir_im,
                num_partitions,
                ring_re: vec![0.0; num_partitions * HALF_BINS],
                ring_im: vec![0.0; num_partitions * HALF_BINS],
                ring_head: 0,
                fft_re: Box::new([0.0; FFT_SIZE]),
                fft_im: Box::new([0.0; FFT_SIZE]),
            }
        }

        fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
            self.fft_re[..BLOCK_SIZE].copy_from_slice(&input[..BLOCK_SIZE]);
            self.fft_re[BLOCK_SIZE..].fill(0.0);
            self.fft_im.fill(0.0);

            ref_fft(&mut self.fft_re, &mut self.fft_im, false);

            let head = self.ring_head;
            let head_offset = head * HALF_BINS;
            self.ring_re[head_offset..head_offset + HALF_BINS]
                .copy_from_slice(&self.fft_re[..HALF_BINS]);
            self.ring_im[head_offset..head_offset + HALF_BINS]
                .copy_from_slice(&self.fft_im[..HALF_BINS]);

            let split = head_offset + HALF_BINS;
            let (ring_re_first, ring_re_second) = self.ring_re.split_at(split);
            let (ring_im_first, ring_im_second) = self.ring_im.split_at(split);
            let (ir_re_first, ir_re_second) = self.ir_re.split_at(split);
            let (ir_im_first, ir_im_second) = self.ir_im.split_at(split);

            let acc_re = &mut self.fft_re[..HALF_BINS];
            let acc_im = &mut self.fft_im[..HALF_BINS];
            acc_re.fill(0.0);
            acc_im.fill(0.0);
            for (rr, ri, ir, ii) in [
                (ring_re_first, ring_im_first, ir_re_first, ir_im_first),
                (ring_re_second, ring_im_second, ir_re_second, ir_im_second),
            ] {
                for (((xr, xi), ir_p), ii_p) in rr
                    .chunks_exact(HALF_BINS)
                    .rev()
                    .zip(ri.chunks_exact(HALF_BINS).rev())
                    .zip(ir.chunks_exact(HALF_BINS))
                    .zip(ii.chunks_exact(HALF_BINS))
                {
                    for b in 0..HALF_BINS {
                        let (xr, xi, ir_v, ii_v) = (xr[b], xi[b], ir_p[b], ii_p[b]);
                        acc_re[b] += xr * ir_v - xi * ii_v;
                        acc_im[b] += xr * ii_v + xi * ir_v;
                    }
                }
            }

            self.ring_head = ring_next(head, self.num_partitions);

            self.fft_re[HALF_BINS] = 0.0;
            self.fft_im[HALF_BINS] = 0.0;
            for b in 1..HALF_BINS {
                self.fft_re[FFT_SIZE - b] = self.fft_re[b];
                self.fft_im[FFT_SIZE - b] = -self.fft_im[b];
            }

            ref_fft(&mut self.fft_re, &mut self.fft_im, true);

            let gain_start = gains[0];
            let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);
            for (i, (dst, &re)) in output[..BLOCK_SIZE]
                .iter_mut()
                .zip(&self.fft_re[BLOCK_SIZE..FFT_SIZE])
                .enumerate()
            {
                let gain = gain_start + gain_step * (i as f32);
                *dst = re * IFFT_SCALE * gain;
            }
        }
    }

    fn next_rand_f32(state: &mut u64) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        ((*state >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
    }

    fn make_random_ir(num_partitions: usize, seed: u64) -> Vec<f32> {
        let mut rng = seed;
        let mut ir = vec![0.0f32; num_partitions * FFT_SIZE];
        let scale = 1.0 / (num_partitions as f32).sqrt();
        for x in &mut ir {
            *x = next_rand_f32(&mut rng) * scale;
        }
        // Keep the sentinel slot distinct from IR_SENTINEL.
        if ir[(num_partitions - 1) * FFT_SIZE].to_bits() == IR_SENTINEL {
            ir[(num_partitions - 1) * FFT_SIZE] = 0.0;
        }
        ir
    }

    #[test]
    fn real_fft_matches_reference_across_signals_and_partitions() {
        let gain_schedule = [
            [1.0f32, 1.0],
            [0.25, 0.75],
            [1.0, 0.0],
            [0.0, 1.0],
            [-0.5, 1.25],
        ];
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;

        for &num_partitions in &[1usize, 2, 3, 5, 8, 13, 64, 257] {
            let ir = make_random_ir(num_partitions, 0xA5A5_0000 + num_partitions as u64);
            let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);

            let mut ref_conv = ReferenceConvolution::new(&ir);
            let mut conv = ConvolutionState::from_desc(&desc).expect("scalar convolution state");

            let blocks = if num_partitions <= 13 {
                num_partitions * 3 + 3
            } else {
                num_partitions + 8
            };
            let mut input = vec![0.0f32; BLOCK_SIZE];
            let mut ref_out = vec![0.0f32; BLOCK_SIZE];
            let mut out = vec![0.0f32; BLOCK_SIZE];

            for block in 0..blocks {
                match block {
                    0 => {
                        input.fill(0.0);
                        input[0] = 1.0;
                    }
                    1 => input.fill(1.0), // DC
                    2 => {
                        for (i, s) in input.iter_mut().enumerate() {
                            *s = if i.is_multiple_of(2) { 1.0 } else { -1.0 }; // Nyquist
                        }
                    }
                    3 => {
                        for (i, s) in input.iter_mut().enumerate() {
                            let theta =
                                2.0 * std::f32::consts::PI * 512.0 * (i as f32) / (FFT_SIZE as f32);
                            *s = theta.cos();
                        }
                    }
                    4 => {
                        for (i, s) in input.iter_mut().enumerate() {
                            let theta = 2.0 * std::f32::consts::PI * 1023.0 * (i as f32)
                                / (FFT_SIZE as f32);
                            *s = theta.cos();
                        }
                    }
                    _ => {
                        for s in input.iter_mut() {
                            *s = next_rand_f32(&mut rng);
                        }
                    }
                }

                let gains = gain_schedule[block % gain_schedule.len()];
                ref_conv.process(&input, &mut ref_out, gains);
                conv.process(&input, &mut out, gains);

                let max_err = ref_out
                    .iter()
                    .zip(out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let peak = ref_out.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
                assert!(
                    max_err / peak < 1e-4,
                    "{num_partitions} partitions: {max_err} against {peak} (block {block})"
                );
            }
        }
    }

    #[test]
    fn multi_partition_wrap_matches_reference() {
        let mut re = [0.0f32; FFT_SIZE];
        let mut im = [0.0f32; FFT_SIZE];
        let orig_re: [f32; FFT_SIZE] = std::array::from_fn(|i| ((i * 17) as f32 * 0.031).sin());
        let orig_im: [f32; FFT_SIZE] =
            std::array::from_fn(|i| ((i * 11) as f32 * 0.019).cos() * 0.5);
        re.copy_from_slice(&orig_re);
        im.copy_from_slice(&orig_im);
        ref_fft(&mut re, &mut im, false);
        ref_fft(&mut re, &mut im, true);
        let inv_n = 1.0 / (FFT_SIZE as f32);
        for i in 0..FFT_SIZE {
            let err_re = (re[i] * inv_n - orig_re[i]).abs();
            let err_im = (im[i] * inv_n - orig_im[i]).abs();
            assert!(
                err_re < 1e-4 && err_im < 1e-4,
                "ref_fft roundtrip mismatch at {i}: {err_re}, {err_im}"
            );
        }

        // 3 partitions: process 5 blocks so ring_head wraps completely twice.
        let partitions = 3usize;
        let ir: Vec<f32> = (0..partitions * FFT_SIZE)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.002)
            .collect();
        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("3-partition convolution");

        let mut ref_ring_re = vec![0.0f32; partitions * HALF_BINS];
        let mut ref_ring_im = vec![0.0f32; partitions * HALF_BINS];
        for step in 0..5usize {
            let input: Vec<f32> = (0..BLOCK_SIZE)
                .map(|i| (((step * BLOCK_SIZE + i) as f32) * 0.07).sin() * 0.5)
                .collect();
            let mut got = vec![0.0f32; BLOCK_SIZE];
            conv.process(&input, &mut got, [0.5, 1.0]);

            let mut x_re = [0.0f32; FFT_SIZE];
            let mut x_im = [0.0f32; FFT_SIZE];
            x_re[..BLOCK_SIZE].copy_from_slice(&input);
            ref_fft(&mut x_re, &mut x_im, false);
            let head = step % partitions;
            ref_ring_re[head * HALF_BINS..(head + 1) * HALF_BINS]
                .copy_from_slice(&x_re[..HALF_BINS]);
            ref_ring_im[head * HALF_BINS..(head + 1) * HALF_BINS]
                .copy_from_slice(&x_im[..HALF_BINS]);

            x_re.fill(0.0);
            x_im.fill(0.0);
            for k in 0..partitions {
                let slot = ring_slot(head, partitions, k);
                for b in 0..HALF_BINS {
                    let xr = ref_ring_re[slot * HALF_BINS + b];
                    let xi = ref_ring_im[slot * HALF_BINS + b];
                    let ir_re = ir[k * FFT_SIZE + 2 * b];
                    let ir_im = ir[k * FFT_SIZE + 2 * b + 1];
                    x_re[b] += xr * ir_re - xi * ir_im;
                    x_im[b] += xr * ir_im + xi * ir_re;
                }
            }
            for b in 1..HALF_BINS {
                x_re[FFT_SIZE - b] = x_re[b];
                x_im[FFT_SIZE - b] = -x_im[b];
            }
            ref_fft(&mut x_re, &mut x_im, true);
            for (i, &sample) in got.iter().enumerate() {
                let gain = 0.5 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
                let expected = x_re[BLOCK_SIZE + i] * IFFT_SCALE * gain;
                assert!(
                    (sample - expected).abs() < 1e-4,
                    "step {step} sample {i}: got {sample}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn transient_nan_input_clears_after_num_partitions_blocks() {
        let mut rng = 0x55AA_1234_8765_4321_u64;
        for &num_partitions in &[1usize, 2, 7] {
            let ir = make_random_ir(num_partitions, 0x7777_0000 + num_partitions as u64);
            let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
            let mut ref_conv = ReferenceConvolution::new(&ir);
            let mut conv = ConvolutionState::from_desc(&desc).expect("scalar convolution state");

            let mut clean = [0.0f32; BLOCK_SIZE];
            for s in &mut clean {
                *s = next_rand_f32(&mut rng);
            }
            let zeros = [0.0f32; BLOCK_SIZE];
            let mut ref_out = [0.0f32; BLOCK_SIZE];
            let mut out = [0.0f32; BLOCK_SIZE];

            ref_conv.process(&clean, &mut ref_out, [1.0, 1.0]);
            conv.process(&clean, &mut out, [1.0, 1.0]);

            let mut nan_block = clean;
            nan_block[0] = f32::NAN;
            nan_block[511] = f32::NAN;
            nan_block[1023] = f32::NAN;
            ref_conv.process(&zeros, &mut ref_out, [0.5, 0.75]);
            conv.process(&nan_block, &mut out, [0.5, 0.75]);

            for _ in 0..num_partitions {
                for s in &mut clean {
                    *s = next_rand_f32(&mut rng);
                }
                ref_conv.process(&clean, &mut ref_out, [0.25, 0.9]);
                conv.process(&clean, &mut out, [0.25, 0.9]);
            }

            for spec in &conv.ring {
                assert!(spec.re.iter().all(|x| x.is_finite()));
                assert!(spec.im.iter().all(|x| x.is_finite()));
            }
            assert!(out.iter().all(|x| x.is_finite()));
            let max_err = ref_out
                .iter()
                .zip(out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let peak = ref_out.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            assert!(
                max_err / peak < 1e-4,
                "NaN recovery mismatch (partitions={num_partitions}): {max_err} against {peak}"
            );
        }
    }

    fn median5(mut vals: [f64; 5]) -> f64 {
        vals.sort_by(f64::total_cmp);
        vals[2]
    }

    #[test]
    #[ignore = "microbenchmark: run in --release with -- --ignored --nocapture"]
    fn bench_convolution_us_per_block() {
        const ROUNDS: usize = 5;

        let mut rng = 0xCAFE_BABE_1234_5678_u64;
        let mut input = [0.0f32; BLOCK_SIZE];
        for s in &mut input {
            *s = next_rand_f32(&mut rng);
        }
        let mut output = [0.0f32; BLOCK_SIZE];
        let gains = [0.5f32, 0.95];

        for &num_partitions in &[1usize, 8, 32, 64] {
            let ir = make_random_ir(num_partitions, 0xBEEF_0000 + num_partitions as u64);
            let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
            let mut ref_conv = ReferenceConvolution::new(&ir);
            let mut scalar_conv = ConvolutionState::from_desc(&desc).unwrap();

            let iters = match num_partitions {
                1 => 20_000,
                8 => 10_000,
                _ => 4_000,
            };

            for _ in 0..200 {
                ref_conv.process(&input, &mut output, gains);
                scalar_conv.process(&input, &mut output, gains);
            }

            let mut ref_rounds = [0.0f64; ROUNDS];
            let mut scalar_rounds = [0.0f64; ROUNDS];

            for round in 0..ROUNDS {
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    ref_conv.process(std::hint::black_box(&input), &mut output, gains);
                    std::hint::black_box(output[0]);
                }
                let ref_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    scalar_conv.process(std::hint::black_box(&input), &mut output, gains);
                    std::hint::black_box(output[0]);
                }
                let scalar_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

                ref_rounds[round] = ref_us;
                scalar_rounds[round] = scalar_us;
                eprintln!(
                    "partitions={num_partitions:2} round {}/{ROUNDS}: main_ref={ref_us:6.2} us/blk, scalar_r2c={scalar_us:6.2} us/blk ({:.2}x)",
                    round + 1,
                    ref_us / scalar_us
                );
            }

            let ref_med = median5(ref_rounds);
            let scalar_med = median5(scalar_rounds);
            eprintln!(
                "partitions={num_partitions:2} median ({ROUNDS} alternating rounds): main_ref={ref_med:6.2} us/blk, scalar_r2c={scalar_med:6.2} us/blk (speedup={:.2}x)",
                ref_med / scalar_med
            );
        }
    }
}
