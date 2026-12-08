//! The picture's vignette, which can be turned off, build 1.0.2.1 only: the
//! settings' `vignette` row.
//!
//! Once a frame the title builds its post-processing settings from the
//! frame's time-of-day values (one `f32` a variable) and the vignettes asked
//! for that frame. The one call that does it is redirected: with the vignette
//! off, its values are made the ones that do nothing before it, and when it
//! returns they are put back, so nothing else the title does with them
//! changes. No shader is touched, so a change shows at once.
//!
//! Made to do nothing: `postfx_vignette_intensity` 0 and the requested
//! vignettes dropped; and the screen gradient (`postfx_grad_*`, the darkened
//! top, bottom and sides) white, which is its default.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use larp_loader::callhook::{self, Regs};

/// The first 16 hex digits of build 1.0.2.1's BLAKE3 hash.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// `0x14162dda4: call 0x14162ddb0`, the post-processing settings built.
const BUILD_CALL_SITE: usize = 0x0162_dda4;
const BUILDER: usize = 0x0162_ddb0;
/// The frame's values, one `f32` a variable, by the variable's index.
const VALUES: usize = 0x0ab4_8d40;
/// The vignettes asked for: two tables, each four entries of 0x40 bytes
/// from +0x10.
const VIGNETTE_TABLES: [usize; 2] = [0x0765_9a80, 0x0765_9b90];

/// Variables as (first index, how many, the value that does nothing).
type Neutral = (usize, usize, f32);

const VIGNETTE: &[Neutral] = &[
    // postfx_vignette_intensity
    (0x2e5, 1, 0.0),
    // The screen gradient from top to bottom: its colours, their factors.
    (0x2af, 9, 1.0),
    (0x2bb, 6, 1.0),
    // And from side to side.
    (0x2c5, 9, 1.0),
    (0x2d1, 6, 1.0),
];

static NO_VIGNETTE: AtomicBool = AtomicBool::new(false);
static BASE: AtomicUsize = AtomicUsize::new(0);
static RETURN_STUB: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// While the builder runs: where it returns to, and the values to put back.
    static UNDER_WAY: RefCell<(u64, Vec<(usize, f32)>)> = const { RefCell::new((0, Vec::new())) };
}

/// The option's value: `off` leaves the vignette out.
pub fn set(off: bool) {
    NO_VIGNETTE.store(off, Ordering::Release);
}

/// Writes the values of `neutral` over `values`, keeping what was there.
///
/// # Safety
/// `values` holds every index named.
unsafe fn neutralise(values: *mut f32, neutral: &[Neutral], saved: &mut Vec<(usize, f32)>) {
    for &(first, count, to) in neutral {
        for index in first..first + count {
            // SAFETY: the caller's array.
            unsafe {
                saved.push((index, values.add(index).read()));
                values.add(index).write(to);
            }
        }
    }
}

/// # Safety
/// As [`neutralise`], with what it kept.
unsafe fn put_back(values: *mut f32, saved: &mut Vec<(usize, f32)>) {
    while let Some((index, was)) = saved.pop() {
        // SAFETY: the caller's array.
        unsafe { values.add(index).write(was) };
    }
}

/// Leaves each of a table's four vignettes as an empty one: not enabled,
/// no strength.
///
/// # Safety
/// `table` is a vignette table, 0x110 bytes.
unsafe fn drop_vignettes(table: *mut u8) {
    for n in 0..4 {
        // SAFETY: the four entries lie inside the caller's table.
        unsafe {
            let entry = table.add(0x10 + n * 0x40);
            entry.add(0x18).cast::<u64>().write_unaligned(0);
            entry.add(0x30).cast::<f32>().write_unaligned(0.0);
        }
    }
}

/// Before the builder: with the vignette off, made to do nothing.
unsafe extern "C" fn building(regs: *mut Regs) {
    let off = NO_VIGNETTE.load(Ordering::Acquire);
    let base = BASE.load(Ordering::Acquire);
    let values = (base + VALUES) as *mut f32;
    let stub = RETURN_STUB.load(Ordering::Acquire);
    if !off || stub == 0 {
        return;
    }
    UNDER_WAY.with_borrow_mut(|(back, saved)| {
        // SAFETY: the title's array and tables, of the build `install` checked;
        // `regs` is `callhook`'s saved registers, whose `ret` may be replaced
        // with a stub of its own.
        unsafe {
            neutralise(values, VIGNETTE, saved);
            for table in VIGNETTE_TABLES {
                drop_vignettes((base + table) as *mut u8);
            }
            *back = (*regs).ret;
            (*regs).ret = stub as u64;
        }
    });
}

/// The builder returned: the title's values back, and on to its caller.
unsafe extern "C" fn built(_rax: u64, back_to: *mut u64) {
    UNDER_WAY.with_borrow_mut(|(back, saved)| {
        // SAFETY: what `building` kept on this thread; `back_to` is the
        // stub's slot for the return address.
        unsafe {
            put_back((BASE.load(Ordering::Acquire) + VALUES) as *mut f32, saved);
            *back_to = *back;
        }
    });
}

/// Redirects the call that builds the post-processing settings, if the image
/// is build 1.0.2.1 (`blake3_hex`).
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    if !blake3_hex.to_ascii_lowercase().starts_with(BUILD_1_0_2_1) {
        tracing::warn!("screen effects: not for this build, the vignette option does nothing");
        return;
    }
    let stub = match callhook::after_stub(built) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "screen effects: no return stub, the vignette option does nothing");
            return;
        }
    };
    BASE.store(base, Ordering::Release);
    RETURN_STUB.store(stub, Ordering::Release);
    // SAFETY: the caller's promise; the bytes are checked to be that call first.
    match unsafe { callhook::redirect_call(base + BUILD_CALL_SITE, base + BUILDER, building) } {
        Ok(()) => tracing::info!("screen effects: hook installed (F10, vignette)"),
        Err(e) => tracing::warn!(error = %e, "screen effects: not hooked, the vignette option does nothing"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values() -> Vec<f32> {
        (0..0x580).map(|i| i as f32 * 0.25 + 3.0).collect()
    }

    #[test]
    fn only_the_vignettes_values_change_and_all_come_back() {
        let before = values();
        let mut now = before.clone();
        let mut saved = Vec::new();
        // SAFETY: an array holding every index named.
        unsafe { neutralise(now.as_mut_ptr(), VIGNETTE, &mut saved) };
        assert_eq!(before.iter().zip(&now).filter(|(a, b)| a != b).count(), 31);
        // SAFETY: as above.
        unsafe { put_back(now.as_mut_ptr(), &mut saved) };
        assert_eq!(now, before);
        assert!(saved.is_empty());
    }

    #[test]
    fn each_vignette_of_a_table_is_dropped() {
        let mut table = [0xAAu8; 0x110];
        // SAFETY: a table's size.
        unsafe { drop_vignettes(table.as_mut_ptr()) };
        for n in 0..4 {
            let entry = 0x10 + n * 0x40;
            assert_eq!(table[entry + 0x18..entry + 0x20], [0; 8]);
            assert_eq!(table[entry + 0x30..entry + 0x34], [0; 4]);
        }
        assert_eq!(table.iter().filter(|&&b| b == 0).count(), 4 * 12);
    }
}
