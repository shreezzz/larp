//! The title's screen effects that can be turned off, build 1.0.2.1 only:
//! the settings' `vignette`, `film_grain` and `lens_flares` rows.
//!
//! Once a frame the title builds its post-processing settings from the
//! frame's time-of-day values (one `f32` a variable) and the vignettes asked
//! for that frame. The one call that does it is redirected: with an effect
//! off, its values are made the ones that do nothing before it, and when it
//! returns they are put back, so nothing else the title does with them
//! changes: the values, and the vignettes asked for, which the title is not
//! known to ask for anew each frame (off and on again in one run has them
//! as they were). No shader is touched, so a change shows at once.
//!
//! Made to do nothing:
//! - the vignette: `postfx_vignette_intensity` 0 and the requested vignettes
//!   dropped; and the screen gradient (`postfx_grad_*`, the darkened top,
//!   bottom and sides) white, which is its default;
//! - the film grain: `postfx_noise` 0, which is its default (what the title
//!   itself has where no time of day gives it one);
//! - the lens flares: `postfx_lens_flares_intensity` 0.
//!
//! How a variable's index is known: the title's table of them (0x1465d9a20,
//! 24 bytes a variable: its index, its name's hash, its default) has the
//! name's hash at that index, and the builder reads the value at that index
//! itself (`VALUES + 4 * index`). The grain and the flares were not yet
//! watched in game with their rows off, which their rows say.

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

/// `postfx_noise`.
const FILM_GRAIN: &[Neutral] = &[(0x28f, 1, 0.0)];
/// `postfx_lens_flares_intensity`.
const LENS_FLARES: &[Neutral] = &[(0x33c, 1, 0.0)];

/// A screen effect of the title's with a row of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    Vignette,
    FilmGrain,
    LensFlares,
}

impl Effect {
    pub const ALL: [Effect; 3] = [Effect::Vignette, Effect::FilmGrain, Effect::LensFlares];

    /// The variables that leave it out, and their values.
    const fn neutral(self) -> &'static [Neutral] {
        match self {
            Effect::Vignette => VIGNETTE,
            Effect::FilmGrain => FILM_GRAIN,
            Effect::LensFlares => LENS_FLARES,
        }
    }
}

/// Whether each effect is left out, by its place in [`Effect::ALL`].
static OFF: [AtomicBool; 3] = [AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)];
static BASE: AtomicUsize = AtomicUsize::new(0);
static RETURN_STUB: AtomicUsize = AtomicUsize::new(0);

/// What [`drop_vignettes`] writes over in one vignette: whether it is
/// enabled (+0x18) and its strength (+0x30).
type Dropped = (u64, f32);

/// While the builder runs: what to put back when it returns.
struct UnderWay {
    /// Where the builder returns to.
    back: u64,
    values: Vec<(usize, f32)>,
    /// Each table's four vignettes as the title had them, if they were
    /// dropped.
    vignettes: Option<[[Dropped; 4]; 2]>,
}

thread_local! {
    static UNDER_WAY: RefCell<UnderWay> = const { RefCell::new(UnderWay { back: 0, values: Vec::new(), vignettes: None }) };
}

/// An effect's option: `off` leaves it out; else it is as the title draws
/// it, which is every effect's default.
pub fn set(effect: Effect, off: bool) {
    OFF[effect as usize].store(off, Ordering::Release);
}

/// Whether an effect is left out.
pub fn is_off(effect: Effect) -> bool {
    OFF[effect as usize].load(Ordering::Acquire)
}

/// The effects of `off` (by their place in [`Effect::ALL`]) that are left
/// out.
fn left_out(off: [bool; 3]) -> impl Iterator<Item = Effect> {
    Effect::ALL.into_iter().filter(move |&e| off[e as usize])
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
/// no strength. Returns what they were, for [`restore_vignettes`].
///
/// # Safety
/// `table` is a vignette table, 0x110 bytes.
unsafe fn drop_vignettes(table: *mut u8) -> [Dropped; 4] {
    let mut were = [(0, 0.0); 4];
    for (n, was) in were.iter_mut().enumerate() {
        // SAFETY: the four entries lie inside the caller's table.
        unsafe {
            let entry = table.add(0x10 + n * 0x40);
            *was = (entry.add(0x18).cast::<u64>().read_unaligned(), entry.add(0x30).cast::<f32>().read_unaligned());
            entry.add(0x18).cast::<u64>().write_unaligned(0);
            entry.add(0x30).cast::<f32>().write_unaligned(0.0);
        }
    }
    were
}

/// A table's four vignettes as they were before [`drop_vignettes`].
///
/// # Safety
/// `table` is a vignette table, 0x110 bytes.
unsafe fn restore_vignettes(table: *mut u8, were: &[Dropped; 4]) {
    for (n, &(enabled, strength)) in were.iter().enumerate() {
        // SAFETY: the four entries lie inside the caller's table.
        unsafe {
            let entry = table.add(0x10 + n * 0x40);
            entry.add(0x18).cast::<u64>().write_unaligned(enabled);
            entry.add(0x30).cast::<f32>().write_unaligned(strength);
        }
    }
}

/// Before the builder: each effect that is off made to do nothing.
unsafe extern "C" fn building(regs: *mut Regs) {
    let off = Effect::ALL.map(is_off);
    let base = BASE.load(Ordering::Acquire);
    let values = (base + VALUES) as *mut f32;
    let stub = RETURN_STUB.load(Ordering::Acquire);
    if off == [false; 3] || stub == 0 {
        return;
    }
    UNDER_WAY.with_borrow_mut(|under_way| {
        // SAFETY: the title's array and tables, of the build `install` checked;
        // `regs` is `callhook`'s saved registers, whose `ret` may be replaced
        // with a stub of its own.
        unsafe {
            for effect in left_out(off) {
                neutralise(values, effect.neutral(), &mut under_way.values);
            }
            if off[Effect::Vignette as usize] {
                under_way.vignettes = Some(VIGNETTE_TABLES.map(|table| drop_vignettes((base + table) as *mut u8)));
            }
            under_way.back = (*regs).ret;
            (*regs).ret = stub as u64;
        }
    });
}

/// The builder returned: the title's values back, and on to its caller.
unsafe extern "C" fn built(_rax: u64, back_to: *mut u64) {
    UNDER_WAY.with_borrow_mut(|under_way| {
        let base = BASE.load(Ordering::Acquire);
        // SAFETY: what `building` kept on this thread; `back_to` is the
        // stub's slot for the return address.
        unsafe {
            put_back((base + VALUES) as *mut f32, &mut under_way.values);
            if let Some(were) = under_way.vignettes.take() {
                for (table, were) in VIGNETTE_TABLES.into_iter().zip(&were) {
                    restore_vignettes((base + table) as *mut u8, were);
                }
            }
            *back_to = under_way.back;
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
        tracing::warn!("screen effects: not for this build, the vignette, film grain and lens flares options do nothing");
        return;
    }
    let stub = match callhook::after_stub(built) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "screen effects: no return stub, the vignette, film grain and lens flares options do nothing");
            return;
        }
    };
    BASE.store(base, Ordering::Release);
    RETURN_STUB.store(stub, Ordering::Release);
    // SAFETY: the caller's promise; the bytes are checked to be that call first.
    match unsafe { callhook::redirect_call(base + BUILD_CALL_SITE, base + BUILDER, building) } {
        Ok(()) => tracing::info!("screen effects: hook installed (F10: vignette, film grain, lens flares)"),
        Err(e) => tracing::warn!(error = %e, "screen effects: not hooked, the vignette, film grain and lens flares options do nothing"),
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
    fn each_effect_changes_its_own_variables_and_no_other_effects() {
        let before = values();
        let mut changed_by_any = Vec::new();
        for effect in Effect::ALL {
            let mut now = before.clone();
            let mut saved = Vec::new();
            // SAFETY: an array holding every index named.
            unsafe { neutralise(now.as_mut_ptr(), effect.neutral(), &mut saved) };
            let changed: Vec<usize> = (0..now.len()).filter(|&i| now[i] != before[i]).collect();
            assert!(!changed.is_empty(), "{effect:?} changes nothing");
            for i in &changed {
                assert!(!changed_by_any.contains(i), "{effect:?} shares variable {i:#x}");
            }
            changed_by_any.extend(changed);
            // SAFETY: as above.
            unsafe { put_back(now.as_mut_ptr(), &mut saved) };
            assert_eq!(now, before, "{effect:?}");
        }
    }

    #[test]
    fn the_grain_and_the_flares_are_one_variable_each_made_zero() {
        // postfx_noise and postfx_lens_flares_intensity, as the title's
        // table of variables has them.
        assert_eq!(Effect::FilmGrain.neutral(), &[(0x28f, 1, 0.0)]);
        assert_eq!(Effect::LensFlares.neutral(), &[(0x33c, 1, 0.0)]);
    }

    #[test]
    fn several_effects_off_together_all_come_back() {
        let before = values();
        let mut now = before.clone();
        let mut saved = Vec::new();
        let off = [true, false, true];
        assert_eq!(left_out(off).collect::<Vec<_>>(), [Effect::Vignette, Effect::LensFlares]);
        for effect in left_out(off) {
            // SAFETY: an array holding every index named.
            unsafe { neutralise(now.as_mut_ptr(), effect.neutral(), &mut saved) };
        }
        assert_eq!(now[0x33c], 0.0);
        assert_eq!(now[0x28f], before[0x28f], "the grain stays");
        // SAFETY: as above.
        unsafe { put_back(now.as_mut_ptr(), &mut saved) };
        assert_eq!(now, before);
        assert_eq!(left_out([false; 3]).count(), 0, "nothing is left out by default");
    }

    #[test]
    fn every_effect_is_drawn_until_its_option_says_off() {
        // The statics start as the title draws it; `set` is the only writer.
        for (n, effect) in Effect::ALL.into_iter().enumerate() {
            assert_eq!(effect as usize, n);
        }
        assert_eq!(OFF.len(), Effect::ALL.len());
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

    #[test]
    fn the_vignettes_dropped_come_back_as_the_title_had_them() {
        // Off for a frame and on again in one run (#3953's review): the
        // title's vignettes are there again, each its own.
        let mut table: Vec<u8> = (0..0x110u32).map(|i| (i * 7 + 1) as u8).collect();
        let before = table.clone();
        // SAFETY: a table's size.
        let were = unsafe { drop_vignettes(table.as_mut_ptr()) };
        assert_ne!(table, before);
        assert_eq!(were[1].0, u64::from_le_bytes(before[0x68..0x70].try_into().unwrap()));
        // SAFETY: as above.
        unsafe { restore_vignettes(table.as_mut_ptr(), &were) };
        assert_eq!(table, before);
    }
}
