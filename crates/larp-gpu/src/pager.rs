//! The layer's allocator of streamed memory, in place of the title's pager.
//!
//! **What it replaces.** The title's pager hands streamed resources
//! address ranges in two windows (A for the CPU, B for the GPU) and
//! maps pool pages under them with page-mapping calls on its own copy
//! queue. Here the windows are one
//! arena of ordinary title memory, write-watched like any plain reservation
//! (`crate::watch`), and nothing is mapped or unmapped in it: the
//! front end replaces the pager's entry points whole (`apps/larp`
//! `hooks::stream_pager`) and they call this module. `xmem_pager_init`
//! publishes the arena as both windows, so every address the title derives
//! from them (window B to A and back) is the arena address itself; the
//! title's own windows stay reserved and idle.
//!
//! **The arena.** A reservation of the window's size in the title's own
//! window's address range, made by the runtime as the title's plain
//! reservations are (`larp_hle` xmem `XMemVirtualAlloc`, registered in
//! `crate::regions`). Its pages are committed where the title's pager
//! mapped pool pages and decommitted where it unmapped them: a block's
//! first pages, as many as its chunk's size rounded to 64 KiB (the title
//! maps no more of a block), and a small page, at the hand-out; all of them
//! when the block or the emptied small page goes back to the free ones
//! (one a storage read still writes: when it leaves its rest). So what the
//! process has committed of the arena is what is handed out, and a title
//! or layer access to memory given back faults as it would on the console
//! once the unmap ran, where it read whatever the next owner wrote. The
//! layer's own reads of title memory at an address it holds from before a
//! release go through the kernel and fail there (`crate::safecopy`). Two
//! of its accesses come after the recording. The rectangle expansion
//! (`crate::draw`) reads its vertices at the submission: a streamed
//! buffer's only where a pipeline got no rectangle stage and its vertex
//! buffer is a piece (the pieces' line counts those reads). It reads a
//! piece's system copy with a copy that fails instead of faulting
//! (`crate::safecopy` `copy_known`): a page decommitted by then leaves the
//! rectangles zeroed and not drawn (counted in the pieces' line), and one
//! handed out again holds the next owner's bytes, as on the console. A
//! read-back's rows (`crate::host` `read_backs`) are written to the
//! address of the title's buffer object, which for a streamed buffer is
//! its piece's and no memory at all (`crate::pieces`).
//!
//! **The shapes.** As the title's pager hands them out:
//! - A chunk of over 61441 bytes gets a block of its own: 64 KiB pages, a
//!   power of two of them, aligned to the block's size, from a buddy
//!   allocator over the arena's pages ([`Buddy`]); the lowest free address
//!   that fits is taken.
//! - A smaller chunk gets 4 KiB slots in a small page (one 64 KiB page of 16
//!   slots); a chunk of the CPU (a resource map's virtual chunk) and one of
//!   the GPU (a physical chunk) never share a page. The first run of free
//!   slots that fits is taken, in the lowest page that has one.
//! - A map with a page count (`small_pages`, the trim of its last virtual
//!   chunk) gives back all of that chunk but its first slots: its page
//!   becomes a small page whose first `small_pages` slots stay handed out.
//!
//! **The budget.** The title's counter `g_mem_stream_pool_used` is kept as
//! the title's pager keeps it, under the title's own lock
//! (`g_xmem_pager_lock`, through the title's lock functions): a block adds
//! its chunk's size rounded to 64 KiB at the map's success, a new small
//! page adds 64 KiB, a small page emptied takes it back. A map whose
//! estimate does not fit under `g_mem_stream_pool_budget` is refused and
//! sets `g_mem_stream_starved`; a new small page is refused when the
//! counter stands at the budget. The peak is kept. This module keeps its
//! own count from what it holds, for the frame line beside the title's.
//!
//! **The GPU side.** Nothing of the arena is on the card: a buffer whose
//! memory lies in it has a piece of the layer's buffers (`crate::pieces`),
//! made from its bytes there and released when the memory comes back here
//! (a block, a small page's slots), and the ray-tracing structures named
//! in that memory end with it (`crate::rt::released`). Mip levels hold no
//! range of the arena: they are held under handles (`crate::mips`). A
//! loaded texture's bytes come with its chunk and go to the card under a
//! handle at the place; the pages that hold nothing else stay handed out
//! and committed, their content given up (`crate::streamed::placed`). Where
//! the title's pager would have unmapped pages of window B, the texture
//! events hear it (`crate::texevents::unmapped`).
//!
//! **Reads in flight.** The title's pager counts a block's users: a storage
//! read into a block holds it from its enqueue to its batch's poll, so a
//! block released meanwhile is not handed out again until the read is done.
//! Here a block or an emptied small page that a read the layer serves still
//! writes ([`install`]'s question, answered by the storage queue) rests
//! until it does not, and is looked at again before the next block is taken.
//! The title's count leaves at the release, as the title's does.
//!
//! **Checks.** A wrong hand-out corrupts memory silently. Every hand-out is
//! taken from free space only, so two live ones cannot overlap; every
//! release is checked against what is live there (a block of that shape, or
//! slots all handed out), and one that does not match is refused and said
//! loudly ([`breach`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering::{self, Relaxed}};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

/// The pager's page and a small page's slot.
pub const PAGE: usize = 64 << 10;
const SLOT: usize = 4 << 10;
/// The smallest chunk that gets a block of its own (the title's
/// `xmem_pager_alloc_resource_map`: a chunk of 0 to 61441 bytes gets slots).
const BIG: u64 = 61442;
/// Orders of the buddy allocator: blocks of 1 to 2^MAX_ORDER pages.
const MAX_ORDER: usize = 20;

/// Where the title keeps what the allocator works with: offsets resolved to
/// addresses in its image.
#[derive(Clone, Copy, Debug)]
pub struct Title {
    /// `g_xmem_pager_lock` and the title's functions that take and give
    /// it (`fn(&lock)`).
    pub lock: usize,
    pub lock_fn: usize,
    pub unlock_fn: usize,
    /// `g_mem_stream_pool_used`, `g_mem_stream_pool_budget` (eight bytes
    /// each), `g_mem_stream_starved` (a byte) and the peak of the used
    /// count (eight bytes).
    pub used: usize,
    pub budget: usize,
    pub starved: usize,
    pub peak: usize,
    /// `g_mem_stream_category_budgets`: [`CATEGORIES`] budgets of eight
    /// bytes each.
    pub categories: usize,
}

/// The title's streaming categories, each with a budget of its own.
const CATEGORIES: usize = 10;

/// Where the title keeps the allocator's lock and counters ([`install`]).
static TITLE: OnceLock<Title> = OnceLock::new();
/// The pool budget the launch asked for, in bytes; 0 for the title's own
/// ([`install`], [`lower_budget`]).
static ASKED: AtomicU64 = AtomicU64::new(0);
/// Whether a storage read the layer serves, not finished, writes `[at, at +
/// len)` (`larp_hle` dstorage `destination_in_flight`).
static IN_FLIGHT: OnceLock<fn(usize, usize) -> bool> = OnceLock::new();
/// The arena's start and length, from [`open`].
static ARENA: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
/// The length of the reservation [`open`] was given, which the title is told as its windows'
/// size (the arena is its whole 64 KiB pages).
static RESERVED: AtomicUsize = AtomicUsize::new(0);

/// Whether any of `[at, at + len)` lies in the address range of streamed memory: the
/// reservation published as the pager's windows, `[base, base + its size)` as the title tests
/// an address against them (false before [`open`]). No buffer of `crate::rt` that holds
/// ray-tracing structures has a card range that meets it, so a structure's card address is
/// never a prebuilt structure's title address, nor an address the title would rebase as one
/// of its windows'.
pub(crate) fn meets_window(at: u64, len: u64) -> bool {
    let (base, size) = (ARENA[0].load(Relaxed) as u64, RESERVED.load(Relaxed) as u64);
    size != 0 && at < base + size && base < at.saturating_add(len.max(1))
}

/// Whether `[at, at + len)` lies in the arena (none before [`open`]).
pub(crate) fn in_arena(at: usize, len: usize) -> bool {
    let (base, size) = (ARENA[0].load(Relaxed), ARENA[1].load(Relaxed));
    size != 0 && at >= base && at.checked_add(len).is_some_and(|end| end <= base + size)
}

/// The front end replaced the pager's entry points; `title` is where the
/// title keeps its lock and counters, `in_flight` whether a storage read
/// still writes a range, `budget` the pool budget the launch asked for in
/// place of the title's ([`lower_budget`]). Call before the title runs.
pub fn install(title: Title, in_flight: fn(usize, usize) -> bool, budget: Option<u64>) {
    let _ = TITLE.set(title);
    let _ = IN_FLIGHT.set(in_flight);
    ASKED.store(budget.unwrap_or(0), Relaxed);
}

/// The pool budget to lower the title's to: the launch's own where it asked
/// for one, else — on a card whose dedicated memory is under 10 GiB — a
/// third of the smaller of that and the process's current card budget,
/// else none (the title's stands). The classification is by the adapter's
/// physical memory, not the process budget (which moves with other
/// processes and `--card-budget`): a large card under pressure is not a
/// small card. The title's budgets are sized for a console's memory and
/// it asks the system nothing, so on an 8 GB card the unasked-for budget
/// streams past what the card can hold beside the title's other memory
/// and the layer's own heaps; a third leaves that memory its room while
/// staying near the 2500 MB the setup guide recommends there.
/// [`lower_budget`] still only ever lowers.
fn auto_stream_budget(asked: u64, process_budget: u64, physical: u64) -> u64 {
    if asked != 0 {
        return asked;
    }
    if physical == 0 || physical >= (10 << 30) {
        return 0;
    }
    (process_budget.min(physical) / 3) & !0xFFFF
}

/// Where the title's pool budget came from: [`BUDGET_TITLES`] until
/// [`lower_budget`] lowers it.
static BUDGET_FROM: AtomicU8 = AtomicU8::new(BUDGET_TITLES);
const BUDGET_TITLES: u8 = 0;
const BUDGET_ASKED: u8 = 1;
const BUDGET_AUTO: u8 = 2;

/// [`BUDGET_FROM`] in words, for the refusal line.
fn budget_from(from: u8) -> &'static str {
    match from {
        BUDGET_ASKED => "asked for at launch",
        BUDGET_AUTO => "automatic for this card's memory",
        _ => "the title's own",
    }
}

/// The budget the launch asked for (`larp run --stream-budget`) takes
/// the place of the title's, with the category budgets lowered in its
/// ratio. Where the launch asked for none and the adapter's dedicated
/// memory is under 10 GiB, a third of the smaller of that and the
/// process's card budget is asked for instead ([`auto_stream_budget`]).
///
/// The title's budgets are constants its graphics init sets by the console
/// it sees (`xmem_set_stream_budgets`: the pool's and one for each
/// category), sized for a console's memory; it asks the system nothing.
/// The card's memory the layer takes for streamed textures and buffers
/// follows what the title streams, so a card with less memory than the
/// console needs the title to stream less, and the budgets are the title's
/// own means for that: its fit lowers the level caps of the lowest
/// priority owners of a category that is over its budget, and a hand-out
/// past the pool's is refused. Lowering the pool's alone would refuse
/// loads without telling the fit what to thin, hence the categories.
///
/// Called from [`open`]: the title's init calls the pager's init right
/// after it has set the budgets and has read the pool's for nothing but
/// that call's arguments, and no hand-out comes before it. A budget is a
/// multiple of 64 KiB, as the title counts its use (a small page is
/// refused where the use equals the budget). Only lower: one at or above
/// the title's leaves the title's.
/// Minimum per-category cap preserved when lowering the title's stream budget:
/// categories at or below this size keep their original cap so small critical
/// pools (metadata, small textures/props) are not crushed into refusal storms,
/// with the delta deducted proportionally from larger categories so the sum of
/// all category budgets never exceeds uniform scaling.
const CATEGORY_FLOOR: u64 = 32 << 20;

/// Scales the title's `CATEGORIES` budgets when lowering the pool budget from
/// `own` to `asked` (`asked < own`), preserving each category up to
/// [`CATEGORY_FLOOR`] (capped at its original budget) whenever the larger
/// categories have enough headroom above the floor to absorb the difference.
fn scale_category_budgets(own: u64, asked: u64, orig: &[u64; CATEGORIES]) -> [u64; CATEGORIES] {
    let mut scaled = [0u64; CATEGORIES];
    if own == 0 || asked == 0 {
        return scaled;
    }
    for i in 0..CATEGORIES {
        scaled[i] = ((u128::from(orig[i]) * u128::from(asked) / u128::from(own)) as u64) & !0xFFFF;
    }
    let mut out = scaled;
    let mut extra: u128 = 0;
    let mut headroom: u128 = 0;
    for i in 0..CATEGORIES {
        let floor = (orig[i] & !0xFFFF).min(CATEGORY_FLOOR).min(asked & !0xFFFF);
        if out[i] < floor {
            extra += u128::from(floor - out[i]);
            out[i] = floor;
        } else {
            headroom += u128::from(out[i] - floor);
        }
    }
    if extra == 0 {
        return out;
    }
    if headroom < extra {
        return scaled;
    }
    for i in 0..CATEGORIES {
        let floor = (orig[i] & !0xFFFF).min(CATEGORY_FLOOR).min(asked & !0xFFFF);
        let avail = out[i].saturating_sub(floor);
        if avail > 0 {
            let cut = ((u128::from(avail) * extra).div_ceil(headroom) as u64 + 0xFFFF) & !0xFFFF;
            out[i] -= cut.min(avail);
        }
    }
    out
}

fn lower_budget() {
    let asked = ASKED.load(Relaxed) & !0xFFFF;
    let from = if asked != 0 { BUDGET_ASKED } else { BUDGET_AUTO };
    let source = if asked != 0 { "--stream-budget" } else { "auto for this card's memory" };
    let physical = crate::host::host().map_or(0, |h| h.adapter_memory());
    let process = crate::cardmem::figures().map_or(0, |f| f.budget);
    let asked = auto_stream_budget(asked, process, physical);
    if asked == 0 {
        return;
    }
    let t = title();
    // SAFETY: the title's pool budget, eight bytes in its mapped image.
    let own = unsafe { (t.budget as *const u64).read_volatile() };
    if own == 0 || asked >= own {
        tracing::warn!(
            asked_mb = asked >> 20,
            title_mb = own >> 20,
            "streamed memory: the budget asked for ({}) is not below the title's, which stays",
            source
        );
        return;
    }
    let mut orig = [0u64; CATEGORIES];
    for (i, slot) in orig.iter_mut().enumerate() {
        let at = (t.categories + i * 8) as *const u64;
        // SAFETY: the title's ten budgets, eight bytes each, in its mapped
        // image; its init thread is in the pager's init and nothing reads
        // them before a hand-out.
        *slot = unsafe { at.read_volatile() };
    }
    let lowered = scale_category_budgets(own, asked, &orig);
    let mut categories = [[0u64; 2]; CATEGORIES];
    for (i, c) in categories.iter_mut().enumerate() {
        let at = (t.categories + i * 8) as *mut u64;
        c[0] = orig[i];
        c[1] = lowered[i];
        // SAFETY: the title's ten budgets, eight bytes each, in its mapped
        // image; its init thread is in the pager's init and nothing reads
        // them before a hand-out.
        unsafe { at.write_volatile(c[1]) };
    }
    // SAFETY: the title's pool budget, as above.
    unsafe { (t.budget as *mut u64).write_volatile(asked) };
    BUDGET_FROM.store(from, Relaxed);
    let mb = |i: usize| categories.iter().map(|c| format!("{:.1}", c[i] as f64 / 1048576.0)).collect::<Vec<_>>().join(", ");
    tracing::info!(
        "streamed memory: the title's pool budget lowered from {} MB to {} MB ({}), its category budgets from {} MB to {} MB",
        own >> 20,
        asked >> 20,
        source,
        mb(0),
        mb(1)
    );
}

/// The arena `[base, base + len)` was reserved (in place of
/// `xmem_pager_init`): hand-outs come from it from now on.
pub fn open(base: usize, len: usize) {
    let pages = (len / PAGE) as u32;
    RESERVED.store(len, Relaxed);
    ARENA[0].store(base, Relaxed);
    ARENA[1].store(pages as usize * PAGE, Relaxed);
    *state() = Some(State::new(base, pages));
    lower_budget();
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{:#x}", pages as usize * PAGE),
        "streamed memory: the layer's allocator serves the pager's hand-outs from this arena (both of the pager's \
         windows)"
    );
    // A structure buffer made before the range was known may meet it (counted).
    crate::rt::window_opened(base as u64, len as u64);
}

/// The arena of `len` bytes could not be reserved: the pager's windows
/// stay unset (said).
pub fn not_reserved(len: usize) {
    tracing::error!(
        len = format_args!("{len:#x}"),
        "streamed memory: the arena could not be reserved; the pager's windows stay unset"
    );
}

fn title() -> &'static Title {
    TITLE.get().expect("the allocator is installed before the title runs")
}

/// The title's lock, held while this lives.
struct Locked(&'static Title);

impl Locked {
    fn take() -> Locked {
        let t = title();
        // SAFETY: the title's lock function on its lock, as its pager calls it.
        let lock: extern "system" fn(usize) = unsafe { std::mem::transmute(t.lock_fn) };
        lock(t.lock);
        Locked(t)
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        // SAFETY: as above.
        let unlock: extern "system" fn(usize) = unsafe { std::mem::transmute(self.0.unlock_fn) };
        unlock(self.0.lock);
    }
}

impl Locked {
    fn used(&self) -> u64 {
        // SAFETY: the title's counter, eight bytes in its image; written
        // under the lock this holds.
        unsafe { (self.0.used as *const u64).read_volatile() }
    }
    fn set_used(&self, v: u64) {
        // SAFETY: as above.
        unsafe { (self.0.used as *mut u64).write_volatile(v) }
    }
    fn budget(&self) -> u64 {
        // SAFETY: as above.
        unsafe { (self.0.budget as *const u64).read_volatile() }
    }
    fn starve(&self) {
        // SAFETY: the title's flag, a byte in its image.
        unsafe { (self.0.starved as *mut u8).write_volatile(1) }
    }
    fn peak(&self) {
        let used = self.used();
        // SAFETY: the title's peak, eight bytes in its image.
        unsafe {
            let peak = self.0.peak as *mut u64;
            if peak.read_volatile() < used {
                peak.write_volatile(used);
            }
        }
    }
}

/// What a block was handed out for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// A resource map's virtual chunk: the CPU's.
    Cpu,
    /// A physical chunk: the GPU's.
    Gpu,
}

#[derive(Clone, Copy, Debug)]
struct Block {
    order: u8,
    kind: Kind,
    /// Its first pages that are committed: its chunk's.
    committed: u32,
}

/// A small page: whether it holds GPU chunks, and which of its 16 slots are
/// handed out.
#[derive(Clone, Copy, Debug)]
struct Small {
    gpu: bool,
    used: u16,
}

/// The longest run of free slots in a small page's bitmap: its start and
/// length.
fn longest_free(used: u16) -> (u32, u32) {
    let (mut best, mut at, mut run) = ((0, 0), 0, 0);
    for slot in 0..16 {
        if used >> slot & 1 == 0 {
            if run == 0 {
                at = slot;
            }
            run += 1;
            if run > best.1 {
                best = (at, run);
            }
        } else {
            run = 0;
        }
    }
    best
}

/// The first run of `n` free slots in a small page's bitmap.
fn first_fit(used: u16, n: u32) -> Option<u32> {
    let mask = ((1u32 << n) - 1) as u16;
    (0..=16 - n).find(|&slot| used & (mask << slot) == 0)
}

/// The buddy allocator over the arena's pages: free blocks by order, each
/// at a page aligned to its size.
struct Buddy {
    free: Vec<BTreeSet<u32>>,
}

impl Buddy {
    fn new(pages: u32) -> Buddy {
        let mut free = vec![BTreeSet::new(); MAX_ORDER + 1];
        let mut at = 0u32;
        while at < pages {
            let order = (0..=MAX_ORDER as u32)
                .rev()
                .find(|&k| at % (1 << k) == 0 && at as u64 + (1u64 << k) <= pages as u64)
                .unwrap_or(0);
            free[order as usize].insert(at);
            at += 1 << order;
        }
        Buddy { free }
    }

    /// A block of 2^`order` pages: the lowest free one that fits.
    fn take(&mut self, order: usize) -> Option<u32> {
        let (mut k, at) =
            (order..=MAX_ORDER).filter_map(|k| Some((k, *self.free[k].first()?))).min_by_key(|&(_, at)| at)?;
        self.free[k].remove(&at);
        while k > order {
            k -= 1;
            self.free[k].insert(at + (1 << k));
        }
        Some(at)
    }

    fn give(&mut self, mut at: u32, mut order: usize) {
        while order < MAX_ORDER {
            let buddy = at ^ (1 << order);
            if !self.free[order].remove(&buddy) {
                break;
            }
            at = at.min(buddy);
            order += 1;
        }
        self.free[order].insert(at);
    }
}

/// The order of the block for `bytes`: the power of two of pages that holds
/// them.
fn order_for(bytes: u64) -> usize {
    let pages = bytes.div_ceil(PAGE as u64).max(1);
    pages.next_power_of_two().trailing_zeros() as usize
}

fn round64k(bytes: u64) -> u64 {
    bytes.wrapping_add(0xFFFF) & !0xFFFF
}

struct State {
    base: usize,
    pages: u32,
    buddy: Buddy,
    /// Live blocks by first page.
    blocks: BTreeMap<u32, Block>,
    /// Small pages by page, and per class (CPU 0, GPU 1) and longest free
    /// run (1 to 16) the pages that have it.
    small: BTreeMap<u32, Small>,
    runs: [[BTreeSet<u32>; 17]; 2],
    /// Blocks given back while a storage read still wrote them (first
    /// page, order and committed pages): free again once it does not
    /// ([`State::settle`]).
    resting: Vec<(u32, usize, u32)>,
    /// What is handed out, by the allocator's own count: blocks of chunks
    /// (their chunks' bytes rounded to 64 KiB), small pages (64 KiB each).
    counted: u64,
}

/// Settles resting blocks in place, keeping the vector's allocation for later waits.
fn settle_resting(
    resting: &mut Vec<(u32, usize, u32)>,
    mut written: impl FnMut(u32, usize) -> bool,
    mut release: impl FnMut(u32, usize, u32),
) {
    let mut i = 0;
    while i < resting.len() {
        let (page, order, committed) = resting[i];
        if written(page, order) {
            i += 1;
        } else {
            // Resting ranges are independent; their order does not affect release.
            resting.swap_remove(i);
            release(page, order, committed);
        }
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

impl State {
    fn new(base: usize, pages: u32) -> State {
        State {
            base,
            pages,
            buddy: Buddy::new(pages),
            blocks: BTreeMap::new(),
            small: BTreeMap::new(),
            runs: std::array::from_fn(|_| std::array::from_fn(|_| BTreeSet::new())),
            resting: Vec::new(),
            counted: 0,
        }
    }

    fn address(&self, page: u32) -> usize {
        self.base + page as usize * PAGE
    }

    /// The arena page of `address`, if it lies in the arena.
    fn page_of(&self, address: usize) -> Option<u32> {
        let off = address.checked_sub(self.base)?;
        let page = (off / PAGE) as u32;
        (page < self.pages).then_some(page)
    }

    /// Whether a storage read still writes the block of 2^`order` pages at
    /// `page`. Asks the scheduler's destination index with the allocator's
    /// lock held: counted, with its time.
    fn written(&self, page: u32, order: usize) -> bool {
        Self::written_at(self.base, page, order)
    }

    fn written_at(base: usize, page: u32, order: usize) -> bool {
        let Some(f) = IN_FLIGHT.get() else { return false };
        let started = std::time::Instant::now();
        let written = f(base + page as usize * PAGE, PAGE << order);
        add(IN_FLIGHT_ASKS, 1);
        add(IN_FLIGHT_NS, started.elapsed().as_nanos() as u64);
        written
    }

    /// A block nothing holds any more, its first `committed` pages
    /// committed, goes back to the free ones and its pages to the system,
    /// unless a storage read still writes it: then it rests as it is.
    fn give(&mut self, page: u32, order: usize, committed: u32) {
        if self.written(page, order) {
            self.resting.push((page, order, committed));
            add(RESTED, 1);
        } else {
            self.decommit(page, committed);
            self.buddy.give(page, order);
        }
    }

    /// The resting blocks whose reads are done go back to the free ones.
    fn settle(&mut self) {
        let base = self.base;
        let (resting, buddy) = (&mut self.resting, &mut self.buddy);
        settle_resting(
            resting,
            |page, order| Self::written_at(base, page, order),
            |page, order, committed| {
                Self::decommit_at(base, page, committed);
                buddy.give(page, order);
            },
        );
    }

    /// Commits `pages` pages from `page`, which a hand-out takes from the
    /// free ones (none of them committed); false if the host refused.
    fn commit(&self, page: u32, pages: u32) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        let _zone = larp_tracy::zone_fine!("streamed: arena pages committed");
        let started = std::time::Instant::now();
        let (at, len) = (self.address(page), pages as usize * PAGE);
        // SAFETY: inside the arena's reservation, which is ours.
        let done = unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) };
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if done.is_null() {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to commit pages of the arena; the hand-out is refused"
            );
            return false;
        }
        add(COMMITS, 1);
        COMMITTED.fetch_add(len as u64, Relaxed);
        true
    }

    /// The `pages` committed pages from `page`, of a block that goes back
    /// to the free ones, go back to the system. Refused (said): they stay
    /// committed and counted, a later hand-out's commit finds them so, and
    /// the count of committed bytes runs high by them from then on.
    fn decommit(&self, page: u32, pages: u32) {
        Self::decommit_at(self.base, page, pages);
    }

    fn decommit_at(base: usize, page: u32, pages: u32) {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
        let _zone = larp_tracy::zone_fine!("streamed: arena pages decommitted");
        let started = std::time::Instant::now();
        let (at, len) = (base + page as usize * PAGE, pages as usize * PAGE);
        // SAFETY: pages of the arena's reservation that nothing is handed
        // out in and no storage read writes (`give`, `settle`).
        let done = unsafe { VirtualFree(at as *mut _, len, MEM_DECOMMIT) } != 0;
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if !done {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to decommit pages of the arena; they stay committed"
            );
            return;
        }
        add(DECOMMITS, 1);
        COMMITTED.fetch_sub(len as u64, Relaxed);
    }

    /// A block that holds `bytes`, handed out as `kind`: it counts `bytes`
    /// (a multiple of 64 KiB).
    fn block(&mut self, bytes: u64, kind: Kind) -> Option<usize> {
        let order = order_for(bytes);
        self.settle();
        let Some(page) = self.buddy.take(order) else {
            refuse(REFUSED_ROOM, round64k(bytes));
            return None;
        };
        let committed = (round64k(bytes) / PAGE as u64) as u32;
        if !self.commit(page, committed) {
            self.buddy.give(page, order);
            refuse(REFUSED_ROOM, round64k(bytes));
            return None;
        }
        self.blocks.insert(page, Block { order: order as u8, kind, committed });
        self.counted += round64k(bytes);
        Some(self.address(page))
    }

    /// Gives back the block at `address` that was handed out as `kind` for
    /// `bytes`: its bytes counted, or None (said) if no such block is live.
    fn unblock(&mut self, address: usize, bytes: u64, kind: Kind, what: &str) -> Option<Block> {
        let page = self.page_of(address).filter(|&p| self.address(p) == address);
        let Some((page, b)) = page.and_then(|p| Some((p, *self.blocks.get(&p)?))) else {
            breach(format_args!("{what}: {address:#x}+{bytes:#x} is no block handed out; nothing is given back"));
            return None;
        };
        if b.kind != kind || (PAGE << b.order) < round64k(bytes) as usize {
            breach(format_args!(
                "{what}: {address:#x}+{bytes:#x} does not match the block handed out there ({:?}, {:#x} bytes); \
                 nothing is given back",
                b.kind,
                PAGE << b.order
            ));
            return None;
        }
        self.blocks.remove(&page);
        self.give(page, b.order as usize, b.committed);
        self.counted = self.counted.saturating_sub(round64k(bytes));
        // The buffers whose memory lies in it have their pieces released, and the
        // ray-tracing structures named in it end.
        crate::pieces::released(address, PAGE << b.order);
        crate::rt::released(address, PAGE << b.order);
        Some(b)
    }

    fn index(&mut self, page: u32, s: Small, on: bool) {
        let run = if s.used == u16::MAX { 0 } else { longest_free(s.used).1 } as usize;
        if run == 0 {
            return;
        }
        let set = &mut self.runs[usize::from(s.gpu)][run];
        if on {
            set.insert(page);
        } else {
            set.remove(&page);
        }
    }

    fn set_small(&mut self, page: u32, s: Small) {
        if let Some(old) = self.small.insert(page, s) {
            self.index(page, old, false);
        }
        self.index(page, s, true);
    }

    /// `n` slots (1 to 16) in a small page of the class, from an existing
    /// page if one has them; a new page adds 64 KiB to the title's count,
    /// unless it stands at the budget.
    fn slots(&mut self, t: &Locked, n: u32, gpu: bool) -> Option<usize> {
        if n <= 15 {
            let found = (n as usize..=16)
                .filter_map(|run| self.runs[usize::from(gpu)][run].first().copied())
                .min();
            if let Some(page) = found {
                let mut s = self.small[&page];
                let slot = first_fit(s.used, n).expect("a page indexed by its longest free run has it");
                s.used |= (((1u32 << n) - 1) as u16) << slot;
                self.set_small(page, s);
                return Some(self.address(page) + slot as usize * SLOT);
            }
        }
        let asked = u64::from(n) * SLOT as u64;
        if t.used() == t.budget() {
            refuse(REFUSED_BUDGET, asked);
            return None;
        }
        self.settle();
        let Some(page) = self.buddy.take(0) else {
            refuse(REFUSED_ROOM, asked);
            return None;
        };
        if !self.commit(page, 1) {
            self.buddy.give(page, 0);
            refuse(REFUSED_ROOM, asked);
            return None;
        }
        t.set_used(t.used() + PAGE as u64);
        self.counted += PAGE as u64;
        self.set_small(page, Small { gpu, used: ((1u32 << n) - 1) as u16 });
        add(SMALL_PAGES, 1);
        Some(self.address(page))
    }

    /// Gives back `n` slots from `address` (the title's
    /// `xmem_pager_free_small`): a page handed out as a one-page block
    /// becomes a small page first, all of its slots handed out; a small page
    /// emptied goes back, and takes 64 KiB from the title's count. Returns the
    /// resulting contiguous free slot run on the touched small-page class.
    fn unslot(&mut self, t: &Locked, address: usize, n: u32, what: &str) -> FreedSlots {
        let Some(page) = self.page_of(address) else {
            breach(format_args!("{what}: {address:#x} is outside the arena; nothing is given back"));
            return FreedSlots::default();
        };
        let slot = ((address - self.address(page)) / SLOT) as u32;
        if n == 0 || slot + n > 16 || address % SLOT != 0 {
            breach(format_args!(
                "{what}: {n} slots from {address:#x} do not lie in one small page; nothing is given back"
            ));
            return FreedSlots::default();
        }
        if !self.small.contains_key(&page) {
            match self.blocks.get(&page) {
                Some(b) if b.order == 0 => {
                    let gpu = b.kind == Kind::Gpu;
                    self.blocks.remove(&page);
                    // Its 64 KiB stay counted, as the small page's.
                    self.set_small(page, Small { gpu, used: u16::MAX });
                    add(MADE_SMALL, 1);
                }
                _ => {
                    breach(format_args!(
                        "{what}: {n} slots from {address:#x}, a page that is no small page; nothing is given back"
                    ));
                    return FreedSlots::default();
                }
            }
        }
        let mut s = self.small[&page];
        let mask = (((1u32 << n) - 1) as u16) << slot;
        if s.used & mask != mask {
            breach(format_args!(
                "{what}: {n} slots from {address:#x}, of which some were not handed out (page {:#06x}); nothing is \
                 given back",
                s.used
            ));
            return FreedSlots::default();
        }
        s.used &= !mask;
        // The buffers whose memory lies in the slots have their pieces
        // released, and the ray-tracing structures named in them end.
        crate::pieces::released(address, (n as usize) << 12);
        crate::rt::released(address, (n as usize) << 12);
        if s.used != 0 {
            self.set_small(page, s);
            return FreedSlots::single(s.gpu, longest_free(s.used).1);
        }
        self.index(page, self.small[&page], false);
        self.small.remove(&page);
        self.give(page, 0, 1);
        t.set_used(t.used().wrapping_sub(PAGE as u64));
        self.counted = self.counted.saturating_sub(PAGE as u64);
        add(SMALL_EMPTIED, 1);
        // The title's pager unmaps it for both processors.
        let at = self.address(page);
        crate::texevents::unmapped(at, PAGE);
        FreedSlots::single(s.gpu, MAX_REUSABLE_SLOTS as u32)
    }
}

/// A chunk of a resource map, 24 bytes from +16: `{source, destination,
/// size}`; the virtual chunks first.
///
/// # Safety
/// `map` is a live resource map with at least `i + 1` chunks.
unsafe fn chunk(map: *mut u8, i: usize) -> *mut u64 {
    // SAFETY: by the contract.
    unsafe { map.add(16 + 24 * i).cast::<u64>() }
}

/// Maximum contiguous slot run that can fit inside an already-charged small
/// page. A 16-slot request (`61441` bytes) always needs a fresh 64 KiB page
/// and therefore waits on [`BUDGET_FREE`] rather than slot releases.
const MAX_REUSABLE_SLOTS: usize = 15;
const REFUSAL_KINDS: usize = 1 + 2 * MAX_REUSABLE_SLOTS;

/// Largest contiguous free slot run left in a small page touched by
/// [`free_map`], split by CPU (`gpu = false`) and GPU (`gpu = true`) class.
#[derive(Clone, Copy, Default)]
struct FreedSlots {
    cpu_run: u32,
    gpu_run: u32,
}

impl FreedSlots {
    fn single(gpu: bool, run: u32) -> Self {
        if gpu {
            Self { cpu_run: 0, gpu_run: run }
        } else {
            Self { cpu_run: run, gpu_run: 0 }
        }
    }

    fn merge(&mut self, other: Self) {
        self.cpu_run = self.cpu_run.max(other.cpu_run);
        self.gpu_run = self.gpu_run.max(other.gpu_run);
    }
}

/// Generation and condvar family woken by [`free_map`] after releasing the
/// title's pager lock. Keeping separate signals for budget headroom and
/// per-class/per-run small-page slot availability stops unrelated slot churn
/// from waking or resetting budget-refused or other-class retries.
struct FreeSignal<const N: usize> {
    generations: [AtomicU64; N],
    waiters: [AtomicUsize; N],
    wait: (Mutex<u64>, Condvar),
}

impl<const N: usize> FreeSignal<N> {
    const fn new() -> Self {
        Self {
            generations: [const { AtomicU64::new(0) }; N],
            waiters: [const { AtomicUsize::new(0) }; N],
            wait: (Mutex::new(0), Condvar::new()),
        }
    }

    fn epoch(&self, idx: usize) -> u64 {
        self.generations[idx].load(Ordering::Acquire)
    }

    fn notify_up_to(&self, count: usize) {
        let limit = count.min(N);
        if limit == 0 {
            return;
        }
        let mut last = 0u64;
        for g in &self.generations[..limit] {
            last = g.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
        }
        if self.waiters[..limit].iter().any(|w| w.load(Ordering::SeqCst) != 0) {
            let mut guard = self.wait.0.lock().unwrap_or_else(|e| e.into_inner());
            *guard = last;
            self.wait.1.notify_all();
        }
    }

    fn wait_timeout_with_hook(
        &self,
        idx: usize,
        epoch: u64,
        backoff: Duration,
        on_enter_wait: impl FnOnce(),
    ) {
        let guard = self.wait.0.lock().unwrap_or_else(|e| e.into_inner());
        let waiter = WaiterGuard::enter(&self.waiters[idx]);
        if self.generations[idx].load(Ordering::SeqCst) == epoch {
            on_enter_wait();
            let (guard, _) = self
                .wait
                .1
                .wait_timeout_while(guard, backoff, |_| self.generations[idx].load(Ordering::Acquire) == epoch)
                .unwrap_or_else(|e| e.into_inner());
            drop(waiter);
            drop(guard);
        } else {
            drop(waiter);
            drop(guard);
        }
    }
}

/// Bumped only when [`free_map`] lowers `g_mem_stream_pool_used` (charged
/// pool bytes returned); used by budget-refused allocations, whole-block
/// refusals, and 16-slot requests that always require a new 64 KiB page.
static BUDGET_FREE: FreeSignal<1> = FreeSignal::new();
/// Bumped per contiguous slot run `1..=15` when a CPU small page releases
/// slots (up to its resulting longest free run) or when budget headroom is
/// freed (all runs `1..=15`, since a new small page can now be allocated).
static CPU_SLOT_FREE: FreeSignal<MAX_REUSABLE_SLOTS> = FreeSignal::new();
/// Same as [`CPU_SLOT_FREE`] for GPU small pages.
static GPU_SLOT_FREE: FreeSignal<MAX_REUSABLE_SLOTS> = FreeSignal::new();

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RefusalKind {
    Budget,
    CpuSlots(u32),
    GpuSlots(u32),
}

impl RefusalKind {
    fn for_failed_chunk(size: u64, gpu: bool) -> Self {
        if size >= BIG {
            return Self::Budget;
        }
        let slots = slots_for(size);
        if slots > MAX_REUSABLE_SLOTS as u32 {
            return Self::Budget;
        }
        if gpu { Self::GpuSlots(slots) } else { Self::CpuSlots(slots) }
    }

    fn slot_index(n: u32) -> usize {
        (n as usize).saturating_sub(1).min(MAX_REUSABLE_SLOTS - 1)
    }

    fn spin_index(self) -> usize {
        match self {
            Self::Budget => 0,
            Self::CpuSlots(n) => 1 + Self::slot_index(n),
            Self::GpuSlots(n) => 1 + MAX_REUSABLE_SLOTS + Self::slot_index(n),
        }
    }

    fn epoch(self) -> u64 {
        match self {
            Self::Budget => BUDGET_FREE.epoch(0),
            Self::CpuSlots(n) => CPU_SLOT_FREE.epoch(Self::slot_index(n)),
            Self::GpuSlots(n) => GPU_SLOT_FREE.epoch(Self::slot_index(n)),
        }
    }

    fn wait_timeout_with_hook(self, epoch: u64, backoff: Duration, on_enter_wait: impl FnOnce()) {
        match self {
            Self::Budget => BUDGET_FREE.wait_timeout_with_hook(0, epoch, backoff, on_enter_wait),
            Self::CpuSlots(n) => {
                CPU_SLOT_FREE.wait_timeout_with_hook(Self::slot_index(n), epoch, backoff, on_enter_wait)
            }
            Self::GpuSlots(n) => {
                GPU_SLOT_FREE.wait_timeout_with_hook(Self::slot_index(n), epoch, backoff, on_enter_wait)
            }
        }
    }
}

/// Consecutive refusals on one thread without a matching [`free_map`] signal
/// before parking; short bursts (e.g. probing candidate LOD/mip sizes) return
/// immediately with zero wait.
const REFUSAL_SPIN_THRESHOLD: u32 = 16;
/// Upper bound on a single refusal park if no matching [`free_map`] arrives sooner.
const REFUSAL_BACKOFF: Duration = Duration::from_millis(1);

fn notify_freed(freed_budget: bool, freed_slots: FreedSlots) {
    if freed_budget {
        BUDGET_FREE.notify_up_to(1);
        CPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
        GPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
    } else {
        CPU_SLOT_FREE.notify_up_to(freed_slots.cpu_run as usize);
        GPU_SLOT_FREE.notify_up_to(freed_slots.gpu_run as usize);
    }
}

#[derive(Clone, Copy, Default)]
struct RefusalSpin {
    epoch: u64,
    streak: u32,
}

thread_local! {
    static REFUSAL_SPIN: std::cell::RefCell<[RefusalSpin; REFUSAL_KINDS]> = const {
        std::cell::RefCell::new([RefusalSpin { epoch: 0, streak: 0 }; REFUSAL_KINDS])
    };
    static REFUSAL_SPIN_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn reset_refusal_spin() {
    if REFUSAL_SPIN_ACTIVE.replace(false) {
        REFUSAL_SPIN.with(|cell| {
            for spin in cell.borrow_mut().iter_mut() {
                spin.streak = 0;
            }
        });
    }
}

struct WaiterGuard<'a>(&'a AtomicUsize);

impl<'a> WaiterGuard<'a> {
    fn enter(waiters: &'a AtomicUsize) -> Self {
        waiters.fetch_add(1, Ordering::SeqCst);
        Self(waiters)
    }
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// Throttles tight title streaming spin-loops that hammer [`alloc_map`] after
/// the pool budget or arena room is exhausted (`g_xmem_pager_lock` contention
/// and core burn). Must be called AFTER dropping [`Locked`] and [`state()`].
/// Wakes immediately when [`free_map`] advances the matching signal.
fn backoff_refusal_with_hook(kind: RefusalKind, backoff: Duration, on_enter_wait: impl FnOnce()) {
    if backoff.is_zero() {
        return;
    }
    let epoch = kind.epoch();
    let idx = kind.spin_index();
    let should_wait = REFUSAL_SPIN.with(|cell| {
        let mut spins = cell.borrow_mut();
        let spin = &mut spins[idx];
        if spin.streak == 0 || spin.epoch != epoch {
            spin.epoch = epoch;
            spin.streak = 1;
            false
        } else {
            spin.streak = spin.streak.saturating_add(1);
            spin.streak > REFUSAL_SPIN_THRESHOLD
        }
    });
    REFUSAL_SPIN_ACTIVE.set(true);
    if !should_wait {
        return;
    }
    kind.wait_timeout_with_hook(epoch, backoff, on_enter_wait);
}

fn backoff_refusal_with(kind: RefusalKind, backoff: Duration) {
    backoff_refusal_with_hook(kind, backoff, || {});
}

fn backoff_refusal(kind: RefusalKind) {
    backoff_refusal_with(kind, REFUSAL_BACKOFF);
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`: every chunk of
/// the map gets its memory (the destination of each written in the map,
/// the map's base the first chunk's), or none does. True if they did.
///
/// # Safety
/// `map` is the title's resource map (`virtual_count` at +0,
/// `physical_count` at +1, the base at +8, the chunks from +16), alive and
/// the caller's for the call.
pub unsafe fn alloc_map(map: *mut u8) -> bool {
    let t = Locked::take();
    // SAFETY: the map's header and chunks, by the contract.
    let (virtuals, physicals) = unsafe { (usize::from(map.read()), usize::from(map.add(1).read())) };
    let count = virtuals + physicals;
    // SAFETY: as above.
    let size = |i: usize| unsafe { chunk(map, i).add(2).read_unaligned() };
    // The title's estimate before any hand-out: blocks by their 64 KiB, the
    // slots of the small chunks (4 KiB each, summed in 32 bits) by the 64
    // KiB pages they would fill together.
    let (mut slots, mut blocks) = (0u32, 0u64);
    for i in 0..count {
        let s = size(i);
        if s.wrapping_add(4095) < 0x10000 {
            slots = slots.wrapping_add((s.wrapping_add(4095) & 0xF000) as u32);
        } else {
            blocks = blocks.wrapping_add(round64k(s));
        }
    }
    let total = blocks.wrapping_add(u64::from(slots.wrapping_add(0xFFFF) & 0xFFFF_0000));
    if t.used().wrapping_add(total) > t.budget() {
        t.starve();
        refuse(REFUSED_BUDGET, total);
        drop(t);
        backoff_refusal(RefusalKind::Budget);
        return false;
    }
    let mut g = state();
    let Some(st) = g.as_mut() else {
        breach(format_args!("a resource map's hand-out before the arena was opened; it is refused"));
        return false;
    };
    let mut done = 0;
    for i in 0..count {
        let s = size(i);
        let gpu = i >= virtuals;
        let at = if s < BIG {
            st.slots(&t, slots_for(s), gpu)
        } else {
            st.block(round64k(s), if gpu { Kind::Gpu } else { Kind::Cpu })
        };
        let Some(at) = at else { break };
        // SAFETY: as above.
        unsafe { chunk(map, i).add(1).write_unaligned(at as u64) };
        done += 1;
    }
    if done < count {
        let refusal_kind = RefusalKind::for_failed_chunk(size(done), done >= virtuals);
        // What was handed out goes back, the last first; the title's count
        // keeps only what its small pages did.
        for i in (0..done).rev() {
            let s = size(i);
            // SAFETY: as above.
            let at = unsafe { chunk(map, i).add(1).read_unaligned() } as usize;
            if s < BIG {
                let _ = st.unslot(&t, at, slots_for(s), "a refused map's hand-out back");
            } else {
                let kind = if i >= virtuals { Kind::Gpu } else { Kind::Cpu };
                let _ = st.unblock(at, round64k(s), kind, "a refused map's hand-out back");
            }
        }
        add(REFUSED_MAPS, 1);
        drop(g);
        drop(t);
        backoff_refusal(refusal_kind);
        return false;
    }
    for i in 0..count {
        let s = size(i);
        let gpu = i >= virtuals;
        if s >= BIG {
            t.set_used(t.used().wrapping_add(round64k(s)));
            add(if gpu { BLOCKS_GPU } else { BLOCKS_CPU }, 1);
        } else {
            add(if gpu { SLOTS_GPU } else { SLOTS_CPU }, 1);
        }
    }
    t.peak();
    // SAFETY: as above; the title's map takes its first chunk's address as
    // its base (whatever +24 holds when the map is empty).
    unsafe { map.add(8).cast::<u64>().write_unaligned(map.add(24).cast::<u64>().read_unaligned()) };
    drop(g);
    drop(t);
    reset_refusal_spin();
    true
}

/// The slots of a small chunk of `size` bytes; a chunk of no bytes takes
/// one, so that its address is its own.
fn slots_for(size: u64) -> u32 {
    (size.wrapping_add(4095) >> 12).clamp(1, 16) as u32
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`: the map's chunks
/// go back, but with a page count at +2 (`small_pages`) the last virtual
/// chunk keeps its first `small_pages` slots (as a small page), and the
/// title's loop then walks one chunk fewer from the first.
///
/// # Safety
/// As [`alloc_map`].
pub unsafe fn free_map(map: *mut u8) {
    let t = Locked::take();
    // SAFETY: the map's header, by the contract.
    let (mut virtuals, physicals, kept) =
        unsafe { (usize::from(map.read()), usize::from(map.add(1).read()), map.add(2).cast::<u16>().read_unaligned()) };
    // SAFETY: the map's chunks.
    let field = |i: usize, f: usize| unsafe { chunk(map, i).add(f).read_unaligned() };
    let mut g = state();
    let Some(st) = g.as_mut() else {
        breach(format_args!("a resource map's release before the arena was opened; nothing is given back"));
        return;
    };
    let used_before = t.used();
    let mut freed_slots = FreedSlots::default();
    // The first physical chunk, as the header says.
    let first_physical = virtuals;
    if kept != 0 && virtuals != 0 {
        let i = virtuals - 1;
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        freed_slots.merge(trim(st, &t, at, size, kept));
        virtuals -= 1;
    } else if kept != 0 {
        breach(format_args!("a map with a page count and no virtual chunk; the count is not read"));
    }
    if kept != 0 && physicals != 0 {
        breach(format_args!(
            "a map with a page count and {physicals} physical chunks: the title's release walks its chunks from the \
             first to one before the last, as here"
        ));
    }
    for i in 0..virtuals + physicals {
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        let gpu = i >= first_physical;
        if size < BIG {
            freed_slots.merge(st.unslot(&t, at, slots_for(size), "a map's small chunk"));
            add(if gpu { FREED_SLOTS_GPU } else { FREED_SLOTS_CPU }, 1);
            continue;
        }
        let bytes = round64k(size);
        if st.unblock(at, bytes, if gpu { Kind::Gpu } else { Kind::Cpu }, "a map's chunk").is_none() {
            continue;
        }
        t.set_used(t.used().wrapping_sub(bytes));
        add(if gpu { FREED_GPU } else { FREED_CPU }, 1);
        if gpu {
            crate::texevents::unmapped(at, bytes as usize);
        }
    }
    let freed_budget = t.used() < used_before;
    drop(g);
    drop(t);
    notify_freed(freed_budget, freed_slots);
}

/// The trim of the chunk at `at`, `size` bytes, to its first `kept` slots
/// (the title's release of a map with a page count): the 64 KiB pages past
/// the kept slots' go back (and leave the title's count), and the kept
/// slots' last page becomes a small page whose slots past them go back.
/// Returns any resulting free slot run on the touched small-page class.
fn trim(st: &mut State, t: &Locked, at: usize, size: u64, kept: u16) -> FreedSlots {
    add(TRIMS, 1);
    let keep = (u64::from(kept) << 12).wrapping_add(0xFFFF) & 0x1FFF_0000;
    let gone = (size.wrapping_add(4095) & !0xFFFF).wrapping_sub(keep);
    if size >= BIG {
        let Some(page) = st.page_of(at).filter(|&p| st.address(p) == at) else {
            breach(format_args!("a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"));
            return FreedSlots::default();
        };
        let Some(b) = st.blocks.get(&page).copied() else {
            breach(format_args!("a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"));
            return FreedSlots::default();
        };
        if b.order != 0 || gone != 0 {
            // The title's trim writer trims chunks of at most 64 KiB, which
            // are one page.
            breach(format_args!(
                "a trim of {at:#x}+{size:#x} to {kept} slots, a block of {} pages: not a shape the title makes; the \
                 chunk is kept whole",
                1u32 << b.order
            ));
            return FreedSlots::default();
        }
        if kept & 0xF != 0 {
            return st.unslot(t, at + (usize::from(kept) << 12), 16 - u32::from(kept & 0xF), "a trim");
        }
        return FreedSlots::default();
    }
    // A chunk of slots: the slots past the kept ones go back. Under 61441
    // bytes the title's own arithmetic would also give back a range of
    // pages that is not there (its 64 KiB rounding of the size is 0 and of
    // the kept slots is not).
    if gone != 0 {
        breach(format_args!(
            "a trim of the small chunk {at:#x}+{size:#x} to {kept} slots, which the title's release would mishandle; \
             its slots past those go back"
        ));
    }
    let n = slots_for(size);
    if u32::from(kept) < n {
        return st.unslot(t, at + (usize::from(kept) << 12), n - u32::from(kept), "a trim of a small chunk");
    }
    FreedSlots::default()
}

/// Something the allocator was asked that does not match what it holds:
/// said loudly (the first [`SAID`] of them), counted for the report.
fn breach(what: std::fmt::Arguments) {
    const SAID: u64 = 64;
    let n = BREACHES.fetch_add(1, Relaxed);
    if n < SAID {
        tracing::error!("streamed memory: {what} (an invariant of the allocator broken; {} so far)", n + 1);
    } else if n == SAID {
        tracing::error!("streamed memory: further broken invariants are counted in the report only");
    }
}

// Per-frame counts.
const BLOCKS_CPU: usize = 0;
const BLOCKS_GPU: usize = 1;
const SLOTS_CPU: usize = 2;
const SLOTS_GPU: usize = 3;
const FREED_CPU: usize = 5;
const FREED_GPU: usize = 6;
const FREED_SLOTS_CPU: usize = 7;
const FREED_SLOTS_GPU: usize = 8;
const SMALL_PAGES: usize = 10;
const SMALL_EMPTIED: usize = 11;
const MADE_SMALL: usize = 12;
const TRIMS: usize = 13;
const REFUSED_BUDGET: usize = 14;
const REFUSED_MAPS: usize = 15;
const REFUSED_ROOM: usize = 16;
const RESTED: usize = 21;
const COMMITS: usize = 22;
const DECOMMITS: usize = 23;
/// Nanoseconds in the system's commits and decommits.
const SYSTEM_NS: usize = 24;
/// Asks whether a storage read writes a block ([`State::written`]), and
/// the nanoseconds in them.
const IN_FLIGHT_ASKS: usize = 25;
const IN_FLIGHT_NS: usize = 26;
/// The bytes asked for by the hand-outs refused for the budget and for room
/// (a refused map's estimate; a refused chunk's blocks or slots).
const REFUSED_BUDGET_BYTES: usize = 27;
const REFUSED_ROOM_BYTES: usize = 28;
const COUNTS: usize = 29;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static BREACHES: AtomicU64 = AtomicU64::new(0);
/// Bytes of the arena committed now.
static COMMITTED: AtomicU64 = AtomicU64::new(0);

fn add(i: usize, n: u64) {
    FRAME[i].fetch_add(n, Relaxed);
}

/// A hand-out of `bytes` refused for the reason `i` ([`REFUSED_BUDGET`] or
/// [`REFUSED_ROOM`]): counted, and its bytes summed.
fn refuse(i: usize, bytes: u64) {
    add(i, 1);
    add(if i == REFUSED_BUDGET { REFUSED_BUDGET_BYTES } else { REFUSED_ROOM_BYTES }, bytes);
}

/// The shortest time between two INFO lines of refused hand-outs.
const REFUSALS_EVERY: std::time::Duration = std::time::Duration::from_secs(60);

/// Hand-outs refused for the title's budget and for room in the arena: how
/// many, and the bytes they asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Refused {
    budget: u64,
    budget_bytes: u64,
    room: u64,
    room_bytes: u64,
}

/// Hand-outs refused since the last INFO line about them, so a pool held at
/// its budget shows in the log of every build (the frame line below is DEBUG
/// only) without a line each frame (#375).
struct Refusals {
    /// When the last line was said; `None` before the first.
    said: Option<std::time::Instant>,
    sum: Refused,
}

impl Refusals {
    const fn new() -> Self {
        Self {
            said: None,
            sum: Refused { budget: 0, budget_bytes: 0, room: 0, room_bytes: 0 },
        }
    }

    /// Adds the refusals of one report. Returns the refusals to say now and
    /// the time since the last line (`None` for the first), at most once a
    /// [`REFUSALS_EVERY`]; the sums start again from zero once said.
    fn note(
        &mut self,
        now: std::time::Instant,
        r: Refused,
    ) -> Option<(Refused, Option<std::time::Duration>)> {
        let sum = &mut self.sum;
        // Saturating: a garbage estimate must not panic a debug build.
        sum.budget = sum.budget.saturating_add(r.budget);
        sum.budget_bytes = sum.budget_bytes.saturating_add(r.budget_bytes);
        sum.room = sum.room.saturating_add(r.room);
        sum.room_bytes = sum.room_bytes.saturating_add(r.room_bytes);
        if sum.budget == 0 && sum.room == 0 {
            return None;
        }
        let since = self.said.map(|s| now.saturating_duration_since(s));
        if since.is_some_and(|d| d < REFUSALS_EVERY) {
            return None;
        }
        self.said = Some(now);
        Some((std::mem::take(&mut self.sum), since))
    }

    /// Whether refusals are summed but not said yet.
    fn held(&self) -> bool {
        self.sum != Refused::default()
    }
}

/// Whether a report must take [`REFUSALS`]' lock: it has refusals (or their
/// bytes) to add, or some are held for a later line.
fn must_note(r: Refused, held: bool) -> bool {
    held || r != Refused::default()
}

/// The INFO line of the refusals `r` said `since` the last (`None`: since
/// the start), with the title's pool's use and budget in bytes and where
/// the budget came from ([`budget_from`]).
fn refusals_line(
    r: Refused,
    since: Option<std::time::Duration>,
    used: u64,
    budget: u64,
    from: &str,
) -> String {
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let since = since.map_or_else(
        || "since the start".to_owned(),
        |d| format!("in the last {} s", d.as_secs()),
    );
    let refusals = if r.budget == 1 { "refusal" } else { "refusals" };
    format!(
        "streamed memory: {} {refusals} of {:.1} MB in all for the title's budget and {} of {:.1} MB \
         for room in the arena {since} (in use {:.1} MB of a {:.1} MB budget, {from}); while \
         refused, the title may show lower-detail or missing streamed models and textures",
        r.budget,
        mb(r.budget_bytes),
        r.room,
        mb(r.room_bytes),
        mb(used),
        mb(budget),
    )
}

/// Refusals for the title's budget in one line's period (at least
/// [`REFUSALS_EVERY`]) from which a budget asked for at launch is said to
/// keep the pool full; start-up blips are a few.
const STARVED_REFUSALS: u64 = 10_000;

/// Whether the refusals `r` of one line show the budget asked for at launch
/// ([`BUDGET_ASKED`]) keeping the pool full. Not from the use: a period of
/// millions had more than a MB free. A budget the user did not set never is.
fn starved_by_asked_budget(r: Refused, from: u8) -> bool {
    from == BUDGET_ASKED && r.budget >= STARVED_REFUSALS
}

/// The WARN line, said once, of the refusals `r` said `since` the last under
/// a `budget` (bytes) asked for at launch ([`starved_by_asked_budget`]).
fn starved_line(r: Refused, since: Option<std::time::Duration>, budget: u64) -> String {
    let since = since.map_or_else(
        || "since the start".to_owned(),
        |d| format!("in the last {} s", d.as_secs()),
    );
    format!(
        "streamed memory: the title's budget of {} MB was asked for at launch, and {} streamed loads were \
         refused for it {since}; the title asks for them again, so streamed models and textures stay \
         lower-detail or missing. If the card has the memory, raise the Streaming budget (stream_budget \
         in the settings menu, or --stream-budget) or leave it at default",
        budget >> 20,
        r.budget,
    )
}

/// Whether [`starved_line`] was said.
static STARVED_SAID: AtomicBool = AtomicBool::new(false);

static REFUSALS: Mutex<Refusals> = Mutex::new(Refusals::new());
/// [`Refusals::held`] as of the last report, so a report with nothing
/// refused and nothing held skips the lock.
static REFUSALS_HELD: AtomicBool = AtomicBool::new(false);

/// The title's streamed pool's use and budget, in bytes.
fn title_use() -> (u64, u64) {
    let t = title();
    // SAFETY: the title's counters, eight bytes each in its image; read
    // without its lock, for the log.
    unsafe {
        (
            (t.used as *const u64).read_volatile(),
            (t.budget as *const u64).read_volatile(),
        )
    }
}

/// The allocator's frame line, in every build, beside the line of changes
/// of title memory's mapping (`crate::host`).
pub(crate) fn line(frames: f64) {
    if ARENA[1].load(Relaxed) == 0 {
        return;
    }
    let n: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let c: [f64; COUNTS] = n.map(|n| n as f64 / frames);
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let refused = Refused {
        budget: n[REFUSED_BUDGET],
        budget_bytes: n[REFUSED_BUDGET_BYTES],
        room: n[REFUSED_ROOM],
        room_bytes: n[REFUSED_ROOM_BYTES],
    };
    let said = if must_note(refused, REFUSALS_HELD.load(Relaxed)) {
        let mut r = REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
        let said = r.note(std::time::Instant::now(), refused);
        REFUSALS_HELD.store(r.held(), Relaxed);
        said
    } else {
        None
    };
    if let Some((r, since)) = said {
        let (used, budget) = title_use();
        let from = BUDGET_FROM.load(Relaxed);
        let words = budget_from(from);
        tracing::info!("{}", refusals_line(r, since, used, budget, words));
        if starved_by_asked_budget(r, from) && !STARVED_SAID.swap(true, Relaxed) {
            tracing::warn!("{}", starved_line(r, since, budget));
        }
    }
    // The registry walk and allocator lock below are only for the debug
    // line. Do not stop a title present or streaming worker for a hidden line.
    if !tracing::enabled!(tracing::Level::DEBUG) { return; }
    let (counted, resting) = state().as_ref().map_or((0, 0), |s| (s.counted, s.resting.len()));
    let (used, budget) = title_use();
    let (textures, texture_bytes, texture_pages) =
        crate::texevents::placed_in(ARENA[0].load(Relaxed) as u64, ARENA[1].load(Relaxed) as u64);
    tracing::debug!(
        "streamed memory per frame (the layer's allocator): handed out {:.1} CPU blocks, {:.1} GPU blocks, {:.1} CPU \
         slot runs, {:.1} GPU slot runs ({:.1} new small pages); given back {:.1} CPU blocks, {:.1} GPU blocks, \
         {:.1} CPU slot runs, {:.1} GPU slot runs ({:.1} small pages emptied, {:.2} trims, {:.2} blocks made small \
         pages); refused {:.2} for the budget, {:.2} maps undone, {:.2} for room in the arena; blocks given back \
         under a read {:.2} (resting now {}); now in use {:.1} MB by its count, {:.1} MB by the title's \
         (g_mem_stream_pool_used, budget {:.1} MB), arena committed {:.1} MB ({:.1} commits and {:.1} decommits a \
         frame, {:.3} ms in them); {:.1} asks whether a storage read writes a block, {:.3} ms in them; \
         textures placed in it now {} of \
         {:.1} MB, {:.1} MB of that on pages that hold nothing else; loaded textures' pages given up to the system \
         since the start {:.1} MB; broken invariants since the start {}",
        c[BLOCKS_CPU],
        c[BLOCKS_GPU],
        c[SLOTS_CPU],
        c[SLOTS_GPU],
        c[SMALL_PAGES],
        c[FREED_CPU],
        c[FREED_GPU],
        c[FREED_SLOTS_CPU],
        c[FREED_SLOTS_GPU],
        c[SMALL_EMPTIED],
        c[TRIMS],
        c[MADE_SMALL],
        c[REFUSED_BUDGET],
        c[REFUSED_MAPS],
        c[REFUSED_ROOM],
        c[RESTED],
        resting,
        mb(counted),
        mb(used),
        mb(budget),
        mb(COMMITTED.load(Relaxed)),
        c[COMMITS],
        c[DECOMMITS],
        c[SYSTEM_NS] / 1e6,
        c[IN_FLIGHT_ASKS],
        c[IN_FLIGHT_NS] / 1e6,
        textures,
        mb(texture_bytes),
        mb(texture_pages),
        mb(crate::mips::given_up_bytes()),
        BREACHES.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn auto_stream_budget_only_lowers_small_cards_without_an_asked_budget() {
        const MIB: u64 = 1 << 20;
        // An asked-for budget always stands, whatever the card.
        assert_eq!(auto_stream_budget(2000 * MIB, 8 << 30, 8 << 30), 2000 * MIB);
        assert_eq!(auto_stream_budget(2000 * MIB, 16 << 30, 16 << 30), 2000 * MIB);
        // No ask: a third of the smaller of process budget and the adapter's
        // physical memory, gated on the physical size being under 10 GiB.
        assert_eq!(auto_stream_budget(0, 8 << 30, 8 << 30), ((8 << 30) / 3) & !0xFFFF);
        assert_eq!(auto_stream_budget(0, 6 << 30, 8 << 30), 2 << 30);
        // A larger adapter whose process budget currently sits below the
        // gate (pressure, or a low --card-budget) is not a small card.
        assert_eq!(auto_stream_budget(0, 8 << 30, 16 << 30), 0);
        assert_eq!(auto_stream_budget(0, 4 << 30, 16 << 30), 0);
        // At and above the physical gate, and with either figure unknown,
        // nothing is asked for.
        assert_eq!(auto_stream_budget(0, 10 << 30, 10 << 30), 0);
        assert_eq!(auto_stream_budget(0, 16 << 30, 16 << 30), 0);
        assert_eq!(auto_stream_budget(0, 0, 0), 0);
        assert_eq!(auto_stream_budget(0, 8 << 30, 0), 0);
    }

    fn refused(budget: u64, budget_bytes: u64, room: u64, room_bytes: u64) -> Refused {
        Refused { budget, budget_bytes, room, room_bytes }
    }

    #[test]
    fn settling_resting_entries_reuses_capacity_while_reads_remain_in_flight() {
        let mut resting = Vec::with_capacity(8);
        resting.extend([(1u32, 0usize, 1u32), (2, 0, 1), (3, 0, 1), (4, 0, 1)]);
        let capacity = resting.capacity();
        let mut released = [0u32; 2];
        let mut released_count = 0;

        settle_resting(
            &mut resting,
            |page, _| page % 2 == 0,
            |page, _, _| {
                released[released_count] = page;
                released_count += 1;
            },
        );

        released.sort_unstable();
        assert_eq!(released, [1, 3]);
        assert_eq!(resting.len(), 2);
        assert!(resting.iter().all(|(page, _, _)| page % 2 == 0));
        assert_eq!(resting.capacity(), capacity);

        for _ in 0..32 {
            settle_resting(
                &mut resting,
                |_, _| true,
                |_, _, _| panic!("in-flight entries must remain"),
            );
            assert_eq!(resting.capacity(), capacity);
        }
    }

    #[test]
    fn refusals_quiet_until_a_hand_out_is_refused() {
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert_eq!(r.note(t0, Refused::default()), None);
        assert_eq!(r.note(t0 + Duration::from_secs(600), Refused::default()), None);
    }

    #[test]
    fn first_refusal_said_at_once_then_at_most_once_a_period() {
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert_eq!(
            r.note(t0, refused(3, 3 << 20, 1, 64 << 10)),
            Some((refused(3, 3 << 20, 1, 64 << 10), None))
        );
        // Within the period: counted and summed, not said.
        assert_eq!(
            r.note(t0 + Duration::from_secs(1), refused(5, 5 << 20, 0, 0)),
            None
        );
        assert_eq!(
            r.note(
                t0 + REFUSALS_EVERY - Duration::from_millis(1),
                refused(2, 8 << 10, 4, 4 << 20)
            ),
            None
        );
        // At the period: the sums since the last line, per reason, and the time since it.
        assert_eq!(
            r.note(t0 + REFUSALS_EVERY, Refused::default()),
            Some((refused(7, (5 << 20) + (8 << 10), 4, 4 << 20), Some(REFUSALS_EVERY)))
        );
        // Counts and bytes start again from zero.
        assert_eq!(r.note(t0 + 3 * REFUSALS_EVERY, Refused::default()), None);
        assert_eq!(
            r.note(t0 + 3 * REFUSALS_EVERY, refused(0, 0, 2, 128 << 10)),
            Some((refused(0, 0, 2, 128 << 10), Some(2 * REFUSALS_EVERY)))
        );
    }

    #[test]
    fn refusals_line_says_the_bytes_refused_per_reason() {
        let line = refusals_line(
            refused(12, 48 << 20, 3, 1_258_291),
            Some(REFUSALS_EVERY),
            1998 << 20,
            2000 << 20,
            budget_from(BUDGET_AUTO),
        );
        assert_eq!(
            line,
            "streamed memory: 12 refusals of 48.0 MB in all for the title's budget and 3 of 1.2 MB \
             for room in the arena in the last 60 s (in use 1998.0 MB of a 2000.0 MB budget, \
             automatic for this card's memory); while refused, the title may show lower-detail or \
             missing streamed models and textures"
        );
        let first = refusals_line(
            refused(1, 64 << 10, 0, 0),
            None,
            0,
            0,
            budget_from(BUDGET_TITLES),
        );
        assert!(first.contains(
            "1 refusal of 0.1 MB in all for the title's budget and 0 of 0.0 MB for room in the \
             arena since the start (in use 0.0 MB of a 0.0 MB budget, the title's own)"
        ));
        assert_eq!(budget_from(BUDGET_ASKED), "asked for at launch");
    }

    #[test]
    fn only_an_asked_budget_refusing_thousands_a_period_warns() {
        // The reporter's period (#4320): 28,034,417 refusals under 2600 MB
        // asked for at launch.
        let storm = refused(28_034_417, 4_842_576_000_000, 0, 0);
        assert!(starved_by_asked_budget(storm, BUDGET_ASKED));
        // The user set nothing: the title's own budget, or the automatic one.
        assert!(!starved_by_asked_budget(storm, BUDGET_AUTO));
        assert!(!starved_by_asked_budget(storm, BUDGET_TITLES));
        // A start-up blip, and the boundary.
        for (n, warns) in [(4, false), (9_999, false), (10_000, true)] {
            let r = refused(n, n << 16, 0, 0);
            assert_eq!(starved_by_asked_budget(r, BUDGET_ASKED), warns, "{n}");
        }
        // Refusals for room in the arena are not the budget's.
        let room = refused(0, 0, 1_000_000, 0);
        assert!(!starved_by_asked_budget(room, BUDGET_ASKED));

        let line = starved_line(storm, Some(Duration::from_secs(60)), 2600 << 20);
        assert!(line.contains("2600 MB"), "{line}");
        assert!(line.contains("28034417 streamed loads"), "{line}");
        assert!(line.contains("in the last 60 s"), "{line}");
        assert!(line.contains("stream_budget"), "{line}");
        assert!(line.contains("--stream-budget"), "{line}");
    }

    #[test]
    fn the_lock_is_taken_only_with_refusals_new_or_held() {
        assert!(!must_note(Refused::default(), false));
        assert!(must_note(Refused::default(), true));
        assert!(must_note(refused(0, 0, 1, 0), false));
        // Bytes swapped in the report after their count still go in.
        assert!(must_note(refused(0, 64 << 10, 0, 0), false));
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert!(!r.held());
        assert!(r.note(t0, refused(1, 1, 0, 0)).is_some());
        assert!(!r.held());
        assert_eq!(r.note(t0, refused(0, 0, 1, 1)), None);
        assert!(r.held());
        assert!(r.note(t0 + REFUSALS_EVERY, Refused::default()).is_some());
        assert!(!r.held());
    }

    #[test]
    fn refusal_sums_saturate() {
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert!(r.note(t0, refused(1, 1, 0, 0)).is_some());
        assert_eq!(r.note(t0, refused(1, u64::MAX, 0, 0)), None);
        assert_eq!(
            r.note(t0 + REFUSALS_EVERY, Refused::default()),
            Some((refused(1, u64::MAX, 0, 0), Some(REFUSALS_EVERY)))
        );
    }

    static TEST_SERIAL: Mutex<()> = Mutex::new(());
    static TEST_TITLE_LOCK: AtomicBool = AtomicBool::new(false);
    static TEST_USED: AtomicU64 = AtomicU64::new(0);
    static TEST_BUDGET: AtomicU64 = AtomicU64::new(0);
    static TEST_STARVED: AtomicU8 = AtomicU8::new(0);
    static TEST_PEAK: AtomicU64 = AtomicU64::new(0);
    static TEST_CATEGORIES: [AtomicU64; CATEGORIES] = [const { AtomicU64::new(0) }; CATEGORIES];

    extern "system" fn test_lock(addr: usize) {
        // SAFETY: `addr` is the address of `TEST_TITLE_LOCK`.
        let flag = unsafe { &*(addr as *const AtomicBool) };
        while flag.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            std::hint::spin_loop();
        }
    }

    extern "system" fn test_unlock(addr: usize) {
        // SAFETY: `addr` is the address of `TEST_TITLE_LOCK`.
        let flag = unsafe { &*(addr as *const AtomicBool) };
        flag.store(false, Ordering::Release);
    }

    struct TestArena {
        base: usize,
    }

    impl TestArena {
        fn open(pages: usize, budget: u64) -> Self {
            use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
            TEST_TITLE_LOCK.store(false, Ordering::Release);
            TEST_USED.store(0, Relaxed);
            TEST_BUDGET.store(budget, Relaxed);
            TEST_STARVED.store(0, Relaxed);
            TEST_PEAK.store(0, Relaxed);
            install(
                Title {
                    lock: std::ptr::addr_of!(TEST_TITLE_LOCK) as usize,
                    lock_fn: (test_lock as extern "system" fn(usize)) as usize,
                    unlock_fn: (test_unlock as extern "system" fn(usize)) as usize,
                    used: TEST_USED.as_ptr() as usize,
                    budget: TEST_BUDGET.as_ptr() as usize,
                    starved: TEST_STARVED.as_ptr() as usize,
                    peak: TEST_PEAK.as_ptr() as usize,
                    categories: TEST_CATEGORIES[0].as_ptr() as usize,
                },
                |_, _| false,
                None,
            );
            let len = pages * PAGE;
            // SAFETY: reserves `len` bytes of unbacked address space for the test arena.
            let ptr = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) };
            assert!(!ptr.is_null(), "VirtualAlloc reserve failed");
            let base = ptr as usize;
            open(base, len);
            Self { base }
        }
    }

    impl Drop for TestArena {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            *state() = None;
            ARENA[0].store(0, Relaxed);
            ARENA[1].store(0, Relaxed);
            RESERVED.store(0, Relaxed);
            // SAFETY: `self.base` came from `VirtualAlloc(..., MEM_RESERVE, ...)` and no pager
            // state references it after `*state() = None`.
            let ok = unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
            assert_ne!(ok, 0, "VirtualFree release failed");
        }
    }

    const WAIT_READY_TIMEOUT: Duration = Duration::from_secs(5);

    impl RefusalKind {
        fn waiters(self) -> &'static AtomicUsize {
            match self {
                Self::Budget => &BUDGET_FREE.waiters[0],
                Self::CpuSlots(n) => &CPU_SLOT_FREE.waiters[Self::slot_index(n)],
                Self::GpuSlots(n) => &GPU_SLOT_FREE.waiters[Self::slot_index(n)],
            }
        }

        fn wait_lock(self) -> &'static Mutex<u64> {
            match self {
                Self::Budget => &BUDGET_FREE.wait.0,
                Self::CpuSlots(_) => &CPU_SLOT_FREE.wait.0,
                Self::GpuSlots(_) => &GPU_SLOT_FREE.wait.0,
            }
        }
    }

    struct ParkedWaiter {
        kind: RefusalKind,
        handle: Option<std::thread::JoinHandle<Duration>>,
    }

    impl ParkedWaiter {
        fn join(mut self) -> Duration {
            self.handle.take().expect("waiter already joined").join().expect("waiter thread should join")
        }
    }

    impl Drop for ParkedWaiter {
        fn drop(&mut self) {
            if let Some(handle) = self.handle.take() {
                match self.kind {
                    RefusalKind::Budget => BUDGET_FREE.notify_up_to(1),
                    RefusalKind::CpuSlots(_) => CPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS),
                    RefusalKind::GpuSlots(_) => GPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS),
                }
                let _ = handle.join();
            }
        }
    }

    fn spawn_parked_waiter(kind: RefusalKind, backoff: Duration) -> ParkedWaiter {
        let waiters_before = kind.waiters().load(Ordering::SeqCst);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let handle = std::thread::spawn(move || {
            reset_refusal_spin();
            for _ in 0..REFUSAL_SPIN_THRESHOLD {
                backoff_refusal_with(kind, backoff);
            }
            let wait_start = Instant::now();
            backoff_refusal_with_hook(kind, backoff, move || {
                let _ = ready_tx.send(());
            });
            wait_start.elapsed()
        });
        let waiter = ParkedWaiter { kind, handle: Some(handle) };
        ready_rx
            .recv_timeout(WAIT_READY_TIMEOUT)
            .expect("waiter should reach condvar wait boundary before timeout");
        // `on_enter_wait` runs while the waiter holds `wait.0` right before
        // `Condvar::wait_timeout_while` atomically releases it and parks. Acquiring
        // `wait.0` proves the waiter reached the condvar wait boundary, and checking
        // `waiters` under `wait.0` verifies it has not already timed out and exited
        // before the test thread resumed.
        let _guard = kind.wait_lock().lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            kind.waiters().load(Ordering::SeqCst),
            waiters_before + 1,
            "waiter exited condvar wait before the test thread acquired the wait-boundary lock"
        );
        waiter
    }

    fn assert_all_waiters_zero() {
        assert_eq!(BUDGET_FREE.waiters[0].load(Ordering::SeqCst), 0);
        assert!(CPU_SLOT_FREE.waiters.iter().all(|w| w.load(Ordering::SeqCst) == 0));
        assert!(GPU_SLOT_FREE.waiters.iter().all(|w| w.load(Ordering::SeqCst) == 0));
    }

    fn single_virtual_map(size: u64) -> [u8; 40] {
        let mut map = [0u8; 40];
        map[0] = 1;
        map[1] = 0;
        map[32..40].copy_from_slice(&size.to_le_bytes());
        map
    }

    fn single_physical_map(size: u64) -> [u8; 40] {
        let mut map = [0u8; 40];
        map[0] = 0;
        map[1] = 1;
        map[32..40].copy_from_slice(&size.to_le_bytes());
        map
    }

    fn mixed_small_map(virtual_size: u64, physical_size: u64) -> [u8; 64] {
        let mut map = [0u8; 64];
        map[0] = 1;
        map[1] = 1;
        map[32..40].copy_from_slice(&virtual_size.to_le_bytes());
        map[56..64].copy_from_slice(&physical_size.to_le_bytes());
        map
    }

    fn map_dest(map: &[u8; 40]) -> usize {
        u64::from_le_bytes(map[24..32].try_into().expect("destination slice is 8 bytes")) as usize
    }

    #[test]
    fn refusal_backoff_skips_short_bursts_and_times_out() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset_refusal_spin();

        let t0 = Instant::now();
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            backoff_refusal_with(RefusalKind::Budget, Duration::from_millis(200));
        }
        assert!(t0.elapsed() < Duration::from_millis(50), "short bursts must not sleep");

        // A successful allocation restores the fast burst budget.
        reset_refusal_spin();
        let t1 = Instant::now();
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            backoff_refusal_with(RefusalKind::Budget, Duration::from_millis(200));
        }
        assert!(t1.elapsed() < Duration::from_millis(50), "reset_refusal_spin must restore burst budget");

        // A matching free epoch bump restores the fast burst budget.
        notify_freed(true, FreedSlots::default());
        let t2 = Instant::now();
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            backoff_refusal_with(RefusalKind::Budget, Duration::from_millis(200));
        }
        assert!(t2.elapsed() < Duration::from_millis(50), "notify_freed(true, _) must restore budget burst");

        // Next refusal exceeds the threshold and must sleep for the full backoff timeout.
        let wait_start = Instant::now();
        backoff_refusal_with(RefusalKind::Budget, Duration::from_millis(60));
        let waited = wait_start.elapsed();
        assert!(waited >= Duration::from_millis(35), "timeout path must park until backoff expires (waited {waited:?})");
        assert_all_waiters_zero();
    }

    #[test]
    fn refusal_backoff_wakes_promptly_at_wait_boundary() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        assert_all_waiters_zero();

        let waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_secs(5));
        notify_freed(true, FreedSlots::default());

        let waited = waiter.join();
        assert!(waited < Duration::from_secs(1), "notify_freed should wake parked waiter promptly (waited {waited:?})");
        assert_all_waiters_zero();
    }

    #[test]
    fn slot_only_free_keeps_budget_backoff_throttled_until_last_slot_empties_page() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let breaches_before = BREACHES.load(Relaxed);
        let _arena = TestArena::open(4, (2 * PAGE) as u64);

        // Allocate two 4 KiB virtual chunks: both land in one 64 KiB small page,
        // leaving 64 KiB of budget headroom (used = 64 KiB, budget = 128 KiB).
        let mut map_a = single_virtual_map(SLOT as u64);
        let mut map_b = single_virtual_map(SLOT as u64);
        // SAFETY: valid 1-virtual-chunk resource maps for the duration of each call.
        assert!(unsafe { alloc_map(map_a.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(map_b.as_mut_ptr()) });
        assert_eq!(map_dest(&map_a) / PAGE, map_dest(&map_b) / PAGE, "both small chunks must share one 64 KiB page");
        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);

        // A 128 KiB map exceeds the 64 KiB remaining budget and is refused.
        let mut map_big = single_virtual_map((2 * PAGE) as u64);
        reset_refusal_spin();
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            // SAFETY: valid 1-virtual-chunk resource map.
            assert!(!unsafe { alloc_map(map_big.as_mut_ptr()) });
        }
        assert_eq!(TEST_STARVED.load(Relaxed), 1);

        // Slot-only free of `map_a` keeps the 64 KiB small page occupied and charged.
        // It must advance `CPU_SLOT_FREE` without advancing `BUDGET_FREE` or `GPU_SLOT_FREE`,
        // and without waking or resetting a budget-refused waiter.
        let budget_epoch_before = BUDGET_FREE.epoch(0);
        let cpu_epoch_before = CPU_SLOT_FREE.epoch(0);
        let gpu_epoch_before = GPU_SLOT_FREE.epoch(0);

        let cpu_slot_waiter = spawn_parked_waiter(RefusalKind::CpuSlots(1), Duration::from_secs(5));
        let budget_waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_millis(250));

        // SAFETY: `map_a` holds a live 4 KiB allocation from `alloc_map` above.
        unsafe { free_map(map_a.as_mut_ptr()) };

        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64, "partially occupied small page stays charged");
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before, "slot-only free must not advance BUDGET_FREE");
        assert_eq!(GPU_SLOT_FREE.epoch(0), gpu_epoch_before, "CPU slot-only free must not advance GPU_SLOT_FREE");
        assert_eq!(CPU_SLOT_FREE.epoch(0), cpu_epoch_before + 1, "CPU slot-only free must advance CPU_SLOT_FREE");

        let cpu_waited = cpu_slot_waiter.join();
        assert!(
            cpu_waited < Duration::from_secs(1),
            "CPU slot-only free must wake CPU slot waiter promptly (waited {cpu_waited:?})"
        );

        let budget_waited = budget_waiter.join();
        assert!(
            budget_waited >= Duration::from_millis(120),
            "slot-only free must not wake parked budget waiter early (waited {budget_waited:?})"
        );

        // Repeated slot churn on another thread inside the still-charged page must leave
        // the refusing thread's budget refusal streak throttled (not reset to 16 fresh retries).
        let mut map_c = single_virtual_map(SLOT as u64);
        let churner = std::thread::spawn(move || {
            for _ in 0..4 {
                // SAFETY: valid 4 KiB map allocated and freed in the already-charged small page.
                assert!(unsafe { alloc_map(map_c.as_mut_ptr()) });
                // SAFETY: as above.
                unsafe { free_map(map_c.as_mut_ptr()) };
            }
        });
        churner.join().expect("churn thread should join");
        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before);
        let streak_wait_start = Instant::now();
        backoff_refusal_with(RefusalKind::Budget, Duration::from_millis(80));
        let streak_waited = streak_wait_start.elapsed();
        assert!(
            streak_waited >= Duration::from_millis(45),
            "slot-only churn on another thread must not reset budget refusal streak (waited {streak_waited:?})"
        );

        // Companion case: freeing the last live slot (`map_b`) empties the 64 KiB page,
        // lowers `g_mem_stream_pool_used`, advances `BUDGET_FREE`, and wakes a parked
        // budget waiter immediately.
        let empty_waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_secs(5));

        // SAFETY: `map_b` holds the last live slot in the 64 KiB small page.
        unsafe { free_map(map_b.as_mut_ptr()) };

        assert_eq!(TEST_USED.load(Relaxed), 0, "emptying the small page must return charged bytes");
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before + 1, "returning charged bytes must advance BUDGET_FREE");
        let empty_waited = empty_waiter.join();
        assert!(
            empty_waited < Duration::from_secs(1),
            "emptying the small page must wake parked budget waiter promptly (waited {empty_waited:?})"
        );

        // With 128 KiB free again, the previously budget-refused 128 KiB map now succeeds.
        // SAFETY: valid 1-virtual-chunk 128 KiB map.
        assert!(unsafe { alloc_map(map_big.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);
        // SAFETY: `map_big` is live.
        unsafe { free_map(map_big.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_all_waiters_zero();
        assert_eq!(BREACHES.load(Relaxed), breaches_before, "test must not trigger any allocator breaches");
    }

    #[test]
    fn partial_handout_budget_refusal_stays_throttled_across_unrelated_slot_churn() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let breaches_before = BREACHES.load(Relaxed);
        // 3 pages (192 KiB) budget: 1 CPU page (15/16 slots pinned) + 1 GPU page (16/16 slots
        // pinned) leaves 64 KiB of budget headroom and 1 free CPU slot.
        let _arena = TestArena::open(6, (3 * PAGE) as u64);

        let mut cpu_pinned = single_virtual_map((15 * SLOT) as u64);
        let mut gpu_pinned_a = single_physical_map((15 * SLOT) as u64);
        let mut gpu_pinned_b = single_physical_map(SLOT as u64);
        // SAFETY: valid single-chunk maps for the duration of each call.
        assert!(unsafe { alloc_map(cpu_pinned.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(gpu_pinned_a.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(gpu_pinned_b.as_mut_ptr()) });
        assert_eq!(
            map_dest(&gpu_pinned_a) / PAGE,
            map_dest(&gpu_pinned_b) / PAGE,
            "both GPU chunks must fill one 64 KiB GPU small page"
        );
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);

        // Mixed map: 8 KiB virtual (2 CPU slots) + 4 KiB physical (1 GPU slot). Combined
        // estimate rounds to 64 KiB, passing the precheck. The 8 KiB virtual chunk cannot
        // fit in the 1 free CPU slot and takes a temporary CPU page (consuming the 64 KiB
        // headroom); the 4 KiB physical chunk then hits the budget cap (no free GPU slots)
        // and rolls back the temporary CPU page.
        let mut mixed = mixed_small_map((2 * SLOT) as u64, SLOT as u64);
        reset_refusal_spin();
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            // SAFETY: valid 1-virtual + 1-physical chunk resource map.
            assert!(!unsafe { alloc_map(mixed.as_mut_ptr()) });
        }
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64, "failed mixed hand-out must roll back");

        let budget_epoch_before = BUDGET_FREE.epoch(0);
        let cpu1_epoch_before = CPU_SLOT_FREE.epoch(0);
        let cpu2_epoch_before = CPU_SLOT_FREE.epoch(1);
        let gpu1_epoch_before = GPU_SLOT_FREE.epoch(0);

        let cpu1_waiter = spawn_parked_waiter(RefusalKind::CpuSlots(1), Duration::from_secs(5));
        let gpu1_waiter = spawn_parked_waiter(RefusalKind::GpuSlots(1), Duration::from_millis(250));

        // Churning the single remaining slot on the pinned CPU page must wake 1-slot CPU
        // waiters without waking or resetting the mixed map's `GpuSlots(1)` refusal streak.
        let mut map_churn = single_virtual_map(SLOT as u64);
        let churner = std::thread::spawn(move || {
            for _ in 0..4 {
                // SAFETY: valid 4 KiB virtual chunk fitting in the pinned CPU page's 1 free slot.
                assert!(unsafe { alloc_map(map_churn.as_mut_ptr()) });
                // SAFETY: as above.
                unsafe { free_map(map_churn.as_mut_ptr()) };
            }
        });
        churner.join().expect("churn thread should join");

        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before, "CPU 1-slot churn must not advance BUDGET_FREE");
        assert_eq!(GPU_SLOT_FREE.epoch(0), gpu1_epoch_before, "CPU 1-slot churn must not advance GPU_SLOT_FREE");
        assert_eq!(
            CPU_SLOT_FREE.epoch(1),
            cpu2_epoch_before,
            "CPU 1-slot churn must not advance 2-slot CPU epoch"
        );
        assert!(CPU_SLOT_FREE.epoch(0) > cpu1_epoch_before, "CPU 1-slot churn must advance 1-slot CPU epoch");

        let cpu1_waited = cpu1_waiter.join();
        assert!(
            cpu1_waited < Duration::from_secs(1),
            "CPU 1-slot churn must wake 1-slot CPU waiter promptly (waited {cpu1_waited:?})"
        );
        let gpu1_waited = gpu1_waiter.join();
        assert!(
            gpu1_waited >= Duration::from_millis(120),
            "CPU 1-slot churn must not wake parked GpuSlots(1) waiter early (waited {gpu1_waited:?})"
        );

        // The refusing thread's `GpuSlots(1)` streak must remain throttled across CPU churn.
        let streak_start = Instant::now();
        backoff_refusal_with(RefusalKind::GpuSlots(1), Duration::from_millis(80));
        let streak_waited = streak_start.elapsed();
        assert!(
            streak_waited >= Duration::from_millis(45),
            "unrelated CPU slot churn must not reset GpuSlots(1) refusal streak (waited {streak_waited:?})"
        );

        // Relevant slot free: releasing 1 GPU slot keeps `used` unchanged yet wakes
        // `GpuSlots(1)` promptly and lets the mixed map succeed.
        let gpu_slot_wake = spawn_parked_waiter(RefusalKind::GpuSlots(1), Duration::from_secs(5));
        // SAFETY: `gpu_pinned_b` holds a live 4 KiB GPU slot.
        unsafe { free_map(gpu_pinned_b.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before);
        assert_eq!(GPU_SLOT_FREE.epoch(0), gpu1_epoch_before + 1);
        let gpu_slot_waited = gpu_slot_wake.join();
        assert!(
            gpu_slot_waited < Duration::from_secs(1),
            "relevant GPU slot free must wake GpuSlots(1) waiter promptly (waited {gpu_slot_waited:?})"
        );
        // SAFETY: valid mixed map; now succeeds using the 64 KiB headroom + freed GPU slot.
        assert!(unsafe { alloc_map(mixed.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), (3 * PAGE) as u64);
        // SAFETY: `mixed` is live.
        unsafe { free_map(mixed.as_mut_ptr()) };

        // Re-fill the GPU small page so `mixed` is blocked again, then verify that freeing
        // budget headroom (emptying the pinned CPU page) also wakes `GpuSlots(1)` promptly
        // and lets `mixed` succeed.
        // SAFETY: valid 4 KiB physical chunk.
        assert!(unsafe { alloc_map(gpu_pinned_b.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);
        // SAFETY: valid mixed map; blocked again with GPU page full and 64 KiB headroom.
        assert!(!unsafe { alloc_map(mixed.as_mut_ptr()) });

        let budget_epoch_before_empty = BUDGET_FREE.epoch(0);
        let gpu_epoch_before_empty = GPU_SLOT_FREE.epoch(0);
        let budget_wake = spawn_parked_waiter(RefusalKind::GpuSlots(1), Duration::from_secs(5));
        // SAFETY: `cpu_pinned` holds all live slots of the CPU small page.
        unsafe { free_map(cpu_pinned.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before_empty + 1);
        assert_eq!(GPU_SLOT_FREE.epoch(0), gpu_epoch_before_empty + 1);
        let budget_wake_waited = budget_wake.join();
        assert!(
            budget_wake_waited < Duration::from_secs(1),
            "freeing budget headroom must wake GpuSlots(1) waiter promptly (waited {budget_wake_waited:?})"
        );
        // SAFETY: valid mixed map; now succeeds with 128 KiB budget headroom.
        assert!(unsafe { alloc_map(mixed.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), (3 * PAGE) as u64);

        // SAFETY: clean up all live maps.
        unsafe {
            free_map(mixed.as_mut_ptr());
            free_map(gpu_pinned_b.as_mut_ptr());
            free_map(gpu_pinned_a.as_mut_ptr());
        }
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_all_waiters_zero();
        assert_eq!(BREACHES.load(Relaxed), breaches_before, "test must not trigger any allocator breaches");
    }

    #[test]
    fn scale_category_budgets_protects_small_categories_without_inflating_total() {
        let mb = |n: u64| n << 20;
        let kb = |n: u64| n << 10;
        let own = mb(6236);
        let asked = mb(3000);
        let orig: [u64; CATEGORIES] = [
            mb(2500),
            mb(1500),
            mb(800),
            mb(600),
            mb(400),
            mb(200),
            mb(150),
            mb(48),
            kb(7936), // ~7.75 MiB
            kb(832),  // ~0.81 MiB
        ];
        let out = scale_category_budgets(own, asked, &orig);
        // Every output is 64 KiB aligned and never exceeds its original budget.
        for i in 0..CATEGORIES {
            assert_eq!(out[i] & 0xFFFF, 0, "category {i} must be 64 KiB aligned");
            assert!(out[i] <= orig[i], "category {i} must not exceed original");
        }
        // Small categories keep their full original cap; medium category keeps the 32 MiB floor.
        assert_eq!(out[9], orig[9] & !0xFFFF);
        assert_eq!(out[8], orig[8] & !0xFFFF);
        assert_eq!(out[7], CATEGORY_FLOOR);
        // Sum of all categories stays at or below uniform scaling.
        let uniform_sum: u64 = orig
            .iter()
            .map(|&c| ((u128::from(c) * u128::from(asked) / u128::from(own)) as u64) & !0xFFFF)
            .sum();
        let out_sum: u64 = out.iter().sum();
        assert!(out_sum <= uniform_sum, "total {out_sum} exceeded uniform {uniform_sum}");
        assert!(uniform_sum - out_sum <= mb(2), "total lost too much to rounding");

        // Tiny asked budget where headroom cannot cover the floor falls back to uniform scaling.
        let tiny_asked = mb(64);
        let tiny_out = scale_category_budgets(own, tiny_asked, &orig);
        for i in 0..CATEGORIES {
            let expected = ((u128::from(orig[i]) * u128::from(tiny_asked) / u128::from(own)) as u64) & !0xFFFF;
            assert_eq!(tiny_out[i], expected);
        }
    }
}
