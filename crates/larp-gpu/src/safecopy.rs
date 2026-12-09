//! Reads of title memory in place, without a call into the system (x86_64
//! builds), where we know the pages are readable before touching them.
//!
//! A refresh reads title memory through the kernel
//! (`crate::host::copy_mapped`, `ReadProcessMemory` of our own process) so
//! that a page that is not there (the runtime remapping it, a streamed
//! texture's missing mips) makes the read fail instead of faulting. That is
//! a system call per range: 19,592 a frame in the refresh phase of one run,
//! 75.9 ms with their bytes, and under Wine each one also takes the lock
//! over the process's memory map.
//!
//! Here the bytes are copied by an unrolled SSE2 leaf routine up to 1 KiB
//! (falling back to `rep movsb` above 1 KiB to preserve ERMS/FSRM throughput
//! across alignments and L2-spilling sizes), only where the source is
//! known readable from our own notes, decided before the copy
//! (`crate::watch::read_only_why`): every 64 KiB block of the range is
//! view memory we made read-only ourselves and the runtime has not remapped
//! since, and the copy runs while the runtime cannot remap it
//! (`crate::watch::title_memory_reading_now`). Only into memory of ours
//! (`crate::host::read_to`). Anything else (write-watched heaps, whose
//! protection is the title's; blocks open for writing; memory that is no
//! title memory, such as the thread stack beside title memory that one run
//! read through its guard page) goes through the kernel, as before.
//!
//! Two kinds of memory are read in place with the guards not asked:
//! - a range that lies whole in one of the title's heaps committed at their
//!   reservation, the write-combined heap and the coherent heaps
//!   (`crate::regions::in_committed_heap`), with nothing asked at all: the
//!   title makes each with one call that reserves and commits it readable
//!   and writable, the runtime answers the call with plain committed memory
//!   and maps no view into it (`larp_hle`, `XMemVirtualAlloc`), the
//!   title has no call that changes a protection, and it frees them only as
//!   it ends. Buffer objects' and taken buffers' bytes are read from them
//!   at every close of a lock;
//! - a range that views the runtime mapped show whole
//!   (`crate::titleviews::shown`), asked while the mapping holds still, for
//!   every reader ([`read`] says why such a view is readable).
//!
//! A vectored handler stays as a backstop: an access violation or in-page
//! error within the copy routine's load/store range sends the thread to the
//! failure return, and the kernel then reads the range. The reads above
//! expect none; one reader relies on it ([`copy_known`] of memory that
//! may be gone). Guard pages and stack overflows are not taken.

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    ".section .text,\"xr\"",
    ".p2align 4",
    ".globl larp_read_in_place_small",
    ".def larp_read_in_place_small; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_small",
    "larp_read_in_place_small:",
    ".seh_endprologue",
    ".globl larp_read_in_place_small_start",
    "larp_read_in_place_small_start:",
    "cmp r8, 64",
    "jb 2f",
    "1:",
    "movdqu xmm0, xmmword ptr [rdx]",
    "movdqu xmm1, xmmword ptr [rdx + 16]",
    "movdqu xmm2, xmmword ptr [rdx + 32]",
    "movdqu xmm3, xmmword ptr [rdx + 48]",
    "movdqu xmmword ptr [rcx], xmm0",
    "movdqu xmmword ptr [rcx + 16], xmm1",
    "movdqu xmmword ptr [rcx + 32], xmm2",
    "movdqu xmmword ptr [rcx + 48], xmm3",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "cmp r8, 64",
    "jae 1b",
    "2:",
    "cmp r8, 16",
    "jb 4f",
    "3:",
    "movdqu xmm0, xmmword ptr [rdx]",
    "movdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "cmp r8, 16",
    "jae 3b",
    "4:",
    "test r8, r8",
    "jz 8f",
    "test r8, 8",
    "jz 5f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "5:",
    "test r8, 4",
    "jz 6f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "6:",
    "test r8, 2",
    "jz 7f",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "7:",
    "test r8, 1",
    "jz 8f",
    "mov al, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "8:",
    ".globl larp_read_in_place_small_end",
    "larp_read_in_place_small_end:",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_small_fault",
    "larp_read_in_place_small_fault:",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
    ".p2align 4",
    ".globl larp_read_in_place",
    ".def larp_read_in_place; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place",
    "larp_read_in_place:",
    "push rdi",
    ".seh_pushreg rdi",
    "push rsi",
    ".seh_pushreg rsi",
    ".seh_endprologue",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    ".globl larp_read_in_place_at",
    "larp_read_in_place_at:",
    "rep movsb",
    "xor eax, eax",
    "pop rsi",
    "pop rdi",
    "ret",
    ".globl larp_read_in_place_fault",
    "larp_read_in_place_fault:",
    "mov eax, 1",
    "pop rsi",
    "pop rdi",
    "ret",
    ".seh_endproc",
);

/// Up to 1 KiB, the SSE2 leaf routine avoids `rep movsb` startup and
/// callee-saved register push/pop overhead across alignments; above 1 KiB,
/// `rep movsb` preserves hardware ERMS/FSRM alignment and throughput.
#[cfg(target_arch = "x86_64")]
const SMALL_COPY_MAX: usize = 1024;

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    /// Leaf SSE2 forward copy for `<= SMALL_COPY_MAX` bytes; 0 if done, 1 if
    /// a page faulted (part of `dst` may be written). `src` and `dst` must not
    /// overlap (forward copy, not `memmove`-safe).
    fn larp_read_in_place_small(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Copies `len` bytes from `src` to `dst` with `rep movsb`; 0 if done, 1
    /// if a page faulted (part of `dst` may be written). `src` and `dst` must
    /// not overlap (forward copy, not `memmove`-safe).
    fn larp_read_in_place(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Faulting-instruction ranges and their failure return addresses.
    static larp_read_in_place_small_start: u8;
    static larp_read_in_place_small_end: u8;
    static larp_read_in_place_small_fault: u8;
    static larp_read_in_place_at: u8;
    static larp_read_in_place_fault: u8;
}

/// Copies `len` bytes forward from `src` to `dst` under the VEH backstop.
///
/// # Safety
/// `dst` must be writable for `len` bytes, `[src, src + len)` and
/// `[dst, dst + len)` must not overlap (not `memmove`-safe), and [`install`]
/// must have registered the vectored handler.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn read_in_place(dst: *mut u8, src: *const u8, len: usize) -> bool {
    // SAFETY: caller guarantees `dst` is writable for `len` bytes, `src` and
    // `dst` do not overlap, and VEH is installed.
    unsafe {
        if len <= SMALL_COPY_MAX {
            larp_read_in_place_small(dst, src, len) == 0
        } else {
            larp_read_in_place(dst, src, len) == 0
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_IN_PAGE_ERROR, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched and the
        // faulting thread's context.
        unsafe {
            let r = &*(*info).ExceptionRecord;
            let code = r.ExceptionCode;
            if code != EXCEPTION_ACCESS_VIOLATION as NTSTATUS && code != EXCEPTION_IN_PAGE_ERROR as NTSTATUS {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let context = &mut *(*info).ContextRecord;
            let rip = context.Rip as usize;
            let start = std::ptr::addr_of!(larp_read_in_place_small_start) as usize;
            let end = std::ptr::addr_of!(larp_read_in_place_small_end) as usize;
            if (start..end).contains(&rip) {
                // Not expected (the source is known readable, the destination
                // is ours): the kernel reads the range, as it would have.
                context.Rip = std::ptr::addr_of!(larp_read_in_place_small_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            if rip == std::ptr::addr_of!(larp_read_in_place_at) as usize {
                context.Rip = std::ptr::addr_of!(larp_read_in_place_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler reads the exception and moves only a thread that
    // faulted within our copy routines to that routine's failure return.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_fault));
    });
}

/// Since the last frame-rate line, reads of title memory that went through
/// the kernel, by why, as (reads, bytes): 0 into title memory (a title
/// buffer copy), 1 unused, 2 the runtime was changing the
/// range's mapping, 3 the guards' lock was held, 4 view memory the guards
/// know but do not hold read-only now, 5 memory the guards do not keep.
pub(crate) static NOT_IN_PLACE: [[std::sync::atomic::AtomicU64; 2]; 6] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 6];

/// Counts a read the kernel does, `why` as in [`NOT_IN_PLACE`].
pub(crate) fn not_in_place(why: usize, len: usize) {
    NOT_IN_PLACE[why][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    NOT_IN_PLACE[why][1].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
}

/// How a copy or fill step's first read of title memory went
/// ([`step`]); the index of a row of [`STEPS`].
pub(crate) mod how {
    /// In place: views the runtime mapped show every byte ([`super::read`]).
    pub(crate) const VIEWS: u8 = 0;
    /// In place by the guards' rule (blocks read-only by our hand).
    pub(crate) const GUARDS: u8 = 1;
    /// Done on the card (`host::copy_late`, `host::fill_late`): no
    /// read on the CPU.
    #[cfg(feature = "diagnostics")]
    pub(crate) const CARD: u8 = 2;
    /// Through the kernel: the destination is title memory (a title buffer
    /// copy on the CPU), which is only written through it.
    pub(crate) const TITLE_DST: u8 = 3;
    /// Through the kernel: views do not show every byte and the guards'
    /// rule says no.
    pub(crate) const NOT_SHOWN: u8 = 4;
    /// Through the kernel: the runtime was changing the range's mapping.
    pub(crate) const CHANGING: u8 = 5;
    /// Through the kernel: the copy in place faulted (expected never).
    pub(crate) const FAULTED: u8 = 6;
    /// In place: the source lies whole in a heap of the title's committed
    /// at its reservation, for the run ([`super::read`]).
    pub(crate) const HEAPS: u8 = 7;
    /// No read of title memory (nothing to copy, or a diagnostics copy
    /// mode).
    pub(crate) const NONE: u8 = 8;
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = 9;
}

/// Outside a step.
const NOT_STEP: u8 = u8::MAX;

thread_local! {
    /// In a copy or fill step: [`how::NONE`] until its first read says how
    /// it went; [`NOT_STEP`] outside one.
    static STEP: std::cell::Cell<u8> = const { std::cell::Cell::new(NOT_STEP) };
}

/// While it lives, reads of title memory on this thread are a copy or
/// fill step's ([`step`]).
pub(crate) struct Step(());

impl Step {
    /// How the step's first read went ([`how`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn how(&self) -> u8 {
        STEP.with(|s| s.get())
    }
}

impl Drop for Step {
    fn drop(&mut self) {
        STEP.with(|s| s.set(NOT_STEP));
    }
}

/// Reads of title memory on this thread are a copy or fill step's until
/// what it returns is dropped.
pub(crate) fn step() -> Step {
    STEP.with(|s| s.set(how::NONE));
    Step(())
}

/// Notes how a read went, if it is a step's first.
pub(crate) fn step_read(how: u8) {
    STEP.with(|s| {
        if s.get() == how::NONE {
            s.set(how);
        }
    });
}

/// Diagnostics: copy and fill steps since the last line, by producer
/// (`crate::host::StepFrom`) and [`how`] their first read went, as
/// (steps, bytes).
#[cfg(feature = "diagnostics")]
static STEPS: [[[std::sync::atomic::AtomicU64; 2]; how::N]; crate::host::StepFrom::N] =
    [const { [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; how::N] }; crate::host::StepFrom::N];

/// Diagnostics: counts a step of `from` of `len` bytes that went `how`.
#[cfg(feature = "diagnostics")]
pub(crate) fn count_step(from: crate::host::StepFrom, how: u8, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let row = &STEPS[from as usize][usize::from(how).min(how::N - 1)];
    row[0].fetch_add(1, Relaxed);
    row[1].fetch_add(len as u64, Relaxed);
}

/// Diagnostics: the steps' lines, one per producer that made steps, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn steps_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    for from in crate::host::StepFrom::ALL {
        let r: Vec<[f64; 2]> = STEPS[from as usize]
            .iter()
            .map(|r| [r[0].swap(0, Relaxed) as f64 / frames, r[1].swap(0, Relaxed) as f64 / 1e6 / frames])
            .collect();
        let (steps, mb) = r.iter().fold((0.0, 0.0), |(n, b), r| (n + r[0], b + r[1]));
        if steps == 0.0 {
            continue;
        }
        let kernel: f64 = [how::TITLE_DST, how::NOT_SHOWN, how::CHANGING, how::FAULTED]
            .iter()
            .map(|&h| r[usize::from(h)][0])
            .sum();
        let f = |h: u8| {
            let r = r[usize::from(h)];
            format!("{:.0} ({:.2} MB)", r[0], r[1])
        };
        tracing::debug!(
            "  copy and fill steps per frame, {}: {steps:.0} steps, {mb:.2} MB; in place by the runtime's views {}, \
             by the guards' rule {}, in a heap committed at its reservation {}; on the card {}; through the kernel {kernel:.0}: the destination title memory {}, \
             views not showing every byte {}, the runtime changing the mapping {}, the copy in place faulted {}; \
             no read {}",
            from.name(),
            f(how::VIEWS),
            f(how::GUARDS),
            f(how::HEAPS),
            f(how::CARD),
            f(how::TITLE_DST),
            f(how::NOT_SHOWN),
            f(how::CHANGING),
            f(how::FAULTED),
            f(how::NONE),
        );
    }
}

/// Copies `len` bytes of title memory at `src` to `dst` with the in-place
/// copy routine and nothing asked first: for a source the caller knows
/// committed (the fed heap's memory, `crate::heapfeed`, shown whole by the
/// runtime's views when its card buffer was made, and reserved for the
/// run), or for one that may be gone, where a failed read is the answer
/// (a piece's system copy in the streaming allocator's arena, read by the
/// rectangle expansion at submission: `crate::draw`). False if a page
/// faulted (the vectored handler's backstop; part of `dst` may be
/// written): the caller then reads through the kernel or gives up. `dst`
/// is mapped writable memory of ours of `len` bytes that does not overlap
/// `[src, src + len)` (forward copy, not `memmove`-safe).
pub(crate) fn copy_known(src: *const u8, dst: *mut u8, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        install();
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; a fault reading the source goes to the failure return.
        unsafe { read_in_place(dst, src, len) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        false
    }
}

/// Copies `len` bytes of title memory at `src` to `dst` in place; false if
/// it did not (the source is not known readable, the runtime is changing
/// the range's mapping, or reads in place are off): the caller then reads
/// through the kernel. `dst` is mapped writable memory of ours of `len`
/// bytes that does not overlap `[src, src + len)` (forward copy, not
/// `memmove`-safe).
///
/// A source that views the runtime mapped show whole is read in place,
/// whoever reads it. The guards' rule
/// ([`crate::watch::read_only_why`]) knows readable only what they made
/// read-only themselves; memory nothing guards would go to the kernel. A
/// view the runtime mapped and told of (`crate::titleviews::title_memory_view`) is
/// committed (`xmem` commits a reserved section's pages before it tells;
/// under Wine the section is committed whole) and read-write, or read-only
/// by the guards' hand; it stays so until the runtime changes the mapping,
/// which it does only under [`crate::watch::title_memory_remapping`] and
/// after taking the view out of the table
/// ([`crate::watch::title_memory_remapped`]). The read holds
/// [`crate::watch::title_memory_reading_now`] across the question and the
/// copy, so a view found there stays mapped until the bytes are read.
///
/// What it assumes, as the guards do: the title changes view memory's
/// mapping and protection only through the runtime. If not, the copy
/// faults, the vectored handler sends it to the failure return, and the
/// kernel reads the range (counted as "the copy faulted").
pub(crate) fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        install();
        // A heap the title committed at its reservation: no view of the
        // runtime's, so nothing there is remapped or guarded and neither is
        // asked.
        if crate::regions::in_committed_heap(src as usize, len) {
            // SAFETY: `dst` is the caller's mapped writable memory of `len`
            // bytes; the source is committed readable memory of the
            // title's for the run (a fault goes to the failure return).
            let done = crate::vmcalls::timed(
                || unsafe { read_in_place(dst, src, len) },
                |_| crate::vmcalls::Vm::ReadInPlace,
            );
            step_read(if done { how::HEAPS } else { how::FAULTED });
            return done;
        }
        // While the runtime cannot change what the range shows; if it is
        // changing it now, the kernel reads it (and waits for it there).
        let Some(_held) = crate::watch::title_memory_reading_now(src as usize, len) else {
            not_in_place(2, len);
            step_read(how::CHANGING);
            return false;
        };
        // A source that views the runtime mapped show whole, asked while
        // the mapping holds still: a step's or any other reader's.
        let shown = crate::titleviews::shown(src as usize, len);
        let taken = if shown {
            how::VIEWS
        } else {
            // Known readable, asked while the mapping holds still.
            let why = crate::watch::read_only_why(src as usize, len);
            if why != 0 {
                not_in_place(2 + usize::from(why), len);
                step_read(how::NOT_SHOWN);
                return false;
            }
            how::GUARDS
        };
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; the source's pages are committed and read-only by our
        // hand, or shown by views the runtime mapped committed, and stay
        // committed while `_held` is held.
        let done = crate::vmcalls::timed(
            || unsafe { read_in_place(dst, src, len) },
            |_| crate::vmcalls::Vm::ReadInPlace,
        );
        step_read(if done { taken } else { how::FAULTED });
        done
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        false
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::{SMALL_COPY_MAX, copy_known, install, larp_read_in_place, larp_read_in_place_small, read_in_place};

    #[test]
    fn small_copy_matches_exact_bytes_across_lengths_and_alignments() {
        install();
        let mut src = vec![0u8; SMALL_COPY_MAX + 256];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xff) as u8;
        }
        let mut dst = vec![0xA5u8; SMALL_COPY_MAX + 256];
        let lengths = [
            0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 95, 96, 127, 128, 129, 255, 256,
            512, 1023, SMALL_COPY_MAX, SMALL_COPY_MAX + 1, SMALL_COPY_MAX + 137,
        ];
        for len in lengths {
            for src_off in [0usize, 1, 7, 15, 31] {
                for dst_off in [0usize, 1, 3, 15, 31] {
                    dst.fill(0xA5);
                    assert!(copy_known(
                        src[src_off..].as_ptr(),
                        dst[dst_off..].as_mut_ptr(),
                        len,
                    ));
                    assert!(dst[..dst_off].iter().all(|&b| b == 0xA5));
                    assert_eq!(&dst[dst_off..dst_off + len], &src[src_off..src_off + len]);
                    assert_eq!(dst[dst_off + len], 0xA5);
                }
            }
        }
    }

    #[test]
    fn small_and_large_copy_recover_cleanly_from_faults() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
            VirtualProtect,
        };
        let mut dst = vec![0u8; SMALL_COPY_MAX + 128];
        // Null source hits 64B/16B loops, 8/4/2/1 scalar tails, and >SMALL_COPY_MAX rep movsb.
        for len in [1, 2, 4, 8, 15, 16, 32, 64, 128, 256, SMALL_COPY_MAX, SMALL_COPY_MAX + 64] {
            assert!(!copy_known(std::ptr::null(), dst.as_mut_ptr(), len));
        }
        // Cross a readable page into a PAGE_NOACCESS page so the fault occurs mid-copy.
        // SAFETY: allocating two pages for this test and freeing them before return.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!base.is_null());
        let mut old = 0u32;
        // SAFETY: second page lies within the 8192-byte allocation.
        let ok = unsafe { VirtualProtect((base as *mut u8).add(4096).cast(), 4096, PAGE_NOACCESS, &mut old) };
        assert_ne!(ok, 0);
        for back in [1usize, 4, 8, 16, 32, 64, 100, 128, 200] {
            // SAFETY: `base + 4096 - back` starts inside the readable page and crosses into PAGE_NOACCESS.
            let src = unsafe { (base as *const u8).add(4096 - back) };
            let len = back + 32;
            assert!(!copy_known(src, dst.as_mut_ptr(), len));
            // SAFETY: VEH is installed by `copy_known` above; `dst` is writable for `len` bytes.
            assert_ne!(unsafe { larp_read_in_place_small(dst.as_mut_ptr(), src, len) }, 0);
            // SAFETY: VEH is installed by `copy_known` above; `dst` is writable for `len` bytes.
            assert_ne!(unsafe { larp_read_in_place(dst.as_mut_ptr(), src, len) }, 0);
        }
        // Verify >SMALL_COPY_MAX (`rep movsb`) mid-copy fault recovery through `copy_known`.
        // SAFETY: `base + 4096 - 64` crosses into PAGE_NOACCESS.
        let src_large = unsafe { (base as *const u8).add(4096 - 64) };
        assert!(!copy_known(src_large, dst.as_mut_ptr(), SMALL_COPY_MAX + 64));
        // SAFETY: matches the VirtualAlloc above.
        unsafe {
            VirtualFree(base, 0, MEM_RELEASE);
        }
    }

    #[test]
    #[ignore = "microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_safecopy_vs_rep_movsb() {
        use std::hint::black_box;
        use std::time::Instant;

        install();
        let max_len = 65_536usize;
        let src = vec![0x5Au8; max_len + 64];
        let mut dst = vec![0u8; max_len + 64];
        println!("off |      size |  rep movsb (ns / GB/s) | read_in_place (ns / GB/s) | speedup");
        for &off in &[0usize, 16] {
            for &len in &[16usize, 64, 128, 256, 512, 1024, 4096, 16_384, 65_536] {
                let iters = (64_000_000usize / len.max(64)).clamp(400, 1_000_000);
                let s = src[off..].as_ptr();
                let d = dst[off..].as_mut_ptr();

                for _ in 0..64 {
                    // SAFETY: `d` and `s` are valid for `len` bytes and VEH is installed.
                    unsafe { larp_read_in_place(d, s, len) };
                }
                let t0 = Instant::now();
                for _ in 0..iters {
                    // SAFETY: exact baseline `rep movsb` routine.
                    let rc = unsafe { larp_read_in_place(black_box(d), black_box(s), black_box(len)) };
                    black_box(rc);
                }
                let rep_ns = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;

                let t1 = Instant::now();
                for _ in 0..iters {
                    // SAFETY: `d` and `s` are valid for `len` bytes and VEH is installed.
                    let ok = unsafe { read_in_place(black_box(d), black_box(s), black_box(len)) };
                    black_box(ok);
                }
                let disp_ns = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;

                let gbps = |ns: f64| (len as f64) / ns;
                println!(
                    "{off:>3} | {len:>9} | {:>8.1} ns ({:>5.1} GB/s) | {:>11.1} ns ({:>5.1} GB/s) | {:>6.2}x",
                    rep_ns,
                    gbps(rep_ns),
                    disp_ns,
                    gbps(disp_ns),
                    rep_ns / disp_ns,
                );
            }
        }
    }
}
