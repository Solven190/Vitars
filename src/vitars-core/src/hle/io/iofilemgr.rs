//! SceIoFilemgr: file IO over a host virtual filesystem.
//!
//! This is the path a real title's asset reads take, and - via `sceIoWrite` to
//! fd 1 - the sink newlib's stdout resolves to. The backing store is a host-only
//! path->bytes map ([`VitaState`] `fs`): read files are preloaded by the harness,
//! write opens create/truncate entries, and fd 1/2 are the captured console
//! streams. No real filesystem is touched, so runs stay deterministic.
//!
//! Most handlers use `#[hostcall]` for the AAPCS marshalling; `sceIoLseek` is
//! hand-written because its 64-bit `SceOff` offset and return do not fit the
//! macro's 32-bit value model (the offset lands in the r2:r3 even-aligned pair,
//! the return in r0:r1).

use crate::SvcOutcome;
use crate::host_calls::{GuestCtx, VitaState};
use crate::hostcall;

/// Bound on a path string read from guest memory.
const MAX_PATH: usize = 1024;

/// Modelled sequential read bandwidth, in KiB per second
/// (`VITARS_IO_BANDWIDTH_KIBPS`; `0` disables the model entirely).
///
/// Our reads are served from a host `path -> bytes` map, so without this they complete in
/// zero guest time - and that is not a harmless speed-up, it changes ORDER. A title that
/// posts an asynchronous load job and then touches the thing being loaded expects the job
/// to still be in flight; with instant reads the job finishes in the frame it was posted,
/// its resource is released, and the consumer reads a dangling handle. That is the exact
/// shape of a retail racer's race-load crash: 4 MB of car + course data that takes about a
/// second off a real game card completed inside two frames here. That failure is the
/// thing this constant is chosen against - see the table below.
///
/// # Why this is 50 MiB/s, which is FASTER than the hardware
/// The model exists for ORDERING, not for fidelity to a particular device, and the
/// hardware is not the target: measured retail PS Vita memory cards read at about
/// 6-8 MB/s, so even the 10 MiB/s this defaulted to first was already faster than a
/// real console. Being slower than we need to be costs real time on every run - a title
/// whose front-end streams tens of megabytes spends tens of thousands of frames on a
/// loading screen - and buys nothing, because nothing here is trying to reproduce a
/// console's loading times.
///
/// So the figure is chosen as the FASTEST rate that still preserves ordering, and that
/// boundary is measured rather than guessed. Sweeping a retail racer's scripted gameplay run
/// (2500 frames, the title whose race-load crash this model was built for):
///
/// | `VITARS_IO_BANDWIDTH_KIBPS` | determinism signature |
/// |---|---|
/// | 10240 (10 MiB/s) | `0x24440860369ae8c9` |
/// | **25600, 51200 (25, 50 MiB/s)** | **`0xe5686dc22877ba86` - one plateau** |
/// | 102400 (100 MiB/s) | `0xc0182fa9dba87ebd` |
/// | 204800 (200 MiB/s) | `0xa061166e6b3304bb` |
/// | 0 (model OFF, instant reads) | `0xa061166e6b3304bb` - **the same** |
///
/// The last row is the finding that fixes the number: at 200 MiB/s the title behaves
/// EXACTLY as it does with no model at all, so by then the model has stopped doing its
/// job. 25 and 50 MiB/s produce bit-identical behaviour, so 50 is the top of a plateau
/// where the title cannot tell the difference from the conservative setting - with a 4x
/// margin below the point where the model stops mattering.
///
/// A second title (a retail skater with a real `@assert`) was swept the same way and is
/// bit-identical at EVERY value including `0` - it is small enough not to be I/O-bound
/// at all. That is a no-regression check, not a second boundary measurement, and it is
/// recorded as such: only a title that streams can locate this number.
///
/// Raise this further only with the same measurement, on a title that streams: a value
/// that reproduces the `0` row is not a fast model, it is no model.
///
/// Deterministic: the delay is a pure function of the byte count, so a run is as
/// reproducible as it was with instant reads.
///
/// A first attempt at this parked the reader on the GAME clock (`sleep_park`) and
/// livelocked: `virtual_us` advances a frame per display FLIP and otherwise only on the
/// scheduler's nothing-is-runnable idle path, so a title waiting for its load produced no
/// flips, a sibling polling with a zero-length delay kept the idle path finding a deadline
/// that bought no time, and the clock stood still at ANY bandwidth including 1 GiB/s. The
/// park is now charged against a separate storage clock (`VitaState::io_park`) that
/// advances on flips, on scheduler quanta and on the idle path, so it cannot depend on the
/// thing it is blocking.
const DEFAULT_BANDWIDTH_KIBPS: u64 = 50 * 1024;

/// Fixed per-request cost in microseconds (`VITARS_IO_REQUEST_US`): the command
/// round-trip a read pays whatever its size, so a stream of small reads is not free either.
const DEFAULT_REQUEST_US: u64 = 200;

/// THROUGH THE KNOB SEAM, NOT `std::env` DIRECTLY.
///
/// Every knob below (`VITARS_IO_BANDWIDTH_KIBPS`, `VITARS_IO_REQUEST_US`,
/// `VITARS_IO_PARK_THRESHOLD_US`) used to read `std::env::var` directly, which a
/// host embedder supplying knobs through its own table cannot set - so the whole
/// storage model was UNCONFIGURABLE there, and an A/B against it silently ran a
/// single arm [[vitars-a-verdict-over-a-broken-key-is-void]]. Found when a device
/// dump reported `sceIoPread` at 1,497 us/call: a park paid in >= 2 ms blocks is
/// exactly this model's shape, and there was no way to switch it off there and see.
///
/// Identical on the desktop - `knobs::var` falls through to `std::env::var` - and identical
/// with no knob set, which is every product run.
fn env_u64(name: &str, default: u64) -> u64 {
    crate::knobs::var(name)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default)
}

/// The modelled time a read of `bytes` bytes takes, in microseconds, or `None` when the
/// model is switched off (bandwidth 0) or the transfer is empty.
fn read_latency_us(bytes: usize) -> Option<u64> {
    use std::sync::OnceLock;
    static CFG: OnceLock<(u64, u64)> = OnceLock::new();
    let &(kibps, request_us) = CFG.get_or_init(|| {
        (
            env_u64("VITARS_IO_BANDWIDTH_KIBPS", DEFAULT_BANDWIDTH_KIBPS),
            env_u64("VITARS_IO_REQUEST_US", DEFAULT_REQUEST_US),
        )
    });
    if kibps == 0 || bytes == 0 {
        return None;
    }
    // bytes / (kibps * 1024) seconds, in microseconds, rounded up so a sub-microsecond
    // read still costs something.
    let transfer_us = (bytes as u64 * 1_000_000).div_ceil(kibps * 1024);
    Some(request_us + transfer_us)
}

/// Smallest debt worth a context switch, in microseconds
/// (`VITARS_IO_PARK_THRESHOLD_US`). See [`charge_read`].
const DEFAULT_PARK_THRESHOLD_US: u64 = 2_000;

/// Charge the modelled cost of having transferred `bytes` to the calling thread, parking it
/// once the accrued debt is worth a context switch.
///
/// Parking on EVERY read is what a first attempt did, and it was unusable: a title's boot
/// issues an enormous number of small reads (a text parser reading a few bytes at a time),
/// and each park costs a full block/idle/clock-advance/resume round trip through the
/// scheduler. Booting stopped making progress at ANY bandwidth, including 1 GiB/s - which is
/// the measurement that shows the cost is the park COUNT, not the delay size.
///
/// Accumulating instead keeps the aggregate rate exactly as modelled (no time is discarded -
/// the debt is only deferred, then paid in full) while making the number of parks
/// proportional to bytes moved rather than to reads issued.
pub(super) fn charge_read(st: &mut VitaState, bytes: usize) -> SvcOutcome {
    accrue_read(st, bytes);
    park_for_debt(st)
}

/// Charge the modelled cost of `bytes` to the shared storage debt WITHOUT ever parking the
/// caller.
///
/// FOR A CALL THE GUEST CANNOT BE DESCHEDULED INSIDE.
///
/// The debt is [`VitaState`]-wide, not per thread, so nothing is discarded by accruing here
/// and paying at the next ordinary read on any thread: the aggregate transfer rate is the
/// same one [`charge_read`] models, only the thread that pays for it differs. That is the
/// whole point - a caller whose guest code is not re-entrant across a deschedule can still be
/// billed for its transfer without being the thread that sleeps for it.
///
/// MEASURED, and this is why the split exists: a title's movie demux loop checks its own stop
/// flag, calls `sceMp4GetNextUnitData`, and then walks its stream list with NO second check.
/// Its player's teardown sets that flag and FREES the list before joining the demux thread, so
/// any deschedule inside that one call lands the thread on a freed list. A 2 ms storage park
/// there turned a few-instruction guest race into a reliable `memory access out of bounds` -
/// see `vita::video::mp4_get_next_unit_data`.
pub(super) fn accrue_read(st: &mut VitaState, bytes: usize) {
    let Some(us) = read_latency_us(bytes) else {
        return;
    };
    if !st.is_preemptive() {
        // Cooperative hosts cannot park a thread at all; keep instant reads there.
        return;
    }
    st.add_io_debt_us(us);
}

/// Pay the accrued storage debt if it is worth a context switch, parking the caller for it.
pub(super) fn park_for_debt(st: &mut VitaState) -> SvcOutcome {
    if !st.is_preemptive() {
        return SvcOutcome::Continue;
    }
    use std::sync::OnceLock;
    static THRESHOLD: OnceLock<u64> = OnceLock::new();
    let threshold = *THRESHOLD
        .get_or_init(|| env_u64("VITARS_IO_PARK_THRESHOLD_US", DEFAULT_PARK_THRESHOLD_US));
    let debt = st.io_debt_us();
    if debt < threshold {
        return SvcOutcome::Continue;
    }
    st.take_io_debt_us();
    tracing::debug!(target: "vitars::io", thid = st.current_thread(), debt_us = debt, "storage park");
    st.io_park(debt);
    SvcOutcome::Block
}

/// Offset of `st_size` (SceOff, 64-bit) within SceIoStat: after `st_mode` (u32)
/// and `st_attr` (u32).
const STAT_SIZE_OFFSET: u32 = 8;

/// SceIoStat `st_mode` for a readable regular file: SCE_S_IFREG plus user/system
/// read permission (octal 020000 | 0400 | 04). A title that checks `SCE_S_ISREG`
/// before trusting the size needs the format bits set, not a bare zero.
const STAT_MODE_REGULAR_READABLE: u32 = 0o20000 | 0o400 | 0o4;
/// SceIoStat `st_attr` for a regular file: SCE_SO_IFREG.
const STAT_ATTR_REGULAR: u32 = 0x0020;

/// Unix microseconds as a 16-byte `SceDateTime`, or `None` when the year falls
/// outside 1..=9999. The guest struct has no room for a wider range, so an
/// out-of-range mtime stays zero rather than wrapping into a wrong date.
fn datetime_bytes(us: i64) -> Option<[u8; 16]> {
    let secs = us.div_euclid(1_000_000);
    let micro = us.rem_euclid(1_000_000);
    let (y, m, d) =
        crate::vita::services::rtc::civil_from_days(secs.div_euclid(86_400));
    if !(1..=9999).contains(&y) {
        return None;
    }
    let sod = secs.rem_euclid(86_400);
    let mut buf = [0u8; 16];
    for (i, f) in [
        y as u16,
        m as u16,
        d as u16,
        (sod / 3600) as u16,
        (sod / 60 % 60) as u16,
        (sod % 60) as u16,
    ]
    .iter()
    .enumerate()
    {
        buf[i * 2..i * 2 + 2].copy_from_slice(&f.to_le_bytes());
    }
    buf[12..16].copy_from_slice(&(micro as u32).to_le_bytes());
    Some(buf)
}

/// Fill a guest SceIoStat for a readable regular file of `size` bytes. The whole
/// 88-byte struct is written (zeroed, then filled) so timestamps and private
/// words never leak the caller's stale buffer back as file status. Shared by
/// the by-path and by-fd stat handlers so both report a file identically.
/// The mtime slot carries the file's effective mtime when one is known (a
/// chstat override applied on top still wins); ctime/atime stay zero, there
/// is no source for them anywhere.
fn write_file_stat(ctx: &mut GuestCtx, stat_addr: u32, size: u64, mtime_us: Option<i64>) {
    if stat_addr == 0 {
        return;
    }
    let mut buf = [0u8; STAT_SIZE];
    buf[0..4].copy_from_slice(&STAT_MODE_REGULAR_READABLE.to_le_bytes());
    buf[4..8].copy_from_slice(&STAT_ATTR_REGULAR.to_le_bytes());
    buf[STAT_SIZE_OFFSET as usize..STAT_SIZE_OFFSET as usize + 8]
        .copy_from_slice(&size.to_le_bytes());
    if let Some(us) = mtime_us
        && let Some(t) = datetime_bytes(us)
    {
        let at = STAT_CTIME_OFFSET as usize + 2 * 16;
        buf[at..at + 16].copy_from_slice(&t);
    }
    ctx.write_bytes(stat_addr, &buf);
}

/// SceUID sceIoOpen(const char *file, int flags, SceMode mode)
#[hostcall]
pub(super) fn io_open(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    file: Ptr,
    flags: u32,
    _mode: u32,
) -> i32 {
    let path = read_cstr(ctx, file.addr());
    tracing::trace!(target: "vitars::io", path, flags = format_args!("{flags:#x}"), lr = format_args!("{:#x}", ctx.regs[14]), "open_from");
    let fd = st.io_open(&path, flags);
    if fd < 0 {
        report_open_failed(&path, flags, fd, ctx, st);
    }
    fd
}

/// An open that FAILED, reported once per path.
///
/// # Why this is a fault record and not a trace
/// A refused open is the emulator's most deniable failure: the guest gets a negative fd,
/// carries on, builds an EMPTY table out of a file it never read, and derefs something
/// hundreds of frames later in code that has nothing to do with I/O. That has now happened
/// twice in this project - a 404 body imported as a 2.9 GB archive gave nine bytes of `not
/// found`, no draws and a null deref 300 frames on
/// [[vitars-a-404-body-was-imported-as-the-game-archive]] - and in both cases the run's log
/// had no line naming the file. A trace-level record is not a line in the log: nothing sets
/// `vitars::io=trace` unless it is already suspected, which is the one state where it is not
/// needed.
///
/// # And a probe is not a defect, so it does not read as one
/// A title asking "does my save exist yet" gets ENOENT and is entitled to. The value here is
/// the LIST, not the individual line, so the text says plainly that a probe belongs in it - a
/// warning that cries wolf gets filtered, and then it is a trace again. Once per PATH keeps a
/// title that probes every frame to one line.
fn report_open_failed(path: &str, flags: u32, err: i32, ctx: &GuestCtx, st: &mut VitaState) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    if !seen
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(path.to_string())
    {
        return;
    }
    // THE RATIONALE ONCE, THEN ONE SHORT LINE PER PATH. Written the other way round first,
    // and the first title it ran on printed five copies of a six-hundred-character paragraph -
    // which is how a diagnostic buries the findings it was added to surface
    // [[vitars-a-diagnostic-can-bury-the-findings]]. The per-path line has to stay scannable,
    // because reading it as a LIST is the whole point: the benign probes and the title's own
    // data look identical one line at a time.
    static WHY: std::sync::Once = std::sync::Once::new();
    WHY.call_once(|| {
        tracing::warn!(
            target: "vitars::warning",
            "sceIoOpen FAILED at least once - each failure is listed below, once per path. The \
             guest gets a negative descriptor and is free to carry on with whatever it meant to \
             read out of that file MISSING. A title PROBING for an optional file (a save, a \
             patch, a region variant, tty) does this deliberately and belongs in the list; a \
             title's OWN DATA failing here is the kind of thing that surfaces hundreds of \
             frames later as a deref in code that never touches I/O, with nothing at the crash \
             naming the file. Read the list, not the individual line."
        );
    });
    st.faults.record(
        crate::fault::FaultKind::System,
        st.current_thread() as u32,
        Some(st.cur_frame()),
        path.to_string(),
        format!(
            "sceIoOpen FAILED flags={flags:#x} err={:#010x}{}",
            err as u32,
            super::caller_context(ctx, st)
        ),
    );
}

/// int sceIoRead(SceUID fd, void *buf, SceSize size)
/// Returns the number of bytes read, or a negative errno on a bad descriptor.
///
/// Marshalled by hand rather than through `#[hostcall]` because a read PARKS the calling
/// thread for the transfer's modelled duration (see [`read_latency_us`]), so it has to be
/// able to return [`SvcOutcome::Block`].
pub(super) fn io_read(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let fd = ctx.arg(0) as i32;
    let buf = ctx.arg(1);
    let size = ctx.arg(2);
    let (ret, got) = match st.io_read(fd, size as usize) {
        Some(data) => {
            ctx.write_bytes(buf, &data);
            // The DESTINATION, which the read trace in `host/state_storage.rs` cannot see - it knows the
            // path and the length but not where the bytes landed. Without it, "this asset is
            // read in full and its contents never reach the table they belong in" is a dead
            // end: the buffer is heap, so the only way to aim the READ WATCHPOINT at it (the
            // watchpoint that names whoever CONSUMES a region) is to be told the address here.
            tracing::trace!(
                target: "vitars::io",
                fd,
                buf = format_args!("{buf:#x}"),
                got = data.len(),
                "read_into"
            );
            (data.len() as i32, data.len())
        }
        None => (EBADF, 0),
    };
    ctx.ret(ret as u32);
    charge_read(st, got)
}

/// int sceIoWrite(SceUID fd, const void *buf, SceSize size)
/// fd 1/2 go to the captured console; other descriptors to the vfs.
#[hostcall]
pub(super) fn io_write(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    fd: i32,
    buf: Ptr,
    size: u32,
) -> i32 {
    let bytes = ctx.read_bytes(buf.addr(), size as usize);
    match st.io_write(fd, &bytes) {
        Some(n) => n as i32,
        None => EBADF,
    }
}

/// int sceIoLseek32(SceUID fd, int offset, int whence)
/// The 32-bit seek: everything fits in core registers and the return.
#[hostcall]
pub(super) fn io_lseek32(st: &mut VitaState, fd: i32, offset: i32, whence: i32) -> i32 {
    st.io_lseek(fd, offset as i64, whence) as i32
}

/// SceOff sceIoLseek(SceUID fd, SceOff offset, int whence)
///
/// `SceOff` is 64-bit: with `fd` in r0, the offset takes the even-aligned r2:r3
/// pair (r1 is padding) and `whence` spills to the stack; the return goes in
/// r0:r1. The macro cannot express this, so it is marshalled by hand.
pub(super) fn io_lseek(ctx: &mut GuestCtx, st: &mut VitaState) {
    let fd = ctx.arg(0) as i32;
    let offset = (ctx.arg(2) as u64 | (ctx.arg(3) as u64) << 32) as i64;
    let whence = ctx.arg(4) as i32;
    let pos = st.io_lseek(fd, offset, whence);
    ctx.regs[0] = pos as u32;
    ctx.regs[1] = (pos >> 32) as u32;
}

/// int sceIoPread(SceUID fd, void *data, SceSize size, SceOff offset)
///
/// A positioned read that does not move the descriptor's cursor. `SceOff` is
/// 64-bit: with `fd`, `data`, `size` filling r0-r2, r3 is the alignment pad and the
/// 64-bit offset spills to the even-aligned first stack slot (`arg(4):arg(5)`), like
/// `sceIoLseek`. This is the path an AT9 music streamer uses to read the
/// file header and successive chunks from a shared descriptor.
pub(super) fn io_pread(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let fd = ctx.arg(0) as i32;
    let buf = ctx.arg(1);
    let size = ctx.arg(2);
    let offset = ctx.arg(4) as u64 | (ctx.arg(5) as u64) << 32;
    let (ret, got) = match st.io_pread(fd, offset, size as usize) {
        Some(data) => {
            ctx.write_bytes(buf, &data);
            (data.len() as i32, data.len())
        }
        None => (EBADF, 0),
    };
    tracing::trace!(target: "vitars::io", fd, offset, size, ret, "pread");
    ctx.ret(ret as u32);
    charge_read(st, got)
}

/// int sceIoPwrite(SceUID fd, const void *data, SceSize size, SceOff offset)
/// The positioned-write counterpart of [`io_pread`]; same register layout.
pub(super) fn io_pwrite(ctx: &mut GuestCtx, st: &mut VitaState) {
    let fd = ctx.arg(0) as i32;
    let buf = ctx.arg(1);
    let size = ctx.arg(2);
    let offset = ctx.arg(4) as u64 | (ctx.arg(5) as u64) << 32;
    let bytes = ctx.read_bytes(buf, size as usize);
    let ret = match st.io_pwrite(fd, offset, &bytes) {
        Some(n) => n as i32,
        None => EBADF,
    };
    ctx.ret(ret as u32);
}

/// int sceIoClose(SceUID fd)
#[hostcall]
pub(super) fn io_close(st: &mut VitaState, fd: i32) -> i32 {
    st.io_close(fd)
}

/// int sceIoGetstat(const char *file, SceIoStat *stat)
/// Fills what a size query needs: the regular-file mode/attr and the 64-bit size
/// (see [`write_file_stat`]). Returns a negative errno if the path does not exist.
/// Apply any `sceIoChstat` overrides recorded for `path` on top of the synthesized
/// stat already written at `stat_addr`. Read-after-write on file status is the whole
/// point of chstat, so what was set has to come back out here.
fn apply_stat_override(ctx: &mut GuestCtx, st: &VitaState, path: &str, stat_addr: u32) {
    let Some(over) = st.io_stat_override(path) else {
        return;
    };
    let (mode, attr, times) = (over.mode, over.attr, over.times);
    if let Some(mode) = mode {
        ctx.write_u32(stat_addr, mode);
    }
    if let Some(attr) = attr {
        ctx.write_u32(stat_addr + 4, attr);
    }
    for (i, t) in times.iter().enumerate() {
        if let Some(t) = t {
            ctx.write_bytes(stat_addr + STAT_CTIME_OFFSET + i as u32 * 16, t);
        }
    }
}

#[hostcall]
pub(super) fn io_getstat(ctx: &mut GuestCtx, st: &mut VitaState, file: Ptr, stat: Ptr) -> i32 {
    let raw = read_cstr(ctx, file.addr());
    // Resolve through the FIOS2 overlays once, as an ordinary open does,
    // so size, mtime, overrides and the directory answer below all
    // describe the same copy the guest would open.
    let path = st.fios_resolve(&raw, 0, u8::MAX);
    match st.io_size_raw(&path) {
        Some(size) => {
            write_file_stat(ctx, stat.addr(), size, st.io_mtime_us(&path));
            apply_stat_override(ctx, st, &path, stat.addr());
            0
        }
        // Not a file - but a DIRECTORY still stats, and a title checking whether its
        // save directory exists asks exactly this way. Reporting ENOENT for a real
        // directory sends it down the "create everything" path every boot. A
        // directory that exists only through the overlay merge stats the
        // same way, on its resolved spelling, as enumeration shows it.
        None if st.io_is_dir(&path) => {
            write_dir_stat(ctx, st, stat.addr(), &path);
            0
        }
        None if let Some(virtual_dir) = st.io_virtual_dir(&raw) => {
            write_dir_stat(ctx, st, stat.addr(), &virtual_dir);
            0
        }
        None => {
            // Named once per path, as a failed `sceIoOpen` is: a title that stats a file it
            // cannot find often waits on the loader that was meant to produce it, and the
            // PATH is the whole diagnosis.
            static SEEN: std::sync::Mutex<Option<std::collections::HashSet<String>>> =
                std::sync::Mutex::new(None);
            let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if g.get_or_insert_with(Default::default).insert(path.clone()) {
                st.faults.record(
                    crate::fault::FaultKind::System,
                    st.current_thread() as u32,
                    Some(st.cur_frame()),
                    path.clone(),
                    format!(
                        "sceIoGetstat: no such file or directory{}",
                        super::caller_context(ctx, st)
                    ),
                );
            }
            ENOENT
        }
    }
}

/// int sceIoGetstatByFd(SceUID fd, SceIoStat *stat)
/// The open-descriptor counterpart of [`io_getstat`]: a title that has already
/// opened a file often stats it by fd to size a read buffer before reading. Fills
/// the same regular-file stat from the descriptor's backing file.
#[hostcall]
pub(super) fn io_getstat_by_fd(ctx: &mut GuestCtx, st: &mut VitaState, fd: i32, stat: Ptr) -> i32 {
    match st.io_size_fd(fd) {
        Some(size) => {
            let path = st.io_fd_path(fd);
            write_file_stat(
                ctx,
                stat.addr(),
                size,
                path.as_deref().and_then(|p| st.io_mtime_us(p)),
            );
            if stat.addr() != 0
                && let Some(path) = path
            {
                apply_stat_override(ctx, st, &path, stat.addr());
            }
            0
        }
        None => EBADF,
    }
}

/// Size of a guest SceIoStat: st_mode (4) + st_attr (4) + st_size (8) + three
/// SceDateTime (16 each) + st_private[6] (24).
const STAT_SIZE: usize = 88;
/// Size of a guest SceIoDirent: SceIoStat d_stat + char d_name[256] + void
/// *d_private + int dummy.
const DIRENT_SIZE: usize = STAT_SIZE + 256 + 4 + 4;

/// SceIoStat `st_mode` for a traversable directory: SCE_S_IFDIR plus user/system
/// read+exec permission (octal 010000 | 0500 | 05).
const STAT_MODE_DIR: u32 = 0o10000 | 0o500 | 0o5;
/// SceIoStat `st_attr` for a directory: SCE_SO_IFDIR.
const STAT_ATTR_DIR: u32 = 0x0010;

/// SceUID sceIoDopen(const char *dirname)
#[hostcall]
pub(super) fn io_dopen(ctx: &mut GuestCtx, st: &mut VitaState, dirname: Ptr) -> i32 {
    let path = read_cstr(ctx, dirname.addr());
    st.io_dopen(&path)
}

/// int sceIoDread(SceUID fd, SceIoDirent *dirent)
/// Returns >0 with an entry filled in, 0 at the end of the listing, or a negative
/// errno on a bad descriptor. The whole dirent is written (zeroed then filled) so a
/// title reading name or stat fields sees no stale guest memory.
#[hostcall]
pub(super) fn io_dread(ctx: &mut GuestCtx, st: &mut VitaState, fd: i32, dirent: Ptr) -> i32 {
    write_dirent(ctx, st, fd, dirent.addr())
}

/// Read the next entry of directory descriptor `fd` into the guest `SceIoDirent` at
/// `dirent`. Shared with `SceFios2Kernel`'s directory-handle family, whose
/// `SceFiosNativeDirEntry` is this same native structure (see `vita::fios2`).
///
/// Takes a raw guest address rather than a `Ptr` because `Ptr` exists only inside a
/// `#[hostcall]` body.
pub(super) fn write_dirent(ctx: &mut GuestCtx, st: &mut VitaState, fd: i32, dirent: u32) -> i32 {
    if dirent == 0 {
        return EINVAL;
    }
    match st.io_dread(fd) {
        Some(Some(entry)) => {
            let mut buf = [0u8; DIRENT_SIZE];
            let (mode, attr) = if entry.is_dir {
                (STAT_MODE_DIR, STAT_ATTR_DIR)
            } else {
                (STAT_MODE_REGULAR_READABLE, STAT_ATTR_REGULAR)
            };
            buf[0..4].copy_from_slice(&mode.to_le_bytes());
            buf[4..8].copy_from_slice(&attr.to_le_bytes());
            buf[8..16].copy_from_slice(&entry.size.to_le_bytes());
            let name = entry.name.as_bytes();
            let n = name.len().min(255); // keep the trailing NUL
            buf[STAT_SIZE..STAT_SIZE + n].copy_from_slice(&name[..n]);
            // The entry's stat carries the same chstat overrides a by-path
            // stat of the entry would report, over the same real mtime base.
            {
                let entry_path = &entry.path;
                if let Some(us) = st.io_mtime_us(entry_path)
                    && let Some(t) = datetime_bytes(us)
                {
                    let at = STAT_CTIME_OFFSET as usize + 2 * 16;
                    buf[at..at + 16].copy_from_slice(&t);
                }
                if let Some(over) = st.io_stat_override(entry_path) {
                    if let Some(mode) = over.mode {
                        buf[0..4].copy_from_slice(&mode.to_le_bytes());
                    }
                    if let Some(attr) = over.attr {
                        buf[4..8].copy_from_slice(&attr.to_le_bytes());
                    }
                    for (i, t) in over.times.iter().enumerate() {
                        if let Some(t) = t {
                            let at = STAT_CTIME_OFFSET as usize + i * 16;
                            buf[at..at + 16].copy_from_slice(t);
                        }
                    }
                }
            }
            ctx.write_bytes(dirent, &buf);
            1
        }
        Some(None) => 0,
        None => EBADF,
    }
}

/// Write a directory's `SceIoStat` at `addr`: the whole 88-byte struct zeroed
/// then filled, with the real mtime as the base and any chstat overrides
/// recorded for `path` applied on top. Shared with `SceFios2Kernel`'s
/// `SceFiosNativeStat`, which is this same structure.
pub(super) fn write_dir_stat(ctx: &mut GuestCtx, st: &VitaState, addr: u32, path: &str) {
    if addr == 0 {
        return;
    }
    let mut buf = [0u8; STAT_SIZE];
    buf[0..4].copy_from_slice(&STAT_MODE_DIR.to_le_bytes());
    buf[4..8].copy_from_slice(&STAT_ATTR_DIR.to_le_bytes());
    if let Some(us) = st.io_mtime_us(path)
        && let Some(t) = datetime_bytes(us)
    {
        let at = STAT_CTIME_OFFSET as usize + 2 * 16;
        buf[at..at + 16].copy_from_slice(&t);
    }
    ctx.write_bytes(addr, &buf);
    apply_stat_override(ctx, st, path, addr);
}

/// Read the `bits`-selected fields of a guest `SceIoStat` at `addr` into the override
/// record the filesystem stores. Shared with `SceFios2Kernel`'s DH chstat.
pub(super) fn read_stat_override(
    ctx: &GuestCtx,
    addr: u32,
    bits: i32,
) -> crate::host_calls::FileStatOverride {
    let mut over = crate::host_calls::FileStatOverride::default();
    if bits & SCE_CST_MODE != 0 {
        over.mode = Some(ctx.read_u32(addr));
    }
    if bits & SCE_CST_SIZE != 0 {
        let lo = ctx.read_u32(addr + 8) as u64;
        let hi = ctx.read_u32(addr + 12) as u64;
        over.size = Some((lo | hi << 32) as i64);
    }
    for (i, sel) in [SCE_CST_CT, SCE_CST_AT, SCE_CST_MT].into_iter().enumerate() {
        if bits & sel != 0 {
            let raw = ctx.read_bytes(addr + STAT_CTIME_OFFSET + i as u32 * 16, 16);
            let mut t = [0u8; 16];
            t.copy_from_slice(&raw);
            over.times[i] = Some(t);
        }
    }
    over
}

/// int sceIoDclose(SceUID fd)
#[hostcall]
pub(super) fn io_dclose(st: &mut VitaState, fd: i32) -> i32 {
    st.io_dclose(fd)
}

/// int sceIoMkdir(const char *dir, SceMode mode)
/// Really creates the directory, so a title can list, stat and remove what it made.
/// Reports EEXIST when something already occupies the path.
#[hostcall]
pub(super) fn io_mkdir(ctx: &mut GuestCtx, st: &mut VitaState, dir: Ptr, _mode: u32) -> i32 {
    let path = read_cstr(ctx, dir.addr());
    st.io_mkdir(&path)
}

/// int sceIoRmdir(const char *path)
/// Removes an EMPTY directory; a non-empty one is refused with ENOTEMPTY, as the
/// kernel refuses it.
#[hostcall]
pub(super) fn io_rmdir(ctx: &mut GuestCtx, st: &mut VitaState, path: Ptr) -> i32 {
    let path = read_cstr(ctx, path.addr());
    st.io_rmdir(&path)
}

/// int sceIoRemove(const char *file)
/// Really deletes the file: a later open without SCE_O_CREAT reports ENOENT and a
/// listing no longer shows it. A directory is refused (that is `sceIoRmdir`'s job).
#[hostcall]
pub(super) fn io_remove(ctx: &mut GuestCtx, st: &mut VitaState, file: Ptr) -> i32 {
    let path = read_cstr(ctx, file.addr());
    st.io_remove(&path)
}

/// int sceIoRename(const char *oldname, const char *newname)
/// Moves a file, or a whole directory subtree with its contents. Refuses to
/// overwrite an existing destination.
#[hostcall]
pub(super) fn io_rename(ctx: &mut GuestCtx, st: &mut VitaState, old: Ptr, new: Ptr) -> i32 {
    let (old, new) = (read_cstr(ctx, old.addr()), read_cstr(ctx, new.addr()));
    st.io_rename(&old, &new)
}

/// `SceIoStat` field offsets past the 8-byte size: the three `SceDateTime`s
/// (st_ctime, st_atime, st_mtime), 16 bytes each.
const STAT_CTIME_OFFSET: u32 = 16;

/// `sceIoChstat` `bits` selectors (SCE_CST_*), from psp2common/kernel/iofilemgr.h.
/// There is no attribute selector; the attr word is reported, never set by chstat.
const SCE_CST_MODE: i32 = 0x0001;
const SCE_CST_SIZE: i32 = 0x0004;
const SCE_CST_CT: i32 = 0x0008;
const SCE_CST_AT: i32 = 0x0010;
const SCE_CST_MT: i32 = 0x0020;

/// int sceIoChstat(const char *name, SceIoStat *stat, int bits)
///
/// Apply the selected fields of `stat` to a path. `bits` says WHICH fields, so a call
/// that sets only the modification time must not also overwrite the mode - each field
/// is recorded independently and read back by `sceIoGetstat`. A chstat whose effect is
/// invisible is worse than an error: the title believes the change took.
#[hostcall]
pub(super) fn io_chstat(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    name: Ptr,
    stat: Ptr,
    bits: i32,
) -> i32 {
    let path = read_cstr(ctx, name.addr());
    if stat.addr() == 0 {
        ENOENT
    } else {
        let over = read_stat_override(ctx, stat.addr(), bits);
        st.io_chstat(&path, over)
    }
}

/// int sceIoChstatByFd(SceUID fd, const SceIoStat *stat, unsigned int bits)
/// `sceIoChstat` addressed by an open descriptor.
#[hostcall]
pub(super) fn io_chstat_by_fd(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    fd: i32,
    stat: Ptr,
    bits: i32,
) -> i32 {
    if stat.addr() == 0 {
        EBADF
    } else {
        let over = read_stat_override(ctx, stat.addr(), bits);
        st.io_chstat_fd(fd, over)
    }
}

/// Devices this filesystem actually serves, by mount name. A devctl naming
/// anything else names a device that is not there.
const KNOWN_DEVICES: [&str; 9] = [
    "app0", "ux0", "savedata0", "addcont0", "tty0", "tty1", "tty2", "tty3", "host0",
];

/// How a `sceIoDevctl` call classifies before any command dispatch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DevctlClass {
    /// Null or empty device name.
    Invalid,
    /// A device this filesystem does not serve.
    UnknownDevice,
    /// A real device; the command itself is what is not implemented.
    UnknownCommand,
}

/// Classify a devctl device name (`None` for a null pointer). The mount colon
/// and a trailing slash are spelling, not part of the name.
fn classify_devctl(dev: Option<&str>) -> DevctlClass {
    let Some(dev) = dev else {
        return DevctlClass::Invalid;
    };
    let name = dev.trim_end_matches('/').trim_end_matches(':');
    if name.is_empty() {
        DevctlClass::Invalid
    } else if KNOWN_DEVICES.iter().any(|d| d.eq_ignore_ascii_case(name)) {
        DevctlClass::UnknownCommand
    } else {
        DevctlClass::UnknownDevice
    }
}

/// How a `sceIoIoctl` call classifies before any command dispatch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum IoctlClass {
    /// The descriptor names nothing live.
    BadFd,
    /// A real descriptor; the command itself is what is not implemented.
    UnknownCommand,
}

/// Classify an ioctl by whether its descriptor resolved to a live file,
/// directory, console or standard stream.
fn classify_ioctl(fd_known: bool) -> IoctlClass {
    if fd_known {
        IoctlClass::UnknownCommand
    } else {
        IoctlClass::BadFd
    }
}

/// int sceIoDevctl(const char *devname, int cmd, void *arg, SceSize arglen,
///                 void *bufp, SceSize buflen)
///
/// Send a device-specific control command to a mounted device. Unlike the rest of
/// this module there is no single behaviour to implement: `cmd` selects among a
/// per-device command set, and the user-mode command numbers are not published in
/// vita-headers or the wiki.
///
/// The validation tier still answers honestly: a null/empty name is `EINVAL`
/// and a device this filesystem does not serve is `ENODEV`. Only a real device
/// with an unknown command STOPS THE RUN naming the device and command rather
/// than returning a plausible success. That is the same rule the
/// unimplemented-NID path follows and for the same reason: a fabricated answer
/// to "how much space is free" or "is a card inserted" sends the title down a
/// branch on a false premise, and the failure then surfaces somewhere with no
/// connection to this call.
pub(super) fn io_devctl(ctx: &mut GuestCtx, _st: &mut VitaState) -> SvcOutcome {
    let (arg, arglen, bufp, buflen) = (ctx.arg(2), ctx.arg(3), ctx.arg(4), ctx.arg(5));
    devctl_impl(ctx, "sceIoDevctl", arg, arglen, bufp, buflen)
}

/// int _sceIoDevctl(const char *devname, int cmd, const void *arg,
///                   const SceIoDevctlOpt *opt)
///
/// The raw export behind [`io_devctl`]: the required opt block carries
/// the arglen, bufp and buflen the sce form takes as plain arguments,
/// and its reserved words are ignored. A null opt block is refused
/// with `EINVAL`, the same answer an invalid device name gets;
/// otherwise this is the sce form exactly, unknown-command tier
/// included.
pub(super) fn io_devctl_underscore(ctx: &mut GuestCtx, _st: &mut VitaState) -> SvcOutcome {
    let (arg, opt) = (ctx.arg(2), ctx.arg(3));
    if opt == 0 {
        ctx.ret(EINVAL as u32);
        return SvcOutcome::Continue;
    }
    let (arglen, bufp, buflen) = (ctx.read_u32(opt), ctx.read_u32(opt + 4), ctx.read_u32(opt + 8));
    devctl_impl(ctx, "_sceIoDevctl", arg, arglen, bufp, buflen)
}

fn devctl_impl(
    ctx: &mut GuestCtx,
    name: &str,
    arg: u32,
    arglen: u32,
    bufp: u32,
    buflen: u32,
) -> SvcOutcome {
    let dev_ptr = ctx.arg(0);
    let cmd = ctx.arg(1);
    let dev = (dev_ptr != 0).then(|| read_cstr(ctx, dev_ptr));
    match classify_devctl(dev.as_deref()) {
        DevctlClass::Invalid => {
            ctx.ret(EINVAL as u32);
            SvcOutcome::Continue
        }
        DevctlClass::UnknownDevice => {
            ctx.ret(ENODEV as u32);
            SvcOutcome::Continue
        }
        DevctlClass::UnknownCommand => SvcOutcome::Fatal(format!(
            "{name}: device {:?} command {cmd:#x} arg {arg:#x} arglen {arglen}              bufp {bufp:#x} buflen {buflen} is not implemented - no user-mode              devctl command set is published, so implement this command against what the              title does with the result (no silent stub)",
            dev.as_deref().unwrap_or_default()
        )),
    }
}

/// int sceIoIoctl(SceUID fd, int cmd, void *argp, SceSize arglen, void *bufp,
///                SceSize buflen)
///
/// The by-descriptor counterpart of [`io_devctl`], with the same reasoning: a
/// bad descriptor is `EBADF`, and only a real descriptor (file, directory,
/// console or standard stream) with an unknown command stops the run naming
/// the descriptor's path and the command.
pub(super) fn io_ioctl(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let fd = ctx.arg(0) as i32;
    let cmd = ctx.arg(1);
    let (argp, arglen, bufp, buflen) = (ctx.arg(2), ctx.arg(3), ctx.arg(4), ctx.arg(5));
    let described = st.io_fd_description(fd);
    match classify_ioctl(described.is_some()) {
        IoctlClass::BadFd => {
            ctx.ret(EBADF as u32);
            SvcOutcome::Continue
        }
        IoctlClass::UnknownCommand => {
            let (kind, path) = described.unwrap_or(("?", "?".into()));
            SvcOutcome::Fatal(format!(
                "sceIoIoctl: fd {fd} ({kind} {path:?}) command {cmd:#x} argp {argp:#x}                  arglen {arglen} bufp {bufp:#x} buflen {buflen} is not implemented -                  implement this command against what the title does with the result                  (no silent stub)"
            ))
        }
    }
}

/// int sceIoSync(const char *devname, unsigned int flag)
/// int sceIoSyncByFd(SceUID fd, int flag)
///
/// Flush a device's (or a descriptor's) pending writes to storage. This vfs holds
/// file bytes directly with no write-back cache in front of them, so every write is
/// already durable at the instant it is made and there is genuinely nothing queued to
/// push - the sync is complete when it is asked for. That is a property of the
/// backing store, not a shortcut: were a cache ever added, this is the call that
/// would have to drain it.
#[hostcall]
pub(super) fn io_sync(_st: &mut VitaState, _devname: Ptr, _flag: u32) -> i32 {
    0
}

/// int sceIoSyncByFd(SceUID fd, int flag) - see [`io_sync`]. Validates the
/// descriptor, because syncing a closed fd is an error the caller should hear about.
#[hostcall]
pub(super) fn io_sync_by_fd(st: &mut VitaState, fd: i32, _flag: i32) -> i32 {
    if st.io_size_fd(fd).is_some() {
        0
    } else {
        EBADF
    }
}

/// Bad file descriptor / no such file, as SCE returns negative on IO failure.
const EBADF: i32 = 0x8001_0009u32 as i32;
const ENOENT: i32 = 0x8001_0002u32 as i32;
/// `SCE_ERROR_ERRNO_EINVAL` (errno 22).
const EINVAL: i32 = 0x8001_0016u32 as i32;
/// `SCE_ERROR_ERRNO_ENODEV` (errno 19, as `SCE_NET_ENODEV` in the headers).
const ENODEV: i32 = 0x8001_0013u32 as i32;

/// Read a bounded NUL-terminated path string from guest memory.
pub(super) fn read_cstr(ctx: &GuestCtx, addr: u32) -> String {
    let bytes = ctx.read_bytes(addr, MAX_PATH);
    let n = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..n]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_calls::{FileStatOverride, SliceMemory, VFP_ARG_COUNT};
    use crate::world::DeterministicWorld;

    fn state() -> VitaState {
        VitaState::new(0, 64, Box::new(DeterministicWorld::default()))
    }

    // Run `f` against a fresh guest context over `mem`, with `regs` preset.
    fn with_ctx<R>(
        regs: &mut [u32; 16],
        mem: &mut [u8],
        f: impl FnOnce(&mut GuestCtx) -> R,
    ) -> R {
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut slice = SliceMemory(mem);
        let mut ctx = GuestCtx::new(regs, &mut vfp, &mut slice, 0);
        f(&mut ctx)
    }

    #[test]
    fn chstat_selectors_map_to_their_own_stat_fields() {
        // SceIoStat: mode@0, attr@4, size@8, ctime@16, atime@32, mtime@48.
        let mut mem = vec![0u8; 4096];
        mem[100..104].copy_from_slice(&0x1111u32.to_le_bytes());
        mem[108..116].copy_from_slice(&42i64.to_le_bytes());
        mem[116] = 1; // ctime marker
        mem[132] = 2; // atime marker
        mem[148] = 3; // mtime marker
        let mut regs = [0u32; 16];
        let over = with_ctx(&mut regs, &mut mem, |ctx| {
            read_stat_override(
                ctx,
                100,
                SCE_CST_MODE | SCE_CST_SIZE | SCE_CST_CT | SCE_CST_AT | SCE_CST_MT,
            )
        });
        assert_eq!(over.mode, Some(0x1111));
        assert_eq!(over.size, Some(42));
        assert_eq!(over.times[0].map(|t| t[0]), Some(1));
        assert_eq!(over.times[1].map(|t| t[0]), Some(2));
        assert_eq!(over.times[2].map(|t| t[0]), Some(3));
        // MT alone must land in the mtime slot FIOS2 NEWER reads.
        let over = with_ctx(&mut regs, &mut mem, |ctx| {
            read_stat_override(ctx, 100, SCE_CST_MT)
        });
        assert_eq!(over.times, [None, None, over.times[2]]);
        assert_eq!(over.times[2].map(|t| t[0]), Some(3));
    }

    #[test]
    fn devctl_and_ioctl_classification() {
        assert_eq!(classify_devctl(None), DevctlClass::Invalid);
        assert_eq!(classify_devctl(Some("")), DevctlClass::Invalid);
        assert_eq!(classify_devctl(Some(":")), DevctlClass::Invalid);
        assert_eq!(classify_devctl(Some("ux0:")), DevctlClass::UnknownCommand);
        assert_eq!(classify_devctl(Some("UX0")), DevctlClass::UnknownCommand);
        assert_eq!(
            classify_devctl(Some("savedata0:/")),
            DevctlClass::UnknownCommand
        );
        assert_eq!(classify_devctl(Some("nope0:")), DevctlClass::UnknownDevice);
        assert_eq!(classify_ioctl(false), IoctlClass::BadFd);
        assert_eq!(classify_ioctl(true), IoctlClass::UnknownCommand);
    }

    #[test]
    fn devctl_validation_tier_returns_errnos_and_fatal_names_lengths() {
        let mut st = state();
        let mut mem = vec![0u8; 4096];
        mem[100..105].copy_from_slice(b"ux0:\0");
        mem[200..206].copy_from_slice(b"nope0\0");
        // Stack args (arg4, arg5) at sp=2048.
        mem[2048..2052].copy_from_slice(&300u32.to_le_bytes());
        mem[2052..2056].copy_from_slice(&44u32.to_le_bytes());
        let run = |st: &mut VitaState, mem: &mut [u8], dev: u32| {
            let mut regs = [0u32; 16];
            regs[0] = dev;
            regs[1] = 0x1234;
            regs[3] = 7; // arglen
            regs[13] = 2048;
            let out = with_ctx(&mut regs, mem, |ctx| io_devctl(ctx, st));
            (out, regs[0] as i32)
        };
        let (out, ret) = run(&mut st, &mut mem, 0);
        assert!(matches!(out, SvcOutcome::Continue) && ret == EINVAL);
        let (out, ret) = run(&mut st, &mut mem, 200);
        assert!(matches!(out, SvcOutcome::Continue) && ret == ENODEV);
        let (out, _) = run(&mut st, &mut mem, 100);
        match out {
            SvcOutcome::Fatal(msg) => {
                assert!(
                    msg.contains("ux0:") && msg.contains("arglen 7") && msg.contains("buflen 44"),
                    "{msg}"
                );
            }
            _ => panic!("a real device with an unknown command must stop the run"),
        }
    }

    #[test]
    fn underscore_devctl_unpacks_opt() {
        // `_sceIoDevctl(devname, cmd, arg, opt)` requires the opt block,
        // whose arglen/bufp/buflen are the sce form's last three
        // arguments and whose reserved words are ignored.
        let mut st = state();
        let mut mem = vec![0u8; 4096];
        mem[100..105].copy_from_slice(b"ux0:\0");
        mem[200..206].copy_from_slice(b"nope0\0");
        // Opt block at 400: { arglen = 7, bufp = 300, buflen = 44, reserved }.
        for (off, v) in [(400, 7u32), (404, 300), (408, 44), (412, 0xDEAD_BEEF),
                         (416, 0xDEAD_BEEF), (420, 0xDEAD_BEEF)] {
            mem[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        let run = |st: &mut VitaState, mem: &mut [u8], dev: u32, opt: u32| {
            let mut regs = [0u32; 16];
            regs[..4].copy_from_slice(&[dev, 0x1234, 500, opt]);
            regs[13] = 2048;
            let out = with_ctx(&mut regs, mem, |ctx| {
                super::super::dispatch(0, 0x515A_C017, ctx, st)
            });
            (out, regs[0] as i32)
        };
        let (out, ret) = run(&mut st, &mut mem, 100, 0);
        assert!(
            matches!(out, SvcOutcome::Continue) && ret == EINVAL,
            "0x515ac017 must dispatch and refuse a null opt, got {ret:#x}"
        );
        let (out, ret) = run(&mut st, &mut mem, 0, 400);
        assert!(matches!(out, SvcOutcome::Continue) && ret == EINVAL);
        let (out, ret) = run(&mut st, &mut mem, 200, 400);
        assert!(matches!(out, SvcOutcome::Continue) && ret == ENODEV);
        // A real device reaches the sce form's unknown-command tier with
        // the lengths unpacked from the opt block, reserved words unread.
        let (out, _) = run(&mut st, &mut mem, 100, 400);
        match out {
            SvcOutcome::Fatal(msg) => {
                assert!(
                    msg.contains("_sceIoDevctl")
                        && msg.contains("ux0:")
                        && msg.contains("arg 0x1f4")
                        && msg.contains("arglen 7")
                        && msg.contains("bufp 0x12c")
                        && msg.contains("buflen 44"),
                    "{msg}"
                );
            }
            _ => panic!("a real device with an unknown command must stop the run"),
        }
        // The opt block is read, never written.
        assert_eq!(mem[412..424], [0xEF, 0xBE, 0xAD, 0xDE].repeat(3)[..]);
    }

    #[test]
    fn every_tty_device_opens_as_console_and_captures_writes() {
        // SceLibc openStdio opens tty1:/tty2: for stdout/stderr beside
        // tty0:; refusing them loses the guest's assert text.
        let mut st = state();
        // openStdio's own flags: stdin read-only, stdout/stderr
        // write-only, the fourth device read-write.
        for (tty, flags) in [("tty0:", 1), ("tty1:", 2), ("tty2:", 2), ("tty3:", 3)] {
            let fd = st.io_open(tty, flags);
            assert!(fd >= 3, "{tty} must open as console, got {fd}");
            assert_eq!(st.io_write(fd, b"assert text\n"), Some(12));
        }
        assert_eq!(st.capture.stdout, b"assert text\n".repeat(4));
        assert!(st.io_open("tty4:", 3) < 0, "no tty4 device exists");
    }

    #[test]
    fn ioctl_bad_fd_is_ebadf_and_real_descriptors_are_fatal() {
        let mut st = state();
        st.add_file("ux0:data/file", b"x".to_vec());
        let file_fd = st.io_open("ux0:data/file", 1);
        let dir_fd = st.io_dopen("ux0:data");
        let console_fd = st.io_open("tty0:", 2);
        assert!(file_fd >= 3 && dir_fd >= 3 && console_fd >= 3);
        let mut mem = vec![0u8; 4096];
        mem[2052..2056].copy_from_slice(&9u32.to_le_bytes());
        let run = |st: &mut VitaState, mem: &mut [u8], fd: i32| {
            let mut regs = [0u32; 16];
            regs[0] = fd as u32;
            regs[1] = 0x55;
            regs[3] = 3; // arglen
            regs[13] = 2048;
            let out = with_ctx(&mut regs, mem, |ctx| io_ioctl(ctx, st));
            (out, regs[0] as i32)
        };
        let (out, ret) = run(&mut st, &mut mem, 999);
        assert!(matches!(out, SvcOutcome::Continue) && ret == EBADF);
        for (fd, needle) in [
            (file_fd, "file"),
            (dir_fd, "directory"),
            (console_fd, "console"),
            (1, "stdout"),
        ] {
            let (out, _) = run(&mut st, &mut mem, fd);
            match out {
                SvcOutcome::Fatal(msg) => {
                    assert!(
                        msg.contains(needle)
                            && msg.contains("arglen 3")
                            && msg.contains("buflen 9"),
                        "{msg}"
                    );
                }
                _ => panic!("fd {fd} ({needle}) must reach the unknown-command tier"),
            }
        }
    }

    #[test]
    fn file_and_dir_stats_zero_the_whole_struct_and_apply_overrides() {
        let mut st = state();
        st.add_file("ux0:data/file", b"12345".to_vec());
        let over = FileStatOverride {
            mode: Some(0x1234),
            attr: Some(0x5678),
            times: [None, None, Some([7u8; 16])],
            size: None,
        };
        assert_eq!(st.io_chstat("ux0:data/file", over.clone()), 0);
        assert_eq!(st.io_chstat("ux0:data", over), 0);
        let fd = st.io_open("ux0:data/file", 1);
        let mut mem = vec![0xAAu8; 4096];
        // By-fd stat: zeroed tail, override mode/attr/mtime.
        let mut regs = [0u32; 16];
        regs[0] = fd as u32;
        regs[1] = 100;
        with_ctx(&mut regs, &mut mem, |ctx| io_getstat_by_fd(ctx, &mut st));
        assert_eq!(regs[0], 0);
        assert_eq!(&mem[100..104], &0x1234u32.to_le_bytes());
        assert_eq!(&mem[104..108], &0x5678u32.to_le_bytes());
        assert_eq!(&mem[108..116], &5u64.to_le_bytes());
        assert!(mem[116..148].iter().all(|&b| b == 0), "ctime/atime zeroed");
        assert!(mem[148..164].iter().all(|&b| b == 7), "mtime override");
        assert!(mem[164..188].iter().all(|&b| b == 0), "private zeroed");
        // Directory stat: same zeroing and overrides.
        let mut regs = [0u32; 16];
        with_ctx(&mut regs, &mut mem, |ctx| {
            write_dir_stat(ctx, &st, 300, "ux0:data")
        });
        assert_eq!(&mem[300..304], &0x1234u32.to_le_bytes());
        assert!(mem[316..348].iter().all(|&b| b == 0));
        assert!(mem[348..364].iter().all(|&b| b == 7));
        assert!(mem[364..388].iter().all(|&b| b == 0));
    }

    #[test]
    fn getstat_reports_the_real_mtime_newer_reads() {
        let mut st = state();
        // 2024-01-01T00:00:00Z in unix microseconds.
        st.add_file_with_mtime("ux0:data/file", b"12345".to_vec(), Some(1_704_067_200_000_000));
        st.add_file("ux0:data/plain", b"x".to_vec());
        let mut mem = vec![0xAAu8; 4096];
        mem[200..214].copy_from_slice(b"ux0:data/file\0");
        mem[214..229].copy_from_slice(b"ux0:data/plain\0");
        // The dated file reports 2024-01-01; the undated one reports zeros.
        let mut regs = [0u32; 16];
        regs[0] = 200;
        regs[1] = 100;
        with_ctx(&mut regs, &mut mem, |ctx| io_getstat(ctx, &mut st));
        assert_eq!(regs[0], 0);
        assert_eq!(&mem[108..116], &5u64.to_le_bytes());
        assert!(mem[116..148].iter().all(|&b| b == 0), "ctime/atime stay zero");
        let mtime = &mem[148..164];
        assert_eq!(&mtime[0..2], &2024u16.to_le_bytes());
        assert_eq!(&mtime[2..4], &1u16.to_le_bytes());
        assert_eq!(&mtime[4..6], &1u16.to_le_bytes());
        assert!(mtime[6..16].iter().all(|&b| b == 0), "midnight UTC");
        let mut regs = [0u32; 16];
        regs[0] = 214;
        regs[1] = 300;
        with_ctx(&mut regs, &mut mem, |ctx| io_getstat(ctx, &mut st));
        assert_eq!(regs[0], 0);
        assert!(mem[348..364].iter().all(|&b| b == 0), "no mtime, no date");
    }

    #[test]
    fn getstat_applies_overlays_to_size_mtime_and_directories() {
        // sceIoGetstat names the same copy sceIoOpen would open: the
        // overlay file's size and mtime, and a directory that exists
        // only in the overlay tree stats as a directory.
        let mut st = state();
        st.add_file("app0:data/file", b"dst".to_vec());
        st.add_file_with_mtime(
            "ux0:overlay/file",
            b"src-longer".to_vec(),
            Some(1_704_067_200_000_000),
        );
        st.add_file("ux0:overlay/only/inner", b"x".to_vec());
        st.fios_overlay_add(crate::host_calls::FiosOverlay {
            id: 0,
            kind: 1,
            order: 0,
            pid: 0,
            dst: "app0:data".into(),
            src: "ux0:overlay".into(),
        })
        .unwrap();
        let mut mem = vec![0xAAu8; 4096];
        mem[200..215].copy_from_slice(b"app0:data/file\0");
        mem[215..230].copy_from_slice(b"app0:data/only\0");
        let mut regs = [0u32; 16];
        regs[0] = 200;
        regs[1] = 100;
        with_ctx(&mut regs, &mut mem, |ctx| io_getstat(ctx, &mut st));
        assert_eq!(regs[0], 0);
        assert_eq!(&mem[108..116], &10u64.to_le_bytes());
        assert_eq!(&mem[148..150], &2024u16.to_le_bytes());
        let mut regs = [0u32; 16];
        regs[0] = 215;
        regs[1] = 300;
        with_ctx(&mut regs, &mut mem, |ctx| io_getstat(ctx, &mut st));
        assert_eq!(regs[0], 0);
        assert_eq!(&mem[300..304], &STAT_MODE_DIR.to_le_bytes());
    }

    #[test]
    fn getstat_stats_a_purely_virtual_directory() {
        // The intermediate directory a descendant overlay introduces
        // lists and opens, so getstat reports it as a directory and
        // reads back a chstat override recorded for it, instead of
        // answering ENOENT for a name enumeration just showed.
        let mut st = state();
        st.add_file("app0:data/plain", b"dst".to_vec());
        st.add_file("ux0:deep/file", b"src".to_vec());
        st.fios_overlay_add(crate::host_calls::FiosOverlay {
            id: 0,
            kind: 1,
            order: 0,
            pid: 0,
            dst: "app0:data/Sub/Deep".into(),
            src: "ux0:deep".into(),
        })
        .unwrap();
        let mut mem = vec![0xAAu8; 4096];
        mem[200..214].copy_from_slice(b"app0:data/Sub\0");
        mem[214..232].copy_from_slice(b"app0:data/Missing\0");
        let getstat = |st: &mut VitaState, mem: &mut [u8], path: u32, out: u32| {
            let mut regs = [0u32; 16];
            regs[0] = path;
            regs[1] = out;
            with_ctx(&mut regs, mem, |ctx| io_getstat(ctx, st));
            regs[0] as i32
        };
        assert_eq!(getstat(&mut st, &mut mem, 200, 100), 0);
        assert_eq!(&mem[100..104], &STAT_MODE_DIR.to_le_bytes());
        assert_eq!(&mem[104..108], &STAT_ATTR_DIR.to_le_bytes());
        assert_eq!(&mem[108..116], &0u64.to_le_bytes());
        assert!(mem[148..164].iter().all(|&b| b == 0), "no mtime yet");
        // A name enumeration does not show still stats ENOENT.
        assert_eq!(getstat(&mut st, &mut mem, 214, 300), ENOENT);
        // Chstat through the ordinary path, read back by getstat.
        let mut raw = [0u8; 16];
        raw[0..2].copy_from_slice(&2030u16.to_le_bytes());
        raw[2..4].copy_from_slice(&1u16.to_le_bytes());
        raw[4..6].copy_from_slice(&1u16.to_le_bytes());
        let over = FileStatOverride {
            mode: None,
            attr: None,
            times: [None, None, Some(raw)],
            size: None,
        };
        assert_eq!(st.io_chstat("app0:data/Sub", over), 0);
        assert_eq!(getstat(&mut st, &mut mem, 200, 100), 0);
        assert_eq!(&mem[148..150], &2030u16.to_le_bytes());
    }

    #[test]
    fn dirent_null_out_param_does_not_consume_an_entry() {
        let mut st = state();
        st.add_file("ux0:data/file", b"x".to_vec());
        let over = FileStatOverride {
            mode: Some(0x4321),
            attr: None,
            times: [None, None, None],
            size: None,
        };
        assert_eq!(st.io_chstat("ux0:data/file", over), 0);
        let fd = st.io_dopen("ux0:data");
        let mut mem = vec![0xAAu8; 4096];
        let mut regs = [0u32; 16];
        let ret = with_ctx(&mut regs, &mut mem, |ctx| write_dirent(ctx, &mut st, fd, 0));
        assert_eq!(ret, EINVAL);
        // The entry is still there, with its chstat override applied.
        let ret = with_ctx(&mut regs, &mut mem, |ctx| write_dirent(ctx, &mut st, fd, 100));
        assert_eq!(ret, 1);
        assert_eq!(&mem[100..104], &0x4321u32.to_le_bytes());
        assert_eq!(&mem[100 + STAT_SIZE..100 + STAT_SIZE + 4], b"file");
    }

    #[test]
    fn underscore_iofilemgr_spellings_dispatch_like_sce_forms() {
        // SceIofilemgr's own `_sceIo*` exports: same signatures as the
        // SceLibKernel `sceIo*` spellings already dispatched.
        let mut st = state();
        st.add_file("ux0:data/file", b"0123456789".to_vec());
        let mut mem = vec![0u8; 8192];
        mem[100..114].copy_from_slice(b"ux0:data/file\0");
        mem[120..133].copy_from_slice(b"ux0:data/sub\0");
        mem[140..149].copy_from_slice(b"ux0:data\0");
        mem[200..202].copy_from_slice(b"XY");
        let run = |st: &mut VitaState, mem: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; 16];
            regs[..4].copy_from_slice(&args);
            regs[13] = 4096;
            let out = with_ctx(&mut regs, mem, |ctx| {
                super::super::dispatch(0, nid, ctx, st)
            });
            assert!(
                matches!(out, SvcOutcome::Continue | SvcOutcome::Block),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // _sceIoOpen / _sceIoPread / _sceIoPwrite.
        let fd = run(&mut st, &mut mem, 0xCC67_B6FD, [100, 3, 0, 0]);
        assert!(fd >= 3, "open fd {fd}");
        mem[4096..4100].copy_from_slice(&2u32.to_le_bytes());
        mem[4100..4104].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(run(&mut st, &mut mem, 0x539F_D5C4, [fd as u32, 300, 3, 0]), 3);
        assert_eq!(&mem[300..303], b"234");
        mem[4096..4100].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(run(&mut st, &mut mem, 0x9654_094B, [fd as u32, 200, 2, 0]), 2);
        mem[4096..4100].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(run(&mut st, &mut mem, 0x539F_D5C4, [fd as u32, 300, 2, 0]), 2);
        assert_eq!(&mem[300..302], b"XY");
        // _sceIoGetstat / _sceIoGetstatByFd: size at stat+8.
        assert_eq!(run(&mut st, &mut mem, 0x8E7E_11F2, [100, 500, 0, 0]), 0);
        assert_eq!(&mem[508..516], &10u64.to_le_bytes());
        assert_eq!(run(&mut st, &mut mem, 0xE6C5_3567, [fd as u32, 700, 0, 0]), 0);
        assert_eq!(&mem[708..716], &10u64.to_le_bytes());
        // _sceIoMkdir, then _sceIoDopen / _sceIoDread list both entries.
        assert_eq!(run(&mut st, &mut mem, 0x8F1A_CC32, [120, 0, 0, 0]), 0);
        let dir = run(&mut st, &mut mem, 0xE6E6_14B5, [140, 0, 0, 0]);
        assert!(dir >= 3, "dopen fd {dir}");
        let mut names = Vec::new();
        loop {
            let r = run(&mut st, &mut mem, 0x8713_D662, [dir as u32, 1000, 0, 0]);
            if r == 0 {
                break;
            }
            assert_eq!(r, 1);
            let name = &mem[1000 + STAT_SIZE..1000 + STAT_SIZE + 16];
            let n = name.iter().position(|&b| b == 0).unwrap();
            names.push(String::from_utf8_lossy(&name[..n]).into_owned());
        }
        names.sort();
        assert_eq!(names, ["file", "sub"]);
    }

    #[test]
    fn underscore_iofilemgr_rest_dispatch_like_sce_forms() {
        // The remaining SceIofilemgr `_sceIo*` exports: leading arguments
        // identical to the sce forms, plus a trailing option block whose
        // contents are reserved and ignored.
        let mut st = state();
        st.add_file("ux0:data/file", b"0123456789".to_vec());
        st.add_file("ux0:data/gone", b"x".to_vec());
        assert_eq!(st.io_mkdir("ux0:data/empty"), 0);
        let fd = st.io_open("ux0:data/file", 1);
        assert!(fd >= 3, "open fd {fd}");
        let mut mem = vec![0u8; 8192];
        mem[100..114].copy_from_slice(b"ux0:data/file\0");
        mem[120..135].copy_from_slice(b"ux0:data/moved\0");
        mem[140..154].copy_from_slice(b"ux0:data/gone\0");
        mem[160..175].copy_from_slice(b"ux0:data/empty\0");
        mem[180..185].copy_from_slice(b"ux0:\0");
        mem[900..916].copy_from_slice(&[0xA5; 16]);
        let run = |st: &mut VitaState, mem: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; 16];
            regs[..4].copy_from_slice(&args);
            regs[13] = 4096;
            let out = with_ctx(&mut regs, mem, |ctx| {
                super::super::dispatch(0, nid, ctx, st)
            });
            assert!(
                matches!(out, SvcOutcome::Continue | SvcOutcome::Block),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // _sceIoChstatByFd sets the mode; sceIoGetstat reads it back.
        mem[500..504].copy_from_slice(&0x1234u32.to_le_bytes());
        assert_eq!(run(&mut st, &mut mem, 0xE0BE_2A30, [fd as u32, 500, 1, 0]), 0);
        assert_eq!(run(&mut st, &mut mem, 0xBCA5_B623, [100, 1100, 0, 0]), 0);
        assert_eq!(&mem[1100..1104], &0x1234u32.to_le_bytes());
        // _sceIoChstat by path, option block untouched.
        mem[500..504].copy_from_slice(&0x5678u32.to_le_bytes());
        assert_eq!(run(&mut st, &mut mem, 0xD2EE_455F, [100, 500, 1, 900]), 0);
        assert_eq!(run(&mut st, &mut mem, 0xBCA5_B623, [100, 1100, 0, 0]), 0);
        assert_eq!(&mem[1100..1104], &0x5678u32.to_le_bytes());
        assert!(mem[900..916].iter().all(|&b| b == 0xA5), "opt untouched");
        // _sceIoSync.
        assert_eq!(run(&mut st, &mut mem, 0x5DD8_67F7, [180, 0, 900, 0]), 0);
        assert!(mem[900..916].iter().all(|&b| b == 0xA5), "opt untouched");
        // _sceIoRename moves the file; the old path is gone.
        assert_eq!(run(&mut st, &mut mem, 0x4912_F748, [100, 120, 900, 0]), 0);
        assert!(run(&mut st, &mut mem, 0xBCA5_B623, [100, 1100, 0, 0]) < 0);
        assert_eq!(run(&mut st, &mut mem, 0xBCA5_B623, [120, 1100, 0, 0]), 0);
        assert_eq!(&mem[1108..1116], &10u64.to_le_bytes());
        assert!(mem[900..916].iter().all(|&b| b == 0xA5), "opt untouched");
        // _sceIoRemove deletes once, then refuses.
        assert_eq!(run(&mut st, &mut mem, 0x7895_5C65, [140, 900, 0, 0]), 0);
        assert!(run(&mut st, &mut mem, 0x7895_5C65, [140, 900, 0, 0]) < 0);
        assert!(mem[900..916].iter().all(|&b| b == 0xA5), "opt untouched");
        // _sceIoRmdir removes the empty directory once, then refuses.
        assert_eq!(run(&mut st, &mut mem, 0xFFFB_4D76, [160, 900, 0, 0]), 0);
        assert!(run(&mut st, &mut mem, 0xFFFB_4D76, [160, 900, 0, 0]) < 0);
        assert!(mem[900..916].iter().all(|&b| b == 0xA5), "opt untouched");
    }
}
