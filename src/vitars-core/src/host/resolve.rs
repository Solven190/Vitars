use super::snapshots::{
    StampDecline, StampDepDedup, StampSetOutcome, memo_sweep_stats, snapshot_content_hash,
    stack_offer_stats, tex_read_stats,
};
use super::*;

/// [`dump_stream_bytes`] only: the (address, length, checksum) of every vertex-stream
/// window the per-draw dump read, so [`VitaState::report_stream_rewrites`] can re-read them at
/// `sceGxmEndScene` and say which the guest wrote AFTER its draw call.
///
/// GXM defers: `sceGxmDraw` records the draw and the GPU reads the vertex buffer when the scene
/// is submitted. A title that reserves, draws, and only then FILLS is therefore legal on the
/// device and catastrophic here, because this engine snapshots a draw's vertices at the draw
/// call - it would capture whatever the ring held from its previous use, and nothing else in the
/// engine can tell that apart from a wrong stride.
pub(super) static STREAM_WATCH: std::sync::Mutex<Vec<(u32, u32, u64)>> = std::sync::Mutex::new(Vec::new());

/// [`watch_uniform_rewrites`] only: `(address, length, checksum, program header, buffer index)`
/// of every SA-resident uniform buffer a draw read, re-read at `sceGxmEndScene` by
/// [`VitaState::report_stream_rewrites`]. The uniform twin of [`STREAM_WATCH`]: the GPU loads a
/// bound uniform buffer when the scene EXECUTES, and this engine copies it at the draw call.
pub(super) static UNIFORM_WATCH: std::sync::Mutex<Vec<(u32, u32, u64, u32, u32)>> =
    std::sync::Mutex::new(Vec::new());

/// `VITARS_WATCH_UNIFORM_REWRITES=1`: watch every SA uniform buffer a draw read for a guest
/// write between `sceGxmDraw` and `sceGxmEndScene` - see [`UNIFORM_WATCH`].
pub(super) fn watch_uniform_rewrites() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::knobs::var("VITARS_WATCH_UNIFORM_REWRITES")
            .ok()
            .as_deref()
            == Some("1")
    })
}

/// `VITARS_DUMP_STREAM_BYTES[=<n>]`: with the per-draw dump on, print each vertex stream's
/// raw guest bytes from the window the GATHER reads, and watch every such window for a rewrite.
///
/// `Some(Some(n))` prints `n` bytes per stream, `Some(None)` a default eight rows, `None` is
/// off. It is the one instrument that can see a title FILL a vertex buffer after it draws from
/// it - see [`defer_geometry`] and [`STREAM_WATCH`] - and the reason it takes a byte count is
/// that a period read off the first few records is a period of whatever was there before.
pub(super) fn dump_stream_bytes() -> Option<Option<usize>> {
    use std::sync::OnceLock;
    static ON: OnceLock<Option<Option<usize>>> = OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("VITARS_DUMP_STREAM_BYTES").ok()?;
        Some(v.trim().parse::<usize>().ok().filter(|n| *n > 0))
    })
}

/// FNV-1a over a byte window, the checksum [`STREAM_WATCH`] compares with.
pub(super) fn stream_watch_hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(1469598103934665603u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(1099511628211)
    })
}

/// One scene's share of a [`ResolveJob`]: its draw descriptions, each draw's uniform windows
/// (moved out of the capture while the job is out), and - once computed - each draw's
/// `(indices, vertices)`.
pub struct ResolveScene {
    pub(super) id: u64,
    /// A later CHUNK of a scene whose texture epoch an earlier chunk already opened - see
    /// [`compute_posted_resolve_job`]. Its `begin_scene` is skipped.
    pub(super) continues: bool,
    pub(super) geo: Vec<DeferredGeometry>,
    pub(super) windows: Vec<(Vec<(u32, Arc<[u8]>)>, Vec<(u32, Arc<[u8]>)>)>,
    pub(super) out: Vec<(Arc<[u8]>, Arc<[u8]>)>,
    /// Per draw, its textures when they were deferred ([`DeferredTextures`]); empty when no
    /// draw of the scene deferred them.
    pub(super) tex_out: Vec<Option<ResolvedTextures>>,
}

/// The deferred geometry of some ended scenes, taken out of the host state so it can be READ
/// without the host lock - see [`VitaState::take_flip_resolve_job`]. Computed by
/// [`compute_resolve_job`], put back by [`VitaState::apply_posted_resolve`].
pub struct ResolveJob {
    pub(super) frame: u64,
    pub(super) scenes: Vec<ResolveScene>,
    /// The compute declined or panicked: `out` is empty and
    /// the apply step recomputes the whole job inline on the
    /// guest thread, exactly as a tex-failed stamp job is
    /// proven there. Without this a declined job applied as
    /// found would clear its scenes' deferred ids over empty
    /// geometry.
    pub(super) failed: bool,
}

/// The hand-off between a presenting worker reading a [`ResolveJob`] and a guest thread's sync
/// point that must not return before those bytes are in the capture.
#[derive(Default)]
pub struct AsyncResolve {
    pub(super) slot: std::sync::Mutex<AsyncResolveSlot>,
    pub(super) cv: std::sync::Condvar,
    /// The stamp prover's counters - see [`StampStats`].
    pub(super) stamp_stats: std::sync::Arc<StampStats>,
    /// The flip settle's counters - see [`SettleStats`].
    pub(super) settle_stats: std::sync::Arc<SettleStats>,
}

/// The flip settle's counters, cumulative for the run: where
/// the guest thread's settle time went - waiting for the
/// stamp prover, reading geometry itself, applying posted
/// jobs - and how much stamp work was still outstanding when
/// it started. With [`StampStats`]' hits, misses and
/// backpressure beside them, one log line says whether the
/// prover is ahead of the flip, behind it, or declining the
/// scenes the guest ladder then pays for.
#[derive(Default)]
pub struct SettleStats {
    pub(super) settles: std::sync::atomic::AtomicU64,
    pub(super) draws: std::sync::atomic::AtomicU64,
    pub(super) stamp_outstanding: std::sync::atomic::AtomicU64,
    pub(super) wait_us: std::sync::atomic::AtomicU64,
    /// Taking the pending geometry into a job, the job's
    /// read, applying posted stamp jobs, and applying the
    /// geometry job - split because each has a different
    /// fix and one apply total hid which.
    pub(super) take_us: std::sync::atomic::AtomicU64,
    pub(super) geometry_us: std::sync::atomic::AtomicU64,
    pub(super) posted_apply_us: std::sync::atomic::AtomicU64,
    pub(super) geo_apply_us: std::sync::atomic::AtomicU64,
    /// Guest-ladder entries for stamp misses at apply, the
    /// repeats one settle's memo answered instead, and the
    /// ladder time - the miss cost inside posted-apply.
    pub(super) miss_builds: std::sync::atomic::AtomicU64,
    pub(super) miss_dedup: std::sync::atomic::AtomicU64,
    pub(super) miss_us: std::sync::atomic::AtomicU64,
    /// The miss outcome split: entries the guest ladder
    /// proved as they stood (its compare decided) against
    /// entries it rebuilt, and the time in each half. The
    /// two have different fixes, and one miss total hid
    /// which the settle was paying for.
    pub(super) miss_proved: std::sync::atomic::AtomicU64,
    pub(super) miss_rebuilt: std::sync::atomic::AtomicU64,
    /// Rebuilds whose changed verdict the prover's compare
    /// carried into `finish_miss`, skipping the guest ladder
    /// and its second compare of the decided range.
    pub(super) miss_changed: std::sync::atomic::AtomicU64,
    pub(super) miss_ladder_us: std::sync::atomic::AtomicU64,
    pub(super) miss_build_us: std::sync::atomic::AtomicU64,
    /// The slowest single settle, the host-lock hold proxy.
    pub(super) max_us: std::sync::atomic::AtomicU64,
    /// Stamp jobs the guest thread proved itself instead of
    /// waiting for the prover, and the time that took.
    pub(super) helped: std::sync::atomic::AtomicU64,
    pub(super) help_us: std::sync::atomic::AtomicU64,
    /// Stamp jobs a boundary settle left queued or proving
    /// because they belong to scenes past its boundary.
    pub(super) stamp_left: std::sync::atomic::AtomicU64,
    /// Geometry-only computes declined whole because a scene
    /// still carried deferred texture descriptions - see
    /// [`compute_geometry_job`].
    pub(super) geometry_declines: std::sync::atomic::AtomicU64,
    /// Flip jobs queued to the geometry worker, and flips
    /// that settled inline because the worker was behind.
    pub(super) geometry_queued: std::sync::atomic::AtomicU64,
    pub(super) geometry_backpressure: std::sync::atomic::AtomicU64,
    /// Worker compute time and presenter wait for it: the
    /// overlap proof. Compute near the old settle with
    /// wait near it too means routing gained nothing.
    pub(super) geometry_worker_us: std::sync::atomic::AtomicU64,
    pub(super) geometry_present_wait_us: std::sync::atomic::AtomicU64,
    /// Queued stamp/geometry jobs the present head proved
    /// or read itself instead of waiting, and the time
    /// that took: the head's parallel share of the settle.
    pub(super) present_helped: std::sync::atomic::AtomicU64,
    pub(super) present_help_us: std::sync::atomic::AtomicU64,
    /// Diagnostics: sync points that had to settle the
    /// geometry worker, and the guest thread's whole time
    /// in that settle - the A/B cost a sync-heavy title
    /// pays back from the overlap.
    pub(super) geometry_sync_waits: std::sync::atomic::AtomicU64,
    pub(super) geometry_sync_wait_us: std::sync::atomic::AtomicU64,
    /// Scenes queued to the stamp prover at the flip past
    /// the EndScene cap - the scenes backpressure would
    /// have left to the guest ladder and, with the geometry
    /// worker up, settled the whole flip inline.
    pub(super) stamp_forced: std::sync::atomic::AtomicU64,
}

/// One read of [`SettleStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SettleStatsSnapshot {
    pub settles: u64,
    pub draws: u64,
    pub stamp_outstanding: u64,
    pub wait_us: u64,
    pub take_us: u64,
    pub geometry_us: u64,
    pub posted_apply_us: u64,
    pub geo_apply_us: u64,
    pub miss_builds: u64,
    pub miss_dedup: u64,
    pub miss_us: u64,
    pub miss_proved: u64,
    pub miss_rebuilt: u64,
    pub miss_changed: u64,
    pub miss_ladder_us: u64,
    pub miss_build_us: u64,
    pub max_us: u64,
    pub helped: u64,
    pub help_us: u64,
    pub stamp_left: u64,
    pub geometry_declines: u64,
    pub geometry_queued: u64,
    pub geometry_backpressure: u64,
    pub geometry_worker_us: u64,
    pub geometry_present_wait_us: u64,
    pub present_helped: u64,
    pub present_help_us: u64,
    pub geometry_sync_waits: u64,
    pub geometry_sync_wait_us: u64,
    pub stamp_forced: u64,
}

impl SettleStats {
    pub(super) fn snapshot(&self) -> SettleStatsSnapshot {
        use std::sync::atomic::Ordering::Relaxed;
        SettleStatsSnapshot {
            settles: self.settles.load(Relaxed),
            draws: self.draws.load(Relaxed),
            stamp_outstanding: self.stamp_outstanding.load(Relaxed),
            wait_us: self.wait_us.load(Relaxed),
            take_us: self.take_us.load(Relaxed),
            geometry_us: self.geometry_us.load(Relaxed),
            posted_apply_us: self.posted_apply_us.load(Relaxed),
            geo_apply_us: self.geo_apply_us.load(Relaxed),
            miss_builds: self.miss_builds.load(Relaxed),
            miss_dedup: self.miss_dedup.load(Relaxed),
            miss_us: self.miss_us.load(Relaxed),
            miss_proved: self.miss_proved.load(Relaxed),
            miss_rebuilt: self.miss_rebuilt.load(Relaxed),
            miss_changed: self.miss_changed.load(Relaxed),
            miss_ladder_us: self.miss_ladder_us.load(Relaxed),
            miss_build_us: self.miss_build_us.load(Relaxed),
            max_us: self.max_us.load(Relaxed),
            helped: self.helped.load(Relaxed),
            help_us: self.help_us.load(Relaxed),
            stamp_left: self.stamp_left.load(Relaxed),
            geometry_declines: self.geometry_declines.load(Relaxed),
            geometry_queued: self.geometry_queued.load(Relaxed),
            geometry_backpressure: self.geometry_backpressure.load(Relaxed),
            geometry_worker_us: self.geometry_worker_us.load(Relaxed),
            geometry_present_wait_us: self.geometry_present_wait_us.load(Relaxed),
            present_helped: self.present_helped.load(Relaxed),
            present_help_us: self.present_help_us.load(Relaxed),
            geometry_sync_waits: self.geometry_sync_waits.load(Relaxed),
            geometry_sync_wait_us: self.geometry_sync_wait_us.load(Relaxed),
            stamp_forced: self.stamp_forced.load(Relaxed),
        }
    }

    pub(super) fn note(counter: &std::sync::atomic::AtomicU64, by: u64) {
        counter.fetch_add(by, std::sync::atomic::Ordering::Relaxed);
    }
}

impl SettleStatsSnapshot {
    /// The one-line form the run log carries, per settle.
    pub fn report(&self, stamp: &StampStatsSnapshot) -> String {
        let per = |us: u64| {
            if self.settles == 0 {
                0.0
            } else {
                us as f64 / self.settles as f64 / 1000.0
            }
        };
        format!(
            "flip settle: {} settles {:.0} draws/settle stamp-outstanding {:.1}/settle wait {:.2}ms take {:.2}ms geometry {:.2}ms posted-apply {:.2}ms geo-apply {:.2}ms miss-builds {:.1}/settle proved {:.1}/settle (ladder {:.2}ms) rebuilt {:.1}/settle (build {:.2}ms) changed {:.1}/settle dedup {:.1}/settle ({:.2}ms) max {:.2}ms helped {:.1}/settle ({:.2}ms) left {:.1}/settle geometry-declines {} geometry-queued {} geometry-backpressure {} geometry-worker {:.2}ms geometry-present-wait {:.2}ms present-helped {} ({:.2}ms) geometry-sync-waits {} geometry-sync-wait {:.2}ms/wait compare-hits {:.1}/settle compare-declines {:.1}/settle stamp-forced {} compare {:.2}ms/settle compare-recorded {:.1}/settle compare-record-skipped {:.1}/settle compare-arm-pages {:.1}/settle | stamp hits {} misses {} backpressure {} failed {}",
            self.settles,
            if self.settles == 0 {
                0.0
            } else {
                self.draws as f64 / self.settles as f64
            },
            if self.settles == 0 {
                0.0
            } else {
                self.stamp_outstanding as f64 / self.settles as f64
            },
            per(self.wait_us),
            per(self.take_us),
            per(self.geometry_us),
            per(self.posted_apply_us),
            per(self.geo_apply_us),
            if self.settles == 0 {
                0.0
            } else {
                self.miss_builds as f64 / self.settles as f64
            },
            if self.settles == 0 {
                0.0
            } else {
                self.miss_proved as f64 / self.settles as f64
            },
            per(self.miss_ladder_us),
            if self.settles == 0 {
                0.0
            } else {
                self.miss_rebuilt as f64 / self.settles as f64
            },
            per(self.miss_build_us),
            if self.settles == 0 {
                0.0
            } else {
                self.miss_changed as f64 / self.settles as f64
            },
            if self.settles == 0 {
                0.0
            } else {
                self.miss_dedup as f64 / self.settles as f64
            },
            per(self.miss_us),
            self.max_us as f64 / 1000.0,
            if self.settles == 0 {
                0.0
            } else {
                self.helped as f64 / self.settles as f64
            },
            per(self.help_us),
            if self.settles == 0 {
                0.0
            } else {
                self.stamp_left as f64 / self.settles as f64
            },
            self.geometry_declines,
            self.geometry_queued,
            self.geometry_backpressure,
            per(self.geometry_worker_us),
            per(self.geometry_present_wait_us),
            self.present_helped,
            per(self.present_help_us),
            self.geometry_sync_waits,
            if self.geometry_sync_waits == 0 {
                0.0
            } else {
                self.geometry_sync_wait_us as f64 / self.geometry_sync_waits as f64 / 1000.0
            },
            if self.settles == 0 {
                0.0
            } else {
                stamp.compare_hits as f64 / self.settles as f64
            },
            if self.settles == 0 {
                0.0
            } else {
                stamp.compare_declines as f64 / self.settles as f64
            },
            self.stamp_forced,
            per(stamp.compare_us),
            if self.settles == 0 {
                0.0
            } else {
                stamp.compare_recorded as f64 / self.settles as f64
            },
            if self.settles == 0 {
                0.0
            } else {
                stamp.compare_record_skipped as f64 / self.settles as f64
            },
            if self.settles == 0 {
                0.0
            } else {
                stamp.compare_arm_pages as f64 / self.settles as f64
            },
            stamp.hits,
            stamp.misses,
            stamp.backpressure,
            stamp.failed
        )
    }
}

/// The stamp prover's counters, cumulative for the run. They
/// are the A/B evidence: hits are sets stamps proved off the
/// guest thread, compare-hits are stamp misses the prover's
/// byte compare then proved, misses are stamp misses (the
/// compare declines among them are the sets the guest ladder
/// still decided at settle), and backpressure is scenes the
/// bounded queue declined - a run where misses plus
/// backpressure dominate
/// is a run the worker is not paying for. The decline
/// counters split the misses by cause, so a dominant reason
/// is read off the log rather than inferred from the total;
/// they sum to the misses less any activity declines that
/// exhausted their retries, which `activity_declines`
/// already names.
#[derive(Default)]
pub struct StampStats {
    pub(super) hits: std::sync::atomic::AtomicU64,
    pub(super) misses: std::sync::atomic::AtomicU64,
    /// Repeat sets one job's stamp dedup answered from the
    /// first proof's outcome, hit or miss, instead of
    /// rescanning every dependency per draw.
    pub(super) stamp_dedup: std::sync::atomic::AtomicU64,
    /// Dependencies distinct sets of one job shared, answered
    /// from the first set's stamp scan instead of rescanning
    /// the shared range per set - the repeat the set dedup
    /// cannot see, named beside the hits it cheapens.
    pub(super) stamp_dep_dedup: std::sync::atomic::AtomicU64,
    pub(super) activity_declines: std::sync::atomic::AtomicU64,
    pub(super) retries: std::sync::atomic::AtomicU64,
    pub(super) queued: std::sync::atomic::AtomicU64,
    pub(super) backpressure: std::sync::atomic::AtomicU64,
    pub(super) failed: std::sync::atomic::AtomicU64,
    pub(super) applied: std::sync::atomic::AtomicU64,
    pub(super) decline_no_entry: std::sync::atomic::AtomicU64,
    pub(super) decline_collision: std::sync::atomic::AtomicU64,
    pub(super) decline_deps_none: std::sync::atomic::AtomicU64,
    pub(super) decline_no_stamp: std::sync::atomic::AtomicU64,
    pub(super) decline_generation: std::sync::atomic::AtomicU64,
    pub(super) decline_resident_differs: std::sync::atomic::AtomicU64,
    pub(super) decline_dirty: std::sync::atomic::AtomicU64,
    pub(super) decline_check_mode: std::sync::atomic::AtomicU64,
    pub(super) decline_range: std::sync::atomic::AtomicU64,
    /// Stamp misses the prover then proved by comparing live
    /// guest bytes against the held buffers over lent memory,
    /// repeats of one set a job's dedup answered from the
    /// first compare, attempts that declined whole to the
    /// guest ladder, and misses no lent memory was there to
    /// compare. Bytes and time are the compare's own, so the
    /// log splits a miss proved off-thread from one the
    /// settle's ladder still paid for.
    pub(super) compare_hits: std::sync::atomic::AtomicU64,
    pub(super) compare_dedup: std::sync::atomic::AtomicU64,
    /// Ranges a job's compare answered from an earlier
    /// set's verdict on the same range instead of comparing
    /// them again - the shared-dependency repeat the set
    /// dedup cannot see, named beside the bytes it saves.
    pub(super) compare_range_dedup: std::sync::atomic::AtomicU64,
    /// Ranges a job's compare answered from the stamp
    /// proof's clean verdict on the same range instead of
    /// naming their dirty runs again - the clean dependency
    /// beside the written one a set fell to the compare on,
    /// named beside the scans it saves.
    pub(super) compare_clean_dedup: std::sync::atomic::AtomicU64,
    pub(super) compare_declines: std::sync::atomic::AtomicU64,
    /// Declines the compare decided by differing bytes, whose
    /// changed range rides the miss to the apply rebuild.
    pub(super) compare_changed: std::sync::atomic::AtomicU64,
    /// Changed verdicts the prover copied whole beside the
    /// verdict, for the build to establish from where the
    /// carry's terms stand - see `CarriedBytes`. Against
    /// compare-changed, the verdicts no carry rode: no
    /// epoch to account a writer with, a landing in flight
    /// over the range, or a backing that lends no whole
    /// range to copy from.
    pub(super) compare_carried: std::sync::atomic::AtomicU64,
    pub(super) compare_carried_bytes: std::sync::atomic::AtomicU64,
    pub(super) compare_no_lent: std::sync::atomic::AtomicU64,
    pub(super) compare_bytes: std::sync::atomic::AtomicU64,
    pub(super) compare_us: std::sync::atomic::AtomicU64,
    /// Compare hits that recorded their stamp, and hits
    /// whose recording was skipped (a landing overlapped or
    /// no epoch was armed): a skipped recording is paid back
    /// as the same compare next scene, so the split says
    /// whether the compare total is new work or repeats.
    /// Arm spans and pages are what the compare re-armed
    /// for store trapping, against the ranges it compared.
    pub(super) compare_recorded: std::sync::atomic::AtomicU64,
    pub(super) compare_record_skipped: std::sync::atomic::AtomicU64,
    /// Equal ranges a declined compare recorded anyway,
    /// beside the changed or unmapped sibling that took
    /// the set to the ladder: ranges, not sets, named
    /// beside the declines they cheapen next scene.
    pub(super) compare_sibling_recorded: std::sync::atomic::AtomicU64,
    pub(super) compare_ranges: std::sync::atomic::AtomicU64,
    pub(super) compare_arm_spans: std::sync::atomic::AtomicU64,
    pub(super) compare_arm_pages: std::sync::atomic::AtomicU64,
}

/// One read of [`StampStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StampStatsSnapshot {
    pub hits: u64,
    pub misses: u64,
    pub stamp_dedup: u64,
    pub stamp_dep_dedup: u64,
    pub activity_declines: u64,
    pub retries: u64,
    pub queued: u64,
    pub backpressure: u64,
    pub failed: u64,
    pub applied: u64,
    pub decline_no_entry: u64,
    pub decline_collision: u64,
    pub decline_deps_none: u64,
    pub decline_no_stamp: u64,
    pub decline_generation: u64,
    pub decline_resident_differs: u64,
    pub decline_dirty: u64,
    pub decline_check_mode: u64,
    pub decline_range: u64,
    pub compare_hits: u64,
    pub compare_dedup: u64,
    pub compare_range_dedup: u64,
    pub compare_clean_dedup: u64,
    pub compare_declines: u64,
    pub compare_changed: u64,
    pub compare_carried: u64,
    pub compare_carried_bytes: u64,
    pub compare_no_lent: u64,
    pub compare_bytes: u64,
    pub compare_us: u64,
    pub compare_recorded: u64,
    pub compare_record_skipped: u64,
    pub compare_sibling_recorded: u64,
    pub compare_ranges: u64,
    pub compare_arm_spans: u64,
    pub compare_arm_pages: u64,
}

impl StampStats {
    pub(super) fn snapshot(&self) -> StampStatsSnapshot {
        use std::sync::atomic::Ordering::Relaxed;
        StampStatsSnapshot {
            hits: self.hits.load(Relaxed),
            misses: self.misses.load(Relaxed),
            stamp_dedup: self.stamp_dedup.load(Relaxed),
            stamp_dep_dedup: self.stamp_dep_dedup.load(Relaxed),
            activity_declines: self.activity_declines.load(Relaxed),
            retries: self.retries.load(Relaxed),
            queued: self.queued.load(Relaxed),
            backpressure: self.backpressure.load(Relaxed),
            failed: self.failed.load(Relaxed),
            applied: self.applied.load(Relaxed),
            decline_no_entry: self.decline_no_entry.load(Relaxed),
            decline_collision: self.decline_collision.load(Relaxed),
            decline_deps_none: self.decline_deps_none.load(Relaxed),
            decline_no_stamp: self.decline_no_stamp.load(Relaxed),
            decline_generation: self.decline_generation.load(Relaxed),
            decline_resident_differs: self.decline_resident_differs.load(Relaxed),
            decline_dirty: self.decline_dirty.load(Relaxed),
            decline_check_mode: self.decline_check_mode.load(Relaxed),
            decline_range: self.decline_range.load(Relaxed),
            compare_hits: self.compare_hits.load(Relaxed),
            compare_dedup: self.compare_dedup.load(Relaxed),
            compare_range_dedup: self.compare_range_dedup.load(Relaxed),
            compare_clean_dedup: self.compare_clean_dedup.load(Relaxed),
            compare_declines: self.compare_declines.load(Relaxed),
            compare_changed: self.compare_changed.load(Relaxed),
            compare_carried: self.compare_carried.load(Relaxed),
            compare_carried_bytes: self.compare_carried_bytes.load(Relaxed),
            compare_no_lent: self.compare_no_lent.load(Relaxed),
            compare_bytes: self.compare_bytes.load(Relaxed),
            compare_us: self.compare_us.load(Relaxed),
            compare_recorded: self.compare_recorded.load(Relaxed),
            compare_record_skipped: self.compare_record_skipped.load(Relaxed),
            compare_sibling_recorded: self.compare_sibling_recorded.load(Relaxed),
            compare_ranges: self.compare_ranges.load(Relaxed),
            compare_arm_spans: self.compare_arm_spans.load(Relaxed),
            compare_arm_pages: self.compare_arm_pages.load(Relaxed),
        }
    }

    pub(super) fn note(counter: &std::sync::atomic::AtomicU64) {
        counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub(super) fn note_by(counter: &std::sync::atomic::AtomicU64, by: u64) {
        counter.fetch_add(by, std::sync::atomic::Ordering::Relaxed);
    }

    /// Count one miss under its decline reason.
    pub(super) fn note_decline(&self, reason: StampDecline) {
        Self::note(match reason {
            StampDecline::NoEntry => &self.decline_no_entry,
            StampDecline::Collision => &self.decline_collision,
            StampDecline::DepsNone => &self.decline_deps_none,
            StampDecline::NoStamp => &self.decline_no_stamp,
            StampDecline::Generation => &self.decline_generation,
            StampDecline::ResidentDiffers => &self.decline_resident_differs,
            StampDecline::Dirty => &self.decline_dirty,
            StampDecline::CheckMode => &self.decline_check_mode,
            StampDecline::Range => &self.decline_range,
        });
    }
}

impl StampStatsSnapshot {
    /// The one-line form the run log carries. The tex-read
    /// exits are cumulative over the run, like the rest of
    /// this line: which exit a texture snapshot read took,
    /// and the bytes offered to its compare - the
    /// split that says whether the compare phase is dirty
    /// runs, whole textures a missing stamp forced, or
    /// establishments that had to copy anyway.
    pub fn report(&self) -> String {
        let tex = tex_read_stats();
        format!(
            "stamp prover: queued {} applied {} hits {} misses {} stamp-dedup {} stamp-dep-dedup {} activity-declines {} retries {} backpressure {} failed {} declines no-entry {} collision {} deps-none {} no-stamp {} generation {} resident-differs {} dirty {} check-mode {} range {} compare-hits {} compare-dedup {} compare-range-dedup {} compare-clean-dedup {} compare-declines {} compare-changed {} compare-carried {} ({}B) compare-no-lent {} compare-bytes {} compare-us {} compare-recorded {} compare-record-skipped {} compare-sibling-recorded {} compare-ranges {} compare-arm-spans {} compare-arm-pages {} stack-arms {} stack-pages-offered {} memo-sweeps {} sets-swept {} | tex-reads checked-scene {} frame-checked {} stamp-clean {} dirty-runs-unchanged {} ({}B) dirty-runs-changed {} ({}B) whole-unchanged {} ({}B) whole-changed {} ({}B) unlent-unchanged {} ({}B) fresh {} compare-changed {} ({}B) compare-carried {} ({}B) compare-carry-declined {} ({}B) stamp-record-declined {}/{}",
            self.queued,
            self.applied,
            self.hits,
            self.misses,
            self.stamp_dedup,
            self.stamp_dep_dedup,
            self.activity_declines,
            self.retries,
            self.backpressure,
            self.failed,
            self.decline_no_entry,
            self.decline_collision,
            self.decline_deps_none,
            self.decline_no_stamp,
            self.decline_generation,
            self.decline_resident_differs,
            self.decline_dirty,
            self.decline_check_mode,
            self.decline_range,
            self.compare_hits,
            self.compare_dedup,
            self.compare_range_dedup,
            self.compare_clean_dedup,
            self.compare_declines,
            self.compare_changed,
            self.compare_carried,
            self.compare_carried_bytes,
            self.compare_no_lent,
            self.compare_bytes,
            self.compare_us,
            self.compare_recorded,
            self.compare_record_skipped,
            self.compare_sibling_recorded,
            self.compare_ranges,
            self.compare_arm_spans,
            self.compare_arm_pages,
            stack_offer_stats().0,
            stack_offer_stats().1,
            memo_sweep_stats().0,
            memo_sweep_stats().1,
            tex.checked_scene,
            tex.frame_checked,
            tex.stamp_clean,
            tex.dirty_runs_unchanged,
            tex.dirty_runs_unchanged_bytes,
            tex.dirty_runs_changed,
            tex.dirty_runs_changed_bytes,
            tex.whole_unchanged,
            tex.whole_unchanged_bytes,
            tex.whole_changed,
            tex.whole_changed_bytes,
            tex.unlent_unchanged,
            tex.unlent_unchanged_bytes,
            tex.fresh,
            tex.compare_changed,
            tex.compare_changed_bytes,
            tex.compare_carried,
            tex.compare_carried_bytes,
            tex.compare_carry_declined,
            tex.compare_carry_declined_bytes,
            tex.stamp_record_declined,
            tex.stamp_record_calls
        )
    }
}

#[derive(Default)]
pub(super) struct AsyncResolveSlot {
    /// Jobs taken and not yet posted.
    pub(super) in_flight: u32,
    /// Jobs computed and not yet applied.
    pub(super) done: Vec<ResolveJob>,
    /// Jobs a flip queued for the RESOLVER worker (see [`run_resolver`]) and it has not picked.
    pub(super) queue: std::collections::VecDeque<ResolveJob>,
    /// Geometry-only flip jobs queued for the geometry
    /// worker (see [`run_geometry_worker`]).
    pub(super) geometry_queue: std::collections::VecDeque<ResolveJob>,
    /// Scene ids the geometry worker has picked and not
    /// yet posted: a stamp apply landing meanwhile keeps
    /// the scene's deferred id for the geometry apply.
    pub(super) geometry_proving: Vec<u64>,
    /// Highest scene id ever queued to the geometry
    /// worker: the boundary a present/sync wait scopes to.
    pub(super) geometry_upto: u64,
    /// Stamp jobs queued at `sceGxmEndScene` and not yet picked
    /// by the stamp prover (see [`run_stamp_prover`]).
    pub(super) stamp_queue: std::collections::VecDeque<StampJob>,
    /// Stamp jobs proven (or failed) and not yet applied.
    pub(super) stamp_done: Vec<StampJob>,
    /// Stamp jobs the prover has picked and not yet posted,
    /// by deferred id: a geometry apply that lands while one
    /// is proving keeps that scene's id for it to find.
    pub(super) stamp_proving: Vec<u64>,
    /// Stamp jobs queued or proving, not yet posted.
    pub(super) stamp_in_flight: u32,
    /// The resolver's and stamp prover's loops end.
    pub(super) stop: bool,
}

impl AsyncResolve {
    /// Block until no job is in flight. Takes no host lock; a caller holding one is fine,
    /// because computing a job needs only the snapshot cache's lock.
    pub fn wait_idle(&self) {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        while slot.in_flight > 0 || slot.stamp_in_flight > 0 {
            slot = self.cv.wait(slot).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Block until every geometry job is posted and every
    /// stamp job up to the last queued geometry boundary
    /// is posted - the taken frame's work, not next
    /// frame's stamp queue.
    pub fn wait_geometry_applied(&self) {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        while slot.in_flight > 0
            || slot.stamp_queue.iter().any(|j| j.id <= slot.geometry_upto)
            || slot.stamp_proving.iter().any(|id| *id <= slot.geometry_upto)
        {
            slot = self.cv.wait(slot).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The stamp prover's counters so far.
    pub fn stamp_stats(&self) -> StampStatsSnapshot {
        self.stamp_stats.snapshot()
    }

    /// The flip settle's counters so far.
    pub fn settle_stats(&self) -> SettleStatsSnapshot {
        self.settle_stats.snapshot()
    }

    /// End [`run_resolver`]'s and [`run_stamp_prover`]'s loops.
    /// Queued stamp jobs are posted back tex-failed, so a settle
    /// racing the stop still lands its scenes inline.
    pub fn stop(&self) {
        self.slot.lock().unwrap_or_else(|e| e.into_inner()).stop = true;
        self.cv.notify_all();
    }
}

/// Whether a RESOLVER worker is running [`run_resolver`] - see [`set_resolver_attached`].
pub(super) static RESOLVER_ATTACHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tell the host a resolver worker is looping in [`run_resolver`]: from now on a flip under
/// `async_flip_resolve` QUEUES its geometry for that worker instead of leaving a boundary for
/// the presenting worker. Set only once the worker is up - a queued job with nobody to take it
/// would hold every sync point for ever.
///
/// # The lock order, and what still bars attaching on Android
/// Computing a job holds the snapshot-cache lock (in chunks) while reading
/// guest memory, so the worker's order is snaps -> guest bytes. That order
/// used to close a cycle on the Android engine, whose resume then held a
/// guest-memory lock for its whole quantum while dispatching host calls
/// that take the host lock and then the snapshot cache - guest memory ->
/// host -> snaps against the worker's snaps -> guest memory. That bar is
/// gone, in both halves: guest memory is shared and unlocked now, one
/// allocation every resume, host access and page table reaches with no
/// lock held across a resume (host dispatch takes the host lock per call,
/// never across one), the dirty-stamp map is lendable without guest
/// memory ([`StampMap`]), and guest bytes are lendable the same way - a
/// `Send` view over the shared pieces, with the dispatch memory's stamps,
/// protection and code invalidation, that a worker may hold under snaps
/// while never waiting on anything a guest thread holds. No lock cycle
/// remains for a resolver worker to close.
///
/// That does NOT make attaching the full resolver on Android safe yet,
/// and nothing there sets this flag: the view existing routes no job to
/// any worker. What still bars it is the compute's own terms, not locks.
/// [`compute_resolve_job`] begins each scene on the shared cache, and
/// `begin_scene` clears the checked marks, advances the scene sequence
/// its entries' `valid_scene` names and resets the armed stamp - while
/// the guest thread may be mid-scene on that cache recording the next
/// frame, which is exactly what the stamp prover is careful never to do
/// (see [`prove_deferred_textures`]). The geometry half's terms are
/// settled separately: [`compute_geometry_job`] never begins a scene
/// or touches those marks, declines a job still carrying texture
/// descriptions whole, and a decline or panic posts `failed` for the
/// apply step to recompute inline. What remains is routing and
/// ordering, not compute: a taken flip job must be applied before
/// the presenter takes the frame it belongs to, with sync points
/// waiting for it - that ordering is not wired on Android, where no
/// presenter boundary takes a job, and setting this flag would also
/// flip texture deferral and disable the stamp queue, terms nobody
/// has settled. Until a geometry queue is wired on its own flag and
/// a phone proves the overlap, Android's worker is the stamp prover
/// alone ([`set_stamp_prover_attached`]) and geometry stays with the
/// guest thread's settle.
pub fn set_resolver_attached(on: bool) {
    RESOLVER_ATTACHED.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether a STAMP PROVER worker is running [`run_stamp_prover`]
/// - see [`set_stamp_prover_attached`]. Deliberately a separate
/// flag from [`RESOLVER_ATTACHED`]: the two workers may do
/// different work, and every site that hands work out must name
/// which one it means.
pub(super) static STAMP_PROVER_ATTACHED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Tell the host a stamp prover is looping in
/// [`run_stamp_prover`]: from now on a draw defers its texture
/// descriptions (as under the resolver), `sceGxmEndScene`
/// queues each ended scene's descriptions to the prover, and
/// the guest thread's settle applies the proven lists and
/// reads the geometry itself. Set only once the worker is up.
///
/// This is NOT [`set_resolver_attached`], and setting that
/// instead would hand the worker geometry and windows to read
/// from guest memory and scenes to begin on the shared cache -
/// work whose terms beside a recording guest are not settled
/// yet (see there; the old guest-memory lock cycle is gone,
/// guest memory being shared and unlocked, and guest bytes
/// lendable, so locks are no longer the reason). The stamp
/// prover holds only the snapshot lock (in chunks, released
/// for its compare over lent guest memory), takes the
/// hand-off slot only to pop and post - releasing it before
/// the snapshot lock - and never waits for the host lock, so
/// no cycle exists for it to close either. The guest thread
/// keeps `begin_scene` on the shared cache, because the
/// prover's scene is a deferred one and the scene-scoped
/// marks are the live scene's (see
/// `set_validated_stamp_only`); a set neither stamps nor the
/// compare can prove is a miss the settle's full ladder
/// decides, exactly as a resolver miss was.
pub fn set_stamp_prover_attached(on: bool) {
    STAMP_PROVER_ATTACHED.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(super) fn stamp_prover_attached() -> bool {
    STAMP_PROVER_ATTACHED.load(std::sync::atomic::Ordering::SeqCst)
}

/// Whether a GEOMETRY WORKER is running
/// [`run_geometry_worker`] - see
/// [`set_geometry_worker_attached`]. Separate from both
/// other flags: it reads geometry/windows only, never
/// begins a scene, and a flip queues to it only when every
/// pending scene is tex-free (descriptions already with
/// the stamp prover), so its apply recompute can never
/// begin a scene beside a recording guest.
pub(super) static GEOMETRY_WORKER_ATTACHED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Tell the host a geometry worker is looping. Set only
/// once the worker is up; clear before stopping it, so a
/// flip after the clear settles inline. Ordering: a queued
/// job is applied before the presenter takes its frame
/// (the present head waits and applies) and every sync
/// point waits for it through the settle, so guest bytes
/// are final exactly where the inline settle made them
/// final at those points - the read itself overlaps the
/// next frame's recording, on the hardware's own
/// flip-queues-the-frame terms, and every sync point a
/// title could reuse buffers after settles the worker
/// first (see `VitaState::geometry_sync_point`).
pub fn set_geometry_worker_attached(on: bool) {
    GEOMETRY_WORKER_ATTACHED.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub fn geometry_worker_attached() -> bool {
    GEOMETRY_WORKER_ATTACHED.load(std::sync::atomic::Ordering::SeqCst)
}

/// `VITARS_FLIP_SETTLE_OVERLAP=0` - the arm back to the
/// settle that waits for the stamp prover first and queues
/// only two scenes to it. See [`stamp_queue_cap`] and
/// `VitaState::resolve_deferred_geometry`.
pub(super) fn flip_settle_overlap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::knobs::var("VITARS_FLIP_SETTLE_OVERLAP")
            .as_deref()
            .map(str::trim)
            != Ok("0")
    })
}

/// Stamp jobs outstanding (queued plus proving) before
/// `sceGxmEndScene` declines to queue and leaves the scene's
/// textures to the guest settle.
///
/// A whole frame's scenes, not two: the prover proves while
/// the guest records the frame, and a two-scene cap declines
/// every scene ended while two proofs are outstanding to the
/// guest ladder at the flip - the settle cost this worker
/// exists to move. The queue is still bounded, so a prover
/// that cannot keep up declines past the cap exactly as
/// before, counted as backpressure, and the retained
/// descriptions are one frame's sampler spans. The settle
/// reads its geometry before it waits for the queue, so a
/// prover still behind at the flip overlaps that read
/// instead of idling the guest thread ahead of it.
pub(super) fn stamp_queue_cap() -> u32 {
    if flip_settle_overlap() { 32 } else { 2 }
}

/// Attempts a stamp proof gets against an activity decline
/// before it is a miss for the guest ladder. A landing is
/// brief; four scans bound the snapshot-lock hold a writer
/// storm can stretch.
pub(super) const STAMP_MAX_ATTEMPTS: u32 = 4;

/// One ended scene's texture descriptions, queued to the stamp
/// prover at `sceGxmEndScene` and posted back with each draw's
/// proven list or miss. Geometry and windows never enter it:
/// they read guest bytes and stay with the guest thread.
pub struct StampJob {
    pub(super) id: u64,
    pub(super) frame: u64,
    pub(super) tex: Vec<Option<Box<DeferredTextures>>>,
    pub(super) out: Vec<Option<ResolvedTextures>>,
    /// The proof panicked or the worker stopped first: `out`
    /// is empty and the settle proves `tex` inline.
    pub(super) failed: bool,
}

impl StampJob {
    #[cfg(test)]
    pub(super) fn for_test(id: u64, tex: Vec<Option<Box<DeferredTextures>>>) -> Self {
        StampJob {
            id,
            frame: 0,
            tex,
            out: Vec::new(),
            failed: false,
        }
    }
}

/// `VITARS_SYNC_RESOLVE_ASYNC=0` - the arm back to reading a sync point's geometry inline under
/// the host lock. See [`VitaState::queue_sync_resolve`].
pub(super) fn sync_resolve_async() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::knobs::var("VITARS_SYNC_RESOLVE_ASYNC")
            .as_deref()
            .map(str::trim)
            != Ok("0")
    })
}

pub(super) fn resolver_attached() -> bool {
    RESOLVER_ATTACHED.load(std::sync::atomic::Ordering::SeqCst)
}

/// The two handles the resolver worker needs - see [`VitaEnv::resolver_handles`].
pub struct ResolverHandles {
    pub(super) post: Arc<AsyncResolve>,
    pub(super) snaps: Arc<std::sync::Mutex<TextureSnapshots>>,
}

impl ResolverHandles {
    pub fn post(&self) -> Arc<AsyncResolve> {
        self.post.clone()
    }

    /// Prove `job`'s deferred texture sets from stamps alone -
    /// see [`prove_deferred_textures`]. The worker form: holds
    /// only the snapshot lock, never guest memory, so a stamp
    /// miss declines its compare whole (counted) to the apply
    /// ladder.
    pub fn prove_textures(&self, stamps: &StampHandle, job: &mut ResolveJob) {
        prove_deferred_textures(&self.snaps, stamps, None, job, &self.post.stamp_stats);
    }

    /// The stamp prover's counters so far.
    pub fn stamp_stats(&self) -> StampStatsSnapshot {
        self.post.stamp_stats()
    }
}

/// THE RESOLVER WORKER'S LOOP: read each flip's deferred geometry OFF every guest thread
/// and off the presenting worker. The flipping thread only moves its frame's descriptions into
/// a job ([`VitaState::resolve_at_flip`]); this takes it, reads guest memory under the snapshot
/// cache's own lock, and posts the bytes for whoever holds the host lock next
/// ([`VitaState::apply_posted_resolve`] - the presenter before it takes the frame, or a sync
/// point, which waits for it). Returns when [`AsyncResolve::stop`] is called. Blocks; run it
/// on a worker of its own.
pub fn run_resolver(h: ResolverHandles, mem: &mut dyn GuestMemory, base: u32) {
    let mut regs = [0u32; REG_COUNT];
    let mut vfp = [0u32; VFP_ARG_COUNT];
    let ctx = GuestCtx::new(&mut regs, &mut vfp, mem, base);
    loop {
        let job = {
            let mut slot = h.post.slot.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if slot.stop {
                    return;
                }
                if let Some(j) = slot.queue.pop_front() {
                    break j;
                }
                slot = h.post.cv.wait(slot).unwrap_or_else(|e| e.into_inner());
            }
        };
        compute_posted_resolve_job(job, &h.post, &h.snaps, &ctx);
    }
}

/// Reborrow lent guest memory for one proof, so a worker
/// loop can lend it again to the next job.
fn lent_reborrow<'a, 'm, 'n>(
    lent: &'a mut Option<(&'m mut (dyn GuestMemory + 'n), u32)>,
) -> Option<(&'a mut (dyn GuestMemory + 'n), u32)> {
    lent.as_mut().map(|(mem, base)| (&mut **mem, *base))
}

/// THE STAMP PROVER'S LOOP: prove each ended scene's deferred
/// texture sets from the lent stamp map, off the guest thread,
/// and - where guest memory is lent beside the map - prove a
/// stamp miss by comparing live guest bytes against the held
/// buffers (see [`prove_tex_chunks`]). Without lent memory the
/// compare declines whole, counted, and the miss is the guest
/// ladder's exactly as before.
/// The guest thread queues a scene at `sceGxmEndScene`
/// ([`VitaState::queue_stamp_job`]) and settles the posted
/// lists at its flip or sync point, reading the geometry
/// itself there.
///
/// Lock order is the whole design: the hand-off slot is taken
/// only to pop a job and to post it back, and is released
/// before the snapshot lock is taken for the proof; the host
/// lock is never taken, and lent guest memory is read only
/// with the snapshot lock released, so the worker never waits
/// on anything a guest thread holds. A guest thread holding
/// guest memory -> host -> {slot, snaps} can therefore queue
/// and settle while this worker proves.
///
/// A panicking proof does not take the worker or the settle
/// with it: the job is posted back tex-failed and the settle
/// proves that scene inline. Returns when
/// [`AsyncResolve::stop`] is called, posting any queued jobs
/// back tex-failed first. Blocks; run it on a worker of its
/// own.
pub fn run_stamp_prover(
    h: ResolverHandles,
    stamps: StampHandle,
    mut lent: Option<(&mut (dyn GuestMemory + '_), u32)>,
) {
    loop {
        let job = {
            let mut slot = h.post.slot.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if slot.stop {
                    let drained: Vec<StampJob> = slot.stamp_queue.drain(..).collect();
                    slot.stamp_in_flight -= drained.len() as u32;
                    for mut job in drained {
                        job.failed = true;
                        job.out.clear();
                        StampStats::note(&h.post.stamp_stats.failed);
                        slot.stamp_done.push(job);
                    }
                    h.post.cv.notify_all();
                    return;
                }
                if let Some(j) = slot.stamp_queue.pop_front() {
                    slot.stamp_proving.push(j.id);
                    break j;
                }
                slot = h.post.cv.wait(slot).unwrap_or_else(|e| e.into_inner());
            }
        };
        // The slot is released here, before the snapshot lock:
        // see the lock-order note above.
        let mut job = job;
        let proven = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            prove_stamp_job(
                &h.snaps,
                &stamps,
                lent_reborrow(&mut lent),
                &mut job,
                &h.post.stamp_stats,
            );
        }));
        if proven.is_err() {
            tracing::warn!(
                target: "vitars::gxm",
                deferred_id = job.id,
                frame = job.frame,
                "stamp prover panicked proving a scene; posting it tex-failed for the guest settle"
            );
            job.failed = true;
            job.out.clear();
            StampStats::note(&h.post.stamp_stats.failed);
        }
        let mut slot = h.post.slot.lock().unwrap_or_else(|e| e.into_inner());
        slot.stamp_proving.retain(|id| *id != job.id);
        slot.stamp_done.push(job);
        slot.stamp_in_flight -= 1;
        h.post.cv.notify_all();
    }
}

/// THE GEOMETRY WORKER'S LOOP: read each queued flip's
/// geometry/windows over lent guest memory, off every
/// guest thread, and post it for the present head or the
/// next sync settle to apply. Lock order is the stamp
/// prover's: slot only to pop/post, released before the
/// snapshot lock (held in chunks); the host lock is never
/// taken, so a guest thread holding host -> {slot, snaps}
/// queues and settles while this reads. A decline or
/// panic posts `failed` and the apply recomputes inline.
/// Returns when [`AsyncResolve::stop`] is called, posting
/// queued jobs back failed first so no settle strands.
/// Blocks; run it on a worker of its own.
pub fn run_geometry_worker(h: ResolverHandles, mem: &mut dyn GuestMemory, base: u32) {
    loop {
        let job = {
            let mut slot = h.post.slot.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if slot.stop {
                    let drained: Vec<ResolveJob> = slot.geometry_queue.drain(..).collect();
                    for mut job in drained {
                        job.failed = true;
                        slot.done.push(job);
                        slot.in_flight -= 1;
                    }
                    h.post.cv.notify_all();
                    return;
                }
                if let Some(j) = slot.geometry_queue.pop_front() {
                    slot.geometry_proving
                        .extend(j.scenes.iter().map(|rs| rs.id));
                    break j;
                }
                slot = h.post.cv.wait(slot).unwrap_or_else(|e| e.into_inner());
            }
        };
        let ids: Vec<u64> = job.scenes.iter().map(|rs| rs.id).collect();
        let started = std::time::Instant::now();
        compute_geometry_flip_resolve_job(
            FlipResolveJob {
                job,
                post: h.post.clone(),
                snaps: h.snaps.clone(),
            },
            mem,
            base,
        );
        SettleStats::note(
            &h.post.settle_stats.geometry_worker_us,
            started.elapsed().as_micros() as u64,
        );
        let mut slot = h.post.slot.lock().unwrap_or_else(|e| e.into_inner());
        slot.geometry_proving.retain(|id| !ids.contains(id));
        h.post.cv.notify_all();
    }
}

/// A [`ResolveJob`] with the two handles its computation needs - see
/// [`VitaEnv::take_flip_resolve_job`].
pub struct FlipResolveJob {
    pub(super) job: ResolveJob,
    pub(super) post: Arc<AsyncResolve>,
    pub(super) snaps: Arc<std::sync::Mutex<TextureSnapshots>>,
}

impl FlipResolveJob {
    /// Prove this job's deferred texture sets from stamps alone,
    /// where its geometry stays with the guest thread instead of
    /// [`compute_flip_resolve_job`]. See
    /// [`prove_deferred_textures`].
    pub fn prove_textures(&mut self, stamps: &StampHandle) {
        prove_deferred_textures(
            &self.snaps,
            stamps,
            None,
            &mut self.job,
            &self.post.stamp_stats,
        );
    }
}

/// Compute a taken flip job over guest memory `mem` (region base `base`) and post it. Takes no
/// host lock - only the snapshot cache's own.
pub fn compute_flip_resolve_job(j: FlipResolveJob, mem: &mut dyn GuestMemory, base: u32) {
    let mut regs = [0u32; REG_COUNT];
    let mut vfp = [0u32; VFP_ARG_COUNT];
    let ctx = GuestCtx::new(&mut regs, &mut vfp, mem, base);
    compute_posted_resolve_job(j.job, &j.post, &j.snaps, &ctx);
}

/// Read a taken job off the host lock (the snapshot cache has its own) and post it for
/// [`VitaState::apply_posted_resolve`]. See [`VitaState::take_flip_resolve_job`].
pub(super) fn compute_posted_resolve_job(
    mut job: ResolveJob,
    post: &AsyncResolve,
    snaps: &std::sync::Mutex<TextureSnapshots>,
    ctx: &GuestCtx,
) {
    {
        let _all = crate::perf::scope(crate::perf::Phase::DrawTotal);
        match resolve_chunk() {
            0 => {
                let mut s = snaps.lock().unwrap_or_else(|e| e.into_inner());
                crate::perf::snaps_taken(crate::site!());
                compute_resolve_job(&mut s, ctx, &mut job);
            }
            chunk => compute_resolve_job_chunked(&mut job, snaps, ctx, chunk),
        }
    }
    let mut slot = post.slot.lock().unwrap_or_else(|e| e.into_inner());
    slot.done.push(job);
    slot.in_flight -= 1;
    post.cv.notify_all();
}

/// `VITARS_RESOLVE_CHUNK=<draws>`: how many draws the RESOLVER reads per hold of the snapshot
/// lock (default 16); `0` holds it for the whole job, which is what this did before. 16, not 64:
/// the render thread's `sceGxmDraw` window capture waits on whole chunks - MEASURED on the phone
/// (a baseball title's pitches, the lock's waits-by-holder line) 1.07 ms/f at 64, 0.70 at 16 (039).
pub(super) fn resolve_chunk() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::knobs::var("VITARS_RESOLVE_CHUNK")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(16)
    })
}

/// [`compute_resolve_job`] in CHUNKS of draws, releasing the snapshot lock between them.
///
/// The guest's render thread takes the same lock on every `sceGxmDraw` (the memory-window
/// snapshots), and the resolver used to hold it for its whole flip-time read - MEASURED on the
/// phone at a baseball at-bat, 2.0 ms of every frame waiting on this lock, most of it the
/// render thread sitting behind the resolver's ~7 ms job while it recorded the next frame. With
/// chunks a draw waits for at most one chunk. What is read, from where and when is unchanged:
/// each chunk is the same computation over a slice of the same scene, and the outputs are put
/// back in draw order.
///
/// Two things a slice has to be handed so it computes what the whole scene would have:
/// * the SAMPLER SPAN of a draw that said "same bytes as the previous draw" (`span: None`) when
///   that previous draw is in an earlier chunk - it is filled in with those very bytes;
/// * the scene's texture EPOCH, opened once per scene (`ResolveScene::continues`).
pub(super) fn compute_resolve_job_chunked(
    job: &mut ResolveJob,
    snaps: &std::sync::Mutex<TextureSnapshots>,
    ctx: &GuestCtx,
    chunk: usize,
) {
    for rs in job.scenes.iter_mut() {
        let n = rs.geo.len();
        let mut geo = std::mem::take(&mut rs.geo);
        let mut windows = std::mem::take(&mut rs.windows);
        let (mut geo_back, mut win_back) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut out, mut tex_out) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut last_span: Option<Box<[u8]>> = None;
        let mut began = false;
        let mut first = true;
        while !geo.is_empty() {
            let k = geo.len().min(chunk);
            let mut g: Vec<DeferredGeometry> = geo.drain(..k).collect();
            let w: Vec<_> = windows.drain(..k).collect();
            let mut need_fill = !first;
            for d in g.iter_mut() {
                if let Some(t) = d.tex.as_mut() {
                    match &t.span {
                        Some(sp) => last_span = Some(sp.clone()),
                        None if need_fill => t.span = last_span.clone(),
                        None => {}
                    }
                    need_fill = false;
                }
            }
            let has_tex = g.iter().any(|d| d.tex.is_some());
            let mut part = ResolveJob {
                frame: job.frame,
                failed: false,
                scenes: vec![ResolveScene {
                    id: rs.id,
                    continues: has_tex && began,
                    geo: g,
                    windows: w,
                    out: Vec::new(),
                    tex_out: Vec::new(),
                }],
            };
            began |= has_tex;
            first = false;
            {
                let mut s = snaps.lock().unwrap_or_else(|e| e.into_inner());
                crate::perf::snaps_taken(crate::site!());
                compute_resolve_job(&mut s, ctx, &mut part);
            }
            let sc = part.scenes.pop().expect("one scene in, one out");
            out.extend(sc.out);
            // A slice with no deferred textures leaves `tex_out` empty; the whole scene's list is
            // positional, so it is padded to keep every later slice in line.
            if sc.tex_out.is_empty() {
                tex_out.extend((0..sc.geo.len()).map(|_| None));
            } else {
                tex_out.extend(sc.tex_out);
            }
            geo_back.extend(sc.geo);
            win_back.extend(sc.windows);
        }
        rs.geo = geo_back;
        rs.windows = win_back;
        rs.out = out;
        rs.tex_out = if tex_out.iter().all(Option::is_none) {
            Vec::new()
        } else {
            tex_out
        };
    }
}

/// One scene's deferred texture sets, proven draw by draw through
/// `validate` - the full ladder over live memory in
/// [`compute_resolve_job`], stamps in
/// [`prove_deferred_textures`] (whose compare pass then
/// converts a miss the bytes prove). `prev`/`prev_vert` carry the
/// previous draw's answer across calls, so a caller may chunk a
/// scene across snapshot-lock holds without changing an answer.
pub(super) fn prove_scene_draws<'a>(
    snaps: &mut TextureSnapshots,
    texs: impl IntoIterator<Item = Option<&'a DeferredTextures>>,
    prev: &mut Option<TexSet>,
    prev_vert: &mut Option<(u64, TexSet)>,
    raw: &mut Vec<(u32, crate::vita::gxmctx::TexBinding)>,
    validate: &mut dyn FnMut(
        &mut TextureSnapshots,
        u64,
        u64,
        &[TextureBinding],
    ) -> Option<Arc<[crate::capture::BoundTexture]>>,
) -> Vec<Option<ResolvedTextures>> {
    let mut tex_out = Vec::new();
    for t in texs {
        let Some(t) = t else {
            tex_out.push(None);
            continue;
        };
        let frag = match &t.span {
            // The same bytes as the previous draw of this scene: the same list, exactly as
            // `set_from_previous_draw` answers at the draw.
            None => prev
                .clone()
                .unwrap_or_else(|| TexSet::Hit(crate::capture::no_textures())),
            Some(span) => {
                crate::vita::gxmctx::texture_bindings_in_span(span, raw);
                // ONLY THE UNITS THIS PROGRAM SAMPLES - `draw_textures_now`'s narrowing.
                let narrow = t.want != 0 && sampler_narrow_enabled();
                let binds: Vec<TextureBinding> = raw
                    .iter()
                    .filter(|(unit, _)| {
                        !(narrow && (*unit >= 32 || t.want & (1u32 << *unit) == 0))
                    })
                    .map(|(unit, b)| TextureBinding {
                        unit: *unit,
                        addr: b.addr,
                        words: b.words,
                        from_precomputed: b.from_precomputed,
                    })
                    .collect();
                let key = fold_set_key(t.fheader as u64, &binds);
                match validate(snaps, key, t.fheader as u64, &binds) {
                    Some(list) => TexSet::Hit(list),
                    None => TexSet::miss(key, binds.into()),
                }
            }
        };
        *prev = Some(frag.clone());
        let vert = t.vert.as_ref().map(|(generation, binds)| match &*prev_vert {
            Some((g2, set)) if g2 == generation => set.clone(),
            _ => {
                let key = fold_set_key(VERTEX_STAGE_TAG, binds);
                let set = match validate(snaps, key, VERTEX_STAGE_TAG, binds) {
                    Some(list) => TexSet::Hit(list),
                    None => TexSet::miss(key, binds.clone()),
                };
                *prev_vert = Some((*generation, set.clone()));
                set
            }
        });
        tex_out.push(Some(ResolvedTextures {
            frag,
            vert,
            fheader: t.fheader,
            albedo: t.albedo,
        }));
    }
    tex_out
}

/// Prove a job's deferred texture sets from stamps over a lent
/// map, and a stamp miss by byte compare where guest memory is
/// lent beside it - the half of the resolver that runs off the
/// guest thread today (see [`StampMap`] and
/// `set_resolver_attached` for what still bars the rest).
/// Holds only the snapshot lock, in [`resolve_chunk`] draws at
/// a time so a draw on the guest thread waits for at most one
/// chunk, releases it for the compare itself, and never waits
/// for the host lock: no lock cycle exists for it to close.
/// `lent` must name the same guest region as `stamps`; a
/// mismatched base declines the compare whole.
///
/// Fills each scene's `tex_out` as [`compute_resolve_job`]
/// does - a set stamps cannot prove is a `Miss` for the apply
/// step's full ladder, its entry kept - and touches neither
/// geometry nor windows: those still read guest bytes and remain
/// the guest thread's (or a memory-lending engine's) work. A
/// scene with no deferred textures is left as found.
///
/// It does NOT begin a scene on the shared cache, unlike
/// [`compute_resolve_job`]: the guest thread may be mid-scene on
/// that cache, and `begin_scene` would clear its checked marks,
/// advance the scene sequence its entries' `valid_scene` names,
/// and reset the stamp it armed. The stamp proof needs none of
/// that - it arms the epoch lazily if the guest has not, records
/// only stamp-guarded state, and neither reads nor writes the
/// scene-scoped marks (see `set_validated_stamp_only`). Between
/// chunks the guest thread may therefore begin and prove its own
/// scenes; each set here is re-verified by key, bindings,
/// dependency stamps, stamp generation and landing accounting
/// in the chunk that proves it, against the cache as that chunk
/// finds it - the same terms the full resolver proves on, whose
/// sync points bar a rewrite landing before apply.
pub(super) fn prove_deferred_textures(
    snaps: &std::sync::Mutex<TextureSnapshots>,
    stamps: &StampHandle,
    mut lent: Option<(&mut (dyn GuestMemory + '_), u32)>,
    job: &mut ResolveJob,
    stats: &StampStats,
) {
    for rs in job.scenes.iter_mut() {
        if rs.geo.iter().all(|g| g.tex.is_none()) {
            continue;
        }
        let tex: Vec<Option<&DeferredTextures>> =
            rs.geo.iter().map(|g| g.tex.as_deref()).collect();
        rs.tex_out = prove_tex_chunks(snaps, stamps, lent_reborrow(&mut lent), &tex, stats);
    }
}

/// Prove one stamp job's scene - [`prove_deferred_textures`]
/// for the tex-only job the EndScene queue carries.
pub(super) fn prove_stamp_job(
    snaps: &std::sync::Mutex<TextureSnapshots>,
    stamps: &StampHandle,
    lent: Option<(&mut (dyn GuestMemory + '_), u32)>,
    job: &mut StampJob,
    stats: &StampStats,
) {
    let tex: Vec<Option<&DeferredTextures>> = job.tex.iter().map(|t| t.as_deref()).collect();
    job.out = prove_tex_chunks(snaps, stamps, lent, &tex, stats);
}

/// One compare outcome a job's dedup remembers, verified
/// against the exact bindings before a repeat set takes it.
enum CompareOutcome {
    Hit(Arc<[crate::capture::BoundTexture]>, Arc<[u8]>),
    /// Bytes differ: the changed snapshot range, with the
    /// prover's carried copy where it made one.
    Changed(Arc<[ChangedRange]>),
    Declined,
}

/// One range verdict a job's compare remembers, keyed by
/// the range's address, held buffer and length: distinct
/// sets sharing a dependency - alternating materials over
/// one texture - take the first set's verdict on that range
/// instead of naming its dirty runs, re-arming its pages
/// and comparing its bytes again. The held buffer rides
/// the verdict so its address cannot be reused by another
/// buffer while the job remembers it, and a repeat checks
/// the pointer, not the key alone. An equal verdict
/// carries the generation and plan stamp it was proven
/// under: recording a later set's stamp on its strength
/// is exact only in that generation and at or under that
/// stamp, the terms [`compare_ranges`] states.
enum RangeVerdict {
    Equal {
        held: Arc<[u8]>,
        recordable: bool,
        generation: u64,
        stamp: u8,
    },
    Changed {
        held: Arc<[u8]>,
        carry: Option<CarriedBytes>,
    },
    Declined,
}

/// A job's remembered range verdicts - see [`RangeVerdict`].
type RangeDedup = FxHashMap<(u32, usize, usize), RangeVerdict>;

/// Bytes compared per chunk of one range. The snapshot lock is
/// already released for the compare, so the chunk bounds the
/// scratch a backing that cannot lend its bytes needs, and
/// the examined-byte count a mismatch is charged.
const COMPARE_CHUNK_BYTES: usize = 256 * 1024;

/// The chunked stamp proof both job forms share: snapshot
/// lock held for [`resolve_chunk`] draws at a time, released
/// between chunks so a guest draw waits for at most one. A
/// set stamps decline is then compare-proven where guest
/// memory is lent - the compare the apply ladder's
/// `finish_miss` would otherwise run on the guest thread,
/// nested in the flip settle - and declines whole to that
/// ladder where it is not, or where the bytes differ.
///
/// The compare writes no scene mark: neither `valid_scene`
/// nor the checked ranges, and it removes no entry on a
/// mismatch, so a guest write after the proof is seen by
/// the live scene's own draw exactly as after a stamp hit,
/// and the ladder still decides every rebuild (which needs
/// the host's recorded formats). A hit does record the
/// plan's stamp, on the stamp proof's own terms - every
/// range armed before it was compared, the landing
/// accounting over each range quiescent and unchanged
/// across the compare, the generation still current at
/// the verify - so a dirty-but-identical set stamp-proves
/// the next scene instead of re-comparing its dirty runs
/// every scene for ever; where any term fails the hit
/// stands unrecorded, counted. The guest arming a newer
/// scene meanwhile is not a failed term: within the
/// generation a later store stamps at or after the plan
/// stamp either way (see `set_compare_verify`). It answers the kept
/// list only where the ladder would have proven it: entry,
/// bindings and per-binding decodes verified, every
/// dependency's live bytes equal to the held buffer - dirty
/// runs only where a recorded stamp names them, the whole
/// range where none translates. The plan is taken under the
/// snapshot lock, the bytes compared with it released in
/// [`COMPARE_CHUNK_BYTES`] chunks, and the entry re-verified
/// under the lock before the hit is answered, so one large
/// texture never holds the lock against a guest draw and a
/// set rebuilt meanwhile declines instead of answering stale.
///
/// Safety rests on the stamp proof's own terms, one step
/// earlier: the scene ended, and no rewrite of its textures
/// may land before the apply that installs the list - every
/// sync point that could make a rewrite safe settles first.
/// A torn read that differs declines; a torn read that
/// compares equal holds the ended scene's bytes, which is
/// the list being answered.
fn prove_tex_chunks(
    snaps: &std::sync::Mutex<TextureSnapshots>,
    stamps: &StampHandle,
    mut lent: Option<(&mut (dyn GuestMemory + '_), u32)>,
    tex: &[Option<&DeferredTextures>],
    stats: &StampStats,
) -> Vec<Option<ResolvedTextures>> {
    let chunk = resolve_chunk().max(1);
    let _t = crate::perf::scope(crate::perf::Phase::DrawTextureBind);
    let (mut prev, mut prev_vert, mut raw) = (None, None, Vec::new());
    let mut tex_out = Vec::with_capacity(tex.len());
    // One stamp proof a distinct set a job, as the compare
    // pass below dedups its outcomes and the guest ladder
    // answers repeats from `valid_scene`: a repeat draw of
    // one set in this deferred scene takes the first proof's
    // outcome, verified against the exact bindings, instead
    // of rescanning every dependency - dirty pages, landing
    // accounting either side, stamp inserts - per draw.
    // Alternating materials are the ordinary draw order and
    // only consecutive repeats took the span-less shortcut.
    // The list is this scene's either way; a remembered miss
    // still falls to the compare or the ladder exactly as
    // the first did, and a hit's dropped units re-note on
    // the cadence a re-proof would have kept. The guest
    // ladder's own form is untouched: under parallel resumes
    // it must re-prove against a peer core's stores.
    let mut stamp_dedup: FxHashMap<
        (u64, u64),
        Vec<(
            Arc<[TextureBinding]>,
            Option<(Arc<[crate::capture::BoundTexture]>, Arc<[u8]>)>,
        )>,
    > = FxHashMap::default();
    // Distinct sets sharing a dependency scan it once a
    // job, as a repeat set proves once and a shared range
    // compares once: alternating materials over one texture
    // are distinct sets, so neither dedup above sees the
    // shared dep's repeated dirty scan, landing reads and
    // stamp inserts.
    let mut dep_dedup = StampDepDedup::default();
    for draws in tex.chunks(chunk) {
        let mut s = snaps.lock().unwrap_or_else(|e| e.into_inner());
        crate::perf::snaps_taken(crate::site!());
        tex_out.extend(prove_scene_draws(
            &mut s,
            draws.iter().copied(),
            &mut prev,
            &mut prev_vert,
            &mut raw,
            &mut |snaps, key, tag, binds| {
                if let Some(outcome) = stamp_dedup
                    .get(&(key, tag))
                    .and_then(|seen| seen.iter().find(|(held, _)| **held == *binds))
                    .map(|(_, outcome)| outcome.clone())
                {
                    StampStats::note(&stats.stamp_dedup);
                    return outcome.map(|(list, drop_codes)| {
                        for &code in &*drop_codes {
                            note_texture_drop(code as usize);
                        }
                        list
                    });
                }
                let dep_hits = dep_dedup.hits;
                let outcome =
                    stamp_validate(snaps, &mut dep_dedup, stamps, stats, key, tag, binds);
                StampStats::note_by(&stats.stamp_dep_dedup, dep_dedup.hits - dep_hits);
                stamp_dedup
                    .entry((key, tag))
                    .or_default()
                    .push((binds.into(), outcome.clone()));
                outcome.map(|(list, _)| list)
            },
        ));
    }
    // The compare pass, in draw order: a span-less draw takes
    // the previous draw's converted answer, as the stamp pass
    // cloned its unconverted one, a repeat set takes the
    // job dedup's outcome instead of comparing again, and a
    // range distinct sets share takes its first verdict.
    let mut dedup: FxHashMap<(u64, u64), Vec<(Arc<[TextureBinding]>, CompareOutcome)>> =
        FxHashMap::default();
    let mut range_dedup = RangeDedup::default();
    let mut scratch: Vec<u8> = Vec::new();
    let mut compare_scratch = CompareScratch::default();
    let mut prev: Option<TexSet> = None;
    for (t, out) in tex.iter().zip(tex_out.iter_mut()) {
        let (Some(t), Some(res)) = (t, out) else {
            continue;
        };
        if t.span.is_none() {
            if let Some(p) = &prev {
                res.frag = p.clone();
            }
        } else {
            let frag = std::mem::replace(&mut res.frag, TexSet::Hit(crate::capture::no_textures()));
            res.frag = compare_convert(
                snaps,
                stamps,
                lent_reborrow(&mut lent),
                stats,
                &mut dedup,
                &mut range_dedup,
                &dep_dedup,
                &mut scratch,
                &mut compare_scratch,
                t.fheader as u64,
                frag,
            );
        }
        if let Some(vert) = &mut res.vert {
            let set = std::mem::replace(vert, TexSet::Hit(crate::capture::no_textures()));
            *vert = compare_convert(
                snaps,
                stamps,
                lent_reborrow(&mut lent),
                stats,
                &mut dedup,
                &mut range_dedup,
                &dep_dedup,
                &mut scratch,
                &mut compare_scratch,
                VERTEX_STAGE_TAG,
                set,
            );
        }
        prev = Some(res.frag.clone());
    }
    tex_out
}

/// Record a declined compare's equal siblings under the
/// snapshot lock, counted by the ranges recorded: the
/// set's verdict is the ladder's either way, and the
/// stamps the equal ranges earned are exact on the hit's
/// terms whether or not a sibling changed.
fn record_equal_siblings(
    snaps: &std::sync::Mutex<TextureSnapshots>,
    stats: &StampStats,
    key: u64,
    tag: u64,
    binds: &[TextureBinding],
    plan: &mut super::snapshots::ComparePlan,
    compare_scratch: &CompareScratch,
) {
    let recorded = {
        let mut s = snaps.lock().unwrap_or_else(|e| e.into_inner());
        crate::perf::snaps_taken(crate::site!());
        s.set_compare_record_equal_siblings(
            key,
            tag,
            binds,
            plan,
            &compare_scratch.equal_siblings,
        )
    };
    StampStats::note_by(&stats.compare_sibling_recorded, recorded);
}

/// One stamp miss through the compare, or the same set's
/// outcome already decided in this job. A hit is the kept
/// list; anything else is the miss as found, for the apply
/// ladder. Counted either way, once per distinct set.
#[allow(clippy::too_many_arguments)]
fn compare_convert(
    snaps: &std::sync::Mutex<TextureSnapshots>,
    stamps: &StampHandle,
    lent: Option<(&mut (dyn GuestMemory + '_), u32)>,
    stats: &StampStats,
    dedup: &mut FxHashMap<(u64, u64), Vec<(Arc<[TextureBinding]>, CompareOutcome)>>,
    range_dedup: &mut RangeDedup,
    dep_dedup: &StampDepDedup,
    scratch: &mut Vec<u8>,
    compare_scratch: &mut CompareScratch,
    tag: u64,
    set: TexSet,
) -> TexSet {
    let TexSet::Miss(key, binds, _) = set else {
        return set;
    };
    if let Some(outcome) = dedup
        .get(&(key, tag))
        .and_then(|seen| seen.iter().find(|(held, _)| **held == *binds))
        .map(|(_, outcome)| outcome)
    {
        return match outcome {
            CompareOutcome::Hit(list, drop_codes) => {
                for &code in &**drop_codes {
                    note_texture_drop(code as usize);
                }
                StampStats::note(&stats.compare_dedup);
                TexSet::Hit(list.clone())
            }
            CompareOutcome::Changed(changed) => TexSet::Miss(key, binds, changed.clone()),
            CompareOutcome::Declined => TexSet::miss(key, binds),
        };
    }
    let remember = |dedup: &mut FxHashMap<_, Vec<_>>, outcome: CompareOutcome| {
        dedup
            .entry((key, tag))
            .or_default()
            .push((binds.clone(), outcome));
    };
    let Some((mem, base)) = lent.filter(|(_, base)| *base == stamps.base()) else {
        StampStats::note(&stats.compare_no_lent);
        remember(dedup, CompareOutcome::Declined);
        return TexSet::miss(key, binds);
    };
    let started = std::time::Instant::now();
    let plan = {
        let mut s = snaps.lock().unwrap_or_else(|e| e.into_inner());
        crate::perf::snaps_taken(crate::site!());
        s.set_compare_plan(stamps.map(), stamps.base(), key, tag, &binds)
    };
    let proven = plan.and_then(|mut plan| {
        let recordable = match compare_ranges(
            mem,
            base,
            &plan.ranges,
            plan.scene_stamp,
            plan.generation,
            stats,
            scratch,
            compare_scratch,
            range_dedup,
            dep_dedup,
        ) {
            CompareRanges::Equal(recordable) => recordable,
            CompareRanges::Changed(changed) => {
                record_equal_siblings(
                    snaps,
                    stats,
                    key,
                    tag,
                    &binds,
                    &mut plan,
                    compare_scratch,
                );
                return Some(Err(Arc::<[ChangedRange]>::from([changed])));
            }
            CompareRanges::Declined => {
                record_equal_siblings(
                    snaps,
                    stats,
                    key,
                    tag,
                    &binds,
                    &mut plan,
                    compare_scratch,
                );
                return None;
            }
        };
        let mut s = snaps.lock().unwrap_or_else(|e| e.into_inner());
        crate::perf::snaps_taken(crate::site!());
        s.set_compare_verify(key, tag, &binds, &mut plan, recordable)
            .map(|(list, recorded)| Ok((list, plan.drop_codes.clone(), recorded)))
    });
    StampStats::note_by(&stats.compare_us, started.elapsed().as_micros() as u64);
    match proven {
        Some(Ok((list, drop_codes, recorded))) => {
            StampStats::note(&stats.compare_hits);
            StampStats::note(if recorded {
                &stats.compare_recorded
            } else {
                &stats.compare_record_skipped
            });
            remember(dedup, CompareOutcome::Hit(list.clone(), drop_codes));
            TexSet::Hit(list)
        }
        Some(Err(changed)) => {
            StampStats::note(&stats.compare_declines);
            StampStats::note(&stats.compare_changed);
            remember(dedup, CompareOutcome::Changed(changed.clone()));
            TexSet::Miss(key, binds, changed)
        }
        None => {
            StampStats::note(&stats.compare_declines);
            remember(dedup, CompareOutcome::Declined);
            TexSet::miss(key, binds)
        }
    }
}

/// One compare over a plan's ranges.
enum CompareRanges {
    /// Every range equal; carries whether a stamp may be
    /// recorded for the bytes read.
    Equal(bool),
    /// Live bytes differ from the held buffer of this
    /// snapshot range: the verdict the apply rebuild takes
    /// instead of comparing the range a second time, with
    /// the prover's carried copy where it made one.
    Changed(ChangedRange),
    /// An unmapped range: no verdict either way.
    Declined,
}

/// Reused buffers for [`compare_ranges`]: the named runs of
/// every range, the arm spans they imply, and one range's
/// runs while the map names them. Kept across a job's sets
/// so the compare allocates none of them per set.
#[derive(Default)]
struct CompareScratch {
    /// Range indices no remembered verdict answered.
    fresh: Vec<usize>,
    /// Keys already placed in `fresh`, for O(1) duplicate skipping.
    fresh_keys: crate::fasthash::FxHashSet<(u32, usize, usize)>,
    /// `(range index, start, end)` per run to compare.
    runs: Vec<(usize, usize, usize)>,
    /// Absolute `(start, end)` spans to arm, merged.
    spans: Vec<(usize, usize)>,
    /// One range's dirty runs as the map names them.
    named: Vec<(usize, usize)>,
    /// Landing accounting over each fresh range, taken
    /// after its arm and before its compare.
    activity: Vec<StampActivity>,
    /// `(index, offset, len, completed)` per range
    /// answered from the stamp proof's clean verdict: the
    /// recording re-reads their accounting after the
    /// compare, as a fresh range's is re-read, so a landing
    /// completing over one while its siblings compared
    /// declines the recording instead of being recorded
    /// over.
    clean_skipped: Vec<(usize, usize, usize, u64)>,
    /// `(index, recordable)` per range an earlier set of
    /// the job proved equal, on the transfer terms the
    /// classification states.
    remembered_equal: Vec<(usize, bool)>,
    /// `(index, recordable)` per range this compare proved
    /// equal, remembered, clean-skipped and fresh alike:
    /// what a declined compare records instead of
    /// discarding beside its changed or unmapped sibling.
    equal_siblings: Vec<(usize, bool)>,
}

/// Remember the fresh ranges before `upto` in fresh order
/// as equal, each with its own recording terms: the
/// landing accounting over it quiescent and unchanged
/// across the compare that read it. The conjunction is
/// the whole plan's recording verdict too - a stamper
/// starting after this read stamps at or after the plan
/// stamp, on [`compare_ranges`]' terms, so re-reading
/// every range to re-decide the plan paid a bucket scan a
/// range for an answer already in hand. The equal ranges
/// also land in the scratch's sibling list with their
/// per-range verdicts - remembered and clean-skipped
/// beside the fresh - so a compare a changed or unmapped
/// sibling declines records exactly the ranges it proved,
/// each on its own terms, instead of discarding them.
#[allow(clippy::too_many_arguments)]
fn remember_equal(
    mem: &mut (dyn GuestMemory + '_),
    base: u32,
    ranges: &[super::snapshots::CompareRange],
    plan_stamp: u8,
    generation: u64,
    compare: &mut CompareScratch,
    dedup: &mut RangeDedup,
    upto: usize,
) -> bool {
    let mem_len = mem.len();
    let offset = |range: &super::snapshots::CompareRange| {
        range
            .addr
            .checked_sub(base)
            .map(|off| off as usize)
            .filter(|off| {
                off.checked_add(range.held.len())
                    .is_some_and(|end| end <= mem_len)
            })
    };
    let epoch = mem.dirty_epoch().is_some();
    let mut recordable = epoch;
    compare.equal_siblings.clear();
    compare
        .equal_siblings
        .extend_from_slice(&compare.remembered_equal);
    for &(_, sibling) in &compare.remembered_equal {
        recordable &= sibling;
    }
    for at in 0..upto {
        let index = compare.fresh[at];
        let range = &ranges[index];
        let before = compare.activity[at];
        let range_recordable = epoch
            && before.quiescent()
            && mem.stamp_activity_range(
                offset(range).expect("validated above"),
                range.held.len(),
            ) == before;
        recordable &= range_recordable;
        compare.equal_siblings.push((index, range_recordable));
        dedup.insert(
            (range.addr, range.held.as_ptr() as usize, range.held.len()),
            RangeVerdict::Equal {
                held: range.held.clone(),
                recordable: range_recordable,
                generation,
                stamp: plan_stamp,
            },
        );
    }
    // A clean-skipped range's recording terms are the
    // fresh ranges' own, read at the same point: no
    // landing in flight over it and none completed since
    // the proof's accounting read. The hit stands either
    // way; only the recording declines.
    for at in 0..compare.clean_skipped.len() {
        let (index, off, len, completed) = compare.clean_skipped[at];
        let activity = mem.stamp_activity_range(off, len);
        let range_recordable =
            epoch && activity.quiescent() && activity.completed == completed;
        recordable &= range_recordable;
        compare.equal_siblings.push((index, range_recordable));
    }
    recordable
}

/// The changed range's establishment copy, made here
/// beside the verdict for the build to establish from -
/// see [`CarriedBytes`] for the terms. `activity` is the
/// accounting captured after the range armed and before
/// it compared; a landing in flight there, a backing
/// with no epoch to account a writer with, or one that
/// lends no whole range to copy from carries nothing,
/// and the build copies live bytes as it always did.
fn carry_changed(
    mem: &mut (dyn GuestMemory + '_),
    base: u32,
    generation: u64,
    range: &super::snapshots::CompareRange,
    off: usize,
    activity: StampActivity,
    stats: &StampStats,
) -> Option<CarriedBytes> {
    if !activity.quiescent() || mem.dirty_epoch().is_none() {
        return None;
    }
    let bytes: Arc<[u8]> = Arc::from(mem.borrow(off, range.held.len())?);
    StampStats::note(&stats.compare_carried);
    StampStats::note_by(&stats.compare_carried_bytes, bytes.len() as u64);
    crate::perf::note_bytes(crate::perf::Phase::DrawTextures, bytes.len());
    // The identity hashes the build's insert would pay
    // over these buffers, paid here while the copy is
    // hot where the plan named them owed. Counted on
    // the same process-wide seam the insert counts on,
    // so the log's hashed volume stays the whole volume
    // whichever thread hashed it.
    let hash = range.carry_hash.then(|| {
        vitars_platform::gpu::note_texture_identity_hashed(bytes.len());
        snapshot_content_hash(&bytes)
    });
    let held_hash = range.carry_held_hash.then(|| {
        vitars_platform::gpu::note_texture_identity_hashed(range.held.len());
        snapshot_content_hash(&range.held)
    });
    Some(CarriedBytes {
        bytes,
        held: range.held.clone(),
        hash,
        held_hash,
        activity,
        base,
        generation,
    })
}

/// Live guest bytes against each held buffer, dirty runs
/// only where the plan's recorded stamp names them. A run
/// the map will not answer for compares whole instead.
///
/// Only the pages that could have been disarmed are
/// re-armed, merged into spans across the plan's ranges
/// before any of them is compared. A page clean under the
/// recorded stamp was never accessed since the range was
/// armed at its establishment - an access stamps its page
/// at or after that stamp and would read dirty - so it is
/// still armed, the same argument the stamp proof's clean
/// scan rests on, and re-arming it was a lock and a page
/// scan per range per compare for nothing. The dirty runs
/// are the pages an access may have disarmed, and they are
/// armed before they are read. A range no recorded stamp
/// names arms whole, as before: nothing there proves any
/// page armed. Arming one range only before its own
/// compare would leave the later ranges open while the
/// earlier ones compare, so every span arms first.
///
/// Naming the runs before arming them opens no hole the
/// recording could fall through. A store into a dirty page
/// before its arm lands in bytes the compare then reads. A
/// store into a clean page traps on the arm that was
/// already there and stamps at or after the plan stamp, so
/// the next proof reads it dirty whether it lands before,
/// during or after the compare; during is also the landing
/// accounting's to decline the recording on.
///
/// The landing accounting over each range is captured
/// after the arming and before the compare, and recording
/// requires it quiescent and unchanged after: a stamper
/// overlapping the compare loaded its epoch before the
/// arming and may stamp under the recorded stamp, exactly
/// the interleaving the stamp proof declines on. A stamper
/// starting after the final check loads an epoch at or
/// after the plan stamp - the advance that produced it is
/// ordered before the check, and the epoch only advances
/// within the generation - so its stamp reads dirty
/// against the recording. A backing that tracks no epoch
/// records nothing: its arming and accounting are the
/// trait defaults' claims, not a map's.
///
/// A range an earlier set of the job decided is not
/// named, armed or compared again - see [`RangeVerdict`]
/// for the terms its verdict transfers on, recording
/// included. A range this job's stamp proof proved clean
/// is not named again either, on the dep dedup's terms and
/// while no landing has completed over it since the
/// proof's accounting read: its dirty runs are none, its
/// bytes are the held buffer's, and a landing since the
/// proof names them fresh instead. The ranges counter and
/// the arm spans count only the ranges actually compared,
/// with the dedup counters beside them naming the repeats.
///
/// A changed or unmapped range declines the set, not the
/// ranges beside it it proved equal: those land in the
/// scratch's sibling list, each with its own recording
/// verdict, for the caller to record on the hit's terms.
/// The fresh ranges after a changed one are not compared
/// to earn that recording - the verdict is already the
/// ladder's, and comparing them would pay bytes no proof
/// asked for - and a remembered changed range likewise
/// decides the set without comparing its fresh siblings.
/// The changed range itself is copied whole beside its
/// verdict where [`carry_changed`]'s terms allow, so the
/// establishment the verdict owes the build is paid here,
/// beside the guest, instead of inside the flip settle;
/// the accounting capture above is the carry's token, and
/// a writer landing anywhere between it and the build
/// declines the carry back to the build's own copy.
fn compare_ranges(
    mem: &mut (dyn GuestMemory + '_),
    base: u32,
    ranges: &[super::snapshots::CompareRange],
    plan_stamp: u8,
    generation: u64,
    stats: &StampStats,
    scratch: &mut Vec<u8>,
    compare: &mut CompareScratch,
    dedup: &mut RangeDedup,
    dep_dedup: &StampDepDedup,
) -> CompareRanges {
    let _t = crate::perf::scope(crate::perf::Phase::DrawTextureCompare);
    let mem_len = mem.len();
    let offset = |range: &super::snapshots::CompareRange| {
        range
            .addr
            .checked_sub(base)
            .map(|off| off as usize)
            .filter(|off| {
                off.checked_add(range.held.len())
                    .is_some_and(|end| end <= mem_len)
            })
    };
    let key_of = |range: &super::snapshots::CompareRange| {
        (
            range.addr,
            range.held.as_ptr() as usize,
            range.held.len(),
        )
    };
    // Ranges an earlier set of this job already decided
    // take that verdict: the same address, the same held
    // buffer, the same deferred scene, exactly the terms a
    // repeat set takes its first outcome on. A changed or
    // declined verdict transfers whole. An equal verdict
    // transfers its recording only in its own generation
    // and at or under its plan stamp - a wrap or rebase
    // renumbers the map the equality was read against, so
    // that range compares fresh, and a newer plan stamp
    // could sit above a store that landed after the first
    // compare armed its range and stamped the epoch then
    // current, so the hit stands unrecorded and counted
    // skipped rather than recording over that store. A
    // range repeated inside one plan is its own first
    // verdict, decided by the fresh compare below.
    compare.fresh.clear();
    compare.fresh_keys.clear();
    compare.clean_skipped.clear();
    compare.remembered_equal.clear();
    compare.equal_siblings.clear();
    let mut remembered_changed: Option<ChangedRange> = None;
    for (index, range) in ranges.iter().enumerate() {
        let key = key_of(range);
        if compare.fresh_keys.contains(&key) {
            StampStats::note(&stats.compare_range_dedup);
            continue;
        }
        // A range the stamp proof proved clean this job:
        // naming its runs would rescan every page to learn
        // there are none. The verdict transfers only while
        // the landing accounting stands at the proof's own
        // completed count with nothing in flight - a writer
        // landing between the passes, or still landing,
        // names its runs fresh below.
        if let Some(recorded) = range.recorded
            && let Some(off) = offset(range)
            && let Some(completed) = dep_dedup.proven_clean_completed(
                base,
                range.addr,
                range.held.len(),
                &range.held,
                recorded,
                generation,
            )
        {
            let activity = mem.stamp_activity_range(off, range.held.len());
            if activity.quiescent() && activity.completed == completed {
                StampStats::note(&stats.compare_clean_dedup);
                compare
                    .clean_skipped
                    .push((index, off, range.held.len(), completed));
                continue;
            }
        }
        match dedup.get(&key) {
            Some(RangeVerdict::Equal {
                held,
                recordable,
                generation: proven,
                stamp,
            }) if *proven == generation && Arc::ptr_eq(held, &range.held) => {
                StampStats::note(&stats.compare_range_dedup);
                let sibling = *recordable && plan_stamp <= *stamp;
                compare.remembered_equal.push((index, sibling));
            }
            Some(RangeVerdict::Changed { held, carry })
                if Arc::ptr_eq(held, &range.held) =>
            {
                StampStats::note(&stats.compare_range_dedup);
                remembered_changed.get_or_insert_with(|| ChangedRange {
                    range: (range.addr, range.held.len()),
                    carry: carry.clone(),
                });
            }
            Some(RangeVerdict::Declined) => {
                StampStats::note(&stats.compare_range_dedup);
                remember_equal(
                    mem,
                    base,
                    ranges,
                    plan_stamp,
                    generation,
                    compare,
                    dedup,
                    0,
                );
                return CompareRanges::Declined;
            }
            _ => {
                compare.fresh_keys.insert(key);
                compare.fresh.push(index);
            }
        }
    }
    // Validate every fresh range before arming any: an
    // unmapped range declines the compare whole, and
    // arming a prefix of a declined plan would still be
    // safe but is work no proof asked for. A remembered
    // changed range then decides the set without arming
    // or comparing the fresh ranges beside it, on the
    // same terms.
    for &index in &compare.fresh {
        if offset(&ranges[index]).is_none() {
            dedup.insert(key_of(&ranges[index]), RangeVerdict::Declined);
            remember_equal(
                mem,
                base,
                ranges,
                plan_stamp,
                generation,
                compare,
                dedup,
                0,
            );
            return CompareRanges::Declined;
        }
    }
    if let Some(changed) = remembered_changed {
        remember_equal(
            mem,
            base,
            ranges,
            plan_stamp,
            generation,
            compare,
            dedup,
            0,
        );
        return CompareRanges::Changed(changed);
    }
    compare.runs.clear();
    compare.spans.clear();
    for &index in &compare.fresh {
        let range = &ranges[index];
        let off = offset(range).expect("validated above");
        compare.named.clear();
        let named = range.recorded.is_some_and(|epoch| {
            mem.dirty_runs_since(off, range.held.len(), epoch, &mut compare.named)
                .is_some()
                && compare
                    .named
                    .iter()
                    .all(|&(start, end)| start < end && end <= range.held.len())
        });
        if named {
            for &(start, end) in &compare.named {
                compare.runs.push((index, start, end));
                compare.spans.push((off + start, off + end));
            }
        } else {
            compare.runs.push((index, 0, range.held.len()));
            if !range.held.is_empty() {
                compare.spans.push((off, off + range.held.len()));
            }
        }
    }
    // One arm per merged span: overlapping and adjacent
    // ranges of one set - a palette inside its texture's
    // pages, two deps sharing a page - arm once between
    // them, not once each under the transition lock.
    compare.spans.sort_unstable();
    let mut arm_spans = 0u64;
    let mut arm_pages = 0u64;
    let mut merged: Option<(usize, usize)> = None;
    for &(start, end) in &compare.spans {
        match merged {
            Some((span_start, span_end))
                if (start >> DIRTY_SHIFT) <= ((span_end - 1) >> DIRTY_SHIFT) =>
            {
                merged = Some((span_start, span_end.max(end)));
            }
            Some((span_start, span_end)) => {
                mem.protect_range(span_start, span_end - span_start);
                arm_spans += 1;
                arm_pages +=
                    (((span_end - 1) >> DIRTY_SHIFT) - (span_start >> DIRTY_SHIFT) + 1) as u64;
                merged = Some((start, end));
            }
            None => merged = Some((start, end)),
        }
    }
    if let Some((span_start, span_end)) = merged {
        mem.protect_range(span_start, span_end - span_start);
        arm_spans += 1;
        arm_pages += (((span_end - 1) >> DIRTY_SHIFT) - (span_start >> DIRTY_SHIFT) + 1) as u64;
    }
    StampStats::note_by(&stats.compare_ranges, compare.fresh.len() as u64);
    StampStats::note_by(&stats.compare_arm_spans, arm_spans);
    StampStats::note_by(&stats.compare_arm_pages, arm_pages);
    compare.activity.clear();
    for &index in &compare.fresh {
        let range = &ranges[index];
        compare.activity.push(
            mem.stamp_activity_range(offset(range).expect("validated above"), range.held.len()),
        );
    }
    for &(index, start, end) in &compare.runs {
        let range = &ranges[index];
        let off = offset(range).expect("validated above");
        let mut at = start;
        while at < end {
            let n = (end - at).min(COMPARE_CHUNK_BYTES);
            StampStats::note_by(&stats.compare_bytes, n as u64);
            crate::perf::note_bytes(crate::perf::Phase::DrawTextureCompare, n);
            let held = &range.held[at..at + n];
            let equal = match mem.borrow(off + at, n) {
                Some(live) => live == held,
                None => {
                    // Grow once and keep the length: resizing
                    // to each chunk zero-filled the bytes the
                    // read then overwrote, a pass a chunk
                    // wherever chunk sizes alternated.
                    if scratch.len() < n {
                        scratch.resize(n, 0);
                    }
                    mem.read(off + at, &mut scratch[..n]);
                    scratch[..n] == *held
                }
            };
            if !equal {
                let upto = compare
                    .fresh
                    .iter()
                    .position(|&at| at == index)
                    .expect("a compared range is fresh");
                let activity = compare.activity[upto];
                remember_equal(
                    mem,
                    base,
                    ranges,
                    plan_stamp,
                    generation,
                    compare,
                    dedup,
                    upto,
                );
                let changed = ChangedRange {
                    range: (range.addr, range.held.len()),
                    carry: carry_changed(mem, base, generation, range, off, activity, stats),
                };
                dedup.insert(
                    key_of(range),
                    RangeVerdict::Changed {
                        held: range.held.clone(),
                        carry: changed.carry.clone(),
                    },
                );
                return CompareRanges::Changed(changed);
            }
            at += n;
        }
    }
    let fresh = compare.fresh.len();
    let recordable = remember_equal(
        mem,
        base,
        ranges,
        plan_stamp,
        generation,
        compare,
        dedup,
        fresh,
    );
    CompareRanges::Equal(recordable)
}

/// One set from stamps alone, with the activity decline
/// retried boundedly: a stamp landing overlapping the scan
/// declines the proof, but the landing is brief and the next
/// scan usually answers - where declining straight to a miss
/// would hand the guest ladder a compare of the whole set for
/// a writer that was gone microseconds later. Every other
/// decline is a miss at once. Counted either way.
fn stamp_validate(
    snaps: &mut TextureSnapshots,
    dedup: &mut StampDepDedup,
    stamps: &StampHandle,
    stats: &StampStats,
    key: u64,
    tag: u64,
    binds: &[TextureBinding],
) -> Option<(Arc<[crate::capture::BoundTexture]>, Arc<[u8]>)> {
    for attempt in 1..=STAMP_MAX_ATTEMPTS {
        match snaps.set_validated_stamp_outcome(
            Some(&mut *dedup),
            stamps.map(),
            stamps.base(),
            key,
            tag,
            binds,
        ) {
            StampSetOutcome::Hit(list, drop_codes) => {
                StampStats::note(&stats.hits);
                return Some((list, drop_codes));
            }
            StampSetOutcome::Miss(reason) => {
                StampStats::note(&stats.misses);
                stats.note_decline(reason);
                return None;
            }
            StampSetOutcome::Activity => {
                StampStats::note(&stats.activity_declines);
                if attempt < STAMP_MAX_ATTEMPTS {
                    StampStats::note(&stats.retries);
                }
            }
        }
    }
    StampStats::note(&stats.misses);
    None
}

/// [`compute_geometry_job`] in chunks of draws, releasing the
/// snapshot lock between them, on the same terms as
/// [`compute_resolve_job_chunked`] minus its texture span and
/// epoch handling: a geometry slice needs neither. Declines
/// whole before any chunk when a scene still carries deferred
/// texture descriptions.
pub(super) fn compute_geometry_job_chunked(
    job: &mut ResolveJob,
    snaps: &std::sync::Mutex<TextureSnapshots>,
    ctx: &GuestCtx,
    chunk: usize,
) -> bool {
    if job
        .scenes
        .iter()
        .any(|rs| rs.geo.iter().any(|g| g.tex.is_some()))
    {
        job.failed = true;
        return false;
    }
    // The inner compute mutates window bytes in place;
    // keep every scene's original Arcs so a panic restore
    // hands the apply recompute the windows as taken, not
    // a torn partial read it would skip re-reading - in
    // earlier scenes of the job as much as the panicking
    // one.
    let windows_orig: Vec<_> = job.scenes.iter().map(|rs| rs.windows.clone()).collect();
    for rs in job.scenes.iter_mut() {
        let n = rs.geo.len();
        let mut geo = std::mem::take(&mut rs.geo);
        let mut windows = std::mem::take(&mut rs.windows);
        let (mut geo_back, mut win_back) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut out = Vec::with_capacity(n);
        while !geo.is_empty() {
            let k = geo.len().min(chunk.max(1));
            let g: Vec<DeferredGeometry> = geo.drain(..k).collect();
            let w: Vec<_> = windows.drain(..k).collect();
            let mut part = ResolveJob {
                frame: job.frame,
                failed: false,
                scenes: vec![ResolveScene {
                    id: rs.id,
                    continues: false,
                    geo: g,
                    windows: w,
                    out: Vec::new(),
                    tex_out: Vec::new(),
                }],
            };
            let computed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut s = snaps.lock().unwrap_or_else(|e| e.into_inner());
                crate::perf::snaps_taken(crate::site!());
                compute_geometry_job_inner(&mut s, ctx, &mut part);
            }));
            if computed.is_err() {
                // Restore every description before posting
                // failed: the apply recompute reads them, and a
                // chunk taken out of the scene and dropped here
                // would recompute nothing.
                let sc = part.scenes.pop().expect("one scene in, one out");
                geo_back.extend(sc.geo);
                geo_back.extend(geo);
                rs.geo = geo_back;
                rs.out.clear();
                job.failed = true;
                for (done, windows) in job.scenes.iter_mut().zip(windows_orig) {
                    done.windows = windows;
                }
                return false;
            }
            let sc = part.scenes.pop().expect("one scene in, one out");
            out.extend(sc.out);
            geo_back.extend(sc.geo);
            win_back.extend(sc.windows);
        }
        rs.geo = geo_back;
        rs.windows = win_back;
        rs.out = out;
    }
    true
}

/// Compute a taken flip job's GEOMETRY ONLY over guest memory
/// `mem` (region base `base`) and post it - the worker form of
/// [`compute_geometry_job`], for a lent view beside a recording
/// guest. A decline or a panic posts the job `failed`, and the
/// apply step recomputes it inline; nothing is applied from a
/// partial read. Takes no host lock, only the snapshot
/// cache's, in chunks. Attaches nothing: no queue routes here
/// and no flag names it yet.
pub fn compute_geometry_flip_resolve_job(j: FlipResolveJob, mem: &mut dyn GuestMemory, base: u32) {
    let mut regs = [0u32; REG_COUNT];
    let mut vfp = [0u32; VFP_ARG_COUNT];
    let ctx = GuestCtx::new(&mut regs, &mut vfp, mem, base);
    let FlipResolveJob { mut job, post, snaps } = j;
    let windows_orig: Vec<_> = job.scenes.iter().map(|rs| rs.windows.clone()).collect();
    let computed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _all = crate::perf::scope(crate::perf::Phase::DrawTotal);
        match resolve_chunk() {
            0 => {
                let mut s = snaps.lock().unwrap_or_else(|e| e.into_inner());
                crate::perf::snaps_taken(crate::site!());
                compute_geometry_job(&mut s, &ctx, &mut job)
            }
            chunk => compute_geometry_job_chunked(&mut job, &snaps, &ctx, chunk),
        }
    }));
    match computed {
        Ok(true) => {}
        Ok(false) => {
            if job
                .scenes
                .iter()
                .any(|rs| rs.geo.iter().any(|g| g.tex.is_some()))
            {
                SettleStats::note(&post.settle_stats.geometry_declines, 1);
            } else {
                tracing::warn!(
                    target: "vitars::gxm",
                    frame = job.frame,
                    "geometry compute panicked; posting the job failed for the guest settle"
                );
            }
        }
        Err(_) => {
            tracing::warn!(
                target: "vitars::gxm",
                frame = job.frame,
                "geometry compute panicked; posting the job failed for the guest settle"
            );
            job.failed = true;
            for (rs, windows) in job.scenes.iter_mut().zip(windows_orig) {
                rs.out.clear();
                rs.windows = windows;
            }
        }
    }
    let mut slot = post.slot.lock().unwrap_or_else(|e| e.into_inner());
    slot.done.push(job);
    slot.in_flight -= 1;
    post.cv.notify_all();
}

/// Read every draw of `job`: its index bytes, the vertex rows they reach, and any uniform
/// window the draw-time snapshot says had not been written yet. `job.scenes[..].out` is filled
/// in draw order.
///
/// READ AT THE GUEST'S GPU WAIT OR ITS FLIP, NOT AT `sceGxmEndScene`.
///
/// EndScene was the deferral point until a baseball title's crowd refuted it. Its crowd
/// sections are 141-sprite vertex buffers a KINEMATICS JOB THREAD fills while the render
/// thread records and ends the scene: at EndScene the first quad was written and the
/// rest still held the arena's previous user - offsets of 100-300 units and one of
/// 2.6e33 - so three of the sections covered the whole frame with a tiled atlas and cost
/// the GPU 11 ms a frame. The title's own contract is that the bytes are in place by the
/// time the GPU consumes them, and the latest point that is knowable here is the
/// guest's own wait for that GPU work (`sceGxmFinish` / a notification wait) or its
/// flip. Every scene ended since the last of those is read now.
pub(super) fn compute_resolve_job(snaps: &mut TextureSnapshots, ctx: &GuestCtx, job: &mut ResolveJob) {
    let _job = crate::perf::scope(crate::perf::Phase::ResolveJob);
    let _owner = vitars_platform::heap::owner_scope(vitars_platform::heap::Owner::Resolve);
    // THE TEXTURES FIRST, OVER LIVE MEMORY - see [`DeferredTextures`]. Before the geometry,
    // because the geometry below arms its epoch and then copies the dirty map into the overlay:
    // a texture proven through that COPY after a later epoch was armed could restamp bytes the
    // copy is too old to call dirty. Proven here, each scene re-arms the verifier as the draw-
    // time path did at `begin_scene`, and the geometry then uses the epoch the last of them
    // armed - taken before its copy, as it requires.
    for rs in job.scenes.iter_mut() {
        if rs.geo.iter().all(|g| g.tex.is_none()) {
            continue;
        }
        if !rs.continues {
            snaps.begin_scene();
        }
        let _t = crate::perf::scope(crate::perf::Phase::DrawTextureBind);
        let (mut prev, mut prev_vert, mut raw) = (None, None, Vec::new());
        rs.tex_out = prove_scene_draws(
            snaps,
            rs.geo.iter().map(|g| g.tex.as_deref()),
            &mut prev,
            &mut prev_vert,
            &mut raw,
            &mut |snaps, key, tag, binds| snaps.set_validated(ctx, key, tag, binds),
        );
    }
    // Tex already proven above; descriptions still present
    // are this path's own, so no decline is possible here.
    compute_geometry_job_inner(snaps, ctx, job);
}

/// The geometry/windows half of [`compute_resolve_job`], split
/// out so a worker beside a recording guest can compute it:
/// the caches it reads (indices, vertices, windows, gather and
/// instanced memos) take no once-a-scene shortcut and never
/// touch `checked_this_scene`, `scene_seq` or an entry's
/// `valid_scene` - those marks are the texture half's, and
/// `begin_scene` is never called here. Its one shared scene
/// state is the armed stamp, taken lazily exactly as the stamp
/// prover takes it beside the live scene, and every stamp it
/// records is landing-guarded, so a guest store overlapping a
/// read declines the record instead of recording stale-clean.
///
/// Declines whole - job untouched, `failed` set, counted -
/// when any scene still carries deferred texture descriptions
/// (stamp backpressure or a stop left them in place): proving
/// those is the texture half's terms, not this one's, and the
/// apply step recomputes a declined job inline. Attaches
/// nothing by itself; no default moves.
pub(super) fn compute_geometry_job(
    snaps: &mut TextureSnapshots,
    ctx: &GuestCtx,
    job: &mut ResolveJob,
) -> bool {
    if job
        .scenes
        .iter()
        .any(|rs| rs.geo.iter().any(|g| g.tex.is_some()))
    {
        job.failed = true;
        return false;
    }
    compute_geometry_job_inner(snaps, ctx, job);
    true
}

fn compute_geometry_job_inner(snaps: &mut TextureSnapshots, ctx: &GuestCtx, job: &mut ResolveJob) {
    // TWO CROSSINGS FOR THE WHOLE RESOLVE, NOT ONE PER RANGE. See `PrefetchedMemory`.
    // Stage 1: every draw's index bytes and uniform windows (addresses known now), plus
    // the dirty map. Stage 2, after the index scans: the vertex rows each draw covers.
    // Instanced draws keep their own path (their expansion reads through the base).
    //
    // AND ONLY THE RANGES THAT ARE GOING TO BE READ. The snapshot caches below
    // (indices, single-stream vertices, windows, the gather memo) answer from the dirty
    // map without a read for anything the guest has not stored into since - most of a
    // steady frame. The first cut of this table fetched every range regardless, and the
    // DESKTOP, where a crossing was already cheap, paid for it: a baseball title's cpu p10 10.7 -> 12.1
    // ms, a football title's 16.2 -> 19.2, every byte of a hit copied into the overlay and then never
    // looked at. So the stamp copy is taken FIRST, each candidate is probed against its
    // cache exactly as the read below will probe it, and a hit stays out of the table.
    // The probe is the same test the read makes, on the same copy of the map, so a range
    // left out is a range whose read never reaches guest memory.
    //
    // The scene stamp is armed before the copy (the reads below would arm it anyway):
    // a wrapped epoch clears every stamp, and then every probe misses, honestly.
    snaps.arm_scene_stamp(ctx);
    let mut overlay = PrefetchedMemory::new(&*ctx.mem, &[]);
    let (mut fetched, mut skipped) = (0usize, 0usize);
    // Over direct (in-process) memory the two probe stages buy nothing:
    // `extend` fetches no bytes there, so the probes, range tables and
    // stage 2's index pre-read are pure repetition of the final loop,
    // which re-derives every verdict on the same frozen guest. The empty
    // overlay wrapper stays, so the final loop keeps its read-only guard.
    let prefetch = !ctx.mem.direct();
    if prefetch {
        let _s1 = crate::perf::scope(crate::perf::Phase::ResolveStage1);
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let pctx = GuestCtx::new(&mut regs, &mut vfp, &mut overlay, ctx.base);
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for rs in &job.scenes {
            for ((mw, fw), g) in rs.windows.iter().zip(rs.geo.iter()) {
                if g.index_wrap == 0 && g.index_len > 0 {
                    if snaps.indices_cached(&pctx, g.index_addr, g.index_len, g.index_elem) {
                        skipped += 1;
                    } else if let Some(o) = pctx.offset(g.index_addr) {
                        ranges.push((o, g.index_len));
                    }
                }
                for (addr, bytes) in mw.iter().chain(fw.iter()) {
                    // A window on a raw target this frame rendered was read at the draw, all
                    // but the bytes the GPU fills - see `get_or_read_covered_window`. Its
                    // re-read below touches only its uncovered bytes, so nothing is fetched.
                    if snaps.is_covered_window(bytes) {
                        skipped += 1;
                        continue;
                    }
                    // A DEFERRED window's bytes are the shared all-zero placeholder, which
                    // is blank by construction: re-read it without scanning ~a thousand
                    // placeholders a frame to rediscover that. MEASURED in the browser on a
                    // football title: this loop was half of `resolve_deferred_geometry`,
                    // itself 6.6% of the busy worker.
                    let wants = if snaps.is_window_placeholder(bytes) {
                        note_placeholder_window();
                        true
                    } else {
                        window_wants_reread(bytes)
                    };
                    if wants {
                        if snaps.window_cached(&pctx, *addr, bytes.len()) {
                            skipped += 1;
                        } else if let Some(o) = pctx.offset(*addr) {
                            ranges.push((o, bytes.len()));
                        }
                    }
                }
            }
        }
        fetched += ranges.len();
        overlay.extend(&ranges);
    }
    // Stage 2 needs each draw's row range, which is what the index scan yields; the scan
    // itself reads through the overlay (stage 1 holds the bytes) and lands in the
    // indices cache, so the loop below finds it there. The rows are probed the same way:
    // a single-stream snapshot or a gather memo the map proves current is not fetched.
    if prefetch {
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let pctx = GuestCtx::new(&mut regs, &mut vfp, &mut overlay, ctx.base);
        let mut rows: Vec<(usize, usize)> = Vec::new();
        let mut key = GatherKey::default();
        for rs in &job.scenes {
            for g in rs.geo.iter() {
                if g.index_wrap != 0 || g.stride == 0 {
                    continue;
                }
                let idx = snaps.get_or_read_indices(&pctx, g.index_addr, g.index_len, g.index_elem);
                if idx.vertex_count == 0 {
                    continue;
                }
                if g.single_stream {
                    let addr =
                        g.bound_streams[0].wrapping_add(idx.first_vertex.wrapping_mul(g.stride));
                    let len = idx.vertex_count as usize * g.stride as usize;
                    if snaps.vertices_cached(&pctx, addr, len) {
                        skipped += 1;
                    } else if let Some(o) = pctx.offset(addr) {
                        rows.push((o, len));
                    }
                    continue;
                }
                // The multi-stream paths: the memo key is built exactly as
                // `read_draw_vertices` builds it, so the probe answers for the read.
                let (first_row, last_row) = match idx.gather.as_ref() {
                    Some(gather) => (gather[0], gather[gather.len() - 1]),
                    None => (idx.first_vertex, idx.first_vertex + idx.vertex_count - 1),
                };
                TextureSnapshots::gather_spans_into(
                    &mut key.spans,
                    &g.layout,
                    &g.streams,
                    &g.bound_streams,
                    &g.base,
                    (first_row, last_row),
                );
                key.stride = g.stride;
                key.layout = g.layout.key;
                key.gather = idx
                    .gather
                    .as_ref()
                    .map_or((0, 0), |ga| (ga.as_ptr() as usize, ga.len()));
                if snaps.gather_memo_cached(&pctx, &key) {
                    skipped += 1;
                    continue;
                }
                for (si, st) in g.streams.iter().enumerate() {
                    let Some(&b) = g.bound_streams.get(si) else {
                        continue;
                    };
                    if b == 0 || st.stride == 0 || st.per_instance {
                        continue;
                    }
                    match idx.gather.as_ref() {
                        // A compacted draw reads its rows in RUNS - the same runs
                        // `gather_rows_into_scratch` reads, so each run is one table entry
                        // and the pool between runs is not fetched.
                        Some(gather) => {
                            let step = st.stride as usize;
                            let mut k = 0usize;
                            while k < gather.len() {
                                let mut end = k;
                                while end + 1 < gather.len()
                                    && (gather[end + 1] - gather[end]) as usize * step
                                        <= GATHER_RUN_GAP_BYTES
                                {
                                    end += 1;
                                }
                                if let Some(o) =
                                    pctx.offset(b.wrapping_add(gather[k].wrapping_mul(st.stride)))
                                {
                                    rows.push((
                                        o,
                                        (gather[end] - gather[k]) as usize * step + step,
                                    ));
                                }
                                k = end + 1;
                            }
                        }
                        None => {
                            if let Some(o) = pctx
                                .offset(b.wrapping_add(idx.first_vertex.wrapping_mul(st.stride)))
                            {
                                rows.push((o, idx.vertex_count as usize * st.stride as usize));
                            }
                        }
                    }
                }
            }
        }
        fetched += rows.len();
        overlay.extend(&rows);
    }
    crate::perf::note_prefetch(fetched, skipped);
    let mut regs = [0u32; REG_COUNT];
    let mut vfp = [0u32; VFP_ARG_COUNT];
    let pctx = GuestCtx::new(&mut regs, &mut vfp, &mut overlay, ctx.base);
    let ctx = &pctx;
    // `VITARS_DUMP_DRAW_GXP=<frame>` also names the frame's GEOMETRY VOLUME per draw,
    // here where the bytes are actually read: on one title the guest CPU read and
    // interleaved 33-97 MB of vertices a frame and nothing said which draws they were.
    let frame = job.frame;
    let dump_volume = VitaState::dump_draw_frame_matches(frame);
    for rs in job.scenes.iter_mut() {
        let mut out = Vec::with_capacity(rs.geo.len());
        for (i, ((mw, fw), g)) in rs.windows.iter_mut().zip(rs.geo.iter()).enumerate() {
            // An instanced draw is expanded here, one row per (instance, vertex), and then
            // needs nothing below but its uniform windows. See `read_instanced_draw`.
            if let Some((idx, vertices)) = snaps.read_instanced_draw(
                ctx,
                g.index_addr,
                g.index_len,
                g.index_elem,
                g.index_wrap,
                &g.streams,
                &g.bound_streams,
                &g.layout,
                g.stride,
            ) {
                out.push((idx.bytes, vertices));
                let _w = crate::perf::scope(crate::perf::Phase::ResolveWindows);
                for (addr, bytes) in mw.iter_mut().chain(fw.iter_mut()) {
                    if let Some(b) = snaps.reread_covered_window(ctx, bytes) {
                        *bytes = b;
                        continue;
                    }
                    // ONLY WHERE THE DRAW-TIME BYTES SAY NOTHING WAS WRITTEN YET - the same
                    // rule, and the same reason, as the non-instanced site below.
                    if snaps.is_window_placeholder(bytes) || window_wants_reread(bytes) {
                        *bytes = snaps.get_or_read_window(ctx, *addr, bytes.len());
                    }
                }
                continue;
            }
            let idx = snaps.get_or_read_indices(ctx, g.index_addr, g.index_len, g.index_elem);
            if dump_volume {
                let bytes = idx.vertex_count as usize * g.stride as usize;
                if bytes >= 64 * 1024 {
                    let streams: Vec<String> = g
                        .streams
                        .iter()
                        .enumerate()
                        .map(|(k, st)| {
                            format!(
                                "{:#x}/{}",
                                g.bound_streams.get(k).copied().unwrap_or(0),
                                st.stride
                            )
                        })
                        .collect();
                    tracing::info!(target: "vitars::status", "GEOM frame={frame} seq={i} verts={} first={} compacted={} stride={} bytes={bytes} idx={:#x}/{} single={} streams=[{}]", idx.vertex_count, idx.first_vertex, idx.gather.is_some(), g.stride, g.index_addr, g.index_len, g.single_stream, streams.join(" "));
                }
            }
            let vertices = crate::perf::time(crate::perf::Phase::DrawVertices, || {
                snaps.read_draw_vertices(
                    ctx,
                    &idx,
                    g.single_stream,
                    &g.streams,
                    &g.bound_streams,
                    &g.base,
                    &g.layout,
                    g.stride,
                )
            });
            out.push((idx.bytes.clone(), vertices));
            // A UNIFORM BUFFER IS FILLED AFTER THE DRAW TOO, by the same contract that
            // defers the vertex bytes: the GPU reads it at submission, so a title may compute it
            // between `sceGxmDraw` and `sceGxmEndScene`. MEASURED on a baseball title's crowd:
            // every skinned crowd member draws with a 3,776-byte skinning window that reads as
            // ALL ZEROES at the draw call - a job thread fills the matrices afterwards (one frame
            // later the same address held rotations and a 1.7 m translation). Zero matrices
            // collapse every vertex to the origin, so 39 of the 41 crowd-atlas draws rasterised
            // nothing, the stands were empty, and the atlas the crowd sprites sample was never
            // painted. The old note that "uniform banks do not change" was measured on ONE
            // title; this one does. The re-read is the dirty-stamped window snapshot, so a
            // window the guest did not touch since the draw costs a stamp compare and hands back
            // the same `Arc`. The SA banks stay draw-time reads: a default uniform buffer is a
            // per-draw reservation the guest writes before the draw that names it.
            //
            // BUT ONLY WHERE THE DRAW-TIME SNAPSHOT SAYS NOTHING HAD BEEN WRITTEN YET.
            //
            // "Filled after the draw" and "rewritten between draws" are the two halves of one
            // fact - that a uniform buffer's contents are not pinned to the draw that names it -
            // and they want OPPOSITE bytes. Re-reading unconditionally serves the first and
            // breaks the second: a scene that names the same buffer from many draws and rewrites
            // it in between gets the LAST version on every one of them.
            //
            // MEASURED on the golf title's tree-impostor bake, which is that second case at
            // scale: 202 offscreen scenes in one frame through one 136-byte window, every draw
            // handed an ambient of `(1.0, 0.0, 1.0)`. Green exactly zero on every impostor -
            // the grass and reed billboards baked SOLID MAGENTA from an olive-green texture,
            // and the leafier ones washed magenta under their diffuse term. Taking the
            // draw-time bytes instead, the same atlas reads green-over-red on 88% of its
            // texels, which is what its source says.
            //
            // The test is the one the writeback already uses for "nothing has written here":
            // ONE REPEATED 4-BYTE WORD over the whole window, which is what a zero fill and an
            // allocator poison fill both are, and which no computed uniform block is. The
            // crowd's skinning window is 3,776 bytes of zeroes at its draw and so still takes
            // the re-read; golf's ambient block holds real floats and so keeps its own.
            let _w = crate::perf::scope(crate::perf::Phase::ResolveWindows);
            for (addr, bytes) in mw.iter_mut().chain(fw.iter_mut()) {
                // A covered window re-reads only its blank uncovered bytes - see
                // `reread_covered_window`.
                if let Some(b) = snaps.reread_covered_window(ctx, bytes) {
                    *bytes = b;
                    continue;
                }
                // A placeholder is blank by construction - no scan to rediscover it.
                if snaps.is_window_placeholder(bytes) || window_wants_reread(bytes) {
                    *bytes = snaps.get_or_read_window(ctx, *addr, bytes.len());
                }
            }
        }
        rs.out = out;
    }
}

/// Everything [`VitaState::resolve_deferred_geometry`] needs to read one draw's vertices and
/// indices - the sticky GXM state a draw sees, snapshotted at the DRAW so a later draw's
/// bindings cannot be read in its place.
///
/// Only the DESCRIPTION is taken at the draw call; the bytes are read at `sceGxmEndScene`.
/// See [`defer_geometry`] for why.
pub(super) struct DeferredGeometry {
    pub(super) index_addr: u32,
    pub(super) index_len: usize,
    pub(super) index_elem: usize,
    /// `sceGxmDrawInstanced`'s wrap: the instance index steps every this many indices. 0
    /// for a plain draw. See `TextureSnapshots::read_instanced_draw`.
    pub(super) index_wrap: u32,
    pub(super) streams: std::sync::Arc<[VertexStreamInfo]>,
    pub(super) bound_streams: [u32; crate::vita::gxmctx::MAX_VERTEX_STREAMS],
    pub(super) base: std::sync::Arc<[u32]>,
    /// How this draw's streams scatter into the packed row - see [`RowLayout`]. Carried with
    /// the rest of the layout because the read happens at the guest's GPU wait, by which time
    /// the bound vertex program may be another one entirely.
    pub(super) layout: RowLayout,
    pub(super) stride: u32,
    pub(super) single_stream: bool,
    /// The draw's texture lists, when they are proven by the resolver rather than at the
    /// draw - see [`DeferredTextures`].
    pub(super) tex: Option<Box<DeferredTextures>>,
}

/// A DRAW'S TEXTURE BINDINGS, PROVEN WHERE ITS GEOMETRY IS READ.
///
/// Under the resolver worker with `VITARS_SMP_DEFER_TEXTURES` (see [`defer_textures`]),
/// `sceGxmDraw` no longer decodes, folds and re-proves the draw's texture set: that was about
/// half of what the draw cost the guest's render thread (`draw: decode texture bindings` 0.95
/// ms/f of ~2.0 on the desktop, x4 on the phone) and it sits on the title's serial main ->
/// render chain. The draw keeps only what the set is a function of - the sampler block's bytes
/// (or "the same bytes as the previous draw of this scene"), the fragment program, its declared
/// units and albedo unit, and the vertex-stage bindings - and [`compute_resolve_job`] proves the
/// set through the same cache, scene by scene, when it reads the geometry. A set the cache
/// cannot answer is built at apply time under the host lock ([`VitaState::apply_resolve_job`]),
/// because building one needs the host's recorded texture formats.
///
/// The pixels are therefore read at the flip rather than at the draw - the contract the
/// geometry already relies on: the GPU reads a texture when it executes the scene, and every
/// sync point that could make a rewrite safe resolves everything first.
pub(super) struct DeferredTextures {
    /// The fragment sampler block at the draw, or `None` for "byte-identical to the previous
    /// draw of the same scene, same fragment program".
    pub(super) span: Option<Box<[u8]>>,
    pub(super) fheader: u32,
    /// The program's declared sampler units ([`ProgramReflection::sampler_units`]).
    pub(super) want: u32,
    pub(super) albedo: Option<u32>,
    /// The vertex-stage bindings and the generation they were bound at, when any are bound.
    pub(super) vert: Option<(u64, Arc<[TextureBinding]>)>,
}

/// What [`compute_resolve_job`] made of a [`DeferredTextures`]: the proven list, or the
/// bindings and set key the apply step builds it from.
#[derive(Clone)]
pub(super) enum TexSet {
    Hit(Arc<[crate::capture::BoundTexture]>),
    /// Key, bindings, and the snapshot ranges the prover's
    /// compare proved changed, each with its carried
    /// establishment where the prover copied one - empty
    /// where no compare decided, so the guest ladder still
    /// decides those.
    Miss(u64, Arc<[TextureBinding]>, Arc<[ChangedRange]>),
}

impl TexSet {
    /// A miss no compare decided.
    pub(super) fn miss(key: u64, binds: Arc<[TextureBinding]>) -> Self {
        TexSet::Miss(key, binds, Arc::from([]))
    }
}

/// One draw's resolved textures - see [`DeferredTextures`].
pub(super) struct ResolvedTextures {
    pub(super) frag: TexSet,
    pub(super) vert: Option<TexSet>,
    pub(super) fheader: u32,
    pub(super) albedo: Option<u32>,
}

/// The set-cache key of a binding list: `first` (the fragment program header, or
/// [`VERTEX_STAGE_TAG`]) then each binding's unit, descriptor address and control words.
/// The same fold `draw_textures_now` makes, so both forms share one cache.
pub(super) fn fold_set_key(first: u64, binds: &[TextureBinding]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(first);
    for b in binds {
        mix(b.unit as u64);
        mix(b.addr as u64);
        for w in b.words {
            mix(w as u64);
        }
    }
    h
}

/// Prove each draw's texture set off the draw - see
/// [`DeferredTextures`]. ON whenever a resolver or a stamp
/// prover is attached (`VITARS_SMP_DEFER_TEXTURES=0` is the
/// arm back), and only on the recompiled path (the
/// fixed-function material reads the list at the draw).
/// Proxy: render thread 17.6 -> 16.0 ms/f (px27c -> px27k),
/// picture correct.
pub(super) fn defer_textures() -> bool {
    static KNOB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KNOB.get_or_init(|| {
        crate::knobs::var("VITARS_SMP_DEFER_TEXTURES")
            .as_deref()
            .map(str::trim)
            != Ok("0")
    }) && (resolver_attached() || stamp_prover_attached())
        && gxp_live_capture()
        && !fixed_function_wanted()
}

/// Whether the RESOLVER is the worker proving deferred
/// textures, so it - not the guest thread - begins each
/// scene on the shared cache in [`compute_resolve_job`].
/// Under the stamp prover alone the guest thread keeps
/// `begin_scene`: the prover proves a deferred scene and
/// must not touch the live scene's marks.
pub(super) fn defer_textures_via_resolver() -> bool {
    defer_textures() && resolver_attached()
}

/// Whether a draw's VERTEX AND INDEX BYTES are read at `sceGxmEndScene` rather than at the
/// `sceGxmDraw` that named them. `VITARS_DEFER_GEOMETRY=0` restores the draw-time read.
///
/// # GXM DEFERS, AND A TITLE THAT RESERVES, DRAWS, THEN FILLS IS LEGAL
/// `sceGxmDraw` records a draw into the command buffer; the GPU reads the vertex buffer when
/// the scene is SUBMITTED. So the moment a draw's geometry is defined is the end of its scene,
/// not the draw call - and a title may legally write the buffer after calling draw.
///
/// **MEASURED on a fighting title's particle pass:** of 237 vertex windows watched across one
/// frame, exactly ONE changed between its `sceGxmDraw` and `sceGxmEndScene` - the SubUV
/// particle stream. Read at the draw call it held the previous user of that rotating arena, a
/// 48-byte 2D text quad batch, which this engine then read through the particle program's
/// 52-byte stride: every vertex four bytes further into someone else's records. That is the
/// long-standing screen-crossing particle STREAK, and it is why the buffer's period disagreed
/// with the stride the guest declared for it (the declared 52 was right all along - the bytes
/// were not this draw's).
///
/// Reading at end of scene is not extra work: it is the SAME read, once, at the moment the
/// hardware would do it. The description a draw's read needs (which streams, bound where, with
/// what strides) is still taken at the draw, because that state is sticky and the next draw
/// may change it.
/// `VITARS_INPLACE_COMPARE=0`: skip the in-place compare of a dirty snapshot range (see
/// `get_or_read_vertices`) - the negative control for its exactness.
pub(super) fn inplace_compare() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::var("VITARS_INPLACE_COMPARE").as_deref() != Ok("0"))
}

pub(super) static ASYNC_FLIP_RESOLVE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Leave a flip's geometry resolve to the presenting worker - see
/// [`VitaState::resolve_at_flip`]. Set only by an engine whose presenter is NOT the flipping
/// thread (the browser's parallel scheduler) and which calls
/// [`VitaEnv::resolve_flipped_geometry`] before it takes a frame.
pub fn set_async_flip_resolve(on: bool) {
    ASYNC_FLIP_RESOLVE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn async_flip_resolve() -> bool {
    ASYNC_FLIP_RESOLVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Which of the draw-deferral switches are on, as one line - geometry read at end of scene,
/// texture sets proven by the resolver, and the conditions the second rests on. For an engine's
/// run report: `defer_textures` is decided ONCE, at the first draw, so a resolver attached after
/// it is a resolver nobody hands texture work to.
pub fn deferral_report() -> String {
    format!(
        "deferral: geometry {}, textures {} (resolver attached {}, stamp prover attached {}, geometry worker attached {}, flip resolve async {}, gxp live {}, fixed-function wanted {})",
        defer_geometry(),
        defer_textures(),
        resolver_attached(),
        stamp_prover_attached(),
        geometry_worker_attached(),
        async_flip_resolve(),
        gxp_live_capture(),
        fixed_function_wanted()
    )
}

pub(super) fn defer_geometry() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Through `crate::knobs`, not `std::env`: this is a DEFAULT-BEARING arm, and the browser
    // has no environment [[vitars-browser-has-no-env]] - a default that cannot be turned off
    // on the engine that ships is a default nobody can A/B.
    *ON.get_or_init(|| {
        crate::knobs::var("VITARS_DEFER_GEOMETRY")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}