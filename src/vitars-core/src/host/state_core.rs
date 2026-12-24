use super::*;

impl VitaState {
    /// Write `bytes` into guest memory at `addr` through the texture cache, so no draw has
    /// to discover it. See [`TextureSnapshots::author`].
    pub(crate) fn author_texture_bytes(&mut self, ctx: &mut GuestCtx, addr: u32, bytes: Arc<[u8]>) {
        snaps!(self).author(ctx, addr, bytes);
    }

    /// New state for a run over `[base, base + mem_bytes)`. Allocations start
    /// above the image (at base + 1 MiB) and grow up, well below the stack that
    /// starts at the top of the region.
    pub fn new(base: u32, mem_bytes: u32, world: Box<dyn World + Send>) -> Self {
        // The main thread's stack descends from the top of the guest region through the reserve
        // `galloc` keeps clear of it - see `MAIN_STACK_RESERVE_BYTES`.
        let guest_stacks = GuestStacks::default();
        let top = base.wrapping_add(mem_bytes);
        guest_stacks.note(top.wrapping_sub(Self::MAIN_STACK_RESERVE_BYTES), top);
        VitaState {
            texture_snapshots: Arc::new(std::sync::Mutex::new(TextureSnapshots::with_stacks(
                guest_stacks.clone(),
            ))),
            guest_stacks,
            yuv_profiles: [0, 0],
            precomputed: PrecomputedRecords::default(),
            complete_scene_now: None,
            complete_scene_available: None,
            complete_scene_async: false,
            pending_early: None,
            base,
            mem_bytes,
            arena: GuestArena::new(base + 0x0010_0000),
            next_handle: HANDLE_BASE + 1,
            next_uid: 0x100,
            storage: StorageClock::default(),
            charge_rem: (0, 0),
            cpu_charged_since_flip: 0,
            flip_pacer: FlipPacer::default(),
            display: DisplayController::new((Self::PANEL_W, Self::PANEL_H), Self::SETBUF_NEXTFRAME),
            flip_candidates: std::collections::HashSet::new(),
            exec_request: None,
            main_signals: 0,
            main_vfp_exception: 0,
            quantum_count: 0,
            shader_patcher: ShaderPatcherRecords::default(),
            program_memos: ProgramMemos::default(),
            precompile: PrecompileQueue::default(),
            color_surfaces: ColorSurfaces::default(),
            display_queue_cb: 0,
            display_queue_cb_data_size: 0,
            scene: None,
            gxm_context: 0,
            deferred_contexts: FxHashMap::default(),
            command_lists: Vec::new(),
            reported_no_gxm_context: false,
            reported_draw_without_textures: false,
            texture_writes: TextureSlotWrites::default(),
            last_draw_was_precomputed: false,
            last_precomputed_block: 0,
            pdraw_binding: None,
            deferred_geometry: Vec::new(),
            pending_geometry: Vec::new(),
            flip_resolve_upto: None,
            deferred_serial: 0,
            sa_bank: 0,
            bound_binding_scratch: Vec::new(),
            threads: Vec::new(),
            thread_index: FxHashMap::default(),
            free_stacks: Vec::new(),
            runaway_threads_reported: false,
            reported_no_video: false,
            reported_unit_layout: false,
            movie: None,
            avplayers: Default::default(),
            avcdec: crate::vita::avcdec::AvcdecState::default(),
            mspace_exhausted: std::collections::HashSet::new(),
            pending_reentry: None,
            guest_calls: GuestCalls::default(),
            mp4_io_scratch: 0,
            sync: SyncObjects::default(),
            timers: KernelTimers::default(),
            open_dialogs: 0,
            aborted_dialogs: 0,
            dialog_opened_flip: [0; 17],
            dialog_opened_us: [0; 17],
            msg_dialog: Default::default(),
            savedata_dialog: Default::default(),
            ime_dialog: Default::default(),
            fios_overlays: FiosOverlays::default(),
            gpo: 0,
            touch: Default::default(),
            preemptive: false,
            current: MAIN_THID,
            signal_waiters: Vec::new(),
            display_callbacks: CallbackQueue::default(),
            ngs_callbacks: CallbackQueue::default(),
            ngs_sync: NgsSyncStash::default(),
            np_service_cb: OneShotCallback::default(),
            net_inet_cb: OneShotCallback::default(),
            join_waiters: Vec::new(),
            cb_wait_resumes: Vec::new(),
            kcallbacks: KernelCallbacks::default(),
            thread_events: ThreadEvents::default(),
            pending_spawns: Vec::new(),
            spawn_near: Vec::new(),
            pending_wakes: Vec::new(),
            pending_terminations: Vec::new(),
            timeout_wakes: Vec::new(),
            wake_causes: Vec::new(),
            trace_wakes: false,
            pending_stat_writes: Vec::new(),
            pending_resume_codes: Vec::new(),
            fs: FileTable::new(),
            addcont: Vec::new(),
            savedata: SaveDataStore::default(),
            safe_memory: Vec::new(),
            safe_memory_dirty: false,
            trophies: crate::trophy::TrophyStore::default(),
            mspaces: crate::mspace::MspaceStore::default(),
            fonts: crate::font::FontLibrary::default(),
            capture: Capture::new(),
            dbg_min_log_level: None,
            lsdb_content_rating_callback: 0,
            avconfig_mute_on: false,
            error_history_default_network_status: None,
            faults: crate::fault::FaultLog::new(),
            world,
            audio: Box::new(crate::audio::NullSink::default()),
            video: Box::new(vitars_platform::video::NoVideo),
            audio_dec: Box::new(vitars_platform::audio_dec::NoAudioDecode),
            audio_state: crate::vita::audio::AudioState::default(),
            voice: crate::vita::voice::VoiceState::default(),
            livearea: crate::vita::livearea::LiveAreaState::default(),
            jpeg: crate::vita::jpeg::JpegState::default(),
            program_refs: ProgramRefs::default(),
            audiodec: crate::vita::audiodec::AudiodecState::default(),
            audioenc: crate::vita::audioenc::AudioencState::default(),
            location: crate::vita::location::LocationState::default(),
            halt_on_terminate: false,
            process_param: 0,
            main_priority: DEFAULT_THREAD_PRIORITY,
            main_affinity: 0,
            sched_gen: Arc::default(),
            main_cpu_id: crate::vita::threadmgr::CPU_ID_USER_0,
            modules: Vec::new(),
            sysmodule_unloaded: Vec::new(),
            unhandled_imports: Vec::new(),
            tls: ThreadLocalStorage::default(),
            bound_textures: Vec::new(),
            bound_vertex_textures: Vec::new(),
            vertex_texture_span: [0; crate::vita::gxmctx::TEXTURE_ARRAY_BYTES as usize],
            tex_scene_seq: 0,
            deferred_tex_last: None,
            deferred_vert_last: None,
            vertex_texture_gen: 0,
            render_state_memo: None,
            uniform_float_scratch: Vec::new(),
            textures: TextureRegistry::default(),
            texture_unit_scratch: Vec::new(),
            snaps_frames_pending: std::sync::atomic::AtomicU32::new(0),
            async_resolve: Arc::default(),
            uniform_ring_wrapped: false,
            reported_reserve_without_context: false,
            reported_stale_uniforms: FxHashMap::default(),
            mem_windows_zero_tested: FxHashSet::default(),
            frame_raw_targets: Vec::new(),
            notification_region: 0,
            visibility: VisibilityQueries::default(),
            gxm_mappings: std::collections::BTreeMap::new(),
            render_targets: RenderTargets::default(),
            photo_exports: 0,
            photo_mounted: false,
            music_mounted: false,
            cache_mounted: false,
            coredump_handler: None,
            net: NetState::default(),
            motion: Default::default(),
            power: Default::default(),
            camera: Default::default(),
            screenshot_enabled: true,
            screenshot_param: None,
            screenshot_overlay: None,
            screenshot_notification: false,
            capture_waiters: Vec::new(),
            shared_fb: None,
            xml: Default::default(),
            np: Default::default(),
            json: Default::default(),
            net_libs: Default::default(),
            ime: Default::default(),
            gesture: Default::default(),
            fibers: FiberTable::default(),
            sleep_waiters: Vec::new(),
            wall_waiters: Vec::new(),
            yields: YieldElision::default(),
            virtual_us: 0,
            clock_source: ClockSource::Idle,
            clock_from_quanta_us: 0,
            clock_from_topup_us: 0,
            clock_from_idle_us: 0,
            clock_from_wall_us: 0,
            wall_floor: None,
            idle_by_owner: Vec::new(),
            cur_frame: 0,
            ctrl: Default::default(),
        }
    }

    /// The current display-frame index (set by the scheduler each flip). Read by the
    /// egress ledger to frame-tag events and by an observation harness sampling per
    /// frame.
    pub fn cur_frame(&self) -> u64 {
        self.cur_frame
    }

    /// Set the current display-frame index. Called by the scheduler's frame boundary
    /// so egress events and per-frame samples carry the right frame number.
    pub fn set_cur_frame(&mut self, frame: u64) {
        self.cur_frame = frame;
    }

    /// Record a fault on the run's log (capped; also logs the line).
    pub fn record_fault(
        &mut self,
        kind: crate::fault::FaultKind,
        thread: u32,
        frame: Option<u64>,
        location: String,
        message: String,
    ) {
        self.faults.record(kind, thread, frame, location, message);
    }

    /// Record a registered shader program (its guest `SceGxmProgram*` header) and
    /// return the opaque `shaderPatcherId` handle the guest will pass around.
    pub fn register_shader_program(&mut self, program_header: u32) -> u32 {
        let handle = self.new_handle();
        self.shader_patcher.register(handle, program_header);
        // A registration is the one moment a header address can begin to mean a
        // different program (the guest may have freed and reallocated the blob), so
        // nothing reflected earlier may be trusted past it.
        self.invalidate_program_reflection();
        handle
    }

    /// The `SceGxmProgram*` header for a `shaderPatcherId`, or 0 if unknown.
    #[inline]
    pub fn shader_program(&self, id: u32) -> u32 {
        self.shader_patcher.registered(id)
    }

    /// Store the shader patcher's user-data word, replacing any previous one.
    #[inline]
    pub fn set_shader_patcher_user_data(&mut self, patcher: u32, user_data: u32) {
        self.shader_patcher.set_user_data(patcher, user_data);
    }

    /// Read it back. A patcher that was never given one holds NULL, which is what GXM
    /// hands back for a patcher whose `SceGxmShaderPatcherParams.userData` was null.
    #[inline]
    pub fn shader_patcher_user_data(&self, patcher: u32) -> u32 {
        self.shader_patcher.user_data(patcher)
    }

    /// Record the guest address of the main module's `SceProcessParam` (from
    /// [`crate::link::LinkedProgram::process_param`]) so `sceKernelGetProcessParam`
    /// can hand it to libc. Set once before the run.
    pub fn set_process_param(&mut self, addr: u32) {
        self.process_param = addr;
    }

    /// Record what the title asks its main thread to run at
    /// ([`crate::link::LinkedProgram::main_thread_request`]); `None` keeps the default. Set
    /// once before the run, beside [`Self::set_process_param`]. Every scheduler starts the
    /// main thread at [`Self::main_thread_priority`], and a thread the main thread creates
    /// with mask 0 inherits [`Self::main_affinity`].
    pub fn set_main_thread_request(&mut self, request: (Option<i32>, Option<i32>)) {
        if let Some(p) = request.0
            && p != self.main_priority
        {
            self.main_priority = p;
            self.note_sched_change();
        }
        if let Some(m) = request.1
            && m != self.main_affinity
        {
            self.main_affinity = m;
            self.note_sched_change();
        }
    }

    /// A thread record's priority or affinity actually changed:
    /// move the generation the scheduler's pick gate reads.
    pub(crate) fn note_sched_change(&self) {
        self.sched_gen
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    /// The shared priority/affinity generation; see the field.
    pub fn sched_generation(&self) -> Arc<std::sync::atomic::AtomicU64> {
        self.sched_gen.clone()
    }

    /// The priority the main thread starts at - [`DEFAULT_THREAD_PRIORITY`] unless the title's
    /// `SceProcessParam` names one.
    pub fn main_thread_priority(&self) -> i32 {
        self.main_priority
    }

    /// The main thread's CPU affinity mask (0 = every user core).
    pub fn main_affinity(&self) -> i32 {
        self.main_affinity
    }

    /// Record the linked image's modules so the kernel's module queries can answer
    /// from them. Set once before the run, alongside [`Self::set_process_param`].
    pub fn set_modules(&mut self, modules: Vec<crate::link::LoadedModule>) {
        self.modules = modules;
    }

    /// Record the linked image's unhandled function imports, for the unimplemented-NID report.
    pub fn set_unhandled_imports(&mut self, imports: Vec<(u32, u32)>) {
        self.unhandled_imports = imports;
    }

    /// The linked image's unhandled function imports - see [`Self::set_unhandled_imports`].
    pub fn unhandled_imports(&self) -> &[(u32, u32)] {
        &self.unhandled_imports
    }

    /// The module whose segments contain `addr`, and its SceUID, or `None` if the
    /// address is in no loaded module (guest heap, a stack, a memory block).
    ///
    /// The UID is the module's index plus a base: modules are placed once at link
    /// time and never unloaded here, so the index is a stable identity, and offsetting
    /// it keeps a module id from colliding with the small ids threads and sync objects
    /// use.
    pub fn module_by_addr(&self, addr: u32) -> Option<(i32, &crate::link::LoadedModule)> {
        self.modules
            .iter()
            .position(|m| m.contains(addr))
            .map(|i| (MODULE_UID_BASE + i as i32, &self.modules[i]))
    }

    /// The module `uid` names, and that same SceUID, or `None` if it names
    /// no loaded module. The inverse of [`Self::module_by_addr`]'s naming:
    /// the index is the uid less the base, checked so an id below the base
    /// or past the last module names nothing.
    pub fn module_by_uid(&self, uid: i32) -> Option<(i32, &crate::link::LoadedModule)> {
        let i = usize::try_from(uid.checked_sub(MODULE_UID_BASE)?).ok()?;
        self.modules.get(i).map(|m| (uid, m))
    }

    /// The `SceProcessParam` address (0 if the title carries none).
    pub fn process_param(&self) -> u32 {
        self.process_param
    }

    /// Record the combined TLS template (from
    /// [`crate::link::LinkedProgram::tls_template`]: the main module at offset 0,
    /// each library in its own sub-block) so each thread can be given its own
    /// thread-local-storage block. Set once before the run.
    #[inline]
    pub fn set_tls_template(&mut self, template: (u32, u32, u32)) {
        self.tls.set_template(template)
    }

    /// The thread pointer (`TPIDRURO`) for thread `thid`: the base of its private TLS
    /// block, allocating the block on first request. The block is `memsz` bytes; its
    /// `.tbss` tail is zero (guest memory starts zeroed) and its `.tdata` head is
    /// copied from the template by the engine at thread instantiation (it owns guest
    /// memory). Returns 0 when the title has no TLS - the compiler then never reads
    /// the thread pointer, so 0 is never dereferenced.
    pub fn ensure_tls_block(&mut self, thid: i32) -> u32 {
        let ceiling = self.heap_ceiling();
        let arena = &mut self.arena;
        self.tls
            .block(thid, |size, align| arena.galloc(size, align, ceiling))
    }

    /// The TLS init image `(source address, initialized byte count)` for the template,
    /// so the engine can copy `.tdata` into a freshly allocated block. `(_, 0)` when
    /// there is nothing to copy (a pure `.tbss` template stays zero).
    #[inline]
    pub fn tls_init_image(&self) -> (u32, u32) {
        self.tls.init_image()
    }

    /// What the engine needs to instantiate thread `thid`: `(thread pointer, init image
    /// source, bytes to copy)`. The copy length is the template's `.tdata` size the FIRST
    /// time a block is handed out and 0 every time after.
    ///
    /// A FIBER'S THREAD POINTER IS ITS RUNNER'S, AND THAT BLOCK IS ALREADY LIVE.
    /// `fiber_dispatch` binds a fiber's backing thread to its runner's block, so seeding
    /// `.tdata` on every instantiation re-copied the template over storage the runner had
    /// been writing for its whole life. MEASURED (one title, its first mission load): the
    /// head of the block holds a per-thread scratch-stack `{base, top}` pair its worker set
    /// up at start; the first job fiber's instantiation reset it to the template's zeros and
    /// the fiber's expression evaluator pushed through a NULL stack - MemoryOutOfBounds on
    /// the loader. On hardware a fiber is a context switch inside its thread: nothing
    /// reinitialises that thread's TLS.
    pub fn tls_block_to_instantiate(&mut self, thid: i32) -> (u32, u32, u32) {
        let ceiling = self.heap_ceiling();
        let arena = &mut self.arena;
        self.tls
            .block_to_instantiate(thid, |size, align| arena.galloc(size, align, ceiling))
    }

    /// The stable guest address of TLS slot `key` for the currently running thread (see
    /// [`tls_addr_of`](Self::tls_addr_of)). The caller exists by construction, so this
    /// does not take the existence check the named-thread form does.
    pub fn tls_addr(&mut self, key: u32) -> Option<u32> {
        let current = self.current;
        self.tls_slot(current, key)
    }

    /// The TLS slot `key` of thread `thid` (`sceKernelGetThreadTLSAddr`; `thid` 0 is the
    /// caller): word `key` of that thread's slot array, allocated zeroed on the thread's first
    /// query, so a never-written slot reads back as NULL. `None` for a key past
    /// [`TLS_KEY_MAX`], which has no slot, and for a `thid` naming no thread of the
    /// title's - handing out a fresh array for a dead or invented id would let a stale
    /// handle read and write storage nobody owns.
    pub fn tls_addr_of(&mut self, thid: i32, key: u32) -> Option<u32> {
        if thid == 0 {
            // The caller spelling: it exists by construction, as in `tls_addr`.
            let current = self.current;
            return self.tls_slot(current, key);
        }
        if !self.thread_exists(thid) && !self.thread_exists(self.logical_thread(thid)) {
            return None;
        }
        self.tls_slot(thid, key)
    }

    fn tls_slot(&mut self, thid: i32, key: u32) -> Option<u32> {
        // A fiber shares its runner's thread-local storage: on hardware it runs ON that
        // thread, so a slot it reads must be the same slot the runner writes.
        let thread = self.logical_thread(thid);
        let ceiling = self.heap_ceiling();
        let arena = &mut self.arena;
        self.tls.slot_addr(thread, key, |size, align| {
            arena.galloc(size, align, ceiling)
        })
    }

    /// Delete simple event `uid`, releasing every thread parked on it: the
    /// object it waited on is gone and nothing else would ever release it.
    /// False if `uid` is not a simple event.
    ///
    /// Deletion is itself an event: a waiter naming the delete system bit
    /// is satisfied by it through the ordinary set-and-wake path, and every
    /// waiter still parked afterwards is released with WAIT_DELETE and the
    /// `SCE_KERNEL_EVENT_ERROR` result.
    pub fn delete_simple_event_releasing_waiters(&mut self, uid: i32) -> bool {
        if self.simple_event_mode(uid).is_none() {
            return false;
        }
        if self.is_preemptive() {
            // The delete notification carries the deleting thread and the
            // process as its user data, like the create notification.
            self.set_simple_event_data(uid, ((self.current as u32 as u64) << 32) | 1);
            self.event_set_wake(uid, sync::SCE_KERNEL_EVENT_DELETE);
            self.stamp_deleted_pattern(uid, self.sync.event_pattern(uid));
            let mut cx = sched!(self);
            self.sync
                .release_evf_waiters(&mut cx, uid, SCE_KERNEL_ERROR_WAIT_DELETE);
        }
        self.delete_simple_event(uid)
    }
}
