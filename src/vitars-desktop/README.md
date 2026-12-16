# vitars-desktop

> Keep this README terse: sectioned and bulleted, not large prose. Explain
> concepts and the why, not exact type names. Update it as the code changes so it
> never goes stale.

The native app: load -> Dynarmic -> run -> capture -> wgpu, in a live winit
window with real keyboard and gamepad input, over the shared runtime, HLE
and rendering stack. The CPU engine is Dynarmic only.

## Why it exists

- This runs the shared stack natively, where a CPU core is debuggable.
- It is also the **pixel oracle**: the headless mode renders frames through the
  same shared pipeline the window uses, which is what makes a render claim
  checkable.

## Live, not replayed

- The guest runs on the threaded scheduler, with the real pad injected through
  the SceCtrl seam. Input genuinely reaches the guest.
- `--game <dir>` plays an extracted retail title (decrypt -> link -> Dynarmic);
  with no arguments, the shell opens.

## Headless

- Renders without a window, driven by a playbook or tape, for scripted runs and shots. This
  is the judging path for titles the software renderer cannot draw - a screenshot
  from a different pass than the game shows is worse than no screenshot.
- Runtime `tracing` diagnostics surface through `RUST_LOG` (e.g.
  `vitars::io=trace`); see `../../docs/knobs.md` for the env knobs.

## The shell

- `vitars` (the binary this crate builds) with no arguments opens the native shell (egui over the same wgpu
  surface the game presents to): library, title page, settings, import, an Esc menu in
  game, F11 fullscreen.
- `import <pkg|zip|folder>` and `list` are the command-line faces of the same
  library.
- Data lives under `VITARS_HOME` or the per-user data directory: `library/<id>/` (the
  decrypted dump tree plus `meta.json`, `icon0.png`, `pic0.png`), `saves/<profile>/`,
  `settings.json`, `titles/<id>.json` (per-title patches).
- No compile cache: Dynarmic needs no transpile or Cranelift compile to cache.
  A `vitars-transpiled/` directory an older Wasm-engine build left inside a
  game directory is ignored and skipped by the file walkers, never read.
- `--game <dir>` is unchanged and is what the measurement rigs drive; `session.rs` is
  the loop both it and the shell share.
