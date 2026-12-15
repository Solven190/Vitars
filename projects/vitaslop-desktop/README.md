# vitaslop-desktop

> Keep this README terse: sectioned and bulleted, not large prose. Explain
> concepts and the why, not exact type names. Update it as the code changes so it
> never goes stale.

The native app: load -> Dynarmic -> run -> capture -> wgpu, in a live winit
window with real keyboard and gamepad input. The same runtime, HLE and
rendering stack as the browser, wrapped in a window instead of a canvas;
the CPU engine is Dynarmic only, with no Wasm engine in the build.

## Why it exists

- The browser is the target, but a browser is a poor place to debug a CPU core.
  This runs the shared stack natively, so a difference between the two outside
  the CPU engine is a bug rather than a fork.
- It is also the **pixel oracle**: the headless mode renders frames through the
  same shared pipeline the canvas uses, which is what makes a render claim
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
  `vitaslop::io=trace`); see `KNOBS.md` for the env knobs.

## The shell

- `vitaslop` (the binary this crate builds) with no arguments opens the native shell (egui over the same wgpu
  surface the game presents to): library, title page, settings, import, an Esc menu in
  game, F11 fullscreen.
- `import <pkg|zip|folder>`, `list`, and `serve [--port N]` (hosts the embedded web
  bundle with the isolation headers) are the command-line faces of the same library.
  `serve` still hosts the browser build, Wasm engine and all; only the native
  window dropped it.
- Data lives under `VITASLOP_HOME` or the per-user data directory: `library/<id>/` (the
  decrypted dump tree plus `meta.json`, `icon0.png`, `pic0.png`), `saves/<profile>/`,
  `settings.json`, `titles/<id>.json` (per-title patches).
- No compile cache: Dynarmic needs no transpile or Cranelift compile to cache.
  A `vitaslop-transpiled/` directory an older Wasm-engine build left inside a
  game directory is ignored and skipped by the file walkers, never read.
- `--game <dir>` is unchanged and is what the measurement rigs drive; `session.rs` is
  the loop both it and the shell share.
