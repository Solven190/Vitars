# vitaslop-native

> Keep this README terse: sectioned and bulleted, not large prose. Explain
> concepts and the why, not exact type names. Update it as the code changes so it
> never goes stale.

OS-level mechanisms shared by every non-browser host (desktop and Android):
the Dynarmic CPU engine wiring, the retail boot path, and the render/save
seams around them. Never built for wasm32. The browser supplies its own
equivalents for now; the engine-agnostic core lives in vitaslop-runtime.

## Host engine

- Dynarmic is the only engine here; there is no Wasm/Cranelift backend and
  no feature switch for one. Building this crate needs the Dynarmic
  submodule, Boost headers and CMake.
- Two shapes run on it: the threaded scheduler (retail boot, guest threads
  one-at-a-time on a deterministic baton) and the single-thread
  run-to-completion `Vm` the conformance harness drives function-call by
  function-call.
- Import stubs trap on fetch; a genuine guest `svc` goes to the host ABI.
  A handler receives the selector, the guest registers, memory, and the
  base, and writes return values back into registers.
- A Dynarmic construction failure is a boot error, not a fallback.
  `VITASLOP_DYNARMIC=0` and `VITASLOP_SMP` are warned about and ignored:
  the parallel SMP engine was a Wasm-engine shape and is gone.
- Nothing writes a compile cache any more; the retired cache directory
  name is still skipped by game-file walkers, because an older build may
  have left one beside a game.

## Workers and the CPU/host-service split (design)

See vitaslop-runtime for the concurrency model, ABI, and World trait. This crate
owns the native realization of it.

- **Cooperative guest threads**: all guest threads run one-at-a-time on a
  single OS thread, switched at blocking points and tick quanta, fully
  deterministic and step-debuggable.
- **Host-service workers**: GPU, display queue, audio, and async IO run on their
  own workers because they are asynchronous units on real hardware. Keeping them
  off the CPU worker is what lets guest-observable blocking stay faithful (the CPU
  blocks only where the real Vita blocks).
- **Locks, not spinlocks**: guest synchronization and our scheduler use
  shared-memory atomics with wait/notify, never busy-spin. Guest code that
  hand-rolls a busy-wait is handled by the scheduler's quantum preemption, not by
  spinning the host.
- **Image source**: mmap-backed guest image on native (the browser uses its own
  asset storage via the platform seam).
