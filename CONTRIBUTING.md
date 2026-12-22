# Contributing

Vitars is a native, firmware-free PlayStation Vita emulator. Dynarmic is
the only CPU engine. The repository map is in
[docs/structure.md](docs/structure.md).

## Where documentation belongs

- The root `README.md` is for users: what Vitars is, how to build it, and
  where its major pieces come from.
- `docs/structure.md` is the repository map. Keep crate locations and
  responsibilities there rather than repeating them in several files.
- Each crate README is short: its purpose, its boundaries, and any design
  decision a contributor must preserve. Update it in the same change that
  makes it inaccurate.
- Generated files name their generator. Do not hand-edit generated rows;
  regenerate them with the command recorded beside the file.

## Comments

Comments are part of the design record. Write them for the next contributor,
not as a narration of the code.

- Write comments in English.
- Explain why, the invariant, or the evidence. Do not restate what the
  next line plainly does.
- Use a short functional label for a section. Keep detailed hardware or
  format reasoning where it prevents a future change from breaking guest
  behaviour.
- State the source for a hardware, format, or measurement claim. Date a
  measurement when its value depends on a particular build or device.
- Do not name a commercial title or title ID in code or comments outside
  `tools/playbook`; the compatibility list is the documentation exception.
  Describe the observed behaviour instead.
- Update or delete a comment when the code it describes changes. Do not
  leave a description of a deleted system as if it were current; label
  retained compatibility behaviour as retired and say why it remains.
- The browser build was retired on 2026-12-15 and there is no browser
  front end. A comment naming the browser is therefore historical
  evidence (a measurement, a design source, or a retired path), never a
  current host; new or edited comments say "retired browser" so that
  stays plain without rewriting the measurement record.
- Do not add a TODO without an owner or a linked issue. Prefer a precise
  statement of the current limit.
- New or changed `unsafe` blocks and FFI boundaries carry a `// SAFETY:` note
  naming the invariant the caller or implementation upholds. Adding one to
  untouched legacy code is welcome, but not required in an unrelated change.
- Public seams document their purpose and boundaries at the crate root.
  Document public items where a caller needs a contract, not merely a name.

## Provenance and licence

Vitars is MIT licensed; see [LICENSE](LICENSE). Source files do not carry
per-file licence headers. Third-party code keeps its own notices, and a
crate that ports or depends on third-party work credits it in its README.

Reference projects may inform behaviour and organisation, but do not copy
their code or assets unless the licence clearly permits it and the reuse is
recorded. State the permissive source behind a clean-room implementation.

## Tests

The GPU gate is the `vitars-gpu` suite on a real Vulkan
device, software Vulkan (lavapipe) included:

```text
VK_ICD_FILENAMES=<lavapipe-icd.json> VITARS_REQUIRE_VULKAN=1 \
    cargo test -p vitars-gpu --locked
cargo clippy -p vitars-gpu --all-targets --locked -- -D warnings
```

Without `VITARS_REQUIRE_VULKAN`, a host with no usable
Vulkan skips the device tests and still reads green, so
that green proves nothing about drawing. With it, a
device that cannot open fails the run. Capability skips
inside a test (a sample count or format the device does
not carry) still skip either way.

## Changes

Keep each change to one topic. A behaviour change needs a test that fails
without it where a focused test is practical. Run the relevant tests and
Clippy before submitting, and say plainly when a result could only be
checked by CI or on a device.
