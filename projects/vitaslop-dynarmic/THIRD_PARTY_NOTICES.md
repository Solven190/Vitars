# Third-party notices

This crate optionally links Dynarmic from the Git submodule at
`external/dynarmic`.

- Dynarmic ([Solven190/Vitaks](https://github.com/Solven190/Vitaks),
  our fork of [Vita3K/dynarmic](https://github.com/Vita3K/dynarmic),
  pinned `fb742ec477491c48529800b0fc6aca0e09db759a`): 0BSD. Its bundled
  dependencies (fmt, mcl, oaknut, biscuit, robin-map, xbyak, zydis,
  zycore; catch is test-only and BSL-1.0)
  carry MIT/BSD-family licenses in their own trees; keep their
  notices when vendoring and in any binary distribution that
  links them. Packaging these notices into the APK is still an
  open gate before Dynarmic can ship.
- Boost headers (pinned 1.83.0, header-only ICL and Variant):
  Boost Software License 1.0. The fetched tree carries
  `LICENSE_1_0.txt`; keep it with any source copy.

Vita3K (GPL-2.0) and VitaSharp (GPL-3.0) are reference only. No
code from either is included in Vitars (MIT).
