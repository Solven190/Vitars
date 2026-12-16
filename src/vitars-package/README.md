# vitars-package

Package import: turn a retail Vita app container into the plaintext
velf/ELF images and files the rest of Vitars consumes.

- Handles PFS dumps, PKG archives, ZIP/VPK containers, add-ons, rePatch
  overlays, licences, and SELF unwrapping.
- Import is streaming and bounded-memory where the container allows it;
  a failed import must not replace a working installed copy.
- Host file access sits behind the `vfs` seam so the pipeline itself does
  not depend on one shell's storage model.
- Executable parsing belongs in `vitars-loader`. This crate stops at
  producing the plaintext images and file tree the loader and core use.
- The SELF layer ports MIT-licensed `sceutils`; keep its attribution with
  the code it covers.
