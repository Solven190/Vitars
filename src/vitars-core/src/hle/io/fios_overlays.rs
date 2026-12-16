//! FIOS2 path overlays: the registered records, the threads that have switched them off,
//! and the path-prefix matching resolution is built on.
//!
//! [`FiosOverlays`] owns the registry. Resolving a path through it needs the filesystem (an
//! overlay type can ask whether a candidate exists), so that walk stays with
//! `VitaState::fios_resolve`.

/// One registered FIOS2 path overlay: `src` stands in for `dst` under the policy
/// `kind` selects, at priority `order`. Mirrors the guest's `SceFiosOverlay`.
///
/// This is real, observable state - a title adds an overlay and then opens files
/// through it - so it is held as a decoded record rather than as the raw guest bytes.
#[derive(Clone)]
pub struct FiosOverlay {
    pub id: i32,
    /// `SceFiosOverlayType`: 0 opaque, 1 translucent, 2 newer, 3 writable.
    pub kind: u8,
    /// Resolution priority. Overlays apply lowest `order` first.
    pub order: u8,
    pub pid: i32,
    /// The path prefix being overlaid.
    pub dst: String,
    /// The path prefix that stands in for it.
    pub src: String,
}

/// `SceFiosOverlayType` values (vitasdk `psp2common/fios2.h`).
pub const SCE_FIOS_OVERLAY_TYPE_OPAQUE: u8 = 0;
pub const SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT: u8 = 1;
pub const SCE_FIOS_OVERLAY_TYPE_NEWER: u8 = 2;
pub const SCE_FIOS_OVERLAY_TYPE_WRITABLE: u8 = 3;

/// Whether a resolve is for reading or for writing. Only `WRITABLE` overlays
/// distinguish the two: a write resolve always lands in `src`, a read resolve
/// falls back to `dst` when `src` holds nothing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FiosResolveIntent {
    Read,
    Write,
}

/// Why an overlay modify did not apply.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FiosOverlayModifyError {
    /// The new record is invalid; the registry is unchanged.
    Invalid,
    /// No overlay with that id is registered.
    NotFound,
}

/// Whether an overlay record may be registered at all.
pub(super) fn overlay_is_valid(o: &FiosOverlay) -> bool {
    let meaningful = |p: &str| !normalize_overlay_path(p).trim_matches('/').is_empty();
    o.kind <= SCE_FIOS_OVERLAY_TYPE_WRITABLE && meaningful(&o.dst) && meaningful(&o.src)
}

/// Canonical spelling for overlay matching: backslashes folded, `.` dropped,
/// `..` resolved without climbing past the mount (or the root). The slash
/// after a mount is kept when spelled: a resolved path goes on to the
/// filesystem table, whose original-name records align with that spelling.
pub(super) fn normalize_overlay_path(path: &str) -> String {
    let folded = path.replace('\\', "/");
    let (mount, rest) = match folded.find(':') {
        Some(i) if !folded[..i].contains('/') => (&folded[..=i], &folded[i + 1..]),
        _ => ("", &folded[..]),
    };
    let root_slash = !mount.is_empty() && rest.starts_with('/');
    let mut segs: Vec<&str> = Vec::new();
    for seg in rest.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                segs.pop();
            }
            s => segs.push(s),
        }
    }
    let mut out = String::new();
    if mount.is_empty() && folded.starts_with('/') {
        out.push('/');
    }
    out.push_str(mount);
    if root_slash {
        out.push('/');
    }
    out.push_str(&segs.join("/"));
    out
}

/// Base of the SceUID range FIOS2 overlay ids come from, kept clear of thread and
/// sync-object ids for the same reason module ids are.
const FIOS_OVERLAY_ID_BASE: i32 = 0x0200_0000;

/// The registered overlays and the threads that have opted out of them. See the module docs.
/// A registered overlay with its registration sequence, the tie-break when two
/// overlays share an `order`.
struct RegisteredOverlay {
    seq: u64,
    overlay: FiosOverlay,
}

#[derive(Default)]
pub(super) struct FiosOverlays {
    /// Registered FIOS2 path overlays, kept sorted by (`order`, registration
    /// sequence) (see [`crate::vita::fios2`]). Path resolution walks them in that
    /// order, which is what `order` is for, so sorting on insert keeps every
    /// resolve a plain scan.
    overlays: Vec<RegisteredOverlay>,
    /// Next id offset. Monotonic: a removed overlay's id is never reused, so a
    /// stale id can never name a different overlay.
    next_id: u32,
    /// Next registration sequence.
    next_seq: u64,
    /// Threads that have switched overlay resolution off for themselves
    /// (`_sceFiosKernelOverlayThreadSetDisabled`). Per-thread, because that is the
    /// point of the call: a loader thread turns overlays off to reach the real file
    /// underneath one it has just overlaid.
    disabled: std::collections::HashSet<i32>,
}

impl FiosOverlays {
    /// Register an overlay, returning its id, or `None` when the record is
    /// invalid (unknown kind, empty `dst`/`src`) and nothing was registered.
    /// Insertion keeps the list sorted by (`order`, sequence) so resolution is a
    /// straight scan in application order.
    pub(super) fn add(&mut self, mut overlay: FiosOverlay) -> Option<i32> {
        if !overlay_is_valid(&overlay) {
            return None;
        }
        let id = FIOS_OVERLAY_ID_BASE.wrapping_add(self.next_id as i32);
        self.next_id = self.next_id.wrapping_add(1);
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        overlay.id = id;
        // SAY THAT A PATH REMAP EXISTS. Ordinary SceIo path operations
        // apply overlays, but directory listing does not yet, so a title
        // listing a remapped directory still sees only one tree where
        // hardware would merge them. Listing the overlays makes that
        // checkable instead of theoretical.
        tracing::info!(
            target: "vitars::status",
            id,
            order = overlay.order,
            kind = overlay.kind,
            dst = %overlay.dst,
            src = %overlay.src,
            "fios overlay registered (a path REMAP applied by ordinary SceIo)"
        );
        let at = self
            .overlays
            .iter()
            .position(|o| (o.overlay.order, o.seq) > (overlay.order, seq))
            .unwrap_or(self.overlays.len());
        self.overlays.insert(at, RegisteredOverlay { seq, overlay });
        Some(id)
    }

    /// The overlay with this id, if it is still registered.
    pub(super) fn get(&self, id: i32) -> Option<&FiosOverlay> {
        self.overlays
            .iter()
            .find(|o| o.overlay.id == id)
            .map(|o| &o.overlay)
    }

    /// Replace a registered overlay's configuration, keeping its id and its
    /// registration sequence. The list is re-sorted because `order` may have
    /// changed.
    pub(super) fn modify(
        &mut self,
        id: i32,
        mut new_value: FiosOverlay,
    ) -> Result<(), FiosOverlayModifyError> {
        if !overlay_is_valid(&new_value) {
            return Err(FiosOverlayModifyError::Invalid);
        }
        let Some(i) = self.overlays.iter().position(|o| o.overlay.id == id) else {
            return Err(FiosOverlayModifyError::NotFound);
        };
        new_value.id = id;
        self.overlays[i].overlay = new_value;
        self.overlays
            .sort_by_key(|o| (o.overlay.order, o.seq));
        Ok(())
    }

    /// Unregister an overlay. Returns whether the id resolved.
    pub(super) fn remove(&mut self, id: i32) -> bool {
        let before = self.overlays.len();
        self.overlays.retain(|o| o.overlay.id != id);
        self.overlays.len() != before
    }

    /// Every overlay whose `order` falls in `[min_order, max_order]`, in application order.
    pub(super) fn in_orders(
        &self,
        min_order: u8,
        max_order: u8,
    ) -> impl Iterator<Item = &FiosOverlay> {
        self.overlays.iter().filter_map(move |o| {
            (o.overlay.order >= min_order && o.overlay.order <= max_order).then_some(&o.overlay)
        })
    }

    /// Whether thread `thid` has switched overlay resolution off for itself.
    pub(super) fn disabled_for(&self, thid: i32) -> bool {
        self.disabled.contains(&thid)
    }

    /// Switch overlay resolution on or off for thread `thid`. Returns the previous setting.
    pub(super) fn set_disabled_for(&mut self, thid: i32, disabled: bool) -> bool {
        if disabled {
            !self.disabled.insert(thid)
        } else {
            self.disabled.remove(&thid)
        }
    }
}

/// Strip `prefix` from `path` when it is a genuine PATH prefix, returning the rest.
///
/// "Genuine" means the prefix ends at a component boundary: `ux0:data` must match
/// `ux0:data/save` and `ux0:data` itself, but not `ux0:database`. A plain
/// `starts_with` would redirect the second, which is a silent misdirection of a file
/// the overlay was never meant to cover. Matching is case-insensitive, as the rest of
/// this filesystem's lookups are.
///
/// A device's root is spelled both ways - `app0:game_data` and `app0:/game_data` name the
/// same directory - and a title can register an overlay in one spelling and open through
/// it in the other (one does exactly that for its whole asset tree), so both sides are
/// compared with the slashes after the device colon dropped.
pub(super) fn strip_path_prefix(path: &str, prefix: &str) -> Option<String> {
    let path = normalize_overlay_path(path);
    let prefix = normalize_overlay_path(prefix);
    let path = without_root_slash(&path);
    let prefix = without_root_slash(&prefix);
    let prefix = prefix.trim_end_matches('/');
    if prefix.is_empty() {
        return None;
    }
    let (lp, lx) = (path.to_ascii_lowercase(), prefix.to_ascii_lowercase());
    let rest = lp.strip_prefix(&lx)?;
    if rest.is_empty() || rest.starts_with('/') {
        Some(path[prefix.len()..].to_string())
    } else if prefix.ends_with(':') {
        // A bare device prefix: the rest is a path from its root.
        Some(format!("/{}", &path[prefix.len()..]))
    } else {
        None
    }
}

/// `dev:/a/b` -> `dev:a/b`; a path without a device, or without the slash, is unchanged.
fn without_root_slash(path: &str) -> std::borrow::Cow<'_, str> {
    match path.find(':') {
        Some(i) if path[i + 1..].starts_with('/') => {
            format!("{}{}", &path[..=i], path[i + 1..].trim_start_matches('/')).into()
        }
        _ => path.into(),
    }
}

#[cfg(test)]
mod strip_path_prefix_tests {
    use super::strip_path_prefix;

    #[test]
    fn a_prefix_matches_only_at_a_component_boundary() {
        assert_eq!(
            strip_path_prefix("ux0:data/save", "ux0:data").as_deref(),
            Some("/save")
        );
        assert_eq!(
            strip_path_prefix("ux0:data", "ux0:data/").as_deref(),
            Some("")
        );
        assert_eq!(strip_path_prefix("ux0:database", "ux0:data"), None);
        assert_eq!(
            strip_path_prefix("UX0:Data/x", "ux0:data").as_deref(),
            Some("/x")
        );
    }

    #[test]
    fn the_device_root_slash_is_spelled_either_way() {
        let (dst, path) = (
            "app0:game_data/cache/lumps",
            "app0:/game_data/cache/lumps/a.core",
        );
        assert_eq!(strip_path_prefix(path, dst).as_deref(), Some("/a.core"));
        assert_eq!(
            strip_path_prefix("app0:game_data/x", "app0:/game_data").as_deref(),
            Some("/x")
        );
        assert_eq!(
            strip_path_prefix("app0:/x/y", "app0:").as_deref(),
            Some("/x/y")
        );
        assert_eq!(strip_path_prefix("app0:x", "app0:/").as_deref(), Some("/x"));
        assert_eq!(strip_path_prefix("app1:/x", "app0:"), None);
    }
}

#[cfg(test)]
mod registry_tests {
    use super::*;

    fn rec(kind: u8, order: u8, dst: &str, src: &str) -> FiosOverlay {
        FiosOverlay {
            id: 0,
            kind,
            order,
            pid: 0,
            dst: dst.into(),
            src: src.into(),
        }
    }

    #[test]
    fn ids_are_monotonic_and_never_reused_after_remove() {
        let mut f = FiosOverlays::default();
        let a = f.add(rec(0, 0, "app0:a", "ux0:a")).unwrap();
        let b = f.add(rec(0, 0, "app0:b", "ux0:b")).unwrap();
        assert!(f.remove(a));
        let c = f.add(rec(0, 0, "app0:c", "ux0:c")).unwrap();
        assert!(a < b && b < c, "ids {a:#x} {b:#x} {c:#x}");
        assert!(f.get(a).is_none() && f.get(c).is_some());
    }

    #[test]
    fn equal_orders_apply_in_registration_order_through_modify() {
        let mut f = FiosOverlays::default();
        let a = f.add(rec(0, 5, "app0:a", "ux0:a")).unwrap();
        let b = f.add(rec(0, 1, "app0:b", "ux0:b")).unwrap();
        // Moving b up to a's order keeps a first: a registered first.
        assert_eq!(f.modify(b, rec(0, 5, "app0:b", "ux0:b")), Ok(()));
        let ids: Vec<i32> = f.in_orders(0, 255).map(|o| o.id).collect();
        assert_eq!(ids, vec![a, b]);
    }

    #[test]
    fn invalid_records_are_rejected_without_touching_the_registry() {
        let mut f = FiosOverlays::default();
        let a = f.add(rec(0, 0, "app0:a", "ux0:a")).unwrap();
        for bad in [
            rec(4, 0, "app0:x", "ux0:x"),
            rec(0, 0, "", "ux0:x"),
            rec(0, 0, "app0:x", ""),
            rec(0, 0, "..", "ux0:x"),
            rec(0, 0, "app0:x", "/"),
        ] {
            assert_eq!(f.add(bad.clone()), None);
            assert_eq!(f.modify(a, bad), Err(FiosOverlayModifyError::Invalid));
        }
        assert_eq!(f.in_orders(0, 255).count(), 1);
        assert_eq!(f.get(a).map(|o| o.dst.as_str()), Some("app0:a"));
        assert_eq!(
            f.modify(0x1234, rec(0, 0, "app0:x", "ux0:x")),
            Err(FiosOverlayModifyError::NotFound)
        );
    }

    #[test]
    fn matching_normalizes_dot_dot_and_backslashes() {
        assert_eq!(normalize_overlay_path("ux0:a/../b"), "ux0:b");
        assert_eq!(normalize_overlay_path("ux0:/a/./b"), "ux0:/a/b");
        assert_eq!(normalize_overlay_path("ux0:../b"), "ux0:b");
        assert_eq!(normalize_overlay_path(r"ux0:a\b"), "ux0:a/b");
        // A `..` cannot carry a path into an overlay it does not belong to,
        // nor out of one it does.
        assert_eq!(strip_path_prefix("app0:data/../secret", "app0:data"), None);
        assert_eq!(
            strip_path_prefix("app0:data/sub/../file", "app0:data").as_deref(),
            Some("/file")
        );
        assert_eq!(
            strip_path_prefix(r"app0:data\file", "app0:data").as_deref(),
            Some("/file")
        );
        assert_eq!(
            strip_path_prefix("app0:data/file", r"app0:data\sub\..").as_deref(),
            Some("/file")
        );
    }
}
