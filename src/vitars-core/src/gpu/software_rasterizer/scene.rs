use super::*;
use crate::capture::{BoundTexture, Draw, Scene};
use std::collections::HashMap;
use std::sync::Arc;
/// One locatable object in a captured scene: the draws that share a model-to-world
/// placement, and where that placement puts them.
///
/// See [`locate_scene`] for why this is worth having.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjectLoc {
    /// A stable identity for this object across frames: a hash of its OBJECT-SPACE
    /// geometry (each contributing draw's vertex and index bytes).
    ///
    /// The draw index cannot serve as an identity. A scene's draw list is rebuilt
    /// every frame and its length changes as things come into view, so "draw 13" is a
    /// different object one frame later - and a delta computed against it reports
    /// enormous motion for a world that barely moved. A rigid object's vertex buffer,
    /// by contrast, is in object space and does not change as the object moves: only
    /// its world matrix does, which is exactly the quantity being measured.
    pub id: u64,
    /// Indices into [`Scene::draws`] of every draw at this placement.
    pub draws: Vec<usize>,
    /// The model-to-world translation these draws share - the object's world
    /// position, straight out of the vertex program's reflected world matrix.
    pub world: [f32; 3],
    /// The object's HEADING: the compass bearing, in degrees, of its local +X and
    /// local +Z axes after the world matrix rotates them, measured in the world XZ
    /// plane. `None` for a degenerate (non-rotating) matrix.
    ///
    /// Position alone makes steering an integration problem: to learn which way a
    /// vehicle is pointing you have to drive it and watch where it ends up, which
    /// takes long enough that it drives into something first, and the answer is
    /// contaminated by the turn it made getting there. The rotation is already in the
    /// same matrix as the translation, so the heading is a direct reading taken in one
    /// frame. Both axes are reported because which one a given mesh calls "forward" is
    /// a property of that mesh, and the difference is a constant that cancels the
    /// moment you compare two readings.
    pub heading: Option<[f32; 2]>,
    /// Screen-space bounding box `[min_x, min_y, max_x, max_y]` over every projected
    /// vertex, in the requested raster size. `None` when nothing projected in front
    /// of the eye (entirely off-camera or behind it).
    pub screen: Option<[f32; 4]>,
    /// Centre of `screen`, for the common "where is it on screen" question.
    pub centroid: Option<[f32; 2]>,
    /// Mean projected view distance (the clip `w`) - how far from the camera it is.
    pub distance: Option<f32>,
    pub triangles: usize,
    /// This placement's draws are shader-expanded sprite records, so `screen` locates
    /// the sprite CENTRES and not a rasterized shape. Flagged rather than dropped:
    /// the centres are still where the object is.
    pub sprites: bool,
}

/// Where every object in a captured scene is, in world and on screen.
///
/// # Why this exists
/// An agent driving a game through this emulator is otherwise blind. It can take a
/// screenshot, but "the car is a few pixels left of the concrete circle" is not a
/// quantity - it cannot be compared, asserted on, or fed back into the next input, so
/// every navigation decision needs a human to look at a PNG. That is the slowest step
/// in the whole loop and it is what keeps a playthrough from running unattended.
///
/// The position is already in the capture and needs no reverse engineering at all:
/// [`Draw::world`] is the model-to-world matrix reflected from the vertex program, so
/// its translation column IS the object's world position, and the draw's MVP projects
/// it to exactly where the renderer puts it. Grouping draws by that placement turns a
/// scene of hundreds of draws into the handful of OBJECTS the frame actually contains
/// - one of which is the thing the player is steering.
///
/// This deliberately does not try to name anything. Which group is the player is a
/// title-specific fact, and the way to establish it is behavioural: hold the throttle,
/// see which world position moves. That belongs in a playbook, not in the engine.
///
impl Scene {
    /// Triangles this scene draws through a model-to-world matrix, i.e. how much WORLD
    /// it contains. Zero for a composite, a HUD pass or a fullscreen post pass, whose
    /// geometry is emitted straight in clip or pixel space.
    ///
    /// This is what lets [`Capture::world_scene`](crate::capture::Capture::world_scene)
    /// pick the world pass out of a multi-pass frame by content rather than by order.
    /// The same [`interpret_draw`] classification every observer here uses decides it,
    /// so "the scene `locate` reports on" and "the scene selected" can never disagree.
    pub fn world_triangles(&self) -> usize {
        self.draws
            .iter()
            .filter(|d| matches!(interpret_draw(d).space, Space::Mvp(_)))
            .map(triangle_count)
            .sum()
    }
}

/// `width`/`height` are the raster size the screen coordinates are expressed in.
pub fn locate_scene(scene: &Scene, width: u32, height: u32) -> Vec<ObjectLoc> {
    // Group by quantized world translation. Millimetre buckets: fine enough that two
    // genuinely distinct objects never merge, coarse enough that float noise in a
    // shared placement does not split one object into several.
    let key_of = |w: [f32; 3]| {
        [
            (w[0] * 1000.0).round() as i64,
            (w[1] * 1000.0).round() as i64,
            (w[2] * 1000.0).round() as i64,
        ]
    };
    let mut groups: HashMap<[i64; 3], ObjectLoc> = HashMap::new();
    for (di, d) in scene.draws.iter().enumerate() {
        let interp = interpret_draw(d);
        let Space::Mvp(mvp) = interp.space else {
            continue;
        };
        let stride = d.vertex_stride.max(1) as usize;
        let nverts = d.vertices.len() / stride;
        if nverts == 0 {
            continue;
        }
        // Column-major 4x4: columns 0..2 are the rotated basis vectors, column 3 the
        // translation.
        let world = [d.world[12], d.world[13], d.world[14]];
        // Bearing of each in-plane basis axis, in the same convention the pad's polar
        // stick directive uses: 0 along world +X, increasing toward world -Z.
        let bearing = |x: f32, z: f32| -> f32 { (-z).atan2(x).to_degrees() };
        let ax = [d.world[0], d.world[2]];
        let az = [d.world[8], d.world[10]];
        let heading = if ax[0].hypot(ax[1]) > 1e-6 && az[0].hypot(az[1]) > 1e-6 {
            Some([bearing(ax[0], ax[1]), bearing(az[0], az[1])])
        } else {
            None
        };
        let mut bbox = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut wsum = 0.0f64;
        let mut wcount = 0usize;
        // The same viewport the picture is drawn through, so a reported bounding box is where
        // the draw actually lands rather than where it would land on the whole target.
        let vp = viewport_raster_rect(d, width, height, 1.0);
        for i in 0..nverts {
            let v = decode_vertex(d, &interp.layout, i);
            let Some(p) = project(&v, &Space::Mvp(mvp), width, height, 1.0, vp) else {
                continue;
            };
            bbox[0] = bbox[0].min(p[0]);
            bbox[1] = bbox[1].min(p[1]);
            bbox[2] = bbox[2].max(p[0]);
            bbox[3] = bbox[3].max(p[1]);
            // `project` returns 1/w in slot 3; the view distance is its reciprocal.
            if p[3] > 0.0 {
                wsum += (1.0 / p[3]) as f64;
                wcount += 1;
            }
        }
        // FNV-1a over the draw's object-space geometry: the identity that survives the
        // draw list being rebuilt. Folded in per draw so a multi-draw object's id
        // covers all of its parts.
        let mut geo: u64 = 0xcbf2_9ce4_8422_2325;
        for b in d.vertices.iter().chain(d.indices.iter()) {
            geo ^= *b as u64;
            geo = geo.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let e = groups.entry(key_of(world)).or_insert_with(|| ObjectLoc {
            id: 0,
            draws: Vec::new(),
            world,
            heading,
            screen: None,
            centroid: None,
            distance: None,
            triangles: 0,
            sprites: false,
        });
        e.draws.push(di);
        // Commutative fold, so the id does not depend on the order draws were visited.
        e.id ^= geo;
        e.triangles += triangle_count(d);
        e.sprites |= d.shader_expanded;
        if wcount > 0 {
            let mean = (wsum / wcount as f64) as f32;
            e.distance = Some(match e.distance {
                Some(prev) => (prev + mean) * 0.5,
                None => mean,
            });
            e.screen = Some(match e.screen {
                Some(b) => [
                    b[0].min(bbox[0]),
                    b[1].min(bbox[1]),
                    b[2].max(bbox[2]),
                    b[3].max(bbox[3]),
                ],
                None => bbox,
            });
        }
    }
    let mut out: Vec<ObjectLoc> = groups.into_values().collect();
    for o in &mut out {
        o.draws.sort_unstable();
        o.centroid = o.screen.map(|b| [(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5]);
    }
    // Lowest draw index first, so the ordering is the scene's own submission order and
    // stays stable frame to frame - which is what makes two `locate`s comparable.
    out.sort_by_key(|o| o.draws.first().copied().unwrap_or(usize::MAX));
    out
}

/// How much a scene's coordinate ORIGIN moved between two [`locate_scene`] reports, and
/// how much of the scene agreed about it.
///
/// # Why this is not optional
/// The matrix a title calls "model to world" need not be measured from a fixed origin. On
/// one retail racer it is measured from a frame that travels with the camera - so while the
/// player drives, EVERY static object's reported position changes by the same vector, and
/// the player's own barely changes at all. Read naively that says the scenery is flying
/// past a stationary car, which inverts the one question a navigator asks. Worse, it is
/// not visibly wrong: the numbers are smooth, plausible, and self-consistent.
///
/// The scene itself supplies the correction. Most of what is in view is bolted down, so
/// the MODAL displacement across id-matched objects is the origin's own motion, and
/// subtracting it leaves true world motion. It is a mode rather than a mean because a
/// mean is dragged by the very objects being measured against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OriginDrift {
    /// The displacement of the coordinate origin, in the later report's units.
    pub delta: [f32; 3],
    /// How many matched objects agreed with `delta` (within `tol`).
    pub agreed: usize,
    /// How many objects were matched between the two reports at all.
    pub matched: usize,
}

impl OriginDrift {
    /// Whether the estimate can be trusted: a clear majority of a non-trivial sample
    /// agreed. A scene cut, or a frame in which almost everything genuinely moves, gives
    /// no majority - and then the honest answer is "unknown", not a plausible vector.
    pub fn reliable(&self) -> bool {
        self.matched >= 8 && self.agreed * 2 > self.matched
    }
}

/// The most common displacement in a set, and how many agreed with it.
///
/// A MODE rather than a mean, because a mean is dragged by the very objects being measured
/// against it. Found by taking the member with the most neighbours within `tol` and then
/// averaging that cluster - O(n^2) over a few hundred items, which is nothing, and it needs
/// no bin alignment (a histogram splits one cluster across two bins whenever it straddles
/// an edge).
pub(super) fn modal_shift(deltas: &[[f32; 3]], tol: f32) -> Option<([f32; 3], usize)> {
    if deltas.is_empty() {
        return None;
    }
    let near = |a: &[f32; 3], b: &[f32; 3]| {
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() <= tol
    };
    let mut best = (0usize, 0usize);
    for (i, a) in deltas.iter().enumerate() {
        let n = deltas.iter().filter(|b| near(a, b)).count();
        if n > best.1 {
            best = (i, n);
        }
    }
    let centre = deltas[best.0];
    let mut sum = [0f64; 3];
    let mut n = 0usize;
    for b in deltas.iter().filter(|b| near(&centre, b)) {
        for k in 0..3 {
            sum[k] += b[k] as f64;
        }
        n += 1;
    }
    Some((
        [
            (sum[0] / n as f64) as f32,
            (sum[1] / n as f64) as f32,
            (sum[2] / n as f64) as f32,
        ],
        n,
    ))
}

/// Estimate the coordinate-origin displacement between two [`locate_scene`] reports.
/// `tol` is the world distance within which two displacements count as the same.
/// Returns `None` when nothing could be matched.
pub fn origin_drift(prev: &[ObjectLoc], now: &[ObjectLoc], tol: f32) -> Option<OriginDrift> {
    // Match by GEOMETRY id, and among same-id candidates (a row of identical cones) take
    // the nearest - over a short span nothing outruns its own spacing.
    let mut deltas: Vec<[f32; 3]> = Vec::new();
    for o in now {
        let best = prev
            .iter()
            .filter(|p| p.id == o.id)
            .map(|p| {
                let d = [
                    o.world[0] - p.world[0],
                    o.world[1] - p.world[1],
                    o.world[2] - p.world[2],
                ];
                (d, d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
            })
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        if let Some((d, _)) = best {
            deltas.push(d);
        }
    }
    let (delta, agreed) = modal_shift(&deltas, tol)?;
    Some(OriginDrift {
        delta,
        agreed,
        matched: deltas.len(),
    })
}

/// One 2D drawn thing in a captured scene: where it is ON SCREEN, and an identity that
/// survives it moving.
///
/// # Why 3D locating cannot cover this
/// [`locate_scene`] needs a model-to-world matrix, and a 2D title has none: a sprite's
/// POSITION lives in its vertex data, in screen pixels. That breaks both halves of the 3D
/// approach at once - there is no placement to group by, and the geometry hash that gives a
/// 3D mesh its stable identity changes every single time a sprite moves, because the
/// geometry IS the position.
///
/// So identity comes from what does not change: the bound texture, the REGION of it this
/// quad samples, and the quad's size. That is exactly what makes one sprite in an atlas
/// distinguishable from another - two draws sampling different parts of the same sheet are
/// different sprites, and the same sprite drawn a hundred pixels along is the same sprite.
#[derive(Clone, Debug, PartialEq)]
pub struct SpriteLoc {
    pub id: u64,
    /// The draw this came from. One entry per draw: a 2D pass is normally one quad or one
    /// batch, and merging batches would throw away the positions that are the point.
    pub draw: usize,
    /// Screen bounding box `[min_x, min_y, max_x, max_y]` in the requested raster size.
    pub bbox: [f32; 4],
    pub centroid: [f32; 2],
    pub size: [f32; 2],
    pub triangles: usize,
    /// Whether the draw sampled a texture at all (an untextured 2D fill - a bar, a fade -
    /// has no atlas region, so its identity rests on shape alone and is weaker).
    pub textured: bool,
}

/// Where every 2D drawn thing in a captured scene is on screen. See [`SpriteLoc`].
///
/// `width`/`height` are the raster size the coordinates are expressed in.
pub fn locate_sprites(scene: &Scene, width: u32, height: u32) -> Vec<SpriteLoc> {
    let mut out = Vec::new();
    for (di, d) in scene.draws.iter().enumerate() {
        if triangle_count(d) == 0 {
            continue;
        }
        let interp = interpret_draw(d);
        // 3D draws belong to `locate_scene`; a shader-expanded stream has no primitive here.
        if matches!(interp.space, Space::Mvp(_)) || interp.skip {
            continue;
        }
        let stride = d.vertex_stride.max(1) as usize;
        let nverts = d.vertices.len() / stride;
        if nverts == 0 {
            continue;
        }
        let mut bbox = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut uv = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut seen = 0usize;
        // As in `locate_scene`: a sprite's reported rectangle is where the viewport puts it.
        let vp = viewport_raster_rect(d, width, height, 1.0);
        for i in 0..nverts {
            let v = decode_vertex(d, &interp.layout, i);
            if let Some(p) = project(&v, &interp.space, width, height, 1.0, vp) {
                bbox[0] = bbox[0].min(p[0]);
                bbox[1] = bbox[1].min(p[1]);
                bbox[2] = bbox[2].max(p[0]);
                bbox[3] = bbox[3].max(p[1]);
                seen += 1;
            }
            if interp.layout.uv_off.is_some() {
                uv[0] = uv[0].min(v.uv[0]);
                uv[1] = uv[1].min(v.uv[1]);
                uv[2] = uv[2].max(v.uv[0]);
                uv[3] = uv[3].max(v.uv[1]);
            }
        }
        if seen == 0 {
            continue;
        }
        let size = [bbox[2] - bbox[0], bbox[3] - bbox[1]];
        // Identity: the texture, the atlas region, and the shape - all of which are
        // properties of the sprite rather than of where it currently is. Quantized so
        // sub-pixel jitter in a scrolling layer does not split one sprite into two.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            for b in v.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let textured = d.albedo().is_some() && interp.layout.uv_off.is_some();
        // The BINDING, not the snapshot: see `tex_binding_key`. A sprite has to match itself
        // across frames, and every frame snapshots the atlas into a different buffer.
        mix(d.albedo().map(tex_binding_key).unwrap_or(0));
        for c in uv {
            mix(if c.is_finite() {
                (c * 4096.0).round() as i64 as u64
            } else {
                0
            });
        }
        mix((size[0].round() as i64 as u64) << 32 | size[1].round() as i64 as u64);
        mix(d.index_count as u64);
        out.push(SpriteLoc {
            id: h,
            draw: di,
            bbox,
            centroid: [(bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5],
            size,
            triangles: triangle_count(d),
            textured,
        });
    }
    out
}

/// How much a 2D scene SCROLLED between two [`locate_sprites`] reports.
///
/// The same problem the 3D path has, in screen space: when the camera pans, every
/// background sprite moves and the player - which the camera is following - appears not to.
/// Reported in pixels, from the modal displacement of id-matched sprites.
pub fn scroll_drift(prev: &[SpriteLoc], now: &[SpriteLoc], tol: f32) -> Option<OriginDrift> {
    let mut deltas: Vec<[f32; 3]> = Vec::new();
    for s in now {
        let best = prev
            .iter()
            .filter(|p| p.id == s.id)
            .map(|p| {
                let d = [
                    s.centroid[0] - p.centroid[0],
                    s.centroid[1] - p.centroid[1],
                    0.0,
                ];
                (d, d[0] * d[0] + d[1] * d[1])
            })
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        if let Some((d, _)) = best {
            deltas.push(d);
        }
    }
    let (delta, agreed) = modal_shift(&deltas, tol)?;
    Some(OriginDrift {
        delta,
        agreed,
        matched: deltas.len(),
    })
}

/// A sprite's motion on screen with the scene's scroll removed, and its magnitude.
/// Matched against the scroll-corrected expected position, for the same reason
/// [`world_motion`] is.
pub fn sprite_motion(
    prev: &[SpriteLoc],
    now: &SpriteLoc,
    scroll: [f32; 3],
) -> Option<([f32; 2], f32)> {
    let expect = [now.centroid[0] - scroll[0], now.centroid[1] - scroll[1]];
    prev.iter()
        .filter(|p| p.id == now.id)
        .map(|p| {
            let d = [expect[0] - p.centroid[0], expect[1] - p.centroid[1]];
            (d, (d[0] * d[0] + d[1] * d[1]).sqrt())
        })
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
}

/// One object's motion through the WORLD between two [`locate_scene`] reports: the
/// displacement with the origin's own drift removed, and its magnitude. `None` when the
/// object was not in the earlier report.
///
/// Matching is done against the DRIFT-CORRECTED expected position, which matters as soon
/// as a title repeats a mesh. A row of identical fence posts shares one geometry id, so
/// candidates can only be told apart by position - and if the origin drifted 23 units
/// while the posts stand 20 apart, matching on raw proximity pairs each post with its
/// NEIGHBOUR and reports the whole fence as moving. Removing the drift first puts every
/// static object back on top of its own previous position, where the nearest candidate is
/// itself.
pub fn world_motion(
    prev: &[ObjectLoc],
    now: &ObjectLoc,
    drift: [f32; 3],
) -> Option<([f32; 3], f32)> {
    let expect = [
        now.world[0] - drift[0],
        now.world[1] - drift[1],
        now.world[2] - drift[2],
    ];
    prev.iter()
        .filter(|p| p.id == now.id)
        .map(|p| {
            let d = [
                expect[0] - p.world[0],
                expect[1] - p.world[1],
                expect[2] - p.world[2],
            ];
            (d, (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt())
        })
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
}

/// The orthographic top-down window a [`WorldMap`] covers, and the transform between
/// world XZ and map pixels.
///
/// Screen convention: +X is right, world -Z is UP the image. That is the same frame the
/// pad's polar stick directive and [`ObjectLoc::heading`] use (bearing 0 along world +X,
/// increasing toward world -Z), so a bearing read off the map is directly a bearing to
/// command - no per-title sign to rediscover.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapView {
    /// World-space window in the XZ plane: `[min_x, min_z, max_x, max_z]`.
    pub extent: [f32; 4],
    pub width: u32,
    pub height: u32,
}

impl MapView {
    /// World units per pixel, `[x, z]`.
    pub fn scale(&self) -> [f32; 2] {
        [
            (self.extent[2] - self.extent[0]) / self.width.max(1) as f32,
            (self.extent[3] - self.extent[1]) / self.height.max(1) as f32,
        ]
    }

    /// Map pixel (may be fractional or outside the image) for a world XZ position.
    /// Image Y grows DOWNWARD, so the most negative Z is at the top of the image.
    pub fn pixel_of(&self, wx: f32, wz: f32) -> [f32; 2] {
        let s = self.scale();
        [(wx - self.extent[0]) / s[0], (wz - self.extent[1]) / s[1]]
    }

    /// The world XZ position at a map pixel centre - the inverse of [`Self::pixel_of`].
    /// This is what makes the map a measuring instrument: a feature spotted at pixel
    /// (px, py) has an exact world coordinate to steer toward.
    pub fn world_of(&self, px: f32, py: f32) -> [f32; 2] {
        let s = self.scale();
        [self.extent[0] + px * s[0], self.extent[1] + py * s[1]]
    }
}

/// A top-down orthographic render of a captured scene's world geometry, with the height
/// of the topmost surface at every pixel.
///
/// # Why this exists
/// [`locate_scene`] answers "where is each OBJECT", which is enough to steer a vehicle
/// and to tell a moving thing from scenery. It cannot answer the two questions that
/// actually block a playthrough of a driving tutorial:
///
/// - **Where is the route?** On this title the trail the tutorial asks you to follow is
///   painted into the GROUND TEXTURE. It is not an object, has no placement matrix, and
///   so does not appear in a `locate` report at all. It does appear in a top-down render,
///   at a pixel this view converts straight back to a world coordinate.
/// - **What will I hit?** Internal railings and benches are what a hand-guessed waypoint
///   ring catches on. They are a metre of extra height over the ground, which
///   [`Self::top_y`] measures per pixel, so an obstacle is a reading rather than a
///   surprise.
///
/// The projection needs no reverse engineering: [`Draw::world`] is the reflected
/// model-to-world matrix, so transforming the object-space vertices by it gives true
/// world positions, and the ortho projection is ours to choose. Only 3D (`Mvp`) draws
/// take part - a 2D overlay has no world position to place.
pub struct WorldMap {
    pub view: MapView,
    /// The rendered image (same shading as the ordinary software render, so the ground
    /// markings look as they do in-game).
    pub fb: Framebuffer,
    /// World Y of the topmost surface at each pixel, row-major, `f32::NAN` where no
    /// geometry covered the pixel. A bird's-eye view keeps the HIGHEST surface, so this
    /// is a height field: ground where the pixel is open, higher where something stands
    /// on it.
    pub top_y: Vec<f32>,
}

impl WorldMap {
    /// The topmost surface height at a world XZ position, or `None` when that position is
    /// outside the view or no geometry covered it.
    pub fn height_at(&self, wx: f32, wz: f32) -> Option<f32> {
        let p = self.view.pixel_of(wx, wz);
        if p[0] < 0.0 || p[1] < 0.0 {
            return None;
        }
        let (x, y) = (p[0] as u32, p[1] as u32);
        if x >= self.fb.width || y >= self.fb.height {
            return None;
        }
        let h = self.top_y[(y * self.fb.width + x) as usize];
        if h.is_nan() { None } else { Some(h) }
    }

    /// The most common covered height, quantized to `bucket` world units - the ground
    /// level of the mapped area. Taken as a mode rather than a mean or a minimum because
    /// a scene contains both a large flat drivable surface and a few tall things, and it
    /// is the flat surface that defines "ground".
    pub fn ground_level(&self, bucket: f32) -> Option<f32> {
        let bucket = if bucket > 0.0 { bucket } else { 1.0 };
        let mut hist: HashMap<i64, u32> = HashMap::new();
        for h in self.top_y.iter().filter(|h| !h.is_nan()) {
            *hist.entry((h / bucket).round() as i64).or_insert(0) += 1;
        }
        hist.into_iter()
            .max_by_key(|(_, n)| *n)
            .map(|(k, _)| k as f32 * bucket)
    }

    /// An ASCII height field over `cols` x `rows` cells: a machine-readable obstacle map
    /// to plan a route against, in the same orientation as the image.
    ///
    /// A cell reports the MAXIMUM height in it, because for navigation the worst case in
    /// a cell is what matters. Legend, relative to `ground` (see [`Self::ground_level`]):
    /// `' '` nothing mapped, `'.'` at ground, `':'` up to `step`, `'+'` up to `4*step`,
    /// `'#'` higher. `step` is the height a vehicle can be expected to ignore - a kerb -
    /// so `.` and `:` are drivable and `+`/`#` are things to go around.
    pub fn height_grid(&self, cols: u32, rows: u32, ground: f32, step: f32) -> String {
        let (cols, rows) = (cols.max(1), rows.max(1));
        let step = if step > 0.0 { step } else { 1.0 };
        let mut out = String::with_capacity(((cols + 1) * rows) as usize);
        for r in 0..rows {
            for c in 0..cols {
                // Cell -> pixel span. Integer division deliberately: every pixel belongs
                // to exactly one cell, so nothing is sampled twice or missed.
                let x0 = c * self.fb.width / cols;
                let x1 = ((c + 1) * self.fb.width / cols)
                    .max(x0 + 1)
                    .min(self.fb.width);
                let y0 = r * self.fb.height / rows;
                let y1 = ((r + 1) * self.fb.height / rows)
                    .max(y0 + 1)
                    .min(self.fb.height);
                let mut peak = f32::NEG_INFINITY;
                for y in y0..y1 {
                    for x in x0..x1 {
                        let h = self.top_y[(y * self.fb.width + x) as usize];
                        if !h.is_nan() && h > peak {
                            peak = h;
                        }
                    }
                }
                out.push(if peak == f32::NEG_INFINITY {
                    ' '
                } else {
                    let d = peak - ground;
                    if d <= step * 0.5 {
                        '.'
                    } else if d <= step {
                        ':'
                    } else if d <= step * 4.0 {
                        '+'
                    } else {
                        '#'
                    }
                });
            }
            out.push('\n');
        }
        out
    }

    /// How the mapped surface heights are distributed, as `(height, pixel_count)` bins of
    /// `bucket` world units, tallest first.
    ///
    /// This is the instrument that turns "pick a ceiling" from a guess into a reading. A
    /// scene with a drivable floor and a roof over part of it shows as two dense bands
    /// with a gap; a scene whose sky writes depth shows one enormous band far above
    /// everything else. Without it, a map that came out wrong looks exactly like a map of
    /// somewhere uninteresting.
    pub fn height_bins(&self, bucket: f32) -> Vec<(f32, u32)> {
        let bucket = if bucket > 0.0 { bucket } else { 1.0 };
        let mut hist: HashMap<i64, u32> = HashMap::new();
        for h in self.top_y.iter().filter(|h| !h.is_nan()) {
            *hist.entry((h / bucket).floor() as i64).or_insert(0) += 1;
        }
        let mut v: Vec<(f32, u32)> = hist
            .into_iter()
            .map(|(k, n)| (k as f32 * bucket, n))
            .collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.1));
        v
    }

    /// Stamp a hollow square marker into the image at a world position, so a rendered map
    /// carries the player's own location and the waypoints being steered to. `size` is the
    /// marker's half-extent in pixels.
    pub fn mark(&mut self, wx: f32, wz: f32, size: i32, rgb: [u8; 3]) {
        let p = self.view.pixel_of(wx, wz);
        let (cx, cy) = (p[0] as i32, p[1] as i32);
        let (w, h) = (self.fb.width as i32, self.fb.height as i32);
        for dy in -size..=size {
            for dx in -size..=size {
                // Outline only: a filled marker hides the very thing it points at.
                if dx.abs() != size && dy.abs() != size {
                    continue;
                }
                let (x, y) = (cx + dx, cy + dy);
                if x < 0 || y < 0 || x >= w || y >= h {
                    continue;
                }
                let i = ((y * w + x) * 4) as usize;
                self.fb.rgba[i..i + 3].copy_from_slice(&rgb);
                self.fb.rgba[i + 3] = 255;
            }
        }
    }
}

/// The world XZ extent of a scene's 3D geometry, robust to a skybox.
///
/// `keep` is the central fraction of vertices to cover (e.g. 0.98). A skydome or a
/// distant backdrop is a handful of vertices spanning kilometres, so a strict min/max
/// puts the playable area in four pixels; taking a percentile instead lets vertex DENSITY
/// decide, and the surface a game tessellates most is the one it is played on. Returns
/// `None` for a scene with no 3D draws.
pub fn world_extent(scene: &Scene, keep: f32) -> Option<[f32; 4]> {
    let mut xs: Vec<f32> = Vec::new();
    let mut zs: Vec<f32> = Vec::new();
    for d in &scene.draws {
        if !is_map_surface(d) {
            continue;
        }
        let interp = interpret_draw(d);
        let stride = d.vertex_stride.max(1) as usize;
        let nverts = d.vertices.len() / stride;
        for i in 0..nverts {
            let v = decode_vertex(d, &interp.layout, i);
            let w = transform(&d.world, v.pos[0], v.pos[1], v.pos[2]);
            if w[0].is_finite() && w[2].is_finite() {
                xs.push(w[0]);
                zs.push(w[2]);
            }
        }
    }
    if xs.is_empty() {
        return None;
    }
    let keep = keep.clamp(0.01, 1.0);
    let cut = ((1.0 - keep) * 0.5 * xs.len() as f32) as usize;
    let pick = |mut v: Vec<f32>| -> (f32, f32) {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        (
            v[cut.min(v.len() - 1)],
            v[(v.len() - 1 - cut).min(v.len() - 1)],
        )
    };
    let (x0, x1) = pick(xs);
    let (z0, z1) = pick(zs);
    // A degenerate axis (everything at one X) would divide by zero in the transform.
    let pad = |a: f32, b: f32| {
        if (b - a).abs() < 1e-3 {
            (a - 1.0, b + 1.0)
        } else {
            (a, b)
        }
    };
    let (x0, x1) = pad(x0, x1);
    let (z0, z1) = pad(z0, z1);
    Some([x0, z0, x1, z1])
}

/// A traversability mask over a [`WorldMap`]: which pixels a ground vehicle could stand
/// on, with room to spare.
///
/// Derived from the map's height field by SLOPE rather than by absolute height, because
/// absolute height cannot tell a ramp from a wall - a driveable slope and a kerb differ in
/// how fast the surface rises, not in where it ends up. Anything unmapped is impassable:
/// a hole in the map is a place nothing is known about, and routing through it would be
/// routing through a guess.
pub struct Traversable {
    pub width: u32,
    pub height: u32,
    /// Row-major, `true` where a vehicle of the requested clearance fits.
    pub open: Vec<bool>,
}

impl Traversable {
    /// Build the mask. `rise` is the largest height difference between neighbouring
    /// pixels that still counts as drivable ground - a slope limit in world units per
    /// map pixel. `clearance` erodes the result by that many pixels, so a route planned
    /// on it keeps a body's width away from what it must not touch; 0 hugs the walls.
    pub fn from_map(map: &WorldMap, rise: f32, clearance: u32) -> Traversable {
        let (w, h) = (map.fb.width, map.fb.height);
        let at = |x: u32, y: u32| -> f32 { map.top_y[(y * w + x) as usize] };
        let mut open = vec![false; (w * h) as usize];
        for y in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                let c = at(x, y);
                if c.is_nan() {
                    continue;
                }
                // A rise to ANY 4-neighbour that exceeds the limit makes this a lip, a
                // kerb or the foot of a wall - all of which stop a vehicle.
                let ok =
                    [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
                        .iter()
                        .all(|&(nx, ny)| {
                            let n = at(nx, ny);
                            !n.is_nan() && (n - c).abs() <= rise
                        });
                open[(y * w + x) as usize] = ok;
            }
        }
        // Erode. Done as `clearance` single-pixel passes: a Chebyshev erosion by N, which
        // is what "keep N pixels away from anything blocked" means.
        for _ in 0..clearance {
            let prev = open.clone();
            for y in 0..h {
                for x in 0..w {
                    let i = (y * w + x) as usize;
                    if !prev[i] {
                        continue;
                    }
                    let edge = x == 0 || y == 0 || x + 1 >= w || y + 1 >= h;
                    let blocked_neighbour = !edge
                        && [
                            (x - 1, y - 1),
                            (x, y - 1),
                            (x + 1, y - 1),
                            (x - 1, y),
                            (x + 1, y),
                            (x - 1, y + 1),
                            (x, y + 1),
                            (x + 1, y + 1),
                        ]
                        .iter()
                        .any(|&(nx, ny)| !prev[(ny * w + nx) as usize]);
                    if edge || blocked_neighbour {
                        open[i] = false;
                    }
                }
            }
        }
        Traversable {
            width: w,
            height: h,
            open,
        }
    }

    /// The mask as an RGBA image: open ground pale, blocked dark.
    ///
    /// A planner whose input cannot be looked at is a planner whose failures are all
    /// mysterious. "No route" and "a route straight through a fence" have the same cause -
    /// the mask disagreeing with the world - and one glance at this settles which.
    pub fn to_rgba(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.open.len() * 4);
        for o in &self.open {
            let v = if *o { 220u8 } else { 25u8 };
            out.extend_from_slice(&[v, v, v, 255]);
        }
        out
    }

    pub fn is_open(&self, x: i64, y: i64) -> bool {
        x >= 0
            && y >= 0
            && (x as u32) < self.width
            && (y as u32) < self.height
            && self.open[(y as u32 * self.width + x as u32) as usize]
    }

    /// How much of the mask is open, as a fraction - a sanity reading for the caller. A
    /// mask that came out at 0.01 means the slope limit or clearance is wrong, and a route
    /// failure is then a configuration problem rather than a walled-off destination.
    pub fn open_fraction(&self) -> f32 {
        if self.open.is_empty() {
            return 0.0;
        }
        self.open.iter().filter(|o| **o).count() as f32 / self.open.len() as f32
    }

    /// The nearest pixel to `(x, y)` within `radius` that satisfies `ok`, or `None`.
    ///
    /// Endpoints need this: a vehicle's own centre often sits on a pixel the mask calls
    /// blocked (it is pressed against a kerb, or the clearance erosion clipped it), and
    /// refusing to plan from where the player actually is would make the planner useless
    /// exactly when it is needed. Callers pass an `ok` stricter than "open" - see
    /// [`plan_route`], which requires the pixel to be REACHABLE, because the flat top of a
    /// wall is open ground that happens to be an island.
    pub fn nearest(
        &self,
        x: i64,
        y: i64,
        radius: u32,
        ok: impl Fn(i64, i64) -> bool,
    ) -> Option<(i64, i64)> {
        if ok(x, y) {
            return Some((x, y));
        }
        for r in 1..=radius as i64 {
            let mut best: Option<((i64, i64), i64)> = None;
            for dy in -r..=r {
                for dx in -r..=r {
                    // The ring at Chebyshev distance r.
                    if dx.abs() != r && dy.abs() != r {
                        continue;
                    }
                    if ok(x + dx, y + dy) {
                        let d2 = dx * dx + dy * dy;
                        if best.is_none_or(|(_, bd)| d2 < bd) {
                            best = Some(((x + dx, y + dy), d2));
                        }
                    }
                }
            }
            if let Some((p, _)) = best {
                return Some(p);
            }
        }
        None
    }
}

/// A route through a [`Traversable`] mask from `from` to `to`, in WORLD coordinates, or
/// `None` when the two are not connected through open ground.
///
/// # Why a planner and not a list of waypoints
/// Waypoints picked by eye off a map encode only what the eye noticed. Every railing,
/// bench and kerb between two of them is an obstacle the route knows nothing about, and
/// the vehicle finds it by driving into it - which is exactly how a hand-guessed ring of
/// waypoints wedges a car six times in one run. The height field already contains those
/// obstacles, so the route should be computed from it.
///
/// The cost field is flooded from the GOAL over the whole mask, and only then is the start
/// chosen - as the nearest pixel that flood actually reached. Snapping first and searching
/// afterwards looks equivalent and is not: a slope test cannot tell the flat top of a wall
/// from the floor, so "nearest open pixel" to a vehicle pressed against a railing can be
/// the top of the railing, and a search from there correctly finds no route at all.
///
/// The path is then simplified by line of sight: a point is dropped while the straight run
/// past it stays on open ground, so the result is the handful of turns the route actually
/// makes rather than one waypoint per pixel.
pub fn plan_route(
    map: &WorldMap,
    mask: &Traversable,
    from: [f32; 2],
    to: [f32; 2],
    snap_radius: u32,
) -> Option<Vec<[f32; 2]>> {
    let w = mask.width as i64;
    let px = |p: [f32; 2]| -> (i64, i64) {
        let q = map.view.pixel_of(p[0], p[1]);
        (q[0].round() as i64, q[1].round() as i64)
    };
    let gp = px(to);
    let goal = mask.nearest(gp.0, gp.1, snap_radius, |x, y| mask.is_open(x, y))?;

    // Dijkstra from the goal over open ground. Costs in thousandths of a pixel so the
    // diagonal step is exact enough as an integer.
    let n = (mask.width * mask.height) as usize;
    let idx = |x: i64, y: i64| -> usize { (y * w + x) as usize };
    let mut dist = vec![u32::MAX; n];
    let mut heap: std::collections::BinaryHeap<(std::cmp::Reverse<u32>, i64, i64)> =
        std::collections::BinaryHeap::new();
    dist[idx(goal.0, goal.1)] = 0;
    heap.push((std::cmp::Reverse(0), goal.0, goal.1));
    while let Some((std::cmp::Reverse(d), x, y)) = heap.pop() {
        if d > dist[idx(x, y)] {
            continue;
        }
        for (dx, dy) in [
            (1i64, 0i64),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ] {
            let (nx, ny) = (x + dx, y + dy);
            if !mask.is_open(nx, ny) {
                continue;
            }
            // No corner-cutting: a diagonal step is legal only when both orthogonal
            // neighbours are open, or the route squeezes through a gap a body cannot.
            if dx != 0 && dy != 0 && !(mask.is_open(x + dx, y) && mask.is_open(x, y + dy)) {
                continue;
            }
            let step = if dx != 0 && dy != 0 { 1414 } else { 1000 };
            let nd = d.saturating_add(step);
            if nd < dist[idx(nx, ny)] {
                dist[idx(nx, ny)] = nd;
                heap.push((std::cmp::Reverse(nd), nx, ny));
            }
        }
    }

    let sp = px(from);
    let reached = |x: i64, y: i64| -> bool { mask.is_open(x, y) && dist[idx(x, y)] != u32::MAX };
    let start = mask.nearest(sp.0, sp.1, snap_radius, reached)?;

    // Walk downhill on the cost field. Guaranteed to terminate at the goal: every open
    // reached pixel except the goal has a neighbour with strictly smaller cost.
    let mut path: Vec<(i64, i64)> = vec![start];
    let mut cur = start;
    while cur != goal {
        let mut best: Option<((i64, i64), u32)> = None;
        for (dx, dy) in [
            (1i64, 0i64),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ] {
            let (nx, ny) = (cur.0 + dx, cur.1 + dy);
            if !reached(nx, ny) {
                continue;
            }
            if dx != 0
                && dy != 0
                && !(mask.is_open(cur.0 + dx, cur.1) && mask.is_open(cur.0, cur.1 + dy))
            {
                continue;
            }
            let d = dist[idx(nx, ny)];
            if best.is_none_or(|(_, bd)| d < bd) {
                best = Some(((nx, ny), d));
            }
        }
        match best {
            Some((p, d)) if d < dist[idx(cur.0, cur.1)] => {
                cur = p;
                path.push(cur);
            }
            // Cannot happen for a reached pixel, but a silent infinite loop here would be
            // far worse than an honest `None`.
            _ => return None,
        }
    }

    // Line of sight, sampled with the SAME rounding a caller walking the route would use.
    // Truncating integer division instead (the first version) samples a line up to a pixel
    // off the real one, which passes a leg that grazes blocked ground.
    let clear = |a: (i64, i64), b: (i64, i64)| -> bool {
        let steps = (b.0 - a.0).abs().max((b.1 - a.1).abs()).max(1);
        (0..=steps).all(|s| {
            let t = s as f64 / steps as f64;
            let x = (a.0 as f64 + (b.0 - a.0) as f64 * t).round() as i64;
            let y = (a.1 as f64 + (b.1 - a.1) as f64 * t).round() as i64;
            mask.is_open(x, y)
        })
    };
    let mut keep: Vec<(i64, i64)> = vec![path[0]];
    let mut i = 0usize;
    while i + 1 < path.len() {
        // The furthest point still in line of sight from the current one.
        let mut j = i + 1;
        let mut best = i + 1;
        while j < path.len() {
            if clear(path[i], path[j]) {
                best = j;
            }
            j += 1;
        }
        keep.push(path[best]);
        i = best;
    }
    Some(
        keep.iter()
            .map(|&(x, y)| {
                let wpt = map.view.world_of(x as f32, y as f32);
                [wpt[0], wpt[1]]
            })
            .collect(),
    )
}

/// Whether a draw is world SURFACE - something a top-down map should show and a vehicle
/// could stand on - rather than an overlay.
///
/// Two exclusions, both of which cost a map its meaning if skipped:
/// - Not 3D (`Mvp`), or a shader-expanded sprite stream: no world placement, or no
///   triangles in the stream to place.
/// - Depth writes disabled. A skydome is the highest geometry in the scene at every
///   single pixel, so a bird's-eye view that includes it is a picture of the inside of
///   the sky and its height field is the sky's. GXM titles draw the sky and other
///   backdrop/overlay passes with `SCE_GXM_DEPTH_WRITE_DISABLED` precisely because they
///   are not surfaces, which makes the guest's own render state the filter - no height
///   threshold to guess, no per-title constant.
pub(super) fn is_map_surface(d: &Draw) -> bool {
    let interp = interpret_draw(d);
    matches!(interp.space, Space::Mvp(_))
        && !interp.skip
        && d.render_state.front_depth_write != SCE_GXM_DEPTH_WRITE_DISABLED
}

/// Where the camera is and which way it looks, recovered from a draw's own
/// world-to-clip matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eye {
    /// Camera position in world coordinates.
    pub pos: [f32; 3],
    /// Unit view direction in world coordinates.
    pub dir: [f32; 3],
    /// Compass bearing of `dir` in the `lang=`/`locate` convention (0 = world +X,
    /// increasing toward world -Z).
    pub bearing: f32,
}

/// Invert a column-major 4x4. `None` when singular.
pub(super) fn invert4(m: &[f32; 16]) -> Option<[f32; 16]> {
    // Cofactor expansion, written out: a general inverse of a projection*view product,
    // which is not affine (its last row is a perspective divide), so the cheap
    // transpose-and-negate trick for rigid transforms does not apply here.
    let mut inv = [0f32; 16];
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15]
        + m[9] * m[7] * m[14]
        + m[13] * m[6] * m[11]
        - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15]
        - m[8] * m[7] * m[14]
        - m[12] * m[6] * m[11]
        + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15]
        + m[8] * m[7] * m[13]
        + m[12] * m[5] * m[11]
        - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14]
        - m[8] * m[6] * m[13]
        - m[12] * m[5] * m[10]
        + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15]
        - m[9] * m[3] * m[14]
        - m[13] * m[2] * m[11]
        + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15]
        + m[8] * m[3] * m[14]
        + m[12] * m[2] * m[11]
        - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15]
        - m[8] * m[3] * m[13]
        - m[12] * m[1] * m[11]
        + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14]
        + m[8] * m[2] * m[13]
        + m[12] * m[1] * m[10]
        - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15]
        + m[5] * m[3] * m[14]
        + m[13] * m[2] * m[7]
        - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15]
        - m[4] * m[3] * m[14]
        - m[12] * m[2] * m[7]
        + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15]
        + m[4] * m[3] * m[13]
        + m[12] * m[1] * m[7]
        - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14]
        - m[4] * m[2] * m[13]
        - m[12] * m[1] * m[6]
        + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11]
        - m[5] * m[3] * m[10]
        - m[9] * m[2] * m[7]
        + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11]
        + m[4] * m[3] * m[10]
        + m[8] * m[2] * m[7]
        - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11]
        - m[4] * m[3] * m[9]
        - m[8] * m[1] * m[7]
        + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10]
        + m[4] * m[2] * m[9]
        + m[8] * m[1] * m[6]
        - m[8] * m[2] * m[5];
    let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if !det.is_finite() || det.abs() < 1e-20 {
        return None;
    }
    for v in inv.iter_mut() {
        *v /= det;
    }
    Some(inv)
}

/// Recover the camera from a scene's world-to-clip matrix.
///
/// # Why this exists
/// Steering needs to know where the vehicle is and which way it points, and the obvious
/// source - an address in guest memory found by diffing two runs - is not dependable:
/// on a real title those matrices live in a per-frame scratch pool, so the slot that
/// tracked the car for two thousand frames silently stops updating and the reading
/// freezes at a plausible value. A controller cannot tell that apart from a car against
/// a wall, and both of this project's driving controllers were fooled by it.
///
/// The camera cannot go stale, because it is reconstructed from the matrix the guest
/// used to draw THIS frame. A chase camera sits behind the vehicle and looks where it is
/// going, so its position and bearing are the vehicle's, to within a car length - which
/// is well inside the width of a road.
///
/// The maths: the matrix `M` maps world to clip, and the eye is the view-space origin,
/// which a perspective projection sends to `(0, 0, c, 0)`. So `[eye; 1]` is parallel to
/// `M^-1 * (0, 0, 1, 0)`, and dehomogenizing that gives the world position exactly. The
/// direction is then the difference between the eye and any unprojected point on the
/// central view ray.
pub fn scene_eye(scene: &Scene) -> Option<Eye> {
    // The world-to-clip matrix SHARED BY THE MOST DRAWS, with triangles only as a tiebreak.
    //
    // A draw's matrix is MODEL-to-clip, so the world's own matrix is the one that many
    // separate draws happen to share - static scenery is dozens of draws with an identity
    // model transform, all carrying the same matrix - while a single articulated MODEL is
    // one or two draws carrying its own. Ranking by TRIANGLES therefore asks "what is the
    // biggest mesh on screen", which is not the same question, and on a retail racer the
    // answer is the player's own ship.
    //
    // MEASURED, and it is why a driving controller went blind for a quarter of the circuit:
    // in enclosed sections less of the track is visible, the player ship's 9,211 triangles
    // out-weigh what is left of the world, and the eye reconstructed from the SHIP's
    // model-to-clip matrix lands 11 units from the origin - in the ship's own frame, where
    // the camera really is 11 units behind it. `camera` then reported (0.70, 3.66, -11.04)
    // while a smaller pass in the same frame carried the true (1247, 154, 1200), and every
    // position, heading and sighting downstream was wrong. `camera --passes` shows both.
    //
    // Counting draws makes the discriminator structural rather than a threshold on world
    // scale: there is no "near the origin" constant here, and nothing per title.
    let mut tally: Vec<([f32; 16], (usize, usize))> = Vec::new();
    for d in &scene.draws {
        let Space::Mvp(m) = interpret_draw(d).space else {
            continue;
        };
        let n = triangle_count(d);
        if n == 0 {
            continue;
        }
        match tally.iter_mut().find(|(k, _)| k == &m) {
            Some((_, c)) => {
                c.0 += 1;
                c.1 += n;
            }
            None => tally.push((m, (1, n))),
        }
    }
    let (m, _) = tally.into_iter().max_by_key(|&(_, c)| c)?;
    let inv = invert4(&m)?;
    let mul = |v: [f32; 4]| -> [f32; 4] {
        [
            inv[0] * v[0] + inv[4] * v[1] + inv[8] * v[2] + inv[12] * v[3],
            inv[1] * v[0] + inv[5] * v[1] + inv[9] * v[2] + inv[13] * v[3],
            inv[2] * v[0] + inv[6] * v[1] + inv[10] * v[2] + inv[14] * v[3],
            inv[3] * v[0] + inv[7] * v[1] + inv[11] * v[2] + inv[15] * v[3],
        ]
    };
    let e = mul([0.0, 0.0, 1.0, 0.0]);
    if e[3].abs() < 1e-12 {
        return None;
    }
    let pos = [e[0] / e[3], e[1] / e[3], e[2] / e[3]];
    // A point on the central view ray, part way into the scene. Which clip depth is
    // immaterial - every one of them is on the same ray - so this only has to be a depth
    // the projection actually maps.
    let f = mul([0.0, 0.0, 0.5, 1.0]);
    if f[3].abs() < 1e-12 {
        return None;
    }
    let mut dir = [
        f[0] / f[3] - pos[0],
        f[1] / f[3] - pos[1],
        f[2] / f[3] - pos[2],
    ];
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if !len.is_finite() || len < 1e-9 {
        return None;
    }
    for c in dir.iter_mut() {
        *c /= len;
    }
    if !pos.iter().all(|c| c.is_finite()) {
        return None;
    }
    let bearing = (-dir[2]).atan2(dir[0]).to_degrees();
    Some(Eye { pos, dir, bearing })
}

/// One world-surface triangle, in world coordinates, tagged with what drew it.
///
/// See [`surface_at`] for why the tag is the important half.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceTri {
    /// Index into [`Scene::draws`].
    pub draw: usize,
    /// Guest address of the draw's albedo texture - a stable identity for the MATERIAL
    /// across draws and frames. 0 when the draw is untextured.
    pub tex: u32,
    /// The triangle's world-space vertices.
    pub v: [[f32; 3]; 3],
}

impl SurfaceTri {
    pub fn centroid(&self) -> [f32; 3] {
        [
            (self.v[0][0] + self.v[1][0] + self.v[2][0]) / 3.0,
            (self.v[0][1] + self.v[1][1] + self.v[2][1]) / 3.0,
            (self.v[0][2] + self.v[1][2] + self.v[2][2]) / 3.0,
        ]
    }

    /// Height of the triangle's plane at `(x, z)`, if `(x, z)` is inside it seen from
    /// above. Barycentric, so a point on an edge belongs to both neighbours - which is
    /// what a surface query wants.
    pub fn height_at(&self, x: f32, z: f32) -> Option<f32> {
        let (a, b, c) = (self.v[0], self.v[1], self.v[2]);
        let det = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
        if det.abs() < 1e-9 {
            return None;
        }
        let l0 = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / det;
        let l1 = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / det;
        let l2 = 1.0 - l0 - l1;
        let eps = -1e-4;
        (l0 >= eps && l1 >= eps && l2 >= eps).then(|| l0 * a[1] + l1 * b[1] + l2 * c[1])
    }
}

/// Every world-surface triangle in a scene, in world coordinates.
///
/// # Why this exists
/// A height field says how high the ground is, and that is enough to route around a wall.
/// It is NOT enough to stay on a ROAD: a racing circuit and the grass beside it are the
/// same height, so a slope-based traversable mask calls the whole valley drivable and a
/// route through it drives straight across the infield. What separates them is the
/// MATERIAL - the road is a different surface drawn with a different texture - and that
/// is already in the capture, one field away from the geometry.
///
/// So this returns the triangles WITH their material tag, and [`surface_at`] turns "which
/// surface is the car standing on" into a reading rather than a guess: put the vehicle
/// somewhere it is certainly legal (a starting grid), ask what is underneath it, and every
/// later query for that tag is the drivable surface itself, at full extent, with no
/// threshold to tune.
pub fn surface_tris(scene: &Scene) -> Vec<SurfaceTri> {
    let mut out = Vec::new();
    for (di, d) in scene.draws.iter().enumerate() {
        if !is_map_surface(d) {
            continue;
        }
        let interp = interpret_draw(d);
        let tex = d.albedo().map(|t| t.data_addr).unwrap_or(0);
        let stride = d.vertex_stride.max(1) as usize;
        let nverts = d.vertices.len() / stride;
        if nverts == 0 {
            continue;
        }
        for t in 0..triangle_count(d) {
            let idx = tri_indices(d, t);
            if idx.iter().any(|&i| i >= nverts) {
                continue;
            }
            let mut v = [[0f32; 3]; 3];
            for (k, &i) in idx.iter().enumerate() {
                let vert = decode_vertex(d, &interp.layout, i);
                let w = transform(&d.world, vert.pos[0], vert.pos[1], vert.pos[2]);
                v[k] = [w[0], w[1], w[2]];
            }
            if v.iter().any(|p| p.iter().any(|c| !c.is_finite())) {
                continue;
            }
            out.push(SurfaceTri { draw: di, tex, v });
        }
    }
    out
}

/// The surface directly under a world XZ position: the HIGHEST triangle covering it that
/// is not above `ceiling`.
///
/// Highest-under-a-ceiling rather than simply highest, because a title that draws a roof
/// or a banner gantry with depth writes would otherwise answer with that. The ceiling is
/// the caller's statement of "the thing I am standing on is below this", which for a
/// vehicle is just above its own roof.
pub fn surface_at(
    tris: &[SurfaceTri],
    x: f32,
    z: f32,
    ceiling: Option<f32>,
) -> Option<(SurfaceTri, f32)> {
    let mut best: Option<(SurfaceTri, f32)> = None;
    for t in tris {
        let Some(y) = t.height_at(x, z) else { continue };
        if ceiling.is_some_and(|c| y > c) {
            continue;
        }
        if best.is_none_or(|(_, by)| y > by) {
            best = Some((*t, y));
        }
    }
    best
}

/// Render a scene's 3D geometry as a top-down map. See [`WorldMap`] for why.
///
/// Only surfaces take part ([`is_map_surface`]). `ceiling`, when given, additionally
/// drops any triangle lying entirely above that Y - the escape hatch for a title whose
/// sky or roof DOES write depth, and the way to see the floor of a covered area.
///
/// `origin` is subtracted from every world position, so `view.extent`, the height field
/// and `ceiling` are all measured from it. Passing a static object's placement (see
/// [`origin_drift`] for why one is needed) makes the map's coordinates stable from frame
/// to frame on a title whose own origin travels with the camera; `[0.0; 3]` maps raw
/// coordinates.
///
/// `ssaa` supersamples as [`render_scene_supersampled`] does; the height field is
/// downsampled by MAXIMUM (an obstacle must not be averaged away by the ground beside
/// it), while the image is box-averaged as usual.
pub fn render_map(
    scene: &Scene,
    view: MapView,
    clear: [u8; 4],
    ssaa: u32,
    ceiling: Option<f32>,
    origin: [f32; 3],
) -> WorldMap {
    let s = ssaa.clamp(1, 8);
    let (rw, rh) = (view.width.max(1) * s, view.height.max(1) * s);
    let raster = MapView {
        extent: view.extent,
        width: rw,
        height: rh,
    };
    let mut fb = Framebuffer::new(rw, rh, clear);
    // The depth buffer holds NEGATED world Y, so the rasterizer's existing "smaller
    // wins" test keeps the HIGHEST surface - which is what looking down from above
    // means. Reusing the real triangle rasterizer (rather than a second one written for
    // maps) is what makes the map show the same textures and shading the game does.
    let mut depth = vec![f32::INFINITY; (rw * rh) as usize];
    for d in &scene.draws {
        let tri_count = triangle_count(d);
        if tri_count == 0 {
            continue;
        }
        if !is_map_surface(d) {
            continue;
        }
        let DrawInterp {
            layout,
            textured,
            uv_div,
            ..
        } = interpret_draw(d);
        let texture = if textured { d.albedo() } else { None };
        for t in 0..tri_count {
            let vs = tri_indices(d, t);
            let verts: Vec<Vertex> = vs.iter().map(|&i| decode_vertex(d, &layout, i)).collect();
            let mut screen = [[0f32; 4]; 3];
            let mut low = f32::INFINITY;
            for (k, v) in verts.iter().enumerate() {
                let mut w = transform(&d.world, v.pos[0], v.pos[1], v.pos[2]);
                if !w[0].is_finite() || !w[1].is_finite() || !w[2].is_finite() {
                    screen[k][3] = f32::NAN;
                    break;
                }
                for c in 0..3 {
                    w[c] -= origin[c];
                }
                let p = raster.pixel_of(w[0], w[2]);
                low = low.min(w[1]);
                // 1/w of exactly 1: an ortho projection has no perspective, and the
                // rasterizer's perspective-correct interpolation degenerates to the
                // correct affine one when every weight is equal.
                screen[k] = [p[0], p[1], -w[1], 1.0];
            }
            if screen.iter().any(|s| s[3].is_nan()) {
                continue;
            }
            // Entirely above the ceiling. Tested on the LOWEST vertex so a wall that
            // rises through the ceiling still contributes the part below it.
            if ceiling.is_some_and(|c| low > c) {
                continue;
            }
            // No back-face cull: the map wants whatever surface is on top, and culling by
            // the guest's winding here would punch holes in single-sided ground panels
            // seen from a direction the game never views them from.
            raster_triangle(
                &mut fb,
                &mut depth,
                &screen,
                &verts,
                texture,
                uv_div,
                true,
                SCE_GXM_DEPTH_FUNC_LESS_EQUAL,
                d.exposure,
                &d.material,
                &d.world,
                None,
                0,
                false,
                // This is the top-down HEIGHT-FIELD render, not the guest's screen: its
                // projection is the tool's own, so a screen-space scissor has no meaning here.
                None,
                None,
            );
        }
    }
    // Resolve: average the image, take the MAX height per output cell.
    let top_y: Vec<f32> = if s == 1 {
        depth
            .iter()
            .map(|z| if z.is_finite() { -z } else { f32::NAN })
            .collect()
    } else {
        let (ow, oh) = (rw / s, rh / s);
        let mut out = Vec::with_capacity((ow * oh) as usize);
        for oy in 0..oh {
            for ox in 0..ow {
                let mut peak = f32::NEG_INFINITY;
                for sy in 0..s {
                    for sx in 0..s {
                        let z = depth[(((oy * s + sy) * rw) + ox * s + sx) as usize];
                        if z.is_finite() && -z > peak {
                            peak = -z;
                        }
                    }
                }
                out.push(if peak == f32::NEG_INFINITY {
                    f32::NAN
                } else {
                    peak
                });
            }
        }
        out
    };
    WorldMap {
        view: MapView {
            extent: view.extent,
            width: rw / s,
            height: rh / s,
        },
        fb: fb.downsampled(s),
        top_y,
    }
}

/// Rasterize one scene into a fresh framebuffer at native resolution. `clear` is the
/// background color. This is the 1x path (the oracle the GPU parity probe compares against);
/// [`render_scene_supersampled`] wraps it with antialiasing.
pub fn render_scene(scene: &Scene, width: u32, height: u32, clear: [u8; 4]) -> Framebuffer {
    render_scene_raster(scene, width, height, clear, 1)
}

/// Rasterize a scene with `ssaa`x supersampling: render at `ssaa * (width, height)` and
/// box-downsample to `width x height`. This antialiases the geometric aliasing a
/// heavily-tessellated distant mesh (dozens of sub-pixel triangles per final pixel) and
/// coincident-panel z-fighting produce as speckle at 1x, and mirrors the GPU renderer's
/// `set_supersample` so the software oracle and the GPU stay in lockstep at any factor.
/// `ssaa == 1` is identical to [`render_scene`].
pub fn render_scene_supersampled(
    scene: &Scene,
    width: u32,
    height: u32,
    clear: [u8; 4],
    ssaa: u32,
) -> Framebuffer {
    let s = ssaa.max(1);
    if s == 1 {
        return render_scene(scene, width, height, clear);
    }
    render_scene_raster(scene, width * s, height * s, clear, s).downsampled(s)
}

/// Rasterize a whole FRAME - every scene the guest submitted between two display flips,
/// in submission order - into one image. This is the software twin of
/// `GxmRenderer::encode_chain`, and without it a 3D title's shot is a lie.
///
/// A frame is not a scene. A 3D title renders its world (plus shadow maps, reflections
/// and a post-process chain) into OFFSCREEN colour surfaces and then composites those
/// onto the display buffer. Rendering only the last scene - which is all
/// [`render_scene`] can do - draws only that composite, and every texture the composite
/// samples comes from guest memory the guest never wrote, because on hardware the GPU
/// wrote it. One of the retail racers is exactly this shape: fourteen offscreen passes
/// carrying the entire world, then a 24-draw composite. Rendering the last scene alone
/// gave a correct, live HUD over pure black, and that is worse than no picture at all - it
/// looks like a title that renders nothing rather than one whose passes were dropped.
///
/// The two rules that make the chain come out right, both learned on the GPU side:
///   * a target is CLEARED the first time this frame draws into it and COMPOSED onto
///     after that. A later pass into a buffer an earlier pass filled is a post-process
///     step and is entitled to leave most of the image alone; clearing for it wipes the
///     world the pass before it drew.
///   * a draw that samples a texture whose guest address is a target this frame has
///     already rendered samples THAT RENDER, not the guest bytes - which are stale by
///     construction, since on hardware nothing but the GPU ever writes them.
pub fn render_frame_chain(
    scenes: &[Scene],
    width: u32,
    height: u32,
    clear: [u8; 4],
    ssaa: u32,
) -> Framebuffer {
    let s = ssaa.max(1);
    let (rw, rh) = (width * s, height * s);
    let Some(last) = scenes.last() else {
        return Framebuffer::new(width, height, clear);
    };
    if scenes.len() == 1 {
        return render_scene_supersampled(last, width, height, clear, s);
    }
    // The display buffer is whatever the FINAL scene draws to; any earlier scene naming
    // the same address is part of the same image rather than an offscreen pass.
    let display = last.color.as_ref().map(|c| c.data_addr);

    let mut fb = Framebuffer::new(rw, rh, clear);
    let mut depth = vec![soft_depth_clear(last); (rw * rh) as usize];
    // Each offscreen target's rendered image, at its NATIVE size (that is the size a
    // later pass samples it at), keyed by the colour surface's guest address.
    let mut rendered: HashMap<u32, Framebuffer> = HashMap::new();
    // Live offscreen framebuffers plus their depth buffers, so a second pass into the
    // same target composes onto the first instead of starting from nothing.
    let mut targets: HashMap<u32, (Framebuffer, Vec<f32>)> = HashMap::new();

    // Diagnostic (VITARS_SW_CHAIN=1): per pass, what it drew into and how many pixels it
    // actually wrote, plus - the load-bearing part - which draws sampled a target this
    // frame rendered. A composite that samples NONE of them produces a picture that is
    // indistinguishable from the passes never having run, and those are different bugs.
    let debug = std::env::var("VITARS_SW_CHAIN").is_ok();

    let n = scenes.len();
    for (i, scene) in scenes.iter().enumerate() {
        let addr = scene.color.as_ref().map(|c| c.data_addr);
        if debug {
            let sampled: Vec<String> = scene
                .draws
                .iter()
                .filter_map(|d| d.albedo())
                .map(|t| {
                    let hit = if rendered.contains_key(&t.data_addr) {
                        "*"
                    } else {
                        ""
                    };
                    format!("{:#x}{hit}", t.data_addr)
                })
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            // Exposure and material tint are the two fixed-function inputs that can turn a
            // pass that draws every pixel into a pass that draws every pixel BLACK, so they
            // are reported next to the pass rather than left to be guessed at afterwards.
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for d in &scene.draws {
                lo = lo.min(d.exposure);
                hi = hi.max(d.exposure);
            }
            eprintln!(
                "SWCHAIN pass{i} target={} draws={} exposure={lo:.3}..{hi:.3} samples=[{}]",
                addr.map(|a| format!("{a:#x}"))
                    .unwrap_or_else(|| "none".into()),
                scene.draws.len(),
                sampled.join(" ")
            );
        }
        if i + 1 == n || (addr.is_some() && addr == display) {
            render_scene_onto(&mut fb, &mut depth, scene, s as f32, clear, &rendered);
            if debug {
                let px = &fb.rgba;
                let cnt = (px.len() / 4).max(1) as u64;
                let mut acc = [0u64; 4];
                for p in px.chunks_exact(4) {
                    for (a, v) in acc.iter_mut().zip(p) {
                        *a += *v as u64;
                    }
                }
                eprintln!(
                    "SWCHAIN   -> DISPLAY after pass{i} mean=({},{},{},{})",
                    acc[0] / cnt,
                    acc[1] / cnt,
                    acc[2] / cnt,
                    acc[3] / cnt
                );
                if let Some(dir) = std::env::var_os("VITARS_SW_CHAIN_DIR") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let _ = std::fs::write(
                        dir.join(format!("pass{i:02}_display.png")),
                        fb.downsampled(s).to_png(),
                    );
                }
            }
            continue;
        }
        let Some(c) = scene.color.as_ref() else {
            // A scene with no resolvable target cannot be placed at all. Say so rather
            // than dropping it: an unplaced pass and a pass that drew nothing look
            // identical in the finished frame and are completely different bugs.
            report_once(
                &UNPLACED_SCENE,
                "software render: a scene of this frame has NO colour surface, so its \
                 draws cannot be placed in the chain and are not rendered. The finished \
                 frame is missing whatever that pass carried.",
            );
            continue;
        };
        if c.width == 0 || c.height == 0 {
            // Nothing can be rasterized into a zero-sized target, but dropping the
            // pass in silence is how a whole pass goes missing without a trace: a
            // frame whose world pass was dropped looks exactly like a title that
            // drew no world. If this fires, the extent is almost certainly wrong
            // rather than the title's - `sceGxmBeginScene` takes it from the RENDER
            // TARGET, and only falls back to the colour surface for a target this
            // implementation never saw created.
            report_once(
                &ZERO_SIZED_TARGET,
                "software render: DROPPING a pass whose colour target has a zero extent. \
                 Whatever that pass carried is missing from the finished frame.",
            );
            continue;
        }
        // A SECOND pass into a target this frame already filled is a post-process step -
        // depth of field, bloom, a radial blur - and post-process is pure SHADER work. The
        // fixed-function approximation has no shader to run, so it paints the pass's mask
        // and blur textures as if they were surface albedo: this title's DOF pass covers
        // the whole frame in the flat white of its lens mask and leaves a porthole of world
        // in the middle. Dropping the pass keeps the sharp world the pass before it drew,
        // which is far closer to what the title puts on screen than the mask is.
        //
        // Reported unconditionally, because an approximation that silently discards a pass
        // is indistinguishable from one that reproduces it. `VITARS_SW_POST=keep` renders
        // them anyway, which is how you look at what a post pass is actually doing.
        if targets.contains_key(&c.data_addr)
            && std::env::var("VITARS_SW_POST").as_deref() != Ok("keep")
        {
            report_once(
                &SKIPPED_POST,
                "software render: SKIPPING post-process passes (a second pass into a target \
                 already rendered this frame). They are shader work - blur, depth of field, \
                 bloom - and the fixed-function approximation would paint their mask and \
                 blur textures as flat surface colour over the finished image. The GXP \
                 recompiler renders them properly; set VITARS_SW_POST=keep to see them.",
            );
            if debug {
                eprintln!("SWCHAIN   -> SKIPPED post pass{i} into {:#x}", c.data_addr);
            }
            continue;
        }
        let (tw, th) = (c.width * s, c.height * s);
        let entry = targets.entry(c.data_addr).or_insert_with(|| {
            // An intermediate image clears to TRANSPARENT black, not to the display's
            // clear colour: a composite that blends it must see nothing where the pass
            // drew nothing.
            (
                Framebuffer::new(tw, th, [0, 0, 0, 0]),
                vec![soft_depth_clear(scene); (tw * th) as usize],
            )
        });
        render_scene_onto(
            &mut entry.0,
            &mut entry.1,
            scene,
            s as f32,
            [0, 0, 0, 0],
            &rendered,
        );
        if debug {
            // The MEAN colour, not just a drawn-pixel count. "Drawn" only means "not the
            // transparent clear", which opaque black satisfies - so a pass that rendered
            // every one of its pixels black reports as fully drawn and reads like a
            // success. The mean is what separates "this pass did not run" from "this pass
            // ran and produced black", and those have nothing in common as bugs.
            let px = &entry.0.rgba;
            let n = (px.len() / 4).max(1) as u64;
            let mut acc = [0u64; 4];
            for p in px.chunks_exact(4) {
                for (a, v) in acc.iter_mut().zip(p) {
                    *a += *v as u64;
                }
            }
            eprintln!(
                "SWCHAIN   -> rendered {:#x} {}x{} drawn={} of {} px mean=({},{},{},{})",
                c.data_addr,
                entry.0.width,
                entry.0.height,
                entry.0.drawn_pixels([0, 0, 0, 0]),
                entry.0.width * entry.0.height,
                acc[0] / n,
                acc[1] / n,
                acc[2] / n,
                acc[3] / n
            );
            // VITARS_SW_CHAIN_DIR=<dir> writes each pass's own image. This is the software
            // twin of VITARS_CHAIN_LIMIT: when a composite comes out wrong the question is
            // always WHICH pass is wrong, and the finished frame cannot answer it because
            // every failure mode looks the same once composited.
            if let Some(dir) = std::env::var_os("VITARS_SW_CHAIN_DIR") {
                let dir = std::path::PathBuf::from(dir);
                let _ = std::fs::create_dir_all(&dir);
                let _ = std::fs::write(
                    dir.join(format!("pass{i:02}_{:08x}.png", c.data_addr)),
                    entry.0.downsampled(s).to_png(),
                );
            }
        }
        rendered.insert(c.data_addr, entry.0.downsampled(s));
    }
    fb.downsampled(s)
}

/// Build the substitute texture a draw sampling a render target reads: the image this
/// frame rendered into that target, as a plain linear RGBA8 texture. Everything about
/// HOW the draw samples (unit, filters, wrap modes) is kept from the guest's binding -
/// only the pixels and their layout change.
pub(super) fn rtt_substitute(image: &Framebuffer, proto: &BoundTexture) -> BoundTexture {
    BoundTexture {
        unit: proto.unit,
        // A buffer built HERE, from this frame's rendered image, so it is a new one every
        // time it is built and gets an identity of its own. Inheriting the prototype's would
        // hand two different rendered images one cache entry.
        pixels_id: crate::capture::next_pixels_id(),
        // 0x0c is the 32-bit four-channel family and swizzle 0 (ABGR) is the identity
        // permutation over memory bytes, so `b0,b1,b2,b3` decode as `R,G,B,A` - exactly
        // the order a `Framebuffer` stores. `tex_type` 3 is LINEAR: a rendered image is
        // row-major, not Morton-swizzled.
        base_format: 0x0c,
        swizzle: 0,
        tex_type: 3,
        width: image.width,
        height: image.height,
        stride: image.width * 4,
        faces: 1,
        face_bytes: image.width * image.height * 4,
        // A rendered image is exactly one level: nothing generated a chain for it. The
        // guest's declaration still stands - it is how the binding samples, and only the
        // pixels changed.
        levels: 1,
        declared_levels: proto.declared_levels,
        data_addr: proto.data_addr,
        pixels: Arc::from(image.rgba.as_slice()),
        u_addr_mode: proto.u_addr_mode,
        v_addr_mode: proto.v_addr_mode,
        lod_bias: proto.lod_bias,
        lod_min: proto.lod_min,
        min_filter: proto.min_filter,
        mag_filter: proto.mag_filter,
        mip_filter: proto.mip_filter,
        // The substitute holds the pixels this frame RENDERED, which are already linear in
        // whatever space the pass wrote them - there is no gamma-encoded memory here for a
        // sampler to decode, so the mode does not carry over from the prototype binding.
        gamma: 0,
        // Rendered RGBA, not YUV.
        yuv_profile: 0,
    }
}

/// The rasterizer core. `width`/`height` are the RASTER dimensions and `ssaa` the supersample
/// factor those already fold in (so Pixel-space draws scale by it - see [`project`]); the
/// caller downsamples the result. `clear` is the background color.
pub(super) fn render_scene_raster(
    scene: &Scene,
    width: u32,
    height: u32,
    clear: [u8; 4],
    ssaa: u32,
) -> Framebuffer {
    let mut fb = Framebuffer::new(width, height, clear);
    let mut depth = vec![soft_depth_clear(scene); (width * height) as usize];
    render_scene_onto(
        &mut fb,
        &mut depth,
        scene,
        ssaa.max(1) as f32,
        clear,
        &HashMap::new(),
    );
    fb
}

/// Draw one scene onto an EXISTING framebuffer and depth buffer, composing with whatever
/// is already there. Split out of [`render_scene_raster`] so that
/// [`render_frame_chain`] can render a frame's passes into their own targets and let a
/// later pass compose onto an earlier one's image.
///
/// `rtt` maps a colour surface's guest address to the image this frame already rendered
/// into it: a draw sampling one of those addresses samples that image instead of the
/// guest bytes, which is the whole reason a composite can show a world at all.
/// `clear` is only the colour the per-draw statistics count "drawn" pixels against.
pub(super) fn render_scene_onto(
    fb: &mut Framebuffer,
    depth: &mut [f32],
    scene: &Scene,
    ssaa: f32,
    clear: [u8; 4],
    rtt: &HashMap<u32, Framebuffer>,
) {
    let (width, height) = (fb.width, fb.height);
    // The scene's stencil buffer, allocated by the first draw that uses stencil (most scenes
    // never do), and the value it starts at: the low byte of the depth-stencil surface's
    // `backgroundControl`.
    let mut stencil_buf: Vec<u8> = Vec::new();
    let stencil_clear = scene
        .depth
        .map(|d| (d.background_control & 0xff) as u8)
        .unwrap_or(0);
    // The GUEST'S surface extent, which is what a region clip and a viewport are stated in
    // pixels of. The raster is `ssaa` times that, so every guest rectangle is divided out of
    // it here and multiplied back on the way in - the same round trip `Space::Pixel` makes.
    let (surf_w, surf_h) = (
        (width as f32 / ssaa).round().max(1.0) as u32,
        (height as f32 / ssaa).round().max(1.0) as u32,
    );

    // Diagnostic: VITARS_PIXEL_TRACE=x,y logs every draw that writes that pixel (index,
    // whether textured/depth-tested, the source RGBA) - the definitive "which draw painted
    // this glitch" probe. Zero cost when unset.
    let trace: Option<(i32, i32)> = std::env::var("VITARS_PIXEL_TRACE").ok().and_then(|s| {
        let (a, b) = s.split_once(',')?;
        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
    });

    // Diagnostic: VITARS_DRAW_STATS prints, per draw, whether it was skipped/culled and
    // how many framebuffer pixels it actually wrote - so a big environment mesh that renders
    // to nothing (off-screen projection, wrongly skipped, or fully culled) is visible instead
    // of a silently-missing background. Off by default (a per-draw drawn-pixel diff).
    let stats = draw_stats();

    // Diagnostic: VITARS_UV_DEBUG paints each depth-tested draw by its interpolated texcoord
    // (R=u.fract, G=v.fract) - a coherent per-panel UV reads as smooth gradients, a scrambled one
    // as noise. Read once here (not per triangle) so the hot path stays clean.
    let uv_debug = std::env::var("VITARS_UV_DEBUG").is_ok();

    // Diagnostic: VITARS_DRAW_ONLY=<i>,<i>.. rasterizes only those draw indices (the `di`
    // DSTAT prints), leaving the rest of the frame at the clear colour. Attributing a hole
    // or an artifact to one draw is otherwise guesswork on a 90-draw scene.
    let only: Option<Vec<usize>> = std::env::var("VITARS_DRAW_ONLY")
        .ok()
        .map(|s| s.split(',').filter_map(|p| p.trim().parse().ok()).collect());

    // Diagnostic: VITARS_DUMP_TRIS=<draw>:<n> prints the first `n` triangles of that draw
    // as (index triple, model-space positions, screen positions). This is what distinguishes
    // "the mesh really is a set of ribbons" from "we are decoding its vertices wrongly".
    let dump_tris: Option<(usize, usize)> =
        std::env::var("VITARS_DUMP_TRIS").ok().and_then(|s| {
            let (a, b) = s.split_once(':')?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        });

    for (di, d) in scene.draws.iter().enumerate() {
        if only.as_ref().is_some_and(|list| !list.contains(&di)) {
            continue;
        }
        // A list emits idx/3 triangles; a strip or fan emits idx-2 (each new index adds
        // one triangle). Any other topology (lines, points) emits none and is skipped.
        let tri_count = triangle_count(d);
        if tri_count == 0 {
            if stats {
                eprintln!(
                    "DSTAT draw {di} SKIP=nontriangle prim={:#x} idx={}",
                    d.primitive, d.index_count
                );
            }
            continue;
        }
        let DrawInterp {
            layout,
            space,
            textured,
            uv_div,
            skip,
        } = interpret_draw(d);
        if skip {
            // An approximation that drops geometry must say so unconditionally - a silently
            // skipped draw is indistinguishable on screen from one the game never made. This
            // is a static property of the title's shaders rather than a per-frame event, so
            // it is announced once per kind instead of once per draw.
            if d.shader_expanded {
                report_once(
                    &SKIPPED_EXPANDED,
                    "software render: SKIPPING shader-expanded (point-sprite/billboard) draws - \
                     their vertex stream holds sprite records, not triangles, so the \
                     fixed-function approximation cannot build the primitive. The GXP \
                     recompiler renders these correctly; `play` shots will not show them.",
                );
            }
            if stats {
                let why = if d.shader_expanded {
                    "shader-expanded"
                } else {
                    "no-color-no-uv"
                };
                eprintln!(
                    "DSTAT draw {di} SKIP={why} tris={tri_count} stride={}",
                    d.vertex_stride
                );
            }
            continue;
        }
        let pixels_before = if stats { fb.drawn_pixels(clear) } else { 0 };
        // Opaque, z-buffered replace only for genuinely opaque 3D geometry: an MVP draw
        // that also WRITES depth. A 2D UI overlay positions itself with an MVP too but
        // disables depth writes (SCE_GXM_DEPTH_WRITE_DISABLED) and is alpha-blended in
        // submission order - so keying "opaque" off the mere presence of an MVP splats
        // such a sprite's transparent texels as solid colour over everything behind it.
        let depth_test = matches!(space, Space::Mvp(_))
            && d.render_state.front_depth_write != SCE_GXM_DEPTH_WRITE_DISABLED;
        let depth_func = d.render_state.front_depth_func;
        // The draw's STENCIL state, and the scene's stencil buffer the first time a draw needs
        // one - cleared to the depth-stencil surface's background value, as the GPU pass
        // starts it. An unmasked draw leaves both alone.
        let sw_stencil = SwStencil::of(&d.render_state);
        if sw_stencil.is_some() && stencil_buf.is_empty() {
            stencil_buf = vec![stencil_clear; (width * height) as usize];
        }
        // The guest's REGION CLIP for this draw, in RASTER pixels (so it scales with `ssaa`
        // exactly as a Pixel-space vertex does). GXM states the rectangle INCLUSIVE at both
        // ends. Both enabled modes keep the INSIDE of it - see
        // `vitars_platform::gpu::RegionClip`, where two titles' rectangles settle which
        // reading of the mode enum is right; `ALL` clips everything and is expressed here as
        // an empty rectangle.
        let mut scissor: Option<[i32; 4]> = match d.render_state.region_clip_mode & 0xC000_0000 {
            0x0000_0000 => None,
            0x4000_0000 => Some([0, 0, -1, -1]),
            _ => {
                let r = d.render_state.region_clip;
                let sc = |v: u32| (v as f32 * ssaa) as i32;
                Some([
                    sc(r[0]),
                    sc(r[1]),
                    sc(r[2].saturating_add(1)) - 1,
                    sc(r[3].saturating_add(1)) - 1,
                ])
            }
        };
        // The guest's VIEWPORT, which `project` below maps clip space into - and which also
        // BOUNDS it. On the GPU the clip volume maps onto the viewport rectangle, so a vertex
        // past ndc +-1 lands outside the rectangle and is clipped; here the rectangle is
        // intersected into the scissor, which is the same discard. Without this the two
        // backends would agree on where a draw lands and disagree on what it spills onto, and
        // the hardware applies BOTH the viewport bound and the region clip.
        let viewport = viewport_raster_rect(d, surf_w, surf_h, ssaa);
        if let Some([vx, vy, vw, vh]) = viewport {
            let v = [
                vx.floor() as i32,
                vy.floor() as i32,
                (vx + vw).ceil() as i32 - 1,
                (vy + vh).ceil() as i32 - 1,
            ];
            scissor = Some(match scissor {
                Some(s) => [
                    s[0].max(v[0]),
                    s[1].max(v[1]),
                    s[2].min(v[2]),
                    s[3].min(v[3]),
                ],
                None => v,
            });
        }
        // Back-face culling as the GPU does it, per the draw's SceGxmCullMode. Real 3D
        // titles enable it on nearly every world/vehicle mesh; without it the hidden
        // interior faces of a thin shell z-fight the outer faces into speckle. Only
        // 3D (MVP) draws are culled - a 2D sprite has no meaningful facing and its
        // winding is submission-defined. NONE (the double-sided body panels) skips it.
        let cull_mode = if matches!(space, Space::Mvp(_)) {
            d.render_state.cull_mode
        } else {
            SCE_GXM_CULL_NONE
        };
        // A draw sampling a colour surface this frame already rendered reads THAT image.
        // The guest bytes at that address are stale by construction - on hardware nothing
        // but the GPU ever writes a render target - so sampling them is what turns a
        // composite of a finished world into a composite of whatever was last left there.
        let substitute;
        let texture = match (textured, d.albedo()) {
            (true, Some(t)) => match rtt.get(&t.data_addr) {
                Some(image) => {
                    substitute = rtt_substitute(image, t);
                    Some(&substitute)
                }
                None => Some(t),
            },
            _ => None,
        };
        let (mut n_behind, mut n_off, mut n_on, mut n_culled) = (0u32, 0u32, 0u32, 0u32);
        let (mut bb_lo, mut bb_hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);

        for t in 0..tri_count {
            // Winding-normalized triangle (a strip's odd triangles are un-flipped) so the
            // cull test below is uniform across list/strip/fan.
            let vs = tri_indices(d, t);
            let verts: Vec<Vertex> = vs.iter().map(|&i| decode_vertex(d, &layout, i)).collect();

            // Project to screen; drop the triangle if any vertex is behind the eye.
            let mut screen = [[0f32; 4]; 3]; // x, y, depth, 1/w
            let mut behind = false;
            for (k, v) in verts.iter().enumerate() {
                match project(v, &space, width, height, ssaa, viewport) {
                    Some(s) => screen[k] = s,
                    None => {
                        behind = true;
                        break;
                    }
                }
            }
            if behind {
                n_behind += 1;
                continue;
            }
            if dump_tris.is_some_and(|(want, n)| want == di && t < n) {
                let p = |v: &Vertex| format!("({:.2},{:.2},{:.2})", v.pos[0], v.pos[1], v.pos[2]);
                eprintln!(
                    "TRI draw {di} #{t} idx={vs:?} model={} {} {} screen=({:.0},{:.0}) ({:.0},{:.0}) ({:.0},{:.0})",
                    p(&verts[0]),
                    p(&verts[1]),
                    p(&verts[2]),
                    screen[0][0],
                    screen[0][1],
                    screen[1][0],
                    screen[1][1],
                    screen[2][0],
                    screen[2][1]
                );
            }
            if stats {
                let on = screen.iter().any(|s| {
                    s[0] >= 0.0 && s[0] < width as f32 && s[1] >= 0.0 && s[1] < height as f32
                });
                if on {
                    n_on += 1
                } else {
                    n_off += 1
                }
                for s in &screen {
                    bb_lo[0] = bb_lo[0].min(s[0]);
                    bb_lo[1] = bb_lo[1].min(s[1]);
                    bb_hi[0] = bb_hi[0].max(s[0]);
                    bb_hi[1] = bb_hi[1].max(s[1]);
                }
            }
            // Cull back faces before rasterizing (screen-space winding).
            if cull_mode != SCE_GXM_CULL_NONE
                && cull_backface(edge(&screen[0], &screen[1], &screen[2]), cull_mode)
            {
                n_culled += 1;
                continue;
            }
            let sb = if sw_stencil.is_some() {
                Some(stencil_buf.as_mut_slice())
            } else {
                None
            };
            raster_triangle(
                fb,
                depth,
                &screen,
                &verts,
                texture,
                uv_div,
                depth_test,
                depth_func,
                d.exposure,
                &d.material,
                &d.world,
                trace,
                di,
                uv_debug,
                scissor,
                sb.zip(sw_stencil.as_ref()),
            );
        }
        if stats {
            let wrote = fb.drawn_pixels(clear).saturating_sub(pixels_before);
            let sp = match space {
                Space::Mvp(_) => "mvp",
                Space::Ndc => "ndc",
                Space::Pixel => "pixel",
            };
            eprintln!(
                "DSTAT draw {di} space={sp} dtest={depth_test} cull={:#x} tris={tri_count} on={n_on} off={n_off} behind={n_behind} culled={n_culled} wrote+{wrote} bbox=[{:.0},{:.0}..{:.0},{:.0}] tex={}",
                cull_mode,
                bb_lo[0],
                bb_lo[1],
                bb_hi[0],
                bb_hi[1],
                d.textures
                    .first()
                    .map(|t| format!("{}x{}", t.width, t.height))
                    .unwrap_or_default()
            );
        }
    }
}

/// Rasterize one screen-space triangle with perspective-correct interpolation of
/// texcoord and color. `depth_test` gates the z-buffer (3D opaque); when off the
/// fragment is alpha-blended over the framebuffer in submission order (2D sprites).
pub(super) fn raster_triangle(
    fb: &mut Framebuffer,
    depth: &mut [f32],
    s: &[[f32; 4]; 3],
    verts: &[Vertex],
    texture: Option<&BoundTexture>,
    uv_div: [f32; 2],
    depth_test: bool,
    depth_func: u32,
    exposure: f32,
    material: &crate::capture::FragmentMaterial,
    world: &[f32; 16],
    trace: Option<(i32, i32)>,
    draw_idx: usize,
    uv_debug: bool,
    // The draw's region clip as an INCLUSIVE `[x0, y0, x1, y1]` in raster pixels, or `None`
    // for the whole framebuffer. An empty rectangle (`x1 < x0`) draws nothing, which is what
    // `SCE_GXM_REGION_CLIP_ALL` asks for.
    scissor: Option<[i32; 4]>,
    // The scene's stencil buffer and this draw's stencil state, for a draw whose state is not
    // GXM's default (ALWAYS / KEEP) - `None` keeps the fast path. See `SwStencil`.
    mut stencil: Option<(&mut [u8], &SwStencil)>,
) {
    let (w, h) = (fb.width as i32, fb.height as i32);
    // World-space normals at the three vertices (constant per triangle), interpolated per
    // pixel below for the lit opaque path. Object-space normals are brought to world space
    // by the draw's model-to-world matrix so N.L matches the world-space light direction.
    let wn: [[f32; 3]; 3] = [
        world_normal(verts[0].normal, world),
        world_normal(verts[1].normal, world),
        world_normal(verts[2].normal, world),
    ];
    let has_normal = verts.iter().any(|v| v.normal != [0.0, 0.0, 0.0]);
    let mut min_x = s
        .iter()
        .map(|p| p[0])
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as i32;
    let mut max_x = s
        .iter()
        .map(|p| p[0])
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min((w - 1) as f32) as i32;
    let mut min_y = s
        .iter()
        .map(|p| p[1])
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as i32;
    let mut max_y = s
        .iter()
        .map(|p| p[1])
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min((h - 1) as f32) as i32;
    // The guest's REGION CLIP, which is GXM's hardware scissor. The GPU path issues it as
    // `set_scissor_rect`; here the only thing that restricts a triangle is its bounding box,
    // so the clip narrows that. Same restriction, expressed in the terms this rasterizer has.
    if let Some([sx0, sy0, sx1, sy1]) = scissor {
        min_x = min_x.max(sx0);
        max_x = max_x.min(sx1);
        min_y = min_y.max(sy0);
        max_y = max_y.min(sy1);
    }
    if min_x > max_x || min_y > max_y {
        return;
    }

    // Edge/area via the 2D cross product. A zero area is a degenerate triangle.
    let area = edge(&s[0], &s[1], &s[2]);
    if area.abs() < 1e-6 {
        return;
    }

    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            let w0 = edge(&s[1], &s[2], &[p[0], p[1], 0.0, 0.0]);
            let w1 = edge(&s[2], &s[0], &[p[0], p[1], 0.0, 0.0]);
            let w2 = edge(&s[0], &s[1], &[p[0], p[1], 0.0, 0.0]);
            // Inside if all barycentrics share the triangle's sign (either winding).
            let inside =
                (w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0) || (w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0);
            if !inside {
                continue;
            }
            let (b0, b1, b2) = (w0 / area, w1 / area, w2 / area);
            let idx = (y * w + x) as usize;

            // Perspective-correct interpolation: weight each attribute by 1/w and
            // renormalize by the interpolated 1/w.
            let iw = b0 * s[0][3] + b1 * s[1][3] + b2 * s[2][3];
            let interp = |a: f32, b: f32, c: f32| -> f32 {
                (b0 * s[0][3] * a + b1 * s[1][3] * b + b2 * s[2][3] * c) / iw
            };
            // Depth COMPARE first (an early reject that avoids sampling occluded pixels), then
            // the texel, then - for an opaque decal layer - the alpha-test, then the depth WRITE.
            // Splitting compare from write lets a transparent decal texel be discarded WITHOUT
            // writing depth, while occluded pixels still skip the texture sample (perf).
            let z = b0 * s[0][2] + b1 * s[1][2] + b2 * s[2][2];
            // STENCIL, in GXM's order: the stencil test first (its FAIL op on a miss), then the
            // depth test (its DEPTH-FAIL op on a miss), then the PASS op for a fragment that
            // survives both - every op under the write mask. See `SwStencil`.
            if let Some((sbuf, st)) = stencil.as_mut() {
                let face = usize::from(st.two_sided && area < 0.0);
                let stored = sbuf[idx];
                let op = |which: usize, v: u8| -> u8 {
                    let r = st.reference[face];
                    let new = match st.ops[face][which] & 7 {
                        0 => v,
                        1 => 0,
                        2 => r,
                        3 => v.saturating_add(1),
                        4 => v.saturating_sub(1),
                        5 => !v,
                        6 => v.wrapping_add(1),
                        _ => v.wrapping_sub(1),
                    };
                    let wm = st.write_mask[face];
                    (v & !wm) | (new & wm)
                };
                let cm = st.compare_mask[face];
                if !stencil_passes(st.func[face], st.reference[face] & cm, stored & cm) {
                    sbuf[idx] = op(0, stored);
                    continue;
                }
                if depth_test && !depth_passes(z, depth[idx], depth_func) {
                    sbuf[idx] = op(1, stored);
                    continue;
                }
                sbuf[idx] = op(2, stored);
            } else if depth_test && !depth_passes(z, depth[idx], depth_func) {
                continue;
            }
            // Sample the albedo/detail texel. `uv_div` normalizes an atlas-in-pixels 2D coord.
            let texel = texture.map(|tex| {
                let u = interp(verts[0].uv[0], verts[1].uv[0], verts[2].uv[0]) / uv_div[0];
                let v = interp(verts[0].uv[1], verts[1].uv[1], verts[2].uv[1]) / uv_div[1];
                sample_texture(tex, u, v)
            });
            // Alpha-test for opaque LIVERY / DECAL layers: this title draws a car's numbers and
            // logos as a separate opaque, depth-writing mesh whose picked albedo is a BC2/BC3
            // sheet carrying a COVERAGE alpha (transparent between the marks). Rendered as a flat
            // opaque replace this paints the sheet's black background as speckle over the body;
            // discarding the transparent texels (and NOT writing depth) lets the body panel drawn
            // behind it show through, the faithful decal result. Safe for the ordinary opaque
            // BC1 albedo (its alpha is always 255, so nothing is discarded).
            const ALPHA_TEST: u8 = 128;
            if depth_test {
                if let Some(t) = texel
                    && t[3] < ALPHA_TEST
                {
                    continue;
                }
                depth[idx] = z;
            }

            let mut src = [0f32; 4];
            for ch in 0..4 {
                src[ch] = interp(
                    verts[0].color[ch] as f32,
                    verts[1].color[ch] as f32,
                    verts[2].color[ch] as f32,
                );
            }
            // Combine the sampled texel with the interpolated vertex color as the GXM
            // fixed-function "modulate" default does: per-channel product after the
            // texture's own swizzle is applied. This is correct for every texel role
            // because the swizzle already encodes intent:
            //   - a color texture (RGBA) modulates the vertex tint straight;
            //   - a font/coverage atlas (single channel swizzled 111R/000R) leaves rgb
            //     at 1/0 and carries coverage in alpha, so rgb passes the vertex color
            //     through and alpha becomes vertex-alpha * coverage - no double-darkening;
            //   - a single-channel LUMINANCE map (swizzled RRRR, e.g. this title's ground
            //     detail texture) replicates into rgba, tinting the vertex color by
            //     luminance instead of being mistaken for a pure alpha mask.
            if let Some(texel) = texel {
                if depth_test {
                    // 3D opaque geometry (world / vehicles): the base colour is the albedo
                    // texture. This title's meshes carry NON-colour data in the vertex
                    // colour attribute (e.g. [255,0,255] mask/lighting encodings the real
                    // fragment program consumes), so modulating the albedo by it would
                    // tint whole surfaces magenta. Take the albedo texel straight; the
                    // opaque path forces alpha to 255 below.
                    src[..3].copy_from_slice(&[texel[0] as f32, texel[1] as f32, texel[2] as f32]);
                } else {
                    // 2D / overlay: vertex colour is the real tint and the texture supplies
                    // coverage/detail, so modulate per channel (swizzle already applied).
                    for ch in 0..4 {
                        src[ch] = src[ch] * texel[ch] as f32 / 255.0;
                    }
                }
            }

            if let Some((tx, ty)) = trace
                && x == tx
                && y == ty
            {
                let (tu, tv, texel) = match texture {
                    Some(tex) => {
                        let u = interp(verts[0].uv[0], verts[1].uv[0], verts[2].uv[0]) / uv_div[0];
                        let v = interp(verts[0].uv[1], verts[1].uv[1], verts[2].uv[1]) / uv_div[1];
                        (u, v, sample_texture(tex, u, v))
                    }
                    None => (0.0, 0.0, [0, 0, 0, 0]),
                };
                eprintln!(
                    "PXTRACE ({tx},{ty}) draw {draw_idx} textured={} depth_test={} src=[{:.0},{:.0},{:.0},{:.0}] vcol0={:?} uv=({tu:.3},{tv:.3}) texel={:?}",
                    texture.is_some(),
                    depth_test,
                    src[0],
                    src[1],
                    src[2],
                    src[3],
                    verts[0].color,
                    texel
                );
            }
            let dst = idx * 4;
            if depth_test {
                // Opaque 3D replace (z-buffer already updated): run the reflected forward-lit
                // material. `src[..3]` is the albedo (the sampled texel, or the vertex colour
                // for an untextured opaque draw); shade it by the per-material tint + the
                // directional light (interpolated world-space normal) + ambient, then apply
                // scene exposure and tone-map. This is what turns a near-white tyre albedo
                // (tint ~0.01) into dark rubber instead of a white ring, and gives the body
                // panels form instead of a flat over-bright fill.
                let n = if has_normal {
                    let nx = interp(wn[0][0], wn[1][0], wn[2][0]);
                    let ny = interp(wn[0][1], wn[1][1], wn[2][1]);
                    let nz = interp(wn[0][2], wn[1][2], wn[2][2]);
                    let len = (nx * nx + ny * ny + nz * nz).sqrt();
                    if len > 1e-6 {
                        [nx / len, ny / len, nz / len]
                    } else {
                        [0.0, 1.0, 0.0]
                    }
                } else {
                    [0.0, 1.0, 0.0]
                };
                let lit = shade_lit([src[0], src[1], src[2]], n, material, exposure);
                // DEBUG (VITARS_UV_DEBUG): paint the interpolated texcoord as R=u.fract,
                // G=v.fract so a coherent per-panel UV mapping reads as smooth red/green
                // gradients, while a scrambled/mis-decoded UV reads as noise - the decisive
                // test for whether a speckled textured draw is a UV bug or genuine atlas content.
                if uv_debug && texture.is_some() {
                    let u = interp(verts[0].uv[0], verts[1].uv[0], verts[2].uv[0]) / uv_div[0];
                    let v = interp(verts[0].uv[1], verts[1].uv[1], verts[2].uv[1]) / uv_div[1];
                    fb.rgba[dst] = ((u - u.floor()) * 255.0) as u8;
                    fb.rgba[dst + 1] = ((v - v.floor()) * 255.0) as u8;
                    fb.rgba[dst + 2] = 40;
                    fb.rgba[dst + 3] = 255;
                } else {
                    fb.rgba[dst..dst + 3].copy_from_slice(&lit);
                    fb.rgba[dst + 3] = 255;
                }
            } else {
                // Straight-alpha src-over blend for 2D sprites.
                let a = (src[3] / 255.0).clamp(0.0, 1.0);
                for ch in 0..3 {
                    let out = src[ch] * a + fb.rgba[dst + ch] as f32 * (1.0 - a);
                    fb.rgba[dst + ch] = out.round().clamp(0.0, 255.0) as u8;
                }
                let out_a = src[3] + fb.rgba[dst + 3] as f32 * (1.0 - a);
                fb.rgba[dst + 3] = out_a.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Twice the signed area of triangle (a, b, c) in screen space (only x,y used).
pub(super) fn edge(a: &[f32; 4], b: &[f32; 4], c: &[f32; 4]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Whether a fragment at depth `z` passes the z-test against the stored depth
/// `stored` under a `SceGxmDepthFunc`. The z-buffer stores nearer = smaller (cleared
/// to +inf), so `LESS`/`LESS_EQUAL` are the ordinary "closer wins" tests. Real titles
/// use `LESS_EQUAL` (its default), which lets a coincident later face tie and repaint -
/// the correct behaviour for the double-sided body panels a strict `LESS` would leave to
/// whichever face happened to draw first. The full enum is honoured so an unusual pass
/// (an ALWAYS/GREATER overlay) reproduces rather than being forced to LESS.
/// One draw's STENCIL state for the software rasterizer, per face (`[front, back]`): the
/// `SceGxmStencilFunc`, the three `SceGxmStencilOp`s (fail, depth-fail, depth-pass), the
/// compare and write masks and the reference - the same words the GPU path maps in
/// `gpu::gxm_stencil_state`.
pub(crate) struct SwStencil {
    pub func: [u32; 2],
    pub ops: [[u32; 3]; 2],
    pub compare_mask: [u8; 2],
    pub write_mask: [u8; 2],
    pub reference: [u8; 2],
    pub two_sided: bool,
}

impl SwStencil {
    /// `None` for GXM's default (ALWAYS with every op KEEP on the faces in use), which cannot
    /// change a pixel or the buffer - so an unmasked draw keeps the fast path.
    pub(crate) fn of(rs: &crate::capture::RenderState) -> Option<SwStencil> {
        let two_sided = rs.two_sided != 0;
        let st = SwStencil {
            func: [rs.front_stencil_func, rs.back_stencil_func],
            ops: [
                [
                    rs.front_stencil_op_fail,
                    rs.front_stencil_op_depth_fail,
                    rs.front_stencil_op_depth_pass,
                ],
                [
                    rs.back_stencil_op_fail,
                    rs.back_stencil_op_depth_fail,
                    rs.back_stencil_op_depth_pass,
                ],
            ],
            compare_mask: [
                rs.front_stencil_compare_mask as u8,
                rs.back_stencil_compare_mask as u8,
            ],
            write_mask: [
                rs.front_stencil_write_mask as u8,
                rs.back_stencil_write_mask as u8,
            ],
            reference: [rs.front_stencil_ref as u8, rs.back_stencil_ref as u8],
            two_sided,
        };
        let default_face =
            |f: usize| (st.func[f] >> 25) & 7 == 7 && st.ops[f].iter().all(|o| o & 7 == 0);
        (!(default_face(0) && (!two_sided || default_face(1)))).then_some(st)
    }
}

/// The GXM stencil comparison, `(ref & mask) FUNC (stored & mask)` - the func is bits 27:25,
/// in the depth func's order.
pub(super) fn stencil_passes(func: u32, reference: u8, stored: u8) -> bool {
    match (func >> 25) & 7 {
        0 => false,
        1 => reference < stored,
        2 => reference == stored,
        3 => reference <= stored,
        4 => reference > stored,
        5 => reference != stored,
        6 => reference >= stored,
        _ => true,
    }
}

pub(super) fn depth_passes(z: f32, stored: f32, func: u32) -> bool {
    const NEVER: u32 = 0x0000_0000;
    const LESS: u32 = 0x0040_0000;
    const EQUAL: u32 = 0x0080_0000;
    const LESS_EQUAL: u32 = 0x00C0_0000;
    const GREATER: u32 = 0x0100_0000;
    const NOT_EQUAL: u32 = 0x0140_0000;
    const GREATER_EQUAL: u32 = 0x0180_0000;
    const ALWAYS: u32 = 0x01C0_0000;
    match func {
        NEVER => false,
        LESS => z < stored,
        EQUAL => z == stored,
        GREATER => z > stored,
        NOT_EQUAL => z != stored,
        GREATER_EQUAL => z >= stored,
        ALWAYS => true,
        LESS_EQUAL => z <= stored,
        // Anything unrecognised is treated as LESS_EQUAL, which is the GXM default.
        _ => z <= stored,
    }
}

