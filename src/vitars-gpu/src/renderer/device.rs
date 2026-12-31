//! Device selection and feature gates as pure decisions,
//! written from zero for the refounded renderer
//! (`docs/vulkan-restructure.md`, restart 2026-12-27).
//!
//! This file is the only place capability judgement lives.
//! Instance and device creation elsewhere reads candidate
//! values off the driver (device kind, API version, queue
//! families, feature bits, limits) and hands them here as
//! plain values; this file decides, and everything downstream
//! reads the decision as plain values too. No Vulkan handles,
//! so every gate is testable without a device, and a Mali
//! driver difference is one decision to change here instead
//! of a condition scattered over the renderer.
//!
//! The judgement, in order:
//!
//! - a candidate with no graphics queue cannot render and is
//!   refused by name. Nothing else refuses: the proven
//!   renderer runs on the phone's integrated Mali and on
//!   lavapipe's CPU device alike, so kind ranks candidates, it
//!   never excludes them, and a missing present queue means
//!   headless rendering, not refusal;
//! - queue choice prefers one family that both renders and
//!   presents, so present never synchronises across queues
//!   when the hardware does not force it;
//! - feature gates degrade, they do not refuse. Dual-source
//!   blending, native shader float16, depth clamp, sample-rate
//!   shading, sampler anisotropy, sampler mirror clamp
//!   and full 32-bit indexed draws are each enabled when
//!   the device offers them and named as a fallback path when it
//!   does not, so a missing feature changes one spelling, not
//!   whether the game runs. Anisotropy is clamped to the
//!   device limit, never requested past it;
//! - the API version gates the SPIR-V spelling: 1.1 and above
//!   takes SPIR-V 1.3 with float16 where the shader path uses
//!   it, below that the 1.0 floor spelling stands. The version
//!   is read once here, not re-judged per shader.
//!
//! Selection is deterministic: highest score wins, ties keep
//! the earliest candidate, so the same enumeration always
//! opens the same device and a log can be replayed.

/// What kind of device a candidate is, as the driver reports
/// it. Ranks selection; never refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    Discrete,
    Integrated,
    Virtual,
    Cpu,
    Other,
}

impl DeviceKind {
    fn rank(self) -> u64 {
        match self {
            DeviceKind::Discrete => 4,
            DeviceKind::Integrated => 3,
            DeviceKind::Virtual => 2,
            DeviceKind::Other => 1,
            DeviceKind::Cpu => 0,
        }
    }
}

/// One queue family as read off the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueFamily {
    pub graphics: bool,
    pub present: bool,
    pub queue_count: u32,
    /// Timestamp bits this family spells valid; zero
    /// where its queues write no timestamp at all.
    pub timestamp_valid_bits: u32,
}

/// Feature bits as read off the driver. Plain values: the
/// caller fills them from the feature query, this file judges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeatureBits {
    pub dual_source_blend: bool,
    pub shader_float16: bool,
    pub depth_clamp: bool,
    pub sample_rate_shading: bool,
    pub sampler_anisotropy: bool,
    pub sampler_mirror_clamp_to_edge: bool,
    pub full_draw_index_uint32: bool,
}

/// Limits the gates read. Plain values from the limit query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceLimits {
    pub max_sampler_anisotropy: f32,
    pub max_image_dimension_2d: u32,
}

impl Default for DeviceLimits {
    fn default() -> Self {
        Self {
            max_sampler_anisotropy: 1.0,
            max_image_dimension_2d: 0,
        }
    }
}

/// One enumerated physical device, as plain values.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub kind: DeviceKind,
    /// API version as (major, minor).
    pub api_version: (u32, u32),
    pub queues: Vec<QueueFamily>,
    pub features: FeatureBits,
    /// `VK_KHR_shader_float16_int8` offered: below the
    /// 1.2 promotion the float16 gate needs it enabled
    /// beside the feature struct, so creation reads it
    /// from the decision, never re-enumerates.
    pub float16_extension_offered: bool,
    /// `VK_KHR_sampler_mirror_clamp_to_edge` offered:
    /// below the 1.2 promotion the mirror-clamp gate
    /// needs it enabled beside the sampler spelling.
    pub mirror_clamp_extension_offered: bool,
    pub limits: DeviceLimits,
    /// Device-local memory, for ranking only.
    pub device_memory_bytes: u64,
}

/// Why a candidate cannot render. One reason, named, so the
/// probe log spells the condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceRefusal {
    NoGraphicsQueue,
}

/// Which queues the opened device uses, by family index.
/// `present` is `None` on a headless device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueChoice {
    pub graphics_family: usize,
    pub present_family: Option<usize>,
    /// The chosen graphics family's own timestamp
    /// valid bits, whole: the stamps a submission on
    /// that queue writes mask to these, and zero
    /// records no stamp however another family spells
    /// its own.
    pub timestamp_valid_bits: u32,
}

/// The feature gates as decided: what creation enables, and
/// which fallback spelling each missing feature selects. Read
/// downstream as plain values; never re-judged per draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnabledFeatures {
    pub dual_source_blend: bool,
    pub shader_float16: bool,
    /// Enabling float16 must also enable its extension:
    /// only below the 1.2 promotion.
    pub shader_float16_extension: bool,
    pub depth_clamp: bool,
    pub sample_rate_shading: bool,
    /// Anisotropy level to request, clamped to the device
    /// limit; 1.0 when the feature is absent.
    pub sampler_anisotropy: f32,
    /// The guest mirror-clamp address mode may spell
    /// its exact Vulkan mode; where this stands false
    /// the sampler degrades to mirrored repeat.
    pub sampler_mirror_clamp_to_edge: bool,
    /// Enabling mirror clamp must also enable its
    /// extension: only below the 1.2 promotion.
    pub sampler_mirror_clamp_to_edge_extension: bool,
    /// The full 32-bit indexed-draw range creation
    /// enables where the device offers it; where this
    /// stands false the indexed-index limit judges
    /// every submitted 32-bit value whole.
    pub full_draw_index_uint32: bool,
    /// SPIR-V 1.3 spelling allowed (API 1.1+); otherwise the
    /// 1.0 floor spelling stands.
    pub spirv_1_3: bool,
}

/// The decision for one candidate: refused by name, or
/// accepted with its score, queues and enabled features.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DeviceVerdict {
    Refused(DeviceRefusal),
    Accepted {
        score: u64,
        queues: QueueChoice,
        features: EnabledFeatures,
    },
}

/// Anisotropy the renderer asks for before the device limit
/// clamps it.
pub const REQUESTED_ANISOTROPY: f32 = 16.0;

/// Judge the feature gates for one candidate. Every gate
/// degrades to its fallback spelling; none refuses.
pub fn judge_features(candidate: &Candidate) -> EnabledFeatures {
    let bits = candidate.features;
    // The float16 feature struct is core at 1.2 and an
    // extension below it; the query that filled the bit
    // already refused where neither stood, and the gate
    // re-judges it here so a bit read at the 1.0 floor
    // can never enable what creation cannot spell.
    let shader_float16 = bits.shader_float16
        && candidate.api_version >= (1, 1)
        && (candidate.api_version >= (1, 2) || candidate.float16_extension_offered);
    // Mirror clamp is core at 1.2 behind its feature
    // struct and an extension below it; the bit alone
    // never enables what creation cannot spell.
    let sampler_mirror_clamp_to_edge = bits.sampler_mirror_clamp_to_edge
        && (candidate.api_version >= (1, 2) || candidate.mirror_clamp_extension_offered);
    EnabledFeatures {
        dual_source_blend: bits.dual_source_blend,
        shader_float16,
        shader_float16_extension: shader_float16 && candidate.api_version < (1, 2),
        depth_clamp: bits.depth_clamp,
        sample_rate_shading: bits.sample_rate_shading,
        sampler_anisotropy: if bits.sampler_anisotropy {
            REQUESTED_ANISOTROPY
                .min(candidate.limits.max_sampler_anisotropy)
                .max(1.0)
        } else {
            1.0
        },
        sampler_mirror_clamp_to_edge,
        sampler_mirror_clamp_to_edge_extension: sampler_mirror_clamp_to_edge
            && candidate.api_version < (1, 2),
        full_draw_index_uint32: bits.full_draw_index_uint32,
        spirv_1_3: candidate.api_version >= (1, 1),
    }
}

/// Choose queue families: the first family that both renders
/// and presents when one exists, else the first graphics
/// family and the first present family separately, else
/// headless on the first graphics family.
pub fn choose_queues(candidate: &Candidate) -> Result<QueueChoice, DeviceRefusal> {
    let usable = |family: &QueueFamily| family.queue_count > 0;
    if let Some(index) = candidate
        .queues
        .iter()
        .position(|family| usable(family) && family.graphics && family.present)
    {
        return Ok(QueueChoice {
            graphics_family: index,
            present_family: Some(index),
            timestamp_valid_bits: candidate.queues[index].timestamp_valid_bits,
        });
    }
    let graphics = candidate
        .queues
        .iter()
        .position(|family| usable(family) && family.graphics)
        .ok_or(DeviceRefusal::NoGraphicsQueue)?;
    let present = candidate
        .queues
        .iter()
        .position(|family| usable(family) && family.present);
    Ok(QueueChoice {
        graphics_family: graphics,
        present_family: present,
        timestamp_valid_bits: candidate.queues[graphics].timestamp_valid_bits,
    })
}

/// Rank one candidate. Kind dominates, then whether present
/// shares the graphics family, then device memory in whole
/// gibibytes capped so memory cannot outrank kind, then API
/// version. The exact weights are this file's decision; the
/// test pins the order they produce.
fn score(candidate: &Candidate, queues: QueueChoice) -> u64 {
    let shared_present = u64::from(queues.present_family == Some(queues.graphics_family));
    let memory_gib = (candidate.device_memory_bytes >> 30).min(16);
    let (major, minor) = candidate.api_version;
    candidate.kind.rank() * 1_000_000
        + shared_present * 100_000
        + memory_gib * 1_000
        + u64::from(major.min(9)) * 10
        + u64::from(minor.min(9))
}

/// Judge one candidate whole.
pub fn judge_candidate(candidate: &Candidate) -> DeviceVerdict {
    match choose_queues(candidate) {
        Err(refusal) => DeviceVerdict::Refused(refusal),
        Ok(queues) => DeviceVerdict::Accepted {
            score: score(candidate, queues),
            queues,
            features: judge_features(candidate),
        },
    }
}

/// The selection: which candidate opens, with the queues and
/// features creation enables. Plain values the rest of the
/// renderer reads without re-judging.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceDecision {
    pub candidate_index: usize,
    pub queues: QueueChoice,
    pub features: EnabledFeatures,
}

/// Select the device to open from the enumeration. Highest
/// score wins, ties keep the earliest candidate, refused
/// candidates never win. `None` means no candidate can
/// render, and the caller falls back whole.
pub fn select_device(candidates: &[Candidate]) -> Option<DeviceDecision> {
    let mut best: Option<(u64, DeviceDecision)> = None;
    for (index, candidate) in candidates.iter().enumerate() {
        if let DeviceVerdict::Accepted {
            score,
            queues,
            features,
        } = judge_candidate(candidate)
            && best
                .as_ref()
                .is_none_or(|(best_score, _)| score > *best_score)
        {
            best = Some((
                score,
                DeviceDecision {
                    candidate_index: index,
                    queues,
                    features,
                },
            ));
        }
    }
    best.map(|(_, decision)| decision)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(kind: DeviceKind) -> Candidate {
        Candidate {
            kind,
            api_version: (1, 3),
            queues: vec![QueueFamily {
                graphics: true,
                present: true,
                queue_count: 1,
                timestamp_valid_bits: 64,
            }],
            features: FeatureBits {
                dual_source_blend: true,
                shader_float16: true,
                depth_clamp: true,
                sample_rate_shading: true,
                sampler_anisotropy: true,
                sampler_mirror_clamp_to_edge: true,
                full_draw_index_uint32: true,
            },
            float16_extension_offered: true,
            mirror_clamp_extension_offered: true,
            limits: DeviceLimits {
                max_sampler_anisotropy: 16.0,
                max_image_dimension_2d: 8192,
            },
            device_memory_bytes: 4 << 30,
        }
    }

    #[test]
    fn a_candidate_without_a_graphics_queue_is_refused_by_name() {
        let mut headless_compute = candidate(DeviceKind::Discrete);
        headless_compute.queues = vec![QueueFamily {
            graphics: false,
            present: true,
            queue_count: 1,
            timestamp_valid_bits: 64,
        }];
        assert_eq!(
            judge_candidate(&headless_compute),
            DeviceVerdict::Refused(DeviceRefusal::NoGraphicsQueue)
        );
        // A family with no queues in it does not count either.
        let mut empty_family = candidate(DeviceKind::Discrete);
        empty_family.queues[0].queue_count = 0;
        assert_eq!(
            judge_candidate(&empty_family),
            DeviceVerdict::Refused(DeviceRefusal::NoGraphicsQueue)
        );
        assert_eq!(select_device(&[headless_compute]), None);
        assert_eq!(select_device(&[]), None);
    }

    #[test]
    fn kind_ranks_but_never_excludes() {
        // The phone's integrated device and lavapipe's CPU
        // device both render; discrete merely wins when present.
        let candidates = vec![
            candidate(DeviceKind::Cpu),
            candidate(DeviceKind::Integrated),
            candidate(DeviceKind::Discrete),
        ];
        let decision = select_device(&candidates).expect("a device");
        assert_eq!(decision.candidate_index, 2);
        let decision = select_device(&candidates[..2]).expect("a device");
        assert_eq!(decision.candidate_index, 1);
        let decision = select_device(&candidates[..1]).expect("cpu renders");
        assert_eq!(decision.candidate_index, 0);
    }

    #[test]
    fn ties_keep_the_earliest_candidate() {
        let candidates = vec![
            candidate(DeviceKind::Integrated),
            candidate(DeviceKind::Integrated),
        ];
        assert_eq!(
            select_device(&candidates)
                .expect("a device")
                .candidate_index,
            0
        );
    }

    #[test]
    fn queues_prefer_one_family_for_graphics_and_present() {
        let mut split = candidate(DeviceKind::Integrated);
        split.queues = vec![
            QueueFamily {
                graphics: true,
                present: false,
                queue_count: 1,
                timestamp_valid_bits: 36,
            },
            QueueFamily {
                graphics: false,
                present: true,
                queue_count: 1,
                timestamp_valid_bits: 64,
            },
            QueueFamily {
                graphics: true,
                present: true,
                queue_count: 1,
                timestamp_valid_bits: 0,
            },
        ];
        assert_eq!(
            choose_queues(&split).expect("queues"),
            QueueChoice {
                graphics_family: 2,
                present_family: Some(2),
                // The submitting family's own bits
                // whole: zero here, however the other
                // graphics family spells 36 of its own.
                timestamp_valid_bits: 0,
            }
        );
        // Without a shared family, graphics and present split.
        split.queues.truncate(2);
        assert_eq!(
            choose_queues(&split).expect("queues"),
            QueueChoice {
                graphics_family: 0,
                present_family: Some(1),
                timestamp_valid_bits: 36,
            }
        );
        // Without any present family the device is headless,
        // not refused.
        split.queues.truncate(1);
        assert_eq!(
            choose_queues(&split).expect("queues"),
            QueueChoice {
                graphics_family: 0,
                present_family: None,
                timestamp_valid_bits: 36,
            }
        );
    }

    #[test]
    fn feature_gates_degrade_instead_of_refusing() {
        let mut bare = candidate(DeviceKind::Integrated);
        bare.features = FeatureBits::default();
        bare.api_version = (1, 0);
        let features = judge_features(&bare);
        assert!(!features.dual_source_blend);
        assert!(!features.shader_float16);
        assert!(!features.depth_clamp);
        assert!(!features.sample_rate_shading);
        assert_eq!(features.sampler_anisotropy, 1.0);
        assert!(!features.sampler_mirror_clamp_to_edge);
        assert!(!features.full_draw_index_uint32);
        assert!(!features.spirv_1_3, "API 1.0 keeps the floor spelling");
        // The bare device is still accepted whole.
        assert!(matches!(
            judge_candidate(&bare),
            DeviceVerdict::Accepted { .. }
        ));

        bare.api_version = (1, 1);
        assert!(judge_features(&bare).spirv_1_3);
    }

    #[test]
    fn anisotropy_is_clamped_to_the_device_limit() {
        let mut limited = candidate(DeviceKind::Integrated);
        limited.limits.max_sampler_anisotropy = 4.0;
        assert_eq!(judge_features(&limited).sampler_anisotropy, 4.0);
        limited.limits.max_sampler_anisotropy = 64.0;
        assert_eq!(
            judge_features(&limited).sampler_anisotropy,
            REQUESTED_ANISOTROPY
        );
        // A limit below one never requests below one.
        limited.limits.max_sampler_anisotropy = 0.5;
        assert_eq!(judge_features(&limited).sampler_anisotropy, 1.0);
    }

    #[test]
    fn memory_cannot_outrank_kind() {
        let mut integrated = candidate(DeviceKind::Integrated);
        integrated.device_memory_bytes = 64 << 30;
        let mut discrete = candidate(DeviceKind::Discrete);
        discrete.device_memory_bytes = 1 << 30;
        let candidates = vec![integrated, discrete];
        assert_eq!(
            select_device(&candidates)
                .expect("a device")
                .candidate_index,
            1
        );
    }

    /// Speed shape, run explicitly. Selection runs once at
    /// startup, so the claim is only that it stays trivial
    /// against any real enumeration; this prices 1,024
    /// synthetic candidates on this host and nothing else.
    #[test]
    #[ignore = "bench: run with --ignored"]
    fn bench_select_over_synthetic_enumeration() {
        let candidates: Vec<Candidate> = (0..1024)
            .map(|i| {
                let mut c = candidate(if i % 3 == 0 {
                    DeviceKind::Integrated
                } else {
                    DeviceKind::Cpu
                });
                c.device_memory_bytes = (i as u64 % 8) << 30;
                c
            })
            .collect();
        let rounds = 10_000;
        let start = std::time::Instant::now();
        let mut picked = 0usize;
        for _ in 0..rounds {
            picked += select_device(&candidates)
                .expect("a device")
                .candidate_index;
        }
        eprintln!(
            "device select x{rounds} over 1024 candidates: {:?} (picked sum {picked})",
            start.elapsed()
        );
    }

    #[test]
    fn mirror_clamp_needs_its_promotion_or_extension() {
        // 1.2 core: enabled, no extension beside it.
        let mut core = candidate(DeviceKind::Integrated);
        core.api_version = (1, 2);
        core.mirror_clamp_extension_offered = false;
        let features = judge_features(&core);
        assert!(features.full_draw_index_uint32);
        assert!(features.sampler_mirror_clamp_to_edge);
        assert!(!features.sampler_mirror_clamp_to_edge_extension);
        // Below 1.2 with the extension offered: enabled,
        // and creation must enable the extension with it.
        let mut ext = candidate(DeviceKind::Integrated);
        ext.api_version = (1, 1);
        let features = judge_features(&ext);
        assert!(features.sampler_mirror_clamp_to_edge);
        assert!(features.sampler_mirror_clamp_to_edge_extension);
        ext.api_version = (1, 0);
        assert!(judge_features(&ext).sampler_mirror_clamp_to_edge_extension);
        // Without the extension, or without the feature
        // bit at 1.2, the exact mode never spells.
        ext.mirror_clamp_extension_offered = false;
        assert!(!judge_features(&ext).sampler_mirror_clamp_to_edge);
        core.features.sampler_mirror_clamp_to_edge = false;
        assert!(!judge_features(&core).sampler_mirror_clamp_to_edge);
    }

    #[test]
    fn float16_needs_its_promotion_or_extension() {
        // 1.2 core: enabled, no extension beside it.
        let mut core = candidate(DeviceKind::Integrated);
        core.api_version = (1, 2);
        core.float16_extension_offered = false;
        let features = judge_features(&core);
        assert!(features.shader_float16);
        assert!(!features.shader_float16_extension);
        // 1.1 with the extension offered: enabled, and
        // creation must enable the extension with it.
        let mut ext = candidate(DeviceKind::Integrated);
        ext.api_version = (1, 1);
        let features = judge_features(&ext);
        assert!(features.shader_float16);
        assert!(features.shader_float16_extension);
        // 1.1 without it, and the 1.0 floor: the bit
        // alone never enables what creation cannot spell.
        ext.float16_extension_offered = false;
        assert!(!judge_features(&ext).shader_float16);
        ext.api_version = (1, 0);
        ext.float16_extension_offered = true;
        assert!(!judge_features(&ext).shader_float16);
    }
}
