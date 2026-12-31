//! msaa judgement shapes standing on their own
//! spelled expectations.

use super::*;

fn compiles(wgsl: &str) -> bool {
    super::super::shader::translate(wgsl, None).is_ok()
}

#[test]
fn expand_contract_and_depth_shaders_compile_whole() {
    for samples in [1u32, 2, 4] {
        assert!(compiles(&expand_wgsl(samples)), "expand {samples}");
        for raw in [false, true] {
            for colour in [
                ColourKind::Unorm8,
                ColourKind::Srgb8,
                ColourKind::Float16,
                ColourKind::Raw64,
            ] {
                for alpha_fix in [false, true] {
                    assert!(
                        compiles(&contract_wgsl(samples, raw, colour, alpha_fix, 1)),
                        "contract {samples} raw {raw} colour {colour:?} alpha {alpha_fix}"
                    );
                }
            }
            assert!(compiles(&crop_wgsl(samples, raw)), "crop {samples} raw {raw}");
            let spelling = contract_spelling(samples, raw);
            assert_eq!(spelling.samples, samples);
            assert_eq!(spelling.sample_shading, raw);
            assert_eq!(spelling.min_sample_shading, if raw { 1.0 } else { 0.0 });
            assert!(!spelling.alpha_to_coverage);
        }
        for depth in [true, false] {
            assert!(
                compiles(&depth_expand_wgsl(samples, depth)),
                "depth expand {samples} depth {depth}"
            );
        }
    }
}
