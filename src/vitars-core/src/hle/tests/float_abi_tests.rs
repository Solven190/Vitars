/// Every `#[hostcall]` handler with an `f32`/`f64` parameter or return, as
/// `(module, function)`, found by reading the handlers' own source. A textual scan rather
/// than a list, because the list is the thing under test.
fn float_handlers() -> Vec<(String, String)> {
    // Handler files are the ones hle/dispatch.rs declares, wherever they
    // live across the core's functional folders, plus the split SceGxm
    // handlers and the system services.
    let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let dispatch =
        std::fs::read_to_string(src_dir.join("hle/dispatch.rs")).expect("read hle/dispatch.rs");
    let mut paths = Vec::new();
    for line in dispatch.lines() {
        if let Some(rel) = line
            .trim()
            .strip_prefix("#[path = \"")
            .and_then(|rest| rest.strip_suffix("\"]"))
        {
            if rel.starts_with("tests/") {
                continue;
            }
            paths.push(src_dir.join("hle").join(rel));
        }
    }
    for extra in ["hle/gxm/handlers", "hle/system/services"] {
        let mut stack = vec![src_dir.join(extra)];
        while let Some(d) = stack.pop() {
            for entry in std::fs::read_dir(&d).expect("read handler folder") {
                let path = entry.expect("dir entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    paths.push(path);
                }
            }
        }
    }
    let mut out = Vec::new();
    for path in paths {
        let module = path.file_stem().unwrap().to_string_lossy().to_string();
        if module.ends_with("_tests") || module == "mod" {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read a handler module");
        let mut rest = src.as_str();
        while let Some(at) = rest.find("#[hostcall]") {
            rest = &rest[at + "#[hostcall]".len()..];
            let Some(fn_at) = rest.find("fn ") else { break };
            let sig_end = rest[fn_at..].find('{').map_or(rest.len(), |e| fn_at + e);
            let sig = &rest[fn_at..sig_end];
            let name: String = sig[3..]
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            let floats = sig
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .any(|w| w == "f32" || w == "f64");
            if floats {
                out.push((module.clone(), name));
            }
        }
    }
    out.sort();
    out
}

/// The NID constant(s) whose dispatch arm in this file calls the handler,
/// whatever module path the arm spells (`gxm::f(`, `services::motion::f(`).
fn arms_calling(dispatch: &str, _module: &str, function: &str) -> Vec<String> {
    let needle = format!("::{function}(");
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(at) = dispatch[from..].find(&needle) {
        let at = from + at;
        from = at + needle.len();
        let head = &dispatch[..at];
        let Some(arrow) = head.rfind("=>") else {
            continue;
        };
        let pattern = head[..arrow].trim_end();
        let start = pattern.rfind(['\n', '|']).map_or(0, |i| i + 1);
        out.push(pattern[start..].trim().to_string());
    }
    out
}

/// A handler that takes or returns a float, missing from [`super::float_abi`], is a
/// handler a narrow-marshalling frontend (the browser) calls with 0.0 for every float.
#[test]
fn every_float_handler_is_listed() {
    let dispatch = include_str!("../dispatch.rs");
    let list_at = dispatch
        .find("pub fn float_abi(")
        .expect("float_abi is in this file");
    // A Windows checkout carries CRLF, so the function's closing line is found either way.
    let tail = &dispatch[list_at..];
    let end = tail
        .find("\n}\n")
        .or_else(|| tail.find("\n}\r\n"))
        .expect("its end");
    let list = &tail[..end];
    let handlers = float_handlers();
    assert!(
        handlers
            .iter()
            .any(|(_, f)| f == "set_viewport"),
        "the scan found no float handler at all - it is broken, not passing: {handlers:?}"
    );
    for (module, function) in &handlers {
        let arms = arms_calling(dispatch, module, function);
        assert!(
            !arms.is_empty(),
            "{module}::{function} takes or returns a float but no dispatch arm here calls it"
        );
        for arm in arms {
            // As a whole word: `SET_VIEWPORT` must not pass on `SET_VIEWPORT_ENABLE`.
            let listed = list.match_indices(arm.as_str()).any(|(i, _)| {
                !list[i + arm.len()..].starts_with(|c: char| c.is_alphanumeric() || c == '_')
            });
            assert!(
                listed,
                "{module}::{function} takes or returns a float, and its NID {arm} is not in `float_abi` - \
                 a frontend that marshals only the core registers would pass it 0.0"
            );
        }
    }
}
