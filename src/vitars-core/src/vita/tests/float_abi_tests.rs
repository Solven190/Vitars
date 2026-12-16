/// Every `#[hostcall]` handler with an `f32`/`f64` parameter or return, as
/// `(module, function)`, found by reading the handlers' own source. A textual scan rather
/// than a list, because the list is the thing under test.
fn float_handlers() -> Vec<(String, String)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/vita");
    let mut out = Vec::new();
    let mut stack = vec![dir.clone()];
    let mut paths = Vec::new();
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).expect("read src/vita") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                paths.push(path);
            }
        }
    }
    for path in paths {
        // The dispatch calls `module::function`, where module is the first
        // component under src/vita (a file stem, or a folder for split modules).
        let module = path
            .strip_prefix(&dir)
            .unwrap()
            .components()
            .next()
            .unwrap()
            .as_os_str()
            .to_string_lossy()
            .trim_end_matches(".rs")
            .to_string();
        if module == "tests" {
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
    let dispatch = include_str!("../mod.rs");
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
            .any(|(m, f)| m == "gxm" && f == "set_viewport"),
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
