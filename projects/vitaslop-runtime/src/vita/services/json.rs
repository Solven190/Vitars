//! SceLibJson: the C++ JSON library (`sce::Json`).

use super::*;

/// `SCE_JSON_ERROR_UNLOADED`: the library has not been initialised.
const JSON_ERROR_UNLOADED: i32 = 0x8092_0110u32 as i32;

/// `SCE_JSON_ERROR_LOADED`: the library has already been initialised.
const JSON_ERROR_LOADED: i32 = 0x8092_0111u32 as i32;

/// `SCE_JSON_ERROR_MEM_ALLOC`: internal memory allocation failure.
const JSON_ERROR_MEM_ALLOC: i32 = 0x8092_0102u32 as i32;

/// `SCE_JSON_PARSER_ERROR_EMPTY_BUF`: `InitParameter.bufSize` is 0.
const JSON_ERROR_EMPTY_BUF: i32 = 0x8092_0105u32 as i32;

/// `SCE_JSON_PARSER_ERROR_INVALID_TOKEN`: invalid character in the parsed data.
const JSON_ERROR_INVALID_TOKEN: i32 = 0x8092_0101u32 as i32;

/// `ValueType::NullValue`.
const JSON_TYPE_NULL: u32 = 0;

/// `ValueType::BoolValue`.
const JSON_TYPE_BOOL: u32 = 1;

/// `ValueType::IntValue`.
const JSON_TYPE_INT: u32 = 2;

/// `ValueType::UIntValue`.
const JSON_TYPE_UINT: u32 = 3;

/// `ValueType::RealValue`.
const JSON_TYPE_REAL: u32 = 4;

/// `ValueType::StringValue`.
const JSON_TYPE_STRING: u32 = 5;

/// `ValueType::ArrayValue`.
const JSON_TYPE_ARRAY: u32 = 6;

/// `ValueType::ObjectValue`.
const JSON_TYPE_OBJECT: u32 = 7;

/// Value: parent offset.
const JSON_VALUE_PARENT: u32 = 0;

/// Value: null-access callback offset.
const JSON_VALUE_CB: u32 = 4;

/// Value: payload union offset.
const JSON_VALUE_UNION: u32 = 8;

/// Value: `unused`, holding the null-access callback's userData.
const JSON_VALUE_USER_DATA: u32 = 16;

/// Value: type offset.
const JSON_VALUE_TYPE: u32 = 20;

/// Value: size in bytes.
const JSON_VALUE_SIZE: u32 = 24;

/// Implementation block: length / count offset.
const JSON_IMPL_LEN: u32 = 0;

/// Implementation block: capacity offset.
const JSON_IMPL_CAP: u32 = 4;

/// Implementation block: elements / bytes offset.
const JSON_IMPL_DATA: u32 = 8;

/// Pair: key offset.
const JSON_PAIR_KEY: u32 = 0;

/// Pair: value offset.
const JSON_PAIR_VALUE: u32 = 8;

/// Pair: size in bytes.
const JSON_PAIR_SIZE: u32 = 32;

/// Iterator block: container offset.
const JSON_ITER_CONTAINER: u32 = 0;

/// Iterator block: index offset.
const JSON_ITER_INDEX: u32 = 4;

/// InitParameter: allocator offset.
const JSON_PARAM_ALLOCATOR: u32 = 0;

/// InitParameter: userData offset.
const JSON_PARAM_USER_DATA: u32 = 4;

/// InitParameter: bufSize offset.
const JSON_PARAM_BUF_SIZE: u32 = 8;

/// Longest C string read from the guest (a key or a `const char*` argument).
const JSON_MAX_CSTR: usize = 1 << 20;

/// Deepest nesting the parser and the guest-tree walks follow; deeper input is
/// refused rather than recursed without bound.
const JSON_MAX_DEPTH: usize = 256;

/// Longest guest string `json_string_bytes` ever copies: a guest-controlled
/// length past this is truncated, so one crafted string cannot make the host
/// allocate the whole guest memory per call.
const JSON_MAX_STRING_BYTES: usize = 1 << 20;

/// `base + off` as a guest address, or None when it wraps past the end of
/// the guest address space.
fn json_addr(base: u32, off: u32) -> Option<u32> {
    base.checked_add(off)
}

/// Guest-element address `base + i * size`, or None when it wraps.
fn json_elem_addr(base: u32, i: u32, size: u32) -> Option<u32> {
    u32::try_from(base as u64 + i as u64 * size as u64).ok()
}

/// Whether `[base, base + count * size)` lies inside the provisioned guest
/// region. An empty range is always fine.
fn json_elems_in_guest(ctx: &GuestCtx, base: u32, count: u32, size: u32) -> bool {
    if count == 0 {
        return true;
    }
    let start = base as u64;
    let Some(end) = start.checked_add(count as u64 * size as u64) else {
        return false;
    };
    start >= ctx.base as u64 && end <= ctx.base as u64 + ctx.mem.len() as u64
}

/// A validated array span: (count, cap, elems). None when the block is
/// corrupt: count past capacity, or the element range outside guest memory.
/// A block the library itself built always validates; only a hand-crafted
/// block can fail it.
fn json_array_span(ctx: &GuestCtx, imp: u32) -> Option<(u32, u32, u32)> {
    let count = ctx.read_u32(json_addr(imp, JSON_IMPL_LEN)?);
    let cap = ctx.read_u32(json_addr(imp, JSON_IMPL_CAP)?);
    let elems = ctx.read_u32(json_addr(imp, JSON_IMPL_DATA)?);
    if count > cap || !json_elems_in_guest(ctx, elems, count, JSON_VALUE_SIZE) {
        return None;
    }
    Some((count, cap, elems))
}

/// A validated object span: (count, cap, pairs), as `json_array_span`.
fn json_object_span(ctx: &GuestCtx, imp: u32) -> Option<(u32, u32, u32)> {
    let count = ctx.read_u32(json_addr(imp, JSON_IMPL_LEN)?);
    let cap = ctx.read_u32(json_addr(imp, JSON_IMPL_CAP)?);
    let pairs = ctx.read_u32(json_addr(imp, JSON_IMPL_DATA)?);
    if count > cap || !json_elems_in_guest(ctx, pairs, count, JSON_PAIR_SIZE) {
        return None;
    }
    Some((count, cap, pairs))
}

/// SceLibJson's library state: what `Initializer::initialize` was given.
#[derive(Default)]
pub struct JsonState {
    initialized: bool,
    allocator: u32,
    user_data: u32,
    buf_size: u32,
    /// The shared empty cells the wrong-type getters and the miss paths hand
    /// back, allocated once on first use and kept for the run. The bump
    /// allocator never reclaims guest heap, so a fresh cell per call would
    /// leak one small block per call forever; one cell per kind bounds that
    /// to six blocks per process. A guest that writes through the const
    /// reference poisons later reads, as writing through any const reference
    /// would; nothing in the engine writes through them.
    shared_zero_cell: u32,
    shared_empty_value: u32,
    shared_empty_string: u32,
    shared_empty_array: u32,
    shared_empty_object: u32,
    shared_empty_pair: u32,
}

/// A JSON value, host-side: the shape `Parser::parse` builds and
/// `Value::serialize` renders. No guest addresses in it, so the parser and
/// the serializer are testable without a guest.
#[derive(Clone, Debug, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Real(f64),
    Str(String),
    Arr(Vec<JsonValue>),
    Obj(Vec<(String, JsonValue)>),
}

/// Render a value as compact JSON text.
fn json_serialize(v: &JsonValue, out: &mut String) {
    match v {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Int(n) => out.push_str(&n.to_string()),
        JsonValue::UInt(n) => out.push_str(&n.to_string()),
        JsonValue::Real(x) => json_push_real(*x, out),
        JsonValue::Str(s) => json_push_string(s, out),
        JsonValue::Arr(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                json_serialize(item, out);
            }
            out.push(']');
        }
        JsonValue::Obj(pairs) => {
            out.push('{');
            for (i, (k, item)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                json_push_string(k, out);
                out.push(':');
                json_serialize(item, out);
            }
            out.push('}');
        }
    }
}

/// The string representation `Value::toString` writes: a string value as
/// itself, anything else as its JSON text.
fn json_to_string(v: &JsonValue, out: &mut String) {
    match v {
        JsonValue::Str(s) => out.push_str(s),
        _ => json_serialize(v, out),
    }
}

/// A real number as JSON text: shortest round-trip form, always with a point
/// or exponent so it re-parses as a real rather than an integer. A non-finite
/// value has no JSON form and renders as null.
fn json_push_real(x: f64, out: &mut String) {
    if !x.is_finite() {
        out.push_str("null");
        return;
    }
    let s = format!("{x}");
    out.push_str(&s);
    if !s.contains(['.', 'e', 'E']) {
        out.push_str(".0");
    }
}

/// A string as JSON text, quoted and escaped; non-ASCII bytes pass through.
fn json_push_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// The JSON reader: objects, arrays, strings with escapes and `\u` pairs,
/// numbers (integral when they fit, real otherwise), `true`/`false`/`null`.
/// Duplicate object keys keep the last value. Anything malformed, or nested
/// past `JSON_MAX_DEPTH`, is an error, never a partial value.
struct JsonParser<'a> {
    text: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(text: &str) -> Result<JsonValue, ()> {
        let mut p = JsonParser {
            text: text.as_bytes(),
            pos: 0,
        };
        p.skip_ws();
        let v = p.value(0)?;
        p.skip_ws();
        if p.pos != p.text.len() {
            return Err(());
        }
        Ok(v)
    }

    fn peek(&self) -> Option<u8> {
        self.text.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek();
        if b.is_some() {
            self.pos += 1;
        }
        b
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, b: u8) -> Result<(), ()> {
        if self.bump() == Some(b) {
            Ok(())
        } else {
            Err(())
        }
    }

    fn lit(&mut self, s: &str) -> Result<(), ()> {
        if self.text[self.pos..].starts_with(s.as_bytes()) {
            self.pos += s.len();
            Ok(())
        } else {
            Err(())
        }
    }

    fn value(&mut self, depth: usize) -> Result<JsonValue, ()> {
        if depth > JSON_MAX_DEPTH {
            return Err(());
        }
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(JsonValue::Str(self.string()?)),
            Some(b't') => {
                self.lit("true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.lit("false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') => {
                self.lit("null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-') | Some(b'0'..=b'9') => self.number(),
            _ => Err(()),
        }
    }

    fn object(&mut self, depth: usize) -> Result<JsonValue, ()> {
        self.expect(b'{')?;
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Obj(pairs));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(());
            }
            let key = self.string()?;
            self.skip_ws();
            self.expect(b':')?;
            self.skip_ws();
            let v = self.value(depth + 1)?;
            match pairs.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = v,
                None => pairs.push((key, v)),
            }
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err(()),
            }
        }
        Ok(JsonValue::Obj(pairs))
    }

    fn array(&mut self, depth: usize) -> Result<JsonValue, ()> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Arr(items));
        }
        loop {
            self.skip_ws();
            items.push(self.value(depth + 1)?);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => break,
                _ => return Err(()),
            }
        }
        Ok(JsonValue::Arr(items))
    }

    fn string(&mut self) -> Result<String, ()> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let b = self.bump().ok_or(())?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let e = self.bump().ok_or(())?;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let cp = self.hex4()?;
                            if (0xD800..0xDC00).contains(&cp) {
                                if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                                    return Err(());
                                }
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err(());
                                }
                                let c = 0x1_0000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                out.push(char::from_u32(c).ok_or(())?);
                            } else if (0xDC00..0xE000).contains(&cp) {
                                return Err(());
                            } else {
                                out.push(char::from_u32(cp).ok_or(())?);
                            }
                        }
                        _ => return Err(()),
                    }
                }
                0x00..=0x1F => return Err(()),
                _ => {
                    // Raw UTF-8: the whole input was validated up front, so
                    // copy the sequence this leading byte starts.
                    let n = json_utf8_len(b);
                    let start = self.pos - 1;
                    let end = start + n;
                    if end > self.text.len() {
                        return Err(());
                    }
                    let s = std::str::from_utf8(&self.text[start..end]).map_err(|_| ())?;
                    out.push_str(s);
                    self.pos = end;
                }
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, ()> {
        let mut v = 0u32;
        for _ in 0..4 {
            let b = self.bump().ok_or(())?;
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return Err(()),
            };
            v = (v << 4) | d;
        }
        Ok(v)
    }

    fn number(&mut self) -> Result<JsonValue, ()> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(()),
        }
        let mut is_real = false;
        if self.peek() == Some(b'.') {
            is_real = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_real = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let tok = std::str::from_utf8(&self.text[start..self.pos]).map_err(|_| ())?;
        if is_real {
            let x: f64 = tok.parse().map_err(|_| ())?;
            if !x.is_finite() {
                return Err(());
            }
            Ok(JsonValue::Real(x))
        } else if let Ok(n) = tok.parse::<i64>() {
            Ok(JsonValue::Int(n))
        } else if let Ok(n) = tok.parse::<u64>() {
            Ok(JsonValue::UInt(n))
        } else {
            let x: f64 = tok.parse().map_err(|_| ())?;
            if !x.is_finite() {
                return Err(());
            }
            Ok(JsonValue::Real(x))
        }
    }
}

/// Length of the UTF-8 sequence a leading byte starts.
fn json_utf8_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b < 0xE0 {
        2
    } else if b < 0xF0 {
        3
    } else {
        4
    }
}

/// The payload union of the value at `at` (0 for a null address).
fn json_value_union_u64(ctx: &GuestCtx, at: u32) -> u64 {
    if at == 0 {
        return 0;
    }
    let Some(lo_at) = json_addr(at, JSON_VALUE_UNION) else {
        return 0;
    };
    let Some(hi_at) = json_addr(at, JSON_VALUE_UNION + 4) else {
        return 0;
    };
    let lo = ctx.read_u32(lo_at) as u64;
    let hi = ctx.read_u32(hi_at) as u64;
    lo | (hi << 32)
}

/// The type of the value at `at` (null for a null address or a bad type).
fn json_value_type(ctx: &GuestCtx, at: u32) -> u32 {
    if at == 0 {
        return JSON_TYPE_NULL;
    }
    let Some(ty_at) = json_addr(at, JSON_VALUE_TYPE) else {
        return JSON_TYPE_NULL;
    };
    match ctx.read_u32(ty_at) {
        t @ 0..=7 => t,
        _ => JSON_TYPE_NULL,
    }
}

/// Zero the 24 bytes of a value: a null value with no parent and no callback.
fn json_init_value(ctx: &mut GuestCtx, at: u32) {
    if at.checked_add(JSON_VALUE_SIZE).is_none() {
        return;
    }
    ctx.write_bytes(at, &[0u8; JSON_VALUE_SIZE as usize]);
}

/// The bytes of the string at `at` (empty for a null address or no impl).
fn json_string_bytes(ctx: &GuestCtx, at: u32) -> Vec<u8> {
    if at == 0 {
        return Vec::new();
    }
    let imp = ctx.read_u32(at);
    if imp == 0 {
        return Vec::new();
    }
    let Some(len_at) = json_addr(imp, JSON_IMPL_LEN) else {
        return Vec::new();
    };
    let Some(data_at) = json_addr(imp, JSON_IMPL_DATA) else {
        return Vec::new();
    };
    let len = (ctx.read_u32(len_at) as usize).min(JSON_MAX_STRING_BYTES);
    ctx.read_bytes(data_at, len)
}

/// The text of the string at `at`.
fn json_string_text(ctx: &GuestCtx, at: u32) -> String {
    String::from_utf8_lossy(&json_string_bytes(ctx, at)).into_owned()
}

/// The length of the string at `at`.
fn json_string_len(ctx: &GuestCtx, at: u32) -> u32 {
    if at == 0 {
        return 0;
    }
    let imp = ctx.read_u32(at);
    if imp == 0 {
        0
    } else {
        match json_addr(imp, JSON_IMPL_LEN) {
            Some(len_at) => ctx.read_u32(len_at),
            None => 0,
        }
    }
}

/// A fresh string implementation holding `bytes`, or 0 when the guest heap
/// is exhausted (the string then reads as empty).
fn json_alloc_string(ctx: &mut GuestCtx, st: &mut VitaState, bytes: &[u8]) -> u32 {
    let Ok(total) = u32::try_from(bytes.len() as u64 + JSON_IMPL_DATA as u64 + 1) else {
        return 0;
    };
    let imp = st.galloc(total, 4);
    if imp == 0 {
        return 0;
    }
    ctx.write_u32(imp + JSON_IMPL_LEN, bytes.len() as u32);
    ctx.write_u32(imp + JSON_IMPL_CAP, bytes.len() as u32 + 1);
    ctx.write_bytes(imp + JSON_IMPL_DATA, bytes);
    ctx.write_bytes(imp + JSON_IMPL_DATA + bytes.len() as u32, &[0]);
    imp
}

/// Set the string at `at` to `bytes`. False when the guest heap is
/// exhausted (the string then reads as empty): a caller writing a key must
/// fail on false rather than keep a keyless pair.
fn json_set_string(ctx: &mut GuestCtx, st: &mut VitaState, at: u32, bytes: &[u8]) -> bool {
    let imp = json_alloc_string(ctx, st, bytes);
    ctx.write_u32(at, imp);
    imp != 0
}

/// The array implementation behind the array at `at` (0 for none).
fn json_array_impl(ctx: &GuestCtx, at: u32) -> u32 {
    if at == 0 {
        0
    } else {
        ctx.read_u32(at)
    }
}

/// The element count of the array at `at`.
fn json_array_count(ctx: &GuestCtx, at: u32) -> u32 {
    let imp = json_array_impl(ctx, at);
    if imp == 0 {
        0
    } else {
        match json_addr(imp, JSON_IMPL_LEN) {
            Some(len_at) => ctx.read_u32(len_at),
            None => 0,
        }
    }
}

/// A fresh array implementation with room for `cap` values, or 0.
fn json_alloc_array(ctx: &mut GuestCtx, st: &mut VitaState, cap: u32) -> u32 {
    let imp = st.galloc(12, 4);
    if imp == 0 {
        return 0;
    }
    let elems = if cap == 0 {
        0
    } else {
        match cap.checked_mul(JSON_VALUE_SIZE) {
            Some(n) => st.galloc(n, 8),
            None => return 0,
        }
    };
    if cap != 0 && elems == 0 {
        return 0;
    }
    ctx.write_u32(imp + JSON_IMPL_LEN, 0);
    ctx.write_u32(imp + JSON_IMPL_CAP, cap);
    ctx.write_u32(imp + JSON_IMPL_DATA, elems);
    imp
}

/// The object implementation behind the object at `at` (0 for none).
fn json_object_impl(ctx: &GuestCtx, at: u32) -> u32 {
    if at == 0 {
        0
    } else {
        ctx.read_u32(at)
    }
}

/// The pair count of the object at `at`.
fn json_object_count(ctx: &GuestCtx, at: u32) -> u32 {
    let imp = json_object_impl(ctx, at);
    if imp == 0 {
        0
    } else {
        match json_addr(imp, JSON_IMPL_LEN) {
            Some(len_at) => ctx.read_u32(len_at),
            None => 0,
        }
    }
}

/// A fresh object implementation with room for `cap` pairs, or 0.
fn json_alloc_object(ctx: &mut GuestCtx, st: &mut VitaState, cap: u32) -> u32 {
    let imp = st.galloc(12, 4);
    if imp == 0 {
        return 0;
    }
    let pairs = if cap == 0 {
        0
    } else {
        match cap.checked_mul(JSON_PAIR_SIZE) {
            Some(n) => st.galloc(n, 8),
            None => return 0,
        }
    };
    if cap != 0 && pairs == 0 {
        return 0;
    }
    ctx.write_u32(imp + JSON_IMPL_LEN, 0);
    ctx.write_u32(imp + JSON_IMPL_CAP, cap);
    ctx.write_u32(imp + JSON_IMPL_DATA, pairs);
    imp
}

/// The (container, index) an iterator at `at` names (nowhere for none).
fn json_iter_pos(ctx: &GuestCtx, at: u32) -> (u32, u32) {
    if at == 0 {
        return (0, 0);
    }
    let imp = ctx.read_u32(at);
    if imp == 0 {
        return (0, 0);
    }
    let Some(container_at) = json_addr(imp, JSON_ITER_CONTAINER) else {
        return (0, 0);
    };
    let Some(index_at) = json_addr(imp, JSON_ITER_INDEX) else {
        return (0, 0);
    };
    (
        ctx.read_u32(container_at),
        ctx.read_u32(index_at),
    )
}

/// A fresh iterator block naming (`container`, `index`), or 0.
fn json_alloc_iter(ctx: &mut GuestCtx, st: &mut VitaState, container: u32, index: u32) -> u32 {
    let imp = st.galloc(8, 4);
    if imp == 0 {
        return 0;
    }
    ctx.write_u32(imp + JSON_ITER_CONTAINER, container);
    ctx.write_u32(imp + JSON_ITER_INDEX, index);
    imp
}

/// A fresh empty value object, or 0: what a lookup that finds nothing hands
/// back, so the caller gets a null value rather than a null pointer.
fn json_empty_value(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    let v = st.galloc(JSON_VALUE_SIZE, 8);
    if v != 0 {
        json_init_value(ctx, v);
    }
    v
}

/// A fresh empty pair object, or 0.
fn json_empty_pair(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    let p = st.galloc(JSON_PAIR_SIZE, 8);
    if p != 0 && !json_init_pair(ctx, st, p, b"") {
        return 0;
    }
    p
}

/// Set a pair slot: `key`, an empty value. False when the slot is
/// unaddressable or the key cannot be allocated.
fn json_init_pair(ctx: &mut GuestCtx, st: &mut VitaState, slot: u32, key: &[u8]) -> bool {
    if slot.checked_add(JSON_PAIR_SIZE).is_none() {
        return false;
    }
    if !json_set_string(ctx, st, slot + JSON_PAIR_KEY, key) {
        return false;
    }
    ctx.write_u32(slot + 4, 0);
    json_init_value(ctx, slot + JSON_PAIR_VALUE);
    true
}

/// Copy one pair: the key is deep-copied, the value is copied whole. False
/// when a slot is unaddressable or the key cannot be allocated.
fn json_copy_pair(ctx: &mut GuestCtx, st: &mut VitaState, dst: u32, src: u32, depth: usize) -> bool {
    if dst.checked_add(JSON_PAIR_SIZE).is_none()
        || src.checked_add(JSON_PAIR_SIZE).is_none()
    {
        return false;
    }
    let key = json_string_bytes(ctx, src + JSON_PAIR_KEY);
    if !json_set_string(ctx, st, dst + JSON_PAIR_KEY, &key) {
        return false;
    }
    ctx.write_u32(dst + 4, ctx.read_u32(src + 4));
    json_copy_value(ctx, st, dst + JSON_PAIR_VALUE, src + JSON_PAIR_VALUE, depth, false);
    true
}

/// Deep-copy the string at `src` (empty for a null address), as a fresh
/// string object (a 4-byte object over a fresh impl).
fn json_copy_string_obj(ctx: &mut GuestCtx, st: &mut VitaState, src: u32) -> u32 {
    let bytes = json_string_bytes(ctx, src);
    let imp = json_alloc_string(ctx, st, &bytes);
    if imp == 0 {
        return 0;
    }
    let obj = st.galloc(4, 4);
    if obj == 0 {
        return 0;
    }
    ctx.write_u32(obj, imp);
    obj
}

/// Deep-copy the array at `src` (empty for a null address), as a fresh impl.
fn json_copy_array_impl(ctx: &mut GuestCtx, st: &mut VitaState, src: u32, depth: usize) -> u32 {
    if depth > JSON_MAX_DEPTH {
        return json_alloc_array(ctx, st, 0);
    }
    let Some((count, _cap, src_elems)) =
        json_array_span(ctx, json_array_impl(ctx, src))
    else {
        return 0;
    };
    let imp = json_alloc_array(ctx, st, count);
    if imp == 0 {
        return 0;
    }
    let dst_elems = ctx.read_u32(imp + JSON_IMPL_DATA);
    for i in 0..count {
        let Some(dst_at) = json_elem_addr(dst_elems, i, JSON_VALUE_SIZE) else {
            return 0;
        };
        let Some(src_at) = json_elem_addr(src_elems, i, JSON_VALUE_SIZE) else {
            return 0;
        };
        json_copy_value(
            ctx,
            st,
            dst_at,
            src_at,
            depth + 1,
            false,
        );
    }
    ctx.write_u32(imp + JSON_IMPL_LEN, count);
    imp
}

/// Deep-copy the array at `src`, as a fresh array object (a 4-byte object
/// over a fresh impl).
fn json_copy_array_obj(ctx: &mut GuestCtx, st: &mut VitaState, src: u32, depth: usize) -> u32 {
    let imp = json_copy_array_impl(ctx, st, src, depth);
    if imp == 0 {
        return 0;
    }
    let obj = st.galloc(4, 4);
    if obj == 0 {
        return 0;
    }
    ctx.write_u32(obj, imp);
    obj
}

/// Deep-copy the object at `src` (empty for a null address), as a fresh impl.
fn json_copy_object_impl(ctx: &mut GuestCtx, st: &mut VitaState, src: u32, depth: usize) -> u32 {
    if depth > JSON_MAX_DEPTH {
        return json_alloc_object(ctx, st, 0);
    }
    let Some((count, _cap, src_pairs)) =
        json_object_span(ctx, json_object_impl(ctx, src))
    else {
        return 0;
    };
    let imp = json_alloc_object(ctx, st, count);
    if imp == 0 {
        return 0;
    }
    let dst_pairs = ctx.read_u32(imp + JSON_IMPL_DATA);
    for i in 0..count {
        let Some(dst_at) = json_elem_addr(dst_pairs, i, JSON_PAIR_SIZE) else {
            return 0;
        };
        let Some(src_at) = json_elem_addr(src_pairs, i, JSON_PAIR_SIZE) else {
            return 0;
        };
        if !json_copy_pair(ctx, st, dst_at, src_at, depth + 1) {
            return 0;
        }
    }
    ctx.write_u32(imp + JSON_IMPL_LEN, count);
    imp
}

/// Deep-copy the object at `src`, as a fresh object object (a 4-byte object
/// over a fresh impl).
fn json_copy_object_obj(ctx: &mut GuestCtx, st: &mut VitaState, src: u32, depth: usize) -> u32 {
    let imp = json_copy_object_impl(ctx, st, src, depth);
    if imp == 0 {
        return 0;
    }
    let obj = st.galloc(4, 4);
    if obj == 0 {
        return 0;
    }
    ctx.write_u32(obj, imp);
    obj
}

/// Point every element of the array at `array` at `parent`.
fn json_set_array_parents(ctx: &mut GuestCtx, array: u32, parent: u32) {
    let Some((count, _cap, elems)) =
        json_array_span(ctx, json_array_impl(ctx, array))
    else {
        return;
    };
    for i in 0..count {
        let Some(at) = json_elem_addr(elems, i, JSON_VALUE_SIZE)
            .and_then(|a| json_addr(a, JSON_VALUE_PARENT))
        else {
            return;
        };
        ctx.write_u32(at, parent);
    }
}

/// Point every pair value of the object at `object` at `parent`.
fn json_set_object_parents(ctx: &mut GuestCtx, object: u32, parent: u32) {
    let Some((count, _cap, pairs)) =
        json_object_span(ctx, json_object_impl(ctx, object))
    else {
        return;
    };
    for i in 0..count {
        let Some(at) = json_elem_addr(pairs, i, JSON_PAIR_SIZE)
            .and_then(|a| json_addr(a, JSON_PAIR_VALUE + JSON_VALUE_PARENT))
        else {
            return;
        };
        ctx.write_u32(at, parent);
    }
}

/// Copy the value at `src` into `dst`, deep-copying a container. With
/// `keep_identity` the destination keeps its own parent, callback and
/// userData (assignment); without it those come from the source (copy
/// construction). A container adopted here points its children at `dst`.
fn json_copy_value(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    dst: u32,
    src: u32,
    depth: usize,
    keep_identity: bool,
) {
    if dst == 0 || dst == src {
        return;
    }
    if dst.checked_add(JSON_VALUE_SIZE).is_none() {
        return;
    }
    if src == 0 || depth > JSON_MAX_DEPTH {
        json_init_value(ctx, dst);
        return;
    }
    if src.checked_add(JSON_VALUE_SIZE).is_none() {
        json_init_value(ctx, dst);
        return;
    }
    let ty = json_value_type(ctx, src);
    let union = json_value_union_u64(ctx, src);
    match ty {
        JSON_TYPE_STRING => {
            let obj = json_copy_string_obj(ctx, st, union as u32);
            if obj == 0 {
                return;
            }
            ctx.write_bytes(dst + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(dst + JSON_VALUE_TYPE, JSON_TYPE_STRING);
        }
        JSON_TYPE_ARRAY => {
            let obj = json_copy_array_obj(ctx, st, union as u32, depth + 1);
            if obj == 0 {
                return;
            }
            ctx.write_bytes(dst + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(dst + JSON_VALUE_TYPE, JSON_TYPE_ARRAY);
            json_set_array_parents(ctx, obj, dst);
        }
        JSON_TYPE_OBJECT => {
            let obj = json_copy_object_obj(ctx, st, union as u32, depth + 1);
            if obj == 0 {
                return;
            }
            ctx.write_bytes(dst + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(dst + JSON_VALUE_TYPE, JSON_TYPE_OBJECT);
            json_set_object_parents(ctx, obj, dst);
        }
        _ => {
            ctx.write_bytes(dst + JSON_VALUE_UNION, &union.to_le_bytes());
            ctx.write_u32(dst + JSON_VALUE_TYPE, ty);
        }
    }
    if !keep_identity {
        ctx.write_u32(dst + JSON_VALUE_PARENT, ctx.read_u32(src + JSON_VALUE_PARENT));
        ctx.write_u32(dst + JSON_VALUE_CB, ctx.read_u32(src + JSON_VALUE_CB));
        ctx.write_u32(
            dst + JSON_VALUE_USER_DATA,
            ctx.read_u32(src + JSON_VALUE_USER_DATA),
        );
    }
}

/// Read the guest value at `at` into the host model.
fn json_read_value(ctx: &GuestCtx, at: u32, depth: usize) -> JsonValue {
    if at == 0 || depth > JSON_MAX_DEPTH {
        return JsonValue::Null;
    }
    match json_value_type(ctx, at) {
        JSON_TYPE_BOOL => JsonValue::Bool(ctx.read_u32(at + JSON_VALUE_UNION) != 0),
        JSON_TYPE_INT => JsonValue::Int(json_value_union_u64(ctx, at) as i64),
        JSON_TYPE_UINT => JsonValue::UInt(json_value_union_u64(ctx, at)),
        JSON_TYPE_REAL => JsonValue::Real(f64::from_bits(json_value_union_u64(ctx, at))),
        JSON_TYPE_STRING => {
            JsonValue::Str(json_string_text(ctx, json_value_union_u64(ctx, at) as u32))
        }
        JSON_TYPE_ARRAY => {
            let arr = json_value_union_u64(ctx, at) as u32;
            let Some((count, _cap, elems)) =
                json_array_span(ctx, json_array_impl(ctx, arr))
            else {
                return JsonValue::Null;
            };
            let mut items = Vec::new();
            for i in 0..count {
                let Some(ea) = json_elem_addr(elems, i, JSON_VALUE_SIZE) else {
                    return JsonValue::Null;
                };
                items.push(json_read_value(ctx, ea, depth + 1));
            }
            JsonValue::Arr(items)
        }
        JSON_TYPE_OBJECT => {
            let obj = json_value_union_u64(ctx, at) as u32;
            let Some((count, _cap, pairs)) =
                json_object_span(ctx, json_object_impl(ctx, obj))
            else {
                return JsonValue::Null;
            };
            let mut out = Vec::new();
            for i in 0..count {
                let Some(pair) = json_elem_addr(pairs, i, JSON_PAIR_SIZE) else {
                    return JsonValue::Null;
                };
                let key = json_string_text(ctx, pair + JSON_PAIR_KEY);
                let Some(val_at) = json_addr(pair, JSON_PAIR_VALUE) else {
                    return JsonValue::Null;
                };
                let value = json_read_value(ctx, val_at, depth + 1);
                out.push((key, value));
            }
            JsonValue::Obj(out)
        }
        _ => JsonValue::Null,
    }
}

/// Write the host model into the guest value at `at`, with `parent` as its
/// parent and no callback. False when the guest heap is exhausted (the value
/// is then left partly written).
fn json_write_value(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    at: u32,
    v: &JsonValue,
    parent: u32,
    depth: usize,
) -> bool {
    if at == 0 {
        return false;
    }
    if at.checked_add(JSON_VALUE_SIZE).is_none() {
        return false;
    }
    if depth > JSON_MAX_DEPTH {
        json_init_value(ctx, at);
        return true;
    }
    match v {
        JsonValue::Null => {
            ctx.write_bytes(at + JSON_VALUE_UNION, &0u64.to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_NULL);
        }
        JsonValue::Bool(b) => {
            ctx.write_bytes(at + JSON_VALUE_UNION, &(*b as u64).to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_BOOL);
        }
        JsonValue::Int(n) => {
            ctx.write_bytes(at + JSON_VALUE_UNION, &(*n as u64).to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_INT);
        }
        JsonValue::UInt(n) => {
            ctx.write_bytes(at + JSON_VALUE_UNION, &n.to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_UINT);
        }
        JsonValue::Real(x) => {
            ctx.write_bytes(at + JSON_VALUE_UNION, &x.to_bits().to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_REAL);
        }
        JsonValue::Str(s) => {
            let imp = json_alloc_string(ctx, st, s.as_bytes());
            if imp == 0 {
                return false;
            }
            let obj = st.galloc(4, 4);
            if obj == 0 {
                return false;
            }
            ctx.write_u32(obj, imp);
            ctx.write_bytes(at + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_STRING);
        }
        JsonValue::Arr(items) => {
            let imp = json_alloc_array(ctx, st, items.len() as u32);
            if imp == 0 {
                return false;
            }
            let obj = st.galloc(4, 4);
            if obj == 0 {
                return false;
            }
            ctx.write_u32(obj, imp);
            let elems = ctx.read_u32(imp + JSON_IMPL_DATA);
            for (i, item) in items.iter().enumerate() {
                let Some(ea) = json_elem_addr(elems, i as u32, JSON_VALUE_SIZE) else {
                    return false;
                };
                if !json_write_value(ctx, st, ea, item, at, depth + 1) {
                    return false;
                }
            }
            ctx.write_u32(imp + JSON_IMPL_LEN, items.len() as u32);
            ctx.write_bytes(at + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_ARRAY);
        }
        JsonValue::Obj(pairs) => {
            let imp = json_alloc_object(ctx, st, pairs.len() as u32);
            if imp == 0 {
                return false;
            }
            let obj = st.galloc(4, 4);
            if obj == 0 {
                return false;
            }
            ctx.write_u32(obj, imp);
            let dst_pairs = ctx.read_u32(imp + JSON_IMPL_DATA);
            for (i, (k, item)) in pairs.iter().enumerate() {
                let Some(slot) = json_elem_addr(dst_pairs, i as u32, JSON_PAIR_SIZE) else {
                    return false;
                };
                if !json_set_string(ctx, st, slot + JSON_PAIR_KEY, k.as_bytes()) {
                    return false;
                }
                ctx.write_u32(slot + 4, 0);
                let Some(val_at) = json_addr(slot, JSON_PAIR_VALUE) else {
                    return false;
                };
                if !json_write_value(ctx, st, val_at, item, at, depth + 1) {
                    return false;
                }
            }
            ctx.write_u32(imp + JSON_IMPL_LEN, pairs.len() as u32);
            ctx.write_bytes(at + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_OBJECT);
        }
    }
    ctx.write_u32(at + JSON_VALUE_PARENT, parent);
    ctx.write_u32(at + JSON_VALUE_CB, 0);
    ctx.write_u32(at + JSON_VALUE_USER_DATA, 0);
    true
}

/// The address of the pair value with `key` in the object at `obj`, if any.
fn json_object_find(ctx: &GuestCtx, obj: u32, key: &[u8]) -> Option<u32> {
    let (count, _cap, pairs) = json_object_span(ctx, json_object_impl(ctx, obj))?;
    for i in 0..count {
        let pair = json_elem_addr(pairs, i, JSON_PAIR_SIZE)?;
        if json_string_bytes(ctx, pair + JSON_PAIR_KEY) == key {
            return json_addr(pair, JSON_PAIR_VALUE);
        }
    }
    None
}

/// Insert a null pair with `key` into the object at `obj`, growing it, and
/// return the new pair value's address (0 when the guest heap is exhausted
/// or the object is corrupt).
fn json_object_insert(ctx: &mut GuestCtx, st: &mut VitaState, obj: u32, key: &[u8]) -> u32 {
    let mut imp = json_object_impl(ctx, obj);
    if imp == 0 {
        imp = json_alloc_object(ctx, st, 0);
        if imp == 0 {
            return 0;
        }
        ctx.write_u32(obj, imp);
    }
    let Some((count, cap, pairs)) = json_object_span(ctx, imp) else {
        return 0;
    };
    let mut pairs = pairs;
    if count >= cap {
        let ncap = if cap == 0 {
            4
        } else {
            let Some(n) = cap.checked_mul(2) else {
                return 0;
            };
            n
        };
        let npairs = match ncap.checked_mul(JSON_PAIR_SIZE) {
            Some(n) => st.galloc(n, 8),
            None => return 0,
        };
        if npairs == 0 {
            return 0;
        }
        for i in 0..count {
            let Some(dst_at) = json_elem_addr(npairs, i, JSON_PAIR_SIZE) else {
                return 0;
            };
            let Some(src_at) = json_elem_addr(pairs, i, JSON_PAIR_SIZE) else {
                return 0;
            };
            if !json_copy_pair(ctx, st, dst_at, src_at, 0) {
                return 0;
            }
        }
        ctx.write_u32(imp + JSON_IMPL_CAP, ncap);
        ctx.write_u32(imp + JSON_IMPL_DATA, npairs);
        pairs = npairs;
    }
    let Some(slot) = json_elem_addr(pairs, count, JSON_PAIR_SIZE) else {
        return 0;
    };
    if !json_init_pair(ctx, st, slot, key) {
        return 0;
    }
    ctx.write_u32(imp + JSON_IMPL_LEN, count + 1);
    json_addr(slot, JSON_PAIR_VALUE).unwrap_or_default()
}

/// Run the null-access callback of the value at `at` for a `wanted` type:
/// the callback returns the replacement value's address, or 0 when there is
/// no callback or the call is still running (check `guest_call_pending`).
/// The read comes first and the call after, so a replay repeats nothing.
fn json_null_access(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    at: u32,
    wanted: u32,
) -> u32 {
    let Some(cb_at) = json_addr(at, JSON_VALUE_CB) else {
        return 0;
    };
    let cb = ctx.read_u32(cb_at);
    if cb == 0 {
        return 0;
    }
    let parent = json_addr(at, JSON_VALUE_PARENT).map_or(0, |p| ctx.read_u32(p));
    let user_data = json_addr(at, JSON_VALUE_USER_DATA).map_or(0, |p| ctx.read_u32(p));
    let call = GuestCall {
        entry: cb,
        args: vec![wanted, parent, user_data],
    };
    match st.call_guest(call, None) {
        Some(r) => r.r0,
        None => 0,
    }
}

/// A guest cell holding zero: what a typed getter on a wrong-typed value
/// refers to (0 when the guest heap is exhausted).
fn json_zero_cell(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    let cell = st.galloc(8, 8);
    if cell != 0 {
        ctx.write_bytes(cell, &0u64.to_le_bytes());
    }
    cell
}

/// The one zero cell the wrong-type numeric getters hand back, allocated
/// once (see the `JsonState` fields).
fn json_shared_zero_cell(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    if st.json.shared_zero_cell == 0 {
        st.json.shared_zero_cell = json_zero_cell(ctx, st);
    }
    st.json.shared_zero_cell
}

/// The one empty value the miss paths hand back, allocated once (see the
/// `JsonState` fields).
fn json_shared_empty_value(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    if st.json.shared_empty_value == 0 {
        st.json.shared_empty_value = json_empty_value(ctx, st);
    }
    st.json.shared_empty_value
}

/// The one empty string object the wrong-type string getter hands back,
/// allocated once (see the `JsonState` fields).
fn json_shared_empty_string_obj(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    if st.json.shared_empty_string == 0 {
        st.json.shared_empty_string = json_empty_string_obj(ctx, st);
    }
    st.json.shared_empty_string
}

/// The one empty array object the wrong-type array getter hands back,
/// allocated once (see the `JsonState` fields).
fn json_shared_empty_array_obj(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    if st.json.shared_empty_array == 0 {
        st.json.shared_empty_array = json_empty_array_obj(ctx, st);
    }
    st.json.shared_empty_array
}

/// The one empty object object the wrong-type object getter hands back,
/// allocated once (see the `JsonState` fields).
fn json_shared_empty_object_obj(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    if st.json.shared_empty_object == 0 {
        st.json.shared_empty_object = json_empty_object_obj(ctx, st);
    }
    st.json.shared_empty_object
}

/// The one empty pair the object-iterator miss path hands back, allocated
/// once (see the `JsonState` fields).
fn json_shared_empty_pair(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    if st.json.shared_empty_pair == 0 {
        st.json.shared_empty_pair = json_empty_pair(ctx, st);
    }
    st.json.shared_empty_pair
}

/// A fresh empty string object, or 0.
fn json_empty_string_obj(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    let obj = st.galloc(4, 4);
    if obj == 0 {
        return 0;
    }
    let _ = json_set_string(ctx, st, obj, b"");
    obj
}

/// A fresh empty array object, or 0.
fn json_empty_array_obj(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    let obj = st.galloc(4, 4);
    if obj == 0 {
        return 0;
    }
    let imp = json_alloc_array(ctx, st, 0);
    ctx.write_u32(obj, imp);
    obj
}

/// A fresh empty object object, or 0.
fn json_empty_object_obj(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    let obj = st.galloc(4, 4);
    if obj == 0 {
        return 0;
    }
    let imp = json_alloc_object(ctx, st, 0);
    ctx.write_u32(obj, imp);
    obj
}

/// `MemAllocator::MemAllocator()`: the base constructor only clears the
/// vtable slot; the derived class overwrites it.
#[hostcall]
pub(in crate::vita) fn json_mem_allocator_ctor(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        ctx.write_u32(this.addr(), 0);
    }
    this
}

/// `MemAllocator::~MemAllocator()`: the base owns nothing here.
#[hostcall]
pub(in crate::vita) fn json_mem_allocator_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `MemAllocator::notifyError(int, SceSize, void*)`: the base definition
/// prints the error; here it is logged and nothing else happens.
#[hostcall]
pub(in crate::vita) fn json_mem_allocator_notify_error(
    _ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _this: Ptr,
    code: i32,
    size: u32,
    _user_data: Ptr,
) {
    tracing::warn!(
        target: "vitaslop::json",
        code,
        size,
        "MemAllocator::notifyError"
    );
}

/// `Initializer::Initializer()`: no members to set up.
#[hostcall]
pub(in crate::vita) fn json_initializer_ctor(_ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> Ptr {
    this
}

/// `Initializer::~Initializer()`: no members to tear down.
#[hostcall]
pub(in crate::vita) fn json_initializer_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `Initializer::initialize(const InitParameter*)`: records the allocator
/// the library allocates through and marks the library usable.
#[hostcall]
pub(in crate::vita) fn json_initializer_initialize(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    _this: Ptr,
    params: Ptr,
) -> i32 {
    json_initializer_initialize_in(ctx, st, _this, params)
}

fn json_initializer_initialize_in(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    _this: Ptr,
    params: Ptr,
) -> i32 {
    if params.is_null() {
        return JSON_ERROR_MEM_ALLOC;
    }
    let p = params.addr();
    let allocator = ctx.read_u32(p + JSON_PARAM_ALLOCATOR);
    let user_data = ctx.read_u32(p + JSON_PARAM_USER_DATA);
    let buf_size = ctx.read_u32(p + JSON_PARAM_BUF_SIZE);
    if allocator == 0 {
        return JSON_ERROR_MEM_ALLOC;
    }
    if buf_size == 0 {
        return JSON_ERROR_EMPTY_BUF;
    }
    if st.json.initialized {
        return JSON_ERROR_LOADED;
    }
    st.json.initialized = true;
    st.json.allocator = allocator;
    st.json.user_data = user_data;
    st.json.buf_size = buf_size;
    0
}

/// `Initializer::terminate()`: marks the library unusable again.
#[hostcall]
pub(in crate::vita) fn json_initializer_terminate(_ctx: &mut GuestCtx, st: &mut VitaState, _this: Ptr) -> i32 {
    json_initializer_terminate_in(_ctx, st, _this)
}

fn json_initializer_terminate_in(_ctx: &mut GuestCtx, st: &mut VitaState, _this: Ptr) -> i32 {
    if !st.json.initialized {
        return JSON_ERROR_UNLOADED;
    }
    st.json.initialized = false;
    st.json.allocator = 0;
    st.json.user_data = 0;
    st.json.buf_size = 0;
    0
}

/// `String::String()`: an empty string.
#[hostcall]
pub(in crate::vita) fn json_string_ctor(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        let _ = json_set_string(ctx, st, this.addr(), b"");
    }
    this
}

/// `String::String(const char*)`: a copy of the C string (empty for null).
#[hostcall]
pub(in crate::vita) fn json_string_ctor_cstr(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, s: Ptr) -> Ptr {
    if !this.is_null() {
        let bytes = if s.is_null() {
            Vec::new()
        } else {
            let raw = ctx.read_bytes(s.addr(), JSON_MAX_CSTR);
            let n = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            raw[..n].to_vec()
        };
        let _ = json_set_string(ctx, st, this.addr(), &bytes);
    }
    this
}

/// `String::~String()`: the implementation block is bump-allocated.
#[hostcall]
pub(in crate::vita) fn json_string_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `String::operator=(const String&)`: a deep copy.
#[hostcall]
pub(in crate::vita) fn json_string_assign(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr() != src.addr() {
        let bytes = if src.is_null() {
            Vec::new()
        } else {
            json_string_bytes(ctx, src.addr())
        };
        let _ = json_set_string(ctx, st, this.addr(), &bytes);
    }
    this
}

/// `String::c_str() const`: the bytes of the string, NUL-terminated.
#[hostcall]
pub(in crate::vita) fn json_string_c_str(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_string_c_str_in(ctx, st, this)
}

fn json_string_c_str_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if ctx.read_u32(a) == 0 {
        let _ = json_set_string(ctx, st, a, b"");
    }
    let imp = ctx.read_u32(a);
    Ptr(if imp == 0 {
        0
    } else {
        json_addr(imp, JSON_IMPL_DATA).unwrap_or(0)
    })
}

/// `String::length() const`: the length in bytes.
#[hostcall]
pub(in crate::vita) fn json_string_length(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> u32 {
    json_string_len(ctx, this.addr())
}

/// `String::size() const`: the length in bytes.
#[hostcall]
pub(in crate::vita) fn json_string_size(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> u32 {
    json_string_len(ctx, this.addr())
}

/// `String::compare(const char*) const`: true when the bytes match.
#[hostcall]
pub(in crate::vita) fn json_string_compare(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr, s: Ptr) -> bool {
    json_string_compare_in(ctx, _st, this, s)
}

fn json_string_compare_in(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr, s: Ptr) -> bool {
    if this.is_null() || s.is_null() {
        return false;
    }
    let raw = ctx.read_bytes(s.addr(), JSON_MAX_CSTR);
    let n = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    json_string_bytes(ctx, this.addr()) == raw[..n]
}

/// `Value::Value()`: a null value.
#[hostcall]
pub(in crate::vita) fn json_value_ctor(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        json_init_value(ctx, this.addr());
    }
    this
}

/// `Value::Value(int64_t)`: a plain function, not `#[hostcall]`, because the
/// 64-bit argument sits in r2:r3 past the skipped odd register, and the
/// macro reads arguments strictly in order.
pub(in crate::vita) fn json_value_ctor_i64(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let this = ctx.regs[0];
    if this == 0 {
        return;
    }
    if this.checked_add(JSON_VALUE_SIZE).is_none() {
        return;
    }
    let lo = ctx.regs[2] as u64;
    let hi = ctx.regs[3] as u64;
    json_init_value(ctx, this);
    ctx.write_bytes(this + JSON_VALUE_UNION, &(lo | (hi << 32)).to_le_bytes());
    ctx.write_u32(this + JSON_VALUE_TYPE, JSON_TYPE_INT);
    ctx.ret(this);
}

/// `Value::Value(const String&)`: a string value, deep-copied.
#[hostcall]
pub(in crate::vita) fn json_value_ctor_string(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr().checked_add(JSON_VALUE_SIZE).is_some() {
        json_init_value(ctx, this.addr());
        let obj = json_copy_string_obj(ctx, st, src.addr());
        if obj != 0 {
            ctx.write_bytes(this.addr() + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(this.addr() + JSON_VALUE_TYPE, JSON_TYPE_STRING);
        }
    }
    this
}

/// `Value::Value(const Array&)`: an array value, deep-copied.
#[hostcall]
pub(in crate::vita) fn json_value_ctor_array(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr().checked_add(JSON_VALUE_SIZE).is_some() {
        json_init_value(ctx, this.addr());
        let obj = json_copy_array_obj(ctx, st, src.addr(), 0);
        if obj != 0 {
            ctx.write_bytes(this.addr() + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(this.addr() + JSON_VALUE_TYPE, JSON_TYPE_ARRAY);
            json_set_array_parents(ctx, obj, this.addr());
        }
    }
    this
}

/// `Value::Value(const Object&)`: an object value, deep-copied.
#[hostcall]
pub(in crate::vita) fn json_value_ctor_object(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr().checked_add(JSON_VALUE_SIZE).is_some() {
        json_init_value(ctx, this.addr());
        let obj = json_copy_object_obj(ctx, st, src.addr(), 0);
        if obj != 0 {
            ctx.write_bytes(this.addr() + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(this.addr() + JSON_VALUE_TYPE, JSON_TYPE_OBJECT);
            json_set_object_parents(ctx, obj, this.addr());
        }
    }
    this
}

/// `Value::~Value()`: the implementation blocks are bump-allocated.
#[hostcall]
pub(in crate::vita) fn json_value_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `Value::operator=(const Value&)`: a deep copy, keeping this value's
/// parent, callback and userData.
#[hostcall]
pub(in crate::vita) fn json_value_assign(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr() != src.addr() {
        json_copy_value(ctx, st, this.addr(), src.addr(), 0, true);
    }
    this
}

/// `Value::clear()`: back to null, keeping the parent and callback.
#[hostcall]
pub(in crate::vita) fn json_value_clear(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) {
    if this.is_null() {
        return;
    }
    if this.addr().checked_add(JSON_VALUE_SIZE).is_none() {
        return;
    }
    ctx.write_bytes(this.addr() + JSON_VALUE_UNION, &0u64.to_le_bytes());
    ctx.write_u32(this.addr() + JSON_VALUE_TYPE, JSON_TYPE_NULL);
}

/// `Value::set(ValueType)`: reset to the type, empty for a container type.
#[hostcall]
pub(in crate::vita) fn json_value_set_type(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, ty: u32) {
    if this.is_null() {
        return;
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return;
    }
    match ty {
        JSON_TYPE_STRING => {
            let obj = json_empty_string_obj(ctx, st);
            if obj == 0 {
                return;
            }
            ctx.write_bytes(a + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(a + JSON_VALUE_TYPE, JSON_TYPE_STRING);
        }
        JSON_TYPE_ARRAY => {
            let obj = json_empty_array_obj(ctx, st);
            if obj == 0 {
                return;
            }
            ctx.write_bytes(a + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(a + JSON_VALUE_TYPE, JSON_TYPE_ARRAY);
        }
        JSON_TYPE_OBJECT => {
            let obj = json_empty_object_obj(ctx, st);
            if obj == 0 {
                return;
            }
            ctx.write_bytes(a + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(a + JSON_VALUE_TYPE, JSON_TYPE_OBJECT);
        }
        JSON_TYPE_NULL | JSON_TYPE_BOOL | JSON_TYPE_INT | JSON_TYPE_UINT | JSON_TYPE_REAL => {
            ctx.write_bytes(a + JSON_VALUE_UNION, &0u64.to_le_bytes());
            ctx.write_u32(a + JSON_VALUE_TYPE, ty);
        }
        _ => {}
    }
}

/// `Value::set(const Object&)`: an object value, deep-copied, keeping this
/// value's parent, callback and userData.
#[hostcall]
pub(in crate::vita) fn json_value_set_object(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) {
    if this.is_null() {
        return;
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return;
    }
    let obj = json_copy_object_obj(ctx, st, src.addr(), 0);
    if obj == 0 {
        return;
    }
    ctx.write_bytes(a + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
    ctx.write_u32(a + JSON_VALUE_TYPE, JSON_TYPE_OBJECT);
    json_set_object_parents(ctx, obj, a);
}

/// `Value::setNullAccessCallback(NullAccessCallback, void*)`: stored on the
/// value (the callback in `cb`, its data in `unused`); invoked by the typed
/// getters only when a null value is actually accessed.
#[hostcall]
pub(in crate::vita) fn json_value_set_null_access_callback(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    this: Ptr,
    cb: Ptr,
    user_data: Ptr,
) -> i32 {
    json_value_set_null_access_callback_in(ctx, _st, this, cb, user_data)
}

fn json_value_set_null_access_callback_in(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    this: Ptr,
    cb: Ptr,
    user_data: Ptr,
) -> i32 {
    if this.is_null() {
        return JSON_ERROR_MEM_ALLOC;
    }
    if this.addr().checked_add(JSON_VALUE_SIZE).is_none() {
        return JSON_ERROR_MEM_ALLOC;
    }
    ctx.write_u32(this.addr() + JSON_VALUE_CB, cb.addr());
    ctx.write_u32(this.addr() + JSON_VALUE_USER_DATA, user_data.addr());
    0
}

/// `Value::getType() const`: the value's type.
#[hostcall]
pub(in crate::vita) fn json_value_get_type(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> u32 {
    json_value_type(ctx, this.addr())
}

/// `Value::count() const`: the number of children, for an array or object.
#[hostcall]
pub(in crate::vita) fn json_value_count(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> u32 {
    json_value_count_in(ctx, _st, this)
}

fn json_value_count_in(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> u32 {
    if this.is_null() {
        return 0;
    }
    match json_value_type(ctx, this.addr()) {
        JSON_TYPE_ARRAY => json_array_count(ctx, json_value_union_u64(ctx, this.addr()) as u32),
        JSON_TYPE_OBJECT => json_object_count(ctx, json_value_union_u64(ctx, this.addr()) as u32),
        _ => 0,
    }
}

/// `Value::getBoolean() const`: the address of the boolean. A null value
/// with a callback asks the callback for a boolean value first; a wrong
/// type refers to a false.
#[hostcall]
pub(in crate::vita) fn json_value_get_boolean(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_value_get_boolean_in(ctx, st, this)
}

fn json_value_get_boolean_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return Ptr(0);
    }
    match json_value_type(ctx, a) {
        JSON_TYPE_BOOL => return Ptr(json_addr(a, JSON_VALUE_UNION).unwrap_or(0)),
        JSON_TYPE_NULL => {
            let repl = json_null_access(ctx, st, a, JSON_TYPE_BOOL);
            if repl != 0 {
                if json_value_type(ctx, repl) == JSON_TYPE_BOOL {
                    return Ptr(json_addr(repl, JSON_VALUE_UNION).unwrap_or(0));
                }
            } else if st.guest_call_pending() {
                return Ptr(0);
            }
        }
        _ => {}
    }
    Ptr(json_shared_zero_cell(ctx, st))
}

/// `Value::getInteger() const`: the address of the integer; an unsigned
/// value answers with the same eight bytes.
#[hostcall]
pub(in crate::vita) fn json_value_get_integer(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_value_get_integer_in(ctx, st, this)
}

fn json_value_get_integer_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return Ptr(0);
    }
    match json_value_type(ctx, a) {
        JSON_TYPE_INT | JSON_TYPE_UINT => return Ptr(json_addr(a, JSON_VALUE_UNION).unwrap_or(0)),
        JSON_TYPE_NULL => {
            let repl = json_null_access(ctx, st, a, JSON_TYPE_INT);
            if repl != 0 {
                if matches!(
                    json_value_type(ctx, repl),
                    JSON_TYPE_INT | JSON_TYPE_UINT
                ) {
                    return Ptr(json_addr(repl, JSON_VALUE_UNION).unwrap_or(0));
                }
            } else if st.guest_call_pending() {
                return Ptr(0);
            }
        }
        _ => {}
    }
    Ptr(json_shared_zero_cell(ctx, st))
}

/// `Value::getUInteger() const`: the address of the unsigned integer; a
/// signed value answers with the same eight bytes.
#[hostcall]
pub(in crate::vita) fn json_value_get_uinteger(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_value_get_uinteger_in(ctx, st, this)
}

fn json_value_get_uinteger_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return Ptr(0);
    }
    match json_value_type(ctx, a) {
        JSON_TYPE_UINT | JSON_TYPE_INT => return Ptr(json_addr(a, JSON_VALUE_UNION).unwrap_or(0)),
        JSON_TYPE_NULL => {
            let repl = json_null_access(ctx, st, a, JSON_TYPE_UINT);
            if repl != 0 {
                if matches!(
                    json_value_type(ctx, repl),
                    JSON_TYPE_UINT | JSON_TYPE_INT
                ) {
                    return Ptr(json_addr(repl, JSON_VALUE_UNION).unwrap_or(0));
                }
            } else if st.guest_call_pending() {
                return Ptr(0);
            }
        }
        _ => {}
    }
    Ptr(json_shared_zero_cell(ctx, st))
}

/// `Value::getString() const`: the string object. A null value with a
/// callback asks the callback for a string value first; a wrong type gets a
/// fresh empty string rather than the garbage the header warns of.
#[hostcall]
pub(in crate::vita) fn json_value_get_string(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_value_get_string_in(ctx, st, this)
}

fn json_value_get_string_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return Ptr(0);
    }
    match json_value_type(ctx, a) {
        JSON_TYPE_STRING => return Ptr(json_value_union_u64(ctx, a) as u32),
        JSON_TYPE_NULL => {
            let repl = json_null_access(ctx, st, a, JSON_TYPE_STRING);
            if repl != 0 {
                if json_value_type(ctx, repl) == JSON_TYPE_STRING {
                    return Ptr(json_value_union_u64(ctx, repl) as u32);
                }
            } else if st.guest_call_pending() {
                return Ptr(0);
            }
        }
        _ => {}
    }
    Ptr(json_shared_empty_string_obj(ctx, st))
}

/// `Value::getArray() const`: the array object. A null value with a
/// callback asks the callback for an array value first; a wrong type gets a
/// fresh empty array.
#[hostcall]
pub(in crate::vita) fn json_value_get_array(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_value_get_array_in(ctx, st, this)
}

fn json_value_get_array_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return Ptr(0);
    }
    match json_value_type(ctx, a) {
        JSON_TYPE_ARRAY => return Ptr(json_value_union_u64(ctx, a) as u32),
        JSON_TYPE_NULL => {
            let repl = json_null_access(ctx, st, a, JSON_TYPE_ARRAY);
            if repl != 0 {
                if json_value_type(ctx, repl) == JSON_TYPE_ARRAY {
                    return Ptr(json_value_union_u64(ctx, repl) as u32);
                }
            } else if st.guest_call_pending() {
                return Ptr(0);
            }
        }
        _ => {}
    }
    Ptr(json_shared_empty_array_obj(ctx, st))
}

/// `Value::getObject() const`: the object object. A null value with a
/// callback asks the callback for an object value first; a wrong type gets
/// a fresh empty object.
#[hostcall]
pub(in crate::vita) fn json_value_get_object(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_value_get_object_in(ctx, st, this)
}

fn json_value_get_object_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return Ptr(0);
    }
    match json_value_type(ctx, a) {
        JSON_TYPE_OBJECT => return Ptr(json_value_union_u64(ctx, a) as u32),
        JSON_TYPE_NULL => {
            let repl = json_null_access(ctx, st, a, JSON_TYPE_OBJECT);
            if repl != 0 {
                if json_value_type(ctx, repl) == JSON_TYPE_OBJECT {
                    return Ptr(json_value_union_u64(ctx, repl) as u32);
                }
            } else if st.guest_call_pending() {
                return Ptr(0);
            }
        }
        _ => {}
    }
    Ptr(json_shared_empty_object_obj(ctx, st))
}

/// `Value::toString(String&) const`: the string representation, written
/// into the string.
#[hostcall]
pub(in crate::vita) fn json_value_to_string(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, out: Ptr) {
    if this.is_null() || out.is_null() {
        return;
    }
    let v = json_read_value(ctx, this.addr(), 0);
    let mut s = String::new();
    json_to_string(&v, &mut s);
    let _ = json_set_string(ctx, st, out.addr(), s.as_bytes());
}

/// `Value::serialize(String&) const`: the JSON text, written into the
/// string.
#[hostcall]
pub(in crate::vita) fn json_value_serialize(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, out: Ptr) -> i32 {
    json_value_serialize_in(ctx, st, this, out)
}

fn json_value_serialize_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, out: Ptr) -> i32 {
    if this.is_null() || out.is_null() {
        return JSON_ERROR_MEM_ALLOC;
    }
    let v = json_read_value(ctx, this.addr(), 0);
    let mut s = String::new();
    json_serialize(&v, &mut s);
    let _ = json_set_string(ctx, st, out.addr(), s.as_bytes());
    0
}

/// `Value::operator[](unsigned int) const`: the element's address, or an
/// empty value past the end (an object answers with its pair at that
/// position).
#[hostcall]
pub(in crate::vita) fn json_value_index_uint(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, pos: u32) -> Ptr {
    json_value_index_uint_in(ctx, st, this, pos)
}

fn json_value_index_uint_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, pos: u32) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    match json_value_type(ctx, a) {
        JSON_TYPE_ARRAY => {
            let arr = json_value_union_u64(ctx, a) as u32;
            if let Some((count, _cap, elems)) =
                json_array_span(ctx, json_array_impl(ctx, arr))
                && pos < count
                && let Some(at) = json_elem_addr(elems, pos, JSON_VALUE_SIZE)
            {
                return Ptr(at);
            }
        }
        JSON_TYPE_OBJECT => {
            let obj = json_value_union_u64(ctx, a) as u32;
            if let Some((count, _cap, pairs)) =
                json_object_span(ctx, json_object_impl(ctx, obj))
                && pos < count
                && let Some(pair) = json_elem_addr(pairs, pos, JSON_PAIR_SIZE)
                && let Some(at) = json_addr(pair, JSON_PAIR_VALUE)
            {
                return Ptr(at);
            }
        }
        _ => {}
    }
    Ptr(json_shared_empty_value(ctx, st))
}

/// `Value::operator[](const char*) const`: the member's address, or an
/// empty value when the key is absent.
#[hostcall]
pub(in crate::vita) fn json_value_index_cstr(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, key: Ptr) -> Ptr {
    json_value_index_cstr_in(ctx, st, this, key)
}

fn json_value_index_cstr_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, key: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if json_value_type(ctx, a) == JSON_TYPE_OBJECT && !key.is_null() {
        let raw = ctx.read_bytes(key.addr(), JSON_MAX_CSTR);
        let n = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        if let Some(v) =
            json_object_find(ctx, json_value_union_u64(ctx, a) as u32, &raw[..n])
        {
            return Ptr(v);
        }
    }
    Ptr(json_shared_empty_value(ctx, st))
}

/// `Array::Array()`: an empty array.
#[hostcall]
pub(in crate::vita) fn json_array_ctor(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        let imp = json_alloc_array(ctx, st, 0);
        ctx.write_u32(this.addr(), imp);
    }
    this
}

/// `Array::~Array()`: the implementation blocks are bump-allocated.
#[hostcall]
pub(in crate::vita) fn json_array_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `Array::begin() const`: an iterator at the first element, written to the
/// hidden return slot.
#[hostcall]
pub(in crate::vita) fn json_array_begin(ctx: &mut GuestCtx, st: &mut VitaState, sret: Ptr, this: Ptr) -> Ptr {
    if !sret.is_null() {
        let it = json_alloc_iter(ctx, st, this.addr(), 0);
        ctx.write_u32(sret.addr(), it);
    }
    sret
}

/// `Array::end() const`: an iterator past the last element.
#[hostcall]
pub(in crate::vita) fn json_array_end(ctx: &mut GuestCtx, st: &mut VitaState, sret: Ptr, this: Ptr) -> Ptr {
    if !sret.is_null() {
        let count = json_array_count(ctx, this.addr());
        let it = json_alloc_iter(ctx, st, this.addr(), count);
        ctx.write_u32(sret.addr(), it);
    }
    sret
}

/// `Array::size() const`: the element count.
#[hostcall]
pub(in crate::vita) fn json_array_size(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> u32 {
    json_array_count(ctx, this.addr())
}

/// `Array::push_back(const Value&)`: a deep copy appended at the end; the
/// elements move to a larger block when the capacity runs out.
#[hostcall]
pub(in crate::vita) fn json_array_push_back(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, val: Ptr) {
    if this.is_null() {
        return;
    }
    let a = this.addr();
    let mut imp = ctx.read_u32(a);
    if imp == 0 {
        imp = json_alloc_array(ctx, st, 0);
        if imp == 0 {
            return;
        }
        ctx.write_u32(a, imp);
    }
    let Some((count, cap, elems)) = json_array_span(ctx, imp) else {
        return;
    };
    let mut elems = elems;
    if count >= cap {
        let ncap = if cap == 0 {
            4
        } else {
            let Some(n) = cap.checked_mul(2) else {
                return;
            };
            n
        };
        let nelems = match ncap.checked_mul(JSON_VALUE_SIZE) {
            Some(n) => st.galloc(n, 8),
            None => return,
        };
        if nelems == 0 {
            return;
        }
        for i in 0..count {
            let Some(dst_at) = json_elem_addr(nelems, i, JSON_VALUE_SIZE) else {
                return;
            };
            let Some(src_at) = json_elem_addr(elems, i, JSON_VALUE_SIZE) else {
                return;
            };
            json_copy_value(
                ctx,
                st,
                dst_at,
                src_at,
                0,
                false,
            );
        }
        ctx.write_u32(imp + JSON_IMPL_CAP, ncap);
        ctx.write_u32(imp + JSON_IMPL_DATA, nelems);
        elems = nelems;
    }
    let Some(slot) = json_elem_addr(elems, count, JSON_VALUE_SIZE) else {
        return;
    };
    json_copy_value(ctx, st, slot, val.addr(), 0, false);
    ctx.write_u32(imp + JSON_IMPL_LEN, count + 1);
}

/// `Array::iterator::~iterator()`: the iterator block is bump-allocated.
#[hostcall]
pub(in crate::vita) fn json_array_iter_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `Array::iterator::operator++()`: one element on, stopping at the end.
#[hostcall]
pub(in crate::vita) fn json_array_iter_inc(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) {
    if this.is_null() {
        return;
    }
    let imp = ctx.read_u32(this.addr());
    if imp == 0 {
        return;
    }
    if imp.checked_add(JSON_ITER_INDEX + 4).is_none() {
        return;
    }
    let container = ctx.read_u32(imp + JSON_ITER_CONTAINER);
    let index = ctx.read_u32(imp + JSON_ITER_INDEX);
    if index < json_array_count(ctx, container) {
        ctx.write_u32(imp + JSON_ITER_INDEX, index + 1);
    }
}

/// `Array::iterator::operator!=(iterator) const`: the other iterator
/// arrives as a pointer to its copy.
#[hostcall]
pub(in crate::vita) fn json_array_iter_ne(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr, other: Ptr) -> bool {
    let (c1, i1) = json_iter_pos(ctx, this.addr());
    let (c2, i2) = json_iter_pos(ctx, other.addr());
    c1 != c2 || i1 != i2
}

/// `Array::iterator::operator*() const`: the element's address, or an
/// empty value past the end.
#[hostcall]
pub(in crate::vita) fn json_array_iter_deref(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_array_iter_deref_in(ctx, st, this)
}

fn json_array_iter_deref_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let (container, index) = json_iter_pos(ctx, this.addr());
    if let Some((count, _cap, elems)) =
        json_array_span(ctx, json_array_impl(ctx, container))
        && index < count
        && let Some(at) = json_elem_addr(elems, index, JSON_VALUE_SIZE)
    {
        return Ptr(at);
    }
    Ptr(json_shared_empty_value(ctx, st))
}

/// `Array::iterator::operator->() const`: the same element `operator*`
/// names.
#[hostcall]
pub(in crate::vita) fn json_array_iter_arrow(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_array_iter_deref_in(ctx, st, this)
}

/// `Object::Object()`: an empty object.
#[hostcall]
pub(in crate::vita) fn json_object_ctor(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        let imp = json_alloc_object(ctx, st, 0);
        ctx.write_u32(this.addr(), imp);
    }
    this
}

/// `Object::Object(const Object&)`: a deep copy.
#[hostcall]
pub(in crate::vita) fn json_object_ctor_copy(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() {
        let imp = json_copy_object_impl(ctx, st, src.addr(), 0);
        ctx.write_u32(this.addr(), imp);
    }
    this
}

/// `Object::~Object()`: the implementation blocks are bump-allocated.
#[hostcall]
pub(in crate::vita) fn json_object_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `Object::operator=(const Object&)`: a deep copy.
#[hostcall]
pub(in crate::vita) fn json_object_assign(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr() != src.addr() {
        let imp = json_copy_object_impl(ctx, st, src.addr(), 0);
        ctx.write_u32(this.addr(), imp);
    }
    this
}

/// `Object::begin() const`: an iterator at the first pair, written to the
/// hidden return slot.
#[hostcall]
pub(in crate::vita) fn json_object_begin(ctx: &mut GuestCtx, st: &mut VitaState, sret: Ptr, this: Ptr) -> Ptr {
    if !sret.is_null() {
        let it = json_alloc_iter(ctx, st, this.addr(), 0);
        ctx.write_u32(sret.addr(), it);
    }
    sret
}

/// `Object::end() const`: an iterator past the last pair.
#[hostcall]
pub(in crate::vita) fn json_object_end(ctx: &mut GuestCtx, st: &mut VitaState, sret: Ptr, this: Ptr) -> Ptr {
    if !sret.is_null() {
        let count = json_object_count(ctx, this.addr());
        let it = json_alloc_iter(ctx, st, this.addr(), count);
        ctx.write_u32(sret.addr(), it);
    }
    sret
}

/// `Object::operator[](const String&)`: the member value's address,
/// inserting a null member when the key is absent.
#[hostcall]
pub(in crate::vita) fn json_object_index(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, key: Ptr) -> Ptr {
    json_object_index_in(ctx, st, this, key)
}

fn json_object_index_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, key: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    let key_bytes = if key.is_null() {
        Vec::new()
    } else {
        json_string_bytes(ctx, key.addr())
    };
    if let Some(v) = json_object_find(ctx, a, &key_bytes) {
        return Ptr(v);
    }
    Ptr(json_object_insert(ctx, st, a, &key_bytes))
}

/// `Object::iterator::iterator()`: an iterator pointing nowhere.
#[hostcall]
pub(in crate::vita) fn json_object_iter_ctor(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        let imp = json_alloc_iter(ctx, st, 0, 0);
        ctx.write_u32(this.addr(), imp);
    }
    this
}

/// `Object::iterator::~iterator()`: the iterator block is bump-allocated.
#[hostcall]
pub(in crate::vita) fn json_object_iter_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `Object::iterator::operator=(const iterator&)`: the same container and
/// index.
#[hostcall]
pub(in crate::vita) fn json_object_iter_assign(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr() != src.addr() {
        let (c, i) = json_iter_pos(ctx, src.addr());
        let imp = ctx.read_u32(this.addr());
        if imp == 0 {
            let fresh = json_alloc_iter(ctx, st, c, i);
            ctx.write_u32(this.addr(), fresh);
        } else if imp.checked_add(JSON_ITER_INDEX + 4).is_some() {
            ctx.write_u32(imp + JSON_ITER_CONTAINER, c);
            ctx.write_u32(imp + JSON_ITER_INDEX, i);
        }
    }
    this
}

/// `Object::iterator::operator++()`: one pair on, stopping at the end.
#[hostcall]
pub(in crate::vita) fn json_object_iter_inc(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        let imp = ctx.read_u32(this.addr());
        if imp != 0 && imp.checked_add(JSON_ITER_INDEX + 4).is_some() {
            let container = ctx.read_u32(imp + JSON_ITER_CONTAINER);
            let index = ctx.read_u32(imp + JSON_ITER_INDEX);
            if index < json_object_count(ctx, container) {
                ctx.write_u32(imp + JSON_ITER_INDEX, index + 1);
            }
        }
    }
    this
}

/// `Object::iterator::operator!=(iterator) const`: the other iterator
/// arrives as a pointer to its copy.
#[hostcall]
pub(in crate::vita) fn json_object_iter_ne(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr, other: Ptr) -> bool {
    let (c1, i1) = json_iter_pos(ctx, this.addr());
    let (c2, i2) = json_iter_pos(ctx, other.addr());
    c1 != c2 || i1 != i2
}

/// `Object::iterator::operator->() const`: the pair's address, or an empty
/// pair past the end.
#[hostcall]
pub(in crate::vita) fn json_object_iter_arrow(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_object_iter_arrow_in(ctx, st, this)
}

fn json_object_iter_arrow_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let (container, index) = json_iter_pos(ctx, this.addr());
    if let Some((count, _cap, pairs)) =
        json_object_span(ctx, json_object_impl(ctx, container))
        && index < count
        && let Some(at) = json_elem_addr(pairs, index, JSON_PAIR_SIZE)
    {
        return Ptr(at);
    }
    Ptr(json_shared_empty_pair(ctx, st))
}

/// `Parser::parse(Value&, const char*, SceSize)`: parse the buffer into the
/// value. The document is built host-side first, so a malformed document
/// leaves the value untouched; only a finished document is written in.
#[hostcall]
pub(in crate::vita) fn json_parser_parse(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    val: Ptr,
    buf: Ptr,
    size: u32,
) -> i32 {
    json_parser_parse_in(ctx, st, val, buf, size)
}

fn json_parser_parse_in(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    val: Ptr,
    buf: Ptr,
    size: u32,
) -> i32 {
    if !st.json.initialized {
        return JSON_ERROR_UNLOADED;
    }
    if val.is_null() || buf.is_null() {
        return JSON_ERROR_INVALID_TOKEN;
    }
    let bytes = ctx.read_bytes(buf.addr(), size as usize);
    if bytes.len() != size as usize {
        return JSON_ERROR_INVALID_TOKEN;
    }
    let text = match std::str::from_utf8(&bytes) {
        Ok(t) => t,
        Err(_) => return JSON_ERROR_INVALID_TOKEN,
    };
    let doc = match JsonParser::parse(text) {
        Ok(d) => d,
        Err(()) => return JSON_ERROR_INVALID_TOKEN,
    };
    let a = val.addr();
    let parent = json_addr(a, JSON_VALUE_PARENT).map_or(0, |p| ctx.read_u32(p));
    let cb = json_addr(a, JSON_VALUE_CB).map_or(0, |p| ctx.read_u32(p));
    let user = json_addr(a, JSON_VALUE_USER_DATA).map_or(0, |p| ctx.read_u32(p));
    if !json_write_value(ctx, st, a, &doc, parent, 0) {
        return JSON_ERROR_MEM_ALLOC;
    }
    ctx.write_u32(a + JSON_VALUE_CB, cb);
    ctx.write_u32(a + JSON_VALUE_USER_DATA, user);
    0
}

#[cfg(test)]
mod json_tests {
    use super::*;
    use crate::host_calls::{SliceMemory, VFP_ARG_COUNT};
    use crate::world::DeterministicWorld;
    use vitaslop_transpiler::abi::REG_COUNT;

    type Entry = fn(&mut GuestCtx, &mut VitaState);

    const STACK: u32 = 0x700;
    const MEM_BYTES: usize = 0x800000;

    struct Run {
        regs: [u32; REG_COUNT],
        vfp: [u32; VFP_ARG_COUNT],
        bytes: Vec<u8>,
        st: VitaState,
    }

    impl Run {
        fn new() -> Self {
            Run {
                regs: [0; REG_COUNT],
                vfp: [0; VFP_ARG_COUNT],
                bytes: vec![0u8; MEM_BYTES],
                st: VitaState::new(0, MEM_BYTES as u32, Box::new(DeterministicWorld::default())),
            }
        }

        fn call(&mut self, f: Entry, args: &[u32]) -> i32 {
            self.regs = [0; REG_COUNT];
            for (i, a) in args.iter().enumerate() {
                if i < 4 {
                    self.regs[i] = *a;
                } else {
                    let at = (STACK + 4 * (i as u32 - 4)) as usize;
                    self.bytes[at..at + 4].copy_from_slice(&a.to_le_bytes());
                }
            }
            self.regs[13] = STACK;
            {
                let mut mem = SliceMemory(&mut self.bytes);
                let mut ctx = GuestCtx::new(&mut self.regs, &mut self.vfp, &mut mem, 0);
                f(&mut ctx, &mut self.st);
            }
            self.regs[0] as i32
        }

        fn word(&self, at: u32) -> u32 {
            u32::from_le_bytes(self.bytes[at as usize..at as usize + 4].try_into().unwrap())
        }

        fn word64(&self, at: u32) -> u64 {
            u64::from_le_bytes(self.bytes[at as usize..at as usize + 8].try_into().unwrap())
        }

        fn cstr(&self, at: u32) -> String {
            let mut out = Vec::new();
            let mut i = at as usize;
            while i < self.bytes.len() && self.bytes[i] != 0 {
                out.push(self.bytes[i]);
                i += 1;
            }
            String::from_utf8(out).unwrap()
        }

        fn put(&mut self, at: u32, data: &[u8]) {
            self.bytes[at as usize..at as usize + data.len()].copy_from_slice(data);
        }

        fn init_lib(&mut self) {
            self.put(0x100, &1u32.to_le_bytes());
            self.put(0x104, &0u32.to_le_bytes());
            self.put(0x108, &4096u32.to_le_bytes());
            assert_eq!(self.call(json_initializer_initialize, &[0x90, 0x100]), 0);
        }
    }

    #[test]
    fn parse_all_types() {
        let doc = JsonParser::parse(
            r#"{"b":true,"i":-7,"u":18446744073709551615,"r":1.5,"s":"hi","a":[1,2],"o":{"x":null}}"#,
        )
        .unwrap();
        let mut out = String::new();
        json_serialize(&doc, &mut out);
        assert_eq!(
            out,
            r#"{"b":true,"i":-7,"u":18446744073709551615,"r":1.5,"s":"hi","a":[1,2],"o":{"x":null}}"#
        );
    }

    #[test]
    fn parse_escapes_and_numbers() {
        let doc = JsonParser::parse(r#""a\nbé𝄞""#).unwrap();
        assert_eq!(doc, JsonValue::Str("a\nbé\u{1d11e}".to_string()));
        assert_eq!(JsonParser::parse("0").unwrap(), JsonValue::Int(0));
        assert_eq!(
            JsonParser::parse("9223372036854775807").unwrap(),
            JsonValue::Int(i64::MAX)
        );
        assert_eq!(
            JsonParser::parse("9223372036854775808").unwrap(),
            JsonValue::UInt(9223372036854775808)
        );
        assert_eq!(
            JsonParser::parse("1e3").unwrap(),
            JsonValue::Real(1000.0)
        );
        let mut out = String::new();
        json_serialize(&JsonParser::parse("1e3").unwrap(), &mut out);
        assert_eq!(out, "1000.0");
    }

    #[test]
    fn parse_rejects_malformed() {
        for bad in [
            "",
            " ",
            "{",
            "[1,]",
            "{\"a\":}",
            "01",
            "1.",
            ".5",
            "+1",
            "tru",
            "'x'",
            "{\"a\" 1}",
            "\"abc",
            "\"\\ud800\"",
            "\"a\x01b\"",
            "{\"a\":1} extra",
        ] {
            assert!(JsonParser::parse(bad).is_err(), "accepted: {bad:?}");
        }
        let deep = "[".repeat(300) + &"]".repeat(300);
        assert!(JsonParser::parse(&deep).is_err());
    }

    #[test]
    fn serialize_round_trip() {
        let text = r#"{"name":"RE2","scores":[10,20.5,true,null],"meta":{"ok":false}}"#;
        let first = JsonParser::parse(text).unwrap();
        let mut s1 = String::new();
        json_serialize(&first, &mut s1);
        let second = JsonParser::parse(&s1).unwrap();
        let mut s2 = String::new();
        json_serialize(&second, &mut s2);
        assert_eq!(s1, s2);
        assert_eq!(s1, text);
    }

    #[test]
    fn to_string_rules() {
        let mut s = String::new();
        json_to_string(&JsonValue::Str("raw".to_string()), &mut s);
        assert_eq!(s, "raw");
        s.clear();
        json_to_string(&JsonValue::Int(-42), &mut s);
        assert_eq!(s, "-42");
        s.clear();
        json_to_string(&JsonValue::Bool(true), &mut s);
        assert_eq!(s, "true");
        s.clear();
        json_to_string(&JsonValue::Null, &mut s);
        assert_eq!(s, "null");
        s.clear();
        json_to_string(&JsonValue::Real(2.5), &mut s);
        assert_eq!(s, "2.5");
        s.clear();
        json_to_string(&JsonValue::Arr(vec![JsonValue::Int(1)]), &mut s);
        assert_eq!(s, "[1]");
    }

    #[test]
    fn initializer_lifecycle() {
        let mut run = Run::new();
        assert_eq!(run.call(json_initializer_initialize, &[0x90, 0]), JSON_ERROR_MEM_ALLOC);
        run.put(0x100, &0u32.to_le_bytes());
        run.put(0x108, &4096u32.to_le_bytes());
        assert_eq!(
            run.call(json_initializer_initialize, &[0x90, 0x100]),
            JSON_ERROR_MEM_ALLOC
        );
        run.put(0x100, &1u32.to_le_bytes());
        run.put(0x108, &0u32.to_le_bytes());
        assert_eq!(
            run.call(json_initializer_initialize, &[0x90, 0x100]),
            JSON_ERROR_EMPTY_BUF
        );
        run.put(0x108, &4096u32.to_le_bytes());
        assert_eq!(run.call(json_initializer_initialize, &[0x90, 0x100]), 0);
        assert_eq!(
            run.call(json_initializer_initialize, &[0x90, 0x100]),
            JSON_ERROR_LOADED
        );
        assert_eq!(run.call(json_initializer_terminate, &[0x90]), 0);
        assert_eq!(
            run.call(json_initializer_terminate, &[0x90]),
            JSON_ERROR_UNLOADED
        );
    }

    #[test]
    fn parse_before_initialize_is_unloaded() {
        let mut run = Run::new();
        run.put(0x200, b"{}");
        assert_eq!(
            run.call(json_parser_parse, &[0x300, 0x200, 2]),
            JSON_ERROR_UNLOADED
        );
    }

    #[test]
    fn string_round_trip() {
        let mut run = Run::new();
        assert_eq!(run.call(json_string_ctor, &[0x100]), 0x100);
        assert_eq!(run.call(json_string_length, &[0x100]), 0);
        run.put(0x200, b"hello\0");
        assert_eq!(run.call(json_string_ctor_cstr, &[0x120, 0x200]), 0x120);
        assert_eq!(run.call(json_string_length, &[0x120]), 5);
        assert_eq!(run.call(json_string_size, &[0x120]), 5);
        let cstr = run.call(json_string_c_str, &[0x120]) as u32;
        assert_eq!(run.cstr(cstr), "hello");
        assert_eq!(run.call(json_string_compare, &[0x120, 0x200]), 1);
        run.put(0x210, b"world\0");
        assert_eq!(run.call(json_string_compare, &[0x120, 0x210]), 0);
        assert_eq!(run.call(json_string_assign, &[0x100, 0x120]), 0x100);
        assert_eq!(run.call(json_string_length, &[0x100]), 5);
        let cstr = run.call(json_string_c_str, &[0x100]) as u32;
        assert_eq!(run.cstr(cstr), "hello");
    }

    #[test]
    fn value_int_ctor_and_getters() {
        let mut run = Run::new();
        let v: i64 = -1_234_567_890_123_456_789;
        let lo = v as u64 as u32;
        let hi = (v as u64 >> 32) as u32;
        assert_eq!(run.call(json_value_ctor_i64, &[0x100, 0, lo, hi]), 0x100);
        assert_eq!(run.call(json_value_get_type, &[0x100]), JSON_TYPE_INT as i32);
        let cell = run.call(json_value_get_integer, &[0x100]) as u32;
        assert_eq!(run.word64(cell), v as u64);
        let ucell = run.call(json_value_get_uinteger, &[0x100]) as u32;
        assert_eq!(run.word64(ucell), v as u64);
        assert_eq!(run.call(json_value_count, &[0x100]), 0);
        run.call(json_value_clear, &[0x100]);
        assert_eq!(run.call(json_value_get_type, &[0x100]), JSON_TYPE_NULL as i32);
        let cell = run.call(json_value_get_boolean, &[0x100]) as u32;
        assert_eq!(run.word64(cell), 0);
    }

    #[test]
    fn null_access_callback_is_stored_not_called() {
        let mut run = Run::new();
        run.call(json_value_ctor, &[0x100]);
        assert_eq!(
            run.call(json_value_set_null_access_callback, &[0x100, 0x1234, 0x5678]),
            0
        );
        assert_eq!(run.word(0x100 + JSON_VALUE_CB), 0x1234);
        assert_eq!(run.word(0x100 + JSON_VALUE_USER_DATA), 0x5678);
    }

    #[test]
    fn array_push_back_and_iterator_walk() {
        let mut run = Run::new();
        assert_eq!(run.call(json_array_ctor, &[0x100]), 0x100);
        for (i, n) in [10i64, 20, 30].iter().enumerate() {
            let at = 0x200 + (i as u32) * 0x40;
            let lo = *n as u64 as u32;
            let hi = (*n as u64 >> 32) as u32;
            run.call(json_value_ctor_i64, &[at, 0, lo, hi]);
            run.call(json_array_push_back, &[0x100, at]);
        }
        assert_eq!(run.call(json_array_size, &[0x100]), 3);
        assert_eq!(run.call(json_array_begin, &[0x600, 0x100]), 0x600);
        assert_eq!(run.call(json_array_end, &[0x604, 0x100]), 0x604);
        let it = 0x600;
        let end = 0x604;
        let mut seen = Vec::new();
        while run.call(json_array_iter_ne, &[it, end]) == 1 {
            let elem = run.call(json_array_iter_deref, &[it]) as u32;
            seen.push(run.word64(elem + JSON_VALUE_UNION) as i64);
            run.call(json_array_iter_inc, &[it]);
        }
        assert_eq!(seen, vec![10, 20, 30]);
        assert_eq!(run.call(json_array_iter_ne, &[it, end]), 0);
    }

    #[test]
    fn object_insert_lookup_and_iterator_walk() {
        let mut run = Run::new();
        assert_eq!(run.call(json_object_ctor, &[0x100]), 0x100);
        run.put(0x200, b"name\0");
        run.call(json_string_ctor_cstr, &[0x220, 0x200]);
        let member = run.call(json_object_index, &[0x100, 0x220]) as u32;
        assert_ne!(member, 0);
        run.put(0x240, b"ada\0");
        run.call(json_string_ctor_cstr, &[0x260, 0x240]);
        run.call(json_value_ctor_string, &[0x280, 0x260]);
        run.call(json_value_assign, &[member, 0x280]);
        let again = run.call(json_object_index, &[0x100, 0x220]) as u32;
        assert_eq!(again, member);
        assert_eq!(run.call(json_value_get_type, &[member]), JSON_TYPE_STRING as i32);
        assert_eq!(run.call(json_object_begin, &[0x600, 0x100]), 0x600);
        assert_eq!(run.call(json_object_end, &[0x604, 0x100]), 0x604);
        let it = 0x600;
        let end = 0x604;
        assert_eq!(run.call(json_object_iter_ne, &[it, end]), 1);
        let pair = run.call(json_object_iter_arrow, &[it]) as u32;
        let key_obj = pair + JSON_PAIR_KEY;
        let cstr = run.call(json_string_c_str, &[key_obj]) as u32;
        assert_eq!(run.cstr(cstr), "name");
        let val = pair + JSON_PAIR_VALUE;
        assert_eq!(run.call(json_value_get_type, &[val]), JSON_TYPE_STRING as i32);
        assert_eq!(run.call(json_object_iter_inc, &[it]), it as i32);
        assert_eq!(run.call(json_object_iter_ne, &[it, end]), 0);
    }

    #[test]
    fn parse_walk_serialize_round_trip() {
        let mut run = Run::new();
        run.init_lib();
        let text = br#"{"a":1,"b":[true,"x"],"c":{"d":2.5}}"#;
        run.put(0x200, text);
        run.call(json_value_ctor, &[0x300]);
        assert_eq!(
            run.call(json_parser_parse, &[0x300, 0x200, text.len() as u32]),
            0
        );
        assert_eq!(run.call(json_value_get_type, &[0x300]), JSON_TYPE_OBJECT as i32);
        assert_eq!(run.call(json_value_count, &[0x300]), 3);
        run.put(0x400, b"a\0");
        let a = run.call(json_value_index_cstr, &[0x300, 0x400]) as u32;
        assert_eq!(run.call(json_value_get_type, &[a]), JSON_TYPE_INT as i32);
        let cell = run.call(json_value_get_integer, &[a]) as u32;
        assert_eq!(run.word64(cell), 1);
        run.call(json_value_to_string, &[a, 0x500]);
        let cstr = run.call(json_string_c_str, &[0x500]) as u32;
        assert_eq!(run.cstr(cstr), "1");
        run.call(json_value_serialize, &[0x300, 0x520]);
        let cstr = run.call(json_string_c_str, &[0x520]) as u32;
        assert_eq!(run.cstr(cstr), String::from_utf8(text.to_vec()).unwrap());
        run.put(0x600, b"{bad");
        assert_eq!(
            run.call(json_parser_parse, &[0x300, 0x600, 4]),
            JSON_ERROR_INVALID_TOKEN
        );
        assert_eq!(run.call(json_value_count, &[0x300]), 3);
    }

    #[test]
    fn value_set_type_and_wrong_type_getters() {
        let mut run = Run::new();
        run.call(json_value_ctor, &[0x100]);
        run.call(json_value_set_type, &[0x100, JSON_TYPE_ARRAY]);
        assert_eq!(run.call(json_value_get_type, &[0x100]), JSON_TYPE_ARRAY as i32);
        let arr = run.call(json_value_get_array, &[0x100]) as u32;
        assert_ne!(arr, 0);
        assert_eq!(run.call(json_array_size, &[arr]), 0);
        let s = run.call(json_value_get_string, &[0x100]) as u32;
        assert_ne!(s, 0);
        assert_eq!(run.call(json_string_length, &[s]), 0);
        run.call(json_value_set_type, &[0x100, 99]);
        assert_eq!(run.call(json_value_get_type, &[0x100]), JSON_TYPE_ARRAY as i32);
    }

    #[test]
    fn crafted_count_above_cap_copies_nothing() {
        let mut run = Run::new();
        assert_eq!(run.call(json_array_ctor, &[0x100]), 0x100);
        run.call(json_value_ctor_i64, &[0x200, 0, 7, 0]);
        run.call(json_array_push_back, &[0x100, 0x200]);
        assert_eq!(run.call(json_array_size, &[0x100]), 1);
        let imp = run.word(0x100);
        assert_ne!(imp, 0);
        // A guest-controlled count above the capacity is refused, not looped over.
        run.put(imp, &0xFFFF_FFFFu32.to_le_bytes());
        run.put(0x300 + JSON_VALUE_UNION, &(imp as u64).to_le_bytes());
        run.put(0x300 + JSON_VALUE_TYPE, &JSON_TYPE_ARRAY.to_le_bytes());
        assert_eq!(run.call(json_value_assign, &[0x400, 0x300]), 0x400);
        assert_eq!(
            run.call(json_value_get_type, &[0x400]),
            JSON_TYPE_NULL as i32
        );
    }

    #[test]
    fn crafted_huge_cap_grow_is_refused() {
        let mut run = Run::new();
        assert_eq!(run.call(json_array_ctor, &[0x100]), 0x100);
        run.call(json_value_ctor_i64, &[0x200, 0, 7, 0]);
        run.call(json_array_push_back, &[0x100, 0x200]);
        let imp = run.word(0x100);
        assert_ne!(imp, 0);
        run.put(imp, &0x8000_0000u32.to_le_bytes());
        run.put(imp + JSON_IMPL_CAP, &0x8000_0000u32.to_le_bytes());
        run.call(json_array_push_back, &[0x100, 0x200]);
        assert_eq!(run.call(json_array_size, &[0x100]) as u32, 0x8000_0000);
        // Same shape on the object side: the insert is refused.
        assert_eq!(run.call(json_object_ctor, &[0x300]), 0x300);
        let oimp = run.word(0x300);
        assert_ne!(oimp, 0);
        run.put(oimp, &0x8000_0000u32.to_le_bytes());
        run.put(oimp + JSON_IMPL_CAP, &0x8000_0000u32.to_le_bytes());
        run.put(0x400, b"zz\0");
        run.call(json_string_ctor_cstr, &[0x420, 0x400]);
        assert_eq!(run.call(json_object_index, &[0x300, 0x420]), 0);
        assert_eq!(run.word(oimp), 0x8000_0000);
    }

    #[test]
    fn wrong_type_getters_share_one_empty_cell() {
        let mut run = Run::new();
        run.call(json_value_ctor_i64, &[0x100, 0, 42, 0]);
        let b1 = run.call(json_value_get_boolean, &[0x100]) as u32;
        let b2 = run.call(json_value_get_boolean, &[0x100]) as u32;
        assert_ne!(b1, 0);
        assert_eq!(b1, b2);
        let s1 = run.call(json_value_get_string, &[0x100]) as u32;
        let s2 = run.call(json_value_get_string, &[0x100]) as u32;
        assert_ne!(s1, 0);
        assert_eq!(s1, s2);
        assert_ne!(s1, b1);
        run.put(0x400, b"hi\0");
        run.call(json_string_ctor_cstr, &[0x420, 0x400]);
        run.call(json_value_ctor_string, &[0x440, 0x420]);
        assert_eq!(run.call(json_value_get_uinteger, &[0x440]) as u32, b1);
        // An index past the end returns the same shared empty value twice.
        assert_eq!(run.call(json_array_ctor, &[0x200]), 0x200);
        run.call(json_array_push_back, &[0x200, 0x100]);
        run.call(json_value_ctor_array, &[0x300, 0x200]);
        let m1 = run.call(json_value_index_uint, &[0x300, 99]) as u32;
        let m2 = run.call(json_value_index_uint, &[0x300, 100]) as u32;
        assert_ne!(m1, 0);
        assert_eq!(m1, m2);
        assert_ne!(m1, b1);
    }

    #[test]
    fn ctor_copy_leaves_a_null_value_when_the_heap_is_exhausted() {
        let mut run = Run::new();
        // Small sources, built before the heap is burned: a string, an array
        // with one element, and an empty object.
        run.put(0x400, b"hi\0");
        run.call(json_string_ctor_cstr, &[0x420, 0x400]);
        assert_eq!(run.call(json_array_ctor, &[0x200]), 0x200);
        run.call(json_value_ctor_i64, &[0x240, 0, 7, 0]);
        run.call(json_array_push_back, &[0x200, 0x240]);
        assert_eq!(run.call(json_object_ctor, &[0x300]), 0x300);
        // Burn the guest heap: 256KB strings first, then 1KB ones for the
        // tail a big string no longer fits into. Each round allocates about
        // twice its string, and the heap holds about two megabytes; the
        // probe set_type fails once fewer than a few bytes remain.
        run.put(0x1000, &vec![b'x'; 0x40000]);
        run.put(0x1000 + 0x40000, &[0]);
        for _ in 0..32 {
            run.call(json_string_ctor_cstr, &[0x420, 0x1000]);
            run.call(json_value_ctor_string, &[0x440, 0x420]);
            if run.word(0x420) == 0 {
                break;
            }
        }
        assert_eq!(run.word(0x420), 0, "the big strings never filled the heap");
        run.put(0x1000, &vec![b'y'; 0x400]);
        run.put(0x1000 + 0x400, &[0]);
        let mut exhausted = false;
        for i in 0..512 {
            run.call(json_string_ctor_cstr, &[0x420, 0x1000]);
            run.call(json_value_ctor_string, &[0x440, 0x420]);
            let probe = 0x8000 + i * 0x20;
            run.call(json_value_set_type, &[probe, JSON_TYPE_STRING]);
            if run.call(json_value_get_type, &[probe]) == JSON_TYPE_NULL as i32 {
                exhausted = true;
                break;
            }
        }
        assert!(exhausted, "the heap was never exhausted");
        // A copy constructor that cannot allocate leaves a null value, not
        // a typed value with a null implementation behind it.
        run.call(json_value_ctor_string, &[0x460, 0x420]);
        assert_eq!(run.call(json_value_get_type, &[0x460]), JSON_TYPE_NULL as i32);
        assert_eq!(run.word64(0x460 + JSON_VALUE_UNION), 0);
        run.call(json_value_ctor_array, &[0x470, 0x200]);
        assert_eq!(run.call(json_value_get_type, &[0x470]), JSON_TYPE_NULL as i32);
        assert_eq!(run.word64(0x470 + JSON_VALUE_UNION), 0);
        run.call(json_value_ctor_object, &[0x480, 0x300]);
        assert_eq!(run.call(json_value_get_type, &[0x480]), JSON_TYPE_NULL as i32);
        assert_eq!(run.word64(0x480 + JSON_VALUE_UNION), 0);
    }
}
