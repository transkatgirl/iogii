use std::cell::RefCell;
use std::io::{Read, Write};
use std::rc::Rc;

use crate::auto_parse::{ParsedInput, auto_parse_inputs};
use crate::encoding::EncodingMode;
use crate::error::{IogiiError, WarningSink};
use crate::infer::{solve_ranks, solve_types};
use crate::ir::{Ir2Node, to_ir, to_ir2, to_ir3};
use crate::lex::{InputMode, TokenArena, lex};
use crate::ops::{Op, make_input_op};
use crate::parse::{AstNode, parse_main};
use crate::runtime::{
    Thunk, ThunkStep, Val, bytes_to_lazy_thunk, data_literal_to_val, lines_step,
    make_runtime_graph, reader_to_lazy_thunk,
};
use crate::types::BaseType;

pub enum InputSource {
    Stream(Box<dyn Read>),
    Bytes(Vec<u8>),
    Args(Vec<Vec<u8>>),
}

struct LazyInput {
    source: Option<InputSource>,
    cached_auto: Option<(bool, ParsedInput)>,
    encoding: EncodingMode,
}

impl LazyInput {
    fn new(source: InputSource, encoding: EncodingMode) -> Self {
        Self {
            source: Some(source),
            cached_auto: None,
            encoding,
        }
    }

    fn ensure_auto(&mut self) -> &(bool, ParsedInput) {
        if self.cached_auto.is_none() {
            let src = self.source.take().expect("input already consumed");
            let raw_inputs: Option<Vec<Vec<u8>>> = match src {
                InputSource::Stream(mut r) => {
                    let mut buf = Vec::new();
                    let _ = r.read_to_end(&mut buf);
                    if buf.is_empty() {
                        None
                    } else {
                        Some(vec![buf])
                    }
                }
                InputSource::Bytes(buf) => {
                    if buf.is_empty() {
                        None
                    } else {
                        Some(vec![buf])
                    }
                }
                InputSource::Args(args) => {
                    if args.is_empty() {
                        None
                    } else {
                        Some(args)
                    }
                }
            };
            let present = raw_inputs.is_some();
            let parsed = auto_parse_inputs(raw_inputs.as_deref(), self.encoding);
            self.cached_auto = Some((present, parsed));
        }
        self.cached_auto.as_ref().unwrap()
    }

    fn is_present(&mut self, mode: InputMode) -> bool {
        match mode {
            InputMode::RawMode | InputMode::RawLineMode => true,
            InputMode::AutoParseMode => self.ensure_auto().0,
        }
    }

    fn make_input_op_and_thunk(&mut self, mode: InputMode) -> (Op, Thunk) {
        match mode {
            InputMode::RawMode => {
                let src = self.source.take().expect("raw input already consumed");
                match src {
                    InputSource::Args(args) => {
                        let enc = self.encoding;
                        let thunks: Vec<Thunk> = args
                            .iter()
                            .map(|a| bytes_to_lazy_thunk(a, enc))
                            .collect();
                        let t = thunk_vec_to_list(Rc::new(thunks), 0);
                        (make_input_op(BaseType::Char, 2, false), t)
                    }
                    InputSource::Bytes(buf) => {
                        let t = bytes_to_lazy_thunk(&buf, self.encoding);
                        (make_input_op(BaseType::Char, 1, false), t)
                    }
                    InputSource::Stream(r) => {
                        let t = reader_to_lazy_thunk(Rc::new(RefCell::new(r)), self.encoding);
                        (make_input_op(BaseType::Char, 1, false), t)
                    }
                }
            }
            InputMode::RawLineMode => {
                let src = self.source.take().expect("raw line input already consumed");
                match src {
                    InputSource::Args(args) => {
                        let enc = self.encoding;
                        let thunks: Vec<Thunk> = args
                            .into_iter()
                            .map(|a| {
                                let s = bytes_to_lazy_thunk(&a, enc);
                                lines_thunk(s)
                            })
                            .collect();
                        let t = thunk_vec_to_list(Rc::new(thunks), 0);
                        (make_input_op(BaseType::Char, 3, false), t)
                    }
                    InputSource::Bytes(buf) => {
                        let s = bytes_to_lazy_thunk(&buf, self.encoding);
                        let t = lines_thunk(s);
                        (make_input_op(BaseType::Char, 2, false), t)
                    }
                    InputSource::Stream(r) => {
                        let s = reader_to_lazy_thunk(Rc::new(RefCell::new(r)), self.encoding);
                        let t = lines_thunk(s);
                        (make_input_op(BaseType::Char, 2, false), t)
                    }
                }
            }
            InputMode::AutoParseMode => {
                let parsed = self.ensure_auto().1.clone();
                let is_empty = parsed.base_type == BaseType::Empty;
                let op = make_input_op(parsed.base_type, parsed.rank, is_empty);
                let val = parsed.value;
                let t = Thunk::new(move || Ok(ThunkStep::Value(data_literal_to_val(&val))));
                (op, t)
            }
        }
    }
}

fn thunk_vec_to_list(items: Rc<Vec<Thunk>>, idx: usize) -> Thunk {
    if idx >= items.len() {
        return Thunk::nil();
    }
    let h = items[idx].clone();
    let t = Thunk::new(move || Ok(ThunkStep::Delegate(thunk_vec_to_list(items, idx + 1))));
    Thunk::from_val(Val::Cons(h, t))
}

fn lines_thunk(s: Thunk) -> Thunk {
    Thunk::new(move || lines_step(s))
}

pub struct CompiledGraph {
    pub ir3: Vec<Ir2Node>,
    pub ir3_ind: usize,
    pub input_thunk: Option<Thunk>,
    pub input_checked: bool,
}

#[allow(clippy::type_complexity)]
pub fn gen_graph(
    source: &[u8],
    input: InputSource,
    pp_sep: Option<&str>,
    encoding: EncodingMode,
    warnings: &mut WarningSink,
    ast_cb: Option<&mut dyn FnMut(&TokenArena, &[AstNode], &[usize])>,
    ir_cb: Option<&mut dyn FnMut(&[Ir2Node], &[usize])>,
) -> Result<CompiledGraph, IogiiError> {
    let (arena, tokens, input_mode) = lex(source, encoding)?;
    let lazy_input = Rc::new(RefCell::new(LazyInput::new(input, encoding)));

    let mut check_input = {
        let li = Rc::clone(&lazy_input);
        move || li.borrow_mut().is_present(input_mode)
    };

    let mut input_checked = false;
    let parsed = parse_main(
        arena,
        tokens,
        encoding,
        &mut check_input,
        &mut input_checked,
        warnings,
    )?;

    if let Some(cb) = ast_cb {
        cb(&parsed.arena, &parsed.nodes, &parsed.main_inds);
    }

    let mut cached_input_op: Option<(Op, Thunk)> = None;
    let mut get_input_op = || -> Op {
        if cached_input_op.is_none() {
            cached_input_op = Some(lazy_input.borrow_mut().make_input_op_and_thunk(input_mode));
        }
        cached_input_op.as_ref().unwrap().0.clone()
    };

    let (ir, ir_inds) = to_ir(
        &parsed.arena,
        &parsed.nodes,
        &parsed.registers,
        &parsed.main_inds,
        &mut get_input_op,
    )?;

    let (types, nodes_ways) = solve_types(&parsed.arena, &ir)?;
    let (ranks, nodes_way) = solve_ranks(&parsed.arena, &ir, &types, &nodes_ways)?;
    let (ir2, ir2_inds) = to_ir2(&ir, &ranks, &types, &ir_inds, &nodes_way)?;

    if let Some(cb) = ir_cb {
        cb(&ir2, &ir2_inds);
    }

    let (ir3, ir3_ind) = to_ir3(&ir2, &ir2_inds, pp_sep);
    let input_thunk = cached_input_op.map(|(_, t)| t);

    Ok(CompiledGraph {
        ir3,
        ir3_ind,
        input_thunk,
        input_checked: parsed.input_checked,
    })
}

pub fn does_source_use_input(
    source: &[u8],
    encoding: EncodingMode,
    warnings: &mut WarningSink,
) -> bool {
    let Ok((arena, tokens, input_mode)) = lex(source, encoding) else {
        return false;
    };
    let mut lazy_input = LazyInput::new(InputSource::Bytes(vec![]), encoding);
    let mut check = || lazy_input.is_present(input_mode);
    let mut input_checked = false;
    let _ = parse_main(
        arena,
        tokens,
        encoding,
        &mut check,
        &mut input_checked,
        warnings,
    );
    input_checked
}

pub fn eval_to_writer(
    source: &[u8],
    input: InputSource,
    pp_sep: Option<&str>,
    encoding: EncodingMode,
    writer: &mut dyn Write,
    flush_each: bool,
    warnings: &mut WarningSink,
) -> Result<(), IogiiError> {
    let graph = gen_graph(source, input, pp_sep, encoding, warnings, None, None)?;
    let rt = make_runtime_graph(&graph.ir3, graph.input_thunk, encoding);
    let mut cur = rt.thunks[graph.ir3_ind].clone();

    loop {
        match cur.force()? {
            Val::Nil => break,
            Val::Cons(h, t) => {
                let code = h.force_int()?;
                let bytes = encoding.int_to_bytes(&code)?;
                writer
                    .write_all(&bytes)
                    .map_err(|e| IogiiError::new(format!("io error: {}", e), None))?;
                if flush_each || bytes.contains(&b'\n') {
                    writer
                        .flush()
                        .map_err(|e| IogiiError::new(format!("io error: {}", e), None))?;
                }
                cur = t;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
    writer
        .flush()
        .map_err(|e| IogiiError::new(format!("io error: {}", e), None))?;
    Ok(())
}

/// Evaluate up to `max_chars` output characters into a String (used by tests for infinite outputs).
/// Returns `(partial_or_full_output, Option<IogiiError>)`.
pub fn eval_limited(
    source: &[u8],
    input: InputSource,
    pp_sep: Option<&str>,
    max_chars: usize,
    encoding: EncodingMode,
    warnings: &mut WarningSink,
) -> (Vec<u8>, Option<IogiiError>) {
    let graph = match gen_graph(source, input, pp_sep, encoding, warnings, None, None) {
        Ok(g) => g,
        Err(e) => return (Vec::new(), Some(e)),
    };
    let rt = make_runtime_graph(&graph.ir3, graph.input_thunk, encoding);
    let mut cur = rt.thunks[graph.ir3_ind].clone();
    let mut out = Vec::new();
    let mut count = 0;

    while count < max_chars {
        match cur.force() {
            Ok(Val::Nil) => break,
            Ok(Val::Cons(h, t)) => {
                match h.force_int().and_then(|c| encoding.int_to_bytes(&c)) {
                    Ok(bytes) => {
                        out.extend_from_slice(&bytes);
                        count += 1;
                        cur = t;
                    }
                    Err(e) => return (out, Some(e)),
                }
            }
            Ok(Val::Scalar(_)) => unreachable!(),
            Err(e) => return (out, Some(e)),
        }
    }

    (out, None)
}
