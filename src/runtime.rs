use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::rc::Rc;

#[cfg(debug_assertions)]
const MAX_FORCE_DEPTH: usize = 200;
#[cfg(not(debug_assertions))]
const MAX_FORCE_DEPTH: usize = 2048;

const MAX_EVAL_FRAMES: usize = 250_000;

thread_local! {
    static FORCE_DEPTH: Cell<usize> = const { Cell::new(0) };
}

struct DepthGuard;

impl DepthGuard {
    fn enter() -> Option<Self> {
        FORCE_DEPTH.with(|d| {
            let cur = d.get();
            if cur >= MAX_FORCE_DEPTH {
                None
            } else {
                d.set(cur + 1);
                Some(DepthGuard)
            }
        })
    }
}

impl Drop for DepthGuard {
    fn drop(&mut self) {
        FORCE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

use crate::bigint::Int;
use crate::encoding::EncodingMode;
use crate::error::IogiiError;
use crate::escape::{escape_str_char, inspect_char};
use crate::ir::Ir2Node;
use crate::lex::{DataLiteral, DataPayload};
use crate::ops::OpImpl;
use crate::types::{BaseType, type_and_rank_to_str};

#[derive(Clone)]
pub enum Val {
    Scalar(Int),
    Nil,
    Cons(Thunk, Thunk),
}

pub enum ThunkStep {
    Value(Val),
    Delegate(Thunk),
}

#[derive(Clone, Copy, Debug)]
enum BinIntOp {
    Add,
    Sub,
    Mult,
    Div,
    Mod,
    Pow,
}

#[derive(Clone, Copy, Debug)]
enum UnIntOp {
    Negate,
    Pred,
    Succ,
    Abs,
    Uppercase,
    Lowercase,
    Sqrt,
    PowOf2,
    PowOf10,
}

#[derive(Clone, Copy, Debug)]
enum CmpOp {
    Equal,
    LessThan,
    Max,
    Min,
}

struct CmpLeftState {
    thunk: Thunk,
    op: CmpOp,
    orig_a: Thunk,
    orig_b: Thunk,
    cur_b: Thunk,
    pending: Vec<(Thunk, Thunk)>,
}

struct CmpRightState {
    thunk: Thunk,
    op: CmpOp,
    orig_a: Thunk,
    orig_b: Thunk,
    av: Val,
    pending: Vec<(Thunk, Thunk)>,
}

struct ZipNData {
    level: usize,
    args: Vec<Thunk>,
    op_impl: OpImpl,
    ctx: OpCtx,
    data_payload: Option<Rc<DataPayload>>,
    input_thunk: Option<Thunk>,
}

struct ZipNWaitState {
    thunk: Thunk,
    level: usize,
    args: Vec<Thunk>,
    next_idx: usize,
    heads: Vec<Thunk>,
    tails: Vec<Thunk>,
    op_impl: OpImpl,
    ctx: OpCtx,
    data_payload: Option<Rc<DataPayload>>,
    input_thunk: Option<Thunk>,
}

enum ThunkKind {
    Custom(Box<dyn FnOnce() -> Result<ThunkStep, IogiiError>>),
    BinInt(BinIntOp, Thunk, Thunk),
    UnInt(UnIntOp, Thunk),
    Not(Thunk, Option<BaseType>),
    IfElse(Thunk, Option<BaseType>, Thunk, Thunk),
    Cmp(CmpOp, Thunk, Thunk),
    Tail(Thunk),
    HeadOrDefault(Thunk, Thunk),
    Append(Thunk, Thunk),
    Take(Thunk, Thunk),
    TakeN(Int, Thunk),
    Drop(Thunk, Thunk),
    DropN(Int, Thunk),
    Init(Thunk),
    Reverse(Thunk),
    ZipN(Box<ZipNData>),
}

enum ThunkState {
    Unevaluated(ThunkKind),
    Evaluating,
    Evaluated(Val),
    Failed(IogiiError),
}

enum EvalFrame {
    Memoize(Thunk),
    UnIntWait(Thunk, UnIntOp),
    NotWait(Thunk, Option<BaseType>),
    IfElseWait(Thunk, Option<BaseType>, Thunk, Thunk),
    CmpLeft(Box<CmpLeftState>),
    CmpRight(Box<CmpRightState>),
    BinIntFirst(Thunk, BinIntOp, Thunk),
    BinIntSecond(Thunk, BinIntOp, Int),
    TailWait(Thunk),
    HeadOrDefaultWait(Thunk, Thunk),
    AppendWait(Thunk, Thunk),
    TakeWaitN(Thunk, Thunk),
    TakeWaitList(Thunk, Int),
    DropWaitN(Thunk, Thunk),
    DropWaitList(Thunk, Int),
    InitWaitHead(Thunk),
    InitWaitTail(Thunk, Thunk, Thunk),
    ReverseWait(Thunk, Val),
    ZipNWait(Box<ZipNWaitState>),
}

impl EvalFrame {
    fn into_thunk(self) -> Thunk {
        match self {
            EvalFrame::Memoize(t)
            | EvalFrame::UnIntWait(t, _)
            | EvalFrame::NotWait(t, _)
            | EvalFrame::IfElseWait(t, _, _, _)
            | EvalFrame::BinIntFirst(t, _, _)
            | EvalFrame::BinIntSecond(t, _, _)
            | EvalFrame::TailWait(t)
            | EvalFrame::HeadOrDefaultWait(t, _)
            | EvalFrame::AppendWait(t, _)
            | EvalFrame::TakeWaitN(t, _)
            | EvalFrame::TakeWaitList(t, _)
            | EvalFrame::DropWaitN(t, _)
            | EvalFrame::DropWaitList(t, _)
            | EvalFrame::InitWaitHead(t)
            | EvalFrame::InitWaitTail(t, _, _)
            | EvalFrame::ReverseWait(t, _) => t,
            EvalFrame::CmpLeft(st) => st.thunk,
            EvalFrame::CmpRight(st) => st.thunk,
            EvalFrame::ZipNWait(st) => st.thunk,
        }
    }
}

fn apply_un_int(op: UnIntOp, v: Int) -> Result<Int, IogiiError> {
    match op {
        UnIntOp::Negate => Ok(v.neg()),
        UnIntOp::Pred => Ok(v.dec()),
        UnIntOp::Succ => Ok(v.inc()),
        UnIntOp::Abs => Ok(v.abs()),
        UnIntOp::Uppercase => {
            if let Some(c) = v.to_i64()
                && (97..=122).contains(&c)
            {
                Ok(Int::from_i64(c - 32))
            } else {
                Ok(v)
            }
        }
        UnIntOp::Lowercase => {
            if let Some(c) = v.to_i64()
                && (65..=90).contains(&c)
            {
                Ok(Int::from_i64(c + 32))
            } else {
                Ok(v)
            }
        }
        UnIntOp::Sqrt => v
            .isqrt()
            .ok_or_else(|| IogiiError::new("negative square root", None)),
        UnIntOp::PowOf2 => Ok(Int::from_i64(2).pow_iogii(&v)),
        UnIntOp::PowOf10 => Ok(Int::from_i64(10).pow_iogii(&v)),
    }
}

fn bin_int_short_circuit(op: BinIntOp, first_val: &Int) -> Option<Int> {
    match op {
        BinIntOp::Mult if first_val.is_zero() => Some(Int::zero()),
        BinIntOp::Div if first_val.is_zero() => Some(Int::zero()),
        BinIntOp::Mod if first_val.is_zero() => Some(Int::zero()),
        BinIntOp::Pow if first_val.is_zero() => Some(Int::one()),
        _ => None,
    }
}

fn apply_bin_int(op: BinIntOp, first_val: Int, second_val: Int) -> Int {
    match op {
        BinIntOp::Add => first_val.add(&second_val),
        BinIntOp::Sub => first_val.sub(&second_val),
        BinIntOp::Mult => first_val.mul(&second_val),
        // Note: for Div and Pow, first_val is b (divisor/exponent), second_val is a
        BinIntOp::Div => second_val.div_floor(&first_val),
        BinIntOp::Mod => {
            if second_val.is_zero() {
                first_val
            } else {
                first_val.mod_floor(&second_val)
            }
        }
        BinIntOp::Pow => second_val.pow_iogii(&first_val),
    }
}

fn as_bin_int_op(op: OpImpl) -> Option<BinIntOp> {
    match op {
        OpImpl::Add => Some(BinIntOp::Add),
        OpImpl::Sub | OpImpl::CharSubtraction => Some(BinIntOp::Sub),
        OpImpl::Mult => Some(BinIntOp::Mult),
        OpImpl::Div => Some(BinIntOp::Div),
        OpImpl::Mod => Some(BinIntOp::Mod),
        OpImpl::Pow => Some(BinIntOp::Pow),
        _ => None,
    }
}

fn as_un_int_op(op: OpImpl) -> Option<UnIntOp> {
    match op {
        OpImpl::Negate => Some(UnIntOp::Negate),
        OpImpl::Pred => Some(UnIntOp::Pred),
        OpImpl::Succ => Some(UnIntOp::Succ),
        OpImpl::Abs => Some(UnIntOp::Abs),
        OpImpl::Uppercase => Some(UnIntOp::Uppercase),
        OpImpl::Lowercase => Some(UnIntOp::Lowercase),
        OpImpl::Sqrt => Some(UnIntOp::Sqrt),
        OpImpl::PowOf2 => Some(UnIntOp::PowOf2),
        OpImpl::PowOf10 => Some(UnIntOp::PowOf10),
        _ => None,
    }
}

fn as_cmp_op(op: OpImpl) -> Option<CmpOp> {
    match op {
        OpImpl::Equal => Some(CmpOp::Equal),
        OpImpl::LessThan => Some(CmpOp::LessThan),
        OpImpl::Max => Some(CmpOp::Max),
        OpImpl::Min => Some(CmpOp::Min),
        _ => None,
    }
}

#[derive(Clone)]
pub struct Thunk(Rc<RefCell<ThunkState>>);

impl Thunk {
    pub fn new(f: impl FnOnce() -> Result<ThunkStep, IogiiError> + 'static) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::Custom(Box::new(f)),
        ))))
    }

    fn bin_int(op: BinIntOp, a: Thunk, b: Thunk) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::BinInt(op, a, b),
        ))))
    }

    fn un_int(op: UnIntOp, a: Thunk) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::UnInt(op, a),
        ))))
    }

    fn not_op(a: Thunk, at: Option<BaseType>) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::Not(a, at),
        ))))
    }

    fn if_else(cond: Thunk, at: Option<BaseType>, then_b: Thunk, else_b: Thunk) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::IfElse(cond, at, then_b, else_b),
        ))))
    }

    fn cmp_op(op: CmpOp, a: Thunk, b: Thunk) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::Cmp(op, a, b),
        ))))
    }

    fn tail_of(a: Thunk) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::Tail(a),
        ))))
    }

    fn head_or_default(a: Thunk, default: Thunk) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::HeadOrDefault(a, default),
        ))))
    }

    fn append(a: Thunk, b: Thunk) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::Append(a, b),
        ))))
    }

    fn take_op(a: Thunk, n: Thunk) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::Take(a, n),
        ))))
    }

    fn take_n(n: Int, a: Thunk) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::TakeN(n, a),
        ))))
    }

    fn drop_op(a: Thunk, n: Thunk) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::Drop(a, n),
        ))))
    }

    fn drop_n(n: Int, a: Thunk) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::DropN(n, a),
        ))))
    }

    fn init_of(a: Thunk) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::Init(a),
        ))))
    }

    fn reverse_of(a: Thunk) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::Reverse(a),
        ))))
    }

    fn zipn(
        level: usize,
        args: Vec<Thunk>,
        op_impl: OpImpl,
        ctx: OpCtx,
        data_payload: Option<Rc<DataPayload>>,
        input_thunk: Option<Thunk>,
    ) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Unevaluated(
            ThunkKind::ZipN(Box::new(ZipNData {
                level,
                args,
                op_impl,
                ctx,
                data_payload,
                input_thunk,
            })),
        ))))
    }

    pub fn from_val(v: Val) -> Self {
        Thunk(Rc::new(RefCell::new(ThunkState::Evaluated(v))))
    }

    pub fn scalar(i: Int) -> Self {
        Self::from_val(Val::Scalar(i))
    }

    pub fn int(i: i64) -> Self {
        Self::from_val(Val::Scalar(Int::from_i64(i)))
    }

    pub fn nil() -> Self {
        Self::from_val(Val::Nil)
    }

    #[inline]
    pub fn force(&self) -> Result<Val, IogiiError> {
        {
            let borrow = self.0.borrow();
            match &*borrow {
                ThunkState::Evaluated(v) => return Ok(v.clone()),
                ThunkState::Failed(e) => return Err(e.clone()),
                ThunkState::Evaluating => return Err(IogiiError::stack_overflow()),
                ThunkState::Unevaluated(_) => {}
            }
        }
        self.force_slow()
    }

    #[inline(never)]
    fn force_slow(&self) -> Result<Val, IogiiError> {
        let Some(_guard) = DepthGuard::enter() else {
            return Err(IogiiError::stack_overflow());
        };
        let mut frames: Vec<EvalFrame> = Vec::new();
        let mut cur_thunk: Option<Thunk> = Some(self.clone());
        let mut cur_val: Option<Result<Val, IogiiError>> = None;

        loop {
            if let Some(t) = cur_thunk.take() {
                if frames.len() >= MAX_EVAL_FRAMES {
                    cur_val = Some(Err(IogiiError::stack_overflow()));
                    continue;
                }
                let kind = {
                    let mut borrow = t.0.borrow_mut();
                    match &*borrow {
                        ThunkState::Evaluated(v) => {
                            cur_val = Some(Ok(v.clone()));
                            continue;
                        }
                        ThunkState::Failed(e) => {
                            cur_val = Some(Err(e.clone()));
                            continue;
                        }
                        ThunkState::Evaluating => {
                            cur_val = Some(Err(IogiiError::stack_overflow()));
                            continue;
                        }
                        ThunkState::Unevaluated(_) => {
                            let prev = std::mem::replace(&mut *borrow, ThunkState::Evaluating);
                            match prev {
                                ThunkState::Unevaluated(k) => k,
                                _ => unreachable!(),
                            }
                        }
                    }
                };

                match kind {
                    ThunkKind::UnInt(op, a) => {
                        frames.push(EvalFrame::UnIntWait(t, op));
                        cur_thunk = Some(a);
                    }
                    ThunkKind::Not(a, at) => {
                        frames.push(EvalFrame::NotWait(t, at));
                        cur_thunk = Some(a);
                    }
                    ThunkKind::IfElse(cond, at, then_b, else_b) => {
                        frames.push(EvalFrame::IfElseWait(t, at, then_b, else_b));
                        cur_thunk = Some(cond);
                    }
                    ThunkKind::Cmp(op, a, b) => {
                        let cur_a = a.clone();
                        let cur_b = b.clone();
                        frames.push(EvalFrame::CmpLeft(Box::new(CmpLeftState {
                            thunk: t,
                            op,
                            orig_a: a,
                            orig_b: b,
                            cur_b,
                            pending: Vec::new(),
                        })));
                        cur_thunk = Some(cur_a);
                    }
                    ThunkKind::Tail(a) => {
                        frames.push(EvalFrame::TailWait(t));
                        cur_thunk = Some(a);
                    }
                    ThunkKind::HeadOrDefault(a, default) => {
                        frames.push(EvalFrame::HeadOrDefaultWait(t, default));
                        cur_thunk = Some(a);
                    }
                    ThunkKind::Append(a, b) => {
                        frames.push(EvalFrame::AppendWait(t, b));
                        cur_thunk = Some(a);
                    }
                    ThunkKind::Take(a, n_thunk) => {
                        frames.push(EvalFrame::TakeWaitN(t, a));
                        cur_thunk = Some(n_thunk);
                    }
                    ThunkKind::TakeN(n, a) => {
                        if !n.is_pos() {
                            *t.0.borrow_mut() = ThunkState::Evaluated(Val::Nil);
                            cur_val = Some(Ok(Val::Nil));
                        } else {
                            frames.push(EvalFrame::TakeWaitList(t, n));
                            cur_thunk = Some(a);
                        }
                    }
                    ThunkKind::Drop(a, n_thunk) => {
                        frames.push(EvalFrame::DropWaitN(t, a));
                        cur_thunk = Some(n_thunk);
                    }
                    ThunkKind::DropN(n, a) => {
                        if !n.is_pos() {
                            frames.push(EvalFrame::Memoize(t));
                            cur_thunk = Some(a);
                        } else {
                            frames.push(EvalFrame::DropWaitList(t, n));
                            cur_thunk = Some(a);
                        }
                    }
                    ThunkKind::Init(a) => {
                        frames.push(EvalFrame::InitWaitHead(t));
                        cur_thunk = Some(a);
                    }
                    ThunkKind::Reverse(a) => {
                        frames.push(EvalFrame::ReverseWait(t, Val::Nil));
                        cur_thunk = Some(a);
                    }
                    ThunkKind::ZipN(data) => {
                        if data.level == 0 || data.args.is_empty() {
                            match eval_op(
                                data.op_impl,
                                data.ctx,
                                &data.args,
                                data.data_payload.as_deref(),
                                data.input_thunk.as_ref(),
                            ) {
                                Ok(ThunkStep::Value(v)) => {
                                    *t.0.borrow_mut() = ThunkState::Evaluated(v.clone());
                                    cur_val = Some(Ok(v));
                                }
                                Ok(ThunkStep::Delegate(next)) => {
                                    frames.push(EvalFrame::Memoize(t));
                                    cur_thunk = Some(next);
                                }
                                Err(e) => {
                                    *t.0.borrow_mut() = ThunkState::Failed(e.clone());
                                    cur_val = Some(Err(e));
                                }
                            }
                        } else {
                            let first = data.args[0].clone();
                            let cap = data.args.len();
                            frames.push(EvalFrame::ZipNWait(Box::new(ZipNWaitState {
                                thunk: t,
                                level: data.level,
                                args: data.args,
                                next_idx: 1,
                                heads: Vec::with_capacity(cap),
                                tails: Vec::with_capacity(cap),
                                op_impl: data.op_impl,
                                ctx: data.ctx,
                                data_payload: data.data_payload,
                                input_thunk: data.input_thunk,
                            })));
                            cur_thunk = Some(first);
                        }
                    }
                    ThunkKind::BinInt(op, a, b) => match op {
                        BinIntOp::Div | BinIntOp::Pow => {
                            frames.push(EvalFrame::BinIntFirst(t, op, a));
                            cur_thunk = Some(b);
                        }
                        _ => {
                            frames.push(EvalFrame::BinIntFirst(t, op, b));
                            cur_thunk = Some(a);
                        }
                    },
                    ThunkKind::Custom(f) => match f() {
                        Ok(ThunkStep::Value(v)) => {
                            *t.0.borrow_mut() = ThunkState::Evaluated(v.clone());
                            cur_val = Some(Ok(v));
                        }
                        Ok(ThunkStep::Delegate(next)) => {
                            frames.push(EvalFrame::Memoize(t));
                            cur_thunk = Some(next);
                        }
                        Err(e) => {
                            *t.0.borrow_mut() = ThunkState::Failed(e.clone());
                            cur_val = Some(Err(e));
                        }
                    },
                }
            } else if let Some(res) = cur_val.take() {
                let Some(frame) = frames.pop() else {
                    return res;
                };
                match res {
                    Err(e) => {
                        let t = frame.into_thunk();
                        *t.0.borrow_mut() = ThunkState::Failed(e.clone());
                        cur_val = Some(Err(e));
                    }
                    Ok(val) => match frame {
                        EvalFrame::Memoize(t) => {
                            *t.0.borrow_mut() = ThunkState::Evaluated(val.clone());
                            cur_val = Some(Ok(val));
                        }
                        EvalFrame::UnIntWait(t, op) => {
                            let i = match val {
                                Val::Scalar(i) => i,
                                _ => panic!("expected scalar int"),
                            };
                            match apply_un_int(op, i) {
                                Ok(res_i) => {
                                    let out = Val::Scalar(res_i);
                                    *t.0.borrow_mut() = ThunkState::Evaluated(out.clone());
                                    cur_val = Some(Ok(out));
                                }
                                Err(e) => {
                                    *t.0.borrow_mut() = ThunkState::Failed(e.clone());
                                    cur_val = Some(Err(e));
                                }
                            }
                        }
                        EvalFrame::NotWait(t, at) => {
                            let out = Val::Scalar(if truthy(at, &val) {
                                Int::zero()
                            } else {
                                Int::one()
                            });
                            *t.0.borrow_mut() = ThunkState::Evaluated(out.clone());
                            cur_val = Some(Ok(out));
                        }
                        EvalFrame::IfElseWait(t, at, then_b, else_b) => {
                            let branch = if truthy(at, &val) { then_b } else { else_b };
                            frames.push(EvalFrame::Memoize(t));
                            cur_thunk = Some(branch);
                        }
                        EvalFrame::CmpLeft(st) => {
                            let cur_b = st.cur_b;
                            frames.push(EvalFrame::CmpRight(Box::new(CmpRightState {
                                thunk: st.thunk,
                                op: st.op,
                                orig_a: st.orig_a,
                                orig_b: st.orig_b,
                                av: val,
                                pending: st.pending,
                            })));
                            cur_thunk = Some(cur_b);
                        }
                        EvalFrame::CmpRight(st) => {
                            let CmpRightState {
                                thunk,
                                op,
                                orig_a,
                                orig_b,
                                av,
                                mut pending,
                            } = *st;
                            let ord = match (av, val) {
                                (Val::Scalar(x), Val::Scalar(y)) => x.cmp(&y),
                                (Val::Nil, Val::Nil) => Ordering::Equal,
                                (Val::Nil, Val::Cons(_, _)) => Ordering::Less,
                                (Val::Cons(_, _), Val::Nil) => Ordering::Greater,
                                (Val::Cons(ah, at), Val::Cons(bh, bt)) => {
                                    pending.push((at, bt));
                                    frames.push(EvalFrame::CmpLeft(Box::new(CmpLeftState {
                                        thunk,
                                        op,
                                        orig_a,
                                        orig_b,
                                        cur_b: bh,
                                        pending,
                                    })));
                                    cur_thunk = Some(ah);
                                    continue;
                                }
                                _ => panic!("mismatched types in CmpRight"),
                            };
                            if ord == Ordering::Equal
                                && let Some((na, nb)) = pending.pop()
                            {
                                frames.push(EvalFrame::CmpLeft(Box::new(CmpLeftState {
                                    thunk,
                                    op,
                                    orig_a,
                                    orig_b,
                                    cur_b: nb,
                                    pending,
                                })));
                                cur_thunk = Some(na);
                            } else {
                                match op {
                                    CmpOp::Equal => {
                                        let out = Val::Scalar(if ord == Ordering::Equal {
                                            Int::one()
                                        } else {
                                            Int::zero()
                                        });
                                        *thunk.0.borrow_mut() = ThunkState::Evaluated(out.clone());
                                        cur_val = Some(Ok(out));
                                    }
                                    CmpOp::LessThan => {
                                        let out = Val::Scalar(if ord == Ordering::Less {
                                            Int::one()
                                        } else {
                                            Int::zero()
                                        });
                                        *thunk.0.borrow_mut() = ThunkState::Evaluated(out.clone());
                                        cur_val = Some(Ok(out));
                                    }
                                    CmpOp::Max => {
                                        let winner = if ord != Ordering::Less {
                                            orig_a
                                        } else {
                                            orig_b
                                        };
                                        frames.push(EvalFrame::Memoize(thunk));
                                        cur_thunk = Some(winner);
                                    }
                                    CmpOp::Min => {
                                        let winner = if ord != Ordering::Greater {
                                            orig_a
                                        } else {
                                            orig_b
                                        };
                                        frames.push(EvalFrame::Memoize(thunk));
                                        cur_thunk = Some(winner);
                                    }
                                }
                            }
                        }
                        EvalFrame::BinIntFirst(t, op, other) => {
                            let v1 = match val {
                                Val::Scalar(i) => i,
                                _ => panic!("expected scalar int"),
                            };
                            if let Some(short) = bin_int_short_circuit(op, &v1) {
                                let out = Val::Scalar(short);
                                *t.0.borrow_mut() = ThunkState::Evaluated(out.clone());
                                cur_val = Some(Ok(out));
                            } else {
                                frames.push(EvalFrame::BinIntSecond(t, op, v1));
                                cur_thunk = Some(other);
                            }
                        }
                        EvalFrame::BinIntSecond(t, op, v1) => {
                            let v2 = match val {
                                Val::Scalar(i) => i,
                                _ => panic!("expected scalar int"),
                            };
                            let out = Val::Scalar(apply_bin_int(op, v1, v2));
                            *t.0.borrow_mut() = ThunkState::Evaluated(out.clone());
                            cur_val = Some(Ok(out));
                        }
                        EvalFrame::TailWait(t) => match val {
                            Val::Nil => {
                                *t.0.borrow_mut() = ThunkState::Evaluated(Val::Nil);
                                cur_val = Some(Ok(Val::Nil));
                            }
                            Val::Cons(_, tail) => {
                                frames.push(EvalFrame::Memoize(t));
                                cur_thunk = Some(tail);
                            }
                            Val::Scalar(_) => panic!("expected list in TailWait"),
                        },
                        EvalFrame::HeadOrDefaultWait(t, default) => match val {
                            Val::Nil => {
                                frames.push(EvalFrame::Memoize(t));
                                cur_thunk = Some(default);
                            }
                            Val::Cons(h, _) => {
                                frames.push(EvalFrame::Memoize(t));
                                cur_thunk = Some(h);
                            }
                            Val::Scalar(_) => panic!("expected list in HeadOrDefaultWait"),
                        },
                        EvalFrame::AppendWait(t, b) => match val {
                            Val::Nil => {
                                frames.push(EvalFrame::Memoize(t));
                                cur_thunk = Some(b);
                            }
                            Val::Cons(h, tail) => {
                                let out = Val::Cons(h, Thunk::append(tail, b));
                                *t.0.borrow_mut() = ThunkState::Evaluated(out.clone());
                                cur_val = Some(Ok(out));
                            }
                            Val::Scalar(_) => panic!("expected list in AppendWait"),
                        },
                        EvalFrame::TakeWaitN(t, a) => {
                            let n = match val {
                                Val::Scalar(i) => i,
                                _ => panic!("expected scalar int in TakeWaitN"),
                            };
                            if !n.is_pos() {
                                *t.0.borrow_mut() = ThunkState::Evaluated(Val::Nil);
                                cur_val = Some(Ok(Val::Nil));
                            } else {
                                frames.push(EvalFrame::TakeWaitList(t, n));
                                cur_thunk = Some(a);
                            }
                        }
                        EvalFrame::TakeWaitList(t, n) => match val {
                            Val::Nil => {
                                *t.0.borrow_mut() = ThunkState::Evaluated(Val::Nil);
                                cur_val = Some(Ok(Val::Nil));
                            }
                            Val::Cons(h, tail) => {
                                let out = Val::Cons(h, Thunk::take_n(n.dec(), tail));
                                *t.0.borrow_mut() = ThunkState::Evaluated(out.clone());
                                cur_val = Some(Ok(out));
                            }
                            Val::Scalar(_) => panic!("expected list in TakeWaitList"),
                        },
                        EvalFrame::DropWaitN(t, a) => {
                            let n = match val {
                                Val::Scalar(i) => i,
                                _ => panic!("expected scalar int in DropWaitN"),
                            };
                            if !n.is_pos() {
                                frames.push(EvalFrame::Memoize(t));
                                cur_thunk = Some(a);
                            } else {
                                frames.push(EvalFrame::DropWaitList(t, n));
                                cur_thunk = Some(a);
                            }
                        }
                        EvalFrame::DropWaitList(t, n) => match val {
                            Val::Nil => {
                                *t.0.borrow_mut() = ThunkState::Evaluated(Val::Nil);
                                cur_val = Some(Ok(Val::Nil));
                            }
                            Val::Cons(_, tail) => {
                                let n1 = n.dec();
                                if !n1.is_pos() {
                                    frames.push(EvalFrame::Memoize(t));
                                } else {
                                    frames.push(EvalFrame::DropWaitList(t, n1));
                                }
                                cur_thunk = Some(tail);
                            }
                            Val::Scalar(_) => panic!("expected list in DropWaitList"),
                        },
                        EvalFrame::InitWaitHead(t) => match val {
                            Val::Nil => {
                                *t.0.borrow_mut() = ThunkState::Evaluated(Val::Nil);
                                cur_val = Some(Ok(Val::Nil));
                            }
                            Val::Cons(h, tail) => {
                                let tail_clone = tail.clone();
                                frames.push(EvalFrame::InitWaitTail(t, h, tail));
                                cur_thunk = Some(tail_clone);
                            }
                            Val::Scalar(_) => panic!("expected list in InitWaitHead"),
                        },
                        EvalFrame::InitWaitTail(t, h, tail) => match val {
                            Val::Nil => {
                                *t.0.borrow_mut() = ThunkState::Evaluated(Val::Nil);
                                cur_val = Some(Ok(Val::Nil));
                            }
                            Val::Cons(_, _) => {
                                let out = Val::Cons(h, Thunk::init_of(tail));
                                *t.0.borrow_mut() = ThunkState::Evaluated(out.clone());
                                cur_val = Some(Ok(out));
                            }
                            Val::Scalar(_) => panic!("expected list in InitWaitTail"),
                        },
                        EvalFrame::ReverseWait(t, acc) => match val {
                            Val::Nil => {
                                *t.0.borrow_mut() = ThunkState::Evaluated(acc.clone());
                                cur_val = Some(Ok(acc));
                            }
                            Val::Cons(h, tail) => {
                                let new_acc = Val::Cons(h, Thunk::from_val(acc));
                                frames.push(EvalFrame::ReverseWait(t, new_acc));
                                cur_thunk = Some(tail);
                            }
                            Val::Scalar(_) => panic!("expected list in ReverseWait"),
                        },
                        EvalFrame::ZipNWait(mut st) => match val {
                            Val::Nil => {
                                *st.thunk.0.borrow_mut() = ThunkState::Evaluated(Val::Nil);
                                cur_val = Some(Ok(Val::Nil));
                            }
                            Val::Cons(h, tail) => {
                                st.heads.push(h);
                                st.tails.push(tail);
                                if st.next_idx < st.args.len() {
                                    let next_arg = st.args[st.next_idx].clone();
                                    st.next_idx += 1;
                                    frames.push(EvalFrame::ZipNWait(st));
                                    cur_thunk = Some(next_arg);
                                } else {
                                    let head = if st.level == 1 {
                                        make_level0_thunk(
                                            st.heads,
                                            st.op_impl,
                                            st.ctx,
                                            st.data_payload.clone(),
                                            st.input_thunk.clone(),
                                        )
                                    } else {
                                        Thunk::zipn(
                                            st.level - 1,
                                            st.heads,
                                            st.op_impl,
                                            st.ctx,
                                            st.data_payload.clone(),
                                            st.input_thunk.clone(),
                                        )
                                    };
                                    let tail = Thunk::zipn(
                                        st.level,
                                        st.tails,
                                        st.op_impl,
                                        st.ctx,
                                        st.data_payload,
                                        st.input_thunk,
                                    );
                                    let out = Val::Cons(head, tail);
                                    *st.thunk.0.borrow_mut() = ThunkState::Evaluated(out.clone());
                                    cur_val = Some(Ok(out));
                                }
                            }
                            Val::Scalar(_) => panic!("zipn expected list at level {}", st.level),
                        },
                    },
                }
            } else {
                unreachable!()
            }
        }
    }

    #[inline]
    pub fn force_int(&self) -> Result<Int, IogiiError> {
        match self.force()? {
            Val::Scalar(i) => Ok(i),
            _ => panic!("expected scalar int"),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> Result<bool, IogiiError> {
        Ok(matches!(self.force()?, Val::Nil))
    }

    pub fn clear(&self) {
        *self.0.borrow_mut() = ThunkState::Evaluated(Val::Nil);
    }
}

impl Drop for Thunk {
    fn drop(&mut self) {
        if Rc::strong_count(&self.0) != 1 {
            return;
        }
        let mut stack: Vec<ThunkState> = Vec::new();
        if let Ok(mut b) = self.0.try_borrow_mut() {
            let state = std::mem::replace(&mut *b, ThunkState::Evaluating);
            stack.push(state);
        }
        while let Some(state) = stack.pop() {
            let mut enqueue = |t: Thunk| {
                if Rc::strong_count(&t.0) == 1
                    && let Ok(mut b) = t.0.try_borrow_mut()
                {
                    let inner = std::mem::replace(&mut *b, ThunkState::Evaluating);
                    stack.push(inner);
                }
            };
            match state {
                ThunkState::Evaluated(Val::Cons(h, t)) => {
                    enqueue(h);
                    enqueue(t);
                }
                ThunkState::Unevaluated(ThunkKind::BinInt(_, a, b))
                | ThunkState::Unevaluated(ThunkKind::Cmp(_, a, b))
                | ThunkState::Unevaluated(ThunkKind::HeadOrDefault(a, b))
                | ThunkState::Unevaluated(ThunkKind::Append(a, b))
                | ThunkState::Unevaluated(ThunkKind::Take(a, b))
                | ThunkState::Unevaluated(ThunkKind::Drop(a, b)) => {
                    enqueue(a);
                    enqueue(b);
                }
                ThunkState::Unevaluated(ThunkKind::IfElse(cond, _, a, b)) => {
                    enqueue(cond);
                    enqueue(a);
                    enqueue(b);
                }
                ThunkState::Unevaluated(ThunkKind::UnInt(_, a))
                | ThunkState::Unevaluated(ThunkKind::Not(a, _))
                | ThunkState::Unevaluated(ThunkKind::Tail(a))
                | ThunkState::Unevaluated(ThunkKind::TakeN(_, a))
                | ThunkState::Unevaluated(ThunkKind::DropN(_, a))
                | ThunkState::Unevaluated(ThunkKind::Init(a))
                | ThunkState::Unevaluated(ThunkKind::Reverse(a)) => {
                    enqueue(a);
                }
                ThunkState::Unevaluated(ThunkKind::ZipN(data)) => {
                    for a in data.args {
                        enqueue(a);
                    }
                    if let Some(inp) = data.input_thunk {
                        enqueue(inp);
                    }
                }
                ThunkState::Evaluated(Val::Scalar(_))
                | ThunkState::Evaluated(Val::Nil)
                | ThunkState::Unevaluated(ThunkKind::Custom(_))
                | ThunkState::Evaluating
                | ThunkState::Failed(_) => {}
            }
        }
    }
}

/// Keeps all IR graph thunks and breaks cycles on drop.
pub struct RuntimeGraph {
    pub thunks: Vec<Thunk>,
}

impl Drop for RuntimeGraph {
    fn drop(&mut self) {
        for t in &self.thunks {
            t.clear();
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct OpCtx {
    rank: usize,
    at: Option<BaseType>,
    bt: Option<BaseType>,
    encoding: EncodingMode,
}

pub fn data_literal_to_val(lit: &DataLiteral) -> Val {
    match lit {
        DataLiteral::Scalar(i) => Val::Scalar(i.clone()),
        DataLiteral::List(items) => slice_to_lazy_val(items),
    }
}

fn slice_to_lazy_val(items: &[DataLiteral]) -> Val {
    if items.is_empty() {
        return Val::Nil;
    }
    let vec: Rc<Vec<DataLiteral>> = Rc::new(items.to_vec());
    vec_data_to_lazy_val(vec, 0)
}

fn vec_data_to_lazy_val(items: Rc<Vec<DataLiteral>>, idx: usize) -> Val {
    if idx >= items.len() {
        return Val::Nil;
    }
    let head_lit = items[idx].clone();
    let head = Thunk::new(move || Ok(ThunkStep::Value(data_literal_to_val(&head_lit))));
    let tail = Thunk::new(move || Ok(ThunkStep::Value(vec_data_to_lazy_val(items, idx + 1))));
    Val::Cons(head, tail)
}

fn codes_to_lazy_step(codes: Rc<Vec<i64>>, idx: usize, rhs: Thunk) -> Result<ThunkStep, IogiiError> {
    if idx >= codes.len() {
        return Ok(ThunkStep::Delegate(rhs));
    }
    let h = Thunk::int(codes[idx]);
    let t = Thunk::new(move || codes_to_lazy_step(codes, idx + 1, rhs));
    Ok(ThunkStep::Value(Val::Cons(h, t)))
}

pub fn bytes_to_lazy_thunk(bytes: &[u8], encoding: EncodingMode) -> Thunk {
    let codes = Rc::new(encoding.bytes_to_codepoints(bytes));
    Thunk::new(move || codes_to_lazy_step(codes, 0, Thunk::nil()))
}

struct StreamReader {
    reader: Box<dyn Read>,
    pending: VecDeque<u8>,
}

impl StreamReader {
    fn next_byte(&mut self) -> Result<Option<u8>, IogiiError> {
        if let Some(b) = self.pending.pop_front() {
            return Ok(Some(b));
        }
        let mut buf = [0u8; 1];
        let n = self
            .reader
            .read(&mut buf)
            .map_err(|e| IogiiError::new(format!("io error: {}", e), None))?;
        if n == 0 {
            Ok(None)
        } else {
            Ok(Some(buf[0]))
        }
    }

    fn push_front_slice(&mut self, bytes: &[u8]) {
        for &b in bytes.iter().rev() {
            self.pending.push_front(b);
        }
    }
}

pub fn reader_to_lazy_thunk(
    reader: Rc<RefCell<Box<dyn Read>>>,
    encoding: EncodingMode,
) -> Thunk {
    // Wrap in StreamReader with lookahead buffer for clean UTF-8 decoding on invalid bytes
    let dummy: Box<dyn Read> = Box::new(std::io::empty());
    let inner = std::mem::replace(&mut *reader.borrow_mut(), dummy);
    let sr = Rc::new(RefCell::new(StreamReader {
        reader: inner,
        pending: VecDeque::new(),
    }));
    stream_reader_to_lazy_thunk(sr, encoding)
}

fn stream_reader_to_lazy_thunk(
    sr: Rc<RefCell<StreamReader>>,
    encoding: EncodingMode,
) -> Thunk {
    Thunk::new(move || read_next_char(sr, encoding))
}

fn read_next_char(
    sr: Rc<RefCell<StreamReader>>,
    encoding: EncodingMode,
) -> Result<ThunkStep, IogiiError> {
    let Some(first) = sr.borrow_mut().next_byte()? else {
        return Ok(ThunkStep::Value(Val::Nil));
    };
    let code: i64 = match encoding {
        EncodingMode::Bytes => first as i64,
        EncodingMode::Utf8 => {
            if first < 0x80 {
                first as i64
            } else {
                let needed = if (first & 0xE0) == 0xC0 {
                    2
                } else if (first & 0xF0) == 0xE0 {
                    3
                } else if (first & 0xF8) == 0xF0 {
                    4
                } else {
                    1
                };
                if needed == 1 {
                    first as i64
                } else {
                    let mut utf8_buf = [0u8; 4];
                    utf8_buf[0] = first;
                    let mut got = 1;
                    let mut valid_cont = true;
                    while got < needed {
                        match sr.borrow_mut().next_byte()? {
                            None => {
                                valid_cont = false;
                                break;
                            }
                            Some(b) => {
                                utf8_buf[got] = b;
                                got += 1;
                                if (b & 0xC0) != 0x80 {
                                    valid_cont = false;
                                    break;
                                }
                            }
                        }
                    }
                    if valid_cont
                        && let Ok(s) = std::str::from_utf8(&utf8_buf[..got])
                        && let Some(c) = s.chars().next()
                    {
                        c as i64
                    } else {
                        sr.borrow_mut().push_front_slice(&utf8_buf[1..got]);
                        first as i64
                    }
                }
            }
        }
    };
    let tail = stream_reader_to_lazy_thunk(sr, encoding);
    Ok(ThunkStep::Value(Val::Cons(Thunk::int(code), tail)))
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum EagerVal {
    Scalar(Int),
    List(Vec<EagerVal>),
}

fn to_eager_rec(t: &Thunk) -> Result<EagerVal, IogiiError> {
    match t.force()? {
        Val::Scalar(i) => Ok(EagerVal::Scalar(i)),
        Val::Nil => Ok(EagerVal::List(Vec::new())),
        Val::Cons(mut h, mut tail) => {
            let mut out = Vec::new();
            loop {
                out.push(to_eager_rec(&h)?);
                match tail.force()? {
                    Val::Nil => break,
                    Val::Cons(nh, nt) => {
                        h = nh;
                        tail = nt;
                    }
                    Val::Scalar(_) => unreachable!(),
                }
            }
            Ok(EagerVal::List(out))
        }
    }
}

fn eager_to_lazy_val(ev: EagerVal) -> Val {
    match ev {
        EagerVal::Scalar(i) => Val::Scalar(i),
        EagerVal::List(items) => {
            let rc = Rc::new(items);
            eager_vec_to_lazy_val(rc, 0)
        }
    }
}

fn eager_vec_to_lazy_val(items: Rc<Vec<EagerVal>>, idx: usize) -> Val {
    if idx >= items.len() {
        return Val::Nil;
    }
    let item = items[idx].clone();
    let h = Thunk::new(move || Ok(ThunkStep::Value(eager_to_lazy_val(item))));
    let t = Thunk::new(move || Ok(ThunkStep::Value(eager_vec_to_lazy_val(items, idx + 1))));
    Val::Cons(h, t)
}

fn zero_val(rank: usize, ty: Option<BaseType>) -> Val {
    if rank > 0 {
        return Val::Nil;
    }
    match ty {
        Some(BaseType::Char) => Val::Scalar(Int::from_i64(32)),
        _ => Val::Scalar(Int::zero()),
    }
}

fn is_false_char(v: &Int) -> bool {
    matches!(v.to_i64(), Some(0 | 9 | 10 | 11 | 12 | 13 | 32))
}

fn truthy(ty: Option<BaseType>, val: &Val) -> bool {
    match val {
        Val::Nil => false,
        Val::Cons(_, _) => true,
        Val::Scalar(i) => match ty {
            Some(BaseType::Int) => !i.is_zero(),
            Some(BaseType::Char) => !is_false_char(i),
            _ => !i.is_zero(),
        },
    }
}

fn spaceship(a: &Thunk, b: &Thunk) -> Result<Ordering, IogiiError> {
    let mut av = a.force()?;
    let mut bv = b.force()?;
    loop {
        match (av, bv) {
            (Val::Scalar(x), Val::Scalar(y)) => return Ok(x.cmp(&y)),
            (Val::Nil, Val::Nil) => return Ok(Ordering::Equal),
            (Val::Nil, Val::Cons(_, _)) => return Ok(Ordering::Less),
            (Val::Cons(_, _), Val::Nil) => return Ok(Ordering::Greater),
            (Val::Cons(ah, at), Val::Cons(bh, bt)) => {
                let ord = spaceship(&ah, &bh)?;
                if ord != Ordering::Equal {
                    return Ok(ord);
                }
                av = at.force()?;
                bv = bt.force()?;
            }
            _ => panic!("mismatched types in spaceship"),
        }
    }
}

fn repeat_val(a: Thunk) -> Val {
    let a2 = a.clone();
    Val::Cons(a, Thunk::new(move || Ok(ThunkStep::Value(repeat_val(a2)))))
}

fn append_step(a: Thunk, b: Thunk) -> Result<ThunkStep, IogiiError> {
    Ok(ThunkStep::Delegate(Thunk::append(a, b)))
}

fn concat_step(mut a: Thunk) -> Result<ThunkStep, IogiiError> {
    loop {
        match a.force()? {
            Val::Nil => return Ok(ThunkStep::Value(Val::Nil)),
            Val::Cons(h, t) => match h.force()? {
                Val::Nil => a = t,
                Val::Cons(hh, ht) => {
                    return Ok(ThunkStep::Value(Val::Cons(
                        hh,
                        Thunk::new(move || append_then_concat(ht, t)),
                    )));
                }
                Val::Scalar(_) => unreachable!(),
            },
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn append_then_concat(cur: Thunk, rest: Thunk) -> Result<ThunkStep, IogiiError> {
    match cur.force()? {
        Val::Nil => concat_step(rest),
        Val::Cons(h, t) => Ok(ThunkStep::Value(Val::Cons(
            h,
            Thunk::new(move || append_then_concat(t, rest)),
        ))),
        Val::Scalar(_) => unreachable!(),
    }
}

fn join_step(a: Thunk, b: Thunk) -> Result<ThunkStep, IogiiError> {
    match a.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
        Val::Cons(ah, at) => {
            let after = Thunk::new(move || {
                if b.is_empty()? || at.is_empty()? {
                    return Ok(ThunkStep::Value(Val::Nil));
                }
                match b.force()? {
                    Val::Cons(bh, bt) => {
                        let tail = Thunk::new(move || join_step(at, bt));
                        append_step(bh, tail)
                    }
                    _ => unreachable!(),
                }
            });
            append_step(ah, after)
        }
        Val::Scalar(_) => unreachable!(),
    }
}

fn take_step(n: Int, a: Thunk) -> Result<ThunkStep, IogiiError> {
    Ok(ThunkStep::Delegate(Thunk::take_n(n, a)))
}

fn drop_step(n: Int, a: Thunk) -> Result<ThunkStep, IogiiError> {
    Ok(ThunkStep::Delegate(Thunk::drop_n(n, a)))
}

fn list_len(mut a: Thunk) -> Result<Int, IogiiError> {
    let mut n: usize = 0;
    loop {
        match a.force()? {
            Val::Nil => return Ok(Int::from_usize(n)),
            Val::Cons(_, t) => {
                n += 1;
                a = t;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn reverse_val(mut a: Thunk) -> Result<Val, IogiiError> {
    let mut acc = Val::Nil;
    loop {
        match a.force()? {
            Val::Nil => return Ok(acc),
            Val::Cons(h, t) => {
                acc = Val::Cons(h, Thunk::from_val(acc));
                a = t;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn pad_val(a: Thunk, b: Thunk) -> Val {
    let head = Thunk::head_or_default(a.clone(), b.clone());
    let tail_a = Thunk::tail_of(a);
    let tail = Thunk::new(move || Ok(ThunkStep::Value(pad_val(tail_a, b))));
    Val::Cons(head, tail)
}

fn range_step(cur: Int, end: Int) -> Result<ThunkStep, IogiiError> {
    if cur >= end {
        return Ok(ThunkStep::Value(Val::Nil));
    }
    let next = cur.inc();
    Ok(ThunkStep::Value(Val::Cons(
        Thunk::scalar(cur),
        Thunk::new(move || range_step(next, end)),
    )))
}

fn range_from_step(cur: Int) -> Result<ThunkStep, IogiiError> {
    let next = cur.inc();
    Ok(ThunkStep::Value(Val::Cons(
        Thunk::scalar(cur),
        Thunk::new(move || range_from_step(next)),
    )))
}

fn filter_step(mut a: Thunk, mut b: Thunk, bt: Option<BaseType>) -> Result<ThunkStep, IogiiError> {
    loop {
        let Val::Cons(ah, at) = a.force()? else {
            return Ok(ThunkStep::Value(Val::Nil));
        };
        let Val::Cons(bh, bt_tail) = b.force()? else {
            return Ok(ThunkStep::Value(Val::Nil));
        };
        if truthy(bt, &bh.force()?) {
            return Ok(ThunkStep::Value(Val::Cons(
                ah,
                Thunk::new(move || filter_step(at, bt_tail, bt)),
            )));
        }
        a = at;
        b = bt_tail;
    }
}

fn take_while_step(a: Thunk, b: Thunk, bt: Option<BaseType>) -> Result<ThunkStep, IogiiError> {
    let Val::Cons(ah, at) = a.force()? else {
        return Ok(ThunkStep::Value(Val::Nil));
    };
    let Val::Cons(bh, bt_tail) = b.force()? else {
        return Ok(ThunkStep::Value(Val::Nil));
    };
    if truthy(bt, &bh.force()?) {
        Ok(ThunkStep::Value(Val::Cons(
            ah,
            Thunk::new(move || take_while_step(at, bt_tail, bt)),
        )))
    } else {
        Ok(ThunkStep::Value(Val::Nil))
    }
}

fn drop_until_step(
    mut a: Thunk,
    mut b: Thunk,
    bt: Option<BaseType>,
) -> Result<ThunkStep, IogiiError> {
    loop {
        match a.force()? {
            Val::Nil => return Ok(ThunkStep::Value(Val::Nil)),
            Val::Cons(ah, at) => match b.force()? {
                Val::Nil => return Ok(ThunkStep::Value(Val::Nil)),
                Val::Cons(bh, bt_tail) => {
                    if truthy(bt, &bh.force()?) {
                        return Ok(ThunkStep::Value(Val::Cons(ah, at)));
                    }
                    a = at;
                    b = bt_tail;
                }
                Val::Scalar(_) => unreachable!(),
            },
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn words_step(mut a: Thunk, at: Option<BaseType>) -> Result<ThunkStep, IogiiError> {
    loop {
        match a.force()? {
            Val::Nil => return Ok(ThunkStep::Value(Val::Nil)),
            Val::Cons(ah, at_tail) => {
                if truthy(at, &ah.force()?) {
                    let cur = Thunk::from_val(Val::Cons(ah, at_tail));
                    let cur_for_head = cur.clone();
                    let word = Thunk::new(move || take_while_truthy(cur_for_head, at));
                    let rest = Thunk::new(move || {
                        let mut p = cur;
                        loop {
                            match p.force()? {
                                Val::Nil => return Ok(ThunkStep::Value(Val::Nil)),
                                Val::Cons(h, t) => {
                                    if !truthy(at, &h.force()?) {
                                        return words_step(t, at);
                                    }
                                    p = t;
                                }
                                Val::Scalar(_) => unreachable!(),
                            }
                        }
                    });
                    return Ok(ThunkStep::Value(Val::Cons(word, rest)));
                }
                a = at_tail;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn take_while_truthy(a: Thunk, at: Option<BaseType>) -> Result<ThunkStep, IogiiError> {
    match a.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
        Val::Cons(h, t) => {
            if truthy(at, &h.force()?) {
                Ok(ThunkStep::Value(Val::Cons(
                    h,
                    Thunk::new(move || take_while_truthy(t, at)),
                )))
            } else {
                Ok(ThunkStep::Value(Val::Nil))
            }
        }
        Val::Scalar(_) => unreachable!(),
    }
}

fn chunk_while_step(a: Thunk, b: Thunk, btype: Option<BaseType>) -> Result<ThunkStep, IogiiError> {
    match a.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Cons(Thunk::nil(), Thunk::nil()))),
        Val::Cons(ah, at) => {
            let at1 = at.clone();
            let b1 = b.clone();
            let chunk_tail = Thunk::new(move || chunk_continue(at1, b1, btype));
            let chunk = Thunk::from_val(Val::Cons(ah, chunk_tail));

            let rest = Thunk::new(move || {
                let mut cur_a = at;
                let mut cur_b = b;
                loop {
                    match cur_b.force()? {
                        Val::Nil => return Ok(ThunkStep::Value(Val::Nil)),
                        Val::Cons(bh, bt) => {
                            if !truthy(btype, &bh.force()?) {
                                return chunk_while_step(cur_a, bt, btype);
                            }
                            match cur_a.force()? {
                                Val::Nil => return Ok(ThunkStep::Value(Val::Nil)),
                                Val::Cons(_, next_a) => {
                                    cur_a = next_a;
                                    cur_b = bt;
                                }
                                Val::Scalar(_) => unreachable!(),
                            }
                        }
                        Val::Scalar(_) => unreachable!(),
                    }
                }
            });

            Ok(ThunkStep::Value(Val::Cons(chunk, rest)))
        }
        Val::Scalar(_) => unreachable!(),
    }
}

fn chunk_continue(a: Thunk, b: Thunk, btype: Option<BaseType>) -> Result<ThunkStep, IogiiError> {
    match b.force()? {
        Val::Nil => Ok(ThunkStep::Delegate(a)),
        Val::Cons(bh, bt) => {
            if !truthy(btype, &bh.force()?) {
                return Ok(ThunkStep::Value(Val::Nil));
            }
            match a.force()? {
                Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
                Val::Cons(ah, at) => Ok(ThunkStep::Value(Val::Cons(
                    ah,
                    Thunk::new(move || chunk_continue(at, bt, btype)),
                ))),
                Val::Scalar(_) => unreachable!(),
            }
        }
        Val::Scalar(_) => unreachable!(),
    }
}

fn starts_with(mut a: Thunk, mut b: Thunk) -> Result<Option<Thunk>, IogiiError> {
    loop {
        match b.force()? {
            Val::Nil => return Ok(Some(a)),
            Val::Cons(bh, bt) => match a.force()? {
                Val::Nil => return Ok(None),
                Val::Cons(ah, at) => {
                    if spaceship(&ah, &bh)? != Ordering::Equal {
                        return Ok(None);
                    }
                    a = at;
                    b = bt;
                }
                Val::Scalar(_) => unreachable!(),
            },
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn cut_step(a: Thunk, b: Thunk) -> Result<ThunkStep, IogiiError> {
    if a.is_empty()? || b.is_empty()? {
        return Ok(ThunkStep::Value(Val::Cons(a, Thunk::nil())));
    }
    let Val::Cons(b0, bt) = b.force()? else {
        unreachable!()
    };
    if let Some(rem) = starts_with(a.clone(), b0.clone())? {
        return Ok(ThunkStep::Value(Val::Cons(
            Thunk::nil(),
            Thunk::new(move || cut_step(rem, bt)),
        )));
    }
    let Val::Cons(ah, at) = a.force()? else {
        unreachable!()
    };
    let at1 = at.clone();
    let b0_1 = b0.clone();
    let chunk = Thunk::from_val(Val::Cons(
        ah,
        Thunk::new(move || cut_chunk_tail(at1, b0_1)),
    ));
    let rest = Thunk::new(move || {
        let mut cur = at;
        loop {
            if cur.is_empty()? {
                return Ok(ThunkStep::Value(Val::Nil));
            }
            if let Some(rem) = starts_with(cur.clone(), b0.clone())? {
                return cut_step(rem, bt);
            }
            match cur.force()? {
                Val::Cons(_, nt) => cur = nt,
                _ => unreachable!(),
            }
        }
    });
    Ok(ThunkStep::Value(Val::Cons(chunk, rest)))
}

fn cut_chunk_tail(a: Thunk, delim: Thunk) -> Result<ThunkStep, IogiiError> {
    if a.is_empty()? || starts_with(a.clone(), delim.clone())?.is_some() {
        return Ok(ThunkStep::Value(Val::Nil));
    }
    match a.force()? {
        Val::Cons(ah, at) => Ok(ThunkStep::Value(Val::Cons(
            ah,
            Thunk::new(move || cut_chunk_tail(at, delim)),
        ))),
        _ => unreachable!(),
    }
}

fn find_any_prefix(a: &Thunk, mut needles: Thunk) -> Result<Option<(Thunk, Thunk)>, IogiiError> {
    loop {
        match needles.force()? {
            Val::Nil => return Ok(None),
            Val::Cons(nh, nt) => {
                if let Some(rem) = starts_with(a.clone(), nh.clone())? {
                    return Ok(Some((nh, rem)));
                }
                needles = nt;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn cut_any_step(a: Thunk, b: Thunk) -> Result<ThunkStep, IogiiError> {
    if a.is_empty()? || b.is_empty()? {
        return Ok(ThunkStep::Value(Val::Cons(a, Thunk::nil())));
    }
    let Val::Cons(b0, bt) = b.force()? else {
        unreachable!()
    };
    if let Some((_, rem)) = find_any_prefix(&a, b0.clone())? {
        return Ok(ThunkStep::Value(Val::Cons(
            Thunk::nil(),
            Thunk::new(move || cut_any_step(rem, bt)),
        )));
    }
    let Val::Cons(ah, at) = a.force()? else {
        unreachable!()
    };
    let at1 = at.clone();
    let b0_1 = b0.clone();
    let chunk = Thunk::from_val(Val::Cons(
        ah,
        Thunk::new(move || cut_any_chunk_tail(at1, b0_1)),
    ));
    let rest = Thunk::new(move || {
        let mut cur = at;
        loop {
            if cur.is_empty()? {
                return Ok(ThunkStep::Value(Val::Nil));
            }
            if let Some((_, rem)) = find_any_prefix(&cur, b0.clone())? {
                return cut_any_step(rem, bt);
            }
            match cur.force()? {
                Val::Cons(_, nt) => cur = nt,
                _ => unreachable!(),
            }
        }
    });
    Ok(ThunkStep::Value(Val::Cons(chunk, rest)))
}

fn cut_any_chunk_tail(a: Thunk, needles: Thunk) -> Result<ThunkStep, IogiiError> {
    if a.is_empty()? || find_any_prefix(&a, needles.clone())?.is_some() {
        return Ok(ThunkStep::Value(Val::Nil));
    }
    match a.force()? {
        Val::Cons(ah, at) => Ok(ThunkStep::Value(Val::Cons(
            ah,
            Thunk::new(move || cut_any_chunk_tail(at, needles)),
        ))),
        _ => unreachable!(),
    }
}

fn scan_any_step(mut a: Thunk, b: Thunk) -> Result<ThunkStep, IogiiError> {
    loop {
        if a.is_empty()? || b.is_empty()? {
            return Ok(ThunkStep::Value(Val::Nil));
        }
        let Val::Cons(b0, bt) = b.force()? else {
            unreachable!()
        };
        if let Some((matched, rem)) = find_any_prefix(&a, b0)? {
            return Ok(ThunkStep::Value(Val::Cons(
                matched,
                Thunk::new(move || scan_any_step(rem, bt)),
            )));
        }
        match a.force()? {
            Val::Cons(_, at) => a = at,
            _ => unreachable!(),
        }
    }
}

fn substr_ind(mut a: Thunk, b: &Thunk) -> Result<Int, IogiiError> {
    let mut i: usize = 0;
    loop {
        if a.is_empty()? || starts_with(a.clone(), b.clone())?.is_some() {
            return Ok(Int::from_usize(i));
        }
        i += 1;
        match a.force()? {
            Val::Cons(_, at) => a = at,
            _ => unreachable!(),
        }
    }
}

fn any_substr_ind(mut a: Thunk, b: &Thunk) -> Result<(Int, Thunk), IogiiError> {
    let mut i: usize = 0;
    loop {
        if a.is_empty()? {
            return Ok((Int::from_usize(i), Thunk::nil()));
        }
        if let Some((matched, _)) = find_any_prefix(&a, b.clone())? {
            return Ok((Int::from_usize(i), matched));
        }
        i += 1;
        match a.force()? {
            Val::Cons(_, at) => a = at,
            _ => unreachable!(),
        }
    }
}

fn is_digit(i: &Int) -> bool {
    matches!(i.to_i64(), Some(48..=57))
}

fn read_num(mut s: Thunk) -> Result<(Int, bool, Thunk), IogiiError> {
    let mut multiplier: i64 = 1;
    loop {
        match s.force()? {
            Val::Nil => return Ok((Int::zero(), false, s)),
            Val::Cons(h, t) => {
                let c = h.force_int()?;
                if is_digit(&c) {
                    s = Thunk::from_val(Val::Cons(Thunk::scalar(c), t));
                    break;
                }
                if c.to_i64() == Some(b'-' as i64) {
                    multiplier = -multiplier;
                } else {
                    multiplier = 1;
                }
                s = t;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }

    let mut digits = String::new();
    let mut found = false;
    loop {
        match s.force()? {
            Val::Nil => break,
            Val::Cons(h, t) => {
                let c = h.force_int()?;
                if !is_digit(&c) {
                    s = Thunk::from_val(Val::Cons(Thunk::scalar(c), t));
                    break;
                }
                found = true;
                digits.push(c.to_i64().unwrap() as u8 as char);
                s = t;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }

    let mut val = if found {
        Int::from_decimal_str(&digits).unwrap()
    } else {
        Int::zero()
    };
    if multiplier < 0 {
        val = val.neg();
    }
    Ok((val, found, s))
}

fn split_non_digits_step(s: Thunk) -> Result<ThunkStep, IogiiError> {
    if s.is_empty()? {
        return Ok(ThunkStep::Value(Val::Nil));
    }
    let (v, found, s2) = read_num(s)?;
    if !found {
        return Ok(ThunkStep::Value(Val::Nil));
    }
    Ok(ThunkStep::Value(Val::Cons(
        Thunk::scalar(v),
        Thunk::new(move || split_non_digits_step(s2)),
    )))
}

pub fn lines_step(s: Thunk) -> Result<ThunkStep, IogiiError> {
    match s.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
        Val::Cons(h, t) => {
            if h.force_int()?.to_i64() == Some(10) {
                return Ok(ThunkStep::Value(Val::Cons(
                    Thunk::nil(),
                    Thunk::new(move || lines_step(t)),
                )));
            }
            let t1 = t.clone();
            let line = Thunk::from_val(Val::Cons(
                h,
                Thunk::new(move || take_until_newline(t1)),
            ));
            let rest = Thunk::new(move || {
                let mut cur = t;
                loop {
                    match cur.force()? {
                        Val::Nil => return Ok(ThunkStep::Value(Val::Nil)),
                        Val::Cons(ch, nt) => {
                            if ch.force_int()?.to_i64() == Some(10) {
                                return lines_step(nt);
                            }
                            cur = nt;
                        }
                        Val::Scalar(_) => unreachable!(),
                    }
                }
            });
            Ok(ThunkStep::Value(Val::Cons(line, rest)))
        }
        Val::Scalar(_) => unreachable!(),
    }
}

fn take_until_newline(s: Thunk) -> Result<ThunkStep, IogiiError> {
    match s.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
        Val::Cons(h, t) => {
            if h.force_int()?.to_i64() == Some(10) {
                Ok(ThunkStep::Value(Val::Nil))
            } else {
                Ok(ThunkStep::Value(Val::Cons(
                    h,
                    Thunk::new(move || take_until_newline(t)),
                )))
            }
        }
        Val::Scalar(_) => unreachable!(),
    }
}

fn indices_step(mut a: Thunk, b: Thunk, mut idx: usize) -> Result<ThunkStep, IogiiError> {
    loop {
        match a.force()? {
            Val::Nil => return Ok(ThunkStep::Value(Val::Nil)),
            Val::Cons(ah, at) => {
                if spaceship(&ah, &b)? == Ordering::Equal {
                    let next_idx = idx + 1;
                    return Ok(ThunkStep::Value(Val::Cons(
                        Thunk::scalar(Int::from_usize(idx)),
                        Thunk::new(move || indices_step(at, b, next_idx)),
                    )));
                }
                idx += 1;
                a = at;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn merge_sort_pairs(
    mut pairs: Vec<(Thunk, Thunk)>,
) -> Result<Vec<(Thunk, Thunk)>, IogiiError> {
    let n = pairs.len();
    if n <= 1 {
        return Ok(pairs);
    }
    let mid = n / 2;
    let right = pairs.split_off(mid);
    let left = merge_sort_pairs(pairs)?;
    let right = merge_sort_pairs(right)?;

    let mut out = Vec::with_capacity(n);
    let mut li = left.into_iter().peekable();
    let mut ri = right.into_iter().peekable();
    while let (Some(l), Some(r)) = (li.peek(), ri.peek()) {
        if spaceship(&l.1, &r.1)? != Ordering::Greater {
            out.push(li.next().unwrap());
        } else {
            out.push(ri.next().unwrap());
        }
    }
    out.extend(li);
    out.extend(ri);
    Ok(out)
}

fn pairs_to_lazy_val(pairs: Rc<Vec<Thunk>>, idx: usize) -> Val {
    if idx >= pairs.len() {
        return Val::Nil;
    }
    let h = pairs[idx].clone();
    let t = Thunk::new(move || Ok(ThunkStep::Value(pairs_to_lazy_val(pairs, idx + 1))));
    Val::Cons(h, t)
}

fn sort_by_step(mut a: Thunk, mut b: Thunk) -> Result<ThunkStep, IogiiError> {
    let mut pairs = Vec::new();
    loop {
        let Val::Cons(ah, at) = a.force()? else {
            break;
        };
        let Val::Cons(bh, bt) = b.force()? else {
            break;
        };
        pairs.push((ah, bh));
        a = at;
        b = bt;
    }
    let sorted = merge_sort_pairs(pairs)?;
    let heads: Rc<Vec<Thunk>> = Rc::new(sorted.into_iter().map(|(h, _)| h).collect());
    Ok(ThunkStep::Value(pairs_to_lazy_val(heads, 0)))
}

fn occurrence_count_step(
    a: Thunk,
    counts: Rc<RefCell<HashMap<EagerVal, i64>>>,
) -> Result<ThunkStep, IogiiError> {
    match a.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
        Val::Cons(ah, at) => {
            let key = to_eager_rec(&ah)?;
            let c = {
                let mut map = counts.borrow_mut();
                let entry = map.entry(key).or_insert(-1);
                *entry += 1;
                *entry
            };
            Ok(ThunkStep::Value(Val::Cons(
                Thunk::int(c),
                Thunk::new(move || occurrence_count_step(at, counts)),
            )))
        }
        Val::Scalar(_) => unreachable!(),
    }
}

fn set_diff_step(a: Thunk, b: Thunk) -> Result<ThunkStep, IogiiError> {
    let mut counts: HashMap<EagerVal, usize> = HashMap::new();
    let mut cur_b = b;
    loop {
        match cur_b.force()? {
            Val::Nil => break,
            Val::Cons(bh, bt) => {
                let key = to_eager_rec(&bh)?;
                *counts.entry(key).or_insert(0) += 1;
                cur_b = bt;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
    diff_helper_step(a, Rc::new(RefCell::new(counts)))
}

fn diff_helper_step(
    mut a: Thunk,
    counts: Rc<RefCell<HashMap<EagerVal, usize>>>,
) -> Result<ThunkStep, IogiiError> {
    loop {
        match a.force()? {
            Val::Nil => return Ok(ThunkStep::Value(Val::Nil)),
            Val::Cons(ah, at) => {
                let key = to_eager_rec(&ah)?;
                let removed = {
                    let mut map = counts.borrow_mut();
                    if let Some(c) = map.get_mut(&key)
                        && *c > 0
                    {
                        *c -= 1;
                        true
                    } else {
                        false
                    }
                };
                if removed {
                    a = at;
                } else {
                    return Ok(ThunkStep::Value(Val::Cons(
                        ah,
                        Thunk::new(move || diff_helper_step(at, counts)),
                    )));
                }
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn remove_all_step(mut a: Thunk, target: Thunk) -> Result<ThunkStep, IogiiError> {
    loop {
        match a.force()? {
            Val::Nil => return Ok(ThunkStep::Value(Val::Nil)),
            Val::Cons(ah, at) => {
                if spaceship(&ah, &target)? == Ordering::Equal {
                    a = at;
                } else {
                    return Ok(ThunkStep::Value(Val::Cons(
                        ah,
                        Thunk::new(move || remove_all_step(at, target)),
                    )));
                }
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn reshape_step(a: Thunk, b: Thunk) -> Result<ThunkStep, IogiiError> {
    match b.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
        Val::Cons(bh, bt) => {
            let n = bh.force_int()?;
            if n.is_pos() && a.is_empty()? {
                return Ok(ThunkStep::Value(Val::Nil));
            }
            if !n.is_pos() {
                return Ok(ThunkStep::Value(Val::Cons(
                    Thunk::nil(),
                    Thunk::new(move || reshape_step(a, bt)),
                )));
            }
            let a1 = a.clone();
            let n1 = n.clone();
            let head = Thunk::new(move || take_step(n1, a1));
            let tail = Thunk::new(move || {
                let d_thunk = Thunk::new(move || drop_step(n.dec(), a));
                match d_thunk.force()? {
                    Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
                    Val::Cons(_, dt) => reshape_step(dt, bt),
                    Val::Scalar(_) => unreachable!(),
                }
            });
            Ok(ThunkStep::Value(Val::Cons(head, tail)))
        }
        Val::Scalar(_) => unreachable!(),
    }
}

fn rstrip_step(mut a: Thunk) -> Result<ThunkStep, IogiiError> {
    let mut empty_count: usize = 0;
    loop {
        match a.force()? {
            Val::Nil => return Ok(ThunkStep::Value(Val::Nil)),
            Val::Cons(ah, at) => {
                if ah.is_empty()? {
                    empty_count += 1;
                    a = at;
                } else {
                    let rest = Thunk::new(move || rstrip_step(at));
                    let mut val = Val::Cons(ah, rest);
                    for _ in 0..empty_count {
                        val = Val::Cons(Thunk::nil(), Thunk::from_val(val));
                    }
                    return Ok(ThunkStep::Value(val));
                }
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn map_tails_row(row: Thunk) -> Result<ThunkStep, IogiiError> {
    match row.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
        Val::Cons(e, rest) => Ok(ThunkStep::Value(Val::Cons(
            Thunk::tail_of(e),
            Thunk::new(move || map_tails_row(rest)),
        ))),
        Val::Scalar(_) => unreachable!(),
    }
}

fn inf_tails_stream(cur: Thunk) -> Val {
    let next_cur = Thunk::new({
        let c = cur.clone();
        move || map_tails_row(c)
    });
    Val::Cons(
        cur,
        Thunk::new(move || Ok(ThunkStep::Value(inf_tails_stream(next_cur)))),
    )
}

fn map_heads_row(row: Thunk, at: Option<BaseType>, rank: usize) -> Result<ThunkStep, IogiiError> {
    match row.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
        Val::Cons(e, rest) => Ok(ThunkStep::Value(Val::Cons(
            Thunk::head_or_default(e, Thunk::from_val(zero_val(rank, at))),
            Thunk::new(move || map_heads_row(rest, at, rank)),
        ))),
        Val::Scalar(_) => unreachable!(),
    }
}

fn map_transpose_rows(
    stream: Thunk,
    at: Option<BaseType>,
    rank: usize,
) -> Result<ThunkStep, IogiiError> {
    match stream.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
        Val::Cons(row, rest) => {
            let stripped = Thunk::new(move || rstrip_step(row));
            let heads = Thunk::new(move || map_heads_row(stripped, at, rank));
            Ok(ThunkStep::Value(Val::Cons(
                heads,
                Thunk::new(move || map_transpose_rows(rest, at, rank)),
            )))
        }
        Val::Scalar(_) => unreachable!(),
    }
}

fn transpose_step(a: Thunk, at: Option<BaseType>, rank: usize) -> Result<ThunkStep, IogiiError> {
    let stream = Thunk::new(move || Ok(ThunkStep::Value(inf_tails_stream(a))));
    let t = Thunk::new(move || map_transpose_rows(stream, at, rank));
    take_while_step(t.clone(), t, at)
}

fn char_class_index(c: i64) -> Option<usize> {
    match c {
        48..=57 => Some(0),
        97..=122 => Some(1),
        65..=90 => Some(2),
        10 | 32 => Some(4),
        33..=126 => Some(3),
        _ => None,
    }
}

fn char_class_chars(idx: usize) -> Vec<i64> {
    match idx {
        0 => (48..=57).collect(),
        1 => (97..=122).collect(),
        2 => (65..=90).collect(),
        3 => (33..=126)
            .filter(|&c| !matches!(c, 48..=57 | 65..=90 | 97..=122))
            .collect(),
        4 => vec![10, 32],
        _ => unreachable!(),
    }
}

fn char_class_step(mut a: Thunk, mut used: [bool; 5]) -> Result<ThunkStep, IogiiError> {
    loop {
        match a.force()? {
            Val::Nil => return Ok(ThunkStep::Value(Val::Nil)),
            Val::Cons(h, t) => {
                let c = h.force_int()?;
                if let Some(ci) = c.to_i64().and_then(char_class_index)
                    && !used[ci]
                {
                    used[ci] = true;
                    let chars = Rc::new(char_class_chars(ci));
                    let rest = Thunk::new(move || char_class_step(t, used));
                    return codes_to_lazy_step(chars, 0, rest);
                }
                a = t;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn is_char_class_val(a: Thunk, mut b: Thunk) -> Result<Val, IogiiError> {
    let ac = a.force_int()?;
    let Some(ci) = ac.to_i64().and_then(char_class_index) else {
        return Ok(Val::Scalar(Int::zero()));
    };
    loop {
        match b.force()? {
            Val::Nil => return Ok(Val::Scalar(Int::zero())),
            Val::Cons(bh, bt) => {
                let bc = bh.force_int()?;
                if bc.to_i64().and_then(char_class_index) == Some(ci) {
                    return Ok(Val::Scalar(Int::one()));
                }
                b = bt;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn to_base_step(a: Int, b: Int, sign: i64) -> Result<ThunkStep, IogiiError> {
    if a.is_zero() {
        return Ok(ThunkStep::Value(Val::Nil));
    }
    let rem = a.mod_floor(&b);
    let digit = if sign < 0 { rem.neg() } else { rem };
    let digit_times_sign = if sign < 0 { digit.neg() } else { digit.clone() };
    let next_a = a.sub(&digit_times_sign).div_floor(&b);
    Ok(ThunkStep::Value(Val::Cons(
        Thunk::scalar(digit),
        Thunk::new(move || to_base_step(next_a, b, sign)),
    )))
}

fn to_base_val(a: Int, b: Int) -> Result<Val, IogiiError> {
    let sign = if a.is_pos() {
        1
    } else if a.is_neg() {
        -1
    } else {
        0
    };
    let abs_a = a.abs();
    match to_base_step(abs_a, b, sign)? {
        ThunkStep::Value(v) => Ok(v),
        ThunkStep::Delegate(t) => t.force(),
    }
}

fn from_base_val(mut a: Thunk, b: Thunk) -> Result<Val, IogiiError> {
    let mut x = Int::zero();
    loop {
        match a.force()? {
            Val::Nil => return Ok(Val::Scalar(x)),
            Val::Cons(h, t) => {
                let bv = b.force_int()?;
                let hv = h.force_int()?;
                x = x.mul(&bv).add(&hv);
                a = t;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

fn digits_val(a: Int) -> Result<Val, IogiiError> {
    let lsb = to_base_val(a, Int::from_i64(10))?;
    if matches!(lsb, Val::Nil) {
        Ok(Val::Cons(Thunk::int(0), Thunk::nil()))
    } else {
        reverse_val(Thunk::from_val(lsb))
    }
}

fn map_digits_step(a: Thunk) -> Result<ThunkStep, IogiiError> {
    match a.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
        Val::Cons(h, t) => {
            let d = Thunk::new(move || Ok(ThunkStep::Value(digits_val(h.force_int()?)?)));
            Ok(ThunkStep::Value(Val::Cons(
                d,
                Thunk::new(move || map_digits_step(t)),
            )))
        }
        Val::Scalar(_) => unreachable!(),
    }
}

fn inspectv_step(
    ty: BaseType,
    rank: usize,
    val: Thunk,
    rhs: Thunk,
) -> Result<ThunkStep, IogiiError> {
    if ty == BaseType::Char && rank == 1 {
        let body = Thunk::new(move || inspect_str_body(val, rhs));
        Ok(ThunkStep::Value(Val::Cons(Thunk::int('"' as i64), body)))
    } else if rank > 0 {
        let body = Thunk::new(move || inspect_list_body(ty, rank - 1, val, rhs, true));
        Ok(ThunkStep::Value(Val::Cons(Thunk::int('[' as i64), body)))
    } else {
        match ty {
            BaseType::Empty => {
                let _ = val.force()?;
                panic!("inspectv called on empty scalar");
            }
            BaseType::Int => {
                let s = val.force_int()?.to_string();
                let codes = Rc::new(s.chars().map(|c| c as i64).collect());
                codes_to_lazy_step(codes, 0, rhs)
            }
            BaseType::Char => {
                let s = inspect_char(&val.force_int()?);
                let codes = Rc::new(s.chars().map(|c| c as i64).collect());
                codes_to_lazy_step(codes, 0, rhs)
            }
        }
    }
}

fn inspect_str_body(val: Thunk, rhs: Thunk) -> Result<ThunkStep, IogiiError> {
    match val.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Cons(Thunk::int('"' as i64), rhs))),
        Val::Cons(h, t) => {
            let esc = escape_str_char(&h.force_int()?);
            let codes = Rc::new(esc.chars().map(|c| c as i64).collect());
            let rest = Thunk::new(move || inspect_str_body(t, rhs));
            codes_to_lazy_step(codes, 0, rest)
        }
        Val::Scalar(_) => unreachable!(),
    }
}

fn inspect_list_body(
    elem_ty: BaseType,
    elem_rank: usize,
    val: Thunk,
    rhs: Thunk,
    first: bool,
) -> Result<ThunkStep, IogiiError> {
    match val.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Cons(Thunk::int(']' as i64), rhs))),
        Val::Cons(h, t) => {
            let rest = Thunk::new(move || inspect_list_body(elem_ty, elem_rank, t, rhs, false));
            if first {
                inspectv_step(elem_ty, elem_rank, h, rest)
            } else {
                let elem = Thunk::new(move || inspectv_step(elem_ty, elem_rank, h, rest));
                Ok(ThunkStep::Value(Val::Cons(Thunk::int(',' as i64), elem)))
            }
        }
        Val::Scalar(_) => unreachable!(),
    }
}

fn map_just_step(a: Thunk) -> Result<ThunkStep, IogiiError> {
    match a.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
        Val::Cons(h, t) => Ok(ThunkStep::Value(Val::Cons(
            Thunk::from_val(Val::Cons(h, Thunk::nil())),
            Thunk::new(move || map_just_step(t)),
        ))),
        Val::Scalar(_) => unreachable!(),
    }
}

fn unlines_step(a: Thunk) -> Result<ThunkStep, IogiiError> {
    match a.force()? {
        Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
        Val::Cons(h, t) => {
            let tail = Thunk::new(move || unlines_step(t));
            let nl_tail = Thunk::from_val(Val::Cons(Thunk::int(10), tail));
            append_step(h, nl_tail)
        }
        Val::Scalar(_) => unreachable!(),
    }
}

#[inline(never)]
fn eval_sum(mut cur: Thunk) -> Result<ThunkStep, IogiiError> {
    let mut acc = Int::zero();
    loop {
        match cur.force()? {
            Val::Nil => return Ok(ThunkStep::Value(Val::Scalar(acc))),
            Val::Cons(h, t) => {
                acc = acc.add(&h.force_int()?);
                cur = t;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

#[inline(never)]
fn eval_prod(mut cur: Thunk) -> Result<ThunkStep, IogiiError> {
    let mut acc = Int::one();
    loop {
        match cur.force()? {
            Val::Nil => return Ok(ThunkStep::Value(Val::Scalar(acc))),
            Val::Cons(h, t) => {
                let v = h.force_int()?;
                if v.is_zero() {
                    return Ok(ThunkStep::Value(Val::Scalar(Int::zero())));
                }
                acc = acc.mul(&v);
                cur = t;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

#[inline(never)]
fn eval_last(mut cur: Thunk, ctx: OpCtx) -> Result<ThunkStep, IogiiError> {
    let mut prev: Option<Thunk> = None;
    loop {
        match cur.force()? {
            Val::Nil => {
                return match prev {
                    Some(p) => Ok(ThunkStep::Delegate(p)),
                    None => Ok(ThunkStep::Value(zero_val(ctx.rank, ctx.at))),
                };
            }
            Val::Cons(h, t) => {
                prev = Some(h);
                cur = t;
            }
            Val::Scalar(_) => unreachable!(),
        }
    }
}

#[inline(never)]
fn eval_strip(a: Thunk, at: Option<BaseType>) -> Result<ThunkStep, IogiiError> {
    let lstrip = Thunk::new(move || drop_until_step(a.clone(), a, at));
    let rev1 = Thunk::from_val(reverse_val(lstrip)?);
    let rstrip = Thunk::new(move || drop_until_step(rev1.clone(), rev1, at));
    Ok(ThunkStep::Value(reverse_val(rstrip)?))
}

#[inline(never)]
fn eval_right_justify(a: Thunk, b: Thunk, ctx: OpCtx) -> Result<ThunkStep, IogiiError> {
    let z = Thunk::from_val(zero_val(ctx.rank, ctx.at));
    let target_len = b.force_int()?;
    let cur_len = list_len(a.clone())?;
    let pad_count = target_len.sub(&cur_len);
    let rep = Thunk::from_val(repeat_val(z));
    let padding = Thunk::new(move || take_step(pad_count, rep));
    append_step(padding, a)
}

#[inline(never)]
fn eval_get(a: Thunk, b: Thunk, ctx: OpCtx) -> Result<ThunkStep, IogiiError> {
    let z = zero_val(ctx.rank, ctx.at);
    let n = b.force_int()?;
    if n.is_neg() {
        // Match Ruby `ops.rb`: `drop(b.value, a)` forces the outer spine of `a` before returning `z`.
        let _ = a.force()?;
        return Ok(ThunkStep::Value(z));
    }
    let dropped = Thunk::drop_n(n, a);
    match dropped.force()? {
        Val::Nil => Ok(ThunkStep::Value(z)),
        Val::Cons(h, _) => Ok(ThunkStep::Delegate(h)),
        Val::Scalar(_) => unreachable!(),
    }
}

#[inline(never)]
fn eval_op(
    op_impl: OpImpl,
    ctx: OpCtx,
    args: &[Thunk],
    data_payload: Option<&DataPayload>,
    input_thunk: Option<&Thunk>,
) -> Result<ThunkStep, IogiiError> {
    use OpImpl::*;

    if let Some(bin) = as_bin_int_op(op_impl) {
        return Ok(ThunkStep::Delegate(Thunk::bin_int(
            bin,
            args[0].clone(),
            args[1].clone(),
        )));
    }
    if let Some(un) = as_un_int_op(op_impl) {
        return Ok(ThunkStep::Delegate(Thunk::un_int(un, args[0].clone())));
    }
    if let Some(cmp) = as_cmp_op(op_impl) {
        return Ok(ThunkStep::Delegate(Thunk::cmp_op(
            cmp,
            args[0].clone(),
            args[1].clone(),
        )));
    }

    match op_impl {
        CountTo => range_step(Int::one(), args[0].force_int()?.inc()),
        Wholes => range_from_step(Int::zero()),
        Sum => eval_sum(args[0].clone()),
        Prod => eval_prod(args[0].clone()),
        Read => Ok(ThunkStep::Value(Val::Scalar(read_num(args[0].clone())?.0))),
        ReadAll => split_non_digits_step(args[0].clone()),
        Ord | Chr | Id => Ok(ThunkStep::Delegate(args[0].clone())),
        Str => {
            let s = args[0].force_int()?.to_string();
            let codes = Rc::new(s.bytes().map(|b| b as i64).collect());
            codes_to_lazy_step(codes, 0, Thunk::nil())
        }
        Strip => eval_strip(args[0].clone(), ctx.at),
        Replicate => {
            let n = args[1].force_int()?;
            let rep = Thunk::from_val(repeat_val(args[0].clone()));
            let taken = Thunk::new(move || take_step(n, rep));
            concat_step(taken)
        }
        Join => join_step(args[0].clone(), args[1].clone()),
        JoinM => {
            let a = args[0].clone();
            let wrapped = Thunk::new(move || map_just_step(a));
            join_step(wrapped, args[1].clone())
        }
        RightJustify => eval_right_justify(args[0].clone(), args[1].clone(), ctx),
        Split => {
            let a = args[0].clone();
            let b_rep = Thunk::from_val(repeat_val(args[1].clone()));
            let s = Thunk::new(move || cut_step(a, b_rep));
            filter_step(s.clone(), s, None)
        }
        Words => words_step(args[0].clone(), ctx.at),
        IsCharClass => Ok(ThunkStep::Value(is_char_class_val(
            args[0].clone(),
            args[1].clone(),
        )?)),
        Append => Ok(ThunkStep::Delegate(Thunk::append(
            args[0].clone(),
            args[1].clone(),
        ))),
        Reverse => Ok(ThunkStep::Delegate(Thunk::reverse_of(args[0].clone()))),
        Cons => Ok(ThunkStep::Value(Val::Cons(
            args[1].clone(),
            args[0].clone(),
        ))),
        Head => match args[0].force()? {
            Val::Nil => Ok(ThunkStep::Value(zero_val(ctx.rank, ctx.at))),
            Val::Cons(h, _) => Ok(ThunkStep::Delegate(h)),
            Val::Scalar(_) => unreachable!(),
        },
        Just => Ok(ThunkStep::Value(Val::Cons(args[0].clone(), Thunk::nil()))),
        Last => eval_last(args[0].clone(), ctx),
        Not => Ok(ThunkStep::Delegate(Thunk::not_op(args[0].clone(), ctx.at))),
        ConsDefault => Ok(ThunkStep::Value(Val::Cons(
            Thunk::from_val(zero_val(ctx.rank, ctx.at)),
            args[0].clone(),
        ))),
        Transpose => transpose_step(args[0].clone(), ctx.at, ctx.rank),
        Repeat => Ok(ThunkStep::Value(repeat_val(args[0].clone()))),
        Length => Ok(ThunkStep::Value(Val::Scalar(list_len(args[0].clone())?))),
        Tail => match args[0].force()? {
            Val::Nil => Ok(ThunkStep::Value(Val::Nil)),
            Val::Cons(_, t) => Ok(ThunkStep::Delegate(t)),
            Val::Scalar(_) => unreachable!(),
        },
        Concat => concat_step(args[0].clone()),
        Filter => filter_step(args[0].clone(), args[1].clone(), ctx.bt),
        TakeWhile => take_while_step(args[0].clone(), args[1].clone(), ctx.bt),
        IfElse => Ok(ThunkStep::Delegate(Thunk::if_else(
            args[0].clone(),
            ctx.at,
            args[1].clone(),
            args[2].clone(),
        ))),
        PadDefault => Ok(ThunkStep::Value(pad_val(
            args[0].clone(),
            Thunk::from_val(zero_val(ctx.rank, ctx.at)),
        ))),
        Pad => Ok(ThunkStep::Value(pad_val(args[0].clone(), args[1].clone()))),
        SetDiff => set_diff_step(args[0].clone(), args[1].clone()),
        RemoveAll => {
            let target = match args[1].force()? {
                Val::Cons(h, _) => h,
                _ => unreachable!("removeAll second arg must be a repeat"),
            };
            remove_all_step(args[0].clone(), target)
        }
        SortBy => sort_by_step(args[0].clone(), args[1].clone()),
        ChunkWhen => chunk_while_step(args[0].clone(), args[1].clone(), ctx.bt),
        Indices => indices_step(args[0].clone(), args[1].clone(), 0),
        OccurrenceCount => occurrence_count_step(
            args[0].clone(),
            Rc::new(RefCell::new(HashMap::new())),
        ),
        Init => Ok(ThunkStep::Delegate(Thunk::init_of(args[0].clone()))),
        Drop => Ok(ThunkStep::Delegate(Thunk::drop_op(
            args[0].clone(),
            args[1].clone(),
        ))),
        Get => eval_get(args[0].clone(), args[1].clone(), ctx),
        Take => Ok(ThunkStep::Delegate(Thunk::take_op(
            args[0].clone(),
            args[1].clone(),
        ))),
        Reshape => reshape_step(args[0].clone(), args[1].clone()),
        SplitKeepEmpties => cut_step(args[0].clone(), args[1].clone()),
        CutAny => cut_any_step(args[0].clone(), args[1].clone()),
        ScanAny => scan_any_step(args[0].clone(), args[1].clone()),
        DropUntilAfterSubstring => {
            let pos = substr_ind(args[0].clone(), &args[1])?;
            let blen = list_len(args[1].clone())?;
            drop_step(pos.add(&blen), args[0].clone())
        }
        KeepUntilSubstring => {
            let pos = substr_ind(args[0].clone(), &args[1])?;
            take_step(pos, args[0].clone())
        }
        GetSubstring => {
            let blen = list_len(args[1].clone())?;
            let a = args[0].clone();
            let b = args[1].clone();
            let dropped = Thunk::new(move || {
                let pos = substr_ind(a.clone(), &b)?;
                drop_step(pos, a)
            });
            take_step(blen, dropped)
        }
        DropUntilAfterAnySubstring => {
            let (pos, matched) = any_substr_ind(args[0].clone(), &args[1])?;
            let mlen = list_len(matched)?;
            drop_step(pos.add(&mlen), args[0].clone())
        }
        KeepUntilAnySubstring => {
            let (pos, _) = any_substr_ind(args[0].clone(), &args[1])?;
            take_step(pos, args[0].clone())
        }
        GetAnySubstring => {
            let (pos, matched) = any_substr_ind(args[0].clone(), &args[1])?;
            let mlen = list_len(matched)?;
            let a = args[0].clone();
            let dropped = Thunk::new(move || drop_step(pos, a));
            take_step(mlen, dropped)
        }
        Lines => lines_step(args[0].clone()),
        CharClass => char_class_step(args[0].clone(), [false; 5]),
        Digits => Ok(ThunkStep::Value(digits_val(args[0].force_int()?)?)),
        Undigits => {
            let a = args[0].clone();
            let mapped = Thunk::new(move || map_digits_step(a));
            let flat = Thunk::new(move || concat_step(mapped));
            Ok(ThunkStep::Value(from_base_val(flat, Thunk::int(10))?))
        }
        ToBase => {
            let b = args[1].force_int()?;
            if b.is_zero() {
                return Ok(ThunkStep::Value(Val::Cons(args[0].clone(), Thunk::nil())));
            }
            let a = args[0].force_int()?;
            let lsb = to_base_val(a, b)?;
            Ok(ThunkStep::Value(reverse_val(Thunk::from_val(lsb))?))
        }
        FromBase => Ok(ThunkStep::Value(from_base_val(
            args[0].clone(),
            args[1].clone(),
        )?)),
        Bits => Ok(ThunkStep::Value(to_base_val(
            args[0].force_int()?,
            Int::from_i64(2),
        )?)),
        RangeFrom => range_from_step(args[0].force_int()?),
        RangeTo => {
            let start = match ctx.at {
                Some(BaseType::Char) => Int::from_i64(32),
                _ => Int::zero(),
            };
            range_step(start, args[0].force_int()?)
        }
        Range => range_step(args[1].force_int()?, args[0].force_int()?),
        SortedSet => {
            let eager = to_eager_rec(&args[0])?;
            let EagerVal::List(mut items) = eager else {
                unreachable!()
            };
            items.sort();
            items.dedup();
            Ok(ThunkStep::Value(eager_to_lazy_val(EagerVal::List(items))))
        }
        Nil | InputEmpty => Ok(ThunkStep::Value(Val::Nil)),
        Show => inspectv_step(
            ctx.at.unwrap_or(BaseType::Empty),
            ctx.rank,
            args[0].clone(),
            Thunk::nil(),
        ),
        Type => {
            let s = type_and_rank_to_str(ctx.at.unwrap_or(BaseType::Empty), ctx.rank);
            let codes = Rc::new(s.chars().map(|c| c as i64).collect());
            codes_to_lazy_step(codes, 0, Thunk::nil())
        }
        Version => {
            let s = format!(
                "{}, rustc, encoding={}",
                env!("CARGO_PKG_VERSION"),
                ctx.encoding.name()
            );
            let codes = Rc::new(s.chars().map(|c| c as i64).collect());
            codes_to_lazy_step(codes, 0, Thunk::nil())
        }
        Unlines => unlines_step(args[0].clone()),
        Unwords => {
            let space = Thunk::from_val(Val::Cons(Thunk::int(32), Thunk::nil()));
            let rep = Thunk::from_val(repeat_val(space));
            join_step(args[0].clone(), rep)
        }
        Data => {
            let payload = data_payload.expect("Data op must have payload");
            Ok(ThunkStep::Value(data_literal_to_val(&payload.value)))
        }
        InputValue => {
            let inp = input_thunk.expect("InputValue op must have input thunk");
            Ok(ThunkStep::Delegate(inp.clone()))
        }
        Add | Sub | CharSubtraction | Mult | Div | Mod | Pow | Negate | Pred | Succ | Abs
        | Uppercase | Lowercase | Sqrt | PowOf2 | PowOf10 | Equal | LessThan | Max | Min => {
            unreachable!()
        }
        Iterate | Iterate0 | Foldr | Foldr0 | Dup | MDup | Peek | MPeek | Del | Let | Set
        | Input | Implicit | Dollar | Superpad => {
            panic!("op {:?} should have been desugared before runtime", op_impl)
        }
    }
}

fn make_level0_thunk(
    args: Vec<Thunk>,
    op_impl: OpImpl,
    ctx: OpCtx,
    data_payload: Option<Rc<DataPayload>>,
    input_thunk: Option<Thunk>,
) -> Thunk {
    if let Some(bin) = as_bin_int_op(op_impl) {
        let mut it = args.into_iter();
        let a = it.next().unwrap();
        let b = it.next().unwrap();
        return Thunk::bin_int(bin, a, b);
    }
    if let Some(un) = as_un_int_op(op_impl) {
        let a = args.into_iter().next().unwrap();
        return Thunk::un_int(un, a);
    }
    if let Some(cmp) = as_cmp_op(op_impl) {
        let mut it = args.into_iter();
        let a = it.next().unwrap();
        let b = it.next().unwrap();
        return Thunk::cmp_op(cmp, a, b);
    }
    match op_impl {
        OpImpl::Not => Thunk::not_op(args.into_iter().next().unwrap(), ctx.at),
        OpImpl::IfElse => {
            let mut it = args.into_iter();
            Thunk::if_else(
                it.next().unwrap(),
                ctx.at,
                it.next().unwrap(),
                it.next().unwrap(),
            )
        }
        OpImpl::Tail => Thunk::tail_of(args.into_iter().next().unwrap()),
        OpImpl::Head => Thunk::head_or_default(
            args.into_iter().next().unwrap(),
            Thunk::from_val(zero_val(ctx.rank, ctx.at)),
        ),
        OpImpl::Append => {
            let mut it = args.into_iter();
            Thunk::append(it.next().unwrap(), it.next().unwrap())
        }
        OpImpl::Take => {
            let mut it = args.into_iter();
            Thunk::take_op(it.next().unwrap(), it.next().unwrap())
        }
        OpImpl::Drop => {
            let mut it = args.into_iter();
            Thunk::drop_op(it.next().unwrap(), it.next().unwrap())
        }
        OpImpl::Init => Thunk::init_of(args.into_iter().next().unwrap()),
        OpImpl::Reverse => Thunk::reverse_of(args.into_iter().next().unwrap()),
        _ => Thunk::new(move || {
            eval_op(
                op_impl,
                ctx,
                &args,
                data_payload.as_deref(),
                input_thunk.as_ref(),
            )
        }),
    }
}

pub fn make_runtime_graph(
    ir3: &[Ir2Node],
    input_thunk: Option<Thunk>,
    encoding: EncodingMode,
) -> RuntimeGraph {
    let n = ir3.len();
    let slots: Rc<Vec<Thunk>> = Rc::new((0..n).map(|_| Thunk::nil()).collect());

    for (i, node) in ir3.iter().enumerate() {
        let arg_types: Vec<BaseType> = node.args.iter().map(|&a| ir3[a].base_type).collect();
        let rank = if node.way.vectorize {
            node.way.mod_level.max(0) as usize
        } else {
            node.args.first().map_or(0, |&a| ir3[a].rank)
        };
        let ctx = OpCtx {
            rank,
            at: arg_types.first().copied(),
            bt: arg_types.get(1).copied(),
            encoding,
        };
        let op_impl = node.way.op_impl;
        let zip_level = node.zip_level;
        let arg_inds = node.args.clone();
        let data_payload = node.way.data_payload.clone().map(Rc::new);
        let inp = input_thunk.clone();
        let slots_ref = Rc::clone(&slots);

        let kind = if op_impl == OpImpl::Id {
            let a = arg_inds[0];
            ThunkKind::Custom(Box::new(move || Ok(ThunkStep::Delegate(slots_ref[a].clone()))))
        } else if zip_level == 0 {
            if let Some(bin) = as_bin_int_op(op_impl) {
                ThunkKind::BinInt(bin, slots[arg_inds[0]].clone(), slots[arg_inds[1]].clone())
            } else if let Some(un) = as_un_int_op(op_impl) {
                ThunkKind::UnInt(un, slots[arg_inds[0]].clone())
            } else if let Some(cmp) = as_cmp_op(op_impl) {
                ThunkKind::Cmp(cmp, slots[arg_inds[0]].clone(), slots[arg_inds[1]].clone())
            } else if op_impl == OpImpl::Not {
                ThunkKind::Not(slots[arg_inds[0]].clone(), ctx.at)
            } else if op_impl == OpImpl::IfElse {
                ThunkKind::IfElse(
                    slots[arg_inds[0]].clone(),
                    ctx.at,
                    slots[arg_inds[1]].clone(),
                    slots[arg_inds[2]].clone(),
                )
            } else if op_impl == OpImpl::Tail {
                ThunkKind::Tail(slots[arg_inds[0]].clone())
            } else if op_impl == OpImpl::Head {
                ThunkKind::HeadOrDefault(
                    slots[arg_inds[0]].clone(),
                    Thunk::from_val(zero_val(ctx.rank, ctx.at)),
                )
            } else if op_impl == OpImpl::Append {
                ThunkKind::Append(slots[arg_inds[0]].clone(), slots[arg_inds[1]].clone())
            } else if op_impl == OpImpl::Take {
                ThunkKind::Take(slots[arg_inds[0]].clone(), slots[arg_inds[1]].clone())
            } else if op_impl == OpImpl::Drop {
                ThunkKind::Drop(slots[arg_inds[0]].clone(), slots[arg_inds[1]].clone())
            } else if op_impl == OpImpl::Init {
                ThunkKind::Init(slots[arg_inds[0]].clone())
            } else if op_impl == OpImpl::Reverse {
                ThunkKind::Reverse(slots[arg_inds[0]].clone())
            } else {
                ThunkKind::Custom(Box::new(move || {
                    let args: Vec<Thunk> =
                        arg_inds.iter().map(|&a| slots_ref[a].clone()).collect();
                    eval_op(op_impl, ctx, &args, data_payload.as_deref(), inp.as_ref())
                }))
            }
        } else {
            let args: Vec<Thunk> = arg_inds.iter().map(|&a| slots[a].clone()).collect();
            ThunkKind::ZipN(Box::new(ZipNData {
                level: zip_level,
                args,
                op_impl,
                ctx,
                data_payload,
                input_thunk: inp,
            }))
        };
        *slots[i].0.borrow_mut() = ThunkState::Unevaluated(kind);
    }

    RuntimeGraph {
        thunks: (*slots).clone(),
    }
}
