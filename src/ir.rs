use std::collections::{HashMap, HashSet};

use crate::bigint::Int;
use crate::error::IogiiError;
use crate::infer::{excess_ranks, zip_level};
use crate::lex::{DataLiteral, DataPayload, TokenArena, TokenId};
use crate::ops::{Op, Way, make_data_op, registry, unlines_way, unwords_way};
use crate::parse::{AstNode, AstType};
use crate::types::{BaseType, coerce_flags};

#[derive(Clone, Debug)]
pub struct IrNode {
    pub op: Op,
    pub args: Vec<usize>,
    pub token: Option<TokenId>,
    pub virtual_node: bool,
}

#[derive(Clone, Copy, Debug)]
enum RawArg {
    Ast(usize),
    Ir(usize),
}

struct RawIrNode {
    op: Op,
    args: Vec<RawArg>,
    token: Option<TokenId>,
    virtual_node: bool,
}

pub fn to_ir(
    arena: &TokenArena,
    ast_nodes: &[AstNode],
    registers: &HashMap<Vec<u32>, usize>,
    ast_inds: &[usize],
    input_op: &mut dyn FnMut() -> Op,
) -> Result<(Vec<IrNode>, Vec<usize>), IogiiError> {
    let reg = registry();
    let mut raw_nodes: Vec<RawIrNode> = Vec::new();
    let mut ast2ir: HashMap<usize, RawArg> = HashMap::new();
    let mut ast2ir_order: Vec<usize> = Vec::new();
    let mut set_ast2ir = |k: usize, v: RawArg| {
        if ast2ir.insert(k, v).is_none() {
            ast2ir_order.push(k);
        }
    };

    for ast_ind in 0..ast_nodes.len() {
        let ast_node = &ast_nodes[ast_ind];
        match ast_node.ty {
            AstType::InputNode => {
                let op = input_op();
                raw_nodes.push(RawIrNode {
                    op,
                    args: vec![],
                    token: ast_node.token,
                    virtual_node: false,
                });
                set_ast2ir(ast_ind, RawArg::Ir(raw_nodes.len() - 1));
            }
            AstType::VarNode => {
                let codes = &arena.get(ast_node.token.unwrap()).codes;
                set_ast2ir(ast_ind, RawArg::Ast(registers[codes]));
            }
            AstType::DataNode => {
                let payload = arena
                    .get(ast_node.token.unwrap())
                    .data_payload
                    .clone()
                    .expect("DataNode must have payload");
                let op = make_data_op(payload);
                raw_nodes.push(RawIrNode {
                    op,
                    args: vec![],
                    token: ast_node.token,
                    virtual_node: false,
                });
                set_ast2ir(ast_ind, RawArg::Ir(raw_nodes.len() - 1));
            }
            AstType::VirtualDuped0 => {
                let dup_ast = arena
                    .get(ast_node.token.unwrap())
                    .duped_ast_node
                    .expect("VirtualDuped0 must have duped_ast_node");
                set_ast2ir(ast_ind, RawArg::Ast(ast_nodes[dup_ast].args[0]));
            }
            AstType::VirtualDuped1 => {
                let dup_ast = arena
                    .get(ast_node.token.unwrap())
                    .duped_ast_node
                    .expect("VirtualDuped1 must have duped_ast_node");
                set_ast2ir(ast_ind, RawArg::Ast(ast_nodes[dup_ast].args[1]));
            }
            AstType::ImplicitValue => {
                set_ast2ir(ast_ind, RawArg::Ast(ast_node.impl_idx.unwrap()));
            }
            AstType::IdentityNode => {
                set_ast2ir(ast_ind, RawArg::Ast(ast_node.args[0]));
            }
            AstType::ArgNode => {
                set_ast2ir(ast_ind, RawArg::Ast(ast_node.impl_idx.unwrap()));
            }
            AstType::OpNode => {
                let tstr = &arena.get(ast_node.token.unwrap()).text;
                let op = reg.lookup_op(tstr).unwrap();
                raw_nodes.push(RawIrNode {
                    op,
                    args: ast_node.args.iter().map(|&a| RawArg::Ast(a)).collect(),
                    token: ast_node.token,
                    virtual_node: false,
                });
                set_ast2ir(ast_ind, RawArg::Ir(raw_nodes.len() - 1));
            }
            AstType::MatchedEndBracket => {
                // handled by matching LoopOp / MDupOp
            }
            AstType::UnmatchedEndBracket => {
                set_ast2ir(ast_ind, RawArg::Ast(ast_node.args[0]));
            }
            AstType::LoopOp | AstType::MDupOp => {
                let tid = ast_node.token.unwrap();
                let tstr = &arena.get(tid).text;
                let op = reg.lookup_op(tstr).unwrap();
                let mod_level = op.ways[0].mod_level;
                let args = &ast_node.args;
                let block = ast_node.impl_idx.unwrap();
                let block_ret = ast_nodes[block].args[0];

                match op.name.as_str() {
                    "mdup" | "mpeek" => {
                        set_ast2ir(block, RawArg::Ast(block_ret));
                        set_ast2ir(ast_ind, RawArg::Ast(args[0]));
                    }
                    "iterate" => {
                        let cons_idx = raw_nodes.len();
                        raw_nodes.push(RawIrNode {
                            op: reg.get_op("cons").dup_mod(mod_level),
                            args: vec![RawArg::Ast(block_ret), RawArg::Ast(args[0])],
                            token: Some(tid),
                            virtual_node: true,
                        });
                        set_ast2ir(block, RawArg::Ir(cons_idx));

                        let sp_idx = raw_nodes.len();
                        raw_nodes.push(RawIrNode {
                            op: reg.get_op("superpad").dup_mod(mod_level),
                            args: vec![RawArg::Ir(cons_idx)],
                            token: Some(tid),
                            virtual_node: true,
                        });
                        set_ast2ir(ast_ind, RawArg::Ir(sp_idx));
                    }
                    "iterate0" => {
                        let cd_idx = raw_nodes.len();
                        raw_nodes.push(RawIrNode {
                            op: reg.get_op("consDefault").dup_mod(mod_level),
                            args: vec![RawArg::Ast(block_ret)],
                            token: Some(tid),
                            virtual_node: true,
                        });
                        set_ast2ir(block, RawArg::Ast(block_ret));

                        let sp_idx = raw_nodes.len();
                        raw_nodes.push(RawIrNode {
                            op: reg.get_op("superpad").dup_mod(mod_level),
                            args: vec![RawArg::Ir(cd_idx)],
                            token: Some(tid),
                            virtual_node: true,
                        });
                        set_ast2ir(ast_ind, RawArg::Ir(sp_idx));
                    }
                    "foldr" => {
                        let pad_idx = raw_nodes.len();
                        raw_nodes.push(RawIrNode {
                            op: reg.get_op("pad").dup_mod(mod_level),
                            args: vec![RawArg::Ast(block_ret), RawArg::Ast(args[0])],
                            token: Some(tid),
                            virtual_node: true,
                        });
                        let sp_idx = raw_nodes.len();
                        raw_nodes.push(RawIrNode {
                            op: reg.get_op("superpad").dup_mod(mod_level),
                            args: vec![RawArg::Ir(pad_idx)],
                            token: Some(tid),
                            virtual_node: true,
                        });
                        let tail_idx = raw_nodes.len();
                        raw_nodes.push(RawIrNode {
                            op: reg.get_op("tail").dup_mod(mod_level),
                            args: vec![RawArg::Ir(sp_idx)],
                            token: Some(tid),
                            virtual_node: true,
                        });
                        set_ast2ir(ast_ind, RawArg::Ir(tail_idx));

                        let head_idx = raw_nodes.len();
                        raw_nodes.push(RawIrNode {
                            op: reg.get_op("head").dup_mod(mod_level),
                            args: vec![RawArg::Ir(pad_idx)],
                            token: Some(tid),
                            virtual_node: true,
                        });
                        set_ast2ir(block, RawArg::Ir(head_idx));
                    }
                    "foldr0" => {
                        let sp_idx = raw_nodes.len();
                        raw_nodes.push(RawIrNode {
                            op: reg.get_op("superpad").dup_mod(mod_level),
                            args: vec![RawArg::Ast(block_ret)],
                            token: Some(tid),
                            virtual_node: true,
                        });
                        let pd_idx = raw_nodes.len();
                        raw_nodes.push(RawIrNode {
                            op: reg.get_op("padDefault").dup_mod(mod_level),
                            args: vec![RawArg::Ir(sp_idx)],
                            token: Some(tid),
                            virtual_node: true,
                        });
                        let tail_idx = raw_nodes.len();
                        raw_nodes.push(RawIrNode {
                            op: reg.get_op("tail").dup_mod(mod_level),
                            args: vec![RawArg::Ir(pd_idx)],
                            token: Some(tid),
                            virtual_node: true,
                        });
                        set_ast2ir(ast_ind, RawArg::Ir(tail_idx));

                        let head_idx = raw_nodes.len();
                        raw_nodes.push(RawIrNode {
                            op: reg.get_op("head").dup_mod(mod_level),
                            args: vec![RawArg::Ast(block_ret)],
                            token: Some(tid),
                            virtual_node: true,
                        });
                        set_ast2ir(block, RawArg::Ir(head_idx));
                    }
                    other => panic!("unexpected loop/mdup op {}", other),
                }
            }
        }
    }

    let mut resolved_ast2ir: HashMap<usize, usize> = HashMap::new();
    for k in ast2ir_order {
        let mut cur = ast2ir[&k];
        let mut been: HashSet<usize> = HashSet::new();
        while let RawArg::Ast(a_ind) = cur {
            if !been.insert(a_ind) {
                let loc = ast_nodes[a_ind].token.map(|tid| arena.get(tid).location());
                return Err(IogiiError::new("direct circular dependency", loc));
            }
            cur = ast2ir[&a_ind];
            ast2ir.insert(k, cur);
        }
        if let RawArg::Ir(ir_ind) = cur {
            resolved_ast2ir.insert(k, ir_ind);
        }
    }

    let ir_inds: Vec<usize> = ast_inds.iter().map(|i| resolved_ast2ir[i]).collect();
    let ir_nodes: Vec<IrNode> = raw_nodes
        .into_iter()
        .map(|rn| IrNode {
            op: rn.op,
            args: rn
                .args
                .into_iter()
                .map(|a| match a {
                    RawArg::Ir(ind) => ind,
                    RawArg::Ast(ind) => resolved_ast2ir[&ind],
                })
                .collect(),
            token: rn.token,
            virtual_node: rn.virtual_node,
        })
        .collect();

    Ok((ir_nodes, ir_inds))
}

#[derive(Clone, Debug)]
pub struct Ir2Node {
    pub way: Way,
    pub args: Vec<usize>,
    pub zip_level: usize,
    pub base_type: BaseType,
    pub rank: usize,
}

#[derive(Clone, Copy, Debug)]
enum DeferredRef {
    Ir1(usize),
    Ir2(usize),
}

struct RawIr2Node {
    way: Way,
    args: Vec<DeferredRef>,
    zip_level: usize,
    base_type: BaseType,
    rank: usize,
}

fn resolve_deferred(
    mut r: DeferredRef,
    ir2ir2: &HashMap<usize, DeferredRef>,
) -> Result<usize, IogiiError> {
    let mut been: HashSet<usize> = HashSet::new();
    while let DeferredRef::Ir1(ir1_ind) = r {
        if !been.insert(ir1_ind) {
            return Err(IogiiError::new("direct circular dependency", None));
        }
        r = ir2ir2[&ir1_ind];
    }
    match r {
        DeferredRef::Ir2(idx) => Ok(idx),
        DeferredRef::Ir1(_) => unreachable!(),
    }
}

pub fn to_ir2(
    ir: &[IrNode],
    ranks: &[usize],
    types: &[BaseType],
    ir1_inds: &[usize],
    nodes_way: &[Way],
) -> Result<(Vec<Ir2Node>, Vec<usize>), IogiiError> {
    let reg = registry();
    let mut ir2ir2: HashMap<usize, DeferredRef> = HashMap::new();
    let mut raw_nodes: Vec<RawIr2Node> = Vec::new();

    for (i, node) in ir.iter().enumerate() {
        let mut arg_types: Vec<BaseType> = node.args.iter().map(|&a| types[a]).collect();
        let mut arg_ranks: Vec<isize> = node.args.iter().map(|&a| ranks[a] as isize).collect();
        let way = &nodes_way[i];

        let coerces = coerce_flags(&way.arg_types, &arg_types);
        let zlevel = zip_level(way, &arg_ranks, &arg_types);
        let excess = excess_ranks(way, &arg_ranks, &arg_types);

        let mut args: Vec<DeferredRef> = node.args.iter().map(|&a| DeferredRef::Ir1(a)).collect();

        // implicit coerces
        for idx in 0..args.len() {
            if coerces[idx] {
                let r = arg_ranks[idx];
                arg_types[idx] = BaseType::Char;
                arg_ranks[idx] += 1;
                let new_idx = raw_nodes.len();
                raw_nodes.push(RawIr2Node {
                    way: reg.get_op("str").ways[0].clone(),
                    args: vec![args[idx]],
                    zip_level: r as usize,
                    base_type: BaseType::Char,
                    rank: (r + 1) as usize,
                });
                args[idx] = DeferredRef::Ir2(new_idx);
            }
        }

        // implicit promotes
        for idx in 0..args.len() {
            let e = excess[idx];
            let sr = way.special_reps[idx];
            let npromotes = -e - if sr && e < 0 { 1 } else { 0 };
            let r = arg_ranks[idx];
            let t = arg_types[idx];
            if npromotes > 0 {
                arg_ranks[idx] += npromotes;
                let mut a = args[idx];
                for time in 0..npromotes {
                    let new_idx = raw_nodes.len();
                    raw_nodes.push(RawIr2Node {
                        way: reg.get_op("just").ways[0].clone(),
                        args: vec![a],
                        zip_level: 0,
                        base_type: t,
                        rank: (r + time + 1) as usize,
                    });
                    a = DeferredRef::Ir2(new_idx);
                }
                args[idx] = a;
            }
        }

        // implicit repeats
        for idx in 0..args.len() {
            let e = excess[idx];
            let sr = way.special_reps[idx];
            let nreps = zlevel - e.max(0) + if sr && e < 0 { 1 } else { 0 };
            let rep_zip_level = e.max(0);
            let r = arg_ranks[idx];
            let t = arg_types[idx];
            if nreps > 0 {
                arg_ranks[idx] += nreps;
                let mut a = args[idx];
                for time in 0..nreps {
                    let new_idx = raw_nodes.len();
                    raw_nodes.push(RawIr2Node {
                        way: reg.get_op("repeat").ways[0].clone(),
                        args: vec![a],
                        zip_level: rep_zip_level as usize,
                        base_type: t,
                        rank: (r + time + 1) as usize,
                    });
                    a = DeferredRef::Ir2(new_idx);
                }
                args[idx] = a;
            }
        }

        // promote type of nil when needed via _id
        if way.vectorize {
            let op_rank = way.mod_level;
            for idx in 0..args.len() {
                let op_arg_type = way.arg_types[idx];
                if op_arg_type.concrete_rank() {
                    continue;
                }
                let op_arg_rank = way.arg_ranks[idx];
                let used_rank = arg_ranks[idx] - zlevel - !op_arg_rank;
                if used_rank >= op_rank {
                    continue;
                }
                if arg_types[idx] == BaseType::Empty {
                    let new_idx = raw_nodes.len();
                    raw_nodes.push(RawIr2Node {
                        way: reg.get_op("_id").ways[0].clone(),
                        args: vec![args[idx]],
                        zip_level: 0,
                        base_type: BaseType::Empty,
                        rank: (!op_arg_rank + op_rank + zlevel) as usize,
                    });
                    args[idx] = DeferredRef::Ir2(new_idx);
                }
            }
        }

        // superpad
        if way.name == "superpad" {
            let mut a = args[0];
            for time in 0..zlevel {
                let new_idx = raw_nodes.len();
                let pd_mod = arg_ranks[0] - time - 1;
                raw_nodes.push(RawIr2Node {
                    way: reg.get_op("padDefault").dup_mod(pd_mod).ways[0].clone(),
                    args: vec![a],
                    zip_level: time as usize,
                    base_type: arg_types[0],
                    rank: arg_ranks[0] as usize,
                });
                a = DeferredRef::Ir2(new_idx);
            }
            ir2ir2.insert(i, a);
        } else {
            let new_idx = raw_nodes.len();
            raw_nodes.push(RawIr2Node {
                way: way.clone(),
                args,
                zip_level: zlevel as usize,
                base_type: types[i],
                rank: ranks[i],
            });
            ir2ir2.insert(i, DeferredRef::Ir2(new_idx));
        }
    }

    let mut ir2_nodes: Vec<Ir2Node> = Vec::with_capacity(raw_nodes.len());
    for rn in raw_nodes {
        let mut resolved_args = Vec::with_capacity(rn.args.len());
        for a in rn.args {
            resolved_args.push(resolve_deferred(a, &ir2ir2)?);
        }
        ir2_nodes.push(Ir2Node {
            way: rn.way,
            args: resolved_args,
            zip_level: rn.zip_level,
            base_type: rn.base_type,
            rank: rn.rank,
        });
    }

    let mut print_inds: Vec<usize> = Vec::with_capacity(ir1_inds.len());
    for &i in ir1_inds {
        print_inds.push(resolve_deferred(ir2ir2[&i], &ir2ir2)?);
    }

    // idiom detection: setDiff with repeat at same zip_level -> removeAll
    for idx in 0..ir2_nodes.len() {
        if ir2_nodes[idx].way.name == "setDiff" {
            let arg1_idx = ir2_nodes[idx].args[1];
            let zl = ir2_nodes[idx].zip_level;
            if ir2_nodes[arg1_idx].way.name == "repeat" && ir2_nodes[arg1_idx].zip_level == zl {
                let m = ir2_nodes[idx].way.mod_level;
                ir2_nodes[idx].way = reg.get_op("removeAll").dup_mod(m).ways[0].clone();
            }
        }
    }

    Ok((ir2_nodes, print_inds))
}

pub fn to_ir3(ir2: &[Ir2Node], ir2_inds: &[usize], pp_sep: Option<&str>) -> (Vec<Ir2Node>, usize) {
    let reg = registry();
    let mut ir3: Vec<Ir2Node> = ir2.to_vec();

    ir3.push(Ir2Node {
        way: reg.get_op("nil").ways[0].clone(),
        args: vec![],
        zip_level: 0,
        base_type: BaseType::Char,
        rank: 2,
    });
    let mut last_cons = ir3.len() - 1;

    let sep_ind = pp_sep.map(|sep| {
        let elems = sep
            .chars()
            .map(|c| DataLiteral::Scalar(Int::from_i64(c as i64)))
            .collect();
        let data_op = make_data_op(DataPayload {
            value: DataLiteral::List(elems),
            base_type: BaseType::Char,
            rank: 1,
        });
        ir3.push(Ir2Node {
            way: data_op.ways[0].clone(),
            args: vec![],
            zip_level: 0,
            base_type: BaseType::Char,
            rank: 1,
        });
        ir3.len() - 1
    });

    for &orig_i in ir2_inds.iter().rev() {
        let mut i = orig_i;
        if let Some(sep_i) = sep_ind {
            ir3.push(Ir2Node {
                way: reg.get_op("show").ways[0].clone(),
                args: vec![i],
                zip_level: 0,
                base_type: BaseType::Char,
                rank: 1,
            });
            let show_i = ir3.len() - 1;
            ir3.push(Ir2Node {
                way: reg.get_op("append").ways[0].clone(),
                args: vec![show_i, sep_i],
                zip_level: 0,
                base_type: BaseType::Char,
                rank: 1,
            });
            i = ir3.len() - 1;
        } else {
            let mut cur_type = ir2[i].base_type;
            let mut cur_rank = ir2[i].rank;
            if cur_type == BaseType::Int {
                ir3.push(Ir2Node {
                    way: reg.get_op("str").ways[0].clone(),
                    args: vec![i],
                    zip_level: cur_rank,
                    base_type: BaseType::Char,
                    rank: cur_rank + 1,
                });
                i = ir3.len() - 1;
                cur_type = BaseType::Char;
                cur_rank += 1;
            }
            let _ = cur_type;
            if cur_rank == 0 {
                ir3.push(Ir2Node {
                    way: reg.get_op("just").ways[0].clone(),
                    args: vec![i],
                    zip_level: 0,
                    base_type: BaseType::Char,
                    rank: 1,
                });
                i = ir3.len() - 1;
                cur_rank = 1;
            } else if cur_rank > 2 {
                ir3.push(Ir2Node {
                    way: unwords_way(),
                    args: vec![i],
                    zip_level: cur_rank - 2,
                    base_type: BaseType::Char,
                    rank: cur_rank - 1,
                });
                i = ir3.len() - 1;
                cur_rank -= 1;
            }
            while cur_rank > 1 {
                ir3.push(Ir2Node {
                    way: unlines_way(),
                    args: vec![i],
                    zip_level: cur_rank - 2,
                    base_type: BaseType::Char,
                    rank: cur_rank - 1,
                });
                i = ir3.len() - 1;
                cur_rank -= 1;
            }
        }
        ir3.push(Ir2Node {
            way: reg.get_op("cons").ways[0].clone(),
            args: vec![last_cons, i],
            zip_level: 0,
            base_type: BaseType::Char,
            rank: 2,
        });
        last_cons = ir3.len() - 1;
    }

    ir3.push(Ir2Node {
        way: reg.get_op("concat").ways[0].clone(),
        args: vec![last_cons],
        zip_level: 0,
        base_type: BaseType::Char,
        rank: 1,
    });
    let out_ind = ir3.len() - 1;
    (ir3, out_ind)
}
