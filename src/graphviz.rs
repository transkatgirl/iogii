use crate::encoding::EncodingMode;
use crate::escape::{escape_str_char, inspect_char, ruby_inspect_bytes, ruby_inspect_str};
use crate::ir::Ir2Node;
use crate::lex::{DataLiteral, TokenArena};
use crate::parse::{AstNode, AstType};
use crate::types::BaseType;

pub fn inspect_data_literal(ty: BaseType, rank: usize, lit: &DataLiteral) -> String {
    if ty == BaseType::Char && rank == 1 {
        let mut out = String::from("\"");
        if let DataLiteral::List(items) = lit {
            for item in items {
                if let DataLiteral::Scalar(v) = item {
                    out.push_str(&escape_str_char(v));
                }
            }
        }
        out.push('"');
        out
    } else if rank > 0 {
        let mut out = String::from("[");
        if let DataLiteral::List(items) = lit {
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&inspect_data_literal(ty, rank - 1, item));
            }
        }
        out.push(']');
        out
    } else {
        match (ty, lit) {
            (BaseType::Int, DataLiteral::Scalar(v)) => v.to_string(),
            (BaseType::Char, DataLiteral::Scalar(v)) => inspect_char(v),
            _ => String::new(),
        }
    }
}

pub fn ast2viz_bytes(
    arena: &TokenArena,
    ast: &[AstNode],
    output_inds: &[usize],
    encoding: EncodingMode,
) -> Vec<u8> {
    let mut output: Vec<u8> = b"digraph {\n".to_vec();
    for (i, a) in ast.iter().enumerate() {
        let mut extra_arg = a.impl_idx;
        let final_label: Vec<u8> = match a.ty {
            AstType::MatchedEndBracket => {
                extra_arg = None;
                ruby_inspect_str(">").into_bytes()
            }
            AstType::UnmatchedEndBracket => ruby_inspect_str("> sets implicit").into_bytes(),
            AstType::ImplicitValue => ruby_inspect_str("implicit").into_bytes(),
            _ => {
                if a.ty == AstType::VirtualDuped0 {
                    if let Some(tid) = a.token
                        && let Some(dup_ast) = arena.get(tid).duped_ast_node
                    {
                        extra_arg = Some(ast[dup_ast].args[0]);
                    }
                } else if a.ty == AstType::VirtualDuped1
                    && let Some(tid) = a.token
                    && let Some(dup_ast) = arena.get(tid).duped_ast_node
                {
                    extra_arg = Some(ast[dup_ast].args[1]);
                }

                if let Some(lb) = &a.label_bytes {
                    ruby_inspect_bytes(lb, encoding, a.label_is_binary)
                } else if let Some(l) = &a.label {
                    ruby_inspect_str(l).into_bytes()
                } else if let Some(tid) = a.token {
                    let td = arena.get(tid);
                    ruby_inspect_bytes(&td.raw_bytes, encoding, td.is_binary)
                } else {
                    ruby_inspect_str(&format!("{:?}", a.ty)).into_bytes()
                }
            }
        };

        for (arg_ind, &arg) in a.args.iter().enumerate() {
            let arrowhead = if arg_ind > 0 { "[arrowhead=empty]" } else { "" };
            output.extend_from_slice(format!("a{} -> a{} {};\n", arg, i, arrowhead).as_bytes());
        }
        if let Some(ea) = extra_arg {
            output.extend_from_slice(format!("a{} -> a{} [style=dashed];\n", ea, i).as_bytes());
        }
        let style = if output_inds.contains(&i) {
            "[shape=Msquare]"
        } else {
            ""
        };
        output.extend_from_slice(format!("a{} {} [label=", i, style).as_bytes());
        output.extend_from_slice(&final_label);
        output.extend_from_slice(b"];\n");
    }
    output.extend_from_slice(b"}\n");
    output
}

pub fn ast2viz(arena: &TokenArena, ast: &[AstNode], output_inds: &[usize]) -> String {
    String::from_utf8(ast2viz_bytes(arena, ast, output_inds, EncodingMode::Utf8))
        .expect("UTF-8 ast2viz output is valid UTF-8")
}

pub fn ir2viz(ir2: &[Ir2Node], out_inds: &[usize]) -> String {
    let mut output = String::from("digraph {\nnode [fontname = \"courier\", ];\n");
    for (i, node) in ir2.iter().enumerate() {
        for (arg_ind, &arg) in node.args.iter().enumerate() {
            let arrowhead = if arg_ind > 0 { "[arrowhead=empty]" } else { "" };
            output.push_str(&format!("a{} -> a{} {};\n", arg, i, arrowhead));
        }
        let label = if node.way.name == "data" {
            let payload = node.way.data_payload.as_ref().unwrap();
            inspect_data_literal(node.base_type, node.rank, &payload.value)
        } else {
            format!("{}{}", ".".repeat(node.zip_level), node.way.name)
        };
        let color = match node.base_type {
            BaseType::Int => "[fontcolor=\"#ff6600\"]",
            BaseType::Char => "[fontcolor=\"#005c99\"]",
            BaseType::Empty => "",
        };
        let style = if out_inds.contains(&i) {
            "[shape=Msquare]"
        } else {
            ""
        };
        let style2 = if node.rank == 0 {
            "[style=dashed]"
        } else {
            ""
        };
        let peripheries = node.rank.max(1);
        output.push_str(&format!(
            "a{} {} {} {} [peripheries={}] [label={}];\n",
            i,
            color,
            style,
            style2,
            peripheries,
            ruby_inspect_str(&label)
        ));
    }
    output.push_str("}\n");
    output
}
