use std::collections::{HashMap, HashSet};

use crate::bigint::Int;
use crate::encoding::EncodingMode;
use crate::error::{IogiiError, WarningSink};
use crate::escape::{parse_char, parse_str_codes, ruby_inspect_bytes};
use crate::lex::{DataLiteral, DataPayload, TokenArena, TokenData, TokenId, TokenType};
use crate::ops::registry;
use crate::types::BaseType;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AstType {
    InputNode,
    VarNode,
    DataNode,
    VirtualDuped0,
    VirtualDuped1,
    ImplicitValue,
    IdentityNode,
    ArgNode,
    OpNode,
    MatchedEndBracket,
    UnmatchedEndBracket,
    LoopOp,
    MDupOp,
}

#[derive(Clone, Debug)]
pub struct AstNode {
    pub token: Option<TokenId>,
    pub args: Vec<usize>,
    pub ty: AstType,
    pub impl_idx: Option<usize>,
    pub label: Option<String>,
    pub label_bytes: Option<Vec<u8>>,
    pub label_is_binary: bool,
    pub is_fold_op: bool,
}

impl AstNode {
    fn new(
        token: Option<TokenId>,
        args: Vec<usize>,
        ty: AstType,
        impl_idx: Option<usize>,
        label: Option<String>,
    ) -> Self {
        Self {
            token,
            args,
            ty,
            impl_idx,
            label,
            label_bytes: None,
            label_is_binary: false,
            is_fold_op: false,
        }
    }
}

const KEYWORDS: &[&str] = &["set", "let", ">", "=", "del"];

pub fn draw_fns_bytes(arena: &TokenArena, tokens: &[TokenId], nodes: &[AstNode]) -> Vec<u8> {
    let mut positions: Vec<usize> = Vec::with_capacity(tokens.len());
    let mut code_bytes: Vec<u8> = Vec::new();
    let mut width: usize = 0;
    let reg = registry();
    for &tid in tokens {
        let td = arena.get(tid);
        let char_len = td.codes.len();
        positions.push(width + char_len / 2);
        code_bytes.extend_from_slice(&td.raw_bytes);
        code_bytes.push(b' ');
        width += char_len + 1;
    }
    let mut diagram: Vec<Vec<u8>> = vec![vec![b' '; width]; width];

    let token_pos = |t: TokenId| -> Option<usize> {
        tokens.iter().position(|&id| id == t).map(|idx| positions[idx])
    };

    for node in nodes {
        let Some(tid) = node.token else { continue };
        let tstr = &arena.get(tid).text;
        let op = reg.lookup_op(tstr);
        let Some(pos) = token_pos(tid) else { continue };

        if node.ty == AstType::UnmatchedEndBracket
            || (op.as_ref().is_some_and(|o| o.block) && node.impl_idx.is_none())
        {
            if !diagram.is_empty() && pos < width {
                diagram[0][pos] = b'?';
            }
        } else if op.as_ref().is_some_and(|o| o.block)
            && let Some(impl_node) = node.impl_idx
            && let Some(end_tid) = nodes[impl_node].token
            && let Some(end_pos) = token_pos(end_tid)
        {
            let span = end_pos.saturating_sub(pos) / 2;
            for i in 0..span {
                if i < diagram.len() && pos + i < width && end_pos > i && end_pos - i - 1 < width {
                    diagram[i][pos + i] = b'\\';
                    diagram[i][end_pos - i - 1] = b'/';
                }
            }
        }
    }

    let mut out = code_bytes;
    out.push(b'\n');
    let mut first = true;
    for row in diagram {
        if row.iter().all(|&b| b == b' ') {
            break;
        }
        if !first {
            out.push(b'\n');
        }
        first = false;
        out.extend_from_slice(&row);
    }
    out
}

pub fn draw_fns(arena: &TokenArena, tokens: &[TokenId], nodes: &[AstNode]) -> String {
    String::from_utf8_lossy(&draw_fns_bytes(arena, tokens, nodes)).into_owned()
}

fn get_var_ids_set(
    arena: &mut TokenArena,
    tokens: &[TokenId],
) -> Result<HashSet<Vec<u32>>, IogiiError> {
    let mut names: HashSet<Vec<u32>> = HashSet::new();

    for i in 0..tokens.len() {
        let s = arena.get(tokens[i]).text.clone();
        if s == "set" || s == "let" {
            let next_ok = tokens
                .get(i + 1)
                .map(|&nid| !KEYWORDS.contains(&arena.get(nid).text.as_str()))
                .unwrap_or(false);
            if !next_ok {
                return Err(IogiiError::new(
                    format!("an id must follow `{}`", s),
                    Some(arena.get(tokens[i]).location()),
                ));
            }
            let next_codes = arena.get(tokens[i + 1]).codes.clone();
            names.insert(next_codes);
        }
    }

    let eq_tokens: Vec<TokenId> = tokens
        .iter()
        .copied()
        .filter(|&tid| arena.get(tid).text == "=")
        .collect();
    let nregisters = eq_tokens.len();

    let mut used = [false; 26];
    for &tid in tokens {
        let td = arena.get(tid);
        if td.ty == TokenType::Id {
            for &ch in &td.codes {
                if (b'A' as u32..=b'Z' as u32).contains(&ch) {
                    used[(ch - b'A' as u32) as usize] = true;
                }
            }
        }
    }

    let mut starts: Vec<usize> = vec![0];
    for i in 1..26 {
        if used[i] && !used[i - 1] {
            starts.push(i);
        }
    }
    let diffs: Vec<usize> = starts
        .iter()
        .enumerate()
        .map(|(i, &s)| starts.get(i + 1).copied().unwrap_or(26) - s)
        .collect();
    let max_diff = diffs.iter().copied().max().unwrap_or(0);
    let max_idx = diffs.iter().position(|&d| d == max_diff).unwrap_or(0);
    let largest_diff_at = starts[max_idx];
    let consec_used = used[largest_diff_at..]
        .iter()
        .take_while(|&&u| u)
        .count();

    for (x, &tid) in eq_tokens.iter().enumerate() {
        let code = x + (b'A' as usize) + largest_diff_at + consec_used.saturating_sub(nregisters);
        if code > b'Z' as usize {
            return Err(IogiiError::new(
                "Out of letters for auto vars",
                Some(arena.get(tid).location()),
            ));
        }
        let ch = (code as u8) as char;
        let name = ch.to_string();
        arena.get_mut(tid).sets_var = Some(name.clone());
        names.insert(vec![code as u32]);
        if !used[code - (b'A' as usize)] {
            return Err(IogiiError::new(
                format!("Sets register '{}' but it is never used", name),
                Some(arena.get(tid).location()),
            ));
        }
    }

    Ok(names)
}

fn split_ids(
    arena: &mut TokenArena,
    tokens: &[TokenId],
    registers: &HashSet<Vec<u32>>,
    encoding: EncodingMode,
    warnings: &mut WarningSink,
) -> Vec<TokenId> {
    let reg = registry();
    let mut out = Vec::with_capacity(tokens.len());
    for &tid in tokens {
        let td = arena.get(tid).clone();
        if td.ty == TokenType::Id
            && reg.lookup_op(&td.text).is_none()
            && !registers.contains(&td.codes)
        {
            if td.surrounded_by_whitespace {
                let inspected = ruby_inspect_bytes(&td.raw_bytes, encoding, td.is_binary);
                let mut msg = b"splitting ".to_vec();
                msg.extend_from_slice(&inspected);
                msg.extend_from_slice(
                    b" into chars because no op/var by that name, but it is surrounded by whitespace",
                );
                warnings.warn_bytes(&msg, Some(td.location()));
            }
            for split_td in td.split() {
                let id = arena.alloc(split_td);
                out.push(id);
            }
        } else {
            out.push(tid);
        }
    }
    out
}

fn is_datum(ty: TokenType) -> bool {
    matches!(ty, TokenType::Int | TokenType::Char | TokenType::Str)
}

fn split_tokens_by_commas<'a>(
    tokens: &'a [TokenData],
    delim: &str,
) -> Vec<Vec<&'a TokenData>> {
    // Matches Ruby: tokens.slice_when { |t| t.str == str }.map { |ts| ts.reject { |t| t.str == str } }
    let mut groups: Vec<Vec<&'a TokenData>> = Vec::new();
    let mut current: Vec<&'a TokenData> = Vec::new();
    for t in tokens {
        if t.text == delim {
            groups.push(std::mem::take(&mut current));
        } else {
            current.push(t);
        }
    }
    if !current.is_empty() {
        groups.push(current);
    }
    groups
}

fn parse_datum(
    tok: &TokenData,
    to_type: TokenType,
    warnings: &mut WarningSink,
) -> Result<DataLiteral, IogiiError> {
    match tok.ty {
        TokenType::Int => {
            let val = Int::from_decimal_str(&tok.text)
                .ok_or_else(|| IogiiError::new(format!("invalid integer {}", tok.text), Some(tok.location())))?;
            if to_type == TokenType::Str {
                let chars = val
                    .to_string()
                    .bytes()
                    .map(|b| DataLiteral::Scalar(Int::from_i64(b as i64)))
                    .collect();
                Ok(DataLiteral::List(chars))
            } else {
                Ok(DataLiteral::Scalar(val))
            }
        }
        TokenType::Str => {
            let (decoded, rem) = parse_str_codes(&tok.codes);
            if rem == ['"' as u32, 'b' as u32] && decoded.iter().all(|&b| b < 128) {
                warnings.warn(
                    "You have used the raw byte mode on a string that does not contain any binary characters, if you wish to reverse the string instead then add a space before the `b`",
                    Some(tok.location()),
                );
            }
            let elems = decoded
                .into_iter()
                .map(|c| DataLiteral::Scalar(Int::from_i64(c as i64)))
                .collect();
            Ok(DataLiteral::List(elems))
        }
        TokenType::Char => {
            if tok.codes.len() < 2 {
                return Err(IogiiError::new("empty char", Some(tok.location())));
            }
            let x = parse_char(&tok.codes[1..])
                .map_err(|e| IogiiError::new(e, Some(tok.location())))?;
            if to_type == TokenType::Str {
                Ok(DataLiteral::List(vec![DataLiteral::Scalar(Int::from_i64(
                    x as i64,
                ))]))
            } else {
                Ok(DataLiteral::Scalar(Int::from_i64(x as i64)))
            }
        }
        _ => unreachable!(),
    }
}

fn parse_list(
    tokens: &[&TokenData],
    depth: usize,
    to_type: TokenType,
    warnings: &mut WarningSink,
) -> Result<DataLiteral, IogiiError> {
    if depth == 0 {
        if tokens.is_empty() {
            return Err(IogiiError::new("found \", ,\" invalid data format", None));
        }
        parse_datum(tokens[0], to_type, warnings)
    } else {
        let delim = ",".repeat(depth);
        let owned: Vec<TokenData> = tokens.iter().map(|&t| t.clone()).collect();
        let groups = split_tokens_by_commas(&owned, &delim);
        let mut out = Vec::with_capacity(groups.len());
        for group in groups {
            out.push(parse_list(&group, depth - 1, to_type, warnings)?);
        }
        Ok(DataLiteral::List(out))
    }
}

fn parse_data(
    arena: &TokenArena,
    tokens: &[TokenId],
    token_ind: usize,
    warnings: &mut WarningSink,
) -> Result<(DataPayload, usize), IogiiError> {
    let mut i = token_ind - 1;
    let mut data_tokens: Vec<TokenData> = Vec::new();
    let mut prev = false;
    while i < tokens.len() {
        let td = arena.get(tokens[i]);
        if is_datum(td.ty) {
            if prev {
                break;
            }
            if i + 1 < tokens.len() && td.ty == TokenType::Int {
                let next_td = arena.get(tokens[i + 1]);
                if next_td.text.starts_with('~') && next_td.text.ends_with(',') {
                    let mut neg_int = td.clone();
                    neg_int.text = format!("-{}", neg_int.text);
                    neg_int.codes = neg_int.text.chars().map(|c| c as u32).collect();
                    let mut commas = next_td.clone();
                    commas.text = commas.text[1..].to_string();
                    commas.codes = commas.text.chars().map(|c| c as u32).collect();
                    commas.ty = TokenType::Commas;
                    data_tokens.push(neg_int);
                    data_tokens.push(commas);
                    i += 2;
                    prev = false;
                    continue;
                }
            }
            prev = true;
            data_tokens.push(td.clone());
        } else {
            if td.ty != TokenType::Commas {
                break;
            }
            prev = false;
            data_tokens.push(td.clone());
        }
        i += 1;
    }

    let mut depth = data_tokens
        .iter()
        .filter(|t| !is_datum(t.ty))
        .map(|t| t.text.len())
        .max()
        .unwrap_or(0);

    let mut token_type: Option<TokenType> = None;
    for t in &data_tokens {
        if is_datum(t.ty) {
            match token_type {
                None => token_type = Some(t.ty),
                Some(tt) if tt != t.ty => token_type = Some(TokenType::Str),
                _ => {}
            }
        }
    }
    let token_type = token_type.expect("data must contain at least one datum");
    let refs: Vec<&TokenData> = data_tokens.iter().collect();
    let value = parse_list(&refs, depth, token_type, warnings)?;

    let base_type = match token_type {
        TokenType::Str => {
            depth += 1;
            BaseType::Char
        }
        TokenType::Char => BaseType::Char,
        TokenType::Int => BaseType::Int,
        _ => unreachable!(),
    };

    Ok((
        DataPayload {
            value,
            base_type,
            rank: depth,
        },
        i,
    ))
}

fn tokenize_data(
    arena: &mut TokenArena,
    tokens: &[TokenId],
    registers: &HashSet<Vec<u32>>,
    warnings: &mut WarningSink,
) -> Result<Vec<TokenId>, IogiiError> {
    let mut new_tokens = Vec::with_capacity(tokens.len());
    let mut token_ind = 0;
    while token_ind < tokens.len() {
        let tid = tokens[token_ind];
        token_ind += 1;
        let td = arena.get(tid);
        if registers.contains(&td.codes) || !is_datum(td.ty) {
            new_tokens.push(tid);
        } else {
            let orig_ind = token_ind - 1;
            let orig_char = td.char_no;
            let orig_line = td.line_no;
            let (payload, next_ind) = parse_data(arena, tokens, token_ind, warnings)?;
            token_ind = next_ind;
            let joined: String = tokens[orig_ind..token_ind]
                .iter()
                .map(|&id| arena.get(id).text.as_str())
                .collect();
            let joined_raw: Vec<u8> = tokens[orig_ind..token_ind]
                .iter()
                .flat_map(|&id| arena.get(id).raw_bytes.iter().copied())
                .collect();
            let joined_codes: Vec<u32> = tokens[orig_ind..token_ind]
                .iter()
                .flat_map(|&id| arena.get(id).codes.iter().copied())
                .collect();
            let joined_binary = {
                let any_non_ascii_binary = tokens[orig_ind..token_ind].iter().any(|&id| {
                    let td = arena.get(id);
                    td.is_binary && td.raw_bytes.iter().any(|&b| b >= 0x80)
                });
                let any_non_ascii_non_binary = tokens[orig_ind..token_ind].iter().any(|&id| {
                    let td = arena.get(id);
                    !td.is_binary && td.raw_bytes.iter().any(|&b| b >= 0x80)
                });
                if any_non_ascii_binary {
                    true
                } else if any_non_ascii_non_binary {
                    false
                } else {
                    arena.get(tokens[orig_ind]).is_binary
                }
            };
            let joined_byte_coded = tokens[orig_ind..token_ind]
                .iter()
                .any(|&id| arena.get(id).is_byte_coded);
            let mut new_td = TokenData::new(joined, TokenType::Data, orig_char, orig_line);
            new_td.raw_bytes = joined_raw;
            new_td.codes = joined_codes;
            new_td.is_binary = joined_binary;
            new_td.is_byte_coded = joined_byte_coded;
            new_td.data_payload = Some(payload);
            let new_id = arena.alloc(new_td);
            new_tokens.push(new_id);
        }
    }
    Ok(new_tokens)
}

fn is_ancestor(parent: usize, child: Option<usize>, nodes: &[AstNode]) -> bool {
    let Some(c) = child else { return false };
    if parent == c {
        return true;
    }
    nodes[parent]
        .args
        .iter()
        .any(|&arg| is_ancestor(arg, Some(c), nodes))
}

fn route_to_ancestor(parent: usize, child: usize, nodes: &[AstNode]) -> Option<Vec<usize>> {
    if parent == child {
        return Some(vec![parent]);
    }
    for &arg in &nodes[parent].args {
        if let Some(mut route) = route_to_ancestor(arg, child, nodes) {
            route.push(parent);
            return Some(route);
        }
    }
    None
}

struct BuildTreeResult {
    nodes: Vec<AstNode>,
    stack: Vec<usize>,
    deleted: Vec<usize>,
    nimplicits: usize,
    all_lbs: Vec<usize>,
    first_right_curly_brace: Option<usize>,
}

#[allow(clippy::too_many_arguments)]
fn build_tree(
    arena: &mut TokenArena,
    tokens: &mut Vec<TokenId>,
    register_names: &HashSet<Vec<u32>>,
    registers: &mut HashMap<Vec<u32>, usize>,
    input_present: Option<&mut dyn FnMut() -> bool>,
    input_checked: &mut bool,
    initial_last_unmatched: Option<(TokenId, usize)>,
    original_first_right_curly_brace: Option<usize>,
) -> Result<BuildTreeResult, IogiiError> {
    let mut input_present = input_present;
    let reg = registry();
    let mut stack: Vec<usize> = Vec::new();
    let mut lbs: Vec<usize> = Vec::new();
    let mut loop_lbs: Vec<usize> = Vec::new();
    let mut all_lbs: Vec<usize> = Vec::new();
    let mut nodes: Vec<AstNode> = Vec::new();
    let mut deleted: Vec<usize> = Vec::new();
    let mut token_ind: usize = 0;
    let mut nimplicits: usize = 0;
    let mut last_unmatched: Option<(TokenId, usize)> = initial_last_unmatched;
    let has_original_last_unmatched = initial_last_unmatched.is_some();
    let mut first_right_curly_brace: Option<usize> = None;

    let mut cur_t: Option<TokenId>;

    macro_rules! push_node {
        ($node:expr) => {{
            let idx = nodes.len();
            nodes.push($node);
            stack.push(idx);
            idx
        }};
    }

    macro_rules! pop_node {
        () => {{
            if stack.is_empty() {
                nimplicits += 1;
                push_node!(AstNode::new(cur_t, vec![], AstType::ImplicitValue, None, None));
            }
            let top = *stack.last().unwrap();
            if nodes[top].ty == AstType::ImplicitValue {
                let impl_val = if let Some((lu_tid, lu_arg0)) = last_unmatched {
                    if has_original_last_unmatched {
                        arena.get_mut(lu_tid).implicit_used = true;
                    }
                    Some(lu_arg0)
                } else if all_lbs.is_empty()
                    && !{
                        if let Some(f) = input_present.as_deref_mut() {
                            *input_checked = true;
                            f()
                        } else {
                            false
                        }
                    }
                    && original_first_right_curly_brace.is_some()
                {
                    original_first_right_curly_brace
                } else {
                    all_lbs.last().copied()
                };
                nodes[top].impl_idx = impl_val;
            }
            stack.pop().unwrap()
        }};
    }

    macro_rules! peek_node {
        () => {{
            let ans = pop_node!();
            stack.push(ans);
            ans
        }};
    }

    macro_rules! insert_duped {
        ($dup_ind:expr, $positions:expr, $blocks_can_close_now:expr) => {{
            let dup_ind: usize = $dup_ind;
            let t_dup = nodes[dup_ind].token.unwrap();
            if arena.get(t_dup).duped_virtual_tokens.is_none() {
                let mut vtoks = Vec::new();
                let positions: &[usize] = $positions;
                for &p in positions {
                    let (vname, vty) = if p == 0 {
                        ("duped_value", TokenType::VirtualDuped0)
                    } else {
                        ("peek_placeholder", TokenType::VirtualDuped1)
                    };
                    let vid = arena.alloc(TokenData::new(vname.to_string(), vty, None, None));
                    tokens.insert(token_ind, vid);
                    vtoks.push(vid);
                }
                arena.get_mut(t_dup).duped_virtual_tokens = Some(vtoks);
            }
            if let Some(vtoks) = arena.get(t_dup).duped_virtual_tokens.clone() {
                for vid in vtoks {
                    arena.get_mut(vid).duped_ast_node = Some(dup_ind);
                }
            }
            $blocks_can_close_now = false;
        }};
    }

    macro_rules! do_del {
        () => {{
            let top = peek_node!();
            if is_ancestor(top, lbs.last().copied(), &nodes)
                || is_ancestor(top, loop_lbs.last().copied(), &nodes)
            {
                let loc = cur_t.map(|id| arena.get(id).location());
                return Err(IogiiError::new(
                    "cannot delete function arg (it must be used to determine function end)",
                    loc,
                ));
            }
            let d = pop_node!();
            deleted.push(d);
        }};
    }

    while token_ind < tokens.len() {
        let tid = tokens[token_ind];
        cur_t = Some(tid);
        token_ind += 1;
        let mut blocks_can_close_now = true;

        let td_text = arena.get(tid).text.clone();
        let td_codes = arena.get(tid).codes.clone();
        let td_ty = arena.get(tid).ty;
        let td_match = arena.get(tid).matching_bracket;
        let td_sets_var = arena.get(tid).sets_var.clone();

        if register_names.contains(&td_codes) {
            push_node!(AstNode::new(Some(tid), vec![], AstType::VarNode, None, None));
        } else if td_text.starts_with('>') {
            if let Some(mb_tid) = td_match {
                let lb = nodes
                    .iter()
                    .position(|n| n.token == Some(mb_tid))
                    .expect("matching bracket node must exist");
                all_lbs.retain(|&x| x != lb);
                let arg = pop_node!();
                let end_idx = push_node!(AstNode::new(
                    Some(tid),
                    vec![arg],
                    AstType::MatchedEndBracket,
                    Some(lb),
                    None
                ));
                nodes[lb].impl_idx = Some(end_idx);
            } else {
                let arg = pop_node!();
                push_node!(AstNode::new(
                    Some(tid),
                    vec![arg],
                    AstType::UnmatchedEndBracket,
                    None,
                    None
                ));
                last_unmatched = Some((tid, arg));
            }
        } else if td_text == "set" || td_text == "let" {
            let name_tid = tokens[token_ind];
            let name = arena.get(name_tid).text.clone();
            let name_raw = arena.get(name_tid).raw_bytes.clone();
            let name_codes = arena.get(name_tid).codes.clone();
            let name_is_binary = arena.get(name_tid).is_binary;
            token_ind += 1;
            let pk = peek_node!();
            registers.insert(name_codes, pk);
            let arg = pop_node!();
            let mut node = AstNode::new(
                Some(tid),
                vec![arg],
                AstType::IdentityNode,
                None,
                Some(format!("set {}", name)),
            );
            // Match Ruby `"set #{name}"` (UTF-8 literal interpolation): ASCII-only names keep
            // UTF-8 encoding (`\uXXXX`), while non-ASCII names adopt the name token's encoding.
            if name_raw.iter().any(|&b| b >= 0x80) {
                let mut lbl_bytes = b"set ".to_vec();
                lbl_bytes.extend_from_slice(&name_raw);
                node.label_bytes = Some(lbl_bytes);
                node.label_is_binary = name_is_binary;
            }
            push_node!(node);
            if td_text == "let" {
                do_del!();
            }
        } else if td_text == "del" {
            do_del!();
        } else if td_text == "=" {
            let var_name = td_sets_var.expect("= token must have sets_var");
            let pk = peek_node!();
            let var_codes: Vec<u32> = var_name.chars().map(|c| c as u32).collect();
            registers.insert(var_codes, pk);
            let arg = pop_node!();
            push_node!(AstNode::new(
                Some(tid),
                vec![arg],
                AstType::IdentityNode,
                None,
                Some(format!("set {}", var_name))
            ));
        } else if td_ty == TokenType::Data {
            push_node!(AstNode::new(Some(tid), vec![], AstType::DataNode, None, None));
        } else if td_ty == TokenType::Commas {
            return Err(IogiiError::new(
                "commas must follow data or op that can vectorize",
                Some(arena.get(tid).location()),
            ));
        } else if td_ty == TokenType::VirtualDuped0 || td_ty == TokenType::VirtualDuped1 {
            let aty = if td_ty == TokenType::VirtualDuped0 {
                AstType::VirtualDuped0
            } else {
                AstType::VirtualDuped1
            };
            push_node!(AstNode::new(Some(tid), vec![], aty, None, None));
        } else if td_ty == TokenType::Id || td_ty == TokenType::Sym {
            let Some(op) = reg.lookup_op(&td_text) else {
                return Err(IogiiError::new(
                    "unknown op",
                    Some(arena.get(tid).location()),
                ));
            };
            let mut args = Vec::with_capacity(op.parse_nargs);
            for _ in 0..op.parse_nargs {
                args.push(pop_node!());
            }
            args.reverse();

            if op.name == "dup" {
                let idx = push_node!(AstNode::new(
                    Some(tid),
                    args,
                    AstType::IdentityNode,
                    None,
                    None
                ));
                insert_duped!(idx, &[0], blocks_can_close_now);
            } else if op.name == "peek" {
                let idx = push_node!(AstNode::new(
                    Some(tid),
                    args,
                    AstType::IdentityNode,
                    None,
                    None
                ));
                insert_duped!(idx, &[0, 1], blocks_can_close_now);
            } else if op.name == "$" {
                if let Some(&lb) = all_lbs.last() {
                    push_node!(AstNode::new(
                        Some(tid),
                        vec![],
                        AstType::ArgNode,
                        Some(lb),
                        None
                    ));
                } else if input_present.as_deref_mut().is_some_and(|f| {
                    *input_checked = true;
                    f()
                }) {
                    *input_checked = true;
                    let inp_idx = nodes.len();
                    nodes.push(AstNode::new(None, vec![], AstType::InputNode, None, None));
                    push_node!(AstNode::new(
                        Some(tid),
                        vec![],
                        AstType::ArgNode,
                        Some(inp_idx),
                        None
                    ));
                } else {
                    push_node!(AstNode::new(
                        Some(tid),
                        vec![],
                        AstType::ImplicitValue,
                        None,
                        None
                    ));
                }
            } else if op.name == "input" {
                *input_checked = true;
                push_node!(AstNode::new(
                    Some(tid),
                    vec![],
                    AstType::InputNode,
                    None,
                    None
                ));
            } else if op.name == "implicit" {
                push_node!(AstNode::new(
                    Some(tid),
                    vec![],
                    AstType::ImplicitValue,
                    None,
                    None
                ));
            } else if op.block {
                if op.name == "mdup" || op.name == "mpeek" {
                    let idx = push_node!(AstNode::new(
                        Some(tid),
                        args,
                        AstType::MDupOp,
                        None,
                        None
                    ));
                    lbs.push(idx);
                    blocks_can_close_now = false;
                    all_lbs.push(idx);
                } else {
                    let mut n = AstNode::new(Some(tid), args, AstType::LoopOp, None, None);
                    n.is_fold_op = op.name == "foldr" || op.name == "foldr0";
                    let idx = push_node!(n);
                    if td_match.is_none() {
                        loop_lbs.push(idx);
                    }
                    all_lbs.push(idx);
                }
            } else {
                let idx = push_node!(AstNode::new(
                    Some(tid),
                    args,
                    AstType::OpNode,
                    None,
                    None
                ));
                if td_text == "}" && first_right_curly_brace.is_none() {
                    first_right_curly_brace = Some(idx);
                }
            }
        } else {
            panic!("unknown token type {:?}", td_ty);
        }

        // implicitly close meta ops
        while blocks_can_close_now && !lbs.is_empty() {
            let pk = peek_node!();
            if !is_ancestor(pk, lbs.last().copied(), &nodes) {
                break;
            }
            let lb_ind = lbs.pop().unwrap();
            all_lbs.retain(|&x| x != lb_ind);
            let arg = pop_node!();
            let end_idx = push_node!(AstNode::new(
                Some(tid),
                vec![arg],
                AstType::MatchedEndBracket,
                Some(lb_ind),
                None
            ));
            nodes[lb_ind].impl_idx = Some(end_idx);
            let lb_str = arena.get(nodes[lb_ind].token.unwrap()).text.clone();
            if lb_str == "mdup" || lb_str == ";" {
                insert_duped!(lb_ind, &[0], blocks_can_close_now);
            } else if lb_str == "mpeek" || lb_str == "!" {
                insert_duped!(lb_ind, &[0, 1], blocks_can_close_now);
            }
        }

        // implicitly close loops
        while blocks_can_close_now && !loop_lbs.is_empty() {
            let pk = peek_node!();
            let last_loop = *loop_lbs.last().unwrap();
            if pk == last_loop || !is_ancestor(pk, Some(last_loop), &nodes) {
                break;
            }
            if nodes[last_loop].is_fold_op {
                let has_multi_arg = route_to_ancestor(pk, last_loop, &nodes)
                    .map(|route| route.into_iter().any(|n| nodes[n].args.len() > 1))
                    .unwrap_or(false);
                if !has_multi_arg {
                    break;
                }
            }
            let lb_ind = loop_lbs.pop().unwrap();
            all_lbs.retain(|&x| x != lb_ind);
            let arg = pop_node!();
            let end_idx = push_node!(AstNode::new(
                Some(tid),
                vec![arg],
                AstType::MatchedEndBracket,
                Some(lb_ind),
                None
            ));
            nodes[lb_ind].impl_idx = Some(end_idx);
        }
    }

    // touch each element in stack to fill in implicit data
    cur_t = None;
    let stack_len = stack.len();
    let mut final_stack = Vec::with_capacity(stack_len);
    for _ in 0..stack_len {
        final_stack.push(pop_node!());
    }
    final_stack.reverse();

    Ok(BuildTreeResult {
        nodes,
        stack: final_stack,
        deleted,
        nimplicits,
        all_lbs,
        first_right_curly_brace,
    })
}

fn match_brackets(
    arena: &mut TokenArena,
    nodes: &mut [AstNode],
    root: usize,
) -> Result<(), IogiiError> {
    let mut known_non_matchers: HashSet<usize> = HashSet::new();

    loop {
        let mut loop_ops: Vec<usize> = Vec::new();
        let mut end_ops: Vec<usize> = Vec::new();
        let mut loop_options: Vec<Vec<usize>> = Vec::new();

        #[allow(clippy::too_many_arguments)]
        fn get_loop_ops(
            arena: &TokenArena,
            nodes: &[AstNode],
            known_non_matchers: &HashSet<usize>,
            node: usize,
            cur_ends: &[usize],
            loop_ops: &mut Vec<usize>,
            end_ops: &mut Vec<usize>,
            loop_options: &mut Vec<Vec<usize>>,
        ) {
            let is_unmatched_end = nodes[node].ty == AstType::UnmatchedEndBracket
                && !known_non_matchers.contains(&node);
            let mut sub_ends = cur_ends.to_vec();
            if is_unmatched_end {
                sub_ends.push(node);
            }
            for &arg in &nodes[node].args {
                get_loop_ops(
                    arena,
                    nodes,
                    known_non_matchers,
                    arg,
                    &sub_ends,
                    loop_ops,
                    end_ops,
                    loop_options,
                );
            }
            if nodes[node].ty == AstType::LoopOp
                && nodes[node]
                    .token
                    .is_some_and(|tid| arena.get(tid).matching_bracket.is_none())
            {
                loop_ops.push(node);
                loop_options.push(cur_ends.to_vec());
            } else if is_unmatched_end {
                end_ops.push(node);
            }
        }

        get_loop_ops(
            arena,
            nodes,
            &known_non_matchers,
            root,
            &[],
            &mut loop_ops,
            &mut end_ops,
            &mut loop_options,
        );

        let end_options: Vec<Vec<usize>> = end_ops
            .iter()
            .map(|&end_op| {
                loop_options
                    .iter()
                    .enumerate()
                    .filter_map(|(i, opts)| {
                        if opts.contains(&end_op) {
                            Some(loop_ops[i])
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .collect();

        let mut end_matches: HashMap<usize, usize> = HashMap::new();
        let mut loop_matches: HashMap<usize, usize> = HashMap::new();

        // Greedy first pass: right-to-left loop ops, closest available end bracket
        for i in (0..loop_ops.len()).rev() {
            let loop_op = loop_ops[i];
            if let Some(&option) = loop_options[i]
                .iter()
                .rev()
                .find(|e| !end_matches.contains_key(e))
            {
                end_matches.insert(option, loop_op);
                loop_matches.insert(loop_op, option);
            }
        }

        let mut progress = true;
        while progress {
            progress = false;

            for i in 0..loop_ops.len() {
                let loop_op = loop_ops[i];
                if let Some(&cur_end) = loop_matches.get(&loop_op)
                    && let Some(&option) = loop_options[i]
                        .iter()
                        .find(|e| !end_matches.contains_key(e))
                    && option > cur_end
                {
                    progress = true;
                    end_matches.remove(&cur_end);
                    end_matches.insert(option, loop_op);
                    loop_matches.insert(loop_op, option);
                }
            }

            for i in (0..end_ops.len()).rev() {
                let end_op = end_ops[i];
                if let Some(&cur_loop) = end_matches.get(&end_op)
                    && let Some(&option) = end_options[i]
                        .iter()
                        .find(|b| !loop_matches.contains_key(b))
                    && option < cur_loop
                {
                    progress = true;
                    loop_matches.remove(&cur_loop);
                    loop_matches.insert(option, end_op);
                    end_matches.insert(end_op, option);
                }
            }
        }

        let last_comma_end = end_ops.iter().rev().copied().find(|&end_ind| {
            let end_op = &nodes[end_ind];
            end_op.ty == AstType::UnmatchedEndBracket
                && end_op
                    .token
                    .is_some_and(|tid| arena.get(tid).text.contains(','))
                && !known_non_matchers.contains(&end_ind)
        });

        if let Some(end_ind) = last_comma_end {
            let end_tid = nodes[end_ind].token.unwrap();
            let comma_count = arena.get(end_tid).text.matches(',').count();
            let Some(&current_match) = end_matches.get(&end_ind) else {
                return Err(IogiiError::new(
                    "found >, but this end bracket already didn't match a loop op so that `,` is unnecessary",
                    Some(arena.get(end_tid).location()),
                ));
            };
            let end_pos = end_ops.iter().position(|&x| x == end_ind).unwrap();
            let cur_pos = end_options[end_pos]
                .iter()
                .position(|&x| x == current_match)
                .unwrap();
            let new_options = &end_options[end_pos][cur_pos + 1..];
            if comma_count > new_options.len() {
                known_non_matchers.insert(end_ind);
            } else {
                let new_match = new_options[comma_count - 1];
                let loop_tid = nodes[new_match].token.unwrap();
                nodes[end_ind].ty = AstType::MatchedEndBracket;
                arena.get_mut(end_tid).matching_bracket = Some(loop_tid);
                arena.get_mut(loop_tid).matching_bracket = Some(end_tid);
            }
        } else {
            for (loop_ind, end_ind) in loop_matches {
                let end_tid = nodes[end_ind].token.unwrap();
                let loop_tid = nodes[loop_ind].token.unwrap();
                nodes[end_ind].ty = AstType::MatchedEndBracket;
                arena.get_mut(end_tid).matching_bracket = Some(loop_tid);
                arena.get_mut(loop_tid).matching_bracket = Some(end_tid);
            }
            break;
        }
    }

    Ok(())
}

pub struct ParseOutput {
    pub arena: TokenArena,
    pub tokens: Vec<TokenId>,
    pub nodes: Vec<AstNode>,
    pub main_inds: Vec<usize>,
    pub registers: HashMap<Vec<u32>, usize>,
    pub input_checked: bool,
}

pub fn parse_main(
    mut arena: TokenArena,
    tokens: Vec<TokenId>,
    encoding: EncodingMode,
    input_present: &mut dyn FnMut() -> bool,
    input_checked: &mut bool,
    warnings: &mut WarningSink,
) -> Result<ParseOutput, IogiiError> {
    let register_names = get_var_ids_set(&mut arena, &tokens)?;
    let tokens = split_ids(&mut arena, &tokens, &register_names, encoding, warnings);
    let mut tokens = tokenize_data(&mut arena, &tokens, &register_names, warnings)?;

    let mut registers: HashMap<Vec<u32>, usize> = HashMap::new();

    let mut res = build_tree(
        &mut arena,
        &mut tokens,
        &register_names,
        &mut registers,
        None,
        input_checked,
        None,
        None,
    )?;

    if res.nimplicits > 0 {
        let unfinished_extra: usize = res
            .all_lbs
            .iter()
            .map(|&lb| {
                let s = &arena.get(res.nodes[lb].token.unwrap()).text;
                match s.as_str() {
                    ";" | "mdup" => 1,
                    "!" | "mpeek" => 2,
                    _ => 0,
                }
            })
            .sum();

        let nimplicits = res.nimplicits.saturating_sub(unfinished_extra).max(1);
        let last_token_ind = if res.stack.is_empty() {
            tokens.len()
        } else {
            let nrot = (nimplicits - 1).min(res.stack.len() - 1);
            let idx_from_end = res.stack.len() - 1 - nrot;
            let last_token = res.nodes[res.stack[idx_from_end]].token.unwrap();
            let pos = tokens
                .iter()
                .rposition(|&t| t == last_token)
                .expect("last token must exist in tokens");
            let s = &arena.get(last_token).text;
            pos + if s == "let" || s == "set" { 2 } else { 1 }
        };

        *input_checked = true;
        let inp_name = if input_present() { "input" } else { "implicit" };
        let input_tid = arena.alloc(TokenData::new(
            inp_name.to_string(),
            TokenType::Id,
            None,
            None,
        ));

        let mut rotated = Vec::with_capacity(tokens.len() + 1);
        rotated.extend_from_slice(&tokens[last_token_ind..]);
        rotated.push(input_tid);
        rotated.extend_from_slice(&tokens[..last_token_ind]);
        tokens = rotated;

        registers.clear();
        res = build_tree(
            &mut arena,
            &mut tokens,
            &register_names,
            &mut registers,
            None,
            input_checked,
            None,
            None,
        )?;
    }

    let roots: Vec<usize> = res
        .stack
        .iter()
        .chain(res.deleted.iter())
        .copied()
        .collect();
    for si in roots {
        match_brackets(&mut arena, &mut res.nodes, si)?;
    }

    let find_last_unmatched = |nodes: &[AstNode]| -> Option<(TokenId, usize)> {
        nodes.iter().rev().find_map(|n| {
            if n.ty == AstType::UnmatchedEndBracket {
                Some((n.token.unwrap(), n.args[0]))
            } else {
                None
            }
        })
    };

    let last_unmatched = find_last_unmatched(&res.nodes);
    let first_rcb = res.first_right_curly_brace;

    registers.clear();
    res = build_tree(
        &mut arena,
        &mut tokens,
        &register_names,
        &mut registers,
        Some(input_present),
        input_checked,
        last_unmatched,
        first_rcb,
    )?;

    if last_unmatched.is_some() || res.first_right_curly_brace.is_some() {
        let last_unmatched2 = find_last_unmatched(&res.nodes);
        let first_rcb2 = res.first_right_curly_brace;
        registers.clear();
        res = build_tree(
            &mut arena,
            &mut tokens,
            &register_names,
            &mut registers,
            Some(input_present),
            input_checked,
            last_unmatched2,
            first_rcb2,
        )?;
    }

    if let Some(&lb_ind) = res.all_lbs.last() {
        let loc = res.nodes[lb_ind].token.map(|tid| arena.get(tid).location());
        let diag = draw_fns_bytes(&arena, &tokens, &res.nodes);
        let mut msg = b"unterminated function (stack is never rid of extra values again, functions can only return one value)\n".to_vec();
        msg.extend_from_slice(&diag);
        return Err(IogiiError::new_bytes(msg, loc));
    }

    let final_last_unmatched = find_last_unmatched(&res.nodes);
    if final_last_unmatched.is_some() {
        for n in &res.nodes {
            if n.ty == AstType::UnmatchedEndBracket
                && let Some(tid) = n.token
                && !arena.get(tid).implicit_used
            {
                let diag = draw_fns_bytes(&arena, &tokens, &res.nodes);
                let mut msg = b"unmatched bracket // implicit value is set but not used\n".to_vec();
                msg.extend_from_slice(&diag);
                return Err(IogiiError::new_bytes(msg, Some(arena.get(tid).location())));
            }
        }
    } else {
        for i in 0..res.nodes.len() {
            if res.nodes[i].ty == AstType::ImplicitValue && res.nodes[i].impl_idx.is_none() {
                *input_checked = true;
                let inp_idx = res.nodes.len();
                res.nodes.push(AstNode::new(
                    None,
                    vec![],
                    AstType::InputNode,
                    None,
                    None,
                ));
                res.nodes[i].impl_idx = Some(inp_idx);
            }
        }
    }

    Ok(ParseOutput {
        arena,
        tokens,
        nodes: res.nodes,
        main_inds: res.stack,
        registers,
        input_checked: *input_checked,
    })
}
