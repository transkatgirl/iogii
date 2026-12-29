use std::collections::HashSet;

use crate::error::IogiiError;
use crate::ir::IrNode;
use crate::lex::TokenArena;
use crate::ops::{Promote, Way, registry};
use crate::types::{
    BaseType, MatchQuality, TypeSpec, coerce_flags, spec_and_rank_to_str, spec_matches,
    target_type_var_to_type, type_and_rank_to_str,
};

pub fn spec_to_ret(way: &Way, args: &[BaseType]) -> BaseType {
    let reg = registry();
    if reg.ops_using_zero.contains(&way.name)
        && way.mod_level == 0
        && args.first() == Some(&BaseType::Empty)
    {
        return BaseType::Int;
    }
    let t = target_type_var_to_type(&way.arg_types, args, way.ret_type);
    if way.ret_type == TypeSpec::X {
        t.max(BaseType::Int)
    } else {
        t
    }
}

pub fn filter_ways_by_type(ways: &[Way], arg_types: &[BaseType]) -> Vec<Way> {
    if ways.len() == 2
        && ways[0].name == "chunkWhen"
        && ways[1].name == "range"
        && arg_types.contains(&BaseType::Int)
        && arg_types.contains(&BaseType::Char)
    {
        return ways
            .iter()
            .filter(|w| w.name == "chunkWhen")
            .cloned()
            .collect();
    }

    let matchedness: Vec<Vec<MatchQuality>> = ways
        .iter()
        .map(|w| {
            let mut m = spec_matches(&w.arg_types, arg_types);
            m.sort();
            m.reverse();
            m
        })
        .collect();

    let Some(best_match) = matchedness.iter().min() else {
        return Vec::new();
    };
    if best_match.first() == Some(&MatchQuality::NoMatch) {
        return Vec::new();
    }
    ways.iter()
        .enumerate()
        .filter_map(|(i, w)| {
            if &matchedness[i] == best_match {
                Some(w.clone())
            } else {
                None
            }
        })
        .collect()
}

pub fn solve_types(
    arena: &TokenArena,
    ir: &[IrNode],
) -> Result<(Vec<BaseType>, Vec<Vec<Way>>), IogiiError> {
    let n = ir.len();
    let mut queue: Vec<usize> = (0..n).collect();
    let mut deps: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, node) in ir.iter().enumerate() {
        for &a in &node.args {
            deps[a].push(i);
        }
    }
    for d in &mut deps {
        let mut seen = HashSet::new();
        d.retain(|x| seen.insert(*x));
    }

    let mut types: Vec<BaseType> = vec![BaseType::Empty; n];
    let mut nodes_ways: Vec<Vec<Way>> = vec![Vec::new(); n];

    let mut q_idx = 0;
    while q_idx < queue.len() {
        let i = queue[q_idx];
        q_idx += 1;

        let arg_types: Vec<BaseType> = ir[i].args.iter().map(|&a| types[a]).collect();
        let ways = filter_ways_by_type(&ir[i].op.ways, &arg_types);
        let ret_types: Vec<BaseType> = ways.iter().map(|w| spec_to_ret(w, &arg_types)).collect();
        nodes_ways[i] = ways;

        if ret_types.is_empty() {
            continue;
        }
        let first_ret = ret_types[0];
        if ret_types.iter().any(|&rt| rt != first_ret) {
            panic!(
                "ambiguous {} {:?} {:?} {}",
                ir[i].op.name,
                arg_types,
                ret_types,
                ret_types.len()
            );
        }
        if first_ret > types[i] {
            types[i] = first_ret;
            queue.extend_from_slice(&deps[i]);
        } else if first_ret < types[i] {
            panic!("type invariant has been violated");
        }
    }

    for i in 0..n {
        if nodes_ways[i].is_empty() {
            let arg_types: Vec<&str> = ir[i].args.iter().map(|&a| types[a].name()).collect();
            let loc = ir[i].token.map(|tid| arena.get(tid).location());
            return Err(IogiiError::new(
                format!("op is not defined for base types: {}", arg_types.join(" ")),
                loc,
            ));
        }
    }

    Ok((types, nodes_ways))
}

pub fn adjust_ab_ranks(
    way: &Way,
    arg_ranks: &[isize],
    arg_types: &[BaseType],
) -> (Vec<isize>, isize) {
    let mod_arg_ranks = way.mod_arg_ranks();
    let mod_ret_rank = way.mod_ret_rank();
    if !way.arg_types.contains(&TypeSpec::B) {
        return (mod_arg_ranks, mod_ret_rank);
    }

    let zlevel = arg_ranks
        .iter()
        .zip(arg_types.iter())
        .zip(mod_arg_ranks.iter())
        .map(|((&r, &t), &o)| {
            let e = r - o;
            if t == BaseType::Empty { e.max(0) } else { e }
        })
        .chain(std::iter::once(0))
        .max()
        .unwrap();

    let mut lower_a: Option<isize> = None;
    let mut lower_b: Option<isize> = None;
    for (((&sr, &st), &r), &t) in way
        .arg_ranks
        .iter()
        .zip(way.arg_types.iter())
        .zip(arg_ranks.iter())
        .zip(arg_types.iter())
    {
        let l = (!sr + zlevel + way.mod_level - r).min(way.mod_level);
        if st == TypeSpec::A && t != BaseType::Empty {
            lower_a = Some(lower_a.map_or(l, |cur| cur.min(l)));
        } else if st == TypeSpec::B && t != BaseType::Empty {
            lower_b = Some(lower_b.map_or(l, |cur| cur.min(l)));
        }
    }
    let la = lower_a.unwrap_or(0);
    let mut lb = lower_b.unwrap_or(0);
    if la > 0 {
        lb = 0;
    }

    let adj_args = mod_arg_ranks
        .into_iter()
        .zip(way.arg_types.iter())
        .map(|(r, &t)| {
            r - if t == TypeSpec::A { la } else { 0 } - if t == TypeSpec::B { lb } else { 0 }
        })
        .collect();
    let adj_ret = mod_ret_rank
        - if way.ret_type == TypeSpec::A { la } else { 0 }
        - if way.ret_type == TypeSpec::B { lb } else { 0 };

    (adj_args, adj_ret)
}

pub fn excess_ranks(way: &Way, ranks: &[isize], types: &[BaseType]) -> Vec<isize> {
    let coerces = coerce_flags(&way.arg_types, types);
    let coerced_ranks: Vec<isize> = ranks
        .iter()
        .zip(coerces.iter())
        .map(|(&r, &c)| r + if c { 1 } else { 0 })
        .collect();
    let (adj_args, _) = adjust_ab_ranks(way, &coerced_ranks, types);

    coerced_ranks
        .iter()
        .zip(types.iter())
        .zip(adj_args.iter())
        .map(|((&r, &t), &o)| {
            let mut e = r - o;
            if !way.vectorize {
                e = e.min(0);
            }
            if t == BaseType::Empty {
                e = e.max(0);
            }
            e
        })
        .collect()
}

pub fn zip_level(way: &Way, ranks: &[isize], types: &[BaseType]) -> isize {
    excess_ranks(way, ranks, types)
        .into_iter()
        .chain(std::iter::once(0))
        .max()
        .unwrap()
}

pub fn calc_ret_rank(way: &Way, arg_ranks: &[isize], arg_types: &[BaseType]) -> isize {
    let coerces = coerce_flags(&way.arg_types, arg_types);
    let coerced_ranks: Vec<isize> = arg_ranks
        .iter()
        .zip(coerces.iter())
        .map(|(&r, &c)| r + if c { 1 } else { 0 })
        .collect();
    zip_level(way, arg_ranks, arg_types) + adjust_ab_ranks(way, &coerced_ranks, arg_types).1
}

pub fn find_way_by_rank(
    ways: &[Way],
    arg_types: &[BaseType],
    arg_ranks: &[isize],
    tok_str: &str,
) -> Way {
    match ways.len() {
        1 => ways[0].clone(),
        2 => {
            let commas = tok_str.matches(',').count() as isize;
            let (overload, nonoverload) = if ways[0].is_overload() {
                (&ways[0], &ways[1])
            } else {
                (&ways[1], &ways[0])
            };

            let reg = registry();
            if commas > 0
                && let Some(first_ch) = tok_str.chars().next()
                && reg.no_comma_overloads.contains(&first_ch.to_string())
            {
                return nonoverload.clone();
            }

            let excess = excess_ranks(overload, arg_ranks, arg_types);
            let use_overload = excess
                .iter()
                .zip(overload.stars.iter())
                .zip(overload.arg_ranks.iter())
                .any(|((&e, &star), &r)| {
                    if let Some(s) = star {
                        e <= s + if r >= 0 { commas } else { 0 }
                    } else {
                        false
                    }
                });
            if use_overload {
                overload.clone()
            } else {
                nonoverload.clone()
            }
        }
        n => panic!("unexpected number of ways: {}", n),
    }
}

fn assert_valid_way(
    arena: &TokenArena,
    way: &Way,
    node: &IrNode,
    arg_types: &[BaseType],
    arg_ranks: &[isize],
) -> Result<(), IogiiError> {
    let excess = excess_ranks(way, arg_ranks, arg_types);
    let mod_arg_ranks = way.mod_arg_ranks();
    for (i, &e) in excess.iter().enumerate() {
        let forbidden = e < 0
            && (way.promote == Promote::Disallow
                || (way.promote == Promote::NotFirst && i == 0));
        if forbidden {
            let arg_num = if arg_ranks.len() > 1 {
                (i + 1).to_string()
            } else {
                String::new()
            };
            let expecting = spec_and_rank_to_str(way.arg_types[i], mod_arg_ranks[i].max(0) as usize);
            let found = type_and_rank_to_str(arg_types[i], arg_ranks[i].max(0) as usize);
            let loc = node.token.map(|tid| arena.get(tid).location());
            return Err(IogiiError::new(
                format!(
                    "arg{} rank too low and op does not promote\nExpecting: {}, Found: {}",
                    arg_num, expecting, found
                ),
                loc,
            ));
        }
    }

    if !way.can_mod()
        && let Some(tid) = node.token
    {
        let tstr = &arena.get(tid).text;
        if let Some(simpler_str) = tstr.strip_suffix(',')
            && let Some(simpler_op) = registry().lookup_op(simpler_str)
        {
            let filtered = filter_ways_by_type(&simpler_op.ways, arg_types);
            if !filtered.is_empty() {
                let simpler_way = find_way_by_rank(&filtered, arg_types, arg_ranks, simpler_str);
                if &simpler_way == way {
                    return Err(IogiiError::new(
                        "extra , used",
                        Some(arena.get(tid).location()),
                    ));
                }
            }
        }
    }

    Ok(())
}

pub fn solve_ranks(
    arena: &TokenArena,
    ir: &[IrNode],
    types: &[BaseType],
    nodes_ways: &[Vec<Way>],
) -> Result<(Vec<usize>, Vec<Way>), IogiiError> {
    let n = ir.len();
    let mut queue: Vec<usize> = (0..n).collect();
    let mut deps: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, node) in ir.iter().enumerate() {
        for &a in &node.args {
            deps[a].push(i);
        }
    }
    for d in &mut deps {
        let mut seen = HashSet::new();
        d.retain(|x| seen.insert(*x));
    }

    let mut ranks: Vec<isize> = vec![0; n];
    let mut nodes_way: Vec<Option<Way>> = vec![None; n];

    let mut q_idx = 0;
    while q_idx < queue.len() {
        let i = queue[q_idx];
        q_idx += 1;

        let arg_types: Vec<BaseType> = ir[i].args.iter().map(|&a| types[a]).collect();
        let arg_ranks: Vec<isize> = ir[i].args.iter().map(|&a| ranks[a]).collect();
        let tok_str = ir[i]
            .token
            .map(|tid| arena.get(tid).text.as_str())
            .unwrap_or("");

        let way = find_way_by_rank(&nodes_ways[i], &arg_types, &arg_ranks, tok_str);
        let result_rank = calc_ret_rank(&way, &arg_ranks, &arg_types);
        nodes_way[i] = Some(way);

        if result_rank > 100 {
            let loc = ir[i].token.map(|tid| arena.get(tid).location());
            return Err(IogiiError::new(
                "cannot construct the infinite type\n(the rank of values in the circular part of this program would need to be infinite, resulting from something like rank = rank + 1)",
                loc,
            ));
        } else if result_rank > ranks[i] {
            ranks[i] = result_rank;
            queue.extend_from_slice(&deps[i]);
        } else if result_rank < ranks[i] {
            panic!("rank invariant has been violated");
        }
    }

    let final_ways: Vec<Way> = nodes_way.into_iter().map(|w| w.unwrap()).collect();

    for i in 0..n {
        let arg_types: Vec<BaseType> = ir[i].args.iter().map(|&a| types[a]).collect();
        let arg_ranks: Vec<isize> = ir[i].args.iter().map(|&a| ranks[a]).collect();
        assert_valid_way(arena, &final_ways[i], &ir[i], &arg_types, &arg_ranks)?;
    }

    let usize_ranks = ranks.into_iter().map(|r| r as usize).collect();
    Ok((usize_ranks, final_ways))
}
