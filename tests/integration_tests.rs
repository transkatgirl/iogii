use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use iogii::bigint::Int;
use iogii::encoding::EncodingMode;
use iogii::error::WarningSink;
use iogii::graphviz::{ast2viz, ast2viz_bytes, ir2viz};
use iogii::infer::{calc_ret_rank, filter_ways_by_type, find_way_by_rank, spec_to_ret};
use iogii::ops::registry;
use iogii::run::{InputSource, eval_limited, gen_graph};
use iogii::to_engine::to_engine;
use iogii::types::BaseType;

fn run_pp(prog: &str, input: &str, max_chars: usize) -> String {
    let mut warnings = WarningSink::capturing();
    let (bytes, err) = eval_limited(
        prog.as_bytes(),
        InputSource::Bytes(input.as_bytes().to_vec()),
        Some(" "),
        max_chars,
        EncodingMode::Utf8,
        &mut warnings,
    );
    let mut found = String::from_utf8_lossy(&bytes).into_owned();
    if let Some(e) = err {
        let msg = e
            .format(false)
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join("\n");
        found.push_str(&msg);
    } else {
        found = found.trim_end().to_string();
    }
    if let Some(w) = warnings.captured
        && !w.is_empty()
    {
        found.push('\n');
        found.push_str(&w);
    }
    found.trim_end_matches('\n').to_string()
}

fn run_raw(prog: &str, input: InputSource) -> String {
    let mut warnings = WarningSink::capturing();
    let (bytes, err) = eval_limited(
        prog.as_bytes(),
        input,
        None,
        100_000,
        EncodingMode::Utf8,
        &mut warnings,
    );
    let mut found = String::from_utf8_lossy(&bytes).into_owned();
    if let Some(e) = err {
        let msg = e
            .format(false)
            .lines()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join("\n");
        found.push_str(&msg);
    }
    found
}

#[test]
fn test_bigint_arithmetic_and_floor_div() {
    // Check floor division & modulo across all sign combinations (small & big)
    let pairs = [
        (7i64, 2i64, 3i64, 1i64),
        (-7, 2, -4, 1),
        (7, -2, -4, -1),
        (-7, -2, 3, -1),
        (-1, 3, -1, 2),
        (1, -2, -1, -1),
        (0, 5, 0, 0),
        (0, -5, 0, 0),
        (6, -2, -3, 0),
        (-3, -2, 1, -1),
        (1, -2, -1, -1),
    ];
    for (a, b, q, r) in pairs {
        let ia = Int::from_i64(a);
        let ib = Int::from_i64(b);
        assert_eq!(ia.div_floor(&ib), Int::from_i64(q), "{a} / {b}");
        assert_eq!(ia.mod_floor(&ib), Int::from_i64(r), "{a} % {b}");
        assert_eq!(ia.div_floor(&ib).mul(&ib).add(&ia.mod_floor(&ib)), ia);
    }

    // Multi-limb Knuth D tests
    let big1 = Int::from_i64(10).pow_iogii(&Int::from_i64(100));
    let big2 = Int::from_decimal_str("123456789012345678901234567890123456789").unwrap();
    let q = big1.div_floor(&big2);
    let r = big1.mod_floor(&big2);
    assert_eq!(q.mul(&big2).add(&r), big1);
    assert!(r >= Int::zero() && r < big2);

    // Negative multi-limb floor division
    let neg_big1 = big1.neg();
    let nq = neg_big1.div_floor(&big2);
    let nr = neg_big1.mod_floor(&big2);
    assert_eq!(nq.mul(&big2).add(&nr), neg_big1);
    assert!(nr >= Int::zero() && nr < big2);

    // BigInt sqrt
    let s = big1.isqrt().unwrap();
    assert_eq!(s, Int::from_i64(10).pow_iogii(&Int::from_i64(50)));
    let s2 = big1.dec().isqrt().unwrap();
    assert_eq!(s2, s.dec());
    assert!(Int::from_i64(-1).isqrt().is_none());

    // i64::MIN boundary
    let min_i64 = Int::from_i64(i64::MIN);
    let neg_min = min_i64.neg();
    assert_eq!(neg_min.to_string(), "9223372036854775808");
    assert_eq!(neg_min.neg(), min_i64);
    assert_eq!(min_i64.div_floor(&Int::from_i64(-1)), neg_min);
    assert_eq!(min_i64.mod_floor(&Int::from_i64(-1)), Int::zero());
}

#[test]
fn test_ops_types_invariants() {
    // Port of test/ops_types_test.rb
    let reg = registry();
    let types = [BaseType::Empty, BaseType::Int, BaseType::Char];
    let ranks: [isize; 7] = [0, 1, 2, 3, 4, 5, 6];

    let mut op_keys: Vec<String> = Vec::new();
    for k in reg.ops.keys() {
        op_keys.push(k.clone());
        op_keys.push(format!("{},", k));
        op_keys.push(format!("{},,", k));
        op_keys.push(format!("{},,,", k));
    }

    let get_ret = |ways: &[iogii::ops::Way],
                   arg_types: &[BaseType],
                   arg_ranks: &[isize],
                   s: &str|
     -> (Option<BaseType>, Option<isize>) {
        let filtered = filter_ways_by_type(ways, arg_types);
        if filtered.is_empty() {
            (None, None)
        } else {
            let ret_types: Vec<BaseType> =
                filtered.iter().map(|w| spec_to_ret(w, arg_types)).collect();
            let first = ret_types[0];
            assert!(
                ret_types.iter().all(|&rt| rt == first),
                "ambiguous for {} {:?}: {:?}",
                s,
                arg_types,
                ret_types
            );
            let way = find_way_by_rank(&filtered, arg_types, arg_ranks, s);
            let rr = calc_ret_rank(&way, arg_ranks, arg_types);
            (Some(first), Some(rr))
        }
    };

    let is_sorted_types = |v: &[Option<BaseType>]| -> bool {
        let non_none: Vec<BaseType> = v.iter().copied().flatten().collect();
        non_none.windows(2).all(|w| w[0] <= w[1])
    };

    let is_sorted_ranks = |v: &[Option<isize>]| -> bool {
        let non_none: Vec<isize> = v.iter().copied().flatten().collect();
        non_none.windows(2).all(|w| w[0] <= w[1])
    };

    // 1-arg ops
    for k in &op_keys {
        let Some(op) = reg.lookup_op(k) else { continue };
        if op.parse_nargs != 1 {
            continue;
        }
        let mut type_by_t = Vec::new();
        for &t in &types {
            let mut ts = Vec::new();
            let mut rs = Vec::new();
            for &r in &ranks {
                let (rt, rr) = get_ret(&op.ways, &[t], &[r], k);
                ts.push(rt);
                rs.push(rr);
            }
            let uniq_t: Vec<BaseType> = ts.iter().copied().flatten().collect();
            assert!(
                uniq_t.windows(2).all(|w| w[0] == w[1]),
                "{} type changed from rank change: {:?}",
                k,
                ts
            );
            assert!(is_sorted_ranks(&rs), "{} rank invariant failed: {:?}", k, rs);
            type_by_t.push(uniq_t.first().copied());
        }
        assert!(
            is_sorted_types(&type_by_t),
            "{} type invariant failed: {:?}",
            k,
            type_by_t
        );
    }

    // 2/3-arg ops
    for k in &op_keys {
        let Some(op) = reg.lookup_op(k) else { continue };
        if op.name == "peek" || op.name == "mpeek" || op.parse_nargs < 2 {
            continue;
        }
        let mut type_grid = vec![vec![None; 3]; 3];
        for (ti1, &t1) in types.iter().enumerate() {
            for (ti2, &t2) in types.iter().enumerate() {
                let mut rank_grid = vec![vec![None; 7]; 7];
                let mut cell_type: Option<BaseType> = None;
                for (ri1, &r1) in ranks.iter().enumerate() {
                    for (ri2, &r2) in ranks.iter().enumerate() {
                        let (ts, rs) = if op.parse_nargs == 3 {
                            (vec![t1, t2, t2], vec![r1, r2, r2])
                        } else {
                            (vec![t1, t2], vec![r1, r2])
                        };
                        let (rt, rr) = get_ret(&op.ways, &ts, &rs, k);
                        if let Some(rt_val) = rt {
                            if let Some(prev) = cell_type {
                                assert_eq!(
                                    prev, rt_val,
                                    "{} type changed from rank change for {:?} {:?}",
                                    k, ts, rs
                                );
                            } else {
                                cell_type = Some(rt_val);
                            }
                        }
                        rank_grid[ri1][ri2] = rr;
                    }
                }
                type_grid[ti1][ti2] = cell_type;
                for row in &rank_grid {
                    assert!(is_sorted_ranks(row), "{} rank row invariant failed", k);
                }
                for col_i in 0..7 {
                    let col: Vec<Option<isize>> = rank_grid.iter().map(|row| row[col_i]).collect();
                    assert!(is_sorted_ranks(&col), "{} rank col invariant failed", k);
                }
            }
        }
        for row in &type_grid {
            assert!(is_sorted_types(row), "{} type row invariant failed", k);
        }
        for col_i in 0..3 {
            let col: Vec<Option<BaseType>> = type_grid.iter().map(|row| row[col_i]).collect();
            assert!(is_sorted_types(&col), "{} type col invariant failed", k);
        }
    }
}

#[test]
fn test_op_examples() {
    let reg = registry();
    for (names, examples) in &reg.op_examples {
        for ex in examples {
            let Some((prog, expected)) = ex.split_once("->") else {
                continue;
            };
            let prog = prog.trim();
            let expected = expected.trim();
            if let Some(prefix) = expected.strip_suffix("...") {
                let got = run_pp(prog, "", prefix.chars().count());
                assert_eq!(got, prefix, "op example {} ({})", names, prog);
            } else if let Some((left, right)) = expected.split_once("...") {
                let full = run_pp(prog, "", 1000);
                let got = format!(
                    "{}...{}",
                    &full[..left.len()],
                    &full[full.len().saturating_sub(right.len())..]
                );
                assert_eq!(got, expected, "op example {} ({})", names, prog);
            } else {
                let got = run_pp(prog, "", 1000);
                assert_eq!(got, expected, "op example {} ({})", names, prog);
            }
        }
    }
}

#[test]
fn test_classic_examples() {
    // Hello World
    assert_eq!(
        run_raw("\"Hello, world!", InputSource::Bytes(vec![])),
        "Hello, world!"
    );

    // Fibonacci
    assert_eq!(
        run_raw("ke;1c+", InputSource::Bytes(b"10".to_vec())),
        "1\n1\n2\n3\n5\n8\n13\n21\n34\n55\n"
    );

    // Primes
    assert_eq!(
        run_raw("}):;r(}t%.v", InputSource::Bytes(b"25".to_vec())),
        "2\n3\n5\n7\n11\n13\n17\n19\n23\n"
    );

    // Pi to 100 decimal places (tests BigInt + deep foldr!)
    assert_eq!(
        run_raw("m333};*2*)/2HH2*+>'.Z*", InputSource::Bytes(vec![])),
        "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679"
    );

    // FizzBuzz (1..100)
    let fb = run_raw("2H}\"FizzBuzz\"R4#]3,5R%n*uX", InputSource::Bytes(vec![]));
    let lines: Vec<&str> = fb.lines().collect();
    assert_eq!(lines.len(), 100);
    assert_eq!(lines[0], "1");
    assert_eq!(lines[2], "Fizz");
    assert_eq!(lines[4], "Buzz");
    assert_eq!(lines[14], "FizzBuzz");
    assert_eq!(lines[99], "Buzz");
}

#[test]
fn test_graphviz() {
    let dots = |src: &str| -> (String, String) {
        let mut ast_dot = String::new();
        let mut ir_dot = String::new();
        let mut warnings = WarningSink::capturing();
        let mut ast_cb = |arena: &iogii::lex::TokenArena, ast: &[iogii::parse::AstNode], inds: &[usize]| {
            ast_dot = ast2viz(arena, ast, inds);
        };
        let mut ir_cb = |ir2: &[iogii::ir::Ir2Node], inds: &[usize]| {
            ir_dot = ir2viz(ir2, inds);
        };
        gen_graph(
            src.as_bytes(),
            InputSource::Bytes(vec![]),
            None,
            EncodingMode::Utf8,
            &mut warnings,
            Some(&mut ast_cb),
            Some(&mut ir_cb),
        )
        .unwrap();
        (ast_dot, ir_dot)
    };

    let well_formed = |dot: &str| {
        assert!(!dot.is_empty());
        assert!(dot.starts_with("digraph {") && dot.trim_end().ends_with('}'));
        assert_eq!(dot.matches('{').count(), dot.matches('}').count());
    };

    let (ast, ir) = dots("5 2 1+*");
    well_formed(&ast);
    well_formed(&ir);
    assert!(ast.contains(r#"[label="+"]"#) && ast.contains(r#"[label="*"]"#));
    assert!(ast.contains(r#"[shape=Msquare] [label="*"]"#));
    assert!(ast.contains("[arrowhead=empty]"));
    assert!(ir.contains(r#"[label="add"]"#) && ir.contains(r#"[label="mult"]"#));
    assert!(ir.contains(r##"fontcolor="#ff6600""##));

    let (ast, ir) = dots("0 iterate 1+ >");
    well_formed(&ast);
    well_formed(&ir);
    assert!(ast.contains(r#"[label="iterate"]"#) && ast.contains(r#"[label=">"]"#));
    assert!(ast.contains("[style=dashed]"));
    assert!(ir.contains(r#"[label="cons"]"#) && ir.contains(r#"[label="repeat"]"#));

    let (ast, ir) = dots("\"abc\"");
    well_formed(&ast);
    well_formed(&ir);
    assert!(ir.contains(r##"fontcolor="#005c99""##));
    assert!(ast.contains(r#"\"abc\""#));
}

#[test]
fn test_engine_codegen() {
    let mut warnings = WarningSink::capturing();
    let ism = to_engine(b"1 2+", None, EncodingMode::Utf8, &mut warnings).unwrap();
    assert!(ism.starts_with(&format!(
        "{}, rustc, encoding=UTF-8\n",
        env!("CARGO_PKG_VERSION")
    )));
    assert!(ism.contains("Data (S 1) \"int\""));
    assert!(ism.contains("Data (S 2) \"int\""));
    assert!(ism.contains("Op \"add\""));
}

#[test]
fn test_cli_behavior() {
    let bin = env!("CARGO_BIN_EXE_iogii");
    let tmp = std::env::temp_dir().join(format!("iogii_cli_test_{}.iog", std::process::id()));
    std::fs::write(&tmp, "1,2,3").unwrap();

    // -v / --version
    for flag in ["-v", "--version"] {
        let out = Command::new(bin)
            .arg(flag)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(out.status.success());
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            format!("{}\n", env!("CARGO_PKG_VERSION"))
        );
    }

    // no args -> usage, exit 1
    let out = Command::new(bin).stdin(Stdio::null()).output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("usage:"));

    // unknown option -> reported + usage, exit 1
    let out = Command::new(bin)
        .args(["-z", tmp.to_str().unwrap()])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("unknown options: -z"));
    assert!(stderr.contains("usage:"));

    // two files -> error, exit 1
    let out = Command::new(bin)
        .args([tmp.to_str().unwrap(), tmp.to_str().unwrap()])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("mustn't give more than one file arg"));

    // missing file -> error, exit 1
    let out = Command::new(bin)
        .arg("test/does_not_exist_xyz.iog")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot read file 'test/does_not_exist_xyz.iog'"));

    // default output vs -p / --pretty_print
    let out = Command::new(bin)
        .arg(tmp.to_str().unwrap())
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "1\n2\n3\n");

    for flag in ["-p", "--pretty_print"] {
        let out = Command::new(bin)
            .args([flag, tmp.to_str().unwrap()])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout), "[1,2,3]\n");
    }

    // Raw args tests
    std::fs::write(&tmp, "succ").unwrap();
    let out = Command::new(bin)
        .args([tmp.to_str().unwrap(), "--", "9", "10"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout), "10\n11\n");

    std::fs::write(&tmp, ",succ").unwrap();
    let out = Command::new(bin)
        .args([tmp.to_str().unwrap(), "--", "9", "10"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout), ":\n21\n");

    std::fs::write(&tmp, "5>+").unwrap();
    let out = Command::new(bin)
        .args([tmp.to_str().unwrap(), "--"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout), "10");

    // Non-blocking stdin when $ is inside a later-matched loop
    std::fs::write(&tmp, "0i1+$+>5k").unwrap();
    let mut child = Command::new(bin)
        .arg(tmp.to_str().unwrap())
        .stdin(Stdio::piped()) // keep stdin open!
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let _keep_stdin_open = child.stdin.take().unwrap();
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success());
            let mut output = String::new();
            use std::io::Read;
            child.stdout.take().unwrap().read_to_string(&mut output).unwrap();
            assert_eq!(output, "0\n1\n3\n7\n15\n");
            break;
        }
        if start.elapsed() > Duration::from_secs(5) {
            let _ = child.kill();
            panic!("TIMEOUT: blocked reading stdin on 0i1+$+>5k");
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    // LANG=iso-8859-1 byte mode test
    std::fs::write(&tmp, "$ len \"\\n\"\n\"♚\" len \"\\n\"\n356 chr \"\\n\"\n").unwrap();
    let mut child = Command::new(bin)
        .arg(tmp.to_str().unwrap())
        .env("LANG", "iso-8859-1")
        .env_remove("LC_ALL")
        .env_remove("LC_CTYPE")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all("♚".as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "3\n3\nd\n");

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn test_stack_safety_stress() {
    // 20,000-element right fold (would overflow normal call stack in debug mode!)
    // sum(1..=20000) = 200010000
    assert_eq!(
        run_pp("m 20000 } +", "", 1000),
        "200010000"
    );

    // 50,000-element drop on zeroPad (tests heap-stacked TailWait + HeadOrDefaultWait!)
    assert_eq!(
        run_pp("1,2,3 z 50000 d h", "", 1000),
        "0"
    );

    // Concat of 10,000 empty strings + "hi"
    assert_eq!(
        run_pp("\"\" R 10000 K \"hi\" J A u", "", 1000),
        "\"hi\""
    );

    // Repeat + drop 50,000 + take 5
    assert_eq!(
        run_pp("1 r 50000 d 5 k", "", 1000),
        "[1,1,1,1,1]"
    );

    // Iterative list ops on 20,000 elements
    assert_eq!(run_pp("20000 } _", "", 1000), "200010000");
    assert_eq!(run_pp("20000 } b h", "", 1000), "20000");
    assert_eq!(run_pp("20000 } l", "", 1000), "20000");
    assert_eq!(run_pp("20000 } s", "", 1000), "20000");

    // Skipping a 10,000-char line via `lines` + `Tail` + `Head`
    assert_eq!(
        run_pp("\"a\" 10000 * \"\\nb\" a p T H", "", 1000),
        "\"b\""
    );

    // Deep heap-trampolined Iterate chains for append, zipn, take, drop, reverse, init
    assert_eq!(run_pp("\"\" I \"a\" a > 3000 G s", "", 1000), "3000");
    assert_eq!(run_pp("1,2,3 I 1+ > 3000 G", "", 1000), "[3001,3002,3003]");
    assert_eq!(run_pp("1,2,3 I 2 k > 3000 G", "", 1000), "[1,2]");
    assert_eq!(run_pp("1,2,3 I 1 d > 3000 G", "", 1000), "[]");
    assert_eq!(run_pp("1,2,3 I b > 3000 G", "", 1000), "[1,2,3]");
    assert_eq!(run_pp("1,2,3 I [ > 3000 G", "", 1000), "[]");

    // Deep heap-trampolined foldr/iterate chains for max, min, equal, lessThan, ifElse, not, sqrt
    assert_eq!(run_pp("m 3000 } x", "", 1000), "3000");
    assert_eq!(run_pp("m 3000 } (,", "", 1000), "0");
    assert_eq!(run_pp("m 3000 } q", "", 1000), "0");
    assert_eq!(run_pp("m 3000 } <", "", 1000), "0");
    assert_eq!(run_pp("m 3000 } y", "", 1000), "3000");
    assert_eq!(run_pp("0 i n > 3000 g", "", 1000), "0");
    assert_eq!(run_pp("100 i u > 3000 g", "", 1000), "1");
    assert_eq!(run_pp("1,2,3 I x > 500 G", "", 1000), "[1,2,3]");
    assert_eq!(run_pp("1,2,3 I 1 2 y > 500 G", "", 1000), "[1,1,1]");
}

#[test]
fn test_warnings_and_errors() {
    // Split id surrounded by whitespace warning
    let out = run_pp("\"abc\" th", "", 1000);
    assert!(out.contains("'b'"), "got: {}", out);
    assert!(
        out.contains("WARNING: 1:7 (th) splitting \"th\" into chars because no op/var by that name, but it is surrounded by whitespace"),
        "got: {}",
        out
    );

    // Raw byte string on ASCII-only warning
    let out = run_pp("\"abc\"b", "", 1000);
    assert!(out.contains("\"abc\""), "got: {}", out);
    assert!(
        out.contains("WARNING: 1:1 (\"abc\"b) You have used the raw byte mode on a string that does not contain any binary characters"),
        "got: {}",
        out
    );

    // Blackhole cycle detection (never crashes native stack!)
    assert_eq!(
        run_pp("ans 0 append tail 1,2,3 + set ans head", "", 1000),
        "stack level too deep"
    );
    assert_eq!(
        run_pp("ans 1,2,3,,5,6,7 + 0,0 cons set ans", "", 1000),
        "[stack level too deep"
    );

    // Non-cyclic infinite recursion (fuzzer reproducer) must return stack overflow cleanly
    assert_eq!(
        run_pp("w H w M F f E", "1 2\n3", 1000),
        "[stack level too deep"
    );

    // Infinite heap trampoline chains must return stack overflow cleanly instead of hanging/OOMing
    assert_eq!(run_pp("m>", "1 2", 1000), "stack level too deep");
    assert_eq!(run_pp("m^", "", 1000), "stack level too deep");
    assert_eq!(run_pp("]F>", "hello", 1000), "[stack level too deep");

    // Static circular dependencies (deterministic location matching Ruby insertion order)
    assert_eq!(
        run_pp("a set a", "", 1000),
        "ERROR: 1:1 (a) direct circular dependency"
    );
    assert_eq!(
        run_pp("a superpad set a", "", 1000),
        "ERROR: direct circular dependency"
    );
    assert_eq!(
        run_pp("r\\ L ! * > ! c ~", "", 1000),
        "ERROR: ?:? (peek_placeholder) direct circular dependency"
    );
    assert_eq!(
        run_pp("> R + implicit >", "", 1000),
        "ERROR: 1:7 (implicit) direct circular dependency"
    );
    assert_eq!(
        run_pp("E|y]>pD\"", "hello world\nfoo bar", 1000),
        "ERROR: ?:? (duped_value) direct circular dependency"
    );

    // Lazy short-circuiting of filter / takeWhile / sortBy when first arg is empty
    assert_eq!(run_pp(";letv", "\n", 1000), "' ' \"\"");
    assert_eq!(run_pp(";eh@FZw", "12", 1000), "[]");
    assert_eq!(
        run_raw("0,0 1000 \"\" I V", InputSource::Bytes(b"1 2".to_vec())),
        "0\n0\n\n"
    );
    assert_eq!(run_pp("nil 5~sqrt j &", "", 1000), "[]");

    // Large transpose with 300+ empty rows must stay stack-safe
    assert_eq!(run_pp("\"\" R 300 K p", "", 1000), "[]");
    assert_eq!(
        run_pp("\"\" R 300 K \"a\" J A p H s", "", 1000),
        "301"
    );

    // to_engine emits 8-branch autoInputSelector even if parse_main errors after consulting input
    let mut warnings = WarningSink::capturing();
    let ism = to_engine(b"+5;", None, EncodingMode::Utf8, &mut warnings).unwrap();
    assert!(ism.contains("Op \"autoInputSelector\" [1, 3, 5, 7, 9, 11, 13, 15] 0 \"\""));

    // Graphviz ruby_inspect_str parity for control chars and Ruby interpolation sequences
    let mut warnings = WarningSink::capturing();
    let mut ast_dot = String::new();
    let mut ast_cb = |arena: &iogii::lex::TokenArena, ast: &[iogii::parse::AstNode], inds: &[usize]| {
        ast_dot = ast2viz(arena, ast, inds);
    };
    gen_graph(
        "\"#{$@\\x07\\x08\\x0b\\x0c\\x1b\\x7f\"".as_bytes(),
        InputSource::Bytes(vec![]),
        None,
        EncodingMode::Utf8,
        &mut warnings,
        Some(&mut ast_cb),
        None,
    )
    .unwrap();
    assert!(ast_dot.contains(r#"\"\#{$@"#), "got: {}", ast_dot);

    // Byte-mode distinct non-ASCII variable names & empty LANG POSIX fallback
    let bin = env!("CARGO_BIN_EXE_iogii");
    let tmp = std::env::temp_dir().join(format!("iogii_bytes_var_{}.iog", std::process::id()));
    std::fs::write(&tmp, b"5 set \x80 6 set \x81 \x80 \x81 +").unwrap();
    let out = Command::new(bin)
        .args(["-p", tmp.to_str().unwrap()])
        .env("LANG", "iso-8859-1")
        .env_remove("LC_ALL")
        .env_remove("LC_CTYPE")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "5\n6\n11\n");

    // Empty locale env falls back to POSIX C / Bytes mode
    std::fs::write(&tmp, b", .").unwrap();
    let mut child = Command::new(bin)
        .arg(tmp.to_str().unwrap())
        .env_remove("LANG")
        .env_remove("LC_ALL")
        .env_remove("LC_CTYPE")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all("é".as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "195\n169\n");

    // UTF-8 streaming lookahead preserves valid UTF-8 following an invalid lead byte
    let mut child = Command::new(bin)
        .arg(tmp.to_str().unwrap())
        .env("LANG", "en_US.UTF-8")
        .env_remove("LC_ALL")
        .env_remove("LC_CTYPE")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"\xE2\xC3\xA9").unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "226\n233\n");

    // UTF-8 pack("U") extended range (0..=0x7FFF_FFFF) & out-of-range errors
    assert_eq!(
        EncodingMode::Utf8.int_to_bytes(&Int::from_i64(0xD800)).unwrap(),
        vec![0xED, 0xA0, 0x80]
    );
    assert_eq!(
        EncodingMode::Utf8.int_to_bytes(&Int::from_i64(0x110000)).unwrap(),
        vec![0xF4, 0x90, 0x80, 0x80]
    );
    assert_eq!(
        EncodingMode::Utf8.int_to_bytes(&Int::from_i64(0x7FFF_FFFF)).unwrap(),
        vec![0xFD, 0xBF, 0xBF, 0xBF, 0xBF, 0xBF]
    );
    assert!(EncodingMode::Utf8.int_to_bytes(&Int::from_i64(-1)).is_err());
    assert!(EncodingMode::Utf8.int_to_bytes(&Int::from_i64(0x8000_0000)).is_err());

    // Invalid / non-UTF-8 locales fall back to Bytes mode (matching Ruby Encoding.default_external)
    std::fs::write(&tmp, "\"é\" s").unwrap();
    for bad_loc in ["bogus", "bogus.UTF-8", "ja_JP.eucJP", "ja_JP.SJIS", "ru_RU.KOI8-R", "C", "POSIX"] {
        let out = Command::new(bin)
            .arg(tmp.to_str().unwrap())
            .env("LANG", bad_loc)
            .env_remove("LC_ALL")
            .env_remove("LC_CTYPE")
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(out.status.success(), "locale {} failed", bad_loc);
        assert_eq!(out.stdout, b"2", "locale {} should use Bytes mode", bad_loc);
    }

    // Raw bytes preserved in error/warning output (UTF-8 invalid-byte fallback & ISO-8859-1 mode)
    std::fs::write(&tmp, b"1,2 '\xE2\x96l\x88").unwrap();
    let out = Command::new(bin)
        .arg(tmp.to_str().unwrap())
        .env("LANG", "en_US.UTF-8")
        .env_remove("LC_ALL")
        .env_remove("LC_CTYPE")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(
        out.stderr,
        b"ERROR: 1:5 ('\xE2) invalid byte sequence in UTF-8 after token\n"
    );

    std::fs::write(&tmp, "'é .").unwrap();
    let out = Command::new(bin)
        .arg(tmp.to_str().unwrap())
        .env("LANG", "iso-8859-1")
        .env_remove("LC_ALL")
        .env_remove("LC_CTYPE")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(out.stderr, b"ERROR: 1:3 (\xA9) unknown op\n");

    std::fs::write(&tmp, b"1 \xFF 2").unwrap();
    let out = Command::new(bin)
        .arg(tmp.to_str().unwrap())
        .env("LANG", "iso-8859-1")
        .env_remove("LC_ALL")
        .env_remove("LC_CTYPE")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(
        out.stderr,
        b"WARNING: 1:3 (\xFF) splitting \"\xFF\" into chars because no op/var by that name, but it is surrounded by whitespace\nERROR: 1:3 (\xFF) unknown op\n"
    );

    // ast2viz escapes raw byte string tokens as \xXX matching Ruby ASCII-8BIT inspect
    let mut warnings = WarningSink::capturing();
    let mut ast_dot = String::new();
    let mut ast_cb = |arena: &iogii::lex::TokenArena, ast: &[iogii::parse::AstNode], inds: &[usize]| {
        ast_dot = ast2viz(arena, ast, inds);
    };
    gen_graph(
        "\"asd█\"b,\"12\".".as_bytes(),
        InputSource::Bytes(vec![]),
        None,
        EncodingMode::Utf8,
        &mut warnings,
        Some(&mut ast_cb),
        None,
    )
    .unwrap();
    assert!(
        ast_dot.contains(r#"[label="\"asd\xE2\x96\x88\"b,\"12\""]"#),
        "got: {}",
        ast_dot
    );

    // Mixed UTF-8 + ASCII-only raw byte string keeps UTF-8 encoding (matching Ruby)
    let mut warnings = WarningSink::capturing();
    let mut ast_dot = String::new();
    let mut ast_cb = |arena: &iogii::lex::TokenArena, ast: &[iogii::parse::AstNode], inds: &[usize]| {
        ast_dot = ast2viz(arena, ast, inds);
    };
    gen_graph(
        "\"é\",\"a\"b".as_bytes(),
        InputSource::Bytes(vec![]),
        None,
        EncodingMode::Utf8,
        &mut warnings,
        Some(&mut ast_cb),
        None,
    )
    .unwrap();
    assert!(
        ast_dot.contains(r#"[label="\"é\",\"a\"b"]"#),
        "got: {}",
        ast_dot
    );

    // ISO-8859-1 ast2viz_bytes preserves raw bytes in set/let labels and 0xA0..=0xFF literals
    let mut warnings = WarningSink::capturing();
    let mut ast_dot_bytes = Vec::new();
    let mut ast_cb = |arena: &iogii::lex::TokenArena, ast: &[iogii::parse::AstNode], inds: &[usize]| {
        ast_dot_bytes = ast2viz_bytes(arena, ast, inds, EncodingMode::Bytes);
    };
    gen_graph(
        b"5 set \x80 \x80",
        InputSource::Bytes(vec![]),
        None,
        EncodingMode::Bytes,
        &mut warnings,
        Some(&mut ast_cb),
        None,
    )
    .unwrap();
    assert_eq!(
        ast_dot_bytes,
        b"digraph {\na0  [label=\"5\"];\na0 -> a1 ;\na1 [shape=Msquare] [label=\"set \\x80\"];\na2 [shape=Msquare] [label=\"\\x80\"];\n}\n"
    );

    let mut warnings = WarningSink::capturing();
    let mut ast_dot_bytes = Vec::new();
    let mut ast_cb = |arena: &iogii::lex::TokenArena, ast: &[iogii::parse::AstNode], inds: &[usize]| {
        ast_dot_bytes = ast2viz_bytes(arena, ast, inds, EncodingMode::Bytes);
    };
    gen_graph(
        b"5 set \xFF \xFF",
        InputSource::Bytes(vec![]),
        None,
        EncodingMode::Bytes,
        &mut warnings,
        Some(&mut ast_cb),
        None,
    )
    .unwrap();
    assert_eq!(
        ast_dot_bytes,
        b"digraph {\na0  [label=\"5\"];\na0 -> a1 ;\na1 [shape=Msquare] [label=\"set \xFF\"];\na2 [shape=Msquare] [label=\"\xFF\"];\n}\n"
    );

    // ISO-8859-1 ast2viz_bytes preserves raw bytes for normal tokens but escapes `"..."b` as ASCII-8BIT
    let mut warnings = WarningSink::capturing();
    let mut ast_dot_bytes = Vec::new();
    let mut ast_cb = |arena: &iogii::lex::TokenArena, ast: &[iogii::parse::AstNode], inds: &[usize]| {
        ast_dot_bytes = ast2viz_bytes(arena, ast, inds, EncodingMode::Bytes);
    };
    gen_graph(
        b"\"\xFF\"b",
        InputSource::Bytes(vec![]),
        None,
        EncodingMode::Bytes,
        &mut warnings,
        Some(&mut ast_cb),
        None,
    )
    .unwrap();
    assert_eq!(
        ast_dot_bytes,
        b"digraph {\na0 [shape=Msquare] [label=\"\\\"\\xFF\\\"b\"];\n}\n"
    );

    let mut warnings = WarningSink::capturing();
    let mut ast_dot_bytes = Vec::new();
    let mut ast_cb = |arena: &iogii::lex::TokenArena, ast: &[iogii::parse::AstNode], inds: &[usize]| {
        ast_dot_bytes = ast2viz_bytes(arena, ast, inds, EncodingMode::Bytes);
    };
    gen_graph(
        b"\"\xFF\"",
        InputSource::Bytes(vec![]),
        None,
        EncodingMode::Bytes,
        &mut warnings,
        Some(&mut ast_cb),
        None,
    )
    .unwrap();
    assert_eq!(
        ast_dot_bytes,
        b"digraph {\na0 [shape=Msquare] [label=\"\\\"\xFF\\\"\"];\n}\n"
    );

    // UTF-8 `set`/`let` with raw-byte string name keeps ASCII-8BIT label escaping
    let mut warnings = WarningSink::capturing();
    let mut ast_dot = String::new();
    let mut ast_cb = |arena: &iogii::lex::TokenArena, ast: &[iogii::parse::AstNode], inds: &[usize]| {
        ast_dot = ast2viz(arena, ast, inds);
    };
    gen_graph(
        "5 set \"é\"b \"é\"b".as_bytes(),
        InputSource::Bytes(vec![]),
        None,
        EncodingMode::Utf8,
        &mut warnings,
        Some(&mut ast_cb),
        None,
    )
    .unwrap();
    assert!(
        ast_dot.contains(r#"[label="set \"\xC3\xA9\"b"]"#)
            && ast_dot.contains(r#"[label="\"\xC3\xA9\"b"]"#),
        "got: {}",
        ast_dot
    );

    // ASCII-only raw-byte strings with control chars keep ASCII-8BIT escaping when first in data,
    // adopt UTF-8 when preceded by a UTF-8 token, and `"set #{name}"` keeps UTF-8 for ASCII-only names
    for (prog, enc, expected_substrs) in [
        (
            b"\"\x01\"b".as_slice(),
            EncodingMode::Utf8,
            vec![r#"[label="\"\x01\"b"]"#],
        ),
        (
            b"\"\x7F\"b".as_slice(),
            EncodingMode::Utf8,
            vec![r#"[label="\"\x7F\"b"]"#],
        ),
        (
            b"\"\x01\"b,1".as_slice(),
            EncodingMode::Utf8,
            vec![r#"[label="\"\x01\"b,1"]"#],
        ),
        (
            b"1,\"\x01\"b".as_slice(),
            EncodingMode::Utf8,
            vec![r#"[label="1,\"\u0001\"b"]"#],
        ),
        (
            b"5 set \"\x01\"b \"\x01\"b".as_slice(),
            EncodingMode::Utf8,
            vec![r#"[label="set \"\u0001\"b"]"#, r#"[label="\"\x01\"b"]"#],
        ),
        (
            b"5 set \"\x01\"b \"\x01\"b".as_slice(),
            EncodingMode::Bytes,
            vec![r#"[label="set \"\u0001\"b"]"#, r#"[label="\"\x01\"b"]"#],
        ),
        (
            b"5 set \"\x01\" \"\x01\"".as_slice(),
            EncodingMode::Bytes,
            vec![r#"[label="set \"\u0001\""]"#, r#"[label="\"\x01\""]"#],
        ),
    ] {
        let mut warnings = WarningSink::capturing();
        let mut ast_dot_bytes = Vec::new();
        let mut ast_cb =
            |arena: &iogii::lex::TokenArena, ast: &[iogii::parse::AstNode], inds: &[usize]| {
                ast_dot_bytes = ast2viz_bytes(arena, ast, inds, enc);
            };
        gen_graph(
            prog,
            InputSource::Bytes(vec![]),
            None,
            enc,
            &mut warnings,
            Some(&mut ast_cb),
            None,
        )
        .unwrap();
        let got = String::from_utf8_lossy(&ast_dot_bytes);
        for sub in expected_substrs {
            assert!(
                got.contains(sub),
                "prog {:?} enc {:?} missing {}: got {}",
                prog,
                enc,
                sub,
                got
            );
        }
    }

    // `get` with negative index forces outer spine of list (matching Ruby `drop(b.value, a)`),
    // while staying lazy in elements
    assert_eq!(run_pp("e t > 1~ g", "", 1000), "stack level too deep");
    assert_eq!(run_pp("5~ u j 1~ g", "", 1000), "0");

    // `lines` forces the first character before yielding the outer cons cell (matching Ruby)
    assert_eq!(
        run_pp("5~ u ., j p N,", "", 1000),
        "ERROR: negative square root"
    );
    assert_eq!(
        run_pp("5~ u ., j p n", "", 1000),
        "[ERROR: negative square root"
    );

    // `-e` embeds ANSI color in `Data` error strings when stderr is a TTY (`warnings.color == true`)
    let mut color_warnings = WarningSink::capturing();
    color_warnings.color = true;
    let ism_color = to_engine(b"'a 'b add", None, EncodingMode::Utf8, &mut color_warnings).unwrap();
    assert!(
        ism_color.contains("Data (L [(S 27),(S 91),(S 51),(S 49),(S 109),(S 69),(S 82),(S 82),(S 79),(S 82),(S 58),(S 32),(S 27),(S 91),(S 48),(S 109),"),
        "got: {}",
        ism_color
    );

    // `-e` writes the version header to stdout before lexing (matching Ruby `to_engine.rb`)
    std::fs::write(&tmp, b"1 \xFF").unwrap();
    let out = Command::new(bin)
        .args(["-e", tmp.to_str().unwrap()])
        .env("LANG", "en_US.UTF-8")
        .env_remove("LC_ALL")
        .env_remove("LC_CTYPE")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        format!("{}, rustc, encoding=UTF-8\n", env!("CARGO_PKG_VERSION"))
    );
    assert_eq!(
        out.stderr,
        b"ERROR: 1:1 (1) invalid byte sequence in UTF-8 after token\n"
    );

    assert_eq!(
        run_raw("version", InputSource::Bytes(vec![])),
        format!("{}, rustc, encoding=UTF-8", env!("CARGO_PKG_VERSION"))
    );
    assert_eq!(
        run_pp("1 _", "", 1000),
        "ERROR: 1:3 (_) arg rank too low and op does not promote\nExpecting: [int], Found: int"
    );

    // Non-printable Unicode codepoints in splitting warnings match Ruby String#inspect
    for (cp_str, expected_esc) in [
        ("\u{2028}", r#""\u2028""#),
        ("\u{2029}", r#""\u2029""#),
        ("\u{FFFF}", r#""\uFFFF""#),
        ("\u{10FFFF}", r#""\u{10FFFF}""#),
    ] {
        let src = format!("1 {} 2", cp_str);
        let got = run_pp(&src, "", 1000);
        assert!(
            got.contains(&format!("splitting {} into chars", expected_esc)),
            "for {:?} got: {}",
            cp_str,
            got
        );
    }

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn test_interactive_raw_io() {
    let bin = env!("CARGO_BIN_EXE_iogii");
    let tmp = std::env::temp_dir().join(format!("iogii_interactive_{}.iog", std::process::id()));
    let prog = r#", # raw mode
"What's your name?\n"
    input
    "Hi, " input "\n" split Head append
    "no one there?"
IfElse "\n""#;
    std::fs::write(&tmp, prog).unwrap();

    let mut child = Command::new(bin)
        .arg(tmp.to_str().unwrap())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    use std::io::{BufRead, BufReader};
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut first_line = String::new();
    // Must receive the prompt BEFORE we write to stdin (proves lazy raw stdin!)
    reader.read_line(&mut first_line).unwrap();
    assert_eq!(first_line, "What's your name?\n");

    {
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(b"Darren\n").unwrap();
    }

    let mut second_line = String::new();
    reader.read_line(&mut second_line).unwrap();
    assert_eq!(second_line, "Hi, Darren\n");

    let status = child.wait().unwrap();
    assert!(status.success());
    let _ = std::fs::remove_file(&tmp);
}

