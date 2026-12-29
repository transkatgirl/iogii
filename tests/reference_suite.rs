use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use iogii::encoding::EncodingMode;
use iogii::error::WarningSink;
use iogii::graphviz::{ast2viz, ir2viz};
use iogii::ops::registry;
use iogii::run::{InputSource, eval_limited, gen_graph};

fn ref_dir() -> Option<PathBuf> {
    let dir = std::env::var("IOGII_REF_DIR").ok()?;
    let p = PathBuf::from(dir);
    if p.is_dir() { Some(p) } else { None }
}

fn collect_all_tests(ref_root: &Path) -> Vec<(String, String, String, String, bool)> {
    let mut tests: Vec<(String, String, String, String, bool)> = Vec::new();

    // 1. test/tests.txt
    let tests_txt = fs::read_to_string(ref_root.join("test/tests.txt")).unwrap();
    for (idx, line) in tests_txt.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("# ") {
            continue;
        }
        let (prog, expected) = line
            .split_once("->")
            .unwrap_or_else(|| panic!("invalid test format at tests.txt line {}", idx + 1));
        let expected = expected.replace("\\n", "\n");
        tests.push((
            prog.trim().to_string(),
            expected.trim().to_string(),
            format!("tests.txt, line {}", idx + 1),
            "777".to_string(),
            false,
        ));
    }

    // 2. docs/* inline (->) and multiline (---) examples
    let mut doc_files: Vec<PathBuf> = fs::read_dir(ref_root.join("docs"))
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    doc_files.sort();

    for file in &doc_files {
        let content_bytes = fs::read(file).unwrap();
        let Ok(content) = String::from_utf8(content_bytes) else {
            continue;
        };
        let fname = file.file_name().unwrap().to_string_lossy();
        for (line_no, line) in content.lines().enumerate() {
            if let Some((left, right)) = line.split_once("->")
                && left.starts_with("    ")
            {
                tests.push((
                    left.trim().to_string(),
                    right.trim().to_string(),
                    format!("docs/{}, line {}", fname, line_no + 1),
                    String::new(),
                    false,
                ));
            }
        }

        // Multiline code blocks containing ---
        let lines: Vec<&str> = content.lines().collect();
        let mut i = 0;
        while i < lines.len() {
            if lines[i].starts_with(' ') {
                let start = i;
                while i < lines.len() && (lines[i].starts_with(' ') || lines[i].is_empty()) {
                    i += 1;
                }
                let block = lines[start..i].join("\n");
                if block.contains("---") {
                    let clean = |s: &str| -> String {
                        s.lines()
                            .map(|l| l.strip_prefix("    ").unwrap_or(l))
                            .collect::<Vec<_>>()
                            .join("\n")
                            .trim()
                            .to_string()
                    };
                    let parts: Vec<&str> = block.splitn(3, "---").collect();
                    let where_loc = format!("docs/{}, line {}", fname, start + 1);
                    if parts.len() == 3 {
                        tests.push((
                            clean(parts[1]),
                            clean(parts[2]),
                            where_loc,
                            clean(parts[0]),
                            true,
                        ));
                    } else if parts.len() == 2 {
                        tests.push((
                            clean(parts[0]),
                            clean(parts[1]),
                            where_loc,
                            String::new(),
                            true,
                        ));
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    // 3. OpExamples
    let reg = registry();
    for (names, examples) in &reg.op_examples {
        for ex in examples {
            if let Some((prog, expected)) = ex.split_once("->") {
                tests.push((
                    prog.trim().to_string(),
                    expected.trim().to_string(),
                    format!("op example: {}", names),
                    String::new(),
                    false,
                ));
            }
        }
    }

    tests
}

#[test]
fn test_all_reference_unit_tests() {
    let Some(ref_root) = ref_dir() else {
        return;
    };
    let tests = collect_all_tests(&ref_root);
    assert!(tests.len() > 400, "expected >400 reference tests, found {}", tests.len());

    let mut failures = Vec::new();
    let mut passed = 0;

    for (prog, mut expected, from, input, no_pp) in tests {
        let mut warnings = WarningSink::capturing();
        let pp_sep = if no_pp { None } else { Some(" ") };

        let orig_expected = expected.clone();
        let (found_raw, err) = if let Some(prefix) = expected.strip_suffix("...") {
            let max_len = prefix.chars().count();
            eval_limited(
                prog.as_bytes(),
                InputSource::Bytes(input.as_bytes().to_vec()),
                pp_sep,
                max_len,
                EncodingMode::Utf8,
                &mut warnings,
            )
        } else {
            eval_limited(
                prog.as_bytes(),
                InputSource::Bytes(input.as_bytes().to_vec()),
                pp_sep,
                1000,
                EncodingMode::Utf8,
                &mut warnings,
            )
        };

        let mut found = String::from_utf8_lossy(&found_raw).into_owned();
        if let Some(e) = err {
            let msg = e
                .format(false)
                .lines()
                .map(|l| l.trim_end())
                .collect::<Vec<_>>()
                .join("\n");
            found.push_str(&msg);
            if let Some(pos) = orig_expected.find("...") {
                let prefix_chars = orig_expected[..pos].chars().count();
                let trunc: String = found.chars().take(prefix_chars).collect();
                found = format!("{}...", trunc);
            }
        } else {
            if let Some(prefix) = orig_expected.strip_suffix("...") {
                expected = prefix.to_string();
            } else if let Some((left, right)) = orig_expected.split_once("...") {
                let left_c = left.chars().count();
                let right_c = right.chars().count();
                let chars: Vec<char> = found.trim_end().chars().collect();
                if chars.len() >= left_c + right_c {
                    let l: String = chars[..left_c].iter().collect();
                    let r: String = chars[chars.len() - right_c..].iter().collect();
                    found = format!("{}...{}", l, r);
                }
            }
            found = found.trim_end().to_string();
        }

        if let Some(w) = warnings.captured
            && !w.is_empty()
            && expected != "Overflow"
        {
            found.push('\n');
            found.push_str(&w);
        }
        found = found.trim_end_matches('\n').to_string();

        let ok = if expected == "RANK ERROR" {
            found.contains("rank too low")
        } else {
            found == expected
        };

        if ok {
            passed += 1;
        } else {
            failures.push(format!(
                "FAIL: {}\nprog: {}\nexpected:\n{:?}\nfound:\n{:?}\n",
                from, prog, expected, found
            ));
        }
    }

    if !failures.is_empty() {
        panic!(
            "{} passed, {} failed:\n{}",
            passed,
            failures.len(),
            failures.into_iter().take(20).collect::<Vec<_>>().join("\n---\n")
        );
    }
    eprintln!("PASS {} reference unit tests!", passed);
}

enum ExInput {
    Single(Vec<u8>),
    Args(Vec<Vec<u8>>),
}

fn read_examples_file(path: &Path) -> Vec<(String, Vec<u8>, ExInput, String)> {
    let raw = fs::read_to_string(path).unwrap();
    let prefixed = format!("\n{}", raw);
    let mut results = Vec::new();
    let mut parts = prefixed.split("\nname:");
    parts.next(); // skip before first name:

    let clean = |s: &str| -> String {
        let s = s.replace("EOL", "");
        if let Some(pos) = s.find("EOF\n") {
            format!("{}{}", &s[..pos], &s[pos + 4..])
        } else {
            s
        }
    };

    for chunk in parts {
        let chunk = chunk.strip_prefix(' ').unwrap_or(chunk);
        let nl = chunk.find('\n').unwrap();
        let name = clean(&chunk[..nl + 1]);
        let rest_all = &chunk[nl + 1..];

        let (rest, expected_raw) = if let Some(pos) = rest_all.find("\noutput: ") {
            (&rest_all[..pos], &rest_all[pos + "\noutput: ".len()..])
        } else if let Some(pos) = rest_all.find("\noutput:") {
            (&rest_all[..pos], &rest_all[pos + "\noutput:".len()..])
        } else {
            panic!("missing output: in {}", name);
        };
        let expected = clean(expected_raw);

        let (prog, input) = if let Some(pos2) = rest.find("\ninput2:") {
            let after2 = &rest[pos2 + "\ninput2:".len()..];
            let input2 = clean(after2.strip_prefix(' ').unwrap_or(after2));
            let before2 = &rest[..pos2];
            if let Some(pos1) = before2.find("\ninput1:") {
                let after1 = &before2[pos1 + "\ninput1:".len()..];
                let input1 = clean(after1.strip_prefix(' ').unwrap_or(after1));
                let prog = clean(&before2[..pos1]);
                (
                    prog,
                    ExInput::Args(vec![input1.into_bytes(), input2.into_bytes()]),
                )
            } else if let Some(pos1) = before2.find("\ninput:") {
                let after1 = &before2[pos1 + "\ninput:".len()..];
                let input1 = clean(after1.strip_prefix(' ').unwrap_or(after1));
                let prog = clean(&before2[..pos1]);
                (
                    prog,
                    ExInput::Args(vec![input1.into_bytes(), input2.into_bytes()]),
                )
            } else {
                let prog = clean(before2);
                (prog, ExInput::Args(vec![input2.into_bytes()]))
            }
        } else if let Some(pos1) = rest.find("\ninput:") {
            let after1 = &rest[pos1 + "\ninput:".len()..];
            let input1 = clean(after1.strip_prefix(' ').unwrap_or(after1));
            let prog = clean(&rest[..pos1]);
            (prog, ExInput::Single(input1.into_bytes()))
        } else {
            (clean(rest), ExInput::Single(Vec::new()))
        };

        results.push((name, prog.into_bytes(), input, expected));
    }

    results
}

#[test]
fn test_all_reference_examples_and_full_tests() {
    let Some(ref_root) = ref_dir() else {
        return;
    };
    let mut tests = read_examples_file(&ref_root.join("web/examples.txt"));
    tests.extend(read_examples_file(&ref_root.join("test/full_tests.txt")));
    assert!(tests.len() >= 50);

    let mut failures = Vec::new();
    let mut passed = 0;

    for (name, prog, input, expected) in tests {
        let mut warnings = WarningSink::capturing();
        let inp = match input {
            ExInput::Single(b) => InputSource::Bytes(b),
            ExInput::Args(a) => InputSource::Args(a),
        };
        let (bytes, err) = eval_limited(&prog, inp, None, 100_000, EncodingMode::Utf8, &mut warnings);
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

        if found == expected {
            passed += 1;
        } else {
            failures.push(format!(
                "FAIL: {}\nprog: {:?}\nexpected:\n{:?}\nfound:\n{:?}",
                name.trim(),
                String::from_utf8_lossy(&prog),
                expected,
                found
            ));
        }
    }

    if !failures.is_empty() {
        panic!(
            "{} passed, {} failed:\n{}",
            passed,
            failures.len(),
            failures.into_iter().take(20).collect::<Vec<_>>().join("\n---\n")
        );
    }
    eprintln!("PASS {} reference examples & full_tests!", passed);
}

#[test]
fn test_reference_shell_fixtures() {
    let Some(ref_root) = ref_dir() else {
        return;
    };
    let bin = env!("CARGO_BIN_EXE_iogii");

    // 1. functional_test
    let func_in = fs::read(ref_root.join("test/functional_input.txt")).unwrap();
    let func_exp = fs::read(ref_root.join("test/functional_expected.txt")).unwrap();
    let mut child = Command::new(bin)
        .arg(ref_root.join("test/functional_prog.iog"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    child.stdin.take().unwrap().write_all(&func_in).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "functional_test stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.stdout, func_exp, "functional_test mismatch");

    // 2. utf8_test
    let utf8_exp = fs::read(ref_root.join("test/utf8_expected.txt")).unwrap();
    let out = Command::new(bin)
        .arg(ref_root.join("test/utf8_prog.iog"))
        .env("LANG", "en_US.UTF-8")
        .env_remove("LC_ALL")
        .env_remove("LC_CTYPE")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(out.status.success(), "utf8_test stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.stdout, utf8_exp, "utf8_test mismatch");

    // 3. lang_bytes_test
    let lb_in = fs::read(ref_root.join("test/lang_bytes_input.txt")).unwrap();
    let lb_exp = fs::read(ref_root.join("test/lang_bytes_expected.txt")).unwrap();
    let mut child = Command::new(bin)
        .arg(ref_root.join("test/lang_bytes_prog.iog"))
        .env("LANG", "iso-8859-1")
        .env_remove("LC_ALL")
        .env_remove("LC_CTYPE")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&lb_in).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "lang_bytes_test stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.stdout, lb_exp, "lang_bytes_test mismatch");
}

#[test]
fn test_reference_graphviz_parity() {
    let Some(ref_root) = ref_dir() else {
        return;
    };

    let cases = [
        ("5 2 1+*", ""),
        ("0 iterate 1+ >", ""),
        ("\"abc\"", ""),
        ("\"#{x}#$y#@z\"", ""),
        ("5: +", ""),
        ("5 4 ] + +", ""),
        ("5 4 ! 1+ + +", ""),
        ("5; 1- +", ""),
        ("5> +*", ""),
        ("5> +*", "2"),
        ("4 set xyz xyz+", ""),
        ("5= A +", ""),
        ("m 1,2,3+) > f 4,5,6+) >", ""),
        ("nil head", ""),
        ("1,2,,3,4 p", ""),
        ("\"é\",\"a\"b", ""),
        ("5 set \"é\"b \"é\"b", ""),
        ("\"\x01\"b", ""),
        ("\"\x7F\"b", ""),
        ("\"\x01\"b,1", ""),
        ("1,\"\x01\"b", ""),
        ("5 set \"\x01\"b \"\x01\"b", ""),
        ("\"\u{2028}\u{2029}\u{FFFF}\u{10FFFF}\"", ""),
    ];

    let rb_script = r#"
require_relative "./run.rb"
require_relative "./graphviz.rb"
require "stringio"
lines = STDIN.binmode.read.split("\0", -1)
out = []
lines.each_slice(2) do |prog, inp|
  ast_dot = ir_dot = ""
  gen_graph(prog.b, StringIO.new(inp || ""),
    ast_cb: ->(a, i) { ast_dot = ast2viz(a, i) },
    ir_cb: ->(r, i) { ir_dot = ir2viz(r, i) })
  out << ast_dot << ir_dot
end
STDOUT.write(out.join("\0"))
"#;

    let mut stdin_payload = Vec::new();
    for (i, (prog, inp)) in cases.iter().enumerate() {
        if i > 0 {
            stdin_payload.push(0);
        }
        stdin_payload.extend_from_slice(prog.as_bytes());
        stdin_payload.push(0);
        stdin_payload.extend_from_slice(inp.as_bytes());
    }

    let mut child = Command::new("ruby")
        .arg("-e")
        .arg(rb_script)
        .current_dir(&ref_root)
        .env("LANG", "en_US.UTF-8")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        use std::io::Write;
        child.stdin.take().unwrap().write_all(&stdin_payload).unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "ruby graphviz failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rb_dots: Vec<&str> = std::str::from_utf8(&out.stdout)
        .unwrap()
        .split('\0')
        .collect();
    assert_eq!(rb_dots.len(), cases.len() * 2);

    for (idx, (prog, inp)) in cases.iter().enumerate() {
        let mut warnings = WarningSink::capturing();
        let mut ast_dot = String::new();
        let mut ir_dot = String::new();
        let mut ast_cb = |arena: &iogii::lex::TokenArena, ast: &[iogii::parse::AstNode], inds: &[usize]| {
            ast_dot = ast2viz(arena, ast, inds);
        };
        let mut ir_cb = |ir2: &[iogii::ir::Ir2Node], inds: &[usize]| {
            ir_dot = ir2viz(ir2, inds);
        };
        gen_graph(
            prog.as_bytes(),
            InputSource::Bytes(inp.as_bytes().to_vec()),
            None,
            EncodingMode::Utf8,
            &mut warnings,
            Some(&mut ast_cb),
            Some(&mut ir_cb),
        )
        .unwrap();

        assert_eq!(ast_dot, rb_dots[idx * 2], "ast2viz mismatch on {:?}", prog);
        assert_eq!(ir_dot, rb_dots[idx * 2 + 1], "ir2viz mismatch on {:?}", prog);
    }
}

#[test]
fn test_reference_full_ops_types_and_graphviz_parity() {
    let Some(ref_root) = ref_dir() else {
        return;
    };

    // 1. Exhaustive ops/types inference table parity against Ruby
    let rb_ops_script = r##"
require_relative "./run.rb"
puts "KEYS:" + Ops.keys.sort.join("\t")
puts "NOCOMMA:" + NoCommaOverloads.uniq.sort.join("\t")
puts "USESZERO:" + OpsUsingZero.uniq.sort.join("\t")

types = [EmptyType, IntType, CharType]
ranks = [0, 1, 2, 3, 4, 5, 6]
op_keys = Ops.keys.sort.flat_map { |k| [k, k + ",", k + ",,", k + ",,,"] }

op_keys.each do |k|
  op = lookup_op(k)
  if !op
    puts "OP:#{k}\tNONE"
    next
  end
  puts "OP:#{k}\t#{op.name}\t#{op.parse_nargs}\t#{op.block ? 1 : 0}"
  next if op.name == "peek" || op.name == "mpeek" || op.parse_nargs == 0
  if op.parse_nargs == 1
    types.each do |t|
      ways = filter_ways_by_type(op.ways, [t])
      if ways.empty?
        puts "R1:#{k}\t#{type_to_str(t)}\tNONE"
      else
        rt = type_to_str(spec_to_ret(ways[0], [t]))
        cells = ranks.map do |r|
          w = find_way_by_rank(ways, [t], [r], k)
          rr = calc_ret_rank(w, [r], [t])
          zl = zip_level(w, [r], [t])
          ex = excess_ranks(w, [r], [t]).join(",")
          co = coerce?(w.arg_types, [t]).map { |b| b ? "1" : "0" }.join(",")
          "#{w.name}|#{rr}|#{zl}|#{ex}|#{co}"
        end
        puts "R1:#{k}\t#{type_to_str(t)}\t#{rt}\t#{cells.join(";")}"
      end
    end
  else
    types.each do |t1|
      types.each do |t2|
        ts = op.parse_nargs == 3 ? [t1, t2, t2] : [t1, t2]
        ways = filter_ways_by_type(op.ways, ts)
        if ways.empty?
          puts "R2:#{k}\t#{type_to_str(t1)}\t#{type_to_str(t2)}\tNONE"
        else
          rt = type_to_str(spec_to_ret(ways[0], ts))
          cells = []
          ranks.each do |r1|
            ranks.each do |r2|
              rs = op.parse_nargs == 3 ? [r1, r2, r2] : [r1, r2]
              w = find_way_by_rank(ways, ts, rs, k)
              rr = calc_ret_rank(w, rs, ts)
              zl = zip_level(w, rs, ts)
              ex = excess_ranks(w, rs, ts).join(",")
              co = coerce?(w.arg_types, ts).map { |b| b ? "1" : "0" }.join(",")
              cells << "#{w.name}|#{rr}|#{zl}|#{ex}|#{co}"
            end
          end
          puts "R2:#{k}\t#{type_to_str(t1)}\t#{type_to_str(t2)}\t#{rt}\t#{cells.join(";")}"
        end
      end
    end
  end
end
"##;

    let out = Command::new("ruby")
        .arg("-e")
        .arg(rb_ops_script)
        .current_dir(&ref_root)
        .env("LANG", "en_US.UTF-8")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "ruby ops dump failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rb_table = String::from_utf8(out.stdout).unwrap();

    // Generate identical table in Rust
    use iogii::infer::{calc_ret_rank, excess_ranks, filter_ways_by_type, find_way_by_rank, spec_to_ret, zip_level};
    use iogii::types::{BaseType, coerce_flags};

    let reg = registry();
    let mut rs_lines: Vec<String> = Vec::new();
    let mut keys: Vec<String> = reg.ops.keys().cloned().collect();
    keys.sort();
    rs_lines.push(format!("KEYS:{}", keys.join("\t")));
    let mut nocomma: Vec<String> = reg.no_comma_overloads.iter().cloned().collect();
    nocomma.sort();
    rs_lines.push(format!("NOCOMMA:{}", nocomma.join("\t")));
    let mut useszero: Vec<String> = reg.ops_using_zero.iter().cloned().collect();
    useszero.sort();
    rs_lines.push(format!("USESZERO:{}", useszero.join("\t")));

    let types = [BaseType::Empty, BaseType::Int, BaseType::Char];
    let ranks: [isize; 7] = [0, 1, 2, 3, 4, 5, 6];
    let op_keys: Vec<String> = keys
        .iter()
        .flat_map(|k| [k.clone(), format!("{},", k), format!("{},,", k), format!("{},,,", k)])
        .collect();

    for k in &op_keys {
        let Some(op) = reg.lookup_op(k) else {
            rs_lines.push(format!("OP:{}\tNONE", k));
            continue;
        };
        rs_lines.push(format!(
            "OP:{}\t{}\t{}\t{}",
            k,
            op.name,
            op.parse_nargs,
            if op.block { 1 } else { 0 }
        ));
        if op.name == "peek" || op.name == "mpeek" || op.parse_nargs == 0 {
            continue;
        }
        if op.parse_nargs == 1 {
            for &t in &types {
                let ways = filter_ways_by_type(&op.ways, &[t]);
                if ways.is_empty() {
                    rs_lines.push(format!("R1:{}\t{}\tNONE", k, t.name()));
                } else {
                    let rt = spec_to_ret(&ways[0], &[t]).name();
                    let cells: Vec<String> = ranks
                        .iter()
                        .map(|&r| {
                            let w = find_way_by_rank(&ways, &[t], &[r], k);
                            let rr = calc_ret_rank(&w, &[r], &[t]);
                            let zl = zip_level(&w, &[r], &[t]);
                            let ex: Vec<String> = excess_ranks(&w, &[r], &[t])
                                .into_iter()
                                .map(|x| x.to_string())
                                .collect();
                            let co: Vec<&str> = coerce_flags(&w.arg_types, &[t])
                                .into_iter()
                                .map(|b| if b { "1" } else { "0" })
                                .collect();
                            format!("{}|{}|{}|{}|{}", w.name, rr, zl, ex.join(","), co.join(","))
                        })
                        .collect();
                    rs_lines.push(format!("R1:{}\t{}\t{}\t{}", k, t.name(), rt, cells.join(";")));
                }
            }
        } else {
            for &t1 in &types {
                for &t2 in &types {
                    let ts = if op.parse_nargs == 3 {
                        vec![t1, t2, t2]
                    } else {
                        vec![t1, t2]
                    };
                    let ways = filter_ways_by_type(&op.ways, &ts);
                    if ways.is_empty() {
                        rs_lines.push(format!("R2:{}\t{}\t{}\tNONE", k, t1.name(), t2.name()));
                    } else {
                        let rt = spec_to_ret(&ways[0], &ts).name();
                        let mut cells = Vec::new();
                        for &r1 in &ranks {
                            for &r2 in &ranks {
                                let rs = if op.parse_nargs == 3 {
                                    vec![r1, r2, r2]
                                } else {
                                    vec![r1, r2]
                                };
                                let w = find_way_by_rank(&ways, &ts, &rs, k);
                                let rr = calc_ret_rank(&w, &rs, &ts);
                                let zl = zip_level(&w, &rs, &ts);
                                let ex: Vec<String> = excess_ranks(&w, &rs, &ts)
                                    .into_iter()
                                    .map(|x| x.to_string())
                                    .collect();
                                let co: Vec<&str> = coerce_flags(&w.arg_types, &ts)
                                    .into_iter()
                                    .map(|b| if b { "1" } else { "0" })
                                    .collect();
                                cells.push(format!(
                                    "{}|{}|{}|{}|{}",
                                    w.name,
                                    rr,
                                    zl,
                                    ex.join(","),
                                    co.join(",")
                                ));
                            }
                        }
                        rs_lines.push(format!(
                            "R2:{}\t{}\t{}\t{}\t{}",
                            k,
                            t1.name(),
                            t2.name(),
                            rt,
                            cells.join(";")
                        ));
                    }
                }
            }
        }
    }

    let rb_lines: Vec<&str> = rb_table.lines().collect();
    assert_eq!(rb_lines.len(), rs_lines.len(), "ops/types line count mismatch");
    for (idx, (rb, rs)) in rb_lines.iter().zip(rs_lines.iter()).enumerate() {
        assert_eq!(rs, rb, "ops/types table mismatch at line {}", idx + 1);
    }
    eprintln!("PASS exhaustive ops/types table parity ({} rows)!", rs_lines.len());

    // 2. Full ast2viz & ir2viz parity across all compiling reference unit tests
    let all_tests = collect_all_tests(&ref_root);
    let rb_viz_script = r#"
require_relative "./run.rb"
require_relative "./graphviz.rb"
require "stringio"
lines = STDIN.binmode.read.split("\0", -1)
out = []
lines.each_slice(2) do |prog, inp|
  $warnings = {}
  ast_dot = ir_dot = ""
  begin
    gen_graph(prog.b, StringIO.new(inp || ""),
      ast_cb: ->(a, i) { ast_dot = ast2viz(a, i) },
      ir_cb: ->(r, i) { ir_dot = ir2viz(r, i) })
    out << "OK" << ast_dot << ir_dot
  rescue IogiiError
    out << "ERR" << "" << ""
  end
end
STDOUT.write(out.join("\0"))
"#;

    let mut payload = Vec::new();
    for (i, (prog, _, _, inp, _)) in all_tests.iter().enumerate() {
        if i > 0 {
            payload.push(0);
        }
        payload.extend_from_slice(prog.as_bytes());
        payload.push(0);
        payload.extend_from_slice(inp.as_bytes());
    }

    let mut child = Command::new("ruby")
        .arg("-e")
        .arg(rb_viz_script)
        .current_dir(&ref_root)
        .env("LANG", "en_US.UTF-8")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        use std::io::Write;
        child.stdin.take().unwrap().write_all(&payload).unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "ruby full graphviz failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rb_parts: Vec<&str> = std::str::from_utf8(&out.stdout).unwrap().split('\0').collect();
    assert_eq!(rb_parts.len(), all_tests.len() * 3);

    let mut ok_count = 0;
    let mut viz_diffs = Vec::new();
    for (idx, (prog, _, from, inp, _)) in all_tests.iter().enumerate() {
        let mut warnings = WarningSink::capturing();
        let mut ast_dot = String::new();
        let mut ir_dot = String::new();
        let mut ast_cb = |arena: &iogii::lex::TokenArena, ast: &[iogii::parse::AstNode], inds: &[usize]| {
            ast_dot = ast2viz(arena, ast, inds);
        };
        let mut ir_cb = |ir2: &[iogii::ir::Ir2Node], inds: &[usize]| {
            ir_dot = ir2viz(ir2, inds);
        };
        let res = gen_graph(
            prog.as_bytes(),
            InputSource::Bytes(inp.as_bytes().to_vec()),
            None,
            EncodingMode::Utf8,
            &mut warnings,
            Some(&mut ast_cb),
            Some(&mut ir_cb),
        );
        let rb_status = rb_parts[idx * 3];
        if rb_status == "OK" {
            if let Err(e) = res {
                viz_diffs.push(format!("Rust err on {} ({:?}): {:?}", from, prog, e));
                continue;
            }
            if ast_dot != rb_parts[idx * 3 + 1] {
                viz_diffs.push(format!("ast2viz mismatch on {} ({:?}):\n  rs: {:?}\n  rb: {:?}", from, prog, ast_dot, rb_parts[idx * 3 + 1]));
            }
            if ir_dot != rb_parts[idx * 3 + 2] {
                viz_diffs.push(format!("ir2viz mismatch on {} ({:?}):\n  rs: {:?}\n  rb: {:?}", from, prog, ir_dot, rb_parts[idx * 3 + 2]));
            }
            ok_count += 1;
        } else if res.is_ok() {
            viz_diffs.push(format!("Rust succeeded where Ruby errored on {} ({:?})", from, prog));
        }
    }
    assert!(
        viz_diffs.is_empty(),
        "{} graphviz diffs out of {}:\n{}",
        viz_diffs.len(),
        ok_count,
        viz_diffs.join("\n---\n")
    );
    eprintln!("PASS full graphviz parity on {} compiling reference tests!", ok_count);
}
