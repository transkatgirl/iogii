use std::io::Write;

use crate::encoding::EncodingMode;
use crate::error::{IogiiError, WarningSink};
use crate::ir::Ir2Node;
use crate::lex::{DataLiteral, InputMode, lex};
use crate::run::{InputSource, does_source_use_input, gen_graph};
use crate::types::type_and_rank_to_str;

fn data_literal_to_hs_value(lit: &DataLiteral) -> String {
    match lit {
        DataLiteral::Scalar(i) => format!("(S {})", i),
        DataLiteral::List(items) => {
            let mut s = String::from("(L [");
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    s.push(',');
                }
                s.push_str(&data_literal_to_hs_value(item));
            }
            s.push_str("])");
            s
        }
    }
}

fn codes_to_hs_value(codes: &[i64]) -> String {
    let mut out = String::from("(L [");
    for (idx, &code) in codes.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&format!("(S {})", code));
    }
    out.push_str("])");
    out
}

fn to_engine_main(ir3: &[Ir2Node], offset: usize, input_name: &str, out: &mut String) {
    for node in ir3 {
        let type_str = type_and_rank_to_str(node.base_type, node.rank);
        if node.way.name == "data" {
            let payload = node.way.data_payload.as_ref().unwrap();
            out.push_str(&format!(
                "Data {} {:?}\n",
                data_literal_to_hs_value(&payload.value),
                type_str
            ));
        } else {
            let name = if node.way.name == "input" {
                input_name
            } else {
                node.way.name.as_str()
            };
            let args: Vec<String> = node.args.iter().map(|&i| (i + offset).to_string()).collect();
            out.push_str(&format!(
                "Op {:?} [{}] {} {:?}\n",
                name,
                args.join(", "),
                node.zip_level,
                type_str
            ));
        }
    }
}

pub fn to_engine_to_writer(
    source: &[u8],
    pp_sep: Option<&str>,
    encoding: EncodingMode,
    writer: &mut dyn Write,
    warnings: &mut WarningSink,
) -> Result<(), IogiiError> {
    let header = format!("{}, rustc, encoding={}\n", env!("CARGO_PKG_VERSION"), encoding.name());
    writer
        .write_all(header.as_bytes())
        .and_then(|_| writer.flush())
        .map_err(|e| IogiiError::new(format!("io error: {}", e), None))?;

    let (_, _, input_mode) = lex(source, encoding)?;

    let (possible_inputs, finish, input_name): (Vec<InputSource>, Option<&str>, &str) =
        match input_mode {
            InputMode::RawMode => (
                vec![
                    InputSource::Bytes(b"a".to_vec()),
                    InputSource::Args(vec![b"a".to_vec(), b"b".to_vec()]),
                ],
                Some("rawInputSelector"),
                "rawInput",
            ),
            InputMode::RawLineMode => (
                vec![
                    InputSource::Bytes(b"a\nb".to_vec()),
                    InputSource::Args(vec![b"a\nb".to_vec(), b"a\nb".to_vec()]),
                ],
                Some("rawLineInputSelector"),
                "rawLineInput",
            ),
            InputMode::AutoParseMode => {
                if !does_source_use_input(source, encoding, warnings) {
                    (vec![InputSource::Bytes(vec![])], None, "undefined")
                } else {
                    (
                        vec![
                            InputSource::Bytes(b"1".to_vec()),
                            InputSource::Bytes(b"1 1".to_vec()),
                            InputSource::Bytes(b"1 1\n1".to_vec()),
                            InputSource::Args(vec![b"1 1\n1".to_vec(), b"1 1\n1".to_vec()]),
                            InputSource::Bytes(b"a".to_vec()),
                            InputSource::Bytes(b"a\nb".to_vec()),
                            InputSource::Args(vec![b"a\nb".to_vec(), b"a\nb".to_vec()]),
                            InputSource::Bytes(vec![]),
                        ],
                        Some("autoInputSelector"),
                        "input",
                    )
                }
            }
        };

    let mut output_inds: Vec<usize> = Vec::new();
    let mut offset: usize = 0;

    for fake_input in possible_inputs {
        let mut chunk = String::new();
        match gen_graph(source, fake_input, pp_sep, encoding, warnings, None, None) {
            Ok(graph) => {
                to_engine_main(&graph.ir3, offset, input_name, &mut chunk);
                output_inds.push(graph.ir3_ind + offset);
                offset += graph.ir3.len();
            }
            Err(e) => {
                let msg_bytes = e.format_bytes(warnings.color);
                let codes = encoding.bytes_to_codepoints(&msg_bytes);
                chunk.push_str(&format!("Data {} \"[char]\"\n", codes_to_hs_value(&codes)));
                chunk.push_str(&format!("Op \"error\" [{}] 0 \"int\"\n", offset));
                output_inds.push(offset + 1);
                offset += 2;
            }
        }
        writer
            .write_all(chunk.as_bytes())
            .map_err(|e| IogiiError::new(format!("io error: {}", e), None))?;
    }

    if let Some(fin) = finish {
        let inds: Vec<String> = output_inds.iter().map(|i| i.to_string()).collect();
        let line = format!("Op {:?} [{}] 0 \"\"\n", fin, inds.join(", "));
        writer
            .write_all(line.as_bytes())
            .map_err(|e| IogiiError::new(format!("io error: {}", e), None))?;
    }

    writer
        .flush()
        .map_err(|e| IogiiError::new(format!("io error: {}", e), None))?;
    Ok(())
}

pub fn to_engine(
    source: &[u8],
    pp_sep: Option<&str>,
    encoding: EncodingMode,
    warnings: &mut WarningSink,
) -> Result<String, IogiiError> {
    let mut buf = Vec::new();
    to_engine_to_writer(source, pp_sep, encoding, &mut buf, warnings)?;
    Ok(String::from_utf8(buf).expect("to_engine output is valid UTF-8"))
}
