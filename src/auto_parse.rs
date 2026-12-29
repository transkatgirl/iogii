use crate::bigint::Int;
use crate::encoding::EncodingMode;
use crate::lex::DataLiteral;
use crate::types::BaseType;

/// Split a codepoint sequence into lines matching Ruby's `String#lines.map(&:chomp)`.
/// Note: Ruby's `String#lines` splits on `\n` (keeping `\n` at the end of each line),
/// and `chomp` removes a trailing `\r\n`, `\n`, or `\r`.
fn ruby_lines_chomp(codes: &[i64]) -> Vec<Vec<i64>> {
    if codes.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0;
    for i in 0..codes.len() {
        if codes[i] == 10 {
            let mut end = i;
            if end > start && codes[end - 1] == 13 {
                end -= 1;
            }
            lines.push(codes[start..end].to_vec());
            start = i + 1;
        }
    }
    if start < codes.len() {
        let mut end = codes.len();
        if end > start && codes[end - 1] == 13 {
            end -= 1;
        }
        lines.push(codes[start..end].to_vec());
    }
    lines
}

/// Checks if a line matches Ruby's:
/// `line =~ /^(#{NumRx}#{SepRx})*#{NumRx}?$/ && line.scan(NumRx).all? { |num| num == num.to_i.to_s }`
/// where `SepRx = /, | |,/` and `NumRx = /-*\d+/`.
/// Returns `(is_valid_num_line, parsed_numbers_if_valid)`.
fn try_parse_num_line(line: &[i64]) -> Option<Vec<Int>> {
    let mut nums = Vec::new();
    let mut i = 0;
    let n = line.len();

    while i < n {
        // Must parse a NumRx: /-*\d+/
        let num_start = i;
        while i < n && line[i] == b'-' as i64 {
            i += 1;
        }
        let digits_start = i;
        while i < n && line[i] >= b'0' as i64 && line[i] <= b'9' as i64 {
            i += 1;
        }
        if i == digits_start {
            // No digits matched for NumRx
            return None;
        }
        let neg_count = digits_start - num_start;
        let digit_len = i - digits_start;

        // Check canonical minimal form: `num == num.to_i.to_s`
        // - at most one '-'
        // - no leading zeros unless single '0'
        // - not "-0"
        if neg_count > 1 {
            return None;
        }
        if digit_len > 1 && line[digits_start] == b'0' as i64 {
            return None;
        }
        if neg_count == 1 && digit_len == 1 && line[digits_start] == b'0' as i64 {
            return None;
        }

        let num_str: String = line[num_start..i].iter().map(|&c| c as u8 as char).collect();
        let val = Int::from_decimal_str(&num_str)?;
        nums.push(val);

        // If more characters remain, must consume SepRx: ", " | " " | ","
        if i < n {
            if line[i] == b',' as i64 {
                i += 1;
                if i < n && line[i] == b' ' as i64 {
                    i += 1;
                }
            } else if line[i] == b' ' as i64 {
                i += 1;
            } else {
                return None;
            }
        }
    }

    Some(nums)
}

#[derive(Clone, Debug)]
pub struct ParsedInput {
    pub value: DataLiteral,
    pub base_type: BaseType,
    pub rank: usize,
}

pub fn auto_parse_inputs(raw_inputs: Option<&[Vec<u8>]>, encoding: EncodingMode) -> ParsedInput {
    let Some(inputs) = raw_inputs else {
        return ParsedInput {
            value: DataLiteral::List(vec![]),
            base_type: BaseType::Empty,
            rank: 1,
        };
    };

    let input_lines: Vec<Vec<Vec<i64>>> = inputs
        .iter()
        .map(|bytes| {
            let codes = encoding.bytes_to_codepoints(bytes);
            ruby_lines_chomp(&codes)
        })
        .collect();

    // Check if all lines across all inputs are valid minimal number lines, with at least one number
    let mut parsed_nums: Vec<Vec<Vec<Int>>> = Vec::with_capacity(input_lines.len());
    let mut all_valid = true;
    let mut any_num = false;

    'outer: for arg in &input_lines {
        let mut arg_nums = Vec::with_capacity(arg.len());
        for line in arg {
            match try_parse_num_line(line) {
                Some(nums) => {
                    if !nums.is_empty() {
                        any_num = true;
                    }
                    arg_nums.push(nums);
                }
                None => {
                    all_valid = false;
                    break 'outer;
                }
            }
        }
        parsed_nums.push(arg_nums);
    }

    if all_valid && any_num {
        let mut rank: usize = 3;
        let squeeze_inner = parsed_nums
            .iter()
            .all(|arg| arg.iter().all(|line| line.len() == 1));
        if squeeze_inner {
            rank -= 1;
        }
        let squeeze_mid = parsed_nums.iter().all(|arg| arg.len() == 1);
        if squeeze_mid {
            rank -= 1;
        }
        let squeeze_outer = parsed_nums.len() == 1;
        if squeeze_outer {
            rank -= 1;
        }

        let mut tree: DataLiteral = DataLiteral::List(
            parsed_nums
                .into_iter()
                .map(|arg| {
                    let arg_val = DataLiteral::List(
                        arg.into_iter()
                            .map(|mut line| {
                                if squeeze_inner {
                                    DataLiteral::Scalar(line.remove(0))
                                } else {
                                    DataLiteral::List(
                                        line.into_iter().map(DataLiteral::Scalar).collect(),
                                    )
                                }
                            })
                            .collect(),
                    );
                    if squeeze_mid {
                        match arg_val {
                            DataLiteral::List(mut v) => v.remove(0),
                            _ => unreachable!(),
                        }
                    } else {
                        arg_val
                    }
                })
                .collect(),
        );
        if squeeze_outer {
            tree = match tree {
                DataLiteral::List(mut v) => v.remove(0),
                _ => unreachable!(),
            };
        }

        ParsedInput {
            value: tree,
            base_type: BaseType::Int,
            rank,
        }
    } else {
        let mut rank: usize = 3;
        let squeeze_mid = input_lines.iter().all(|arg| arg.len() == 1);
        if squeeze_mid {
            rank -= 1;
        }
        let squeeze_outer = input_lines.len() == 1;
        if squeeze_outer {
            rank -= 1;
        }

        let mut tree: DataLiteral = DataLiteral::List(
            input_lines
                .into_iter()
                .map(|arg| {
                    let arg_val = DataLiteral::List(
                        arg.into_iter()
                            .map(|line| {
                                DataLiteral::List(
                                    line.into_iter()
                                        .map(|c| DataLiteral::Scalar(Int::from_i64(c)))
                                        .collect(),
                                )
                            })
                            .collect(),
                    );
                    if squeeze_mid {
                        match arg_val {
                            DataLiteral::List(mut v) => v.remove(0),
                            _ => unreachable!(),
                        }
                    } else {
                        arg_val
                    }
                })
                .collect(),
        );
        if squeeze_outer {
            tree = match tree {
                DataLiteral::List(mut v) => v.remove(0),
                _ => unreachable!(),
            };
        }

        ParsedInput {
            value: tree,
            base_type: BaseType::Char,
            rank,
        }
    }
}
