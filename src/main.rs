use std::ffi::OsString;
use std::io::{self, BufWriter, IsTerminal, Write};
use std::os::unix::ffi::OsStrExt;
use std::process;

use iogii::encoding::EncodingMode;
use iogii::error::{IogiiError, WarningSink};
use iogii::run::{InputSource, eval_to_writer};
use iogii::to_engine::to_engine_to_writer;

fn usage_error(prog_name: &str) -> IogiiError {
    IogiiError::new(
        format!(
            "usage: {} -v,--version | [-p,--pretty_print] [-e,--engine] <filename.iog> [-- rawargs*]",
            prog_name
        ),
        None,
    )
}

fn run_cli() -> Result<(), IogiiError> {
    let raw_args: Vec<OsString> = std::env::args_os().collect();
    let prog_name = raw_args
        .first()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "iogii".to_string());

    let args_slice = if raw_args.len() > 1 {
        &raw_args[1..]
    } else {
        &[]
    };

    let (opt_args, raw_input_args): (Vec<OsString>, Option<Vec<Vec<u8>>>) =
        if let Some(pos) = args_slice.iter().position(|a| a == "--") {
            let tail = args_slice[pos + 1..]
                .iter()
                .map(|s| s.as_bytes().to_vec())
                .collect();
            (args_slice[..pos].to_vec(), Some(tail))
        } else {
            (args_slice.to_vec(), None)
        };

    let mut remaining: Vec<OsString> = Vec::new();
    let mut show_version = false;
    let mut pretty_print = false;
    let mut engine = false;

    for arg in opt_args {
        match arg.to_str() {
            Some("-v" | "--version") => show_version = true,
            Some("-p" | "--pretty_print") => pretty_print = true,
            Some("-e" | "--engine") => engine = true,
            _ => remaining.push(arg),
        }
    }

    if show_version {
        println!("{}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    if remaining.is_empty() {
        return Err(usage_error(&prog_name));
    }

    let unknown_options: Vec<String> = remaining
        .iter()
        .filter(|a| a.as_bytes().starts_with(b"-"))
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    if !unknown_options.is_empty() {
        eprintln!("unknown options: {}", unknown_options.join(" "));
        return Err(usage_error(&prog_name));
    }

    if remaining.len() > 1 {
        return Err(IogiiError::new("mustn't give more than one file arg", None));
    }

    let filename = &remaining[0];
    let program = std::fs::read(filename).map_err(|e| {
        IogiiError::new(
            format!("cannot read file '{}'\n{}", filename.to_string_lossy(), e),
            None,
        )
    })?;

    let encoding = EncodingMode::from_env();
    let mut warnings = WarningSink::stderr();
    let pp_sep = if pretty_print { Some("\n") } else { None };

    if engine {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        return to_engine_to_writer(&program, pp_sep, encoding, &mut out, &mut warnings);
    }

    let input = match raw_input_args {
        Some(args) => InputSource::Args(args),
        None => InputSource::Stream(Box::new(io::stdin())),
    };

    let is_tty = io::stdout().is_terminal();
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    let res = eval_to_writer(
        &program,
        input,
        pp_sep,
        encoding,
        &mut writer,
        is_tty,
        &mut warnings,
    );
    let _ = writer.flush();
    res
}

fn main() {
    if let Err(e) = run_cli() {
        let color = io::stderr().is_terminal();
        let mut msg = e.format_cli_bytes(color);
        msg.push(b'\n');
        let _ = io::stderr().write_all(&msg);
        process::exit(1);
    }
}
