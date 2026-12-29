# iogii

An unofficial Rust port of the [iogii](https://golfscript.com/iogii/index.html) programming language written by Gemini Neon.

## Building

Requires a Rust toolchain supporting the 2024 edition.

```sh
cargo build --release
```

## Usage

```sh
iogii -v,--version | [-p,--pretty_print] [-e,--engine] <filename.iog> [-- rawargs*]
```

- `-v`, `--version` — Print the application version.
- `-p`, `--pretty_print` — Pretty-print program output.
- `-e`, `--engine` — Emit engine intermediate representation instead of executing.
- `-- rawargs*` — Pass raw command-line arguments as program input instead of reading from standard input.

## Testing

```sh
cargo test
```
