use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use crate::lex::DataPayload;
use crate::types::{BaseType, TypeSpec, type_and_rank_to_str};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Promote {
    Allow,
    Disallow,
    NotFirst,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpImpl {
    // Numeric ops
    Add,
    Sub,
    Mult,
    Div,
    Mod,
    Pow,
    Negate,
    Pred,
    Succ,
    CountTo,
    Wholes,
    Sum,
    Prod,
    // Char ops
    Read,
    ReadAll,
    Ord,
    Chr,
    Str,
    Strip,
    Replicate,
    Join,
    RightJustify,
    Split,
    Words,
    IsCharClass,
    // Generic ops
    Append,
    Reverse,
    Cons,
    Head,
    Just,
    Last,
    Not,
    ConsDefault,
    Transpose,
    Equal,
    Repeat,
    Length,
    Tail,
    Concat,
    Filter,
    TakeWhile,
    Max,
    IfElse,
    PadDefault,
    SetDiff,
    LessThan,
    SortBy,
    ChunkWhen,
    Indices,
    OccurrenceCount,
    Init,
    // Slicing ops
    Drop,
    Get,
    Take,
    Reshape,
    CutAny,
    ScanAny,
    // Folding / stack / special (desugared before runtime)
    Iterate,
    Iterate0,
    Foldr,
    Foldr0,
    Dup,
    MDup,
    Peek,
    MPeek,
    // Low rank overloads
    Uppercase,
    Lowercase,
    Lines,
    CharClass,
    Digits,
    Undigits,
    Abs,
    ToBase,
    FromBase,
    Bits,
    RangeFrom,
    RangeTo,
    Sqrt,
    PowOf10,
    PowOf2,
    SortedSet,
    Range,
    Min,
    // Debugging / internal ops
    Nil,
    Pad,
    Show,
    Type,
    Version,
    Del,
    Let,
    Set,
    Input,
    Implicit,
    Dollar,
    Superpad,
    Id,
    // Substring slicing ops
    CharSubtraction,
    SplitKeepEmpties,
    DropUntilAfterSubstring,
    KeepUntilSubstring,
    GetSubstring,
    DropUntilAfterAnySubstring,
    KeepUntilAnySubstring,
    GetAnySubstring,
    // Intuitive special promotes & idiom
    JoinM,
    RemoveAll,
    // Output formatting
    Unlines,
    Unwords,
    // Dynamic data / input
    Data,
    InputValue,
    InputEmpty,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Way {
    pub name: String,
    pub arg_ranks: Vec<isize>,
    pub ret_rank: isize,
    pub arg_types: Vec<TypeSpec>,
    pub ret_type: TypeSpec,
    pub mod_level: isize,
    pub vectorize: bool,
    pub promote: Promote,
    pub special_reps: Vec<bool>,
    pub stars: Vec<Option<isize>>,
    pub op_impl: OpImpl,
    pub data_payload: Option<DataPayload>,
}

impl Way {
    pub fn mod_arg_ranks(&self) -> Vec<isize> {
        self.arg_ranks
            .iter()
            .map(|&r| if r < 0 { !r + self.mod_level } else { r })
            .collect()
    }

    pub fn mod_ret_rank(&self) -> isize {
        if self.ret_rank < 0 {
            !self.ret_rank + self.mod_level
        } else {
            self.ret_rank
        }
    }

    pub fn can_mod(&self) -> bool {
        self.arg_ranks.iter().any(|&r| r < 0) || self.ret_rank < 0
    }

    pub fn is_overload(&self) -> bool {
        self.stars.iter().any(|s| s.is_some())
    }
}

#[derive(Clone, Debug)]
pub struct Op {
    pub name: String,
    pub parse_nargs: usize,
    pub block: bool,
    pub ways: Vec<Way>,
}

impl Op {
    pub fn dup_mod(&self, mod_level: isize) -> Op {
        if mod_level == 0 && self.ways.iter().any(|w| w.mod_level < 0) {
            let mut r = self.clone();
            r.ways.retain(|w| w.mod_level >= 0);
            return r;
        }
        if mod_level <= 0 {
            return self.clone();
        }
        let mut r = self.clone();
        r.ways.retain(|w| w.can_mod() || w.is_overload());
        for w in &mut r.ways {
            if w.can_mod() {
                w.mod_level += mod_level;
            }
        }
        r
    }
}

pub fn new_op(
    name: &str,
    type_sig: &str,
    block: bool,
    vectorize: bool,
    promote: Promote,
    op_impl: OpImpl,
) -> Op {
    let cleaned = type_sig.replace("->", " ");
    let parts: Vec<&str> = cleaned.split_whitespace().collect();
    let types_str: Vec<&str> = parts
        .iter()
        .map(|s| s.split('_').next().unwrap())
        .collect();

    let all_ranks: Vec<isize> = types_str.iter().map(|s| TypeSpec::spec_rank(s)).collect();
    let all_types: Vec<TypeSpec> = types_str.iter().map(|s| TypeSpec::from_part(s)).collect();

    let (arg_ranks, ret_rank) = if all_ranks.is_empty() {
        (Vec::new(), 0)
    } else {
        (
            all_ranks[..all_ranks.len() - 1].to_vec(),
            *all_ranks.last().unwrap(),
        )
    };
    let (arg_types, ret_type) = if all_types.is_empty() {
        (Vec::new(), TypeSpec::Empty)
    } else {
        (
            all_types[..all_types.len() - 1].to_vec(),
            *all_types.last().unwrap(),
        )
    };

    let special_reps: Vec<bool> = types_str
        .get(..types_str.len().saturating_sub(1))
        .unwrap_or(&[])
        .iter()
        .map(|s| TypeSpec::is_special_rep(s))
        .collect();

    let stars: Vec<Option<isize>> = parts
        .get(..parts.len().saturating_sub(1))
        .unwrap_or(&[])
        .iter()
        .map(|s| {
            s.split_once('_')
                .and_then(|(_, n)| n.chars().next())
                .and_then(|c| c.to_digit(10))
                .map(|d| d as isize)
        })
        .collect();

    let mut mod_level: isize = 0;
    if arg_types.contains(&TypeSpec::AInt) {
        mod_level -= 1;
    }

    let parse_nargs = arg_ranks.len();
    let way = Way {
        name: name.to_string(),
        arg_ranks,
        ret_rank,
        arg_types,
        ret_type,
        mod_level,
        vectorize,
        promote,
        special_reps,
        stars,
        op_impl,
        data_payload: None,
    };

    Op {
        name: name.to_string(),
        parse_nargs,
        block,
        ways: vec![way],
    }
}

pub fn make_data_op(payload: DataPayload) -> Op {
    let sig = type_and_rank_to_str(payload.base_type, payload.rank);
    let mut op = new_op("data", &sig, false, true, Promote::Allow, OpImpl::Data);
    op.ways[0].data_payload = Some(payload);
    op
}

pub fn make_input_op(base_type: BaseType, rank: usize, is_empty: bool) -> Op {
    let name = if is_empty { "inputEmpty" } else { "input" };
    let sig = type_and_rank_to_str(base_type, rank);
    let op_impl = if is_empty {
        OpImpl::InputEmpty
    } else {
        OpImpl::InputValue
    };
    new_op(name, &sig, false, true, Promote::Allow, op_impl)
}

pub fn unlines_way() -> Way {
    Way {
        name: "unlines".to_string(),
        arg_ranks: vec![2],
        ret_rank: 1,
        arg_types: vec![TypeSpec::Char],
        ret_type: TypeSpec::Char,
        mod_level: 0,
        vectorize: false,
        promote: Promote::Disallow,
        special_reps: vec![false],
        stars: vec![None],
        op_impl: OpImpl::Unlines,
        data_payload: None,
    }
}

pub fn unwords_way() -> Way {
    Way {
        name: "unwords".to_string(),
        arg_ranks: vec![2],
        ret_rank: 1,
        arg_types: vec![TypeSpec::Char],
        ret_type: TypeSpec::Char,
        mod_level: 0,
        vectorize: false,
        promote: Promote::Disallow,
        special_reps: vec![false],
        stars: vec![None],
        op_impl: OpImpl::Unwords,
        data_payload: None,
    }
}

pub struct OpRegistry {
    pub ops: HashMap<String, Op>,
    pub no_comma_overloads: HashSet<String>,
    pub ops_using_zero: HashSet<String>,
    pub op_examples: Vec<(String, Vec<String>)>,
}

impl OpRegistry {
    fn build() -> Self {
        let mut reg = Self {
            ops: HashMap::new(),
            no_comma_overloads: HashSet::new(),
            ops_using_zero: HashSet::new(),
            op_examples: Vec::new(),
        };

        // Helper closure-style macro
        macro_rules! mk {
            ($names:expr, $sig:expr, $impl:expr $(, example: $ex:expr)? $(, example2: $ex2:expr)? $(, block: $blk:expr)? $(, vectorize: $vec:expr)? $(, promote: $pro:expr)? $(, uses_zero: $uz:expr)?) => {{
                #[allow(unused_assignments, unused_mut)]
                let mut block = false;
                #[allow(unused_assignments, unused_mut)]
                let mut vectorize = true;
                #[allow(unused_assignments, unused_mut)]
                let mut promote = Promote::Allow;
                #[allow(unused_assignments, unused_mut)]
                let mut uses_zero = false;
                #[allow(unused_mut)]
                let mut examples: Vec<String> = Vec::new();
                $( examples.push($ex.to_string()); )?
                $( examples.push($ex2.to_string()); )?
                $( block = $blk; )?
                $( vectorize = $vec; )?
                $( promote = $pro; )?
                $( uses_zero = $uz; )?
                reg.register($names, $sig, block, vectorize, promote, uses_zero, $impl, examples);
            }};
        }

        // numeric ops
        mk!("+ add", "int x -> x", OpImpl::Add, example: "1 2+ -> 3", example2: "'a 1+ -> 'b'");
        mk!("- sub (^ for char char)", "x int -> x", OpImpl::Sub, example: "5 3- -> 2", example2: "'c 'a ^ -> 2");
        mk!("* mult", "int int -> int", OpImpl::Mult, example: "2 3* -> 6");
        mk!("/ div", "int int -> int", OpImpl::Div, example: "7 2/ -> 3");
        mk!("% mod", "x int -> int", OpImpl::Mod, example: "7 2% -> 1");
        mk!("^ pow", "int int -> int", OpImpl::Pow, example: "2 3^ -> 8");
        mk!("~ negate", "int -> int", OpImpl::Negate, example: "1~ -> -1");
        mk!("( pred", "x -> x", OpImpl::Pred, example: "4( -> 3");
        mk!(") succ", "x -> x", OpImpl::Succ, example: "'a) -> 'b'");
        mk!("} countTo", "int -> [int]", OpImpl::CountTo, example: "3} -> [1,2,3]");
        mk!("{ wholes", "[int]", OpImpl::Wholes, example: "{ -> [0,1,2,...");
        mk!("_ sum", "[int] -> int", OpImpl::Sum, example: "1,2,3,4 _ -> 10", promote: Promote::Disallow);
        mk!(". prod", "[int] -> int", OpImpl::Prod, example: "1,2,3,4 . -> 24", promote: Promote::Disallow);

        // char ops
        mk!("~ read", "[char] -> int", OpImpl::Read, example: "\"23\"~ -> 23");
        mk!("} readAll", "[char] -> [int]", OpImpl::ReadAll, example: "\"1,2 3\"} -> [1,2,3]");
        mk!(". ord", "char -> int", OpImpl::Ord, example: "'d. -> 100");
        mk!("., chr", "int -> char", OpImpl::Chr, example: "100., -> 'd'");
        mk!("` str", "int -> [char]", OpImpl::Str, example: "5` -> \"5\"");
        mk!("` strip", "[achar] -> [achar]", OpImpl::Strip, example: "\" a b\\n\"` -> \"a b\"");
        mk!("* replicate (^, for aint)", "[achar] int -> [achar]", OpImpl::Replicate, example: "\"ab\"3* -> \"ababab\"");
        mk!("* join", "[[achar]] {[achar]} -> [achar]", OpImpl::Join, example: "1,2,3 \" \"* -> \"1 2 3\"");
        mk!("/ rightJustify", "[achar] int -> [achar]", OpImpl::RightJustify, example: "\"hi\" 3 / -> \" hi\"", uses_zero: true);
        mk!("/ split (%, for aint)", "[achar] [achar] -> [[achar]]", OpImpl::Split, example: "\"a..b.c.\" \".\"/ -> [\"a\",\"b\",\"c\"]");
        mk!("_ words", "[achar] -> [[achar]]", OpImpl::Words, example: "\"ab c\\n d\" _ -> [\"ab\",\"c\",\"d\"]");
        mk!("% isCharClass", "char [char] -> int", OpImpl::IsCharClass, example: "\"Hello!\" 'a % -> [0,1,1,1,1,0]");

        // generic ops
        mk!("a append", "[a] [a] -> [a]", OpImpl::Append, example: "\"ab\" \"cd\"a -> \"abcd\"");
        mk!("b backwards reverse", "[a] -> [a]", OpImpl::Reverse, example: "\"abc\" b -> \"cba\"", promote: Promote::Disallow);
        mk!("c cons", "[a] a -> [a]", OpImpl::Cons, example: "1,2 0c -> [0,1,2]");
        mk!("h head", "[a] -> a", OpImpl::Head, example: "\"abc\"h -> 'a'", promote: Promote::Disallow, uses_zero: true);
        mk!("j just", "a -> [a]", OpImpl::Just, example: "1j -> [1]");
        mk!("l last", "[a] -> a", OpImpl::Last, example: "\"abc\"l -> 'c'", promote: Promote::Disallow, uses_zero: true);
        mk!("n not", "a -> int", OpImpl::Not, example: "0,1,2n -> [1,0,0]", promote: Promote::Disallow);
        mk!("o cons0 consDefault", "[a] -> [a]", OpImpl::ConsDefault, example: "\"abc\"o -> \" abc\"", uses_zero: true);
        mk!("p pivot transpose", "[[a]] -> [[a]]", OpImpl::Transpose, example: "\"abc\",\"def\"p -> [\"ad\",\"be\",\"cf\"]", promote: Promote::Disallow, uses_zero: true);
        mk!("q equal", "a a -> int", OpImpl::Equal, example: "1,2,3 1q -> [1,0,0]");
        mk!("r repeat", "a -> [a]", OpImpl::Repeat, example: "1r -> [1,1,1,1,1,1...");
        mk!("s size len length", "[a] -> int", OpImpl::Length, example: "\"abc\"s -> 3", promote: Promote::Disallow);
        mk!("t tail", "[a] -> [a]", OpImpl::Tail, example: "\"abc\"t -> \"bc\"", promote: Promote::Disallow);
        mk!("u unite concat", "[[a]] -> [a]", OpImpl::Concat, example: "\"ab\",\"cd\",\"e\"u -> \"abcde\"", promote: Promote::Disallow);
        mk!("v vet filter", "[a] [b] -> [a]", OpImpl::Filter, example: "\"abcdef\":2%v -> \"ace\"");
        mk!("w while takeWhile", "[a] [b] -> [a]", OpImpl::TakeWhile, example: "\"abc def\":w -> \"abc\"");
        mk!("x max", "a a -> a", OpImpl::Max, example: "\"bc\" \"ad\" x -> \"bd\"");
        mk!("y yesNo ifElse", "b a a -> a", OpImpl::IfElse, example: "0 2 3 y -> 3", example2: "1 2 3 y -> 2", promote: Promote::NotFirst);
        mk!("z zeroPad padDefault", "[a] -> [a]", OpImpl::PadDefault, example: "1,2,3 z -> [1,2,3,0,0,...", uses_zero: true);
        mk!("\\ setDiff", "[a] [a] -> [a]", OpImpl::SetDiff, example: "\"abra\" \"ra\"\\ -> \"ba\"");
        mk!("< lessThan", "a a -> int", OpImpl::LessThan, example: "1,2,3 2< -> [1,0,0]");
        mk!("& sortBy", "[a] [b] -> [a]", OpImpl::SortBy, example: "\"abc\",\"d\":len &, -> [\"d\",\"abc\"]", promote: Promote::Disallow);
        mk!("| chunkWhen", "[a] [b] -> [[a]]", OpImpl::ChunkWhen, example: "\"ab cd e\":| -> [\"ab \",\"cd \",\"e\"]");
        mk!("@ indices", "[a] a -> [int]", OpImpl::Indices, example: "\"abcdc\" 'c @ -> [2,4]");
        mk!("? count occurrenceCount", "[a] -> [int]", OpImpl::OccurrenceCount, example: "\"aardvark\"? -> [0,1,0,0,0,2,1,0]", promote: Promote::Disallow);
        mk!("[ init", "[a] -> [a]", OpImpl::Init, example: "\"abc\" [ -> \"ab\"", promote: Promote::Disallow);

        // slicing ops
        mk!("d drop", "[a] int -> [a]", OpImpl::Drop, example: "\"abc\" 2d -> \"c\"", example2: "\"abc\" \"b\" d -> \"c\"");
        mk!("g get", "[a] int -> a", OpImpl::Get, example: "\"abcd\" 2g -> 'c'", example2: "\"abc\" 'z g -> \"\"", uses_zero: true);
        mk!("k keep take", "{a} int -> [a]", OpImpl::Take, example: "\"abc\" 2k -> \"ab\"", example2: "\"abc\" 'b k -> \"a\"");
        mk!("# reshape", "[a] {int} -> [[a]]", OpImpl::Reshape, example: "\"abcdef\" 2 # -> [\"ab\",\"cd\",\"ef\"]");
        mk!("- cutAny", "[achar] {[[achar]]} -> [[achar]]", OpImpl::CutAny, example: "\"a-b.c\" \".\",\"-\" - -> [\"a\",\"b\",\"c\"]");
        mk!("+ scanAny", "[achar] {[[achar]]} -> [[achar]]", OpImpl::ScanAny, example: "\"a-b.c\" \".\",\"-\" + -> [\"-\",\".\"]");

        // folding ops
        mk!("i iterate", "a -> [a]", OpImpl::Iterate, example: "0 i 1,2,3+ -> [0,1,3,6]", block: true);
        mk!("e expand iterate0", "[a]", OpImpl::Iterate0, example: "e 1,2,3+ -> [1,3,6]", block: true);
        mk!("f foldr", "a -> [a]", OpImpl::Foldr, example: "0 f 1,2,3+ -> 6", block: true);
        mk!("m meld foldr0", "[a]", OpImpl::Foldr0, example: "m 1,2,3+ -> 6", block: true);

        // stack ops
        mk!(": dup", "a -> a", OpImpl::Dup, example: "5: -> 5 5", vectorize: false);
        mk!("; mdup", "a -> a", OpImpl::MDup, example: "5;1- -> 4 5", block: true, vectorize: false);
        mk!("] peek", "a b -> b", OpImpl::Peek, example: "5 4 ] -> 5 4 5", vectorize: false);
        mk!("! mpeek", "a b -> b", OpImpl::MPeek, example: "5 4 ! 1+ -> 6 4 5", block: true, vectorize: false);

        // quickref examples for special symbols
        reg.op_examples.push(("$".to_string(), vec!["5;$+ -> 10 5".to_string()]));
        reg.op_examples.push((">".to_string(), vec!["e))> -> [2,4,6...".to_string()]));
        reg.op_examples.push((",".to_string(), vec!["\"ab\"j, -> [\"ab\"]".to_string()]));
        reg.op_examples.push(("'".to_string(), vec!["'a -> 'a'".to_string()]));
        reg.op_examples.push(("=".to_string(), vec!["5= A -> 5 5".to_string()]));

        // low rank overloads
        mk!("U uppercase", "char_2 -> char", OpImpl::Uppercase, example: "'a U -> 'A'");
        mk!("L lowercase", "char_1 -> char", OpImpl::Lowercase, example: "'A L -> 'a'");
        mk!("p lines", "[char]_0 -> [[char]]", OpImpl::Lines, example: "\"ab\\nc\\n\" p -> [\"ab\",\"c\"]");
        mk!("P charClass", "[char]_1 -> [char]", OpImpl::CharClass, example: "\"x\" P -> \"abc...z\"");
        mk!("P digits", "int_2 -> [int]", OpImpl::Digits, example: "123 P -> [1,2,3]");
        mk!("U undigits", "[int]_1 -> int", OpImpl::Undigits, example: "1,2,3 U -> 123", promote: Promote::Disallow);
        mk!("L lenFrom0 abs", "int_1 -> int", OpImpl::Abs, example: "5~L -> 5", example2: "5 L -> 5");
        mk!("D digitsBase toBase", "int_1 int -> [int]", OpImpl::ToBase, example: "6 2 D -> [1,1,0]");
        mk!("X exBase fromBase", "[int] int_0 -> int", OpImpl::FromBase, example: "1,1,0 2 X -> 6", promote: Promote::Disallow);
        mk!("p bits (LSB)", "int_1 -> [int]", OpImpl::Bits, example: "6 p -> [0,1,1]");
        mk!("b rangeBegin rangeFrom", "x_0 -> [x]", OpImpl::RangeFrom, example: "2b -> [2,3,4,...");
        mk!("T rangeTo", "x_1 -> [x]", OpImpl::RangeTo, example: "3T -> [0,1,2]");
        mk!("u unsquare sqrt", "int_1 -> int", OpImpl::Sqrt, example: "9u -> 3");
        mk!("H powOf10", "int_1 -> int", OpImpl::PowOf10, example: "2H -> 100");
        mk!("h powOf2", "int_0 -> int", OpImpl::PowOf2, example: "8h -> 256");
        mk!("B $, sortedSet", "[a]_0 -> [a]", OpImpl::SortedSet, example: "3,1,4,1 B -> [1,3,4]");
        mk!("| {, range", "x_0 x_0 -> [x]", OpImpl::Range, example: "8 5 | -> [5,6,7]");
        mk!("V (, min", "a a_0 -> a", OpImpl::Min, example: "4 5 V -> 4");

        // debugging ops
        mk!("nil", "[a]", OpImpl::Nil, example: "nil -> []");
        mk!("pad", "[a] a -> [a]", OpImpl::Pad, example: "1,2 3 pad -> [1,2,3,3,3...");
        mk!("show", "a -> [char]", OpImpl::Show, example: "1,2 show -> \"[1,2]\"", vectorize: false);
        mk!("type", "a -> [char]", OpImpl::Type, example: "1,2 type -> \"[int]\"", vectorize: false);
        mk!("version", "[char]", OpImpl::Version);
        mk!("del", "a -> ", OpImpl::Del, example: "1 2 del -> 1", vectorize: false);
        mk!("let", "a -> ", OpImpl::Let, example: "5 let a  a a+ -> 10", vectorize: false);
        mk!("set", "a -> a", OpImpl::Set, example: "5 set a( a) -> 4 6", vectorize: false);
        mk!("input", "a", OpImpl::Input, vectorize: false);

        // internal ops
        mk!("implicit", "a", OpImpl::Implicit, vectorize: false);
        mk!("$", "a", OpImpl::Dollar, vectorize: false);
        mk!("superpad", "[a] -> [a]", OpImpl::Superpad, promote: Promote::Disallow);
        mk!("_id", "a -> a", OpImpl::Id, vectorize: false);

        mk!("^ charSubtraction", "char char -> int", OpImpl::CharSubtraction, example: "'b 'a ^ -> 1");
        mk!("+ add", "char int -> char", OpImpl::Add, example: "'a 1+ -> 'b'");

        mk!("/ rightJustify", "[aint] int -> [aint]", OpImpl::RightJustify, example: "1 3 /, -> [0,0,1]", uses_zero: true);
        mk!("% split", "[aint] [aint] -> [[aint]]", OpImpl::Split, example: "1,2,2,3 2 %, -> [[1],[3]]");
        mk!("^ replicate", "[aint] int -> [aint]", OpImpl::Replicate, example: "1,2 3^, -> [1,2,1,2,1,2]");
        mk!("* join", "[[aint]] {[aint]} -> [aint]", OpImpl::Join, example: "1,2,3j 4*, -> [1,4,2,4,3]");
        mk!("_ words", "[aint] -> [[aint]]", OpImpl::Words, example: "1,2,0,0,4 _, -> [[1,2],[4]]");
        mk!("` strip", "[aint] -> [aint]", OpImpl::Strip, example: "1,2,0,0 `, -> [1,2]");
        mk!("- cutAny", "[aint] {[[aint]]} -> [[aint]]", OpImpl::CutAny, example: "1,2,3,4,5 4,2j -, -> [[1],[3],[5]]");
        mk!("+ scanAny", "[aint] {[[aint]]} -> [[aint]]", OpImpl::ScanAny, example: "1,2,3,4,5 4,2j +, -> [[2],[4]]");

        // substring slicing ops
        mk!("# cut splitKeepEmpties", "[achar] {[achar]} -> [[achar]]", OpImpl::SplitKeepEmpties, example: "\"a..b.c.\" \".\"# -> [\"a\",\"\",\"b\",\"c\",\"\"]");
        mk!("d dropUntilAfterSubstring", "[achar] [achar] -> [achar]", OpImpl::DropUntilAfterSubstring, example: "\"beatles\" \"at\" d -> \"les\"");
        mk!("k keepUntilSubstring", "[achar] [achar] -> [achar]", OpImpl::KeepUntilSubstring, example: "\"beatles\" \"at\" k -> \"be\"");
        mk!("g getSubstring", "[achar] [achar] -> [achar]", OpImpl::GetSubstring, example: "\"beatles\" \"at\",\"z\" g -> [\"at\",\"\"]");
        mk!("D dropUntilAfterAnySubstring", "[achar] [[achar]] -> [achar]", OpImpl::DropUntilAfterAnySubstring, example: "\"beatles\" \"z\",\"at\" D -> \"les\"");
        mk!("K keepUntilAnySubstring", "[achar] [[achar]] -> [achar]", OpImpl::KeepUntilAnySubstring, example: "\"beatles\" \"z\",\"at\" K -> \"be\"");
        mk!("G getAnySubstring", "[achar] [[achar]] -> [achar]", OpImpl::GetAnySubstring, example: "\"beatles\" \"z\",\"at\" G -> \"at\"");

        // intuitive special promotes
        mk!("* join joinM", "[achar]_0 {[achar]}-> [achar]", OpImpl::JoinM, example: "\"123\" 'a * -> \"1a2a3\"", promote: Promote::NotFirst);
        mk!("* join joinM", "[aint]_0 {[aint]}-> [aint]", OpImpl::JoinM, example: "1,2,3 4 *, -> [1,4,2,4,3]", promote: Promote::NotFirst);

        // idiom detection op
        mk!("removeAll", "[a] [a] -> [a]", OpImpl::RemoveAll);

        reg
    }

    #[allow(clippy::too_many_arguments)]
    fn register(
        &mut self,
        raw_names: &str,
        type_sig: &str,
        block: bool,
        vectorize: bool,
        promote: Promote,
        uses_zero: bool,
        op_impl: OpImpl,
        examples: Vec<String>,
    ) {
        // Strip trailing " (...)" parenthetical note
        let names_clean = if let Some(idx) = raw_names.rfind('(') {
            if raw_names.ends_with(')') && idx > 0 {
                // Only strip if preceded by space(s), matching / *\(.*\)$/
                let prefix = raw_names[..idx].trim_end_matches(' ');
                if !prefix.is_empty() && raw_names.as_bytes()[idx - 1] == b' ' {
                    prefix
                } else {
                    raw_names
                }
            } else {
                raw_names
            }
        } else {
            raw_names
        };

        if !examples.is_empty() {
            self.op_examples.push((names_clean.to_string(), examples));
        }

        let names: Vec<&str> = names_clean.split_whitespace().collect();
        if names.iter().any(|n| n.ends_with(',')) {
            for &n in &names {
                if n.len() == 1 {
                    self.no_comma_overloads.insert(n.to_string());
                }
            }
        }
        let canonical = *names.last().unwrap();
        if uses_zero {
            self.ops_using_zero.insert(canonical.to_string());
        }

        let op = new_op(canonical, type_sig, block, vectorize, promote, op_impl);

        for &name in &names {
            if let Some(existing) = self.ops.get_mut(name) {
                existing.ways.push(op.ways[0].clone());
            } else {
                self.ops.insert(name.to_string(), op.clone());
            }
        }

        if op.ways[0].can_mod() && op.ways[0].vectorize {
            let mut mod_op = op.clone();
            mod_op.ways[0].mod_level = 1;
            let has_achar = op.ways[0].arg_types.contains(&TypeSpec::AChar);
            if !has_achar {
                for &name in &names {
                    let mut chars = name.chars();
                    if let Some(first) = chars.next()
                        && first.is_ascii_lowercase()
                    {
                        let mut upper = String::with_capacity(name.len());
                        upper.push(first.to_ascii_uppercase());
                        upper.push_str(chars.as_str());
                        if let Some(existing) = self.ops.get_mut(&upper) {
                            existing.ways.push(mod_op.ways[0].clone());
                        } else {
                            self.ops.insert(upper, mod_op.clone());
                        }
                    }
                }
            }
        }
    }

    pub fn lookup_op(&self, mut name: &str) -> Option<Op> {
        let mut mod_level: isize = 0;
        loop {
            if let Some(op) = self.ops.get(name) {
                if mod_level > 0 && !op.ways.iter().any(|w| w.vectorize) {
                    return None;
                }
                return Some(op.dup_mod(mod_level));
            }
            let stripped = name.strip_suffix(',')?;
            name = stripped;
            mod_level += 1;
        }
    }

    pub fn get_op(&self, name: &str) -> &Op {
        self.ops
            .get(name)
            .unwrap_or_else(|| panic!("missing builtin op {}", name))
    }
}

pub fn registry() -> &'static OpRegistry {
    static REG: OnceLock<OpRegistry> = OnceLock::new();
    REG.get_or_init(OpRegistry::build)
}
