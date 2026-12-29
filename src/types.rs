#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BaseType {
    Empty = 0,
    Int = 1,
    Char = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TypeSpec {
    Empty,
    Int,
    Char,
    X,
    AChar,
    AInt,
    A,
    B,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MatchQuality {
    Matches = 0,
    Defaults = 1,
    DefaultsChar = 2,
    Coerces = 3,
    NoMatch = 4,
}

impl TypeSpec {
    pub fn concrete_rank(self) -> bool {
        !matches!(
            self,
            TypeSpec::A | TypeSpec::B | TypeSpec::AChar | TypeSpec::AInt
        )
    }

    pub fn concrete_type(self) -> bool {
        !matches!(self, TypeSpec::A | TypeSpec::B | TypeSpec::X)
    }

    pub fn to_base(self) -> BaseType {
        match self {
            TypeSpec::Empty => BaseType::Empty,
            TypeSpec::Int | TypeSpec::AInt => BaseType::Int,
            TypeSpec::Char | TypeSpec::AChar => BaseType::Char,
            _ => panic!("not a concrete base type: {:?}", self),
        }
    }

    pub fn from_part(part: &str) -> Self {
        let trimmed: String = part
            .chars()
            .filter(|&c| !matches!(c, '[' | ']' | '{' | '}'))
            .collect();
        match trimmed.as_str() {
            "x" => TypeSpec::X,
            "a" => TypeSpec::A,
            "achar" => TypeSpec::AChar,
            "aint" => TypeSpec::AInt,
            "b" => TypeSpec::B,
            "int" => TypeSpec::Int,
            "char" => TypeSpec::Char,
            "" | "empty" => TypeSpec::Empty,
            other => panic!("unknown arg type {:?}", other),
        }
    }

    pub fn spec_rank(part: &str) -> isize {
        let t = Self::from_part(part);
        let r = part.chars().filter(|&c| c == '[' || c == '{').count() as isize;
        if t.concrete_rank() { r } else { !r }
    }

    pub fn is_special_rep(part: &str) -> bool {
        part.starts_with('{')
    }

    pub fn type_name(self) -> &'static str {
        match self {
            TypeSpec::Empty => "empty",
            TypeSpec::Int => "int",
            TypeSpec::Char => "char",
            TypeSpec::X => "x",
            TypeSpec::AChar => "achar",
            TypeSpec::AInt => "aint",
            TypeSpec::A => "a",
            TypeSpec::B => "b",
        }
    }
}

impl BaseType {
    pub fn name(self) -> &'static str {
        match self {
            BaseType::Empty => "empty",
            BaseType::Int => "int",
            BaseType::Char => "char",
        }
    }
}

pub fn type_and_rank_to_str(ty: BaseType, rank: usize) -> String {
    let r = format!(
        "{}{}{}",
        "[".repeat(rank),
        ty.name(),
        "]".repeat(rank)
    );
    if r == "[empty]" {
        "[]".to_string()
    } else {
        r
    }
}

pub fn spec_and_rank_to_str(spec: TypeSpec, rank: usize) -> String {
    let r = format!(
        "{}{}{}",
        "[".repeat(rank),
        spec.type_name(),
        "]".repeat(rank)
    );
    if r == "[empty]" {
        "[]".to_string()
    } else {
        r
    }
}

pub fn target_type_var_to_type(specs: &[TypeSpec], args: &[BaseType], target: TypeSpec) -> BaseType {
    match target {
        TypeSpec::AInt => BaseType::Int,
        TypeSpec::AChar => BaseType::Char,
        t if t.concrete_type() => t.to_base(),
        t => specs
            .iter()
            .zip(args.iter())
            .filter_map(|(&s, &a)| if s == t { Some(a) } else { None })
            .max()
            .unwrap_or(BaseType::Empty),
    }
}

pub fn spec_matches(specs: &[TypeSpec], args: &[BaseType]) -> Vec<MatchQuality> {
    specs
        .iter()
        .zip(args.iter())
        .map(|(&s, &a)| {
            if s == TypeSpec::X {
                if a == BaseType::Empty {
                    MatchQuality::Defaults
                } else {
                    MatchQuality::Matches
                }
            } else {
                let target = target_type_var_to_type(specs, args, s);
                match target {
                    BaseType::Int => match a {
                        BaseType::Empty => MatchQuality::Defaults,
                        BaseType::Int => MatchQuality::Matches,
                        BaseType::Char => MatchQuality::NoMatch,
                    },
                    BaseType::Char => match a {
                        BaseType::Empty => MatchQuality::DefaultsChar,
                        BaseType::Int => MatchQuality::Coerces,
                        BaseType::Char => MatchQuality::Matches,
                    },
                    BaseType::Empty => MatchQuality::Matches,
                }
            }
        })
        .collect()
}

pub fn coerce_flags(specs: &[TypeSpec], args: &[BaseType]) -> Vec<bool> {
    specs
        .iter()
        .zip(args.iter())
        .map(|(&s, &a)| a == BaseType::Int && target_type_var_to_type(specs, args, s) == BaseType::Char)
        .collect()
}
