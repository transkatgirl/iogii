use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Arbitrary-precision signed integer with inline i64 fast path.
/// Invariant: Any value that fits in `i64` is ALWAYS stored as `Int::Small`.
#[derive(Clone)]
pub enum Int {
    Small(i64),
    Big(Arc<BigInt>),
}

/// Sign-magnitude arbitrary-precision integer in base 2^32 (little-endian limbs).
/// Invariant: no trailing zero limbs; zero has `neg = false` and `limbs = []`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BigInt {
    neg: bool,
    limbs: Vec<u32>,
}

const BASE: u64 = 1u64 << 32;

impl BigInt {
    fn zero() -> Self {
        Self {
            neg: false,
            limbs: Vec::new(),
        }
    }

    fn from_i128(v: i128) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let neg = v < 0;
        let mag: u128 = v.unsigned_abs();
        let mut limbs = Vec::new();
        let mut m = mag;
        while m > 0 {
            limbs.push((m & 0xFFFF_FFFF) as u32);
            m >>= 32;
        }
        Self { neg, limbs }
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        if self.limbs.is_empty() {
            self.neg = false;
        }
    }

    fn to_i64(&self) -> Option<i64> {
        match self.limbs.len() {
            0 => Some(0),
            1 => {
                let v = self.limbs[0] as i64;
                Some(if self.neg { -v } else { v })
            }
            2 => {
                let mag = (self.limbs[0] as u64) | ((self.limbs[1] as u64) << 32);
                if self.neg {
                    if mag == (1u64 << 63) {
                        Some(i64::MIN)
                    } else if mag < (1u64 << 63) {
                        Some(-(mag as i64))
                    } else {
                        None
                    }
                } else if mag <= i64::MAX as u64 {
                    Some(mag as i64)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn into_int(mut self) -> Int {
        self.normalize();
        if let Some(s) = self.to_i64() {
            Int::Small(s)
        } else {
            Int::Big(Arc::new(self))
        }
    }

    fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
        a.len().cmp(&b.len()).then_with(|| {
            for i in (0..a.len()).rev() {
                match a[i].cmp(&b[i]) {
                    Ordering::Equal => continue,
                    ord => return ord,
                }
            }
            Ordering::Equal
        })
    }

    fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let len = a.len().max(b.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry: u64 = 0;
        for i in 0..len {
            let av = *a.get(i).unwrap_or(&0) as u64;
            let bv = *b.get(i).unwrap_or(&0) as u64;
            let sum = av + bv + carry;
            out.push(sum as u32);
            carry = sum >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        out
    }

    /// Requires |a| >= |b|.
    fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(a.len());
        let mut borrow: i64 = 0;
        for (i, &av_u32) in a.iter().enumerate() {
            let av = av_u32 as i64;
            let bv = *b.get(i).unwrap_or(&0) as i64;
            let mut diff = av - bv - borrow;
            if diff < 0 {
                diff += BASE as i64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(diff as u32);
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    fn mul_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        if a.is_empty() || b.is_empty() {
            return Vec::new();
        }
        let mut out = vec![0u32; a.len() + b.len()];
        for (i, &av) in a.iter().enumerate() {
            let av = av as u64;
            let mut carry: u64 = 0;
            for (j, &bv) in b.iter().enumerate() {
                let prod = av * (bv as u64) + (out[i + j] as u64) + carry;
                out[i + j] = prod as u32;
                carry = prod >> 32;
            }
            out[i + b.len()] = carry as u32;
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    fn add_big(&self, other: &Self) -> Self {
        if self.neg == other.neg {
            let mut r = Self {
                neg: self.neg,
                limbs: Self::add_mag(&self.limbs, &other.limbs),
            };
            r.normalize();
            r
        } else {
            match Self::cmp_mag(&self.limbs, &other.limbs) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => {
                    let mut r = Self {
                        neg: self.neg,
                        limbs: Self::sub_mag(&self.limbs, &other.limbs),
                    };
                    r.normalize();
                    r
                }
                Ordering::Less => {
                    let mut r = Self {
                        neg: other.neg,
                        limbs: Self::sub_mag(&other.limbs, &self.limbs),
                    };
                    r.normalize();
                    r
                }
            }
        }
    }

    fn sub_big(&self, other: &Self) -> Self {
        if other.limbs.is_empty() {
            return self.clone();
        }
        let neg_other = Self {
            neg: !other.neg,
            limbs: other.limbs.clone(),
        };
        self.add_big(&neg_other)
    }

    fn mul_big(&self, other: &Self) -> Self {
        let mut r = Self {
            neg: self.neg ^ other.neg,
            limbs: Self::mul_mag(&self.limbs, &other.limbs),
        };
        r.normalize();
        r
    }

    fn div_rem_u32(a: &[u32], d: u32) -> (Vec<u32>, u32) {
        let d64 = d as u64;
        let mut q = vec![0u32; a.len()];
        let mut rem: u64 = 0;
        for i in (0..a.len()).rev() {
            let cur = (rem << 32) | (a[i] as u64);
            q[i] = (cur / d64) as u32;
            rem = cur % d64;
        }
        while q.last() == Some(&0) {
            q.pop();
        }
        (q, rem as u32)
    }

    /// Knuth Algorithm D for unsigned multi-limb division: returns (q, r) with a = q*b + r, 0 <= r < b.
    fn div_rem_mag(a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<u32>) {
        debug_assert!(!b.is_empty());
        match Self::cmp_mag(a, b) {
            Ordering::Less => return (Vec::new(), a.to_vec()),
            Ordering::Equal => return (vec![1], Vec::new()),
            Ordering::Greater => {}
        }
        if b.len() == 1 {
            let (q, r) = Self::div_rem_u32(a, b[0]);
            let r_vec = if r == 0 { Vec::new() } else { vec![r] };
            return (q, r_vec);
        }

        let n = b.len();
        let m = a.len() - n;

        // Normalize so that top bit of v[n-1] is 1
        let shift = b[n - 1].leading_zeros();
        let mut v = vec![0u32; n];
        if shift > 0 {
            let mut carry = 0u32;
            for i in 0..n {
                v[i] = (b[i] << shift) | carry;
                carry = b[i] >> (32 - shift);
            }
        } else {
            v.copy_from_slice(b);
        }

        let mut u = vec![0u32; a.len() + 1];
        if shift > 0 {
            let mut carry = 0u32;
            for i in 0..a.len() {
                u[i] = (a[i] << shift) | carry;
                carry = a[i] >> (32 - shift);
            }
            u[a.len()] = carry;
        } else {
            u[..a.len()].copy_from_slice(a);
        }

        let mut q = vec![0u32; m + 1];
        let vn1 = v[n - 1] as u64;
        let vn2 = v[n - 2] as u64;

        for j in (0..=m).rev() {
            let num = ((u[j + n] as u64) << 32) | (u[j + n - 1] as u64);
            let mut qhat = num / vn1;
            let mut rhat = num % vn1;
            let un2 = u[j + n - 2] as u64;

            while qhat >= BASE || (qhat * vn2 > (rhat << 32) + un2) {
                qhat -= 1;
                rhat += vn1;
                if rhat >= BASE {
                    break;
                }
            }

            // Multiply and subtract: u[j..=j+n] -= qhat * v[0..n]
            let mut borrow: i128 = 0;
            for i in 0..n {
                let p = qhat as u128 * v[i] as u128;
                let t = u[j + i] as i128 - (p & 0xFFFF_FFFF) as i128 - borrow;
                u[j + i] = t.rem_euclid(BASE as i128) as u32;
                borrow = (p >> 32) as i128 - t.div_euclid(BASE as i128);
            }
            let t = u[j + n] as i128 - borrow;
            u[j + n] = t.rem_euclid(BASE as i128) as u32;

            if t < 0 {
                // Qhat was 1 too large; add back v
                qhat -= 1;
                let mut carry: u64 = 0;
                for i in 0..n {
                    let s = u[j + i] as u64 + v[i] as u64 + carry;
                    u[j + i] = s as u32;
                    carry = s >> 32;
                }
                u[j + n] = (u[j + n] as u64 + carry) as u32;
            }
            q[j] = qhat as u32;
        }

        // Unnormalize remainder
        let mut r = vec![0u32; n];
        if shift > 0 {
            for i in 0..n {
                let hi = if i + 1 < n {
                    u[i + 1] << (32 - shift)
                } else {
                    0
                };
                r[i] = (u[i] >> shift) | hi;
            }
        } else {
            r.copy_from_slice(&u[..n]);
        }

        while q.last() == Some(&0) {
            q.pop();
        }
        while r.last() == Some(&0) {
            r.pop();
        }
        (q, r)
    }

    /// Floor division and modulo matching Ruby `/` `%` and Haskell `div` `mod`.
    /// Requires `other != 0`.
    fn div_mod_floor_big(&self, other: &Self) -> (Self, Self) {
        let (q_mag, r_mag) = Self::div_rem_mag(&self.limbs, &other.limbs);
        let q_neg = self.neg ^ other.neg;
        if r_mag.is_empty() {
            let mut q = Self {
                neg: q_neg,
                limbs: q_mag,
            };
            q.normalize();
            return (q, Self::zero());
        }
        if !q_neg {
            // Same signs: floor division equals truncating division
            let mut q = Self {
                neg: false,
                limbs: q_mag,
            };
            q.normalize();
            let mut r = Self {
                neg: other.neg,
                limbs: r_mag,
            };
            r.normalize();
            (q, r)
        } else {
            // Opposite signs with non-zero remainder:
            // q_floor = -(q_mag + 1), r_floor = sign(other) * (|other| - r_mag)
            let q_limbs = Self::add_mag(&q_mag, &[1]);
            let r_limbs = Self::sub_mag(&other.limbs, &r_mag);
            let mut q = Self {
                neg: true,
                limbs: q_limbs,
            };
            q.normalize();
            let mut r = Self {
                neg: other.neg,
                limbs: r_limbs,
            };
            r.normalize();
            (q, r)
        }
    }

    fn shr1(&self) -> Self {
        let mut out = vec![0u32; self.limbs.len()];
        let mut carry = 0u32;
        for i in (0..self.limbs.len()).rev() {
            out[i] = (self.limbs[i] >> 1) | carry;
            carry = self.limbs[i] << 31;
        }
        let mut r = Self {
            neg: self.neg,
            limbs: out,
        };
        r.normalize();
        r
    }

    fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize),
        }
    }

    fn is_odd(&self) -> bool {
        self.limbs.first().is_some_and(|&l| (l & 1) == 1)
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn to_decimal_string(&self) -> String {
        if self.limbs.is_empty() {
            return "0".to_string();
        }
        // Divide repeatedly by 10^9
        const CHUNK_BASE: u32 = 1_000_000_000;
        let mut chunks = Vec::new();
        let mut cur = self.limbs.clone();
        while !cur.is_empty() {
            let (q, rem) = Self::div_rem_u32(&cur, CHUNK_BASE);
            chunks.push(rem);
            cur = q;
        }
        let mut s = String::new();
        if self.neg {
            s.push('-');
        }
        if let Some(&top) = chunks.last() {
            s.push_str(&top.to_string());
        }
        for &c in chunks[..chunks.len() - 1].iter().rev() {
            use std::fmt::Write;
            let _ = write!(s, "{:09}", c);
        }
        s
    }

    fn from_decimal_str(s: &str) -> Option<Self> {
        let s = s.trim();
        if s.is_empty() {
            return None;
        }
        let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
            (true, r)
        } else if let Some(r) = s.strip_prefix('+') {
            (false, r)
        } else {
            (false, s)
        };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let mut limbs: Vec<u32> = Vec::new();
        // Process 9 digits at a time
        let bytes = rest.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let end = (i + 9).min(bytes.len());
            let mut chunk: u32 = 0;
            let mut mult: u32 = 1;
            for &b in &bytes[i..end] {
                chunk = chunk * 10 + (b - b'0') as u32;
                mult *= 10;
            }
            // limbs = limbs * mult + chunk
            let mut carry = chunk as u64;
            for limb in &mut limbs {
                let v = (*limb as u64) * (mult as u64) + carry;
                *limb = v as u32;
                carry = v >> 32;
            }
            if carry != 0 {
                limbs.push(carry as u32);
            }
            i = end;
        }
        let mut r = Self { neg, limbs };
        r.normalize();
        Some(r)
    }
}

impl Ord for BigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.neg, other.neg) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => Self::cmp_mag(&self.limbs, &other.limbs),
            (true, true) => Self::cmp_mag(&other.limbs, &self.limbs),
        }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Int {
    #[inline]
    pub fn zero() -> Self {
        Int::Small(0)
    }

    #[inline]
    pub fn one() -> Self {
        Int::Small(1)
    }

    #[inline]
    pub fn from_i64(v: i64) -> Self {
        Int::Small(v)
    }

    #[inline]
    pub fn from_i128(v: i128) -> Self {
        if let Ok(s) = i64::try_from(v) {
            Int::Small(s)
        } else {
            BigInt::from_i128(v).into_int()
        }
    }

    #[inline]
    pub fn from_usize(v: usize) -> Self {
        if let Ok(s) = i64::try_from(v) {
            Int::Small(s)
        } else {
            BigInt::from_i128(v as i128).into_int()
        }
    }

    pub fn from_decimal_str(s: &str) -> Option<Self> {
        if s.len() <= 18
            && let Ok(v) = s.parse::<i64>()
        {
            return Some(Int::Small(v));
        }
        BigInt::from_decimal_str(s).map(|b| b.into_int())
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        matches!(self, Int::Small(0))
    }

    #[inline]
    pub fn is_neg(&self) -> bool {
        match self {
            Int::Small(v) => *v < 0,
            Int::Big(b) => b.neg,
        }
    }

    #[inline]
    pub fn is_pos(&self) -> bool {
        match self {
            Int::Small(v) => *v > 0,
            Int::Big(b) => !b.neg && !b.is_zero(),
        }
    }

    #[inline]
    pub fn to_i64(&self) -> Option<i64> {
        match self {
            Int::Small(v) => Some(*v),
            Int::Big(_) => None,
        }
    }

    #[inline]
    pub fn to_u32(&self) -> Option<u32> {
        match self {
            Int::Small(v) if *v >= 0 && *v <= u32::MAX as i64 => Some(*v as u32),
            _ => None,
        }
    }

    #[inline]
    pub fn mod_256(&self) -> u8 {
        match self {
            Int::Small(v) => v.rem_euclid(256) as u8,
            Int::Big(b) => {
                let low = *b.limbs.first().unwrap_or(&0) & 0xFF;
                if b.neg {
                    ((256 - low) & 0xFF) as u8
                } else {
                    low as u8
                }
            }
        }
    }

    fn to_big(&self) -> BigInt {
        match self {
            Int::Small(v) => BigInt::from_i128(*v as i128),
            Int::Big(b) => (**b).clone(),
        }
    }

    pub fn neg(&self) -> Self {
        match self {
            Int::Small(v) => match v.checked_neg() {
                Some(r) => Int::Small(r),
                None => BigInt::from_i128(-(*v as i128)).into_int(),
            },
            Int::Big(b) => {
                let mut r = (**b).clone();
                r.neg = !r.neg;
                r.into_int()
            }
        }
    }

    pub fn abs(&self) -> Self {
        if self.is_neg() {
            self.neg()
        } else {
            self.clone()
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        if let (Int::Small(a), Int::Small(b)) = (self, other)
            && let Some(r) = a.checked_add(*b)
        {
            return Int::Small(r);
        }
        self.to_big().add_big(&other.to_big()).into_int()
    }

    pub fn sub(&self, other: &Self) -> Self {
        if let (Int::Small(a), Int::Small(b)) = (self, other)
            && let Some(r) = a.checked_sub(*b)
        {
            return Int::Small(r);
        }
        self.to_big().sub_big(&other.to_big()).into_int()
    }

    pub fn mul(&self, other: &Self) -> Self {
        if let (Int::Small(a), Int::Small(b)) = (self, other)
            && let Some(r) = a.checked_mul(*b)
        {
            return Int::Small(r);
        }
        self.to_big().mul_big(&other.to_big()).into_int()
    }

    /// Floor division matching Ruby `/` and Haskell `div`.
    /// Panics if `other == 0`.
    pub fn div_floor(&self, other: &Self) -> Self {
        if let (Int::Small(a), Int::Small(b)) = (self, other)
            && !(*a == i64::MIN && *b == -1)
        {
            let q = *a / *b;
            let r = *a % *b;
            let adj = if r != 0 && ((*a < 0) != (*b < 0)) {
                q - 1
            } else {
                q
            };
            return Int::Small(adj);
        }
        self.to_big().div_mod_floor_big(&other.to_big()).0.into_int()
    }

    /// Floor modulo matching Ruby `%` and Haskell `mod`.
    /// Panics if `other == 0`.
    pub fn mod_floor(&self, other: &Self) -> Self {
        if let (Int::Small(a), Int::Small(b)) = (self, other)
            && !(*a == i64::MIN && *b == -1)
        {
            let r = *a % *b;
            let adj = if r != 0 && ((*a < 0) != (*b < 0)) {
                r + *b
            } else {
                r
            };
            return Int::Small(adj);
        }
        self.to_big().div_mod_floor_big(&other.to_big()).1.into_int()
    }

    /// Exact iogii `pow` semantics (note: caller checks `b == 0 -> 1` lazily before forcing `a`).
    pub fn pow_iogii(&self, exp: &Self) -> Self {
        if exp.is_zero() {
            return Int::one();
        }
        if exp.is_neg() && self.is_zero() {
            return Int::zero();
        }
        let neg_exp = exp.is_neg();
        let mut e = exp.abs().to_big();
        let mut base = self.clone();
        let mut acc = Int::one();
        while !e.is_zero() {
            if e.is_odd() {
                acc = acc.mul(&base);
            }
            e = e.shr1();
            if !e.is_zero() {
                base = base.mul(&base);
            }
        }
        if neg_exp {
            Int::one().div_floor(&acc)
        } else {
            acc
        }
    }

    /// Integer floor square root. Returns `None` if negative.
    pub fn isqrt(&self) -> Option<Self> {
        if self.is_neg() {
            return None;
        }
        if self.is_zero() {
            return Some(Int::zero());
        }
        if let Int::Small(v) = self {
            let mut g = (*v as f64).sqrt() as i64;
            if g <= 0 {
                g = 1;
            }
            // Refine with Newton's method
            loop {
                let next = (*v / g + g) / 2;
                if next >= g {
                    // Check for off-by-one from float init
                    while (g as i128) * (g as i128) > *v as i128 {
                        g -= 1;
                    }
                    while ((g + 1) as i128) * ((g + 1) as i128) <= *v as i128 {
                        g += 1;
                    }
                    return Some(Int::Small(g));
                }
                g = next;
            }
        }
        // BigInt Newton's method starting from 2^ceil(bit_len/2)
        let x = self.to_big();
        let shift = x.bit_len().div_ceil(2);
        let mut guess = BigInt::zero();
        let word = shift / 32;
        let bit = shift % 32;
        guess.limbs.resize(word + 1, 0);
        guess.limbs[word] = 1u32 << bit;
        loop {
            let (q, _) = BigInt::div_rem_mag(&x.limbs, &guess.limbs);
            let sum = BigInt::add_mag(&q, &guess.limbs);
            let next = BigInt {
                neg: false,
                limbs: sum,
            }
            .shr1();
            if next >= guess {
                return Some(guess.into_int());
            }
            guess = next;
        }
    }

    pub fn inc(&self) -> Self {
        self.add(&Int::one())
    }

    pub fn dec(&self) -> Self {
        self.sub(&Int::one())
    }
}

impl PartialEq for Int {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Int::Small(a), Int::Small(b)) => a == b,
            (Int::Big(a), Int::Big(b)) => a == b,
            _ => false, // Canonical invariant guarantees Small != Big
        }
    }
}

impl Eq for Int {}

impl Hash for Int {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Int::Small(v) => {
                0u8.hash(state);
                v.hash(state);
            }
            Int::Big(b) => {
                1u8.hash(state);
                b.hash(state);
            }
        }
    }
}

impl Ord for Int {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Int::Small(a), Int::Small(b)) => a.cmp(b),
            (Int::Big(a), Int::Big(b)) => a.cmp(b),
            (Int::Small(_), Int::Big(b)) => {
                if b.neg {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
            (Int::Big(a), Int::Small(_)) => {
                if a.neg {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            }
        }
    }
}

impl PartialOrd for Int {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Int {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Int::Small(v) => write!(f, "{}", v),
            Int::Big(b) => f.write_str(&b.to_decimal_string()),
        }
    }
}

impl fmt::Debug for Int {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
