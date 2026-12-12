//! Byte-level BPE encoder, token bytes and the Qwen3 chat template
//! (asm: `shared/tokenizer.asm`).
//!
//! Merges come from the pre-built open-addressing hash table stored in the
//! `.asmbin`: 2^19 slots of `{u64 key = left << 32 | right, u32 merged_id,
//! u32 rank}`, slot = Fibonacci hash `(key * 0x9E3779B97F4A7C15) >> 45`,
//! linear probing, `rank == u32::MAX` marks an empty slot.

use crate::model::{
    rd_u32, rd_u64, Model, HT_ENTRY_BYTES, TOK_ASSISTANT, TOK_IM_END, TOK_IM_START, TOK_NL, TOK_NL2,
    TOK_THINK_END, TOK_THINK_START, TOK_USER,
};

const FIB_MULT: u64 = 0x9E37_79B9_7F4A_7C15;
const HT_SHIFT: u32 = 45;
const EMPTY: u32 = u32::MAX;

pub struct Tokenizer<'a> {
    b2t: [u32; 256],
    offsets: &'a [u8],
    bytes: &'a [u8],
    ht: &'a [u8],
    mask: usize,
    vocab: usize,
}

impl<'a> Tokenizer<'a> {
    pub fn new(m: &'a Model) -> Tokenizer<'a> {
        let b = m.bytes();
        let t = &m.tok;
        let vocab = m.cfg.vocab_size;
        let mut b2t = [0u32; 256];
        for (i, v) in b2t.iter_mut().enumerate() {
            *v = rd_u32(b, t.b2t + i * 4);
        }
        let mask = m.header.ht_mask as usize;
        Tokenizer {
            b2t,
            offsets: &b[t.offsets..t.offsets + (vocab + 1) * 4],
            bytes: &b[t.bytes..t.bytes + t.bytes_len],
            ht: &b[t.ht..t.ht + (mask + 1) * HT_ENTRY_BYTES],
            mask,
            vocab,
        }
    }

    /// `(rank, merged_id)` of the merge `left + right`, if any.
    fn merge(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let key = ((left as u64) << 32) | right as u64;
        let mut slot = (key.wrapping_mul(FIB_MULT) >> HT_SHIFT) as usize & self.mask;
        // Bounded probe count: a (malformed) table with no empty slot ends too.
        for _ in 0..=self.mask {
            let e = slot * HT_ENTRY_BYTES;
            let rank = rd_u32(self.ht, e + 12);
            if rank == EMPTY {
                return None;
            }
            if rd_u64(self.ht, e) == key {
                return Some((rank, rd_u32(self.ht, e + 8)));
            }
            slot = (slot + 1) & self.mask;
        }
        None
    }

    /// Greedy lowest-rank-first BPE over the raw UTF-8 bytes (no
    /// pre-tokenisation split, as in the asm). Ties go to the leftmost pair.
    /// At most `max` input bytes are encoded.
    pub fn encode(&self, text: &[u8], max: usize) -> Vec<u32> {
        let text = &text[..text.len().min(max)];
        let mut toks: Vec<u32> = text.iter().map(|&c| self.b2t[c as usize]).collect();
        if toks.len() < 2 {
            return toks;
        }
        // ranks[i] = merge of (toks[i], toks[i+1]); only the neighbours of a
        // merge need a new lookup.
        let mut pairs: Vec<Option<(u32, u32)>> =
            toks.windows(2).map(|w| self.merge(w[0], w[1])).collect();
        loop {
            let mut best: Option<(usize, u32, u32)> = None;
            for (i, p) in pairs.iter().enumerate() {
                if let Some((rank, merged)) = *p {
                    if best.map_or(true, |(_, r, _)| rank < r) {
                        best = Some((i, rank, merged));
                    }
                }
            }
            let Some((i, _, merged)) = best else { break };
            toks[i] = merged;
            toks.remove(i + 1);
            pairs.remove(i);
            if i < pairs.len() {
                pairs[i] = self.merge(toks[i], toks[i + 1]);
            }
            if i > 0 {
                pairs[i - 1] = self.merge(toks[i - 1], toks[i]);
            }
        }
        toks
    }

    /// Prompt tokens, wrapped in the Qwen3 chat template unless `raw`:
    /// `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`, plus
    /// an empty `<think>\n\n</think>\n\n` block when `think` is off. The
    /// whole text is encoded; cap it beforehand (see [`tail_str`]).
    pub fn chat_prompt(&self, prompt: &str, raw: bool, think: bool) -> Prompt {
        let body = self.encode(prompt.as_bytes(), prompt.len());
        if raw {
            return Prompt::raw(body);
        }
        let mut tail = vec![TOK_IM_END, TOK_NL, TOK_IM_START, TOK_ASSISTANT, TOK_NL];
        if !think {
            tail.extend([TOK_THINK_START, TOK_NL2, TOK_THINK_END, TOK_NL2]);
        }
        Prompt { head: vec![TOK_IM_START, TOK_USER, TOK_NL], body, tail }
    }

    /// Raw UTF-8 bytes of a token (a token may hold part of a character).
    pub fn token_bytes(&self, id: u32) -> &'a [u8] {
        let id = id as usize;
        if id >= self.vocab {
            return &[];
        }
        let s = rd_u32(self.offsets, id * 4) as usize;
        let e = rd_u32(self.offsets, id * 4 + 4) as usize;
        &self.bytes[s..e]
    }

    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter().flat_map(|&t| self.token_bytes(t).iter().copied()).collect()
    }
}

/// A prompt as template head, the user's text and template tail, so it can
/// be shortened without cutting the template.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Prompt {
    pub head: Vec<u32>,
    pub body: Vec<u32>,
    pub tail: Vec<u32>,
}

impl Prompt {
    /// Tokens with no template around them (`--raw`, `--tokens`).
    pub fn raw(body: Vec<u32>) -> Prompt {
        Prompt { body, ..Prompt::default() }
    }

    pub fn len(&self) -> usize {
        self.head.len() + self.body.len() + self.tail.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The tokens, at most `limit` of them: head and tail stay whole and the
    /// start of the body is dropped, keeping the end of the text (nearest
    /// the reply). Only when even the template does not fit is the whole
    /// sequence cut to its last `limit` tokens. Returns the tokens and how
    /// many were dropped.
    pub fn fit(&self, limit: usize) -> (Vec<u32>, usize) {
        let all: Vec<u32> = self.head.iter().chain(&self.body).chain(&self.tail).copied().collect();
        let drop = all.len().saturating_sub(limit);
        if drop == 0 {
            return (all, 0);
        }
        if drop <= self.body.len() {
            let mut out = self.head.clone();
            out.extend(&self.body[drop..]);
            out.extend(&self.tail);
            return (out, drop);
        }
        (all[drop..].to_vec(), drop)
    }
}

/// The last at most `max` bytes of `s`, starting on a character boundary.
pub fn tail_str(s: &str, max: usize) -> &str {
    let mut i = s.len().saturating_sub(max);
    while !s.is_char_boundary(i) {
        i += 1;
    }
    &s[i..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_keeps_the_template() {
        let p = Prompt { head: vec![1, 2], body: vec![10, 11, 12, 13], tail: vec![3] };
        assert_eq!(p.fit(7), (vec![1, 2, 10, 11, 12, 13, 3], 0));
        assert_eq!(p.fit(5), (vec![1, 2, 12, 13, 3], 2));
        assert_eq!(p.fit(3), (vec![1, 2, 3], 4));
        assert_eq!(p.fit(2), (vec![13, 3], 5));
        assert_eq!(Prompt::raw(vec![5, 6, 7]).fit(2), (vec![6, 7], 1));
    }

    #[test]
    fn tail_str_on_char_boundary() {
        assert_eq!(tail_str("hello", 3), "llo");
        assert_eq!(tail_str("hi", 10), "hi");
        // "é" is 2 bytes: a cut inside it moves past it.
        assert_eq!(tail_str("aébc", 3), "bc");
        assert_eq!(tail_str("aébc", 4), "ébc");
    }
}
