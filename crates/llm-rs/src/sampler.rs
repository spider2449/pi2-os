//! Next-token selection (asm: `argmax_f32`, `sample_top_p` in `shared/math.asm`).

use crate::math::{argmax, softmax};

pub struct Sampler {
    pub temp: f32,
    pub topp: f32,
    /// xorshift64* state, never zero.
    rng: u64,
}

impl Sampler {
    pub fn new(temp: f32, topp: f32, seed: u64) -> Self {
        Sampler { temp, topp, rng: if seed == 0 { 1 } else { seed } }
    }

    /// Greedy argmax when `temp <= 0`, else temperature sampling with the
    /// tail cut described in [`Sampler::sample`]. `probs` is scratch space of
    /// the same length as `logits`.
    pub fn pick(&mut self, logits: &[f32], probs: &mut [f32]) -> u32 {
        if self.temp > 0.0 {
            self.sample(logits, probs) as u32
        } else {
            argmax(logits) as u32
        }
    }

    /// Uniform in [0, 1) from the top 24 bits of xorshift64*.
    fn next_uniform(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        r as f32 * (1.0 / 16_777_216.0)
    }

    /// Same algorithm as the asm `sample_top_p`. Note that, as in the
    /// original, `topp` does not drive a sorted nucleus: when `1 - topp`
    /// exceeds 1e-5, tokens with `p < max_p * (1 - topp)` are dropped (a
    /// min-p style cut, O(V) with no sort) and the CDF is sampled over the
    /// rest; otherwise the full distribution is sampled.
    fn sample(&mut self, logits: &[f32], probs: &mut [f32]) -> usize {
        let n = logits.len();
        let inv_temp = 1.0 / self.temp;
        for (p, &l) in probs.iter_mut().zip(logits) {
            *p = l * inv_temp;
        }
        softmax(&mut probs[..n]);
        let probs = &probs[..n];
        let u = self.next_uniform();

        let cut = 1.0 - self.topp;
        if cut > 1.0e-5 {
            let max_p = probs.iter().copied().fold(probs[0], f32::max);
            let thresh = max_p * cut;
            let kept: f32 = probs.iter().filter(|&&p| p >= thresh).sum();
            let target = u * kept;
            let mut cdf = 0f32;
            let mut last = 0;
            for (i, &p) in probs.iter().enumerate() {
                if p >= thresh {
                    last = i;
                    cdf += p;
                    if cdf >= target {
                        return i;
                    }
                }
            }
            last
        } else {
            let mut cdf = 0f32;
            for (i, &p) in probs.iter().enumerate() {
                cdf += p;
                if cdf >= u {
                    return i;
                }
            }
            n - 1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy() {
        let mut s = Sampler::new(0.0, 0.95, 42);
        let mut probs = [0.0; 3];
        assert_eq!(s.pick(&[0.1, 5.0, 2.0], &mut probs), 1);
    }

    #[test]
    fn tail_cut_never_picks_dropped_token() {
        let mut s = Sampler::new(1.0, 0.5, 7);
        let logits = [10.0, 9.9, -20.0, -20.0];
        let mut probs = [0.0; 4];
        for _ in 0..1000 {
            assert!(s.pick(&logits, &mut probs) < 2);
        }
    }

    #[test]
    fn deterministic_for_seed() {
        let logits: Vec<f32> = (0..50).map(|i| (i as f32 * 0.37).sin()).collect();
        let run = |seed| {
            let mut s = Sampler::new(0.8, 0.95, seed);
            let mut probs = vec![0.0; 50];
            (0..20).map(|_| s.pick(&logits, &mut probs)).collect::<Vec<_>>()
        };
        assert_eq!(run(1337), run(1337));
    }
}
