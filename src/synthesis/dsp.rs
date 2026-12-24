//! Streaming MLSA and mixed excitation recovered from VoiSona.exe.
//!
//! The spectral analysis uses FFT length 256, alpha 0 and zero iterations.
//! The equivalent real DFT below preserves the recovered transform convention;
//! floating-point rounding can differ from the executable's FFT.

use std::f64::consts::PI;

use anyhow::{Result, ensure};

const PADE4: &[f64] = &[1.0, 0.4999273, 0.1067005, 0.01170221, 0.0005656279];
const PADE5: &[f64] = &[
    1.0,
    0.4999391,
    0.1107098,
    0.01369984,
    0.0009564853,
    0.00003041721,
];
const PADE7: &[f64] = &[
    1.0,
    0.499969087072637,
    0.115077033090460,
    0.015876603489178,
    0.001424479579072,
    0.000083492347365,
    0.000002972456979,
    0.000000049755937,
];

pub(super) struct Mlsa {
    alpha: f64,
    pade: &'static [f64],
    coefficients: Vec<f64>,
    target: Vec<f64>,
    increment: Vec<f64>,
    first: Vec<f64>,
    second: Vec<Vec<f64>>,
    taps: Vec<f64>,
    initialized: bool,
}

impl Mlsa {
    pub fn new(width: usize, alpha: f64, pade_order: usize) -> Self {
        let pade = match pade_order {
            4 => PADE4,
            5 => PADE5,
            7 => PADE7,
            _ => unreachable!("unsupported Padé order"),
        };
        let order = pade.len() - 1;
        Self {
            alpha,
            pade,
            coefficients: vec![0.0; width],
            target: vec![0.0; width],
            increment: vec![0.0; width],
            first: vec![0.0; 2 * (order + 1)],
            second: vec![vec![0.0; width + 1]; order],
            taps: vec![0.0; order + 1],
            initialized: false,
        }
    }

    fn transform(&self, mcep: &[f64]) -> Vec<f64> {
        let mut b = mcep.to_vec();
        b[0] = b[0].clamp(-5.0, 10.0);
        for i in (0..b.len() - 1).rev() {
            b[i] -= self.alpha * b[i + 1];
        }
        b
    }

    pub fn set_frame(&mut self, mcep: &[f64], samples: usize) {
        let next = self.transform(mcep);
        self.target.copy_from_slice(&next);
        if !self.initialized {
            self.coefficients.copy_from_slice(&next);
            self.initialized = true;
        }
        for ((step, &to), &from) in self.increment.iter_mut().zip(&next).zip(&self.coefficients) {
            *step = (to - from) / samples as f64;
        }
    }

    /// 1404ed8f0: commit the target after each frame rather than retaining
    /// the roundoff accumulated by sample-by-sample coefficient increments.
    pub fn finish_frame(&mut self) {
        self.coefficients.copy_from_slice(&self.target);
    }

    pub fn sample(&mut self, excitation: f64) -> f64 {
        let a = self.alpha;
        let beta = 1.0 - a * a;
        let p = self.pade.len() - 1;
        let mut x = excitation * self.coefficients[0].exp();
        let mut sum = 0.0;
        for i in (1..=p).rev() {
            self.first[i] = beta * self.first[p + i] + a * self.first[i];
            self.first[p + 1 + i] = self.first[i] * self.coefficients[1];
            let v = self.first[p + 1 + i] * self.pade[i];
            x += if i % 2 == 1 { v } else { -v };
            sum += v;
        }
        self.first[p + 1] = x;
        x += sum;
        sum = 0.0;
        for i in (1..=p).rev() {
            let d = &mut self.second[i - 1];
            d[0] = self.taps[i - 1];
            d[1] = beta * d[0] + a * d[1];
            let mut y = 0.0;
            for j in 2..self.coefficients.len() {
                d[j] += a * (d[j + 1] - d[j - 1]);
                y += d[j] * self.coefficients[j];
            }
            for j in (2..d.len()).rev() {
                d[j] = d[j - 1];
            }
            self.taps[i] = y;
            let v = y * self.pade[i];
            x += if i % 2 == 1 { v } else { -v };
            sum += v;
        }
        self.taps[0] = x;
        for (coefficient, increment) in self.coefficients.iter_mut().zip(&self.increment) {
            *coefficient += increment;
        }
        x + sum
    }
}

/// SPTK polar Gaussian generator, VoiSona.exe 1405675c0/1405676e0.
struct Gaussian {
    state: u32,
    spare: Option<f64>,
}

impl Gaussian {
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_mul(0x41c64e6d).wrapping_add(0x3039);
        f64::from((self.state >> 16) & 0x7fff) / 32767.0
    }

    fn sample(&mut self) -> f64 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        loop {
            let x = 2.0 * self.uniform() - 1.0;
            let y = 2.0 * self.uniform() - 1.0;
            let radius = x * x + y * y;
            if radius == 0.0 || radius > 1.0 {
                continue;
            }
            let scale = (-2.0 * radius.ln() / radius).sqrt();
            self.spare = Some(y * scale);
            return x * scale;
        }
    }
}

/// Real FFT followed by the zero-iteration MelCepstralAnalysis initial estimate.
/// 140892620/1408926d0 and 140891ad0/140891f20: no warping or iteration.
struct SpectralTransform {
    cosine: Vec<[f64; 8]>,
}

impl SpectralTransform {
    fn new() -> Self {
        Self {
            cosine: (0..=128)
                .map(|k| std::array::from_fn(|m| (PI * k as f64 * m as f64 / 128.0).cos()))
                .collect(),
        }
    }

    fn amplitudes(&self, cepstrum: &[f64; 8]) -> Vec<f64> {
        self.cosine
            .iter()
            .map(|row| {
                let logit: f64 = row.iter().zip(cepstrum).map(|(a, b)| a * b).sum();
                1.0 / (1.0 + logit.exp())
            })
            .collect()
    }

    fn analyze(&self, amplitudes: &[f64]) -> [f64; 8] {
        let log_power: Vec<f64> = amplitudes.iter().map(|a| (a * a).ln()).collect();
        std::array::from_fn(|m| {
            let sum: f64 = self
                .cosine
                .iter()
                .zip(&log_power)
                .enumerate()
                .map(|(k, (row, p))| row[m] * p * if k == 0 || k == 128 { 1.0 } else { 2.0 })
                .sum();
            sum / if m == 0 { 512.0 } else { 256.0 }
        })
    }
}

/// Approximate legacy 22-band aperiodicity in the existing 8-coefficient
/// logit representation. Project uniformly spaced band centers onto cosines.
pub(super) fn legacy_bands(values: &[f64]) -> [f64; 8] {
    debug_assert_eq!(values.len(), 22);
    let n = values.len() as f64;
    std::array::from_fn(|m| {
        let sum = values
            .iter()
            .enumerate()
            .map(|(i, &value)| value * (PI * (i as f64 + 0.5) * m as f64 / n).cos())
            .sum::<f64>();
        sum * if m == 0 { 1.0 } else { 2.0 } / n
    })
}

pub(super) fn excitation(
    lf0: &[f64],
    bap: &[[f64; 8]],
    period: usize,
    sample_rate: u32,
    seed: u64,
) -> Result<Vec<f32>> {
    ensure!(lf0.len() == bap.len(), "excitation frame counts disagree");
    let transform = SpectralTransform::new();
    let mut noise_filter = Mlsa::new(8, 0.55, 4);
    let mut pulse_filter = Mlsa::new(8, 0.55, 4);
    let mut random = Gaussian {
        state: seed as u32,
        spare: None,
    };
    let mut counter = 0.0;
    let mut previous_period = 0.0;
    let mut output = Vec::with_capacity(lf0.len() * period);
    for (t, (&pitch, coefficients)) in lf0.iter().zip(bap).enumerate() {
        let current_period = if pitch <= -1e9 {
            0.0
        } else {
            sample_rate as f64 / pitch.exp().clamp(20.0, 20000.0)
        };
        let noise = transform.amplitudes(coefficients);
        let pulse: Vec<f64> = noise.iter().map(|n| 1.0 - n).collect();
        noise_filter.set_frame(&transform.analyze(&noise), period);
        pulse_filter.set_frame(&transform.analyze(&pulse), period);
        if current_period == 0.0 || previous_period == 0.0 {
            previous_period = current_period;
            counter = current_period;
        }
        let increment = (current_period - previous_period) / period as f64;
        let mut pitch_period = previous_period;
        for _ in 0..period {
            let mut impulse = 0.0;
            if pitch_period > 0.0 {
                counter += 1.0;
                if counter >= pitch_period {
                    counter -= pitch_period;
                    impulse = pitch_period.sqrt();
                }
            }
            pitch_period += increment;
            let n = random.sample();
            let value = noise_filter.sample(n) + pulse_filter.sample(impulse);
            ensure!(
                value.is_finite() && value.abs() < 1e8,
                "unstable mixed excitation at frame {t}"
            );
            output.push(value as f32);
        }
        // 140562bf0 commits both target period and the two filter frames.
        previous_period = current_period;
        noise_filter.finish_frame();
        pulse_filter.finish_frame();
    }
    Ok(output)
}

pub(super) fn filter(
    excitation: &[f32],
    mgc: &[[f64; 50]],
    period: usize,
    alpha: f64,
    pade_order: usize,
) -> Result<Vec<f32>> {
    ensure!(
        excitation.len() == mgc.len() * period,
        "filter frame counts disagree"
    );
    let mut filter = Mlsa::new(50, alpha, pade_order);
    let mut output = Vec::with_capacity(excitation.len());
    for (t, (samples, cepstrum)) in excitation.chunks_exact(period).zip(mgc).enumerate() {
        filter.set_frame(cepstrum, period);
        for &sample in samples {
            let value = filter.sample(f64::from(sample));
            ensure!(
                value.is_finite() && value.abs() < 1e10,
                "unstable final MLSA filter at frame {t}"
            );
            output.push(value as f32);
        }
        filter.finish_frame();
    }
    Ok(output)
}

/// MlsaCheck: FFT256, threshold6, fast=false, modification mode1 (1404e2670).
/// A uniform spectrum scaling has the same inverse transform as scaling the
/// gain-removed coefficient vector; this avoids an unnecessary round trip.
pub(super) fn stabilize(mgc: &mut [[f64; 50]], alpha: f64) -> usize {
    let basis: Vec<[(f64, f64); 50]> = (0..=128)
        .map(|k| {
            std::array::from_fn(|m| {
                let angle = PI * k as f64 * m as f64 / 128.0;
                (angle.cos(), -angle.sin())
            })
        })
        .collect();
    let mut modified = 0;
    for row in mgc {
        let mut gain = 0.0;
        let mut power = 1.0;
        for c in &*row {
            gain += c * power;
            power *= -alpha;
        }
        let mut centered = *row;
        centered[0] -= gain;
        let maximum = basis
            .iter()
            .map(|b| {
                let (mut re, mut im) = (0.0, 0.0);
                for (c, (x, y)) in centered.iter().zip(b) {
                    re += c * x;
                    im += c * y;
                }
                (re * re + im * im).sqrt()
            })
            .fold(0.0, f64::max);
        if maximum > 6.0 {
            for (c, value) in row.iter_mut().zip(centered) {
                *c = value * (6.0 / maximum);
            }
            row[0] += gain;
            modified += 1;
        }
    }
    modified
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_cepstrum_is_identity_and_c0_controls_gain() {
        for width in [8, 50] {
            let mut filter = Mlsa::new(width, 0.55, 7);
            filter.set_frame(&vec![0.0; width], 240);
            for sample in [1.0, -0.5, 0.2, 0.0] {
                assert!((filter.sample(sample) - sample).abs() < 1e-12);
            }
            let mut cepstrum = vec![0.0; width];
            cepstrum[0] = 2.0_f64.ln();
            let mut filter = Mlsa::new(width, 0.55, 7);
            filter.set_frame(&cepstrum, 240);
            assert!((filter.sample(1.0) - 2.0).abs() < 1e-12);
        }
    }

    #[test]
    fn flat_noise_spectrum_has_only_a_gain() {
        let coefficients = SpectralTransform::new().analyze(&[0.5; 129]);
        assert!((coefficients[0] - 0.5f64.ln()).abs() < 1e-8);
        assert!(coefficients[1..].iter().all(|c| c.abs() < 1e-8));
    }

    #[test]
    fn excitation_is_finite_reproducible_and_not_silent() {
        let generate = || excitation(&[440f64.ln(); 3], &[[0.0; 8]; 3], 240, 48000, 7).unwrap();
        let a = generate();
        assert_eq!(a, generate());
        assert!(a.iter().all(|s| s.is_finite()));
        assert!(a.iter().any(|&s| s.abs() > 0.1));
    }

    #[test]
    fn spectrum_transform_uses_real_fft_without_doubled_coefficients() {
        let transform = SpectralTransform::new();
        let mut cep = [0.0; 8];
        cep[1] = 1.0;
        let amplitudes = transform.amplitudes(&cep);
        assert!((amplitudes[0] - 1.0 / (1.0 + 1.0f64.exp())).abs() < 1e-14);
        assert!((amplitudes[64] - 0.5).abs() < 1e-14);
        assert!((amplitudes[128] - 1.0 / (1.0 + (-1.0f64).exp())).abs() < 1e-14);
        let restored = transform.analyze(&amplitudes);
        assert!((restored[1] + 0.5).abs() < 1e-12);
    }

    #[test]
    fn polar_random_matches_recovered_lcg_sequence() {
        let mut rng = Gaussian {
            state: 1,
            spare: None,
        };
        assert_eq!(rng.uniform(), 16838.0 / 32767.0);
        assert_eq!(rng.uniform(), 5758.0 / 32767.0);
    }

    #[test]
    fn stability_correction_preserves_gain_and_bounds_the_spectrum() {
        let mut row = [0.0; 50];
        row[0] = 2.0;
        row[1] = 20.0;
        let gain = 2.0 - 0.55 * 20.0;
        let mut frames = [row];
        assert_eq!(stabilize(&mut frames, 0.55), 1);
        assert!((frames[0][0] - 0.55 * frames[0][1] - gain).abs() < 1e-12);
        assert_eq!(stabilize(&mut frames, 0.55), 0);
    }
}
