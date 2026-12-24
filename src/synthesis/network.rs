use anyhow::{Context, Result, anyhow, ensure};
use ort::{environment::Environment, session::Session, value::Tensor};
use std::sync::LazyLock;

pub(super) struct Network {
    session: Session,
    pub input_shapes: Vec<Vec<usize>>,
    pub output_shape: Vec<usize>,
}

impl Network {
    pub fn new(bytes: &[u8], threads: usize) -> Result<Self> {
        static ENV: LazyLock<ort::Result<Environment>> = LazyLock::new(|| ort::init().build());
        let env = ENV.as_ref().map_err(|e| anyhow!("{e}"))?;
        let session = Session::builder(env)?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("{e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_memory(bytes)
            .map_err(|e| anyhow!("{e}"))?;
        let shape = |outlet: &ort::value::Outlet| -> Result<Vec<usize>> {
            let shape = outlet.dtype().tensor_shape().context("expected tensor")?;
            ensure!(
                shape.len() == 3 && shape[0] == 1,
                "expected static [1,time,channels] tensor"
            );
            shape
                .iter()
                .map(|&n| {
                    ensure!(n > 0, "dynamic/empty tensors are unsupported");
                    Ok(n as usize)
                })
                .collect()
        };
        let input_shapes = session.inputs().iter().map(shape).collect::<Result<_>>()?;
        ensure!(session.outputs().len() == 1, "expected one model output");
        let output_shape = shape(&session.outputs()[0])?;
        Ok(Self {
            session,
            input_shapes,
            output_shape,
        })
    }

    pub fn run(&mut self, arrays: Vec<Vec<f32>>) -> Result<Vec<f32>> {
        ensure!(
            arrays.len() == self.input_shapes.len(),
            "model input count mismatch"
        );
        let mut inputs = Vec::new();
        for ((array, shape), outlet) in arrays
            .into_iter()
            .zip(&self.input_shapes)
            .zip(self.session.inputs())
        {
            ensure!(
                array.len() == shape.iter().product::<usize>(),
                "model tensor size mismatch"
            );
            ensure!(
                array.iter().all(|x| x.is_finite()),
                "non-finite model input"
            );
            inputs.push((
                outlet.name().to_owned(),
                Tensor::from_array((shape.clone(), array))?,
            ));
        }
        let outputs = self.session.run(inputs)?;
        let (_, output) = outputs[0].try_extract_tensor::<f32>()?;
        ensure!(
            output.iter().all(|x| x.is_finite()),
            "model returned NaN/Inf"
        );
        Ok(output.to_vec())
    }

    /// Evaluate static segments with repeated edge context and overlap blending.
    pub fn sequence(&mut self, rows: &[f32], overlap: usize) -> Result<Vec<f64>> {
        ensure!(self.input_shapes.len() == 1, "sequence expects one input");
        let segment = self.input_shapes[0][1];
        let width = self.input_shapes[0][2];
        let out_width = self.output_shape[2];
        ensure!(
            self.output_shape[1] == segment,
            "sequence time axis mismatch"
        );
        ensure!(
            rows.len().is_multiple_of(width) && !rows.is_empty(),
            "invalid feature matrix"
        );
        ensure!(overlap < segment, "overlap must be shorter than segment");
        let count = rows.len() / width;
        let mut predictions = Vec::new();
        for (begin, end) in intervals(count, segment, overlap) {
            let valid = end - begin;
            let mut padded = Vec::with_capacity(segment * width);
            padded.extend_from_slice(&rows[begin * width..end * width]);
            for _ in valid..segment {
                padded.extend_from_slice(&rows[(end - 1) * width..end * width]);
            }
            predictions.push(self.run(vec![padded])?);
        }
        Ok(blend(&predictions, count, segment, overlap, out_width))
    }
}

fn intervals(count: usize, segment: usize, overlap: usize) -> Vec<(usize, usize)> {
    let hop = segment - overlap;
    let half = overlap / 2;
    (0..count)
        .step_by(hop)
        .map(|core| (core.saturating_sub(half), (core + hop + half).min(count)))
        .collect()
}

fn blend(
    predictions: &[Vec<f32>],
    count: usize,
    segment: usize,
    overlap: usize,
    out_width: usize,
) -> Vec<f64> {
    let hop = segment - overlap;
    let half = overlap / 2;
    let mut output = vec![0.0; count * out_width];
    for t in 0..count {
        let k = t / hop;
        let i = t % hop;
        let offset = i + if k == 0 { 0 } else { half };
        let neighbor = if k > 0 && i < half {
            Some((
                k - 1,
                hop + i + if k == 1 { 0 } else { half },
                0.5 + i as f64 / (2 * half) as f64,
            ))
        } else if k + 1 < predictions.len() && hop - i < half {
            Some((
                k + 1,
                i - (hop - half),
                0.5 + (hop - i) as f64 / (2 * half) as f64,
            ))
        } else {
            None
        };
        for c in 0..out_width {
            let current = predictions[k][offset * out_width + c];
            output[t * out_width + c] = if let Some((other, j, w)) = neighbor {
                f64::from(predictions[other][j * out_width + c]) * (1.0 - w)
                    + f64::from(current) * w
            } else {
                f64::from(current)
            };
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cnn_windows_and_boundary_weights_match_reader_contract() {
        assert_eq!(
            intervals(2101, 1000, 200),
            [(0, 900), (700, 1700), (1500, 2101)]
        );
        assert_eq!(
            intervals(1201, 800, 200),
            [(0, 700), (500, 1201), (1100, 1201)]
        );
        let predictions = vec![vec![10.0; 1000], vec![20.0; 1000], vec![30.0; 1000]];
        let output = blend(&predictions, 1601, 1000, 200, 1);
        for (t, expected) in [
            (700, 10.0),
            (701, 10.05),
            (799, 14.95),
            (800, 15.0),
            (899, 19.95),
            (900, 20.0),
            (1600, 25.0),
        ] {
            assert!((output[t] - expected).abs() < 1e-12, "frame {t}");
        }
    }
}
