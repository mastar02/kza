//! VT2. All inputs have already been authenticated by the VT1 loader.
//! Use the exact same intervals, but exercise the worker queue this time.

use super::*;

pub(super) async fn measure(
    mut model: impl ShadowStt + 'static,
    crops: Vec<Crop>,
    threads: usize,
    reverse: bool,
) -> Result<Vec<u8>, AudioError> {
    let n = crops.len();
    if n < 3 || !(n + 3).is_multiple_of(4) {
        return Err(AudioError::Rejected);
    }
    // Keep the warmup outside all measurements and in the original order.
    if model.transcribe(&crops[0].padded)?.trim().is_empty() {
        return Err(AudioError::Rejected);
    }
    let shadow = SharedShadow::new(model);
    let mut rows = Vec::new();
    let mut order = (0..n + 3).collect::<Vec<_>>();
    if reverse {
        order.reverse();
    }
    for (batch, indices) in order.as_chunks::<4>().0.iter().enumerate() {
        let calls = indices.map(|position| &crops[position % n]);
        let samples = calls.map(|crop| {
            // Remove exactly the VT1 context; resolve adds it back once.
            crop.padded[PAD..crop.padded.len() - PAD].to_vec()
        });
        let outcomes = shadow.lab_burst(samples).await?;
        for (slot, (crop, result)) in calls.into_iter().zip(outcomes).enumerate() {
            let row = json!({
                "id":crop.id, "clip":crop.clip, "start":crop.start, "end":crop.end,
                "threads":threads, "reverse":reverse, "batch":batch, "slot":slot,
                "filler":indices[slot]>=n, "outcome":result.outcome,
                "worker_ms":result.worker_ms, "text":result.text,
                "elapsed_ns":result.elapsed_ns,
            });
            writeln!(rows, "{row}")?;
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Tap {
        calls: usize,
        fail: usize,
    }

    impl ShadowStt for Tap {
        fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
            self.calls += 1;
            if self.calls == self.fail {
                return Err(AudioError::Rejected);
            }
            let end = samples.len() - PAD;
            assert_eq!(end, PAD + FRAME_SAMPLES);
            assert!(
                samples[..PAD]
                    .iter()
                    .chain(&samples[end..])
                    .all(|x| x.to_bits() == 0)
            );
            let value = samples[PAD];
            assert!(samples[PAD..end].iter().all(|x| *x == value));
            if self.calls == 1 {
                assert_eq!(value, 0.125);
            }
            Ok(format!("{}-{}", (value * 8.) as u8, self.calls))
        }
    }

    fn inputs(n: usize) -> Vec<Crop> {
        (0..n)
            .map(|i| {
                let mut padded = vec![0.; 2 * PAD + FRAME_SAMPLES];
                padded[PAD..PAD + FRAME_SAMPLES].fill((i + 1) as f32 / 8.);
                Crop {
                    id: format!("case{i}"),
                    clip: i + 3,
                    start: i * FRAME_SAMPLES,
                    end: (i + 1) * FRAME_SAMPLES,
                    padded,
                }
            })
            .collect()
    }

    #[tokio::test]
    async fn mirrored_batches_preserve_delivery_index_payload_and_filler() {
        for reverse in [false, true] {
            let raw = measure(Tap { calls: 0, fail: 0 }, inputs(5), 2, reverse)
                .await
                .unwrap();
            let rows = std::str::from_utf8(&raw)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(rows.len(), 8);
            for (position, row) in rows.iter().enumerate() {
                let index = if reverse { 7 - position } else { position };
                let i = index % 5;
                assert_eq!(row["id"], format!("case{i}"));
                assert_eq!(row["clip"], i + 3);
                assert_eq!(row["batch"], position / 4);
                assert_eq!(row["slot"], position % 4);
                assert_eq!(row["start"], i * FRAME_SAMPLES);
                assert_eq!(row["end"], (i + 1) * FRAME_SAMPLES);
                assert_eq!(row["filler"], index >= 5);
                assert_eq!(row["text"], format!("{}-{}", i + 1, position + 2));
                assert_eq!(row["outcome"], "ok");
                assert!(row["worker_ms"].is_u64());
                assert!(row["elapsed_ns"].as_u64().unwrap() > 0);
                assert_eq!(row["threads"], 2);
                assert_eq!(row["reverse"], reverse);
            }
        }
    }

    #[tokio::test]
    async fn failed_warmup_last_batch_or_shape_cannot_return_partial_rows() {
        for (n, fail) in [(0, 0), (4, 0), (5, 1), (5, 9)] {
            assert!(
                measure(Tap { calls: 0, fail }, inputs(n), 4, false)
                    .await
                    .is_err()
            );
        }
    }
}
