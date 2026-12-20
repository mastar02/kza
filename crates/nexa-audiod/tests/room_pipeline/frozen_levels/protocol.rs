//! Test-only input. Frozen scores and PCM from the same synthetic FT97 slot.
//! No filenames, opaque objects or words cross the protocol.
use std::io::Read;
use std::sync::Arc;

use nexa_audiod::dsp::{FRAME_SAMPLES, frame_rms};
use ring::digest::{Context, SHA256};

pub(super) struct Bank {
    total: usize,
    left: usize,
    next: usize,
    max_frames: usize,
}

pub(super) struct Slot {
    pub(super) index: usize,
    pub(super) seal: String,
    pub(super) pcm: Arc<[f32]>,
    pub(super) scores: Vec<[f32; 4]>,
}

type Checked<T> = Result<T, &'static str>;

fn read<const N: usize>(input: &mut impl Read) -> Checked<[u8; N]> {
    let mut v = [0; N];
    input.read_exact(&mut v).map_err(|_| "short record")?;
    Ok(v)
}

fn u32le(b: &[u8]) -> usize {
    u32::from_le_bytes(b.try_into().unwrap()) as usize
}

impl Bank {
    pub(super) fn open(input: &mut impl Read) -> Checked<Self> {
        if read::<8>(input)? != *b"LP154v1\0" {
            return Err("version");
        }
        let total = u32le(&read::<4>(input)?);
        let left = u32le(&read::<4>(input)?);
        let max_frames = match (total, left) {
            (1204, 1204) => 312,
            (240, 236) | (1536, 1528) => 187,
            _ => return Err("unrecognized bank"),
        };
        Ok(Self {
            total,
            left,
            next: 0,
            max_frames,
        })
    }

    pub(super) fn next(&mut self, input: &mut impl Read) -> Checked<Option<Arc<Slot>>> {
        if self.left == 0 {
            return match input.read(&mut [0u8; 1]) {
                Ok(0) => Ok(None),
                _ => Err("trailing input"),
            };
        }
        let header = read::<8>(input)?;
        let index = u32le(&header[..4]);
        let frames = u32le(&header[4..]);
        let absent =
            |i: usize| matches!((self.total,i),(240,90|91|144|145)|(1536,160..=163|504..=507));
        while absent(self.next) {
            self.next += 1;
        }
        if index != self.next
            || index > self.total - self.left
            || !(1..=self.max_frames).contains(&frames)
        {
            return Err("slot bounds");
        }
        let mut digest = Context::new(&SHA256);
        digest.update(&header);
        let mut scores = Vec::with_capacity(frames);
        for _ in 0..frames {
            let raw = read::<16>(input)?;
            digest.update(&raw);
            let row = raw.as_chunks::<4>().0;
            let values = std::array::from_fn::<_, 4, _>(|i| f32::from_le_bytes(row[i]));
            if !values.iter().all(|x| (0.0..=1.).contains(x)) {
                return Err("score bounds");
            }
            scores.push(values);
        }
        let mut pcm = Vec::with_capacity(frames * FRAME_SAMPLES);
        for score in &scores {
            let raw = read::<{ 2 * FRAME_SAMPLES }>(input)?;
            digest.update(&raw);
            let start = pcm.len();
            pcm.extend(
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.),
            );
            if frame_rms(&pcm[start..]).to_bits() != score[1].to_bits() {
                return Err("frame power");
            }
        }
        self.next = index + 1;
        self.left -= 1;
        let seal = digest
            .finish()
            .as_ref()
            .iter()
            .fold(String::with_capacity(64), |mut s, b| {
                use std::fmt::Write;
                write!(s, "{b:02x}").unwrap();
                s
            });
        Ok(Some(Arc::new(Slot {
            index,
            seal,
            pcm: pcm.into(),
            scores,
        })))
    }
}
