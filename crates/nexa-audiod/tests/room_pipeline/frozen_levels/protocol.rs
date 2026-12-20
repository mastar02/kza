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

// Whole-stream receipts from the independently rebuilt FT97 sources.
// Check the exact input before feeding even the first frame to the pipeline.
// This is a closed regression fixture. A new bank needs its own review.
const BA1: (usize, &str) = (
    404_346_336,
    "963cf00b5672dbd0e47a41cea7e52a8ebadc775974655cfd945d817c43e95448",
);
const VD54: (usize, &str) = (
    83_922_832,
    "70333a31d46e4b67fc50f432a95d8419a472d64c5e5fae597381512eacf23386",
);
const VD86: (usize, &str) = (
    549_802_768,
    "4fb69b0b271134ca9b92a7253515c9e0b8e6e5ef058e99b03d653b3c490158c9",
);

fn fingerprint(digest: Context) -> String {
    digest
        .finish()
        .as_ref()
        .iter()
        .fold(String::with_capacity(64), |mut s, b| {
            use std::fmt::Write;
            write!(s, "{b:02x}").unwrap();
            s
        })
}

fn read_bound(mut input: impl Read, header: [u8; 16], receipt: (usize, &str)) -> Checked<Vec<u8>> {
    let (size, expected) = receipt;
    let remaining = size.checked_sub(header.len()).ok_or("invalid receipt")?;
    let mut bytes = Vec::with_capacity(size.min(1 << 20));
    bytes.extend_from_slice(&header);
    input
        .by_ref()
        .take(remaining as u64)
        .read_to_end(&mut bytes)
        .map_err(|_| "input")?;
    if bytes.len() != size {
        return Err("truncated bank");
    }
    let mut digest = Context::new(&SHA256);
    digest.update(&bytes);
    if fingerprint(digest) != expected {
        return Err("changed bank");
    }
    eof(&mut input)?;
    Ok(bytes)
}

fn eof(input: &mut impl Read) -> Checked<()> {
    loop {
        match input.read(&mut [0; 1]) {
            Ok(0) => return Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return Err("input"),
            Ok(_) => return Err("trailing input"),
        }
    }
}

pub(super) fn verified(mut input: impl Read) -> Checked<(Vec<u8>, &'static str)> {
    let header = read::<16>(&mut input)?;
    let bank = Bank::open(&mut &header[..])?;
    let receipt = match bank.total {
        1204 => BA1,
        240 => VD54,
        1536 => VD86,
        _ => return Err("unknown receipt"),
    };
    let bytes = read_bound(&mut input, header, receipt)?;
    Ok((bytes, receipt.1))
}

#[test]
fn receipt_binds_header_payload_and_eof_before_replay() {
    let header = [7; 16];
    let body = [8, 9, 10];
    let mut digest = Context::new(&SHA256);
    digest.update(&header);
    digest.update(&body);
    let hash = fingerprint(digest);
    let receipt = (19, hash.as_str());
    assert_eq!(
        read_bound(&body[..], header, receipt).unwrap(),
        [&header[..], &body[..]].concat()
    );
    assert_eq!(
        read_bound(&body[..], [9; 16], receipt).unwrap_err(),
        "changed bank"
    );
    assert_eq!(
        read_bound(&[8, 10, 9][..], header, receipt).unwrap_err(),
        "changed bank"
    );
    assert_eq!(
        read_bound(&body[..2], header, receipt).unwrap_err(),
        "truncated bank"
    );
    assert_eq!(
        read_bound(&[8, 9, 10, 0][..], header, receipt).unwrap_err(),
        "trailing input"
    );
    assert_eq!(verified(&header[..]).unwrap_err(), "version");
    assert_eq!(
        read_bound(&body[..], header, (14, "")).unwrap_err(),
        "invalid receipt"
    );
    let mut empty = *b"LP154v1\0\0\0\0\0\0\0\0\0";
    assert_eq!(verified(&empty[..]).unwrap_err(), "unrecognized bank");
    empty[8..12].copy_from_slice(&240u32.to_le_bytes());
    empty[12..].copy_from_slice(&236u32.to_le_bytes());
    assert_eq!(verified(&empty[..]).unwrap_err(), "truncated bank");
}

#[test]
fn interrupted_eof_is_retried_and_cannot_hide_an_extra_byte() {
    struct Once(bool, u8);
    impl Read for Once {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            if !self.0 {
                self.0 = true;
                return Err(std::io::ErrorKind::Interrupted.into());
            }
            b[0] = 0;
            Ok(self.1 as usize)
        }
    }
    assert!(eof(&mut Once(false, 0)).is_ok());
    assert_eq!(eof(&mut Once(false, 1)), Err("trailing input"));
    struct Fault;
    impl Read for Fault {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
    }
    assert_eq!(eof(&mut Fault), Err("input"));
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
            return eof(input).map(|()| None);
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
            if !values
                .iter()
                .all(|x| !x.is_sign_negative() && (0.0..=1.).contains(x))
            {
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
        let seal = fingerprint(digest);
        Ok(Some(Arc::new(Slot {
            index,
            seal,
            pcm: pcm.into(),
            scores,
        })))
    }
}
