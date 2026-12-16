//! Private diagnostic head. Use a bounded read and verify the same bytes
//! passed to ORT. The primary still owns the only history and score.
use super::{DiagnosticHead, EMBEDDING_SIZE, OpenWakeWord};
use ort::{ep::CPU, session::Session};
use ring::digest::{SHA256, digest};
use rustix::fs::OFlags;
use std::{fs::OpenOptions, io::Read, os::unix::fs::OpenOptionsExt, path::Path};

const LEN: usize = 4_837;
const P12: [u8; 32] = [
    0x90, 0x85, 0xe2, 0x74, 0xc6, 0x23, 0x2e, 0x4c, 0x04, 0x67, 0xff, 0x44, 0xed, 0x36, 0x75, 0xbd,
    0x03, 0x19, 0xf0, 0xcb, 0x34, 0x60, 0xa4, 0x82, 0x38, 0x8a, 0xb2, 0x04, 0x8d, 0x2e, 0x21, 0x84,
];

fn read_head(path: &Path) -> Option<DiagnosticHead> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32)
        .open(path)
        .ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() != LEN as u64 {
        return None;
    }
    let mut data = Vec::with_capacity(LEN);
    file.take(LEN as u64 + 1).read_to_end(&mut data).ok()?;
    if data.len() != LEN || digest(&SHA256, &data).as_ref() != P12 {
        return None;
    }
    let classifier = Session::builder()
        .ok()?
        .with_execution_providers([CPU::default().build().error_on_failure()])
        .ok()?
        .with_intra_threads(1)
        .ok()?
        .with_inter_threads(1)
        .ok()?
        .commit_from_memory(&data)
        .ok()?;
    let [input] = classifier.inputs() else {
        return None;
    };
    let shape = input.dtype().tensor_shape()?;
    if !matches!(shape.as_ref(), [1 | -1, 12, 96]) {
        return None;
    }
    Some(DiagnosticHead {
        input: input.name().to_owned(),
        classifier,
    })
}

impl OpenWakeWord {
    /// Installation alone never grants permission to use a window.
    pub fn enable_private_meter(&mut self, path: &Path) -> bool {
        self.private = if self.window == 16 {
            read_head(path)
        } else {
            None
        };
        self.private.is_some()
    }

    pub(super) fn private_crossing(&mut self) -> Option<bool> {
        let head = self.private.as_mut()?;
        if self.embedding_history.len() != 16 * EMBEDDING_SIZE {
            return None;
        }
        match head.predict(self.embedding_history.make_contiguous()) {
            Ok(score) => Some(score >= 0.90),
            Err(_) => {
                self.private = None;
                None
            }
        }
    }

    #[cfg(feature = "voice-lab")]
    pub fn lab_private_crossing(&mut self) -> Option<bool> {
        self.private_crossing()
    }
}
