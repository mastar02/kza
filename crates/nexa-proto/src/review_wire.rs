//! Never expose review identifiers, digests, key material or payloads in Debug.
use crate::v1;
use std::fmt;

macro_rules! redact {
    ($($ty:ty),+ $(,)?) => {$(
        impl fmt::Debug for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("[private review]")
            }
        }
    )+};
}

redact!(
    v1::TranscribeRequest,
    v1::TranscribeResponse,
    v1::WakeReplay,
    v1::WakeRates,
    v1::TrialVoice,
    v1::LiteralProbe,
    v1::SpanishPair,
    v1::SpanishMarks,
);

#[cfg(feature = "private-pair")]
redact!(
    v1::ReviewFrame,
    v1::review_frame::Body,
    v1::ReviewDirective,
    v1::review_directive::Body,
    v1::ReviewHello,
    v1::ReviewGrant,
    v1::ReviewFetch,
    v1::ReviewSealed,
    v1::ReviewIncomplete,
);

#[cfg(all(test, feature = "private-pair"))]
mod tests {
    use crate::v1::{
        ReviewDirective, ReviewFetch, ReviewFrame, ReviewGrant, ReviewHello, ReviewSealed,
        review_directive::Body as Directive, review_frame::Body as Frame,
    };
    use prost::Message;

    fn check<T: Message + PartialEq + Default>(message: T) -> Result<(), prost::DecodeError> {
        let decoded = T::decode(message.encode_to_vec().as_slice())?;
        assert_eq!(message, decoded);
        assert_eq!(format!("{decoded:#?}"), "[private review]");
        Ok(())
    }

    #[test]
    fn epoch_presence_survives_nested_protobuf_even_at_boot() -> Result<(), prost::DecodeError> {
        for epoch in [None, Some(0), Some(42)] {
            let hello = ReviewHello {
                capture_epoch: epoch,
                cap_levels: false,
            };
            assert_eq!(hello.encode_to_vec().is_empty(), epoch.is_none());
            check(hello)?;
            let frame = Frame::Hello(hello);
            assert_eq!(format!("{frame:?}"), "[private review]");
            check(ReviewFrame { body: Some(frame) })?;
            let grant = ReviewGrant {
                session: vec![1; 16],
                capture_epoch: epoch,
                issued_at_unix_ms: 42,
                since_unix_ms: 41,
                room_ids: vec!["fixture".into()],
                incomplete_keys: vec![vec![7; 32]],
                cap_levels: true,
            };
            check(grant.clone())?;
            check(ReviewDirective {
                body: Some(Directive::Grant(grant)),
            })?;
            let fetch = ReviewFetch {
                capture_epoch: epoch,
                ticket: 3,
                ..Default::default()
            };
            check(fetch.clone())?;
            let directive = Directive::Fetch(fetch);
            assert_eq!(format!("{directive:?}"), "[private review]");
            check(ReviewDirective {
                body: Some(directive),
            })?;
        }
        let capped = crate::v1::ReviewIncomplete {
            utterance_id: "must-not-print".into(),
            body: vec![77; 16],
            ..Default::default()
        };
        check(capped.clone())?;
        check(ReviewFrame {
            body: Some(Frame::Incomplete(capped)),
        })?;
        let reply = ReviewSealed {
            ticket: 3,
            exchange_key: vec![2; 32],
            body: vec![7; 16],
        };
        check(reply.clone())?;
        check(ReviewFrame {
            body: Some(Frame::Sealed(reply)),
        })
    }
}

/// RT55, plain and then 160 ms of leading silence. Check the same
/// closed set after decryption and again at the private panel boundary.
/// A surface form never proves a command, even when both halves match.
pub fn valid_spanish_pair(codes: &[u8; 8]) -> bool {
    codes.as_chunks::<4>().0.iter().all(|marks| {
        matches!(
            marks,
            [0, 0, 0, 0] | [1..=2, 0..=4, 0..=3, 0] | [2, 0, 1..=3, 1..=4]
        )
    })
}

#[cfg(test)]
mod recognition {
    use crate::v1::{
        LiteralProbe, SpanishMarks, SpanishPair, TranscribeRequest, TranscribeResponse, TrialVoice,
        WakeRates, WakeReplay,
    };
    use prost::Message;

    fn redacted<T: Message + PartialEq + Default>(v: T) -> Result<(), prost::DecodeError> {
        let r = T::decode(v.encode_to_vec().as_slice())?;
        assert_eq!(v, r);
        assert_eq!(format!("{r:?}"), "[private review]");
        assert_eq!(format!("{r:#?}"), "[private review]");
        Ok(())
    }

    #[test]
    fn never_log_source_audio_words_or_diagnostic_codes() -> Result<(), prost::DecodeError> {
        let marks = SpanishMarks {
            address: Some(2),
            caution: Some(0),
            target: Some(1),
            action: Some(2),
        };
        redacted(marks)?;
        let pair = SpanishPair {
            recipe: 1,
            samples: Some(64000),
            plain: Some(marks),
            lead160: Some(SpanishMarks {
                address: Some(0),
                caution: Some(0),
                target: Some(0),
                action: Some(0),
            }),
        };
        redacted(pair)?;
        redacted(TrialVoice::default())?;
        redacted(LiteralProbe::default())?;
        redacted(WakeRates::default())?;
        let replay = WakeReplay {
            spanish_pair: Some(pair),
            ..Default::default()
        };
        redacted(replay.clone())?;
        redacted(TranscribeRequest {
            pcm_f32le: vec![1, 2, 3, 4],
            hotwords: "fixture".into(),
            ..Default::default()
        })?;
        redacted(TranscribeResponse {
            text: "fixture".into(),
            wake_replay: Some(replay),
            ..Default::default()
        })
    }
}
