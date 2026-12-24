//! Change exactly one property of an otherwise valid BA18 request.
//! Never reuse the previous house, memory, receipt or transcript.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Evidence {
    Reference,
    AtFloor,
    BelowFloor,
    Attempted,
    Same,
    HasParent,
    LowConfidence,
    LowWake,
    Contested,
    Ambiguous,
    Cut,
    Continuation,
    Conflicting,
    MissingVerifier,
    NoGrant,
    Shared,
}

impl Evidence {
    pub(super) fn configure(self, goal: Goal, cfg: &mut nexa_config::LoadedBundle) {
        match self {
            Self::MissingVerifier | Self::Conflicting => {
                cfg.core.audio.parakeet_model = "stt/verifier".into();
            }
            Self::NoGrant => {
                let permissions = &mut cfg.ha_controls;
                match goal {
                    Yellow | Dim => {
                        permissions.scenes.remove(SCENE);
                        let allow = if goal == Dim {
                            "rgb_color"
                        } else {
                            "brightness"
                        };
                        permissions
                            .entities
                            .insert(LIVING.into(), vec![allow.into()]);
                    }
                    LightOn | LightOff => {
                        permissions.room_lighting.remove("escritorio");
                        let allow = if goal == LightOn {
                            "turn_off"
                        } else {
                            "turn_on"
                        };
                        permissions
                            .entities
                            .insert(LIGHT.into(), vec![allow.into()]);
                    }
                    _ => panic!("invalid policy control"),
                }
            }
            Self::Shared => {
                cfg.ha_controls.room_lighting.remove("escritorio");
                for room in &mut cfg.rooms.rooms {
                    if room.room_id == "escritorio" {
                        room.default_light = Some(LIVING.into());
                    }
                }
                assert_eq!(
                    cfg.rooms
                        .rooms
                        .iter()
                        .filter(|room| room.default_light.as_deref() == Some(LIVING))
                        .count(),
                    2
                );
            }
            _ => (),
        }
    }

    pub(super) fn perturb(
        self,
        packet: &mut v1::AudioUtterance,
        read: &mut v1::TranscribeResponse,
    ) {
        match self {
            Self::AtFloor => packet.wake_score = 0.60,
            Self::BelowFloor => packet.wake_score = 0.599,
            Self::Attempted => packet.parakeet_latency_ms = 80,
            Self::Same => packet.parakeet_shadow_text.clone_from(&read.text),
            Self::HasParent => packet.follow_up_of = "previous".into(),
            Self::LowConfidence => read.avg_logprob = -1.30,
            Self::LowWake => packet.wake_score = 0.50,
            Self::Contested => packet.uncontested_wake = false,
            Self::Ambiguous => packet.ambiguous_source = true,
            Self::Cut => packet.leading_speech_cut = true,
            Self::Continuation => packet.continues_segment = true,
            Self::Conflicting => {
                packet.parakeet_shadow_text = "Nexa, ¿qué hora es?".into();
                packet.parakeet_latency_ms = 80;
            }
            _ => (),
        }
    }
}

macro_rules! cases {
    ($family:ident, $($id:ident => $fault:ident),+ $(,)?) => {
        mod $family {
            use super::*;
            $(
                #[tokio::test]
                async fn $id() -> Result {
                    let (goal, text) = super::super::$family::PHRASE;
                    trial(concat!(stringify!($family), "/", stringify!($id)), goal, text, false, Evidence::$fault).await
                }
            )+
        }
    };
}

macro_rules! guard {
    ($family:ident $(, $id:ident => $fault:ident)* ) => {
        cases!($family, weak => LowConfidence, wake => LowWake, rival => Contested,
               tied => Ambiguous, cut => Cut, continuation => Continuation,
               conflict => Conflicting, missing => MissingVerifier $(, $id => $fault)*);
    };
}

guard!(local_modal, denied => NoGrant);
guard!(local_beneficiary, denied => NoGrant);
guard!(whole_room_now);
guard!(whole_room_thanks);
guard!(color_beneficiary, denied => NoGrant, shared => Shared);
guard!(color_here, denied => NoGrant, shared => Shared);
guard!(color_noun, denied => NoGrant, shared => Shared);
guard!(brightness_first, denied => NoGrant, shared => Shared);
guard!(brightness_leave, denied => NoGrant, shared => Shared);
guard!(brightness_beneficiary, denied => NoGrant, shared => Shared);
