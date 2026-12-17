//! BA24. Exercise the real router, destination lookup and policy on a validated
//! synthetic bundle. There is no HA dependency or live device in these tests.
use super::*;
use crate::{
    Dependencies,
    clients::{UdsAudio, UdsMl, channel},
};
use nexa_config::{LoadedBundle, NexaConfig, RoomDefinition, RoomLightingConfig, RoomsConfig};
use nexa_nlu::{
    grammar::{HomeCommand, HomeStateQuery},
    router_engine::{Route, RouteContext},
};
use nexa_proto::v1::{
    HomeEffectReceipt, audio_service_client::AudioServiceClient, ml_service_client::MlServiceClient,
};
use std::sync::Arc;
use tonic::Code;

const LOCAL: &str = "Nexa, apagá la luz.";
const REMOTE: &str = "Nexa, apagá la luz del escritorio.";
const ROOM: &str = "Nexa, apagá el escritorio.";
const GROUP: &str = "light.grupo_escritorio";
const BULB: &str = "light.lampara_de_pie";
type TestResult<T = ()> = Result<T, crate::BrainError>;

fn room<'a>(b: &'a mut LoadedBundle, id: &str) -> &'a mut RoomDefinition {
    b.rooms
        .rooms
        .iter_mut()
        .find(|r| r.room_id == id)
        .unwrap_or_else(|| panic!("missing fixture room {id}"))
}

fn grant(b: &mut LoadedBundle, entity: &str) {
    b.ha_controls
        .entities
        .insert(entity.into(), vec!["turn_off".into(), "turn_on".into()]);
}

fn plan(b: &mut LoadedBundle) {
    let switch = "switch.escritorio_cosmos";
    for id in [GROUP, BULB, switch] {
        grant(b, id);
    }
    room(b, "escritorio").default_light = Some(GROUP.into());
    b.ha_controls.groups.insert(GROUP.into(), vec![BULB.into()]);
    b.ha_controls.room_lighting.insert(
        "escritorio".into(),
        RoomLightingConfig {
            light_group: GROUP.into(),
            cosmos_switch: switch.into(),
        },
    );
}

struct House {
    brain: Arc<Brain>,
    _dir: tempfile::TempDir,
}

impl Drop for House {
    fn drop(&mut self) {
        self.brain.shutdown();
    }
}

async fn house(setup: impl FnOnce(&mut LoadedBundle)) -> TestResult<House> {
    let dir = tempfile::tempdir()?;
    let mut core = NexaConfig::from_toml_str(include_str!("../../../../../config/nexa/nexa.toml"))?;
    core.paths.data_dir = dir.path().join("data");
    core.paths.runtime_dir = dir.path().join("run");
    core.paths.secrets_dir = dir.path().join("secrets");
    let rooms = RoomsConfig::load_file(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../config/nexa/rooms.example.toml"
    ))?;
    let mut cfg = LoadedBundle {
        core,
        rooms,
        ha_controls: Default::default(),
    };
    setup(&mut cfg);
    cfg.rooms.validate()?;
    cfg.ha_controls.validate()?;
    cfg.ha_controls.validate_room_lighting(&cfg.rooms)?;
    let ch = channel(&dir.path().join("unused.sock"));
    let brain = Brain::open(
        cfg,
        Dependencies {
            audio: Arc::new(UdsAudio(AudioServiceClient::new(ch.clone()))),
            ml: Arc::new(UdsMl(MlServiceClient::new(ch))),
            memory: None,
            home: None,
            clock: Arc::new(nexa_household::SystemClock::default()),
        },
    )
    .await?;
    Ok(House { brain, _dir: dir })
}

fn command(b: &Brain, source: &str, text: &str) -> HomeCommand {
    let turn = b.router.route(
        text,
        RouteContext {
            source_room: Some(source),
            acoustic_wake: true,
            wake_score: 0.91,
            rms: 0.04,
            ..Default::default()
        },
    );
    assert_ne!(b.room_lighting_utterance(&turn), Some(false), "{text}");
    let Route::Domotics(c) = turn.route else {
        panic!("expected typed command: {text}")
    };
    c
}

fn resolve(b: &Brain, source: &str, text: &str) -> Option<EffectIntent> {
    b.resolve_voice_action(&command(b, source, text), source)
}

// With home=None the last submission gate can only deny the operation
// or stop at the missing dependency. No socket, HA service or effect exists.
fn would_submit(b: &Brain, source: &str, text: &str) -> Option<EffectIntent> {
    let action = resolve(b, source, text)?;
    let result = b.submit_voice_home(
        "synthetic",
        &action,
        crate::home::VoiceOrigin::Command,
        None,
    );
    match result.err().map(|error| error.code()) {
        Some(Code::PermissionDenied) => None,
        Some(Code::Unavailable) => Some(action),
        other => panic!("unexpected submission result {other:?}"),
    }
}

fn off(id: &str) -> EffectIntent {
    EffectIntent {
        entity_id: id.into(),
        operation: Operation::TurnOff,
    }
}

fn confirmed_off(b: &Brain, id: &str) -> String {
    let receipt = HomeActionReceipt {
        entity_id: id.into(),
        operation: "turn_off".into(),
        status: "confirmed".into(),
        effects: vec![HomeEffectReceipt {
            entity_id: id.into(),
            operation: "turn_off".into(),
            status: "confirmed".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    b.voice_action_reply(&off(id), &Ok(receipt))
}

#[tokio::test]
async fn configured_slug_and_display_name_are_one_destination() -> TestResult {
    let h = house(|cfg| {
        let desk = room(cfg, "escritorio");
        desk.room_id = "puesto_sur".into();
        desk.default_light = Some("light.puesto_sur".into());
        grant(cfg, "light.puesto_sur");
    })
    .await?;
    let b = &h.brain;
    for (source, text) in [
        ("puesto_sur", LOCAL),
        ("cocina", REMOTE),
        ("cocina", "Nexa, apagá la luz de la oficina."),
    ] {
        assert_eq!(resolve(b, source, text), Some(off("light.puesto_sur")));
    }
    assert!(b.local_light_switch(&off("light.puesto_sur"), "escritorio"));
    assert_eq!(
        confirmed_off(b, "light.puesto_sur"),
        "Luz apagada en el escritorio."
    );
    Ok(())
}

#[tokio::test]
async fn two_spoken_locations_for_one_room_do_not_rename_the_confirmation() -> TestResult {
    let h = house(|cfg| {
        cfg.rooms.rooms.retain(|r| r.room_id != "escritorio");
        let living = room(cfg, "living");
        living.name = "Escritorio".into();
        living.default_light = Some("light.unica".into());
        grant(cfg, "light.unica");
    })
    .await?;
    let b = &h.brain;
    assert_eq!(resolve(b, "living", LOCAL), Some(off("light.unica")));
    assert_eq!(resolve(b, "cocina", REMOTE), Some(off("light.unica")));
    assert_eq!(confirmed_off(b, "light.unica"), "Listo.");
    assert!(!b.local_light_switch(&off("light.unica"), "escritorio"));
    Ok(())
}

#[tokio::test]
async fn implicit_unlisted_room_blocks_defaults_but_keeps_queries_and_an_explicit_fixture()
-> TestResult {
    let h = house(|cfg| {
        room(cfg, "escritorio").default_light = Some("light.taller".into());
        let other = room(cfg, "living");
        other.room_id = "taller".into();
        other.name = "Taller".into();
        other.default_light = None;
        grant(cfg, "light.taller");
        grant(cfg, BULB);
    })
    .await?;
    let b = &h.brain;
    let shared = off("light.taller");
    assert!(b.allow_home(&shared).is_ok());
    for (source, text) in [
        ("taller", LOCAL),
        ("escritorio", LOCAL),
        ("cocina", REMOTE),
        ("escritorio", ROOM),
    ] {
        assert!(resolve(b, source, text).is_none());
    }
    assert!(!b.local_light_switch(&shared, "escritorio"));
    assert_eq!(confirmed_off(b, "light.taller"), "Listo.");
    for id in ["taller", "escritorio"] {
        // An authorized lookup can reach the empty snapshot without a mutation.
        assert_eq!(
            b.home_state_reply(HomeStateQuery::Light(id.into())),
            "No tengo un estado reciente de ese dispositivo."
        );
    }
    assert_eq!(
        resolve(b, "escritorio", "Nexa, apagá la lámpara de pie."),
        Some(off(BULB))
    );
    assert!(b.allow_home(&off(BULB)).is_ok());
    Ok(())
}

#[tokio::test]
async fn inferred_canonical_room_without_a_microphone_cannot_share_the_fallback() -> TestResult {
    let h = house(|cfg| {
        room(cfg, "escritorio").default_light = Some("light.cuarto".into());
        grant(cfg, "light.cuarto");
    })
    .await?;
    let b = &h.brain;
    assert!(b.configured_room("cuarto").is_none());
    assert!(b.allow_home(&off("light.cuarto")).is_ok());
    for text in [
        LOCAL,
        "Nexa, apagá la luz del dormitorio.",
        "Nexa, prendé la luz del cuarto.",
    ] {
        assert!(resolve(b, "escritorio", text).is_none());
    }
    assert_eq!(confirmed_off(b, "light.cuarto"), "Listo.");
    Ok(())
}

#[tokio::test]
async fn preferred_group_and_separate_lamp_never_exchange_grants() -> TestResult {
    let h = house(|cfg| {
        room(cfg, "escritorio").default_light = Some("light.cuarto".into());
        grant(cfg, "light.cuarto");
        cfg.ha_controls
            .entities
            .insert("light.grupo_cuarto".into(), vec!["turn_on".into()]);
    })
    .await?;
    let b = &h.brain;
    let lamp = off("light.cuarto");
    assert_eq!(resolve(b, "escritorio", LOCAL), Some(lamp.clone()));
    assert!(b.allow_home(&lamp).is_ok());
    let group = off("light.grupo_cuarto");
    assert_eq!(
        resolve(b, "escritorio", "Nexa, apagá la luz del cuarto."),
        Some(group.clone())
    );
    assert_eq!(
        b.allow_home(&group).err().map(|e| e.code()),
        Some(Code::PermissionDenied)
    );
    assert_eq!(
        would_submit(b, "escritorio", "Nexa, apagá la luz del cuarto."),
        None
    );
    let on = EffectIntent {
        operation: Operation::TurnOn,
        ..group
    };
    assert_eq!(
        resolve(b, "escritorio", "Nexa, prendé la luz del cuarto."),
        Some(on.clone())
    );
    assert!(b.allow_home(&on).is_ok());
    assert_eq!(
        would_submit(b, "escritorio", "Nexa, prendé la luz del cuarto."),
        Some(on)
    );
    assert_eq!(
        confirmed_off(b, "light.cuarto"),
        "Luz apagada en el escritorio."
    );
    Ok(())
}

#[tokio::test]
async fn valid_plan_requires_explicit_unique_defaults_and_only_the_room_shorthand_expands()
-> TestResult {
    let h = house(plan).await?;
    let b = &h.brain;
    assert_eq!(resolve(b, "escritorio", LOCAL), Some(off(GROUP)));
    assert_eq!(resolve(b, "cocina", REMOTE), Some(off(GROUP)));
    let scope = off("nexa_room.escritorio");
    assert_eq!(resolve(b, "escritorio", ROOM), Some(scope.clone()));
    assert!(b.lighting_granted(&scope, crate::home::HomeOrigin::DirectVoice));
    assert_eq!(would_submit(b, "escritorio", ROOM), Some(scope.clone()));
    assert!(b.allow_home(&scope).is_err());
    let mut duplicate = b.config.rooms.clone();
    for other in &mut duplicate.rooms {
        if other.room_id == "living" {
            other.default_light = Some(GROUP.into());
        }
    }
    assert!(
        b.config
            .ha_controls
            .validate_room_lighting(&duplicate)
            .is_err()
    );
    Ok(())
}

#[tokio::test]
async fn explicit_lamp_uses_its_own_id_even_when_two_rooms_would_default_to_it() -> TestResult {
    let h = house(|cfg| {
        room(cfg, "escritorio").default_light = Some(BULB.into());
        room(cfg, "cocina").default_light = Some(BULB.into());
        grant(cfg, BULB);
    })
    .await?;
    let b = &h.brain;
    assert_eq!(b.lamp_with_two_owners("cocina", "escritorio"), Some(BULB));
    assert_eq!(b.lamp_with_two_owners("escritorio", "cocina"), Some(BULB));
    for (first, second) in [
        ("cocina", "cocina"),
        ("cocina", "oficina"),
        ("cocina", "living"),
        ("escritorio", ""),
        ("cocina", "Escritorio"),
    ] {
        assert_eq!(b.lamp_with_two_owners(first, second), None);
    }
    assert_eq!(resolve(b, "escritorio", LOCAL), None);
    assert_eq!(
        would_submit(b, "escritorio", "Nexa, apagá la lámpara de pie."),
        Some(off(BULB))
    );
    assert!(!b.local_light_switch(&off(BULB), "escritorio"));
    assert_eq!(confirmed_off(b, BULB), "Listo.");
    Ok(())
}

#[tokio::test]
async fn a_third_inferred_default_cannot_be_authorized_by_naming_two_rooms() -> TestResult {
    for inferred in [true, false] {
        let h = house(|cfg| {
            let light = if inferred {
                "light.cuarto"
            } else {
                "light.taller"
            };
            for key in ["escritorio", "cocina"] {
                room(cfg, key).default_light = Some(light.into());
            }
            if !inferred {
                let workshop = room(cfg, "living");
                workshop.room_id = "taller".into();
                workshop.name = "Taller".into();
                workshop.default_light = None;
            }
            grant(cfg, light);
        })
        .await?;
        let b = &h.brain;
        assert!(b.lamp_with_two_owners("escritorio", "cocina").is_none());
        assert!(b.lamp_with_two_owners("cocina", "escritorio").is_none());
        assert!(resolve(b, "cocina", LOCAL).is_none());
        assert!(resolve(b, "escritorio", LOCAL).is_none());
    }
    Ok(())
}

#[tokio::test]
async fn exact_id_precedes_a_different_rooms_display_alias_without_renaming_it() -> TestResult {
    let h = house(|cfg| {
        let other = room(cfg, "living");
        other.room_id = "taller".into();
        other.name = "Escritorio".into();
        other.default_light = Some("light.otro".into());
        grant(cfg, "light.escritorio");
        grant(cfg, "light.otro");
    })
    .await?;
    let b = &h.brain;
    assert_eq!(would_submit(b, "taller", LOCAL), Some(off("light.otro")));
    assert_eq!(
        would_submit(b, "taller", REMOTE),
        Some(off("light.escritorio"))
    );
    assert_eq!(confirmed_off(b, "light.otro"), "Listo.");
    assert_eq!(
        confirmed_off(b, "light.escritorio"),
        "Luz apagada en el escritorio."
    );
    Ok(())
}

#[tokio::test]
async fn implicit_local_target_cannot_jump_to_another_configured_room_through_an_alias()
-> TestResult {
    let h = house(|cfg| {
        let office = room(cfg, "living");
        office.room_id = "oficina".into();
        office.name = "Oficina".into();
        office.default_light = Some("light.compartida".into());
        room(cfg, "cocina").default_light = Some("light.compartida".into());
        grant(cfg, "light.compartida");
        grant(cfg, "light.escritorio");
    })
    .await?;
    let b = &h.brain;
    // They have distinct configured microphone IDs and distinct defaults.
    // Only the office shares its lamp with the kitchen.
    assert_eq!(
        b.room_device(Domain::Light, "oficina").as_deref(),
        Some("light.compartida")
    );
    assert_eq!(
        b.room_device(Domain::Light, "escritorio").as_deref(),
        Some("light.escritorio")
    );
    assert_eq!(would_submit(b, "cocina", LOCAL), None);
    assert_eq!(
        would_submit(b, "oficina", REMOTE),
        Some(off("light.escritorio"))
    );
    assert!(command(b, "oficina", LOCAL).target.is_empty());
    assert_eq!(
        would_submit(b, "oficina", LOCAL),
        None,
        "an unspoken room must not replace the source's shared default"
    );
    Ok(())
}

#[tokio::test]
async fn room_plan_cannot_expand_a_group_another_configured_room_uses_implicitly() -> TestResult {
    let h = house(|cfg| {
        plan(cfg);
        // The explicit group is unique in the file. An independent room
        // has no configured default and uses that same ID by fallback.
        let other = room(cfg, "living");
        other.room_id = "grupo_escritorio".into();
        other.name = "Taller".into();
        other.default_light = None;
    })
    .await?;
    let b = &h.brain;
    for id in ["escritorio", "grupo_escritorio"] {
        assert_eq!(b.room_device(Domain::Light, id).as_deref(), Some(GROUP));
        assert_eq!(would_submit(b, id, LOCAL), None);
    }
    assert_eq!(would_submit(b, "cocina", REMOTE), None);
    assert_eq!(confirmed_off(b, GROUP), "Listo.");
    assert!(command(b, "escritorio", ROOM).room_only);
    assert_eq!(
        would_submit(b, "escritorio", ROOM),
        None,
        "room shorthand would also change Cosmos despite a shared group"
    );
    Ok(())
}

#[tokio::test]
async fn conflicting_spoken_alias_never_overrides_a_distinct_configured_id() -> TestResult {
    let h = house(|cfg| {
        plan(cfg);
        let office = room(cfg, "living");
        office.room_id = "oficina".into();
        office.name = "Oficina".into();
        office.default_light = Some("light.estudio_sur".into());
        grant(cfg, "light.estudio_sur");
    })
    .await?;
    let b = &h.brain;
    assert_eq!(would_submit(b, "escritorio", LOCAL), Some(off(GROUP)));
    assert_eq!(would_submit(b, "oficina", REMOTE), Some(off(GROUP)));
    assert_eq!(
        would_submit(b, "oficina", ROOM),
        Some(off("nexa_room.escritorio"))
    );
    assert_eq!(
        would_submit(b, "cocina", "Nexa, apagá la luz de la oficina."),
        None
    );
    Ok(())
}

#[tokio::test]
async fn conflicting_spoken_alias_cannot_expand_another_rooms_plan() -> TestResult {
    let h = house(|cfg| {
        plan(cfg);
        let office = room(cfg, "living");
        office.room_id = "oficina".into();
        office.name = "Oficina".into();
        office.default_light = Some("light.otro".into());
        grant(cfg, "light.otro");
    })
    .await?;
    let b = &h.brain;
    assert_eq!(
        would_submit(b, "cocina", ROOM),
        Some(off("nexa_room.escritorio"))
    );
    // The utterance gate already rejected this wording. Independently
    // prove the typed resolver cannot expand it either.
    let turn = b.router.route(
        "Nexa, apagá la oficina.",
        RouteContext {
            source_room: Some("cocina"),
            acoustic_wake: true,
            wake_score: 0.91,
            rms: 0.04,
            ..Default::default()
        },
    );
    assert_eq!(b.room_lighting_utterance(&turn), Some(false));
    let Route::Domotics(cmd) = turn.route else {
        panic!("expected shorthand")
    };
    assert!(cmd.room_only);
    assert_eq!(b.resolve_voice_action(&cmd, "cocina"), None);
    Ok(())
}

#[tokio::test]
async fn one_configured_alias_cannot_redirect_a_local_device_of_another_domain() -> TestResult {
    let h = house(|cfg| {
        let office = room(cfg, "living");
        office.room_id = "oficina".into();
        office.name = "Oficina".into();
        office.default_climate = Some("climate.estudio".into());
        room(cfg, "escritorio").default_climate = Some("climate.desk".into());
    })
    .await?;
    let b = &h.brain;
    let cooling = "Nexa, apagá el aire.";
    assert_eq!(resolve(b, "oficina", cooling), None);
    assert_eq!(
        resolve(b, "escritorio", cooling),
        Some(EffectIntent {
            entity_id: "climate.desk".into(),
            operation: Operation::SetHvacMode {
                hvac_mode: HvacMode::Off
            },
        })
    );
    let mut cover = command(b, "oficina", LOCAL);
    cover.domain = Domain::Cover;
    cover.operation = nexa_nlu::grammar::Operation::CloseCover;
    assert_eq!(b.resolve_voice_action(&cover, "oficina"), None);
    assert_eq!(
        b.resolve_voice_action(&cover, "escritorio"),
        Some(EffectIntent {
            entity_id: "cover.escritorio".into(),
            operation: Operation::CloseCover,
        })
    );
    Ok(())
}

#[tokio::test]
async fn two_names_for_one_device_do_not_break_a_unique_source() -> TestResult {
    let h = house(|cfg| {
        let desk = room(cfg, "escritorio");
        desk.room_id = "oficina".into();
        desk.name = "Escritorio".into();
        desk.default_light = Some("light.ofi".into());
        grant(cfg, "light.ofi");
    })
    .await?;
    let b = &h.brain;
    for (source, phrase) in [
        ("oficina", LOCAL),
        ("cocina", REMOTE),
        ("cocina", "Nexa, apagá la luz de la oficina."),
    ] {
        assert_eq!(would_submit(b, source, phrase), Some(off("light.ofi")));
    }
    Ok(())
}

#[tokio::test]
async fn ambiguous_group_is_still_explicitly_addressable_in_the_panel_only() -> TestResult {
    use crate::home::HomeOrigin;
    let h = house(|cfg| {
        plan(cfg);
        let other = room(cfg, "living");
        other.room_id = "grupo_escritorio".into();
        other.name = "Taller".into();
        other.default_light = None;
    })
    .await?;
    let submit = |origin| {
        h.brain
            .submit_home("synthetic".into(), off("nexa_room.escritorio"), origin)
            .err()
            .map(|e| e.code())
    };
    // The missing dependency proves we reached the existing gate without
    // ever creating a service client. No new grants are introduced.
    assert_eq!(submit(HomeOrigin::Panel), Some(Code::Unavailable));
    for denied in [
        HomeOrigin::LanguageModel,
        HomeOrigin::Scheduled,
        HomeOrigin::DirectColor,
        HomeOrigin::DirectVoice,
    ] {
        assert_eq!(submit(denied), Some(Code::PermissionDenied));
    }
    Ok(())
}
