//! SI2-L. Whole synthetic utterances only, with no acoustic admission or dispatch.
//! See tests-v2/voice_lab/SOLO_LITERAL.md for the frozen language and input contract.

use std::{
    env,
    ffi::OsStr,
    fs::{self, File},
    io::{BufRead, BufReader, ErrorKind, Read, Write},
    os::unix::fs::{MetadataExt, PermissionsExt},
    path::{Path, PathBuf},
};

use nexa_nlu::{
    grammar::{CommandGrammar, Domain, GrammarMatch, Operation, Slots},
    normalize::{normalize_utterance, without_terminal_courtesy},
    world::{ClockQuery, parse_clock_query},
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Intent {
    None,
    On,
    Off,
    RoomOn,
    RoomOff,
    Yellow,
    Time,
    State,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Target {
    None,
    Here,
    Escritorio,
}

type Label = (Intent, Target);

// Preserve boundaries until every word and punctuation mark has been checked.
// The production head stripper also accepts aliases and repeated names.
fn after<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let tail = text.strip_prefix(prefix)?;
    tail.strip_prefix(',')
        .map(str::trim_start)
        .or_else(|| tail.strip_prefix(' '))
}

fn frame(text: &str) -> Option<(&str, char)> {
    let head = text.strip_prefix(['¿', '¡']);
    let body = after(head.unwrap_or(text), "nexa")?;
    let (surface, body) = if head.is_some() {
        (text, body)
    } else {
        (body, body.strip_prefix(['¿', '¡']).unwrap_or(body))
    };
    let (body, end) = match body.chars().last()? {
        c @ ('.' | '!' | '?') => (body.strip_suffix(c)?, c),
        _ => (body, ' '),
    };
    if (surface.starts_with('¿') && end != '?')
        || (surface.starts_with('¡') && end != '!')
        || body.contains(['.', '!', '?', '¡', '¿'])
    {
        return None;
    }
    let core = after(body, "por favor")
        .or_else(|| after(body, "porfa"))
        .unwrap_or_else(|| without_terminal_courtesy(body));
    Some((core, end))
}

fn lamp(words: &[&str]) -> Option<(bool, Target)> {
    let (noun, target) = match words {
        [noun @ .., "del", "escritorio"] => (noun, Target::Escritorio),
        _ => (words, Target::Here),
    };
    match noun {
        ["la", "luz"] => Some((false, target)),
        ["las", "luces"] => Some((true, target)),
        _ => None,
    }
}

fn yellow(words: &[&str]) -> Option<Target> {
    let (noun, plural) = match words {
        [noun @ .., "de", "color", "amarillo"] => return Some(lamp(noun)?.1),
        ["amarilla", noun @ ..] | [noun @ .., "amarilla"] => (noun, false),
        ["amarillas", noun @ ..] | [noun @ .., "amarillas"] => (noun, true),
        _ => return None,
    };
    let (lamps, target) = lamp(noun)?;
    (lamps == plural).then_some(target)
}

fn command(body: &str, words: &[&str]) -> Option<Label> {
    let (verb, rest) = words.split_first()?;
    let expected = match *verb {
        "prendé" | "prende" | "prendeme" | "préndeme" | "encendé" | "encende" | "encendeme"
        | "enciende" => Operation::On,
        "apagá" | "apaga" | "apagame" | "apágame" => Operation::Off,
        "poné" | "pone" | "pon" | "poneme" => Operation::SetLight,
        _ => return None,
    };
    let mut slots = Slots::default();
    let room_only = rest == ["el", "escritorio"];
    let target = if expected == Operation::SetLight {
        slots.rgb_color = Some([255, 255, 0]);
        yellow(rest)?
    } else if room_only {
        Target::Escritorio
    } else {
        lamp(rest)?.1
    };
    let GrammarMatch::Command(parsed) = CommandGrammar::default().parse(body, None) else {
        return None;
    };
    if parsed.domain != Domain::Light
        || parsed.operation != expected
        || parsed.room_only != room_only
        || parsed.room.as_deref() != (target == Target::Escritorio).then_some("escritorio")
        || parsed.slots != slots
    {
        return None;
    }
    let intent = match (parsed.operation, room_only) {
        (Operation::On, false) => Intent::On,
        (Operation::Off, false) => Intent::Off,
        (Operation::On, true) => Intent::RoomOn,
        (Operation::Off, true) => Intent::RoomOff,
        (Operation::SetLight, false) => Intent::Yellow,
        _ => return None,
    };
    Some((intent, target))
}

fn state(words: &[&str], end: char) -> Option<Label> {
    let (noun, plural) = match words {
        ["cómo" | "como", "está" | "esta", noun @ ..] => (noun, false),
        ["cómo" | "como", "están" | "estan", noun @ ..] => (noun, true),
        [
            "está" | "esta",
            "prendida" | "encendida" | "apagada",
            noun @ ..,
        ] if end == '?' => (noun, false),
        [
            "están" | "estan",
            "prendidas" | "encendidas" | "apagadas",
            noun @ ..,
        ] if end == '?' => (noun, true),
        _ => return None,
    };
    let (lamps, target) = lamp(noun)?;
    (lamps == plural).then_some((Intent::State, target))
}

fn literal(raw: &str) -> Option<Label> {
    if raw
        .chars()
        .any(|c| c.is_control() || (c.is_whitespace() && c != ' '))
    {
        return None;
    }
    let text = normalize_utterance(raw);
    let (body, end) = frame(&text)?;
    let words: Vec<_> = body.split(' ').collect();
    match words.as_slice() {
        ["qué" | "que", "hora", "es" | "tenemos"] | ["decime" | "dime", "la", "hora"] => {
            (parse_clock_query(body, &[]) == Some(ClockQuery::Time))
                .then_some((Intent::Time, Target::None))
        }
        words if end == '?' => state(words, end),
        words => state(words, end).or_else(|| command(body, words)),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reading {
    ordinal: usize,
    text: String,
}

#[derive(Serialize)]
struct ResultRow {
    ordinal: usize,
    intent: Intent,
    target: Target,
}

const MAX_ROWS: usize = 4096;
const MAX_LINE: usize = 16 * 1024;
const INVALID: &str = "invalid synthetic batch";
const UNAVAILABLE: &str = "synthetic files unavailable";
type Check<T> = Result<T, &'static str>;

// Bound even unterminated lines. Do not propagate JSON errors (unknown fields
// and type errors can include received text), paths or partially scored rows.
fn score(mut input: impl BufRead) -> Check<Vec<u8>> {
    let mut labels = Vec::new();
    let mut line = Vec::new();
    for ordinal in 0..=MAX_ROWS {
        line.clear();
        let size = Read::take(&mut input, (MAX_LINE + 1) as u64)
            .read_until(b'\n', &mut line)
            .map_err(|_| UNAVAILABLE)?;
        if size == 0 {
            return (ordinal > 0).then_some(labels).ok_or(INVALID);
        }
        // serde also accepts positional arrays for structs. Require an object.
        if ordinal == MAX_ROWS || size > MAX_LINE || !line.trim_ascii_start().starts_with(b"{") {
            return Err(INVALID);
        }
        let row: Reading = serde_json::from_slice(&line).map_err(|_| INVALID)?;
        if row.ordinal != ordinal {
            return Err(INVALID);
        }
        let (intent, target) = literal(&row.text).unwrap_or((Intent::None, Target::None));
        serde_json::to_writer(
            &mut labels,
            &ResultRow {
                ordinal,
                intent,
                target,
            },
        )
        .map_err(|_| INVALID)?;
        labels.push(b'\n');
    }
    Err(INVALID)
}

fn external_parent(path: &Path) -> Check<&Path> {
    let parent = path.parent().ok_or(UNAVAILABLE)?;
    if !path.is_absolute()
        || path.extension() != Some(OsStr::new("jsonl"))
        || parent.canonicalize().map_err(|_| UNAVAILABLE)?.as_os_str() != parent.as_os_str()
    {
        return Err(UNAVAILABLE);
    }
    for dir in parent.ancestors() {
        match fs::symlink_metadata(dir.join(".git")) {
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            _ => return Err(UNAVAILABLE),
        }
    }
    Ok(parent)
}

fn run(input: &Path, output: &Path) -> Check<()> {
    external_parent(input)?;
    let out_dir = external_parent(output)?;
    let info = input.symlink_metadata().map_err(|_| UNAVAILABLE)?;
    if !info.is_file() || info.nlink() != 1 {
        return Err(UNAVAILABLE);
    }
    let file = File::open(input).map_err(|_| UNAVAILABLE)?;
    let opened = file.metadata().map_err(|_| UNAVAILABLE)?;
    if (opened.dev(), opened.ino()) != (info.dev(), info.ino()) {
        return Err(UNAVAILABLE);
    }
    let labels = score(BufReader::new(file))?;
    let mut tmp = tempfile::NamedTempFile::new_in(out_dir).map_err(|_| UNAVAILABLE)?;
    tmp.as_file()
        .set_permissions(fs::Permissions::from_mode(0o600))
        .map_err(|_| UNAVAILABLE)?;
    tmp.write_all(&labels).map_err(|_| UNAVAILABLE)?;
    tmp.persist_noclobber(output).map_err(|_| UNAVAILABLE)?;
    Ok(())
}

#[test]
#[ignore = "explicit local synthetic JSONL paths required"]
fn synthetic_solo_literal_jsonl() -> Check<()> {
    let path = |name| env::var_os(name).map(PathBuf::from).ok_or(UNAVAILABLE);
    run(
        &path("KZA_SOLO_TEXT_INPUT")?,
        &path("KZA_SOLO_TEXT_OUTPUT")?,
    )
}

#[test]
fn full_utterances_distinguish_fixture_room_color_and_query() {
    use Intent::{Off, On, RoomOff, RoomOn, State, Time, Yellow};
    use Target::{Escritorio, Here};
    let requests = [
        ("Nexa, prendé la luz", On, Here),
        ("Nexa, apagá la luz", Off, Here),
        ("Nexa, encendé la luz del escritorio", On, Escritorio),
        ("Nexa, prendé la luz del escritorio", On, Escritorio),
        ("Nexa, apagá la luz del escritorio", Off, Escritorio),
        ("Nexa, prendé el escritorio", RoomOn, Escritorio),
        ("Nexa, encendé el escritorio", RoomOn, Escritorio),
        ("Nexa, apagá el escritorio", RoomOff, Escritorio),
        ("Nexa, apagame el escritorio", RoomOff, Escritorio),
        ("Nexa, poné la luz amarilla", Yellow, Here),
        (
            "Nexa, poné la luz del escritorio de color amarillo",
            Yellow,
            Escritorio,
        ),
        ("Nexa, ¿cómo está la luz del escritorio?", State, Escritorio),
        ("Nexa, ¿qué hora es?", Time, Target::None),
        (
            "Nexa, ¿está prendida la luz del escritorio?",
            State,
            Escritorio,
        ),
        ("Nexa, ¿cómo está la luz?", State, Here),
        ("Nexa, decime la hora", Time, Target::None),
        ("Nexa, ¿qué hora tenemos?", Time, Target::None),
        ("¡NEXA,  por favor,  prendeme la luz!", On, Here),
        ("Nexa,apagame la luz, por favor.", Off, Here),
        ("Nexa ¡encendeme la luz!", On, Here),
        ("Nexa apagá las luces del escritorio", Off, Escritorio),
        ("Nexa, pone amarillas las luces.", Yellow, Here),
        ("Nexa, encende el escritorio,porfa", RoomOn, Escritorio),
        ("Nexa, ¡apaga\u{301} la luz!", Off, Here),
        ("¿Nexa, están apagadas las luces?", State, Here),
        ("Nexa ¿esta encendida la luz?", State, Here),
        (
            "Nexa como estan las luces del escritorio",
            State,
            Escritorio,
        ),
        ("Nexa que hora tenemos", Time, Target::None),
    ];
    for (index, (text, intent, target)) in requests.into_iter().enumerate() {
        assert_eq!(literal(text), Some((intent, target)), "case {index}");
    }
}

#[test]
fn names_markers_or_embedded_requests_do_not_suffice() {
    let controls = [
        "",
        "apagá la luz",
        "Néxa, apagá la luz",
        "Nexá, apagá la luz",
        "Nexá, ¿qué hora es?",
        "Nexaapagá la luz",
        "Nexas, prendé la luz",
        "Nexa, Nexa, prendé la luz",
        "Apagá la luz, Nexa",
        "Ella dijo Nexa, apagá la luz",
        "“Nexa, apagá la luz”",
        "Nexa, «apagá la luz»",
        "Nexa, no apagues la luz",
        "Nexa, no. Apagá la luz",
        "Nexa apagá la luz si querés",
        "Nexa, si podés apagá la luz",
        "Nexa apagá la luz o prendé el escritorio",
        "Nexa apagá la luz y el escritorio",
        "Nexa, prendé la luz del escritorio y apagá la luz",
        "Nexa, Sofía, prendé la luz",
        "Nexa, pedile que prenda la luz",
        "Nexa, apagá la luz mañana",
        "Nexa, prendé la luz no, apagá la luz",
        "Nexa, apagá la luz. No.",
        "Nexa, apagá la luz. Por favor.",
        "Nexa, por favor, apagá la luz, porfa",
        "Nexa,, apagá la luz",
        "Nexa. Apagá la luz",
        "Nexa: apagá la luz",
        "Nexa, apagá la luz!!",
        "Nexa, ¿apagá la luz?",
        "¿Nexa, poné la luz amarilla?",
        "Nexa, ¡apagá la luz?",
        "Nexa ¿qué hora es",
        "Nexa, qué hora es. ¿Qué hora es?",
        "Nexa, me preguntaste qué hora es",
        "Nexa ¿te acordás de qué hora es?",
        "Nexa, ¿qué hora es en Lima?",
        "Nexa, está apagada la luz.",
        "Nexa ¿están encendida las luces?",
        "Nexa, ¿cómo está el escritorio?",
        "Nexa, prendé el escritorio de cocina",
        "Nexa, apagá la luz del living",
        "Nexa, apagá la luz del escritorio del escritorio",
        "Nexa, prendé la luz y Cosmos",
        "Nexa, prendé el aire",
        "Nexa, apagala",
        "Nexa, la luz apagada",
        "Nexa, a paga la luz",
        "Nexa, apalame la luz",
        "Nexa, prender la luz",
        "Nexa, aprendé la luz",
        "Nexa, poné las luces amarilla",
        "Nexa, poné la luz amarilla al 40 por ciento",
        "Nexa, poné la luz amarilla y roja",
        "Nexa, poné el escritorio de color amarillo",
        "Nexa, apagá la luz\u{200b}",
        "Nexa,\napagá la luz",
        "Nexa apagá\u{a0}la luz",
    ];
    for (index, text) in controls.into_iter().enumerate() {
        assert_eq!(literal(text), None, "control {index}");
    }
}

#[test]
fn output_is_closed_ordered_and_never_echoes_received_values() -> Check<()> {
    let data = concat!(
        "{\"ordinal\":0,\"text\":\"Nexa, apagá la luz\"}\n",
        "{\"text\":\"synthetic sentinel\",\"ordinal\":1}\r\n",
        "{\"ordinal\":2,\"text\":\"\"}\n",
        "{\"ordinal\":3,\"text\":\"Nexa prendé el escritorio\"}\n",
        "{\"ordinal\":4,\"text\":\"Nexa, ¿qué hora es?\"}",
    );
    let expected = concat!(
        "{\"ordinal\":0,\"intent\":\"off\",\"target\":\"here\"}\n",
        "{\"ordinal\":1,\"intent\":\"none\",\"target\":\"none\"}\n",
        "{\"ordinal\":2,\"intent\":\"none\",\"target\":\"none\"}\n",
        "{\"ordinal\":3,\"intent\":\"room_on\",\"target\":\"escritorio\"}\n",
        "{\"ordinal\":4,\"intent\":\"time\",\"target\":\"none\"}\n",
    );
    assert!(score(data.as_bytes())? == expected.as_bytes());
    Ok(())
}

#[test]
fn malformed_or_misordered_batches_fail_without_dynamic_diagnostics() {
    for data in [
        "",
        "\n",
        r#"{"ordinal":1,"text":""}"#,
        r#"{"ordinal":-1,"text":""}"#,
        r#"{"ordinal":0.0,"text":""}"#,
        r#"{"ordinal":true,"text":""}"#,
        r#"{"ordinal":"0","text":""}"#,
        r#"{"ordinal":0,"text":null}"#,
        r#"{"ordinal":0,"text":0}"#,
        r#"{"ordinal":0,"text":false}"#,
        r#"{"ordinal":0,"text":"a","text":"b"}"#,
        r#"{"ordinal":0,"ordinal":0,"text":""}"#,
        r#"{"ordinal":0,"text":"","synthetic sentinel":1}"#,
        r#"{"ordinal":0}"#,
        r#"{"text":""}"#,
        r#" [0, "synthetic sentinel"]"#,
        r#"{"ordinal":0,"text":""} {}"#,
        "{\"ordinal\":0,\"text\":\"\"}\n\n",
        "{\"ordinal\":0,\"text\":\"\"}\n{\"ordinal\":0,\"text\":\"\"}",
        "{\"ordinal\":0,\"text\":\"\"}\n{\"ordinal\":2,\"text\":\"\"}",
    ] {
        assert!(matches!(score(data.as_bytes()), Err(INVALID)));
    }
    assert!(matches!(
        score(b"{\"ordinal\":0,\"text\":\"\xff\"}".as_slice()),
        Err(INVALID)
    ));
}

#[test]
fn complete_row_and_batch_limits_are_inclusive() -> Check<()> {
    let mut row = b"{\"ordinal\":0,\"text\":\"\"}".to_vec();
    row.resize(MAX_LINE - 1, b' ');
    row.push(b'\n');
    assert!(score(row.as_slice()).is_ok());
    row.insert(0, b' ');
    assert!(matches!(score(row.as_slice()), Err(INVALID)));

    let mut rows = Vec::new();
    for ordinal in 0..MAX_ROWS {
        writeln!(rows, "{{\"ordinal\":{ordinal},\"text\":\"\"}}").map_err(|_| UNAVAILABLE)?;
    }
    let output = score(rows.as_slice())?;
    assert_eq!(output.as_slice().lines().count(), MAX_ROWS);
    writeln!(rows, "{{\"ordinal\":{MAX_ROWS},\"text\":\"\"}}").map_err(|_| UNAVAILABLE)?;
    assert!(matches!(score(rows.as_slice()), Err(INVALID)));
    Ok(())
}

#[test]
fn only_publish_complete_private_results_outside_checkouts()
-> Result<(), Box<dyn std::error::Error>> {
    use std::os::unix::fs::symlink;

    let scratch = tempfile::tempdir_in("/tmp")?;
    let root = scratch.path().canonicalize()?;
    let input = root.join("in.jsonl");
    let output = root.join("out.jsonl");
    let linked = root.join("linked.jsonl");
    let nested = root.join("repository");
    fs::create_dir(&nested)?;
    fs::write(nested.join(".git"), "gitdir: synthetic")?;
    let inside = nested.join("in.jsonl");
    let good = "{\"ordinal\":0,\"text\":\"\"}\n";
    fs::write(&input, format!("{good}{{\"synthetic sentinel\":true}}\n"))?;
    assert_eq!(run(&input, &output), Err(INVALID));
    assert!(!output.exists());
    fs::write(&input, good)?;
    fs::write(&inside, good)?;
    assert_eq!(run(&inside, &output), Err(UNAVAILABLE));
    assert_eq!(run(&input, &nested.join("out.jsonl")), Err(UNAVAILABLE));
    assert_eq!(run(&input, Path::new("out.jsonl")), Err(UNAVAILABLE));
    assert_eq!(run(&input, &root.join("out.txt")), Err(UNAVAILABLE));
    symlink(&input, &linked)?;
    assert_eq!(run(&linked, &output), Err(UNAVAILABLE));
    assert_eq!(run(&input, &linked), Err(UNAVAILABLE));
    fs::remove_file(&linked)?;
    fs::hard_link(&input, &linked)?;
    assert_eq!(run(&linked, &output), Err(UNAVAILABLE));
    fs::remove_file(&linked)?;
    symlink(&root, &linked)?;
    assert_eq!(run(&linked.join("in.jsonl"), &output), Err(UNAVAILABLE));
    assert_eq!(run(&input, &linked.join("out.jsonl")), Err(UNAVAILABLE));
    assert!(!output.exists());
    assert_eq!(fs::read_to_string(&input)?, good);
    run(&input, &output)?;
    assert_eq!(output.metadata()?.permissions().mode() & 0o777, 0o600);
    let bytes = fs::read(&output)?;
    fs::write(&input, format!("{good}{{\"ordinal\":1,\"text\":\"\"}}\n"))?;
    assert_eq!(run(&input, &output), Err(UNAVAILABLE));
    assert!(bytes == fs::read(output)?);
    Ok(())
}
