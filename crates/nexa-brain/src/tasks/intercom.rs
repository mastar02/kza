use super::*;

// The classifier preserves the raw complement after the verb. A wake or
// courtesy prefix changes the verb's word index. Only the text between the
// verb and literal can name a destination, never the message itself.
fn destination(intent: &HouseholdIntent, input: &str) -> Result<Option<String>, &'static str> {
    let (start, end) = intent.literal_span.ok_or(CLARIFY)?;
    let prefix = input
        .get(..end)
        .and_then(|text| text.trim_end().strip_suffix(&intent.complement))
        .and_then(|head| input.get(head.len()..start))
        .ok_or(CLARIFY)?;
    let prefix = words(prefix);
    let prefix = prefix.strip_suffix(" que").unwrap_or(&prefix);
    match prefix {
        "" | "que" => Ok(None),
        _ => match prefix.split_once(' ') {
            Some(("en" | "a" | "al" | "por" | "para", name)) => Ok(Some(name.into())),
            _ => Err("¿En qué habitación?"),
        },
    }
}

impl Brain {
    pub(crate) fn intercom_needs_source(intent: &HouseholdIntent, input: &str) -> bool {
        matches!(destination(intent, input), Ok(None))
    }

    pub(crate) fn intercom(&self) -> Result<Intercom, Status> {
        Intercom::new(
            self.config
                .rooms
                .rooms
                .iter()
                .map(|room| Zone {
                    id: self.output_zone(&room.room_id),
                    output: room.ma1260_zone.to_string(),
                })
                .collect(),
        )
        .map_err(household_status)
    }

    pub(super) async fn voice_intercom(
        &self,
        intent: &HouseholdIntent,
        input: &str,
        turn: &Turn,
        conversation: &str,
    ) -> Result<String, Status> {
        let Some((start, end)) = intent.literal_span else {
            return Ok(CLARIFY.into());
        };
        let raw = input.get(start..end).unwrap_or_default().trim();
        let message = if let Some((body, close)) =
            [('«', '»'), ('"', '"'), ('\'', '\''), ('“', '”'), ('‘', '’')]
                .into_iter()
                .find_map(|(open, close)| raw.strip_prefix(open).map(|tail| (tail, close)))
        {
            let Some((literal, rest)) = body.split_once(close) else {
                return Ok(CLARIFY.into());
            };
            if !rest.trim_matches([' ', '.', '!', '?']).is_empty() {
                return Ok(SEPARATE_INTERCOM.into());
            }
            literal.trim()
        } else {
            raw
        };
        if message.is_empty() || message.chars().count() > 320 {
            return Ok(CLARIFY.into());
        }
        let destination = match destination(intent, input) {
            Ok(destination) => destination,
            Err(message) => return Ok(message.into()),
        };
        let destination = destination.as_deref();
        let all = matches!(
            destination,
            Some("toda la casa" | "todo el hogar" | "todos lados" | "todas las habitaciones")
        );
        let mut target = turn.zone.as_str();
        if let Some(name) = destination
            && !all
        {
            let name = name
                .strip_prefix("la ")
                .or_else(|| name.strip_prefix("el "))
                .unwrap_or(name);
            let mut rooms = self.config.rooms.rooms.iter().filter(|room| {
                name == room.room_id
                    || canonical_room(name) == Some(room.room_id.as_str())
                    || name == words(&room.name)
            });
            let (Some(room), None) = (rooms.next(), rooms.next()) else {
                return Ok("¿En qué habitación?".into());
            };
            target = &room.room_id;
        }
        let intercom = self.intercom()?;
        let target = self.output_zone(target);
        let ids = [target.as_str()];
        let targets = if all {
            nexa_household::intercom::Targets::All
        } else {
            nexa_household::intercom::Targets::Zones(&ids)
        };
        let mut heard = false;
        let mut uncertain = false;
        let mut channels = std::collections::HashSet::new();
        for zone in intercom.route(targets).map_err(household_status)? {
            if !channels.insert(&zone.output) {
                continue;
            }
            let Some(room) = self.room_for_zone(&zone.id) else {
                continue;
            };
            let playback = if room == turn.zone {
                match self.say(turn, conversation, message).await {
                    Ok(receipt) if receipt.completed => Playback::Confirmed,
                    _ => Playback::Uncertain,
                }
            } else {
                self.announce(room, message).await
            };
            heard |= playback == Playback::Confirmed;
            uncertain |= playback != Playback::Confirmed;
        }
        Ok(match (heard, uncertain) {
            (true, false) => "Aviso enviado.",
            (true, true) => "El aviso se reprodujo en parte de las zonas.",
            _ => "No pude confirmar el aviso.",
        }
        .into())
    }

    /// Feed an alert observation from a local detector and announce new high-priority episodes.
    pub async fn observe_alert(
        &self,
        observation: AlertObservation<'_>,
    ) -> Result<AlertUpdate, Status> {
        let key = observation.key.to_owned();
        let message = observation.message.to_owned();
        let lifetime = observation.lifetime;
        let priority = observation.priority;
        let (update, preferences) = self
            .household
            .call(move |db| {
                let update = db.observe_alert(AlertObservation {
                    key: &key,
                    priority,
                    message: &message,
                    lifetime,
                })?;
                Ok((update, db.alert_preferences()?))
            })
            .await
            .map_err(household_status)?;
        let alert = match &update {
            AlertUpdate::Opened(alert) | AlertUpdate::Escalated(alert) => alert,
            AlertUpdate::Deduplicated(_) => return Ok(update),
        };
        self.event(
            LiveEventKind::Alert,
            "",
            "",
            json!({ "alert_id": alert.id.0, "revision": alert.revision }),
        );
        if update.should_announce() {
            let intercom = self.intercom()?;
            let zones = preferences.selected_zones(
                &intercom,
                Some(&self.config.core.household.default_output_zone),
            );
            let mut channels = std::collections::HashSet::new();
            for zone in zones {
                let Some(output) = intercom.zone(zone).map(|zone| &zone.output) else {
                    continue;
                };
                let Some(room) = self.room_for_zone(zone) else {
                    continue;
                };
                let muted = self
                    .quiet
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .contains(room);
                if !muted && channels.insert(output) {
                    self.announce(room, &alert.message).await;
                }
            }
        }
        Ok(update)
    }
}
