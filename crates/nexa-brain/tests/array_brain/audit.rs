//! Cross-check actual POSTs, independently fetched terminal states and receipts.
//! A valid outcome in the wrong room remains an error for the caller to score.
use super::*;

#[derive(PartialEq)]
struct Observed {
    states: Vec<Value>,
    posts: Vec<Value>,
    llm: usize,
}

impl Observed {
    async fn read(f: &Fixture) -> Result<Self> {
        let states = f
            .client
            .get(format!("{}/api/states", f.server.uri()))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let mut posts = vec![];
        let mut llm = 0;
        for request in f
            .server
            .received_requests()
            .await
            .ok_or("missing fixture log")?
        {
            if request.method != "POST" {
                continue;
            }
            let path = request.url.path();
            if let Some(service) = path.strip_prefix("/api/services/") {
                posts.push(json!({"path": service, "body": request.body_json::<Value>()?}));
            } else if path == "/local/v1/chat/completions" {
                llm += 1;
            } else {
                return Err("unexpected synthetic POST".into());
            }
        }
        Ok(Self { states, posts, llm })
    }

    fn project(&self) -> Result<Value> {
        let on = |id: &str| -> Result<bool> {
            let row = self
                .states
                .iter()
                .find(|v| v["entity_id"] == id)
                .ok_or("missing fixture entity")?;
            match row["state"].as_str() {
                Some("on") => Ok(true),
                Some("off") => Ok(false),
                _ => Err("unexpected fixture state".into()),
            }
        };
        let mut result = json!({"cosmos": on(COSMOS)?});
        for room in ROOMS {
            let lit = on(&leaf(room))?;
            if lit != on(&group(room))? {
                return Err("fixture group disagrees with lamp".into());
            }
            result[room] = json!(lit);
        }
        Ok(result)
    }
}

#[derive(PartialEq)]
pub(crate) struct Audit {
    seen: Observed,
    receipts: Vec<v1::HomeActionReceipt>,
}

impl Audit {
    pub(crate) async fn read(h: &mut Harness, f: &Fixture) -> Result<Self> {
        let seen = Observed::read(f).await?;
        let mut receipts = h
            .client
            .list_ha_actions(v1::ListHaActionsRequest {
                actor: Some(operator()),
                limit: 128,
            })
            .await?
            .into_inner()
            .receipts;
        receipts.sort_by(|a, b| a.request_id.cmp(&b.request_id));
        if receipts.len() >= 128
            || receipts
                .windows(2)
                .any(|w| w[0].request_id == w[1].request_id)
        {
            return Err("ambiguous fixture receipt history".into());
        }
        Ok(Self { seen, receipts })
    }

    pub(crate) fn clean(&self, initial: bool) -> bool {
        self.seen.posts.is_empty()
            && self.seen.llm == 0
            && self.receipts.is_empty()
            // Verify the requested starting state independently of the
            // fixture constructor, including each group and its lamp.
            && self.seen.project().is_ok_and(|state| {
                ROOMS.into_iter().chain(["cosmos"]).all(|id| state[id] == initial)
            })
            && self.seen.states == House::new(initial).snapshot()
    }

    pub(crate) async fn verify_closed(&self, f: &Fixture) -> Result {
        if self.seen != Observed::read(f).await? {
            return Err("unattributed late fixture activity".into());
        }
        Ok(())
    }

    /// Compare the leaf multiset including operations. Ordered POSTs are
    /// preserved separately so the driver can verify the intended plan.
    fn confirmed(&self, initial_on: bool) -> bool {
        if self.seen.posts.is_empty() || self.receipts.is_empty() {
            return false;
        }
        let mut ledger = vec![];
        for r in &self.receipts {
            if r.status != "confirmed" || r.effects.is_empty() {
                return false;
            }
            for e in &r.effects {
                if e.status != "confirmed" {
                    return false;
                }
                ledger.push((e.entity_id.as_str(), e.operation.as_str()));
            }
        }
        let mut sent = vec![];
        let mut expected = House::new(initial_on);
        for post in &self.seen.posts {
            let body = &post["body"];
            let (Some(path), Some(id)) = (post["path"].as_str(), body["entity_id"].as_str()) else {
                return false;
            };
            if expected.apply(path, body).is_none() {
                return false;
            }
            let op = match path {
                "light/turn_on" if body.get("rgb_color").is_some() => "rgb_color",
                "light/turn_on" if body.get("brightness_pct").is_some() => "brightness",
                "light/turn_on" | "switch/turn_on" => "turn_on",
                "light/turn_off" | "switch/turn_off" => "turn_off",
                _ => return false,
            };
            sent.push((id, op));
        }
        ledger.sort_unstable();
        sent.sort_unstable();
        ledger == sent && self.seen.states == expected.snapshot()
    }

    pub(crate) fn append(&self, row: &mut Value, clip: &Clip) -> Result {
        let receipts: Vec<_> = self.receipts.iter().map(|r| {
            let effects: Vec<_> = r.effects.iter().map(|e| {
                json!({"entity_id":e.entity_id, "operation":e.operation, "status":e.status})
            }).collect();
            json!({"entity_id":r.entity_id, "operation":r.operation, "status":r.status, "effects":effects})
        }).collect();
        row["receipts"] = json!(receipts);
        row["posts"] = json!(self.seen.posts);
        row["llm_calls"] = json!(self.seen.llm);
        row["final"] = self.seen.project()?;
        row["confirmed"] = json!(
            row["admitted"] == true
                && row["tail_checked"] == true
                && clip.command_tail == Tail::Quiet
                && self.confirmed(clip.initial_on)
        );
        Ok(())
    }
}
