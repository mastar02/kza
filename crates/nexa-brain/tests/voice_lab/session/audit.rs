//! Independent cumulative observations. Attribute only deltas between finished turns.

use super::*;

const SKIPS: [&str; 5] = [
    "duplicate_captures",
    "stale_captures",
    "expired_followups",
    "invalid_audio",
    "queue_full",
];

#[derive(Default, PartialEq, Eq)]
pub(super) struct Skips([usize; SKIPS.len()]);

impl Skips {
    pub(super) async fn read(h: &mut Harness) -> Result<Self> {
        let detail = h.client.get_health(v1::Empty {}).await?.into_inner().detail;
        let mut counts = Self::default();
        for (i, name) in SKIPS.iter().enumerate() {
            counts.0[i] = detail
                .split("; ")
                .filter_map(|pair| pair.split_once('='))
                .find_map(|(k, v)| (k == *name).then_some(v))
                .ok_or("missing admission counter")?
                .parse()?;
        }
        Ok(counts)
    }

    pub(super) fn change(&self, old: &Self) -> Result<Option<&'static str>> {
        let mut changed = None;
        for (i, name) in SKIPS.iter().enumerate() {
            match self.0[i].checked_sub(old.0[i]) {
                Some(0) => (),
                Some(1) if changed.is_none() => changed = Some(*name),
                _ => return Err("non-unit skip counter change".into()),
            }
        }
        Ok(changed)
    }

    pub(super) fn totals(&self) -> Value {
        Value::Object(
            SKIPS
                .iter()
                .zip(self.0)
                .map(|(k, v)| (k.to_string(), json!(v)))
                .collect(),
        )
    }
}

// Read the fixture directly, independently of Brain's potentially stale catalog.
async fn house(client: &reqwest::Client, server: &MockServer) -> Result<Value> {
    let states = client
        .get(format!("{}/api/states", server.uri()))
        .send()
        .await?
        .error_for_status()?
        .json::<Vec<Value>>()
        .await?;
    let find = |id: &str| {
        states
            .iter()
            .find(|v| v["entity_id"] == id)
            .ok_or("missing fixture state")
    };
    let lamp = find(LAMP)?;
    let attrs = &lamp["attributes"];
    let group = find(GROUP)?;
    if lamp["state"] != group["state"]
        || attrs["brightness"] != group["attributes"]["brightness"]
        || attrs["rgb_color"] != group["attributes"]["rgb_color"]
    {
        return Err("fixture group and lamp disagree".into());
    }
    Ok(json!({
        "light":lamp["state"], "brightness":attrs["brightness"], "rgb":attrs["rgb_color"],
        "cosmos":find(COSMOS)?["state"], "climate":find(AIR)?["state"],
    }))
}

#[derive(PartialEq)]
pub(super) struct Audit {
    pub(super) house: Value,
    posts: Vec<Value>,
    llm: usize,
    history: Vec<v1::HomeActionReceipt>,
}

impl Audit {
    pub(super) async fn read(
        h: &mut Harness,
        client: &reqwest::Client,
        server: &MockServer,
    ) -> Result<Self> {
        let house = house(client, server).await?;
        let mut posts = vec![];
        let mut llm = 0;
        for req in server.received_requests().await.ok_or("missing mock log")? {
            if req.method != "POST" {
                continue;
            }
            if let Some(path) = req.url.path().strip_prefix("/api/services/") {
                posts.push(json!({"path":path,"body":req.body_json::<Value>()?}));
            } else if req.url.path() == "/local/v1/chat/completions" {
                llm += 1;
            } else {
                return Err("unexpected session POST route".into());
            }
        }
        let mut history = h
            .client
            .list_ha_actions(v1::ListHaActionsRequest {
                actor: Some(operator()),
                limit: 128,
            })
            .await?
            .into_inner()
            .receipts;
        history.reverse();
        let mut ids = HashSet::new();
        if history.len() >= 128
            || history
                .iter()
                .any(|r| r.request_id.is_empty() || !ids.insert(&r.request_id))
        {
            return Err("ambiguous session history".into());
        }
        Ok(Self {
            house,
            posts,
            llm,
            history,
        })
    }

    pub(super) fn counts(&self) -> Value {
        json!({"posts":self.posts.len(),"llm_calls":self.llm,"receipts":self.history.len()})
    }

    pub(super) fn add_delta(&self, previous: &Self, row: &mut Value) -> Result {
        let posts = self
            .posts
            .strip_prefix(previous.posts.as_slice())
            .ok_or("lost POST")?;
        let history = self
            .history
            .strip_prefix(previous.history.as_slice())
            .ok_or("lost receipt")?;
        let mut ids = Vec::new();
        let mut observed = Vec::new();
        let mut confirmed = row["admitted"] == true && !posts.is_empty() && !history.is_empty();
        let mut receipts = Vec::new();
        for r in history {
            ids.push(&r.request_id);
            confirmed &= r.status == "confirmed" && !r.effects.is_empty();
            let effects: Vec<_> = r
                .effects
                .iter()
                .map(|e| {
                    observed.push(Some(e.entity_id.as_str()));
                    confirmed &= e.status == "confirmed";
                    json!({"entity_id":e.entity_id,"operation":e.operation,"status":e.status})
                })
                .collect();
            receipts.push(json!({"entity_id":r.entity_id,"operation":r.operation,
                "status":r.status,"effects":effects}));
        }
        let mut targets: Vec<_> = posts
            .iter()
            .map(|p| p["body"]["entity_id"].as_str())
            .collect();
        targets.sort_unstable();
        observed.sort_unstable();
        row["confirmed"] = json!(confirmed && targets == observed);
        row["llm_calls"] = json!(
            self.llm
                .checked_sub(previous.llm)
                .ok_or("lost model call")?
        );
        row["posts"] = json!(posts);
        row["receipts"] = Value::Array(receipts);
        row["session"]["request_ids"] = json!(ids);
        row["session"]["before"] = previous.house.clone();
        row["session"]["after"] = self.house.clone();
        Ok(())
    }

    pub(super) async fn verify_closed(&self, server: &MockServer) -> Result {
        let posts = server
            .received_requests()
            .await
            .ok_or("missing final log")?
            .iter()
            .filter(|r| r.method == "POST")
            .count();
        if posts != self.posts.len() + self.llm {
            return Err("late session effect".into());
        }
        Ok(())
    }
}
