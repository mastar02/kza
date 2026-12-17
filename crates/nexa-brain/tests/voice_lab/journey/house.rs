//! One isolated TR1 fixture per wave. Observe requests in the same critical
//! section as the response, without consulting the expected goal or transcript.

use super::super::{House, Suggestion, fixture};
use crate::support::Result;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use wiremock::{Mock, MockServer, Request, ResponseTemplate, matchers::method};

#[cfg(test)]
#[path = "house/tests.rs"]
mod tests;

const SERVICES: &str = "/api/services/";
const CHAT: &str = "/local/v1/chat/completions";

pub(super) struct LabHouse {
    server: MockServer,
    journal: Arc<Mutex<Journal>>,
}

struct Journal {
    house: House,
    before: Value,
    initial_mode: String,
    proposal: Option<Suggestion>,
    first_status: Option<u16>,
    timeline: Vec<Value>,
}

// Keep TR1's four fields exact. HVAC is independent, including an unexpected
// change of mode on a request which was only meant to affect lighting.
fn state(house: &House) -> Value {
    json!({
        "light_on": house.light_on, "cosmos": house.cosmos,
        "brightness": house.brightness, "rgb": house.rgb,
    })
}

impl LabHouse {
    pub(super) async fn start(initial: &str, model: &str, fault: &str) -> Result<Self> {
        let (lamp, cosmos) = match initial {
            "off_off" => (false, false),
            "off_on" => (false, true),
            "on_off" => (true, false),
            "on_on" => (true, true),
            _ => return Err("invalid FJ1 initial state".into()),
        };
        let proposal = match model {
            "silent" => None,
            "turn_on" => Some(Suggestion::On),
            "turn_off" => Some(Suggestion::Off),
            _ => return Err("invalid FJ1 model".into()),
        };
        let first_status = match fault {
            "none" => None,
            "reject_first" => Some(400),
            "ignore_first" => Some(200),
            _ => return Err("invalid FJ1 service fault".into()),
        };
        // Move the fresh TR1 fixture under one lock shared with the journal.
        let house = Arc::into_inner(fixture(lamp, cosmos))
            .ok_or("shared FJ1 fixture")?
            .into_inner()
            .map_err(|_| "invalid FJ1 fixture")?;
        let journal = Arc::new(Mutex::new(Journal {
            before: state(&house),
            initial_mode: house.mode.clone(),
            house,
            proposal,
            first_status,
            timeline: Vec::new(),
        }));
        let server = MockServer::start().await;
        for verb in ["GET", "POST"] {
            let observer = Arc::clone(&journal);
            Mock::given(method(verb))
                .respond_with(move |req: &Request| match observer.lock() {
                    Ok(mut journal) => journal.respond(req),
                    Err(_) => ResponseTemplate::new(500),
                })
                .mount(&server)
                .await;
        }
        Ok(Self { server, journal })
    }

    pub(super) fn server(&self) -> &MockServer {
        &self.server
    }

    /// Call after the harness stops. Reading the fixture directly adds no
    /// synthetic confirmation GET. Only a successful GET of the relevant
    /// entity (or collection) exposes that part of the state to the client.
    pub(super) async fn report(&self) -> Result<Value> {
        let requests = self
            .server
            .received_requests()
            .await
            .ok_or("missing FJ1 log")?;
        let journal = self.journal.lock().map_err(|_| "invalid FJ1 journal")?;
        if requests.len() != journal.timeline.len() {
            return Err("incomplete FJ1 timeline".into());
        }
        let mut posts = Vec::new();
        let mut llm_calls = 0;
        for (req, step) in requests.iter().zip(&journal.timeline) {
            let path = req.url.path();
            if step["method"] != req.method.as_str() || step["path"] != path {
                return Err("inconsistent FJ1 request order".into());
            }
            match req.method.as_str() {
                "GET" => (),
                "POST" if path == CHAT => llm_calls += 1,
                "POST" => {
                    let service = path.strip_prefix(SERVICES).ok_or("unexpected FJ1 POST")?;
                    let body = req.body_json::<Value>().map_err(|_| "invalid FJ1 body")?;
                    posts.push(json!({"path": service, "body": body}));
                }
                _ => return Err("unexpected FJ1 request".into()),
            }
        }
        Ok(json!({
            "transition": {"before": journal.before, "after": state(&journal.house)},
            "climate": {"before": journal.initial_mode, "after": journal.house.mode},
            "posts": posts, "llm_calls": llm_calls,
            "suggestion": journal.proposal.map(Suggestion::operation),
            "timeline": journal.timeline,
        }))
    }
}

impl Journal {
    fn respond(&mut self, req: &Request) -> ResponseTemplate {
        let method = req.method.as_str();
        let path = req.url.path();
        let (status, response) = match method {
            "GET" => self.get(path),
            "POST" if path == CHAT => match self.proposal {
                Some(proposal) => (200, proposal.response()),
                None => (503, ResponseTemplate::new(503)),
            },
            "POST" => match path.strip_prefix(SERVICES) {
                Some(service) => self.service(service, req),
                None => (503, ResponseTemplate::new(503)),
            },
            _ => (405, ResponseTemplate::new(405)),
        };
        self.timeline.push(json!({
            "method": method, "path": path, "status": status,
            "state": state(&self.house), "mode": self.house.mode,
        }));
        response
    }

    fn get(&self, path: &str) -> (u16, ResponseTemplate) {
        let body = match path {
            "/api/config" => json!({"unit_system":{"temperature":"°C"}}),
            "/api/states" => Value::Array(self.house.snapshot()),
            _ => {
                let Some(row) = self
                    .house
                    .snapshot()
                    .into_iter()
                    .find(|r| path.strip_prefix("/api/states/") == r["entity_id"].as_str())
                else {
                    return (404, ResponseTemplate::new(404));
                };
                row
            }
        };
        (200, ResponseTemplate::new(200).set_body_json(body))
    }

    fn service(&mut self, service: &str, req: &Request) -> (u16, ResponseTemplate) {
        // Both first-service faults leave the fixture untouched. Subsequent
        // requests, including retries or an unsafe dependent, reach TR1.
        let status = self.first_status.take().unwrap_or_else(|| {
            if req
                .body_json::<Value>()
                .ok()
                .and_then(|body| self.house.apply(service, &body))
                .is_some()
            {
                200
            } else {
                400
            }
        });
        let response = ResponseTemplate::new(status);
        if status == 200 {
            (status, response.set_body_json(json!([])))
        } else {
            (status, response)
        }
    }
}
