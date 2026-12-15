use std::{
    fmt,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use arc_swap::ArcSwap;
use nexa_config::HomeAssistantConfig;
use reqwest::{Client, RequestBuilder, Response, StatusCode, Url, header::HeaderValue};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use thiserror::Error;
use tokio::{
    sync::{Semaphore, watch},
    time::Instant,
};

use crate::state::{EntityState, Observation, RefreshFailure, StateFrame, domain, is_fresh};

pub(crate) const MAX_STATE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum HaError {
    #[error("invalid Home Assistant client configuration")]
    InvalidConfiguration,
    #[error("Home Assistant transport failed or timed out")]
    Transport,
    #[error("Home Assistant returned HTTP {0}")]
    Http(StatusCode),
    #[error("Home Assistant access is paused")]
    AccessDenied,
    #[error("invalid Home Assistant response")]
    InvalidResponse,
    #[error("Home Assistant state sync is already running")]
    AlreadySyncing,
}

/// Read transport and atomically published state projection. Clones share the frame.
#[derive(Clone)]
pub struct HaClient {
    pub(crate) inner: Arc<ClientInner>,
}

pub(crate) struct ClientInner {
    http: Client,
    base: Url,
    authorization: HeaderValue,
    pub ws: Url,
    pub token: String,
    pub timeout: Duration,
    pub refresh_interval: Duration,
    pub unavailable_precheck: bool,
    weather_entity: String,
    frame: ArcSwap<StateFrame>,
    frame_writer: Mutex<()>,
    pub sync_slot: Semaphore,
    // Bound optional confirmation reads across concurrent control plans.
    pub confirmation_reads: Semaphore,
    pub published: watch::Sender<()>,
}

impl fmt::Debug for HaClient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("HaClient").finish_non_exhaustive()
    }
}

impl HaClient {
    pub fn new(
        config: &HomeAssistantConfig,
        access_token: impl Into<String>,
    ) -> Result<Self, HaError> {
        let mut base = Url::parse(&config.url).map_err(|_| HaError::InvalidConfiguration)?;
        if !matches!(base.scheme(), "http" | "https")
            || base.host_str().is_none()
            || !base.username().is_empty()
            || base.password().is_some()
            || base.query().is_some()
            || base.fragment().is_some()
            || config.timeout_ms == 0
            || config.full_refresh_interval_s == 0
            || config.cache_max_staleness_s == 0
        {
            return Err(HaError::InvalidConfiguration);
        }
        // Keep a trusted reverse-proxy prefix, if one was configured.
        if !base.path().ends_with('/') {
            base.path_segments_mut()
                .map_err(|_| HaError::InvalidConfiguration)?
                .push("");
        }
        let mut ws = base
            .join("api/websocket")
            .map_err(|_| HaError::InvalidConfiguration)?;
        ws.set_scheme(if base.scheme() == "https" {
            "wss"
        } else {
            "ws"
        })
        .map_err(|_| HaError::InvalidConfiguration)?;
        let token = access_token.into();
        if token.is_empty() || token.bytes().any(|byte| !byte.is_ascii_graphic()) {
            return Err(HaError::InvalidConfiguration);
        }
        let mut authorization = HeaderValue::from_str(&format!("Bearer {token}"))
            .map_err(|_| HaError::InvalidConfiguration)?;
        authorization.set_sensitive(true);
        let timeout = Duration::from_millis(config.timeout_ms);
        let refresh_interval = Duration::from_secs(config.full_refresh_interval_s);
        if Instant::now().checked_add(refresh_interval).is_none() {
            return Err(HaError::InvalidConfiguration);
        }
        let http = Client::builder()
            .timeout(timeout)
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()
            .map_err(|_| HaError::InvalidConfiguration)?;
        Ok(Self {
            inner: Arc::new(ClientInner {
                http,
                base,
                authorization,
                ws,
                token,
                timeout,
                refresh_interval,
                unavailable_precheck: config.unavailable_precheck_enabled,
                weather_entity: config.weather_entity.clone(),
                frame_writer: Mutex::new(()),
                frame: ArcSwap::from_pointee(StateFrame::empty(Duration::from_secs(
                    config.cache_max_staleness_s,
                ))),
                sync_slot: Semaphore::new(1),
                confirmation_reads: Semaphore::new(4),
                published: watch::channel(()).0,
            }),
        })
    }

    pub fn frame(&self) -> Arc<StateFrame> {
        self.inner.frame.load_full()
    }

    // A service can reject our token while a snapshot or an event is in flight.
    // Serialize only publication. Readers remain lock-free and no guard spans I/O.
    pub(crate) fn update_frame(
        &self,
        change: impl FnOnce(&StateFrame) -> Option<StateFrame>,
    ) -> bool {
        let _writer = self
            .inner
            .frame_writer
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.frame();
        let Some(mut next) = change(&current) else {
            return false;
        };
        // Full snapshots are built from scratch. Carry the counter through recovery
        // under the same lock as publication, including very short denials.
        let lost_access = !current.access_denied() && next.access_denied();
        next.access_epoch = current.access_epoch.wrapping_add(u64::from(lost_access));
        self.inner.frame.store(Arc::new(next));
        self.inner.published.send_replace(());
        true
    }

    pub(crate) fn reject_credential(&self) {
        self.update_frame(|current| {
            if current.credential_rejected_at.is_some() {
                return None;
            }
            let mut frame = current.clone();
            frame.credential_rejected_at = Some(Instant::now());
            frame.refresh_failure = Some(RefreshFailure::Unauthorized);
            Some(frame)
        });
    }

    fn request(&self, method: reqwest::Method, path: &str) -> Result<RequestBuilder, HaError> {
        let url = self
            .inner
            .base
            .join(path)
            .map_err(|_| HaError::InvalidConfiguration)?;
        Ok(self.inner.http.request(method, url).header(
            reqwest::header::AUTHORIZATION,
            self.inner.authorization.clone(),
        ))
    }

    // Only full refreshes may probe for recovery after a denial. A service-specific
    // 403 can be a narrower permission problem and does not invalidate the token.
    async fn send_authorized(&self, request: RequestBuilder) -> Result<Response, HaError> {
        if self.frame().access_denied() {
            return Err(HaError::AccessDenied);
        }
        send(request).await.inspect_err(|error| {
            if matches!(error, HaError::Http(StatusCode::UNAUTHORIZED)) {
                self.reject_credential();
            }
        })
    }

    async fn get<T: DeserializeOwned>(&self, path: &str, limit: usize) -> Result<T, HaError> {
        let request = self.request(reqwest::Method::GET, path)?;
        decode(self.send_authorized(request).await?, limit).await
    }

    /// Fetch only the configured daily forecast, sharing the control client's access gate.
    pub async fn daily_forecast(&self) -> Result<Value, HaError> {
        let entity = &self.inner.weather_entity;
        if domain(entity) != Some("weather") {
            return Err(HaError::InvalidConfiguration);
        }
        let request = self
            .request(
                reqwest::Method::POST,
                "api/services/weather/get_forecasts?return_response=true",
            )?
            .json(&serde_json::json!({"entity_id": entity, "type": "daily"}));
        let mut result: Value = decode(self.send_authorized(request).await?, 128 * 1024).await?;
        let forecast = result
            .get_mut("service_response")
            .and_then(|r| r.get_mut(entity))
            .and_then(|r| r.get_mut("forecast"))
            .filter(|f| f.is_array())
            .ok_or(HaError::InvalidResponse)?;
        Ok(forecast.take())
    }

    pub(crate) async fn snapshot(&self, as_of: Instant) -> Result<StateFrame, HaError> {
        let request = self.request(reqwest::Method::GET, "api/states")?;
        let rows: Vec<EntityState> = decode(send(request).await?, MAX_STATE_BYTES).await?;
        let mut frame = StateFrame::empty(self.frame().max_staleness());
        frame.snapshot_at = Some(as_of);
        for state in rows {
            if !state.valid() {
                return Err(HaError::InvalidResponse);
            }
            let previous = frame.entries.insert(
                state.entity_id().to_owned(),
                Observation {
                    state: Arc::new(state),
                    as_of,
                },
            );
            if previous.is_some() {
                return Err(HaError::InvalidResponse);
            }
        }
        Ok(frame)
    }

    pub(crate) async fn current_entity(&self, entity_id: &str) -> Result<Observation, HaError> {
        let frame = self.frame();
        // Disabling the cached precheck forces point reads. A fresh HA
        // unavailable response still prevents dispatch.
        if self.inner.unavailable_precheck
            && let Ok(observation) = frame.current(entity_id, Instant::now())
        {
            return Ok(observation.clone());
        }
        let point = self.read_entity(entity_id, MAX_STATE_BYTES).await?;
        let as_of = point.as_of;
        // Prefer state changes observed while the point read was in flight.
        let latest = self.frame();
        if !Arc::ptr_eq(&latest, &frame) {
            if latest
                .deletions
                .get(entity_id)
                .is_some_and(|deleted_at| *deleted_at >= as_of)
                || (latest
                    .snapshot_at
                    .is_some_and(|snapshot_at| snapshot_at > as_of)
                    && !latest.entries.contains_key(entity_id))
            {
                return Err(HaError::Http(StatusCode::NOT_FOUND));
            }
            if let Ok(current) = latest.current(entity_id, Instant::now())
                && current.as_of >= as_of
                && frame
                    .entries
                    .get(entity_id)
                    .is_none_or(|previous| !Arc::ptr_eq(&previous.state, &current.state))
            {
                return Ok(current.clone());
            }
        }
        Ok(point)
    }

    /// One uncached, authorized read. Its age starts before the request.
    /// Callers reconcile concurrent state changes before using the result.
    pub(crate) async fn read_entity(
        &self,
        entity_id: &str,
        limit: usize,
    ) -> Result<Observation, HaError> {
        let as_of = Instant::now();
        let state: EntityState = self.get(&format!("api/states/{entity_id}"), limit).await?;
        if !state.valid()
            || state.entity_id() != entity_id
            || !is_fresh(as_of, Instant::now(), self.frame().max_staleness())
        {
            return Err(HaError::InvalidResponse);
        }
        Ok(Observation {
            state: Arc::new(state),
            as_of,
        })
    }

    pub(crate) async fn temperature_is_celsius(&self) -> Result<bool, HaError> {
        let data: Value = self.get("api/config", MAX_STATE_BYTES).await?;
        Ok(data
            .pointer("/unit_system/temperature")
            .and_then(Value::as_str)
            == Some("°C"))
    }

    pub(crate) async fn call_service(
        &self,
        domain: &str,
        service: &str,
        body: &Map<String, Value>,
    ) -> Result<(), HaError> {
        let request = self.request(
            reqwest::Method::POST,
            &format!("api/services/{domain}/{service}"),
        )?;
        self.send_authorized(request.json(body)).await?;
        Ok(())
    }
}

async fn decode<T: DeserializeOwned>(mut response: Response, limit: usize) -> Result<T, HaError> {
    let mut data = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| HaError::Transport)? {
        if chunk.len() > limit - data.len() {
            tracing::warn!(
                reason = "response_too_large",
                limit_bytes = limit,
                "HA response exceeded the read limit"
            );
            return Err(HaError::InvalidResponse);
        }
        data.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&data).map_err(|_| HaError::InvalidResponse)
}

async fn send(request: RequestBuilder) -> Result<Response, HaError> {
    let response = request.send().await.map_err(|_| HaError::Transport)?;
    if !response.status().is_success() {
        return Err(HaError::Http(response.status()));
    }
    Ok(response)
}
