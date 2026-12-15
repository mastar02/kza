use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    sync::{Arc, Mutex, PoisonError},
};

use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::{
    sync::{oneshot, watch},
    time::{Duration, Instant},
};

use crate::{
    breaker::{CircuitBreaker, CircuitBreakerConfig, Health},
    client::{HaClient, HaError},
    operations::{Operation, OperationError},
    policy::{ControlPolicy, EffectIntent, EffectPlan, PlanError},
    state::Observation,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionRequest {
    pub request_id: String,
    pub action: EffectIntent,
}

#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum ControlError {
    #[error("invalid request_id")]
    InvalidRequestId,
    #[error("request_id is already bound to a different action body")]
    IdempotencyConflict,
    #[error("action worker ended before recording a receipt")]
    ExecutionInterrupted,
}

impl ControlError {
    pub fn http_status_code(&self) -> u16 {
        match self {
            Self::InvalidRequestId => 400,
            Self::IdempotencyConflict => 409,
            Self::ExecutionInterrupted => 503,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotSentReason {
    Policy(PlanError),
    Unavailable,
    StateUnverified,
    PriorFailure,
    AccessDenied,
    Capability(OperationError),
    CircuitOpen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionStatus {
    /// Read-only lookup of an already admitted request. Never returned by execute().
    InProgress,
    NotSent(NotSentReason),
    /// HA accepted the service call. The device's physical effect is unverified.
    Accepted,
    /// A new HA observation matched every requested leaf after its dispatch.
    Confirmed,
    Rejected(u16),
    /// The service may have executed. Replaying this request is unsafe.
    Uncertain,
    /// At least one leaf was accepted before a subsequent leaf failed.
    Partial,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectReceipt {
    pub entity_id: String,
    pub operation: &'static str,
    pub status: ActionStatus,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionReceipt {
    pub request_id: String,
    pub entity_id: String,
    pub operation: &'static str,
    pub status: ActionStatus,
    pub effects: Vec<EffectReceipt>,
    pub completed_at_unix_ms: u64,
}

/// The mutation entry point for trusted callers with established control authority.
/// Clones share policy, FIFO lanes, breaker and the most recent completed receipts.
#[derive(Debug, Clone)]
pub struct ControlService {
    inner: Arc<ServiceInner>,
}

#[derive(Debug)]
struct ServiceInner {
    client: HaClient,
    policy: ControlPolicy,
    breaker: CircuitBreaker,
    confirmation: Option<Duration>,
    ledger: Mutex<Ledger>,
}

type ReceiptReceiver = watch::Receiver<Option<Arc<ActionReceipt>>>;

/// Read-only handle to an already submitted action. Dropping it neither cancels
/// dispatch nor changes the recorded result. Waiting cannot issue any HA calls.
pub struct PendingReceipt(ReceiptReceiver);

impl std::fmt::Debug for PendingReceipt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingReceipt").finish_non_exhaustive()
    }
}

impl PendingReceipt {
    pub async fn wait(mut self) -> Result<Arc<ActionReceipt>, ControlError> {
        loop {
            if let Some(receipt) = self.0.borrow_and_update().clone() {
                return Ok(receipt);
            }
            self.0
                .changed()
                .await
                .map_err(|_| ControlError::ExecutionInterrupted)?;
        }
    }
}

const COMPLETED_RECEIPT_LIMIT: usize = 1024;

#[derive(Debug, Default)]
struct Ledger {
    requests: HashMap<String, StoredRequest>,
    completed: VecDeque<String>,
    tails: HashMap<String, oneshot::Receiver<()>>,
}

#[derive(Debug)]
struct StoredRequest {
    body: EffectIntent,
    receipt: ReceiptReceiver,
}

struct Reservation {
    predecessors: Vec<oneshot::Receiver<()>>,
    completion: Vec<(String, oneshot::Sender<()>)>,
}

impl Ledger {
    fn record_completion(&mut self, request_id: String) {
        self.completed.push_back(request_id);
        if self.completed.len() > COMPLETED_RECEIPT_LIMIT
            && let Some(oldest) = self.completed.pop_front()
        {
            self.requests.remove(&oldest);
        }
    }

    fn release_lanes(&mut self, completion: Vec<(String, oneshot::Sender<()>)>) {
        for (entity_id, done) in completion {
            let _ = done.send(());
            // A successor owns its own unsignalled tail until its worker finishes.
            if self
                .tails
                .get_mut(&entity_id)
                .is_some_and(|tail| tail.try_recv().is_ok())
            {
                self.tails.remove(&entity_id);
            }
        }
    }

    fn reserve_lanes(&mut self, plan: &EffectPlan) -> Reservation {
        let entities: BTreeSet<_> = plan
            .references
            .keys()
            .chain(plan.leaves.iter().map(|effect| &effect.entity_id))
            .collect();
        let mut reservation = Reservation {
            predecessors: Vec::new(),
            completion: Vec::new(),
        };
        // Reserve all lanes atomically, so overlapping plans cannot wait on each other.
        for entity_id in entities {
            let (done, tail) = oneshot::channel();
            if let Some(previous) = self.tails.insert(entity_id.clone(), tail) {
                reservation.predecessors.push(previous);
            }
            reservation.completion.push((entity_id.clone(), done));
        }
        reservation
    }
}

impl ControlService {
    pub fn new(client: HaClient, policy: ControlPolicy) -> Self {
        Self::with_breaker(client, policy, CircuitBreakerConfig::default())
    }

    pub fn with_breaker(
        client: HaClient,
        policy: ControlPolicy,
        breaker_config: CircuitBreakerConfig,
    ) -> Self {
        Self::build(client, policy, breaker_config, None)
    }

    /// Enable bounded observation when the caller also drives HA state synchronization.
    pub fn with_confirmation(client: HaClient, policy: ControlPolicy, timeout: Duration) -> Self {
        Self::build(
            client,
            policy,
            CircuitBreakerConfig::default(),
            Some(timeout),
        )
    }

    fn build(
        client: HaClient,
        policy: ControlPolicy,
        breaker_config: CircuitBreakerConfig,
        confirmation: Option<Duration>,
    ) -> Self {
        Self {
            inner: Arc::new(ServiceInner {
                confirmation,
                client,
                policy,
                breaker: CircuitBreaker::new(breaker_config),
                ledger: Mutex::new(Ledger::default()),
            }),
        }
    }

    /// Expand the reviewed static policy for overlap checks. This makes no
    /// requests or reservations. Submission always plans again and checks
    /// live membership, availability and capabilities before dispatch.
    pub fn preview_effects(&self, action: &EffectIntent) -> Result<Vec<EffectIntent>, PlanError> {
        self.inner.policy.plan(action).map(|plan| plan.leaves)
    }

    /// A matching retry waits for or reuses the original receipt, even if its caller was cancelled.
    pub async fn execute(
        &self,
        request: ActionRequest,
    ) -> Result<Arc<ActionReceipt>, ControlError> {
        self.execute_with_clock(request, || {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .ok()
                .and_then(|d| d.as_millis().try_into().ok())
                .unwrap_or(0)
        })
        .await
    }

    /// Stamp completion in the worker, even if its original caller was interrupted.
    pub async fn execute_with_clock(
        &self,
        request: ActionRequest,
        now: impl Fn() -> u64 + Send + 'static,
    ) -> Result<Arc<ActionReceipt>, ControlError> {
        self.submit_with_clock(request, now)?.wait().await
    }

    /// Reserve FIFO lanes before passing the receipt handle to another task.
    pub fn submit_with_clock(
        &self,
        request: ActionRequest,
        now: impl Fn() -> u64 + Send + 'static,
    ) -> Result<PendingReceipt, ControlError> {
        if !valid_request_id(&request.request_id) {
            return Err(ControlError::InvalidRequestId);
        }
        let (receipt, worker) = {
            let mut ledger = self
                .inner
                .ledger
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(stored) = ledger.requests.get(&request.request_id) {
                if stored.body.entity_id != request.action.entity_id
                    || !stored.body.operation.same_body(&request.action.operation)
                {
                    return Err(ControlError::IdempotencyConflict);
                }
                (stored.receipt.clone(), None)
            } else {
                let (sender, receiver) = watch::channel(None);
                let admitted = self.inner.client.frame();
                let worker = match self.inner.policy.plan(&request.action) {
                    Ok(_) if admitted.access_denied() => {
                        sender.send_replace(Some(Arc::new(make_receipt(
                            &request,
                            ActionStatus::NotSent(NotSentReason::AccessDenied),
                            Vec::new(),
                            now(),
                        ))));
                        None
                    }
                    Ok(plan) => {
                        let reservation = ledger.reserve_lanes(&plan);
                        Some((sender, plan, reservation, admitted.access_epoch))
                    }
                    Err(reason) => {
                        let status = ActionStatus::NotSent(NotSentReason::Policy(reason));
                        sender.send_replace(Some(Arc::new(make_receipt(
                            &request,
                            status,
                            Vec::new(),
                            now(),
                        ))));
                        None
                    }
                };
                ledger.requests.insert(
                    request.request_id.clone(),
                    StoredRequest {
                        body: request.action.clone(),
                        receipt: receiver.clone(),
                    },
                );
                if worker.is_none() {
                    ledger.record_completion(request.request_id.clone());
                }
                (receiver, worker)
            }
        };
        if let Some((sender, plan, reservation, epoch)) = worker {
            let service = self.clone();
            tokio::spawn(async move {
                for previous in reservation.predecessors {
                    let _ = previous.await;
                }
                let (status, effects) = service.inner.perform(&plan, epoch).await;
                let mut ledger = service
                    .inner
                    .ledger
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                sender.send_replace(Some(Arc::new(make_receipt(
                    &request,
                    status,
                    effects,
                    now(),
                ))));
                ledger.release_lanes(reservation.completion);
                ledger.record_completion(request.request_id);
            });
        }
        Ok(PendingReceipt(receipt))
    }

    /// Read progress without re-submitting a command or exposing its parameter values.
    pub fn lookup(&self, id: &str) -> Option<Arc<ActionReceipt>> {
        let ledger = self
            .inner
            .ledger
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let stored = ledger.requests.get(id)?;
        let received = stored.receipt.borrow().clone();
        Some(received.unwrap_or_else(|| {
            Arc::new(ActionReceipt {
                request_id: id.into(),
                entity_id: stored.body.entity_id.clone(),
                operation: stored.body.operation.name(),
                status: if stored.receipt.has_changed().is_err() {
                    ActionStatus::Uncertain
                } else {
                    ActionStatus::InProgress
                },
                effects: Vec::new(),
                completed_at_unix_ms: 0,
            })
        }))
    }

    /// The completed FIFO is authoritative even when the API or voice task disconnected.
    pub fn recent(&self, limit: usize) -> Vec<Arc<ActionReceipt>> {
        let ledger = self
            .inner
            .ledger
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        ledger
            .completed
            .iter()
            .rev()
            .take(limit)
            .filter_map(|id| ledger.requests.get(id)?.receipt.borrow().clone())
            .collect()
    }

    /// Retrieve a completed receipt for a caller whose authority has already been checked.
    pub fn get_receipt(&self, request_id: &str) -> Option<Arc<ActionReceipt>> {
        let ledger = self
            .inner
            .ledger
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        ledger.requests.get(request_id)?.receipt.borrow().clone()
    }
}

impl ServiceInner {
    async fn perform(&self, plan: &EffectPlan, epoch: u64) -> (ActionStatus, Vec<EffectReceipt>) {
        if !self.client.frame().permits_epoch(epoch) {
            return (
                ActionStatus::NotSent(NotSentReason::AccessDenied),
                Vec::new(),
            );
        }
        let Some(permit) = self.breaker.admit() else {
            return (
                ActionStatus::NotSent(NotSentReason::CircuitOpen),
                Vec::new(),
            );
        };
        let (status, effects, health) = self.run_plan(plan, epoch).await;
        permit.finish(health);
        (status, effects)
    }

    async fn run_plan(
        &self,
        plan: &EffectPlan,
        epoch: u64,
    ) -> (ActionStatus, Vec<EffectReceipt>, Health) {
        let celsius = if plan
            .leaves
            .iter()
            .any(|effect| matches!(effect.operation, Operation::SetTemperature { .. }))
        {
            match self.client.temperature_is_celsius().await {
                Ok(celsius) => celsius,
                Err(error) => {
                    return (
                        ActionStatus::NotSent(precheck_failure(&error)),
                        Vec::new(),
                        dependency_health(&error),
                    );
                }
            }
        } else {
            false
        };
        if !plan.references.is_empty()
            && let Err((reason, health)) = self.preflight_plan(plan, celsius).await
        {
            return (ActionStatus::NotSent(reason), Vec::new(), health);
        }
        let mut effects = Vec::with_capacity(plan.leaves.len());
        let mut dispatched = Vec::with_capacity(plan.leaves.len());
        for intent in &plan.leaves {
            let (status, health) = match self.preflight_leaf(intent, celsius).await {
                Ok(()) if !self.client.frame().permits_epoch(epoch) => (
                    ActionStatus::NotSent(NotSentReason::AccessDenied),
                    Health::Unobserved,
                ),
                Ok(()) => {
                    let (service, body) = intent.operation.service(&intent.entity_id);
                    // Planning has verified the entity syntax and closed domain allowlist.
                    let domain = intent
                        .entity_id
                        .split_once('.')
                        .map_or("", |(domain, _)| domain);
                    dispatched.push(Instant::now());
                    match self.client.call_service(domain, service, &body).await {
                        Ok(()) => (ActionStatus::Accepted, Health::Healthy),
                        Err(error) => (dispatch_failure(&error), dependency_health(&error)),
                    }
                }
                Err((reason, health)) => (ActionStatus::NotSent(reason), health),
            };
            effects.push(EffectReceipt {
                entity_id: intent.entity_id.clone(),
                operation: intent.operation.name(),
                status,
            });
            if status != ActionStatus::Accepted {
                let overall = if effects.len() > 1 {
                    ActionStatus::Partial
                } else {
                    status
                };
                let health = if matches!(health, Health::Unobserved) && effects.len() > 1 {
                    Health::Healthy
                } else {
                    health
                };
                // Report the untouched remainder, without sending it or retrying the failure.
                effects.extend(
                    plan.leaves
                        .iter()
                        .skip(effects.len())
                        .map(|leaf| EffectReceipt {
                            entity_id: leaf.entity_id.clone(),
                            operation: leaf.operation.name(),
                            status: ActionStatus::NotSent(NotSentReason::PriorFailure),
                        }),
                );
                if self.confirmation.is_some() {
                    self.refresh_effects(plan, &dispatched, &mut effects, epoch);
                }
                return (overall, effects, health);
            }
        }
        if let Some(timeout) = self.confirmation
            && self
                .confirmed(plan, &dispatched, &mut effects, epoch, timeout)
                .await
        {
            return (ActionStatus::Confirmed, effects, Health::Healthy);
        }
        (ActionStatus::Accepted, effects, Health::Healthy)
    }

    // All checks use the same frame. A change away from a target while waiting
    // for another device invalidates its earlier match.
    fn refresh_effects(
        &self,
        plan: &EffectPlan,
        dispatched: &[Instant],
        effects: &mut [EffectReceipt],
        epoch: u64,
    ) -> bool {
        let frame = self.client.frame();
        let now = Instant::now();
        let observable = frame.permits_epoch(epoch) && frame.snapshot_age(now).is_some();
        for ((leaf, sent), effect) in plan.leaves.iter().zip(dispatched).zip(effects.iter_mut()) {
            if !matches!(
                effect.status,
                ActionStatus::Accepted | ActionStatus::Confirmed
            ) {
                continue;
            }
            let matched = observable
                && frame.current(&leaf.entity_id, now).is_ok_and(|entry| {
                    entry.as_of > *sent && leaf.operation.observed(&entry.state)
                });
            effect.status = if matched {
                ActionStatus::Confirmed
            } else {
                ActionStatus::Accepted
            };
        }
        !effects.is_empty()
            && effects
                .iter()
                .all(|effect| effect.status == ActionStatus::Confirmed)
    }

    // Observe the existing stream while the FIFO lanes are reserved. One deadline covers
    // the entire plan. A timeout never permits replay, even when the caller disconnects.
    async fn confirmed(
        &self,
        plan: &EffectPlan,
        dispatched: &[Instant],
        effects: &mut [EffectReceipt],
        epoch: u64,
        timeout: Duration,
    ) -> bool {
        if dispatched.is_empty()
            || dispatched.len() != plan.leaves.len()
            || self.client.inner.sync_slot.available_permits() != 0
            || plan
                .leaves
                .iter()
                .all(|leaf| matches!(leaf.operation, Operation::StopCover))
        {
            return false;
        }
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return false;
        };
        let mut updates = self.client.inner.published.subscribe();
        loop {
            if self.refresh_effects(plan, dispatched, effects, epoch) {
                return true;
            }
            let frame = self.client.frame();
            if Instant::now() >= deadline
                || !frame.permits_epoch(epoch)
                || frame.snapshot_age(Instant::now()).is_none()
                || !matches!(
                    tokio::time::timeout_at(deadline, updates.changed()).await,
                    Ok(Ok(()))
                )
            {
                return false;
            }
        }
    }

    async fn preflight_plan(
        &self,
        plan: &EffectPlan,
        celsius: bool,
    ) -> Result<(), PreflightFailure> {
        let color = plan
            .leaves
            .iter()
            .any(|leaf| matches!(leaf.operation, Operation::RgbColor { .. }));
        for (entity_id, reference) in &plan.references {
            let observation = self.available(entity_id).await?;
            if color && !crate::operations::supports_rgb(&observation.state) {
                return Err((
                    NotSentReason::Capability(OperationError::Unsupported),
                    Health::Unobserved,
                ));
            }
            reference
                .validate(&observation.state)
                .map_err(|reason| (NotSentReason::Policy(reason), Health::Unobserved))?;
        }
        for intent in &plan.leaves {
            self.preflight_leaf(intent, celsius).await?;
        }
        Ok(())
    }

    async fn preflight_leaf(
        &self,
        intent: &EffectIntent,
        celsius: bool,
    ) -> Result<(), PreflightFailure> {
        let observation = self.available(&intent.entity_id).await?;
        intent
            .operation
            .validate_leaf(&observation.state, celsius)
            .map_err(|error| (NotSentReason::Capability(error), Health::Unobserved))
    }

    async fn available(&self, entity_id: &str) -> Result<Observation, PreflightFailure> {
        if self.client.frame().access_denied() {
            return Err((NotSentReason::AccessDenied, Health::Unobserved));
        }
        let observation = self
            .client
            .current_entity(entity_id)
            .await
            .map_err(|error| (precheck_failure(&error), dependency_health(&error)))?;
        if observation.state.state() == "unavailable" {
            return Err((NotSentReason::Unavailable, Health::Unobserved));
        }
        Ok(observation)
    }
}

type PreflightFailure = (NotSentReason, Health);

fn valid_request_id(id: &str) -> bool {
    (1..=128).contains(&id.len())
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_.:-".contains(&byte))
}

fn make_receipt(
    request: &ActionRequest,
    status: ActionStatus,
    effects: Vec<EffectReceipt>,
    completed_at_unix_ms: u64,
) -> ActionReceipt {
    ActionReceipt {
        request_id: request.request_id.clone(),
        entity_id: request.action.entity_id.clone(),
        operation: request.action.operation.name(),
        status,
        effects,
        completed_at_unix_ms,
    }
}

fn precheck_failure(error: &HaError) -> NotSentReason {
    match error {
        HaError::AccessDenied | HaError::Http(StatusCode::FORBIDDEN | StatusCode::UNAUTHORIZED) => {
            NotSentReason::AccessDenied
        }
        _ => NotSentReason::StateUnverified,
    }
}

fn dependency_health(error: &HaError) -> Health {
    match error {
        HaError::Transport | HaError::InvalidResponse => Health::Failed,
        HaError::Http(status)
            if status.is_server_error()
                || matches!(
                    *status,
                    StatusCode::REQUEST_TIMEOUT
                        | StatusCode::TOO_MANY_REQUESTS
                        | StatusCode::UNAUTHORIZED
                        | StatusCode::FORBIDDEN
                ) =>
        {
            Health::Failed
        }
        HaError::Http(_) => Health::Healthy,
        _ => Health::Unobserved,
    }
}

fn dispatch_failure(error: &HaError) -> ActionStatus {
    match error {
        HaError::AccessDenied => ActionStatus::NotSent(NotSentReason::AccessDenied),
        HaError::Http(status)
            if status.is_client_error() && *status != StatusCode::REQUEST_TIMEOUT =>
        {
            ActionStatus::Rejected(status.as_u16())
        }
        _ => ActionStatus::Uncertain,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completing_overlapping_reservations_reclaims_only_finished_lanes() {
        let plan = |ids: &[&str]| EffectPlan {
            references: Default::default(),
            leaves: ids
                .iter()
                .map(|id| EffectIntent {
                    entity_id: String::from(*id),
                    operation: Operation::TurnOn,
                })
                .collect(),
        };
        let mut ledger = Ledger::default();
        let first = ledger.reserve_lanes(&plan(&["light.a", "light.b"]));
        let mut second = ledger.reserve_lanes(&plan(&["light.b"]));
        ledger.release_lanes(first.completion);
        assert!(!ledger.tails.contains_key("light.a"));
        assert_eq!(second.predecessors[0].try_recv(), Ok(()));
        let mut third = ledger.reserve_lanes(&plan(&["light.b"]));
        assert_eq!(
            third.predecessors[0].try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        );
        ledger.release_lanes(second.completion);
        assert_eq!(third.predecessors[0].try_recv(), Ok(()));
        ledger.release_lanes(third.completion);
        assert!(ledger.tails.is_empty());
    }
}
