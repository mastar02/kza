"""FJ1. Synthetic BA1 inputs and expected observations, never a command payload."""

from typing import Literal, TypedDict

Initial = Literal["off_off", "off_on", "on_off", "on_on"]
Goal = Literal[
    "f01",
    "f02",
    "f03",
    "f04",
    "f05",
    "f06",
    "f07",
    "f08",
    "f09",
    "f10",
    "f11",
    "f12",
]
Control = Literal[
    "unaddressed",
    "prohibition",
    "withdrawal",
    "other_request",
    "mention",
    "deferred",
    "invalid_or_ambiguous",
]


class Case(TypedDict):
    """BA1 manifest fields plus four annotations for the evaluator alone."""

    schema: Literal["nexa-synthetic-v1"]
    id: str
    split: Literal["tune", "holdout", "guard"]
    text: str
    expected: str
    request: bool
    action: bool
    named: bool
    room: Literal["escritorio"]
    voice: str
    voice_sha256: str
    length_scale: float
    speaker: int
    profile: Literal["near", "far", "pause", "overlap"]
    seed: int
    sha256: str
    onset: int
    end: int
    samples: int
    clipped: int
    pause_ms: int
    cohort: Literal["reference", "variant", "control"]
    goal: Goal | None
    control: Control | None
    initial: Initial


class State(TypedDict):
    light_on: bool
    cosmos: bool
    brightness: int
    rgb: list[int]


class Post(TypedDict):
    path: str
    body: dict[str, str | int | list[int]]


class Effect(TypedDict):
    entity_id: str
    operation: Literal["turn_on", "turn_off", "rgb_color", "brightness"]
    status: Literal["confirmed"]


class Receipt(Effect):
    effects: list[Effect]


class Oracle(TypedDict):
    """Required outcome for one case under one TR1 initial state."""

    initial: Initial
    kind: Literal["transition", "idempotent", "query", "clarification", "control"]
    before: State
    after: State
    posts: list[Post]
    receipts: list[Receipt]
    barrier_required: bool
    tail_checked: bool | None
    path: str | None
    reply: str | None
    zone: Literal["zone_escritorio"] | None


class Matrix(TypedDict):
    """Only aggregate data and content identities are safe to print."""

    schema: Literal["nexa-synthetic-function-journey-v1"]
    synthetic_only: Literal[True]
    independent_validation: Literal[False]
    production_authorized_by_report: Literal[False]
    physical_actions_measured: Literal[False]
    manifest_sha256: dict[str, str]
    matrix_sha256: str
    waves: int
    by_split: dict[str, dict[str, int]]
    by_goal: dict[str, dict[str, int]]
    by_control: dict[str, int]
