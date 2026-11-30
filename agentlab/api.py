"""Trusted local adapter contracts. Snapshots and model messages are immutable bytes."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Protocol


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def seed_for(*parts: object) -> int:
    return int.from_bytes(hashlib.blake2b(canonical(parts), digest_size=8).digest(), "big")


@dataclass(frozen=True)
class Candidate:
    name: str
    settings: tuple[tuple[str, int], ...]

    def get(self, key: str) -> int:
        return dict(self.settings)[key]


@dataclass(frozen=True)
class Task:
    uid: str
    family: str
    tag: str
    payload: bytes     # Complete reset state, including environmental snapshot identifier.


@dataclass(frozen=True)
class Usage:
    units: int
    input_tokens: int = 0
    output_tokens: int = 0
    micro_usd: int = 0
    latency_ms: int = 0

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 0 for n in vars(self).values()):
            raise ValueError("usage must consist of nonnegative integers")


@dataclass(frozen=True)
class Reply:
    content: bytes
    usage: Usage


class ModelAdapter(Protocol):
    version: str

    def generate(self, request: bytes, seed: int) -> Reply: ...


@dataclass(frozen=True)
class Step:
    state: bytes
    proxy: float       # Observable checkpoint metric on [0, 1].
    signal: str        # Observable trace feature; never the hidden reference label.
    usage: Usage


class AgentAdapter(Protocol):
    version: str      # Includes code, environment, corpus, tools and evaluator versions.
    model: ModelAdapter
    stages: tuple[str, ...]
    replayable: bool  # True only for pure replay from a complete versioned snapshot.

    def dependencies(self, stage: int, cfg: Candidate) -> tuple: ...
    def quote(self, stage: int, cfg: Candidate) -> int: ...
    def step(self, stage: int, cfg: Candidate, task: Task, seed: int, state: bytes) -> Step: ...
    def grade(self, task: Task, final: bytes) -> int: ...  # Independent binary task outcome.


@dataclass(frozen=True)
class Evidence:
    candidate: Candidate
    target_mean: float
    # Outcome records have the same schema in every feedback arm.
    outcomes: tuple[tuple[str, str, int], ...] = ()
    # Outer tuple follows outcome order. Each inner tuple is a visible preterminal trace.
    traces: tuple[tuple[tuple[str, float, str], ...], ...] = ()
    failure_signals: tuple[str, ...] = ()


@dataclass(frozen=True)
class Proposal:
    candidate: Candidate
    usage: Usage


class Optimizer(Protocol):
    def quote(self, remaining: tuple[Candidate, ...], history: tuple[Evidence, ...]) -> int: ...

    def propose(self, remaining: tuple[Candidate, ...], history: tuple[Evidence, ...],
                seed: int) -> Proposal: ...


def manifest(cfg: Candidate) -> dict:
    return asdict(cfg)
