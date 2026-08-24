"""Deterministic DFlash2 acceptance, routing, and rollback truth accounting.

The harness is deliberately explicit about its inputs. Acceptance probabilities and
expert-route overlap are workload assumptions until a real target trace replaces
them; the state-transition and full-block accounting are executable invariants.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "roofline"))

from cost_model import CostModel
from model import FLASH, Shape

K_VALUES = (1, 2, 3, 4, 5, 8)

# Published conditional DFlash2 acceptance on Qwen3.5-4B MATH-500, T=1.0.
# This is a reference profile for accounting, not a measurement of DeepSeek V4.
REFERENCE_DFLASH2_ACCEPTANCE = (
    0.8830,
    0.8530,
    0.8498,
    0.8488,
    0.8541,
    0.8530,
    0.8536,
    0.8513,
)


@dataclass(frozen=True)
class PassResult:
    accepted_draft_tokens: int
    verified_draft_tokens: int
    unique_target_experts: int
    extra_ssd_experts: int
    extra_ssd_bytes: float
    draft_wall_seconds: float
    verify_wall_seconds: float
    matched_positions: tuple[bool, ...]


@dataclass(frozen=True)
class VerificationResult:
    accepted_draft_tokens: int
    committed_tokens: tuple[int, ...]
    rejected_tokens: tuple[int, ...]
    target_kv_keep: int
    next_position: int


@dataclass(frozen=True)
class TruthRow:
    k: int
    block_width: int
    local_dspark_supported: bool
    qwen_dflash2_block8_supported: bool
    position_acceptance: tuple[float, ...]
    mean_accepted_draft_tokens: float
    p50_accepted_draft_tokens: int
    p90_accepted_draft_tokens: int
    mean_committed_tokens: float
    mean_verified_draft_tokens: float
    mean_draft_wall_ms: float
    mean_verify_wall_ms: float
    mean_total_wall_ms: float
    single_ar_wall_ms: float
    mean_unique_target_experts: float
    single_ar_experts: int
    mean_expert_ratio: float
    mean_raw_expert_accesses: float
    mean_extra_ssd_experts: float
    mean_extra_ssd_mib: float


def checkpoint_supports_k(k: int, block_size: int) -> bool:
    """Return whether a checkpoint can draft K tokens in a block.

    The first block row is the verified anchor token, so a checkpoint with
    ``block_size=B`` has exactly ``B - 1`` draft slots.
    """

    return 1 <= k <= block_size - 1


def _percentile(values: Sequence[int], quantile: float) -> int:
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return ordered[rank]


def _route(rng: random.Random, shape: Shape) -> tuple[int, ...]:
    return tuple(rng.sample(range(shape.n_expert), shape.n_expert_used))


def _diverged_route(
    rng: random.Random,
    base: Sequence[int],
    shape: Shape,
    overlap: float,
) -> tuple[int, ...]:
    selected: list[int] = []
    for expert in base:
        if rng.random() < overlap:
            selected.append(expert)
            continue
        replacement = rng.randrange(shape.n_expert)
        while replacement in selected:
            replacement = rng.randrange(shape.n_expert)
        selected.append(replacement)
    return tuple(selected)


def _verify_time(cost: CostModel, unique_experts: int, shape: Shape) -> float:
    serialized, _ = cost.pass_time_seconds(
        draft_k=0,
        vram_experts=0,
        host_experts=0,
        ssd_experts=unique_experts,
        bytes_per_expert=shape.bytes_per_routed_expert(),
        n_layers=shape.n_layer,
    )
    return serialized


def simulate_pass(
    k: int,
    rng: random.Random,
    acceptance_probs: Sequence[float],
    route_overlap: float,
    shape: Shape = FLASH,
    cost_model: CostModel | None = None,
) -> PassResult:
    """Simulate one full target verification pass.

    All K candidate routes are generated and charged even when position zero is
    rejected. Acceptance is a prefix operation applied after the full block has
    been verified.
    """

    if k < 1 or len(acceptance_probs) < k:
        raise ValueError("k must be positive and covered by acceptance_probs")
    if not 0.0 <= route_overlap <= 1.0:
        raise ValueError("route_overlap must be in [0, 1]")

    cost = cost_model if cost_model is not None else CostModel()
    matches = tuple(rng.random() < acceptance_probs[i] for i in range(k))
    accepted = 0
    for matched in matches:
        if not matched:
            break
        accepted += 1

    base_routes = [_route(rng, shape) for _ in range(shape.n_layer)]
    all_routes = [base_routes]
    for _ in range(k):
        all_routes.append(
            [
                _diverged_route(rng, base, shape, route_overlap)
                for base in base_routes
            ]
        )

    unique_keys = {
        (layer, expert)
        for route_set in all_routes
        for layer, route in enumerate(route_set)
        for expert in route
    }
    single_ar_experts = shape.n_layer * shape.n_expert_used
    unique_experts = len(unique_keys)
    bytes_per_expert = shape.bytes_per_routed_expert()
    verify_seconds = _verify_time(cost, unique_experts, shape)
    draft_seconds = (
        k * cost.draft_model_bytes / cost.vram_bps if cost.vram_bps > 0 else 0.0
    )

    return PassResult(
        accepted_draft_tokens=accepted,
        verified_draft_tokens=k,
        unique_target_experts=unique_experts,
        extra_ssd_experts=max(0, unique_experts - single_ar_experts),
        extra_ssd_bytes=max(0, unique_experts - single_ar_experts) * bytes_per_expert,
        draft_wall_seconds=draft_seconds,
        verify_wall_seconds=verify_seconds,
        matched_positions=matches,
    )


def run_truth_matrix(
    k_values: Sequence[int] = K_VALUES,
    passes: int = 20_000,
    seed: int = 20260824,
    acceptance_probs: Sequence[float] = REFERENCE_DFLASH2_ACCEPTANCE,
    route_overlap: float = 0.80,
    shape: Shape = FLASH,
    cost_model: CostModel | None = None,
    local_dspark_block_size: int = 5,
    qwen_dflash2_block_size: int = 8,
) -> list[TruthRow]:
    """Run reproducible metrics for each requested draft length."""

    if passes < 1:
        raise ValueError("passes must be positive")
    if not k_values or any(k < 1 for k in k_values):
        raise ValueError("k_values must contain positive draft lengths")
    if len(acceptance_probs) < max(k_values):
        raise ValueError("acceptance_probs must cover the largest K")
    if any(not 0.0 <= p <= 1.0 for p in acceptance_probs):
        raise ValueError("acceptance probabilities must be in [0, 1]")

    cost = cost_model if cost_model is not None else CostModel()
    single_ar_experts = shape.n_layer * shape.n_expert_used
    single_ar_ms = _verify_time(cost, single_ar_experts, shape) * 1_000.0
    rows: list[TruthRow] = []

    for k in k_values:
        rng = random.Random(seed + 1009 * k)
        results = [
            simulate_pass(
                k=k,
                rng=rng,
                acceptance_probs=acceptance_probs,
                route_overlap=route_overlap,
                shape=shape,
                cost_model=cost,
            )
            for _ in range(passes)
        ]
        attempts = [0] * k
        matches = [0] * k
        for result in results:
            prefix_alive = True
            for i, matched in enumerate(result.matched_positions):
                if prefix_alive:
                    attempts[i] += 1
                    matches[i] += matched
                    prefix_alive = matched

        accepted = [result.accepted_draft_tokens for result in results]
        mean_accepted = sum(accepted) / passes
        mean_unique = sum(result.unique_target_experts for result in results) / passes
        mean_draft_ms = (
            sum(result.draft_wall_seconds for result in results) / passes * 1_000.0
        )
        mean_verify_ms = (
            sum(result.verify_wall_seconds for result in results) / passes * 1_000.0
        )
        mean_extra_experts = (
            sum(result.extra_ssd_experts for result in results) / passes
        )
        rows.append(
            TruthRow(
                k=k,
                block_width=k + 1,
                local_dspark_supported=checkpoint_supports_k(k, local_dspark_block_size),
                qwen_dflash2_block8_supported=checkpoint_supports_k(
                    k, qwen_dflash2_block_size
                ),
                position_acceptance=tuple(
                    matches[i] / attempts[i] if attempts[i] else 0.0 for i in range(k)
                ),
                mean_accepted_draft_tokens=mean_accepted,
                p50_accepted_draft_tokens=_percentile(accepted, 0.50),
                p90_accepted_draft_tokens=_percentile(accepted, 0.90),
                mean_committed_tokens=1.0 + mean_accepted,
                mean_verified_draft_tokens=sum(
                    result.verified_draft_tokens for result in results
                )
                / passes,
                mean_draft_wall_ms=mean_draft_ms,
                mean_verify_wall_ms=mean_verify_ms,
                mean_total_wall_ms=mean_draft_ms + mean_verify_ms,
                single_ar_wall_ms=single_ar_ms,
                mean_unique_target_experts=mean_unique,
                single_ar_experts=single_ar_experts,
                mean_expert_ratio=mean_unique / single_ar_experts,
                mean_raw_expert_accesses=(k + 1) * single_ar_experts,
                mean_extra_ssd_experts=mean_extra_experts,
                mean_extra_ssd_mib=(
                    sum(result.extra_ssd_bytes for result in results)
                    / passes
                    / (1024.0**2)
                ),
            )
        )
    return rows


def verify_and_commit(
    start_pos: int,
    draft_tokens: Sequence[int],
    target_predictions: Sequence[int],
) -> VerificationResult:
    """Apply greedy prefix acceptance and return the post-rollback state.

    ``target_predictions[i]`` is the target token predicted after the verified
    row at offset i. The final prediction is the bonus token after an all-or-
    partial accepted draft prefix.
    """

    if start_pos < 0:
        raise ValueError("start_pos must be non-negative")
    if len(target_predictions) != len(draft_tokens) + 1:
        raise ValueError("target_predictions must contain K + 1 rows")

    accepted = 0
    for draft, target in zip(draft_tokens, target_predictions):
        if draft != target:
            break
        accepted += 1
    bonus = target_predictions[accepted]
    committed = tuple(draft_tokens[:accepted]) + (bonus,)
    rejected = tuple(draft_tokens[accepted:])
    keep = start_pos + 1 + accepted
    return VerificationResult(
        accepted_draft_tokens=accepted,
        committed_tokens=committed,
        rejected_tokens=rejected,
        target_kv_keep=keep,
        next_position=keep,
    )


def _print_text(rows: Sequence[TruthRow]) -> None:
    print(
        "K block p0..pK-1 mean_acc p50 p90 mean_commit "
        "draft_ms verify_ms unique_experts extra_ssd_experts extra_ssd_MiB"
    )
    for row in rows:
        positions = ",".join(f"{p:.4f}" for p in row.position_acceptance)
        print(
            f"{row.k} {row.block_width} {positions} "
            f"{row.mean_accepted_draft_tokens:.4f} "
            f"{row.p50_accepted_draft_tokens} {row.p90_accepted_draft_tokens} "
            f"{row.mean_committed_tokens:.4f} {row.mean_draft_wall_ms:.3f} "
            f"{row.mean_verify_wall_ms:.3f} {row.mean_unique_target_experts:.2f} "
            f"{row.mean_extra_ssd_experts:.2f} {row.mean_extra_ssd_mib:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--route-overlap", type=float, default=0.80)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args()
    rows = run_truth_matrix(
        passes=args.passes,
        seed=args.seed,
        route_overlap=args.route_overlap,
    )
    if args.format == "json":
        print(json.dumps([asdict(row) for row in rows], indent=2))
    else:
        _print_text(rows)


if __name__ == "__main__":
    main()
