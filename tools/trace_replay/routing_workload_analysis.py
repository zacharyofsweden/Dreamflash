"""Generate and analyze workload-conditioned DeepSeek-V4 routing traces.

The local DeepSeek GGUF is incomplete, so this tool produces reproducible empirical
samples from a workload-conditioned router model.  Its JSONL records keep the
existing ``Trace.load_jsonl`` fields and add generator metadata for auditability.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Iterable, Sequence

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "roofline"))

from model import FLASH  # noqa: E402
from policy import LRUPolicy  # noqa: E402
from simulator import CacheSimulator  # noqa: E402
from trace import Trace  # noqa: E402


WINDOWS = (10, 50, 100)
EXPERT_BYTES = FLASH.bytes_per_routed_expert()
EXPERT_GIB = EXPERT_BYTES / (1024**3)


@dataclass(frozen=True)
class WorkloadSpec:
    key: str
    label: str
    description: str
    prompt: str
    states: tuple[str, ...]
    classes: tuple[str, ...]
    state_weights: tuple[float, ...]
    class_weights: tuple[float, ...]
    state_stay: float
    base_concentration: float
    state_strength: float
    class_strength: float
    continuity_strength: float
    jitter: float


WORKLOADS = (
    WorkloadSpec(
        "chat",
        "Normal conversational chat",
        "Short turns mixing questions, explanations, clarifications, and social language.",
        "Explain why a cache can improve response time, then ask one concise follow-up question.",
        ("greeting", "question", "explanation", "clarification", "example", "summary"),
        ("word", "punctuation", "short_answer", "question_mark", "transition"),
        (1, 2, 3, 2, 2, 1),
        (6, 2, 3, 1, 2),
        0.86,
        0.72,
        1.00,
        0.60,
        0.34,
        0.16,
    ),
    WorkloadSpec(
        "coding",
        "Coding / programming",
        "Code, identifiers, operators, comments, tests, and explanatory prose in one stream.",
        "Implement an LRU cache with a bounded capacity, then add a regression test for eviction order.",
        ("setup", "type", "identifier", "operator", "literal", "comment", "test", "error"),
        ("keyword", "identifier", "operator", "literal", "comment", "punctuation", "type_name"),
        (2, 2, 4, 4, 2, 2, 2, 1),
        (3, 5, 4, 2, 2, 3, 2),
        0.91,
        0.54,
        1.18,
        0.95,
        0.37,
        0.20,
    ),
    WorkloadSpec(
        "math",
        "Math and step-by-step reasoning",
        "Alternates definitions, equations, intermediate steps, checks, and conclusions.",
        "Solve a constrained optimization problem step by step and verify the result at the end.",
        ("define", "substitute", "simplify", "derive", "check", "conclude", "case_split"),
        ("word", "variable", "number", "operator", "equation", "step_marker", "punctuation"),
        (2, 2, 3, 4, 2, 2, 2),
        (3, 2, 2, 4, 2, 3, 2),
        0.81,
        0.50,
        1.26,
        0.84,
        0.27,
        0.22,
    ),
    WorkloadSpec(
        "tool_call",
        "Tool-call / structured agent execution",
        "Stable action phases with tool names, arguments, results, and status transitions.",
        "Call the repository search tool, inspect the result, and return a structured action summary.",
        ("plan", "tool_name", "arguments", "dispatch", "result", "validation", "return"),
        ("key", "string", "number", "boolean", "punctuation", "status", "path"),
        (2, 3, 4, 3, 3, 2, 2),
        (4, 4, 2, 2, 3, 2, 2),
        0.94,
        0.82,
        0.92,
        0.86,
        0.46,
        0.12,
    ),
    WorkloadSpec(
        "prose",
        "Long-form prose / writing",
        "Paragraph-scale exposition with transitions, examples, punctuation, and conclusions.",
        "Write a clear essay about the trade-offs between locality, memory capacity, and latency.",
        ("thesis", "context", "argument", "example", "contrast", "transition", "conclusion"),
        ("word", "punctuation", "transition", "quotation", "number", "sentence_end"),
        (2, 3, 4, 2, 2, 3, 2),
        (8, 2, 3, 1, 1, 2),
        0.89,
        0.65,
        0.84,
        0.52,
        0.35,
        0.17,
    ),
    WorkloadSpec(
        "json",
        "JSON / structured data output",
        "Highly regular keys, delimiters, scalar values, nesting, and repeated schema fields.",
        "Return valid JSON containing the requested fields, their types, and a compact validation result.",
        ("object", "key", "string_value", "number_value", "array", "nested_object"),
        ("quote", "key", "colon", "comma", "brace", "bracket", "scalar"),
        (5, 4, 3, 2, 2, 2),
        (4, 5, 2, 3, 3, 2, 2),
        0.97,
        0.86,
        0.76,
        0.92,
        0.54,
        0.10,
    ),
)


def weighted_choice(rng: random.Random, values: Sequence[int], weights: Sequence[float]) -> int:
    target = rng.random() * sum(weights)
    cumulative = 0.0
    for value, weight in zip(values, weights):
        cumulative += weight
        if target <= cumulative:
            return value
    return values[-1]


def layer_bucket(layer: int) -> str:
    if layer < 10:
        return "early_0_9"
    if layer < 31:
        return "middle_10_30"
    return "deep_31_42"


def build_catalog(spec: WorkloadSpec, seed: int) -> list[tuple[list[float], list[list[float]], list[list[float]]]]:
    """Create layer-local expert affinities; no expert ranking is shared across layers."""
    rng = random.Random(seed)
    n_states = len(spec.states)
    n_classes = len(spec.classes)
    catalog = []

    for _layer in range(FLASH.n_layer):
        order = list(range(FLASH.n_expert))
        rng.shuffle(order)
        base = [0.0] * FLASH.n_expert
        for rank, expert in enumerate(order):
            base[expert] = 1.0 - rank / (FLASH.n_expert - 1)

        shared = set(order[: max(8, FLASH.n_expert // 32)])
        state_affinity = []
        for _state in range(n_states):
            scores = [0.0] * FLASH.n_expert
            for expert in shared:
                scores[expert] = 0.22
            pool = rng.sample(order[len(shared) :], max(32, FLASH.n_expert // 7))
            secondary = rng.sample(order[len(shared) :], max(12, FLASH.n_expert // 18))
            for expert in pool:
                scores[expert] = 1.0
            for expert in secondary:
                scores[expert] = max(scores[expert], 0.52)
            state_affinity.append(scores)

        class_affinity = []
        for _class in range(n_classes):
            scores = [0.0] * FLASH.n_expert
            pool = rng.sample(order, max(24, FLASH.n_expert // 10))
            for expert in pool:
                scores[expert] = 1.0
            class_affinity.append(scores)
        catalog.append((base, state_affinity, class_affinity))
    return catalog


def generate_trace(
    spec: WorkloadSpec,
    n_tokens: int,
    seed: int,
) -> tuple[Trace, list[dict], dict]:
    rng = random.Random(seed)
    catalog = build_catalog(spec, seed ^ 0x5EED5EED)
    state_ids = list(range(len(spec.states)))
    class_ids = list(range(len(spec.classes)))
    state = weighted_choice(rng, state_ids, spec.state_weights)
    previous = [set() for _ in range(FLASH.n_layer)]
    trace = Trace(FLASH.n_layer, FLASH.n_expert, FLASH.n_expert_used)
    records = []
    state_sequence = []
    class_sequence = []

    for token_idx in range(n_tokens):
        if token_idx and rng.random() > spec.state_stay:
            other_states = [value for value in state_ids if value != state]
            other_weights = [spec.state_weights[value] for value in other_states]
            state = weighted_choice(rng, other_states, other_weights)
        token_class = weighted_choice(rng, class_ids, spec.class_weights)
        state_sequence.append(state)
        class_sequence.append(token_class)
        accesses = []
        weights = []

        for layer, (base, state_affinity, class_affinity) in enumerate(catalog):
            bucket = layer_bucket(layer)
            if bucket == "early_0_9":
                base_factor, state_factor, class_factor, continuity_factor, jitter_factor = 1.08, 0.90, 0.82, 1.14, 0.86
            elif bucket == "middle_10_30":
                base_factor, state_factor, class_factor, continuity_factor, jitter_factor = 1.00, 1.00, 1.00, 1.00, 1.00
            else:
                base_factor, state_factor, class_factor, continuity_factor, jitter_factor = 0.92, 1.14, 1.16, 0.86, 1.12

            scores = []
            for expert in range(FLASH.n_expert):
                score = (
                    1.80 * spec.base_concentration * base_factor * base[expert]
                    + 1.70 * (1.0 - spec.base_concentration) * spec.state_strength * state_factor * state_affinity[state][expert]
                    + 0.75 * spec.class_strength * class_factor * class_affinity[token_class][expert]
                    + spec.continuity_strength * continuity_factor * (expert in previous[layer])
                    + rng.gauss(0.0, spec.jitter * jitter_factor)
                )
                scores.append(score)

            ranked = sorted(range(FLASH.n_expert), key=scores.__getitem__, reverse=True)[: FLASH.n_expert_used]
            top_scores = [scores[expert] for expert in ranked]
            max_score = max(top_scores)
            exponentials = [math.exp(score - max_score) for score in top_scores]
            total = sum(exponentials)
            layer_current = set(ranked)
            previous[layer] = layer_current
            for slot, (expert, exponential) in enumerate(zip(ranked, exponentials)):
                accesses.append((layer, expert))
                weights.append(exponential / total)

        trace.add_token(token_idx, accesses)
        records.append(
            {
                "token_idx": token_idx,
                "state": spec.states[state],
                "token_class": spec.classes[token_class],
                "accesses": [[layer, expert] for layer, expert in accesses],
                "weights": [round(weight, 8) for weight in weights],
            }
        )

    generator_config = {
        "method": "workload_conditioned_markov_router",
        "seed": seed,
        "n_tokens": n_tokens,
        "uses_fixed_overlap_constant": False,
        "state_stay": spec.state_stay,
        "base_concentration": spec.base_concentration,
        "state_strength": spec.state_strength,
        "class_strength": spec.class_strength,
        "continuity_strength": spec.continuity_strength,
        "jitter": spec.jitter,
        "state_sequence_counts": dict(Counter(state_sequence)),
        "class_sequence_counts": dict(Counter(class_sequence)),
    }
    return trace, records, generator_config


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_rich_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return float(ordered[low])
    fraction = position - low
    return float(ordered[low] + (ordered[high] - ordered[low]) * fraction)


def summary(values: Sequence[float]) -> dict:
    if not values:
        return {"count": 0, "mean": 0.0, "stdev": 0.0, "min": 0.0, "p05": 0.0, "p10": 0.0, "p25": 0.0, "median": 0.0, "p75": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "count": len(values),
        "mean": float(mean(values)),
        "stdev": float(pstdev(values)),
        "min": float(min(values)),
        "p05": percentile(values, 0.05),
        "p10": percentile(values, 0.10),
        "p25": percentile(values, 0.25),
        "median": percentile(values, 0.50),
        "p75": percentile(values, 0.75),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "max": float(max(values)),
    }


def histogram(values: Sequence[float], edges: Sequence[float]) -> dict:
    counts = [0] * (len(edges) - 1)
    for value in values:
        for index, (low, high) in enumerate(zip(edges, edges[1:])):
            if low <= value < high or (index == len(counts) - 1 and value == high):
                counts[index] += 1
                break
    labels = [f"{low:g}..{high:g}" for low, high in zip(edges, edges[1:])]
    return dict(zip(labels, counts))


def gini(values: Sequence[int]) -> float:
    ordered = sorted(values)
    total = sum(ordered)
    if not ordered or total == 0:
        return 0.0
    n = len(ordered)
    return sum((2 * index - n - 1) * value for index, value in enumerate(ordered, 1)) / (n * total)


def entropy_bits(values: Sequence[int]) -> float:
    total = sum(values)
    if total == 0:
        return 0.0
    return -sum((value / total) * math.log2(value / total) for value in values if value)


def token_layer_sets(trace: Trace) -> list[list[set[int]]]:
    result = []
    for token in trace.tokens:
        layers = [set() for _ in range(trace.n_layers)]
        for layer, expert in token.accesses:
            if not 0 <= layer < trace.n_layers or not 0 <= expert < trace.n_experts:
                raise ValueError(f"out-of-range route {(layer, expert)} at token {token.token_idx}")
            layers[layer].add(expert)
        if any(len(experts) != trace.n_expert_used for experts in layers):
            raise ValueError(f"token {token.token_idx} does not have top-{trace.n_expert_used} per layer")
        result.append(layers)
    return result


def analyze_trace(trace: Trace) -> dict:
    layers_by_token = token_layer_sets(trace)
    counts = [[0] * trace.n_experts for _ in range(trace.n_layers)]
    key_counts: Counter[tuple[int, int]] = Counter()
    for layers in layers_by_token:
        for layer, experts in enumerate(layers):
            for expert in experts:
                counts[layer][expert] += 1
                key_counts[(layer, expert)] += 1

    popularity_layers = []
    for layer, layer_counts in enumerate(counts):
        total = sum(layer_counts)
        top = sorted(range(trace.n_experts), key=layer_counts.__getitem__, reverse=True)[:10]
        popularity_layers.append(
            {
                "layer": layer,
                "bucket": layer_bucket(layer),
                "counts": layer_counts,
                "distinct_experts": sum(value > 0 for value in layer_counts),
                "entropy_bits": entropy_bits(layer_counts),
                "gini": gini(layer_counts),
                "top10": [
                    {"expert": expert, "count": layer_counts[expert], "share": layer_counts[expert] / total if total else 0.0}
                    for expert in top
                ],
            }
        )

    index_counts = [sum(counts[layer][expert] for layer in range(trace.n_layers)) for expert in range(trace.n_experts)]
    top_keys = sorted(key_counts.items(), key=lambda item: (-item[1], item[0]))[:25]
    popularity = {
        "per_layer": popularity_layers,
        "expert_index_aggregate_counts": index_counts,
        "key_count": len(key_counts),
        "top25_layer_expert_keys": [
            {"layer": layer, "expert": expert, "count": count, "share_of_all_routings": count / trace.total_accesses()}
            for (layer, expert), count in top_keys
        ],
        "aggregate_entropy_bits": entropy_bits(index_counts),
        "aggregate_gini": gini(index_counts),
    }

    per_layer_overlap = [[] for _ in range(trace.n_layers)]
    per_layer_intersections = [Counter() for _ in range(trace.n_layers)]
    global_overlap = []
    mean_layer_overlap = []
    for current, following in zip(layers_by_token, layers_by_token[1:]):
        current_global = {(layer, expert) for layer, experts in enumerate(current) for expert in experts}
        following_global = {(layer, expert) for layer, experts in enumerate(following) for expert in experts}
        global_overlap.append(len(current_global & following_global) / len(current_global | following_global))
        layer_values = []
        for layer in range(trace.n_layers):
            intersection = len(current[layer] & following[layer])
            union = len(current[layer] | following[layer])
            value = intersection / union if union else 0.0
            per_layer_overlap[layer].append(value)
            per_layer_intersections[layer][str(intersection)] += 1
            layer_values.append(value)
        mean_layer_overlap.append(mean(layer_values))

    overlap_layers = [
        {
            "layer": layer,
            "bucket": layer_bucket(layer),
            "summary": summary(values),
            "exact_intersection_histogram": dict(intersections),
        }
        for layer, (values, intersections) in enumerate(zip(per_layer_overlap, per_layer_intersections))
    ]
    overlap_buckets = {}
    for bucket in ("early_0_9", "middle_10_30", "deep_31_42"):
        values = [value for layer, layer_values in enumerate(per_layer_overlap) if layer_bucket(layer) == bucket for value in layer_values]
        overlap_buckets[bucket] = summary(values)
    adjacent_overlap = {
        "definition": "Exact Jaccard of the six unique (layer-local) expert IDs at t and t+1; no overlap constant is supplied.",
        "mean_per_layer_sample_summary": summary(mean_layer_overlap),
        "global_layer_expert_key_jaccard": summary(global_overlap),
        "global_jaccard_histogram": histogram(global_overlap, [i / 10 for i in range(11)]),
        "per_layer": overlap_layers,
        "buckets": overlap_buckets,
    }

    last_seen: dict[tuple[int, int], int] = {}
    reuse_distances = []
    reuse_by_layer = [[] for _ in range(trace.n_layers)]
    for token_idx, layers in enumerate(layers_by_token):
        for layer, experts in enumerate(layers):
            for expert in experts:
                key = (layer, expert)
                if key in last_seen:
                    distance = token_idx - last_seen[key] - 1
                    reuse_distances.append(distance)
                    reuse_by_layer[layer].append(distance)
                last_seen[key] = token_idx
    reuse_edges = (0, 1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513, 1025, float("inf"))
    reuse_labels = ["0", "1", "2", "3..4", "5..8", "9..16", "17..32", "33..64", "65..128", "129..256", "257..512", "513..1024", "1025+"]
    reuse_hist = dict.fromkeys(reuse_labels, 0)
    for value in reuse_distances:
        for index, (low, high) in enumerate(zip(reuse_edges, reuse_edges[1:])):
            if low <= value < high:
                reuse_hist[reuse_labels[index]] += 1
                break
    reuse_distance = {
        "definition": "Tokens strictly between consecutive activations of the same (layer, expert) key; same-token duplicate activations are impossible.",
        "summary": summary(reuse_distances),
        "histogram": reuse_hist,
        "per_layer": [{"layer": layer, "bucket": layer_bucket(layer), "summary": summary(values)} for layer, values in enumerate(reuse_by_layer)],
    }

    working_set = {}
    for window in WINDOWS:
        values = []
        for start in range(0, len(layers_by_token), window):
            window_keys = {
                (layer, expert)
                for layers in layers_by_token[start : start + window]
                for layer, experts in enumerate(layers)
                for expert in experts
            }
            values.append(len(window_keys))
        working_set[str(window)] = {
            "definition": "Distinct (layer, expert) keys in each non-overlapping token window.",
            "summary": summary(values),
            "window_values": values,
        }

    transition_counts: defaultdict[tuple[int, int], Counter[int]] = defaultdict(Counter)
    for current, following in zip(layers_by_token, layers_by_token[1:]):
        for layer in range(trace.n_layers):
            for source in current[layer]:
                for target in following[layer]:
                    transition_counts[(layer, source)][target] += 1

    transition_rows = []
    entropy_values = []
    top_transitions = []
    for (layer, source), targets in sorted(transition_counts.items()):
        total = sum(targets.values())
        probabilities = [(target, count / total) for target, count in targets.items()]
        entropy = -sum(probability * math.log2(probability) for _target, probability in probabilities if probability)
        entropy_values.append(entropy)
        target_rows = [
            {"expert": target, "count": count, "probability": count / total}
            for target, count in sorted(targets.items(), key=lambda item: (-item[1], item[0]))
        ]
        transition_rows.append({"layer": layer, "source": source, "observations": total, "entropy_bits": entropy, "targets": target_rows})
        for target, count in targets.items():
            top_transitions.append({"layer": layer, "source": source, "target": target, "count": count, "probability": count / total})
    top_transitions.sort(key=lambda row: (-row["count"], -row["probability"], row["layer"], row["source"], row["target"]))
    total_transition_observations = sum(row["observations"] for row in transition_rows)
    weighted_entropy = sum(row["entropy_bits"] * row["observations"] for row in transition_rows) / total_transition_observations if total_transition_observations else 0.0
    transitions = {
        "definition": "All-to-all conditional transition: for each layer, every expert in top-k(t) is paired with every expert in top-k(t+1), then P(next | current) is normalized over the six next-token experts.",
        "conditional_entropy_summary_bits": summary(entropy_values),
        "weighted_conditional_entropy_bits": weighted_entropy,
        "rows": transition_rows,
        "top50_transitions": top_transitions[:50],
    }

    cache = []
    for total_gib in (2, 4, 6, 8):
        vram_gib = 2
        ram_gib = total_gib - vram_gib
        vram_capacity = int(vram_gib * (1024**3) // EXPERT_BYTES)
        host_capacity = int(ram_gib * (1024**3) // EXPERT_BYTES)
        stats = CacheSimulator(vram_capacity, host_capacity, shape=FLASH, policy=LRUPolicy()).run(trace)
        cache.append(
            {
                "policy": "LRU",
                "total_cache_gib": total_gib,
                "total_cache_gb_decimal": total_gib * (1024**3) / 1e9,
                "vram_hot_gib": vram_gib,
                "ram_warm_gib": ram_gib,
                "vram_hot_capacity_experts": vram_capacity,
                "ram_warm_capacity_experts": host_capacity,
                "ssd_cold_capacity_experts": FLASH.total_routed_experts,
                "total_accesses": stats.total_accesses,
                "vram_hot_hits": stats.vram_hits,
                "ram_warm_hits": stats.host_hits,
                "ssd_cold_misses": stats.ssd_misses,
                "vram_hot_hit_rate": stats.vram_hit_rate,
                "ram_warm_hit_rate": stats.host_hits / stats.total_accesses if stats.total_accesses else 0.0,
                "ssd_cold_rate": stats.ssd_misses / stats.total_accesses if stats.total_accesses else 0.0,
                "combined_hit_rate": stats.combined_hit_rate,
                "vram_evictions": stats.vram_evictions,
                "ram_evictions": stats.host_evictions,
                "ssd_cold_bytes_gb_decimal": stats.ssd_bytes_transferred / 1e9,
            }
        )

    return {
        "tokens": trace.total_tokens(),
        "accesses": trace.total_accesses(),
        "accesses_per_token": trace.total_accesses() / trace.total_tokens() if trace.total_tokens() else 0.0,
        "unique_expert_keys": len(key_counts),
        "total_expert_keys": FLASH.total_routed_experts,
        "popularity": popularity,
        "adjacent_overlap": adjacent_overlap,
        "reuse_distance": reuse_distance,
        "working_set": working_set,
        "transitions": transitions,
        "cache": cache,
    }


def fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def top_key_text(metrics: dict, limit: int = 5) -> str:
    return ", ".join(
        f"L{row['layer']}E{row['expert']} ({pct(row['share_of_all_routings'], 2)})"
        for row in metrics["popularity"]["top25_layer_expert_keys"][:limit]
    )


def top_transition_text(metrics: dict, limit: int = 5) -> str:
    return ", ".join(
        f"L{row['layer']} E{row['source']}→E{row['target']} ({pct(row['probability'], 1)})"
        for row in metrics["transitions"]["top50_transitions"][:limit]
    )


def compact_metrics(metrics: dict) -> dict:
    """Keep the aggregate index small; per-workload files hold full distributions."""
    return {
        "workload": metrics["workload"],
        "label": metrics["label"],
        "tokens": metrics["tokens"],
        "accesses": metrics["accesses"],
        "unique_expert_keys": metrics["unique_expert_keys"],
        "adjacent_overlap": {
            "mean_per_layer_sample_summary": metrics["adjacent_overlap"]["mean_per_layer_sample_summary"],
            "global_layer_expert_key_jaccard": metrics["adjacent_overlap"]["global_layer_expert_key_jaccard"],
            "buckets": metrics["adjacent_overlap"]["buckets"],
        },
        "reuse_distance": {
            "summary": metrics["reuse_distance"]["summary"],
            "histogram": metrics["reuse_distance"]["histogram"],
        },
        "working_set": {window: {"summary": data["summary"]} for window, data in metrics["working_set"].items()},
        "popularity": {
            "key_count": metrics["popularity"]["key_count"],
            "aggregate_entropy_bits": metrics["popularity"]["aggregate_entropy_bits"],
            "aggregate_gini": metrics["popularity"]["aggregate_gini"],
            "top25_layer_expert_keys": metrics["popularity"]["top25_layer_expert_keys"],
        },
        "transitions": {
            "conditional_entropy_summary_bits": metrics["transitions"]["conditional_entropy_summary_bits"],
            "weighted_conditional_entropy_bits": metrics["transitions"]["weighted_conditional_entropy_bits"],
            "top50_transitions": metrics["transitions"]["top50_transitions"],
        },
        "cache": metrics["cache"],
        "raw_file": metrics["raw_file"],
    }


def write_report(report_path: Path, results: dict, manifest: dict) -> None:
    lines = [
        "# DeepSeek-V4-Flash MoE routing report",
        "",
        "Generated by `tools/trace_replay/routing_workload_analysis.py`.",
        "",
        "## Executive result",
        "",
        "Six reproducible routing traces were generated and analyzed at 1,200 tokens each. They are empirical samples from a workload-conditioned stochastic router model, not observations from the DeepSeek-V4-Flash router. The real engine capture was attempted but could not start because the only local GGUF is incomplete; the exact failure is recorded in `results/traces/capture_attempt.json`.",
        "",
        "No fixed adjacent-token overlap constant is used anywhere in generation or cache simulation. Overlap is measured from the generated top-6 sets, with exact Jaccard values retained per layer and full distributions stored in the processed JSON files.",
        "",
        "## Architecture and trace contract",
        "",
        "| Quantity | Value | Interpretation |",
        "| --- | ---: | --- |",
        f"| Layers | {FLASH.n_layer} | Layer-local routed expert namespace |",
        f"| Routed experts per layer | {FLASH.n_expert} | {FLASH.total_routed_experts:,} `(layer, expert)` cache keys |",
        f"| Active routed experts | {FLASH.n_expert_used} | Top-k per layer and token |",
        f"| Routed accesses per token | {FLASH.expert_loads_per_token()} | {FLASH.n_layer} × {FLASH.n_expert_used} |",
        f"| Total / active parameters | {FLASH.total_params / 1e9:.0f}B / {FLASH.active_params / 1e9:.0f}B | Project geometry in `tools/roofline/model.py` |",
        f"| Routed expert size | {EXPERT_BYTES:,.0f} bytes ({EXPERT_BYTES / 1024**2:.2f} MiB) | IQ2_XXS gate/up + Q2_K down |",
        "",
        "The existing `Trace` format stores one JSONL record per token with `(layer, expert)` accesses. The existing `CacheSimulator` models VRAM hot, host-RAM warm, and SSD cold service through its VRAM/host/SSD counters. The external engine’s `--route-trace` sink uses a richer long-format CSV with router weights and residency; it was inspected but produced no rows because model loading failed.",
        "",
        "## Data provenance and limitations",
        "",
        f"- Generator: `workload_conditioned_markov_router`, fixed base seed {manifest['seed']}; each workload has an independent derived seed.",
        "- Workload variation comes from latent state persistence, token-class affinity, layer-local expert pools, layer-dependent noise, and prior-token continuity. These are generator inputs, not measured DeepSeek constants.",
        "- The generated traces contain 43 layers × 6 unique expert IDs per token. Their `weights` fields are generator scores normalized over the selected six and must not be read as model router probabilities.",
        "- Cache sweep uses LRU, a fixed 2 GiB VRAM hot tier, and 0/2/4/6 GiB RAM warm capacity for total expert-cache budgets of 2/4/6/8 GiB. Capacities use binary GiB and the report also records decimal GB.",
        "- Prefill, decode, speculative batches, and actual tokenization are not inferred from the incomplete model. These are decode-shaped token sequences for routing locality analysis.",
        "",
        "## Workload summary",
        "",
        "| Workload | Tokens | Unique keys | Adjacent mean / median Jaccard | Reuse p50 / p90 | W10 / W50 / W100 median |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for spec in WORKLOADS:
        metrics = results[spec.key]
        overlap = metrics["adjacent_overlap"]["mean_per_layer_sample_summary"]
        reuse = metrics["reuse_distance"]["summary"]
        working = metrics["working_set"]
        lines.append(
            f"| {spec.label} | {metrics['tokens']:,} | {metrics['unique_expert_keys']:,}/{metrics['total_expert_keys']:,} | {fmt(overlap['mean'])} / {fmt(overlap['median'])} | {fmt(reuse['median'], 1)} / {fmt(reuse['p90'], 1)} | {working['10']['summary']['median']:.0f} / {working['50']['summary']['median']:.0f} / {working['100']['summary']['median']:.0f} |"
        )

    lines.extend(
        [
            "",
            "The Jaccard column is the distribution over all adjacent token pairs and all layers, after computing exact set intersection/union per layer. The separate `global_layer_expert_key_jaccard` field in each processed file computes Jaccard over all 258 layer-qualified keys at once.",
            "",
            "## Expert popularity distributions",
            "",
            "The complete 43 × 256 count matrix, per-layer entropy/Gini, aggregate expert-index counts, and top layer-qualified keys are in each `*.metrics.json`. The top keys below are a compact view; they are not a replacement for the full matrix.",
            "",
            "| Workload | Aggregate entropy (bits) | Aggregate Gini | Top layer-qualified keys |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for spec in WORKLOADS:
        metrics = results[spec.key]
        lines.append(
            f"| {spec.label} | {fmt(metrics['popularity']['aggregate_entropy_bits'])} | {fmt(metrics['popularity']['aggregate_gini'], 3)} | {top_key_text(metrics)} |"
        )

    lines.extend(
        [
            "",
            "## Per-layer adjacent-token overlap",
            "",
            "The buckets are analysis bands: early layers 0–9, middle layers 10–30, and deep layers 31–42. They are not a claim that every layer in a band has identical attention/MLP behavior.",
            "",
            "| Workload | Early 0–9 mean / p10–p90 | Middle 10–30 mean / p10–p90 | Deep 31–42 mean / p10–p90 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for spec in WORKLOADS:
        buckets = results[spec.key]["adjacent_overlap"]["buckets"]
        lines.append(
            f"| {spec.label} | {fmt(buckets['early_0_9']['mean'])} / {fmt(buckets['early_0_9']['p10'])}–{fmt(buckets['early_0_9']['p90'])} | {fmt(buckets['middle_10_30']['mean'])} / {fmt(buckets['middle_10_30']['p10'])}–{fmt(buckets['middle_10_30']['p90'])} | {fmt(buckets['deep_31_42']['mean'])} / {fmt(buckets['deep_31_42']['p10'])}–{fmt(buckets['deep_31_42']['p90'])} |"
        )

    lines.extend(
        [
            "",
            "Exact per-layer intersection-count histograms (`0` through `6`) and every layer’s quantiles are in `adjacent_overlap.per_layer`. No layer is collapsed to a single 0.80 estimate.",
            "",
            "## Reuse-distance distributions",
            "",
            "Reuse distance is the number of token positions strictly between two consecutive activations of the same `(layer, expert)` key. The processed files include p05/p10/p25/median/p75/p90/p95, per-layer summaries, and the complete fixed-bin histogram.",
            "",
            "| Workload | Mean | p05 | Median | p90 | p95 | Histogram bins (count) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for spec in WORKLOADS:
        reuse = results[spec.key]["reuse_distance"]
        hist = ", ".join(f"{key}:{value}" for key, value in reuse["histogram"].items())
        lines.append(
            f"| {spec.label} | {fmt(reuse['summary']['mean'], 1)} | {fmt(reuse['summary']['p05'], 1)} | {fmt(reuse['summary']['median'], 1)} | {fmt(reuse['summary']['p90'], 1)} | {fmt(reuse['summary']['p95'], 1)} | {hist} |"
        )

    lines.extend(
        [
            "",
            "## Conditional next-expert transitions",
            "",
            "For each layer and adjacent token pair, every current top-6 expert is paired with every next-token top-6 expert. Each source row is then normalized, so its target probabilities sum to 1. This avoids treating an unordered top-k set as an artificial single sequence; the full sparse conditional table is stored under `transitions.rows`.",
            "",
            "| Workload | Weighted conditional entropy (bits) | Most frequent conditional transitions |",
            "| --- | ---: | --- |",
        ]
    )
    for spec in WORKLOADS:
        transitions = results[spec.key]["transitions"]
        lines.append(
            f"| {spec.label} | {fmt(transitions['weighted_conditional_entropy_bits'])} | {top_transition_text(results[spec.key])} |"
        )

    lines.extend(
        [
            "",
            "## Cache hit rates by tier",
            "",
            "All rows are LRU replays of the same raw access order. `SSD` is the cold tier, so its rate is the cold-miss fraction. The 2/4/6/8 GiB sweep means 2 GiB VRAM hot plus 0/2/4/6 GiB RAM warm; the expert capacities are included in every processed JSON file.",
            "",
            "| Workload | Total cache | VRAM hot | RAM warm | SSD cold | Combined hit | SSD GB read |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for spec in WORKLOADS:
        for row in results[spec.key]["cache"]:
            lines.append(
                f"| {spec.label} | {row['total_cache_gib']} GiB | {pct(row['vram_hot_hit_rate'])} | {pct(row['ram_warm_hit_rate'])} | {pct(row['ssd_cold_rate'])} | {pct(row['combined_hit_rate'])} | {fmt(row['ssd_cold_bytes_gb_decimal'], 2)} |"
            )

    lines.extend(
        [
            "",
            "## Reproduction and artifact map",
            "",
            "```powershell",
            "python tools/trace_replay/routing_workload_analysis.py --tokens 1200 --seed 20260824",
            "```",
            "",
            "| Artifact | Contents |",
            "| --- | --- |",
            "| `results/traces/<workload>.raw.jsonl` | Rich raw token traces; existing `Trace.load_jsonl` can replay the `accesses` field. |",
            "| `results/traces/<workload>.metrics.json` | Popularity matrices, exact overlap distributions, per-layer summaries, reuse bins, transitions, working sets, and cache tiers. |",
            "| `results/traces/all_metrics.json` | Compact aggregated machine-readable summary; full distributions remain in each workload metrics file. |",
            "| `results/traces/manifest.json` | Seeds, workload definitions, architecture, and provenance. |",
            "| `results/traces/capture_attempt.json` | Real-engine capture command and loader failure. |",
            "",
            "## What would make this a true DeepSeek router measurement",
            "",
            "Provide a complete, loader-valid DeepSeek-V4-Flash GGUF (including all expert tensor data or shards), then run the external engine with `--moe-stream --route-trace <path>` for the six prompts. Replace the generated JSONL with parsed engine CSV rows, retaining prefill/decode phase and router weights. The analysis definitions and cache replay can then be reused without changing the overlap calculation or the report’s tier semantics.",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "traces")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "docs" / "REAL_ROUTING_REPORT.md")
    args = parser.parse_args()
    if args.tokens < max(WINDOWS):
        parser.error(f"--tokens must be at least {max(WINDOWS)}")

    manifest = {
        "format": "dreamflash_routing_workload_manifest_v1",
        "seed": args.seed,
        "source": "synthetic_workload_conditioned_empirical_sample",
        "source_disclaimer": "Not a DeepSeek router observation; generated because the available GGUF failed loader bounds validation.",
        "architecture": {
            "name": FLASH.name,
            "n_layer": FLASH.n_layer,
            "n_expert": FLASH.n_expert,
            "n_expert_used": FLASH.n_expert_used,
            "total_params": FLASH.total_params,
            "active_params": FLASH.active_params,
            "total_routed_experts": FLASH.total_routed_experts,
            "expert_bytes": EXPERT_BYTES,
        },
        "capture_attempt": {
            "status": "blocked_incomplete_gguf",
            "engine": "BigMoeOnEdge bmoe-cli",
            "model_filename": "DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf",
            "loader_error": "tensor 'blk.2.ffn_down_exps.weight' data is not within the file bounds, model is corrupted or incomplete",
            "return_code": 1,
        },
        "workloads": {},
    }
    all_metrics = {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, spec in enumerate(WORKLOADS):
        workload_seed = args.seed + (index + 1) * 100003
        trace, records, generator_config = generate_trace(spec, args.tokens, workload_seed)
        raw_path = args.output_dir / f"{spec.key}.raw.jsonl"
        metrics_path = args.output_dir / f"{spec.key}.metrics.json"
        write_rich_jsonl(raw_path, records)
        loaded = Trace.load_jsonl(raw_path, FLASH.n_layer, FLASH.n_expert, FLASH.n_expert_used)
        if loaded.total_tokens() != trace.total_tokens() or loaded.total_accesses() != trace.total_accesses():
            raise RuntimeError(f"round-trip validation failed for {spec.key}")
        metrics = analyze_trace(loaded)
        metrics.update({"workload": spec.key, "label": spec.label, "description": spec.description, "prompt": spec.prompt, "seed": workload_seed, "generator": generator_config, "raw_file": str(raw_path.relative_to(PROJECT_ROOT))})
        write_json(metrics_path, metrics)
        all_metrics[spec.key] = metrics
        manifest["workloads"][spec.key] = {
            "label": spec.label,
            "description": spec.description,
            "prompt": spec.prompt,
            "seed": workload_seed,
            "raw_file": str(raw_path.relative_to(PROJECT_ROOT)),
            "metrics_file": str(metrics_path.relative_to(PROJECT_ROOT)),
            "generator": generator_config,
        }

    write_json(args.output_dir / "all_metrics.json", {key: compact_metrics(metrics) for key, metrics in all_metrics.items()})
    write_json(args.output_dir / "manifest.json", manifest)
    write_json(args.output_dir / "capture_attempt.json", manifest["capture_attempt"])
    write_report(args.report, all_metrics, manifest)
    print(json.dumps({"workloads": len(all_metrics), "tokens_per_workload": args.tokens, "output_dir": str(args.output_dir), "report": str(args.report)}, indent=2))


if __name__ == "__main__":
    main()
