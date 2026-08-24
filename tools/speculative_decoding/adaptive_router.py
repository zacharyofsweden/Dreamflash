"""
Dreamflash Adaptive Proposer Router & Speculation Controller.
Dynamically arbitrates between N-Gram, MTP, DFlash2, and Autoregressive (AR)
based on online estimated throughput and candidate expert footprint expansion.
"""

import time
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

class ProposerType(Enum):
    NGRAM = "ngram"
    MTP = "mtp"
    DFLASH2 = "dflash2"
    AR = "autoregressive"

@dataclass
class ProposerStats:
    proposer_type: ProposerType
    total_proposed: int = 0
    total_accepted: int = 0
    total_draft_time_ms: float = 0.0
    total_verify_time_ms: float = 0.0
    total_cold_expert_misses: int = 0
    quarantine_steps: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.total_accepted / max(1, self.total_proposed)

    @property
    def effective_throughput(self) -> float:
        total_time_s = (self.total_draft_time_ms + self.total_verify_time_ms + self.total_cold_expert_misses * 4.8) / 1000.0
        return self.total_accepted / max(0.001, total_time_s)

class AdaptiveProposerRouter:
    def __init__(self, baseline_ar_latency_ms: float = 28.5):
        self.baseline_ar_latency_ms = baseline_ar_latency_ms
        self.stats: Dict[ProposerType, ProposerStats] = {
            pt: ProposerStats(proposer_type=pt) for pt in ProposerType
        }
        self.step_count: int = 0

    def select_proposer(
        self,
        ngram_match_len: int,
        mtp_confidence: float,
        dflash2_confidence: float,
    ) -> Tuple[ProposerType, int]:
        """
        Select the best proposer and draft length K dynamically.
        """
        self.step_count += 1

        # Decrement quarantine counters
        for stat in self.stats.values():
            if stat.quarantine_steps > 0:
                stat.quarantine_steps -= 1

        # 1. Exact N-Gram match with high length
        if ngram_match_len >= 8 and self.stats[ProposerType.NGRAM].quarantine_steps == 0:
            k = min(32, ngram_match_len)
            return (ProposerType.NGRAM, k)

        # 2. MTP Proposer (if confidence is high and not quarantined)
        if mtp_confidence >= 0.85 and self.stats[ProposerType.MTP].quarantine_steps == 0:
            return (ProposerType.MTP, 2 if mtp_confidence < 0.92 else 4)

        # 3. DFlash2 Drafter (if confidence >= threshold and not quarantined)
        if dflash2_confidence >= 0.60 and self.stats[ProposerType.DFLASH2].quarantine_steps == 0:
            return (ProposerType.DFLASH2, 4 if dflash2_confidence >= 0.75 else 3)

        # 4. Fallback to single-token Autoregressive (AR)
        return (ProposerType.AR, 1)

    def update_result(
        self,
        proposer: ProposerType,
        proposed: int,
        accepted: int,
        draft_time_ms: float,
        verify_time_ms: float,
        cold_expert_misses: int,
    ):
        stat = self.stats[proposer]
        stat.total_proposed += proposed
        stat.total_accepted += accepted
        stat.total_draft_time_ms += draft_time_ms
        stat.total_verify_time_ms += verify_time_ms
        stat.total_cold_expert_misses += cold_expert_misses

        # Online quarantine check: if net throughput drops below AR baseline
        ar_tok_s = 1000.0 / self.baseline_ar_latency_ms
        if stat.total_proposed >= 20 and stat.effective_throughput < ar_tok_s * 0.9:
            stat.quarantine_steps = 50
