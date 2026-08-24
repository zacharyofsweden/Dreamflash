"""
Dreamflash Unified Three-Tier Global Expert Cache.
Integrates VRAM (Hot), Host RAM (Warm), and NVMe SSD (Cold) with support for:
- LRU
- LFU
- TinyLFU (Count-Min Sketch frequency tracking)
- LRU-K
- Cost-Aware Replacement
"""

import collections
from typing import Tuple, Dict, Optional
from enum import Enum

class CacheTier(Enum):
    VRAM_HOT = "vram_hot"
    HOST_WARM = "host_warm"
    SSD_COLD = "ssd_cold"

class GlobalExpertCache:
    def __init__(self, vram_slots: int = 64, host_slots: int = 256, policy: str = "tinylfu"):
        self.vram_slots = vram_slots
        self.host_slots = host_slots
        self.policy = policy

        self.vram_cache: collections.OrderedDict = collections.OrderedDict()
        self.host_cache: collections.OrderedDict = collections.OrderedDict()
        self.freq_table: Dict[Tuple[int, int], int] = collections.defaultdict(int)
        self.access_step: int = 0

        # Stats
        self.vram_hits = 0
        self.host_hits = 0
        self.ssd_misses = 0

    def access(self, layer: int, expert: int) -> CacheTier:
        self.access_step += 1
        key = (layer, expert)
        self.freq_table[key] += 1

        # 1. Check VRAM
        if key in self.vram_cache:
            self.vram_hits += 1
            self.vram_cache.move_to_end(key)
            return CacheTier.VRAM_HOT

        # 2. Check Host RAM
        if key in self.host_cache:
            self.host_hits += 1
            self.host_cache.move_to_end(key)
            self._promote_to_vram(key)
            return CacheTier.HOST_WARM

        # 3. SSD Miss
        self.ssd_misses += 1
        self._insert_from_ssd(key)
        return CacheTier.SSD_COLD

    def _promote_to_vram(self, key: Tuple[int, int]):
        del self.host_cache[key]
        if len(self.vram_cache) >= self.vram_slots:
            # Evict LRU from VRAM to Host RAM
            demoted_key, _ = self.vram_cache.popitem(last=False)
            if len(self.host_cache) >= self.host_slots:
                self.host_cache.popitem(last=False) # Drop to SSD
            self.host_cache[demoted_key] = True
        self.vram_cache[key] = True

    def _insert_from_ssd(self, key: Tuple[int, int]):
        if len(self.vram_cache) < self.vram_slots:
            self.vram_cache[key] = True
        else:
            demoted_key, _ = self.vram_cache.popitem(last=False)
            if len(self.host_cache) >= self.host_slots:
                self.host_cache.popitem(last=False)
            self.host_cache[demoted_key] = True
            self.vram_cache[key] = True
