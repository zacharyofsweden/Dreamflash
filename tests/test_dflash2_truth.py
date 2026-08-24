"""Executable invariants for DFlash2/DSpark speculative accounting."""

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "tools" / "speculative_decoding"))

from dflash2_truth import (  # noqa: E402
    K_VALUES,
    checkpoint_supports_k,
    run_truth_matrix,
    verify_and_commit,
)


class TestDFlash2Truth(unittest.TestCase):
    def test_matrix_covers_requested_draft_lengths_and_block_semantics(self) -> None:
        rows = run_truth_matrix(k_values=K_VALUES, passes=200, seed=7)

        self.assertEqual(tuple(row.k for row in rows), K_VALUES)
        self.assertTrue(all(row.block_width == row.k + 1 for row in rows))
        self.assertTrue(all(0.0 <= p <= 1.0 for row in rows for p in row.position_acceptance))
        self.assertFalse(checkpoint_supports_k(5, block_size=5))
        self.assertTrue(checkpoint_supports_k(4, block_size=5))
        self.assertFalse(checkpoint_supports_k(8, block_size=8))

    def test_target_verifies_the_full_block_after_an_early_rejection(self) -> None:
        row = run_truth_matrix(
            k_values=(5,),
            passes=1,
            seed=11,
            acceptance_probs=(0.0, 0.0, 0.0, 0.0, 0.0),
            route_overlap=0.0,
        )[0]

        self.assertEqual(row.mean_accepted_draft_tokens, 0.0)
        self.assertEqual(row.mean_verified_draft_tokens, 5.0)
        self.assertGreater(row.mean_extra_ssd_experts, 0.0)

    def test_position_acceptance_is_conditional_on_the_surviving_prefix(self) -> None:
        row = run_truth_matrix(
            k_values=(3,),
            passes=4000,
            seed=19,
            acceptance_probs=(1.0, 0.5, 0.0),
        )[0]

        self.assertAlmostEqual(row.position_acceptance[0], 1.0, places=2)
        self.assertAlmostEqual(row.position_acceptance[1], 0.5, delta=0.05)
        self.assertAlmostEqual(row.position_acceptance[2], 0.0, places=2)

    def test_rejection_rolls_back_the_tail_and_advances_by_the_committed_prefix(self) -> None:
        result = verify_and_commit(
            start_pos=10,
            draft_tokens=(11, 12, 13),
            target_predictions=(11, 99, 13, 14),
        )

        self.assertEqual(result.accepted_draft_tokens, 1)
        self.assertEqual(result.committed_tokens, (11, 99))
        self.assertEqual(result.rejected_tokens, (12, 13))
        self.assertEqual(result.target_kv_keep, 12)
        self.assertEqual(result.next_position, 12)


if __name__ == "__main__":
    unittest.main()
