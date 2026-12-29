# Depends on: __future__, unittest, numpy, scry.{forensics_math,phylo_tree}.
# Provides: Pure-CPU unit tests verifying 3-tier phylogenetic lineage resolution and exact UPGMA clustering of direct clones, perturbed children, distant ancestors, and unrelated families.
"""Pure-CPU unit tests for scry.phylo_tree."""

from __future__ import annotations

import unittest

import numpy as np

from scry import forensics_math as F
from scry import phylo_tree as PT


def _synth_fp(label: str, base_spec: np.ndarray, base_ov: np.ndarray, base_wu: np.ndarray, noise: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    sp = np.maximum(base_spec + noise * rng.standard_normal(base_spec.shape), 1e-4)
    sp /= np.linalg.norm(sp)
    ov = np.sort(base_ov + noise * rng.standard_normal(base_ov.shape))
    wu = base_wu + noise * 3.0 * rng.standard_normal(base_wu.shape)
    return {"label": label, "spectra": {"probe_0_o": sp}, "ov_signs": {"probe_0": ov}, "swiglu": {}, "wu_rows": wu}


class TestPhyloTree(unittest.TestCase):
    def test_recovers_exact_phylogenetic_hierarchy(self) -> None:
        rng = np.random.default_rng(11)
        sp_a = np.sort(np.exp(-np.linspace(0.0, 2.0, 32)))[::-1]; sp_a /= np.linalg.norm(sp_a)
        ov_a = np.sort(rng.uniform(-0.3, 0.3, size=16))
        wu_a = rng.standard_normal((64, 32))

        sp_b = np.sort(np.exp(-np.linspace(0.0, 4.0, 32)))[::-1]; sp_b /= np.linalg.norm(sp_b)
        ov_b = np.sort(rng.uniform(-0.5, 0.1, size=16))
        wu_b = rng.standard_normal((64, 32))

        fp_parent = _synth_fp("Parent", sp_a, ov_a, wu_a, 0.0, 1)
        fp_child = _synth_fp("Child", sp_a, ov_a, wu_a, 0.0005, 2)
        fp_cousin = _synth_fp("Grandparent", sp_a, ov_a, wu_a, 0.015, 3)
        fp_alien = _synth_fp("Alien", sp_b, ov_b, wu_b, 0.0, 4)

        c_direct = F.compare_lineage_fingerprints(fp_parent, fp_child)
        c_alien = F.compare_lineage_fingerprints(fp_parent, fp_alien)
        self.assertEqual(c_direct["lineage_tier"], "direct_derivative")
        self.assertEqual(c_alien["lineage_tier"], "different_base")

        tree = PT.build_lineage_tree([fp_parent, fp_child, fp_cousin, fp_alien])
        # First merge MUST pair Parent & Child; final root merge MUST isolate Alien as its own branch!
        self.assertEqual(set(tree["merges"][0]["left"] + tree["merges"][0]["right"]), {"Parent", "Child"})
        root_sides = {frozenset(tree["merges"][-1]["left"]), frozenset(tree["merges"][-1]["right"])}
        self.assertIn(frozenset({"Alien"}), root_sides)
        self.assertEqual(tree["merges"][-1]["tier"], "different_base")
        txt = PT.format_lineage_tree(tree)
        self.assertIn("Parent", txt)
        self.assertIn("DIFFERENT FAMILY", txt)

    def test_duplicate_basenames_preserved(self) -> None:
        rng = np.random.default_rng(5)
        sp = np.sort(np.exp(-np.linspace(0.0, 2.0, 32)))[::-1]; sp /= np.linalg.norm(sp)
        ov = np.sort(rng.uniform(-0.3, 0.3, size=8))
        wu = rng.standard_normal((32, 16))
        a = {"repo": "org1/model", "spectra": {"p": sp}, "ov_signs": {"p": ov}, "swiglu": {}, "wu_rows": wu}
        b = {"repo": "org2/model", "spectra": {"p": sp}, "ov_signs": {"p": ov}, "swiglu": {}, "wu_rows": wu}
        tree = PT.build_lineage_tree([a, b])
        self.assertEqual(tree["names"], ["org1/model", "org2/model"])


if __name__ == "__main__":
    unittest.main()
