import unittest

import numpy as np
import quimb.tensor as qtn

from mpssba.config import Config, MaskingConfig, TrainingConfig
from mpssba.masks import build_boolean_mask, calculate_correlation_length
from mpssba.physics import compute_wht_from_mps, precompute_pauli_z_indices


def _exact_wht(probs: np.ndarray, n_qubits: int) -> np.ndarray:
    """Compute exact unnormalized Walsh-Hadamard transform H^{⊗n} p."""
    h1 = np.array([[1.0, 1.0], [1.0, -1.0]])
    h = h1
    for _ in range(n_qubits - 1):
        h = np.kron(h, h1)
    return h @ probs


class TestPhysicsAndMasks(unittest.TestCase):
    def test_compute_wht_from_mps_matches_exact_n4(self):
        """Verify Pauli-Z expectation computation on MPS matches exact WHT on N=4 qubits."""
        n_qubits = 4
        mps = qtn.MPS_rand_state(n_qubits, bond_dim=4, cyclic=False, normalize=True)

        dense_state = mps.to_dense().flatten()
        probs = np.abs(dense_state) ** 2
        exact_wht = _exact_wht(probs, n_qubits)

        full_mask = np.ones(2**n_qubits, dtype=float)
        ops = precompute_pauli_z_indices(n_qubits, full_mask)
        mps_wht = np.asarray(compute_wht_from_mps(mps, ops))

        np.testing.assert_allclose(mps_wht, exact_wht, atol=1e-6)

    def test_calculate_correlation_length_edge_cases(self):
        """Verify correlation length for zero, single-bit, and multi-bit indices."""
        self.assertEqual(calculate_correlation_length(0), 0)
        self.assertEqual(calculate_correlation_length(1), 1)
        self.assertEqual(calculate_correlation_length(0b1000), 1)
        self.assertEqual(calculate_correlation_length(0b1001), 4)
        self.assertEqual(calculate_correlation_length(0b0110), 2)

    def test_build_boolean_mask_variants_and_invalid(self):
        """Verify mask shapes, names, and error handling for unknown mask types."""
        n_qubits = 4
        for mask_type, value, expected_name in [
            ("hamming", 2, "HW_2"),
            ("correlation", 2, "CORR_2"),
            ("corr_2body", 3, "CORR_2BODY_3"),
            ("corr_2body_lower", 3, "CORR_2BODY_LOWER_3"),
            ("corr_2body_exact", 3, "CORR_2BODY_EXACT_3"),
        ]:
            cfg = Config(training=TrainingConfig(masking=MaskingConfig(type=mask_type, value=value)))
            mask, name = build_boolean_mask(cfg, n_qubits)
            self.assertEqual(name, expected_name)
            self.assertEqual(mask.shape, (2**n_qubits,))
            self.assertTrue(set(np.unique(mask)).issubset({0.0, 1.0}))

        bad_cfg = Config(training=TrainingConfig(masking=MaskingConfig(type="invalid_mask", value=1)))
        with self.assertRaisesRegex(ValueError, "Unknown mask type"):
            build_boolean_mask(bad_cfg, n_qubits)


if __name__ == "__main__":
    unittest.main()
