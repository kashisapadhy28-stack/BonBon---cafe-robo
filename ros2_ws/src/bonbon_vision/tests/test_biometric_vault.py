"""
tests/test_biometric_vault.py
==============================
Unit tests for bonbon_vision.face.biometric_vault.

Covered:
--------
* Staff enrollment (permanent, non-expiring credentials)
* Ephemeral visitor enrollment with automatic TTL expiration
* Cosine similarity vector search matching
* Distance threshold rejection
* AES-GCM-256 encrypted disk persistence and decryption loading
* Wrong secret key decryption failure handling
* Explicit profile deletion / revocation
"""

import os
import tempfile
import time
import unittest
import numpy as np

from bonbon_vision.face.biometric_vault import BiometricProfile, BiometricVault


class TestBiometricVault(unittest.TestCase):
    def setUp(self):
        self.vault = BiometricVault(default_visitor_ttl_sec=3600.0)
        self.rng = np.random.RandomState(42)

    def _rand_embedding(self, dim: int = 512) -> np.ndarray:
        vec = self.rng.randn(dim).astype(np.float32)
        return vec / np.linalg.norm(vec)

    def test_enroll_staff_permanent(self):
        emb = self._rand_embedding()
        prof = self.vault.enroll_staff("DOC-01", "Dr. Alice", emb, role="Doctor")
        self.assertEqual(prof.user_id, "DOC-01")
        self.assertEqual(prof.name, "Dr. Alice")
        self.assertEqual(prof.role, "Doctor")
        self.assertFalse(prof.is_visitor)
        self.assertIsNone(prof.expires_at)
        self.assertFalse(prof.is_expired)
        self.assertEqual(self.vault.total_profiles, 1)

    def test_enroll_visitor_with_ttl(self):
        emb = self._rand_embedding()
        prof = self.vault.enroll_visitor("VIS-01", "Bob Smith", emb, ttl_sec=0.1)
        self.assertTrue(prof.is_visitor)
        self.assertIsNotNone(prof.expires_at)
        self.assertEqual(self.vault.total_profiles, 1)

        # Wait for TTL to expire
        time.sleep(0.15)
        self.assertTrue(prof.is_expired)
        # Purge removes it from index
        self.assertEqual(self.vault.total_profiles, 0)

    def test_match_exact_and_near_embeddings(self):
        emb_alice = self._rand_embedding()
        emb_bob = self._rand_embedding()
        self.vault.enroll_staff("STAFF-01", "Alice", emb_alice)
        self.vault.enroll_staff("STAFF-02", "Bob", emb_bob)

        # Query Alice with exact vector
        res = self.vault.match(emb_alice, threshold=0.40)
        self.assertIsNotNone(res)
        profile, sim = res
        self.assertEqual(profile.user_id, "STAFF-01")
        self.assertAlmostEqual(sim, 1.0, places=2)

        # Query Alice with slightly noisy vector (cosine dist ~0.05)
        noisy_alice = emb_alice + 0.05 * self.rng.randn(512)
        res = self.vault.match(noisy_alice, threshold=0.40)
        self.assertIsNotNone(res)
        profile, sim = res
        self.assertEqual(profile.user_id, "STAFF-01")

    def test_match_rejects_unknown_identity(self):
        emb_alice = self._rand_embedding()
        self.vault.enroll_staff("STAFF-01", "Alice", emb_alice)

        # Orthogonal / completely different random identity
        emb_stranger = self._rand_embedding()
        # Ensure far distance
        res = self.vault.match(emb_stranger, threshold=0.20)
        self.assertIsNone(res)

    def test_remove_profile(self):
        emb = self._rand_embedding()
        self.vault.enroll_staff("STAFF-01", "Alice", emb)
        self.assertEqual(self.vault.total_profiles, 1)
        self.assertTrue(self.vault.remove("STAFF-01"))
        self.assertEqual(self.vault.total_profiles, 0)
        self.assertFalse(self.vault.remove("STAFF-01"))

    def test_encrypted_save_and_load(self):
        emb1 = self._rand_embedding()
        emb2 = self._rand_embedding()
        self.vault.enroll_staff("STAFF-01", "Alice", emb1)
        self.vault.enroll_staff("STAFF-02", "Bob", emb2)

        with tempfile.NamedTemporaryFile(suffix=".vault", delete=False) as tf:
            vault_path = tf.name

        try:
            password = "SecretPassword!123"
            self.vault.save_vault(vault_path, password)
            self.assertTrue(os.path.exists(vault_path))

            # New vault instance to test decrypt
            new_vault = BiometricVault()
            new_vault.load_vault(vault_path, password)
            self.assertEqual(new_vault.total_profiles, 2)

            res = new_vault.match(emb1, threshold=0.10)
            self.assertIsNotNone(res)
            self.assertEqual(res[0].name, "Alice")

            # Load with wrong password should fail
            wrong_vault = BiometricVault()
            with self.assertRaises(Exception):
                wrong_vault.load_vault(vault_path, "WrongPassword!")
        finally:
            if os.path.exists(vault_path):
                os.remove(vault_path)


if __name__ == "__main__":
    unittest.main()
