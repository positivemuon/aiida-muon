"""Tests for muon candidate generation."""

import numpy as np
from pymatgen.core import Lattice, Structure

from aiida_muon.utils.niche import Niche
from aiida_muon.utils.sites_supercells import niche_add_impurities


def test_candidate_generation_excludes_existing_host_hydrogen(monkeypatch):
    host = Structure(Lattice.cubic(5), ["Si", "H"], [[0, 0, 0], [0.2, 0.2, 0.2]])

    def apply(self, spacing, distance):
        result = self.st.copy()
        result.append("H", [0.5, 0.5, 0.5])
        return result

    monkeypatch.setattr(Niche, "apply", apply)
    candidates = niche_add_impurities(host, "H", 1.0, 1.0)

    assert len(candidates) == 1
    np.testing.assert_allclose(candidates[0], [0.501, 0.501, 0.501])
