"""Regression tests for symmetry reduction of candidate muon sites."""

import numpy as np
from pymatgen.core import Lattice, Structure

from aiida_muon.utils.niche import Niche


def p1_host():
    return Structure(
        [[4, 0, 0], [1, 5, 0], [0.3, 1, 6]],
        ["Si", "O", "C"],
        [[0.13, 0.27, 0.31], [0.21, 0.33, 0.18], [0.39, 0.11, 0.41]],
    )


def test_equivalent_positions_with_identity_symmetry_only():
    host = p1_host()
    positions = np.array([[0.2, 0.2, 0.2], [0.3, 0.4, 0.5], [1.2, 0.2, 0.2]])

    np.testing.assert_array_equal(
        Niche.find_equivalent_positions(positions, host), [0, 1, 0]
    )


def test_equivalent_positions_with_multiple_symmetry_operations():
    host = Structure(Lattice.cubic(4), ["Si"], [[0, 0, 0]])
    positions = np.array([[0.2, 0.3, 0.4], [0.3, 0.2, 0.4], [0.1, 0.2, 0.3]])

    np.testing.assert_array_equal(
        Niche.find_equivalent_positions(positions, host), [0, 0, 2]
    )


def test_site_generation_with_identity_symmetry_only():
    host = p1_host()
    result = Niche(host, "H").apply(spacing=3, distance=1)
    candidates = result.frac_coords[len(host) :]

    assert len(candidates) == 11
    assert not np.any(np.all(np.isclose(candidates, [0.5, 0, 1 / 3]), axis=1))
