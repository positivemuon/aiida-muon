"""Regression tests for hosts that contain hydrogen as well as an implanted muon."""

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from aiida_muon.utils.clustering import load_workchain_data
from aiida_muon.utils.hubbard import check_get_hubbard_u_parms
from aiida_muon.workflows.utils import get_struct_wt_distortions


def test_clustering_uses_terminal_muon_position():
    structure = Structure(
        Lattice.cubic(5), ["Si", "H", "H"], [[0, 0, 0], [0.1, 0.1, 0.1], [0.6, 0.6, 0.6]]
    )
    _, positions, _ = load_workchain_data(
        [{"idx": 0, "rlxd_struct": structure, "energy": -1.0}]
    )
    np.testing.assert_allclose(positions[0], [0.6, 0.6, 0.6])


@pytest.mark.parametrize("initial_has_muon", [True, False])
def test_translated_distortions_preserve_host_hydrogen(initial_has_muon):
    host = Structure(Lattice.cubic(5), ["Si", "H"], [[0, 0, 0], [0.1, 0.1, 0.1]])
    initial = host.copy()
    relaxed = host.copy()
    if initial_has_muon:
        initial.append("H", [0.6, 0.6, 0.6])
    relaxed.append("H", [0.6, 0.6, 0.6])

    result = get_struct_wt_distortions(initial, relaxed, np.array([0.6, 0.6, 0.6]), host)

    assert result is not None
    assert [site.specie.symbol for site in result] == ["Si", "H", "H"]
    np.testing.assert_allclose(result.frac_coords[1], [0.1, 0.1, 0.1])
    np.testing.assert_allclose(result.frac_coords[-1], [0.6, 0.6, 0.6])


def test_hubbard_defaults_count_host_hydrogen_as_a_host_kind():
    host = Structure(Lattice.cubic(5), ["Fe", "H"], [[0, 0, 0], [0.2, 0.2, 0.2]])
    assert check_get_hubbard_u_parms(host) == {}
    assert check_get_hubbard_u_parms(host, contains_muon=False) == {"Fe": 4.0}
    host.append("H", [0.6, 0.6, 0.6])
    assert check_get_hubbard_u_parms(host, contains_muon=True) == {"Fe": 4.0}


def test_clustering_rejects_a_structure_without_a_terminal_muon():
    structure = Structure(Lattice.cubic(5), ["H", "Si"], [[0, 0, 0], [0.2, 0.2, 0.2]])
    with pytest.raises(ValueError, match="final structure site"):
        load_workchain_data([{"idx": 0, "rlxd_struct": structure, "energy": -1.0}])
