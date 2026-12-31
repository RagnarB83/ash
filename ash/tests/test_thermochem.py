import math

import pytest

import ash
from ash import Fragment
from ash.modules.module_freq import thermochemcalc


def _expected_evib(freqs_cm1, temp):
    r_eh = ash.constants.R_gasconst
    theta_per_cm1 = ash.constants.c * ash.constants.h_planck_hartreeseconds / r_eh
    total = 0.0
    for nu in freqs_cm1:
        theta = nu * theta_per_cm1
        total += theta * (0.5 + 1.0 / (math.exp(theta / temp) - 1.0))
    return total * r_eh


@pytest.mark.parametrize("freq_cm1", [10.0, 100.0, 500.0, 1500.0])
def test_thermochemcalc_vibrational_energy_matches_harmonic_formula(freq_cm1):
    frag = Fragment(
        coordsstring="H 0.0 0.0 0.0\nH 0.0 0.0 0.74",
        charge=0,
        mult=1,
        printlevel=0,
    )
    temp = 298.15
    vfreq = [0.0, 0.0, 0.0, 0.0, 0.0, freq_cm1]

    res = thermochemcalc(vfreq, [0, 1], frag, multiplicity=1, temp=temp, QRRHO=False)
    expected_evib = _expected_evib([freq_cm1], temp)

    assert res["E_vib"] == pytest.approx(expected_evib, rel=1e-12, abs=1e-15)
    assert res["vibenergycorr"] == pytest.approx(expected_evib - res["ZPVE"], rel=1e-12, abs=1e-15)
    assert res["Hcorr"] == pytest.approx(
        expected_evib + res["E_trans"] + res["E_rot"] + ash.constants.R_gasconst * temp,
        rel=1e-12,
        abs=1e-15,
    )
    assert res["Gcorr"] == pytest.approx(res["Hcorr"] - res["TS_tot"], rel=1e-12, abs=1e-15)


def test_thermochemcalc_low_frequency_approaches_classical_equipartition():
    frag = Fragment(
        coordsstring="H 0.0 0.0 0.0\nH 0.0 0.0 0.74",
        charge=0,
        mult=1,
        printlevel=0,
    )
    temp = 298.15
    vfreq = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    res = thermochemcalc(vfreq, [0, 1], frag, multiplicity=1, temp=temp, QRRHO=False)
    rt_eh = ash.constants.R_gasconst * temp

    assert res["E_vib"] == pytest.approx(rt_eh, rel=1e-4)


def test_thermochemcalc_polyatomic_vibrational_energy():
    water = Fragment(
        coordsstring="O 0.0 0.0 0.0\nH 0.757 0.586 0.0\nH -0.757 0.586 0.0",
        charge=0,
        mult=1,
        printlevel=0,
    )
    temp = 298.15
    vib_modes = [1595.0, 3657.0, 3756.0]
    vfreq = [0.0] * 6 + vib_modes

    res = thermochemcalc(vfreq, [0, 1, 2], water, multiplicity=1, temp=temp, QRRHO=False)
    expected_evib = _expected_evib(vib_modes, temp)

    assert res["E_vib"] == pytest.approx(expected_evib, rel=1e-12, abs=1e-15)
