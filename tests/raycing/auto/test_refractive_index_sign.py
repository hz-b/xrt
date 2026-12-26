# -*- coding: utf-8 -*-
"""
All materials must use the time dependence exp(-i*omega*t) of the wave
propagation, i.e. n = 1 - delta + i*beta with beta >= 0. Otherwise the s-p
phase difference of a mirror has the wrong sign relative to crystals and
multilayers, and the wave inside a thin mirror grows instead of decaying.
"""

import os
import sys
import unittest

import numpy as np

_XRT_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), '..', '..', '..'))
if _XRT_ROOT not in sys.path:
    sys.path.insert(0, _XRT_ROOT)  # analysis:ignore

from xrt.backends.raycing import materials as rmats
from xrt.backends.raycing.physconsts import CHBAR


def parratt(ns, ds, E, sinTheta):
    """Independent s and p reflectivity amplitudes of a layer stack for
    exp(-i*omega*t). *ns* and *ds* (in A) include both outer media. The sign of
    p is that of xrt: r_p = r_s at grazing incidence."""
    k = E / CHBAR
    kz = [k * np.sqrt(complex(n)**2 - 1 + sinTheta**2) for n in ns]
    kz = [-q if q.imag < 0 else q for q in kz]  # decaying waves
    res = []
    for g in (kz, [q / n**2 for q, n in zip(kz, ns)]):
        r = 0.
        for j in reversed(range(len(ns)-1)):
            f = (g[j] - g[j+1]) / (g[j] + g[j+1])
            last = j == len(ns) - 2
            p2 = 0. if last else np.exp(2j * kz[j+1] * ds[j+1])
            r = (f + r*p2) / (1 + f*r*p2)
        res.append(r)
    return np.array(res)


def amplitudes(material, E, sinTheta, *args):
    res = material.get_amplitude(
        np.array([E]), np.array([-sinTheta]), *args)
    return np.array([res[0][0], res[1][0]])


class TestRefractiveIndexSign(unittest.TestCase):
    def test_tabulated_index_is_absorbing(self):
        E = np.array([92., 398., 2000., 9000., 30000.])
        for name, rho in (('Si', 2.33), ('Sc', 2.99), ('Rh', 12.41)):
            n = rmats.Material(name, rho=rho).get_refractive_index(E)
            self.assertTrue(np.all(n.imag > 0), name)

    def test_same_sign_as_crystal_susceptibility(self):
        E = np.array([9000.])
        si = rmats.CrystalSi(hkl=(1, 1, 1))
        chi0 = si.get_F_chi(E, 0.5/si.d)[3]
        n = rmats.Material('Si', rho=2.33).get_refractive_index(E)
        np.testing.assert_allclose((n-1).real, chi0.real/2, rtol=1e-2)
        np.testing.assert_allclose((n-1).imag, chi0.imag/2, rtol=1e-2)

    def test_mirror(self):
        for E, theta in ((92., 0.35), (2000., 0.026), (9000., 0.004)):
            mat = rmats.Material('Rh', rho=12.41, kind='mirror')
            n = complex(mat.get_refractive_index(E))
            np.testing.assert_allclose(
                amplitudes(mat, E, np.sin(theta)),
                parratt([1, n], [0, 0], E, np.sin(theta)), rtol=1e-6)

    def test_external_index_gives_same_amplitudes(self):
        E, s = 9000., 4e-3
        tab = rmats.Material('Rh', rho=12.41, kind='mirror')
        n = complex(tab.get_refractive_index(E))
        ext = rmats.Material('Rh', rho=12.41, kind='mirror', refractiveIndex=n)
        np.testing.assert_allclose(
            amplitudes(ext, E, s), amplitudes(tab, E, s), rtol=1e-10)

    def test_thin_mirror(self):
        E, s = 9000., 4e-3
        for t in (1e-6, 5e-6, 3e-5, 1e-3):  # mm
            mat = rmats.Material('Rh', rho=12.41, kind='thin mirror', t=t)
            n = complex(mat.get_refractive_index(E))
            amp = amplitudes(mat, E, s)
            self.assertTrue(np.all(abs(amp) < 1), t)
            np.testing.assert_allclose(
                amp, parratt([1, n, 1], [0, t*1e7, 0], E, s), rtol=1e-6)
        thick = rmats.Material('Rh', rho=12.41, kind='mirror')
        np.testing.assert_allclose(amp, amplitudes(thick, E, s), rtol=1e-6)

    def test_multilayer_of_one_material_is_mirror(self):
        # Re(n) > 1 for Si at 92 eV and for Sc at 398 eV
        z = np.zeros(1)
        for name, rho, E, s in (('Rh', 12.41, 9000., 4e-3),
                                ('Si', 2.33, 92., 0.05),
                                ('Sc', 2.99, 398., 0.05)):
            mat = rmats.Material(name, rho=rho, kind='mirror')
            if name != 'Rh':
                self.assertGreater(mat.get_refractive_index(E).real, 1)
            ml = rmats.Multilayer(mat, 20., mat, 20., 3, mat)
            np.testing.assert_allclose(
                amplitudes(ml, E, s, z, z), amplitudes(mat, E, s), rtol=2e-2)

    def test_multilayer_phase(self):
        z = np.zeros(1)
        for top, rhoT, bot, rhoB, E in (('Si', 2.33, 'Mo', 10.2, 92.),
                                        ('Si', 2.33, 'Mo', 10.2, 300.),
                                        ('Sc', 2.99, 'Cr', 7.19, 398.)):
            t = rmats.Material(top, rho=rhoT)
            b = rmats.Material(bot, rho=rhoB)
            s = np.sin(np.radians(20))
            d = np.pi * CHBAR / E / s
            ml = rmats.Multilayer(t, 0.6*d, b, 0.4*d, 20, t)
            nt = complex(t.get_refractive_index(E))
            nb = complex(b.get_refractive_index(E))
            ref = parratt([1] + [nt, nb]*20 + [nt],
                          [0] + [0.6*d, 0.4*d]*20 + [0], E, s)
            amp = amplitudes(ml, E, s, z, z)
            # the multilayer formulas are approximate, linear in (n-1)
            self.assertLess(np.max(abs(amp-ref) / abs(ref)), 0.2, (top, E))


if __name__ == '__main__':
    unittest.main()
