"""Acoplamento magnético entre dois centros a partir de cálculos de quebra de simetria. Hamiltoniano: H = −2J S₁·S₂."""
import numpy as np

KB_CM = 0.6950348004        # cm⁻¹/K
CURIE = 0.1250493656        # N_A μ_B²/(3 k_B) em cm³·K/mol (CGS)


def yamaguchi(high, low, s2_high, s2_low):
    """J na unidade das energias. Yamaguchi, Takahara e Fueno (1986): vale do acoplamento fraco ao forte."""
    if s2_high - s2_low < 1e-6:
        raise ValueError("os dois estados têm o mesmo ⟨S²⟩")
    return -(high - low) / (s2_high - s2_low)


def ladder(j, s1, s2):
    """[(S total, energia)] da escada de Heisenberg, do menor S ao maior; a menor energia é zero."""
    s = np.arange(abs(s1 - s2), s1 + s2 + 0.25, 1.0)
    e = -j * s * (s + 1)
    return [(float(a), float(b)) for a, b in zip(s, e - e.min())]


def chi_t(t, j_cm, s1, s2, g=2.0):
    """χT (cm³·K/mol) de um par de Heisenberg, pela equação de van Vleck. ``j_cm`` em cm⁻¹."""
    t = np.atleast_1d(np.asarray(t, float))
    s, e = (np.array(v) for v in zip(*ladder(j_cm, s1, s2)))
    w = (2 * s + 1) * np.exp(-e / (KB_CM * t[:, None]))
    return CURIE * g * g * (w * s * (s + 1)).sum(1) / w.sum(1)
