"""Classical user selection for single-cell downlink MU-MIMO with ZFBF + EPA.

Self-contained (NumPy only). Three selectors share one interface:

    selector(h, snr_db, S=4, **options) -> list[int]

    h        (K, M) channel matrix of one channel realization, one row per candidate
             user (M = 8 in the main system). Any complex dtype is accepted; the
             project stores complex64.
    snr_db   transmit SNR in dB, P_total = 10**(snr_db / 10), sigma^2 = 1.
    S        number of users to select (default 4, requires S <= min(K, M)).
    returns  S distinct zero-based user indices as a list of Python ints.

    greedy(h, snr_db, S=4)                 greedy (ZFBF-rate) selection
    sus(h, snr_db, S=4, alpha=SUS_ALPHA)   semi-orthogonal user selection
    exs(h, snr_db, S=4)                    exhaustive search over all C(K, S) groups
    select_users(method, h, snr_db, ...)   dispatcher: "greedy" | "sus" | "exs"
    sum_rate(h, selected, snr_db)          common ZFBF + EPA sum rate (bit/s/Hz)

Common objective (identical for every method):
    G = Hs Hs^H,  V = Hs^H G^-1,  ||v_j||^2 = [G^-1]_jj,  p = P_total / S (EPA)
    R = sum_j log2(1 + p / [G^-1]_jj)
which equals the column-normalized ZFBF sum rate when Hs has full row rank.

Numerical policy
    * Input is converted to complex128 internally; the input array is never modified.
      Gram matrices and their inverses are always computed in double precision.
    * A rank-deficient (singular, or numerically so: [G^-1]_jj * G_jj > 1e12) or
      non-finite candidate group is infeasible: it gets rate -inf and is never selected.
      A ValueError is raised only if no feasible choice is left.
    * Ties are broken deterministically: the first maximum wins (lowest user index for
      Greedy, lexicographically first combination for ExS).

Return order
    Greedy and SUS return the users in selection order, ExS returns the winning
    combination in ascending index order. The sum rate does not depend on the order,
    but per-user rates always follow the order of the returned list.

Timing note
    The first exs() call for a given (K, S) builds the combination table; call it once
    before timing. All selectors process one channel per call (batch size 1).
"""
from __future__ import annotations

import itertools
from functools import lru_cache
from math import comb

import numpy as np

__all__ = ["SUS_ALPHA", "greedy", "sus", "exs", "select_users", "sum_rate", "SELECTORS"]

# SUS correlation threshold. Alpha sweep (0.1 ... 1.0) on the 7,500 validation channels:
# 0.5 gives the best sum rate averaged over K = 10..50 and all six SNR values; it is
# also the value of the design document and of the dataset (results.csv).
SUS_ALPHA = 0.5
DEFAULT_S = 4
_EXS_CHUNK = 50_000          # combinations evaluated per batch (bounds memory, ~13 MB)
# A group is treated as rank-deficient when some user's channel lies (relative to its own
# norm) closer than ~1e-6 to the span of the other users, i.e. [G^-1]_jj * G_jj > 1e12.
# For i.i.d. Rayleigh channels this product is of order 1e1 .. 1e2 (largest value seen
# over all groups of the checked channels: 42), so real groups are never rejected.
_MAX_AMPLIFICATION = 1e12


# ----------------------------------------------------------------------------- helpers
def _prepare(h, S: int) -> np.ndarray:
    """Validate the input and return it as a (K, M) complex128 array (never a view
    that the selectors write to)."""
    h = np.asarray(h, dtype=np.complex128)
    if h.ndim != 2:
        raise ValueError(f"h must have shape (K, M), got {h.shape}")
    K, M = h.shape
    if not 1 <= S <= min(K, M):
        raise ValueError(f"need 1 <= S <= min(K, M); got S={S}, K={K}, M={M}")
    if not np.isfinite(h).all():
        raise ValueError("h contains NaN or Inf")
    return h


def _sum_rates(gram: np.ndarray, sets: np.ndarray, snr_db: float) -> np.ndarray:
    """ZFBF + EPA sum rate of many candidate groups at once.

    gram  (K, K) complex128 Gram matrix h h^H of all candidates.
    sets  (B, S) int array, each row is one candidate group.
    Returns (B,) float64; -inf for singular / numerically invalid groups.
    """
    S = sets.shape[1]
    G = gram[sets[:, :, None], sets[:, None, :]]           # (B, S, S) group Gram matrices
    try:
        Ginv = np.linalg.inv(G)
    except np.linalg.LinAlgError:                          # rare: isolate singular groups
        Ginv = np.full_like(G, np.nan)
        for i in range(len(G)):
            try:
                Ginv[i] = np.linalg.inv(G[i])
            except np.linalg.LinAlgError:
                pass
    d = np.diagonal(Ginv, axis1=1, axis2=2).real           # d_j = [G^-1]_jj, selection order
    bad = ~(np.isfinite(d).all(axis=1) & (d > 0).all(axis=1))
    with np.errstate(invalid="ignore"):                    # NaN rows are already flagged
        bad |= (d * np.diagonal(G, axis1=1, axis2=2).real > _MAX_AMPLIFICATION).any(axis=1)
    if bad.any():
        d = np.where(bad[:, None], 1.0, d)
    p = 10.0 ** (float(snr_db) / 10.0) / S                 # EPA, sigma^2 = 1
    rates = np.log2(1.0 + p / d).sum(axis=1)
    if bad.any():
        rates[bad] = -np.inf
    return rates


def sum_rate(h, selected, snr_db: float) -> float:
    """ZFBF + EPA sum rate (bit/s/Hz) of the users ``selected`` (zero-based indices)."""
    sel = np.asarray(selected, dtype=np.int64)
    if sel.ndim != 1 or sel.size == 0 or np.unique(sel).size != sel.size:
        raise ValueError(f"selected must be a 1-D array of distinct indices, got {selected!r}")
    h = _prepare(h, sel.size)
    if sel.min() < 0 or sel.max() >= h.shape[0]:
        raise ValueError(f"user index out of range [0, {h.shape[0]}): {sel.tolist()}")
    hs = h[sel]
    r = _sum_rates(hs @ hs.conj().T, np.arange(sel.size)[None, :], snr_db)[0]
    if not np.isfinite(r):
        raise ValueError("selected users have a singular channel matrix")
    return float(r)


# ----------------------------------------------------------------------------- Greedy
def greedy(h, snr_db: float, S: int = DEFAULT_S) -> list[int]:
    """Greedy selection: start from the empty set and repeatedly add the user that gives
    the highest ZFBF + EPA sum rate of the enlarged group (power re-split equally over
    the current group size). Runs until S users are selected, even if the rate drops."""
    h = _prepare(h, S)
    K = h.shape[0]
    gram = h @ h.conj().T
    sel: list[int] = []
    free = np.ones(K, dtype=bool)
    for t in range(S):
        cand = np.flatnonzero(free)
        sets = np.empty((cand.size, t + 1), dtype=np.int64)
        sets[:, :t] = sel
        sets[:, t] = cand
        rates = _sum_rates(gram, sets, snr_db)
        j = int(np.argmax(rates))
        if not np.isfinite(rates[j]):
            raise ValueError("no feasible user left: the remaining channels are linearly "
                             "dependent on the selected ones")
        k = int(cand[j])
        sel.append(k)
        free[k] = False
    return sel


# ----------------------------------------------------------------------------- SUS
def sus(h, snr_db: float | None = None, S: int = DEFAULT_S,
        alpha: float = SUS_ALPHA) -> list[int]:
    """Semi-orthogonal user selection (SUS).

    Residuals start as r_k = h_k. Repeat: take the eligible user with the largest
    residual norm, project its direction out of all residuals, then remove candidates
    whose channel correlation |h_k h_k*^H| / (|h_k| |h_k*|) with the new user is >= alpha.
    Fallback: if no eligible candidate is left, the correlation filter is relaxed for all
    remaining steps and the largest residual norm among all unselected users is used.
    ``snr_db`` is accepted only to keep the interface identical to the other selectors;
    SUS does not depend on it.
    """
    h = _prepare(h, S)
    K = h.shape[0]
    norms = np.linalg.norm(h, axis=1)
    if np.any(norms == 0):
        raise ValueError("h contains an all-zero channel vector")
    hn = h / norms[:, None]
    resid = h.copy()                       # residuals after projecting out chosen directions
    eligible = np.ones(K, dtype=bool)
    chosen = np.zeros(K, dtype=bool)
    sel: list[int] = []
    relaxed = False
    while len(sel) < S:
        if not eligible.any():             # fallback: relax the filter for all later steps
            eligible = ~chosen
            relaxed = True
        rn = np.linalg.norm(resid, axis=1)
        k = int(np.argmax(np.where(eligible, rn, -1.0)))
        if rn[k] <= 1e-12 * norms[k]:
            raise ValueError("degenerate residual: the remaining users lie in the span of "
                             "the selected ones")
        sel.append(k)
        chosen[k] = True
        eligible[k] = False
        q = resid[k] / rn[k]
        resid = resid - (resid @ q.conj())[:, None] * q[None, :]
        if not relaxed:
            eligible &= np.abs(hn @ hn[k].conj()) < alpha
    return sel


# ----------------------------------------------------------------------------- ExS
@lru_cache(maxsize=16)
def _combinations(K: int, S: int) -> np.ndarray:
    """All C(K, S) zero-based combinations in lexicographic order, shape (C, S), read-only."""
    n = comb(K, S)
    arr = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(K), S)),
                      dtype=np.int64, count=n * S).reshape(n, S)
    arr.setflags(write=False)
    return arr


def exs(h, snr_db: float, S: int = DEFAULT_S) -> list[int]:
    """Exhaustive search: evaluate the ZFBF + EPA sum rate of every one of the C(K, S)
    groups (in chunks, vectorized over groups) and return the best one (ascending order).
    C(K, 4) = 210 / 4,845 / 27,405 / 91,390 / 230,300 for K = 10 / 20 / 30 / 40 / 50."""
    h = _prepare(h, S)
    combos = _combinations(h.shape[0], S)
    gram = h @ h.conj().T
    best_rate, best = -np.inf, None
    for a in range(0, len(combos), _EXS_CHUNK):
        cb = combos[a:a + _EXS_CHUNK]
        rates = _sum_rates(gram, cb, snr_db)
        j = int(np.argmax(rates))
        if rates[j] > best_rate:           # strict '>' keeps the first maximum overall
            best_rate, best = rates[j], cb[j]
    if best is None:
        raise ValueError("no feasible group: all candidate groups are rank-deficient")
    return [int(k) for k in best]


# ----------------------------------------------------------------------------- dispatcher
SELECTORS = {"greedy": greedy, "sus": sus, "exs": exs}


def select_users(method: str, h, snr_db: float, S: int = DEFAULT_S, **options) -> list[int]:
    """Call a selector by name ("greedy", "sus" or "exs", case-insensitive).
    ``options`` are passed on (e.g. ``alpha=0.4`` for SUS)."""
    try:
        fn = SELECTORS[method.lower()]
    except KeyError:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(SELECTORS)}") from None
    return fn(h, snr_db, S, **options)


# ----------------------------------------------------------------------------- self-test
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    K, M, S, snr_db = 20, 8, 4, 10.0
    h = ((rng.standard_normal((K, M)) + 1j * rng.standard_normal((K, M))) / np.sqrt(2)
         ).astype(np.complex64)
    h_before = h.copy()

    def explicit_zfbf_rate(sel):
        """Textbook normalized ZFBF (V = Hs^H (Hs Hs^H)^-1, unit-norm columns), EPA."""
        hs = h[sel].astype(np.complex128)
        v = hs.conj().T @ np.linalg.inv(hs @ hs.conj().T)
        w = v / np.linalg.norm(v, axis=0)
        p = 10.0 ** (snr_db / 10.0) / S
        return float(np.sum(np.log2(1.0 + p * np.abs(np.diag(hs @ w)) ** 2)))

    rates = {}
    for name in ("greedy", "sus", "exs"):
        sel = select_users(name, h, snr_db)                  # defaults: S = 4
        assert isinstance(sel, list) and all(type(k) is int for k in sel), sel
        assert len(sel) == S and len(set(sel)) == S and all(0 <= k < K for k in sel), sel
        rates[name] = sum_rate(h, sel, snr_db)
        assert abs(rates[name] - explicit_zfbf_rate(sel)) < 1e-9
        print(f"{name:<7s} selected = {sel}   sum rate = {rates[name]:.4f} bit/s/Hz")
    assert rates["exs"] >= max(rates["greedy"], rates["sus"]) - 1e-9, "ExS must be optimal"
    assert h.dtype == np.complex64 and np.array_equal(h, h_before), "input was modified"
    print("self-test passed: 3 selectors return", S, "distinct zero-based indices each")
