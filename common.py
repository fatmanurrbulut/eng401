"""Ortak fonksiyonlar: kanal uretimi, ZFBF+EPA sum rate, Greedy, SUS, ExS, rastgele secim.
Kullanici indeksleri 0-tabanli. sigma^2 = 1, Ptotal = 10^(SNRdB/10)."""
import itertools
import numpy as np


def gen_channels(N, K, M, seed=0):
    rng = np.random.default_rng(seed)
    H = (rng.standard_normal((N, K, M)) + 1j * rng.standard_normal((N, K, M))) / np.sqrt(2)
    return H.astype(np.complex64)


def sum_rate(H, sel, snr_db):
    """ZFBF + EPA sum rate. H: (K,M), sel: S indeks. Teorik SINR_k = (P/S) / [(Hs Hs^H)^-1]_kk."""
    sel = np.asarray(sel)
    Hs = H[sel].astype(np.complex128)
    S = len(sel)
    G = Hs @ Hs.conj().T
    try:
        d = np.real(np.diag(np.linalg.inv(G)))
    except np.linalg.LinAlgError:
        return 0.0
    p = 10 ** (snr_db / 10) / S
    return float(np.sum(np.log2(1 + p / d)))


def sum_rate_batch(Hsel, snr_db):
    """Hsel: (B,S,M) -> (B,) sum rate. ExS ve Greedy icin vektorlu."""
    S = Hsel.shape[1]
    G = Hsel @ np.conj(np.swapaxes(Hsel, 1, 2))
    Ginv = np.linalg.inv(G)
    d = np.real(np.diagonal(Ginv, axis1=1, axis2=2))
    p = 10 ** (snr_db / 10) / S
    return np.sum(np.log2(1 + p / d), axis=1)


def greedy(H, S, snr_db):
    K = H.shape[0]
    H = H.astype(np.complex128)
    sel = []
    for _ in range(S):
        cand = [k for k in range(K) if k not in sel]
        idx = np.array([sel + [k] for k in cand])
        r = sum_rate_batch(H[idx], snr_db)
        sel.append(cand[int(np.argmax(r))])
    return sel


def sus(H, S, snr_db=None, alpha=0.5):
    """Semi-orthogonal user selection (vektorlu Gram-Schmidt).
    Adim: kalan adaylar arasinda ortogonal bilesen normu en buyuk olani sec, ona korelasyonu
    >= alpha olan adaylari ele. Aday bitip S dolmazsa (tamamlayici kural): elenenler dahil
    kalan tum kullanicilardan ortogonal bilesen normu en buyuk olan eklenir."""
    K, M = H.shape
    H = H.astype(np.complex128)
    nrm = np.linalg.norm(H, axis=1)
    Hn = H / nrm[:, None]
    R = H.copy()
    avail = np.ones(K, bool)
    chosen = np.zeros(K, bool)
    sel = []
    relaxed = False
    while len(sel) < S:
        if not avail.any():
            avail = ~chosen
            relaxed = True
        norms = np.where(avail, np.linalg.norm(R, axis=1), -1.0)
        k = int(np.argmax(norms))
        sel.append(k)
        chosen[k] = True
        avail[k] = False
        q = R[k] / np.linalg.norm(R[k])
        R = R - (R @ q.conj())[:, None] * q[None, :]
        if not relaxed:
            c = np.abs(Hn @ Hn[k].conj())
            avail &= c < alpha
    return sel


def exs(H, S, snr_db, combos=None):
    K = H.shape[0]
    if combos is None:
        combos = np.array(list(itertools.combinations(range(K), S)))
    r = sum_rate_batch(H.astype(np.complex128)[combos], snr_db)
    j = int(np.argmax(r))
    return list(combos[j])


def random_sel(H, S, rng):
    return list(rng.choice(H.shape[0], S, replace=False))
