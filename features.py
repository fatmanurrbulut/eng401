import numpy as np

def user_features(H, snr_db):
    """H: (K,M) -> (K,F) kullanici-basina ozellik. Kullanici sirasindan bagimsiz (permutasyon-esdeger)."""
    K, M = H.shape
    H = H.astype(np.complex64)
    n = np.linalg.norm(H, axis=1)
    Hn = H / n[:, None]
    C = np.abs(Hn @ Hn.conj().T)
    np.fill_diagonal(C, 0)
    Cs = -np.sort(-C, axis=1)
    n2 = n ** 2 / M
    rank = np.argsort(np.argsort(-n2)) / (K - 1)
    # en guclu kullaniciyla korelasyon
    top = int(np.argmax(n2))
    c_top = C[:, top]
    # en guclu 4 kullanici icin ortalama korelasyon
    top4 = np.argsort(-n2)[:4]
    c_top4 = C[:, top4].mean(axis=1)
    # agirlikli ortalama korelasyon
    f = np.stack([n2, np.log(n2 + 1e-6), rank, Cs[:, 0], Cs[:, 1], Cs[:, 2], C.sum(1) / (K - 1),
                  c_top, c_top4, np.full(K, n2.max()), np.full(K, n2.mean()),
                  np.full(K, snr_db / 20.0)], axis=1)
    return f.astype(np.float32)
