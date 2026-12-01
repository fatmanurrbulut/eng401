# ENG401 – CENG ML kodu

Sıra: `python make_pool.py 9000 50 8` → `python train_ml.py --K 20 --S 4` → `python evaluate.py` → `python make_figs.py`
(EEE'nin pool.npz'si gelince make_pool.py atlanır; anahtarlar: H (N,Kmax,M), train_ids, val_ids, test_ids.)
Bağımlılıklar: numpy, scikit-learn, matplotlib. Seçim fonksiyonları: select(H, snr_db, S) benzeri imzalar (common.py, ml_selector.py).
Not: Sonuçlar geçici kanal havuzuyla alınmıştır; süreler tek koşum, paylaşımlı CPU.
