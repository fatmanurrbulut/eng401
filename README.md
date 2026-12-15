# ENG401 — Makine Öğrenmesi ile Kullanıcı Seçimi

ENG401 projesinin CENG tarafına ait bu depo, tek hücreli MU-MIMO downlink'te (M=8 anten, K=10…50 aday, S=4 seçilen) toplam veri hızını (sum rate) en yükseğe çıkaran kullanıcı gruplarını seçmek için klasik algoritmaları ve öğrenme tabanlı yöntemleri karşılaştırır. Veri hızı ZFBF ve eşit güç dağıtımı (EPA) ile hesaplanır. Kanallar i.i.d. Rayleigh'dir ve EEE ekibi tarafından üretilmiştir.

## Güncel akış (EEE verisi ile)

| Adım | Komut | Çıktı |
| --- | --- | --- |
| 1. Veri | EEE'den `pool.npz`, `results.csv`, `metadata.json`, `labels_K*.npy` alınır ve depo köküne koyulur (Git'e eklenmez). | — |
| 2. MLP | `python train_all.py --pool pool.npz --ntrain 35000 --epochs 40 --labels_dir labels --out delivery/ml_model_all.npz` | `delivery/ml_model_all.npz`, `evidence/` |
| 3. Lojistik regresyon | `python train_logreg.py --pool pool.npz --labels_dir labels --ntrain 5000 --out delivery/logreg_model.npz` | `delivery/logreg_model.npz` |
| 4. Kalite değerlendirmesi | `python evaluate_final.py quality --model delivery/ml_model_all.npz --logreg delivery/logreg_model.npz --out results/quality` | sum rate, gap, overlap, accuracy, validity, grafikler |
| 5. Süre ölçümü (ortak bilgisayar) | `python evaluate_final.py timing --model delivery/ml_model_all.npz --logreg delivery/logreg_model.npz --nch 100 --repeats 5 --exs_max_k 50 --out results/timing` | ortalama/medyan süre, speedup, ML bileşen süreleri |

Kurulum: `python -m pip install -r requirements.txt`. Kayıtlı modelleri eğitmeden doğrulamak için: `python run_training.py --verify-only`.

## Karşılaştırılan yöntemler

| Yöntem | Yaklaşım |
| --- | --- |
| Random | Kullanıcıları rastgele seçer. |
| SUS | Yarı ortogonal kullanıcı seçimi (α=0.5, tamamlayıcı kuralla). |
| Greedy | Her adımda toplam veri hızını en çok artıran kullanıcıyı ekler. |
| ExS | Tüm kombinasyonları tarar (yalnızca 300 kanallık ExS alt kümesinde). |
| ML-top | MLP'nin en yüksek skor verdiği 4 kullanıcıyı seçer. |
| ML-hybrid | MLP ile 8 aday seçer, bu adaylar içinde (C(8,4)=70 grup) ExS uygular. |
| LogReg-top / LogReg-hybrid | Aynı özellik ve etiketlerle eğitilmiş lojistik regresyon taban çizgisi (13 parametre), aynı iki seçim kuralı. |

MLP: 12 özellik → 64 → 64 → 1 (5.057 parametre), etiket EEE'nin Greedy çok-sıcak etiketleri, kayıp binary cross-entropy. Tek model tüm K (10…50) ve tüm SNR (−5…20 dB) için kullanılır.

## Sonuçlar (7.500 test kanalı, 225.000 koşul)

Aşağıdaki sayılar nihai modellerin eğitimde görmediği test kanallarındandır. **Süre sonuçları henüz yoktur**; ortak bilgisayardaki ölçümden sonra eklenecektir.

K=20, SNR=10 dB, ExS alt kümesi (300 kanal):

| Yöntem | Sum rate (bit/s/Hz) | Gap vs ExS (%) |
| --- | --- | --- |
| ExS | 18.42 | 0.00 |
| LogReg-hybrid | 18.39 | 0.18 |
| ML-hybrid | 18.38 | 0.26 |
| Greedy | 18.35 | 0.38 |
| SUS | 18.25 | 0.92 |
| ML-top | 17.80 | 3.36 |
| LogReg-top | 17.80 | 3.36 |
| Random | 14.54 | 21.09 |

Tüm 225.000 koşulda ML-hybrid, Greedy'den ortalama 0,034 bit/s/Hz (yaklaşık %0,2) yüksektir; fark K arttıkça azalır (K=10'da 0,064, K=50'de 0,021). Hybrid yöntemde MLP ile lojistik regresyon arasındaki fark ihmal edilebilir (ortalama 0,002 bit/s/Hz); MLP'nin belirgin üstünlüğü yalnızca doğrudan seçimde (ML-top, ortalama 0,036 bit/s/Hz) ve seçim doğruluğundadır. Ayrıntılar `results/quality/` içindeki `summary_sumrate.csv`, `metrics_ml.csv` ve grafiklerdedir.

## Dosyalar

| Dosya / klasör | Görevi |
| --- | --- |
| `common.py` | Kanal üretimi, ZFBF+EPA sum rate, Greedy, SUS, ExS, Random. |
| `features.py` | Kullanıcı başına 12 özellik. |
| `ml_selector.py` | NumPy ile MLP skorları, ML-top ve ML-hybrid seçimi. |
| `train_all.py`, `train_logreg.py`, `run_training.py` | Eğitim ve kanıt kaydı. |
| `evaluate_final.py` | Kalite metrikleri ve süre ölçümü (`quality` / `timing`). |
| `ext_methods.py` | EEE kodunu aynı süre oturumunda ölçmek için bağlantı noktası. |
| `delivery/` | Nihai MLP ve lojistik regresyon ağırlıkları. |
| `evidence/` | Eğitim günlükleri, kayıp eğrisi, validation, sağlama toplamları. |
| `results/quality/` | Test kanallarındaki nihai kalite sonuçları ve grafikler. |

### Eski prototip dosyaları (kullanılmaz)
`evaluate.py`, `make_pool.py`, `make_figs.py`, `train_ml.py`, `ml_model.npz`, `results.json` ilk prototipe aittir. Geçici sentetik kanal havuzu ve tek K=20 modeliyle alınmıştır; nihai sonuç değildir.
