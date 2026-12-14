# ENG401 — Fatmanur model eğitim teslimi

## Tamamlanan işler

Paket `ENG401_Codex.zip` içinden ayrı çalışma klasörüne açıldı. Bu rapor gerçek eğitim çalışmasını kaydeder; sonraki repository düzenlemesinde eğitim yeniden çalıştırılmadı. Dış paylaşım ve Drive indirmesi yapılmadı. Sıla'nın `quality` veya `timing` deneyleri çalıştırılmadı. `evaluate_final.py` yalnızca `Net` yükleyicisini kontrol amacıyla içe aktarıldı.

## Veri bütünlüğü ve protokol

Paketin 17 SHA-256 kaydı, `metadata.json` içindeki pool dosyası ve H matrisi SHA-256 değerleri doğrulandı. H: `(50000, 50, 8)`, complex64. Ayrık ve eksiksiz kanal ayrımı: eğitim 35.000, validation 7.500, test 7.500. Tüm `labels_K*.npy` dizileri `(50000, 6, K)`, uint8, ikili ve her seçimde tam dört pozitif etiket içeriyor.

K sırası `[10,20,30,40,50]`, SNR sırası `[-5,0,5,10,15,20]` olarak metadata ve kodlarda eşleşiyor. EEE etiketlerine dokunulmadı; alternatif etiket üretilmedi. Test verileri yalnızca paket bütünlüğü kontrolüne dahil edildi; eğitim, validation, yükleyici karşılaştırması veya model seçiminde kullanılmadı. Normalizasyon yalnız eğitim özelliklerinden hesaplandı. Modeller validation sonuçlarına göre yeniden ayarlanmadı.

## Ortam ve kaynak kullanımı

Apple M1, ARM64, 8 mantıksal CPU, 16 GiB RAM; başlangıçta yaklaşık 29 GiB boş disk. Python ve bağımlılıkların tam sürümleri `environment.txt` içinde. `.venv` ortamı `pip install -r requirements.txt` ile kuruldu. Eğitim süreçleri `caffeinate -i -s` altında çalıştı.

Asıl eğitim sürecinin tepe RSS ölçümü: **3.530 GiB** (3790520320 bayt, macOS `resource.getrusage(RUSAGE_SELF).ru_maxrss`). Bu değer süreç belleğidir; sistem toplamı veya swap miktarı değildir. Bellek hatası olmadı; bellek optimizasyonu veya 10.000 kanallık geri dönüş kullanılmadı.

## Kısa deneme — nihai model değildir

Verilen komutla 1.000 kanal, 900.000 kullanıcı örneği, 8 epoch ve 100 validation kanalı kullanıldı. Gerçek son loss: **0.147974709** (dört ondalıkla 0.1480). Önceki 0.1480 değerine zorlamak için müdahale edilmedi. Deneme çıktıları repository dışındaki yerel paket kopyasında korunur; bu repository içindeki evidence yalnız nihai eğitim kanıtlarını içerir.

## Asıl MLP eğitimi

```bash
python train_all.py --pool pool.npz --ntrain 35000 --epochs 40 --labels_dir labels --out delivery/ml_model_all.npz
```

35.000 kanalın tamamı, **31.500.000** kullanıcı örneği ve 12 özellik kullanıldı. Mimari 12→64→64→1, ReLU gizli aktivasyonu, Adam, batch size 512, random_state 0. Orijinal optimizasyon, örnek sırası ve yakınsama ayarları korundu. Kaynak koda yalnız verbose epoch çıktısı, hassas eğitim süresi ve validation CSV kayıtları eklendi; eğitim anındaki özgün kaynak ve kayıt farkı repository dışındaki yerel paket kopyasında korunur. `run_training.py` gerçek estimator nesnesinden loss eğrisini, parametreleri ve kaynak ölçümlerini aldı.

- Gerçek epoch sayısı: **16** (üst sınır 40).
- Son eğitim loss: **0.147999291**.
- Gerçek fit süresi (özellik normalizasyonu dahil, validation hariç): **521.166 saniye / 8.686 dakika**.
- Script süresi (veri hazırlama, fit, model kaydı ve validation dahil; loss grafiği üretimi hariç): **539.828 saniye**.
- Başlangıç UTC: `2026-12-14T15:02:30.076434+00:00`; bitiş UTC: `2026-12-14T15:11:29.880430+00:00`.

Orijinal tol=0.0001 ve n_iter_no_change=10 yakınsama ölçütü nedeniyle 40 epoch üst sınırından önce tamamlandı. Gerçek `clf.loss_curve_` değerleri epoch bazında `loss_curve.csv` ve `loss_curve.png` dosyalarına kaydedildi. Loss eğitim verisine aittir; validation loss grafiği değildir.

## Lojistik regresyon

```bash
python train_logreg.py --pool pool.npz --labels_dir labels --ntrain 5000 --out delivery/logreg_model.npz
```

Eğitim sırasında hazır lojistik regresyon scripti değiştirilmeden çalıştırıldı. Repository düzenlemesinde yalnız çıktı yolu ve çıktı klasörü oluşturma desteği eklendi. 5.000 kanal, **4,500,000** kullanıcı örneği ve aynı EEE etiketleri kullanıldı. `max_iter=300`, gerçek iterasyon sayısı `[14]`. Veri hazırlama, fit ve kayıt dahil script süresi **6.090 saniye**. Fit süresinin script tarafından saniyeye yuvarlanmış kaydı `logreg_log.txt` içinde. Model seçimi veya test performansı iddiası yoktur.

## Validation sonuçları

Asıl scriptin varsayılanı olan **ilk 150 validation kanalı** üzerinde 15 koşul. Toplam validation havuzu 7.500 kanaldır; tablodaki sonuçlar tamamını kapsamaz. Hız değerleri bit/s/Hz. Fark tanımı `100 × (Greedy − yöntem) / Greedy`; negatif değer yöntemin Greedy'den yüksek ortalama sum rate verdiğini gösterir. Referans bu koddaki Greedy'dir; ExS optimumuna göre gap değildir. Oranlar kanal bazında hesaplanır.

| K | SNR (dB) | Greedy | SUS | ML-top | ML-hybrid | Top fark (%) | Hybrid fark (%) | Hybrid ≥ Greedy (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | -5 | 2.77 | 2.73 | 2.61 | 2.79 | 5.49 | -0.90 | 98.00 |
| 10 | 10 | 17.30 | 17.21 | 16.86 | 17.37 | 2.53 | -0.42 | 98.67 |
| 10 | 20 | 30.31 | 30.22 | 29.86 | 30.39 | 1.50 | -0.25 | 98.67 |
| 20 | -5 | 3.15 | 3.12 | 2.94 | 3.16 | 6.72 | -0.38 | 87.33 |
| 20 | 10 | 18.26 | 18.20 | 17.70 | 18.29 | 3.05 | -0.19 | 90.00 |
| 20 | 20 | 31.31 | 31.25 | 30.76 | 31.35 | 1.77 | -0.12 | 90.00 |
| 30 | -5 | 3.36 | 3.31 | 3.19 | 3.37 | 5.03 | -0.57 | 87.33 |
| 30 | 10 | 18.73 | 18.63 | 18.35 | 18.78 | 2.03 | -0.27 | 88.00 |
| 30 | 20 | 31.81 | 31.71 | 31.41 | 31.86 | 1.25 | -0.17 | 88.00 |
| 40 | -5 | 3.49 | 3.45 | 3.28 | 3.50 | 6.14 | -0.31 | 86.67 |
| 40 | 10 | 19.02 | 18.94 | 18.50 | 19.06 | 2.73 | -0.17 | 86.00 |
| 40 | 20 | 32.11 | 32.03 | 31.57 | 32.15 | 1.70 | -0.11 | 86.00 |
| 50 | -5 | 3.60 | 3.55 | 3.36 | 3.60 | 6.80 | -0.07 | 78.67 |
| 50 | 10 | 19.26 | 19.17 | 18.69 | 19.27 | 2.93 | -0.06 | 82.00 |
| 50 | 20 | 32.35 | 32.27 | 31.77 | 32.37 | 1.80 | -0.06 | 83.33 |

Tam hassasiyetli sayılar `validation_results.csv`, terminaldeki 15 satırlık tablo `validation_results.txt` ve `training_log.txt` içinde. Bu tablo MLP validation karşılaştırmasıdır; lojistik regresyon için quality deneyi çalıştırılmadı.

## Model ve arşiv doğrulaması

Her iki model `MLSelector` ve `evaluate_final.Net` ile yüklendi. MLP ağırlıkları `(12,64)`, `(64,64)`, `(64,1)`; bias boyutları `(64,)`, `(64,)`, `(1,)`. MLP 5057 parametre içeriyor. LogReg tek katmanlı, `(12,1)` ağırlık ve `(1,)` bias, toplam 13 parametre. `nlayers=1`, `W0=coef_.T.astype(float32)`, `b0=intercept_.astype(float32)` gerçek sklearn katsayılarıyla birebir doğrulandı.

Tüm kayıtlı değerler sonlu; `mu` ve `sd` boyutu 12; her `sd` pozitif. Her model için 150 validation kanalı × 5 K × 6 SNR = **4.500 skor karşılaştırması** ve dört yükleyici/seçim yolu üzerinden **18.000 geçerli dört kullanıcı seçimi** kontrol edildi. İki yükleyicinin en büyük mutlak skor farkı MLP için 0.0, LogReg için 0.0. Top ve hybrid seçim kümeleri yükleyiciler arasında eşleşti.

Eğitim teslimi sırasında oluşturulan `ENG401_Fatmanur_Models.zip`, repository dışındaki yerel paket kopyasında korunur ve iki dosya içerir, klasör yok:

- `ml_model_all.npz`
- `logreg_model.npz`

ZIP CRC kontrolü ve arşivdeki dosyaların delivery içindeki asıllarıyla bayt karşılaştırması geçti. Girdi kontrolleri `input_validation.json`, model kontrolleri `model_verification.json` içinde.

## Teslim yolları ve kapsam

- Git teslimi: `delivery/` altındaki iki nihai model. ZIP arşivi repository dışındaki yerel paket kopyasında korunur.
- Modeller: `delivery/ml_model_all.npz`, `delivery/logreg_model.npz`
- Kanıtlar: `evidence/`
- Dosya özetleri: `evidence/checksums.sha256` (çalışma klasöründen `shasum -a 256 -c evidence/checksums.sha256` ile kontrol edilir).

İstenen eğitim ve teslim görevlerinde eksik yok. Nihai test kalitesi ve ortak bilgisayarda süre ölçümleri bu görevin dışında ve talimat gereği çalıştırılmadı. Kısa denemede font cache dizininin yazılamamasına ilişkin uyarı alındı; grafik üretimi başarılıydı. Sonraki çalıştırmalarda cache yolu evidence içine alındı. Girdilerin özgün `SHA256SUMS.txt` dosyası ve kaynak kopyaları repository dışındaki paket klasöründe korunur. `input_checksums.txt` ve `input_validation.json` tarihsel girdi kontrol kayıtlarıdır; repository dosyalarını doğrulamak için `checksums.sha256` kullanılır.

## Slayt 12 — kısa açıklama

EEE tarafından sağlanan etiketlerle, test verisini kullanmadan 35.000 kanal üzerinde 12 özellikli, 64–64 gizli katmanlı MLP eğittik. Eğitim 16 epoch ve 8.69 dakikada tamamlandı; son eğitim kaybı 0.147999. 5.000 kanallık lojistik regresyon modelini de temel karşılaştırma olarak hazırladık. Sonuçlar 150 ayrı validation kanalı üzerinde doğrulandı; nihai test kalitesi ve ortak bilgisayardaki süre deneyleri Sıla’nın aşamasında yapılacak.

## Repository düzenlemesi ve tekrar kullanım

Orijinal repository dosyaları korunmuştur; yalnız `.gitignore` kapsam kuralları genişletilmiştir. Yerel girdi paketi içerik kaybı olmadan repository dışına taşınmıştır; bütünlük kaydı `relocation_verification.json` içindedir. Bu işlemde hiçbir eğitim verisi veya model silinmedi.

Eğitim scriptleri ortak `common.py`, `features.py` ve `ml_selector.py` dosyalarını repository kökünden kullanır. Veri dosyaları `--pool` ve `--labels_dir` ile açıkça sağlanır; taşınan klasöre sabit yol veya gizli bağımlılık yoktur. `run_training.py` çıktı/kanıt dizinlerini oluşturur, denemeleri ayrı `smoke/` dizinine yönlendirir ve kayıtlı komutlardan kişisel yolları çıkarır. MLP için EEE etiket yolu artık zorunludur; alternatif etiket üretme yolu kaldırılmıştır. Bu değişiklikler eğitilmiş model baytlarını veya eğitimde kullanılan mimari, özellik ve optimizasyon ayarlarını değiştirmez.

`python run_training.py --verify-only` veri seti gerektirmeden modellerin biçimini ve sonlu değerlerini, pozitif sd değerlerini, NumPy forward hesabını ve geçerli kullanıcı seçimlerini kontrol eder. Denetimde sabit tohumla oluşturulan tek sentetik kanal yalnız inference kontrolü içindir; eğitim, etiket üretimi veya kalite deneyi yapılmaz. Tekrar doğrulama sonucu `repository_model_verification.json` içindedir. Gerçek LogReg katsayıları `logreg_export_reference.json` içinde metin olarak tutulur; üçüncü bir model dosyası değildir. Kurulum ve kullanım ayrıntıları `README.md` içindedir.

Paylaşım için log ve ortam bilgilerindeki kişisel mutlak yollar göreli yollarla değiştirildi; tarihsel ölçümler korunmuştur. Güncel checksum manifesti yalnız repository içinde teslim edilen nihai dosyaları kapsar; veri setlerini, dışarıdaki paketi veya kendisini kapsamaz.
