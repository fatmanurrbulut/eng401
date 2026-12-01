# ENG401 — Makine Öğrenmesi ile Kullanıcı Seçimi

ENG401 projesinin CENG tarafına ait bu depo, çok kullanıcılı MIMO sistemlerinde birlikte servis verilecek kullanıcıları seçmek için klasik algoritmaları ve makine öğrenmesi tabanlı yöntemleri karşılaştırır. Seçilen kullanıcıların toplam veri hızı, sıfır zorlamalı hüzmeleme (ZFBF) ve eşit güç dağıtımı (EPA) ile hesaplanır.

ML modeli, Greedy algoritmasının seçimlerini kullanıcı başına çıkarılan 12 özellik üzerinden öğrenen, iki gizli katmanlı (64, 64) bir MLP'dir. Eğitimde scikit-learn, modelin çalıştırılmasında NumPy kullanılır.

## Karşılaştırılan yöntemler

| Yöntem | Yaklaşım |
| --- | --- |
| Random | Kullanıcıları rastgele seçer. |
| SUS | Yarı ortogonal kullanıcı seçimi uygular. |
| Greedy | Her adımda toplam veri hızını en çok artıran kullanıcıyı ekler. |
| ExS | Tüm kullanıcı kombinasyonlarını tarar. |
| ML-top | Modelin en yüksek skor verdiği kullanıcıları seçer. |
| ML-hybrid | Model ile aday sayısını azaltır, ardından bu adaylar üzerinde ExS uygular. Varsayılan aday sayısı 8'dir. |

## Kurulum

Python 3 ortamında, proje klasöründe:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scikit-learn matplotlib
```

Windows'ta sanal ortamı etkinleştirmek için PowerShell'de `.venv\Scripts\Activate.ps1` kullanılır.

## Çalıştırma

Komutları depo kök dizininde, aşağıdaki sırayla çalıştırın.

### 1. Kanal havuzunu hazırlayın

```bash
python make_pool.py 9000 50 8
```

Bu komut, 9.000 kanal örneği, 50 aday kullanıcı ve 8 verici anteni içeren sentetik bir `pool.npz` üretir. Örnekler kanal kimliğine göre %70 eğitim, %15 doğrulama ve %15 test olarak ayrılır. Üretimde sabit rastgelelik tohumları kullanılır.

EEE ekibinden gelen kanal havuzunu kullanacaksanız dosyayı `pool.npz` adıyla kök dizine koyun ve üretim adımını atlayın. Dosya şu anahtarları içermelidir:

| Anahtar | İçerik |
| --- | --- |
| `H` | `(N, Kmax, M)` boyutlu karmaşık kanal matrisi: örnek, aday kullanıcı ve anten eksenleri. |
| `train_ids` | Eğitim örneklerinin kanal indeksleri. |
| `val_ids` | Doğrulama örneklerinin kanal indeksleri. |
| `test_ids` | Test örneklerinin kanal indeksleri. |

Mevcut değerlendirme senaryoları için `Kmax >= 50` olmalıdır. `pool.npz` depoda bulunmaz; üretilmesi veya dışarıdan sağlanması gerekir.

### 2. Modeli eğitin

```bash
python train_ml.py --data pool.npz --K 20 --S 4 --epochs 40 --out ml_model.npz
```

Model, 20 aday arasından 4 kullanıcı seçen Greedy algoritmasının etiketleriyle eğitilir. Varsayılan eğitim SNR değerleri −5, 0, 5, 10, 15 ve 20 dB'dir; `--snrs` ile değiştirilebilir.

Depoda hazır bir `ml_model.npz` vardır; bu modeli kullanmak için eğitim adımını atlayabilirsiniz. Yeniden eğitim mevcut model dosyasının üzerine yazar.

### 3. Yöntemleri değerlendirin

```bash
python evaluate.py
```

Değerlendirme, kök dizindeki `pool.npz` ve `ml_model.npz` dosyalarını okur. Seçilen kullanıcı sayısı `S = 4` olacak şekilde iki senaryo çalıştırır:

- **SNR karşılaştırması:** `K = 20`, SNR ∈ {−5, 0, 5, 10, 15, 20} dB; ilk 300 test örneğinde ExS dahil tüm yöntemler.
- **Kullanıcı sayısı karşılaştırması:** SNR = 10 dB, `K` ∈ {10, 20, 30, 40, 50}; ilk 100 test örneği. ExS yalnızca `K <= 30` için çalıştırılır.

Çıktı `results.json` dosyasına yazılır ve mevcut sonuçların üzerine kaydedilir. Kaydedilen ölçümler toplam veri hızı (`R`, bit/s/Hz), seçim süresi (`T`, ms), referansa göre yüzde hız farkı (`gap`), Greedy ile tam küme eşleşmesi (`acc_greedy`), kullanıcı örtüşmesi (`overlap_greedy`) ve seçilen kümenin `S` farklı kullanıcı içermesi (`valid`) oranlarıdır. Referans, mevcut olduğunda ExS, diğer durumlarda Greedy'dir.

ExS tüm kombinasyonları taradığı için değerlendirme, özellikle büyük kullanıcı sayılarında zaman ve bellek gerektirebilir.

### 4. Grafikleri oluşturun

```bash
python make_figs.py
```

`results.json` üzerinden toplam veri hızı–SNR, toplam veri hızı–kullanıcı sayısı ve seçim süresi–kullanıcı sayısı grafiklerini içeren `fig_results.png` üretilir. Depodaki hazır sonuçları görselleştirmek için diğer adımları çalıştırmadan bu komutu kullanabilirsiniz.

## Dosyalar

| Dosya | Görevi |
| --- | --- |
| [common.py](common.py) | Kanal üretimi, toplam veri hızı hesabı ve klasik seçim yöntemleri. |
| [features.py](features.py) | Kullanıcı başına özellik çıkarımı. |
| [ml_selector.py](ml_selector.py) | NumPy ile model skorları, ML-top ve ML-hybrid seçimi. |
| [make_pool.py](make_pool.py) | Sentetik kanal havuzu ve veri ayrımlarının oluşturulması. |
| [train_ml.py](train_ml.py) | Greedy etiketlerinin üretilmesi, model eğitimi ve ağırlıkların kaydedilmesi. |
| [evaluate.py](evaluate.py) | Test senaryoları ve ölçümlerin kaydedilmesi. |
| [make_figs.py](make_figs.py) | Sonuç grafiklerinin oluşturulması. |
| [ml_model.npz](ml_model.npz) | Hazır model ağırlıkları ve özellik normalizasyon değerleri. |
| [results.json](results.json) | Mevcut deney sonuçları. |

## Mevcut sonuçlar hakkında

Depodaki sonuçlar geçici sentetik kanal havuzuyla alınmıştır. Seçim süreleri, eğitim süresi hariç, tek kanal örneği (`batch = 1`) için aynı paylaşımlı CPU üzerinde tek koşumla ölçülmüştür. Farklı donanım, kanal havuzu veya yeniden eğitimle elde edilen sonuçlar değişebilir; mevcut değerler nihai EEE veri seti sonuçları olarak değerlendirilmemelidir.
