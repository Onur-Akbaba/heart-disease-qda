# Kalp Hastalığı Sınıflandırma – Quadratic Discriminant Analysis (QDA)

Operasyonel Yapay Zeka dersi ödevi.

- **Veri seti:** [Kaggle – Heart Disease (oktayrdeki)](https://www.kaggle.com/datasets/oktayrdeki/heart-disease), `heart_disease.csv`, 10.000 satır, 20 özellik
- **Problem:** İkili sınıflandırma, `Heart Disease Status` (Yes = hasta / No = sağlıklı)
- **Algoritma:** Quadratic Discriminant Analysis (QDA)

## Neden QDA?

QDA, her sınıf için (hasta / sağlıklı) ayrı bir Gauss dağılımı öğrenir: ayrı ortalama vektörü ve ayrı kovaryans matrisi.
Yeni bir kişi geldiğinde Bayes kuralıyla hangi sınıfın dağılımına daha yakın olduğuna bakar.
Karar sınırı düz bir çizgi değil, **eğri (karesel)** bir yüzeydir.
Ağaç tabanlı, komşuluk tabanlı veya doğrusal yöntemlerden farklı olarak tamamen **olasılık modeline** dayanır.

## Veri setini incelerken bulunanlar

| Bulgu | Ne yapıldı |
|---|---|
| `Alcohol Consumption` sütunundaki **"None"** değerini pandas varsayılan olarak boş (NaN) sayıyor. Bu yüzden 2554 kişi yanlışlıkla eksik görünüyor. Oysa "None" = hiç alkol kullanmıyor demek. | `keep_default_na=False` ile okundu, sadece gerçekten boş hücreler eksik sayıldı. |
| Her sütunda 19–32 arası gerçek eksik değer var (toplam 500 hücre). | Sayısal sütunlarda medyan, kategorik sütunlarda en sık değer ile dolduruldu. |
| Low / Medium / High sütunlarının doğal bir sırası var. | One-hot yerine **sıralı kodlama** yapıldı (None < Low < Medium < High). |
| Yes/No ve Male/Female sütunları ikili. | 0/1 olarak kodlandı. |
| Veri dengesiz: 8000 sağlıklı / 2000 hasta (%80 / %20). | Stratified bölme yapıldı, `priors` parametresi arandı, en iyi ayar F1'e göre seçildi. |
| Hasta ve sağlıklı grupların özellik ortalamaları neredeyse aynı (örn. yaş 49.4 / 49.0, kolesterol 225.4 / 225.7). | Aşağıdaki "Sonuçların yorumu" bölümüne bakın. |

## Model parametreleri (`model_parametreleri` değişkeni)

Parametreler `parametre_izgarasi` değişkenindeki aday değerler arasından **5 katlı çapraz doğrulama** ile seçildi.
Arama, `GridSearchCV` ile yalnızca eğitim verisi üzerinde yapıldı ve seçim F1 Score'a göre yapıldı.

| Parametre | Seçilen değer | Açıklama |
|---|---|---|
| `priors` | `[0.5, 0.5]` | Sınıf önsel olasılıkları. `[0.8, 0.2]` verilince model herkese "sağlıklı" diyor. |
| `reg_param` | `0.9` | Kovaryans düzenlileştirme (0–1). Yüksek değer, modeli daha sade hâle getirir. |
| `store_covariance` | `True` | Öğrenilen kovaryans matrislerini saklar. |
| `tol` | `1e-4` | Rank kontrolü eşiği. |

## Sonuçlar (`metrikler` değişkeni, test seti = 2000 kişi)

| Metrik | QDA | Taban çizgisi (herkese "sağlıklı") |
|---|---|---|
| Accuracy | 0.5040 | 0.8000 |
| Precision | 0.1851 | 0.0000 |
| Recall | 0.4350 | 0.0000 |
| F1 Score | 0.2597 | 0.0000 |
| ROC AUC | 0.4731 | 0.5000 |

Pozitif sınıf = **Hasta**.

## Sonuçların yorumu

1. **Accuracy bu veri setinde yanıltıcı.** Hiçbir şey öğrenmeyen ve herkese "sağlıklı" diyen model bile %80 Accuracy alıyor ama tek bir hastayı yakalayamıyor (Recall = 0). QDA hastaların yaklaşık %43'ünü yakalıyor, bunun karşılığında Accuracy %50'ye düşüyor.
2. **Veri setinde öğrenilebilir bir ilişki yok gibi görünüyor.** QDA, Lojistik Regresyon, Random Forest ve Gradient Boosting ile denendi. Hepsinde çapraz doğrulamalı ROC AUC değeri yaklaşık **0.49** çıktı. 0.5 rastgele tahmin demek. Özellikler hastalıkla neredeyse hiç ilişkili değil, büyük olasılıkla sentetik (rastgele üretilmiş) bir veri seti.
3. Bu yüzden bu veri setinde hangi algoritma kullanılırsa kullanılsın sonuçlar iki uçtan birinde toplanır:
   - Accuracy yaklaşık %80, Recall yaklaşık 0
   - Accuracy yaklaşık %50, F1 yaklaşık 0.27

## Çalıştırma

```bash
pip install -r requirements.txt
python heart_disease_qda.py
```

## Klasör yapısı

```
heart-disease-qda/
├── heart_disease_qda.py   # Ana kod
├── requirements.txt
├── README.md
├── data/
│   └── heart_disease.csv  # Veri seti
└── sonuclar.json          # Kod çalışınca oluşan sonuçlar
```
