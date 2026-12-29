"""
Kalp Hastalığı Sınıflandırma – Quadratic Discriminant Analysis (QDA)
====================================================================
Operasyonel Yapay Zeka dersi ödevi

Veri seti : https://www.kaggle.com/datasets/oktayrdeki/heart-disease
            heart_disease.csv  ->  10.000 satır, 20 özellik + 1 hedef
Hedef     : "Heart Disease Status"  (Yes = hasta, No = sağlıklı)
Algoritma : Quadratic Discriminant Analysis (Karesel Diskriminant Analizi)

QDA nedir?
    QDA, her sınıf (hasta / sağlıklı) için verinin çok değişkenli normal
    (Gauss) dağılımdan geldiğini varsayar ve HER SINIF İÇİN AYRI bir
    ortalama vektörü ve AYRI bir kovaryans matrisi öğrenir. Yeni bir kişi
    geldiğinde Bayes kuralıyla "bu kişi hangi sınıfın dağılımından gelmiş
    olmaya daha yakın?" diye bakar. Karar sınırı düz bir çizgi değil,
    eğri (karesel / quadratic) bir yüzeydir.

Kullanım:
    1) heart_disease.csv dosyasını "data/" klasörüne koyun.
    2) pip install -r requirements.txt
    3) python heart_disease_qda.py
"""

import json
import sys
import warnings
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

# QDA, kovaryans matrisi neredeyse tekil olduğunda uyarı verebilir;
# reg_param bunu çözdüğü için ekranı kirletmesin diye susturuyoruz.
warnings.filterwarnings("ignore", category=UserWarning)

# --------------------------------------------------------------------------
# 1) AYARLAR
# --------------------------------------------------------------------------
VERI_YOLU = Path(__file__).parent / "data" / "heart_disease.csv"
HEDEF_SUTUN = "Heart Disease Status"
POZITIF_ETIKET = "Yes"          # "Hasta" anlamına gelen değer
TEST_ORANI = 0.20               # Verinin %20'si test için ayrılır
RASTGELE_TOHUM = 42             # Her çalıştırmada aynı sonuç için

# --------------------------------------------------------------------------
# 2) SÜTUN GRUPLARI  (veri setine bakılarak belirlendi)
# --------------------------------------------------------------------------
SAYISAL_SUTUNLAR = [
    "Age", "Blood Pressure", "Cholesterol Level", "BMI", "Sleep Hours",
    "Triglyceride Level", "Fasting Blood Sugar", "CRP Level",
    "Homocysteine Level",
]

# İki değerli (ikili) sütunlar -> 0 / 1
IKILI_SUTUNLAR = {
    "Gender": ["Female", "Male"],                 # Female=0, Male=1
    "Smoking": ["No", "Yes"],                     # No=0, Yes=1
    "Family Heart Disease": ["No", "Yes"],
    "Diabetes": ["No", "Yes"],
    "High Blood Pressure": ["No", "Yes"],
    "Low HDL Cholesterol": ["No", "Yes"],
    "High LDL Cholesterol": ["No", "Yes"],
}

# Sıralı (ordinal) sütunlar: Low < Medium < High şeklinde bir sırası var.
# Bu yüzden one-hot yerine 0,1,2 gibi sıralı sayılarla kodluyoruz.
SIRALI_SUTUNLAR = {
    "Exercise Habits":     ["Low", "Medium", "High"],
    "Stress Level":        ["Low", "Medium", "High"],
    "Sugar Consumption":   ["Low", "Medium", "High"],
    # DİKKAT: Bu sütunda "None" = "hiç alkol kullanmıyor" demek.
    # Eksik veri DEĞİL! (bkz. veriyi_yukle fonksiyonu)
    "Alcohol Consumption": ["None", "Low", "Medium", "High"],
}

# --------------------------------------------------------------------------
# 3) PARAMETRE ARAMA IZGARASI
#    QDA'nın en iyi parametrelerini 5 katlı çapraz doğrulama ile seçiyoruz.
# --------------------------------------------------------------------------
parametre_izgarasi = {
    # Sınıfların önsel (prior) olasılıkları: [sağlıklı, hasta]
    # Veri %80 sağlıklı / %20 hasta. [0.8, 0.2] verilirse model herkese
    # "sağlıklı" der. Prior'ı hasta lehine kaydırdıkça model hastaları
    # yakalamaya başlar.
    "qda__priors": [[0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.5, 0.5]],

    # Kovaryans düzenlileştirme (0-1 arası). Büyüdükçe her sınıfın
    # kovaryans matrisi birim matrise yaklaşır (model sadeleşir).
    "qda__reg_param": [0.0, 0.1, 0.3, 0.5, 0.7, 0.9],
}

# Hasta sınıfını da önemsediğimiz için en iyi ayarı F1'e göre seçiyoruz.
# (Accuracy'ye göre seçseydik "herkese sağlıklı de" ayarı kazanırdı.)
SECIM_METRIGI = "f1"


def veriyi_yukle(yol: Path) -> pd.DataFrame:
    """
    CSV'yi okur.

    ÖNEMLİ: pandas varsayılan olarak "None" yazısını boş (NaN) sayar.
    Bu veri setinde Alcohol Consumption sütunundaki "None" aslında
    "hiç içmiyor" anlamına geliyor (2554 kişi!). Bu yüzden sadece gerçekten
    boş olan hücreleri eksik sayıyoruz.
    """
    if not yol.exists():
        sys.exit(f"[HATA] Veri dosyası bulunamadı: {yol}\n"
                 "heart_disease.csv dosyasını 'data/' klasörüne koyun.")
    df = pd.read_csv(yol, keep_default_na=False, na_values=[""])
    print(f"Veri yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun")
    return df


def on_isleme_hazirla() -> ColumnTransformer:
    """Her sütun grubuna uygun ön işleme adımlarını tanımlar."""

    # Sayısal: eksik -> medyan, sonra standartlaştırma (ort=0, std=1)
    sayisal_islem = Pipeline([
        ("eksik_doldur", SimpleImputer(strategy="median")),
        ("olcekle", StandardScaler()),
    ])

    # Kategorik (ikili + sıralı): eksik -> en sık değer,
    # sonra belirlediğimiz sıraya göre sayıya çevir, sonra ölçekle.
    kategorik_sutunlar = list(IKILI_SUTUNLAR) + list(SIRALI_SUTUNLAR)
    kategori_siralari = list(IKILI_SUTUNLAR.values()) + list(SIRALI_SUTUNLAR.values())

    kategorik_islem = Pipeline([
        ("eksik_doldur", SimpleImputer(strategy="most_frequent")),
        ("sirali_kodla", OrdinalEncoder(categories=kategori_siralari)),
        ("olcekle", StandardScaler()),
    ])

    return ColumnTransformer([
        ("sayisal", sayisal_islem, SAYISAL_SUTUNLAR),
        ("kategorik", kategorik_islem, kategorik_sutunlar),
    ])


def metrikleri_hesapla(y_gercek, y_tahmin) -> dict:
    """Hocanın istediği 4 metriği hesaplar (pozitif sınıf = Hasta)."""
    return {
        "Accuracy":  accuracy_score(y_gercek, y_tahmin),
        "Precision": precision_score(y_gercek, y_tahmin, zero_division=0),
        "Recall":    recall_score(y_gercek, y_tahmin, zero_division=0),
        "F1 Score":  f1_score(y_gercek, y_tahmin, zero_division=0),
    }


def main():
    # ---------------- Veri ----------------
    df = veriyi_yukle(VERI_YOLU)

    eksikler = df.isna().sum()
    print(f"\nToplam eksik hücre: {eksikler.sum()} "
          f"(sütun başına en fazla {eksikler.max()})")

    X = df.drop(columns=[HEDEF_SUTUN])
    y = (df[HEDEF_SUTUN] == POZITIF_ETIKET).astype(int)   # Yes=1, No=0

    print("\nSınıf dağılımı:")
    print(f"   Sağlıklı (0): {(y == 0).sum()}  |  Hasta (1): {(y == 1).sum()}")

    # ---------------- Eğitim / Test ayrımı ----------------
    # stratify=y -> eğitim ve testte sınıf oranı aynı kalır (%80/%20)
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        X, y, test_size=TEST_ORANI, random_state=RASTGELE_TOHUM, stratify=y
    )

    # ---------------- Model + parametre araması ----------------
    pipeline = Pipeline([
        ("on_isleme", on_isleme_hazirla()),
        ("qda", QuadraticDiscriminantAnalysis(store_covariance=True)),
    ])

    arama = GridSearchCV(
        pipeline,
        param_grid=parametre_izgarasi,
        scoring=SECIM_METRIGI,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RASTGELE_TOHUM),
        n_jobs=-1,
    )

    print("\nQDA eğitiliyor (5 katlı çapraz doğrulama ile parametre araması)...")
    arama.fit(X_egitim, y_egitim)   # Sadece EĞİTİM verisi kullanılır

    # ---------------- MODEL PARAMETRELERİ (bir değişkende) ----------------
    model_parametreleri = {
        "priors": arama.best_params_["qda__priors"],
        "reg_param": arama.best_params_["qda__reg_param"],
        "store_covariance": True,
        "tol": 1e-4,
    }
    model = arama.best_estimator_

    # ---------------- Test seti üzerinde değerlendirme ----------------
    y_tahmin = model.predict(X_test)
    y_olasilik = model.predict_proba(X_test)[:, 1]

    # ---------------- METRİKLER (bir değişkende) ----------------
    metrikler = metrikleri_hesapla(y_test, y_tahmin)
    roc_auc = roc_auc_score(y_test, y_olasilik)

    # Karşılaştırma için taban çizgisi: herkese "sağlıklı" diyen model
    taban_model = DummyClassifier(strategy="most_frequent").fit(X_egitim, y_egitim)
    taban_metrikler = metrikleri_hesapla(y_test, taban_model.predict(X_test))

    # ---------------- Raporlama ----------------
    print("\n" + "=" * 58)
    print("ALGORİTMA : Quadratic Discriminant Analysis (QDA)")
    print(f"Çapraz doğrulama en iyi {SECIM_METRIGI.upper()}: {arama.best_score_:.4f}")
    print("SEÇİLEN PARAMETRELER:")
    for ad, deger in model_parametreleri.items():
        print(f"   {ad:<17}: {deger}")
    print("-" * 58)
    print(f"{'METRİK':<11}{'QDA':>12}{'Taban (hep sağlıklı)':>25}")
    for ad in metrikler:
        print(f"{ad:<11}{metrikler[ad]:>12.4f}{taban_metrikler[ad]:>25.4f}")
    print(f"{'ROC AUC':<11}{roc_auc:>12.4f}{0.5:>25.4f}")
    print("=" * 58)

    km = confusion_matrix(y_test, y_tahmin)
    print("\nKarışıklık matrisi (satır=gerçek, sütun=tahmin):")
    print(pd.DataFrame(km,
                       index=["Gerçek Sağlıklı", "Gerçek Hasta"],
                       columns=["Tahmin Sağlıklı", "Tahmin Hasta"]))

    print("\nDetaylı sınıflandırma raporu:")
    print(classification_report(y_test, y_tahmin,
                                target_names=["Sağlıklı", "Hasta"],
                                zero_division=0))

    # ---------------- Sonuçları dosyaya yaz ----------------
    sonuc = {
        "algoritma": "Quadratic Discriminant Analysis (QDA)",
        "model_parametreleri": model_parametreleri,
        "metrikler": {k: round(float(v), 4) for k, v in metrikler.items()},
        "roc_auc": round(float(roc_auc), 4),
        "taban_model_metrikleri": {k: round(float(v), 4)
                                   for k, v in taban_metrikler.items()},
        "karisiklik_matrisi": km.tolist(),
        "capraz_dogrulama_en_iyi_f1": round(float(arama.best_score_), 4),
        "test_orani": TEST_ORANI,
        "rastgele_tohum": RASTGELE_TOHUM,
    }
    cikti = Path(__file__).parent / "sonuclar.json"
    cikti.write_text(json.dumps(sonuc, indent=4, ensure_ascii=False), encoding="utf-8")
    print(f"Sonuçlar kaydedildi: {cikti.name}")

    # ---------------- MLflow'a kayıt ----------------
    mlflow_kaydet(model, model_parametreleri, metrikler, roc_auc,
                  arama.best_score_, cikti)

    return model_parametreleri, metrikler


def mlflow_kaydet(model, model_parametreleri, metrikler, roc_auc,
                  cv_en_iyi_f1, json_yolu):
    """
    Eğitilen modeli, parametreleri ve metrikleri MLflow'a kaydeder.

    MLflow her çalıştırmayı bir "run" (deneme) olarak saklar.
    Run'lar bir "experiment" (deney) altında toplanır. Böylece farklı
    algoritmaların / parametrelerin sonuçları yan yana karşılaştırılabilir.
    """
    # Kayıtlar bu deney adı altında toplanır (yoksa otomatik oluşturulur)
    mlflow.set_experiment("Kalp Hastaligi Siniflandirma")

    # "with" bloğu bitince run otomatik olarak kapanır
    with mlflow.start_run(run_name="QDA"):
        # 1) Parametreler -> MLflow arayüzünde "Parameters" bölümü
        mlflow.log_param("algoritma", "Quadratic Discriminant Analysis")
        mlflow.log_params(model_parametreleri)
        mlflow.log_param("test_orani", TEST_ORANI)
        mlflow.log_param("rastgele_tohum", RASTGELE_TOHUM)

        # 2) Metrikler -> MLflow arayüzünde "Metrics" bölümü
        mlflow.log_metrics(metrikler)
        mlflow.log_metric("ROC AUC", float(roc_auc))
        mlflow.log_metric("CV en iyi F1", float(cv_en_iyi_f1))

        # 3) Dosyalar -> MLflow arayüzünde "Artifacts" bölümü
        mlflow.log_artifact(str(json_yolu))

        # 4) Modelin kendisi (ön işleme + QDA birlikte, tek Pipeline olarak)
        #    Sonradan mlflow.sklearn.load_model(...) ile geri yüklenebilir.
        #    MLflow modeli "skops" adlı güvenli formatta kaydediyor ve
        #    tanımadığı tipleri reddediyor. Pipeline içindeki OrdinalEncoder
        #    "numpy.dtype" tipini kullandığı için bu tipe izin veriyoruz
        #    (numpy'nin standart veri tipi, güvenli).
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["numpy.dtype"],
        )

        print("MLflow'a kaydedildi. Görmek için terminalde: mlflow ui")


if __name__ == "__main__":
    model_parametreleri, metrikler = main()
