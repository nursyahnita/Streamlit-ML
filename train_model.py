import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

try:
    from IPython.display import display
except ImportError:
    display = None

def plot_training_results(df_eval, target_counts, total_data):
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Grafik 1: Distribusi Kategori Keparahan
    order_cat = ['Minimal', 'Ringan', 'Sedang', 'Berat / Kritis']
    vals = [target_counts.get(k, 0) for k in order_cat]
    colors = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']

    bars1 = axes[0].bar(order_cat, vals, color=colors, edgecolor='black', alpha=0.88)
    axes[0].set_title("Distribusi Kategori Keparahan Depresi & Kecemasan", fontsize=11, fontweight='bold', pad=12)
    axes[0].set_xlabel("Kategori Keparahan", fontsize=10)
    axes[0].set_ylabel("Jumlah Responden", fontsize=10)
    for bar in bars1:
        h = bar.get_height()
        pct = (h / total_data) * 100 if total_data > 0 else 0
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + (total_data * 0.01),
            f"{int(h):,}\n({pct:.1f}%)",
            ha='center', va='bottom', fontsize=9, fontweight='bold'
        )
    axes[0].set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 10)

    # Grafik 2: Perbandingan Performa Model (Akurasi & F1-Score Macro)
    x_idx = np.arange(len(df_eval))
    width = 0.35
    bars_acc = axes[1].bar(x_idx - width / 2, df_eval['Akurasi'], width, label='Akurasi', color='#1f77b4', edgecolor='black')
    bars_f1 = axes[1].bar(x_idx + width / 2, df_eval['F1-Score (Macro)'], width, label='F1-Score (Macro)', color='#ff7f0e', edgecolor='black')

    axes[1].set_title("Perbandingan Performa Algoritma (Data Uji)", fontsize=11, fontweight='bold', pad=12)
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(df_eval['Algoritma'], fontsize=10)
    axes[1].set_ylabel("Skor Metrik", fontsize=10)
    axes[1].set_ylim(0, 1.15)
    axes[1].legend(loc='upper left')

    for bar in bars_acc:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    for bar in bars_f1:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    plt.tight_layout()
    plt.savefig("grafik_hasil_ml.png", dpi=150)
    print("   - Grafik berhasil disimpan ke 'grafik_hasil_ml.png'")
    if display is not None:
        display(fig)
        plt.close(fig)
    else:
        plt.show()

def main():
    print("1. Memuat dataset...")
    df = pd.read_csv("indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv")

    features_num = [
        'indeks_prestasi_kumulatif_ipk', 'beban_sks_semester_ini', 
        'durasi_layar_harian_jam', 'durasi_tidur_harian_jam', 
        'skor_tekanan_finansial', 'skor_kecemasan_akademik', 
        'skor_tekanan_masa_depan_karir', 'skor_kesepian_dan_isolasi_sosial', 
        'frekuensi_keluhan_somatik_mingguan', 'rasio_defisit_tidur_terhadap_layar'
    ]
    features_cat = ['status_perguruan_tinggi', 'jenjang_dan_rumpun_studi']
    target = 'kategori_keparahan_depresi_kecemasan'

    X = df[features_num + features_cat]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), features_num),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore'))
            ]), features_cat)
        ]
    )

    models_config = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {'classifier__C': [0.1, 1.0]}
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, max_depth=10),
            {'classifier__n_estimators': [50, 100]}
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=42),
            {'classifier__n_estimators': [50], 'classifier__learning_rate': [0.05, 0.1]}
        )
    }

    trained_models = {}
    evaluation_results = []

    print("2. Melatih dan melakukan tuning 3 algoritma Machine Learning...")
    for name, (clf, param_grid) in models_config.items():
        print(f"   - Melatih {name}...")
        pipe = Pipeline([('preprocessor', preprocessor), ('classifier', clf)])
        grid = GridSearchCV(pipe, param_grid, cv=3, scoring='f1_macro', n_jobs=-1)
        grid.fit(X_train, y_train)
        
        best_model = grid.best_estimator_
        trained_models[name] = best_model
        
        y_pred = best_model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        
        evaluation_results.append({
            "Algoritma": name,
            "Best Params": str(grid.best_params_),
            "Akurasi": round(acc, 4),
            "F1-Score (Macro)": round(f1, 4)
        })
        print(f"     Selesai -> Akurasi: {acc:.4f} | F1-Macro: {f1:.4f}")

    df_eval = pd.DataFrame(evaluation_results)
    df_eval.to_csv("hasil_evaluasi_model.csv", index=False)

    # Simpan hasil prediksi data uji
    df_test_out = X_test.copy()
    df_test_out["Aktual"] = y_test.values
    for name, mdl in trained_models.items():
        df_test_out[f"Prediksi_{name.replace(' ', '_')}"] = mdl.predict(X_test)
    df_test_out.to_csv("hasil_prediksi_data_uji.csv", index=False)

    target_counts = df[target].value_counts().to_dict()

    artifact = {
        "models": trained_models,
        "evaluation": df_eval,
        "target_counts": target_counts,
        "total_data": len(df),
        "features_num": features_num,
        "features_cat": features_cat
    }
    joblib.dump(artifact, "model_kesehatan_mental.joblib")
    print("\n3. Berhasil! Model (.joblib) dan file hasil uji (.csv) telah disimpan.")

    print("4. Menampilkan grafik hasil...")
    plot_training_results(df_eval, target_counts, len(df))

if __name__ == "__main__":
    main()
