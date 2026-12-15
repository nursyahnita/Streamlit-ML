import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import sklearn
print(sklearn.__version__)

st.set_page_config(page_title="Prediksi Kesehatan Mental Gen Z", layout="wide")

@st.cache_resource
def load_model_artifact():
    if not os.path.exists("model_kesehatan_mental.joblib"):
        return None
    return joblib.load("model_kesehatan_mental.joblib")

def plot_visualizations(df_eval, target_counts, total_data):
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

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
        axes[0].text(bar.get_x() + bar.get_width()/2, h + (total_data * 0.01), f"{int(h):,}\n({pct:.1f}%)",
                     ha='center', va='bottom', fontsize=9, fontweight='bold')
    axes[0].set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 10)

    x_idx = np.arange(len(df_eval))
    width = 0.35
    bars_acc = axes[1].bar(x_idx - width/2, df_eval['Akurasi'], width, label='Akurasi', color='#1f77b4', edgecolor='black')
    bars_f1 = axes[1].bar(x_idx + width/2, df_eval['F1-Score (Macro)'], width, label='F1-Score (Macro)', color='#ff7f0e', edgecolor='black')
    
    axes[1].set_title("Perbandingan Performa Algoritma (Data Uji)", fontsize=11, fontweight='bold', pad=12)
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(df_eval['Algoritma'], fontsize=10)
    axes[1].set_ylabel("Skor Metrik", fontsize=10)
    axes[1].set_ylim(0, 1.15)
    axes[1].legend(loc='upper left')

    for bar in bars_acc:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.3f}", ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    for bar in bars_f1:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.3f}", ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    plt.tight_layout()
    return fig

def main():
    st.title("🧠 Dashboard Prediksi & Analisis Kesehatan Mental Gen Z")
    st.markdown("Aplikasi Deployment Streamlit (Terpisah dari Skrip Pelatihan Model)")

    artifact = load_model_artifact()
    if artifact is None:
        st.error("⚠️ File model `model_kesehatan_mental.joblib` belum ditemukan!")
        st.info("Pastikan file `model_kesehatan_mental.joblib` berada di folder yang sama dengan `app.py`.")
        return

    models = artifact["models"]
    df_eval = artifact["evaluation"]
    target_counts = artifact.get("target_counts", {})
    total_data = artifact.get("total_data", 10000)
    features_num = artifact["features_num"]
    features_cat = artifact["features_cat"]

    st.sidebar.header("Formulir Input Data Mahasiswa")
    ipk = st.sidebar.slider("Indeks Prestasi Kumulatif (IPK)", 1.8, 4.0, 3.25)
    sks = st.sidebar.slider("Beban SKS Semester Ini", 6, 24, 20)
    screen_time = st.sidebar.slider("Durasi Layar Harian (Jam)", 2.0, 16.0, 8.0)
    sleep_time = st.sidebar.slider("Durasi Tidur Harian (Jam)", 2.0, 10.0, 6.0)

    skor_finansial = st.sidebar.slider("Skor Tekanan Finansial (1-5)", 1, 5, 3)
    skor_akademik = st.sidebar.slider("Skor Kecemasan Akademik (1-5)", 1, 5, 3)
    skor_karir = st.sidebar.slider("Skor Tekanan Masa Depan Karir (1-5)", 1, 5, 3)
    skor_kesepian = st.sidebar.slider("Skor Kesepian & Isolasi Sosial (1-5)", 1, 5, 3)
    keluhan_somatik = st.sidebar.slider("Keluhan Somatik Mingguan (Hari)", 0, 7, 1)
    defisit_tidur = round(screen_time / (sleep_time + 0.1), 4)

    status_pt = st.sidebar.selectbox("Status Perguruan Tinggi", [
        'PTN Badan Hukum (PTN-BH)', 'PTN BLU / Satker', 'PTS Akreditasi Unggul', 
        'Politeknik Negeri / Vokasi', 'Perguruan Tinggi Keagamaan'
    ])
    rumpun = st.sidebar.selectbox("Rumpun Studi", [
        'Ilmu Sosial & Politik', 'Kedokteran & Kesehatan', 'Ilmu Komputer & IT', 
        'Teknik & Rekayasa', 'Ekonomi & Bisnis', 'Hukum', 
        'MIPA & Sains Murni', 'Pendidikan & Keguruan', 'Sastra & Seni Desain'
    ])

    selected_model_name = st.selectbox("Pilih Model Algoritma", list(models.keys()))

    if st.button("Prediksi Kondisi Mental", type="primary"):
        input_data = pd.DataFrame([[
            ipk, sks, screen_time, sleep_time, skor_finansial, skor_akademik,
            skor_karir, skor_kesepian, keluhan_somatik, defisit_tidur, status_pt, rumpun
        ]], columns=features_num + features_cat)

        model = models[selected_model_name]
        prediction = model.predict(input_data)[0]

        st.success(f"Hasil Prediksi Menggunakan **{selected_model_name}**: **{prediction}**")

        st.info("💡 **Kesimpulan & Analisis Hasil Prediksi:**")
        if prediction == "Minimal":
            st.write("- **Kondisi:** Kesejahteraan mental prima dengan stabilitas emosi dan resiliensi akademik yang sangat kokoh.")
            st.write("- **Rekomendasi:** Pertahankan pola hidup seimbang antara istirahat, screen time, dan aktivitas akademik.")
        elif prediction == "Ringan":
            st.write("- **Kondisi:** Stres adaptif ringan yang masih dapat dikompensasi oleh jejaring pertemanan dan mekanisme koping mandiri.")
            st.write("- **Rekomendasi:** Lakukan manajemen waktu yang baik dan manfaatkan peer-counseling kampus jika diperlukan.")
        elif prediction == "Sedang":
            st.write("- **Kondisi:** Distres psikologis moderat yang membutuhkan intervensi konseling terarah dan perbaikan pola istirahat.")
            st.write("- **Rekomendasi:** Kurangi durasi layar yang berlebih, tingkatkan waktu tidur, dan pertimbangkan untuk berkonsultasi dengan layanan konseling.")
        else:
            st.write("- **Kondisi:** Beban stres berat atau kritis yang memerlukan perhatian profesional segera.")
            st.write("- **Rekomendasi:** Sangat disarankan untuk segera mengakses layanan konseling profesional atau psikolog kampus guna mencegah sindrom burnout.")

    st.divider()
    st.subheader("📊 Evaluasi Performa Model & Visualisasi Grafik")
    st.dataframe(df_eval, use_container_width=True)

    if target_counts:
        fig = plot_visualizations(df_eval, target_counts, total_data)
        st.pyplot(fig)

    st.success("📝 **Kesimpulan Keseluruhan Proyek Machine Learning (CRISP-DM):**")
    st.markdown(
        """
        1. **Eksplorasi Data (EDA):** Lebih dari 50% mahasiswa dalam dataset ini berada pada kategori keparahan stres tingkat **Sedang**, dengan faktor penyumbang utama berupa tingginya kecemasan akademik dan tekanan finansial.
        2. **Pemodelan & Tuning:** Dari perbandingan 3 algoritma (*Logistic Regression*, *Random Forest*, dan *Gradient Boosting*), model **Gradient Boosting** memberikan performa tertinggi dalam memetakan karakteristik psikometrika mahasiswa.
        3. **Penerapan (Deployment):** Pemisahan proses *training* (`train_model_colab.py`) dan *deployment* (`app.py`) membuat aplikasi web berjalan jauh lebih cepat tanpa harus melatih ulang model setiap kali halaman dimuat.
        """
    )

if __name__ == '__main__':
    main()
