"""Fungsi bersama untuk seluruh halaman aplikasi."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Lokasi file mengikuti folder tempat utils.py berada
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "dataset" / "StudentsPerformance_bersih.csv"
MODEL_PATH = BASE_DIR / "model_klaster_siswa.pkl"
META_PATH = BASE_DIR / "metadata_klaster.json"

FITUR = ["math_score", "reading_score", "writing_score"]

NAMA_TAMPIL = {
    "math_score": "Math Score",
    "reading_score": "Reading Score",
    "writing_score": "Writing Score",
    "gender": "Gender",
    "race_ethnicity": "Race/Ethnicity",
    "parental_level_of_education": "Pendidikan Orang Tua",
    "lunch": "Lunch",
    "test_preparation_course": "Test Preparation Course",
}
KOLOM_KATEGORI = ["gender", "race_ethnicity", "parental_level_of_education",
                  "lunch", "test_preparation_course"]

URUTAN_SEGMEN = ["Kemampuan Rendah", "Kemampuan Sedang", "Kemampuan Tinggi"]
WARNA_SEGMEN = {
    "Kemampuan Rendah": "#d62728",
    "Kemampuan Sedang": "#ff7f0e",
    "Kemampuan Tinggi": "#2ca02c",
}
REKOMENDASI = {
    "Kemampuan Rendah": "Disarankan mendapat pendampingan intensif dan kelas penguatan dasar.",
    "Kemampuan Sedang": "Disarankan mengikuti pembinaan reguler dan didorong mengikuti test preparation.",
    "Kemampuan Tinggi": "Disarankan mendapat program pengayaan dan pengembangan prestasi.",
}


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_meta():
    with open(META_PATH, encoding="utf-8") as f:
        return json.load(f)


def prediksi_segmen(model, meta, data_fitur):
    """Mengubah label klaster mentah dari model menjadi nama segmen."""
    label_mentah = model.predict(data_fitur[FITUR])
    return [meta["label_map"][str(k)] for k in label_mentah]


def muat_semua():
    """Memuat data, model, dan metadata. Menampilkan pesan jelas jika gagal."""
    try:
        return load_data(), load_model(), load_meta()
    except FileNotFoundError as e:
        st.error(f"File tidak ditemukan: {e.filename}. Periksa struktur folder proyek.")
        st.stop()
    except Exception as e:
        st.error(
            "Model gagal dimuat. Penyebab umum: versi scikit-learn saat deployment "
            "berbeda dengan versi saat model dilatih. Samakan versi pada requirements.txt."
        )
        st.exception(e)
        st.stop()
