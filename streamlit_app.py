import streamlit as st

# Konfigurasi halaman diletakkan sekali di file utama, sebelum komponen lain
st.set_page_config(
    page_title="Segmentasi Siswa",
    page_icon="🎓",
    layout="wide",
)

# Pendefinisian halaman
halaman_utama = st.Page("halaman_utama.py", title="Halaman Utama", icon="🏠", default=True)
hal_1 = st.Page("hal_eda.py", title="EDA", icon="🔍")
hal_2 = st.Page("hal_prediksi.py", title="Prediksi Segmen", icon="🎯")

# Set up Navigation
pg = st.navigation([halaman_utama, hal_1, hal_2])

# Jalankan halaman terpilih
pg.run()
