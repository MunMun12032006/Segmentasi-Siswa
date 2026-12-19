import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from utils import (FITUR, KOLOM_KATEGORI, NAMA_TAMPIL, URUTAN_SEGMEN, WARNA_SEGMEN,
                   muat_semua, prediksi_segmen)

df, model, meta = muat_semua()

# Tambahkan segmen hasil model pada seluruh data
df = df.copy()
df["segmen"] = prediksi_segmen(model, meta, df)

st.sidebar.markdown("#### Halaman EDA 🔍")

# ---------------------------------------------------------------- Filter interaktif
st.sidebar.subheader("Filter Data")
pilih_gender = st.sidebar.multiselect(
    "Gender", sorted(df["gender"].unique()), default=sorted(df["gender"].unique()))
pilih_lunch = st.sidebar.multiselect(
    "Lunch", sorted(df["lunch"].unique()), default=sorted(df["lunch"].unique()))
pilih_prep = st.sidebar.multiselect(
    "Test Preparation Course", sorted(df["test_preparation_course"].unique()),
    default=sorted(df["test_preparation_course"].unique()))

df_f = df[
    df["gender"].isin(pilih_gender)
    & df["lunch"].isin(pilih_lunch)
    & df["test_preparation_course"].isin(pilih_prep)
]

st.title("Exploratory Data Analysis")
st.write("Eksplorasi data nilai ujian siswa (Math, Reading, Writing) dan hasil segmentasi.")

if df_f.empty:
    st.warning("Tidak ada data yang sesuai dengan filter. Ubah filter pada sidebar.")
    st.stop()

# ---------------------------------------------------------------- Summary card
c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah Data", len(df_f))
c2.metric("Jumlah Atribut", df.shape[1] - 1)  # tidak menghitung kolom segmen
c3.metric("Missing Values", int(df_f.drop(columns="segmen").isna().sum().sum()))
c4.metric("Rata-rata Skor", f"{df_f[FITUR].mean().mean():.1f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Ringkasan Data", "Distribusi Skor", "Korelasi",
    "Faktor Latar Belakang", "Hasil Klaster",
])

# ---------------------------------------------------------------- Tab 1: ringkasan
with tab1:
    st.subheader("Sampel Data Siswa")
    st.dataframe(df_f.drop(columns="segmen").head(10))

    st.subheader("Statistik Deskriptif")
    st.dataframe(df_f[FITUR].describe().T.round(2))

    st.subheader("Jumlah Data per Kategori")
    kat = st.selectbox("Pilih atribut kategori", KOLOM_KATEGORI,
                       format_func=lambda x: NAMA_TAMPIL[x], key="kat_ringkasan")
    jumlah = df_f[kat].value_counts().rename_axis(NAMA_TAMPIL[kat]).reset_index(name="Jumlah")
    st.dataframe(jumlah)

# ---------------------------------------------------------------- Tab 2: distribusi
with tab2:
    st.subheader("Distribusi Skor")
    skor = st.selectbox("Pilih skor", FITUR, format_func=lambda x: NAMA_TAMPIL[x],
                        key="skor_distribusi")

    col_a, col_b = st.columns(2)
    with col_a:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df_f[skor], bins=20, kde=True, ax=ax)
        ax.set_title(f"Distribusi {NAMA_TAMPIL[skor]}")
        ax.set_xlabel("Skor")
        ax.set_ylabel("Frekuensi")
        st.pyplot(fig)
        plt.close(fig)
    with col_b:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(x=df_f[skor], ax=ax)
        ax.set_title(f"Boxplot {NAMA_TAMPIL[skor]}")
        ax.set_xlabel("Skor")
        st.pyplot(fig)
        plt.close(fig)

    q1, q3 = df_f[skor].quantile([0.25, 0.75])
    iqr = q3 - q1
    batas_bawah, batas_atas = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df_f[skor] < batas_bawah) | (df_f[skor] > batas_atas)).sum())
    st.info(
        f"Outlier (aturan IQR) pada {NAMA_TAMPIL[skor]}: **{n_out} siswa** "
        f"(batas {batas_bawah:.1f} sampai {batas_atas:.1f}). "
        "Outlier tidak dihapus karena siswa bernilai sangat rendah justru kelompok yang "
        "ingin diidentifikasi."
    )

# ---------------------------------------------------------------- Tab 3: korelasi
with tab3:
    st.subheader("Matriks Korelasi")
    if len(df_f) < 3:
        st.warning("Data terlalu sedikit untuk menghitung korelasi.")
    else:
        corr = df_f[FITUR].corr()
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.heatmap(corr, annot=True, cmap="Blues", vmin=-1, vmax=1, ax=ax,
                    xticklabels=[NAMA_TAMPIL[f] for f in FITUR],
                    yticklabels=[NAMA_TAMPIL[f] for f in FITUR])
        ax.set_title("Matriks Korelasi")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Hubungan Dua Skor")
    cx, cy = st.columns(2)
    sumbu_x = cx.selectbox("Sumbu X", FITUR, index=0, format_func=lambda x: NAMA_TAMPIL[x])
    sumbu_y = cy.selectbox("Sumbu Y", FITUR, index=1, format_func=lambda x: NAMA_TAMPIL[x])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.scatterplot(data=df_f, x=sumbu_x, y=sumbu_y, alpha=0.6, ax=ax)
    ax.set_xlabel(NAMA_TAMPIL[sumbu_x])
    ax.set_ylabel(NAMA_TAMPIL[sumbu_y])
    ax.set_title(f"{NAMA_TAMPIL[sumbu_x]} vs {NAMA_TAMPIL[sumbu_y]}")
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------- Tab 4: faktor latar belakang
with tab4:
    st.subheader("Rata-rata Skor per Kategori")
    cf1, cf2 = st.columns(2)
    kat2 = cf1.selectbox("Atribut kategori", KOLOM_KATEGORI,
                         format_func=lambda x: NAMA_TAMPIL[x], key="kat_faktor")
    skor2 = cf2.selectbox("Skor", FITUR, format_func=lambda x: NAMA_TAMPIL[x],
                          key="skor_faktor")

    urutan = df_f.groupby(kat2)[skor2].mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=df_f, x=kat2, y=skor2, order=urutan, errorbar=None, ax=ax)
    ax.set_xlabel(NAMA_TAMPIL[kat2])
    ax.set_ylabel(f"Rata-rata {NAMA_TAMPIL[skor2]}")
    ax.set_title(f"Rata-rata {NAMA_TAMPIL[skor2]} menurut {NAMA_TAMPIL[kat2]}")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Catatan: perbedaan rata-rata menunjukkan asosiasi, bukan hubungan sebab akibat.")

# ---------------------------------------------------------------- Tab 5: hasil klaster
with tab5:
    st.subheader("Sebaran Siswa per Segmen")
    jumlah_seg = (df_f["segmen"].value_counts()
                  .reindex(URUTAN_SEGMEN).fillna(0).astype(int))
    col_c, col_d = st.columns(2)
    with col_c:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(jumlah_seg.index, jumlah_seg.values,
               color=[WARNA_SEGMEN[s] for s in jumlah_seg.index])
        ax.set_ylabel("Jumlah siswa")
        ax.set_title("Jumlah siswa per segmen")
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
        st.pyplot(fig)
        plt.close(fig)
    with col_d:
        profil = (df_f.groupby("segmen")[FITUR].mean().reindex(URUTAN_SEGMEN).round(1)
                  .rename(columns=NAMA_TAMPIL))
        st.write("Rata-rata skor per segmen")
        st.dataframe(profil)

    st.subheader("Visualisasi Klaster")
    cs1, cs2 = st.columns(2)
    x_k = cs1.selectbox("Sumbu X", FITUR, index=0, format_func=lambda x: NAMA_TAMPIL[x],
                        key="x_klaster")
    y_k = cs2.selectbox("Sumbu Y", FITUR, index=1, format_func=lambda x: NAMA_TAMPIL[x],
                        key="y_klaster")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df_f, x=x_k, y=y_k, hue="segmen", hue_order=URUTAN_SEGMEN,
                    palette=WARNA_SEGMEN, alpha=0.7, ax=ax)
    ax.set_xlabel(NAMA_TAMPIL[x_k])
    ax.set_ylabel(NAMA_TAMPIL[y_k])
    ax.set_title("Sebaran siswa berdasarkan segmen")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Latar Belakang Tiap Segmen")
    kat3 = st.selectbox("Atribut kategori", KOLOM_KATEGORI,
                        format_func=lambda x: NAMA_TAMPIL[x], key="kat_klaster")
    tabulasi = (pd.crosstab(df_f["segmen"], df_f[kat3], normalize="index") * 100).round(1)
    tabulasi = tabulasi.reindex([s for s in URUTAN_SEGMEN if s in tabulasi.index])
    st.write("Persentase per segmen (setiap baris berjumlah 100%)")
    st.dataframe(tabulasi)

st.info("Catatan: korelasi dan asosiasi bukan menunjukkan hubungan sebab akibat.")
