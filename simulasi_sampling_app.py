"""
SIMULASI SAMPLING DAN SELANG KEPERCAYAAN (Streamlit)
Task 2 Statistika Matematika: panjang pensil 1000 siswa. Ambil K sampel acak berukuran n,
gambar histogram setiap sampel, hitung selang kepercayaan (CI) untuk rata-rata, lalu lihat
seberapa sering CI memuat rata-rata populasi.

Isi aplikasi (tiga tab):
  1) Histogram sampel : satu histogram per sampel (sumbu seragam), atau semua ditumpuk di atas populasi.
  2) Selang kepercayaan : grafik CI tiap sampel (hijau memuat mu, merah tidak), plus sebaran rata-rata sampel.
  3) Tabel & percobaan : tabel CI (bisa diunduh) dan percobaan K besar untuk memeriksa cakupan CI.

Letakkan file ini satu folder dengan  data_tugas_2_stat_mat.xlsx , lalu jalankan:
    pip install -r requirements.txt
    streamlit run simulasi_sampling_app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from scipy import stats

# ----------------------------------------------------------------------------
# PENGATURAN
# ----------------------------------------------------------------------------
FILE_DEFAULT = "data tugas 2 stat mat.xlsx"
BIRU, MERAH, HIJAU, INK = "#2a7de1", "#d64545", "#2e9e5b", "#111111"
JUMLAH_KELAS = 15  # banyak kelas histogram


def f2(x, d=2):
    """F.S.: bilangan dengan d desimal bergaya Indonesia (koma)."""
    return f"{x:.{d}f}".replace(".", ",")


# ----------------------------------------------------------------------------
# BAGIAN 1: DATA DAN PERHITUNGAN STATISTIK (tanpa Streamlit, mudah diuji)
# ----------------------------------------------------------------------------
def baca_populasi(sumber):
    """
    I.S.: sumber = jalur file atau file unggahan .xlsx berisi data pada kolom pertama.
    F.S.: mengembalikan array float 1 dimensi tanpa sel kosong atau teks (judul kolom otomatis terbuang).
    """
    df = pd.read_excel(sumber, header=None)
    kolom = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
    return kolom.to_numpy(dtype=float)


def ambil_sampel(pop, n, rng, tanpa_pengembalian=True):
    """
    I.S.: pop = populasi, n = ukuran sampel (n <= len(pop) bila tanpa pengembalian), rng = pembangkit acak numpy.
    F.S.: mengembalikan array berisi n data terpilih secara acak.
    """
    return pop[rng.choice(len(pop), size=n, replace=not tanpa_pengembalian)]


def kritis(n, tingkat=0.95, pakai_t=True):
    """F.S.: nilai kritis dua sisi: t dengan derajat bebas n-1, atau z (normal baku)."""
    p = 1 - (1 - tingkat) / 2
    return float(stats.t.ppf(p, n - 1)) if pakai_t else float(stats.norm.ppf(p))


def selang_untuk_sampel(daftar_sampel, mu, tingkat, pakai_t):
    """
    I.S.: daftar_sampel = daftar array sampel; mu = rata-rata populasi.
    F.S.: DataFrame satu baris per sampel: rata-rata, simpangan baku, batas CI, dan apakah CI memuat mu.
          CI = rata-rata +- nilai_kritis * s / akar(n).
    """
    baris = []
    for k, s in enumerate(daftar_sampel, start=1):
        n = len(s)
        m = float(s.mean())
        sd = float(s.std(ddof=1))  # simpangan baku sampel (pembagi n-1)
        galat = kritis(n, tingkat, pakai_t) * sd / np.sqrt(n)
        lo, hi = m - galat, m + galat
        baris.append(
            dict(
                sampel=k,
                n=n,
                rata_rata=m,
                simpangan_baku=sd,
                batas_bawah=lo,
                batas_atas=hi,
                memuat_mu=bool(lo <= mu <= hi),
            )
        )
    return pd.DataFrame(baris)


def cakupan(pop, mu, K, n, tingkat, pakai_t, tanpa_pengembalian, seed=123):
    """
    I.S.: K besar (mis. 2000), parameter simulasi sudah dipilih.
    F.S.: mengembalikan proporsi (0..1) CI yang memuat mu dari K sampel baru.
          Dihitung vektor (cepat) tanpa membuat DataFrame.
    """
    rng = np.random.default_rng(seed)
    kena = 0
    kt = kritis(n, tingkat, pakai_t)
    for _ in range(K):
        s = ambil_sampel(pop, n, rng, tanpa_pengembalian)
        galat = kt * s.std(ddof=1) / np.sqrt(n)
        kena += s.mean() - galat <= mu <= s.mean() + galat
    return kena / K


# ----------------------------------------------------------------------------
# BAGIAN 2: GRAFIK MATPLOTLIB
# ----------------------------------------------------------------------------
def fig_histogram_sampel(daftar_sampel, pop, mu, mulai=0, per_halaman=20, kolom=5):
    """
    I.S.: daftar_sampel = semua sampel; mulai = indeks sampel pertama pada halaman ini.
    F.S.: Figure kotak-kotak kecil, satu histogram per sampel (sumbu x dan y seragam).
          Garis merah putus-putus = rata-rata sampel, garis hitam = mu.
    """
    bagian = daftar_sampel[mulai : mulai + per_halaman]
    baris = int(np.ceil(len(bagian) / kolom))
    tepi = np.linspace(pop.min(), pop.max(), JUMLAH_KELAS + 1)  # kelas sama untuk semua sampel
    ymaks = max(np.histogram(s, bins=tepi)[0].max() for s in bagian) * 1.1 + 1
    fig = Figure(figsize=(2.9 * kolom, 2.1 * baris))
    axes = fig.subplots(baris, kolom, squeeze=False)
    for a in axes.ravel():
        a.axis("off")  # sembunyikan kotak kosong
    for i, s in enumerate(bagian):
        ax = axes[i // kolom][i % kolom]
        ax.axis("on")
        ax.hist(s, bins=tepi, color=BIRU, alpha=0.75, edgecolor="white")
        ax.axvline(mu, color=INK, lw=1.2)
        ax.axvline(s.mean(), color=MERAH, lw=1.3, ls="--")
        ax.set_ylim(0, ymaks)
        ax.set_title(f"Sampel {mulai + i + 1} (x̄ = {f2(s.mean())})", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_tumpang_tindih(daftar_sampel, pop, mu):
    """F.S.: Figure satu histogram populasi (abu) dengan kerangka histogram setiap sampel ditumpuk di atasnya."""
    tepi = np.linspace(pop.min(), pop.max(), JUMLAH_KELAS + 1)
    fig = Figure(figsize=(8, 4))
    ax = fig.subplots()
    ax.hist(pop, bins=tepi, density=True, color="#e3e6ea", edgecolor="white", label="populasi")
    for s in daftar_sampel:
        ax.hist(s, bins=tepi, density=True, histtype="step", lw=0.8, alpha=0.55, color=BIRU)
    ax.axvline(mu, color=INK, lw=1.8, label="rata-rata populasi")
    ax.set_xlabel("panjang pensil")
    ax.set_ylabel("kepadatan")
    ax.set_title(f"Histogram semua sampel ({len(daftar_sampel)} garis biru) di atas populasi", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_forest(tabel, mu, judul):
    """
    I.S.: tabel = keluaran selang_untuk_sampel.
    F.S.: Figure 'plot ulat': satu garis CI per sampel; hijau memuat mu, merah tidak. Garis hitam putus = mu.
    """
    k = len(tabel)
    tinggi = max(3.2, 0.34 * k + 1.6) if k <= 60 else min(0.13 * k + 2, 45)
    tebal, ukuran = (2.4, 4) if k <= 60 else (1.1, 1.8)
    fig = Figure(figsize=(8, tinggi))
    ax = fig.subplots()
    for i, r in enumerate(tabel.itertuples()):
        w = HIJAU if r.memuat_mu else MERAH
        ax.hlines(i, r.batas_bawah, r.batas_atas, color=w, lw=tebal)
        ax.plot(r.rata_rata, i, "o", color=w, ms=ukuran)
    ax.axvline(mu, color=INK, lw=1.6, ls="--")
    ax.set_ylim(k, -1)  # sampel 1 di atas
    if k <= 40:
        ax.set_yticks(range(k))
        ax.set_yticklabels([str(i + 1) for i in range(k)], fontsize=8)
    else:
        ax.set_yticks([])
    ax.set_xlabel(f"rata-rata sampel dan selang (garis putus-putus = rata-rata populasi {f2(mu, 3)})")
    ax.set_ylabel("sampel ke-")
    ax.set_title(judul, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_mean_sampel(rata2, mu, sd, n, tanpa_pengembalian, N):
    """
    F.S.: Figure histogram rata-rata sampel dengan kurva normal N(mu, sd/akar(n)) (Teorema Limit Pusat).
          Tanpa pengembalian dari populasi berhingga, galat baku dikoreksi akar((N-n)/(N-1)).
    """
    se = sd / np.sqrt(n)
    if tanpa_pengembalian and N > 1:
        se *= np.sqrt((N - n) / (N - 1))
    fig = Figure(figsize=(8, 3.6))
    ax = fig.subplots()
    ax.hist(rata2, bins=min(25, max(5, len(rata2) // 3)), density=True, color=BIRU, alpha=0.6, edgecolor="white")
    g = np.linspace(mu - 4 * se, mu + 4 * se, 300)
    ax.plot(g, stats.norm.pdf(g, mu, se), color=INK, lw=2, label="normal teoretis")
    ax.axvline(mu, color=INK, lw=1, ls="--")
    ax.set_xlabel("rata-rata sampel")
    ax.set_ylabel("kepadatan")
    ax.set_title("Sebaran rata-rata sampel mendekati normal (Teorema Limit Pusat)", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# BAGIAN 3: TAMPILAN STREAMLIT
# ----------------------------------------------------------------------------
def muat_data():
    """
    I.S.: aplikasi berjalan.
    F.S.: mengembalikan array populasi dari file xlsx (satu folder dengan aplikasi, atau unggahan di sidebar).
    """
    jalur = Path(__file__).with_name(FILE_DEFAULT)
    if jalur.exists():
        return baca_populasi(jalur)
    st.sidebar.warning(f"File {FILE_DEFAULT} tidak ditemukan di folder aplikasi.")
    unggah = st.sidebar.file_uploader("Unggah file data (.xlsx)", type=["xlsx"])
    if unggah is None:
        st.info("Unggah file data_tugas_2_stat_mat.xlsx di sidebar untuk mulai.")
        st.stop()
    return baca_populasi(unggah)


def sidebar_parameter(N):
    """
    I.S.: N = banyak data populasi.
    F.S.: mengembalikan (K, n, tingkat, pakai_t, tanpa_pengembalian, seed) sesuai pilihan pengguna di sidebar.
    """
    st.sidebar.header("Parameter simulasi")
    K = st.sidebar.slider("Jumlah sampel (K)", 1, 100, 20)
    n = st.sidebar.slider("Ukuran sampel (n)", 10, min(500, N), min(100, N))
    tingkat = st.sidebar.select_slider(
        "Tingkat kepercayaan",
        options=[0.90, 0.95, 0.99],
        value=0.95,
        format_func=lambda v: f"{int(round(v * 100))}%",
    )
    metode = st.sidebar.radio("Nilai kritis", ["t (derajat bebas n−1)", "z (normal baku)"])
    cara = st.sidebar.radio("Pengambilan sampel", ["Tanpa pengembalian", "Dengan pengembalian"])
    if "seed" not in st.session_state:
        st.session_state.seed = 1
    if st.sidebar.button("🎲 Ambil sampel baru", type="primary"):
        st.session_state.seed += 1
    return K, n, tingkat, metode.startswith("t"), cara.startswith("Tanpa"), st.session_state.seed


def tab_histogram(daftar, pop, mu):
    """
    I.S.: daftar = K sampel; pop, mu tersedia.
    F.S.: histogram sampel ditampilkan, bisa per halaman atau tumpang tindih dengan populasi.
    """
    tampilan = st.radio("Tampilan", ["Kotak kecil (satu per sampel)", "Tumpang tindih (semua sampel)"], horizontal=True)
    if tampilan.startswith("Kotak"):
        per = 20
        halaman_maks = int(np.ceil(len(daftar) / per))
        hal = st.slider("Halaman", 1, halaman_maks, 1) if halaman_maks > 1 else 1
        st.pyplot(fig_histogram_sampel(daftar, pop, mu, (hal - 1) * per, per))
        st.caption(
            "Garis merah putus-putus = rata-rata sampel, garis hitam = rata-rata populasi. "
            "Sumbu x dan y sama di semua kotak agar mudah dibandingkan."
        )
    else:
        st.pyplot(fig_tumpang_tindih(daftar, pop, mu))


def tab_selang(tabel, pop, mu, K, n, tingkat, tanpa):
    """
    I.S.: tabel = hasil CI semua sampel.
    F.S.: grafik CI tiap sampel, keterangan hasil, dan sebaran rata-rata sampel ditampilkan.
    """
    cp = int(round(tingkat * 100))
    st.pyplot(fig_forest(tabel, mu, f"CI {cp}% untuk {K} sampel berukuran {n}"))
    hit = int(tabel.memuat_mu.sum())
    st.info(
        f"CI {cp}%: {hit} dari {K} selang memuat rata-rata populasi ({100 * hit / K:.1f}%; nominal {cp}%). "
        f"Hijau = memuat μ, merah = tidak memuat. Makin besar K, persentasenya makin mendekati {cp}%."
    )
    st.markdown("**Sebaran rata-rata sampel**")
    st.pyplot(fig_mean_sampel(tabel.rata_rata.to_numpy(), mu, float(pop.std(ddof=1)), n, tanpa, len(pop)))


def tab_tabel(tabel, pop, mu, n, tingkat, pakai_t, tanpa):
    """
    I.S.: tabel = hasil CI; parameter simulasi tersedia.
    F.S.: tabel CI bisa diunduh, dan percobaan K besar untuk memeriksa cakupan CI dapat dijalankan.
    """
    st.dataframe(tabel, use_container_width=True)
    st.download_button(
        "Unduh tabel CI (CSV)",
        tabel.to_csv(index=False).encode("utf-8"),
        file_name="tabel_ci.csv",
        mime="text/csv",
    )

    st.markdown("**Percobaan: apakah benar sekitar nominal % CI memuat μ?**")
    K_besar = st.select_slider("Jumlah sampel percobaan", options=[200, 500, 1000, 2000, 5000], value=1000)
    if st.button("Jalankan percobaan"):
        with st.spinner("Mengambil sampel..."):
            p = cakupan(pop, mu, K_besar, n, tingkat, pakai_t, tanpa)
        st.success(f"Dari {K_besar} sampel, {100 * p:.2f}% CI memuat μ (nominal {int(round(tingkat * 100))}%).")
        if tanpa:
            st.caption(
                "Catatan: mengambil n dari populasi berhingga tanpa pengembalian membuat galat baku sebenarnya "
                "lebih kecil dari rumus biasa, sehingga cakupan sedikit di atas tingkat nominal."
            )


def main():
    """
    I.S.: Streamlit menjalankan skrip dari atas ke bawah setiap ada interaksi.
    F.S.: halaman lengkap (sidebar, kartu ringkasan, tiga tab) tampil.
    """
    st.set_page_config(page_title="Simulasi Sampling & Selang Kepercayaan", layout="wide")
    st.title("Simulasi Sampling & Selang Kepercayaan")
    st.caption(
        "Statistika Matematika · Tugas 2. Ambil K sampel acak dari data panjang pensil, lihat bentuk tiap sampel, "
        "lalu cek seberapa sering selang kepercayaan menangkap rata-rata sebenarnya."
    )

    pop = muat_data()
    mu, sd = float(pop.mean()), float(pop.std(ddof=0))
    K, n, tingkat, pakai_t, tanpa, seed = sidebar_parameter(len(pop))
    st.sidebar.caption(f"Data: {len(pop)} pensil, panjang {f2(pop.min())} sampai {f2(pop.max())}.")

    rng = np.random.default_rng(seed)
    daftar = [ambil_sampel(pop, n, rng, tanpa) for _ in range(K)]
    tabel = selang_untuk_sampel(daftar, mu, tingkat, pakai_t)

    hit = int(tabel.memuat_mu.sum())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rata-rata populasi (μ)", f2(mu, 3))
    m2.metric("Simpangan baku populasi", f2(sd, 3))
    m3.metric("CI yang memuat μ", f"{hit} / {K}", f"{100 * hit / K:.1f}%")
    m4.metric(f"Nilai kritis ({'t' if pakai_t else 'z'})", f2(kritis(n, tingkat, pakai_t), 4))

    tab1, tab2, tab3 = st.tabs(["Histogram sampel", "Selang kepercayaan", "Tabel & percobaan"])
    with tab1:
        tab_histogram(daftar, pop, mu)
    with tab2:
        tab_selang(tabel, pop, mu, K, n, tingkat, tanpa)
    with tab3:
        tab_tabel(tabel, pop, mu, n, tingkat, pakai_t, tanpa)


main()
