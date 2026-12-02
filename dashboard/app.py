import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import config as C
from pairs import (muat_descriptor, beri_label_cahaya, gabung_label, kurangi_near_duplicate,
                   bangun_pasangan, subset_kondisi)
from metrics import far_frr, sweep, cari_eer

# ---------------- konstanta ----------------
GRUP_URUT = ["Laki-laki", "Perempuan berhijab", "Perempuan tanpa hijab"]
GRUP_SIDEBAR = ["Semua"] + GRUP_URUT
CAHAYA_URUT = ["terang", "gelap"]
TS = np.arange(C.SWEEP_MIN, C.SWEEP_MAX + 1e-9, C.SWEEP_STEP)

DESCRIPTOR_DIR = ROOT_DIR / "data" / "descriptors"
IMSFD_PATH = DESCRIPTOR_DIR / "descriptors_imsfd.json"
TI_PATH = DESCRIPTOR_DIR / "descriptors_ti.json"

AMBANG_BRIGHTNESS = None   # None = median per dataset (terang/gelap seimbang), tidak diatur manual
MAKS_FOTO_IMSFD = C.MAX_FOTO_PER_KONDISI
MAKS_FOTO_TI = 20          # data TI hanya 20 foto/orang, tidak dikurangi

st.set_page_config(page_title="Threshold vs FAR/FRR", layout="wide",
                   initial_sidebar_state="expanded")
# sidebar terbuka permanen: sembunyikan tombol tutup/buka sidebar
st.markdown("""
<style>
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] { display: none !important; }
</style>
""", unsafe_allow_html=True)

st.title("Analisis Threshold Euclidean Distance: FAR vs FRR")
st.caption("Sistem pencocokan wajah berbasis web (face-api.js) | Dataset IMSFD & Data Wajah TI | "
           "Capstone SMAN 3 Bontang")


# ---------------- util ----------------
def norm_grup(x):
    t = str(x).strip().lower()
    if "tanpa" in t:
        return "Perempuan tanpa hijab"
    if "hijab" in t or t.startswith("hj") or t in ("ph", "p"):
        return "Perempuan berhijab"
    if "laki" in t or t.startswith("lk") or t == "l":
        return "Laki-laki"
    return str(x)


def grup_dari_nama_ti(teks):
    t = str(teks).upper()
    if "HJ" in t:
        return "Perempuan berhijab"
    if "LK" in t:
        return "Laki-laki"
    return None


@st.cache_data(show_spinner="Menghitung pasangan genuine/impostor (IMSFD)...")
def siapkan_imsfd(path_str):
    df = muat_descriptor(Path(path_str))
    df, t_cahaya = beri_label_cahaya(df, AMBANG_BRIGHTNESS)
    df, kosong = gabung_label(df, C.LABEL_PATH)
    df["grup"] = df["grup"].map(norm_grup)
    df = kurangi_near_duplicate(df, MAKS_FOTO_IMSFD, C.SEED)
    pairs = bangun_pasangan(df, C.MAX_IMPOSTOR, C.SEED, max_gambar=C.MAX_GAMBAR)
    return df.drop(columns="descriptor"), pairs, t_cahaya, kosong


@st.cache_data(show_spinner="Menghitung pasangan genuine/impostor (Data TI)...")
def siapkan_ti(path_str):
    df = muat_descriptor(Path(path_str))
    df, t_cahaya = beri_label_cahaya(df, AMBANG_BRIGHTNESS)
    # kelompok diambil dari awalan folder: HJ_* = perempuan berhijab, LK_* = laki-laki
    df["grup"] = df["id"].map(grup_dari_nama_ti)
    kosong = df.loc[df["grup"].isna(), "id"].unique().tolist()
    df = df.dropna(subset=["grup"])
    df = kurangi_near_duplicate(df, MAKS_FOTO_TI, C.SEED)
    pairs = bangun_pasangan(df, C.MAX_IMPOSTOR, C.SEED, max_gambar=C.MAX_GAMBAR)
    return df.drop(columns="descriptor"), pairs, t_cahaya, kosong


def pisah(p):
    return p.loc[p.genuine, "distance"].to_numpy(), p.loc[~p.genuine, "distance"].to_numpy()


def filter_pairs(pairs, grup, cahaya):
    p = pairs if grup == "Semua" else subset_kondisi(pairs, "grup", grup)
    if cahaya == "lintas (terang↔gelap)":
        return p[p["cahaya_i"] != p["cahaya_j"]]
    return p if cahaya == "Semua" else subset_kondisi(p, "cahaya", cahaya)


def plot_kurva(ax, kurva, t_eer, eer, thr=None, judul=None):
    ax.plot(kurva.threshold, kurva.FAR * 100, label="FAR")
    ax.plot(kurva.threshold, kurva.FRR * 100, label="FRR")
    ax.axvline(t_eer, ls="--", c="gray", label=f"EER {eer*100:.2f}% @ {t_eer:.3f}")
    if thr is not None:
        ax.axvline(thr, ls=":", c="red", label=f"Threshold uji {thr:.3f}")
    ax.axvspan(*C.LITERATUR_RANGE, alpha=0.1, label="Rentang literatur")
    ax.set_xlabel("Threshold Euclidean Distance"); ax.set_ylabel("Error (%)")
    ax.grid(alpha=0.3)
    if judul:
        ax.set_title(judul, fontsize=10)


def insight_kurva(h, thr):
    k, te, ee = h["kurva"], h["t_eer"], h["eer"]
    lo, hi = C.LITERATUR_RANGE
    out = [f"EER **{ee*100:.2f}%** pada threshold **{te:.3f}**, "
           f"{'di dalam' if lo <= te <= hi else 'di luar'} rentang literatur {lo}–{hi}."]
    aman = k[(k.FAR <= 0.05) & (k.FRR <= 0.05)]
    if len(aman):
        out.append(f"FAR dan FRR sama-sama ≤ 5% pada threshold **{aman.threshold.min():.3f}–{aman.threshold.max():.3f}**.")
    else:
        out.append("Tidak ada threshold yang membuat FAR dan FRR sama-sama ≤ 5%.")
    far_t, frr_t = h["far_t"], h["frr_t"]
    arah = "lebih longgar" if thr > te else ("lebih ketat" if thr < te else "tepat di titik EER")
    dominan = "FAR (risiko titip absen)" if far_t > frr_t else "FRR (siswa asli ditolak)"
    out.append(f"Threshold uji {thr:.3f} {arah} dari EER: FAR {far_t*100:.2f}%, FRR {frr_t*100:.2f}%. "
               f"Error yang lebih dominan: {dominan}.")
    return out


def insight_distribusi(h):
    g, i = h["gen"], h["imp"]
    d = (i.mean() - g.mean()) / np.sqrt((g.var() + i.var()) / 2)
    kualitas = "sangat baik" if d >= 3 else "baik" if d >= 2 else "sedang" if d >= 1 else "kurang"
    batas_g, batas_i = np.percentile(g, 95), np.percentile(i, 5)
    out = [f"Rata-rata jarak genuine **{g.mean():.3f}** vs impostor **{i.mean():.3f}** "
           f"(selisih {i.mean() - g.mean():.3f}).",
           f"Daya pisah (d′) = **{d:.2f}** → pemisahan {kualitas}."]
    if batas_g < batas_i:
        out.append(f"95% genuine ≤ {batas_g:.3f} dan 95% impostor ≥ {batas_i:.3f}: sebaran hampir tidak tumpang tindih.")
    else:
        out.append(f"Zona tumpang tindih sekitar **{batas_i:.3f}–{batas_g:.3f}**; "
                   "error terkonsentrasi di rentang ini.")
    return out


def insight_kandidat(kand):
    kand = kand.assign(selisih=(kand.FAR - kand.FRR).abs(), total=kand.FAR + kand.FRR)
    seimbang = kand.loc[kand.total.idxmin()]
    out = [f"Kandidat paling seimbang (FAR+FRR terkecil): **{seimbang.threshold:.3f}** "
           f"(FAR {seimbang.FAR*100:.2f}%, FRR {seimbang.FRR*100:.2f}%)."]
    ketat = kand[kand.FRR <= 0.10]
    if len(ketat):
        r = ketat.loc[ketat.FAR.idxmin()]
        out.append(f"Jika FRR dibatasi ≤ 10%, FAR terendah ada di **{r.threshold:.3f}** "
                   f"(FAR {r.FAR*100:.2f}%, FRR {r.FRR*100:.2f}%).")
    else:
        out.append("Tidak ada kandidat dengan FRR ≤ 10%.")
    return out


def insight_kondisi(tbl):
    t = tbl.loc[tbl["EER (%)"].idxmax()]; b = tbl.loc[tbl["EER (%)"].idxmin()]
    geser = tbl.threshold_EER.max() - tbl.threshold_EER.min()
    out = [f"EER tertinggi: **{t.kelompok} | {t.cahaya}** ({t['EER (%)']:.2f}%); "
           f"terendah: **{b.kelompok} | {b.cahaya}** ({b['EER (%)']:.2f}%).",
           f"Threshold EER bergeser **{geser:.3f}** antar kondisi"
           + (" → satu threshold tunggal cukup stabil." if geser <= 0.05
              else " → pertimbangkan threshold per kondisi atau margin keamanan.")]
    per_cahaya = tbl.groupby("cahaya")["EER (%)"].mean()
    if len(per_cahaya) == 2:
        out.append(f"Rata-rata EER terang {per_cahaya.get('terang', float('nan')):.2f}% "
                   f"vs gelap {per_cahaya.get('gelap', float('nan')):.2f}%.")
    return out


def insight_data(df):
    ringkas = df.groupby(["grup", "cahaya"])["id"].agg(gambar="size", siswa="nunique")
    kecil = ringkas.gambar.idxmin(); besar = ringkas.gambar.idxmax()
    return [f"Total **{len(df)}** gambar dari **{df['id'].nunique()}** siswa.",
            f"Sel terbesar: {besar[0]} | {besar[1]} ({ringkas.gambar[besar]} gambar); "
            f"terkecil: {kecil[0]} | {kecil[1]} ({ringkas.gambar[kecil]} gambar, {ringkas.siswa[kecil]} siswa).",
            "Sel dengan gambar/siswa sedikit membuat EER kelompok itu kurang stabil."]


def tampil_insight(baris, judul="Insight"):
    st.markdown(f"**{judul}**\n\n" + "\n".join(f"- {x}" for x in baris))


# ---------------- sidebar (bagian 1: pilihan data & filter) ----------------
with st.sidebar:
    st.header("Pengaturan")

    st.subheader("Dataset")
    pilihan = st.radio("Sumber data", ["IMSFD", "Data Wajah TI", "Bandingkan keduanya"],
                       help="IMSFD = dataset utama. Data TI = data webcam 7 mahasiswa, dipakai sebagai "
                            "validasi eksternal (eksploratif), bukan dasar tunggal penentuan threshold.")

    st.subheader("Filter")
    grup = st.selectbox("Kelompok", GRUP_SIDEBAR)
    cahaya = st.selectbox("Kondisi cahaya", ["Semua", "terang", "gelap", "lintas (terang↔gelap)"])

# ---------------- muat data ----------------
terpilih = {"IMSFD": ["IMSFD"], "Data Wajah TI": ["Data Wajah TI"],
            "Bandingkan keduanya": ["IMSFD", "Data Wajah TI"]}[pilihan]

data = {}
for nama in terpilih:
    try:
        if nama == "IMSFD":
            if not IMSFD_PATH.exists():
                st.error(f"Belum ada {IMSFD_PATH}. Ekstrak lewat web/extract.html "
                         "atau jalankan analysis/make_synthetic.py (data uji)."); st.stop()
            data[nama] = siapkan_imsfd(str(IMSFD_PATH))
        else:
            if not TI_PATH.exists():
                st.error(f"Belum ada {TI_PATH}. Jalankan analysis/ti_extract.py atau letakkan "
                         "file descriptor Data TI di lokasi tersebut."); st.stop()
            data[nama] = siapkan_ti(str(TI_PATH))
    except (FileNotFoundError, ValueError, KeyError) as e:
        st.error(f"{nama}: {e}"); st.stop()

# ---------------- peringatan data ----------------
for nama, (df, pairs, t_cahaya, kosong) in data.items():
    if kosong:
        st.warning(f"[{nama}] {len(kosong)} id tidak dikenali kelompoknya (dibuang): {kosong[:5]}")
    if nama == "IMSFD":
        if df["id"].nunique() != C.EXPECTED_IDENTITAS:
            st.warning(f"[IMSFD] Jumlah identitas {df['id'].nunique()} (seharusnya {C.EXPECTED_IDENTITAS}). "
                       "Cek struktur folder/label.")
        for gname, n in df.groupby("grup")["id"].nunique().items():
            if n < C.MIN_SISWA_PER_KELOMPOK:
                st.warning(f"[IMSFD] Kelompok '{gname}' hanya {n} siswa: hasil kurang stabil.")
    else:
        st.info(f"[Data TI] {df['id'].nunique()} orang. Jumlah subjek terbatas: hasil bersifat eksploratif "
                "dan dipakai sebagai validasi eksternal terhadap IMSFD.")

# ---------------- hitung per dataset ----------------
hasil = {}
for nama, (df, pairs, t_cahaya, kosong) in data.items():
    gen, imp = pisah(filter_pairs(pairs, grup, cahaya))
    if len(gen) == 0 or len(imp) == 0:
        st.warning(f"[{nama}] Tidak ada pasangan genuine/impostor untuk filter ini."); continue
    kurva = sweep(gen, imp, TS)
    t_eer, eer = cari_eer(kurva)
    hasil[nama] = dict(df=df, pairs=pairs, t_cahaya=t_cahaya, gen=gen, imp=imp,
                       kurva=kurva, t_eer=t_eer, eer=eer)
if not hasil:
    st.error("Tidak ada data yang bisa dianalisis untuk filter ini."); st.stop()

# ---------------- sidebar (bagian 2: threshold uji) ----------------
ref = "IMSFD" if "IMSFD" in hasil else next(iter(hasil))
thr_opt = float(round(hasil[ref]["t_eer"], 3))
with st.sidebar:
    st.subheader("Threshold uji")
    mode_thr = st.radio("Mode", ["Optimal (EER)", "Manual"],
                        help="Optimal = titik potong kurva FAR dan FRR (Equal Error Rate).")
    if mode_thr.startswith("Optimal"):
        thr = thr_opt
        st.success(f"Threshold optimal: **{thr:.3f}**")
        st.caption(f"Dihitung otomatis dari data {ref} pada filter yang dipilih. Pada titik ini "
                   "FAR ≈ FRR, jadi kesalahan salah-terima dan salah-tolak seimbang.")
    else:
        thr = st.slider("Threshold manual", 0.10, 1.00,
                        float(np.clip(round(thr_opt / 0.005) * 0.005, 0.10, 1.00)), 0.005)
        st.caption(f"Patokan optimal saat ini: **{thr_opt:.3f}**. Geser lebih kecil = lebih ketat "
                   "(FAR turun, FRR naik); lebih besar = lebih longgar (FAR naik, FRR turun).")

# ---------------- ringkasan metrik ----------------
for nama, h in hasil.items():
    far_t, frr_t = far_frr(h["gen"], h["imp"], thr)
    h["far_t"], h["frr_t"] = far_t, frr_t
    if len(hasil) > 1:
        st.subheader(nama)
    c = st.columns(7)
    c[0].metric("Gambar", len(h["df"])); c[1].metric("Siswa", h["df"]["id"].nunique())
    c[2].metric("Genuine", f"{len(h['gen']):,}"); c[3].metric("Impostor", f"{len(h['imp']):,}")
    c[4].metric("EER", f"{h['eer']*100:.2f}%", f"threshold {h['t_eer']:.3f}", delta_color="off")
    c[5].metric(f"FAR @ {thr:.3f}", f"{far_t*100:.2f}%")
    c[6].metric(f"FRR @ {thr:.3f}", f"{frr_t*100:.2f}%")

if len(hasil) > 1:
    st.markdown("**Perbandingan dataset**")
    ring = pd.DataFrame([{"Dataset": n, "Threshold EER": h["t_eer"], "EER (%)": h["eer"] * 100,
                          f"FAR@{thr:.3f} (%)": h["far_t"] * 100, f"FRR@{thr:.3f} (%)": h["frr_t"] * 100}
                         for n, h in hasil.items()])
    st.dataframe(ring.round(3), hide_index=True)
    sel = max(h["t_eer"] for h in hasil.values()) - min(h["t_eer"] for h in hasil.values())
    st.write(f"Selisih threshold EER antar dataset: **{sel:.3f}**")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Kurva FAR vs FRR", "Distribusi jarak", "Kandidat threshold", "3 kelompok × terang/gelap", "Data"])

# ---- tab 1
with tab1:
    cols = st.columns(len(hasil))
    for col, (nama, h) in zip(cols, hasil.items()):
        with col:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            plot_kurva(ax, h["kurva"], h["t_eer"], h["eer"], thr, f"{nama} | {grup} | {cahaya}")
            ax.legend(); st.pyplot(fig); plt.close(fig)
            tampil_insight(insight_kurva(h, thr))

# ---- tab 2
with tab2:
    cols = st.columns(len(hasil))
    for col, (nama, h) in zip(cols, hasil.items()):
        with col:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.hist(h["gen"], bins=50, alpha=0.6, density=True, label="Genuine")
            ax.hist(h["imp"], bins=50, alpha=0.6, density=True, label="Impostor")
            ax.axvline(h["t_eer"], ls="--", c="k", label="Threshold EER")
            ax.axvline(thr, ls=":", c="red", label="Threshold uji")
            ax.set_title(nama, fontsize=10)
            ax.set_xlabel("Euclidean Distance"); ax.set_ylabel("Densitas"); ax.legend()
            st.pyplot(fig); plt.close(fig)
            tampil_insight(insight_distribusi(h))

# ---- tab 3
with tab3:
    for nama, h in hasil.items():
        if len(hasil) > 1:
            st.markdown(f"**{nama}**")
        kand = sweep(h["gen"], h["imp"], C.KANDIDAT_THRESHOLD)
        st.dataframe((kand.assign(FAR=kand.FAR * 100, FRR=kand.FRR * 100)
                      .rename(columns={"FAR": "FAR (%)", "FRR": "FRR (%)"})).round(3), hide_index=True)
        tampil_insight(insight_kandidat(kand))

# ---- tab 4
with tab4:
    for nama, h in hasil.items():
        if len(hasil) > 1:
            st.markdown(f"### {nama}")
        fig, axs = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
        baris = []
        for r, ch in enumerate(CAHAYA_URUT):
            for k, gr in enumerate(GRUP_URUT):
                g, i = pisah(subset_kondisi(subset_kondisi(h["pairs"], "grup", gr), "cahaya", ch))
                if len(g) == 0 or len(i) == 0:
                    axs[r, k].set_title(f"{gr} | {ch}: tidak ada data", fontsize=10); continue
                kv = sweep(g, i, TS); te, ee = cari_eer(kv)
                plot_kurva(axs[r, k], kv, te, ee, judul=f"{gr} | {ch}")
                axs[r, k].legend(fontsize=7)
                fa, fr = far_frr(g, i, thr)
                baris.append({"kelompok": gr, "cahaya": ch, "n_genuine": len(g), "n_impostor": len(i),
                              "threshold_EER": te, "EER (%)": ee * 100,
                              f"FAR@{thr:.3f} (%)": fa * 100, f"FRR@{thr:.3f} (%)": fr * 100})
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        tbl = pd.DataFrame(baris)
        if len(tbl):
            st.dataframe(tbl.round(3), hide_index=True)
            tampil_insight(insight_kondisi(tbl))

# ---- tab 5
with tab5:
    for nama, h in hasil.items():
        if len(hasil) > 1:
            st.markdown(f"### {nama}")
        if h["t_cahaya"] is not None:
            st.write(f"Cahaya dilabel otomatis dari brightness, ambang = **{h['t_cahaya']:.1f}**")
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.hist(h["df"]["brightness"], bins=50); ax.axvline(h["t_cahaya"], c="red", ls="--")
            ax.set_xlabel("Brightness area tengah wajah (0-255)"); st.pyplot(fig); plt.close(fig)
        st.dataframe(h["df"].groupby(["grup", "cahaya"])["id"].agg(gambar="size", siswa="nunique").reset_index(),
                     hide_index=True)
        tampil_insight(insight_data(h["df"]))