import json
import numpy as np
import pandas as pd


def muat_descriptor(path):
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame(json.load(f))


def beri_label_cahaya(df, ambang=None):
    """Isi cahaya 'na' dari brightness (luminans area tengah wajah, 0-255). Return (df, ambang terpakai)."""
    if "brightness" not in df or not df["cahaya"].eq("na").any():
        return df, None
    df = df.copy()
    t = float(df["brightness"].median()) if ambang is None else float(ambang)
    na = df["cahaya"].eq("na")
    df.loc[na, "cahaya"] = np.where(df.loc[na, "brightness"] >= t, "terang", "gelap")
    return df, t


def gabung_label(df, label_path):
    """Tambah kolom grup dari labels_identitas.csv. Buat template bila belum ada."""
    if not label_path.exists():
        label_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": sorted(df["id"].unique()), "gender": "", "hijab": ""}).to_csv(label_path, index=False)
        raise FileNotFoundError(f"Template dibuat: {label_path}\nIsi gender (L/P) dan hijab (ya/tidak), lalu jalankan ulang.")
    lab = pd.read_csv(label_path, dtype=str).fillna("")
    g, h = lab["gender"].str.strip().str.upper().str[:1], lab["hijab"].str.strip().str.lower()
    lab["grup"] = np.select(
        [g == "L", (g == "P") & h.isin(["ya", "y"]), (g == "P") & h.isin(["tidak", "t"])],
        ["Laki-laki", "Perempuan berhijab", "Perempuan tanpa hijab"], default="")
    peta = dict(zip(lab["id"], lab["grup"]))
    df = df.copy()
    df["grup"] = df["id"].map(peta).fillna("")
    kosong = sorted(df.loc[df["grup"] == "", "id"].unique())
    return df[df["grup"] != ""].reset_index(drop=True), kosong


def kurangi_near_duplicate(df, maks, seed=None):
    """Maks `maks` foto per (id, cahaya), diambil merata menurut urutan nama file."""
    df = df.sort_values(["id", "cahaya", "file"]).reset_index(drop=True)
    keep = []
    for idx in df.groupby(["id", "cahaya"]).indices.values():
        idx = np.sort(idx)
        if len(idx) > maks:
            idx = idx[np.linspace(0, len(idx) - 1, maks).round().astype(int)]
        keep.extend(idx.tolist())
    return df.iloc[sorted(keep)].reset_index(drop=True)


def bangun_pasangan(df, max_impostor, seed, kolom=("cahaya", "sudut", "grup"), max_gambar=4000):
    """Euclidean Distance semua pasangan, label genuine/impostor + kondisi tiap sisi."""
    n = len(df)
    if n > max_gambar:
        raise ValueError(f"{n} gambar > {max_gambar}: all-pairs terlalu besar. Perbesar stride di extract.html atau kecilkan MAX_FOTO_PER_KONDISI.")
    D = np.array(df["descriptor"].tolist(), dtype=np.float64)
    sq = (D ** 2).sum(1)
    jarak = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * D @ D.T, 0))
    ids = pd.factorize(df["id"])[0]
    i, j = np.triu_indices(n, k=1)
    gen = ids[i] == ids[j]
    imp = np.flatnonzero(~gen)
    if len(imp) > max_impostor:
        imp = np.random.default_rng(seed).choice(imp, max_impostor, replace=False)
    sel = np.sort(np.concatenate([np.flatnonzero(gen), imp]))
    i, j = i[sel], j[sel]
    out = pd.DataFrame({"distance": jarak[i, j].astype(np.float32), "genuine": gen[sel]})
    for k in kolom:
        if k in df:
            kode, uniq = pd.factorize(df[k])
            out[f"{k}_i"] = pd.Categorical.from_codes(kode[i], categories=uniq)
            out[f"{k}_j"] = pd.Categorical.from_codes(kode[j], categories=uniq)
    return out.reset_index(drop=True)


def subset_kondisi(pairs, kolom, nilai):
    """Pasangan di mana kedua gambar memiliki kondisi yang sama."""
    m = (pairs[f"{kolom}_i"] == nilai) & (pairs[f"{kolom}_j"] == nilai)
    return pairs[m]
