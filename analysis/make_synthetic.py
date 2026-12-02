"""Data SINTETIS hanya untuk menguji pipeline"""
import json
import numpy as np
import config as C

rng = np.random.default_rng(C.SEED)
N_SISWA, FOTO_PER_KONDISI = 24, 20
NOISE = {("terang", "frontal"): 0.025, ("terang", "miring"): 0.035,
         ("gelap", "frontal"): 0.035, ("gelap", "miring"): 0.045}

data = []
for s in range(N_SISWA):
    base = rng.normal(0, np.sqrt(0.5 / 128), 128)
    for (cahaya, sudut), sigma in NOISE.items():
        for n in range(FOTO_PER_KONDISI):
            vec = base + rng.normal(0, sigma, 128)
            if sudut == "miring":   # IMSFD tidak punya label sudut: pakai 2 kondisi cahaya saja
                continue
            bright = rng.normal(150 if cahaya == "terang" else 70, 15)
            data.append({"id": f"A1/{s:03d}", "cahaya": "na", "sudut": "na", "file": f"frame_{cahaya}_{n:04d}.jpg",
                         "brightness": float(bright), "descriptor": vec.tolist()})

C.DESCRIPTOR_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(C.DESCRIPTOR_PATH, "w") as f:
    json.dump(data, f)
print(f"Tersimpan {len(data)} descriptor sintetis -> {C.DESCRIPTOR_PATH}")

import pandas as pd
GR = [("L", "tidak"), ("P", "tidak"), ("P", "ya")]
pd.DataFrame([{"id": f"A1/{s:03d}", "gender": GR[s % 3][0], "hijab": GR[s % 3][1]} for s in range(N_SISWA)]) \
  .to_csv(C.LABEL_PATH, index=False)
print(f"Label sintetis -> {C.LABEL_PATH}")
