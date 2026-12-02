const MODEL_URL = "https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/";
const logEl = document.getElementById("log");
const btn = document.getElementById("unduh");
const hasil = [];
const log = (t) => { logEl.textContent += t + "\n"; };

async function muatModel() {
  await faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URL);
  await faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL);
  await faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL);
  log("Model dimuat.");
}

function parseMeta(file) {
  const parts = file.webkitRelativePath.split("/");
  const id = parts.slice(1, -1).join("/") || "tanpa-id";   // folder di bawah root yang dipilih
  const [c, s] = file.name.replace(/\.[^.]+$/, "").toLowerCase().split("_");
  return {
    id,
    cahaya: ["terang", "gelap"].includes(c) ? c : "na",     // "na" -> dilabel dari brightness di Python
    sudut: ["frontal", "miring"].includes(s) ? s : "na",
    file: file.name,
  };
}

// Ambil tiap stride-th file per siswa (urut nama file ~ urutan frame video)
function ambilSampel(files, stride) {
  const urut = [...files].sort((a, b) =>
    a.webkitRelativePath.localeCompare(b.webkitRelativePath, undefined, { numeric: true }));
  const per = new Map();
  for (const f of urut) {
    const id = parseMeta(f).id;
    if (!per.has(id)) per.set(id, []);
    per.get(id).push(f);
  }
  return [...per.values()].flatMap((arr) => arr.filter((_, k) => k % stride === 0));
}

// Rata-rata luminans area tengah 50% gambar (kurangi bias warna hijab/rambut), skala 0-255
function brightness(img) {
  const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const x = c.getContext("2d", { willReadFrequently: true });
  x.drawImage(img, w * 0.25, h * 0.25, w * 0.5, h * 0.5, 0, 0, 64, 64);
  const d = x.getImageData(0, 0, 64, 64).data;
  let sum = 0;
  for (let k = 0; k < d.length; k += 4) sum += 0.299 * d[k] + 0.587 * d[k + 1] + 0.114 * d[k + 2];
  return sum / (64 * 64);
}

// Wajah IMSFD sudah dipotong ketat: bila gagal, ulangi dengan margin abu-abu 30%
function beriMargin(img, r = 0.3) {
  const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
  const c = document.createElement("canvas");
  c.width = w * (1 + 2 * r); c.height = h * (1 + 2 * r);
  const x = c.getContext("2d");
  x.fillStyle = "#808080"; x.fillRect(0, 0, c.width, c.height);
  x.drawImage(img, w * r, h * r);
  return c;
}

async function deteksi(img) {
  let det = await faceapi.detectSingleFace(img).withFaceLandmarks().withFaceDescriptor();
  if (det) return { det, sumber: img, margin: false };
  const c = beriMargin(img);
  det = await faceapi.detectSingleFace(c).withFaceLandmarks().withFaceDescriptor();
  return { det, sumber: c, margin: true };
}

function gambarPreview(src, det) {
  const cv = document.getElementById("preview");
  cv.width = src.naturalWidth || src.width; cv.height = src.naturalHeight || src.height;
  cv.getContext("2d").drawImage(src, 0, 0);
  faceapi.draw.drawDetections(cv, det);
  faceapi.draw.drawFaceLandmarks(cv, det);
}

document.getElementById("folder").addEventListener("change", async (e) => {
  hasil.length = 0;
  logEl.textContent = "";
  await muatModel();
  const semua = [...e.target.files].filter((f) => f.type.startsWith("image/"));
  const stride = Math.max(1, parseInt(document.getElementById("stride").value) || 1);
  const files = ambilSampel(semua, stride);
  log(`Total ${semua.length} gambar, dipakai ${files.length} (stride ${stride}).`);
  let gagal = 0, margin = 0;
  for (const [i, f] of files.entries()) {
    const img = await faceapi.bufferToImage(f);
    const r = await deteksi(img);
    if (!r.det) { gagal++; log(`[GAGAL] ${f.webkitRelativePath}: wajah tidak terdeteksi`); continue; }
    if (r.margin) margin++;
    gambarPreview(r.sumber, r.det);
    hasil.push({ ...parseMeta(f), brightness: brightness(img), descriptor: Array.from(r.det.descriptor) });
    if (i % 25 === 0) log(`[${i + 1}/${files.length}] ${f.webkitRelativePath}`);
  }
  log(`Selesai: ${hasil.length} descriptor | gagal ${gagal} | pakai margin ${margin}.`);
  btn.disabled = hasil.length === 0;
});

btn.addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(hasil)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "descriptors.json";
  a.click();
});
