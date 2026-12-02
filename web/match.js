const MODEL_URL = "https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/";
const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), hasilEl = $("hasil");
let galeri = [];

$("thr").addEventListener("input", () => { $("thrVal").textContent = (+$("thr").value).toFixed(3); });

$("json").addEventListener("change", async (e) => {
  const data = JSON.parse(await e.target.files[0].text());
  galeri = data.map((d) => ({ id: d.id, descriptor: new Float32Array(d.descriptor) }));
  hasilEl.textContent = `Galeri: ${galeri.length} descriptor, ${new Set(galeri.map((g) => g.id)).size} id.`;
});

// 1:N, jarak Euclidean minimum ke descriptor enrollment
function cocokkan(desc) {
  let best = { id: null, d: Infinity };
  for (const g of galeri) {
    const d = faceapi.euclideanDistance(desc, g.descriptor);
    if (d < best.d) best = { id: g.id, d };
  }
  return best;
}

async function loop() {
  const det = await faceapi.detectSingleFace(video).withFaceLandmarks().withFaceDescriptor();
  overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
  if (det) {
    const thr = +$("thr").value;
    const m = galeri.length ? cocokkan(det.descriptor) : null;
    const cocok = !!m && m.d < thr;
    const label = !m ? "Muat descriptors.json dulu"
      : cocok ? `${m.id} (${m.d.toFixed(3)})` : `Tidak cocok (${m.d.toFixed(3)})`;
    new faceapi.draw.DrawBox(det.detection.box, { label, boxColor: cocok ? "green" : "red" }).draw(overlay);
    faceapi.draw.drawFaceLandmarks(overlay, det);
    if (m) hasilEl.textContent = `Terdekat: ${m.id} | jarak ${m.d.toFixed(3)} | threshold ${thr.toFixed(3)} | ${cocok ? "DITERIMA" : "DITOLAK"}`;
  }
  requestAnimationFrame(loop);
}

$("kamera").addEventListener("click", async () => {
  await faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URL);
  await faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL);
  await faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL);
  video.srcObject = await navigator.mediaDevices.getUserMedia({ video: true });
  await video.play();
  overlay.width = video.videoWidth; overlay.height = video.videoHeight;
  loop();
});
