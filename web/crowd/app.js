// 手機錄製試辦版：錄好的影片在瀏覽器裡用 MediaPipe 抽關鍵點，只上傳座標（格式與 src/aslcv/keypoints.py 相同）。
// 用 <input type=file> 錄影或選影片，不需要 getUserMedia，所以伺服器不必是 HTTPS。
// iPhone：網頁先載入模型再開相機，會因記憶體不足被 Safari 重新載入（issue #49），
// 所以模型改成選好影片後才載入、分析完就關掉；也不用 capture，讓使用者可以從照片圖庫選。
import { FilesetResolver, HandLandmarker, PoseLandmarker }
  from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const MP_VERSION = "tasks-vision@0.10.14";
const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const FPS = 30;          // 依時間每秒取 30 幀
const MAX_SECONDS = 20;  // 伺服器上限 600 幀
const token = new URLSearchParams(location.search).get("t") || "";
const $ = (id) => document.getElementById(id);
let hand, pose, lastTs = 0;

function status(msg, cls = "") { $("status").textContent = msg; $("status").className = cls; }

function remember(key, el, prop = "value") {
  try { const v = localStorage.getItem(key); if (v !== null) el[prop] = prop === "checked" ? v === "1" : v; } catch {}
  el.addEventListener("change", () => {
    try { localStorage.setItem(key, prop === "checked" ? (el.checked ? "1" : "0") : el.value); } catch {}
  });
}

async function makeLandmarkers() {
  const fs = await FilesetResolver.forVisionTasks(WASM);
  const make = (delegate) => Promise.all([
    HandLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath: "models/hand_landmarker.task", delegate },
      runningMode: "VIDEO", numHands: 2 }),
    PoseLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath: "models/pose_landmarker_full.task", delegate },
      runningMode: "VIDEO" }),
  ]);
  try { [hand, pose] = await make("GPU"); } catch { [hand, pose] = await make("CPU"); }
}

function withTimeout(p, ms, msg) {
  let id;
  return Promise.race([p, new Promise((_, bad) => { id = setTimeout(() => bad(new Error(msg)), ms); })])
    .finally(() => clearTimeout(id));
}

function seek(video, t) {
  return withTimeout(new Promise((resolve) => {
    video.addEventListener("seeked", resolve, { once: true });
    video.currentTime = t;
  }), 5000, "影片跳幀卡住（5 秒），請重試或改用電腦上傳");
}

async function extract(file) {
  const video = document.createElement("video");
  video.muted = true; video.playsInline = true; video.preload = "auto";
  // iOS Safari 對沒放進頁面的 video 常常不載入，所以放進頁面但看不到
  video.style.cssText = "position:fixed;left:0;top:0;width:2px;height:2px;opacity:0;pointer-events:none";
  document.body.appendChild(video);
  video.src = URL.createObjectURL(file);
  video.load();
  await withTimeout(new Promise((ok, bad) => { video.onloadeddata = ok; video.onerror = () => bad(new Error("無法讀取影片")); }),
    15000, "讀不到影片（15 秒），請改用相機 App 錄好再從照片圖庫選");
  if (!isFinite(video.duration) || video.duration > MAX_SECONDS) throw new Error(`影片太長（上限 ${MAX_SECONDS} 秒），一段只比一個詞`);
  const n = Math.floor(video.duration * FPS);
  const hands = [], scores = [], poses = [];
  const nanHand = () => Array.from({ length: 21 }, () => [null, null, null]);
  for (let i = 0; i < n; i++) {
    await seek(video, Math.min(i / FPS + 1e-3, video.duration));
    const ts = (lastTs = Math.max(lastTs + 1, Math.round(performance.now())));
    const hr = hand.detectForVideo(video, ts), pr = pose.detectForVideo(video, ts);
    const h = [nanHand(), nanHand()], s = [0, 0];
    const cats = hr.handedness || hr.handednesses || [];
    hr.landmarks.forEach((lms, k) => {
      const c = cats[k] && cats[k][0]; if (!c) return;
      const slot = c.categoryName === "Left" ? 0 : 1;  // 與 keypoints.py 的 SLOT 相同
      if (c.score > s[slot]) { h[slot] = lms.map((p) => [p.x, p.y, p.z]); s[slot] = c.score; }
    });
    const p = pr.landmarks && pr.landmarks[0]
      ? pr.landmarks[0].map((q) => [q.x, q.y, q.z, q.visibility ?? null])
      : Array.from({ length: 33 }, () => [null, null, null, null]);
    hands.push(h); scores.push(s); poses.push(p);
    if (i % 10 === 0) status(`分析中… ${i}/${n} 幀（影片不會上傳）`);
  }
  URL.revokeObjectURL(video.src);
  video.remove();
  const handRate = hands.filter((h) => h[0][0][0] !== null || h[1][0][0] !== null).length / Math.max(n, 1);
  return { hands, hand_score: scores, pose: poses, fps: FPS, size: [video.videoWidth, video.videoHeight], handRate, n };
}

async function onFile() {
  const file = $("file").files[0];
  $("file").value = "";
  if (!file) return;
  const code = $("code").value.trim();
  if (!$("consent").checked) return status("請先勾選同意", "bad");
  if (!/^[A-Za-z0-9_-]{1,32}$/.test(code)) return status("代號只能用英數字、底線、減號", "bad");
  $("pick").style.pointerEvents = "none";
  try {
    if (!hand) {
      status("載入辨識模型中（約 10～30 秒）…");
      await makeLandmarkers();
    }
    const r = await extract(file);
    if (r.handRate < 0.2) throw new Error(`只有 ${Math.round(r.handRate * 100)}% 的幀看到手，請讓雙手留在畫面內重錄`);
    status("上傳關鍵點中…");
    const { handRate, n, ...kp } = r;
    const res = await fetch("api/upload", {
      method: "POST", headers: { "Content-Type": "application/json", "X-Crowd-Token": token },
      body: JSON.stringify({ ...kp, consent: true, contributor: code, word: $("word").value,
        client: navigator.userAgent, mediapipe_js: MP_VERSION }),
    });
    const body = await res.json();
    if (!res.ok) throw new Error(body.error || `上傳失敗（${res.status}）`);
    status(`✓ 已收到「${$("word").value}」：${n} 幀，${Math.round(handRate * 100)}% 看到手。\n可以選下一個詞繼續錄。`, "good");
  } catch (e) {
    status(`✗ ${e.message}`, "bad");
  } finally {
    // 分析完就關掉模型釋放記憶體，下次開相機才不會讓 Safari 重新載入網頁
    try { hand && hand.close(); pose && pose.close(); } catch {}
    hand = pose = null;
    $("pick").style.pointerEvents = "";
  }
}

async function main() {
  remember("crowd_code", $("code")); remember("crowd_consent", $("consent"), "checked");
  const res = await fetch("api/words", { headers: { "X-Crowd-Token": token } });
  if (!res.ok) return status("通行碼錯誤或過期，請向組員索取新的連結", "bad");
  for (const w of (await res.json()).words) $("word").add(new Option(w.toUpperCase(), w));
  remember("crowd_word", $("word"));
  const show = () => { $("wordBig").textContent = $("word").value.toUpperCase(); };
  $("word").addEventListener("change", show); show();
  $("file").addEventListener("change", onFile);
  status("準備好了：選詞 → 按「錄影或選影片並上傳」（選好影片後才會載入辨識模型）。");
}

main().catch((e) => status(`✗ ${e.message}`, "bad"));
