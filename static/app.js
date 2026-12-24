// CodeGrill front end: talks to the FastAPI backend with fetch(), and adds voice with the browser's speech APIs.
const $ = (id) => document.getElementById(id);
let sessionId = null;

// ---------- helpers ----------
async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : {});
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || "Something went wrong");
  return data;
}

// AI text is untrusted: insert it as plain text (no HTML injection), then style `code` safely.
function safeText(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML.replace(/`([^`]+)`/g, "<code>$1</code>");
}

const now = () => new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

function add(className, html) {
  const el = document.createElement("div");
  el.className = className;
  el.innerHTML = html;
  $("chat").appendChild(el);
  $("chat").scrollTop = $("chat").scrollHeight;
  return el;
}

const scoreClass = (s) => (s >= 7 ? "good" : s >= 4 ? "mid" : "bad");
function show(screen) {
  for (const id of ["setup", "interview", "report"]) $(id).classList.toggle("hidden", id !== screen);
}

// ================= VOICE =================
// Text-to-speech (TTS): the browser reads the interviewer's question aloud.
let voiceOn = localStorage.getItem("voiceOn") !== "false";
function updateVoiceButton() {
  $("voice-toggle").classList.toggle("off", !voiceOn);
  $("voice-toggle").textContent = voiceOn ? "🔊" : "🔇";
  $("voice-toggle").title = voiceOn ? `Voice on${bestVoice ? ": " + bestVoice.name : ""}` : "Voice off";
}
$("voice-toggle").onclick = () => {
  voiceOn = !voiceOn; localStorage.setItem("voiceOn", voiceOn);
  if (!voiceOn) speechSynthesis.cancel();
  updateVoiceButton();
};
// Pick the most natural-sounding voice the browser offers. Neural voices are named "Natural" / "Online"
// (Edge) or "Google ..." (Chrome); the old built-in Windows voices are the robotic ones.
let bestVoice = null;
function pickVoice() {
  const voices = speechSynthesis.getVoices().filter((v) => v.lang.startsWith("en"));
  const rank = (v) =>
    (/natural/i.test(v.name) ? 100 : 0) + (/online/i.test(v.name) ? 50 : 0) +
    (/google/i.test(v.name) ? 40 : 0) + (/(aria|jenny|guy|neerja|prabhat|sonia|ryan)/i.test(v.name) ? 20 : 0) +
    (v.lang === "en-IN" ? 5 : v.lang === "en-US" ? 4 : 0) - (v.localService ? 10 : 0);
  bestVoice = voices.sort((a, b) => rank(b) - rank(a))[0] || null;
}
if ("speechSynthesis" in window) { pickVoice(); speechSynthesis.onvoiceschanged = pickVoice; }  // voices load late

let interviewOver = false;   // once the report is shown, nothing should speak or listen any more

function speak(text) {
  if (interviewOver || !voiceOn || !("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const clean = text.replace(/`/g, "").replace(/_/g, " ").replace(/\(\)/g, "");  // read code names naturally
  const u = new SpeechSynthesisUtterance(clean);
  if (bestVoice) { u.voice = bestVoice; u.lang = bestVoice.lang; }
  u.rate = 1.15;    // a little faster than default: sounds like a person, not an announcement
  u.pitch = 1.0;
  speechSynthesis.speak(u);
}

// Speech-to-text (STT): the browser turns your voice into text in the answer box.
const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognizer = null, listening = false, baseText = "";
if (!Recognition) {
  $("mic-btn").classList.add("hidden");          // e.g. Firefox: no built-in speech recognition
} else {
  recognizer = new Recognition();
  recognizer.continuous = true;                  // keep listening through pauses
  recognizer.interimResults = true;              // show words live while you speak
  recognizer.lang = navigator.language || "en-US";
  recognizer.onresult = (e) => {
    let heard = "";
    for (let i = 0; i < e.results.length; i++) heard += e.results[i][0].transcript;
    $("answer").value = (baseText + " " + heard).trim();
  };
  recognizer.onend = () => setListening(false);
  recognizer.onerror = (e) => { $("mic-status").textContent = `Microphone: ${e.error}`; };
}
function setListening(on) {
  listening = on;
  $("mic-btn").classList.toggle("recording", on);
  $("mic-status").textContent = on ? "● Listening… click the mic again to stop" : "";
}
$("mic-btn").onclick = () => {
  if (listening) { recognizer.stop(); return; }
  speechSynthesis.cancel();                       // stop the interviewer talking while you answer
  baseText = $("answer").value;
  recognizer.start();
  setListening(true);
};

// ================= SCREEN 1: indexing =================
async function loadRepos() {
  const repos = await api("/api/repos");
  $("repo-list-wrap").classList.toggle("hidden", repos.length === 0);
  $("repo-list").innerHTML = "";
  for (const r of repos) {
    const b = document.createElement("button");
    b.className = "repo"; b.type = "button";
    b.innerHTML = `<span>${safeText(r)}</span><span>Start interview →</span>`;
    b.onclick = () => startInterview(r);
    $("repo-list").appendChild(b);
  }
}

$("index-form").onsubmit = async (e) => {
  e.preventDefault();
  const btn = e.submitter; btn.disabled = true; btn.textContent = "Indexing…";
  const log = $("index-log"); log.classList.remove("hidden"); log.textContent = "Starting…";
  try {
    const { job_id } = await api("/api/index", { url: $("repo-url").value });
    while (true) {                                   // poll for progress every second
      await new Promise((r) => setTimeout(r, 1000));
      const job = await api(`/api/index/${job_id}`);
      log.textContent = job.log.join("\n"); log.scrollTop = log.scrollHeight;
      if (job.error) throw new Error(job.error);
      if (job.done) { await startInterview(job.repo); break; }
    }
  } catch (err) {
    log.textContent += `\n${err.message}`;
  } finally { btn.disabled = false; btn.textContent = "Index repository"; }
};

// ================= SCREEN 2: interview =================
async function startInterview(repo) {
  show("interview"); updateVoiceButton();
  $("repo-name").textContent = repo; $("chat").innerHTML = "";
  setBusy(true);
  try {
    const data = await api("/api/interview", { repo });
    sessionId = data.session_id;
    render(data.events);
  } catch (err) { add("error", safeText(err.message)); }
  setBusy(false);
}

function setBusy(busy) {
  $("send-btn").disabled = busy || interviewOver; $("answer").disabled = busy || interviewOver;
  document.querySelector(".thinking")?.remove();
  if (busy) add("thinking", "<i></i><i></i><i></i>");
  else $("answer").focus();
}

function render(events) {
  const ending = events.some((ev) => ev.type === "report");   // don't read out questions if we're about to finish
  for (const ev of events) {
    if (ev.type === "search") add("trace", `Searched the code: ${ev.found.map(safeText).join(", ")}`);
    if (ev.type === "question") {
      add("msg ai", safeText(ev.text));
      add("meta", `Interviewer · Question ${ev.number} of ${ev.total} · ${now()}`);
      $("progress-bar").style.width = `${((ev.number - 1) / ev.total) * 100}%`;
      $("progress-text").textContent = `Question ${ev.number} of ${ev.total}`;
      if (!ending) speak(ev.text);
    }
    if (ev.type === "grade")
      add("grade", `<span class="badge ${scoreClass(ev.score)}">${ev.score}/10</span><span>${safeText(ev.reason)}</span>`);
    if (ev.type === "error") add("error", safeText(ev.message));
    if (ev.type === "report") showReport(ev);
  }
}

async function sendAnswer(text) {
  if (listening) recognizer.stop();
  add("msg me", safeText(text));
  add("meta right", `You · ${now()}`);
  $("answer").value = "";
  setBusy(true);
  try { render((await api(`/api/interview/${sessionId}/answer`, { text })).events); }
  catch (err) { add("error", safeText(err.message)); }
  setBusy(false);
}

$("answer-form").onsubmit = (e) => {
  e.preventDefault();
  const text = $("answer").value.trim();
  if (text) sendAnswer(text);
};
$("answer").onkeydown = (e) => { if (e.key === "Enter" && e.ctrlKey) $("answer-form").requestSubmit(); };
$("quit-btn").onclick = () => sendAnswer("quit");

// ================= SCREEN 3: report =================
function showReport(r) {
  $("progress-bar").style.width = "100%";
  interviewOver = true;
  if (listening) recognizer.stop();                          // turn the mic off
  $("send-btn").disabled = true; $("answer").disabled = true; $("mic-btn").disabled = true;
  speechSynthesis.cancel();
  setTimeout(() => speechSynthesis.cancel(), 300);          // some browsers ignore the first cancel
  const overall = r.overall ?? 0;
  const color = `var(--${scoreClass(overall)})`;
  $("report").innerHTML = `
    <div class="page-head"><h1>Interview report</h1>
      <p class="muted">Repository: ${safeText($("repo-name").textContent)} · ${new Date().toLocaleDateString()}</p></div>
    <div class="card report-top">
      <div class="ring" style="background: conic-gradient(${color} ${overall * 36}deg, var(--line) 0)">
        <div><p style="margin:0">${r.overall ?? "–"}<span>/10</span></p></div></div>
      <div><h3>Overall assessment</h3><div class="muted">${safeText(r.summary)}</div></div>
    </div>
    <div class="grid2">
      <div class="card"><h3>Strengths</h3><div class="muted">${safeText(r.strengths)}</div></div>
      <div class="card"><h3>To work on</h3><div class="muted">${safeText(r.weaknesses)}</div></div>
    </div>
    <div class="card"><h3>Question breakdown</h3>
      ${r.questions.map((q, i) => `
        <div class="q-row"><span class="badge ${scoreClass(q.score)}">${q.score}/10</span>
          <div><div>${i + 1}. ${safeText(q.question)}</div>
          ${q.missing ? `<div class="missing">To improve: ${safeText(q.missing)}</div>` : ""}</div></div>`).join("")}
    </div>
    <button class="btn primary" onclick="location.reload()">Start another interview</button>`;
  setTimeout(() => show("report"), 1200);
}

loadRepos();
