// PlainMed front end. The model itself runs on the Hugging Face Space
// ecooley/PlainMed (ZeroGPU); this page calls its Gradio API endpoint /rewrite.
import { Client } from "https://cdn.jsdelivr.net/npm/@gradio/client@1.19.1/dist/index.min.js";

const SPACE = "ecooley/PlainMed";
let scaleMax = 20;

const $ = (id) => document.getElementById(id);
const source = $("source");
const go = $("go");
const statusEl = $("status");
const results = $("results");

let clientPromise = null;
function client() {
  // Connect once; reset on failure so the next click retries.
  clientPromise ??= Client.connect(SPACE).catch((err) => {
    clientPromise = null;
    throw err;
  });
  return clientPromise;
}

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", isError);
}

function parseGrades(summary) {
  const num = (label) => {
    const m = new RegExp(label + ":\\s*(-?[\\d.]+)").exec(summary || "");
    return m ? parseFloat(m[1]) : null;
  };
  return { orig: num("original"), tuned: num("fine-tuned"), base: num("base") };
}

function place(pinId, labelId, grade) {
  const pin = $(pinId);
  if (grade == null || Number.isNaN(grade)) {
    pin.hidden = true;
    return;
  }
  pin.hidden = false;
  $(labelId).textContent = grade.toFixed(1);
  const pct = (Math.max(0, grade) / scaleMax) * 100;
  pin.style.left = `${Math.max(4, Math.min(96, pct))}%`;
}

function friendlyError(err) {
  const msg = String(err?.message || err || "");
  if (/quota|ZeroGPU|exceeded/i.test(msg)) {
    return "Hugging Face limits how much GPU time each visitor gets per day, and this browser has used today's. Try again tomorrow, or sign in on the Hugging Face Space for more.";
  }
  if (/sleep|paused|building|not found|404|503/i.test(msg)) {
    return "The model is waking up or unavailable. Give it a minute and try again.";
  }
  return "Something went wrong reaching the model. Try again in a moment.";
}

async function rewrite() {
  const text = source.value.trim() || source.placeholder;
  if (!source.value.trim()) source.value = text;

  go.disabled = true;
  setStatus("Connecting to the model…");
  const slowTimer = setTimeout(
    () => setStatus("Waking the model on its GPU. The first request can take a minute…"),
    6000
  );

  try {
    const app = await client();
    setStatus("Rewriting…");
    const job = app.submit("/rewrite", { text });
    let data = null;
    for await (const msg of job) {
      if (msg.type === "status") {
        if (msg.stage === "error") throw new Error(msg.message || "error");
        if (msg.queue && msg.position > 0) setStatus(`In line behind ${msg.position} other request${msg.position === 1 ? "" : "s"}…`);
        else if (msg.stage === "pending") setStatus("Rewriting…");
      } else if (msg.type === "data") {
        data = msg.data;
        break;
      }
    }
    if (!data) throw new Error("No response");

    const [tuned, base, summary] = data;
    $("o-tuned").textContent = tuned || "(no output)";
    $("o-base").textContent = base || "(no output)";
    const g = parseGrades(summary);
    results.hidden = false;
    scaleMax = Math.max(20, Math.ceil(Math.max(g.orig || 0, g.base || 0, g.tuned || 0) / 5) * 5);
    const target = $("target");
    target.style.left = `${(6 / scaleMax) * 100}%`;
    target.style.width = `${(2 / scaleMax) * 100}%`;
    place("pin-orig", "g-orig", g.orig);
    place("pin-base", "g-base", g.base);
    place("pin-tuned", "g-tuned", g.tuned);
    setStatus("");
    results.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  } catch (err) {
    console.error(err);
    setStatus(friendlyError(err), true);
  } finally {
    clearTimeout(slowTimer);
    go.disabled = false;
  }
}

go.addEventListener("click", rewrite);
source.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) rewrite();
});
document.querySelectorAll("[data-example]").forEach((chip) =>
  chip.addEventListener("click", () => {
    source.value = chip.dataset.example;
    source.focus();
  })
);

// Start connecting early so the first click is faster.
client().catch(() => {});
