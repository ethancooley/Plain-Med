// PlainMed front end. The model runs on the Hugging Face Space ecooley/PlainMed
// (ZeroGPU). This page calls the Space's Gradio HTTP API for /rewrite directly:
// POST starts a job, then a GET streams its events until "complete" or "error".
// (The @gradio/client library sends credentialed requests that Hugging Face's
// CORS rules block from other domains, so plain fetch is used instead.)

const API = "https://ecooley-plainmed.hf.space/gradio_api/call/rewrite";
const WAKE_LIMIT_MS = 150000;

const $ = (id) => document.getElementById(id);
const source = $("source");
const go = $("go");
const statusEl = $("status");
const results = $("results");
let scaleMax = 20;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Progress is estimated from time: the Space doesn't report its progress, so
// the bar eases toward 90% over the typical run time and finishes on reply.
const progress = {
  el: $("progress"), fill: $("progress-fill"), step: $("progress-step"), time: $("progress-time"),
  timer: null, start: 0, phaseStart: 0, expected: 35,
  begin() {
    this.start = this.phaseStart = Date.now();
    this.expected = 35;
    this.fill.classList.remove("done");
    this.fill.style.width = "0%";
    this.el.hidden = false;
    this.setStep("Sending to the model");
    clearInterval(this.timer);
    this.timer = setInterval(() => this.tick(), 400);
  },
  setStep(text, expectedSeconds) {
    this.step.textContent = text;
    if (expectedSeconds) { this.expected = expectedSeconds; this.phaseStart = Date.now(); }
  },
  tick() {
    const elapsed = (Date.now() - this.start) / 1000;
    const t = (Date.now() - this.phaseStart) / 1000;
    const pct = 90 * (1 - Math.exp(-2.2 * t / this.expected));
    this.fill.style.width = `${Math.max(2, pct)}%`;
    this.time.textContent = `${Math.round(elapsed)}s`;
  },
  finish(ok) {
    clearInterval(this.timer);
    if (ok) {
      this.fill.classList.add("done");
      this.fill.style.width = "100%";
      this.step.textContent = "Done";
      setTimeout(() => { this.el.hidden = true; }, 700);
    } else {
      this.el.hidden = true;
    }
  },
};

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

class SpaceError extends Error {}

function friendlyError(err) {
  const msg = String(err?.message || err || "");
  if (/quota|ZeroGPU|exceeded/i.test(msg)) {
    return "Hugging Face limits how much free GPU time each visitor gets per day, and you've used today's. Try again tomorrow, or sign in on the Hugging Face Space for more.";
  }
  if (err instanceof SpaceError) {
    // Hugging Face doesn't say why over this API. The usual cause is the
    // per-visitor daily GPU allowance, which runs out after a request or two.
    return err.message && !/^error$/i.test(err.message)
      ? err.message
      : "The model couldn't run this one. Hugging Face gives each visitor a small amount of free GPU time per day, so if you've already tried PlainMed today, come back tomorrow.";
  }
  if (/waking|timed out/i.test(msg)) {
    return "The model is taking longer than usual to wake up. Try again in a minute.";
  }
  return "Something went wrong reaching the model. Try again in a moment.";
}

// Start a job. While the Space is asleep, Hugging Face answers with a
// non-JSON page or an error status, so keep retrying until it wakes.
async function startJob(text) {
  const started = Date.now();
  let wakeShown = false;
  while (true) {
    try {
      const res = await fetch(API, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ data: [text] }),
      });
      if (res.ok) {
        const body = await res.json().catch(() => null);
        if (body?.event_id) return body.event_id;
      }
    } catch {
      /* network error while waking; retry */
    }
    if (Date.now() - started > WAKE_LIMIT_MS) throw new Error("timed out waking");
    if (!wakeShown) {
      setStatus("");
      progress.setStep("Waking the model on its GPU (first request after a quiet stretch)", 60);
      wakeShown = true;
    }
    await sleep(5000);
  }
}

// Read the job's server-sent events and return the "complete" payload.
async function readJob(eventId) {
  const res = await fetch(`${API}/${eventId}`);
  if (!res.ok || !res.body) throw new Error(`stream ${res.status}`);
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (value) buffer += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      const event = /^event:\s*(.*)$/m.exec(block)?.[1]?.trim();
      const dataLine = /^data:\s*(.*)$/m.exec(block)?.[1] ?? "null";
      let data = null;
      try { data = JSON.parse(dataLine); } catch { data = dataLine; }
      if (event === "complete") return data;
      if (event === "error") {
        const text = typeof data === "string" ? data : data?.message || data?.error || "";
        throw new SpaceError(text);
      }
    }
    if (done) throw new Error("stream ended without a result");
  }
}

async function rewrite() {
  const text = source.value.trim() || source.placeholder;
  if (!source.value.trim()) source.value = text;

  go.disabled = true;
  setStatus("");
  progress.begin();
  let ok = false;
  try {
    const eventId = await startJob(text);
    progress.setStep("Rewriting with PlainMed and the base model", 35);
    const data = await readJob(eventId);
    if (!Array.isArray(data)) throw new Error("unexpected response");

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
    ok = true;
    results.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  } catch (err) {
    console.error(err);
    setStatus(friendlyError(err), true);
  } finally {
    progress.finish(ok);
    go.disabled = false;
  }
}

go.addEventListener("click", rewrite);
source.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) rewrite();
});
// Grow the text box to fit longer examples instead of scrolling inside it.
function fit() {
  source.style.height = "auto";
  source.style.height = `${source.scrollHeight + 2}px`;
}
source.addEventListener("input", fit);
document.querySelectorAll("[data-example]").forEach((chip) =>
  chip.addEventListener("click", () => {
    source.value = chip.dataset.example;
    fit();
    source.focus();
  })
);
