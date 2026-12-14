const el = (id) => document.getElementById(id);
const fmt = (v) =>
  v == null ? "—" : v.toLocaleString(undefined, { maximumFractionDigits: 1 });
const put = (id, v) => (el(id).textContent = v);
let busy = false,
  pending = false,
  previous = "";
function chart(history) {
  const data = history.slice(-30),
    speeds = data.map((r) => r.speed).filter((v) => v != null);
  put(
    "average",
    speeds.length
      ? "Mean " +
          fmt(speeds.reduce((a, b) => a + b, 0) / speeds.length) +
          " tok/s"
      : "",
  );
  if (!speeds.length) {
    put(
      "chart",
      data.length
        ? "At least two output tokens are needed to measure speed."
        : "Run a prompt to see your first measurement.",
    );
    return;
  }
  const canvas = document.createElement("canvas"),
    w = el("chart").clientWidth,
    h = 208,
    dpr = window.devicePixelRatio || 1;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  canvas.className = "size-full";
  canvas.setAttribute("role", "img");
  canvas.setAttribute(
    "aria-label",
    "Decode speed from oldest to newest, in tokens per second: " +
      data.map((r) => fmt(r.speed)).join(", "),
  );
  const c = canvas.getContext("2d");
  c.scale(dpr, dpr);
  const max = Math.ceil(Math.max(1, ...speeds) / 4) * 4,
    left = 56,
    dx = (w - left - 6) / data.length;
  c.font = "12px system-ui";
  c.fillStyle = "#a1a1aa";
  c.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    let y = 12 + i * 43;
    c.fillText(fmt((max * (4 - i)) / 4), left - 10, y + 4);
    c.fillStyle = "#3f3f46";
    c.fillRect(left, y, w - left, 1);
    c.fillStyle = "#a1a1aa";
  }
  data.forEach((r, i) => {
    const width = Math.min(42, dx * 0.72),
      height = (172 * r.speed) / max,
      x = left + dx * (i + 0.5);
    c.fillStyle = i === data.length - 1 ? "#ff8904" : "#fdba74";
    c.fillRect(x - width / 2, 184 - height, width, height);
    if (i % Math.ceil(42 / dx) === 0) {
      c.textAlign = "center";
      c.fillStyle = "#a1a1aa";
      c.fillText("#" + r.id, x, 203);
    }
  });
  el("chart").replaceChildren(canvas);
}
let completion = false;
const example = { raw: "The capital of France is", chat: "What is the capital of France?" };
el("mode").onchange = () => {
  const mode = el("mode").value;
  if (Object.values(example).includes(el("prompt").value)) {
    el("prompt").value = example[mode];
    el("limit").value = mode === "chat" ? "16" : "4";
  }
};
function render(s) {
  const { history, totals } = s,
    latest = history.at(-1);
  if (previous === JSON.stringify(s)) return;
  previous = JSON.stringify(s);
  if (completion && !s.completion) {
    completion = false;
    el("mode-control").hidden = true;
    el("hint").hidden = true;
    el("mode").value = "raw";
    el("limit").replaceChildren(
      ...[16, 32, 64, 128, 256, 512].map((n) => new Option(n, n, false, n === 64)),
    );
  }
  if (s.completion && !completion) {
    completion = true;
    if (el("prompt").value === el("prompt").defaultValue) el("prompt").value = example.raw;
    el("limit").replaceChildren(
      ...[1, 4, 8, 16, 32, 64].map((n) => new Option(n, n, false, n === 4)),
    );
    el("hint").hidden = false;
    el("mode-control").hidden = false;
  }
  el("draft").hidden = !s.completion || !s.draft;
  if (s.completion && s.draft) {
    put("draft", latest?.proposed
      ? "Last request · " + latest.accepted + " of " + latest.proposed + " draft tokens accepted"
      : "Prompt lookup on · No draft tokens proposed");
  }
  const selected = el("model").value;
  el("model").replaceChildren(
    ...s.models.map((m) => new Option(m, m, false, m === selected)),
  );
  put(
    "config",
    completion
      ? (s.gpu_experts ? "CPU + CUDA experts · " : "CPU · ") +
          (s.gpu_mib ? s.gpu_mib + " MiB CUDA head budget · " : "") +
          "Batch " + s.batch + " · " +
          s.budget +
          " MiB expert cache · " +
          s.threads +
          " workers"
      : (s.gpu ? "CPU + GPU head" : "CPU") +
          " · " +
          s.budget +
          " MiB weight budget · " +
          s.threads +
          " thread limit",
  );
  put("speed", fmt(latest?.speed));
  put("first", fmt(latest?.first));
  put("tokens", fmt(totals.input + totals.output));
  put("requests", fmt(totals.requests));
  put(
    "split",
    fmt(totals.input) + " input · " + fmt(totals.output) + " output",
  );
  chart(history);
  el("empty").hidden = !!latest;
  el("rows").replaceChildren(
    ...history
      .slice()
      .reverse()
      .map((r) => {
        const tr = document.createElement("tr");
        for (const v of [
          new Date(r.at).toLocaleTimeString(),
          r.model.split("-").at(-1).toUpperCase(),
          r.input,
          r.output,
          fmt(r.first),
          fmt(r.speed),
        ]) {
          const td = document.createElement("td");
          td.textContent = v;
          tr.append(td);
        }
        return tr;
      }),
  );
}
async function refresh() {
  if (pending || busy) return;
  pending = true;
  try {
    const res = await fetch("/stats");
    if (!res.ok) throw Error();
    render(await res.json());
    if (!busy) {
      put("state", "Local server online");
      el("run").disabled = false;
    }
  } catch {
    put("state", "Server unavailable");
    el("run").disabled = true;
  } finally {
    pending = false;
  }
}
el("form").onsubmit = async (e) => {
  e.preventDefault();
  if (busy) return;
  const raw = completion && el("mode").value === "raw";
  busy = true;
  el("mode").disabled = true;
  el("run").disabled = true;
  el("answer").hidden = true;
  put("run", "Generating…");
  put("error", "");
  put("state", "Running locally");
  try {
    const res = await fetch(
      raw ? "/v1/completions" : "/v1/chat/completions",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: el("model").value,
          max_tokens: Number(el("limit").value),
          ...(raw
            ? { prompt: el("prompt").value }
            : { messages: [{ role: "user", content: el("prompt").value }] }),
        }),
      },
    );
    const data = await res.json();
    if (!res.ok) throw Error(data.error.message);
    put(
      "reply",
      (raw ? data.choices[0].text : data.choices[0].message.content) ||
        "No text generated.",
    );
    el("answer").hidden = false;
  } catch (err) {
    put("error", err.message);
  } finally {
    busy = false;
    el("mode").disabled = false;
    put("run", "Run inference →");
    refresh();
  }
};
window.addEventListener("resize", () => {
  previous = "";
});
refresh();
setInterval(() => {
  if (!document.hidden) refresh();
}, 2000);
