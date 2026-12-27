const API_BASE = "";

const el = (id) => document.getElementById(id);

let latestModelInfo = null;
let latestMetrics = null;

function showError(message) {
  const banner = el("error-banner");
  banner.textContent = message;
  banner.classList.remove("hidden");
}

function clearError() {
  const banner = el("error-banner");
  banner.textContent = "";
  banner.classList.add("hidden");
}

async function apiFetch(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    const detail = data?.detail ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : `HTTP ${res.status}`;
    throw new Error(detail);
  }
  return data;
}

function renderModelInfo(info) {
  latestModelInfo = info;
  el("info-name").textContent = info.model_name;
  el("info-version").textContent = info.version;
  el("info-params").textContent = Number(info.parameter_count).toLocaleString();
  el("info-vocab").textContent = `${info.vocab_size} (tok: ${info.tokenizer_vocab_size})`;
  el("info-context").textContent = String(info.context_length);
  el("info-arch").textContent = `${info.n_layers}L / ${info.n_heads}H / d=${info.d_model}`;
  el("info-stage").textContent = info.training_stage;
  el("info-ckpt").textContent = info.checkpoint_name || "None (Random Init)";
  el("rt-device").textContent = info.device;

  const statusPill = el("training-status-pill");
  const banner = el("honesty-banner");
  if (info.is_trained) {
    statusPill.textContent = `Stage: ${info.training_stage}`;
    statusPill.className = "pill pill-ok";
    banner.innerHTML = `<strong>Model Status:</strong> Loaded stage <code>${info.training_stage}</code>.`;
  } else {
    statusPill.textContent = `UNTRAINED (${info.training_stage})`;
    statusPill.className = "pill pill-warn";
    banner.innerHTML = `<strong>Experimental / Untrained Notice:</strong> ${info.warning || "Model is untrained. Generated text is raw experimental output, not intelligent conversation."}`;
  }

  // Populate config dropdown
  const cfgSelect = el("config-select");
  const prevCfg = cfgSelect.value;
  cfgSelect.innerHTML = "";
  (info.available_configs || []).forEach((name) => {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    cfgSelect.appendChild(opt);
  });
  if (prevCfg && info.available_configs?.includes(prevCfg)) {
    cfgSelect.value = prevCfg;
  }

  // Populate checkpoint dropdown
  const ckptSelect = el("checkpoint-select");
  const prevCkpt = ckptSelect.value;
  ckptSelect.innerHTML = "";
  const ckpts = info.available_checkpoints || [];
  if (ckpts.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No .pt checkpoints in checkpoints/";
    ckptSelect.appendChild(opt);
  } else {
    ckpts.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c.filename;
      opt.textContent = `${c.filename} (${c.size_mb} MB)`;
      ckptSelect.appendChild(opt);
    });
    if (prevCkpt) ckptSelect.value = prevCkpt;
  }
}

function renderMetrics(metrics) {
  latestMetrics = metrics;
  el("rt-requests").textContent = String(metrics.total_requests);
  const mem = metrics.memory || {};
  if (mem.system_ram_total_mb) {
    const availGb = (mem.system_ram_available_mb / 1024).toFixed(2);
    const totalGb = (mem.system_ram_total_mb / 1024).toFixed(2);
    el("rt-ram").textContent = `${availGb} / ${totalGb} GB free`;
  }
  if (mem.process_rss_mb !== undefined) {
    el("rt-rss").textContent = `${mem.process_rss_mb} MB`;
  }
  if (mem.gpu_total_mb !== undefined) {
    el("rt-gpu").textContent = `${mem.gpu_allocated_mb} / ${mem.gpu_total_mb} MB`;
  } else {
    el("rt-gpu").textContent = metrics.hardware?.nvidia_smi_detected_gpu
      ? `CPU mode (GPU present: ${metrics.hardware.nvidia_smi_detected_gpu})`
      : "CPU mode";
  }

  if (metrics.last_generation) {
    el("rt-time").textContent = `${metrics.last_generation.elapsed_seconds}s`;
    el("rt-tokens").textContent = String(metrics.last_generation.tokens_generated);
    el("rt-tps").textContent = `${metrics.last_generation.tokens_per_second} tok/s`;
  }
}

async function refreshAll() {
  clearError();
  try {
    const [health, info, metrics] = await Promise.all([
      apiFetch("/health"),
      apiFetch("/model/info"),
      apiFetch("/metrics"),
    ]);
    const apiPill = el("api-status-pill");
    apiPill.textContent = `API: ${health.status.toUpperCase()} (${health.device})`;
    apiPill.className = "pill pill-ok";
    renderModelInfo(info);
    renderMetrics(metrics);
  } catch (err) {
    el("api-status-pill").textContent = "API: Offline / Error";
    el("api-status-pill").className = "pill pill-err";
    showError(`Failed to connect to ORBIT-LLM backend: ${err.message}`);
  }
}

function appendTurn(prompt, data) {
  const feed = el("output-feed");
  const empty = feed.querySelector(".empty-state");
  if (empty) empty.remove();

  const card = document.createElement("div");
  card.className = "turn-card";

  const pDiv = document.createElement("div");
  pDiv.className = "turn-prompt";
  pDiv.textContent = `Prompt (${data.prompt_tokens} tok): ${prompt}`;

  const outDiv = document.createElement("div");
  outDiv.className = "turn-output";
  const prefix = data.is_trained ? "Model Output" : "Raw Experimental Output (Untrained)";
  outDiv.textContent = `[${prefix}]\n${data.generated_text || "<empty string decoded>"}`;

  const metaDiv = document.createElement("div");
  metaDiv.className = "turn-meta";
  metaDiv.textContent =
    `Generated: ${data.tokens_generated} tok | ` +
    `Time: ${data.elapsed_seconds}s | ` +
    `Speed: ${data.tokens_per_second} tok/s | ` +
    `EOS stop: ${data.stopped_on_eos} | ` +
    `Device: ${data.device}`;

  card.appendChild(pDiv);
  card.appendChild(outDiv);
  card.appendChild(metaDiv);
  feed.appendChild(card);
  feed.scrollTop = feed.scrollHeight;
}

async function handleGenerate(evt) {
  evt.preventDefault();
  clearError();
  const prompt = el("prompt-input").value;
  if (!prompt.trim()) {
    showError("Prompt cannot be empty.");
    return;
  }

  const seedRaw = el("seed-input").value.trim();
  const payload = {
    prompt,
    max_new_tokens: Number(el("max-tokens-input").value) || 64,
    strategy: el("strategy-select").value,
    temperature: Number(el("temperature-input").value) || 0.8,
    top_k: Number(el("topk-input").value) || 0,
    top_p: Number(el("topp-input").value) || 0.9,
    repetition_penalty: Number(el("rep-penalty-input")?.value) || 1.0,
    no_repeat_ngram_size: Number(el("no-repeat-ngram-input")?.value) || 0,
    penalize_prompt_tokens: Boolean(el("penalize-prompt-checkbox")?.checked),
    seed: seedRaw === "" ? null : Number(seedRaw),
    stop_on_eos: el("eos-checkbox").checked,
  };

  const btn = el("generate-btn");
  btn.disabled = true;
  btn.textContent = "Generating...";
  try {
    const res = await apiFetch("/generate", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    appendTurn(prompt, res);
    el("rt-time").textContent = `${res.elapsed_seconds}s`;
    el("rt-tokens").textContent = String(res.tokens_generated);
    el("rt-tps").textContent = `${res.tokens_per_second} tok/s`;
    const metrics = await apiFetch("/metrics");
    renderMetrics(metrics);
  } catch (err) {
    showError(`Generation error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate";
  }
}

async function handleLoadModel() {
  clearError();
  const mode = el("load-mode-select").value;
  const body = {
    mode,
    config_name: el("config-select").value || "model_config_small.json",
    checkpoint_name: mode === "checkpoint" ? el("checkpoint-select").value : null,
    device: el("device-select").value,
  };
  if (mode === "checkpoint" && !body.checkpoint_name) {
    showError("No checkpoint file selected.");
    return;
  }

  const btn = el("load-model-btn");
  btn.disabled = true;
  btn.textContent = "Loading...";
  try {
    const res = await apiFetch("/model/load", {
      method: "POST",
      body: JSON.stringify(body),
    });
    renderModelInfo(res.model_info);
    const metrics = await apiFetch("/metrics");
    renderMetrics(metrics);
  } catch (err) {
    showError(`Model load error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Apply / Load Model";
  }
}

function openModal(title, obj) {
  el("modal-title").textContent = title;
  el("modal-body").textContent = JSON.stringify(obj, null, 2);
  el("json-modal").classList.remove("hidden");
}

function setupEvents() {
  el("refresh-info-btn").addEventListener("click", refreshAll);
  el("generate-form").addEventListener("submit", handleGenerate);
  el("load-model-btn").addEventListener("click", handleLoadModel);

  el("load-mode-select").addEventListener("change", (e) => {
    const isCkpt = e.target.value === "checkpoint";
    el("ckpt-select-wrap").classList.toggle("hidden", !isCkpt);
    el("config-select-wrap").classList.toggle("hidden", isCkpt);
  });

  el("temperature-input").addEventListener("input", (e) => {
    el("temperature-val").textContent = Number(e.target.value).toFixed(2);
  });
  el("topp-input").addEventListener("input", (e) => {
    el("topp-val").textContent = Number(e.target.value).toFixed(2);
  });
  el("rep-penalty-input")?.addEventListener("input", (e) => {
    el("rep-penalty-val").textContent = Number(e.target.value).toFixed(2);
  });

  el("clear-chat-btn").addEventListener("click", () => {
    el("output-feed").innerHTML = `
      <div class="empty-state">
        <p><strong>Output cleared.</strong></p>
        <p>Submit a prompt below to run real autoregressive generation.</p>
      </div>`;
  });

  el("prompt-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      el("generate-form").requestSubmit();
    }
  });

  el("view-config-btn").addEventListener("click", () => {
    openModal("Active Model Configuration", latestModelInfo?.config || {});
  });
  el("view-status-btn").addEventListener("click", () => {
    openModal("Runtime & Hardware Status", latestMetrics || {});
  });
  el("close-modal-btn").addEventListener("click", () => {
    el("json-modal").classList.add("hidden");
  });
}

setupEvents();
refreshAll();
