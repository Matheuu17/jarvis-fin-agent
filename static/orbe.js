(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const createElement = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  };

  const styles = getComputedStyle(document.documentElement);
  const css = (name) => styles.getPropertyValue(name).trim();
  const cleanText = (text) =>
    String(text ?? "").replace(/\^/g, "").replace(/=X/g, "").trim();
  const spokenText = (text) =>
    cleanText(text)
      .replace(/[*_`#>]/g, "")
      .replace(/%/g, " por ciento")
      .replace(/\s+/g, " ")
      .trim();

  const STATES = {
    off: { label: "EN ESPERA", color: "--accent-primary", speed: 0.006 },
    standby: { label: "CENTINELA ACTIVO", color: "--accent-primary", speed: 0.010 },
    listening: { label: "ESCUCHANDO COMANDO", color: "--accent-listening", speed: 0.030 },
    processing: { label: "CONSULTANDO", color: "--accent-processing", speed: 0.070 },
    speaking: { label: "RESPONDIENDO", color: "--accent-speaking", speed: 0.040 }
  };

  const elements = {
    wakeButton: $("wakeButton"),
    wakeText: $("wakeText"),
    voiceSelect: $("voiceSelect"),
    muteButton: $("muteButton"),
    statusBadge: $("statusBadge"),
    assetStack: $("assetStack"),
    subtitle: $("subtitle"),
    tags: $("tags"),
    history: $("history"),
    canvas: $("core")
  };

  let state = "standby";
  let liveColor = css("--accent-primary");

  function setState(nextState) {
    state = nextState;
    liveColor = css(STATES[nextState].color);
    elements.statusBadge.textContent = STATES[nextState].label;
    document.documentElement.style.setProperty("--live", liveColor);
  }

  function notify(message, error = false) {
    elements.subtitle.textContent = message;
    elements.subtitle.classList.toggle("error", error);
  }

  let audioContext = null;
  let analyser = null;
  let meterStream = null;
  let meterSource = null;
  let meterBuffer = null;
  let meterStarted = false;

  async function initializeMeter() {
    if (meterStarted) return;
    meterStarted = true;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true }
      });
      if (!shouldRun()) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      meterStream = stream;
      audioContext ??= new AudioContext();
      analyser = audioContext.createAnalyser();
      analyser.fftSize = 512;
      meterSource = audioContext.createMediaStreamSource(stream);
      meterSource.connect(analyser);
      meterBuffer = new Uint8Array(analyser.fftSize);
    } catch {
      stopMeter();
    } finally {
      meterStarted = Boolean(meterStream);
    }
  }

  function stopMeter() {
    if (!meterStream) return;
    meterStream.getTracks().forEach(track => track.stop());
    meterSource?.disconnect();
    meterStream = null;
    meterSource = null;
    analyser = null;
    meterStarted = false;
  }

  function microphoneLevel() {
    if (!analyser) return 0;
    analyser.getByteTimeDomainData(meterBuffer);
    let sum = 0;
    for (const value of meterBuffer) {
      const delta = (value - 128) / 128;
      sum += delta * delta;
    }
    return Math.min(1, Math.sqrt(sum / meterBuffer.length) * 5);
  }

  function beep() {
    try {
      audioContext ??= new AudioContext();
      if (audioContext.state === "suspended") void audioContext.resume();
      const time = audioContext.currentTime;
      [[880, 0], [1318, 0.09]].forEach(([frequency, delay]) => {
        const oscillator = audioContext.createOscillator();
        const gain = audioContext.createGain();
        oscillator.type = "sine";
        oscillator.frequency.value = frequency;
        gain.gain.setValueAtTime(0, time + delay);
        gain.gain.linearRampToValueAtTime(0.18, time + delay + 0.01);
        gain.gain.exponentialRampToValueAtTime(0.001, time + delay + 0.16);
        oscillator.connect(gain).connect(audioContext.destination);
        oscillator.start(time + delay);
        oscillator.stop(time + delay + 0.18);
      });
    } catch {
      // El pitido es opcional si el navegador bloquea el audio.
    }
  }

  const canvas = elements.canvas;
  const context = canvas.getContext("2d");
  const CANVAS_SIZE = 400;
  let level = 0;
  let spike = 0;
  let flash = 0;
  let angle = 0;

  function configureCanvas() {
    const pixelRatio = window.devicePixelRatio || 1;
    canvas.width = CANVAS_SIZE * pixelRatio;
    canvas.height = CANVAS_SIZE * pixelRatio;
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  }

  function rgba(hex, alpha) {
    const value = parseInt(hex.replace("#", ""), 16);
    return `rgba(${value >> 16}, ${(value >> 8) & 255}, ${value & 255}, ${alpha})`;
  }

  function draw(timestamp) {
    const center = CANVAS_SIZE / 2;
    let target = 0.04 + 0.02 * Math.sin(timestamp / 700);

    if (state === "listening") {
      target = Math.max(microphoneLevel(), 0.2 + 0.08 * Math.sin(timestamp / 180));
    } else if (state === "speaking") {
      spike *= 0.92;
      target = 0.22 + spike * 0.6 + 0.08 * Math.sin(timestamp / 90);
    } else if (state === "processing") {
      target = 0.32 + 0.14 * Math.sin(timestamp / 120);
    } else if (state === "standby") {
      target = Math.max(target, microphoneLevel() * 0.5);
    }

    level += (target - level) * 0.18;
    angle += STATES[state].speed;
    context.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);

    const glow = context.createRadialGradient(center, center, 10, center, center, 170);
    glow.addColorStop(0, rgba(liveColor, 0.22 + level * 0.35));
    glow.addColorStop(1, rgba(liveColor, 0));
    context.fillStyle = glow;
    context.beginPath();
    context.arc(center, center, 170, 0, Math.PI * 2);
    context.fill();

    context.lineWidth = 2;
    context.lineCap = "round";
    context.strokeStyle = liveColor;
    for (let index = 0; index < 72; index++) {
      const radians = (index / 72) * Math.PI * 2 + angle * 0.3;
      const wave = 0.5 + 0.5 * Math.sin(index * 0.9 + timestamp / 260 * (1 + level * 3));
      const length = 4 + level * 46 * wave + (index % 6 === 0 ? 6 : 0);
      context.globalAlpha = 0.45 + 0.45 * wave;
      context.beginPath();
      context.moveTo(center + Math.cos(radians) * 82, center + Math.sin(radians) * 82);
      context.lineTo(
        center + Math.cos(radians) * (82 + length),
        center + Math.sin(radians) * (82 + length)
      );
      context.stroke();
    }
    context.globalAlpha = 1;

    context.save();
    context.translate(center, center);
    context.rotate(angle);
    context.lineWidth = 2;
    context.setLineDash([30, 12, 6, 12]);
    context.beginPath();
    context.arc(0, 0, 158, 0, Math.PI * 2);
    context.stroke();
    context.restore();

    context.save();
    context.translate(center, center);
    context.rotate(-angle * 1.4);
    context.globalAlpha = 0.6;
    context.lineWidth = 1.5;
    context.setLineDash([2, 9]);
    context.beginPath();
    context.arc(0, 0, 138, 0, Math.PI * 2);
    context.stroke();
    context.restore();

    context.setLineDash([]);
    context.globalAlpha = 1;
    const radius = 52 + level * 16;
    const core = context.createRadialGradient(center, center, 2, center, center, radius);
    core.addColorStop(0, rgba(liveColor, 0.85));
    core.addColorStop(1, rgba(liveColor, 0.12));
    context.fillStyle = core;
    context.beginPath();
    context.arc(center, center, radius, 0, Math.PI * 2);
    context.fill();
    context.strokeStyle = css("--text-primary");
    context.lineWidth = 1.5;
    context.stroke();

    if (flash > 0) {
      context.strokeStyle = rgba(css("--accent-listening"), flash);
      context.lineWidth = 3;
      context.beginPath();
      context.arc(center, center, 60 + (1 - flash) * 140, 0, Math.PI * 2);
      context.stroke();
      flash -= 0.025;
    }

    requestAnimationFrame(draw);
  }

  configureCanvas();
  window.addEventListener("resize", configureCanvas, { passive: true });
  requestAnimationFrame(draw);

  function normalizeAssets(data) {
    let marketData = data.market_data;
    if (!marketData) return [];

    if (marketData.activos && typeof marketData.activos === "object") {
      marketData = marketData.activos;
    }

    let assets;
    if (Array.isArray(marketData)) {
      assets = marketData;
    } else if (marketData.activo !== undefined || marketData.ultimo_cierre !== undefined) {
      assets = [marketData];
    } else {
      assets = Object.entries(marketData)
        .filter(([, value]) => value && typeof value === "object")
        .map(([name, value]) => ({ activo: name, ...value }));
    }

    const names = data.activos_consultados || [];
    return assets.map((asset, index) => ({
      name: cleanText(asset.activo || asset.nombre || names[index] || "ACTIVO"),
      id: asset.activo_id,
      method: asset.tecnica_id,
      technique: asset.tecnica,
      purchase: asset.decision_compra,
      date: asset.fecha_datos,
      decimals: Number.isInteger(asset.decimales) ? asset.decimales : 2,
      close: asset.ultimo_cierre,
      projection: asset.proyeccion,
      percentage: asset.variacion_pct,
      signal: String(asset.senal || "MANTENER").toUpperCase()
    }));
  }

  function formatMetric(value, decimals) {
    if (value === undefined || value === null || Number.isNaN(Number(value))) return "—";
    return Number(value).toLocaleString("en-US", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals
    });
  }

  function renderAssetCards(assets) {
    if (!assets.length) return;
    elements.assetStack.querySelector(".empty")?.remove();

    assets.forEach((asset) => {
      elements.assetStack.querySelector(`[data-name="${CSS.escape(asset.name)}"]`)?.remove();

      const signalKey =
        asset.signal === "ALZA" ? "buy" :
        asset.signal === "BAJA" ? "sell" : "hold";

      const card = createElement("article", "asset-card");
      card.dataset.name = asset.name;
      card.dataset.signal = signalKey;

      const header = createElement("div", "asset-card-header");
      header.append(
        createElement("div", "asset-name", asset.name),
        createElement("div", "signal", asset.signal)
      );

      const grid = createElement("div", "asset-card-grid");
      const percentage = Number(asset.percentage);
      const hasPercentage = asset.percentage !== undefined &&
        asset.percentage !== null &&
        !Number.isNaN(percentage);

      [
        ["Último cierre", formatMetric(asset.close, asset.decimals)],
        ["Pronóstico", formatMetric(asset.projection, asset.decimals)],
        [
          "Variación",
          hasPercentage ? `${percentage >= 0 ? "▲ +" : "▼ "}${percentage.toFixed(2)}%` : "—",
          hasPercentage ? (percentage >= 0 ? "up" : "down") : ""
        ]
      ].forEach(([label, value, valueClass = ""]) => {
        const metric = createElement("div");
        const valueElement = createElement("div", `metric-value ${valueClass}`.trim(), value);
        metric.append(createElement("div", "metric-label", label), valueElement);
        grid.append(metric);
      });

      card.append(header, grid);
      card.append(createElement("p", "orb-chart-notes", `${asset.technique} · ${asset.date}`));
      if (asset.purchase) {
        const { accion, moneda } = asset.purchase;
        const decision = accion === "Comprar" ? `Comprar ${moneda}` : `Esperar para comprar ${moneda}`;
        card.append(createElement("p", "orb-decision", `Simulación · ${decision}`));
      }
      elements.assetStack.prepend(card);
    });

    while (elements.assetStack.children.length > 8) {
      elements.assetStack.lastElementChild?.remove();
    }
  }

  async function postJSON(path, payload) {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(120000)
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || "El servidor no pudo completar la consulta.");
    return data;
  }

  const chartSection = $("orb-analysis");
  const chartStatus = $("orb-chart-status");
  const chartCards = $("orb-charts");
  const chartObserver = new ResizeObserver(entries => {
    for (const { target } of entries) chartRenderers.get(target)?.();
  });
  const chartRenderers = new Map();
  let chartQuery = 0;

  async function renderCharts(assets) {
    const query = ++chartQuery;
    chartObserver.disconnect();
    chartRenderers.clear();
    chartCards.replaceChildren();
    chartSection.hidden = false;
    chartStatus.textContent = "Cargando gráficos del experimento…";
    const results = await Promise.allSettled(assets.map(async asset => {
      const data = await postJSON("/api/experiment", {
        asset: asset.id,
        include_lstm: asset.method === "lstm",
      });
      const row = data.rows.find(item => item.id === asset.method);
      return { data, row };
    }));
    if (query !== chartQuery) return;
    const failures = [];
    results.forEach((result, index) => {
      if (result.status === "rejected" || !result.value.row) {
        failures.push(assets[index].name);
        return;
      }
      const { data, row } = result.value;
      const card = createElement("article", "orb-chart-card");
      const chart = createElement("div", "orb-chart");
      const mae = formatMarketNumber(row.mae, data.decimals);
      const rmse = formatMarketNumber(row.rmse, data.decimals);
      const notes = `${row.name} · MAE ${mae} · RMSE ${rmse} · ${data.unit}`;
      card.append(createElement("h3", "", data.name), createElement("p", "orb-chart-notes", notes), chart);
      chartCards.append(card);
      const plot = () => renderMarketChart(chart, data, row, data.points.slice(-80));
      chartRenderers.set(chart, plot);
      chartObserver.observe(chart);
      plot();
    });
    chartStatus.textContent = failures.length
      ? `No se pudo cargar el gráfico de ${failures.join(", ")}. Puedes volver a consultar.`
      : "Cierre observado (línea continua) y pronóstico (línea discontinua) · últimas 80 sesiones de prueba.";
  }

  function setTags(names) {
    elements.tags.replaceChildren();
    [...new Set(names.map(cleanText).filter(Boolean))].forEach((name) => {
      elements.tags.append(createElement("span", "tag", name));
    });
  }

  function addMessage(role, text, names = [], error = false) {
    const message = createElement("div", `message ${role}${error ? " error" : ""}`);
    message.append(
      createElement("div", "message-who", role === "user" ? "USUARIO" : "J.A.R.V.I.S."),
      createElement("div", "", text)
    );
    if (names.length) {
      const tags = createElement("div", "tags");
      names.map(cleanText).filter(Boolean).forEach((name) => {
        tags.append(createElement("span", "tag", name));
      });
      message.append(tags);
    }
    elements.history.append(message);
    elements.history.scrollTop = elements.history.scrollHeight;
  }

  function showReply(text, names, error = false) {
    notify(text, error);
    setTags(names);
    addMessage("jarvis", text, names, error);
  }

  let voices = [];
  let muted = false;
  let turn = 0;

  function loadVoices() {
    if (!("speechSynthesis" in window)) return;
    const male = /jorge|diego|pablo|carlos|raul|raúl|alvaro|álvaro|enrique|miguel|jose|juan|andres|andrés|male|hombre/i;
    const score = (voice) =>
      (/neural|natural|online/i.test(voice.name) ? 4 : 0) +
      (male.test(voice.name) ? 3 : 0) +
      (/es-(PE|MX|US)/i.test(voice.lang) ? 1 : 0);
    const previous = elements.voiceSelect.value;

    voices = speechSynthesis
      .getVoices()
      .filter((voice) => /^es/i.test(voice.lang))
      .sort((first, second) => score(second) - score(first));

    elements.voiceSelect.replaceChildren();
    if (!voices.length) {
      elements.voiceSelect.append(new Option("Voz por defecto", ""));
      return;
    }
    voices.forEach((voice) => {
      elements.voiceSelect.append(new Option(`${voice.name} (${voice.lang})`, voice.voiceURI));
    });
    if (voices.some((voice) => voice.voiceURI === previous)) {
      elements.voiceSelect.value = previous;
    }
  }

  if ("speechSynthesis" in window) {
    loadVoices();
    speechSynthesis.addEventListener("voiceschanged", loadVoices);
  }

  function speak(text, done) {
    if (muted || !("speechSynthesis" in window)) {
      done();
      return;
    }
    speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(spokenText(text));
    const selectedVoice = voices.find(
      (voice) => voice.voiceURI === elements.voiceSelect.value
    );
    if (selectedVoice) {
      utterance.voice = selectedVoice;
      utterance.lang = selectedVoice.lang;
    } else {
      utterance.lang = "es-ES";
    }
    utterance.pitch = 0.85;
    utterance.rate = 1;
    let finished = false;
    const finish = () => {
      if (finished) return;
      finished = true;
      done();
    };
    utterance.onstart = () => setState("speaking");
    utterance.onboundary = () => { spike = 1; };
    utterance.onend = finish;
    utterance.onerror = finish;
    speechSynthesis.speak(utterance);
  }

  let busy = false;
  const chatHistory = [];
  let lastAsset = null;
  let disclaimed = false;
  const form = $("orb-form");
  const historyLimit = Number(form.dataset.historyLimit);
  const chatMaxBytes = Number(form.dataset.chatMaxBytes);
  const encoder = new TextEncoder();
  const input = $("orb-message");
  const send = $("orb-send");

  async function submit(text) {
    text = text.trim();
    if (!text || busy) return;

    const currentTurn = ++turn;
    busy = true;
    send.disabled = true;
    paused = true;
    mode = "sentinel";
    clearTimeout(commandTimer);
    stopRecognition();
    stopMeter();
    addMessage("user", text);
    setTags([]);
    notify("Consultando el laboratorio…");
    setState("processing");

    const finish = () => {
      if (currentTurn === turn) finishTurn();
    };

    try {
      const payload = { message: text, history: chatHistory.slice(-historyLimit) };
      if (lastAsset) payload.last_asset = lastAsset;
      if (disclaimed) payload.disclaimed = true;
      while (payload.history.length && encoder.encode(JSON.stringify(payload)).length > chatMaxBytes) {
        payload.history.shift();
      }
      const data = await postJSON("/api/chat", payload);
      if (currentTurn !== turn) return;
      const reply = cleanText(data.reply || "El servidor no devolvió una respuesta.");
      chatHistory.push({ role: "user", content: text }, { role: "assistant", content: reply });
      if (/cotizaci[oó]n (?:en vivo|actual)/i.test(reply)) disclaimed = true;
      if (chatHistory.length > historyLimit) chatHistory.splice(0, chatHistory.length - historyLimit);
      if (input.value.trim() === text) input.value = "";
      const assets = normalizeAssets(data);
      if (assets.length === 1 && assets[0].id) lastAsset = assets[0].id;
      if (assets.length) {
        renderAssetCards(assets);
        void renderCharts(assets);
      }
      const names = Array.isArray(data.activos_consultados)
        ? data.activos_consultados
        : assets.map((asset) => asset.name);
      showReply(reply, names);
      speak(reply, finish);
    } catch (error) {
      if (currentTurn !== turn) return;
      showReply(error.message, [], true);
      finish();
    }
  }

  function finishTurn() {
    busy = false;
    send.disabled = false;
    paused = false;
    manual = false;
    mode = "sentinel";
    setState(wakeOn ? "standby" : "off");
    startRecognition();
  }

  form.addEventListener("submit", event => {
    event.preventDefault();
    void submit(input.value);
  });

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const WAKE_WORD = /\b(?:j|y|h|g|ll|ch)arv[iy]s\b|\b(?:j|y)arbis\b/i;
  let recognition = null;
  let recognitionRunning = false;
  let wakeOn = false;
  let manual = false;
  let paused = false;
  let mode = "sentinel";
  let wakeIndex = -1;
  let handledResults = {};
  let commandTimer = null;

  const shouldRun =
    () => Boolean(SpeechRecognition) && !paused && (wakeOn || manual);

  function startRecognition() {
    if (recognition && !recognitionRunning && shouldRun()) {
      try {
        recognition.start();
      } catch {
        // El reconocimiento ya puede estar iniciándose.
      }
    }
  }

  function stopRecognition() {
    if (recognition && recognitionRunning) {
      try {
        recognition.stop();
      } catch {
        // El reconocimiento ya puede haberse detenido.
      }
    }
  }

  function enterCommand(fromWake = false, resultIndex = -1) {
    mode = "command";
    wakeIndex = fromWake ? resultIndex : 0;
    flash = 1;
    beep();
    setState("listening");
    notify("Te escucho…");
    armCommandTimer();
  }

  function armCommandTimer() {
    clearTimeout(commandTimer);
    commandTimer = setTimeout(exitCommand, 9000);
  }

  function exitCommand() {
    clearTimeout(commandTimer);
    mode = "sentinel";
    manual = false;
    if (!busy) {
      setState(wakeOn ? "standby" : "off");
      notify(wakeOn ? "Di «Jarvis» seguido de tu consulta." : "Pulsa el orbe para hablar o escribe tu consulta.");
    }
    if (!wakeOn) {
      stopRecognition();
      stopMeter();
    }
  }

  function updateWakeUI() {
    elements.wakeButton.classList.toggle("on", wakeOn);
    elements.wakeButton.setAttribute("aria-pressed", String(wakeOn));
    elements.wakeText.textContent = wakeOn ? "Desactivar «Jarvis»" : "Activar «Jarvis»";
  }

  if (SpeechRecognition) {
    recognition = new SpeechRecognition();
    recognition.lang = "es-PE";
    recognition.continuous = true;
    recognition.interimResults = true;

    recognition.onstart = () => {
      recognitionRunning = true;
      handledResults = {};
      if (mode === "command") wakeIndex = 0;
      void initializeMeter();
    };
    recognition.onend = () => {
      recognitionRunning = false;
      if (shouldRun()) setTimeout(startRecognition, 250);
    };
    recognition.onerror = (event) => {
      if (event.error === "aborted" || event.error === "no-speech") return;
      wakeOn = false;
      exitCommand();
      updateWakeUI();
      const denied = event.error === "not-allowed" || event.error === "service-not-allowed";
      notify(denied
        ? "Autoriza el micrófono en el navegador o escribe tu consulta."
        : "No se pudo transcribir. Pulsa el orbe para reintentar o escribe tu consulta.", true);
    };
    recognition.onresult = (event) => {
      if (busy || paused) return;
      for (let index = event.resultIndex; index < event.results.length; index++) {
        const result = event.results[index];
        const raw = result[0].transcript;
        const normalized = raw.normalize("NFD").replace(/[\u0300-\u036f]/g, "");
        const match = normalized.match(WAKE_WORD);

        if (mode === "sentinel" && !handledResults[index] && match) {
          handledResults[index] = true;
          enterCommand(true, index);
        }
        if (mode === "command" && result.isFinal && index >= wakeIndex) {
          let command = match
            ? raw.slice(match.index + match[0].length)
            : raw;
          command = command.replace(/^[\s,.:;¡!¿?-]+/, "").trim();
          if (command.length > 1) {
            void submit(command);
            return;
          }
        }
      }
    };
  }

  elements.wakeButton.addEventListener("click", () => {
    if (!SpeechRecognition) {
      notify("Tu navegador no admite reconocimiento de voz. Usa Chrome o Edge.", true);
      return;
    }
    wakeOn = !wakeOn;
    updateWakeUI();
    if (wakeOn) {
      if (!busy && mode !== "command") {
        setState("standby");
        notify("Di «Jarvis» seguido de tu consulta.");
      }
      startRecognition();
    } else {
      exitCommand();
    }
  });

  function activateByCanvas() {
    if (!SpeechRecognition) {
      notify("Tu navegador no admite reconocimiento de voz. Usa Chrome o Edge.", true);
      return;
    }
    if (state === "processing") return;
    if (state === "speaking" && "speechSynthesis" in window) {
      turn++;
      speechSynthesis.cancel();
      busy = false;
      send.disabled = false;
      paused = false;
    }
    if (mode === "command") {
      exitCommand();
      return;
    }
    manual = true;
    enterCommand();
    startRecognition();
  }

  canvas.addEventListener("click", activateByCanvas);
  canvas.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      activateByCanvas();
    }
  });

  elements.muteButton.addEventListener("click", () => {
    muted = !muted;
    elements.muteButton.textContent = muted ? "Voz silenciada" : "Voz activa";
    elements.muteButton.setAttribute("aria-pressed", String(muted));
    elements.muteButton.classList.toggle("muted", muted);
    if (muted && "speechSynthesis" in window) speechSynthesis.cancel();
  });

  if (!SpeechRecognition) {
    elements.wakeButton.disabled = true;
    notify("El micrófono no está disponible en este navegador. Puedes escribir tu consulta.");
  }
  if (!("speechSynthesis" in window)) {
    elements.voiceSelect.hidden = true;
    elements.muteButton.hidden = true;
  }
  setState("off");

  window.addEventListener("pagehide", () => {
    turn++;
    wakeOn = false;
    if ("speechSynthesis" in window) speechSynthesis.cancel();
    clearTimeout(commandTimer);
    finishTurn();
    stopRecognition();
    stopMeter();
    updateWakeUI();
  });
})();
