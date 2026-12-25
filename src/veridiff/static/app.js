(() => {
  "use strict";

  const state = {
    view: "verify",
    health: null,
    demos: [],
    activeDemoId: null,
    attachedFiles: [],
    verifyResponse: null,
    claimFilter: "ALL",
    selectedClaimId: null,
    runs: [],
    diffPayload: null,
    diffFilter: "ALL",
    selectedCaseId: null,
  };

  function el(tag, options = {}) {
    const node = document.createElement(tag);
    if (options.className) {
      node.className = options.className;
    }
    if (options.text !== undefined) {
      node.textContent = String(options.text);
    }
    if (options.attrs) {
      for (const [k, v] of Object.entries(options.attrs)) {
        if (v !== undefined && v !== null) {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (options.type) {
      node.type = options.type;
    }
    if (options.children) {
      for (const child of options.children) {
        if (child) {
          node.appendChild(child);
        }
      }
    }
    return node;
  }

  function clear(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function showStatus(message, isError = false) {
    const banner = document.getElementById("status-banner");
    if (!message) {
      banner.hidden = true;
      banner.textContent = "";
      banner.classList.remove("is-error");
      return;
    }
    banner.hidden = false;
    banner.textContent = message;
    banner.classList.toggle("is-error", isError);
  }

  // Theme toggle synced with <meta name="color-scheme"> and localStorage
  function getMetaScheme() {
    const meta = document.querySelector('meta[name="color-scheme"]');
    return meta ? meta.getAttribute("content") : "light dark";
  }

  function getResolvedScheme() {
    const current = getMetaScheme();
    if (current === "dark" || current === "light") {
      return current;
    }
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }

  function updateThemeButton() {
    const resolved = getResolvedScheme();
    const label = document.getElementById("theme-toggle-label");
    if (label) {
      label.textContent = resolved === "dark" ? "Light mode" : "Dark mode";
    }
  }

  function applyStoredScheme(value) {
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (!meta) {
      return;
    }
    meta.setAttribute("content", value === "dark" || value === "light" ? value : "light dark");
    updateThemeButton();
  }

  function initTheme() {
    updateThemeButton();
    const btn = document.getElementById("theme-toggle");
    btn.addEventListener("click", () => {
      const next = getResolvedScheme() === "dark" ? "light" : "dark";
      const system =
        window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
          ? "dark"
          : "light";
      try {
        if (next === system) {
          localStorage.removeItem("color-scheme");
          applyStoredScheme("light dark");
        } else {
          localStorage.setItem("color-scheme", next);
          applyStoredScheme(next);
        }
      } catch {
        applyStoredScheme(next);
      }
    });

    window.addEventListener("storage", (event) => {
      if (event.key === "color-scheme") {
        applyStoredScheme(event.newValue);
      }
    });
  }

  function formatPct(val) {
    return `${(Number(val) * 100).toFixed(1)}%`;
  }

  function formatSignedPct(val) {
    const pct = Number(val) * 100;
    return `${pct >= 0 ? "+" : ""}${pct.toFixed(1)} pp`;
  }

  function formatMs(val) {
    return `${Number(val).toFixed(1)} ms`;
  }

  function formatUsd(val) {
    return `$${Number(val).toFixed(4)}`;
  }

  function verdictLabel(verdict) {
    if (verdict === "SUPPORTED") return "Supported";
    if (verdict === "CONTRADICTED") return "Contradicted";
    return "Unsupported";
  }

  function switchView(viewName) {
    state.view = viewName;
    const isVerify = viewName === "verify";
    document.getElementById("view-verify").hidden = !isVerify;
    document.getElementById("view-diff").hidden = isVerify;

    const navVerify = document.getElementById("nav-verify");
    const navDiff = document.getElementById("nav-diff");
    navVerify.classList.toggle("is-active", isVerify);
    navVerify.setAttribute("aria-pressed", String(isVerify));
    navDiff.classList.toggle("is-active", !isVerify);
    navDiff.setAttribute("aria-pressed", String(!isVerify));

    if (!isVerify) {
      loadEvalRuns();
    }
  }

  function setComposerOpen(open) {
    const panel = document.getElementById("composer-panel");
    const btn = document.getElementById("toggle-composer");
    panel.hidden = !open;
    btn.setAttribute("aria-expanded", String(open));
    btn.textContent = open ? "Hide input" : "Edit input";
  }

  function downloadBlob(content, filename, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const link = el("a", { attrs: { href: url, download: filename } });
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function formatApiError(err, fallback) {
    if (!err || err.detail === undefined || err.detail === null) {
      return fallback;
    }
    if (typeof err.detail === "string") {
      return err.detail;
    }
    if (Array.isArray(err.detail)) {
      return err.detail.map((item) => item.msg || JSON.stringify(item)).join("; ") || fallback;
    }
    return fallback;
  }

  async function exportMarkdown(kind, payload) {
    try {
      const body = kind === "verify" ? { kind, report: payload } : { kind, diff: payload };
      const resp = await fetch("/api/export/markdown", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => null);
        throw new Error(formatApiError(err, "Export failed."));
      }
      const md = await resp.text();
      downloadBlob(
        md,
        kind === "verify" ? "veridiff-report.md" : "veridiff-eval-diff.md",
        "text/markdown; charset=utf-8"
      );
      showStatus("Markdown report exported.");
    } catch (error) {
      showStatus(error.message || "Could not export Markdown.", true);
    }
  }

  async function loadHealth() {
    try {
      const resp = await fetch("/api/health");
      if (!resp.ok) return;
      const data = await resp.json();
      state.health = data;
      document.getElementById("version-badge").textContent = `v${data.version}`;
      const modeText = data.local_files_only ? "Offline" : "Local";
      document.getElementById("health-pill").textContent =
        `${modeText} · ${Number(data.peak_ram_mb).toFixed(0)} MB RSS`;
    } catch {
      // Keep default indicator if health check fails transiently.
    }
  }

  function renderDemoButtons() {
    const container = document.getElementById("demo-buttons");
    clear(container);
    for (const demo of state.demos) {
      const btn = el("button", {
        type: "button",
        className: `demo-btn${state.activeDemoId === demo.id ? " is-active" : ""}`,
        children: [
          el("span", { text: demo.title }),
          el("span", { className: "demo-tag", text: demo.badge }),
        ],
      });
      btn.addEventListener("click", () => runDemo(demo));
      container.appendChild(btn);
    }
  }

  async function loadDemos() {
    try {
      const resp = await fetch("/api/demos");
      if (!resp.ok) return;
      const data = await resp.json();
      state.demos = Array.isArray(data.demos) ? data.demos : [];
      renderDemoButtons();
    } catch {
      showStatus("Could not load built-in demo scenarios.", true);
    }
  }

  function offlineModelError(language) {
    if (!state.health || !state.health.local_files_only) {
      return null;
    }
    if (language === "en" && !state.health.en_model_cached) {
      return "EN model is not cached locally in offline mode. Cache Xenova/nli-deberta-v3-small first.";
    }
    if (language === "en_accurate" && !state.health.en_accurate_model_cached) {
      return "EN Accurate (Tasksource-NLI) model is not cached locally in offline mode. Switch Model profile to EN or cache it first.";
    }
    if (language === "multilingual" && !state.health.multi_model_cached) {
      return "Multilingual model is not cached locally in offline mode. Switch Model profile to EN or cache mDeBERTa first.";
    }
    return null;
  }

  async function runDemo(demo) {
    state.activeDemoId = demo.id;
    state.attachedFiles = [];
    renderAttachedFiles();
    renderDemoButtons();

    const firstSource = demo.sources[0];
    document.getElementById("source-input").value = firstSource ? firstSource.text : "";
    document.getElementById("source-format").value = firstSource ? firstSource.format : "markdown";
    document.getElementById("answer-input").value = demo.answer;
    document.getElementById("language-select").value = demo.language;

    const missingErr = offlineModelError(demo.language);
    if (missingErr) {
      setComposerOpen(true);
      showStatus(missingErr, true);
      return;
    }

    await runVerify();
  }

  function renderAttachedFiles() {
    const container = document.getElementById("attached-files");
    clear(container);
    if (!state.attachedFiles.length) {
      container.hidden = true;
      return;
    }
    container.hidden = false;
    state.attachedFiles.forEach((file, idx) => {
      const removeBtn = el("button", {
        type: "button",
        className: "file-chip-remove",
        text: "×",
        attrs: { "aria-label": `Remove ${file.name}` },
      });
      removeBtn.addEventListener("click", () => {
        state.attachedFiles.splice(idx, 1);
        if (!state.attachedFiles.length) {
          document.getElementById("file-upload").value = "";
        }
        renderAttachedFiles();
      });
      container.appendChild(
        el("span", {
          className: "file-chip",
          children: [el("span", { text: file.name }), removeBtn],
        })
      );
    });
  }

  async function runVerify() {
    const answer = document.getElementById("answer-input").value.trim();
    const sourceText = document.getElementById("source-input").value.trim();
    const sourceFormat = document.getElementById("source-format").value;
    const language = document.getElementById("language-select").value;
    const redactPii = document.getElementById("redact-pii").checked;

    if (!answer) {
      showStatus("Paste an AI output before verifying.", true);
      return;
    }
    if (!state.attachedFiles.length && !sourceText) {
      showStatus("Provide source text or attach at least one file before verifying.", true);
      return;
    }
    const missingErr = offlineModelError(language);
    if (missingErr) {
      showStatus(missingErr, true);
      return;
    }

    const runBtn = document.getElementById("run-verify-btn");
    runBtn.disabled = true;
    runBtn.textContent = "Verifying...";
    showStatus("Running local Layer 1 and Layer 2 verification...");

    try {
      let resp;
      if (state.attachedFiles.length > 0) {
        const form = new FormData();
        form.append("answer", answer);
        form.append("language", language);
        form.append("redact_pii", String(redactPii));
        for (const file of state.attachedFiles) {
          form.append("files", file);
        }
        resp = await fetch("/api/verify/upload", { method: "POST", body: form });
      } else {
        const sources = [{ source_id: "source-1", text: sourceText, format: sourceFormat }];
        resp = await fetch("/api/verify", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            answer,
            sources,
            language,
            redact_pii: redactPii,
          }),
        });
      }

      if (!resp.ok) {
        const err = await resp.json().catch(() => null);
        throw new Error(formatApiError(err, `HTTP ${resp.status}`));
      }

      const data = await resp.json();
      state.verifyResponse = data;
      state.claimFilter = "ALL";
      updateClaimFilterButtons();

      const firstClaim = data.report.claims[0] || null;
      state.selectedClaimId = firstClaim ? firstClaim.claim_id : null;

      setComposerOpen(false);
      renderVerifyResults();
      loadHealth();
      showStatus(
        `Verified ${data.report.claims.length} claim(s) in ${formatMs(data.report.total_latency_ms)}.`
      );
    } catch (error) {
      showStatus(error.message || "Verification request failed.", true);
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = "Verify answer";
    }
  }

  function getFilteredClaims() {
    if (!state.verifyResponse) return [];
    const claims = state.verifyResponse.report.claims || [];
    if (state.claimFilter === "ALL") return claims;
    return claims.filter((c) => c.verdict === state.claimFilter);
  }

  function updateClaimFilterButtons() {
    document.querySelectorAll("[data-claim-filter]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.claimFilter === state.claimFilter);
    });
  }

  function renderHighlightedText(container, chunkText, matchedSpans) {
    if (!matchedSpans.length) {
      container.textContent = chunkText;
      return;
    }

    const ranges = [];
    for (const span of matchedSpans) {
      const idx = chunkText.indexOf(span.text);
      if (idx !== -1) {
        ranges.push([idx, idx + span.text.length]);
      } else {
        ranges.push([0, chunkText.length]);
      }
    }

    ranges.sort((a, b) => a[0] - b[0]);
    const merged = [];
    for (const [s, e] of ranges) {
      if (!merged.length || s > merged[merged.length - 1][1]) {
        merged.push([s, e]);
      } else {
        merged[merged.length - 1][1] = Math.max(merged[merged.length - 1][1], e);
      }
    }

    let cursor = 0;
    for (const [start, end] of merged) {
      if (start > cursor) {
        container.appendChild(document.createTextNode(chunkText.slice(cursor, start)));
      }
      container.appendChild(
        el("mark", { className: "evidence-mark", text: chunkText.slice(start, end) })
      );
      cursor = end;
    }
    if (cursor < chunkText.length) {
      container.appendChild(document.createTextNode(chunkText.slice(cursor)));
    }
  }

  function spanMatchesChunk(span, chunk) {
    if (span.chunk_id && chunk.chunk_id) {
      return span.chunk_id === chunk.chunk_id;
    }
    return (
      span.source_id === chunk.source_id &&
      span.start_char >= chunk.start_char &&
      span.end_char <= chunk.end_char
    );
  }

  function renderSourcePane(selectedClaim) {
    const body = document.getElementById("source-pane-body");
    clear(body);
    if (!state.verifyResponse) {
      body.appendChild(
        el("p", {
          className: "empty-state",
          text: "Select a demo scenario or paste source text and run verification.",
        })
      );
      document.getElementById("source-count").textContent = "0 chunks";
      return;
    }

    const chunks = state.verifyResponse.source_chunks || [];
    document.getElementById("source-count").textContent = `${chunks.length} chunk${chunks.length === 1 ? "" : "s"}`;

    const spans = selectedClaim ? selectedClaim.evidence_spans || [] : [];
    const primarySpan = spans[0] || null;
    let primaryNode = null;

    for (const chunk of chunks) {
      const matchedSpans = spans.filter((span) => spanMatchesChunk(span, chunk));
      const isPrimary = primarySpan ? spanMatchesChunk(primarySpan, chunk) : false;

      const metaParts = [chunk.source_id];
      if (chunk.page_num) metaParts.push(`p.${chunk.page_num}`);
      if (chunk.section) metaParts.push(chunk.section);

      const textEl = el("p", { className: "chunk-text" });
      renderHighlightedText(textEl, chunk.text, matchedSpans);

      const chunkNode = el("article", {
        className: `source-chunk${matchedSpans.length ? " is-matched" : ""}${isPrimary ? " is-primary" : ""}`,
        children: [
          el("div", {
            className: "chunk-meta",
            children: [
              el("span", { text: metaParts.join(" / ") }),
              el("span", {
                className: "mono",
                text: `${chunk.start_char}–${chunk.end_char}`,
              }),
            ],
          }),
          textEl,
        ],
      });

      if (isPrimary && !primaryNode) {
        primaryNode = chunkNode;
      }
      body.appendChild(chunkNode);
    }

    if (primaryNode) {
      primaryNode.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function renderClaimsPane() {
    const body = document.getElementById("claims-pane-body");
    clear(body);
    const claims = getFilteredClaims();
    if (!claims.length) {
      body.appendChild(
        el("p", {
          className: "empty-state",
          text: state.verifyResponse
            ? "No claims match the selected verdict filter."
            : "Verified claims appear here with verdict colors.",
        })
      );
      return;
    }

    for (const claim of claims) {
      const isSelected = claim.claim_id === state.selectedClaimId;
      const numRisk = claim.signals && claim.signals.numeric && claim.signals.numeric.mismatch_detected;
      const metaText = [
        `Confidence ${formatPct(claim.confidence)}`,
        claim.evidence_spans.length ? `${claim.evidence_spans.length} span(s)` : "No evidence",
        numRisk ? "Numeric risk" : null,
      ]
        .filter(Boolean)
        .join("  ·  ");

      const item = el("button", {
        type: "button",
        className: `claim-item verdict-${claim.verdict}${isSelected ? " is-selected" : ""}`,
        attrs: { "data-claim-id": claim.claim_id, "aria-pressed": String(isSelected) },
        children: [
          el("div", {
            className: "claim-top",
            children: [
              el("span", {
                className: `verdict-badge is-${claim.verdict}`,
                text: verdictLabel(claim.verdict),
              }),
              el("span", { className: "mono claim-meta", text: formatMs(claim.latency_ms) }),
            ],
          }),
          el("p", { className: "claim-text", text: claim.claim_text }),
          el("span", { className: "claim-meta", text: metaText }),
        ],
      });

      item.addEventListener("click", () => selectClaim(claim.claim_id));
      body.appendChild(item);
    }
  }

  function makeProbRow(label, prob, cssClass) {
    const fill = el("div", { className: `prob-fill ${cssClass}` });
    fill.style.width = `${Math.max(0, Math.min(100, Number(prob) * 100)).toFixed(1)}%`;
    return el("div", {
      className: "prob-row",
      children: [
        el("span", { text: label }),
        el("div", { className: "prob-track", children: [fill] }),
        el("span", { className: "mono", text: formatPct(prob) }),
      ],
    });
  }

  function renderDecisionCard(claim) {
    const preview = document.getElementById("decision-claim-preview");
    const badge = document.getElementById("decision-verdict-badge");
    const l1 = document.getElementById("decision-layer1");
    const l2 = document.getElementById("decision-layer2");
    const l3 = document.getElementById("decision-layer3");
    clear(l1);
    clear(l2);
    clear(l3);

    if (!claim) {
      preview.textContent = "Select a claim to inspect its Layer 1, Layer 2, and Layer 3 signals.";
      badge.hidden = true;
      l1.appendChild(el("p", { className: "muted", text: "No claim selected." }));
      l2.appendChild(el("p", { className: "muted", text: "No claim selected." }));
      l3.appendChild(
        el("p", { className: "muted", text: "Disabled by default. Zero bytes leave this machine." })
      );
      return;
    }

    preview.textContent = claim.claim_text;
    badge.hidden = false;
    badge.className = `verdict-badge is-${claim.verdict}`;
    badge.textContent = `${verdictLabel(claim.verdict)} · ${formatPct(claim.confidence)}`;

    // Layer 1
    const num = claim.signals.numeric;
    if (num.mismatch_detected) {
      l1.appendChild(el("span", { className: "signal-tag is-risk", text: "Numeric risk detected" }));
    } else if (num.has_numeric_claim) {
      l1.appendChild(el("span", { className: "signal-tag is-ok", text: "Numeric values consistent" }));
    } else {
      l1.appendChild(el("span", { className: "signal-tag", text: "No numeric claim detected" }));
    }

    if (num.note) {
      l1.appendChild(el("p", { className: "muted", text: num.note }));
    }
    if (num.conflicting_pairs && num.conflicting_pairs.length) {
      for (const pair of num.conflicting_pairs) {
        l1.appendChild(
          el("span", {
            className: "signal-tag is-risk",
            text: `Claim "${pair[0]}" vs Source "${pair[1]}"`,
          })
        );
      }
    }

    // Layer 2
    const probs = claim.signals.nli_probs;
    if (probs) {
      l2.appendChild(makeProbRow("Entailment", probs.entailment, "is-entail"));
      l2.appendChild(makeProbRow("Neutral", probs.neutral, "is-neutral"));
      l2.appendChild(makeProbRow("Contradict", probs.contradiction, "is-contradict"));
    } else {
      l2.appendChild(el("p", { className: "muted", text: "Skipped (no retrieved evidence spans)." }));
    }
    if (claim.signals.gate_reason) {
      l2.appendChild(
        el("span", {
          className: "signal-tag",
          text: `Gate: ${claim.signals.gate_reason}`,
        })
      );
    }
    if (claim.signals.nli_model) {
      l2.appendChild(el("p", { className: "muted mono", text: claim.signals.nli_model }));
    }

    // Layer 3
    if (claim.signals.llm_escalated) {
      l3.appendChild(
        el("span", {
          className: "signal-tag",
          text: `Escalated · ${claim.signals.llm_model || "LLM judge"}`,
        })
      );
      l3.appendChild(
        el("p", {
          className: "muted",
          text: claim.signals.llm_rationale || "No rationale returned.",
        })
      );
    } else {
      l3.appendChild(el("span", { className: "signal-tag is-ok", text: "Local only · $0.00" }));
      l3.appendChild(
        el("p", {
          className: "muted",
          text: "Layer 3 LLM Judge is off by default for privacy and zero API cost.",
        })
      );
    }
  }

  function renderVerifyResults() {
    const resp = state.verifyResponse;
    const summary = document.getElementById("verify-summary");
    const exportJsonBtn = document.getElementById("export-verify-json");
    const exportMdBtn = document.getElementById("export-verify-md");

    if (!resp) {
      summary.hidden = true;
      exportJsonBtn.disabled = true;
      exportMdBtn.disabled = true;
      renderSourcePane(null);
      renderClaimsPane();
      renderDecisionCard(null);
      return;
    }

    const r = resp.report;
    summary.hidden = false;
    exportJsonBtn.disabled = false;
    exportMdBtn.disabled = false;
    document.getElementById("kpi-faithfulness").textContent = formatPct(r.faithfulness_score);
    document.getElementById("kpi-contradiction").textContent = formatPct(r.contradiction_rate);
    document.getElementById("kpi-unsupported").textContent = formatPct(r.unsupported_rate);
    document.getElementById("kpi-latency").textContent = formatMs(r.total_latency_ms);
    document.getElementById("kpi-cost").textContent = formatUsd(r.estimated_cost_usd);
    document.getElementById("kpi-ram").textContent =
      r.peak_ram_mb !== null && r.peak_ram_mb !== undefined
        ? `${Number(r.peak_ram_mb).toFixed(0)} MB`
        : "n/a";

    const selected = r.claims.find((c) => c.claim_id === state.selectedClaimId) || null;
    renderClaimsPane();
    renderSourcePane(selected);
    renderDecisionCard(selected);
  }

  function selectClaim(claimId) {
    state.selectedClaimId = claimId;
    renderVerifyResults();
    const activeBtn = document.querySelector(`[data-claim-id="${CSS.escape(claimId)}"]`);
    if (activeBtn) {
      activeBtn.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  // Eval Diff view
  async function loadEvalRuns() {
    try {
      const resp = await fetch("/api/eval/runs");
      if (!resp.ok) return;
      const data = await resp.json();
      state.runs = Array.isArray(data.runs) ? data.runs : [];
      populateRunSelectors();
    } catch {
      showStatus("Could not load evaluation runs from SQLite.", true);
    }
  }

  function populateRunSelectors() {
    const baseSel = document.getElementById("baseline-select");
    const candSel = document.getElementById("candidate-select");
    clear(baseSel);
    clear(candSel);

    if (!state.runs.length) {
      baseSel.appendChild(el("option", { text: "No stored runs", attrs: { value: "" } }));
      candSel.appendChild(el("option", { text: "No stored runs", attrs: { value: "" } }));
      document.getElementById("compare-runs-btn").disabled = true;
      return;
    }

    document.getElementById("compare-runs-btn").disabled = false;
    for (const run of state.runs) {
      const label = `${run.run_tag} (${run.total_cases} cases)`;
      baseSel.appendChild(el("option", { text: label, attrs: { value: run.run_tag } }));
      candSel.appendChild(el("option", { text: label, attrs: { value: run.run_tag } }));
    }
    if (state.runs.length >= 2) {
      // runs are ordered newest first -> older as baseline, newest as candidate
      baseSel.selectedIndex = 1;
      candSel.selectedIndex = 0;
    }
  }

  async function compareSelectedRuns() {
    const baseline = document.getElementById("baseline-select").value;
    const candidate = document.getElementById("candidate-select").value;
    if (!baseline || !candidate) {
      showStatus("Select both a baseline and candidate run.", true);
      return;
    }
    try {
      const params = new URLSearchParams({ baseline, candidate });
      const resp = await fetch(`/api/eval/diff?${params.toString()}`);
      if (!resp.ok) {
        const err = await resp.json().catch(() => null);
        throw new Error(formatApiError(err, `HTTP ${resp.status}`));
      }
      state.diffPayload = await resp.json();
      state.diffFilter = "ALL";
      state.selectedCaseId = state.diffPayload.cases[0]
        ? state.diffPayload.cases[0].case_id
        : null;
      updateDiffFilterButtons();
      renderDiffView();
      showStatus(`Compared ${baseline} against ${candidate}.`);
    } catch (error) {
      showStatus(error.message || "Could not compare evaluation runs.", true);
    }
  }

  async function loadDemoDiff() {
    try {
      const resp = await fetch("/api/eval/demo-diff");
      if (!resp.ok) throw new Error("Could not load demo diff.");
      state.diffPayload = await resp.json();
      state.diffFilter = "ALL";
      state.selectedCaseId = state.diffPayload.cases[0]
        ? state.diffPayload.cases[0].case_id
        : null;
      updateDiffFilterButtons();
      renderDiffView();
      showStatus("Loaded illustrative demo eval diff (read-only sample, not written to SQLite).");
    } catch (error) {
      showStatus(error.message || "Could not load demo diff.", true);
    }
  }

  function updateDiffFilterButtons() {
    document.querySelectorAll("[data-diff-filter]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.diffFilter === state.diffFilter);
    });
  }

  function renderDiffView() {
    const payload = state.diffPayload;
    const gateBanner = document.getElementById("diff-gate-banner");
    const summary = document.getElementById("diff-summary");
    const exportJsonBtn = document.getElementById("export-diff-json");
    const exportMdBtn = document.getElementById("export-diff-md");
    const tbody = document.getElementById("diff-table-body");
    clear(tbody);

    if (!payload) {
      gateBanner.hidden = true;
      summary.hidden = true;
      exportJsonBtn.disabled = true;
      exportMdBtn.disabled = true;
      document.getElementById("diff-case-detail").hidden = true;
      return;
    }

    const d = payload.diff;
    exportJsonBtn.disabled = false;
    exportMdBtn.disabled = false;

    gateBanner.hidden = false;
    gateBanner.className = `gate-banner ${d.gate_passed ? "is-pass" : "is-fail"}`;
    const prefix = payload.is_demo ? "Demo sample · " : "";
    const statusText = d.gate_passed ? "CI gate passed" : "CI gate failed";
    const reasonText =
      d.gate_reasons && d.gate_reasons.length ? ` — ${d.gate_reasons.join(" ")}` : "";
    gateBanner.textContent = `${prefix}${d.baseline_tag} to ${d.candidate_tag}: ${statusText}${reasonText}`;

    summary.hidden = false;
    document.getElementById("diff-kpi-faith").textContent = formatPct(d.candidate_faithfulness);
    const fDelta = document.getElementById("diff-delta-faith");
    fDelta.textContent = formatSignedPct(d.delta_faithfulness);
    fDelta.className = `kpi-delta mono ${d.delta_faithfulness < 0 ? "is-bad" : d.delta_faithfulness > 0 ? "is-good" : ""}`;

    document.getElementById("diff-kpi-con").textContent = formatPct(d.candidate_contradiction_rate);
    const cDelta = document.getElementById("diff-delta-con");
    cDelta.textContent = formatSignedPct(d.delta_contradiction_rate);
    cDelta.className = `kpi-delta mono ${d.delta_contradiction_rate > 0 ? "is-bad" : d.delta_contradiction_rate < 0 ? "is-good" : ""}`;

    document.getElementById("diff-kpi-lat").textContent = formatMs(payload.candidate_summary.p50_latency_ms);
    const lDelta = document.getElementById("diff-delta-lat");
    lDelta.textContent = `${d.delta_latency_ms >= 0 ? "+" : ""}${Number(d.delta_latency_ms).toFixed(1)} ms`;
    lDelta.className = "kpi-delta mono";

    document.getElementById("diff-kpi-cost").textContent = formatUsd(payload.candidate_summary.total_cost_usd);
    const costDelta = document.getElementById("diff-delta-cost");
    costDelta.textContent = `${d.delta_cost_usd >= 0 ? "+" : ""}${formatUsd(d.delta_cost_usd)}`;
    costDelta.className = "kpi-delta mono";

    const filteredCases =
      state.diffFilter === "ALL"
        ? payload.cases
        : payload.cases.filter((c) => c.status === state.diffFilter);

    if (!filteredCases.length) {
      tbody.appendChild(
        el("tr", {
          children: [
            el("td", {
              className: "empty-cell",
              attrs: { colspan: "6" },
              text: "No cases match this transition filter.",
            }),
          ],
        })
      );
      document.getElementById("diff-case-detail").hidden = true;
      return;
    }

    for (const row of filteredCases) {
      const tr = el("tr", {
        className: row.case_id === state.selectedCaseId ? "is-selected" : "",
        children: [
          el("td", { className: "mono", text: row.case_id }),
          el("td", {
            children: [
              el("span", {
                className: `verdict-badge is-${row.status}`,
                text:
                  row.status === "regression"
                    ? "Regression"
                    : row.status === "improvement"
                      ? "Improvement"
                      : "Unchanged",
              }),
            ],
          }),
          el("td", {
            children: [
              el("span", {
                className: `verdict-badge is-${row.baseline_verdict}`,
                text: verdictLabel(row.baseline_verdict),
              }),
            ],
          }),
          el("td", {
            children: [
              el("span", {
                className: `verdict-badge is-${row.candidate_verdict}`,
                text: verdictLabel(row.candidate_verdict),
              }),
            ],
          }),
          el("td", {
            className: "mono num-col",
            text: `${formatPct(row.baseline_faithfulness)} → ${formatPct(row.candidate_faithfulness)}`,
          }),
          el("td", {
            className: "mono num-col",
            text: formatMs(row.candidate_latency_ms),
          }),
        ],
      });
      tr.addEventListener("click", () => {
        state.selectedCaseId = row.case_id;
        renderDiffView();
      });
      tbody.appendChild(tr);
    }

    const activeCase = payload.cases.find((c) => c.case_id === state.selectedCaseId) || null;
    renderDiffCaseDetail(activeCase, d.baseline_tag, d.candidate_tag);
  }

  function renderCompareClaims(container, claims) {
    clear(container);
    if (!claims || !claims.length) {
      container.appendChild(el("p", { className: "muted", text: "No claims extracted." }));
      return;
    }
    for (const claim of claims) {
      const note =
        claim.signals && claim.signals.numeric && claim.signals.numeric.note
          ? claim.signals.numeric.note
          : "";
      container.appendChild(
        el("div", {
          className: `compare-claim-card verdict-${claim.verdict}`,
          children: [
            el("div", {
              className: "claim-top",
              children: [
                el("span", {
                  className: `verdict-badge is-${claim.verdict}`,
                  text: verdictLabel(claim.verdict),
                }),
                el("span", {
                  className: "mono claim-meta",
                  text: formatPct(claim.confidence),
                }),
              ],
            }),
            el("span", { text: claim.claim_text }),
            note ? el("span", { className: "claim-meta", text: note }) : null,
          ],
        })
      );
    }
  }

  function renderDiffCaseDetail(caseRow, baseTag, candTag) {
    const section = document.getElementById("diff-case-detail");
    if (!caseRow) {
      section.hidden = true;
      return;
    }
    section.hidden = false;
    document.getElementById("diff-detail-heading").textContent = `Case: ${caseRow.case_id}`;
    document.getElementById("diff-detail-subtitle").textContent =
      caseRow.sources && caseRow.sources.length ? caseRow.sources[0] : "";
    const statusBadge = document.getElementById("diff-detail-status");
    statusBadge.className = `verdict-badge is-${caseRow.status}`;
    statusBadge.textContent =
      caseRow.status === "regression"
        ? "Regression"
        : caseRow.status === "improvement"
          ? "Improvement"
          : "Unchanged";

    document.getElementById("diff-base-title").textContent = `Baseline · ${baseTag}`;
    document.getElementById("diff-cand-title").textContent = `Candidate · ${candTag}`;
    renderCompareClaims(document.getElementById("diff-base-claims"), caseRow.baseline_claims);
    renderCompareClaims(document.getElementById("diff-cand-claims"), caseRow.candidate_claims);
  }

  function isTypingTarget(target) {
    if (!target) return false;
    const tag = target.tagName;
    return (
      tag === "INPUT" ||
      tag === "TEXTAREA" ||
      tag === "SELECT" ||
      target.isContentEditable === true
    );
  }

  function bindEvents() {
    document.getElementById("nav-verify").addEventListener("click", () => switchView("verify"));
    document.getElementById("nav-diff").addEventListener("click", () => switchView("diff"));

    document.getElementById("toggle-composer").addEventListener("click", () => {
      const panel = document.getElementById("composer-panel");
      setComposerOpen(panel.hidden);
    });

    document.getElementById("file-upload").addEventListener("change", (event) => {
      const files = Array.from(event.target.files || []);
      state.attachedFiles = files;
      renderAttachedFiles();
      if (files.length) {
        showStatus(`Attached ${files.length} file(s). Click Verify answer to inspect.`);
      }
    });

    document.getElementById("verify-form").addEventListener("submit", (event) => {
      event.preventDefault();
      state.activeDemoId = null;
      renderDemoButtons();
      runVerify();
    });

    document.querySelectorAll("[data-claim-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.claimFilter = btn.dataset.claimFilter;
        updateClaimFilterButtons();
        const visible = getFilteredClaims();
        if (!visible.some((c) => c.claim_id === state.selectedClaimId)) {
          state.selectedClaimId = visible[0] ? visible[0].claim_id : null;
        }
        renderVerifyResults();
      });
    });

    document.querySelectorAll("[data-diff-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.diffFilter = btn.dataset.diffFilter;
        updateDiffFilterButtons();
        renderDiffView();
      });
    });

    document.getElementById("export-verify-json").addEventListener("click", () => {
      if (!state.verifyResponse) return;
      downloadBlob(
        JSON.stringify(state.verifyResponse.report, null, 2),
        "veridiff-report.json",
        "application/json"
      );
      showStatus("JSON report exported.");
    });

    document.getElementById("export-verify-md").addEventListener("click", () => {
      if (!state.verifyResponse) return;
      exportMarkdown("verify", state.verifyResponse.report);
    });

    document.getElementById("compare-runs-btn").addEventListener("click", compareSelectedRuns);
    document.getElementById("load-demo-diff-btn").addEventListener("click", loadDemoDiff);

    document.getElementById("export-diff-json").addEventListener("click", () => {
      if (!state.diffPayload) return;
      downloadBlob(
        JSON.stringify(state.diffPayload.diff, null, 2),
        "veridiff-eval-diff.json",
        "application/json"
      );
      showStatus("Eval diff JSON exported.");
    });

    document.getElementById("export-diff-md").addEventListener("click", () => {
      if (!state.diffPayload) return;
      exportMarkdown("eval_diff", state.diffPayload.diff);
    });

    document.addEventListener("keydown", (event) => {
      if (state.view !== "verify" || isTypingTarget(event.target)) return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key !== "j" && event.key !== "k") return;

      const claims = getFilteredClaims();
      if (!claims.length) return;
      event.preventDefault();
      const idx = claims.findIndex((c) => c.claim_id === state.selectedClaimId);
      const nextIdx =
        event.key === "j"
          ? idx < claims.length - 1
            ? idx + 1
            : 0
          : idx > 0
            ? idx - 1
            : claims.length - 1;
      selectClaim(claims[nextIdx].claim_id);
    });
  }

  initTheme();
  bindEvents();
  loadHealth();
  loadDemos();
  loadEvalRuns();
})();
