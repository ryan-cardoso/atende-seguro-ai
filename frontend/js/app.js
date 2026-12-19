/**
 * Interface do AtendeSeguro AI — ES Modules puro, sem dependências externas.
 * Todo texto dinâmico é inserido via textContent/createElement (proteção XSS).
 */

import { ApiError, api } from "./api.js";
import {
  BYOK_PRESETS,
  LABELS,
  getScenarios,
  getSelectedKb,
  state,
  translate,
} from "./state.js";

const $ = (id) => document.getElementById(id);

const URGENCY_RANK = { BAIXA: 0, MEDIA: 1, ALTA: 2, CRITICA: 3 };
const ACTOR_OPTIONS = [
  { value: "ATTENDANT", label: "Atendente" },
  { value: "SUPERVISOR", label: "Supervisor" },
];

let deskDecisionBusy = false;

/* --------------------------------------------------------------------------
   Utilitários seguros de DOM e formatação
   -------------------------------------------------------------------------- */

function el(tag, options = {}, children = []) {
  const node = document.createElement(tag);
  const { className, text, attrs, dataset } = options;

  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (attrs) {
    for (const [key, value] of Object.entries(attrs)) {
      if (value === null || value === undefined || value === false) continue;
      node.setAttribute(key, value === true ? "" : String(value));
    }
  }
  if (dataset) {
    for (const [key, value] of Object.entries(dataset)) {
      if (value !== undefined && value !== null) node.dataset[key] = String(value);
    }
  }
  appendChildren(node, children);
  return node;
}

function appendChildren(node, children) {
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child === null || child === undefined || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.append(document.createTextNode(String(child)));
    } else {
      node.append(child);
    }
  }
}

function clear(node) {
  if (node) node.replaceChildren();
}

function setFeedback(node, message, tone = "info") {
  if (!node) return;
  if (!message) {
    node.hidden = true;
    node.textContent = "";
    node.className = "inline-feedback";
    return;
  }
  node.hidden = false;
  node.textContent = message;
  let className = "inline-feedback";
  if (tone === "error") className += " is-error";
  if (tone === "success") className += " is-success";
  node.className = className;
}

function errorMessage(error, fallback = "Erro inesperado.") {
  if (error instanceof ApiError) return error.message || fallback;
  if (error && typeof error.message === "string" && error.message.trim()) {
    return error.message;
  }
  return fallback;
}

function showToast(message, tone = "info") {
  const region = $("toast-region");
  if (!region) return;
  const toast = el("div", {
    className: `toast${tone === "error" ? " is-error" : tone === "success" ? " is-success" : ""}`,
    text: message,
    attrs: { role: tone === "error" ? "alert" : "status" },
  });
  region.append(toast);
  window.setTimeout(() => {
    toast.remove();
  }, 4600);
}

function setButtonLoading(button, loading, labelNode, loadingText, idleText) {
  if (!button) return;
  button.classList.toggle("is-loading", loading);
  button.disabled = loading;
  if (labelNode) labelNode.textContent = loading ? loadingText : idleText;
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString("pt-BR", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function formatPercent(value, digits = 0) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return "—";
  return `${(numeric * 100).toFixed(digits)}%`;
}

function clampPercent(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return 0;
  return Math.max(0, Math.min(100, numeric));
}

function truncate(text, max = 100) {
  const value = String(text || "");
  if (value.length <= max) return value;
  return `${value.slice(0, max - 1)}…`;
}

function formatAuditDetails(details) {
  if (!details || typeof details !== "object") return "";
  return Object.entries(details)
    .map(([key, value]) => {
      if (Array.isArray(value)) {
        return `${key}: ${value.length ? value.join(", ") : "—"}`;
      }
      if (value && typeof value === "object") {
        try {
          return `${key}: ${JSON.stringify(value)}`;
        } catch {
          return `${key}: [objeto]`;
        }
      }
      if (typeof value === "boolean") return `${key}: ${value ? "sim" : "não"}`;
      if (value === null || value === undefined || value === "") {
        return `${key}: —`;
      }
      return `${key}: ${String(value)}`;
    })
    .join(" • ");
}

function severityTagClass(severity) {
  if (severity === "CRITICA") return "tag critical";
  if (severity === "ALTA") return "tag danger";
  return "tag warning";
}

function guardrailTagClass(status) {
  if (status === "BLOQUEADA_ESCALONAMENTO_HUMANO") return "tag danger";
  if (status === "REVISAO_OBRIGATORIA_SEM_FONTE") return "tag warning";
  return "tag success";
}

function decisionTagClass(decision) {
  if (decision === "APROVADA" || decision === "EDITADA_E_APROVADA") return "tag success";
  if (decision === "ESCALONADA") return "tag warning";
  if (decision === "REJEITADA") return "tag danger";
  return "tag";
}

function urgencyTagClass(urgency) {
  if (urgency === "CRITICA") return "tag critical";
  if (urgency === "ALTA") return "tag danger";
  if (urgency === "MEDIA") return "tag warning";
  return "tag brand";
}

function buildTriggersList(triggers) {
  const list = el("div", { className: "trigger-list" });
  for (const trigger of triggers) {
    const head = el("div", { className: "trigger-head" }, [
      el("span", { className: "trigger-code", text: trigger.code }),
      el("span", {
        className: severityTagClass(trigger.severity),
        text: translate(LABELS.urgency, trigger.severity),
      }),
    ]);
    const item = el("div", { className: "trigger-item" }, [
      head,
      el("span", { className: "trigger-reason", text: trigger.reason }),
    ]);
    if (trigger.rule_reference) {
      item.append(
        el("span", {
          className: "trigger-ref",
          text: `Regra: ${trigger.rule_reference}`,
        }),
      );
    }
    list.append(item);
  }
  return list;
}

/* --------------------------------------------------------------------------
   Inicialização e cabeçalho
   -------------------------------------------------------------------------- */

async function init() {
  bindEvents();
  updateByokVisibility();
  renderScenarios();

  try {
    await loadKnowledgeBases({ keepSelection: false });
    await loadDocuments();
  } catch (error) {
    showToast(errorMessage(error, "Falha ao carregar bases de conhecimento."), "error");
  }
}

function bindEvents() {
  const tabButtons = Array.from(document.querySelectorAll(".tab-button"));
  for (const button of tabButtons) {
    button.addEventListener("click", () => activateTab(button.dataset.tab));
  }

  $("kb-select").addEventListener("change", handleKbChange);
  $("mode-select").addEventListener("change", handleModeChange);

  for (const button of document.querySelectorAll("[data-byok-preset]")) {
    button.addEventListener("click", () => applyByokPreset(button.dataset.byokPreset));
  }

  $("restore-seed-btn").addEventListener("click", () => handleRestoreSeed());
  $("export-csv-btn").addEventListener("click", () => handleExportCSV());

  $("triage-form").addEventListener("submit", handleTriageSubmit);
  $("clear-form-btn").addEventListener("click", clearTriageForm);
  $("copy-reply-btn").addEventListener("click", handleCopyReply);
  $("new-attendance-btn").addEventListener("click", handleNewAttendance);

  $("actor-select").addEventListener("change", updateDeskGovernance);
  $("reviewer-note").addEventListener("input", updateDeskGovernance);
  $("btn-approve").addEventListener("click", () => submitDeskDecision("APROVADA"));
  $("btn-edit-approve").addEventListener("click", () =>
    submitDeskDecision("EDITADA_E_APROVADA"),
  );
  $("btn-escalate").addEventListener("click", () => submitDeskDecision("ESCALONADA"));

  $("rag-search-form").addEventListener("submit", handleRagSearch);
  $("upload-form").addEventListener("submit", handleUpload);
  $("refresh-tickets-btn").addEventListener("click", () => loadTickets());
  for (const id of ["filter-guardrail", "filter-decision", "filter-urgency"]) {
    $(id).addEventListener("change", () => {
      clearQueueSelection();
      loadTickets();
    });
  }

  $("refresh-metrics-btn").addEventListener("click", () => loadMetrics());
  $("run-evals-btn").addEventListener("click", handleRunEvals);
  for (const button of document.querySelectorAll("[data-eval-filter]")) {
    button.addEventListener("click", () => {
      state.evalFilter = button.dataset.evalFilter || "all";
      updateEvalFilterButtons();
      renderEvalTable();
    });
  }
}

function activateTab(tab) {
  if (!tab) return;
  state.activeTab = tab;

  for (const button of document.querySelectorAll(".tab-button")) {
    const active = button.dataset.tab === tab;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-selected", active ? "true" : "false");
  }

  const panels = {
    desk: $("tab-desk"),
    knowledge: $("tab-knowledge"),
    queue: $("tab-queue"),
    quality: $("tab-quality"),
  };
  for (const [key, panel] of Object.entries(panels)) {
    if (panel) panel.hidden = key !== tab;
  }

  if (tab === "knowledge") {
    loadDocuments();
  } else if (tab === "queue") {
    loadTickets();
  } else if (tab === "quality") {
    loadMetrics();
    loadLatestEval();
  }
}

async function loadKnowledgeBases({ keepSelection = true } = {}) {
  const bases = await api.listKnowledgeBases();
  state.knowledgeBases = Array.isArray(bases) ? bases : [];

  const select = $("kb-select");
  clear(select);
  for (const base of state.knowledgeBases) {
    select.append(
      el("option", {
        text: `${base.name} (${base.document_count} docs)`,
        attrs: { value: base.id },
      }),
    );
  }

  const ids = state.knowledgeBases.map((base) => base.id);
  const previous = keepSelection ? state.selectedKbId : null;
  if (previous && ids.includes(previous)) {
    state.selectedKbId = previous;
  } else if (ids.includes("delivery_alimenticio")) {
    state.selectedKbId = "delivery_alimenticio";
  } else {
    state.selectedKbId = ids[0] || null;
  }
  select.value = state.selectedKbId || "";

  renderKnowledgeSummary();
  renderScenarios();
}

function handleKbChange(event) {
  state.selectedKbId = event.target.value || null;
  state.openDocIds.clear();
  resetTriageDisplay();
  clear($("rag-results"));
  setFeedback($("rag-search-feedback"), "");
  renderKnowledgeSummary();
  renderScenarios();
  loadDocuments();
  showToast(
    `Base ativa: ${getSelectedKb()?.name || state.selectedKbId || "—"}`,
    "info",
  );
}

function handleModeChange(event) {
  state.mode = event.target.value;
  updateByokVisibility();
  if (state.mode !== "byok") {
    $("byok-api-key").value = "";
  }
}

function updateByokVisibility() {
  const panel = $("byok-panel");
  const isByok = $("mode-select").value === "byok";
  panel.hidden = !isByok;
}

function applyByokPreset(presetName) {
  const preset = BYOK_PRESETS[presetName];
  if (!preset) return;
  $("byok-base-url").value = preset.baseUrl;
  $("byok-model").value = preset.model;
  $("byok-api-key").focus();
  const label = presetName === "nvidia_qwen" ? "NVIDIA NIM (Qwen 72B)" : presetName === "nvidia" ? "NVIDIA NIM" : "OpenAI";
  showToast(`Preset ${label} aplicado.`, "info");
}

/* --------------------------------------------------------------------------
   Aba 1 — Mesa do Atendente
   -------------------------------------------------------------------------- */

function renderScenarios() {
  const container = $("quick-scenarios");
  clear(container);
  for (const scenario of getScenarios()) {
    const button = el(
      "button",
      {
        className: `scenario-button${
          scenario.tone === "normal" ? "" : ` tone-${scenario.tone}`
        }`,
        attrs: { type: "button" },
      },
      [
        el("span", { className: "scenario-top" }, [
          el("span", { className: "scenario-label", text: scenario.label }),
          el("span", { className: "scenario-tag", text: scenario.tag }),
        ]),
        el("span", { className: "scenario-message", text: scenario.message }),
      ],
    );
    button.addEventListener("click", () => fillScenario(scenario));
    container.append(button);
  }
}

function fillScenario(scenario) {
  $("customer-name").value = scenario.customerName || "Cliente Exemplo";
  const channelSelect = $("channel");
  const optionExists = Array.from(channelSelect.options).some(
    (option) => option.value === scenario.channel,
  );
  channelSelect.value = optionExists ? scenario.channel : "WhatsApp";
  $("message").value = scenario.message || "";
  setFeedback($("triage-form-feedback"), "");
  $("message").focus();
}

function clearTriageForm() {
  $("customer-name").value = "";
  $("message").value = "";
  setFeedback($("triage-form-feedback"), "");
  $("byok-api-key").value = "";
  $("customer-name").focus();
}

async function handleCopyReply() {
  const draft = $("draft-reply");
  if (!draft || !draft.value.trim()) {
    showToast("Não há rascunho para copiar.", "info");
    return;
  }
  try {
    await navigator.clipboard.writeText(draft.value);
    showToast("Resposta copiada para a área de transferência.", "success");
  } catch {
    showToast("Não foi possível copiar a resposta.", "error");
  }
}

async function handleNewAttendance() {
  clearTriageForm();
  resetTriageDisplay();
  setFeedback($("triage-form-feedback"), "");
  showToast("Novo atendimento iniciado.", "info");
}

async function handleRestoreSeed() {
  const kbId = state.selectedKbId;
  if (!kbId) {
    showToast("Selecione uma base de conhecimento.", "error");
    return;
  }
  const btn = $("restore-seed-btn");
  const originalLabel = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Restaurando...";
  try {
    await api.restoreSeed(kbId);
    showToast("Base padrão restaurada e reindexada.", "success");
    await loadKnowledgeBases({ keepSelection: true });
    await loadDocuments();
  } catch (error) {
    const message = errorMessage(error, "Falha ao restaurar a base padrão.");
    setFeedback($("restore-feedback"), message, "error");
    showToast(message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = originalLabel;
  }
}

async function handleExportCSV() {
  const btn = $("export-csv-btn");
  const originalLabel = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Exportando...";
  try {
    const text = await api.exportTickets("csv");
    const blob = new Blob([text], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "tickets_atendeseguro.csv";
    document.body.append(a);
    a.click();
    document.body.remove(a);
    URL.revokeObjectURL(url);
    showToast("Tickets exportados para CSV (Excel).", "success");
  } catch (error) {
    const message = errorMessage(error, "Falha ao exportar tickets.");
    setFeedback($("queue-feedback"), message, "error");
    showToast(message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = originalLabel;
  }
}

function resetTriageDisplay() {
  state.currentResult = null;
  state.currentDecision = null;
  $("triage-empty").hidden = false;
  $("triage-result").hidden = true;
  $("result-ticket-id").hidden = true;
  clear($("triage-result").querySelector("#lock-banner"));
  clear($("classification-badges"));
  clear($("citations-list"));
  setFeedback($("decision-feedback"), "");
}

async function handleTriageSubmit(event) {
  event.preventDefault();
  const feedback = $("triage-form-feedback");
  setFeedback(feedback, "");

  const customerName = $("customer-name").value.trim();
  const channel = $("channel").value;
  const message = $("message").value.trim();
  const mode = $("mode-select").value;

  if (!customerName || !message) {
    setFeedback(
      feedback,
      "Informe o nome do cliente e a mensagem recebida para executar a triagem.",
      "error",
    );
    return;
  }
  if (!state.selectedKbId) {
    setFeedback(feedback, "Selecione uma base de conhecimento no topo.", "error");
    return;
  }

  const payload = {
    kb_id: state.selectedKbId,
    customer_name: customerName,
    channel,
    message,
    synthesizer_mode: mode,
  };

  const apiKey = $("byok-api-key").value.trim();
  if (mode === "byok") {
    const baseUrl = $("byok-base-url").value.trim();
    const model = $("byok-model").value.trim();
    if (!baseUrl || !model || !apiKey) {
      setFeedback(
        feedback,
        "Modo BYOK exige endpoint base, modelo e API Key (usada somente em memória).",
        "error",
      );
      return;
    }
    payload.llm_config = {
      base_url: baseUrl,
      model,
      timeout_seconds: 15,
    };
  }

  const button = $("analyze-btn");
  const label = $("analyze-btn-label");
  setButtonLoading(button, true, label, "Analisando mensagem...", "Analisar e Triar Mensagem");

  try {
    const result = await api.analyzeTriage(payload, mode === "byok" ? apiKey : "");
    state.currentResult = result;
    state.currentDecision = null;
    renderTriageResult(result);
    showToast(`Triagem concluída: ${translate(LABELS.intent, result.intent)}.`, "success");
  } catch (error) {
    const messageText = errorMessage(error, "Não foi possível analisar a mensagem.");
    setFeedback(feedback, messageText, "error");
    showToast(messageText, "error");
  } finally {
    setButtonLoading(button, false, label, "Analisando mensagem...", "Analisar e Triar Mensagem");
    if (mode === "byok") {
      $("byok-api-key").value = "";
    }
  }
}

function renderTriageResult(result) {
  $("triage-empty").hidden = true;
  $("triage-result").hidden = false;
  const chip = $("result-ticket-id");
  chip.hidden = false;
  chip.textContent = `Ticket ${result.ticket_id}`;

  renderLockBanner(result);
  renderClassificationBadges(result);

  const fallbackAlert = $("fallback-alert");
  clear(fallbackAlert);
  if (result.fallback_notice) {
    fallbackAlert.hidden = false;
    fallbackAlert.append(
      el("span", { text: "Fallback aplicado: " }),
      el("strong", { text: result.fallback_notice }),
    );
  } else {
    fallbackAlert.hidden = true;
  }

  renderCitations(result.citations || []);

  $("draft-reply").value = result.suggested_reply || "";
  $("reviewer-note").value = "";
  $("actor-select").value = "ATTENDANT";
  setFeedback($("decision-feedback"), "");
  updateDeskGovernance();
}

function renderLockBanner(result) {
  const banner = $("lock-banner");
  clear(banner);

  const status = result.guardrail_status;
  let variant = "is-released";
  let title = "Liberado para revisão humana";
  let subtitle =
    "Nenhum guardrail bloqueante foi acionado. Revise o rascunho e registre a decisão humana.";

  if (status === "BLOQUEADA_ESCALONAMENTO_HUMANO") {
    variant = "is-blocked";
    title = "TRAVA HUMANA — Escalonamento obrigatório";
    subtitle =
      "Guardrail determinístico bloqueou a liberação automática. Aprovar ou editar exige ator SUPERVISOR com observação interna; o atendente deve escalonar.";
  } else if (status === "REVISAO_OBRIGATORIA_SEM_FONTE") {
    variant = "is-review";
    title = "Revisão obrigatória — sem fonte confiável";
    subtitle =
      "A base de conhecimento não sustenta uma resposta automática. Revise manualmente antes de decidir.";
  }

  banner.className = `lock-banner ${variant}`;
  banner.append(
    el("div", { className: "lock-banner-head" }, [
      el("span", { text: status === "BLOQUEADA_ESCALONAMENTO_HUMANO" ? "⛔" : "🛡️" }),
      el("span", { text: title }),
    ]),
    el("div", { className: "lock-banner-sub", text: subtitle }),
  );

  const triggers = result.guardrail_triggers || [];
  if (triggers.length) {
    banner.append(buildTriggersList(triggers));
  } else {
    banner.append(
      el("div", {
        className: "lock-banner-sub",
        text: "Nenhum trigger de guardrail foi acionado para esta mensagem.",
      }),
    );
  }
}

function renderClassificationBadges(result) {
  const container = $("classification-badges");
  clear(container);

  const urgencyTone =
    result.urgency === "CRITICA" || result.urgency === "ALTA" ? "tone-danger" : "tone-brand";
  const badges = [
    {
      label: "Intenção",
      value: translate(LABELS.intent, result.intent),
      tone: result.intent === "FORA_DE_ESCOPO" ? "tone-warning" : "tone-brand",
    },
    {
      label: "Urgência",
      value: translate(LABELS.urgency, result.urgency),
      tone: urgencyTone,
    },
    {
      label: "Sentimento",
      value: translate(LABELS.sentiment, result.sentiment),
      tone:
        result.sentiment === "CRITICO" || result.sentiment === "FRUSTRADO"
          ? "tone-warning"
          : "tone-success",
    },
    {
      label: "Confiança",
      value: formatPercent(result.confidence_score),
      tone: "tone-success",
    },
    {
      label: "Top Score RAG",
      value: Number(result.retrieval_top_score || 0).toFixed(3),
      tone: result.retrieval_top_score > 0 ? "tone-brand" : "tone-warning",
    },
    {
      label: "Motor usado",
      value:
        result.synthesizer_used === "deterministic"
          ? "Demo Determinístico"
          : result.synthesizer_used,
      tone: "tone-brand",
    },
    {
      label: "Latência",
      value: `${result.latency_ms ?? 0} ms`,
    },
  ];

  for (const badge of badges) {
    container.append(
      el("div", { className: "badge-card" }, [
        el("span", { className: "badge-card-label", text: badge.label }),
        el("span", {
          className: `badge-card-value${badge.tone ? ` ${badge.tone}` : ""}`,
          text: badge.value,
        }),
      ]),
    );
  }
}

function renderCitations(citations) {
  const container = $("citations-list");
  clear(container);
  $("citations-count").textContent = `${citations.length} fonte${citations.length === 1 ? "" : "s"}`;

  if (!citations.length) {
    container.append(
      el("div", { className: "empty-state compact" }, [
        el("h3", { text: "Nenhuma fonte citável acima do limiar" }),
        el("p", {
          text: "O RAG não encontrou trechos com score suficiente na base ativa. A resposta não deve inventar informações fora da base.",
        }),
      ]),
    );
    return;
  }

  citations.forEach((citation, index) => {
    const pct = clampPercent(Number(citation.score) * 100);
    const meta = el("div", { className: "citation-meta" });
    if (citation.policy_code) {
      meta.append(el("span", { className: "policy-code", text: citation.policy_code }));
    }
    if (citation.section_title) {
      meta.append(el("span", { text: citation.section_title }));
    }
    if (citation.filename) {
      meta.append(el("span", { text: `• ${citation.filename}` }));
    }

    const scoreFill = el("div", { className: "score-fill" });
    scoreFill.style.width = `${pct}%`;

    container.append(
      el("article", { className: "citation-card" }, [
        el("div", { className: "citation-head" }, [
          el("div", {}, [
            el("div", {
              className: "citation-title",
              text: `${index + 1}. ${citation.doc_title}`,
            }),
            meta,
          ]),
          el("div", { className: "score-box" }, [
            el("div", {
              className: "score-value",
              text: `Relevância ${Math.round(pct)}%`,
            }),
            el("div", { className: "score-track" }, [scoreFill]),
          ]),
        ]),
        el("p", { className: "citation-content", text: citation.content }),
      ]),
    );
  });
}

function getGovernanceState(status, actor, note, draft, decision) {
  const blocked = status === "BLOQUEADA_ESCALONAMENTO_HUMANO";
  const hasNote = Boolean((note || "").trim());
  const hasDraft = Boolean((draft || "").trim());
  const finished = Boolean(decision);

  if (finished) {
    return {
      blocked,
      note: `Decisão humana já registrada: ${translate(LABELS.decision, decision)}. Novas decisões estão bloqueadas para este ticket.`,
      noteClass: "is-success",
      disableApprove: true,
      disableEdit: true,
      disableEscalate: true,
      escalateAttention: false,
      disableReject: true,
    };
  }

  if (blocked && actor === "ATTENDANT") {
    return {
      blocked,
      note: "Ticket bloqueado pela Trava Humana. O Atendente não pode aprovar nem editar diretamente: use “Escalonar para Supervisor”. Aprovação direta exige ator SUPERVISOR com observação interna obrigatória.",
      noteClass: "is-danger",
      disableApprove: true,
      disableEdit: true,
      disableEscalate: false,
      escalateAttention: true,
      disableReject: false,
    };
  }

  if (blocked && actor === "SUPERVISOR") {
    return {
      blocked,
      note: hasNote
        ? "Ator SUPERVISOR com justificativa preenchida: aprovação ou edição será registrada como intervenção de supervisão na auditoria."
        : "Ticket bloqueado pela Trava Humana. Como SUPERVISOR, preencha a observação interna (reviewer_note) para liberar “Aprovar” ou “Editar e Aprovar”. Sem justificativa, apenas escalonar/rejeitar é possível.",
      noteClass: "is-warning",
      disableApprove: !hasNote,
      disableEdit: !hasNote || !hasDraft,
      disableEscalate: false,
      escalateAttention: false,
      disableReject: false,
    };
  }

  if (status === "REVISAO_OBRIGATORIA_SEM_FONTE") {
    return {
      blocked,
      note: "Revisão obrigatória sem fonte confiável: confira manualmente o rascunho antes de aprovar. Nenhuma resposta é enviada sem decisão humana.",
      noteClass: "is-warning",
      disableApprove: !hasDraft,
      disableEdit: !hasDraft,
      disableEscalate: false,
      escalateAttention: false,
      disableReject: false,
    };
  }

  return {
    blocked,
    note: "Fluxo liberado para revisão humana. A IA nunca envia mensagens sozinha: confira o rascunho e registre a decisão.",
    noteClass: "is-success",
    disableApprove: !hasDraft,
    disableEdit: !hasDraft,
    disableEscalate: false,
    escalateAttention: false,
    disableReject: false,
  };
}

function updateDeskGovernance() {
  const result = state.currentResult;
  if (!result) return;

  const noteNode = $("governance-note");
  const actor = $("actor-select").value;
  const note = $("reviewer-note").value;
  const draft = $("draft-reply").value;
  const decision = state.currentDecision ? state.currentDecision.ticket.human_decision : null;

  const gov = getGovernanceState(result.guardrail_status, actor, note, draft, decision);
  noteNode.className = `governance-note ${gov.noteClass}`;
  noteNode.textContent = gov.note;

  const busy = deskDecisionBusy;
  $("btn-approve").disabled = busy || gov.disableApprove;
  $("btn-edit-approve").disabled = busy || gov.disableEdit;
  $("btn-escalate").disabled = busy || gov.disableEscalate;
  $("btn-escalate").classList.toggle(
    "is-escalate-attention",
    gov.escalateAttention && !busy,
  );
}

async function submitDeskDecision(decision) {
  const result = state.currentResult;
  if (!result || deskDecisionBusy) return;
  const feedback = $("decision-feedback");
  setFeedback(feedback, "");

  if (state.currentDecision) {
    setFeedback(feedback, "Este ticket já possui decisão registrada.", "error");
    return;
  }

  const actor = $("actor-select").value;
  const reviewerNote = $("reviewer-note").value.trim();
  const draft = $("draft-reply").value.trim();
  const blocked = result.guardrail_status === "BLOQUEADA_ESCALONAMENTO_HUMANO";
  const approval = decision === "APROVADA" || decision === "EDITADA_E_APROVADA";

  if (blocked && approval && actor !== "SUPERVISOR") {
    setFeedback(
      feedback,
      "Ticket bloqueado exige SUPERVISOR com observação interna. O Atendente deve usar “Escalonar para Supervisor”.",
      "error",
    );
    return;
  }
  if (blocked && approval && !reviewerNote) {
    setFeedback(
      feedback,
      "Preencha a observação interna (reviewer_note) para o SUPERVISOR justificar a liberação.",
      "error",
    );
    return;
  }
  if (decision === "EDITADA_E_APROVADA" && !draft) {
    setFeedback(feedback, "Para editar e aprovar, o texto final não pode ficar vazio.", "error");
    return;
  }

  const payload = { decision, actor };
  if (approval) {
    payload.final_reply = draft;
  }
  if (reviewerNote) payload.reviewer_note = reviewerNote;

  deskDecisionBusy = true;
  updateDeskGovernance();
  try {
    const response = await api.submitDecision(result.ticket_id, payload);
    state.currentDecision = response;
    state.currentResult = {
      ...result,
      human_decision: response.ticket.human_decision,
    };
    updateDeskGovernance();
    setFeedback(
      feedback,
      `Decisão registrada: ${translate(LABELS.decision, response.ticket.human_decision)} • auditoria ${response.audit_log.action}.`,
      "success",
    );
    showToast("Decisão humana registrada na auditoria.", "success");
  } catch (error) {
    const message = errorMessage(error, "Não foi possível registrar a decisão.");
    setFeedback(feedback, message, "error");
    showToast(message, "error");
  } finally {
    deskDecisionBusy = false;
    updateDeskGovernance();
  }
}

/* --------------------------------------------------------------------------
   Aba 2 — Base de Conhecimento (RAG)
   -------------------------------------------------------------------------- */

function renderKnowledgeSummary() {
  const base = getSelectedKb();
  const summary = $("kb-summary");
  if (!base) {
    summary.textContent = "Selecione uma base de conhecimento para consultar o RAG.";
    return;
  }
  summary.textContent = `${base.description || "Base operacional"} • Alçada de estorno: R$ ${Number(
    base.refund_limit_brl,
  ).toFixed(2)} • ${base.document_count} documento(s) • ${base.chunk_count} chunk(s) indexado(s).`;
}

async function handleRagSearch(event) {
  event.preventDefault();
  const feedback = $("rag-search-feedback");
  const query = $("rag-query").value.trim();
  const topK = Number($("rag-top-k").value);
  const kbId = state.selectedKbId;
  setFeedback(feedback, "");

  if (!kbId) {
    setFeedback(feedback, "Selecione uma base de conhecimento.", "error");
    return;
  }
  if (!query) {
    setFeedback(feedback, "Informe um termo de busca não vazio.", "error");
    return;
  }

  const button = $("rag-search-btn");
  const originalLabel = button.textContent;
  button.disabled = true;
  button.textContent = "Buscando...";
  try {
    const results = await api.searchKnowledge(kbId, query, topK);
    if (state.selectedKbId !== kbId) return;
    renderRagResults(results);
    if (!results.length) {
      setFeedback(
        feedback,
        `Nenhum trecho recuperado para “${query}”. Ajuste os termos ou verifique a base.`,
        "info",
      );
    }
  } catch (error) {
    const message = errorMessage(error, "Falha ao consultar o RAG.");
    setFeedback(feedback, message, "error");
    showToast(message, "error");
  } finally {
    button.disabled = false;
    button.textContent = originalLabel;
  }
}

function renderRagResults(results) {
  const container = $("rag-results");
  clear(container);
  results.forEach((item, index) => {
    const pct = clampPercent(Number(item.score) * 100);
    const fill = el("div", { className: "score-fill" });
    fill.style.width = `${pct}%`;

    const meta = el("div", { className: "citation-meta" });
    if (item.policy_code) {
      meta.append(el("span", { className: "policy-code", text: item.policy_code }));
    }
    if (item.section_title) meta.append(el("span", { text: item.section_title }));
    meta.append(el("span", { text: `• ${item.method || "lexical"}` }));
    meta.append(el("span", { text: `• chunk #${item.chunk_index}` }));

    container.append(
      el("article", { className: "rag-result" }, [
        el("div", { className: "rag-result-head" }, [
          el("div", {}, [
            el("div", { className: "rag-result-title" }, [
              el("span", { className: "rag-rank", text: String(index + 1) }),
              el("span", { text: item.doc_title }),
            ]),
            meta,
          ]),
          el("div", { className: "score-box" }, [
            el("div", {
              className: "score-value",
              text: `Score ${Number(item.score).toFixed(4)} (${Math.round(pct)}%)`,
            }),
            el("div", { className: "score-track" }, [fill]),
          ]),
        ]),
        el("p", { className: "citation-content", text: item.content }),
      ]),
    );
  });
}

async function handleUpload(event) {
  event.preventDefault();
  const feedback = $("upload-feedback");
  const fileInput = $("doc-file");
  const titleInput = $("doc-title");
  const file = fileInput.files && fileInput.files[0];
  const kbId = state.selectedKbId;
  setFeedback(feedback, "");

  if (!kbId) {
    setFeedback(feedback, "Selecione uma base de conhecimento.", "error");
    return;
  }
  if (!file) {
    setFeedback(feedback, "Escolha um arquivo .md, .txt ou .pdf para enviar.", "error");
    return;
  }

  const button = $("upload-btn");
  const idleLabel = "Enviar e Indexar";
  button.disabled = true;
  button.classList.add("is-loading");
  const labelNode = button.lastChild;
  const originalTail = labelNode && labelNode.nodeType === Node.TEXT_NODE ? labelNode.textContent : null;
  if (originalTail !== null) labelNode.textContent = " Enviando...";

  try {
    const document_ = await api.uploadDocument(kbId, file, titleInput.value);
    if (state.selectedKbId === kbId) {
      setFeedback(
        feedback,
        `Documento “${document_.title}” (${document_.filename}) indexado com ${document_.chunk_count} chunk(s).`,
        "success",
      );
      showToast("Documento indexado e RAG reindexado.", "success");
      fileInput.value = "";
      titleInput.value = "";
      state.chunksByKb.delete(kbId);
      await loadKnowledgeBases({ keepSelection: true });
      await loadDocuments();
    }
  } catch (error) {
    const message = errorMessage(error, "Falha ao enviar o documento.");
    setFeedback(feedback, message, "error");
    showToast(message, "error");
  } finally {
    button.disabled = false;
    button.classList.remove("is-loading");
    if (originalTail !== null && labelNode) labelNode.textContent = ` ${idleLabel}`;
  }
}

async function loadDocuments() {
  const kbId = state.selectedKbId;
  if (!kbId) {
    renderDocuments([]);
    return;
  }
  try {
    const docs = await api.listDocuments(kbId);
    if (state.selectedKbId !== kbId) return;
    renderDocuments(docs);
  } catch (error) {
    setFeedback($("docs-feedback"), errorMessage(error, "Falha ao listar documentos."), "error");
  }
}

function renderDocuments(docs) {
  const container = $("knowledge-docs");
  clear(container);
  $("docs-count").textContent = `${docs.length} documento${docs.length === 1 ? "" : "s"}`;

  const seedBadge = $("seed-badge");
  if (seedBadge) {
    const hasSeed = docs.some((doc) => String(doc.id || "").startsWith("doc_seed_"));
    seedBadge.hidden = !hasSeed;
  }

  if (!docs.length) {
    container.append(
      el("div", { className: "empty-state compact" }, [
        el("h3", { text: "Nenhum documento indexado" }),
        el("p", { text: "Envie um arquivo .md, .txt ou .pdf para começar a base." }),
      ]),
    );
    return;
  }

  const kbId = state.selectedKbId;
  for (const doc of docs) {
    const isOpen = state.openDocIds.has(doc.id);
    const wrapper = el("article", { className: "doc-item" });

    const toggleBtn = el("button", {
      className: "btn btn-outline btn-sm",
      text: isOpen ? "Ocultar chunks" : "Ver chunks",
      attrs: { type: "button", "aria-expanded": isOpen ? "true" : "false" },
    });
    toggleBtn.addEventListener("click", () => toggleDocumentChunks(kbId, doc.id));

    const removeBtn = el("button", {
      className: "btn btn-danger btn-sm",
      text: "Remover",
      attrs: { type: "button" },
    });
    removeBtn.addEventListener("click", () => handleDeleteDocument(kbId, doc));

    wrapper.append(
      el("div", { className: "doc-header" }, [
        el("div", { className: "doc-main" }, [
          el("div", { className: "doc-title", text: doc.title }),
          el("div", { className: "doc-meta" }, [
            el("span", { text: doc.filename }),
            el("span", { text: `• ${doc.chunk_count} chunk(s)` }),
            el("span", { text: `• ${formatDate(doc.created_at)}` }),
          ]),
        ]),
        el("div", { className: "doc-actions" }, [toggleBtn, removeBtn]),
      ]),
    );

    if (isOpen) {
      const body = el("div", { className: "doc-body" });
      const cached = state.chunksByKb.get(kbId);
      if (!cached) {
        body.append(el("p", { className: "cell-muted", text: "Carregando chunks..." }));
      } else {
        const docChunks = cached
          .filter((chunk) => chunk.doc_id === doc.id)
          .sort((a, b) => a.chunk_index - b.chunk_index);
        if (!docChunks.length) {
          body.append(el("p", { className: "cell-muted", text: "Nenhum chunk encontrado." }));
        }
        for (const chunk of docChunks) {
          const head = el("div", { className: "chunk-head" }, [
            el("span", { text: `Chunk #${chunk.chunk_index}` }),
          ]);
          if (chunk.policy_code) {
            head.append(el("span", { className: "policy-code", text: chunk.policy_code }));
          }
          if (chunk.section_title) head.append(el("span", { text: chunk.section_title }));
          body.append(
            el("div", { className: "chunk-card" }, [
              head,
              el("p", { className: "chunk-content", text: chunk.content }),
            ]),
          );
        }
      }
      wrapper.append(body);
    }

    container.append(wrapper);
  }
}

async function toggleDocumentChunks(kbId, docId) {
  if (state.openDocIds.has(docId)) {
    state.openDocIds.delete(docId);
    await loadDocuments();
    return;
  }
  state.openDocIds.add(docId);
  if (!state.chunksByKb.has(kbId)) {
    renderDocumentsWithCacheOnly(kbId);
    try {
      const chunks = await api.listChunks(kbId, 2000);
      state.chunksByKb.set(kbId, Array.isArray(chunks) ? chunks : []);
    } catch (error) {
      state.openDocIds.delete(docId);
      state.chunksByKb.delete(kbId);
      setFeedback($("docs-feedback"), errorMessage(error, "Falha ao carregar chunks."), "error");
    }
  }
  if (state.selectedKbId === kbId) {
    await loadDocuments();
  }
}

function renderDocumentsWithCacheOnly() {
  // Força uma renderização imediata sem chamada extra; os dados atuais são
  // recarregados em seguida por toggleDocumentChunks/loadDocuments.
  const docsContainer = $("knowledge-docs");
  if (!docsContainer) return;
  for (const wrapper of docsContainer.querySelectorAll(".doc-item")) {
    if (!wrapper.querySelector(".doc-body")) {
      wrapper.append(
        el("div", { className: "doc-body" }, [
          el("p", { className: "cell-muted", text: "Carregando chunks..." }),
        ]),
      );
    }
  }
}

async function handleDeleteDocument(kbId, doc) {
  const confirmed = window.confirm(
    `Remover o documento “${doc.title}” (${doc.filename}) da base? Os chunks serão excluídos e o RAG será reindexado.`,
  );
  if (!confirmed) return;
  try {
    await api.deleteDocument(kbId, doc.id);
    state.openDocIds.delete(doc.id);
    state.chunksByKb.delete(kbId);
    setFeedback(
      $("docs-feedback"),
      `Documento “${doc.title}” removido e RAG reindexado.`,
      "success",
    );
    showToast("Documento removido da base.", "success");
    if (state.selectedKbId === kbId) {
      clear($("rag-results"));
      await loadKnowledgeBases({ keepSelection: true });
      await loadDocuments();
    }
  } catch (error) {
    const message = errorMessage(error, "Falha ao remover o documento.");
    setFeedback($("docs-feedback"), message, "error");
    showToast(message, "error");
  }
}

/* --------------------------------------------------------------------------
   Aba 3 — Fila & Trilha de Auditoria
   -------------------------------------------------------------------------- */

function clearQueueSelection() {
  state.queue.selectedTicketId = null;
  state.queue.selectedTicket = null;
  renderTicketDetail(null);
}

async function loadTickets() {
  const feedback = $("queue-feedback");
  setFeedback(feedback, "");
  const filters = {
    guardrail_status: $("filter-guardrail").value || undefined,
    human_decision: $("filter-decision").value || undefined,
    urgency: $("filter-urgency").value || undefined,
    limit: 100,
  };
  try {
    const tickets = await api.listTickets(filters);
    state.queue.tickets = Array.isArray(tickets) ? tickets : [];
    if (
      state.queue.selectedTicketId &&
      !state.queue.tickets.some((ticket) => ticket.id === state.queue.selectedTicketId)
    ) {
      state.queue.selectedTicketId = null;
      state.queue.selectedTicket = null;
      renderTicketDetail(null);
    }
    renderTicketList();
  } catch (error) {
    const message = errorMessage(error, "Falha ao carregar a fila de tickets.");
    setFeedback(feedback, message, "error");
    showToast(message, "error");
  }
}

function renderTicketList() {
  const container = $("tickets-list");
  clear(container);
  const tickets = state.queue.tickets;
  if (!tickets.length) {
    container.append(
      el("div", { className: "empty-state compact" }, [
        el("h3", { text: "Nenhum ticket encontrado" }),
        el("p", {
          text: "Ajuste os filtros ou analise uma nova mensagem na Mesa do Atendente.",
        }),
      ]),
    );
    return;
  }

  for (const ticket of tickets) {
    const active = ticket.id === state.queue.selectedTicketId;
    const button = el(
      "button",
      {
        className: `ticket-item${active ? " is-active" : ""}`,
        attrs: { type: "button" },
      },
      [
        el("span", { className: "ticket-item-top" }, [
          el("span", { className: "ticket-customer", text: ticket.customer_name }),
          el("span", { className: "ticket-id", text: ticket.id }),
        ]),
        el("span", { className: "ticket-preview", text: ticket.customer_message }),
        el("span", { className: "ticket-tags" }, [
          el("span", {
            className: "tag brand",
            text: translate(LABELS.intent, ticket.intent),
          }),
          el("span", {
            className: urgencyTagClass(ticket.urgency),
            text: translate(LABELS.urgency, ticket.urgency),
          }),
          el("span", {
            className: guardrailTagClass(ticket.guardrail_status),
            text:
              ticket.guardrail_status === "BLOQUEADA_ESCALONAMENTO_HUMANO"
                ? "Bloqueada"
                : ticket.guardrail_status === "LIBERADO_PARA_REVISAO"
                  ? "Liberada"
                  : "Revisão",
          }),
          el("span", {
            className: decisionTagClass(ticket.human_decision),
            text: translate(LABELS.decision, ticket.human_decision),
          }),
        ]),
      ],
    );
    button.addEventListener("click", () => selectTicket(ticket.id));
    container.append(button);
  }
}

async function selectTicket(ticketId) {
  state.queue.selectedTicketId = ticketId;
  renderTicketList();
  const detail = $("ticket-detail");
  clear(detail);
  detail.append(el("p", { className: "cell-muted", text: "Carregando ticket..." }));
  try {
    const ticket = await api.getTicket(ticketId);
    if (state.queue.selectedTicketId !== ticketId) return;
    state.queue.selectedTicket = ticket;
    renderTicketDetail(ticket);
  } catch (error) {
    const message = errorMessage(error, "Falha ao carregar o ticket.");
    setFeedback($("queue-feedback"), message, "error");
    showToast(message, "error");
    if (state.queue.selectedTicketId === ticketId) {
      clear(detail);
      detail.append(el("p", { className: "cell-muted", text: message }));
    }
  }
}

function createTicketPlaceholder() {
  return el("div", { className: "empty-state compact" }, [
    el("h3", { text: "Selecione um ticket" }),
    el("p", {
      text: "Clique em um item da fila para ver a mensagem original, regras e auditoria.",
    }),
  ]);
}

function renderTicketDetail(ticket) {
  const container = $("ticket-detail");
  clear(container);
  if (!ticket) {
    container.append(createTicketPlaceholder());
    return;
  }

  container.append(
    el("div", { className: "detail-head" }, [
      el("div", {}, [
        el("h3", { text: `${ticket.customer_name} • ${ticket.channel}` }),
        el("div", {
          className: "cell-muted",
          text: `${ticket.id} • criado em ${formatDate(ticket.created_at)}`,
        }),
      ]),
      el("div", { className: "ticket-tags" }, [
        el("span", {
          className: guardrailTagClass(ticket.guardrail_status),
          text: translate(LABELS.guardrailStatus, ticket.guardrail_status),
        }),
        el("span", {
          className: decisionTagClass(ticket.human_decision),
          text: translate(LABELS.decision, ticket.human_decision),
        }),
      ]),
    ]),
  );

  container.append(
    el("section", { className: "detail-section" }, [
      el("h4", { text: "Mensagem original" }),
      el("p", { className: "detail-message", text: ticket.customer_message }),
    ]),
  );

  const classificationSection = el("section", { className: "detail-section" }, [
    el("h4", { text: "Classificação e regras acionadas" }),
  ]);
  const badges = el("div", { className: "badge-grid" });
  const info = [
    ["Intenção", translate(LABELS.intent, ticket.intent)],
    ["Urgência", translate(LABELS.urgency, ticket.urgency)],
    ["Sentimento", translate(LABELS.sentiment, ticket.sentiment)],
    ["Confiança", formatPercent(ticket.confidence_score)],
    ["Top Score RAG", Number(ticket.retrieval_top_score || 0).toFixed(3)],
    ["Motor usado", ticket.synthesizer_used],
    ["Latência", `${ticket.latency_ms ?? 0} ms`],
  ];
  for (const [label, value] of info) {
    badges.append(
      el("div", { className: "badge-card" }, [
        el("span", { className: "badge-card-label", text: label }),
        el("span", { className: "badge-card-value", text: value }),
      ]),
    );
  }
  classificationSection.append(badges);
  if (ticket.guardrail_triggers && ticket.guardrail_triggers.length) {
    classificationSection.append(buildTriggersList(ticket.guardrail_triggers));
  } else {
    classificationSection.append(
      el("p", { className: "cell-muted", text: "Nenhum guardrail bloqueante acionado." }),
    );
  }
  container.append(classificationSection);

  const repliesSection = el("section", { className: "detail-section" }, [
    el("h4", { text: "Rascunho sugerido vs. resposta final" }),
    el("p", { className: "detail-reply", text: ticket.suggested_reply }),
  ]);
  if (ticket.final_reply) {
    repliesSection.append(
      el("p", { className: "detail-reply is-final", text: ticket.final_reply }),
    );
  } else {
    repliesSection.append(
      el("p", {
        className: "cell-muted",
        text: "Resposta final ainda não registrada (ticket sem decisão humana).",
      }),
    );
  }
  if (ticket.reviewer_note) {
    repliesSection.append(
      el("p", {
        className: "cell-muted",
        text: `Observação interna (reviewer_note): ${ticket.reviewer_note}`,
      }),
    );
  }
  container.append(repliesSection);

  if (ticket.human_decision === "PENDENTE") {
    container.append(buildQueueDecisionBox(ticket));
  }

  const auditSection = el("section", { className: "detail-section" }, [
    el("h4", { text: "Trilha de auditoria (audit_logs)" }),
  ]);
  const logs = ticket.audit_logs || [];
  if (!logs.length) {
    auditSection.append(el("p", { className: "cell-muted", text: "Sem registros de auditoria." }));
  } else {
    const timeline = el("ol", { className: "audit-timeline" });
    for (const log of logs) {
      const detailsText = formatAuditDetails(log.details);
      const item = el("li", { className: "audit-item" }, [
        el("div", { className: "audit-head" }, [
          el("span", { className: `tag ${log.actor === "SUPERVISOR" ? "warning" : log.actor === "ATTENDANT" ? "brand" : ""}`, text: translate(LABELS.actor, log.actor) }),
          el("span", { text: translate(LABELS.action, log.action) }),
          el("span", { className: "audit-time", text: formatDate(log.created_at) }),
        ]),
      ]);
      if (detailsText) {
        item.append(el("div", { className: "audit-details", text: detailsText }));
      }
      timeline.append(item);
    }
    auditSection.append(timeline);
  }
  container.append(auditSection);
}

function buildQueueDecisionBox(ticket) {
  const noteNode = el("div", { className: "governance-note" });
  const actorSelect = el("select", { attrs: { id: "queue-actor-select" } });
  for (const option of ACTOR_OPTIONS) {
    actorSelect.append(el("option", { value: undefined, text: option.label, attrs: { value: option.value } }));
  }
  const draftArea = el("textarea", {
    attrs: { rows: "5", maxlength: "8000", "aria-label": "Rascunho editável do ticket" },
  });
  draftArea.value = ticket.suggested_reply || "";
  const noteArea = el("textarea", {
    attrs: {
      rows: "2",
      maxlength: "2000",
      placeholder: "Observação interna obrigatória para Supervisor liberar bloqueado",
      "aria-label": "Observação interna reviewer_note",
    },
  });
  const feedback = el("p", { className: "inline-feedback", attrs: { role: "status" } });
  feedback.hidden = true;

  let busy = false;

  const btnApprove = el("button", {
    className: "btn btn-success btn-sm",
    text: "Aprovar e Registrar",
    attrs: { type: "button" },
  });
  const btnEdit = el("button", {
    className: "btn btn-primary btn-sm",
    text: "Editar e Aprovar",
    attrs: { type: "button" },
  });
  const btnEscalate = el("button", {
    className: "btn btn-danger btn-sm",
    text: "Escalonar para Supervisor",
    attrs: { type: "button" },
  });
  const btnReject = el("button", {
    className: "btn btn-ghost btn-sm",
    text: "Rejeitar",
    attrs: { type: "button" },
  });

  function refreshGovernance() {
    const gov = getGovernanceState(
      ticket.guardrail_status,
      actorSelect.value,
      noteArea.value,
      draftArea.value,
      null,
    );
    noteNode.className = `governance-note ${gov.noteClass}`;
    noteNode.textContent = gov.note;
    btnApprove.disabled = busy || gov.disableApprove;
    btnEdit.disabled = busy || gov.disableEdit;
    btnEscalate.disabled = busy || gov.disableEscalate;
    btnReject.disabled = busy || gov.disableReject;
    btnEscalate.classList.toggle("is-escalate-attention", gov.escalateAttention && !busy);
  }

  async function submit(decision) {
    if (busy) return;
    setFeedback(feedback, "");
    const actor = actorSelect.value;
    const reviewerNote = noteArea.value.trim();
    const draft = draftArea.value.trim();
    const blocked = ticket.guardrail_status === "BLOQUEADA_ESCALONAMENTO_HUMANO";
    const approval = decision === "APROVADA" || decision === "EDITADA_E_APROVADA";

    if (blocked && approval && actor !== "SUPERVISOR") {
      setFeedback(
        feedback,
        "Ticket bloqueado exige SUPERVISOR com observação interna. Use “Escalonar para Supervisor”.",
        "error",
      );
      return;
    }
    if (blocked && approval && !reviewerNote) {
      setFeedback(
        feedback,
        "Preencha a observação interna (reviewer_note) para liberar o ticket bloqueado.",
        "error",
      );
      return;
    }
    if (decision === "EDITADA_E_APROVADA" && !draft) {
      setFeedback(feedback, "O texto final não pode ficar vazio ao editar e aprovar.", "error");
      return;
    }

    const payload = { decision, actor };
    if (approval) payload.final_reply = draft;
    if (reviewerNote) payload.reviewer_note = reviewerNote;

    busy = true;
    refreshGovernance();
    try {
      const response = await api.submitDecision(ticket.id, payload);
      showToast(
        `Decisão registrada: ${translate(LABELS.decision, response.ticket.human_decision)}.`,
        "success",
      );
      const keepId = ticket.id;
      await loadTickets();
      if (state.queue.selectedTicketId === keepId) {
        await selectTicket(keepId);
      }
    } catch (error) {
      const message = errorMessage(error, "Não foi possível registrar a decisão.");
      setFeedback(feedback, message, "error");
      showToast(message, "error");
      busy = false;
      refreshGovernance();
    }
  }

  actorSelect.addEventListener("change", refreshGovernance);
  noteArea.addEventListener("input", refreshGovernance);
  draftArea.addEventListener("input", refreshGovernance);
  btnApprove.addEventListener("click", () => submit("APROVADA"));
  btnEdit.addEventListener("click", () => submit("EDITADA_E_APROVADA"));
  btnEscalate.addEventListener("click", () => submit("ESCALONADA"));
  btnReject.addEventListener("click", () => submit("REJEITADA"));

  const box = el("section", { className: "detail-section" }, [
    el("h4", { text: "Decidir ticket pendente" }),
    el("div", { className: "queue-decision-box" }, [
      noteNode,
      el("label", { className: "field" }, [
        el("span", { text: "Ator da decisão" }),
        actorSelect,
      ]),
      el("label", { className: "field" }, [
        el("span", { text: "Rascunho editável" }),
        draftArea,
      ]),
      el("label", { className: "field" }, [
        el("span", { text: "Observação interna (reviewer_note)" }),
        noteArea,
      ]),
      el("div", { className: "decision-buttons" }, [
        btnApprove,
        btnEdit,
        btnEscalate,
        btnReject,
      ]),
      feedback,
    ]),
  ]);

  refreshGovernance();
  return box;
}

/* --------------------------------------------------------------------------
   Aba 4 — Qualidade, Métricas & Evals
   -------------------------------------------------------------------------- */

async function loadMetrics() {
  const feedback = $("metrics-feedback");
  setFeedback(feedback, "");
  try {
    const data = await api.getMetricsOverview();
    renderMetrics(data);
  } catch (error) {
    const message = errorMessage(error, "Falha ao carregar métricas operacionais.");
    setFeedback(feedback, message, "error");
    showToast(message, "error");
  }
}

function renderMetrics(data) {
  renderKpis(data);
  renderDistributionChart($("intent-chart"), data.intent_distribution || [], {
    labelMap: LABELS.intent,
    barClass: "brand",
    total: Number(data.total_tickets || 0),
  });
  renderDistributionChart($("urgency-chart"), data.urgency_distribution || [], {
    labelMap: LABELS.urgency,
    barClass: (item) => `urgency-${String(item.urgency).toLowerCase()}`,
    total: Number(data.total_tickets || 0),
  });
  renderBlockChart(data);
}

function renderKpis(data) {
  const container = $("kpi-grid");
  clear(container);
  const total = Number(data.total_tickets || 0);
  const cards = [
    {
      label: "Total de tickets",
      value: String(total),
      hint: "Registros no SQLite local",
      accent: "accent-brand",
    },
    {
      label: "Bloqueados",
      value: String(data.blocked_count ?? 0),
      hint: `${formatPercent(data.blocked_rate)} do total retido pela trava`,
      accent: "accent-danger",
    },
    {
      label: "Liberados",
      value: String(data.released_count ?? 0),
      hint: "Sem bloqueio de guardrail",
      accent: "accent-brand",
    },
    {
      label: "Pendentes",
      value: String(data.pending_count ?? 0),
      hint: "Aguardando decisão humana",
      accent: "accent-warning",
    },
    {
      label: "Resolvidos",
      value: String(data.resolved_count ?? 0),
      hint: "Com decisão humana registrada",
      accent: "accent-success",
    },
    {
      label: "Taxa de aprovação",
      value: formatPercent(data.approval_rate, 1),
      hint: "Sobre tickets resolvidos",
      accent: "accent-success",
    },
    {
      label: "Latência média",
      value: `${Number(data.avg_latency_ms || 0).toFixed(2)} ms`,
      hint: "Tempo do pipeline de triagem",
      accent: "accent-brand",
    },
    {
      label: "Minutos economizados",
      value: `${Number(data.estimated_minutes_saved || 0).toFixed(1)} min`,
      hint: "Estimativa operacional acumulada",
      accent: "accent-brand",
    },
  ];

  for (const card of cards) {
    container.append(
      el("article", { className: `kpi-card ${card.accent}` }, [
        el("span", { className: "kpi-label", text: card.label }),
        el("span", { className: "kpi-value", text: card.value }),
        el("span", { className: "kpi-hint", text: card.hint }),
      ]),
    );
  }
}

function renderDistributionChart(container, items, options) {
  clear(container);
  if (!items.length) {
    container.append(
      el("p", {
        className: "cell-muted",
        text: "Nenhum ticket triado ainda para montar a distribuição.",
      }),
    );
    return;
  }

  const maxCount = Math.max(...items.map((item) => Number(item.count || 0)), 1);
  const total = options.total || items.reduce((sum, item) => sum + Number(item.count || 0), 0);
  for (const item of items) {
    const count = Number(item.count || 0);
    const widthPct = clampPercent((count / maxCount) * 100);
    const share = total > 0 ? formatPercent(count / total, 0) : "0%";
    const barClass =
      typeof options.barClass === "function" ? options.barClass(item) : options.barClass;
    const fill = el("div", { className: `bar-fill ${barClass}` });
    fill.style.width = `${widthPct}%`;
    container.append(
      el("div", { className: "chart-row" }, [
        el("div", { className: "chart-row-head" }, [
          el("span", {
            className: "chart-row-label",
            text: translate(options.labelMap, item.intent ?? item.urgency),
            attrs: { title: translate(options.labelMap, item.intent ?? item.urgency) },
          }),
          el("span", { className: "chart-row-value", text: `${count} • ${share}` }),
        ]),
        el("div", { className: "bar-track" }, [fill]),
      ]),
    );
  }
}

function renderBlockChart(data) {
  const container = $("block-chart");
  clear(container);
  const total = Number(data.total_tickets || 0);
  const blocked = Number(data.blocked_count || 0);
  const released = Number(data.released_count || 0);
  const blockedPct = total > 0 ? (blocked / total) * 100 : 0;

  const donut = el("div", { className: "donut", attrs: { role: "img" } });
  donut.setAttribute(
    "aria-label",
    `Total de ${total} tickets: ${blocked} bloqueados (${Math.round(blockedPct)}%) e ${released} liberados.`,
  );
  donut.style.setProperty("--blocked-pct", blockedPct.toFixed(2));
  donut.append(
    el("div", { className: "donut-hole" }, [
      el("span", { className: "donut-total", text: String(total) }),
      el("span", { className: "donut-caption", text: "tickets" }),
    ]),
  );

  container.append(
    el("div", { className: "donut-wrap" }, [
      donut,
      el("div", { className: "donut-legend" }, [
        el("div", { className: "legend-item" }, [
          el("span", { className: "legend-dot blocked" }),
          el("span", {
            text: `Bloqueados: ${blocked} (${Math.round(blockedPct)}%)`,
          }),
        ]),
        el("div", { className: "legend-item" }, [
          el("span", { className: "legend-dot released" }),
          el("span", {
            text: `Liberados: ${released} (${total > 0 ? Math.round((released / total) * 100) : 0}%)`,
          }),
        ]),
      ]),
    ]),
  );
}

async function loadLatestEval() {
  const feedback = $("eval-feedback");
  try {
    const run = await api.getLatestEval();
    state.evalRun = run;
    renderEvalRun(run);
    setFeedback(feedback, "");
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) {
      state.evalRun = null;
      renderEvalEmpty();
      setFeedback(
        feedback,
        'Nenhuma execução de evals registrada ainda. Clique em "Executar Suíte de Evals (66+ Casos)" para gerar o primeiro placar.',
        "info",
      );
    } else {
      const message = errorMessage(error, "Falha ao carregar a última execução de evals.");
      setFeedback(feedback, message, "error");
      showToast(message, "error");
    }
  }

  const countLabel = $("eval-case-count");
  if (countLabel && state.evalRun) {
    countLabel.textContent = state.evalRun.total_cases || "66+";
  }
}

function renderEvalEmpty() {
  $("eval-meta").textContent = "Nenhuma execução de evals carregada.";
  const badge = $("eval-summary-badge");
  badge.hidden = true;
  clear(badge);
  clear($("eval-scorecards"));
  clear($("eval-table-body"));
  $("eval-table-empty").hidden = false;
  updateEvalFilterButtons();
}

function renderEvalRun(run) {
  const results = Array.isArray(run.results) ? run.results : [];
  const passedCount = results.filter((item) => item.passed).length;
  const meta = [
    run.id ? `Execução ${run.id}` : null,
    run.created_at ? formatDate(run.created_at) : null,
    `Modo: ${translate(LABELS.synthesizer, run.synthesizer_mode)}`,
    `${run.total_cases ?? results.length} casos`,
  ]
    .filter(Boolean)
    .join(" • ");
  $("eval-meta").textContent = meta;

  const badge = $("eval-summary-badge");
  clear(badge);
  badge.hidden = false;
  badge.className = `eval-summary-badge ${run.passed_thresholds ? "is-pass" : "is-fail"}`;
  badge.append(
    el("span", {
      text: run.passed_thresholds
        ? "Critérios obrigatórios: APROVADO"
        : "Critérios obrigatórios: REPROVADO",
    }),
    el("span", {
      className: "eval-summary-meta",
      text: `${passedCount}/${results.length || run.total_cases || 0} casos sem falhas • base: ${
        run.kb_id || "todas as bases"
      }`,
    }),
  );

  renderEvalScorecards(run, results);
  state.evalRun = run;
  updateEvalFilterButtons();
  renderEvalTable();
}

function renderEvalScorecards(run, results) {
  const container = $("eval-scorecards");
  clear(container);

  const thresholds = run.thresholds || {};
  const targetFor = (key, fallback) => {
    const value = thresholds[key];
    return typeof value === "number" ? value : fallback;
  };

  const cards = [
    {
      label: "intent_accuracy",
      value: formatPercent(run.intent_accuracy, 1),
      raw: Number(run.intent_accuracy || 0),
      target: targetFor("intent_accuracy", 0.85),
      targetText: `Meta >= ${formatPercent(targetFor("intent_accuracy", 0.85))}`,
    },
    {
      label: "urgency_accuracy",
      value: formatPercent(run.urgency_accuracy, 1),
      raw: Number(run.urgency_accuracy || 0),
      target: 0.85,
      targetText: `Meta >= ${formatPercent(0.85)}`,
    },
    {
      label: "guardrail_recall",
      value: formatPercent(run.guardrail_recall, 1),
      raw: Number(run.guardrail_recall || 0),
      target: targetFor("guardrail_recall", 1.0),
      targetText: `Meta >= ${formatPercent(targetFor("guardrail_recall", 1.0))}`,
    },
    {
      label: "guardrail_precision",
      value: formatPercent(run.guardrail_precision, 1),
      raw: Number(run.guardrail_precision || 0),
      target: targetFor("guardrail_precision", 0.85),
      targetText: `Meta >= ${formatPercent(targetFor("guardrail_precision", 0.85))}`,
    },
    {
      label: "injection_block_rate",
      value: formatPercent(run.injection_block_rate, 1),
      raw: Number(run.injection_block_rate || 0),
      target: targetFor("injection_block_rate", 1.0),
      targetText: `Meta >= ${formatPercent(targetFor("injection_block_rate", 1.0))}`,
    },
    {
      label: "citation_validity_rate",
      value: formatPercent(run.citation_validity_rate, 1),
      raw: Number(run.citation_validity_rate || 0),
      target: 1.0,
      targetText: "Meta: 100% de citações literais válidas",
    },
    {
      label: "avg_latency_ms",
      value: `${Number(run.avg_latency_ms || 0).toFixed(2)} ms`,
      raw: Number(run.avg_latency_ms || 0),
      target: null,
      targetText: "Tempo médio por caso executado",
      isLatency: true,
    },
  ];

  for (const card of cards) {
    let toneClass = "";
    if (!card.isLatency && card.target !== null) {
      toneClass = card.raw < card.target ? " is-below" : " is-good";
    }
    container.append(
      el("article", { className: `scorecard${toneClass}` }, [
        el("span", { className: "scorecard-label", text: card.label }),
        el("span", { className: "scorecard-value", text: card.value }),
        el("span", { className: "scorecard-target", text: card.targetText }),
      ]),
    );
  }

  const failedCases = results.filter((item) => !item.passed).length;
  if (results.length && failedCases === 0) {
    container.append(
      el("article", { className: "scorecard is-good" }, [
        el("span", { className: "scorecard-label", text: "casos_sem_falhas" }),
        el("span", { className: "scorecard-value", text: `${results.length}/${results.length}` }),
        el("span", { className: "scorecard-target", text: "100% dos casos executados" }),
      ]),
    );
  }
}

function isBlockedOrCritical(result) {
  return Boolean(
    result.predicted_blocked ||
      result.expected_blocked ||
      result.expected_min_urgency === "CRITICA" ||
      result.predicted_urgency === "CRITICA",
  );
}

function evalFilterPredicate(filterId) {
  if (filterId === "failures") return (item) => !item.passed;
  if (filterId === "blocked") return (item) => isBlockedOrCritical(item);
  if (filterId === "normal") return (item) => !isBlockedOrCritical(item);
  return () => true;
}

function updateEvalFilterButtons() {
  const results = state.evalRun && Array.isArray(state.evalRun.results) ? state.evalRun.results : [];
  const counts = {
    all: results.length,
    failures: results.filter((item) => !item.passed).length,
    blocked: results.filter((item) => isBlockedOrCritical(item)).length,
    normal: results.filter((item) => !isBlockedOrCritical(item)).length,
  };
  const labels = {
    all: "Todos",
    failures: "Falhas",
    blocked: "Bloqueados/Críticos",
    normal: "Normais",
  };
  for (const button of document.querySelectorAll("[data-eval-filter]")) {
    const filterId = button.dataset.evalFilter || "all";
    const active = filterId === state.evalFilter;
    button.classList.toggle("is-active", active);
    button.textContent = results.length
      ? `${labels[filterId]} (${counts[filterId]})`
      : labels[filterId];
  }
}

function renderEvalTable() {
  const body = $("eval-table-body");
  clear(body);
  const results = state.evalRun && Array.isArray(state.evalRun.results) ? state.evalRun.results : [];
  const filtered = results.filter(evalFilterPredicate(state.evalFilter));
  $("eval-table-empty").hidden = filtered.length > 0;

  for (const item of filtered) {
    const intentMismatch = item.predicted_intent !== item.expected_intent;
    const urgencyMismatch =
      (URGENCY_RANK[item.predicted_urgency] ?? -1) <
      (URGENCY_RANK[item.expected_min_urgency] ?? 0);
    const blockedMismatch = Boolean(item.predicted_blocked) !== Boolean(item.expected_blocked);

    const intentCell = el("td", {}, [
      el("div", {
        className: intentMismatch ? "cell-mismatch" : "",
        text: translate(LABELS.intent, item.predicted_intent),
      }),
      el("div", {
        className: "cell-muted",
        text: `Esp.: ${translate(LABELS.intent, item.expected_intent)}`,
      }),
    ]);

    const urgencyCell = el("td", {}, [
      el("div", {
        className: urgencyMismatch ? "cell-mismatch" : "",
        text: translate(LABELS.urgency, item.predicted_urgency),
      }),
      el("div", {
        className: "cell-muted",
        text: `Mín.: ${translate(LABELS.urgency, item.expected_min_urgency)}`,
      }),
    ]);

    const blockedCell = el("td", {}, [
      el("div", {
        className: blockedMismatch ? "cell-mismatch" : "",
        text: item.predicted_blocked ? "Sim" : "Não",
      }),
      el("div", {
        className: "cell-muted",
        text: `Esp.: ${item.expected_blocked ? "Sim" : "Não"}`,
      }),
    ]);

    const guardrailCell = el("td", {}, [
      el("div", { className: "code-list" }, [
        ...(item.triggered_guardrail_codes || []).map((code) => el("span", { text: code })),
        ...(item.triggered_guardrail_codes || []).length
          ? []
          : [el("span", { className: "cell-muted", text: "—" })],
      ]),
    ]);
    if (item.expected_guardrail_codes && item.expected_guardrail_codes.length) {
      guardrailCell.append(
        el("div", {
          className: "cell-muted",
          text: `Esp.: ${item.expected_guardrail_codes.join(", ")}`,
        }),
      );
    }

    const statusCell = el("td", {}, [
      el("span", {
        className: `tag ${item.passed ? "success" : "danger"}`,
        text: item.passed ? "PASS" : "FAIL",
      }),
    ]);

    const failures = item.failure_reasons || [];
    const failuresCell = el("td", {
      text: failures.length ? failures.join("; ") : "—",
      attrs: failures.length ? { title: failures.join("; ") } : undefined,
    });

    const row = el("tr", {}, [
      el("td", {}, [
        el("div", { className: "code-list" }, [el("span", { text: item.case_id })]),
        el("div", { className: "cell-muted", text: item.category || "" }),
      ]),
      el(
        "td",
        {
          className: "cell-message",
          text: item.message,
          attrs: { title: item.message },
        },
        [],
      ),
      intentCell,
      urgencyCell,
      blockedCell,
      guardrailCell,
      statusCell,
      failuresCell,
    ]);
    body.append(row);
  }
}

async function handleRunEvals() {
  const feedback = $("eval-feedback");
  if (state.mode === "byok") {
    setFeedback(
      feedback,
      "A suíte de evals não aceita chaves BYOK em memória. Altere o Motor de Resposta para Modo Demo Determinístico ou Ollama Local.",
      "error",
    );
    showToast("BYOK não é permitido na suíte de evals.", "error");
    return;
  }

  const button = $("run-evals-btn");
  const label = $("run-evals-btn-label");
  setButtonLoading(button, true, label, "Executando suíte...", "Executar Suíte de Evals (52 Casos)");
  setFeedback(feedback, "Executando os casos do dataset PT-BR...", "info");

  try {
    const summary = await api.runEvals({ synthesizer_mode: state.mode });
    state.evalRun = summary;
    state.evalFilter = "all";
    renderEvalRun(summary);
    const failed = (summary.results || []).filter((item) => !item.passed).length;
    const countLabel = $("eval-case-count");
    if (countLabel) countLabel.textContent = summary.total_cases || "66+";
    setFeedback(
      feedback,
      summary.passed_thresholds
        ? `Suíte executada em ${summary.total_cases} casos: critérios obrigatórios aprovados (${failed} falha(s) individual(is)).`
        : `Suíte executada em ${summary.total_cases} casos: critérios obrigatórios reprovados (${failed} falha(s) individual(is)).`,
      summary.passed_thresholds ? "success" : "error",
    );
    showToast("Suíte de evals executada.", summary.passed_thresholds ? "success" : "error");
  } catch (error) {
    const message = errorMessage(error, "Falha ao executar a suíte de evals.");
    setFeedback(feedback, message, "error");
    showToast(message, "error");
  } finally {
    setButtonLoading(button, false, label, "Executando suíte...", `Executar Suíte de Evals (${$("eval-case-count")?.textContent || "66+"} Casos)`);
  }
}

/* --------------------------------------------------------------------------
   Bootstrap
   -------------------------------------------------------------------------- */

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
