/* HireStack Frontend Controller — Communicates exclusively with FastAPI /api/runs endpoints */

(function () {
  "use strict";

  const STATUS_LABELS = {
    idle: "Idle",
    validating: "Validating request",
    understanding: "Understanding request",
    waiting_for_clarification: "Waiting for clarification",
    planning: "Preparing search plan",
    waiting_for_search_plan_approval: "Waiting for search-plan approval",
    ready_for_search: "Search plan approved",
    searching_jobs: "Searching job postings",
    search_completed: "Search completed",
    search_completed_with_limitations: "Search completed with limitations",
    search_failed: "Search failed",
    analyzing_market: "Analysing market & skills",
    analysis_completed: "Analysis completed",
    analysis_completed_with_limitations: "Analysis completed with limitations",
    analysis_failed: "Analysis failed",
    generated: "Market brief ready",
    generated_with_limitations: "Market brief ready (with limitations)",
    generated_with_fallback: "Market brief ready (deterministic fallback)",
    report_failed: "Report generation failed",
    needs_refinement: "Request needs refinement",
    search_plan_rejected: "Search plan rejected",
  };

  const state = {
    runId: null,
    lastResponse: null,
    originalSearchPlan: null,
  };

  const els = {
    pageTitle: document.getElementById("page-title"),
    statusPill: document.getElementById("status-pill"),
    sidebarRunId: document.getElementById("sidebar-run-id"),
    btnNewRun: document.getElementById("btn-new-run"),
    errorBanner: document.getElementById("error-banner"),
    errorMessage: document.getElementById("error-message"),
    loadingBanner: document.getElementById("loading-banner"),
    loadingText: document.getElementById("loading-text"),

    screenIntake: document.getElementById("screen-intake"),
    screenClarification: document.getElementById("screen-clarification"),
    screenSearchPlan: document.getElementById("screen-search-plan"),
    screenStatus: document.getElementById("screen-status"),
    screenResults: document.getElementById("screen-results"),

    intakeForm: document.getElementById("intake-form"),
    clarificationForm: document.getElementById("clarification-form"),
    clarificationReason: document.getElementById("clarification-reason"),
    clarificationRoundBadge: document.getElementById("clarification-round-badge"),
    clarificationQuestionsContainer: document.getElementById("clarification-questions-container"),

    searchPlanForm: document.getElementById("search-plan-form"),
    planPrimaryTitle: document.getElementById("plan-primary-title"),
    planLocation: document.getElementById("plan-location"),
    planAltTitles: document.getElementById("plan-alt-titles"),
    planSeniority: document.getElementById("plan-seniority"),
    planWorkMode: document.getElementById("plan-work-mode"),
    planDateRange: document.getElementById("plan-date-range"),
    planTargetPostings: document.getElementById("plan-target-postings"),
    planKeywords: document.getElementById("plan-keywords"),
    planRationale: document.getElementById("plan-rationale"),
    planRejectReason: document.getElementById("plan-reject-reason"),
    btnRejectPlan: document.getElementById("btn-reject-plan"),

    workflowMessage: document.getElementById("workflow-message"),
    workflowSteps: document.getElementById("workflow-steps"),
    warningsBox: document.getElementById("warnings-box"),
    warningsList: document.getElementById("warnings-list"),
    searchMetricsPanel: document.getElementById("search-metrics-panel"),
    searchMetricsDl: document.getElementById("search-metrics-dl"),
    executedQueriesLine: document.getElementById("executed-queries-line"),
    analysisProgressPanel: document.getElementById("analysis-progress-panel"),
    analysisMetricsDl: document.getElementById("analysis-metrics-dl"),
    analysisOutlookLine: document.getElementById("analysis-outlook-line"),
    approvedPlanSummary: document.getElementById("approved-plan-summary"),
    approvedPlanDl: document.getElementById("approved-plan-dl"),
    collectedPostingsPanel: document.getElementById("collected-postings-panel"),
    postingsCountBadge: document.getElementById("postings-count-badge"),
    postingsTableBody: document.getElementById("postings-table-body"),
    traceEmpty: document.getElementById("trace-empty"),
    traceList: document.getElementById("trace-list"),

    // Batch 5 Results Dashboard elements
    resultsHeading: document.getElementById("results-heading"),
    briefMetaLine: document.getElementById("brief-meta-line"),
    btnDownloadJson: document.getElementById("btn-download-json"),
    btnDownloadMarkdown: document.getElementById("btn-download-markdown"),
    briefSummaryText: document.getElementById("brief-summary-text"),
    briefKpiGrid: document.getElementById("brief-kpi-grid"),
    briefOutlookBadge: document.getElementById("brief-outlook-badge"),
    briefOutlookReason: document.getElementById("brief-outlook-reason"),
    briefDemandDl: document.getElementById("brief-demand-dl"),
    briefEmployerNote: document.getElementById("brief-employer-note"),
    briefEmployersBody: document.getElementById("brief-employers-body"),
    briefCompRateBadge: document.getElementById("brief-comp-rate-badge"),
    briefCompStatus: document.getElementById("brief-comp-status"),
    briefCompDl: document.getElementById("brief-comp-dl"),
    briefCompNotes: document.getElementById("brief-comp-notes"),
    briefSkillsCoverageBadge: document.getElementById("brief-skills-coverage-badge"),
    briefSkillsBody: document.getElementById("brief-skills-body"),
    briefInsightsList: document.getElementById("brief-insights-list"),
    evidenceInspector: document.getElementById("evidence-inspector"),
    evidenceInspectorTitle: document.getElementById("evidence-inspector-title"),
    evidenceInspectorSubtitle: document.getElementById("evidence-inspector-subtitle"),
    evidenceInspectorDl: document.getElementById("evidence-inspector-dl"),
    evidenceInspectorList: document.getElementById("evidence-inspector-list"),
    briefTraceCountBadge: document.getElementById("brief-trace-count-badge"),
    briefTraceEmpty: document.getElementById("brief-trace-empty"),
    briefTraceList: document.getElementById("brief-trace-list"),
    btnCloseEvidence: document.getElementById("btn-close-evidence"),
    briefRecDl: document.getElementById("brief-rec-dl"),
    briefRecSkills: document.getElementById("brief-rec-skills"),
    briefRecGuidance: document.getElementById("brief-rec-guidance"),
    briefBreakdownBody: document.getElementById("brief-breakdown-body"),
    briefJdHeading: document.getElementById("brief-jd-heading"),
    briefJdModeBadge: document.getElementById("brief-jd-mode-badge"),
    briefJdContent: document.getElementById("brief-jd-content"),
    briefRunNotesContent: document.getElementById("brief-run-notes-content"),
  };

  function showError(message) {
    els.errorMessage.textContent = message;
    els.errorBanner.classList.remove("hidden");
  }

  function clearError() {
    els.errorMessage.textContent = "";
    els.errorBanner.classList.add("hidden");
  }

  function setLoading(isLoading, label) {
    if (isLoading) {
      els.loadingText.textContent = label || "Working...";
      els.loadingBanner.classList.remove("hidden");
    } else {
      els.loadingBanner.classList.add("hidden");
    }
    document.querySelectorAll("button[type='submit'], #btn-reject-plan").forEach((btn) => {
      btn.disabled = isLoading;
    });
  }

  function setActiveNav(navKey) {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.nav === navKey);
    });
  }

  function parseCsv(value) {
    return value
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
  }

  function formatMoney(amount, currency) {
    if (amount == null || Number.isNaN(Number(amount))) {
      return "Not available";
    }
    const prefix = currency ? `${currency} ` : "";
    return `${prefix}${Math.round(Number(amount)).toLocaleString()}`;
  }

  function fillMetricCards(container, rows) {
    container.innerHTML = "";
    rows.forEach(([label, value]) => {
      const box = document.createElement("div");
      const dt = document.createElement("dt");
      dt.textContent = label;
      const dd = document.createElement("dd");
      dd.textContent = value;
      box.appendChild(dt);
      box.appendChild(dd);
      container.appendChild(box);
    });
  }

  function fillSummaryGrid(container, rows) {
    container.innerHTML = "";
    rows.forEach(([label, value]) => {
      const dt = document.createElement("dt");
      dt.textContent = label;
      const dd = document.createElement("dd");
      dd.textContent = value;
      container.appendChild(dt);
      container.appendChild(dd);
    });
  }

  async function apiRequest(url, options) {
    const response = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const msg = data.message || `Request failed with status ${response.status}.`;
      throw new Error(msg);
    }
    return data;
  }

  function renderStatusPill(status) {
    const label = STATUS_LABELS[status] || status;
    els.statusPill.textContent = label;
    els.statusPill.className = "status-pill";
    if (
      status === "generated" ||
      status === "analysis_completed" ||
      status === "search_completed" ||
      status === "ready_for_search"
    ) {
      els.statusPill.classList.add("status-active");
    } else if (
      status === "waiting_for_clarification" ||
      status === "waiting_for_search_plan_approval" ||
      status === "generated_with_limitations" ||
      status === "generated_with_fallback" ||
      status === "report_failed" ||
      status === "search_completed_with_limitations" ||
      status === "search_failed" ||
      status === "analysis_completed_with_limitations" ||
      status === "analysis_failed" ||
      status === "needs_refinement" ||
      status === "search_plan_rejected"
    ) {
      els.statusPill.classList.add("status-attention");
    }
  }

  function renderWorkflowSteps(status) {
    const order = [
      "validating",
      "understanding",
      "clarification",
      "planning",
      "approval",
      "searching",
      "deduping",
      "analyzing",
      "reporting",
      "terminal",
    ];
    const stepMap = {
      waiting_for_clarification: "clarification",
      waiting_for_search_plan_approval: "approval",
      searching_jobs: "searching",
      analyzing_market: "analyzing",
      search_completed: "analyzing",
      search_completed_with_limitations: "analyzing",
      analysis_completed: "reporting",
      analysis_completed_with_limitations: "reporting",
      generated: "terminal",
      generated_with_limitations: "terminal",
      generated_with_fallback: "terminal",
      report_failed: "terminal",
      analysis_failed: "terminal",
      search_failed: "terminal",
      needs_refinement: "terminal",
      search_plan_rejected: "terminal",
    };
    const activeKey = stepMap[status] || null;
    const activeIdx = activeKey ? order.indexOf(activeKey) : -1;

    els.workflowSteps.querySelectorAll("li").forEach((li) => {
      li.className = "";
      const idx = order.indexOf(li.dataset.step);
      if (activeIdx === -1) return;
      if (
        status === "generated" ||
        status === "generated_with_limitations" ||
        status === "generated_with_fallback"
      ) {
        li.classList.add("step-done");
      } else if (idx < activeIdx) {
        li.classList.add("step-done");
      } else if (idx === activeIdx) {
        li.classList.add("step-current");
      }
    });
  }

  function renderTrace(traceEvents) {
    els.traceList.innerHTML = "";
    if (!traceEvents || traceEvents.length === 0) {
      els.traceEmpty.classList.remove("hidden");
      return;
    }
    els.traceEmpty.classList.add("hidden");
    traceEvents.forEach((evt) => {
      const li = document.createElement("li");
      const badge = document.createElement("span");
      badge.className = "trace-node";
      badge.textContent = evt.node || "graph";
      li.appendChild(badge);
      li.appendChild(document.createTextNode(evt.detail || evt.summary || evt.status || ""));
      els.traceList.appendChild(li);
    });
  }

  function renderWarnings(warnings, limitations) {
    const merged = Array.from(new Set([...(warnings || []), ...(limitations || [])]));
    els.warningsList.innerHTML = "";
    if (merged.length === 0) {
      els.warningsBox.classList.add("hidden");
      return;
    }
    merged.forEach((warning) => {
      const li = document.createElement("li");
      li.textContent = warning;
      els.warningsList.appendChild(li);
    });
    els.warningsBox.classList.remove("hidden");
  }

  function renderSearchMetrics(runData) {
    const searchFinished = [
      "search_completed",
      "search_completed_with_limitations",
      "search_failed",
      "analysis_completed",
      "analysis_completed_with_limitations",
      "analysis_failed",
      "generated",
      "generated_with_limitations",
      "generated_with_fallback",
      "report_failed",
    ].includes(runData.status);

    if (!searchFinished) {
      els.searchMetricsPanel.classList.add("hidden");
      return;
    }

    const metrics = [
      ["Fetched", String(runData.fetched_posting_count || 0)],
      ["Unique Retained", String(runData.total_unique_postings || 0)],
      ["Duplicates Removed", String(runData.duplicate_count || 0)],
      ["Irrelevant Filtered", String(runData.irrelevant_count || 0)],
      [
        "Expansions Used",
        `${runData.expansion_attempt_count || 0} / ${runData.max_search_expansions ?? 2}`,
      ],
    ];
    fillMetricCards(els.searchMetricsDl, metrics);

    const queries = runData.executed_search_queries || [];
    els.executedQueriesLine.textContent = queries.length
      ? `Executed queries: ${queries.join(" | ")}`
      : "No search queries executed.";
    els.searchMetricsPanel.classList.remove("hidden");
  }

  function renderAnalysisProgress(runData) {
    const analysisVisible = [
      "analyzing_market",
      "analysis_completed",
      "analysis_completed_with_limitations",
      "analysis_failed",
      "generated",
      "generated_with_limitations",
      "generated_with_fallback",
      "report_failed",
    ].includes(runData.status);

    if (!analysisVisible || !els.analysisProgressPanel) {
      if (els.analysisProgressPanel) {
        els.analysisProgressPanel.classList.add("hidden");
      }
      return;
    }

    const rows = [
      ["Postings Analysed", String(runData.total_unique_postings || 0)],
      ["Analysis Batches", String(runData.analysis_total_batches || 0)],
      ["Completed Batches", String(runData.analysis_completed_batches || 0)],
      ["Failed Batches", String(runData.analysis_failed_batches || 0)],
      [
        "Skill Coverage",
        `${Number(runData.skill_extraction_coverage_pct || 0).toFixed(1)}%`,
      ],
    ];
    fillMetricCards(els.analysisMetricsDl, rows);

    if (runData.hiring_outlook && runData.hiring_outlook.classification) {
      els.analysisOutlookLine.textContent =
        `Directional Hiring Outlook: ${runData.hiring_outlook.classification} — ${runData.hiring_outlook.reason || ""}`;
    } else {
      els.analysisOutlookLine.textContent = "Hiring outlook pending analysis completion.";
    }
    els.analysisProgressPanel.classList.remove("hidden");
  }

  function formatSalary(posting) {
    if (posting.salary_min == null && posting.salary_max == null) {
      return "Not disclosed";
    }
    const minText = posting.salary_min != null ? Number(posting.salary_min).toLocaleString() : "?";
    const maxText = posting.salary_max != null ? Number(posting.salary_max).toLocaleString() : "?";
    const base =
      posting.salary_min != null && posting.salary_max != null && posting.salary_min === posting.salary_max
        ? minText
        : `${minText} - ${maxText}`;
    const suffix = posting.salary_is_predicted ? " (predicted)" : " (non-predicted)";
    return `${base}${suffix}`;
  }

  function renderCollectedPostings(postings) {
    els.postingsTableBody.innerHTML = "";
    if (!postings || postings.length === 0) {
      els.collectedPostingsPanel.classList.add("hidden");
      return;
    }

    els.postingsCountBadge.textContent = `${postings.length} posting${postings.length === 1 ? "" : "s"}`;

    postings.forEach((posting) => {
      const tr = document.createElement("tr");

      const tdTitle = document.createElement("td");
      tdTitle.textContent = posting.title || "Untitled";

      const tdCompany = document.createElement("td");
      tdCompany.textContent = posting.company || "Not disclosed";

      const tdLocation = document.createElement("td");
      tdLocation.textContent = posting.location || "Not disclosed";

      const tdDate = document.createElement("td");
      tdDate.textContent = posting.posted_at ? String(posting.posted_at).slice(0, 10) : "—";

      const tdSalary = document.createElement("td");
      tdSalary.textContent = formatSalary(posting);

      const tdLink = document.createElement("td");
      if (posting.original_url) {
        const a = document.createElement("a");
        a.href = posting.original_url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.className = "posting-link";
        a.textContent = "Open Posting";
        tdLink.appendChild(a);
      } else {
        tdLink.textContent = "—";
      }

      tr.appendChild(tdTitle);
      tr.appendChild(tdCompany);
      tr.appendChild(tdLocation);
      tr.appendChild(tdDate);
      tr.appendChild(tdSalary);
      tr.appendChild(tdLink);
      els.postingsTableBody.appendChild(tr);
    });

    els.collectedPostingsPanel.classList.remove("hidden");
  }

  function renderApprovedPlanSummary(plan) {
    if (!plan) {
      els.approvedPlanSummary.classList.add("hidden");
      return;
    }
    const rows = [
      ["Primary Title", plan.primary_title],
      ["Alternative Titles", (plan.alternative_titles || []).join(", ") || "None"],
      ["Location", plan.location],
      ["Experience Level", plan.seniority || "Not specified"],
      ["Work Arrangement", plan.work_mode || "Not specified"],
      ["Date Range", `${plan.date_range_days} days`],
      ["Target Postings", String(plan.target_postings)],
      ["Search Keywords", (plan.search_keywords || []).join(", ") || "None"],
    ];
    fillSummaryGrid(els.approvedPlanDl, rows);
    els.approvedPlanSummary.classList.remove("hidden");
  }

  async function inspectEvidencePosting(postingId) {
    if (!state.runId) return;
    clearError();
    try {
      const posting = await apiRequest(
        `/api/runs/${encodeURIComponent(state.runId)}/evidence/${encodeURIComponent(postingId)}`,
        { method: "GET" }
      );
      els.evidenceInspectorTitle.textContent = `Evidence Posting: ${posting.posting_id}`;
      if (els.evidenceInspectorSubtitle) {
        els.evidenceInspectorSubtitle.textContent = "Run-scoped source job posting from this research run.";
      }
      if (els.evidenceInspectorList) {
        els.evidenceInspectorList.innerHTML = "";
      }
      fillSummaryGrid(els.evidenceInspectorDl, [
        ["Title", posting.title || "Untitled"],
        ["Company", posting.company || "Not disclosed"],
        ["Location", posting.location || "Not disclosed"],
        ["Posted", posting.posted_at ? String(posting.posted_at).slice(0, 10) : "—"],
        ["Salary", formatSalary(posting)],
        ["Snippet", (posting.description || "No description snippet provided.").slice(0, 320)],
      ]);
      if (posting.original_url && els.evidenceInspectorList) {
        const link = document.createElement("a");
        link.href = posting.original_url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.className = "posting-link";
        link.textContent = "Open Original Posting";
        els.evidenceInspectorList.appendChild(link);
      }
      els.evidenceInspector.classList.remove("hidden");
    } catch (err) {
      showError(err.message);
    }
  }

  async function inspectEvidenceSet(label, postingIds) {
    if (!state.runId) return;
    clearError();
    els.evidenceInspectorTitle.textContent = `Supporting Evidence — ${label}`;
    els.evidenceInspectorDl.innerHTML = "";
    if (els.evidenceInspectorList) {
      els.evidenceInspectorList.innerHTML = "";
    }
    const cleanIds = Array.isArray(postingIds) ? postingIds.filter(Boolean) : [];
    if (cleanIds.length === 0) {
      if (els.evidenceInspectorSubtitle) {
        els.evidenceInspectorSubtitle.textContent = "No supporting job postings were recorded for this finding.";
      }
      els.evidenceInspector.classList.remove("hidden");
      return;
    }

    try {
      const query = encodeURIComponent(cleanIds.join(","));
      const postings = await apiRequest(
        `/api/runs/${encodeURIComponent(state.runId)}/evidence?posting_ids=${query}`,
        { method: "GET" }
      );
      if (els.evidenceInspectorSubtitle) {
        els.evidenceInspectorSubtitle.textContent = `Showing ${postings.length} exact supporting posting(s) scoped strictly to run ${state.runId}.`;
      }
      if (!postings || postings.length === 0) {
        const empty = document.createElement("p");
        empty.className = "muted";
        empty.textContent = "No matching postings found in this run.";
        els.evidenceInspectorList.appendChild(empty);
      } else {
        postings.forEach((posting) => {
          const card = document.createElement("article");
          card.className = "evidence-posting-card";

          const header = document.createElement("div");
          header.className = "evidence-posting-header";

          const title = document.createElement("h6");
          title.className = "evidence-posting-title";
          title.textContent = posting.title || "Untitled";
          header.appendChild(title);

          if (posting.original_url) {
            const a = document.createElement("a");
            a.href = posting.original_url;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            a.className = "posting-link";
            a.textContent = "Open Source Posting";
            header.appendChild(a);
          }

          const meta = document.createElement("p");
          meta.className = "evidence-posting-meta";
          const postedDate = posting.posted_at ? String(posting.posted_at).slice(0, 10) : "Date undisclosed";
          meta.textContent = `${posting.company || "Company undisclosed"} · ${posting.location || "Location undisclosed"} · ${postedDate} · ${formatSalary(posting)}`;

          const snippet = document.createElement("p");
          snippet.className = "evidence-posting-snippet";
          snippet.textContent = (posting.description || "No description snippet provided.").slice(0, 260);

          card.appendChild(header);
          card.appendChild(meta);
          card.appendChild(snippet);
          els.evidenceInspectorList.appendChild(card);
        });
      }
      els.evidenceInspector.classList.remove("hidden");
    } catch (err) {
      showError(err.message);
    }
  }

  async function renderGlassBoxTrace(runData) {
    if (!els.briefTraceList) return;
    let events = Array.isArray(runData.trace_events) ? runData.trace_events : [];
    if (events.length === 0 && runData.run_id) {
      try {
        events = await apiRequest(`/api/runs/${encodeURIComponent(runData.run_id)}/trace`, { method: "GET" });
      } catch (_err) {
        events = [];
      }
    }
    els.briefTraceList.innerHTML = "";
    if (els.briefTraceCountBadge) {
      els.briefTraceCountBadge.textContent = `${events.length} event${events.length === 1 ? "" : "s"}`;
    }
    if (!events || events.length === 0) {
      if (els.briefTraceEmpty) els.briefTraceEmpty.classList.remove("hidden");
      return;
    }
    if (els.briefTraceEmpty) els.briefTraceEmpty.classList.add("hidden");

    events.forEach((ev) => {
      const li = document.createElement("li");
      li.className = "trace-item";

      const header = document.createElement("div");
      header.className = "trace-item-header";

      const nodeSpan = document.createElement("span");
      nodeSpan.className = "trace-node-name";
      nodeSpan.textContent = `#${ev.sequence} ${ev.node_name}`;

      const statusBadge = document.createElement("span");
      statusBadge.className = `badge badge-${ev.status === "failed" ? "low" : ev.status === "interrupted" ? "medium" : "high"}`;
      statusBadge.textContent = `${ev.event_type} · ${ev.status}`;

      header.appendChild(nodeSpan);
      header.appendChild(statusBadge);

      const meta = document.createElement("div");
      meta.className = "trace-item-meta";
      const ts = ev.timestamp_utc ? String(ev.timestamp_utc).slice(0, 19).replace("T", " ") + " UTC" : "";
      const dur = ev.duration_ms != null ? `${Number(ev.duration_ms).toFixed(1)} ms` : null;
      const parts = [ts, dur, ev.batch_id ? `batch: ${ev.batch_id}` : null].filter(Boolean);
      meta.textContent = parts.join(" · ");

      const summary = document.createElement("p");
      summary.className = "trace-item-summary";
      summary.textContent = ev.summary || "";

      li.appendChild(header);
      if (parts.length > 0) li.appendChild(meta);
      li.appendChild(summary);

      const diffs = ev.state_changes || {};
      const diffKeys = Object.keys(diffs);
      if (diffKeys.length > 0) {
        const ul = document.createElement("ul");
        ul.className = "trace-diff-list";
        diffKeys.forEach((k) => {
          const d = diffs[k];
          const dli = document.createElement("li");
          dli.textContent = `${k}: ${JSON.stringify(d.before)} -> ${JSON.stringify(d.after)}`;
          ul.appendChild(dli);
        });
        li.appendChild(ul);
      }

      els.briefTraceList.appendChild(li);
    });
  }

  function renderMarketBriefDashboard(runData) {
    const brief = runData.market_brief;
    if (!brief) {
      return;
    }

    const encodedRunId = encodeURIComponent(runData.run_id);
    els.btnDownloadJson.href = `/api/runs/${encodedRunId}/brief/download?format=json`;
    els.btnDownloadMarkdown.href = `/api/runs/${encodedRunId}/brief/download?format=markdown`;

    const roleLabel = brief.request?.role || "Target Role";
    const locLabel = brief.request?.location || "Target Location";
    els.resultsHeading.textContent = `${roleLabel} — ${locLabel}`;
    els.briefMetaLine.textContent =
      `Status: ${brief.report_status} · Mechanism: ${brief.generation_mechanism} · Generated ${String(brief.generated_at_utc || "").slice(0, 19).replace("T", " ")} UTC`;

    // A. Market Overview
    els.briefSummaryText.textContent = brief.summary || "";
    const demand = brief.demand_and_volume || {};
    const comp = brief.compensation || {};
    fillMetricCards(els.briefKpiGrid, [
      ["Postings Analysed", String(demand.total_relevant_postings ?? 0)],
      ["Unique Employers", String(demand.unique_employers_count ?? 0)],
      ["Non-Predicted Salary Rate", `${Number(comp.disclosure_rate_pct ?? 0).toFixed(1)}%`],
      ["Skill Coverage", `${Number(brief.run_notes?.analysis_coverage_pct ?? 0).toFixed(1)}%`],
    ]);

    // G. Hiring Outlook
    const outlook = brief.hiring_outlook || {};
    const outlookClass = String(outlook.classification || "Competitive");
    els.briefOutlookBadge.textContent = outlookClass;
    els.briefOutlookBadge.className = "badge";
    if (outlookClass === "Favourable") {
      els.briefOutlookBadge.classList.add("badge-high");
    } else if (outlookClass === "Hard to fill") {
      els.briefOutlookBadge.classList.add("badge-low");
    } else {
      els.briefOutlookBadge.classList.add("badge-medium");
    }
    els.briefOutlookReason.textContent = outlook.reason || "";

    // B. Demand & Employers
    fillMetricCards(els.briefDemandDl, [
      ["Total Relevant Postings", String(demand.total_relevant_postings ?? 0)],
      ["Posted Last 7 Days", String(demand.recency_breakdown?.last_7_days ?? demand.recent_postings_count ?? 0)],
      ["Posted Last 30 Days", String(demand.recent_postings_count ?? 0)],
      ["Top 3 Employer Share", demand.employer_concentration_top3_pct != null ? `${Number(demand.employer_concentration_top3_pct).toFixed(1)}%` : "N/A"],
    ]);
    els.briefEmployerNote.textContent = demand.employer_concentration_note || "";
    els.briefEmployersBody.innerHTML = "";
    const employers = demand.top_employers || [];
    if (employers.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 3;
      td.textContent = "No employer names disclosed in collected postings.";
      tr.appendChild(td);
      els.briefEmployersBody.appendChild(tr);
    } else {
      employers.forEach((emp) => {
        const tr = document.createElement("tr");
        const tdName = document.createElement("td");
        tdName.textContent = emp.company;
        const tdCount = document.createElement("td");
        const empCount = Number(emp.count ?? emp.posting_count ?? 0);
        tdCount.textContent = String(empCount);
        const tdShare = document.createElement("td");
        const totalRel = Number(demand.total_relevant_postings || 0);
        const empShare = emp.share_pct != null ? Number(emp.share_pct) : (totalRel > 0 ? (empCount / totalRel) * 100 : 0);
        tdShare.textContent = `${empShare.toFixed(1)}%`;
        tr.appendChild(tdName);
        tr.appendChild(tdCount);
        tr.appendChild(tdShare);
        els.briefEmployersBody.appendChild(tr);
      });
    }

    // C. Compensation
    const currency = comp.reporting_currency || runData.effective_currency || "";
    const validCompCount = Number(comp.valid_comparable_count ?? 0);
    els.briefCompRateBadge.textContent = `${Number(comp.disclosure_rate_pct ?? 0).toFixed(1)}% non-predicted salary`;
    if (validCompCount > 0) {
      els.briefCompStatus.textContent =
        `Based on ${validCompCount} comparable non-predicted annual salary observation(s)` +
        (currency ? ` in ${currency}.` : ".");
      fillMetricCards(els.briefCompDl, [
        ["Minimum", formatMoney(comp.min_salary, currency)],
        ["25th Percentile", formatMoney(comp.p25_salary, currency)],
        ["Median", formatMoney(comp.median_salary, currency)],
        ["75th Percentile", formatMoney(comp.p75_salary, currency)],
        ["Maximum", formatMoney(comp.max_salary, currency)],
      ]);
    } else {
      els.briefCompStatus.textContent =
        "No comparable non-predicted salary observations were available in the collected postings. " +
        "HireStack does not estimate or fabricate compensation bands.";
      els.briefCompDl.innerHTML = "";
    }
    els.briefCompNotes.innerHTML = "";
    [...(comp.normalization_notes || []), ...(comp.assumptions || [])].forEach((note) => {
      const li = document.createElement("li");
      li.textContent = note;
      els.briefCompNotes.appendChild(li);
    });

    // D. Skills Intelligence
    els.briefSkillsCoverageBadge.textContent = `${Number(brief.run_notes?.analysis_coverage_pct ?? 0).toFixed(1)}% coverage`;
    els.briefSkillsBody.innerHTML = "";
    const skills = brief.skills || [];
    if (skills.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.textContent = "No recurring skills extracted from collected postings.";
      tr.appendChild(td);
      els.briefSkillsBody.appendChild(tr);
    } else {
      skills.slice(0, 12).forEach((skill) => {
        const tr = document.createElement("tr");
        const tdName = document.createElement("td");
        tdName.textContent = skill.skill;
        const tdCount = document.createElement("td");
        if (skill.evidence_ids && skill.evidence_ids.length > 0) {
          const sBtn = document.createElement("button");
          sBtn.type = "button";
          sBtn.className = "evidence-count-btn";
          sBtn.textContent = `${skill.posting_count} postings`;
          sBtn.addEventListener("click", () => inspectEvidenceSet(`Skill: ${skill.skill}`, skill.evidence_ids));
          tdCount.appendChild(sBtn);
        } else {
          tdCount.textContent = String(skill.posting_count);
        }
        const tdPct = document.createElement("td");
        tdPct.textContent = `${Number(skill.percentage).toFixed(1)}%`;

        const tdBar = document.createElement("td");
        const track = document.createElement("div");
        track.className = "skill-bar-track";
        const fill = document.createElement("div");
        fill.className = "skill-bar-fill";
        fill.style.width = `${Math.min(100, Math.max(4, Number(skill.percentage || 0)))}%`;
        track.appendChild(fill);
        tdBar.appendChild(track);

        tr.appendChild(tdName);
        tr.appendChild(tdCount);
        tr.appendChild(tdPct);
        tr.appendChild(tdBar);
        els.briefSkillsBody.appendChild(tr);
      });
    }

    // E. Market Insights
    els.briefInsightsList.innerHTML = "";
    els.evidenceInspector.classList.add("hidden");
    (brief.insights || []).forEach((ins) => {
      const card = document.createElement("article");
      card.className = "insight-card";

      const top = document.createElement("div");
      top.className = "insight-top";

      const statement = document.createElement("p");
      statement.className = "insight-statement";
      statement.textContent = ins.finding;

      const confBadge = document.createElement("button");
      confBadge.type = "button";
      confBadge.className = `badge badge-${String(ins.confidence || "low").toLowerCase()} evidence-trigger-btn`;
      confBadge.textContent = `${ins.confidence} confidence`;
      confBadge.title = "Click to inspect supporting job postings";
      confBadge.addEventListener("click", () => inspectEvidenceSet(ins.finding.slice(0, 64), ins.evidence_ids || []));

      top.appendChild(statement);
      top.appendChild(confBadge);

      const meta = document.createElement("div");
      meta.className = "insight-meta";
      const countBtn = document.createElement("button");
      countBtn.type = "button";
      countBtn.className = "evidence-count-btn";
      countBtn.textContent = `${ins.supporting_posting_count} supporting postings`;
      countBtn.addEventListener("click", () => inspectEvidenceSet(ins.finding.slice(0, 64), ins.evidence_ids || []));
      meta.appendChild(countBtn);

      const evIds = (ins.evidence_ids || []).slice(0, 4);
      evIds.forEach((pid) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "evidence-btn";
        btn.textContent = pid;
        btn.addEventListener("click", () => inspectEvidencePosting(pid));
        meta.appendChild(btn);
      });

      card.appendChild(top);
      card.appendChild(meta);
      els.briefInsightsList.appendChild(card);
    });

    // F. Hiring Recommendations
    const rec = brief.recommendations || {};
    fillSummaryGrid(els.briefRecDl, [
      ["Suggested Job Title", rec.suggested_job_title || roleLabel],
      ["Suggested Salary Band", rec.suggested_salary_band || "Not available from current postings"],
    ]);
    els.briefRecSkills.innerHTML = "";
    const recSkills = rec.recommended_skills || [];
    if (recSkills.length === 0) {
      const span = document.createElement("span");
      span.className = "muted";
      span.textContent = "No top skills available from current sample.";
      els.briefRecSkills.appendChild(span);
    } else {
      recSkills.forEach((s) => {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.textContent = s;
        els.briefRecSkills.appendChild(chip);
      });
    }
    els.briefRecGuidance.innerHTML = "";
    const guidanceItems = [rec.title_rationale, rec.salary_band_note].filter(Boolean);
    if (guidanceItems.length > 0) {
      const ul = document.createElement("ul");
      ul.className = "editorial-list";
      guidanceItems.forEach((g) => {
        const li = document.createElement("li");
        li.textContent = g;
        ul.appendChild(li);
      });
      els.briefRecGuidance.appendChild(ul);
    }

    // H. Title & Work-Mode Breakdown (Feature A)
    els.briefBreakdownBody.innerHTML = "";
    const slices = brief.title_and_work_mode_breakdown || [];
    if (slices.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 6;
      td.textContent = "No postings available to segment by title variant or work mode.";
      tr.appendChild(td);
      els.briefBreakdownBody.appendChild(tr);
    } else {
      slices.forEach((slice) => {
        const tr = document.createElement("tr");
        const cells = [
          slice.dimension === "title_variant" ? "Title Variant" : "Work Mode",
          slice.label,
          String(slice.posting_count),
          `${Number(slice.percentage ?? 0).toFixed(1)}%`,
          slice.median_salary != null
            ? formatMoney(slice.median_salary, slice.reporting_currency || currency)
            : "Insufficient data",
          String(slice.salary_disclosed_count ?? 0),
        ];
        cells.forEach((text) => {
          const td = document.createElement("td");
          td.textContent = text;
          tr.appendChild(td);
        });
        els.briefBreakdownBody.appendChild(tr);
      });
    }

    // I. Job Description Tool (Feature B)
    els.briefJdContent.innerHTML = "";
    const jd = brief.job_description;
    if (!jd) {
      els.briefJdModeBadge.textContent = "Unavailable";
      const p = document.createElement("p");
      p.className = "muted";
      p.textContent = "Job description intelligence was not generated for this run.";
      els.briefJdContent.appendChild(p);
    } else if (jd.mode === "existing_jd_audit" && jd.jd_audit) {
      const audit = jd.jd_audit;
      els.briefJdHeading.textContent = "Existing JD Market-Gap Audit";
      els.briefJdModeBadge.textContent = "Mode 2 · Market-Gap Audit";

      const summaryBox = document.createElement("div");
      summaryBox.className = "jd-subsection";
      summaryBox.innerHTML = "<h5>Audit Summary</h5>";
      const pSummary = document.createElement("p");
      pSummary.textContent = audit.existing_jd_summary;
      summaryBox.appendChild(pSummary);
      els.briefJdContent.appendChild(summaryBox);

      const skillsBox = document.createElement("div");
      skillsBox.className = "jd-subsection";
      skillsBox.innerHTML = "<h5>Skill Alignment vs. Market</h5>";
      const matchedRow = document.createElement("div");
      matchedRow.className = "chip-row";
      (audit.market_required_skills || []).filter((i) => i.status === "present").forEach((item) => {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.textContent = `Matched: ${item.skill} (${item.market_posting_count} postings)`;
        matchedRow.appendChild(chip);
      });
      (audit.missing_skills || []).forEach((item) => {
        const chip = document.createElement("span");
        chip.className = "chip chip-missing";
        chip.textContent = `Missing: ${item.skill} (${item.market_posting_count} postings · ${Number(item.market_percentage).toFixed(0)}%)`;
        matchedRow.appendChild(chip);
      });
      if (matchedRow.childElementCount === 0) {
        const pNone = document.createElement("p");
        pNone.className = "muted";
        pNone.textContent = "No overlapping or missing market skills could be verified.";
        skillsBox.appendChild(pNone);
      } else {
        skillsBox.appendChild(matchedRow);
      }
      els.briefJdContent.appendChild(skillsBox);

      if (audit.salary_transparency) {
        const salBox = document.createElement("div");
        salBox.className = "jd-subsection";
        salBox.innerHTML = "<h5>Salary Transparency Audit</h5>";
        const pSal = document.createElement("p");
        pSal.textContent = audit.salary_transparency.assessment;
        salBox.appendChild(pSal);
        els.briefJdContent.appendChild(salBox);
      }

      if ((audit.suggested_improvements || []).length > 0) {
        const recBox = document.createElement("div");
        recBox.className = "jd-subsection";
        recBox.innerHTML = "<h5>Recommended JD Improvements</h5>";
        const ul = document.createElement("ul");
        ul.className = "editorial-list";
        audit.suggested_improvements.forEach((r) => {
          const li = document.createElement("li");
          li.textContent = r;
          ul.appendChild(li);
        });
        recBox.appendChild(ul);
        els.briefJdContent.appendChild(recBox);
      }
    } else if (jd.job_ad_lead) {
      const lead = jd.job_ad_lead;
      els.briefJdHeading.textContent = "Client-Ready Job Ad Lead";
      els.briefJdModeBadge.textContent = "Mode 1 · Job Ad Lead";

      const introBox = document.createElement("div");
      introBox.className = "jd-subsection";
      const h5 = document.createElement("h5");
      h5.textContent = lead.recommended_title;
      const pPos = document.createElement("p");
      pPos.textContent = `${lead.opening_description} ${lead.role_positioning}`;
      const pBand = document.createElement("p");
      pBand.textContent = `Salary Band Guidance: ${lead.suggested_salary_band}`;
      introBox.appendChild(h5);
      introBox.appendChild(pPos);
      introBox.appendChild(pBand);
      els.briefJdContent.appendChild(introBox);

      const skillsBox = document.createElement("div");
      skillsBox.className = "jd-subsection";
      skillsBox.innerHTML = "<h5>Core Skills &amp; Client Placeholders</h5>";
      const row = document.createElement("div");
      row.className = "chip-row";
      (lead.top_skills || []).forEach((s) => {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.textContent = s;
        row.appendChild(chip);
      });
      (lead.placeholders_requiring_client_input || []).forEach((s) => {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.textContent = `Client input: ${s}`;
        row.appendChild(chip);
      });
      skillsBox.appendChild(row);
      els.briefJdContent.appendChild(skillsBox);

      if (lead.compensation_statement || lead.work_arrangement_note) {
        const respBox = document.createElement("div");
        respBox.className = "jd-subsection";
        respBox.innerHTML = "<h5>Positioning &amp; Transparency Notes</h5>";
        const ul = document.createElement("ul");
        ul.className = "editorial-list";
        [lead.compensation_statement, lead.work_arrangement_note, lead.draft_notice].filter(Boolean).forEach((item) => {
          const li = document.createElement("li");
          li.textContent = item;
          ul.appendChild(li);
        });
        respBox.appendChild(ul);
        els.briefJdContent.appendChild(respBox);
      }
    }

    // J. Run Notes
    els.briefRunNotesContent.innerHTML = "";
    const notes = brief.run_notes || {};
    const noteGroups = [
      ["Search Plan & Preference Assumptions", notes.search_plan_assumptions || []],
      ["Methodology Assumptions", notes.assumptions || []],
      ["Search Limitations", notes.search_limitations || []],
      ["Data & Analysis Limitations", notes.limitations || []],
    ];
    noteGroups.forEach(([heading, items]) => {
      if (!items || items.length === 0) return;
      const block = document.createElement("div");
      block.className = "jd-subsection";
      const h5 = document.createElement("h5");
      h5.textContent = heading;
      const ul = document.createElement("ul");
      ul.className = "editorial-list";
      items.forEach((text) => {
        const li = document.createElement("li");
        li.textContent = text;
        ul.appendChild(li);
      });
      block.appendChild(h5);
      block.appendChild(ul);
      els.briefRunNotesContent.appendChild(block);
    });
  }

  function renderClarificationScreen(runData) {
    els.clarificationReason.textContent =
      runData.clarity_reason || "Please clarify the details below so HireStack can build an accurate search plan.";
    els.clarificationRoundBadge.textContent = `Round ${runData.clarification_round + 1} of ${runData.max_clarification_rounds}`;

    els.clarificationQuestionsContainer.innerHTML = "";
    (runData.clarification_questions || []).forEach((question, index) => {
      const wrapper = document.createElement("div");
      wrapper.className = "question-card";

      const label = document.createElement("label");
      label.setAttribute("for", `clarification-answer-${index}`);
      label.textContent = `${index + 1}. ${question}`;

      const input = document.createElement("input");
      input.type = "text";
      input.id = `clarification-answer-${index}`;
      input.name = `answer_${index}`;
      input.required = true;
      input.placeholder = "Enter your answer...";

      wrapper.appendChild(label);
      wrapper.appendChild(input);
      els.clarificationQuestionsContainer.appendChild(wrapper);
    });
  }

  function renderSearchPlanScreen(plan) {
    state.originalSearchPlan = JSON.parse(JSON.stringify(plan));
    els.planPrimaryTitle.value = plan.primary_title || "";
    els.planLocation.value = plan.location || "";
    els.planAltTitles.value = (plan.alternative_titles || []).join(", ");
    els.planSeniority.value = plan.seniority || "";
    els.planWorkMode.value = plan.work_mode || "";
    els.planDateRange.value = plan.date_range_days || 30;
    els.planTargetPostings.value = plan.target_postings || 100;
    els.planKeywords.value = (plan.search_keywords || []).join(", ");
    els.planRationale.value = plan.search_rationale || "";
    els.planRejectReason.value = "";
  }

  function showScreen(navKey) {
    els.screenIntake.classList.add("hidden");
    els.screenClarification.classList.add("hidden");
    els.screenSearchPlan.classList.add("hidden");
    els.screenResults.classList.add("hidden");
    els.screenStatus.classList.add("hidden");

    if (navKey === "intake") {
      els.screenIntake.classList.remove("hidden");
      els.screenStatus.classList.remove("hidden");
    } else if (navKey === "clarification") {
      els.screenClarification.classList.remove("hidden");
      els.screenStatus.classList.remove("hidden");
    } else if (navKey === "search-plan") {
      els.screenSearchPlan.classList.remove("hidden");
      els.screenStatus.classList.remove("hidden");
    } else if (navKey === "results") {
      els.screenResults.classList.remove("hidden");
    } else {
      els.screenStatus.classList.remove("hidden");
    }
    setActiveNav(navKey);
  }

  function applyRunState(runData) {
    state.runId = runData.run_id;
    state.lastResponse = runData;

    els.sidebarRunId.textContent = runData.run_id;
    els.btnNewRun.classList.remove("hidden");
    els.workflowMessage.textContent = runData.message;

    renderStatusPill(runData.status);
    renderWorkflowSteps(runData.status);
    renderWarnings(
      runData.warnings,
      [...(runData.search_limitations || []), ...(runData.analysis_limitations || [])]
    );
    renderSearchMetrics(runData);
    renderAnalysisProgress(runData);
    renderCollectedPostings(runData.collected_postings);
    renderTrace(runData.execution_trace);

    const navClarify = document.querySelector("[data-nav='clarification']");
    const navPlan = document.querySelector("[data-nav='search-plan']");
    const navResults = document.querySelector("[data-nav='results']");

    els.approvedPlanSummary.classList.add("hidden");

    if (runData.interruption_type === "clarification") {
      navClarify.disabled = false;
      els.pageTitle.textContent = "Clarify Hiring Request";
      renderClarificationScreen(runData);
      showScreen("clarification");
    } else if (runData.interruption_type === "search_plan_approval" && runData.search_plan) {
      navPlan.disabled = false;
      els.pageTitle.textContent = "Approve Search Plan";
      renderSearchPlanScreen(runData.search_plan);
      showScreen("search-plan");
    } else if (runData.market_brief_available && runData.market_brief) {
      navResults.disabled = false;
      els.pageTitle.textContent = "Market Intelligence Brief";
      if (runData.search_plan) {
        renderApprovedPlanSummary(runData.search_plan);
      }
      renderMarketBriefDashboard(runData);
      renderGlassBoxTrace(runData);
      showScreen("results");
    } else {
      els.pageTitle.textContent = STATUS_LABELS[runData.status] || "Workflow Status";
      if (runData.search_plan && runData.status !== "search_plan_rejected") {
        renderApprovedPlanSummary(runData.search_plan);
      }
      showScreen("status");
    }
  }

  function resetToNewResearch() {
    clearError();
    state.runId = null;
    state.lastResponse = null;
    state.originalSearchPlan = null;
    els.intakeForm.reset();
    els.sidebarRunId.textContent = "No active run";
    els.btnNewRun.classList.add("hidden");
    els.pageTitle.textContent = "New Hiring Request";
    renderStatusPill("idle");
    renderWorkflowSteps("idle");
    renderWarnings([], []);
    renderTrace([]);
    els.searchMetricsPanel.classList.add("hidden");
    els.analysisProgressPanel.classList.add("hidden");
    els.collectedPostingsPanel.classList.add("hidden");
    els.approvedPlanSummary.classList.add("hidden");
    els.evidenceInspector.classList.add("hidden");
    els.workflowMessage.textContent = "Submit a hiring request to start a LangGraph research run.";
    document.querySelector("[data-nav='clarification']").disabled = true;
    document.querySelector("[data-nav='search-plan']").disabled = true;
    document.querySelector("[data-nav='results']").disabled = true;
    showScreen("intake");
  }

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      showScreen(btn.dataset.nav);
    });
  });

  if (els.btnCloseEvidence) {
    els.btnCloseEvidence.addEventListener("click", () => {
      els.evidenceInspector.classList.add("hidden");
    });
  }

  els.intakeForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearError();

    const formData = new FormData(els.intakeForm);
    const payload = {
      role: (formData.get("role") || "").toString().trim(),
      location: (formData.get("location") || "").toString().trim(),
      seniority: (formData.get("seniority") || "").toString().trim() || null,
      work_mode: (formData.get("work_mode") || "").toString().trim() || null,
      currency: (formData.get("currency") || "").toString().trim() || null,
      employment_type: (formData.get("employment_type") || "").toString().trim() || null,
      additional_requirements: (formData.get("additional_requirements") || "").toString().trim() || null,
      existing_jd: (formData.get("existing_jd") || "").toString().trim() || null,
    };

    if (!payload.role || !payload.location) {
      showError("Both Job Role and Location are required.");
      return;
    }

    setLoading(true, "Validating request and evaluating clarity...");
    try {
      const data = await apiRequest("/api/runs", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      applyRunState(data);
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(false);
    }
  });

  els.clarificationForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearError();
    if (!state.runId) return;

    const inputs = Array.from(
      els.clarificationQuestionsContainer.querySelectorAll("input[type='text']")
    );
    const answers = inputs.map((input) => input.value.trim());
    if (answers.some((ans) => !ans)) {
      showError("Please answer all clarifying questions before submitting.");
      return;
    }

    setLoading(true, "Resuming thread and reassessing clarity...");
    try {
      const data = await apiRequest(`/api/runs/${encodeURIComponent(state.runId)}/clarification`, {
        method: "POST",
        body: JSON.stringify({ answers }),
      });
      applyRunState(data);
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(false);
    }
  });

  els.searchPlanForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearError();
    if (!state.runId) return;

    const currentPlan = {
      primary_title: els.planPrimaryTitle.value.trim(),
      alternative_titles: parseCsv(els.planAltTitles.value),
      location: els.planLocation.value.trim(),
      seniority: els.planSeniority.value.trim() || null,
      work_mode: els.planWorkMode.value.trim() || null,
      date_range_days: Number(els.planDateRange.value),
      target_postings: Number(els.planTargetPostings.value),
      search_keywords: parseCsv(els.planKeywords.value),
      search_rationale: els.planRationale.value.trim() || null,
    };

    const wasEdited =
      JSON.stringify(currentPlan) !== JSON.stringify(state.originalSearchPlan);
    const payload = wasEdited
      ? { action: "approve", edited_plan: currentPlan }
      : { action: "approve" };

    setLoading(true, "Searching job postings, analysing skills, and generating market brief...");
    try {
      const data = await apiRequest(`/api/runs/${encodeURIComponent(state.runId)}/search-plan`, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      applyRunState(data);
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(false);
    }
  });

  els.btnRejectPlan.addEventListener("click", async () => {
    clearError();
    if (!state.runId) return;

    const reason = els.planRejectReason.value.trim() || null;
    setLoading(true, "Submitting search plan rejection...");
    try {
      const data = await apiRequest(`/api/runs/${encodeURIComponent(state.runId)}/search-plan`, {
        method: "POST",
        body: JSON.stringify({ action: "reject", reason }),
      });
      applyRunState(data);
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(false);
    }
  });

  els.btnNewRun.addEventListener("click", resetToNewResearch);
})();
