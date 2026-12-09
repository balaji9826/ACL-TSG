/* ===================================
   ACL-TSG Dashboard (Priority 2 Integration)
   Preserves visual design, themes, and layout
   while removing broken/missing CSS states.
=================================== */

document.addEventListener("DOMContentLoaded", () => {
    initLoadingScreen();
    initNavigation();
    initTheme();
    initSidebar();
    initSettingsTabs();
    initDropZone();
    initDatasetSelector();
    initGlobalFilter();
    initModalHandlers();
    refreshAllData();
});

const API_BASE =
    window.location.port === "5500" || window.location.protocol === "file:"
        ? "http://127.0.0.1:8000"
        : "";

let currentPage = "dashboard";
const pages = [
    "dashboard",
    "dataset",
    "rules",
    "conflicts",
    "generator",
    "analytics",
    "experiments",
    "settings"
];

const appState = {
    health: null,
    datasets: [],
    selectedDataset: null,
    rules: [],
    scans: [],
    jobs: [],
    experiments: [],
    researchPhases: [],
    stageEReport: null,
    selectedJobId: null,
    selectedJobDetail: null,
    selectedEvalJobId: null,
    evaluationData: null,
    evaluationLoading: false,
    evaluationError: null,
    compareData: null,
    compareLoading: false,
    compareError: null,
    latestVerifyResult: null,
    previewState: {
        jobId: null,
        artifact: "repaired",
        offset: 0,
        limit: 25,
        sequenceId: null,
        data: null,
        loading: false,
        error: null
    },
    jobPollTimer: null,
    charts: {}
};

const SUPPORTED_OHLCV_FEATURES = ["open", "high", "low", "close", "volume"];
const SUPPORTED_RULE_OPERATORS = ["ge", "le", "between"];

function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

async function apiFetch(path, options = {}) {
    const response = await fetch(`${API_BASE}${path}`, options);
    let payload = null;
    try {
        payload = await response.json();
    } catch (_err) {
        payload = null;
    }
    if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        if (payload && payload.detail) {
            detail = typeof payload.detail === "string"
                ? payload.detail
                : JSON.stringify(payload.detail);
        }
        throw new Error(detail);
    }
    return payload;
}

function setBannerError(message) {
    const banner = document.getElementById("api-error-banner");
    if (!banner) return;
    if (!message) {
        banner.classList.add("hidden");
        banner.textContent = "";
        return;
    }
    banner.textContent = message;
    banner.classList.remove("hidden");
}

/* ===================================
   LOADING SCREEN & NAVIGATION
=================================== */

function initLoadingScreen() {
    const screen = document.getElementById("loading-screen");
    const bar = document.getElementById("loading-bar");
    const text = document.getElementById("loading-text");
    if (!screen) return;

    let progress = 0;
    const interval = setInterval(() => {
        progress += 20;
        if (bar) bar.style.width = `${progress}%`;
        if (progress >= 100) {
            clearInterval(interval);
            if (text) text.textContent = "Ready";
            setTimeout(() => {
                screen.style.opacity = "0";
                setTimeout(() => {
                    screen.style.display = "none";
                }, 250);
            }, 150);
        }
    }, 45);
}

function initNavigation() {
    document.querySelectorAll(".nav-item").forEach(item => {
        item.addEventListener("click", (e) => {
            e.preventDefault();
            navigateTo(item.dataset.page);
        });
    });
}

function navigateTo(page) {
    if (!pages.includes(page)) return;
    currentPage = page;
    document.querySelectorAll(".page").forEach(p => p.classList.add("hidden"));
    const target = document.getElementById(`page-${page}`);
    if (target) target.classList.remove("hidden");
    document.querySelectorAll(".nav-item").forEach(nav => {
        nav.classList.toggle("active", nav.dataset.page === page);
    });
    const breadcrumb = document.getElementById("breadcrumb-page");
    if (breadcrumb) {
        breadcrumb.textContent = page.charAt(0).toUpperCase() + page.slice(1);
    }
    const sidebar = document.getElementById("sidebar");
    if (sidebar) sidebar.classList.remove("mobile-open");
    if (page === "analytics") {
        renderAnalyticsPage();
    }
}

function initSidebar() {
    const toggle = document.getElementById("sidebar-toggle");
    const sidebar = document.getElementById("sidebar");
    const wrapper = document.querySelector(".main-wrapper");
    if (toggle && sidebar && wrapper) {
        toggle.addEventListener("click", () => {
            sidebar.classList.toggle("collapsed");
            wrapper.classList.toggle("expanded");
        });
    }
    const mobileBtn = document.getElementById("mobile-menu-btn");
    if (mobileBtn && sidebar) {
        mobileBtn.addEventListener("click", () => {
            sidebar.classList.toggle("mobile-open");
        });
    }
}

/* ===================================
   THEME & SETTINGS
=================================== */

function initTheme() {
    const btn = document.getElementById("theme-toggle");
    const html = document.documentElement;
    const savedTheme = localStorage.getItem("theme");
    if (savedTheme === "dark" || savedTheme === "light") {
        html.setAttribute("data-theme", savedTheme);
    }
    syncThemeControls();

    if (btn) {
        btn.addEventListener("click", () => {
            const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
            html.setAttribute("data-theme", next);
            localStorage.setItem("theme", next);
            syncThemeControls();
            renderDashboardCharts();
            renderAnalyticsPage();
            showToast(`Theme changed to ${next}`, "success");
        });
    }

    document.querySelectorAll(".swatch").forEach(swatch => {
        swatch.addEventListener("click", () => {
            const color = swatch.dataset.color;
            if (!color) return;
            document.documentElement.style.setProperty("--primary", color);
            document.querySelectorAll(".swatch").forEach(s => s.classList.remove("active"));
            swatch.classList.add("active");
        });
    });

    const apiInput = document.getElementById("settings-api-url");
    if (apiInput) {
        apiInput.value = API_BASE || `${window.location.origin} (same-origin)`;
    }
}

function syncThemeControls() {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    const sun = document.querySelector(".icon-sun");
    const moon = document.querySelector(".icon-moon");
    const toggle = document.getElementById("dark-mode-toggle");
    if (sun && moon) {
        sun.classList.toggle("hidden", dark);
        moon.classList.toggle("hidden", !dark);
    }
    if (toggle) toggle.checked = dark;
}

function handleDarkModeToggle(el) {
    const next = el.checked ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("theme", next);
    syncThemeControls();
    renderDashboardCharts();
    renderAnalyticsPage();
}

function initSettingsTabs() {
    const tabs = document.querySelectorAll(".settings-tab");
    tabs.forEach(tab => {
        tab.addEventListener("click", () => {
            tabs.forEach(t => t.classList.remove("active"));
            tab.classList.add("active");
            const target = tab.dataset.settingsTab;
            document.querySelectorAll(".settings-panel").forEach(panel => panel.classList.remove("active"));
            const panel = document.getElementById(`settings-${target}`);
            if (panel) panel.classList.add("active");
        });
    });
}

/* ===================================
   TOASTS & MODALS
=================================== */

function showToast(message, type = "info") {
    const container = document.getElementById("toast-container");
    if (!container) return;
    const toast = document.createElement("div");
    toast.className = `toast toast-${escapeHtml(type)}`;
    toast.innerHTML = `<strong>${escapeHtml(type.toUpperCase())}</strong><div>${escapeHtml(message)}</div>`;
    container.appendChild(toast);
    setTimeout(() => {
        toast.style.opacity = "0";
        setTimeout(() => toast.remove(), 400);
    }, 3200);
}

let modalConfirmCallback = null;

function openModal(title, htmlContent, onConfirm = null) {
    const overlay = document.getElementById("modal-overlay");
    const modalTitle = document.getElementById("modal-title");
    const modalBody = document.getElementById("modal-body");
    if (!overlay) return;
    modalTitle.textContent = title;
    modalBody.innerHTML = htmlContent;
    modalConfirmCallback = onConfirm;
    overlay.style.display = "flex";
}

function closeModal() {
    const overlay = document.getElementById("modal-overlay");
    if (overlay) overlay.style.display = "none";
    modalConfirmCallback = null;
}

function initModalHandlers() {
    document.addEventListener("click", async (e) => {
        if (e.target.id === "modal-close" || e.target.id === "modal-cancel") {
            closeModal();
        } else if (e.target.id === "modal-confirm") {
            if (typeof modalConfirmCallback === "function") {
                await modalConfirmCallback();
            } else {
                closeModal();
            }
        }
    });
}

function initGlobalFilter() {
    const input = document.getElementById("global-search");
    if (!input) return;
    input.addEventListener("input", () => {
        const q = input.value.trim().toLowerCase();
        renderDashboardActivity(q);
        renderRulesGrid(q);
        renderExperimentsPages(q);
    });
}

/* ===================================
   DATA LOADING & REFRESH
=================================== */

async function refreshAllData() {
    setBannerError(null);
    try {
        const [health, datasetsResp, rulesResp, scansResp, jobsResp, expResp, researchResp, stageEResp] =
            await Promise.all([
                apiFetch("/api/health"),
                apiFetch("/api/datasets"),
                apiFetch("/api/rules"),
                apiFetch("/api/conflicts/scans"),
                apiFetch("/api/jobs"),
                apiFetch("/api/experiments"),
                apiFetch("/api/research/phases"),
                apiFetch("/api/research/stage-e").catch(() => ({ available: false, summary: null }))
            ]);

        appState.health = health;
        appState.datasets = datasetsResp.datasets || [];
        appState.rules = rulesResp.rules || [];
        appState.scans = scansResp.scans || [];
        appState.jobs = jobsResp.jobs || [];
        appState.experiments = expResp.experiments || [];
        appState.researchPhases = researchResp.phases || [];
        appState.stageEReport = stageEResp || null;

        if (!appState.selectedDataset && appState.datasets.length > 0) {
            appState.selectedDataset = appState.datasets[0];
        } else if (appState.selectedDataset) {
            const refreshed = appState.datasets.find(d => d.id === appState.selectedDataset.id);
            appState.selectedDataset = refreshed || appState.datasets[0] || null;
        }

        if (!appState.selectedJobId && appState.jobs.length > 0) {
            appState.selectedJobId = appState.jobs[0].id;
        } else if (appState.selectedJobId && !appState.jobs.some(j => j.id === appState.selectedJobId)) {
            appState.selectedJobId = appState.jobs.length > 0 ? appState.jobs[0].id : null;
        }
        if (appState.selectedJobId) {
            try {
                appState.selectedJobDetail = await apiFetch(`/api/jobs/${encodeURIComponent(appState.selectedJobId)}`);
            } catch (_err) {
                appState.selectedJobDetail = null;
            }
        } else {
            appState.selectedJobDetail = null;
        }

        renderHealthStatus();
        renderDashboard();
        renderDatasetSection();
        renderRulesGrid();
        renderConflictPage();
        renderGeneratorPage();
        renderAnalyticsPage();
        renderExperimentsPages();
        if (
            appState.selectedJobDetail &&
            appState.selectedJobDetail.status === "completed" &&
            appState.selectedJobDetail.result
        ) {
            if (appState.previewState.jobId !== appState.selectedJobDetail.id || !appState.previewState.data) {
                loadGeneratedPreview(appState.selectedJobDetail.id, { resetOffset: true });
            }
        }

        const firstCompleted = appState.jobs.find(j => j.status === "completed");
        const evalTargetId =
            appState.selectedEvalJobId && appState.jobs.some(j => j.id === appState.selectedEvalJobId && j.status === "completed")
                ? appState.selectedEvalJobId
                : (appState.selectedJobDetail && appState.selectedJobDetail.status === "completed"
                    ? appState.selectedJobDetail.id
                    : (firstCompleted ? firstCompleted.id : null));
        if (evalTargetId && (!appState.evaluationData || appState.selectedEvalJobId !== evalTargetId) && !appState.evaluationLoading) {
            loadJobEvaluation(evalTargetId);
        }
    } catch (error) {
        console.error("Dashboard refresh failed:", error);
        setBannerError(`Backend connection error: ${error.message}`);
        const dot = document.getElementById("sidebar-health-dot");
        const text = document.getElementById("sidebar-health-text");
        if (dot) dot.classList.remove("active");
        if (text) text.textContent = "Backend Unreachable";
    }
}

function renderHealthStatus() {
    const h = appState.health;
    const dot = document.getElementById("sidebar-health-dot");
    const text = document.getElementById("sidebar-health-text");
    const badge = document.getElementById("nav-health-badge");
    const topDb = document.getElementById("topbar-db-status");
    const topSchema = document.getElementById("topbar-schema-text");
    const topDot = document.getElementById("topbar-dot");

    if (h && h.database === "connected") {
        if (dot) dot.classList.add("active");
        if (topDot) topDot.classList.add("active");
        if (text) text.textContent = `SQLite Connected (v${h.schema_version})`;
        if (badge) badge.textContent = "Live";
        if (topDb) topDb.textContent = "SQLite Connected";
        if (topSchema) topSchema.textContent = `v${h.schema_version}`;
    }
}

/* ===================================
   DASHBOARD
=================================== */

function renderDashboard() {
    const h = appState.health;
    const counts = h ? h.counts : { datasets: 0, rules: 0, conflict_scans: 0, generation_jobs: 0, experiment_history: 0 };
    const enabledRules = appState.rules.filter(r => r.enabled).length;
    const latestScan = appState.scans[0] || null;

    document.getElementById("kpi-datasets").textContent = counts.datasets;
    document.getElementById("kpi-jobs").textContent = counts.generation_jobs;
    document.getElementById("kpi-rules").textContent = counts.rules;
    document.getElementById("kpi-rules-sub").textContent = `${enabledRules} enabled`;
    document.getElementById("kpi-scans").textContent = counts.conflict_scans;
    document.getElementById("kpi-scans-sub").textContent = latestScan
        ? `Latest: ${latestScan.status.toUpperCase()}`
        : "No scans run yet";
    document.getElementById("kpi-experiments").textContent = counts.experiment_history;
    document.getElementById("kpi-phases").textContent = appState.researchPhases.length;

    renderDashboardActivity();
    renderDashboardCharts();
}

function renderDashboardActivity(filterText = "") {
    const tbody = document.getElementById("activity-table-body");
    const badge = document.getElementById("activity-count-badge");
    if (!tbody) return;

    const events = [];
    appState.datasets.forEach(d => {
        events.push({
            type: "Dataset",
            target: d.filename,
            status: d.ohlcv_compatible ? "OHLCV Ready" : "Non-OHLCV",
            statusClass: d.ohlcv_compatible ? "status-success" : "status-warning",
            details: `${d.row_count} rows · ${d.column_count} cols`,
            time: d.created_at,
            page: "dataset"
        });
    });
    appState.scans.forEach(s => {
        events.push({
            type: "Conflict Scan",
            target: s.id.slice(0, 12),
            status: s.status.toUpperCase(),
            statusClass: s.can_train ? "status-success" : "status-danger",
            details: `${s.hard_conflicts.length} hard · ${s.soft_tradeoffs.length} soft`,
            time: s.created_at,
            page: "conflicts"
        });
    });
    appState.jobs.forEach(j => {
        events.push({
            type: "Generation Job",
            target: j.id,
            status: j.status,
            statusClass: j.status === "completed" ? "status-success" : j.status === "failed" ? "status-danger" : "status-info",
            details: j.progress_message,
            time: j.created_at,
            page: "generator"
        });
    });

    events.sort((a, b) => String(b.time).localeCompare(String(a.time)));
    const filtered = filterText
        ? events.filter(ev => `${ev.type} ${ev.target} ${ev.details}`.toLowerCase().includes(filterText))
        : events;

    if (badge) badge.textContent = `${filtered.length} entries`;

    if (filtered.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" class="empty-state">No records stored in SQLite yet. Upload a dataset or run a conflict scan to begin.</td></tr>`;
        return;
    }

    tbody.innerHTML = filtered.slice(0, 10).map(ev => `
        <tr>
            <td>${escapeHtml(ev.type)}</td>
            <td>${escapeHtml(ev.target)}</td>
            <td><span class="status ${escapeHtml(ev.statusClass)}">${escapeHtml(ev.status)}</span></td>
            <td>${escapeHtml(ev.details)}</td>
            <td>${escapeHtml(new Date(ev.time).toLocaleString())}</td>
            <td><button class="btn btn-ghost btn-sm" onclick="navigateTo('${escapeHtml(ev.page)}')">Open</button></td>
        </tr>
    `).join("");
}

function getChartThemeColors() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    return {
        text: isDark ? "#e2e8f0" : "#1e293b",
        muted: isDark ? "#94a3b8" : "#64748b",
        grid: isDark ? "rgba(148, 163, 184, 0.14)" : "rgba(100, 116, 139, 0.14)",
        tooltipBg: isDark ? "rgba(15, 23, 42, 0.94)" : "rgba(15, 23, 42, 0.90)",
        tooltipBorder: isDark ? "rgba(148, 163, 184, 0.25)" : "rgba(37, 99, 235, 0.25)"
    };
}

const barValueLabelsPlugin = {
    id: "barValueLabels",
    afterDatasetsDraw(chart) {
        if (!chart || chart.config?.type !== "bar") return;
        const { ctx } = chart;
        const dataset = chart.data?.datasets?.[0];
        const meta = chart.getDatasetMeta?.(0);
        if (!ctx || !dataset || !meta || meta.hidden) return;

        const colors = getChartThemeColors();
        ctx.save();
        ctx.font = "600 12px system-ui, -apple-system, Segoe UI, Roboto, sans-serif";
        ctx.fillStyle = colors.text;
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";

        meta.data.forEach((bar, index) => {
            if (!bar) return;
            const raw = dataset.data[index];
            const val = Number.isFinite(Number(raw)) ? Number(raw) : 0;
            const x = bar.x;
            const y = Math.max(bar.y - 6, 14);
            ctx.fillText(val.toLocaleString(), x, y);
        });
        ctx.restore();
    }
};

function upsertChart(key, canvasId, config) {
    if (typeof Chart === "undefined") return;
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;

    const existing = appState.charts[key];
    const attached = typeof Chart.getChart === "function" ? Chart.getChart(canvas) : null;
    if (attached && attached !== existing && typeof attached.destroy === "function") {
        attached.destroy();
    }

    const canReuse =
        existing &&
        existing.canvas === canvas &&
        existing.config &&
        existing.config.type === config.type &&
        Array.isArray(existing.config.plugins) === Array.isArray(config.plugins) &&
        typeof existing.update === "function";

    if (canReuse) {
        existing.data.labels = config.data.labels || [];
        existing.data.datasets = config.data.datasets || [];
        if (config.options) {
            existing.options = config.options;
        }
        existing.update("none");
        return;
    }

    if (existing && typeof existing.destroy === "function") {
        existing.destroy();
    }
    appState.charts[key] = new Chart(canvas, config);
}

function renderDashboardCharts() {
    // Phase 4.7 is displayed as a compact summary card in index.html.
    // Detailed experimental evidence remains available on Analytics/Experiments.
    const colors = getChartThemeColors();
    const latestScan = appState.scans[0] || null;
    const conflictSub = document.getElementById("dashboard-conflict-sub");

    if (conflictSub) {
        conflictSub.textContent = latestScan
            ? `Latest scan: ${latestScan.status.toUpperCase()}`
            : "No conflict scans saved yet";
    }

    upsertChart("dashConflicts", "conflictSeverityChart", {
        type: "doughnut",
        data: {
            labels: ["Hard Conflicts", "Soft Tradeoffs", "Unknown Rules"],
            datasets: [{
                data: latestScan
                    ? [
                        latestScan.hard_conflicts.length,
                        latestScan.soft_tradeoffs.length,
                        latestScan.unknown_rule_ids.length
                    ]
                    : [0, 0, 0],
                backgroundColor: ["#ef4444", "#f59e0b", "#7c3aed"],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: "62%",
            plugins: {
                legend: {
                    position: "bottom",
                    labels: {
                        color: colors.muted,
                        boxWidth: 12,
                        padding: 14,
                        font: { size: 12 }
                    }
                }
            }
        }
    });

    const c = appState.health && appState.health.counts
        ? appState.health.counts
        : {
            datasets: 0,
            rules: 0,
            conflict_scans: 0,
            generation_jobs: 0,
            experiment_history: 0
        };

    const tableMeta = [
        { label: "Datasets", table: "datasets", count: Number(c.datasets) || 0 },
        { label: "Rules", table: "rules", count: Number(c.rules) || 0 },
        { label: "Conflict Scans", table: "conflict_scans", count: Number(c.conflict_scans) || 0 },
        { label: "Generation Jobs", table: "generation_jobs", count: Number(c.generation_jobs) || 0 },
        { label: "Experiments", table: "experiment_history", count: Number(c.experiment_history) || 0 }
    ];
    const maxCount = Math.max(0, ...tableMeta.map(item => item.count));
    const suggestedTop = Math.max(4, maxCount + Math.max(1, Math.ceil(maxCount * 0.25)));

    upsertChart("dashCounts", "ruleSatisfactionChart", {
        type: "bar",
        data: {
            labels: tableMeta.map(item => item.label),
            datasets: [{
                label: "SQLite Records",
                data: tableMeta.map(item => item.count),
                backgroundColor: [
                    "rgba(37, 99, 235, 0.85)",
                    "rgba(14, 165, 233, 0.85)",
                    "rgba(13, 148, 136, 0.85)",
                    "rgba(16, 185, 129, 0.85)",
                    "rgba(59, 130, 246, 0.85)"
                ],
                borderColor: [
                    "#2563eb",
                    "#0284c7",
                    "#0d9488",
                    "#10b981",
                    "#3b82f6"
                ],
                borderWidth: 1,
                borderRadius: 8,
                borderSkipped: false,
                barPercentage: 0.56,
                categoryPercentage: 0.72,
                maxBarThickness: 46
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            layout: {
                padding: { top: 26, right: 8, bottom: 0, left: 4 }
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: colors.tooltipBg,
                    borderColor: colors.tooltipBorder,
                    borderWidth: 1,
                    padding: 10,
                    displayColors: false,
                    callbacks: {
                        title(items) {
                            const idx = items?.[0]?.dataIndex ?? 0;
                            const meta = tableMeta[idx];
                            return meta ? `${meta.label} (${meta.table})` : "";
                        },
                        label(item) {
                            const count = Number(item.raw) || 0;
                            return `Records: ${count.toLocaleString()}`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: { display: false },
                    border: { display: false },
                    ticks: {
                        color: colors.muted,
                        maxRotation: 25,
                        minRotation: 0,
                        autoSkip: false,
                        font: { size: 11, weight: "600" }
                    }
                },
                y: {
                    beginAtZero: true,
                    suggestedMax: suggestedTop,
                    border: { display: false, dash: [4, 4] },
                    grid: {
                        color: colors.grid
                    },
                    ticks: {
                        color: colors.muted,
                        precision: 0,
                        stepSize: maxCount <= 5 ? 1 : undefined,
                        font: { size: 11 }
                    }
                }
            }
        },
        plugins: [barValueLabelsPlugin]
    });
}


/* ===================================
   DATASET UPLOAD & INSPECTION
=================================== */

function initDropZone() {
    const zone = document.getElementById("drop-zone");
    const input = document.getElementById("file-input");
    if (!zone || !input) return;

    async function uploadFile(file) {
        if (!file) return;
        const extension = file.name.split(".").pop().toLowerCase();
        if (!["csv", "tsv"].includes(extension)) {
            showToast("Please select a CSV or TSV file", "error");
            return;
        }
        const formData = new FormData();
        formData.append("file", file);
        showToast(`Uploading ${file.name}...`, "info");
        try {
            const result = await apiFetch("/api/datasets/upload", {
                method: "POST",
                body: formData
            });
            appState.selectedDataset = result;
            showToast(
                `${result.filename}: ${result.rows} rows, ${result.columns_count} columns saved to SQLite`,
                "success"
            );
            await refreshAllData();
        } catch (error) {
            showToast(`Upload failed: ${error.message}`, "error");
        } finally {
            input.value = "";
        }
    }

    zone.addEventListener("dragover", (event) => {
        event.preventDefault();
        zone.classList.add("dragging");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("dragging"));
    zone.addEventListener("drop", (event) => {
        event.preventDefault();
        zone.classList.remove("dragging");
        uploadFile(event.dataTransfer.files[0]);
    });
    input.addEventListener("change", () => uploadFile(input.files[0]));
}

function initDatasetSelector() {
    const select = document.getElementById("saved-dataset-select");
    if (!select) return;
    select.addEventListener("change", async () => {
        if (!select.value) return;
        try {
            const detail = await apiFetch(`/api/datasets/${encodeURIComponent(select.value)}`);
            appState.selectedDataset = detail;
            renderDatasetSection();
        } catch (error) {
            showToast(error.message, "error");
        }
    });
}

async function loadSampleDataset() {
    const btn = document.getElementById("load-sample-btn");
    if (btn) btn.disabled = true;
    try {
        showToast("Registering stock_data.csv in SQLite...", "info");
        const dataset = await apiFetch("/api/datasets/load-sample", { method: "POST" });
        appState.selectedDataset = dataset;
        showToast(`Loaded ${dataset.filename} (${dataset.row_count} rows)`, "success");
        await refreshAllData();
    } catch (error) {
        showToast(`Failed to load sample dataset: ${error.message}`, "error");
    } finally {
        if (btn) btn.disabled = false;
    }
}

function renderDatasetSection() {
    const select = document.getElementById("saved-dataset-select");
    const delBtn = document.getElementById("delete-dataset-btn");
    if (select) {
        const currentId = appState.selectedDataset ? appState.selectedDataset.id : "";
        select.innerHTML = `<option value="">Select saved dataset (${appState.datasets.length})...</option>` +
            appState.datasets.map(d =>
                `<option value="${escapeHtml(d.id)}" ${d.id === currentId ? "selected" : ""}>${escapeHtml(d.filename)} (${d.row_count} rows)</option>`
            ).join("");
    }
    if (delBtn) {
        delBtn.disabled = !appState.selectedDataset;
    }

    const ds = appState.selectedDataset;
    if (!ds) {
        document.getElementById("ds-rows").textContent = "—";
        document.getElementById("ds-cols").textContent = "—";
        document.getElementById("ds-missing").textContent = "—";
        document.getElementById("ds-quality").textContent = "—";
        document.getElementById("ds-active-name").textContent = "No dataset selected";
        renderDatasetValidation(null);
        populateColumnAnalysis({ column_stats: [] });
        populatePreviewTable({ columns: [], preview: [], row_count: 0 });
        return;
    }

    document.getElementById("ds-rows").textContent = ds.row_count.toLocaleString();
    document.getElementById("ds-cols").textContent = ds.column_count;
    document.getElementById("ds-missing").textContent = `${ds.missing_values} (${ds.missing_percentage}%)`;
    document.getElementById("ds-quality").textContent = ds.ohlcv_compatible
        ? `OHLCV · ${ds.quality.overall ?? "—"}`
        : `Non-OHLCV · ${ds.quality.overall ?? "—"}`;
    document.getElementById("ds-active-name").textContent =
        `${ds.filename}${ds.has_timestamp ? ` (timestamp: ${ds.timestamp_column})` : ""}`;

    const q = ds.quality || {};
    const setBar = (name, val) => {
        const num = Number.isFinite(Number(val)) ? Number(val) : 0;
        document.getElementById(`q-${name}-val`).textContent = `${num}%`;
        document.getElementById(`q-${name}-bar`).style.width = `${Math.min(100, Math.max(0, num))}%`;
    };
    setBar("completeness", q.completeness);
    setBar("consistency", q.consistency);
    setBar("validity", q.validity);
    setBar("uniqueness", q.uniqueness);

    renderDatasetValidation(ds);
    populateColumnAnalysis(ds);
    populatePreviewTable(ds);
}

async function confirmDeleteSelectedDataset() {
    const ds = appState.selectedDataset;
    if (!ds) {
        showToast("Select a dataset to delete first.", "warning");
        return;
    }
    try {
        const deps = await apiFetch(`/api/datasets/${encodeURIComponent(ds.id)}/dependencies`);
        const blocked = !deps.can_delete;
        const sourceNote = ds.source_type === "sample"
            ? "Note: Deleting this sample registration removes its SQLite metadata only; <code>timegan/data/stock_data.csv</code> is preserved."
            : "Note: Deleting an uploaded dataset removes its SQLite metadata and deletes the uploaded CSV file if no other record shares it.";

        const bodyHtml = blocked
            ? `
                <div class="error-banner" style="margin-bottom:12px;">
                    Cannot delete <strong>${escapeHtml(ds.filename)}</strong> while it is referenced by existing runs.
                </div>
                <p style="font-size:13px;line-height:1.6;">
                    Generation jobs referencing this dataset: <strong>${escapeHtml(deps.job_ids.length)}</strong>
                    (active: <strong>${escapeHtml(deps.active_job_ids.length)}</strong>)<br/>
                    Experiment history records referencing this dataset: <strong>${escapeHtml(deps.experiment_ids.length)}</strong>
                </p>
                <p style="font-size:12px;color:var(--text-light);margin-top:10px;">
                    Existing jobs and experiment artifacts are preserved and never cascade-deleted automatically.
                </p>
            `
            : `
                <p style="font-size:14px;line-height:1.6;">
                    Delete dataset <strong>${escapeHtml(ds.filename)}</strong> (<code>${escapeHtml(ds.id.slice(0, 12))}</code>, ${escapeHtml(ds.row_count)} rows)?
                </p>
                <p style="font-size:12px;color:var(--text-light);margin-top:8px;">
                    Dependency check passed: <strong>0 generation jobs</strong> and <strong>0 experiment records</strong> reference this dataset.
                </p>
                <p style="font-size:12px;color:var(--text-light);margin-top:8px;">${sourceNote}</p>
            `;

        openModal(
            blocked ? "Dataset Has Dependencies" : "Confirm Dataset Deletion",
            bodyHtml,
            async () => {
                if (blocked) {
                    closeModal();
                    return;
                }
                try {
                    const deleted = await apiFetch(`/api/datasets/${encodeURIComponent(ds.id)}`, {
                        method: "DELETE"
                    });
                    closeModal();
                    appState.selectedDataset = null;
                    showToast(
                        `Deleted dataset ${deleted.filename}${deleted.deleted_file ? " and uploaded file" : ""}`,
                        "success"
                    );
                    await refreshAllData();
                } catch (err) {
                    showToast(`Delete failed: ${err.message}`, "error");
                }
            }
        );
    } catch (error) {
        showToast(`Could not inspect dataset dependencies: ${error.message}`, "error");
    }
}

function renderDatasetValidation(ds) {
    const badge = document.getElementById("ds-validation-badge");
    const body = document.getElementById("ds-validation-body");
    if (!body) return;
    if (!ds) {
        if (badge) {
            badge.className = "badge badge-gray";
            badge.textContent = "No dataset selected";
        }
        body.innerHTML = `<div class="empty-state">Upload or select a dataset to view OHLCV &amp; timestamp validation results.</div>`;
        return;
    }

    const v = ds.validation || {};
    const ready = Boolean(v.generation_ready);
    if (badge) {
        badge.className = `badge ${ready ? "badge-green" : "badge-red"}`;
        badge.textContent = ready ? "Generation Ready" : "Generation Blocked";
    }

    const blockers = Array.isArray(v.blockers) ? v.blockers : [];
    const warnings = Array.isArray(v.warnings) ? v.warnings : [];
    const tsRange = v.timestamp_min && v.timestamp_max
        ? `${v.timestamp_min} → ${v.timestamp_max}`
        : "Not present";

    body.innerHTML = `
        <div class="validation-grid">
            <div class="validation-stat">
                <div class="validation-stat-label">Row Order Policy</div>
                <div class="validation-stat-value">${escapeHtml(v.row_order_policy || "Not available")}</div>
            </div>
            <div class="validation-stat">
                <div class="validation-stat-label">Timestamp Range</div>
                <div class="validation-stat-value">${escapeHtml(tsRange)}</div>
            </div>
            <div class="validation-stat">
                <div class="validation-stat-label">Duplicate Timestamps</div>
                <div class="validation-stat-value">${escapeHtml(v.duplicate_timestamps ?? 0)} rows</div>
            </div>
            <div class="validation-stat">
                <div class="validation-stat-label">Invalid OHLCV Records</div>
                <div class="validation-stat-value">${escapeHtml(v.invalid_ohlcv_rows ?? 0)} rows</div>
            </div>
        </div>
        ${blockers.length > 0 ? `
            <div class="error-banner" style="margin-bottom:10px;">
                Generation Blockers:
                <ul class="validation-list">${blockers.map(b => `<li>${escapeHtml(b)}</li>`).join("")}</ul>
            </div>
        ` : ""}
        ${warnings.length > 0 ? `
            <div class="validation-stat">
                <div class="validation-stat-label">Validation Diagnostics</div>
                <ul class="validation-list">${warnings.map(w => `<li>${escapeHtml(w)}</li>`).join("")}</ul>
            </div>
        ` : `<div style="font-size:13px;color:var(--text-light);">All OHLCV numeric checks passed with no warnings.</div>`}
    `;
}

function populateColumnAnalysis(ds) {
    const tbody = document.getElementById("column-analysis-body");
    const badge = document.getElementById("ds-col-badge");
    if (!tbody) return;
    const stats = ds.column_stats || [];
    if (badge) badge.textContent = `${stats.length} columns`;
    if (stats.length === 0) {
        tbody.innerHTML = `<tr><td colspan="8" class="empty-state">No column statistics available.</td></tr>`;
        return;
    }
    const fmt = v => (v === null || v === undefined ? "—" : Number(v).toFixed(4).replace(/\.?0+$/, ""));
    tbody.innerHTML = stats.map(col => `
        <tr>
            <td><strong>${escapeHtml(col.name)}</strong></td>
            <td><code>${escapeHtml(col.dtype)}</code></td>
            <td>${escapeHtml(col.non_null)}</td>
            <td>${escapeHtml(col.unique)}</td>
            <td>${escapeHtml(fmt(col.min))}</td>
            <td>${escapeHtml(fmt(col.max))}</td>
            <td>${escapeHtml(fmt(col.mean))}</td>
            <td><span class="status ${col.status === "Valid" ? "status-success" : "status-warning"}">${escapeHtml(col.status)}</span></td>
        </tr>
    `).join("");
}

function populatePreviewTable(ds) {
    const thead = document.getElementById("preview-table-head");
    const tbody = document.getElementById("preview-table-body");
    const badge = document.getElementById("ds-preview-badge");
    if (!thead || !tbody) return;

    const cols = ds.columns || [];
    const rows = ds.preview || [];
    if (badge) badge.textContent = `Showing ${rows.length} of ${ds.row_count} rows`;

    if (cols.length === 0 || rows.length === 0) {
        thead.innerHTML = `<tr><th>Preview</th></tr>`;
        tbody.innerHTML = `<tr><td class="empty-state">No preview rows available.</td></tr>`;
        return;
    }

    thead.innerHTML = `<tr>${cols.map(c => `<th>${escapeHtml(c)}</th>`).join("")}</tr>`;
    tbody.innerHTML = rows.map(row =>
        `<tr>${cols.map(c => `<td>${row[c] === null || row[c] === undefined ? "<em>null</em>" : escapeHtml(row[c])}</td>`).join("")}</tr>`
    ).join("");
}

/* ===================================
   RULES PAGE (SQLITE + acl_tsg.rules)
=================================== */

async function loadRulesFromBackend() {
    try {
        const resp = await apiFetch("/api/rules");
        appState.rules = resp.rules || [];
        renderRulesGrid();
    } catch (error) {
        showToast(error.message, "error");
    }
}

function getRuleSupportInfo(rule) {
    const feat = String(rule.feature || "").trim().toLowerCase();
    const op = String(rule.operator || "").trim().toLowerCase();
    if (!SUPPORTED_OHLCV_FEATURES.includes(feat) || !SUPPORTED_RULE_OPERATORS.includes(op)) {
        return {
            label: "Unsupported (blocks generation)",
            badgeClass: "badge-red",
            detail: "Outside scalar OHLCV features or supported operators ('ge', 'le', 'between')."
        };
    }
    if (rule.kind === "hard") {
        return {
            label: "Conflict Scan + Post-Gen Check Only",
            badgeClass: "badge-warning",
            detail: "Not enforced in TimeGAN logical loss or OHLCV projection repair; evaluated after generation."
        };
    }
    return {
        label: "Logical Loss (when tuned) + Post-Gen Check",
        badgeClass: "badge-blue",
        detail: "Eligible for TimeGAN soft logical-loss tuning; not enforced by OHLCV projection repair."
    };
}

function renderRulesGrid(filterText = "") {
    const grid = document.getElementById("rules-grid");
    if (!grid) return;
    const list = filterText
        ? appState.rules.filter(r => `${r.id} ${r.name} ${r.feature}`.toLowerCase().includes(filterText))
        : appState.rules;

    if (list.length === 0) {
        grid.innerHTML = `<div class="card"><div class="empty-state">No scalar rules stored in SQLite yet. Click "+ Add Rule" to create one.</div></div>`;
        return;
    }

    grid.innerHTML = list.map(rule => {
        const thresh = Array.isArray(rule.threshold) ? `[${rule.threshold.join(", ")}]` : rule.threshold;
        const support = getRuleSupportInfo(rule);
        return `
        <div class="rule-card">
            <div class="rule-header">
                <div>
                    <div class="rule-title">${escapeHtml(rule.name)}</div>
                    <small><code>${escapeHtml(rule.id)}</code></small>
                </div>
                <label class="toggle-switch">
                    <input type="checkbox" ${rule.enabled ? "checked" : ""} onchange="toggleRuleEnabled('${escapeHtml(rule.id)}', this.checked)">
                    <span class="toggle-knob"></span>
                </label>
            </div>
            <p class="rule-description">
                <strong>${escapeHtml(rule.feature)}</strong> <code>${escapeHtml(rule.operator)}</code> <strong>${escapeHtml(thresh)}</strong>
                · Severity/Kind: <span class="badge ${rule.kind === "hard" ? "badge-red" : "badge-blue"}">${escapeHtml(rule.kind)}</span>
            </p>
            <div style="margin-bottom:10px;">
                <span class="badge ${support.badgeClass}">${escapeHtml(support.label)}</span>
                <div style="font-size:12px;color:var(--text-light);margin-top:6px;">${escapeHtml(support.detail)}</div>
                ${rule.description ? `<div style="font-size:12px;margin-top:4px;">${escapeHtml(rule.description)}</div>` : ""}
            </div>
            <div class="rule-meta-row">
                <span>Priority: ${escapeHtml(rule.priority)}</span>
                <span>Weight: ${escapeHtml(rule.weight)}</span>
                <span>Tolerance: ${escapeHtml(rule.tolerance)}</span>
                <div class="rule-actions">
                    <button class="btn btn-ghost btn-sm" onclick="openEditRuleModal('${escapeHtml(rule.id)}')">Edit</button>
                    <button class="btn btn-ghost btn-sm btn-danger-outline" onclick="confirmDeleteRule('${escapeHtml(rule.id)}')">Delete</button>
                </div>
            </div>
        </div>
        `;
    }).join("");
}

async function toggleRuleEnabled(ruleId, enabled) {
    const existing = appState.rules.find(r => r.id === ruleId);
    if (!existing) return;
    try {
        await apiFetch("/api/rules", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...existing, enabled })
        });
        await apiFetch("/api/conflicts/scan", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ price_floor: 1e-12 })
        });
        appState.latestVerifyResult = null;
        showToast(`Rule ${ruleId} ${enabled ? "enabled" : "disabled"} (conflict scan refreshed)`, "success");
        await refreshAllData();
    } catch (error) {
        showToast(error.message, "error");
    }
}

function confirmDeleteRule(ruleId) {
    const rule = appState.rules.find(r => r.id === ruleId);
    const title = rule ? `${rule.name} (${rule.id})` : ruleId;
    openModal(
        "Confirm Rule Deletion",
        `<p style="font-size:14px;line-height:1.6;">Delete rule <strong>${escapeHtml(title)}</strong> from SQLite? Future conflict scans and generation runs will no longer include this constraint.</p>`,
        async () => {
            await deleteRuleById(ruleId);
            closeModal();
        }
    );
}

async function deleteRuleById(ruleId) {
    try {
        await apiFetch(`/api/rules/${encodeURIComponent(ruleId)}`, { method: "DELETE" });
        await apiFetch("/api/conflicts/scan", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ price_floor: 1e-12 })
        });
        appState.latestVerifyResult = null;
        showToast(`Deleted rule ${ruleId} and refreshed conflict scan`, "info");
        await refreshAllData();
    } catch (error) {
        showToast(error.message, "error");
    }
}

function openAddRuleModal() {
    openRuleFormModal(null);
}

function openEditRuleModal(ruleId) {
    const existing = appState.rules.find(r => r.id === ruleId);
    if (!existing) {
        showToast(`Rule ${ruleId} not found.`, "error");
        return;
    }
    openRuleFormModal(existing);
}

function openRuleFormModal(existingRule = null) {
    const isEdit = Boolean(existingRule);
    const initThresh = existingRule
        ? (Array.isArray(existingRule.threshold) ? existingRule.threshold.join(", ") : String(existingRule.threshold))
        : "100";
    const featVal = existingRule ? String(existingRule.feature).toLowerCase() : "close";
    const opVal = existingRule ? String(existingRule.operator).toLowerCase() : "ge";
    const kindVal = existingRule ? existingRule.kind : "hard";

    openModal(
        isEdit ? `Edit Rule: ${existingRule.id}` : "Add OHLCV Scalar Rule",
        `
        <div class="form-grid" style="padding:0;">
            <div class="form-group">
                <label class="form-label">Rule ID</label>
                <input id="m-rule-id" class="form-input" placeholder="e.g. min_close_price" value="${escapeHtml(existingRule ? existingRule.id : "")}" ${isEdit ? "readonly" : ""} />
            </div>
            <div class="form-group">
                <label class="form-label">Rule Name</label>
                <input id="m-rule-name" class="form-input" placeholder="e.g. Minimum Close Price" value="${escapeHtml(existingRule ? existingRule.name : "")}" />
            </div>
            <div class="form-row-2">
                <div class="form-group">
                    <label class="form-label">Feature</label>
                    <select id="m-rule-feature" class="form-select">
                        ${SUPPORTED_OHLCV_FEATURES.map(f => `<option value="${f}" ${f === featVal ? "selected" : ""}>${f}</option>`).join("")}
                        ${existingRule && !SUPPORTED_OHLCV_FEATURES.includes(featVal) ? `<option value="${escapeHtml(featVal)}" selected>${escapeHtml(featVal)} (unsupported)</option>` : ""}
                    </select>
                </div>
                <div class="form-group">
                    <label class="form-label">Operator</label>
                    <select id="m-rule-operator" class="form-select">
                        <option value="ge" ${opVal === "ge" ? "selected" : ""}>ge (&gt;=)</option>
                        <option value="le" ${opVal === "le" ? "selected" : ""}>le (&lt;=)</option>
                        <option value="between" ${opVal === "between" ? "selected" : ""}>between (low,high)</option>
                        ${existingRule && !SUPPORTED_RULE_OPERATORS.includes(opVal) ? `<option value="${escapeHtml(opVal)}" selected>${escapeHtml(opVal)} (unsupported)</option>` : ""}
                    </select>
                </div>
            </div>
            <div class="form-row-2">
                <div class="form-group">
                    <label class="form-label">Threshold (or low,high)</label>
                    <input id="m-rule-threshold" class="form-input" value="${escapeHtml(initThresh)}" />
                </div>
                <div class="form-group">
                    <label class="form-label">Severity / Kind</label>
                    <select id="m-rule-kind" class="form-select">
                        <option value="hard" ${kindVal === "hard" ? "selected" : ""}>hard (conflict scan + post-gen check)</option>
                        <option value="soft" ${kindVal === "soft" ? "selected" : ""}>soft (logical training + check)</option>
                    </select>
                </div>
            </div>
            <div class="form-row-2">
                <div class="form-group">
                    <label class="form-label">Priority (0-100)</label>
                    <input id="m-rule-priority" type="number" min="0" max="100" class="form-input" value="${escapeHtml(existingRule ? existingRule.priority : 50)}" />
                </div>
                <div class="form-group">
                    <label class="form-label">Weight</label>
                    <input id="m-rule-weight" type="number" min="0" step="0.1" class="form-input" value="${escapeHtml(existingRule ? existingRule.weight : 1.0)}" />
                </div>
            </div>
            <div class="form-row-2">
                <div class="form-group">
                    <label class="form-label">Tolerance (&gt;= 0)</label>
                    <input id="m-rule-tolerance" type="number" min="0" step="0.001" class="form-input" value="${escapeHtml(existingRule ? existingRule.tolerance : 0.0)}" />
                </div>
                <div class="form-group">
                    <label class="form-label">Description (optional)</label>
                    <input id="m-rule-desc" class="form-input" placeholder="Scope notes" value="${escapeHtml(existingRule ? (existingRule.description || "") : "")}" />
                </div>
            </div>
        </div>
        `,
        async () => {
            const operator = document.getElementById("m-rule-operator").value;
            const rawThresh = document.getElementById("m-rule-threshold").value.trim();
            let threshold;
            if (operator === "between") {
                const parts = rawThresh.split(",").map(v => parseFloat(v.trim()));
                if (parts.length !== 2 || parts.some(v => !Number.isFinite(v))) {
                    showToast("For 'between', enter two finite numbers separated by a comma.", "error");
                    return;
                }
                threshold = parts;
            } else {
                threshold = parseFloat(rawThresh);
                if (!Number.isFinite(threshold)) {
                    showToast("Threshold must be a finite number.", "error");
                    return;
                }
            }
            const tol = parseFloat(document.getElementById("m-rule-tolerance").value);
            if (!Number.isFinite(tol) || tol < 0) {
                showToast("Tolerance must be a finite number >= 0.", "error");
                return;
            }
            const prio = parseInt(document.getElementById("m-rule-priority").value, 10);
            const wt = parseFloat(document.getElementById("m-rule-weight").value);
            const payload = {
                id: document.getElementById("m-rule-id").value.trim(),
                name: document.getElementById("m-rule-name").value.trim(),
                feature: document.getElementById("m-rule-feature").value,
                operator,
                threshold,
                kind: document.getElementById("m-rule-kind").value,
                priority: Number.isFinite(prio) ? prio : 50,
                weight: Number.isFinite(wt) ? wt : 1.0,
                tolerance: tol,
                enabled: existingRule ? Boolean(existingRule.enabled) : true,
                description: (document.getElementById("m-rule-desc")?.value || "").trim()
            };
            try {
                await apiFetch("/api/rules", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload)
                });
                await apiFetch("/api/conflicts/scan", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ price_floor: 1e-12 })
                });
                appState.latestVerifyResult = null;
                closeModal();
                showToast(`${isEdit ? "Updated" : "Saved"} rule ${payload.id} and refreshed conflict scan`, "success");
                await refreshAllData();
            } catch (error) {
                showToast(error.message, "error");
            }
        }
    );
}

/* ===================================
   CONFLICT DETECTION
=================================== */

async function runConflictScan() {
    const btn = document.getElementById("run-conflict-scan-btn");
    if (btn) btn.disabled = true;
    try {
        const scan = await apiFetch("/api/conflicts/scan", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ price_floor: 1e-12 })
        });
        appState.latestVerifyResult = null;
        showToast(`Conflict scan finished: ${scan.status.toUpperCase()} (${scan.can_train ? "Generation permitted" : "Generation blocked"})`, scan.can_train ? "success" : "warning");
        await refreshAllData();
    } catch (error) {
        showToast(`Conflict scan failed: ${error.message}`, "error");
    } finally {
        if (btn) btn.disabled = false;
    }
}

async function verifyActiveRules() {
    const btn = document.getElementById("verify-rules-btn");
    if (btn) btn.disabled = true;
    try {
        const scan = await apiFetch("/api/conflicts/scan", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ price_floor: 1e-12 })
        });
        appState.latestVerifyResult = {
            verified: true,
            applied: false,
            status: scan.status,
            can_train: scan.can_train,
            hard_conflicts: scan.hard_conflicts,
            soft_tradeoffs: scan.soft_tradeoffs,
            unknown_rule_ids: scan.unknown_rule_ids,
            recommendations: scan.recommendations,
            rules: scan.rules_snapshot,
            mode: "scan"
        };
        showToast(
            `Verified rules: ${scan.status.toUpperCase()} (${scan.can_train ? "Generation permitted" : "Generation blocked"})`,
            scan.can_train ? "success" : "warning"
        );
        await refreshAllData();
    } catch (error) {
        showToast(`Rule verification failed: ${error.message}`, "error");
    } finally {
        if (btn) btn.disabled = false;
    }
}

function clearConflictPreview() {
    appState.latestVerifyResult = null;
    renderConflictPage();
}

async function verifyRecommendationFix(encodedRecJson, apply) {
    let rec = null;
    try {
        rec = JSON.parse(decodeURIComponent(encodedRecJson));
    } catch (_err) {
        showToast("Invalid recommendation payload.", "error");
        return;
    }
    const existing = appState.rules.find(r => r.id === rec.rule_id);
    if (!existing) {
        showToast(`Rule ${rec.rule_id} not found in SQLite.`, "error");
        return;
    }

    const candidate = { ...existing };
    if (rec.action === "adjust_bound" && rec.proposed_threshold !== null && rec.proposed_threshold !== undefined) {
        candidate.threshold = rec.proposed_threshold;
    } else if (rec.action === "change_to_soft") {
        candidate.kind = "soft";
    } else if (rec.action === "disable_rule") {
        candidate.enabled = false;
    }

    try {
        const resp = await apiFetch("/api/conflicts/verify", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                changed_rule: candidate,
                price_floor: 1e-12,
                apply: Boolean(apply)
            })
        });
        appState.latestVerifyResult = {
            ...resp,
            mode: apply ? "applied_fix" : "preview_fix",
            targetRuleId: rec.rule_id,
            action: rec.action
        };
        if (apply) {
            showToast(`Applied ${rec.action} to ${rec.rule_id}: ${resp.status.toUpperCase()} (${resp.can_train ? "Generation permitted" : "Still blocked"})`, resp.can_train ? "success" : "warning");
            await refreshAllData();
        } else {
            showToast(`Preview ${rec.action} on ${rec.rule_id}: ${resp.status.toUpperCase()} (${resp.can_train ? "Would permit generation" : "Still blocked"})`, resp.can_train ? "info" : "warning");
            renderConflictPage();
        }
    } catch (error) {
        showToast(`Fix verification failed: ${error.message}`, "error");
    }
}

function renderConflictPage() {
    const latest = appState.scans[0] || null;
    const verifyView = appState.latestVerifyResult || latest;
    const badge = document.getElementById("nav-conflict-badge");
    if (badge) {
        badge.textContent = latest ? latest.hard_conflicts.length : 0;
    }

    document.getElementById("conflict-status-val").textContent = verifyView ? verifyView.status.toUpperCase() : "—";
    document.getElementById("conflict-hard-count").textContent = verifyView ? (verifyView.hard_conflicts || []).length : 0;
    document.getElementById("conflict-soft-count").textContent = verifyView ? (verifyView.soft_tradeoffs || []).length : 0;
    document.getElementById("conflict-unknown-count").textContent = verifyView ? (verifyView.unknown_rule_ids || []).length : 0;
    document.getElementById("conflict-active-badge").textContent = verifyView
        ? `${verifyView.status.toUpperCase()} (${verifyView.can_train ? "Training Allowed" : "Blocked"})`
        : "No scan run";
    document.getElementById("scan-history-badge").textContent = `${appState.scans.length} scans`;

    const permBadge = document.getElementById("conflict-permission-badge");
    const verifyBox = document.getElementById("conflict-verify-summary");
    if (permBadge) {
        if (!verifyView) {
            permBadge.className = "badge badge-gray";
            permBadge.textContent = "Not verified";
        } else if (verifyView.can_train) {
            permBadge.className = "badge badge-green";
            permBadge.textContent = "Generation Permitted";
        } else {
            permBadge.className = "badge badge-red";
            permBadge.textContent = "Generation Blocked";
        }
    }
    if (verifyBox) {
        if (!verifyView) {
            verifyBox.innerHTML = `<div class="empty-state">Click "Verify Rules" or "Run Conflict Scan" to check OHLCV scalar rules. Interval propagation checks scalar bounds only (no full SMT or multi-column relational solving).</div>`;
        } else {
            const hardCount = (verifyView.hard_conflicts || []).length;
            const softCount = (verifyView.soft_tradeoffs || []).length;
            const unkList = verifyView.unknown_rule_ids || [];
            const isPreview = appState.latestVerifyResult && appState.latestVerifyResult.mode === "preview_fix";
            verifyBox.innerHTML = `
                ${isPreview ? `<div class="error-banner" style="background:rgba(37,99,235,.10);border-color:var(--primary);color:inherit;margin-bottom:12px;display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;"><span>Previewing proposed <code>${escapeHtml(verifyView.action)}</code> on <code>${escapeHtml(verifyView.targetRuleId)}</code> (not saved to SQLite yet).</span><button class="btn btn-ghost btn-sm" onclick="clearConflictPreview()">Clear Preview</button></div>` : ""}
                <div class="verify-summary-grid">
                    <div class="validation-stat">
                        <div class="validation-stat-label">Verification Result</div>
                        <div class="validation-stat-value">${escapeHtml(verifyView.status.toUpperCase())}</div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">Generation Permitted</div>
                        <div class="validation-stat-value">${verifyView.can_train ? "Yes (Allowed)" : "No (Blocked)"}</div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">Contradictions vs Unsupported</div>
                        <div class="validation-stat-value">${escapeHtml(hardCount)} hard contradiction(s) · ${escapeHtml(unkList.length)} unsupported · ${escapeHtml(softCount)} soft tradeoff(s)</div>
                    </div>
                </div>
                <div style="font-size:12px;color:var(--text-light);line-height:1.55;">
                    Supported solver scope: conservative interval propagation across scalar OHLCV bounds (<code>open</code>, <code>high</code>, <code>low</code>, <code>close</code>, <code>volume</code> with <code>ge</code>, <code>le</code>, <code>between</code>) and built-in OHLC ordering. Multi-column relational expressions and non-OHLCV features report <code>UNKNOWN</code> rather than claiming SAT.
                </div>
            `;
        }
    }

    const tbody = document.getElementById("conflict-table-body");
    const tableSource = (appState.latestVerifyResult && appState.latestVerifyResult.mode === "preview_fix" && latest)
        ? latest
        : verifyView;
    if (tbody) {
        if (!tableSource) {
            tbody.innerHTML = `<tr><td colspan="5" class="empty-state">Click "Verify Rules" or "Run Conflict Scan" to evaluate saved rules and persist results in SQLite.</td></tr>`;
        } else {
            const hardItems = tableSource.hard_conflicts || [];
            const softItems = tableSource.soft_tradeoffs || [];
            const unkIds = tableSource.unknown_rule_ids || [];
            const items = [...hardItems, ...softItems];
            if (items.length === 0 && unkIds.length === 0) {
                tbody.innerHTML = `<tr><td colspan="5" class="empty-state">No contradictions or unsupported rules detected (${escapeHtml(tableSource.status.toUpperCase())}).</td></tr>`;
            } else {
                const rowsHtml = items.map(c => {
                    const recs = (tableSource.recommendations || []).filter(r => (c.rule_ids || []).includes(r.rule_id));
                    const recHtml = recs.length
                        ? recs.map(r => {
                            const recLabel = `${r.rule_id}: ${r.action}${r.proposed_threshold !== null && r.proposed_threshold !== undefined ? ` -> ${JSON.stringify(r.proposed_threshold)}` : ""}`;
                            const actionable = ["adjust_bound", "change_to_soft", "disable_rule"].includes(r.action) && appState.rules.some(rule => rule.id === r.rule_id);
                            if (!actionable) {
                                return `<div>${escapeHtml(recLabel)}</div>`;
                            }
                            const enc = encodeURIComponent(JSON.stringify(r));
                            return `
                                <div style="margin-bottom:6px;">
                                    <div>${escapeHtml(recLabel)}</div>
                                    <div class="rule-actions" style="margin-top:4px;">
                                        <button class="btn btn-ghost btn-sm" onclick="verifyRecommendationFix('${enc}', false)">Preview Fix</button>
                                        <button class="btn btn-primary btn-sm" onclick="verifyRecommendationFix('${enc}', true)">Apply Fix</button>
                                    </div>
                                </div>
                            `;
                        }).join("")
                        : "Manual review required";
                    return `
                        <tr>
                            <td><span class="badge ${c.category === "hard_conflict" ? "badge-red" : "badge-blue"}">${c.category === "hard_conflict" ? "Hard Contradiction" : "Soft Tradeoff"}</span></td>
                            <td>${escapeHtml(c.feature)}</td>
                            <td><code>${escapeHtml((c.rule_ids || []).join(", "))}</code></td>
                            <td>${escapeHtml(c.reason)}</td>
                            <td>${recHtml}</td>
                        </tr>
                    `;
                }).join("");
                const unknownHtml = unkIds.map(id => {
                    const ruleObj = appState.rules.find(r => r.id === id);
                    const featureText = ruleObj ? ruleObj.feature : "—";
                    const opText = ruleObj ? `operator '${ruleObj.operator}' / feature '${ruleObj.feature}'` : "Unsupported feature or operator";
                    return `
                        <tr>
                            <td><span class="badge badge-gray">Unsupported (UNKNOWN)</span></td>
                            <td>${escapeHtml(featureText)}</td>
                            <td><code>${escapeHtml(id)}</code></td>
                            <td>Not a contradiction: ${escapeHtml(opText)} is outside interval solver scope.</td>
                            <td>
                                <div class="rule-actions">
                                    ${ruleObj ? `<button class="btn btn-ghost btn-sm" onclick="openEditRuleModal('${escapeHtml(id)}')">Edit Rule</button>` : ""}
                                    <button class="btn btn-ghost btn-sm btn-danger-outline" onclick="confirmDeleteRule('${escapeHtml(id)}')">Delete</button>
                                </div>
                            </td>
                        </tr>
                    `;
                }).join("");
                tbody.innerHTML = rowsHtml + unknownHtml;
            }
        }
    }

    const histBody = document.getElementById("scan-history-body");
    if (histBody) {
        if (appState.scans.length === 0) {
            histBody.innerHTML = `<tr><td colspan="7" class="empty-state">No conflict scans saved in SQLite yet.</td></tr>`;
        } else {
            histBody.innerHTML = appState.scans.map(s => `
                <tr>
                    <td><code>${escapeHtml(s.id.slice(0, 12))}</code></td>
                    <td><span class="status ${s.can_train ? "status-success" : "status-danger"}">${escapeHtml(s.status.toUpperCase())}</span></td>
                    <td>${s.can_train ? "Yes" : "No"}</td>
                    <td>${s.hard_conflicts.length}</td>
                    <td>${s.soft_tradeoffs.length}</td>
                    <td>${s.unknown_rule_ids.length}</td>
                    <td>${escapeHtml(new Date(s.created_at).toLocaleString())}</td>
                </tr>
            `).join("");
        }
    }
}

/* ===================================
   GENERATOR (PRIORITY 3 LIVE EXECUTION)
=================================== */

async function startGenerationJob() {
    const datasetSelect = document.getElementById("gen-dataset");
    const datasetId = datasetSelect ? datasetSelect.value : "";
    if (!datasetId) {
        showToast("Select or upload a validated OHLCV dataset first.", "error");
        return;
    }

    const seqLength = parseInt(document.getElementById("seq-length")?.value, 10);
    const epochs = parseInt(document.getElementById("gen-epochs")?.value, 10);
    const hiddenDim = parseInt(document.getElementById("gen-hidden-dim")?.value, 10);
    const batchSize = parseInt(document.getElementById("gen-batch-size")?.value, 10);
    const seed = parseInt(document.getElementById("gen-seed")?.value, 10);
    const rawWeights = (document.getElementById("gen-logic-weights")?.value || "").trim();
    const logicalWeights = rawWeights
        ? rawWeights.split(",").map(v => parseFloat(v.trim())).filter(n => Number.isFinite(n))
        : [];
    const strictEnforcement = Boolean(document.getElementById("gen-strict-enforcement")?.checked);

    if (!Number.isFinite(seqLength) || seqLength < 1 || !Number.isFinite(epochs) || epochs < 1 || !Number.isFinite(hiddenDim) || hiddenDim < 1) {
        showToast("Sequence length, epochs, and hidden dimension must be positive integers.", "error");
        return;
    }

    const btn = document.getElementById("generate-btn");
    if (btn) btn.disabled = true;
    try {
        const job = await apiFetch("/api/jobs", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                dataset_id: datasetId,
                sequence_length: seqLength,
                epochs,
                hidden_dim: hiddenDim,
                batch_size: Number.isFinite(batchSize) ? batchSize : 128,
                seed: Number.isFinite(seed) ? seed : 42,
                recovery_input_skip: false,
                logical_loss_weights: logicalWeights,
                strict_rule_enforcement: strictEnforcement,
                device: "cpu"
            })
        });
        appState.selectedJobId = job.id;
        appState.selectedJobDetail = job;
        appState.previewState = {
            jobId: job.id,
            artifact: "repaired",
            offset: 0,
            limit: 25,
            sequenceId: null,
            data: null,
            loading: false,
            error: null
        };
        showToast(`Queued generation job ${job.id}`, "success");
        await refreshAllData();
        startJobPolling(job.id);
    } catch (error) {
        showToast(`Generation blocked: ${error.message}`, "error");
    } finally {
        if (btn) btn.disabled = false;
    }
}

async function cancelGenerationJob(jobId) {
    try {
        const resp = await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
            method: "POST"
        });
        showToast(resp.message || `Cancellation requested for ${jobId}`, "warning");
        await inspectGenerationJob(jobId);
        await refreshAllData();
    } catch (error) {
        showToast(`Could not cancel job ${jobId}: ${error.message}`, "error");
    }
}

function stopJobPolling() {
    if (appState.jobPollTimer) {
        clearInterval(appState.jobPollTimer);
        appState.jobPollTimer = null;
    }
}

function startJobPolling(jobId) {
    stopJobPolling();
    appState.jobPollTimer = setInterval(async () => {
        try {
            const detail = await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}`);
            appState.selectedJobId = detail.id;
            appState.selectedJobDetail = detail;
            renderSelectedJobDetail();
            if (detail.status === "completed" || detail.status === "failed" || detail.status === "cancelled") {
                stopJobPolling();
                await refreshAllData();
                if (detail.status === "completed") {
                    showToast(`Job ${detail.id} completed.`, "success");
                    await loadGeneratedPreview(detail.id, { resetOffset: true });
                    await loadJobEvaluation(detail.id);
                } else {
                    showToast(`Job ${detail.id} ${detail.status}: ${detail.error_message || ""}`, "warning");
                }
            }
        } catch (_err) {
            stopJobPolling();
        }
    }, 1000);
}

async function inspectGenerationJob(jobId) {
    try {
        const detail = await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}`);
        appState.selectedJobId = detail.id;
        appState.selectedJobDetail = detail;
        renderSelectedJobDetail();
        if (detail.status === "queued" || detail.status === "running") {
            startJobPolling(detail.id);
        } else if (detail.status === "completed" && detail.result) {
            await loadGeneratedPreview(detail.id, { resetOffset: true });
            await loadJobEvaluation(detail.id);
        }
    } catch (error) {
        showToast(`Could not load job ${jobId}: ${error.message}`, "error");
    }
}

async function loadGeneratedPreview(jobId, opts = {}) {
    const detail = appState.selectedJobDetail;
    const avail = detail && detail.id === jobId && Array.isArray(detail.available_artifacts)
        ? detail.available_artifacts
        : [];
    const previewable = ["repaired", "baseline", "acl_repaired", "acl"].filter(k => avail.includes(k));
    if (previewable.length === 0) {
        appState.previewState = {
            jobId,
            artifact: "repaired",
            offset: 0,
            limit: 25,
            sequenceId: null,
            data: null,
            loading: false,
            error: null
        };
        renderGeneratedPreviewPanel();
        return;
    }

    const ps = appState.previewState;
    const sameJob = ps.jobId === jobId;
    let artifact = opts.artifact || (sameJob ? ps.artifact : previewable[0]);
    if (!previewable.includes(artifact)) {
        artifact = previewable[0];
    }
    const offset = opts.resetOffset ? 0 : (opts.offset !== undefined ? Math.max(0, opts.offset) : (sameJob ? ps.offset : 0));
    const limit = ps.limit || 25;
    const sequenceId = opts.sequenceId !== undefined
        ? opts.sequenceId
        : (opts.resetOffset ? null : (sameJob ? ps.sequenceId : null));

    appState.previewState = {
        ...ps,
        jobId,
        artifact,
        offset,
        limit,
        sequenceId,
        loading: true,
        error: null
    };
    renderGeneratedPreviewPanel();

    try {
        const params = new URLSearchParams({
            artifact,
            offset: String(offset),
            limit: String(limit)
        });
        if (sequenceId !== null && sequenceId !== undefined && sequenceId !== "") {
            params.set("sequence_id", String(sequenceId));
        }
        const payload = await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/preview?${params.toString()}`);
        appState.previewState = {
            jobId,
            artifact: payload.artifact,
            offset: payload.offset,
            limit: payload.limit,
            sequenceId: payload.selected_sequence_id,
            data: payload,
            loading: false,
            error: null
        };
    } catch (error) {
        appState.previewState = {
            ...appState.previewState,
            loading: false,
            error: error.message
        };
    }
    renderGeneratedPreviewPanel();
}

function getPreviewArtifactDescription(artifactKey) {
    const map = {
        baseline: "Baseline TimeGAN (Raw before OHLCV repair)",
        repaired: "Baseline TimeGAN + Deterministic OHLCV Repair",
        acl: "ACL-TSG Candidate (Raw before OHLCV repair)",
        acl_repaired: "ACL-TSG Candidate + Deterministic OHLCV Repair"
    };
    return map[artifactKey] || artifactKey;
}

function renderGeneratedPreviewPanel() {
    const host = document.getElementById("generated-preview-container");
    if (!host) return;
    const ps = appState.previewState;
    const detail = appState.selectedJobDetail;
    if (!detail || !detail.result || detail.id !== ps.jobId) {
        host.innerHTML = "";
        return;
    }

    if (ps.loading && !ps.data) {
        host.innerHTML = `<div class="validation-stat" style="margin-top:14px;"><div class="validation-stat-label">Generated Data Preview</div><div style="font-size:13px;">Loading bounded preview rows...</div></div>`;
        return;
    }
    if (ps.error) {
        host.innerHTML = `<div class="error-banner" style="margin-top:14px;">Preview unavailable: ${escapeHtml(ps.error)}</div>`;
        return;
    }
    const data = ps.data;
    if (!data) {
        host.innerHTML = "";
        return;
    }

    const total = Number(data.total_rows) || 0;
    const startRow = total === 0 ? 0 : data.offset + 1;
    const endRow = Math.min(total, data.offset + (data.rows || []).length);
    const hasPrev = data.offset > 0;
    const hasNext = data.offset + data.limit < total;
    const seqIds = Array.isArray(data.sequence_ids) ? data.sequence_ids : [];
    const previewLabels = {
        repaired: "Repaired CSV (OHLCV Projected)",
        baseline: "Baseline CSV (Raw)",
        acl_repaired: "ACL Repaired CSV (OHLCV Projected)",
        acl: "ACL Raw CSV"
    };

    host.innerHTML = `
        <div class="card mt-16" style="border-radius:14px;">
            <div class="card-header" style="padding:14px 16px;">
                <div>
                    <h4 class="card-title" style="font-size:15px;">Generated Data Preview &amp; OHLCV Sequence Chart</h4>
                    <div style="font-size:12px;color:var(--text-light);margin-top:2px;">${escapeHtml(getPreviewArtifactDescription(data.artifact))}</div>
                </div>
                <span class="badge badge-blue">Rows ${escapeHtml(startRow)}–${escapeHtml(endRow)} of ${escapeHtml(total)}</span>
            </div>
            <div style="padding:14px 16px;">
                <div class="preview-controls">
                    <div class="preview-control-group">
                        <label class="form-label" style="margin:0;font-size:12px;" for="preview-artifact-select">Output:</label>
                        <select class="form-select" id="preview-artifact-select" style="padding:7px 10px;font-size:12px;" onchange="loadGeneratedPreview('${escapeHtml(data.job_id)}', { artifact: this.value, resetOffset: true })">
                            ${(data.available_preview_artifacts || []).map(k => `<option value="${escapeHtml(k)}" ${k === data.artifact ? "selected" : ""}>${escapeHtml(previewLabels[k] || k)}</option>`).join("")}
                        </select>
                        ${seqIds.length > 0 ? `
                            <label class="form-label" style="margin:0;font-size:12px;" for="preview-seq-select">Sequence:</label>
                            <select class="form-select" id="preview-seq-select" style="padding:7px 10px;font-size:12px;" onchange="loadGeneratedPreview('${escapeHtml(data.job_id)}', { sequenceId: parseInt(this.value, 10) })">
                                ${seqIds.map(sid => `<option value="${escapeHtml(sid)}" ${sid === data.selected_sequence_id ? "selected" : ""}>Seq #${escapeHtml(sid)}</option>`).join("")}
                            </select>
                        ` : ""}
                    </div>
                    <div class="preview-control-group">
                        <button class="btn btn-ghost btn-sm" ${hasPrev ? "" : "disabled"} onclick="loadGeneratedPreview('${escapeHtml(data.job_id)}', { offset: ${Math.max(0, data.offset - data.limit)} })">Prev</button>
                        <span style="font-size:12px;color:var(--text-light);">Page ${escapeHtml(Math.floor(data.offset / data.limit) + 1)} / ${escapeHtml(Math.max(1, Math.ceil(total / data.limit)))}</span>
                        <button class="btn btn-ghost btn-sm" ${hasNext ? "" : "disabled"} onclick="loadGeneratedPreview('${escapeHtml(data.job_id)}', { offset: ${data.offset + data.limit} })">Next</button>
                    </div>
                </div>

                ${Array.isArray(data.chart_series) && data.chart_series.length > 0 ? `
                    <div class="chart-canvas-wrap" style="height:230px;max-height:230px;flex:0 0 230px;margin-bottom:14px;">
                        <canvas id="genPreviewOhlcvChart"></canvas>
                    </div>
                ` : ""}

                <div class="table-wrap" style="max-height:290px;">
                    <table class="data-table" id="gen-preview-table">
                        <thead>
                            <tr>${(data.columns || []).map(col => `<th>${escapeHtml(col)}</th>`).join("")}</tr>
                        </thead>
                        <tbody>
                            ${(data.rows || []).length === 0
                                ? `<tr><td colspan="${Math.max(1, (data.columns || []).length)}" class="empty-state">No rows in this page.</td></tr>`
                                : data.rows.map(row => `
                                    <tr>${(data.columns || []).map(col => {
                                        const val = row[col];
                                        const formatted = typeof val === "number" && !Number.isInteger(val)
                                            ? val.toFixed(4)
                                            : val;
                                        return `<td>${formatted === null || formatted === undefined ? "—" : escapeHtml(formatted)}</td>`;
                                    }).join("")}</tr>
                                `).join("")}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    `;

    if (Array.isArray(data.chart_series) && data.chart_series.length > 0) {
        const series = data.chart_series;
        upsertChart("genPreviewOhlcv", "genPreviewOhlcvChart", {
            type: "line",
            data: {
                labels: series.map(pt => `t${pt.time_step ?? ""}`),
                datasets: [
                    { label: "Open", data: series.map(pt => pt.open), borderColor: "#2563eb", tension: 0.2 },
                    { label: "High", data: series.map(pt => pt.high), borderColor: "#10b981", tension: 0.2 },
                    { label: "Low", data: series.map(pt => pt.low), borderColor: "#f59e0b", tension: 0.2 },
                    { label: "Close", data: series.map(pt => pt.close), borderColor: "#8b5cf6", tension: 0.2 }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } }
            }
        });
    }
}

function renderSelectedJobDetail() {
    const badge = document.getElementById("gen-status-badge");
    const container = document.getElementById("job-detail-body");
    if (!container) return;

    const job = appState.selectedJobDetail;
    if (!job) {
        if (badge) badge.innerHTML = `<span class="status-dot"></span>No job selected`;
        container.innerHTML = `<div class="empty-state">Select a dataset and click "Start Generation Job", or click Inspect on a saved job below.</div>`;
        return;
    }

    if (badge) {
        const dotColor = job.status === "completed"
            ? "var(--success)"
            : job.status === "failed"
                ? "var(--danger)"
                : job.status === "cancelled"
                    ? "var(--warning)"
                    : "var(--primary)";
        badge.innerHTML = `<span class="status-dot" style="background:${dotColor}"></span>${escapeHtml(job.status.toUpperCase())} · ${escapeHtml(job.progress_message)}`;
    }

    const cfg = job.config || {};
    const res = job.result || null;
    const report = job.report || (res ? res.summary : null) || null;
    const avail = Array.isArray(job.available_artifacts) ? job.available_artifacts : [];
    const artifactLabels = {
        baseline: "Download Baseline CSV",
        repaired: "Download Repaired CSV",
        acl: "Download ACL Raw CSV",
        acl_repaired: "Download ACL Repaired CSV",
        report: "Comparison Report JSON",
        config: "Configuration JSON",
        scaler: "Scaler JSON",
        logical_loss_selection: "Logical-Loss Selection JSON",
        logical_loss_history: "Logical-Loss History JSON",
        evaluation: "Stage C Evaluation JSON"
    };

    const isActive = job.status === "queued" || job.status === "running";
    const softInfo = report && report.configured_soft_rules ? report.configured_soft_rules : null;
    const logicalInfo = report && report.logical_training ? report.logical_training : null;
    const breakdown = report && report.constraint_breakdown ? report.constraint_breakdown : null;
    const builtinInfo = breakdown && breakdown.builtin_ohlcv ? breakdown.builtin_ohlcv : null;
    const userHardInfo = breakdown && breakdown.user_hard_rules ? breakdown.user_hard_rules : null;
    const userSoftInfo = breakdown && breakdown.user_soft_rules ? breakdown.user_soft_rules : null;
    const unsupportedRules = breakdown && Array.isArray(breakdown.unsupported_rules) ? breakdown.unsupported_rules : [];
    const breakdownWarnings = breakdown && Array.isArray(breakdown.warnings) ? breakdown.warnings : [];

    container.innerHTML = `
        <div class="job-summary-grid">
            <div class="validation-stat">
                <div class="validation-stat-label">Job ID / Dataset</div>
                <div class="validation-stat-value"><code>${escapeHtml(job.id)}</code><br/><span style="font-weight:400;font-size:12px;">${escapeHtml(cfg.dataset_filename || job.dataset_id)}</span></div>
            </div>
            <div class="validation-stat">
                <div class="validation-stat-label">Configuration</div>
                <div class="validation-stat-value" style="font-size:12px;font-weight:500;">epochs=${escapeHtml(cfg.epochs)} · seq=${escapeHtml(cfg.sequence_length)} · hidden=${escapeHtml(cfg.hidden_dim)}<br/>skip=${escapeHtml(cfg.recovery_input_skip)} · strict=${escapeHtml(Boolean(cfg.strict_rule_enforcement))} · device=${escapeHtml(cfg.device || "cpu")}</div>
            </div>
            <div class="validation-stat">
                <div class="validation-stat-label">Status &amp; Stage</div>
                <div class="validation-stat-value">${escapeHtml(job.status)} (${escapeHtml(job.progress_pct)}%)<br/><span style="font-weight:400;font-size:12px;">${escapeHtml(job.progress_message)}</span></div>
            </div>
            <div class="validation-stat">
                <div class="validation-stat-label">Runtime (CPU)</div>
                <div class="validation-stat-value">${res ? `${Number(res.training_seconds).toFixed(2)}s train / ${Number(res.execution_seconds).toFixed(2)}s total` : "Not available"}</div>
            </div>
        </div>

        ${isActive ? `
            <div class="validation-stat" style="margin-bottom:12px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;">
                <div style="font-size:12px;color:var(--text-light);line-height:1.5;">
                    <strong>Cooperative Cancellation:</strong> Queued jobs cancel immediately. Running CPU jobs stop at the next safe epoch/stage checkpoint without marking results completed.
                </div>
                <button class="btn btn-danger btn-sm" id="cancel-job-btn" ${job.cancellation_requested ? "disabled" : ""} onclick="cancelGenerationJob('${escapeHtml(job.id)}')">
                    ${job.cancellation_requested ? "Cancelling at checkpoint..." : "Cancel Job"}
                </button>
            </div>
        ` : ""}

        ${job.error_message ? `<div class="error-banner">${escapeHtml(job.error_message)}</div>` : ""}

        ${breakdownWarnings.length > 0 ? `<div class="error-banner" style="background:rgba(245,158,11,0.12);border-color:rgba(245,158,11,0.45);color:inherit;"><strong>Constraint Enforcement Notice:</strong> ${breakdownWarnings.map(w => escapeHtml(w)).join(" ")}</div>` : ""}

        ${res ? `
            <div class="job-summary-grid">
                <div class="validation-stat">
                    <div class="validation-stat-label">Generated Sequences / Timepoints</div>
                    <div class="validation-stat-value">${escapeHtml(res.generated_sequences)} × ${escapeHtml(res.sequence_length)} = ${escapeHtml(res.generated_timepoints)}</div>
                </div>
                <div class="validation-stat">
                    <div class="validation-stat-label">${userHardInfo && userHardInfo.checked_count > 0 ? "Checked Hard Violations (Base → Repaired)" : "Built-in OHLCV Violations (Base → Repaired)"}</div>
                    <div class="validation-stat-value">${escapeHtml(res.baseline_violations)} → ${escapeHtml(res.repaired_violations)}</div>
                </div>
                <div class="validation-stat">
                    <div class="validation-stat-label">Repair Impact</div>
                    <div class="validation-stat-value">${escapeHtml(res.changed_rows)} rows / ${escapeHtml(res.changed_values)} values</div>
                </div>
                <div class="validation-stat">
                    <div class="validation-stat-label">Logical Training</div>
                    <div class="validation-stat-value">${logicalInfo && logicalInfo.enabled ? `Selected weight=${escapeHtml(logicalInfo.selected_weight)}` : "Disabled (baseline + repair)"}</div>
                </div>
            </div>

            ${breakdown ? `
                <div class="job-summary-grid">
                    <div class="validation-stat">
                        <div class="validation-stat-label">Built-in OHLCV (Enforced)</div>
                        <div class="validation-stat-value">${escapeHtml(builtinInfo?.before_repair_violations ?? 0)} → ${escapeHtml(builtinInfo?.after_repair_violations ?? 0)}<br/><span style="font-weight:400;font-size:12px;">OHLCV projection repair</span></div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">User Hard Rules (Checked Only)</div>
                        <div class="validation-stat-value">${escapeHtml(userHardInfo?.before_repair_violations ?? 0)} → ${escapeHtml(userHardInfo?.after_repair_violations ?? 0)}<br/><span style="font-weight:400;font-size:12px;">${escapeHtml(userHardInfo?.checked_count ?? 0)} rule(s) · not enforced</span></div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">User Soft Rules</div>
                        <div class="validation-stat-value">${escapeHtml(userSoftInfo?.before_repair_violations ?? 0)} → ${escapeHtml(userSoftInfo?.after_repair_violations ?? 0)}<br/><span style="font-weight:400;font-size:12px;">${escapeHtml(userSoftInfo?.checked_count ?? 0)} rule(s)${userSoftInfo?.used_in_logical_training ? " · logical loss" : ""}</span></div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">Unsupported Rules</div>
                        <div class="validation-stat-value">${escapeHtml(unsupportedRules.length)}</div>
                    </div>
                </div>
            ` : ""}

            <div class="validation-stat" style="margin-bottom:12px;">
                <div class="validation-stat-label">Stage C Research Evaluation Summary</div>
                ${(() => {
                    const ev = appState.evaluationData && appState.selectedEvalJobId === job.id ? appState.evaluationData : null;
                    const primaryKey = ev && ev.candidates && ev.candidates.acl_repaired ? "acl_repaired" : "baseline_repaired";
                    const pSum = ev && ev.candidate_summaries ? ev.candidate_summaries[primaryKey] : null;
                    if (!pSum) {
                        return `<div style="font-size:13px;line-height:1.6;">Evaluation metrics load automatically on Inspect/Completion. <button class="btn btn-ghost btn-sm" onclick="loadJobEvaluation('${escapeHtml(job.id)}'); navigateTo('analytics');">Open Analytics</button></div>`;
                    }
                    return `
                        <div style="font-size:13px;line-height:1.6;">
                            Candidate: <strong>${escapeHtml(primaryKey)}</strong> ·
                            Return Mean W1: <strong>${formatNum(pSum.return_mean_w1, 5)}</strong> ·
                            Close Level W1: <strong>${formatNum(pSum.close_level_w1, 2)}</strong> ·
                            TSTR Close RMSE: <strong>${formatNum(pSum.tstr_close_rmse, 5)}</strong> ·
                            Close ACF(1): <strong>${formatNum(pSum.sequence_acf1_mean, 4)}</strong> ·
                            Effective Rank: <strong>${formatNum(pSum.effective_covariance_rank, 2)}</strong> ·
                            Near-Dup @0.01: <strong>${escapeHtml(formatPercent(pSum.near_duplicate_rate_001))}</strong> ·
                            Mode Collapse Risk: <strong>${escapeHtml(pSum.mode_collapse_risk || "Unavailable")}</strong> (${escapeHtml(pSum.collapse_type || "Unavailable")})
                            ${softInfo ? `<br/>Soft rules checked: <strong>${escapeHtml(Object.keys(softInfo.baseline_evaluations || {}).length)}</strong> (conflict status: <code>${escapeHtml(softInfo.conflict_status)}</code>)` : ""}
                            <div class="mt-16" style="margin-top:8px;"><button class="btn btn-primary btn-sm" onclick="loadJobEvaluation('${escapeHtml(job.id)}'); navigateTo('analytics');">View Stage C Visual Analytics &amp; Comparison</button></div>
                        </div>
                    `;
                })()}
            </div>

            ${avail.length > 0 ? `
                <div>
                    <div class="validation-stat-label">Generated Artifacts</div>
                    <div class="artifact-links">
                        ${avail.map(key => `<a class="btn btn-ghost btn-sm" href="${escapeHtml(API_BASE)}/api/jobs/${encodeURIComponent(job.id)}/artifacts/${encodeURIComponent(key)}" download>${escapeHtml(artifactLabels[key] || key)}</a>`).join("")}
                    </div>
                </div>
            ` : ""}

            <div id="generated-preview-container"></div>
        ` : ""}

        ${job.log_text ? `<div class="job-log-box">${escapeHtml(job.log_text)}</div>` : ""}
    `;
    if (res && appState.previewState.jobId === job.id && appState.previewState.data) {
        renderGeneratedPreviewPanel();
    }
}

function renderGeneratorPage() {
    const dsSelect = document.getElementById("gen-dataset");
    if (dsSelect) {
        if (appState.datasets.length === 0) {
            dsSelect.innerHTML = `<option value="">No datasets in SQLite yet</option>`;
        } else {
            const preferredId = appState.selectedDataset ? appState.selectedDataset.id : appState.datasets[0].id;
            dsSelect.innerHTML = appState.datasets.map(d => {
                const readyLabel = d.validation && d.validation.generation_ready === false ? "Blocked" : "Ready";
                return `<option value="${escapeHtml(d.id)}" ${d.id === preferredId ? "selected" : ""}>${escapeHtml(d.filename)} (${d.row_count} rows · ${readyLabel})</option>`;
            }).join("");
        }
    }

    const enabled = appState.rules.filter(r => r.enabled);
    const activeCount = document.getElementById("active-rules-count");
    const activeList = document.getElementById("active-rules-list");
    if (activeCount) activeCount.textContent = `${enabled.length} enabled`;
    if (activeList) {
        if (enabled.length === 0) {
            activeList.innerHTML = `<div class="empty-state">No enabled custom rules (built-in OHLCV constraints still active).</div>`;
        } else {
            activeList.innerHTML = enabled.map(r => `
                <div class="active-rule">
                    <span>${escapeHtml(r.name)} (<code>${escapeHtml(r.feature)} ${escapeHtml(r.operator)}</code>)</span>
                    <span class="status ${r.kind === "hard" ? "status-warning" : "status-success"}">${r.kind === "hard" ? "hard (check-only)" : escapeHtml(r.kind)}</span>
                </div>
            `).join("");
        }
    }

    const jobsBadge = document.getElementById("jobs-count-badge");
    if (jobsBadge) jobsBadge.textContent = `${appState.jobs.length} jobs`;

    const jobsBody = document.getElementById("jobs-table-body");
    if (jobsBody) {
        if (appState.jobs.length === 0) {
            jobsBody.innerHTML = `<tr><td colspan="6" class="empty-state">No generation jobs recorded in SQLite yet.</td></tr>`;
        } else {
            jobsBody.innerHTML = appState.jobs.map(j => {
                const statusClass = j.status === "completed"
                    ? "status-success"
                    : j.status === "failed"
                        ? "status-danger"
                        : j.status === "cancelled"
                            ? "status-warning"
                            : "status-info";
                const canCancel = j.status === "queued" || j.status === "running";
                return `
                    <tr>
                        <td><code>${escapeHtml(j.id)}</code></td>
                        <td><code>${escapeHtml(j.dataset_id.slice(0, 12))}</code></td>
                        <td><span class="status ${statusClass}">${escapeHtml(j.status)}</span></td>
                        <td>${escapeHtml(j.progress_pct)}% (${escapeHtml(j.progress_message)})</td>
                        <td>${escapeHtml(new Date(j.created_at).toLocaleString())}</td>
                        <td>
                            <div class="rule-actions">
                                <button class="btn btn-ghost btn-sm" onclick="inspectGenerationJob('${escapeHtml(j.id)}')">Inspect</button>
                                ${canCancel ? `<button class="btn btn-danger btn-sm" ${j.cancellation_requested ? "disabled" : ""} onclick="cancelGenerationJob('${escapeHtml(j.id)}')">${j.cancellation_requested ? "Cancelling" : "Cancel"}</button>` : ""}
                            </div>
                        </td>
                    </tr>
                `;
            }).join("");
        }
    }

    renderSelectedJobDetail();
}

/* ===================================
   ANALYTICS & EXPERIMENTS (STAGE C EVALUATION + READ-ONLY RESEARCH)
=================================== */

function formatNum(value, digits = 4) {
    if (value === null || value === undefined || typeof value === "boolean") return "Unavailable";
    const num = Number(value);
    if (!Number.isFinite(num)) return "Unavailable";
    return num.toFixed(digits);
}

function formatPercent(value, digits = 1) {
    if (value === null || value === undefined || typeof value === "boolean") return "Unavailable";
    const num = Number(value);
    if (!Number.isFinite(num)) return "Unavailable";
    return `${(num * 100).toFixed(digits)}%`;
}

const EVAL_SERIES_META = {
    real_test: { label: "Real Test", color: "#0f172a", darkColor: "#e2e8f0", borderDash: [] },
    real_training: { label: "Real Train", color: "#64748b", darkColor: "#94a3b8", borderDash: [4, 4] },
    baseline_repaired: { label: "Baseline Repaired", color: "#2563eb", darkColor: "#60a5fa", borderDash: [] },
    acl_repaired: { label: "ACL-TSG Repaired", color: "#10b981", darkColor: "#34d399", borderDash: [] },
    baseline_raw: { label: "Baseline Raw", color: "#f59e0b", darkColor: "#fbbf24", borderDash: [5, 3] },
    acl_raw: { label: "ACL-TSG Raw", color: "#8b5cf6", darkColor: "#a78bfa", borderDash: [5, 3] }
};

function getSeriesColor(key) {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    const meta = EVAL_SERIES_META[key] || { color: "#2563eb", darkColor: "#60a5fa" };
    return dark ? (meta.darkColor || meta.color) : meta.color;
}

function getSeriesLabel(key) {
    return (EVAL_SERIES_META[key] && EVAL_SERIES_META[key].label) || key;
}

async function loadJobEvaluation(jobId) {
    if (!jobId) return;
    appState.selectedEvalJobId = jobId;
    appState.evaluationLoading = true;
    appState.evaluationError = null;
    renderAnalyticsPage();
    try {
        const payload = await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/evaluation`);
        appState.evaluationData = payload;
        appState.evaluationError = null;
    } catch (error) {
        appState.evaluationData = null;
        appState.evaluationError = error.message;
    } finally {
        appState.evaluationLoading = false;
    }
    renderSelectedJobDetail();
    renderAnalyticsPage();
}

function onAnalyticsJobSelectChange(jobId) {
    if (jobId) loadJobEvaluation(jobId);
}

function loadSelectedAnalyticsEvaluation() {
    const sel = document.getElementById("analytics-job-select");
    if (sel && sel.value) loadJobEvaluation(sel.value);
}

function renderCorrelationHeatmaps(evalData) {
    const grid = document.getElementById("eval-corr-grid");
    const maeBadge = document.getElementById("eval-corr-mae-badge");
    if (!grid) return;

    const corrReturns = evalData && evalData.cross_feature_correlation ? evalData.cross_feature_correlation.returns : null;
    if (!corrReturns || !corrReturns.matrices) {
        grid.innerHTML = `<div class="empty-state">Cross-feature correlation matrices unavailable for this run.</div>`;
        return;
    }
    const feats = corrReturns.feature_names || [];
    const shortFeat = f => f.replace("_log_return", "").replace("_log_change", "_vol").slice(0, 6);
    const orderedKeys = ["real_test", "baseline_repaired", "acl_repaired", "baseline_raw"]
        .filter(k => corrReturns.matrices[k]);

    const diffs = corrReturns.differences_vs_real_test || {};
    if (maeBadge) {
        const primaryKey = corrReturns.matrices.acl_repaired ? "acl_repaired" : "baseline_repaired";
        const diffObj = diffs[primaryKey];
        maeBadge.textContent = diffObj && diffObj.status === "ok"
            ? `${getSeriesLabel(primaryKey)} MAE vs Real: ${formatNum(diffObj.mean_abs_off_diagonal_difference, 4)}`
            : "Real Test reference";
    }

    const cellStyle = val => {
        if (val === null || val === undefined || !Number.isFinite(Number(val))) {
            return `background:var(--surface);color:var(--text-light);`;
        }
        const n = Math.max(-1, Math.min(1, Number(val)));
        const alpha = (0.12 + 0.55 * Math.abs(n)).toFixed(2);
        return n >= 0
            ? `background:rgba(37,99,235,${alpha});`
            : `background:rgba(239,68,68,${alpha});`;
    };

    grid.innerHTML = orderedKeys.map(key => {
        const block = corrReturns.matrices[key];
        const diffInfo = diffs[key];
        if (!block || !Array.isArray(block.matrix)) {
            return `
                <div class="corr-matrix-card">
                    <div class="corr-matrix-title">${escapeHtml(getSeriesLabel(key))}</div>
                    <div class="empty-state" style="padding:12px;">${escapeHtml(block?.reason || "Unavailable")}</div>
                </div>
            `;
        }
        return `
            <div class="corr-matrix-card">
                <div class="corr-matrix-title">
                    <span>${escapeHtml(getSeriesLabel(key))}</span>
                    ${diffInfo && diffInfo.mean_abs_off_diagonal_difference !== undefined
                        ? `<span class="badge badge-blue">MAE ${escapeHtml(formatNum(diffInfo.mean_abs_off_diagonal_difference, 3))}</span>`
                        : `<span class="badge badge-gray">Reference</span>`}
                </div>
                <table class="corr-matrix-table">
                    <thead>
                        <tr><th></th>${feats.map(f => `<th title="${escapeHtml(f)}">${escapeHtml(shortFeat(f))}</th>`).join("")}</tr>
                    </thead>
                    <tbody>
                        ${block.matrix.map((row, ri) => `
                            <tr>
                                <th title="${escapeHtml(feats[ri] || "")}">${escapeHtml(shortFeat(feats[ri] || ""))}</th>
                                ${row.map(val => `<td style="${cellStyle(val)}" title="${escapeHtml(val === null ? "N/A" : Number(val).toFixed(4))}">${val === null ? "—" : Number(val).toFixed(2)}</td>`).join("")}
                            </tr>
                        `).join("")}
                    </tbody>
                </table>
            </div>
        `;
    }).join("");
}

function renderWithinRunComparison(evalData) {
    const body = document.getElementById("analytics-bva-body");
    const badge = document.getElementById("analytics-bva-badge");
    if (!body || !badge) return;

    const bva = evalData && evalData.baseline_vs_acl_comparison ? evalData.baseline_vs_acl_comparison : null;
    if (!bva || !bva.available || !bva.repaired_comparison) {
        badge.className = "badge badge-gray";
        badge.textContent = "Baseline-Only Run";
        body.innerHTML = `
            <div style="font-size:13px;color:var(--text-light);line-height:1.55;">
                This job trained the Baseline TimeGAN + OHLCV Repair pipeline only (<code>logical_loss_weights=[]</code>).
                To compare Baseline TimeGAN against ACL-TSG within the same run, choose <strong>Compare [0.0, 0.1] on Validation Split</strong> in the Generator, or compare any two saved runs in the Cross-Job Comparison section below.
            </div>
        `;
        return;
    }

    const rep = bva.repaired_comparison;
    const counts = rep.summary_counts || {};
    const rows = Array.isArray(rep.rows) ? rep.rows : [];
    const aclCand = evalData.reproducibility?.generation_config?.selected_logical_loss_weight;
    badge.className = "badge badge-blue";
    badge.textContent = `Baseline Repaired vs ACL Repaired (w=${aclCand ?? "auto"})`;

    body.innerHTML = `
        <div class="verify-summary-grid">
            <div class="validation-stat"><div class="validation-stat-label">ACL Improved Metrics</div><div class="validation-stat-value">${escapeHtml(counts.improved ?? 0)}</div></div>
            <div class="validation-stat"><div class="validation-stat-label">ACL Worsened Metrics</div><div class="validation-stat-value">${escapeHtml(counts.worsened ?? 0)}</div></div>
            <div class="validation-stat"><div class="validation-stat-label">Unchanged Metrics</div><div class="validation-stat-value">${escapeHtml(counts.unchanged ?? 0)}</div></div>
            <div class="validation-stat"><div class="validation-stat-label">Unavailable Metrics</div><div class="validation-stat-value">${escapeHtml(counts.unavailable ?? 0)}</div></div>
        </div>
        <div class="table-wrap">
            <table class="data-table">
                <thead><tr><th>Metric</th><th>Baseline Repaired</th><th>ACL-TSG Repaired</th><th>Delta (ACL − Base)</th><th>Outcome</th></tr></thead>
                <tbody>
                    ${rows.map(r => `
                        <tr>
                            <td>${escapeHtml(r.label)}</td>
                            <td>${escapeHtml(formatNum(r.baseline, 5))}</td>
                            <td>${escapeHtml(formatNum(r.candidate, 5))}</td>
                            <td>${r.delta === null || r.delta === undefined ? "—" : `${r.delta > 0 ? "+" : ""}${Number(r.delta).toFixed(5)}`}</td>
                            <td><span class="outcome-pill outcome-${escapeHtml(r.outcome)}">${escapeHtml(r.outcome)}</span></td>
                        </tr>
                    `).join("")}
                </tbody>
            </table>
        </div>
    `;
}

function renderEvaluationChartsOnly() {
    const ev = appState.evaluationData;
    if (!ev) return;

    // 1. Histogram Distribution Chart
    const distFeature = document.getElementById("eval-dist-feature")?.value || "close_log_return";
    const hists = ev.marginal_fidelity?.distribution_histograms || {};
    const featHist = (hists.returns && hists.returns[distFeature]) || (hists.levels && hists.levels[distFeature]) || null;
    if (featHist && featHist.status === "ok") {
        const labels = featHist.bin_centers.map(v => Math.abs(v) >= 100 ? Number(v).toFixed(1) : Number(v).toFixed(4));
        const seriesOrder = ["real_test", "baseline_repaired", "acl_repaired", "baseline_raw"].filter(k => featHist.series[k]);
        upsertChart("evalDist", "evalDistChart", {
            type: "line",
            data: {
                labels,
                datasets: seriesOrder.map(k => ({
                    label: getSeriesLabel(k),
                    data: featHist.series[k],
                    borderColor: getSeriesColor(k),
                    backgroundColor: "transparent",
                    borderDash: EVAL_SERIES_META[k]?.borderDash || [],
                    borderWidth: k === "real_test" ? 2.5 : 2,
                    tension: 0.25,
                    pointRadius: 2
                }))
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } },
                scales: { y: { title: { display: true, text: "Relative Frequency" }, min: 0 } }
            }
        });
    }

    // 2. Autocorrelation Lag Curve
    const acfSpace = document.getElementById("eval-acf-space")?.value || "return";
    const acfSource = acfSpace === "level" ? ev.temporal_behavior?.level_autocorrelation : ev.temporal_behavior?.return_autocorrelation;
    const acfFeatName = acfSpace === "level" ? "close" : "close_log_return";
    const lagCount = acfSpace === "level"
        ? (ev.temporal_behavior?.effective_level_max_acf_lag || 0)
        : (ev.temporal_behavior?.effective_max_acf_lag || 0);
    if (acfSource && lagCount >= 1) {
        const lagKeys = Array.from({ length: lagCount }, (_, idx) => `lag_${idx + 1}`);
        const seriesOrder = ["real_test", "baseline_repaired", "acl_repaired", "baseline_raw"].filter(
            k => acfSource[k] && acfSource[k][acfFeatName]
        );
        upsertChart("evalAcf", "evalAcfChart", {
            type: "line",
            data: {
                labels: lagKeys.map(k => k.replace("_", " ")),
                datasets: seriesOrder.map(k => ({
                    label: getSeriesLabel(k),
                    data: lagKeys.map(lk => acfSource[k][acfFeatName][lk]),
                    borderColor: getSeriesColor(k),
                    backgroundColor: "transparent",
                    borderDash: EVAL_SERIES_META[k]?.borderDash || [],
                    borderWidth: 2,
                    tension: 0.15
                }))
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } },
                scales: { y: { suggestedMin: -0.6, suggestedMax: 0.8 } }
            }
        });
    }

    // 3. 2D PCA & 4. 2D t-SNE Scatter Plots
    const pca = ev.projections?.pca;
    const pcaSub = document.getElementById("eval-pca-sub");
    if (pca && pca.status === "ok" && pca.points) {
        const evr = (pca.explained_variance_ratio || []).map(x => `${(x * 100).toFixed(1)}%`).join(" / ");
        if (pcaSub) pcaSub.textContent = `Standardized return transitions · Variance explained: ${evr || "N/A"}`;
        const order = ["real_test", "baseline_repaired", "acl_repaired", "baseline_raw"].filter(k => pca.points[k]);
        upsertChart("evalPca", "evalPcaChart", {
            type: "scatter",
            data: {
                datasets: order.map(k => ({
                    label: getSeriesLabel(k),
                    data: pca.points[k],
                    backgroundColor: getSeriesColor(k),
                    pointRadius: k === "real_test" ? 4 : 3.5
                }))
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } }
            }
        });
    } else if (pcaSub) {
        pcaSub.textContent = `Unavailable: ${pca?.reason || "insufficient samples"}`;
    }

    const tsne = ev.projections?.tsne;
    const tsneSub = document.getElementById("eval-tsne-sub");
    if (tsne && tsne.status === "ok" && tsne.points) {
        if (tsneSub) tsneSub.textContent = `Standardized return transitions · Perplexity=${tsne.perplexity}`;
        const order = ["real_test", "baseline_repaired", "acl_repaired", "baseline_raw"].filter(k => tsne.points[k]);
        upsertChart("evalTsne", "evalTsneChart", {
            type: "scatter",
            data: {
                datasets: order.map(k => ({
                    label: getSeriesLabel(k),
                    data: tsne.points[k],
                    backgroundColor: getSeriesColor(k),
                    pointRadius: k === "real_test" ? 4 : 3.5
                }))
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } }
            }
        });
    } else if (tsneSub) {
        tsneSub.textContent = `Unavailable: ${tsne?.reason || "insufficient samples"}`;
    }

    // 5. Sample OHLCV Sequence Comparison Chart
    const seqIdx = parseInt(document.getElementById("eval-seq-index")?.value || "0", 10);
    const seqExamples = ev.sequence_examples || {};
    const seqOrder = ["real_test", "baseline_repaired", "acl_repaired", "baseline_raw"].filter(
        k => Array.isArray(seqExamples[k]) && seqExamples[k].length > 0
    );
    if (seqOrder.length > 0) {
        const refSeq = seqExamples[seqOrder[0]][Math.min(seqIdx, seqExamples[seqOrder[0]].length - 1)];
        const stepLabels = (refSeq?.steps || []).map(t => `t${t}`);
        upsertChart("evalSeq", "evalSeqChart", {
            type: "line",
            data: {
                labels: stepLabels,
                datasets: seqOrder.map(k => {
                    const list = seqExamples[k];
                    const item = list[Math.min(seqIdx, list.length - 1)];
                    return {
                        label: `${getSeriesLabel(k)} Close`,
                        data: item.close,
                        borderColor: getSeriesColor(k),
                        backgroundColor: "transparent",
                        borderDash: EVAL_SERIES_META[k]?.borderDash || [],
                        borderWidth: 2,
                        tension: 0.2
                    };
                })
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } }
            }
        });
    }

    // 6. Diversity & Mode Collapse Diagnostics Chart
    const divMetrics = ev.diversity_and_mode_collapse?.metrics || {};
    const divOrder = ["real_test", "baseline_repaired", "acl_repaired", "baseline_raw"].filter(k => divMetrics[k]);
    if (divOrder.length > 0) {
        upsertChart("evalDiversity", "evalDiversityChart", {
            type: "bar",
            data: {
                labels: divOrder.map(k => getSeriesLabel(k)),
                datasets: [
                    {
                        label: "Effective Covariance Rank",
                        data: divOrder.map(k => divMetrics[k].flattened_sequence_covariance_effective_rank?.value || 0),
                        backgroundColor: "#2563eb"
                    },
                    {
                        label: "Mean Pairwise RMS Distance",
                        data: divOrder.map(k => divMetrics[k].pairwise_rms_distance?.mean || 0),
                        backgroundColor: "#10b981"
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } }
            }
        });
    }
}

async function compareSelectedRuns() {
    const jobA = document.getElementById("compare-job-a")?.value || "";
    const jobB = document.getElementById("compare-job-b")?.value || "";
    if (!jobA || !jobB) {
        showToast("Select both a baseline job and a candidate job first.", "warning");
        return;
    }
    appState.compareLoading = true;
    appState.compareError = null;
    renderCrossJobCompare();
    try {
        const data = await apiFetch(`/api/compare?baseline_job_id=${encodeURIComponent(jobA)}&candidate_job_id=${encodeURIComponent(jobB)}`);
        appState.compareData = data;
    } catch (error) {
        appState.compareData = null;
        appState.compareError = error.message;
    } finally {
        appState.compareLoading = false;
    }
    renderCrossJobCompare();
}

function renderCrossJobCompare() {
    const body = document.getElementById("analytics-compare-body");
    const badge = document.getElementById("compare-compat-badge");
    const exportWrap = document.getElementById("compare-export-wrap");
    if (!body || !badge) return;

    if (appState.compareLoading) {
        badge.className = "badge badge-blue";
        badge.textContent = "Comparing...";
        body.innerHTML = `<div class="empty-state">Evaluating and comparing selected runs...</div>`;
        return;
    }
    if (appState.compareError) {
        badge.className = "badge badge-gray";
        badge.textContent = "Error";
        body.innerHTML = `<div class="error-banner">${escapeHtml(appState.compareError)}</div>`;
        if (exportWrap) exportWrap.innerHTML = "";
        return;
    }
    const cmp = appState.compareData;
    if (!cmp) {
        if (exportWrap) exportWrap.innerHTML = "";
        return;
    }

    const compat = cmp.compatibility || {};
    const bRun = cmp.baseline_run || {};
    const cRun = cmp.candidate_run || {};
    const counts = cmp.summary_counts || {};
    const rows = Array.isArray(cmp.comparison_table) ? cmp.comparison_table : [];

    badge.className = compat.compatible_for_direct_comparison ? "badge badge-green" : "badge badge-gray";
    badge.textContent = compat.strictly_comparable
        ? "Strictly Comparable"
        : (compat.compatible_for_direct_comparison ? "Minor Config Differences" : "Incompatible Configs Flagged");

    if (exportWrap && bRun.job_id && cRun.job_id) {
        const exportHref = `${API_BASE}/api/compare/export?baseline_job_id=${encodeURIComponent(bRun.job_id)}&candidate_job_id=${encodeURIComponent(cRun.job_id)}`;
        exportWrap.innerHTML = `<a class="btn btn-ghost btn-sm" id="export-compare-btn" href="${escapeHtml(exportHref)}" download>Export Comparison JSON</a>`;
    }

    body.innerHTML = `
        ${compat.warnings && compat.warnings.length > 0 ? `
            <div class="compat-warning-box">
                <strong>Compatibility Check Warning:</strong> ${compat.warnings.map(w => escapeHtml(w)).join(" · ")}
            </div>
        ` : `
            <div class="compat-ok-box">
                <strong>Compatibility Verified:</strong> Matching dataset SHA-256, split ratios, sequence length, epochs, hidden dimension, seed, and rules.
            </div>
        `}
        <div class="verify-summary-grid">
            <div class="validation-stat"><div class="validation-stat-label">Baseline Run</div><div class="validation-stat-value" style="font-size:13px;"><code>${escapeHtml(bRun.job_id)}</code> (${escapeHtml(bRun.candidate_key)})</div></div>
            <div class="validation-stat"><div class="validation-stat-label">Candidate Run</div><div class="validation-stat-value" style="font-size:13px;"><code>${escapeHtml(cRun.job_id)}</code> (${escapeHtml(cRun.candidate_key)})</div></div>
            <div class="validation-stat"><div class="validation-stat-label">Candidate Outcome Counts</div><div class="validation-stat-value" style="font-size:13px;">+${escapeHtml(counts.improved ?? 0)} improved · ${escapeHtml(counts.worsened ?? 0)} worsened · ${escapeHtml(counts.unavailable ?? 0)} N/A</div></div>
            <div class="validation-stat"><div class="validation-stat-label">TRTR Reference Close RMSE</div><div class="validation-stat-value" style="font-size:13px;">${escapeHtml(formatNum(cmp.trtr_close_rmse_reference, 5))}</div></div>
        </div>
        <div class="table-wrap">
            <table class="data-table">
                <thead><tr><th>Metric</th><th>${escapeHtml(bRun.job_id)}</th><th>${escapeHtml(cRun.job_id)}</th><th>Delta (B − A)</th><th>Outcome</th></tr></thead>
                <tbody>
                    ${rows.map(r => `
                        <tr>
                            <td>${escapeHtml(r.label)}</td>
                            <td>${escapeHtml(formatNum(r.baseline, 5))}</td>
                            <td>${escapeHtml(formatNum(r.candidate, 5))}</td>
                            <td>${r.delta === null || r.delta === undefined ? "—" : `${r.delta > 0 ? "+" : ""}${Number(r.delta).toFixed(5)}`}</td>
                            <td><span class="outcome-pill outcome-${escapeHtml(r.outcome)}">${escapeHtml(r.outcome)}</span></td>
                        </tr>
                    `).join("")}
                </tbody>
            </table>
        </div>
    `;
}

function renderAnalyticsPage() {
    const completedJobs = appState.jobs.filter(j => j.status === "completed");
    const evalSelect = document.getElementById("analytics-job-select");
    const cmpA = document.getElementById("compare-job-a");
    const cmpB = document.getElementById("compare-job-b");

    const jobOptionHtml = completedJobs.map(j => {
        const tag = j.config?.logical_loss_weights?.length ? "ACL+Base" : "Baseline";
        return `<option value="${escapeHtml(j.id)}">${escapeHtml(j.id)} (${escapeHtml(j.config?.dataset_filename || j.dataset_id)} · ${tag})</option>`;
    }).join("");

    if (evalSelect) {
        if (completedJobs.length === 0) {
            evalSelect.innerHTML = `<option value="">No completed jobs yet</option>`;
        } else {
            const curVal = appState.selectedEvalJobId || completedJobs[0].id;
            evalSelect.innerHTML = jobOptionHtml;
            evalSelect.value = completedJobs.some(j => j.id === curVal) ? curVal : completedJobs[0].id;
        }
    }
    if (cmpA && cmpB) {
        if (completedJobs.length === 0) {
            cmpA.innerHTML = `<option value="">No completed jobs</option>`;
            cmpB.innerHTML = `<option value="">No completed jobs</option>`;
        } else {
            const prevA = cmpA.value;
            const prevB = cmpB.value;
            cmpA.innerHTML = jobOptionHtml;
            cmpB.innerHTML = jobOptionHtml;
            cmpA.value = completedJobs.some(j => j.id === prevA) ? prevA : completedJobs[completedJobs.length - 1].id;
            cmpB.value = completedJobs.some(j => j.id === prevB) ? prevB : completedJobs[0].id;
        }
    }

    const demoBadge = document.getElementById("demo-analytics-badge");
    const demoBody = document.getElementById("demo-analytics-body");
    const chartsWrap = document.getElementById("analytics-eval-charts-section");
    const dlWrap = document.getElementById("analytics-eval-download-wrap");
    const evalJobId = appState.selectedEvalJobId || (completedJobs[0] ? completedJobs[0].id : null);
    const ev = appState.evaluationData;

    if (demoBody && demoBadge) {
        if (!evalJobId) {
            demoBadge.className = "badge badge-gray";
            demoBadge.textContent = "No completed run";
            if (chartsWrap) chartsWrap.classList.add("hidden");
            if (dlWrap) dlWrap.innerHTML = "";
            demoBody.innerHTML = `<div class="empty-state">Complete a generation job in Time-Series Generator to run Stage C statistical fidelity, diversity, predictive utility, and visual diagnostics.</div>`;
        } else if (appState.evaluationLoading) {
            demoBadge.className = "badge badge-blue";
            demoBadge.textContent = `${evalJobId} · Evaluating`;
            demoBody.innerHTML = `<div class="empty-state">Loading Stage C evaluation report for <code>${escapeHtml(evalJobId)}</code>...</div>`;
        } else if (appState.evaluationError) {
            demoBadge.className = "badge badge-gray";
            demoBadge.textContent = `${evalJobId} · Error`;
            if (chartsWrap) chartsWrap.classList.add("hidden");
            demoBody.innerHTML = `<div class="error-banner">Evaluation error: ${escapeHtml(appState.evaluationError)}</div>`;
        } else if (!ev) {
            demoBadge.className = "badge badge-gray";
            demoBadge.textContent = `${evalJobId} · Ready`;
            if (chartsWrap) chartsWrap.classList.add("hidden");
            demoBody.innerHTML = `<div class="empty-state">Click <strong>Load Evaluation</strong> above to compute or inspect Stage C metrics for <code>${escapeHtml(evalJobId)}</code>.</div>`;
        } else {
            demoBadge.className = "badge badge-green";
            demoBadge.textContent = `${evalJobId} · Stage C Verified`;
            if (dlWrap) {
                dlWrap.innerHTML = `<a class="btn btn-ghost btn-sm" href="${escapeHtml(API_BASE)}/api/jobs/${encodeURIComponent(evalJobId)}/artifacts/evaluation" download>Download evaluation_report.json</a>`;
            }
            if (chartsWrap) chartsWrap.classList.remove("hidden");

            const primaryKey = ev.candidates?.acl_repaired ? "acl_repaired" : "baseline_repaired";
            const pSum = ev.candidate_summaries?.[primaryKey] || {};
            const trtrRmse = ev.predictive_utility?.trtr_real_training?.features?.close_log_return?.rmse;
            const zeroRmse = ev.predictive_utility?.zero_return_reference?.features?.close_log_return?.rmse;
            const collapse = ev.diversity_and_mode_collapse?.collapse_diagnosis?.[primaryKey];
            const unavail = Array.isArray(ev.unavailable_metrics) ? ev.unavailable_metrics : [];
            const detail = appState.jobs.find(j => j.id === evalJobId);
            const selectedRes = appState.selectedJobDetail && appState.selectedJobDetail.id === evalJobId ? appState.selectedJobDetail : null;
            const feats = selectedRes?.report?.features || selectedRes?.result?.summary?.features || null;

            demoBody.innerHTML = `
                <div class="job-summary-grid">
                    <div class="validation-stat">
                        <div class="validation-stat-label">Primary Output / Dataset SHA</div>
                        <div class="validation-stat-value" style="font-size:13px;">${escapeHtml(getSeriesLabel(primaryKey))}<br/><span style="font-weight:400;font-size:12px;">${escapeHtml(ev.reproducibility?.dataset_filename)} (<code>${escapeHtml((ev.reproducibility?.dataset_sha256 || "").slice(0, 12))}</code>)</span></div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">Marginal Fidelity (Return W1 / KS)</div>
                        <div class="validation-stat-value" style="font-size:15px;">${escapeHtml(formatNum(pSum.return_mean_w1, 5))} / ${escapeHtml(formatNum(pSum.return_mean_ks, 4))}<br/><span style="font-weight:400;font-size:12px;">Close Ret W1: ${escapeHtml(formatNum(pSum.close_return_w1, 5))} · Close Lvl W1: ${escapeHtml(formatNum(pSum.close_level_w1, 2))}</span></div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">Diversity &amp; Mode Collapse</div>
                        <div class="validation-stat-value" style="font-size:15px;">Rank ${escapeHtml(formatNum(pSum.effective_covariance_rank, 2))} · Risk: ${escapeHtml(pSum.mode_collapse_risk || "Unavailable")} (${escapeHtml(collapse?.collapse_type || pSum.collapse_type || "Unavailable")})<br/><span style="font-weight:400;font-size:12px;">Unique: ${escapeHtml(pSum.exact_unique_sequences ?? "Unavailable")}/${escapeHtml(pSum.sequence_count ?? "Unavailable")} · Near-dup @0.01: ${escapeHtml(formatPercent(pSum.near_duplicate_rate_001))}</span></div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">Predictive Utility (Ridge Close RMSE)</div>
                        <div class="validation-stat-value" style="font-size:15px;">TSTR ${escapeHtml(formatNum(pSum.tstr_close_rmse, 5))} vs TRTR ${escapeHtml(formatNum(trtrRmse, 5))}<br/><span style="font-weight:400;font-size:12px;">Zero-return ref: ${escapeHtml(formatNum(zeroRmse, 5))}</span></div>
                    </div>
                </div>
                <div class="job-summary-grid">
                    <div class="validation-stat">
                        <div class="validation-stat-label">Temporal Fidelity (ACF1 / Vol W1)</div>
                        <div class="validation-stat-value" style="font-size:14px;">ACF(1) ${escapeHtml(formatNum(pSum.sequence_acf1_mean, 4))} · Vol W1 ${escapeHtml(formatNum(pSum.volatility_w1, 5))}</div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">Cross-Feature Correlation MAE</div>
                        <div class="validation-stat-value" style="font-size:14px;">Returns ${escapeHtml(formatNum(pSum.return_corr_mae, 4))} · Levels ${escapeHtml(formatNum(pSum.level_corr_mae, 4))}</div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">Constraint Violations (Primary)</div>
                        <div class="validation-stat-value" style="font-size:14px;">OHLCV: ${escapeHtml(pSum.builtin_violations ?? "—")} · Hard: ${escapeHtml(pSum.user_hard_violations ?? 0)} · Soft: ${escapeHtml(pSum.user_soft_violations ?? 0)}</div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">Reproducibility Seed &amp; Epochs</div>
                        <div class="validation-stat-value" style="font-size:14px;">seed=${escapeHtml(ev.reproducibility?.seed)} · epochs=${escapeHtml(ev.reproducibility?.generation_config?.epochs ?? detail?.config?.epochs ?? "—")} · seq=${escapeHtml(ev.reproducibility?.generation_config?.sequence_length ?? "—")}</div>
                    </div>
                </div>
                ${collapse && Array.isArray(collapse.reasons) && collapse.reasons.length > 0 ? `
                    <div class="${collapse.risk === "high" ? "compat-warning-box" : "compat-ok-box"}" style="margin-bottom:12px;">
                        <strong>Diversity Assessment (${escapeHtml(collapse.risk)} · ${escapeHtml(collapse.collapse_type || "classified")}):</strong> ${collapse.reasons.map(r => escapeHtml(r)).join(" ")}
                    </div>
                ` : ""}
                ${Array.isArray(ev.diagnostic_notes) && ev.diagnostic_notes.length > 0 ? `
                    <div class="compat-warning-box" style="margin-bottom:12px;">
                        <strong>Evaluation Diagnostic Notes:</strong> ${ev.diagnostic_notes.map(n => escapeHtml(n)).join(" · ")}
                    </div>
                ` : ""}
                ${unavail.length > 0 ? `
                    <div class="compat-warning-box" style="margin-bottom:12px;">
                        <strong>Unavailable Metrics (${escapeHtml(unavail.length)}):</strong> ${unavail.map(u => `${escapeHtml(u.metric)}: ${escapeHtml(u.reason)}`).join(" · ")}
                    </div>
                ` : ""}
            `;

            if (feats) {
                const labels = Object.keys(feats);
                upsertChart("demoFeature", "demoFeatureChart", {
                    type: "bar",
                    data: {
                        labels,
                        datasets: [{
                            label: "Mean Absolute Repair Change",
                            data: labels.map(k => feats[k].mean_absolute_change || 0),
                            backgroundColor: "#2563eb"
                        }]
                    },
                    options: { responsive: true, maintainAspectRatio: false }
                });
            }
            renderEvaluationChartsOnly();
            renderCorrelationHeatmaps(ev);
            renderWithinRunComparison(ev);
        }
    }

    renderCrossJobCompare();
    renderStageEValidation();

    const grid = document.getElementById("analytics-kpi-grid");
    const p47 = appState.researchPhases.find(p => p.phase === "Phase 4.7");
    const p2 = appState.researchPhases.find(p => p.phase === "Phase 2");

    if (grid) {
        if (!p47 && !p2) {
            grid.innerHTML = `<div class="card"><div class="empty-state">No historical Phase 2–4.7 reports found on disk.</div></div>`;
        } else {
            const cards = [];
            if (p2 && p2.summary) {
                cards.push(
                    { label: "Phase 2 Raw -> Repaired Violations", val: `${p2.summary.baseline_violations} → ${p2.summary.repaired_violations}`, sub: "5 epochs, hidden_dim=8" },
                    { label: "Phase 2 Close Return W1 (vs Test)", val: Number(p2.summary.close_return_w1_vs_test).toFixed(5), sub: "Return-space Wasserstein-1" },
                    { label: "Phase 2 TSTR Repaired RMSE", val: Number(p2.summary.tstr_repaired_mean_rmse).toFixed(4), sub: `TRTR: ${Number(p2.summary.trtr_mean_rmse).toFixed(4)}` }
                );
            }
            if (p47 && p47.summary) {
                cards.push(
                    { label: "Phase 4.7 Baseline Parity", val: p47.summary.baseline_parity_passed ? "PASS (3/3)" : "FAIL", sub: "Python 3.14 / PyTorch 2.13" },
                    { label: "Phase 4.7 Skip Gain vs Baseline", val: `${Number(p47.summary.baseline_recovery_gain_mean).toFixed(4)} → ${Number(p47.summary.skip_recovery_gain_mean).toFixed(4)}`, sub: "Perturbation gain rose ~8.2×" },
                    { label: "Phase 4.7 Flat Rank (Base vs Skip)", val: `${Number(p47.summary.baseline_flat_rank_mean).toFixed(3)} vs ${Number(p47.summary.skip_flat_rank_mean).toFixed(3)}`, sub: "Skip did not restore rank" }
                );
            }
            grid.innerHTML = cards.map(c => `
                <div class="metric-card">
                    <div class="metric-label">${escapeHtml(c.label)}</div>
                    <div class="metric-value" style="font-size:22px;">${escapeHtml(c.val)}</div>
                    <div class="metric-change">${escapeHtml(c.sub)}</div>
                </div>
            `).join("");
        }
    }

    if (p47 && p47.summary) {
        const s = p47.summary;
        upsertChart("anaGain", "distributionChart", {
            type: "bar",
            data: {
                labels: ["Baseline (Default)", "Recovery Input Skip"],
                datasets: [{
                    label: "Projected Recovery Gain",
                    data: [s.baseline_recovery_gain_mean || 0, s.skip_recovery_gain_mean || 0],
                    backgroundColor: ["#2563eb", "#f59e0b"]
                }]
            },
            options: { responsive: true, maintainAspectRatio: false }
        });
        upsertChart("anaRank", "lossCurveChart", {
            type: "bar",
            data: {
                labels: ["Baseline Flat Rank", "Skip Flat Rank"],
                datasets: [{
                    label: "Flattened Effective Rank (Seeds 17/42/73 Mean)",
                    data: [s.baseline_flat_rank_mean || 0, s.skip_flat_rank_mean || 0],
                    backgroundColor: ["#10b981", "#8b5cf6"]
                }]
            },
            options: { responsive: true, maintainAspectRatio: false }
        });
    }
    if (p2 && p2.summary) {
        const s2 = p2.summary;
        const s47 = p47 ? p47.summary : {};
        upsertChart("anaViol", "constraintChart", {
            type: "bar",
            data: {
                labels: ["Phase 2 Baseline", "Phase 2 Repaired", "Phase 4.7 Skip Raw (mean)", "Phase 4.7 Repaired"],
                datasets: [{
                    label: "OHLCV Rule Violations",
                    data: [
                        s2.baseline_violations || 0,
                        s2.repaired_violations || 0,
                        s47.skip_raw_violations_mean || 0,
                        0
                    ],
                    backgroundColor: ["#ef4444", "#10b981", "#f59e0b", "#10b981"]
                }]
            },
            options: { responsive: true, maintainAspectRatio: false }
        });
    }
}

function reproduceStageEConfig() {
    const se = appState.stageEReport?.summary;
    const e2Cfg = se?.e2_multiseed?.common_config || {};
    const setVal = (id, v) => {
        const el = document.getElementById(id);
        if (el && v !== undefined && v !== null) el.value = String(v);
    };
    setVal("seq-length", e2Cfg.sequence_length ?? 8);
    setVal("gen-epochs", e2Cfg.epochs ?? 5);
    setVal("gen-hidden-dim", e2Cfg.hidden_dim ?? 8);
    setVal("gen-batch-size", e2Cfg.batch_size ?? 32);
    setVal("gen-seed", 42);
    const weightsEl = document.getElementById("gen-logic-weights");
    if (weightsEl) {
        const rawArr = Array.isArray(e2Cfg.logical_loss_weights) ? e2Cfg.logical_loss_weights.map(Number) : [0.0, 0.1];
        const matchedOpt = Array.from(weightsEl.options).find(opt => {
            if (!opt.value) return false;
            const optNums = opt.value.split(",").map(Number);
            return optNums.length === rawArr.length && optNums.every((v, idx) => Math.abs(v - rawArr[idx]) < 1e-12);
        });
        if (matchedOpt) {
            weightsEl.value = matchedOpt.value;
        } else {
            const wStr = rawArr.map(v => (Number.isInteger(v) ? v.toFixed(1) : String(v))).join(",");
            const opt = document.createElement("option");
            opt.value = wStr;
            opt.textContent = `Stage E2 weights [${wStr}]`;
            weightsEl.appendChild(opt);
            weightsEl.value = wStr;
        }
    }
    navigateTo("generator");
    showToast("Loaded Stage E2 benchmark configuration into Generator.", "success");
}

function renderStageEValidation() {
    const badge = document.getElementById("analytics-stage-e-badge");
    const body = document.getElementById("analytics-stage-e-body");
    if (!body) return;

    const payload = appState.stageEReport;
    if (!payload || !payload.available || !payload.summary) {
        if (badge) {
            badge.className = "badge badge-gray";
            badge.textContent = "Unavailable";
        }
        body.innerHTML = `<div class="empty-state">Stage E benchmark summary is currently unavailable on disk.</div>`;
        return;
    }

    const s = payload.summary;
    const env = s.environment || {};
    const ds = s.dataset || {};
    const e2 = s.e2_multiseed || {};
    const e2Cfg = e2.common_config || {};
    const metrics = e2.statistics?.metrics || {};
    const eff = e2.statistics?.efficiency || {};
    const e5 = s.e5_robustness || {};
    const e5Cases = Array.isArray(e5.cases) ? e5.cases : [];

    if (badge) {
        badge.className = "badge badge-blue";
        badge.textContent = `N=${(e2.seeds || []).length} paired seeds · Exploratory`;
    }

    const fmt = (v, d = 5) => (v === null || v === undefined || !Number.isFinite(Number(v)) ? "Unavailable" : Number(v).toFixed(d));
    const metricOrder = [
        ["raw_builtin_violations", 2],
        ["repaired_builtin_violations", 2],
        ["soft_rule_violations", 2],
        ["return_mean_w1", 5],
        ["close_log_return_w1", 5],
        ["close_level_w1", 2],
        ["return_correlation_mae", 5],
        ["rolling_volatility_w1", 5],
        ["sequence_acf1_abs_error", 4],
        ["effective_covariance_rank", 4],
        ["near_duplicate_rate_001", 4],
        ["tstr_close_rmse", 5]
    ];

    const rowsHtml = metricOrder.map(([key, dec]) => {
        const m = metrics[key];
        if (!m || m.status !== "ok") {
            return `<tr><td>${escapeHtml(m?.label || key)}</td><td colspan="5" style="color:var(--text-secondary);">Unavailable</td></tr>`;
        }
        const bs = m.baseline_summary || {};
        const ac = m.acl_summary || {};
        const df = m.paired_difference || {};
        const tP = df.paired_t_p_exploratory !== null && df.paired_t_p_exploratory !== undefined ? Number(df.paired_t_p_exploratory).toFixed(4) : "—";
        const wP = df.wilcoxon_p_exploratory !== null && df.wilcoxon_p_exploratory !== undefined ? Number(df.wilcoxon_p_exploratory).toFixed(4) : "—";
        return `
            <tr>
                <td><strong>${escapeHtml(m.label)}</strong></td>
                <td>${escapeHtml(fmt(bs.mean, dec))} ± ${escapeHtml(fmt(bs.sd, dec))}</td>
                <td>${escapeHtml(fmt(ac.mean, dec))} ± ${escapeHtml(fmt(ac.sd, dec))}</td>
                <td>${df.mean >= 0 ? "+" : ""}${escapeHtml(fmt(df.mean, dec))}</td>
                <td>${escapeHtml(tP)} / ${escapeHtml(wP)}</td>
                <td>${escapeHtml(`${df.n_improved}/${df.n_worsened}/${df.n_equal}`)}</td>
            </tr>
        `;
    }).join("");

    const e5Html = e5Cases.map(c => {
        const cfg = c.config || {};
        const bm = c.baseline_metrics || {};
        const am = c.acl_metrics || {};
        return `
            <tr>
                <td><code>${escapeHtml(c.run_id)}</code></td>
                <td>seq=${escapeHtml(cfg.sequence_length)} · w=${escapeHtml(cfg.selected_logical_loss_weight)}</td>
                <td>${escapeHtml(fmt(bm.raw_builtin_violations, 0))} → ${escapeHtml(fmt(bm.repaired_builtin_violations, 0))} / ${escapeHtml(fmt(am.raw_builtin_violations, 0))} → ${escapeHtml(fmt(am.repaired_builtin_violations, 0))}</td>
                <td>${escapeHtml(fmt(bm.effective_covariance_rank, 3))} / ${escapeHtml(fmt(am.effective_covariance_rank, 3))}</td>
                <td>${escapeHtml(fmt(bm.tstr_close_rmse, 5))} / ${escapeHtml(fmt(am.tstr_close_rmse, 5))}</td>
            </tr>
        `;
    }).join("");

    body.innerHTML = `
        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;">
            <div style="font-size:13px;color:var(--text-secondary);">
                Dataset: <strong>${escapeHtml(ds.filename || "stock_data.csv")}</strong> (<code>${escapeHtml(String(ds.sha256 || "").slice(0, 12))}</code>) ·
                Seeds: <code>${escapeHtml((e2.seeds || []).join(", "))}</code> ·
                Config: <code>ep=${escapeHtml(e2Cfg.epochs)}, hid=${escapeHtml(e2Cfg.hidden_dim)}, seq=${escapeHtml(e2Cfg.sequence_length)}, bs=${escapeHtml(e2Cfg.batch_size)}</code> ·
                Stack: <code>py ${escapeHtml(env.python)}, torch ${escapeHtml(env.torch)}</code>
            </div>
            <button class="btn btn-primary btn-sm" id="stage-e-reproduce-btn" onclick="reproduceStageEConfig()">Reproduce E2 Config in Generator</button>
        </div>
        <div class="compat-warning-box" style="margin-bottom:14px;">
            <strong>Research Scope &amp; Statistical Notice:</strong>
            Single financial OHLCV dataset available (<code>energy_data.csv</code> excluded as non-OHLCV telemetry).
            Because N=${escapeHtml((e2.seeds || []).length)} matched seeds (Wilcoxon min p=0.0625), all p-values are strictly exploratory.
            Baseline fit: <strong>${escapeHtml(fmt(eff.baseline_training_seconds?.mean, 2))}s</strong> vs ACL fit: <strong>${escapeHtml(fmt(eff.acl_candidate_training_seconds?.mean, 2))}s</strong> (Peak Python traced memory: <strong>${escapeHtml(fmt(eff.peak_traced_python_mb?.mean, 1))} MB</strong>).
        </div>
        <div class="table-wrap" style="margin-bottom:16px;">
            <table class="data-table">
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th>Baseline (Mean ± SD)</th>
                        <th>ACL-TSG (Mean ± SD)</th>
                        <th>Mean Delta</th>
                        <th>Exploratory p (t / W)</th>
                        <th>W / L / T</th>
                    </tr>
                </thead>
                <tbody>${rowsHtml}</tbody>
            </table>
        </div>
        ${e5Cases.length ? `
            <h4 class="card-title" style="font-size:14px;margin-bottom:8px;">Robustness &amp; Generalization Probes (E5, Seed=42)</h4>
            <div class="table-wrap">
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>Run</th>
                            <th>Perturbation / Selected Weight</th>
                            <th>Raw → Repaired Built-in (Base / ACL)</th>
                            <th>Eff. Rank (Base / ACL)</th>
                            <th>TSTR Close RMSE (Base / ACL)</th>
                        </tr>
                    </thead>
                    <tbody>${e5Html}</tbody>
                </table>
            </div>
        ` : ""}
    `;
}

async function openExperimentEvaluation(jobId) {
    if (!jobId) return;
    navigateTo("analytics");
    await loadJobEvaluation(jobId);
}

function reproduceExperiment(expId) {
    const exp = appState.experiments.find(e => e.id === expId);
    if (!exp) return;
    const job = exp.job_id ? appState.jobs.find(j => j.id === exp.job_id) : null;
    const sm = exp.summary_metrics || {};
    const cfg = (job && job.config) || sm.generation_config || {};

    const dsId = exp.dataset_id || sm.dataset_id || cfg.dataset_id;
    const dsSelect = document.getElementById("gen-dataset");
    if (dsSelect && dsId && appState.datasets.some(d => d.id === dsId)) {
        dsSelect.value = dsId;
    }

    const setInputVal = (id, val) => {
        const el = document.getElementById(id);
        if (el && val !== undefined && val !== null) el.value = String(val);
    };
    setInputVal("seq-length", cfg.sequence_length ?? sm.sequence_length ?? 8);
    setInputVal("gen-epochs", cfg.epochs ?? sm.epochs ?? 1);
    setInputVal("gen-hidden-dim", cfg.hidden_dim ?? sm.hidden_dim ?? 8);
    setInputVal("gen-batch-size", cfg.batch_size ?? 128);
    setInputVal("gen-seed", cfg.seed ?? sm.seed ?? 42);

    const weightsEl = document.getElementById("gen-logic-weights");
    if (weightsEl) {
        const rawW = Array.isArray(cfg.logical_loss_weights) ? cfg.logical_loss_weights.map(String).join(",") : "";
        if (rawW && !Array.from(weightsEl.options).some(opt => opt.value === rawW)) {
            const opt = document.createElement("option");
            opt.value = rawW;
            opt.textContent = `Reproduced weights [${rawW}]`;
            weightsEl.appendChild(opt);
        }
        weightsEl.value = rawW;
    }

    const strictEl = document.getElementById("gen-strict-enforcement");
    if (strictEl) strictEl.checked = Boolean(cfg.strict_rule_enforcement);

    navigateTo("generator");
    showToast(`Loaded configuration from ${exp.name} into Generator`, "success");
}

function renderExperimentsPages(filterText = "") {
    const demoGrid = document.getElementById("experiment-grid");
    const demoBadge = document.getElementById("demo-exp-badge");
    const demos = filterText
        ? appState.experiments.filter(e => `${e.name} ${e.model_name} ${e.dataset_id || ""}`.toLowerCase().includes(filterText))
        : appState.experiments;
    if (demoBadge) demoBadge.textContent = `${demos.length} runs`;
    if (demoGrid) {
        if (demos.length === 0) {
            demoGrid.innerHTML = `<div class="empty-state">No demonstration runs recorded in SQLite yet.</div>`;
        } else {
            demoGrid.innerHTML = demos.map(exp => {
                const sm = exp.summary_metrics || {};
                const genCfg = sm.generation_config || {};
                const evalBase = sm.evaluation_summary?.baseline_repaired || {};
                const evalAcl = sm.evaluation_summary?.acl_repaired || null;
                const versions = sm.software_versions || {};
                const shaShort = sm.dataset_sha256 ? String(sm.dataset_sha256).slice(0, 12) : "—";
                return `
                    <div class="experiment-card">
                        <div class="experiment-title">${escapeHtml(exp.name)}</div>
                        <div class="experiment-meta">Model: ${escapeHtml(exp.model_name)} · Status: <strong>${escapeHtml(exp.status)}</strong></div>
                        <div class="experiment-meta">Created: ${escapeHtml(new Date(exp.created_at).toLocaleString())}</div>
                        <div class="repro-kv-grid">
                            <div class="repro-kv-item"><strong>Dataset &amp; SHA-256</strong><br/>${escapeHtml(sm.dataset_filename || exp.dataset_id || "—")} · <code>${escapeHtml(shaShort)}</code></div>
                            <div class="repro-kv-item"><strong>Model Config</strong><br/>seed=${escapeHtml(sm.seed ?? genCfg.seed ?? 42)} · ep=${escapeHtml(sm.epochs ?? genCfg.epochs ?? "—")} · seq=${escapeHtml(sm.sequence_length ?? genCfg.sequence_length ?? "—")} · hid=${escapeHtml(sm.hidden_dim ?? genCfg.hidden_dim ?? "—")}</div>
                            <div class="repro-kv-item"><strong>Software Stack</strong><br/>${versions.python ? `py ${escapeHtml(versions.python)} · torch ${escapeHtml(versions.torch)} · np ${escapeHtml(versions.numpy)}` : "Recorded in config JSON"}</div>
                            <div class="repro-kv-item"><strong>Eval Highlights</strong><br/>${evalAcl ? `ACL W1 ${escapeHtml(formatNum(evalAcl.return_mean_w1, 4))} · Rank ${escapeHtml(formatNum(evalAcl.effective_covariance_rank, 2))}` : (evalBase.return_mean_w1 !== undefined ? `Base W1 ${escapeHtml(formatNum(evalBase.return_mean_w1, 4))} · Rank ${escapeHtml(formatNum(evalBase.effective_covariance_rank, 2))}` : `Violations: ${escapeHtml(sm.baseline_violations ?? "—")} → ${escapeHtml(sm.repaired_violations ?? "—")}`)}</div>
                        </div>
                        <div class="experiment-meta" style="font-size:12px;word-break:break-all;">Artifacts: <code>${escapeHtml(exp.artifact_dir)}</code></div>
                        <div class="rule-actions mt-16">
                            ${exp.job_id ? `<button class="btn btn-primary btn-sm" onclick="openExperimentEvaluation('${escapeHtml(exp.job_id)}')">Analytics</button>` : ""}
                            ${exp.job_id ? `<button class="btn btn-ghost btn-sm" onclick="inspectGenerationJob('${escapeHtml(exp.job_id)}'); navigateTo('generator');">Inspect</button>` : ""}
                            <button class="btn btn-ghost btn-sm" onclick="reproduceExperiment('${escapeHtml(exp.id)}')">Reproduce Config</button>
                        </div>
                    </div>
                `;
            }).join("");
        }
    }

    const resGrid = document.getElementById("research-experiment-grid");
    const resBadge = document.getElementById("research-exp-badge");
    const phases = filterText
        ? appState.researchPhases.filter(p => `${p.phase} ${p.title}`.toLowerCase().includes(filterText))
        : appState.researchPhases;
    if (resBadge) resBadge.textContent = `${phases.length} reports`;
    if (resGrid) {
        if (phases.length === 0) {
            resGrid.innerHTML = `<div class="empty-state">No saved Phase 2–4.7 reports found on disk.</div>`;
        } else {
            resGrid.innerHTML = phases.map(p => `
                <div class="experiment-card">
                    <div class="experiment-title">${escapeHtml(p.phase)}: ${escapeHtml(p.title)}</div>
                    <div class="experiment-meta">Status: <strong>${escapeHtml(p.status)}</strong></div>
                    <div class="experiment-meta" style="font-size:12px;word-break:break-all;">${escapeHtml(p.artifact_path)}</div>
                    <pre class="research-json">${escapeHtml(JSON.stringify(p.summary, null, 2))}</pre>
                </div>
            `).join("");
        }
    }
}
