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
    selectedJobId: null,
    selectedJobDetail: null,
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
        const [health, datasetsResp, rulesResp, scansResp, jobsResp, expResp, researchResp] =
            await Promise.all([
                apiFetch("/api/health"),
                apiFetch("/api/datasets"),
                apiFetch("/api/rules"),
                apiFetch("/api/conflicts/scans"),
                apiFetch("/api/jobs"),
                apiFetch("/api/experiments"),
                apiFetch("/api/research/phases")
            ]);

        appState.health = health;
        appState.datasets = datasetsResp.datasets || [];
        appState.rules = rulesResp.rules || [];
        appState.scans = scansResp.scans || [];
        appState.jobs = jobsResp.jobs || [];
        appState.experiments = expResp.experiments || [];
        appState.researchPhases = researchResp.phases || [];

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
        logical_loss_history: "Logical-Loss History JSON"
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
                <div class="validation-stat-label">Fidelity &amp; Diversity Availability (Live Demonstration Scope)</div>
                <div style="font-size:13px;line-height:1.6;">
                    Per-feature baseline vs repaired summary stats: <strong>${report && report.features ? "Available below" : "Not available"}</strong> ·
                    Return Wasserstein-1: <strong>Not available</strong> ·
                    TSTR Predictive RMSE: <strong>Not available</strong> ·
                    Effective Covariance Rank: <strong>Not available</strong>
                    ${softInfo ? `<br/>Soft rules checked: <strong>${escapeHtml(Object.keys(softInfo.baseline_evaluations || {}).length)}</strong> (conflict status: <code>${escapeHtml(softInfo.conflict_status)}</code>)` : ""}
                </div>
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
   ANALYTICS & EXPERIMENTS (LIVE DEMO vs READ-ONLY RESEARCH)
=================================== */

function renderAnalyticsPage() {
    const demoBadge = document.getElementById("demo-analytics-badge");
    const demoBody = document.getElementById("demo-analytics-body");
    const selectedCompleted =
        appState.selectedJobDetail && appState.selectedJobDetail.status === "completed" && appState.selectedJobDetail.result
            ? appState.selectedJobDetail
            : null;
    const completedJob = selectedCompleted || appState.jobs.find(j => j.status === "completed") || null;

    if (demoBody && demoBadge) {
        if (!completedJob || !appState.selectedJobDetail || appState.selectedJobDetail.id !== completedJob.id || !appState.selectedJobDetail.result) {
            demoBadge.className = "badge badge-gray";
            demoBadge.textContent = completedJob ? `Job ${completedJob.id} (click Inspect)` : "No completed run";
            demoBody.innerHTML = `<div class="empty-state">No completed demonstration run loaded. Start or inspect a generation job in Time-Series Generator to populate live outputs.</div>`;
        } else {
            const detail = appState.selectedJobDetail;
            const res = detail.result;
            const rep = detail.report || res.summary || {};
            const feats = rep.features || null;
            const breakdown = rep.constraint_breakdown || null;
            const builtinInfo = breakdown && breakdown.builtin_ohlcv ? breakdown.builtin_ohlcv : null;
            const userHardInfo = breakdown && breakdown.user_hard_rules ? breakdown.user_hard_rules : null;
            const userSoftInfo = breakdown && breakdown.user_soft_rules ? breakdown.user_soft_rules : null;
            const unsupportedRules = breakdown && Array.isArray(breakdown.unsupported_rules) ? breakdown.unsupported_rules : [];
            const hasBreakdown = Boolean(breakdown);
            demoBadge.className = "badge badge-green";
            demoBadge.textContent = `${detail.id} · Completed`;

            demoBody.innerHTML = `
                <div class="job-summary-grid">
                    <div class="validation-stat">
                        <div class="validation-stat-label">Dataset / Sequences</div>
                        <div class="validation-stat-value">${escapeHtml(detail.config?.dataset_filename || detail.dataset_id)} (${escapeHtml(res.generated_sequences)} × ${escapeHtml(res.sequence_length)})</div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">${hasBreakdown ? "Built-in OHLCV Violations (Base → Repaired)" : "Built-in OHLCV Violations (Legacy Job)"}</div>
                        <div class="validation-stat-value">${hasBreakdown ? `${escapeHtml(builtinInfo?.before_repair_violations ?? 0)} → ${escapeHtml(builtinInfo?.after_repair_violations ?? 0)}` : `${escapeHtml(res.baseline_violations)} → ${escapeHtml(res.repaired_violations)}`}</div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">Values Modified by Repair</div>
                        <div class="validation-stat-value">${escapeHtml(res.changed_values)} (${escapeHtml(res.changed_rows)} rows)</div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">Return W1 / TSTR / Effective Rank</div>
                        <div class="validation-stat-value">Not available</div>
                    </div>
                </div>
                ${hasBreakdown ? `
                    <div class="job-summary-grid">
                        <div class="validation-stat">
                            <div class="validation-stat-label">User Hard Rules (Checked Only · Base → Repaired)</div>
                            <div class="validation-stat-value">${escapeHtml(userHardInfo?.before_repair_violations ?? 0)} → ${escapeHtml(userHardInfo?.after_repair_violations ?? 0)}</div>
                        </div>
                        <div class="validation-stat">
                            <div class="validation-stat-label">User Soft Rules (Base → Repaired)</div>
                            <div class="validation-stat-value">${escapeHtml(userSoftInfo?.before_repair_violations ?? 0)} → ${escapeHtml(userSoftInfo?.after_repair_violations ?? 0)}</div>
                        </div>
                        <div class="validation-stat">
                            <div class="validation-stat-label">Unsupported Rules</div>
                            <div class="validation-stat-value">${escapeHtml(unsupportedRules.length)}</div>
                        </div>
                        <div class="validation-stat">
                            <div class="validation-stat-label">Combined Checked Hard (Built-in + User Hard)</div>
                            <div class="validation-stat-value">${escapeHtml(res.baseline_violations)} → ${escapeHtml(res.repaired_violations)}</div>
                        </div>
                    </div>
                ` : ""}
                ${feats ? `
                    <div class="table-wrap">
                        <table class="data-table">
                            <thead><tr><th>Feature</th><th>Baseline Mean</th><th>Repaired Mean</th><th>Mean Abs Change</th><th>Values Changed</th></tr></thead>
                            <tbody>
                                ${Object.entries(feats).map(([fname, fstat]) => `
                                    <tr>
                                        <td><strong>${escapeHtml(fname)}</strong></td>
                                        <td>${Number(fstat.baseline?.mean).toFixed(4)}</td>
                                        <td>${Number(fstat.repaired?.mean).toFixed(4)}</td>
                                        <td>${Number(fstat.mean_absolute_change).toFixed(6)}</td>
                                        <td>${escapeHtml(fstat.values_changed)} / ${escapeHtml(fstat.values_total)}</td>
                                    </tr>
                                `).join("")}
                            </tbody>
                        </table>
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
        }
    }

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

function renderExperimentsPages(filterText = "") {
    const demoGrid = document.getElementById("experiment-grid");
    const demoBadge = document.getElementById("demo-exp-badge");
    const demos = filterText
        ? appState.experiments.filter(e => `${e.name} ${e.model_name}`.toLowerCase().includes(filterText))
        : appState.experiments;
    if (demoBadge) demoBadge.textContent = `${demos.length} runs`;
    if (demoGrid) {
        if (demos.length === 0) {
            demoGrid.innerHTML = `<div class="empty-state">No demonstration runs recorded in SQLite yet.</div>`;
        } else {
            demoGrid.innerHTML = demos.map(exp => `
                <div class="experiment-card">
                    <div class="experiment-title">${escapeHtml(exp.name)}</div>
                    <div class="experiment-meta">Model: ${escapeHtml(exp.model_name)} · Status: <strong>${escapeHtml(exp.status)}</strong></div>
                    <div class="experiment-meta">Created: ${escapeHtml(new Date(exp.created_at).toLocaleString())}</div>
                    <pre class="research-json">${escapeHtml(JSON.stringify(exp.summary_metrics || {}, null, 2))}</pre>
                    ${exp.job_id ? `<button class="btn btn-ghost btn-sm mt-16" onclick="inspectGenerationJob('${escapeHtml(exp.job_id)}'); navigateTo('generator');">Inspect Job Outputs</button>` : ""}
                </div>
            `).join("");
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
