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
    jobPollTimer: null,
    charts: {}
};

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
    if (select) {
        const currentId = appState.selectedDataset ? appState.selectedDataset.id : "";
        select.innerHTML = `<option value="">Select saved dataset (${appState.datasets.length})...</option>` +
            appState.datasets.map(d =>
                `<option value="${escapeHtml(d.id)}" ${d.id === currentId ? "selected" : ""}>${escapeHtml(d.filename)} (${d.row_count} rows)</option>`
            ).join("");
    }

    const ds = appState.selectedDataset;
    if (!ds) {
        document.getElementById("ds-rows").textContent = "—";
        document.getElementById("ds-cols").textContent = "—";
        document.getElementById("ds-missing").textContent = "—";
        document.getElementById("ds-quality").textContent = "—";
        document.getElementById("ds-active-name").textContent = "No dataset selected";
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
                · Kind: <span class="badge ${rule.kind === "hard" ? "badge-red" : "badge-blue"}">${escapeHtml(rule.kind)}</span>
            </p>
            <div class="rule-meta-row">
                <span>Priority: ${escapeHtml(rule.priority)}</span>
                <span>Weight: ${escapeHtml(rule.weight)}</span>
                <span>Tolerance: ${escapeHtml(rule.tolerance)}</span>
                <button class="btn btn-ghost btn-sm" onclick="deleteRuleById('${escapeHtml(rule.id)}')">Delete</button>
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
        showToast(`Rule ${ruleId} ${enabled ? "enabled" : "disabled"}`, "success");
        await refreshAllData();
    } catch (error) {
        showToast(error.message, "error");
    }
}

async function deleteRuleById(ruleId) {
    try {
        await apiFetch(`/api/rules/${encodeURIComponent(ruleId)}`, { method: "DELETE" });
        showToast(`Deleted rule ${ruleId}`, "info");
        await refreshAllData();
    } catch (error) {
        showToast(error.message, "error");
    }
}

function openAddRuleModal() {
    openModal(
        "Add OHLCV Scalar Rule",
        `
        <div class="form-grid" style="padding:0;">
            <div class="form-group">
                <label class="form-label">Rule ID</label>
                <input id="m-rule-id" class="form-input" placeholder="e.g. min_close_price" />
            </div>
            <div class="form-group">
                <label class="form-label">Rule Name</label>
                <input id="m-rule-name" class="form-input" placeholder="e.g. Minimum Close Price" />
            </div>
            <div class="form-row-2">
                <div class="form-group">
                    <label class="form-label">Feature</label>
                    <select id="m-rule-feature" class="form-select">
                        <option value="close">close</option>
                        <option value="open">open</option>
                        <option value="high">high</option>
                        <option value="low">low</option>
                        <option value="volume">volume</option>
                    </select>
                </div>
                <div class="form-group">
                    <label class="form-label">Operator</label>
                    <select id="m-rule-operator" class="form-select">
                        <option value="ge">ge (&gt;=)</option>
                        <option value="le">le (&lt;=)</option>
                        <option value="between">between (low,high)</option>
                    </select>
                </div>
            </div>
            <div class="form-row-2">
                <div class="form-group">
                    <label class="form-label">Threshold (or low,high)</label>
                    <input id="m-rule-threshold" class="form-input" value="100" />
                </div>
                <div class="form-group">
                    <label class="form-label">Kind</label>
                    <select id="m-rule-kind" class="form-select">
                        <option value="hard">hard</option>
                        <option value="soft">soft</option>
                    </select>
                </div>
            </div>
            <div class="form-row-2">
                <div class="form-group">
                    <label class="form-label">Priority (0-100)</label>
                    <input id="m-rule-priority" type="number" class="form-input" value="50" />
                </div>
                <div class="form-group">
                    <label class="form-label">Weight</label>
                    <input id="m-rule-weight" type="number" step="0.1" class="form-input" value="1.0" />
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
                if (parts.length !== 2 || parts.some(Number.isNaN)) {
                    showToast("For 'between', enter two numbers separated by a comma.", "error");
                    return;
                }
                threshold = parts;
            } else {
                threshold = parseFloat(rawThresh);
                if (Number.isNaN(threshold)) {
                    showToast("Threshold must be a finite number.", "error");
                    return;
                }
            }
            const payload = {
                id: document.getElementById("m-rule-id").value.trim(),
                name: document.getElementById("m-rule-name").value.trim(),
                feature: document.getElementById("m-rule-feature").value,
                operator,
                threshold,
                kind: document.getElementById("m-rule-kind").value,
                priority: parseInt(document.getElementById("m-rule-priority").value, 10) || 50,
                weight: parseFloat(document.getElementById("m-rule-weight").value) || 1.0,
                tolerance: 0.0,
                enabled: true
            };
            try {
                await apiFetch("/api/rules", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload)
                });
                closeModal();
                showToast(`Saved rule ${payload.id}`, "success");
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
        showToast(`Conflict scan finished: ${scan.status.toUpperCase()}`, scan.can_train ? "success" : "warning");
        await refreshAllData();
    } catch (error) {
        showToast(`Conflict scan failed: ${error.message}`, "error");
    } finally {
        if (btn) btn.disabled = false;
    }
}

function renderConflictPage() {
    const latest = appState.scans[0] || null;
    const badge = document.getElementById("nav-conflict-badge");
    if (badge) {
        badge.textContent = latest ? latest.hard_conflicts.length : 0;
    }

    document.getElementById("conflict-status-val").textContent = latest ? latest.status.toUpperCase() : "—";
    document.getElementById("conflict-hard-count").textContent = latest ? latest.hard_conflicts.length : 0;
    document.getElementById("conflict-soft-count").textContent = latest ? latest.soft_tradeoffs.length : 0;
    document.getElementById("conflict-unknown-count").textContent = latest ? latest.unknown_rule_ids.length : 0;
    document.getElementById("conflict-active-badge").textContent = latest
        ? `${latest.status.toUpperCase()} (${latest.can_train ? "Training Allowed" : "Blocked"})`
        : "No scan run";
    document.getElementById("scan-history-badge").textContent = `${appState.scans.length} scans`;

    const tbody = document.getElementById("conflict-table-body");
    if (tbody) {
        if (!latest) {
            tbody.innerHTML = `<tr><td colspan="5" class="empty-state">Click "Run Conflict Scan" to evaluate saved rules and persist results in SQLite.</td></tr>`;
        } else {
            const items = [...latest.hard_conflicts, ...latest.soft_tradeoffs];
            if (items.length === 0 && latest.unknown_rule_ids.length === 0) {
                tbody.innerHTML = `<tr><td colspan="5" class="empty-state">No conflicts detected (${latest.status.toUpperCase()}).</td></tr>`;
            } else {
                const rowsHtml = items.map(c => {
                    const recs = (latest.recommendations || []).filter(r => (c.rule_ids || []).includes(r.rule_id));
                    const recText = recs.length
                        ? recs.map(r => `${r.rule_id}: ${r.action}${r.proposed_threshold !== null ? ` -> ${JSON.stringify(r.proposed_threshold)}` : ""}`).join("; ")
                        : "Manual review required";
                    return `
                        <tr>
                            <td><span class="badge ${c.category === "hard_conflict" ? "badge-red" : "badge-gray"}">${escapeHtml(c.category)}</span></td>
                            <td>${escapeHtml(c.feature)}</td>
                            <td><code>${escapeHtml((c.rule_ids || []).join(", "))}</code></td>
                            <td>${escapeHtml(c.reason)}</td>
                            <td>${escapeHtml(recText)}</td>
                        </tr>
                    `;
                }).join("");
                const unknownHtml = latest.unknown_rule_ids.map(id => `
                    <tr>
                        <td><span class="badge badge-gray">unknown</span></td>
                        <td>—</td>
                        <td><code>${escapeHtml(id)}</code></td>
                        <td>Unsupported feature or operator</td>
                        <td>Edit or disable rule</td>
                    </tr>
                `).join("");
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
                device: "cpu"
            })
        });
        appState.selectedJobId = job.id;
        appState.selectedJobDetail = job;
        showToast(`Queued generation job ${job.id}`, "success");
        await refreshAllData();
        startJobPolling(job.id);
    } catch (error) {
        showToast(`Generation blocked: ${error.message}`, "error");
    } finally {
        if (btn) btn.disabled = false;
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
                } else {
                    showToast(`Job ${detail.id} ${detail.status}: ${detail.error_message || ""}`, "error");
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
        }
    } catch (error) {
        showToast(`Could not load job ${jobId}: ${error.message}`, "error");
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
        const dotColor = job.status === "completed" ? "var(--success)" : job.status === "failed" ? "var(--danger)" : "var(--primary)";
        badge.innerHTML = `<span class="status-dot" style="background:${dotColor}"></span>${escapeHtml(job.status.toUpperCase())} · ${escapeHtml(job.progress_message)}`;
    }

    const cfg = job.config || {};
    const res = job.result || null;
    const report = job.report || (res ? res.summary : null) || null;
    const avail = Array.isArray(job.available_artifacts) ? job.available_artifacts : [];
    const artifactLabels = {
        baseline: "Download Baseline CSV",
        repaired: "Download Repaired CSV",
        acl: "Download ACL CSV",
        acl_repaired: "Download ACL Repaired CSV",
        report: "Comparison Report JSON",
        config: "Configuration JSON",
        scaler: "Scaler JSON"
    };

    const softInfo = report && report.configured_soft_rules ? report.configured_soft_rules : null;
    const logicalInfo = report && report.logical_training ? report.logical_training : null;

    container.innerHTML = `
        <div class="job-summary-grid">
            <div class="validation-stat">
                <div class="validation-stat-label">Job ID / Dataset</div>
                <div class="validation-stat-value"><code>${escapeHtml(job.id)}</code><br/><span style="font-weight:400;font-size:12px;">${escapeHtml(cfg.dataset_filename || job.dataset_id)}</span></div>
            </div>
            <div class="validation-stat">
                <div class="validation-stat-label">Configuration</div>
                <div class="validation-stat-value" style="font-size:12px;font-weight:500;">epochs=${escapeHtml(cfg.epochs)} · seq=${escapeHtml(cfg.sequence_length)} · hidden=${escapeHtml(cfg.hidden_dim)}<br/>skip=${escapeHtml(cfg.recovery_input_skip)} · device=${escapeHtml(cfg.device || "cpu")}</div>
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

        ${job.error_message ? `<div class="error-banner">${escapeHtml(job.error_message)}</div>` : ""}

        ${res ? `
            <div class="job-summary-grid">
                <div class="validation-stat">
                    <div class="validation-stat-label">Generated Sequences / Timepoints</div>
                    <div class="validation-stat-value">${escapeHtml(res.generated_sequences)} × ${escapeHtml(res.sequence_length)} = ${escapeHtml(res.generated_timepoints)}</div>
                </div>
                <div class="validation-stat">
                    <div class="validation-stat-label">OHLCV Violations (Base → Repaired)</div>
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
        ` : ""}

        ${job.log_text ? `<div class="job-log-box">${escapeHtml(job.log_text)}</div>` : ""}
    `;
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
                    <span class="status status-success">${escapeHtml(r.kind)}</span>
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
            jobsBody.innerHTML = appState.jobs.map(j => `
                <tr>
                    <td><code>${escapeHtml(j.id)}</code></td>
                    <td><code>${escapeHtml(j.dataset_id.slice(0, 12))}</code></td>
                    <td><span class="status ${j.status === "completed" ? "status-success" : j.status === "failed" ? "status-danger" : "status-info"}">${escapeHtml(j.status)}</span></td>
                    <td>${escapeHtml(j.progress_pct)}% (${escapeHtml(j.progress_message)})</td>
                    <td>${escapeHtml(new Date(j.created_at).toLocaleString())}</td>
                    <td><button class="btn btn-ghost btn-sm" onclick="inspectGenerationJob('${escapeHtml(j.id)}')">Inspect</button></td>
                </tr>
            `).join("");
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
            demoBadge.className = "badge badge-green";
            demoBadge.textContent = `${detail.id} · Completed`;

            demoBody.innerHTML = `
                <div class="job-summary-grid">
                    <div class="validation-stat">
                        <div class="validation-stat-label">Dataset / Sequences</div>
                        <div class="validation-stat-value">${escapeHtml(detail.config?.dataset_filename || detail.dataset_id)} (${escapeHtml(res.generated_sequences)} × ${escapeHtml(res.sequence_length)})</div>
                    </div>
                    <div class="validation-stat">
                        <div class="validation-stat-label">OHLCV Violations (Base → Repaired)</div>
                        <div class="validation-stat-value">${escapeHtml(res.baseline_violations)} → ${escapeHtml(res.repaired_violations)}</div>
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
                    options: { responsive: true }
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
            }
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
            }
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
            }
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
