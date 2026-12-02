/* ===================================
   ACL-TSG Dashboard
   SCRIPT PART 1 OF 3
=================================== */

document.addEventListener("DOMContentLoaded", () => {

    initLoadingScreen();
    initNavigation();
    initTheme();
    initSidebar();
    initSettingsTabs();
    initCounters();

});

/* ===================================
   GLOBAL VARIABLES
=================================== */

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

/* ===================================
   LOADING SCREEN
=================================== */

function initLoadingScreen() {

    const screen = document.getElementById("loading-screen");
    const bar = document.getElementById("loading-bar");
    const text = document.getElementById("loading-text");

    if (!screen) return;

    const messages = [
        "Initializing engine...",
        "Loading datasets...",
        "Preparing dashboard...",
        "Building charts...",
        "Almost ready..."
    ];

    let progress = 0;
    let msgIndex = 0;

    const interval = setInterval(() => {

        progress += 5;

        if(bar){
            bar.style.width = progress + "%";
        }

        if(progress % 20 === 0 && text){
            text.textContent =
            messages[msgIndex % messages.length];
            msgIndex++;
        }

        if(progress >= 100){

            clearInterval(interval);

            setTimeout(() => {

                screen.style.opacity = "0";

                setTimeout(() => {
                    screen.style.display = "none";
                },500);

            },300);

        }

    },80);

}

/* ===================================
   PAGE NAVIGATION
=================================== */

function initNavigation(){

    const navItems =
    document.querySelectorAll(".nav-item");

    navItems.forEach(item => {

        item.addEventListener("click",(e)=>{

            e.preventDefault();

            const page =
            item.dataset.page;

            navigateTo(page);

        });

    });

}

function navigateTo(page){

    if(!pages.includes(page)) return;

    currentPage = page;

    document
    .querySelectorAll(".page")
    .forEach(p=>{

        p.classList.add("hidden");

    });

    const target =
    document.getElementById(
    `page-${page}`
    );

    if(target){
        target.classList.remove("hidden");
    }

    document
    .querySelectorAll(".nav-item")
    .forEach(nav=>{

        nav.classList.remove("active");

        if(nav.dataset.page === page){
            nav.classList.add("active");
        }

    });

    updateBreadcrumb(page);

}

function updateBreadcrumb(page){

    const breadcrumb =
    document.getElementById(
    "breadcrumb-page"
    );

    if(!breadcrumb) return;

    const title =
    page.charAt(0).toUpperCase() +
    page.slice(1);

    breadcrumb.textContent = title;

}

/* ===================================
   SIDEBAR
=================================== */

function initSidebar(){

    const toggle =
    document.getElementById(
    "sidebar-toggle"
    );

    const sidebar =
    document.getElementById(
    "sidebar"
    );

    const wrapper =
    document.querySelector(
    ".main-wrapper"
    );

    if(toggle){

        toggle.addEventListener(
        "click",
        ()=>{

            sidebar.classList.toggle(
            "collapsed"
            );

            wrapper.classList.toggle(
            "expanded"
            );

        });

    }

    const mobileBtn =
    document.getElementById(
    "mobile-menu-btn"
    );

    if(mobileBtn){

        mobileBtn.addEventListener(
        "click",
        ()=>{

            sidebar.classList.toggle(
            "mobile-open"
            );

        });

    }

}

/* ===================================
   THEME SYSTEM
=================================== */

function initTheme(){

    const btn =
    document.getElementById(
    "theme-toggle"
    );

    const html =
    document.documentElement;

    const savedTheme =
    localStorage.getItem("theme");

    if(savedTheme){

        html.setAttribute(
        "data-theme",
        savedTheme
        );

    }

    updateThemeIcons();

    if(btn){

        btn.addEventListener(
        "click",
        ()=>{

            const current =
            html.getAttribute(
            "data-theme"
            );

            const next =
            current === "dark"
            ? "light"
            : "dark";

            html.setAttribute(
            "data-theme",
            next
            );

            localStorage.setItem(
            "theme",
            next
            );

            updateThemeIcons();

            showToast(
            `Theme changed to ${next}`,
            "success"
            );

        });

    }

}

function updateThemeIcons(){

    const dark =
    document.documentElement
    .getAttribute("data-theme")
    === "dark";

    const sun =
    document.querySelector(
    ".icon-sun"
    );

    const moon =
    document.querySelector(
    ".icon-moon"
    );

    if(!sun || !moon) return;

    if(dark){

        sun.classList.add("hidden");
        moon.classList.remove("hidden");

    }else{

        moon.classList.add("hidden");
        sun.classList.remove("hidden");

    }

}

function handleDarkModeToggle(el){

    const html =
    document.documentElement;

    if(el.checked){

        html.setAttribute(
        "data-theme",
        "dark"
        );

    }else{

        html.setAttribute(
        "data-theme",
        "light"
        );

    }

    updateThemeIcons();

}

/* ===================================
   SETTINGS TABS
=================================== */

function initSettingsTabs(){

    const tabs =
    document.querySelectorAll(
    ".settings-tab"
    );

    tabs.forEach(tab=>{

        tab.addEventListener(
        "click",
        ()=>{

            tabs.forEach(t=>
                t.classList.remove("active")
            );

            tab.classList.add("active");

            const target =
            tab.dataset.settingsTab;

            document
            .querySelectorAll(
            ".settings-panel"
            )
            .forEach(panel=>
                panel.classList.remove(
                "active"
                )
            );

            const panel =
            document.getElementById(
            `settings-${target}`
            );

            if(panel){
                panel.classList.add(
                "active"
                );
            }

        });

    });

}

/* ===================================
   KPI COUNTERS
=================================== */

function initCounters(){

    const counters =
    document.querySelectorAll(
    ".kpi-value"
    );

    counters.forEach(counter=>{

        const target =
        parseInt(
        counter.dataset.target || 0
        );

        const suffix =
        counter.dataset.suffix || "";

        animateCounter(
        counter,
        target,
        suffix
        );

    });

}

function animateCounter(
element,
target,
suffix=""
){

    let current = 0;

    const increment =
    Math.max(
    1,
    Math.floor(target/100)
    );

    const interval =
    setInterval(()=>{

        current += increment;

        if(current >= target){

            current = target;

            clearInterval(interval);

        }

        element.textContent =
        current + suffix;

    },20);

}

/* ===================================
   TOAST SYSTEM
=================================== */

function showToast(
message,
type="info"
){

    const container =
    document.getElementById(
    "toast-container"
    );

    if(!container) return;

    const toast =
    document.createElement("div");

    toast.className =
    `toast toast-${type}`;

    toast.innerHTML = `
        <strong>${type.toUpperCase()}</strong>
        <div>${message}</div>
    `;

    container.appendChild(
    toast
    );

    setTimeout(()=>{

        toast.style.opacity="0";

        setTimeout(()=>{

            toast.remove();

        },500);

    },3000);

}

/* ===================================
   MODAL SYSTEM
=================================== */

function openModal(
title,
content
){

    const overlay =
    document.getElementById(
    "modal-overlay"
    );

    const modalTitle =
    document.getElementById(
    "modal-title"
    );

    const modalBody =
    document.getElementById(
    "modal-body"
    );

    if(!overlay) return;

    modalTitle.textContent =
    title;

    modalBody.innerHTML =
    content;

    overlay.style.display =
    "flex";

}

function closeModal(){

    const overlay =
    document.getElementById(
    "modal-overlay"
    );

    if(overlay){

        overlay.style.display =
        "none";

    }

}

document.addEventListener(
"click",
(e)=>{

    if(
        e.target.id ===
        "modal-close"
    ){
        closeModal();
    }

    if(
        e.target.id ===
        "modal-cancel"
    ){
        closeModal();
    }

});
/* ===================================
   SCRIPT PART 2 OF 3
   Dashboard + Dataset + Rules
   + Conflict Detection
=================================== */

document.addEventListener(
"DOMContentLoaded",
()=>{

    initDashboardData();
    initDatasetPage();
    initRulesPage();
    initConflictPage();

});

/* ===================================
   DASHBOARD DATA
=================================== */

function initDashboardData(){

    populateActivityTable();

    setTimeout(()=>{

        createDashboardCharts();

    },500);

}

function populateActivityTable(){

    const tbody =
    document.getElementById(
    "activity-table-body"
    );

    if(!tbody) return;

    const rows = [

        ["Generation Run","ECG_Cardiac.csv","Completed","6","1","2 min ago"],
        ["Dataset Upload","Stock_Q3.csv","Uploaded","-","0","10 min ago"],
        ["Conflict Scan","Weather.csv","Completed","12","4","20 min ago"],
        ["Training Session","IoT_Data.csv","Running","8","2","35 min ago"],
        ["Generation Run","EEG_Brain.csv","Completed","10","0","1 hr ago"]

    ];

    tbody.innerHTML = "";

    rows.forEach(row=>{

        tbody.innerHTML += `
        <tr>
            <td>${row[0]}</td>
            <td>${row[1]}</td>
            <td>
                <span class="status status-success">
                ${row[2]}
                </span>
            </td>
            <td>${row[3]}</td>
            <td>${row[4]}</td>
            <td>${row[5]}</td>
            <td>
                <button class="btn btn-ghost">
                    View
                </button>
            </td>
        </tr>
        `;

    });

}

/* ===================================
   CHARTS
=================================== */

function createDashboardCharts(){

    if(typeof Chart === "undefined"){
        return;
    }

    createRealSyntheticChart();
    createConflictSeverityChart();
    createRuleSatisfactionChart();

}

function createRealSyntheticChart(){

    const canvas =
    document.getElementById(
    "realSyntheticChart"
    );

    if(!canvas) return;

    new Chart(canvas,{

        type:"line",

        data:{
            labels:[
                "Mon","Tue","Wed",
                "Thu","Fri","Sat","Sun"
            ],
            datasets:[
            {
                label:"Real",
                data:[40,45,48,50,60,55,70],
                borderWidth:3
            },
            {
                label:"Synthetic",
                data:[38,42,47,48,58,54,68],
                borderWidth:3
            }]
        },

        options:{
            responsive:true,
            maintainAspectRatio:false
        }

    });

}

function createConflictSeverityChart(){

    const canvas =
    document.getElementById(
    "conflictSeverityChart"
    );

    if(!canvas) return;

    new Chart(canvas,{

        type:"doughnut",

        data:{
            labels:[
                "Low",
                "Medium",
                "High",
                "Critical"
            ],
            datasets:[{
                data:[12,41,33,14]
            }]
        }

    });

}

function createRuleSatisfactionChart(){

    const canvas =
    document.getElementById(
    "ruleSatisfactionChart"
    );

    if(!canvas) return;

    new Chart(canvas,{

        type:"bar",

        data:{
            labels:[
                "Smooth",
                "Trend",
                "Spike",
                "Range",
                "Periodicity"
            ],
            datasets:[{
                label:"Satisfaction %",
                data:[
                    95,
                    88,
                    91,
                    97,
                    84
                ]
            }]
        }

    });

}

/* ===================================
   DATASET PAGE
=================================== */

function initDatasetPage(){

    initDropZone();
    populateColumnAnalysis();
    populatePreviewTable();

}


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

        showToast("Uploading and analyzing dataset...", "info");

        try {
            const response = await fetch(
                "http://127.0.0.1:8000/api/datasets/upload",
                {
                    method: "POST",
                    body: formData
                }
            );

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.detail || "Upload failed");
            }

            showToast(
                `${result.filename}: ${result.rows} rows, ${result.columns_count} columns, ${result.missing_values} missing values`,
                "success"
            );

            console.log("Dataset analysis:", result);

        } catch (error) {
            console.error("Upload error:", error);
            showToast(error.message, "error");
        }
    }

    zone.addEventListener("dragover", event => {
        event.preventDefault();
        zone.classList.add("dragging");
    });

    zone.addEventListener("dragleave", () => {
        zone.classList.remove("dragging");
    });

    zone.addEventListener("drop", event => {
        event.preventDefault();
        zone.classList.remove("dragging");
        uploadFile(event.dataTransfer.files[0]);
    });

    input.addEventListener("change", () => {
        uploadFile(input.files[0]);
    });
}


function populatePreviewTable(){

    const tbody =
    document.getElementById(
    "preview-table-body"
    );

    if(!tbody) return;

    for(let i=1;i<=10;i++){

        tbody.innerHTML += `
        <tr>
            <td>2025-01-${i}</td>
            <td>${rand(10,100)}</td>
            <td>${rand(20,120)}</td>
            <td>${rand(5,80)}</td>
            <td>A</td>
            <td>${rand(1,50)}</td>
            <td>${rand(0,10)}</td>
            <td>Normal</td>
        </tr>
        `;

    }

}

/* ===================================
   RULES PAGE
=================================== */

function initRulesPage(){

    const grid =
    document.getElementById(
    "rules-grid"
    );

    if(!grid) return;

    const rules = [

        "Smoothness Rule",
        "Rare Event Rule",
        "Trend Consistency",
        "Range Constraint",
        "Periodicity Rule",
        "Custom Rule"

    ];

    rules.forEach(rule=>{

        grid.innerHTML += `

        <div class="rule-card">

            <div class="rule-header">

                <div class="rule-title">
                ${rule}
                </div>

                <label class="toggle-switch">
                <input type="checkbox" checked>
                <span class="toggle-knob"></span>
                </label>

            </div>

            <p class="rule-description">
            Controls logic behaviour for generation.
            </p>

            <div class="slider-group">
                <input type="range"
                min="0"
                max="100"
                value="75">
                <span>75%</span>
            </div>

        </div>

        `;

    });

}

/* ===================================
   CONFLICT PAGE
=================================== */

function initConflictPage(){

    createHeatmap();
    populateConflictTable();

}

function createHeatmap(){

    const container =
    document.getElementById(
    "heatmap-container"
    );

    if(!container) return;

    for(let i=0;i<25;i++){

        const cell =
        document.createElement("div");

        cell.className =
        "heatmap-cell";

        const intensity =
        Math.random();

        cell.style.background =
        `rgba(239,68,68,${intensity})`;

        container.appendChild(
        cell
        );

    }

}

function populateConflictTable(){

    const tbody =
    document.getElementById(
    "conflict-table-body"
    );

    if(!tbody) return;

    const data = [

        ["Smooth","Spike","92","Critical"],
        ["Trend","Range","84","High"],
        ["Periodic","Noise","73","Medium"],
        ["Smooth","Trend","66","Medium"]

    ];

    data.forEach(row=>{

        tbody.innerHTML += `
        <tr>
            <td>${row[0]}</td>
            <td>${row[1]}</td>
            <td>${row[2]}%</td>
            <td>${row[3]}</td>
            <td>Constraint</td>
            <td>Open</td>
            <td>
              <button class="btn btn-primary">
              Resolve
              </button>
            </td>
        </tr>
        `;

    });

}

/* ===================================
   HELPERS
=================================== */

function rand(min,max){

    return Math.floor(
    Math.random() *
    (max-min+1)
    ) + min;

}
/* ===================================
   SCRIPT PART 3 OF 3
   Generator + Analytics +
   Experiments + Downloads
=================================== */

let generationInterval = null;
let generationRunning = false;

/* ===================================
   GENERATOR
=================================== */

document.addEventListener(
"DOMContentLoaded",
()=>{

    initGeneratorPage();
    initAnalyticsPage();
    initExperimentsPage();

});

function initGeneratorPage(){

    populateActiveRules();
    initGeneratedChart();

}

function populateActiveRules(){

    const list =
    document.getElementById(
    "active-rules-list"
    );

    if(!list) return;

    const rules = [

        "Smoothness Rule",
        "Trend Consistency",
        "Rare Event Rule",
        "Range Constraint",
        "Periodicity Rule",
        "Custom Rule"

    ];

    rules.forEach(rule=>{

        list.innerHTML += `
        <div class="active-rule">
            <span>${rule}</span>
            <span class="status status-success">
                Enabled
            </span>
        </div>
        `;

    });

}

function startGeneration(){

    if(generationRunning) return;

    generationRunning = true;

    const bar =
    document.getElementById(
    "gen-progress-bar"
    );

    const pct =
    document.getElementById(
    "gen-progress-pct"
    );

    const text =
    document.getElementById(
    "gen-progress-text"
    );

    const stopBtn =
    document.getElementById(
    "stop-btn"
    );

    stopBtn.disabled = false;

    let progress = 0;

    generationInterval =
    setInterval(()=>{

        progress += 2;

        if(bar){
            bar.style.width =
            progress + "%";
        }

        if(pct){
            pct.textContent =
            progress + "%";
        }

        if(text){
            text.textContent =
            "Generating synthetic data...";
        }

        updateGeneratorMetrics(
        progress
        );

        if(progress >= 100){

            clearInterval(
            generationInterval
            );

            generationRunning = false;

            showToast(
            "Generation completed!",
            "success"
            );

            generateSequenceData();

        }

    },100);

}

function stopGeneration(){

    generationRunning = false;

    clearInterval(
    generationInterval
    );

    showToast(
    "Generation stopped",
    "warning"
    );

}

function resetGenerator(){

    document.getElementById(
    "gen-progress-bar"
    ).style.width = "0%";

    document.getElementById(
    "gen-progress-pct"
    ).textContent = "0%";

    document.getElementById(
    "gen-progress-text"
    ).textContent =
    "Awaiting input parameters";

    showToast(
    "Generator reset",
    "info"
    );

}

function updateGeneratorMetrics(
progress
){

    const time =
    document.getElementById(
    "gm-time"
    );

    const loss =
    document.getElementById(
    "gm-loss"
    );

    const score =
    document.getElementById(
    "gm-score"
    );

    const compliance =
    document.getElementById(
    "gm-compliance"
    );

    if(time)
    time.textContent =
    (progress / 5).toFixed(1);

    if(loss)
    loss.textContent =
    (1 - progress / 100)
    .toFixed(3);

    if(score)
    score.textContent =
    (50 + progress / 2)
    .toFixed(1);

    if(compliance)
    compliance.textContent =
    (70 + progress / 3)
    .toFixed(0) + "%";

}

/* ===================================
   GENERATED CHART
=================================== */

let generatedChart = null;

function initGeneratedChart(){

    const canvas =
    document.getElementById(
    "generatedChart"
    );

    if(!canvas ||
       typeof Chart==="undefined")
    return;

    generatedChart =
    new Chart(canvas,{

        type:"line",

        data:{
            labels:[],
            datasets:[{
                label:
                "Generated Sequence",
                data:[]
            }]
        }

    });

}

function generateSequenceData(){

    if(!generatedChart) return;

    const labels = [];
    const values = [];

    for(let i=0;i<100;i++){

        labels.push(i);

        values.push(
            50 +
            Math.sin(i/8)*20 +
            Math.random()*10
        );

    }

    generatedChart.data.labels =
    labels;

    generatedChart.data.datasets[0]
    .data = values;

    generatedChart.update();

}

/* ===================================
   DOWNLOADS
=================================== */

function downloadCSV(){

    const rows = [];

    rows.push("x,value");

    for(let i=0;i<100;i++){

        rows.push(
        `${i},${Math.random()*100}`
        );

    }

    const blob =
    new Blob(
    [rows.join("\n")],
    {type:"text/csv"}
    );

    triggerDownload(
    blob,
    "generated.csv"
    );

}

function downloadJSON(){

    const data = [];

    for(let i=0;i<100;i++){

        data.push({

            x:i,
            value:
            Math.random()*100

        });

    }

    const blob =
    new Blob(
    [JSON.stringify(data,null,2)],
    {
        type:"application/json"
    });

    triggerDownload(
    blob,
    "generated.json"
    );

}

function triggerDownload(
blob,
filename
){

    const url =
    URL.createObjectURL(blob);

    const a =
    document.createElement("a");

    a.href = url;
    a.download = filename;

    a.click();

    URL.revokeObjectURL(url);

}

function saveExperiment(){

    showToast(
    "Experiment saved",
    "success"
    );

}

/* ===================================
   ANALYTICS
=================================== */

function initAnalyticsPage(){

    createLossCurve();
    createDistributionChart();
    createConstraintChart();
    createAccuracyTrend();

}

function createLossCurve(){

    createSimpleChart(
    "lossCurveChart",
    "line",
    [1,.9,.8,.7,.6,.5,.45,.4]
    );

}

function createDistributionChart(){

    createSimpleChart(
    "distributionChart",
    "bar",
    [90,88,91,94]
    );

}

function createConstraintChart(){

    createSimpleChart(
    "constraintChart",
    "line",
    [80,82,85,88,90,93]
    );

}

function createAccuracyTrend(){

    createSimpleChart(
    "accuracyTrendChart",
    "line",
    [70,74,78,82,86,90,94]
    );

}

function createSimpleChart(
id,
type,
values
){

    const canvas =
    document.getElementById(id);

    if(!canvas ||
       typeof Chart==="undefined")
    return;

    new Chart(canvas,{

        type:type,

        data:{
            labels:
            values.map((_,i)=>
            i+1),
            datasets:[{
                data:values
            }]
        }

    });

}

/* ===================================
   EXPERIMENTS
=================================== */

function initExperimentsPage(){

    populateExperiments();
    createPerformanceComparison();

}

function populateExperiments(){

    const grid =
    document.getElementById(
    "experiment-grid"
    );

    if(!grid) return;

    const experiments = [

        {
            name:"ECG Run #12",
            score:"92%"
        },
        {
            name:"Stock Run #4",
            score:"89%"
        },
        {
            name:"IoT Run #7",
            score:"95%"
        }

    ];

    experiments.forEach(exp=>{

        grid.innerHTML += `

        <div class="experiment-card">

            <div class="experiment-title">
                ${exp.name}
            </div>

            <div class="experiment-meta">
                Quality Score:
                ${exp.score}
            </div>

            <button
            class="btn btn-primary mt-16">

                View Details

            </button>

        </div>

        `;

    });

}

function createPerformanceComparison(){

    createSimpleChart(
    "perfComparisonChart",
    "bar",
    [92,89,95]
    );

}

/* ===================================
   EXTRA FUNCTIONS
=================================== */

function switchGenView(view){

    showToast(
    `Switched to ${view} view`,
    "info"
    );

}

function toggleApiKey(){

    const input =
    document.getElementById(
    "api-key-input"
    );

    if(!input) return;

    input.type =
    input.type === "password"
    ? "text"
    : "password";

}

function openAddRuleModal(){

    openModal(
    "Add Custom Rule",
    `
    <p>Create a new
    constraint rule.</p>

    <input
    class="form-input"
    placeholder="Rule Name"
    />
    `
    );

}