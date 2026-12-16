// frontend/app.js — Maya Glass-Box Analytical Workstation
const API_BASE_URL = window.location.origin.startsWith('http') && window.location.port === '8000'
    ? window.location.origin
    : 'http://localhost:8000';

let currentThreadId = localStorage.getItem('maya_thread_id');
if (!currentThreadId) {
    currentThreadId = crypto.randomUUID();
    localStorage.setItem('maya_thread_id', currentThreadId);
}

const AppState = {
    threadId: currentThreadId,
    mode: 'upload',
    auditLog: JSON.parse(localStorage.getItem('maya_audit_log') || '[]'),
    renderedCharts: new Set()
};

// DOM Elements
const chatHistory = document.getElementById('chat-history');
const uploadForm = document.getElementById('upload-form');
const chatForm = document.getElementById('chat-form');
const fileInput = document.getElementById('file-input');
const uploadInstruction = document.getElementById('upload-instruction');
const chatInput = document.getElementById('chat-input');
const loadingIndicator = document.getElementById('loading-indicator');
const pipelineStatus = document.getElementById('pipeline-status');
const llmBadge = document.getElementById('llm-badge');
const autonomySelect = document.getElementById('autonomy-select');
const activeSkillsBar = document.getElementById('active-skills-bar');
const sideRows = document.getElementById('side-rows');
const sideCols = document.getElementById('side-cols');
const sideMb = document.getElementById('side-mb');
const tabStats = document.getElementById('tab-stats');
const tabModel = document.getElementById('tab-model');
const tabCharts = document.getElementById('tab-charts');
const tabArtifacts = document.getElementById('tab-artifacts');
const tabEDA = document.getElementById('tab-eda');
const statsContainer = document.getElementById('stats-container');
const modelContainer = document.getElementById('model-container');
const modelDashboardBody = document.getElementById('model-dashboard-body');
const chartContainer = document.getElementById('chart-container');
const artifactsContainer = document.getElementById('artifacts-container');
const edaContainer = document.getElementById('eda-container');
const edaFrame = document.getElementById('eda-frame');
const workspaceEmpty = document.getElementById('workspace-empty');
const downloadBtn = document.getElementById('download-btn');
const newSessionBtn = document.getElementById('new-session-btn');
const statsOverview = document.getElementById('stats-overview');
const statsColumns = document.getElementById('stats-columns');
const previewThead = document.getElementById('preview-thead');
const previewTbody = document.getElementById('preview-tbody');
const previewContainer = document.getElementById('data-preview-container');
const previewSourceBadge = document.getElementById('preview-source-badge');
const notebookContent = document.getElementById('notebook-content');
const artifactsList = document.getElementById('artifacts-list');

marked.setOptions({ breaks: true, gfm: true });

// Quick-start suggestion chips
document.querySelectorAll('.sug-chip').forEach(btn => {
    btn.addEventListener('click', () => {
        const text = btn.textContent.trim();
        if (AppState.mode === 'upload') {
            uploadInstruction.value = text;
            uploadInstruction.focus();
        } else {
            chatInput.value = text;
            chatInput.focus();
        }
    });
});

// Check backend health & active LLM + restore persisted session on reload
(async function initApp() {
    try {
        const r = await fetch(`${API_BASE_URL}/health`);
        if (r.ok) {
            const h = await r.json();
            llmBadge.textContent = `${h.llm.provider}: ${h.llm.analyst_model}`;
        }
    } catch {
        llmBadge.textContent = 'Backend offline';
        llmBadge.className = 'text-[10px] bg-red-900 text-red-200 px-2 py-0.5 rounded font-mono';
        return;
    }
    await restoreSessionIfExists();
})();

async function restoreSessionIfExists() {
    try {
        const r = await fetch(`${API_BASE_URL}/state/${encodeURIComponent(AppState.threadId)}`);
        if (!r.ok) return;
        const st = await r.json();
        if (st.status === 'not_found') return;

        if (st.loaded_skills) renderActiveSkills(st.loaded_skills);
        if (st.notebook) renderNotebook(st.notebook);
        if (st.artifacts) renderArtifacts(st.artifacts);
        if (typeof st.storage_mb === 'number' && sideMb) sideMb.textContent = st.storage_mb.toFixed(1);

        if (Array.isArray(st.messages) && st.messages.length > 0) {
            chatHistory.innerHTML = '';
            st.messages.forEach(m => addMessage(m.role === 'user' ? 'user' : 'ai', m.content, m.role !== 'user'));
        } else if (st.final_response) {
            addMessage('ai', st.final_response, true);
        }

        if (Array.isArray(st.plots)) {
            st.plots.forEach(url => renderChartInWorkspace(url, false));
        }

        await updateAuditAndStats('Session Restored');
        await refreshModelDashboard();

        if (st.status === 'paused') {
            addClarificationCard(st.clarification || { question: 'Please clarify how to proceed.' });
            setMode('resume');
            pipelineStatus.textContent = 'Status: Awaiting Clarification';
        } else {
            setMode('chat');
            pipelineStatus.textContent = 'Status: Restored';
        }
    } catch (e) {
        console.debug('No previous session restored:', e);
    }
}

function addMessage(sender, text, isMarkdown = false) {
    const msgDiv = document.createElement('div');
    if (sender === 'user') {
        msgDiv.className = 'message user-msg bg-slate-900 text-white p-3 rounded-lg text-sm self-end ml-auto max-w-[85%] shadow-sm';
        msgDiv.textContent = text;
    } else if (sender === 'error') {
        msgDiv.className = 'message error-msg bg-red-50 text-red-700 border border-red-200 p-3 rounded-lg text-sm max-w-[90%]';
        msgDiv.textContent = `Error: ${text}`;
    } else {
        msgDiv.className = 'message ai-msg bg-white border border-gray-200 p-3 rounded-lg text-sm text-gray-800 shadow-sm max-w-[95%]';
        msgDiv.innerHTML = isMarkdown ? marked.parse(text) : text;
    }
    chatHistory.appendChild(msgDiv);
    chatHistory.scrollTop = chatHistory.scrollHeight;
    return msgDiv;
}

function addClarificationCard(clarification) {
    const card = document.createElement('div');
    card.className = 'message ai-msg bg-amber-50 border border-amber-300 p-4 rounded-lg text-sm text-slate-800 shadow-sm space-y-3';

    let html = `<div class="text-xs font-black text-amber-800 uppercase tracking-wider">Maya Clarification &amp; Ideal Recommendation</div>`;
    html += `<div class="font-semibold text-slate-900">${clarification.question || 'Please clarify:'}</div>`;
    if (clarification.evidence) {
        html += `<div class="text-xs text-slate-600 bg-white/80 p-2 rounded border border-amber-200"><strong>Observed Evidence:</strong> ${clarification.evidence}</div>`;
    }
    const idealRec = clarification.ideal_recommendation || clarification.recommended_default || '';
    if (idealRec) {
        html += `<div class="text-xs text-emerald-900 bg-emerald-50 p-2 rounded border border-emerald-200"><strong>Ideal Recommendation:</strong> ${idealRec}</div>`;
    }
    card.innerHTML = html;

    const btnWrap = document.createElement('div');
    btnWrap.className = 'flex flex-wrap gap-2 pt-1';

    const opts = Array.isArray(clarification.options) ? clarification.options : [];
    opts.forEach(opt => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'text-xs bg-white hover:bg-indigo-600 hover:text-white text-slate-800 border border-slate-300 px-3 py-1.5 rounded font-medium transition';
        btn.textContent = opt;
        btn.onclick = () => submitResume(opt);
        btnWrap.appendChild(btn);
    });

    if (idealRec) {
        const defBtn = document.createElement('button');
        defBtn.type = 'button';
        defBtn.className = 'text-xs bg-emerald-600 hover:bg-emerald-700 text-white px-3 py-1.5 rounded font-bold transition';
        defBtn.textContent = `Accept Ideal Recommendation`;
        defBtn.onclick = () => submitResume(idealRec);
        btnWrap.appendChild(defBtn);
    }

    if (btnWrap.children.length > 0) card.appendChild(btnWrap);
    chatHistory.appendChild(card);
    chatHistory.scrollTop = chatHistory.scrollHeight;
}

function setLoading(isLoading, statusText = 'Processing...') {
    if (isLoading) {
        loadingIndicator.classList.remove('hidden');
        uploadForm.querySelector('button').disabled = true;
        if (chatForm) chatForm.querySelector('button').disabled = true;
    } else {
        loadingIndicator.classList.add('hidden');
        uploadForm.querySelector('button').disabled = false;
        if (chatForm) chatForm.querySelector('button').disabled = false;
    }
    pipelineStatus.textContent = `Status: ${isLoading ? statusText : 'Idle'}`;
}

fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) {
        let html = `
            <div class="bg-white p-6 rounded-xl shadow-sm border border-gray-200 w-full max-w-2xl mx-auto mt-10">
                <h3 class="font-bold text-slate-700 mb-4 uppercase text-xs tracking-wider">Staged Files (${fileInput.files.length})</h3>
                <ul class="space-y-2">`;
        for (let i = 0; i < fileInput.files.length; i++) {
            const sizeKB = (fileInput.files[i].size / 1024).toFixed(1);
            html += `<li class="flex justify-between items-center text-sm font-mono bg-slate-50 p-3 rounded border border-slate-100">
                <span class="text-indigo-700 font-bold">📄 ${fileInput.files[i].name}</span>
                <span class="text-slate-400 text-xs">${sizeKB} KB</span>
            </li>`;
        }
        html += `</ul></div>`;
        workspaceEmpty.innerHTML = html;
    }
});

async function updateAuditAndStats(stepName) {
    try {
        const res = await fetch(`${API_BASE_URL}/statistics?thread_id=${encodeURIComponent(AppState.threadId)}`);
        const stats = await res.json();
        if (res.ok) {
            if (stepName) {
                AppState.auditLog.push({
                    step: stepName,
                    rows: stats.total_rows,
                    cols: stats.total_columns,
                    timestamp: new Date().toLocaleTimeString()
                });
                localStorage.setItem('maya_audit_log', JSON.stringify(AppState.auditLog.slice(-20)));
            }
            if (sideRows) sideRows.textContent = stats.total_rows.toLocaleString();
            if (sideCols) sideCols.textContent = stats.total_columns;
            if (sideMb && typeof stats.storage_mb === 'number') sideMb.textContent = stats.storage_mb.toFixed(1);
            if (previewSourceBadge && stats.source_file) previewSourceBadge.textContent = stats.source_file;
            renderAuditTrail();
            renderDataPreview(stats.sample_data);
            renderStatsCards(stats);
            if (stats.artifacts) renderArtifacts(stats.artifacts);
        }
    } catch (e) { console.debug('Stats update skipped:', e); }
}

async function refreshModelDashboard() {
    if (!modelDashboardBody) return;
    try {
        const res = await fetch(`${API_BASE_URL}/model-report?thread_id=${encodeURIComponent(AppState.threadId)}`);
        if (!res.ok) return;
        const rep = await res.json();
        renderModelDashboard(rep);
        if (tabModel) tabModel.classList.add('text-indigo-600');
    } catch (e) {
        console.debug('Model report fetch skipped:', e);
    }
}

function renderModelDashboard(rep) {
    const metrics = rep.holdout_metrics || {};
    const scalarMetrics = Object.entries(metrics).filter(([, v]) => typeof v === 'number' || typeof v === 'string');
    const fiEntries = Object.entries(rep.feature_importance || {}).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 10);

    let html = `
        <div class="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-gray-200">
            <div>
                <div class="text-xs font-mono uppercase tracking-wider text-indigo-600 font-bold">${rep.task || 'ML Pipeline'} · ${rep.model_type || 'Pipeline'}</div>
                <h2 class="text-xl font-bold text-slate-900 mt-0.5">${rep.model_name || 'Trained Model'}</h2>
            </div>
            ${rep.model_url ? `<a href="${API_BASE_URL}${rep.model_url}" target="_blank" class="bg-slate-900 hover:bg-slate-800 text-white text-xs font-bold px-3 py-1.5 rounded transition">⬇ Download .joblib</a>` : ''}
        </div>`;

    if (scalarMetrics.length) {
        html += `<div class="grid grid-cols-2 md:grid-cols-4 gap-3 my-5">`;
        scalarMetrics.forEach(([k, v]) => {
            const label = k.replace(/_/g, ' ');
            const display = typeof v === 'number' ? (Number.isInteger(v) ? v : v.toFixed(4)) : v;
            html += `
                <div class="bg-slate-50 border border-slate-200 rounded-lg p-3">
                    <div class="text-[10px] uppercase font-bold text-slate-400 truncate" title="${label}">${label}</div>
                    <div class="text-lg font-mono font-bold text-slate-800 mt-0.5">${display}</div>
                </div>`;
        });
        html += `</div>`;
    }

    if (fiEntries.length) {
        const maxVal = Math.max(...fiEntries.map(([, v]) => Math.abs(Number(v) || 0)), 1e-6);
        html += `<div class="mt-5"><h3 class="text-xs font-black uppercase tracking-wider text-slate-500 mb-3">Top Feature Importances</h3><div class="space-y-2">`;
        fiEntries.forEach(([feat, score]) => {
            const pct = Math.min(100, Math.round((Math.abs(Number(score)) / maxVal) * 100));
            html += `
                <div>
                    <div class="flex justify-between text-xs font-mono mb-1">
                        <span class="text-slate-700 font-semibold">${feat}</span>
                        <span class="text-indigo-600">${Number(score).toFixed(4)}</span>
                    </div>
                    <div class="w-full bg-slate-200 rounded-full h-2">
                        <div class="bg-indigo-600 h-2 rounded-full" style="width:${pct}%"></div>
                    </div>
                </div>`;
        });
        html += `</div></div>`;
    }

    if (Array.isArray(rep.plot_urls) && rep.plot_urls.length) {
        html += `<div class="mt-6 grid grid-cols-1 xl:grid-cols-2 gap-4">`;
        rep.plot_urls.forEach(u => {
            const full = `${API_BASE_URL}${u}?t=${Date.now()}`;
            html += `<div class="border border-slate-200 rounded-lg p-2 bg-slate-50"><img src="${full}" class="w-full rounded cursor-pointer" onclick="window.open('${full}','_blank')"></div>`;
        });
        html += `</div>`;
    }

    modelDashboardBody.innerHTML = html;
}

function renderAuditTrail() {
    const container = document.getElementById('audit-trail-container');
    if (!AppState.auditLog.length) return;
    container.innerHTML = `
        <div class="bg-white rounded-xl shadow-sm border border-gray-200 p-4">
            <h3 class="text-[10px] font-black text-slate-400 uppercase tracking-widest mb-3">Session Audit History</h3>
            <table class="w-full text-[11px] text-left">
                <thead>
                    <tr class="text-slate-400 border-b">
                        <th class="pb-2">Step</th>
                        <th class="pb-2 text-center">Rows</th>
                        <th class="pb-2 text-center">Cols</th>
                        <th class="pb-2 text-right">Time</th>
                    </tr>
                </thead>
                <tbody class="divide-y">
                    ${AppState.auditLog.map(log => `
                        <tr class="hover:bg-indigo-50/50 transition">
                            <td class="py-2 font-bold text-indigo-600">${log.step}</td>
                            <td class="py-2 text-center font-mono">${log.rows.toLocaleString()}</td>
                            <td class="py-2 text-center font-mono">${log.cols}</td>
                            <td class="py-2 text-right text-slate-400 font-mono">${log.timestamp}</td>
                        </tr>
                    `).join('')}
                </tbody>
            </table>
        </div>`;
}

function renderDataPreview(sampleData) {
    if (!sampleData || sampleData.length === 0) return;
    previewContainer.classList.remove('hidden');
    const cols = Object.keys(sampleData[0]);
    previewThead.innerHTML = `<tr>${cols.map(c => `<th class="p-2 border-r whitespace-nowrap">${c}</th>`).join('')}</tr>`;
    previewTbody.innerHTML = sampleData.map(row => `
        <tr class="hover:bg-gray-50 transition">
            ${cols.map(c => `
                <td class="p-2 border-r truncate max-w-[180px] ${row[c] === null ? 'text-red-400 italic' : ''}">
                    ${row[c] !== null && row[c] !== undefined ? row[c] : 'null'}
                </td>
            `).join('')}
        </tr>`).join('');
}

function renderStatsCards(stats) {
    statsOverview.innerHTML = `
        <div class="bg-white p-4 rounded-xl border border-gray-200 shadow-sm">
            <span class="text-[10px] text-slate-400 uppercase font-black tracking-widest">Total Rows</span>
            <div class="text-2xl font-bold text-slate-800">${stats.total_rows.toLocaleString()}</div>
        </div>
        <div class="bg-white p-4 rounded-xl border border-gray-200 shadow-sm">
            <span class="text-[10px] text-slate-400 uppercase font-black tracking-widest">Columns</span>
            <div class="text-2xl font-bold text-slate-800">${stats.total_columns}</div>
        </div>
        <div class="bg-white p-4 rounded-xl border border-gray-200 shadow-sm">
            <span class="text-[10px] text-slate-400 uppercase font-black tracking-widest">Workspace Storage</span>
            <div class="text-2xl font-bold text-slate-800">${typeof stats.storage_mb === 'number' ? stats.storage_mb.toFixed(2) + ' MB' : '—'}</div>
        </div>`;

    statsColumns.innerHTML = '';
    for (const [name, data] of Object.entries(stats.columns)) {
        const card = document.createElement('div');
        card.className = 'bg-slate-50 border border-slate-200 rounded-lg p-3 hover:bg-white transition shadow-sm';
        let detailHtml = `<div class="flex justify-between items-start mb-2"><h4 class="text-xs font-black text-slate-700 truncate w-2/3" title="${name}">${name}</h4><span class="text-[9px] bg-slate-200 px-1.5 py-0.5 rounded font-mono">${data.dtype}</span></div>`;
        detailHtml += `<div class="flex gap-3 text-[10px] text-slate-500 mb-2 font-mono"><div>NULL: <span class="${data.missing_values > 0 ? 'text-red-500 font-bold' : ''}">${data.missing_values}</span></div><div>UNIQ: ${data.unique_values}</div></div>`;

        if (data.is_numeric && typeof data.mean === 'number' && !Number.isNaN(data.mean)) {
            detailHtml += `<div class="grid grid-cols-3 gap-1 text-[9px] border-t pt-2 mt-1 font-mono">
                <div>AVG: ${data.mean.toFixed(2)}</div>
                <div>MIN: ${typeof data.min === 'number' ? data.min.toFixed(2) : '—'}</div>
                <div>MAX: ${typeof data.max === 'number' ? data.max.toFixed(2) : '—'}</div>
            </div>`;
        } else if (data.top !== undefined && data.top !== null) {
            detailHtml += `<div class="text-[9px] border-t pt-2 mt-1 font-mono text-slate-500 italic truncate">TOP: ${data.top} (${data.freq ?? '?'}x)</div>`;
        }
        card.innerHTML = detailHtml;
        statsColumns.appendChild(card);
    }
}

function renderNotebook(notebook) {
    if (!notebook || !notebookContent) return;
    const sections = [
        ['verified_facts', 'Verified Facts'],
        ['assumptions', 'Active Assumptions'],
        ['resolved_clarifications', 'User Clarifications'],
        ['experiments', 'Experiments & Metrics']
    ];
    let html = '';
    sections.forEach(([key, title]) => {
        const items = notebook[key] || [];
        if (items.length > 0) {
            html += `<div><div class="font-bold text-slate-600 mb-1">${title}</div><ul class="list-disc pl-5 space-y-0.5">${items.map(i => `<li>${i}</li>`).join('')}</ul></div>`;
        }
    });
    notebookContent.innerHTML = html || '<span class="text-slate-400">No notes recorded yet.</span>';
}

function renderArtifacts(artifacts) {
    if (!artifacts || !artifactsList) return;
    const cards = [];
    for (const cat of ['data', 'models', 'plots', 'raw']) {
        const items = artifacts[cat] || [];
        items.forEach(item => {
            const url = `${API_BASE_URL}/artifacts/${encodeURIComponent(AppState.threadId)}/${cat}/${encodeURIComponent(item.name)}`;
            const sizeKB = (item.bytes / 1024).toFixed(1);
            cards.push(`
                <a href="${url}" target="_blank" class="flex justify-between items-center p-3 bg-slate-50 hover:bg-indigo-50 border border-slate-200 rounded-lg transition">
                    <div>
                        <span class="text-[10px] font-bold uppercase px-1.5 py-0.5 rounded bg-slate-200 text-slate-600 mr-2">${cat}</span>
                        <span class="font-mono font-bold text-slate-800">${item.name}</span>
                    </div>
                    <span class="text-[10px] font-mono text-slate-400">${sizeKB} KB</span>
                </a>`);
        });
    }
    artifactsList.innerHTML = cards.length ? cards.join('') : '<span class="text-slate-400">No artifacts generated yet.</span>';
}

function setMode(newMode) {
    AppState.mode = newMode;
    if (newMode === 'upload') {
        uploadForm.classList.remove('hidden');
        chatForm.classList.add('hidden');
        if (tabEDA) tabEDA.classList.add('hidden');
    } else {
        uploadForm.classList.add('hidden');
        chatForm.classList.remove('hidden');
        workspaceEmpty.classList.add('hidden');
        statsContainer.classList.remove('hidden');
        downloadBtn.classList.remove('hidden');
        if (tabEDA) tabEDA.classList.remove('hidden');
    }
}

function renderActiveSkills(skills) {
    if (!activeSkillsBar || !Array.isArray(skills) || skills.length === 0) return;
    activeSkillsBar.classList.remove('hidden');
    activeSkillsBar.innerHTML = skills
        .map(s => `<span class="text-[9px] bg-indigo-900/80 text-indigo-200 border border-indigo-700 px-1.5 py-0.5 rounded font-mono">skill:${s}</span>`)
        .join('');
}

async function handleGraphResponse(data, stepName) {
    if (data.loaded_skills) renderActiveSkills(data.loaded_skills);
    if (data.notebook) renderNotebook(data.notebook);
    if (data.artifacts) renderArtifacts(data.artifacts);
    if (stepName) await updateAuditAndStats(stepName);
    await refreshModelDashboard();

    if (edaFrame) edaFrame.src = '';

    if (data.status === 'paused') {
        addClarificationCard(data.clarification || { question: data.interrupt_msg });
        setMode('resume');
    } else if (data.status === 'success') {
        const msgEl = addMessage('ai', data.response || 'Completed.', true);
        if (Array.isArray(data.new_charts) && data.new_charts.length > 0) {
            data.new_charts.forEach(url => {
                renderChartInWorkspace(url, true);
                const inlineWrap = document.createElement('div');
                inlineWrap.className = 'mt-3 pt-2 border-t border-gray-100';
                const fullUrl = `${API_BASE_URL}${url}?t=${Date.now()}`;
                inlineWrap.innerHTML = `<img src="${fullUrl}" class="w-full rounded-lg border border-gray-200 cursor-pointer hover:opacity-95" title="Click to open full size" onclick="window.open('${fullUrl}', '_blank')">`;
                msgEl.appendChild(inlineWrap);
            });
            chatHistory.scrollTop = chatHistory.scrollHeight;
        }
        setMode('chat');
    }
}

function createLiveTraceBox() {
    const box = document.createElement('div');
    box.className = 'message ai-msg bg-slate-900 text-slate-100 p-3 rounded-lg text-[11px] font-mono space-y-2 max-w-[95%] shadow-sm';
    box.innerHTML = `<div class="text-[10px] font-bold uppercase tracking-wider text-indigo-400">Maya Live Execution Trace</div><div class="trace-steps space-y-1.5"></div>`;
    chatHistory.appendChild(box);
    chatHistory.scrollTop = chatHistory.scrollHeight;
    return box.querySelector('.trace-steps');
}

function appendTraceStep(container, evt) {
    if (!container) return;
    const item = document.createElement('div');
    item.className = 'border-l-2 border-slate-700 pl-2';
    if (evt.node === 'analyst' && evt.tool === 'load_skill') {
        item.innerHTML = `<span class="text-cyan-400">📚 Loading skills:</span> ${JSON.stringify(evt.purpose)}`;
    } else if (evt.node === 'analyst' && evt.tool === 'run_python') {
        const codeEsc = (evt.code || '').replace(/</g, '&lt;');
        item.innerHTML = `<details><summary class="cursor-pointer text-amber-300">🐍 Running Python: ${evt.purpose || 'analysis step'}</summary><pre class="mt-1 p-2 bg-slate-950 rounded text-[10px] overflow-x-auto">${codeEsc}</pre></details>`;
    } else if (evt.node === 'analyst' && evt.tool === 'save_learned_skill') {
        item.innerHTML = `<span class="text-purple-400">🧠 Synthesizing new reusable skill...</span>`;
    } else if (evt.node === 'tool_executor') {
        if (evt.loaded_skills && !evt.purpose) {
            renderActiveSkills(evt.loaded_skills);
            item.innerHTML = `<span class="text-emerald-400">✓ Active skills:</span> ${evt.loaded_skills.join(', ')}`;
        } else {
            const badge = evt.ok ? '<span class="text-emerald-400">✓ OK</span>' : '<span class="text-red-400">✗ ERR</span>';
            const outEsc = ((evt.ok ? evt.output : evt.error) || '').slice(0, 600).replace(/</g, '&lt;');
            item.innerHTML = `<details><summary class="cursor-pointer">${badge} (${evt.duration_ms || 0}ms) ${evt.purpose || ''}</summary><pre class="mt-1 p-2 bg-slate-950 rounded text-[10px] overflow-x-auto text-slate-300">${outEsc || '(no output)'}</pre></details>`;
        }
    } else if (evt.node === 'verifier') {
        item.innerHTML = evt.verification_passed
            ? `<span class="text-emerald-400">🛡️ Adversarial Verifier: PASSED</span>`
            : `<span class="text-amber-400">🛡️ Adversarial Verifier flagged issue — auto-correcting...</span>`;
    } else {
        return;
    }
    container.appendChild(item);
    chatHistory.scrollTop = chatHistory.scrollHeight;
}

async function consumeSSE(url, formData, stepName) {
    const traceBox = createLiveTraceBox();
    const res = await fetch(url, { method: 'POST', body: formData });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ error: res.statusText }));
        addMessage('error', err.error || err.detail || 'Request failed');
        return;
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split('\n\n');
        buffer = parts.pop() || '';
        for (const chunk of parts) {
            const line = chunk.split('\n').find(l => l.startsWith('data: '));
            if (!line) continue;
            const msg = JSON.parse(line.slice(6));
            if (msg.event === 'step') appendTraceStep(traceBox, msg);
            else if (msg.event === 'final') await handleGraphResponse(msg.data, stepName);
            else if (msg.event === 'error') addMessage('error', msg.error);
        }
    }
}

async function submitResume(feedbackText) {
    addMessage('user', feedbackText);
    setLoading(true, 'Resuming with your input...');
    const formData = new FormData();
    formData.append('thread_id', AppState.threadId);
    formData.append('user_feedback', feedbackText);
    try {
        await consumeSSE(`${API_BASE_URL}/resume/stream`, formData, 'Clarified Update');
    } catch { addMessage('error', 'Service Offline'); }
    finally { setLoading(false); }
}

uploadForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (fileInput.files.length === 0) return;

    const fileNames = Array.from(fileInput.files).map(f => f.name).join(',');
    const lastUploaded = localStorage.getItem('maya_last_files');
    if (fileNames !== lastUploaded) {
        AppState.threadId = crypto.randomUUID();
        localStorage.setItem('maya_thread_id', AppState.threadId);
        localStorage.setItem('maya_last_files', fileNames);
        AppState.auditLog = [];
        AppState.renderedCharts.clear();
        chartContainer.innerHTML = '';
        localStorage.removeItem('maya_audit_log');
    }

    const goal = uploadInstruction.value.trim() || 'Explore the uploaded data, clean any issues, and summarize key findings.';
    const formData = new FormData();
    formData.append('thread_id', AppState.threadId);
    formData.append('user_input', goal);
    if (autonomySelect) formData.append('autonomy_mode', autonomySelect.value);
    for (let i = 0; i < fileInput.files.length; i++) formData.append('files', fileInput.files[i]);

    addMessage('user', `Uploaded ${fileInput.files.length} file(s): ${goal}`);
    setLoading(true, 'Exploring & analyzing...');
    try {
        await consumeSSE(`${API_BASE_URL}/upload/stream`, formData, 'Initial Analysis');
    } catch { addMessage('error', 'Service Offline'); }
    finally { setLoading(false); }
});

chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = chatInput.value.trim();
    if (!input) return;
    chatInput.value = '';

    if (AppState.mode === 'resume') {
        await submitResume(input);
        return;
    }

    addMessage('user', input);
    setLoading(true, 'Running analysis...');
    const formData = new FormData();
    formData.append('thread_id', AppState.threadId);
    formData.append('message', input);
    if (autonomySelect) formData.append('autonomy_mode', autonomySelect.value);
    try {
        await consumeSSE(`${API_BASE_URL}/chat/stream`, formData, 'Follow-up');
    } catch { addMessage('error', 'Service Offline'); }
    finally { setLoading(false); }
});

function activateTab(activeBtn, activePanel) {
    [tabStats, tabModel, tabCharts, tabArtifacts, tabEDA].forEach(btn => {
        if (!btn) return;
        btn.className = btn === activeBtn
            ? 'text-indigo-600 font-black border-b-2 border-indigo-600 pb-1 text-xs uppercase tracking-wider'
            : 'text-gray-400 font-black pb-1 text-xs uppercase tracking-wider hover:text-gray-600 transition';
    });
    [statsContainer, modelContainer, chartContainer, artifactsContainer, edaContainer].forEach(panel => {
        if (!panel) return;
        if (panel === activePanel) panel.classList.remove('hidden');
        else panel.classList.add('hidden');
    });
}

tabStats.addEventListener('click', () => activateTab(tabStats, statsContainer));
if (tabModel) {
    tabModel.addEventListener('click', async () => {
        activateTab(tabModel, modelContainer);
        await refreshModelDashboard();
    });
}
tabCharts.addEventListener('click', () => activateTab(tabCharts, chartContainer));
tabArtifacts.addEventListener('click', () => activateTab(tabArtifacts, artifactsContainer));
if (tabEDA) {
    tabEDA.addEventListener('click', () => {
        activateTab(tabEDA, edaContainer);
        if (!edaFrame.src || edaFrame.src === '' || edaFrame.src === window.location.href) {
            edaFrame.src = `${API_BASE_URL}/generate-eda?thread_id=${encodeURIComponent(AppState.threadId)}&t=${Date.now()}`;
        }
    });
}

downloadBtn.addEventListener('click', () => {
    window.location.href = `${API_BASE_URL}/download?thread_id=${encodeURIComponent(AppState.threadId)}`;
});

if (newSessionBtn) {
    newSessionBtn.addEventListener('click', async () => {
        try {
            await fetch(`${API_BASE_URL}/reset?thread_id=${encodeURIComponent(AppState.threadId)}`, { method: 'DELETE' });
        } catch { }
        localStorage.removeItem('maya_thread_id');
        localStorage.removeItem('maya_audit_log');
        localStorage.removeItem('maya_last_files');
        window.location.reload();
    });
}

function renderChartInWorkspace(plotUrl, switchToTab = true) {
    if (AppState.renderedCharts.has(plotUrl)) return;
    AppState.renderedCharts.add(plotUrl);
    if (switchToTab) activateTab(tabCharts, chartContainer);
    const url = `${API_BASE_URL}${plotUrl}?t=${Date.now()}`;
    const div = document.createElement('div');
    div.className = 'bg-white p-4 rounded-xl shadow-sm border border-gray-200 flex flex-col items-center';
    div.innerHTML = `<img src="${url}" class="max-w-full rounded-lg mb-2"><a href="${url}" target="_blank" class="text-[10px] font-bold text-indigo-500 uppercase hover:underline">Download Image</a>`;
    chartContainer.prepend(div);
}
