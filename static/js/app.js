/* ═══════════════════════════════════════════════════════════════
   RAG Chatbot — Frontend Logic
   ═══════════════════════════════════════════════════════════════ */

(() => {
    "use strict";

    // ── DOM Elements ────────────────────────────────────────
    const urlInput       = document.getElementById("url-input");
    const scrapeBtn      = document.getElementById("scrape-btn");
    const dropZone       = document.getElementById("drop-zone");
    const pdfInput       = document.getElementById("pdf-input");
    const clearBtn       = document.getElementById("clear-btn");
    const sourcesList    = document.getElementById("sources-list");
    const chatMessages   = document.getElementById("chat-messages");
    const chatInput      = document.getElementById("chat-input");
    const sendBtn        = document.getElementById("send-btn");
    const toastContainer = document.getElementById("toast-container");

    // ── State ───────────────────────────────────────────────
    let chatHistory = [];
    let isProcessing = false;

    // ── Toast Notifications ─────────────────────────────────
    function showToast(message, type = "info", duration = 4000) {
        const toast = document.createElement("div");
        toast.className = `toast ${type}`;
        toast.textContent = message;
        toastContainer.appendChild(toast);

        setTimeout(() => {
            toast.classList.add("exit");
            toast.addEventListener("animationend", () => toast.remove());
        }, duration);
    }

    // ── API Helpers ─────────────────────────────────────────
    async function apiPost(url, body, isFormData = false) {
        const options = { method: "POST" };
        if (isFormData) {
            options.body = body;
        } else {
            options.headers = { "Content-Type": "application/json" };
            options.body = JSON.stringify(body);
        }
        const res = await fetch(url, options);
        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            throw new Error(err.detail || `Request failed (${res.status})`);
        }
        return res.json();
    }

    async function apiDelete(url) {
        const res = await fetch(url, { method: "DELETE" });
        if (!res.ok) throw new Error(`Request failed (${res.status})`);
        return res.json();
    }

    async function apiGet(url) {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`Request failed (${res.status})`);
        return res.json();
    }

    // ── Sources Panel ───────────────────────────────────────
    async function refreshSources() {
        try {
            const data = await apiGet("/api/sources");
            renderSources(data.sources || []);
        } catch {
            // Silently fail — sources panel just stays as-is
        }
    }

    function renderSources(sources) {
        if (!sources.length) {
            sourcesList.innerHTML = `<p class="empty-state">No sources added yet</p>`;
            return;
        }

        sourcesList.innerHTML = sources.map(s => {
            const isWeb = s.type === "website";
            const badge = isWeb ? "WEB" : "PDF";
            const cls   = isWeb ? "web" : "pdf";
            const name  = s.title || s.source;
            const detail = s.source;
            return `
                <div class="source-item">
                    <span class="source-badge ${cls}">${badge}</span>
                    <div class="source-info">
                        <div class="source-name" title="${escapeHtml(name)}">${escapeHtml(name)}</div>
                        <div class="source-detail" title="${escapeHtml(detail)}">${escapeHtml(detail)}</div>
                    </div>
                </div>`;
        }).join("");
    }

    // ── Scrape URL ──────────────────────────────────────────
    async function handleScrape() {
        const url = urlInput.value.trim();
        if (!url) { showToast("Please enter a URL.", "error"); return; }
        if (isProcessing) return;

        isProcessing = true;
        scrapeBtn.disabled = true;
        scrapeBtn.innerHTML = `<span class="spinner"></span> Scraping…`;

        try {
            const data = await apiPost("/api/scrape", { url });
            showToast(`${data.message} (${data.chunks_stored} chunks stored)`, "success");
            urlInput.value = "";
            await refreshSources();
        } catch (err) {
            showToast(err.message, "error");
        } finally {
            isProcessing = false;
            scrapeBtn.disabled = false;
            scrapeBtn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="16 16 12 12 8 16"/><line x1="12" y1="12" x2="12" y2="21"/><path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"/></svg> Scrape`;
        }
    }

    // ── Upload PDF ──────────────────────────────────────────
    async function handlePDFUpload(file) {
        if (!file || !file.name.toLowerCase().endsWith(".pdf")) {
            showToast("Please select a PDF file.", "error");
            return;
        }
        if (isProcessing) return;

        isProcessing = true;
        showToast(`Uploading ${file.name}…`, "info");

        const formData = new FormData();
        formData.append("file", file);

        try {
            const data = await apiPost("/api/upload", formData, true);
            showToast(`${data.message} (${data.chunks_stored} chunks stored)`, "success");
            await refreshSources();
        } catch (err) {
            showToast(err.message, "error");
        } finally {
            isProcessing = false;
            pdfInput.value = "";
        }
    }

    // ── Clear Knowledge Base ────────────────────────────────
    async function handleClear() {
        if (isProcessing) return;
        if (!confirm("Clear all ingested sources? This cannot be undone.")) return;

        try {
            await apiDelete("/api/clear");
            showToast("Knowledge base cleared.", "success");
            await refreshSources();
        } catch (err) {
            showToast(err.message, "error");
        }
    }

    // ── Chat ────────────────────────────────────────────────
    function addMessage(role, text, sources = []) {
        chatHistory.push({ role, text, sources });
        renderChat();
    }

    function renderChat() {
        // Remove welcome message if there are messages
        const welcome = chatMessages.querySelector(".welcome-message");
        if (welcome && chatHistory.length > 0) welcome.remove();

        // Only render the latest message (for performance)
        const latest = chatHistory[chatHistory.length - 1];
        if (!latest) return;

        const msgEl = document.createElement("div");
        msgEl.className = `message ${latest.role}`;

        const avatarLabel = latest.role === "user" ? "You" : "AI";
        const avatarIcon  = latest.role === "bot"
            ? `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>`
            : avatarLabel.charAt(0);

        let sourcesHtml = "";
        if (latest.sources && latest.sources.length > 0) {
            const cards = latest.sources.map(s => {
                const scoreText = s.relevance_score != null
                    ? `${(s.relevance_score * 100).toFixed(0)}%`
                    : "";
                return `
                    <div class="source-card">
                        <span class="card-index">${s.index}</span>
                        <span class="card-title" title="${escapeHtml(s.source)}">${escapeHtml(s.title || s.source)}</span>
                        ${scoreText ? `<span class="card-score">${scoreText}</span>` : ""}
                    </div>`;
            }).join("");
            sourcesHtml = `<div class="source-cards">${cards}</div>`;
        }

        msgEl.innerHTML = `
            <div class="message-avatar">${avatarIcon}</div>
            <div class="message-body">
                <div class="message-bubble">${escapeHtml(latest.text)}</div>
                ${sourcesHtml}
            </div>`;

        chatMessages.appendChild(msgEl);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function showTypingIndicator() {
        const el = document.createElement("div");
        el.className = "message bot";
        el.id = "typing-indicator";
        el.innerHTML = `
            <div class="message-avatar">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
            </div>
            <div class="message-body">
                <div class="message-bubble typing-indicator"><span></span><span></span><span></span></div>
            </div>`;
        chatMessages.appendChild(el);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function removeTypingIndicator() {
        const el = document.getElementById("typing-indicator");
        if (el) el.remove();
    }

    async function handleSend() {
        const query = chatInput.value.trim();
        if (!query || isProcessing) return;

        isProcessing = true;
        sendBtn.disabled = true;

        addMessage("user", query);
        chatInput.value = "";
        autoResizeTextarea();
        showTypingIndicator();

        try {
            const data = await apiPost("/api/chat", { query });
            removeTypingIndicator();
            addMessage("bot", data.answer, data.sources);
        } catch (err) {
            removeTypingIndicator();
            addMessage("bot", "Sorry, something went wrong. Please try again.");
            showToast(err.message, "error");
        } finally {
            isProcessing = false;
            sendBtn.disabled = false;
            chatInput.focus();
        }
    }

    // ── Utilities ───────────────────────────────────────────
    function escapeHtml(str) {
        const div = document.createElement("div");
        div.textContent = str;
        return div.innerHTML;
    }

    function autoResizeTextarea() {
        chatInput.style.height = "auto";
        chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + "px";
    }

    // ── Event Listeners ─────────────────────────────────────
    // Scrape
    scrapeBtn.addEventListener("click", handleScrape);
    urlInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); handleScrape(); }
    });

    // PDF upload
    dropZone.addEventListener("click", () => pdfInput.click());
    pdfInput.addEventListener("change", (e) => {
        if (e.target.files[0]) handlePDFUpload(e.target.files[0]);
    });

    // Drag & drop
    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("drag-over");
    });
    dropZone.addEventListener("dragleave", () => {
        dropZone.classList.remove("drag-over");
    });
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("drag-over");
        const file = e.dataTransfer.files[0];
        if (file) handlePDFUpload(file);
    });

    // Clear
    clearBtn.addEventListener("click", handleClear);

    // Chat
    sendBtn.addEventListener("click", handleSend);
    chatInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSend();
        }
    });
    chatInput.addEventListener("input", autoResizeTextarea);

    // ── Init ────────────────────────────────────────────────
    refreshSources();
})();
