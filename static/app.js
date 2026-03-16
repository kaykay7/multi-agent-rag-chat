const API = "/api";

// --- DOM refs ---
const fileInput  = document.getElementById("file-input");
const uploadBtn  = document.getElementById("upload-btn");
const docList    = document.getElementById("doc-list");
const clearBtn   = document.getElementById("clear-btn");
const msgBox     = document.getElementById("messages");
const chatInput  = document.getElementById("chat-input");
const sendBtn    = document.getElementById("send-btn");
const agentLog   = document.getElementById("agent-log");

let busy = false;
let queryCount = 0;

const AGENT_COLORS = {
    coordinator:  "#58a6ff",
    retriever:    "#4ae0a0",
    summarizer:   "#a78bfa",
    fact_checker: "#fb923c",
};

// --- document upload ---

uploadBtn.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", handleUpload);

async function handleUpload(e) {
    const file = e.target.files[0];
    if (!file) return;

    uploadBtn.disabled = true;
    uploadBtn.textContent = "Uploading...";

    const fd = new FormData();
    fd.append("file", file);

    try {
        const res = await fetch(`${API}/upload`, { method: "POST", body: fd });
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || "Upload failed");
        }
        const data = await res.json();
        appendDoc(data);

        // remove the welcome prompt once we have docs
        const welcome = document.getElementById("welcome");
        if (welcome) {
            welcome.querySelector("h3").textContent = "Ready to go";
            welcome.querySelector("p").innerHTML = "Your document is indexed. Ask a question below.";
        }
    } catch (err) {
        alert("Upload failed: " + err.message);
    } finally {
        uploadBtn.disabled = false;
        uploadBtn.textContent = "+ Upload Document";
        fileInput.value = "";
    }
}

function appendDoc(doc) {
    const el = document.createElement("div");
    el.className = "doc-item";
    el.innerHTML = `
        <span class="doc-name">${esc(doc.filename)}</span>
        <span class="doc-meta">${doc.chunks} chunks</span>
    `;
    docList.appendChild(el);
}

// --- chat ---

sendBtn.addEventListener("click", send);
chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});
chatInput.addEventListener("input", () => {
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + "px";
});

async function send() {
    const text = chatInput.value.trim();
    if (!text || busy) return;

    busy = true;
    sendBtn.disabled = true;
    chatInput.value = "";
    chatInput.style.height = "auto";

    // remove welcome if still there
    const welcome = document.getElementById("welcome");
    if (welcome) welcome.remove();

    addMsg("user", text);

    // add query divider in agent log
    queryCount++;
    const divider = document.createElement("div");
    divider.className = "query-divider";
    divider.textContent = `Query #${queryCount}`;
    agentLog.querySelector(".empty-hint")?.remove();
    agentLog.appendChild(divider);

    // create bot message with thinking indicator
    const botEl = addMsg("assistant", "");
    const bodyDiv = botEl.querySelector(".msg-body");
    bodyDiv.innerHTML = `<span class="thinking">
        <span class="dot-pulse"><span></span><span></span><span></span></span>
        Agents working...
    </span>`;

    try {
        const res = await fetch(`${API}/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message: text }),
        });

        if (!res.ok) {
            const err = await res.json();
            bodyDiv.textContent = err.error || "Something went wrong.";
            return;
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buf += decoder.decode(value, { stream: true });
            const lines = buf.split("\n");
            buf = lines.pop();

            for (const line of lines) {
                if (!line.startsWith("data: ")) continue;
                const raw = line.slice(6);
                if (raw === "[DONE]") continue;

                try {
                    const evt = JSON.parse(raw);

                    if (evt.type === "answer") {
                        renderAnswer(bodyDiv, evt.data);
                    } else if (evt.type === "error") {
                        bodyDiv.textContent = "Error: " + evt.message;
                    } else {
                        addAgentEvent(evt);
                    }
                } catch (_) { /* ignore malformed lines */ }
            }
        }
    } catch (err) {
        bodyDiv.textContent = "Connection error: " + err.message;
    } finally {
        busy = false;
        sendBtn.disabled = false;
        chatInput.focus();
    }
}

function addMsg(role, text) {
    const el = document.createElement("div");
    el.className = `message ${role}`;

    if (role === "user") {
        el.innerHTML = `<div class="msg-body">${esc(text)}</div>`;
    } else {
        el.innerHTML = `<div class="msg-body"></div>`;
    }

    msgBox.appendChild(el);
    msgBox.scrollTop = msgBox.scrollHeight;
    return el;
}

function renderAnswer(container, data) {
    let html = fmtText(data.answer);

    // fact-check badge
    if (data.fact_check && data.fact_check.verdict) {
        const fc = data.fact_check;
        let cls = "";
        if (fc.verdict === "supported") cls = "pass";
        else if (fc.verdict === "partially_supported") cls = "warn";
        else cls = "fail";

        let badge = `<div class="fact-check-badge ${cls}">`;
        badge += `<strong>Fact-check:</strong> ${fc.verdict.replace(/_/g, " ")}`;
        if (fc.confidence != null) badge += ` (${Math.round(fc.confidence * 100)}% confidence)`;
        if (fc.issues && fc.issues.length) {
            badge += "<ul>" + fc.issues.map(i => `<li>${esc(i)}</li>`).join("") + "</ul>";
        }
        badge += "</div>";
        html += badge;
    }

    // citations
    if (data.citations && data.citations.length) {
        html += `<div class="citations-bar"><strong>Sources:</strong> `;
        html += data.citations.map(c =>
            esc(c.source) + (c.page ? ` (p.${c.page})` : "")
        ).join(", ");
        html += "</div>";
    }

    container.innerHTML = html;
    msgBox.scrollTop = msgBox.scrollHeight;
}

// --- agent activity sidebar ---

function addAgentEvent(evt) {
    const color = AGENT_COLORS[evt.agent] || "#8b949e";
    const el = document.createElement("div");
    el.className = `agent-event ${evt.type}`;
    el.innerHTML = `
        <span class="agent-dot" style="background:${color}"></span>
        <span class="agent-label">${evt.agent.replace("_", " ")}</span>
        <span class="agent-text">${esc(evt.message)}</span>
    `;
    agentLog.appendChild(el);
    agentLog.scrollTop = agentLog.scrollHeight;
}

// --- clear all ---

clearBtn.addEventListener("click", async () => {
    if (!confirm("Delete all documents and reset the vector store?")) return;
    await fetch(`${API}/documents`, { method: "DELETE" });
    docList.innerHTML = "";
    msgBox.innerHTML = `<div class="welcome" id="welcome">
        <div class="welcome-icon">&#128269;</div>
        <h3>No documents yet</h3>
        <p>Upload a PDF or text file using the panel on the left,<br>then ask anything about its contents here.</p>
    </div>`;
    agentLog.innerHTML = `<p class="empty-hint">Agent traces will appear here when you send a query.</p>`;
    queryCount = 0;
});

// --- load existing docs on page load ---

(async function init() {
    try {
        const res = await fetch(`${API}/documents`);
        const docs = await res.json();
        docs.forEach(appendDoc);
        if (docs.length) {
            const w = document.getElementById("welcome");
            if (w) {
                w.querySelector("h3").textContent = "Ready to go";
                w.querySelector("p").innerHTML = `${docs.length} document(s) loaded. Ask a question below.`;
            }
        }
    } catch (_) {}
})();

// --- utilities ---

function esc(str) {
    const d = document.createElement("div");
    d.textContent = str;
    return d.innerHTML;
}

function fmtText(text) {
    return text
        .replace(/```(\w*)\n([\s\S]*?)```/g, "<pre><code>$2</code></pre>")
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/\*(.+?)\*/g, "<em>$1</em>")
        .replace(/\n/g, "<br>");
}
