/**
 * Smart Basira web chat — wires UI to /chat and voice module.
 */
(function () {
  "use strict";

  const chat = document.getElementById("chat");
  const input = document.getElementById("msg-input");
  const sendBtn = document.getElementById("send-btn");
  const micBtn = document.getElementById("mic-btn");

  let voiceApi = null;
  let busy = false;

  function escHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function addMsg(role, text, cli) {
    const div = document.createElement("div");
    div.className = "msg " + (role === "user" ? "user" : "bot");
    const roleLabel = role === "user" ? "أنت" : "Smart Basira";
    let html =
      '<div class="role">' +
      roleLabel +
      '</div><div class="text">' +
      escHtml(text) +
      "</div>";
    if (cli != null) {
      const pct = Math.round(cli * 100);
      const color = cli < 0.4 ? "#22c55e" : cli < 0.72 ? "#f59e0b" : "#ef4444";
      html +=
        '<div class="cli-bar"><div class="label">الحمل المعرفي: ' +
        pct +
        '%</div><div class="bar"><div class="fill" style="width:' +
        pct +
        "%;background:" +
        color +
        '"></div></div></div>';
    }
    div.innerHTML = html;
    chat.appendChild(div);
    div.scrollIntoView({ behavior: "smooth" });
  }

  function setTyping(on) {
    document.getElementById("typing-indicator")?.remove();
    if (!on) return;
    const d = document.createElement("div");
    d.id = "typing-indicator";
    d.className = "typing";
    d.setAttribute("role", "status");
    d.textContent = "Smart Basira تفكر…";
    chat.appendChild(d);
  }

  async function sendMsg(textOverride) {
    const text = (textOverride != null ? textOverride : input.value).trim();
    if (!text || busy) return;

    busy = true;
    sendBtn.disabled = true;
    voiceApi?.stopAll();

    addMsg("user", text);
    input.value = "";
    setTyping(true);

    try {
      const res = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text }),
      });
      const data = await res.json();
      setTyping(false);
      if (!res.ok) {
        addMsg("bot", data.error || "خطأ في الخادم");
        await voiceApi?.voiceOut.announce("حدث خطأ.");
        return;
      }
      addMsg("bot", data.reply, data.cli);
      await voiceApi?.handleBotReply(data.reply, data.reply_speakable);
    } catch (_e) {
      setTyping(false);
      addMsg("bot", "خطأ في الاتصال");
      await voiceApi?.voiceOut.announce("خطأ في الاتصال.");
    } finally {
      busy = false;
      sendBtn.disabled = false;
      input.focus();
    }
  }

  sendBtn.addEventListener("click", () => sendMsg());
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMsg();
    }
  });

  voiceApi = SmartBasiraVoice.initVoiceUI({
    onSendMessage: sendMsg,
    getInputEl: () => input,
    statusEl: document.getElementById("voice-status"),
    rateSlider: document.getElementById("rate-slider"),
    rateLabel: document.getElementById("rate-value"),
    micBtn: micBtn,
    stopBtn: document.getElementById("stop-voice-btn"),
    autoSpeakWelcome: true,
  });

  micBtn.addEventListener("click", () => {
    micBtn.setAttribute("aria-pressed", voiceApi.voiceIn.isListening ? "true" : "false");
  });

  const statusEl = document.getElementById("voice-status");
  const obs = new MutationObserver(() => {
    micBtn.setAttribute("aria-pressed", voiceApi.voiceIn.isListening ? "true" : "false");
  });
  obs.observe(statusEl, { attributes: true, childList: true, characterData: true, subtree: true });
})();
