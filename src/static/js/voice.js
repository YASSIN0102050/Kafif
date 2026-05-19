/**
 * Smart Basira — Voice-to-Voice (browser Web Speech API)
 * Speech-to-Text input + Speech Synthesis output with speed control.
 */
(function (global) {
  "use strict";

  const STORAGE_KEY_RATE = "smart_basira_tts_rate";
  const DEFAULT_RATE = 1.4;

  // ---------------------------------------------------------------------------
  // Text preparation for TTS (avoid reading markdown/symbols literally)
  // ---------------------------------------------------------------------------
  function prepareTextForSpeech(raw) {
    if (!raw) return "";
    let t = String(raw);

    t = t.replace(/```(\w*)\n?([\s\S]*?)```/gi, (_, lang, code) => {
      const langName = (lang || "Python").trim() || "Python";
      const lines = code.trim().split("\n").filter(Boolean);
      const preview = lines.slice(0, 4).join(" ").replace(/\s+/g, " ");
      const snippet = preview.length > 160 ? preview.slice(0, 160) + "…" : preview;
      return `${langName} code block starting. ${snippet || "empty"}. Code block ended.`;
    });

    t = t.replace(/`([^`]+)`/g, " $1 ");
    t = t.replace(/^#{1,6}\s+/gm, "");
    t = t.replace(/\*\*([^*]+)\*\*/g, "$1");
    t = t.replace(/\*([^*]+)\*/g, "$1");
    t = t.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1");
    t = t.replace(/^[\*\-•]\s+/gm, "");
    t = t.replace(/[|_~>#]/g, " ");
    t = t.replace(/\n{3,}/g, "\n\n");
    t = t.replace(/\s{2,}/g, " ");
    return t.trim();
  }

  // ---------------------------------------------------------------------------
  // Voice output (Speech Synthesis)
  // ---------------------------------------------------------------------------
  class VoiceOutput {
    constructor() {
      this.rate = parseFloat(localStorage.getItem(STORAGE_KEY_RATE)) || DEFAULT_RATE;
      this.enabled = true;
      this._voices = [];
      this._loadVoices();
      if (global.speechSynthesis) {
        global.speechSynthesis.onvoiceschanged = () => this._loadVoices();
      }
    }

    _loadVoices() {
      if (!global.speechSynthesis) return;
      this._voices = global.speechSynthesis.getVoices() || [];
    }

    _pickVoice(langHint) {
      const voices = this._voices;
      if (!voices.length) return null;
      const prefer = (langHint || "ar").toLowerCase();
      return (
        voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(prefer)) ||
        voices.find((v) => /arabic|ar-/i.test(v.name + v.lang)) ||
        voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("en")) ||
        voices[0]
      );
    }

    setRate(rate) {
      this.rate = Math.min(3, Math.max(0.5, rate));
      localStorage.setItem(STORAGE_KEY_RATE, String(this.rate));
    }

    stop() {
      if (global.speechSynthesis) global.speechSynthesis.cancel();
    }

    speak(rawText, options = {}) {
      if (!this.enabled || !global.speechSynthesis) return Promise.resolve();
      const text = prepareTextForSpeech(rawText);
      if (!text) return Promise.resolve();

      this.stop();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = options.rate ?? this.rate;
      utter.pitch = options.pitch ?? 1;
      utter.volume = options.volume ?? 1;
      const voice = this._pickVoice(options.lang || "ar");
      if (voice) utter.voice = voice;
      utter.lang = voice?.lang || options.lang || "ar-EG";

      return new Promise((resolve) => {
        utter.onend = () => resolve();
        utter.onerror = () => resolve();
        global.speechSynthesis.speak(utter);
      });
    }

    announce(shortText) {
      return this.speak(shortText, { rate: Math.min(this.rate, 1.2) });
    }
  }

  // ---------------------------------------------------------------------------
  // Voice input (Speech Recognition)
  // ---------------------------------------------------------------------------
  class VoiceInput {
    constructor(onResult, onStatus) {
      this.onResult = onResult;
      this.onStatus = onStatus || (() => {});
      this._recognition = null;
      this._listening = false;
      this._holdActive = false;
      this._finalBuffer = "";
      this._init();
    }

    _init() {
      const SR = global.SpeechRecognition || global.webkitSpeechRecognition;
      if (!SR) {
        this.onStatus("unsupported", "التعرف على الصوت غير مدعوم في هذا المتصفح. استخدم Chrome أو Edge.");
        return;
      }
      const rec = new SR();
      rec.continuous = true;
      rec.interimResults = true;
      rec.lang = "ar-EG";
      rec.maxAlternatives = 1;

      rec.onstart = () => {
        this._listening = true;
        this.onStatus("listening", "أستمع… تحدث الآن.");
      };
      rec.onend = () => {
        this._listening = false;
        if (this._holdActive) {
          try {
            rec.start();
          } catch (_) {
            /* already started */
          }
          return;
        }
        this.onStatus("idle", "توقف الاستماع.");
        const text = this._finalBuffer.trim();
        this._finalBuffer = "";
        if (text) this.onResult(text);
      };
      rec.onerror = (ev) => {
        this._listening = false;
        this._holdActive = false;
        const msg =
          ev.error === "not-allowed"
            ? "لم يُسمح بالميكروفون. فعّل الإذن من إعدادات المتصفح."
            : ev.error === "no-speech"
              ? "لم أسمع كلاماً. حاول مرة أخرى."
              : "خطأ في التعرف على الصوت: " + ev.error;
        this.onStatus("error", msg);
      };
      rec.onresult = (ev) => {
        let interim = "";
        for (let i = ev.resultIndex; i < ev.results.length; i++) {
          const r = ev.results[i];
          if (r.isFinal) this._finalBuffer += r[0].transcript;
          else interim += r[0].transcript;
        }
        if (interim) this.onStatus("interim", interim);
      };
      this._recognition = rec;
    }

    get isSupported() {
      return !!this._recognition;
    }

    get isListening() {
      return this._listening;
    }

    startHold() {
      if (!this._recognition || this._holdActive) return;
      this._holdActive = true;
      this._finalBuffer = "";
      try {
        this._recognition.start();
      } catch (_) {
        /* already running */
      }
    }

    stopHold() {
      if (!this._recognition) return;
      this._holdActive = false;
      try {
        this._recognition.stop();
      } catch (_) {
        /* ignore */
      }
    }

    toggle() {
      if (this._listening) this.stopHold();
      else this.startHold();
    }
  }

  // ---------------------------------------------------------------------------
  // Keyboard: hold Space (when not typing in a filled field)
  // ---------------------------------------------------------------------------
  function bindSpaceToTalk(voiceInput) {
    let spaceDown = false;

    function canActivateMic() {
      const el = document.activeElement;
      if (!el) return true;
      const tag = el.tagName;
      if (tag === "TEXTAREA" || tag === "INPUT") {
        const val = (el.value || "").trim();
        return val.length === 0;
      }
      return true;
    }

    document.addEventListener(
      "keydown",
      (e) => {
        if (e.code !== "Space" || e.repeat || e.ctrlKey || e.altKey || e.metaKey) return;
        if (!canActivateMic()) return;
        if (spaceDown) return;
        spaceDown = true;
        e.preventDefault();
        voiceInput.startHold();
      },
      true
    );

    document.addEventListener(
      "keyup",
      (e) => {
        if (e.code !== "Space") return;
        if (!spaceDown) return;
        spaceDown = false;
        if (voiceInput.isListening || voiceInput._holdActive) {
          e.preventDefault();
          voiceInput.stopHold();
        }
      },
      true
    );
  }

  // ---------------------------------------------------------------------------
  // UI wiring
  // ---------------------------------------------------------------------------
  function initVoiceUI(config) {
    const {
      onSendMessage,
      getInputEl,
      statusEl,
      rateSlider,
      rateLabel,
      micBtn,
      stopBtn,
      autoSpeakWelcome = true,
    } = config;

    const voiceOut = new VoiceOutput();
    const voiceIn = new VoiceInput(
      (text) => {
        const input = getInputEl();
        if (input) input.value = text;
        onSendMessage(text);
      },
      (state, message) => {
        if (statusEl) {
          statusEl.textContent = message;
          statusEl.dataset.state = state;
        }
        if (state === "error" || state === "unsupported") {
          voiceOut.announce(message);
        }
      }
    );

    if (rateSlider) {
      rateSlider.min = "0.5";
      rateSlider.max = "3";
      rateSlider.step = "0.1";
      rateSlider.value = String(voiceOut.rate);
      if (rateLabel) rateLabel.textContent = voiceOut.rate.toFixed(1) + "×";
      rateSlider.addEventListener("input", () => {
        const v = parseFloat(rateSlider.value);
        voiceOut.setRate(v);
        if (rateLabel) rateLabel.textContent = v.toFixed(1) + "×";
      });
    }

    if (micBtn) {
      micBtn.addEventListener("click", () => {
        if (!voiceIn.isSupported) {
          voiceOut.announce("التعرف على الصوت غير متاح.");
          return;
        }
        voiceIn.toggle();
      });
    }

    if (stopBtn) {
      stopBtn.addEventListener("click", () => {
        voiceOut.stop();
        voiceIn.stopHold();
      });
    }

    bindSpaceToTalk(voiceIn);

    async function handleBotReply(replyText, speakable) {
      const toSpeak = speakable || replyText;
      await voiceOut.speak(toSpeak);
    }

    if (autoSpeakWelcome) {
      global.setTimeout(() => {
        voiceOut.announce(
          "مرحباً. أنا Smart Basira. اضغط مطولاً على مفتاح المسافة للتحدث، أو استخدم زر الميكروفون."
        );
      }, 800);
    }

    return {
      voiceOut,
      voiceIn,
      prepareTextForSpeech,
      handleBotReply,
      stopAll: () => {
        voiceOut.stop();
        voiceIn.stopHold();
      },
    };
  }

  global.SmartBasiraVoice = {
    prepareTextForSpeech,
    VoiceOutput,
    VoiceInput,
    initVoiceUI,
  };
})(window);
