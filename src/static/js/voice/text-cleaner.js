/**
 * Prepares tutor text for speech synthesis (avoids reading raw markdown/symbols).
 */
export function cleanTextForSpeech(raw) {
  if (!raw || typeof raw !== "string") return "";

  let text = raw;

  // Fenced code blocks ```lang ... ```
  text = text.replace(/```(\w*)\n?([\s\S]*?)```/gi, (_, lang, code) => {
    const label = lang ? `${lang} code block` : "code block";
    const snippet = code.trim().slice(0, 120);
    const suffix = code.trim().length > 120 ? ", truncated" : "";
    return ` ${label} starting. ${snippet}${suffix}. Code block ends. `;
  });

  // Inline code `x`
  text = text.replace(/`([^`]+)`/g, " $1 ");

  // Markdown links [text](url) → text
  text = text.replace(/\[([^\]]+)\]\([^)]+\)/g, " $1 ");

  // Headings / list markers
  text = text.replace(/^#{1,6}\s+/gm, "");
  text = text.replace(/^\s*[-*+]\s+/gm, "");
  text = text.replace(/^\s*\d+\.\s+/gm, "");

  // URLs — short hint only
  text = text.replace(/https?:\/\/\S+/gi, " link ");

  // Collapse symbol runs that TTS reads poorly
  text = text.replace(/[{}[\]|\\<>#*_~]/g, " ");
  text = text.replace(/\s+/g, " ").trim();

  return text;
}
