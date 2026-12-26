// Inspect only prose, leaving the captured message itself intact. An unmatched
// opening fence must not hide native context appended by the host.
export function outsideCodeFences(text: string): string {
  const prose: string[] = [];
  let start = 0;
  let open: { index: number; marker: string } | undefined;
  for (const line of text.matchAll(/^ {0,3}(`{3,}|~{3,})([^\n\r]*)/gm)) {
    const marker = line[1]!;
    const rest = line[2]!;
    if (!open) {
      if (marker[0] !== "`" || !rest.includes("`")) open = { index: line.index, marker };
    } else if (marker.startsWith(open.marker) && !rest.trim()) {
      prose.push(text.slice(start, open.index));
      start = line.index + line[0].length;
      open = undefined;
    }
  }
  return prose.length ? prose.join("") + text.slice(start) : text;
}

// Text an agent's own harness puts in the user's turn: command output, background task notices, messages from other agents.
// Nobody typed it, so it is neither a prompt nor a session name.
export const HARNESS_TEXT =
  /^(?:(?:Another Claude session sent a message(?: while you were working)?:\s*)?<(?:agent-message|teammate-message|cross-session-message)(?=[\s>])|<(?:command-name|command-message|command-args|local-command-stdout|local-command-stderr|local-command-caveat|bash-input|bash-stdout|bash-stderr|task-notification|system-reminder|ci-monitor-event|scheduled-task)(?=[\s>])|\[[A-Z -]+ - NOT USER INPUT\]|\[Request interrupted)/;
