// Turn a trajectory file's text into JSON: a single JSON document, or JSON Lines (one record per line, as
// Claude Code, Codex CLI and `claude -p --output-format stream-json` write them). Mirrored in server.ts,
// which only validates.

/** True for names that should always be read line by line. */
export const isJsonlName = (name: string): boolean => /\.(jsonl|ndjson)$/i.test(name);

/**
 * Parse `text` as JSON, or as JSON Lines when the name says so or it isn't one JSON document.
 * JSON Lines become an array of records; blank lines are skipped and an unparseable *last* line is dropped,
 * since a log that is still being written (a live Claude Code session) can end mid-record.
 * Throws a SyntaxError naming the first bad line otherwise.
 */
export function parseTrajectoryText(text: string, name = ""): unknown {
  if (!isJsonlName(name)) {
    try {
      return JSON.parse(text);
    } catch (e) {
      if (!text.includes("\n")) throw e;
    }
  }
  const lines = text.split(/\r?\n/);
  let last = lines.length - 1;
  while (last >= 0 && !lines[last].trim()) last--;
  const records: unknown[] = [];
  for (let i = 0; i <= last; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    try {
      records.push(JSON.parse(line));
    } catch {
      if (i === last && records.length) break; // truncated final record
      throw new SyntaxError(`line ${i + 1} is not valid JSON`);
    }
  }
  if (!records.length) throw new SyntaxError("no JSON records");
  return records;
}
