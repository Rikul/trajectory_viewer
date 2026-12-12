// Turn a trajectory file's text into JSON: a single JSON document, or JSON Lines (one record per line, as
// Claude Code, Codex CLI and `claude -p --output-format stream-json` write them). Also used by server.ts,
// which only validates.

/** True for names that should always be read line by line. */
export const isJsonlName = (name: string): boolean => /\.(jsonl|ndjson)$/i.test(name);

export interface ParsedFile {
  /** The JSON document, or the array of JSON Lines records. */
  data: unknown;
  /** 1-based numbers of JSON Lines lines that were damaged and skipped. */
  skipped: number[];
}

/**
 * Parse `text` as JSON, or as JSON Lines when the name says so or it isn't one JSON document.
 *
 * Real session logs get damaged: a crash can leave a run of NUL bytes where a write was due, or a half-written
 * record (at the end of a log still being written, or mid-file when a session resumed after a crash). So NUL
 * bytes are removed (valid JSON never contains them raw) and unparseable lines are skipped and reported, as
 * long as most lines parse. Throws a SyntaxError naming the first bad line when they don't.
 */
export function parseTrajectoryFile(text: string, name = ""): ParsedFile {
  if (!isJsonlName(name)) {
    try {
      return { data: JSON.parse(text), skipped: [] };
    } catch (e) {
      if (!text.includes("\n")) throw e;
    }
  }
  const records: unknown[] = [];
  const skipped: number[] = [];
  let lastLine = 0;
  text.split(/\r?\n/).forEach((raw, i) => {
    const line = raw.replace(/\0+/g, "").trim();
    if (!line) return;
    lastLine = i + 1;
    try {
      records.push(JSON.parse(line));
    } catch {
      skipped.push(i + 1);
    }
  });
  if (!records.length && !skipped.length) throw new SyntaxError("no JSON records");
  // A cut-off final record is routine (the log is still being written), so it doesn't count against the file.
  const damaged = skipped.filter((n) => n !== lastLine).length;
  if (!records.length || damaged >= records.length) throw new SyntaxError(`line ${skipped[0]} is not valid JSON`);
  return { data: records, skipped };
}

/** parseTrajectoryFile, keeping only the data. */
export const parseTrajectoryText = (text: string, name = ""): unknown => parseTrajectoryFile(text, name).data;
