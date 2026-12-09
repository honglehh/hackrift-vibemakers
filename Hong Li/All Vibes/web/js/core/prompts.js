// Prompts (asl/db.py random_prompt / playable_words / word_sequence / alt_sign) over data/prompts.json.
import { DATA } from "./data.js";

const pick = (xs) => xs[Math.floor(Math.random() * xs.length)];
export const isWordSign = (id) => typeof id === "string" && id.length > 1 && id !== "NONE";
export const label = (id) => (DATA.signs[id] && DATA.signs[id].word) || id;

/** Steps for a word: its fingerspelling, or (style "sign") its word sign. */
export const wordSequence = (letters, signId, style) => (signId && style === "sign" ? [signId] : [...letters]);
/** Style "both": spell the word OR make its sign - the sign finishes it at once. */
export const altSign = (signId, style) => (signId && style === "both" ? signId : null);

export const allWords = () => DATA.prompts.filter((p) => p.type === "word")
  .sort((a, b) => a.difficulty - b.difficulty || (a.text < b.text ? -1 : a.text > b.text ? 1 : 0));

export function playableWords(style, only = null) {
  const keep = only && only.size ? only : null;
  return allWords().filter((p) => (!keep || keep.has(p.text)) && (style === "spell" || p.sign));
}

function fromRow(p, style) {
  return { id: p.id, text: p.text, type: p.type, difficulty: p.difficulty, style,
    sequence: p.type === "word" ? wordSequence(p.seq, p.sign, style) : [...p.seq], alt_sign: p.type === "word" ? altSign(p.sign, style) : null };
}

export const allLetters = () => DATA.prompts.filter((p) => p.type === "alphabet").sort((a, b) => (a.text < b.text ? -1 : 1));

/** The prompts a Learn pick allows for a mode: picked letters, picked words (that can be played in this style),
 *  or both in mixed mode. Empty = nothing picked for that mode, so every prompt of it is fair game. */
export function pickedRows(only, type = null, style = "spell") {
  if (!only || !only.size) return [];
  const letters = type === "word" ? [] : allLetters().filter((p) => only.has(p.text));
  const words = type === "alphabet" ? [] : playableWords(style, only);
  return letters.concat(words);
}

/** difficulty: 1-3 or null; type: "alphabet" | "word" | null; only: Set of picked letters and word texts. */
export function randomPrompt(difficulty = null, type = null, excludeId = null, style = "spell", only = null) {
  let rows = pickedRows(only, type, style);
  if (rows.length) {
    if (excludeId !== null && rows.length > 1) rows = rows.filter((r) => r.id !== excludeId);
    return fromRow(pick(rows), style);
  }
  rows = DATA.prompts.filter((p) => (!(style !== "spell" && type === "word") || p.sign)
    && (!difficulty || p.difficulty === difficulty) && (!type || p.type === type) && (excludeId === null || p.id !== excludeId));
  if (!rows.length) {
    if (difficulty || type || excludeId !== null) return randomPrompt(null, null, null, style);
    throw new Error("No prompts");
  }
  const row = pick(rows);
  if (row.type === "word" && style !== "spell" && !row.sign && type === null) return randomPrompt(difficulty, "word", excludeId, style);
  return fromRow(row, style);
}
