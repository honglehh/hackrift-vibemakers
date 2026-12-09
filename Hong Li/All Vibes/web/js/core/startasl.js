// Start ASL reference videos for the word signs (asl/startasl.py): YouTube clips from Start ASL's
// free dictionary (startasl.com). Two signs have no stand-alone clip there (I LOVE YOU, ME).
export const VIDEOS = {
  "HELLO": "MbggypBmHGw", "THANK-YOU": "bT5i7wnxE0U", "PLEASE": "K0mD_RcESHI",
  "SORRY": "kFCHRYDApmY", "YES": "DAWUn-AliYE", "NO": "I1USnQaJoIc",
  "HELP": "c05MRgIknrI", "MORE": "wJXgkXBCrgY", "EAT": "kI7EQIAm-tE",
  "DRINK": "FAN-FyuC2Ag", "WATER": "TbSmrS98qls", "MOTHER": "a91pdNQLaQQ",
  "FATHER": "s9oGrlC7fTQ", "LOVE": "acuLIieGEQ0", "FRIEND": "QuEmlb18B5U",
  "FAMILY": "Eq8J2ScFCXA", "HOME": "8uT5gJsmn_k", "SCHOOL": "ZcSnzlIWLjo",
  "WORK": "r_YNkj6ATJ8", "NAME": "yT-tvthXGO8", "WHAT": "Gm0CzJ0ao-E",
  "WHERE": "4T2BfSwTIl8", "WHO": "YtdyNWX9i38", "WHY": "Yoryobv213E",
  "HOW": "9GMloNPSwXE", "WHEN": "jqETPcWlF9M", "GOOD": "-BtJYY-DjxE",
  "BAD": "rkN0jIYVboc", "HAPPY": "b6qujuJcoCc", "SAD": "JZh5zwHXcX4",
  "WANT": "dZw1yl5Q31I", "NEED": "LuXVnZowKec", "LIKE": "LglPEe3z6jE",
  "KNOW": "qiWTCOA6WNs", "UNDERSTAND": "plJHFy1RcMI", "FINISH": "wvcnrqDEIko",
  "AGAIN": "IYkQDfqwMRM", "STOP": "wKz60If6hdY", "GO": "it8ALZu5oqs",
  "COME": "H56ab4aMK00", "BATHROOM": "asMlP8vqzHU", "MILK": "b8X9rzVXn-Q",
  "BOOK": "yFh2FpyHFbs", "PLAY": "6xs4I00DPNc", "SLEEP": "HYuzCocLjLU",
  "YOU": "rD8FdcFrj4A", "DEAF": "a3qC7RTkDFo", "FINE": "rZSdQbE7Uyw",
};

export const signForWord = (word) => {
  if (!word) return null;
  const key = String(word).toUpperCase().trim().split(/\s+/).join("-");
  return VIDEOS[key] ? key : null;
};

/** The clip for the current step: the sign being made, else the "or sign" shortcut, else the word's sign. */
export function videoSign(target, alt = null, word = null) {
  for (const s of [target, alt, signForWord(word)]) if (s && VIDEOS[s]) return s;
  return null;
}

/** Muted, looping, no-controls YouTube player for a sign (null when it has no clip). */
export function embed(sign) {
  const id = VIDEOS[sign];
  if (!id) return null;
  const f = document.createElement("iframe");
  f.src = `https://www.youtube-nocookie.com/embed/${id}?autoplay=1&mute=1&loop=1&playlist=${id}&controls=0&rel=0&playsinline=1&modestbranding=1`;
  f.allow = "autoplay; encrypted-media; picture-in-picture";
  f.title = `Start ASL: ${sign}`;
  f.referrerPolicy = "strict-origin-when-cross-origin";
  f.style.cssText = "border:0;width:100%;height:100%;display:block";
  return f;
}
export const watchUrl = (sign) => (VIDEOS[sign] ? `https://www.youtube.com/watch?v=${VIDEOS[sign]}` : null);
