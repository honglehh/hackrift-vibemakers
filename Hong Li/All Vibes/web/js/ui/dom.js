// Tiny DOM helpers.

/** el("div", {class: "x", onclick: fn, style: "..."}, child, "text", ...) */
export function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2), v);
    else if (k === "value") n.value = v;
    else if (k === "html") n.innerHTML = v;
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== "") n.append(c instanceof Node ? c : String(c));
  return n;
}

let toastTimer = 0;
export function toast(text, seconds = 3.5, kind = "") {
  let t = document.getElementById("toast");
  if (!t) {
    t = el("div", { id: "toast", class: "toast card" });
    document.body.append(t);
  }
  t.className = `toast card ${kind}`;
  t.textContent = text;
  t.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add("hidden"), seconds * 1000);
}
