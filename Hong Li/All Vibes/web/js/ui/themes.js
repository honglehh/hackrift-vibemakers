// The three themes (ui/toolkit.py FESTIVAL / WINTER / AUTUMN), applied as CSS variables.

export const THEMES = {
  FESTIVAL: { name: "FESTIVAL", label: "Festival", scene: "festival", bg: "#F6CB3F", bg2: "#FBE27F", panel: "#FFF8E7",
    panel_hi: "#FFEDB8", accent: "#2D4EB5", accent2: "#E64D8D", text: "#1E2A5A", muted: "#5E6489", good: "#2E9F5E",
    bad: "#E2453B", warn: "#EE8320", ink: "#1E2A5A", soft: "#7FA7EE", track: "#DED2B0",
    confetti: ["#2D4EB5", "#E64D8D", "#2E9F5E", "#E2453B", "#7B52C1", "#7FA7EE", "#FFFFFF"] },
  WINTER: { name: "WINTER", label: "Winter Blue", scene: "winter", bg: "#8EBEEC", bg2: "#E2F0FF", panel: "#F7FBFF",
    panel_hi: "#DCEBFB", accent: "#1D55C4", accent2: "#7357D6", text: "#132B5C", muted: "#4F6390", good: "#24976F",
    bad: "#D63C4C", warn: "#EE8A22", ink: "#132B5C", soft: "#8DC2F0", track: "#CFDDF0",
    confetti: ["#FFFFFF", "#F2F8FF", "#CFE4FA", "#FFFFFF"] },
  AUTUMN: { name: "AUTUMN", label: "Autumn", scene: "autumn", bg: "#EDAF78", bg2: "#FADDB6", panel: "#FFF6EA",
    panel_hi: "#FBE2C4", accent: "#B5432A", accent2: "#8A3B66", text: "#4A281A", muted: "#85604B", good: "#5E8F38",
    bad: "#C0332A", warn: "#E0952A", ink: "#4A281A", soft: "#F2BE72", track: "#EAD2B4",
    confetti: ["#C8502D", "#E3A12F", "#A3341E", "#7A8F38", "#D9782A", "#8C4A2A"] },
};

export function applyTheme(name) {
  const th = THEMES[name] || THEMES.FESTIVAL;
  const root = document.documentElement.style;
  for (const k of ["bg", "bg2", "panel", "panel_hi", "accent", "accent2", "text", "muted", "good", "bad", "warn", "ink", "soft", "track"]) {
    root.setProperty(`--${k.replace("_", "-")}`, th[k]);
  }
  document.documentElement.dataset.theme = th.name;
  return th;
}

export const currentTheme = () => THEMES[document.documentElement.dataset.theme] || THEMES.FESTIVAL;
