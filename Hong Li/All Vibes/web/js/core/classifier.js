// Static-letter classifier (asl/classifier.py): StandardScaler + MLP, run on 63 features, with the
// same strict rejection (confidence, margin to the runner-up, NONE class) and 5-frame smoothing.
import { cfg } from "./settings.js";

export class SignClassifier {
  /** model: data/classifier.json (or a retrained model from the server). */
  constructor(model) {
    this.setModel(model);
    this.history = [];
  }

  setModel(model) {
    this.model = model;
    this.classes = model.classes;
    // flatten the weight matrices for speed: W[l] is (in, out) row-major
    this.layers = model.weights.map((w, l) => ({
      w: Float64Array.from(w.flat()), nin: w.length, nout: w[0].length, b: Float64Array.from(model.biases[l]),
    }));
  }

  reset() { this.history = []; }

  probabilities(features) {
    const { mean, scale } = this.model;
    let x = Float64Array.from(features, (v, i) => (v - mean[i]) / (scale[i] || 1));
    this.layers.forEach((L, li) => {
      const y = Float64Array.from(L.b);
      for (let i = 0; i < L.nin; i++) {
        const xi = x[i];
        if (xi === 0) continue;
        const row = i * L.nout;
        for (let j = 0; j < L.nout; j++) y[j] += xi * L.w[row + j];
      }
      if (li < this.layers.length - 1) for (let j = 0; j < y.length; j++) y[j] = y[j] > 0 ? y[j] : 0;   // relu
      x = y;
    });
    let mx = -Infinity;
    for (const v of x) mx = Math.max(mx, v);
    let s = 0;
    const p = Float64Array.from(x, (v) => { const e = Math.exp(v - mx); s += e; return e; });
    for (let j = 0; j < p.length; j++) p[j] /= s;
    return p;
  }

  /** -> {label (accepted letter or null), top_label, confidence, margin, top3, reason} */
  predict(features, minConfidence = null, smooth = true) {
    let probs = this.probabilities(features);
    if (smooth) {
      this.history.push(probs);
      while (this.history.length > cfg.SMOOTHING_FRAMES) this.history.shift();
      probs = probs.map((_, j) => this.history.reduce((s, h) => s + h[j], 0) / this.history.length);
    }
    const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]);
    const [top, second] = order;
    const label = this.classes[top];
    const conf = probs[top], margin = probs[top] - probs[second];
    const top3 = order.slice(0, 3).map((i) => [this.classes[i], probs[i]]);
    let need = cfg.CONFIDENCE_THRESHOLD;
    if (minConfidence && label in minConfidence) need = Math.max(need, minConfidence[label]);
    const res = (lab, reason) => ({ label: lab, top_label: label, confidence: conf, margin, top3, reason });
    if (label === cfg.NONE_LABEL) return res(null, "not an ASL letter");
    if (conf < need) return res(null, `confidence ${conf.toFixed(2)} < ${need.toFixed(2)}`);
    if (margin < cfg.MARGIN_THRESHOLD) {
      return res(null, `ambiguous with ${this.classes[second]} (margin ${margin.toFixed(2)})`);
    }
    return res(label, "");
  }
}
