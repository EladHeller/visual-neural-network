// Tiny, inspectable reverse-mode autodiff for the three real networks.
// Matrices are row-major. Each operation records its vector-Jacobian product.
export const SIZE = 24;
export const PATCH = 6;
export type Architecture = 'dense' | 'cnn' | 'transformer';
export type Objective = 'single' | 'multi';
export type Example = { pixels: number[]; target: number[] };
export type MatrixView = { rows: number; cols: number; values: number[]; name: string };

export type DenseInput = 'pixels' | 'projection';
export function project(pixels: number[]) {
  let x0=SIZE,y0=SIZE,x1=-1,y1=-1;
  pixels.forEach((v,n)=>{if(v>0){const x=n%SIZE,y=Math.floor(n/SIZE);x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);}});
  const width=Math.max(0,x1-x0+1),height=Math.max(0,y1-y0+1);
  const normalized=Array<number>(SIZE*SIZE).fill(0);
  if(width&&height){
    const scale=(SIZE-4)/Math.max(width,height),w=Math.max(1,Math.round(width*scale)),h=Math.max(1,Math.round(height*scale));
    const ox=Math.floor((SIZE-w)/2),oy=Math.floor((SIZE-h)/2);
    for(let y=0;y<h;y++)for(let x=0;x<w;x++)normalized[(oy+y)*SIZE+ox+x]=pixels[(y0+Math.min(height-1,Math.floor(y*height/h)))*SIZE+x0+Math.min(width-1,Math.floor(x*width/w))];
  }
  const rows=Array<number>(SIZE).fill(0),cols=Array<number>(SIZE).fill(0);
  normalized.forEach((v,n)=>{rows[Math.floor(n/SIZE)]+=v/SIZE;cols[n%SIZE]+=v/SIZE;});
  return {normalized,features:[...rows,...cols,width/SIZE,height/SIZE],width,height};
}

export function random(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}
export class Tensor {
  readonly rows: number;
  readonly cols: number;
  readonly v: Float64Array;
  readonly g: Float64Array;
  constructor(rows: number, cols: number, values?: ArrayLike<number>) {
    this.rows = rows; this.cols = cols;
    this.v = values ? Float64Array.from(values) : new Float64Array(rows * cols);
    this.g = new Float64Array(rows * cols);
  }
  view(name: string): MatrixView {
    return { rows: this.rows, cols: this.cols, values: Array.from(this.v), name };
  }
}

class Tape {
  private backwardOps: (() => void)[] = [];
  backward() {
    for (let i = this.backwardOps.length - 1; i >= 0; i--) this.backwardOps[i]();
  }
  mat(a: Tensor, b: Tensor) {
    if (a.cols !== b.rows) throw new Error('Matrix dimension mismatch');
    const o = new Tensor(a.rows, b.cols);
    for (let i = 0; i < a.rows; i++) for (let k = 0; k < a.cols; k++) {
      const ai = i * a.cols + k;
      for (let j = 0; j < b.cols; j++) o.v[i * b.cols + j] += a.v[ai] * b.v[k * b.cols + j];
    }
    this.backwardOps.push(() => {
      for (let i = 0; i < a.rows; i++) for (let k = 0; k < a.cols; k++) {
        const ai = i * a.cols + k;
        for (let j = 0; j < b.cols; j++) {
          const bi = k * b.cols + j, g = o.g[i * b.cols + j];
          a.g[ai] += g * b.v[bi]; b.g[bi] += g * a.v[ai];
        }
      }
    });
    return o;
  }
  add(a: Tensor, b: Tensor) {
    if (a.cols !== b.cols || (a.rows !== b.rows && b.rows !== 1)) throw new Error('Add mismatch');
    const o = new Tensor(a.rows, a.cols);
    for (let i = 0; i < o.v.length; i++) o.v[i] = a.v[i] + b.v[i % b.v.length];
    this.backwardOps.push(() => {
      for (let i = 0; i < o.v.length; i++) { a.g[i] += o.g[i]; b.g[i % b.v.length] += o.g[i]; }
    });
    return o;
  }
  transpose(a: Tensor) {
    const o = new Tensor(a.cols, a.rows);
    for (let i = 0; i < a.rows; i++) for (let j = 0; j < a.cols; j++) o.v[j * a.rows + i] = a.v[i * a.cols + j];
    this.backwardOps.push(() => {
      for (let i = 0; i < a.rows; i++) for (let j = 0; j < a.cols; j++) a.g[i * a.cols + j] += o.g[j * a.rows + i];
    });
    return o;
  }
  scale(a: Tensor, n: number) {
    const o = new Tensor(a.rows, a.cols, a.v.map(x => x * n));
    this.backwardOps.push(() => { for (let i = 0; i < a.v.length; i++) a.g[i] += o.g[i] * n; });
    return o;
  }
  relu(a: Tensor) {
    const o = new Tensor(a.rows, a.cols, a.v.map(x => Math.max(0, x)));
    this.backwardOps.push(() => { for (let i = 0; i < a.v.length; i++) if (a.v[i] > 0) a.g[i] += o.g[i]; });
    return o;
  }
  softmax(a: Tensor) {
    const o = new Tensor(a.rows, a.cols);
    for (let r = 0; r < a.rows; r++) {
      const start = r * a.cols;
      let max = -Infinity, sum = 0;
      for (let j = 0; j < a.cols; j++) max = Math.max(max, a.v[start + j]);
      for (let j = 0; j < a.cols; j++) { const i = start + j; o.v[i] = Math.exp(a.v[i] - max); sum += o.v[i]; }
      for (let j = 0; j < a.cols; j++) o.v[start + j] /= sum;
    }
    this.backwardOps.push(() => {
      for (let r = 0; r < a.rows; r++) {
        const start = r * a.cols;
        let dot = 0;
        for (let j = 0; j < a.cols; j++) dot += o.g[start + j] * o.v[start + j];
        for (let j = 0; j < a.cols; j++) { const i = start + j; a.g[i] += o.v[i] * (o.g[i] - dot); }
      }
    });
    return o;
  }
  norm(a: Tensor) {
    // Layer normalization over each token's features, without affine parameters.
    const o = new Tensor(a.rows, a.cols), inv = new Float64Array(a.rows);
    for (let r = 0; r < a.rows; r++) {
      const start = r * a.cols;
      let mean = 0, variance = 0;
      for (let j = 0; j < a.cols; j++) mean += a.v[start + j] / a.cols;
      for (let j = 0; j < a.cols; j++) variance += (a.v[start + j] - mean) ** 2 / a.cols;
      inv[r] = 1 / Math.sqrt(variance + 1e-5);
      for (let j = 0; j < a.cols; j++) o.v[start + j] = (a.v[start + j] - mean) * inv[r];
    }
    this.backwardOps.push(() => {
      for (let r = 0; r < a.rows; r++) {
        const start = r * a.cols;
        let mean = 0, dot = 0;
        for (let j = 0; j < a.cols; j++) { const i = start + j; mean += o.g[i] / a.cols; dot += o.g[i] * o.v[i] / a.cols; }
        for (let j = 0; j < a.cols; j++) { const i = start + j; a.g[i] += inv[r] * (o.g[i] - mean - o.v[i] * dot); }
      }
    });
    return o;
  }
  flatten(a: Tensor) {
    const o = new Tensor(1, a.v.length, a.v);
    this.backwardOps.push(() => { for (let i = 0; i < a.v.length; i++) a.g[i] += o.g[i]; });
    return o;
  }
  concat(a: Tensor, b: Tensor) {
    if (a.rows !== b.rows) throw new Error('Concat mismatch');
    const o = new Tensor(a.rows, a.cols + b.cols);
    for (let r = 0; r < a.rows; r++) {
      o.v.set(a.v.subarray(r * a.cols, (r + 1) * a.cols), r * o.cols);
      o.v.set(b.v.subarray(r * b.cols, (r + 1) * b.cols), r * o.cols + a.cols);
    }
    this.backwardOps.push(() => {
      for (let r = 0; r < a.rows; r++) {
        for (let j = 0; j < a.cols; j++) a.g[r * a.cols + j] += o.g[r * o.cols + j];
        for (let j = 0; j < b.cols; j++) b.g[r * b.cols + j] += o.g[r * o.cols + a.cols + j];
      }
    });
    return o;
  }
  pool(a: Tensor, side: number) {
    // Non-overlapping 2x2 average pooling, preserving the spatial arrangement.
    const outSide = Math.floor(side / 2);
    const o = new Tensor(outSide * outSide, a.cols);
    for (let y = 0; y < outSide; y++) for (let x = 0; x < outSide; x++) {
      for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
        const from = ((y * 2 + dy) * side + x * 2 + dx) * a.cols;
        const to = (y * outSide + x) * a.cols;
        for (let c = 0; c < a.cols; c++) o.v[to + c] += a.v[from + c] / 4;
      }
    }
    this.backwardOps.push(() => {
      for (let y = 0; y < outSide; y++) for (let x = 0; x < outSide; x++) {
        for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
          const from = ((y * 2 + dy) * side + x * 2 + dx) * a.cols;
          const to = (y * outSide + x) * a.cols;
          for (let c = 0; c < a.cols; c++) a.g[from + c] += o.g[to + c] / 4;
        }
      }
    });
    return o;
  }
}

function windows(pixels: number[], size: number, stride: number, padding: number) {
  const side = Math.floor((SIZE + 2 * padding - size) / stride) + 1;
  const o = new Tensor(side * side, size * size);
  for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) {
    for (let dy = 0; dy < size; dy++) for (let dx = 0; dx < size; dx++) {
      const iy = y * stride + dy - padding, ix = x * stride + dx - padding;
      if (iy >= 0 && iy < SIZE && ix >= 0 && ix < SIZE) o.v[(y * side + x) * o.cols + dy * size + dx] = pixels[iy * SIZE + ix];
    }
  }
  return o;
}

export type Inspection = { scores: number[]; layers: MatrixView[]; weights: MatrixView[]; attention: MatrixView[]; biases: MatrixView[]; parameters: number };
export function parameterCount(arch: Architecture, classes: number) {
  if (arch === 'dense') return (SIZE * SIZE + 1) * 24 + 25 * classes;
  if (arch === 'cnn') return 10 * 8 + (6 * 6 * 8 + 1) * 24 + 25 * classes;
  return (PATCH * PATCH + 1) * 16 + 16 * 16 + 6 * 17 * 8 + 17 * 16 + 17 * 24 + 25 * 16 + 257 * classes;
}
export class Network {
  readonly architecture: Architecture;
  readonly objective: Objective;
  readonly classes: number;
  readonly denseInput: DenseInput;
  readonly parameters = new Map<string, Tensor>();
  private moments = new Map<string, { m: Float64Array; v: Float64Array }>();
  private tick = 0;
  private rng: () => number;
  constructor(architecture: Architecture, classes: number, objective: Objective = 'single', seed = 42, denseInput: DenseInput = 'pixels') {
    this.architecture = architecture; this.classes = classes; this.objective = objective; this.denseInput=denseInput;
    this.rng = random(seed);
    if (architecture === 'dense') {
      this.linearParams('hidden', denseInput==='projection'?SIZE*2+2:SIZE*SIZE, 24);
      this.linearParams('output', 24, classes);
    } else if (architecture === 'cnn') {
      this.linearParams('kernel', 9, 8);
      this.linearParams('hidden', 6 * 6 * 8, 24);
      this.linearParams('output', 24, classes);
    } else {
      this.linearParams('embedding', PATCH * PATCH, 16);
      this.param('position', 16, 16, 0.15);
      for (let head = 0; head < 2; head++) for (const part of ['Q', 'K', 'V']) this.linearParams(part + head, 16, 8);
      this.linearParams('mix', 16, 16);
      this.linearParams('ff1', 16, 24);
      this.linearParams('ff2', 24, 16);
      this.linearParams('output', 16 * 16, classes);
    }
  }
  private param(name: string, rows: number, cols: number, scale: number) {
    const t = new Tensor(rows, cols, Array.from({ length: rows * cols }, () => (this.rng() * 2 - 1) * scale));
    this.parameters.set(name, t);
    this.moments.set(name, { m: new Float64Array(t.v.length), v: new Float64Array(t.v.length) });
  }
  private linearParams(name: string, input: number, output: number) {
    this.param(name + '.W', input, output, Math.sqrt(6 / (input + output)));
    this.param(name + '.b', 1, output, 0);
  }
  private linear(t: Tape, x: Tensor, name: string) {
    return t.add(t.mat(x, this.parameters.get(name + '.W')!), this.parameters.get(name + '.b')!);
  }
  private forward(pixels: number[], inspect = false) {
    if (pixels.length !== SIZE * SIZE) throw new Error('Invalid image size');
    const t = new Tape(), layers: MatrixView[] = [], attention: MatrixView[] = [];
    const record = (name: string, a: Tensor) => { if (inspect) layers.push(a.view(name)); return a; };
    let logits: Tensor;
    if (this.architecture === 'dense') {
      const input=this.denseInput==='projection'?project(pixels).features:pixels;
      const x = record('Input numbers', new Tensor(1, input.length, input));
      const h = record('Dense + ReLU', t.relu(this.linear(t, x, 'hidden')));
      logits = this.linear(t, h, 'output');
    } else if (this.architecture === 'cnn') {
      // im2col is exactly a shared 3x3 cross-correlation at stride 2, padding 1.
      const x = windows(pixels, 3, 2, 1);
      const maps = record('Convolution + ReLU (12×12×8)', t.relu(this.linear(t, x, 'kernel')));
      const pooled = record('Average pool (6×6×8)', t.pool(maps, 12));
      const h = record('Dense + ReLU', t.relu(this.linear(t, t.flatten(pooled), 'hidden')));
      logits = this.linear(t, h, 'output');
    } else {
      const patches = record('16 image patches', windows(pixels, PATCH, PATCH, 0));
      const x = record('Patch embedding + position', t.add(this.linear(t, patches, 'embedding'), this.parameters.get('position')!));
      const heads = [];
      for (let h = 0; h < 2; h++) {
        const q = this.linear(t, x, 'Q' + h), k = this.linear(t, x, 'K' + h), v = this.linear(t, x, 'V' + h);
        record('Q' + (h + 1), q); record('K' + (h + 1), k); record('V' + (h + 1), v);
        const a = t.softmax(t.scale(t.mat(q, t.transpose(k)), 1 / Math.sqrt(8)));
        if (inspect) attention.push(a.view('Attention head ' + (h + 1)));
        heads.push(t.mat(a, v));
      }
      const mix = this.linear(t, t.concat(heads[0], heads[1]), 'mix');
      const afterAttention = record('Attention + residual + norm', t.norm(t.add(x, mix)));
      const ff = record('Token-wise feed-forward', t.relu(this.linear(t, afterAttention, 'ff1')));
      const afterFF = record('Feed-forward + residual + norm', t.norm(t.add(afterAttention, this.linear(t, ff, 'ff2'))));
      logits = this.linear(t, t.flatten(afterFF), 'output');
    }
    record('Logits', logits);
    const scores = this.objective === 'single' ? Array.from(t.softmax(logits).v) : Array.from(logits.v, x => 1 / (1 + Math.exp(-x)));
    return { t, logits, scores, layers, attention };
  }
  predict(pixels: number[]) { return this.forward(pixels).scores; }
  inspect(pixels: number[]): Inspection {
    const { scores, layers, attention } = this.forward(pixels, true);
    const names = this.architecture === 'cnn' ? ['kernel.W', 'hidden.W', 'output.W'] : this.architecture === 'dense' ? ['hidden.W', 'output.W'] : ['embedding.W', 'position', 'Q0.W', 'K0.W', 'V0.W', 'Q1.W', 'K1.W', 'V1.W', 'mix.W', 'ff1.W', 'ff2.W', 'output.W'];
    return { scores, layers, attention, weights: names.map(n => this.parameters.get(n)!.view(n)), biases: Array.from(this.parameters.entries()).filter(([n]) => n.endsWith('.b')).map(([n,p]) => p.view(n)), parameters: this.parameterCount() };
  }
  parameterCount() { return Array.from(this.parameters.values()).reduce((n, p) => n + p.v.length, 0); }
  private lossFrom(logits: Tensor, target: number[]) {
    if (this.objective === 'multi') {
      return target.reduce((s, y, i) => s + Math.max(logits.v[i], 0) - logits.v[i] * y + Math.log1p(Math.exp(-Math.abs(logits.v[i]))), 0) / target.length;
    }
    const max = Math.max(...logits.v);
    const logSumExp = max + Math.log(logits.v.reduce((sum, z) => sum + Math.exp(z - max), 0));
    return logSumExp - target.reduce((sum, y, i) => sum + y * logits.v[i], 0);
  }
  evaluate(example: Example) {
    const { logits, scores } = this.forward(example.pixels);
    return { scores, loss: this.lossFrom(logits, example.target) };
  }
  loss(example: Example) { return this.evaluate(example).loss; }
  gradient(example: Example) {
    for (const p of this.parameters.values()) p.g.fill(0);
    const { t, logits, scores } = this.forward(example.pixels);
    const loss = this.lossFrom(logits, example.target);
    const factor = this.objective === 'multi' ? 1 / this.classes : 1;
    for (let i = 0; i < scores.length; i++) logits.g[i] = (scores[i] - example.target[i]) * factor;
    t.backward();
    return loss;
  }
  train(example: Example, rate = 0.003) {
    const loss = this.gradient(example);
    this.tick++;
    const c1 = 1 - 0.9 ** this.tick, c2 = 1 - 0.999 ** this.tick;
    for (const [name, p] of this.parameters) {
      const { m, v } = this.moments.get(name)!;
      for (let i = 0; i < p.v.length; i++) {
        const g = Math.max(-5, Math.min(5, p.g[i]));
        m[i] = 0.9 * m[i] + 0.1 * g;
        v[i] = 0.999 * v[i] + 0.001 * g * g;
        p.v[i] -= rate * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8);
      }
    }
    return loss;
  }
}
export function correct(scores: number[], target: number[], objective: Objective) {
  if (objective === 'multi') return scores.every((s, i) => Number(s >= 0.5) === target[i]);
  return scores.indexOf(Math.max(...scores)) === target.indexOf(Math.max(...target));
}
