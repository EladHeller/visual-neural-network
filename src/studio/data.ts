import { SIZE, random } from './network';
import type { Example, Objective } from './network';

export type TaskId = 'shapes' | 'relation' | 'multi' | 'hebrew' | 'latin' | 'pairs';
export type Task = { id: TaskId; title: string; description: string; labels: string[]; objective: Objective; strata: number };
const shapeLabels = ['עיגול', 'ריבוע', 'משולש', 'איקס'];
const hebrew = Array.from('אבגדהוזחטיכלמנסעפצקרשתךםןףץ');
const latin = Array.from('ABCDEFGHIJKLMNOPQRSTUVWXYZ');
const pairLetters = ['א', 'ב', 'ג'];
export const TASKS: Task[] = [
  { id: 'shapes', title: 'זיהוי צורות', description: 'איזו צורה מצוירת? הצורות משתנות בגודל, בעובי ובמיקום.', labels: shapeLabels, objective: 'single', strata: 4 },
  { id: 'relation', title: 'קשר בין אזורים רחוקים', description: 'האם שני הסמלים באותה תמונה זהים או שונים? המיקום אינו התשובה.', labels: ['זהים', 'שונים'], objective: 'single', strata: 2 },
  { id: 'multi', title: 'כמה צורות יחד', description: 'אילו צורות מופיעות? אפשר לבחור כמה תוויות, או אף אחת. המודל אינו מחזיר מיקומים.', labels: shapeLabels.slice(0, 3), objective: 'multi', strata: 8 },
  { id: 'hebrew', title: 'כל האלפבית העברי', description: 'זיהוי אות דפוס בודדת, כולל אותיות סופיות. כתב יד הוא בדיקת הכללה קשה יותר.', labels: hebrew, objective: 'single', strata: hebrew.length },
  { id: 'latin', title: 'אלפבית לטיני', description: '26 אותיות גדולות בפונטים, בגדלים ובמיקומים שונים.', labels: latin, objective: 'single', strata: latin.length },
  { id: 'pairs', title: 'קריאת שתי אותיות', description: 'סיווג רצף באורך שתיים מתוך א, ב, ג. אב ובא הן תשובות שונות. זו הדגמת OCR מוגבל, לא מנוע קריאה כללי.', labels: pairLetters.flatMap(a => pairLetters.map(b => a + b)), objective: 'single', strata: 9 },
];
export function taskById(id: TaskId) { return TASKS.find(t => t.id === id)!; }
export const blank = () => new Array<number>(SIZE * SIZE).fill(0);
const oneHot = (n: number, i: number) => Array.from({ length: n }, (_, j) => Number(i === j));
const between = (rng: () => number, a: number, b: number) => a + rng() * (b - a);

function distanceToSegment(x: number, y: number, ax: number, ay: number, bx: number, by: number) {
  const dx = bx - ax, dy = by - ay;
  const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)));
  return Math.hypot(x - ax - t * dx, y - ay - t * dy);
}
function drawShape(out: number[], kind: number, cx: number, cy: number, radius: number, thickness: number, angle: number) {
  const cos = Math.cos(angle), sin = Math.sin(angle);
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    const px = x - cx, py = y - cy;
    const u = cos * px + sin * py, v = -sin * px + cos * py;
    let d: number;
    if (kind === 0) d = Math.abs(Math.hypot(u, v) - radius);
    else if (kind === 1) d = Math.min(
      distanceToSegment(u, v, -radius, -radius, radius, -radius),
      distanceToSegment(u, v, radius, -radius, radius, radius),
      distanceToSegment(u, v, radius, radius, -radius, radius),
      distanceToSegment(u, v, -radius, radius, -radius, -radius));
    else if (kind === 2) d = Math.min(
      distanceToSegment(u, v, 0, -radius, radius, radius),
      distanceToSegment(u, v, radius, radius, -radius, radius),
      distanceToSegment(u, v, -radius, radius, 0, -radius));
    else d = Math.min(distanceToSegment(u, v, -radius, -radius, radius, radius), distanceToSegment(u, v, radius, -radius, -radius, radius));
    if (d <= thickness) out[y * SIZE + x] = 1;
  }
}

const glyphCache = new Map<string, { width: number; height: number; values: number[] }>();
function glyph(char: string, font: string, weight: string) {
  const key = char + font + weight;
  const cached = glyphCache.get(key);
  if (cached) return cached;
  const canvas = document.createElement('canvas');
  canvas.width = 64; canvas.height = 64;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  ctx.font = weight + ' 46px ' + font;
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillStyle = 'black'; ctx.fillText(char, 32, 32);
  const rgba = ctx.getImageData(0, 0, 64, 64).data;
  let minX = 63, minY = 63, maxX = 0, maxY = 0;
  for (let y = 0; y < 64; y++) for (let x = 0; x < 64; x++) if (rgba[(y * 64 + x) * 4 + 3] > 100) {
    minX = Math.min(minX, x); maxX = Math.max(maxX, x); minY = Math.min(minY, y); maxY = Math.max(maxY, y);
  }
  const width = Math.max(1, maxX - minX + 1), height = Math.max(1, maxY - minY + 1);
  const values = Array.from({ length: width * height }, (_, i) => Number(rgba[((minY + Math.floor(i / width)) * 64 + minX + i % width) * 4 + 3] > 100));
  const result = { width, height, values };
  glyphCache.set(key, result); return result;
}
function drawGlyph(out: number[], char: string, cx: number, cy: number, maxWidth: number, maxHeight: number, rng: () => number, heldout: boolean) {
  const fonts = heldout ? ['Georgia, serif', 'Trebuchet MS, sans-serif', 'Courier New, monospace'] : ['Arial, sans-serif', 'Times New Roman, serif', 'Verdana, sans-serif'];
  const g = glyph(char, fonts[Math.floor(rng() * fonts.length)], rng() > 0.55 ? 'bold' : 'normal');
  const factor = Math.min(maxWidth / g.width, maxHeight / g.height);
  const width = Math.max(1, Math.round(g.width * factor)), height = Math.max(1, Math.round(g.height * factor));
  const slant = between(rng, -0.12, 0.12);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const ix = Math.min(g.width - 1, Math.floor(x * g.width / width)), iy = Math.min(g.height - 1, Math.floor(y * g.height / height));
    if (!g.values[iy * g.width + ix]) continue;
    const dx = Math.round(cx - width / 2 + x + slant * (y - height / 2)), dy = Math.round(cy - height / 2 + y);
    if (dx >= 0 && dx < SIZE && dy >= 0 && dy < SIZE) out[dy * SIZE + dx] = 1;
  }
}
export function generate(task: Task, stratum: number, rng: () => number, heldout = false): Example {
  const pixels = blank();
  let target = oneHot(task.labels.length, stratum);
  if (task.id === 'shapes') {
    const r = between(rng, 4, 8);
    drawShape(pixels, stratum, between(rng, r + 2, SIZE - r - 2), between(rng, r + 2, SIZE - r - 2), r, between(rng, 0.65, 1.4), between(rng, -0.35, 0.35));
  } else if (task.id === 'relation') {
    const left = Math.floor(rng() * 3);
    const right = stratum === 0 ? left : (left + 1 + Math.floor(rng() * 2)) % 3;
    // Well separated symbols, variable vertical location and swapped orientation.
    const horizontal = rng() < 0.5;
    const centers = horizontal ? [[4.5, between(rng, 5, 18)], [18.5, between(rng, 5, 18)]] : [[between(rng, 5, 18), 4.5], [between(rng, 5, 18), 18.5]];
    [left, right].forEach((kind, i) => drawShape(pixels, kind, centers[i][0], centers[i][1], between(rng, 2.3, 3.7), between(rng, 0.55, 0.9), between(rng, -0.15, 0.15)));
  } else if (task.id === 'multi') {
    target = task.labels.map((_, i) => Number(Boolean(stratum & (1 << i))));
    const slots = [[5.5, 5.5], [17.5, 5.5], [5.5, 17.5], [17.5, 17.5]];
    for (let i = slots.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [slots[i], slots[j]] = [slots[j], slots[i]]; }
    target.forEach((on, kind) => { if (on) { const [cx, cy] = slots.pop()!; drawShape(pixels, kind, cx + between(rng, -1, 1), cy + between(rng, -1, 1), between(rng, 2.5, 4.4), between(rng, 0.65, 1.15), between(rng, -0.25, 0.25)); } });
  } else if (task.id === 'pairs') {
    const chars = Array.from(task.labels[stratum]);
    chars.forEach((char, i) => drawGlyph(pixels, char, (i === 0 ? 17.5 : 5.5) + between(rng, -1, 1), 12 + between(rng, -2, 2), between(rng, 7, 10), between(rng, 10, 18), rng, heldout));
  } else {
    const size = between(rng, 12, 20);
    drawGlyph(pixels, task.labels[stratum], 12 + between(rng, -2, 2), 12 + between(rng, -2, 2), size, size, rng, heldout);
  }
  return { pixels, target };
}
function shuffle<T>(list: T[], rng: () => number) {
  for (let i = list.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [list[i], list[j]] = [list[j], list[i]]; }
  return list;
}
export function dataset(task: Task, perClass: number, seed = 721) {
  const rng = random(seed), testRng = random(seed + 9187);
  const seen = new Set<string>(), train: Example[] = [], test: Example[] = [];
  const fill = (out: Example[], n: number, source: () => number, heldout: boolean) => {
    for (let i = 0; i < task.strata; i++) {
      // The only blank target is inherently identical. Train on one blank and test on
      // other classes only; never silently duplicate an image across the split.
      if (task.id === 'multi' && i === 0) {
        if (!heldout) { const example = generate(task, i, source); out.push(example); seen.add(example.pixels.join('')); }
        continue;
      }
      let added = 0;
      for (let attempt = 0; added < n && attempt < n * 25; attempt++) {
        const example = generate(task, i, source, heldout);
        const key = example.pixels.join('');
        if (seen.has(key)) continue;
        seen.add(key); out.push(example); added++;
      }
    }
  };
  fill(test, 10, testRng, true); fill(train, perClass, rng, false);
  return { train: shuffle(train, rng), test: shuffle(test, testRng) };
}
export function targetName(task: Task, target: number[]) {
  return task.labels.filter((_, i) => target[i] === 1).join(task.objective === 'multi' ? ' + ' : '') || 'אף צורה';
}
