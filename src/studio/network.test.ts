import { describe, expect, it } from 'vitest';
import { Network, SIZE, correct, random, parameterCount } from './network';
import type { Architecture, Example } from './network';
import { dataset, generate, taskById } from './data';

const architectures: Architecture[] = ['dense', 'cnn', 'transformer'];
const example: Example = { pixels: Array.from({ length: SIZE * SIZE }, (_, i) => Number(i % 7 < 3)), target: [0, 1, 0] };

describe.each(architectures)('%s network', arch => {
  it('produces normalized finite categorical predictions', () => {
    const m = new Network(arch, 3);
    const p = m.predict(example.pixels);
    expect(p).toHaveLength(3);
    expect(m.parameterCount()).toBe(parameterCount(arch, 3));
    expect(p.every(x => x >= 0 && Number.isFinite(x))).toBe(true);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
  });
  it('learns a repeated training example and changes early parameters', () => {
    const m = new Network(arch, 3);
    const first = Array.from(m.parameters.values())[0];
    const weights = Array.from(first.v);
    const before = m.loss(example);
    for (let i = 0; i < 30; i++) m.train(example);
    expect(m.loss(example)).toBeLessThan(before * 0.5);
    expect(Array.from(first.v)).not.toEqual(weights);
  });
  it('computes correct gradients for every parameter matrix by finite differences', () => {
    const m = new Network(arch, 3);
    m.gradient(example);
    for (const p of m.parameters.values()) {
      let index = 0;
      for (let i = 1; i < p.g.length; i++) if (Math.abs(p.g[i]) > Math.abs(p.g[index])) index = i;
      const actual = p.g[index], old = p.v[index], eps = 1e-5;
      p.v[index] = old + eps; const plus = m.loss(example);
      p.v[index] = old - eps; const minus = m.loss(example);
      p.v[index] = old;
      expect(actual).toBeCloseTo((plus - minus) / (2 * eps), 4);
    }
  });
  it('supports independent multilabel outputs and BCE gradients', () => {
    const m = new Network(arch, 3, 'multi');
    const e = { ...example, target: [1, 0, 1] };
    const before = m.loss(e);
    for (let i = 0; i < 35; i++) m.train(e);
    expect(m.loss(e)).toBeLessThan(before);
    expect(correct(m.predict(e.pixels), e.target, 'multi')).toBe(true);
  });
});
it('uses shared convolution weights with spatial feature maps', () => {
  const n = new Network('cnn', 3), i = n.inspect(example.pixels);
  expect(i.weights[0].rows).toBe(9);
  expect(i.weights[0].cols).toBe(8);
  expect(i.layers[0].rows).toBe(144);
  expect(i.layers[1].rows).toBe(36);
});
it('computes content-dependent, row-normalized attention for two heads', () => {
  const n = new Network('transformer', 3);
  const a = n.inspect(example.pixels).attention;
  const b = n.inspect(new Array(SIZE * SIZE).fill(0)).attention;
  expect(a).toHaveLength(2);
  for (let h = 0; h < 2; h++) {
    expect(a[h].rows).toBe(16); expect(a[h].cols).toBe(16);
    expect(a[h].values).not.toEqual(b[h].values);
    for (let i = 0; i < 16; i++) expect(a[h].values.slice(i * 16, (i + 1) * 16).reduce((s, v) => s + v, 0)).toBeCloseTo(1, 10);
  }
});
describe.each(['shapes', 'relation', 'multi'] as const)('%s dataset', id => {
  it('is deterministic and keeps train/test images disjoint', () => {
    const task = taskById(id), a = dataset(task, 5), b = dataset(task, 5), bigger = dataset(task, 30);
    expect(a).toEqual(b);
    expect(a.test).toEqual(bigger.test);
    const seen = new Set(a.train.map(e => e.pixels.join('')));
    expect(a.test.length).toBeGreaterThan(0);
    expect(a.test.every(e => !seen.has(e.pixels.join('')))).toBe(true);
    expect(a.train.every(e => e.pixels.length === SIZE * SIZE && e.target.length === task.labels.length)).toBe(true);
  });
});
it('creates real multi-hot labels for multiple objects', () => {
  const e = generate(taskById('multi'), 5, random(123));
  expect(e.target).toEqual([1, 0, 1]);
  expect(e.pixels.some(Boolean)).toBe(true);
});
