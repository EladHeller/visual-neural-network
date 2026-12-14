# Anatomy of a neural network — אנטומיה של רשת

A Hebrew-first, interactive learning lab for understanding neural networks from basic arithmetic, rather than a production OCR system.

## Learning paths

- **One neuron:** change the inputs and weights, observe the calculation, train continuously or one example at a time, then explore AND, OR and the limitations of XOR.
- **Dense:** a complete live weighted graph. Choose raw 24×24 pixels or 50 features (normalized row/column sums and original dimensions). Select a neuron to inspect actual products and sums.
- **CNN:** inspect eight learned 3×3 kernels, response maps, pooled maps and the final dense classifier. Select a filter and its receptive field.
- **Transformer:** 16 image patches, two attention heads, residuals, layer normalization, token-wise feed-forward layers and output. Compare live attention weights and inspect Q/K/V progressively.

Seven visible tasks, independent training/test galleries, freehand drawing, user examples, continuous training with stop, step-by-step training, and a separate held-out accuracy measurement. All model parameters are trained locally; diagrams display actual computations. The 27 Hebrew letter forms use drawn stroke templates, not computer fonts. Synthetic handwriting is not a benchmark of real handwriting. The original 50×50 Dense lab remains accessible.

## Development

```sh
npm ci
npm run dev
npm run lint
npm test
npm run build
```

See [the staged design decisions and feasibility experiments](docs/anatomy-design.md). The pull request also runs Chromium smoke tests on desktop and mobile and retains screenshots as an Actions artifact.
