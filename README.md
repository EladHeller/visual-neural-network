# Neural Network Studio

[Live GitHub Pages site](https://eladheller.github.io/visual-neural-network/)

An interactive, Hebrew-first, browser-only learning laboratory. The goal is understanding neural networks from the ground up, not production OCR and not a ranking of architectures.

## Learning paths

- **Foundations:** manipulate two inputs, weights and a bias, calculate a sigmoid, squared error, gradients and perform a genuine gradient-descent update.
- **Dense:** 24×24 binary pixels, flatten to 576 inputs, 24 hidden ReLU units, classifier. Inspect a selected neuron's actual weight map, activation, weighted sum and bias.
- **CNN:** eight shared 3×3 kernels (stride 2, padding 1), ReLU, 2×2 average pooling, dense classifier. Select a filter and an output cell to see its input patch, products and exact result.
- **Transformer:** 16 non-overlapping 6×6 patches, 16-dimensional learned embeddings and positions, two eight-dimensional Q/K/V heads, scaled dot-product self-attention, residuals and layer normalization, per-token FFN, then a flattened classifier. Inspect the actual attention matrices, individual Q/K/V values and a query/key score. This is a deliberately tiny vision encoder, not a GPT language model.

All three models train **all** parameters, including kernels, embeddings and attention projections. The TypeScript matrix tape implements reverse-mode automatic differentiation, with an Adam optimizer and either categorical cross-entropy or independent sigmoid binary cross-entropy. No inference service, model download, external ML library or cloud training is needed.

## Experiments

Six tasks: geometric shape classification, two distant symbols (same/different), multi-label shape presence, Hebrew alphabet including final forms, Latin uppercase alphabet, and ordered pairs from three Hebrew letters. The last task classifies nine fixed two-character sequences, not arbitrary words or variable-length OCR.

Choose 5, 30 or 80 generated examples per class/stratum; actual counts can be lower if rasterized samples collide. Data use fixed seeds and distinct train/test images, with the same test split across dataset sizes. Letter data use local browser fonts and varied geometry; font fallback can make different font families render identically, so these are not a handwritten OCR benchmark. The blank multilabel example is included once in training only. Users can draw, label and append their own samples to either split.

Training can run in steps or bounded epochs and can be paused. Inspect the latest training step, actual loss and gradient norm, training/test loss history and held-out accuracy. Compare the three architectures optionally on the same base dataset; custom samples are local to each experiment and make that comparison uncontrolled. Model and data sessions are kept in memory while visiting the studio; reload resets them.

The original 50×50, 102-feature Dense lab is still available through the link above the new UI. Its localStorage data and existing bilingual interface are retained.

## Development

```sh
npm install
npm run dev
npm run lint
npm test
npm run build
```

Tests verify forward shapes, learning, finite-difference gradients in every parameter tensor, attention normalization/content dependence, shared kernels, dataset reproducibility and train/test disjointness. The UI and browser font rasterization still need visual browser testing; tests do not guarantee accuracy on arbitrary handwriting. Training times depend on the device and dataset.
