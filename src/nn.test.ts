
import { describe, it, expect, beforeEach } from 'vitest';
import { NeuralNetwork } from './nn';

describe('NeuralNetwork', () => {
  let nn: NeuralNetwork;

  beforeEach(() => {
    // 2 inputs, 2 hidden neurons, 1 output
    nn = new NeuralNetwork([2, 2, 1], 0.1);
  });

  it('should initialize with correct weights and biases shapes', () => {
    expect(nn.weights.length).toBe(2);
    expect(nn.biases.length).toBe(2);
    
    // First layer weights: [rows (next layer), cols (current layer)]
    expect(nn.weights[0].length).toBe(2); // hidden layer neurons
    expect(nn.weights[0][0].length).toBe(2); // input neurons
    
    // Second layer weights: [rows (next layer), cols (current layer)]
    expect(nn.weights[1].length).toBe(1); // output layer neuron
    expect(nn.weights[1][0].length).toBe(2); // hidden layer neurons
  });

  it('should feed forward and produce an output', () => {
    const input = [0.5, 0.8];
    const output = nn.feedForward(input);
    
    expect(output.length).toBe(1);
    expect(output[0]).toBeGreaterThan(0);
    expect(output[0]).toBeLessThan(1);
  });

  it('should calculate loss during training', () => {
    const input = [1, 0];
    const target = [1];
    const loss = nn.train(input, target);
    
    expect(typeof loss).toBe('number');
    expect(loss).toBeGreaterThanOrEqual(0);
  });

  it('should decrease average loss on a deterministic binary classification dataset', () => {
    // A simple problem: if first input is 1, output should be 1.
    const trainingData = [
      { input: [1, 0], target: [1] },
      { input: [1, 1], target: [1] },
      { input: [0, 0], target: [0] },
      { input: [0, 1], target: [0] },
    ];
    
    nn.weights = [[[0.4, -0.2], [-0.3, 0.1]], [[0.2, -0.2]]];
    nn.biases = [[0.1, -0.1], [0]];
    const averageLoss = () => trainingData.reduce((sum, sample) => sum + (nn.feedForward(sample.input)[0] - sample.target[0]) ** 2, 0) / trainingData.length;
    const initialLoss = averageLoss();
    
    // Train for 500 iterations
    for (let i = 0; i < 500; i++) {
      trainingData.forEach(sample => {
        nn.train(sample.input, sample.target);
      });
    }
    
    const finalLoss = averageLoss();
    expect(finalLoss).toBeLessThan(initialLoss);
  });

  it('should correctly export and import state', () => {
    const originalOutput = nn.feedForward([0.5, 0.5]);
    const state = nn.exportState();
    
    const newNn = new NeuralNetwork([2, 2, 1]);
    newNn.importState(state);
    const newOutput = newNn.feedForward([0.5, 0.5]);
    
    expect(newOutput[0]).toBeCloseTo(originalOutput[0], 10);
  });
});

describe('backpropagation gradients', () => {
  it('uses original weights to propagate errors to earlier layers', () => {
    const network = new NeuralNetwork([1, 1, 1], 0.5);
    network.weights = [[[1]], [[2]]];
    network.biases = [[0], [0]];
    const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
    const hidden = sigmoid(1);
    const output = sigmoid(2 * hidden);
    const outputGradient = output * (1 - output) * output;
    const hiddenGradient = hidden * (1 - hidden) * (2 * outputGradient);
    network.train([1], [0]);
    expect(network.weights[0][0][0]).toBeCloseTo(1 - 0.5 * hiddenGradient, 10);
  });
});
