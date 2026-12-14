import React, { useState, useEffect, useCallback, useRef } from 'react';
import { NeuralNetwork } from './nn';
import DrawingCanvas from './DrawingCanvas';
import type { DrawingCanvasHandle } from './DrawingCanvas';
import NetworkVisualizer from './NetworkVisualizer';
import DetailedVisualizer from './DetailedVisualizer';
import Modal from './Modal';
import LearningGuide from './LearningGuide';
import { translations } from './translations';
import type { Language } from './translations';

const GRID_SIZE = 50;
const CANVAS_SIZE = 200;
const INPUT_SIZE = GRID_SIZE * 2 + 2; // 50 row sums + 50 col sums + 2 size features

const getFeatures = (grid: number[], metadata?: { width: number, height: number }): number[] => {
  const rowSums = new Array(GRID_SIZE).fill(0);
  const colSums = new Array(GRID_SIZE).fill(0);
  
  for (let r = 0; r < GRID_SIZE; r++) {
    for (let c = 0; c < GRID_SIZE; c++) {
      const val = grid[r * GRID_SIZE + c];
      rowSums[r] += val;
      colSums[c] += val;
    }
  }
  
  // Normalize row/col sums by GRID_SIZE
  const baseFeatures = [...rowSums.map(s => s / GRID_SIZE), ...colSums.map(s => s / GRID_SIZE)];
  
  // Add metadata features: relative width and height (normalized 0-1)
  const widthFeature = (metadata?.width || 0) / CANVAS_SIZE;
  const heightFeature = (metadata?.height || 0) / CANVAS_SIZE;
  
  return [...baseFeatures, widthFeature, heightFeature];
};

const SamplePreview: React.FC<{ input: number[], size: number }> = ({ input, size }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.fillStyle = 'white';
        ctx.fillRect(0, 0, size, size);
        ctx.fillStyle = '#1e293b'; // slate-800
        
        const pixelSize = size / GRID_SIZE;
        // input might be GRID_SIZE*GRID_SIZE or contain metadata (old data)
        for (let i = 0; i < GRID_SIZE * GRID_SIZE; i++) {
          if (input[i] > 0) {
            const r = Math.floor(i / GRID_SIZE);
            const c = i % GRID_SIZE;
            ctx.fillRect(c * pixelSize, r * pixelSize, pixelSize + 0.5, pixelSize + 0.5);
          }
        }
      }
    }
  }, [input, size]);

  return <canvas ref={canvasRef} width={size} height={size} className="rounded border border-slate-200" />;
};

const LossHistory: React.FC<{ history: number[] }> = ({ history }) => {
  if (history.length < 2) return null;
  const max = Math.max(...history);
  const min = Math.min(...history);
  const range = max - min || 1;
  const width = 200;
  const height = 40;
  const points = history.map((h, i) => ({
    x: (i / (history.length - 1)) * width,
    y: height - ((h - min) / range) * height
  }));
  const path = `M ${points.map(p => `${p.x},${p.y}`).join(' L ')}`;

  return (
    <div className="mt-2 w-full max-w-[200px]">
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto overflow-visible">
        <path d={path} fill="none" stroke="#2563eb" strokeWidth="2" />
      </svg>
    </div>
  );
};

const App: React.FC = () => {
  const [lang, setLang] = useState<Language>(() => {
    const saved = localStorage.getItem('ann_lang');
    if (saved === 'he' || saved === 'en') return saved;
    return navigator.language.startsWith('he') ? 'he' : 'en';
  });
  const t = translations[lang];

  const [labels, setLabels] = useState<string[]>(() => {
    const saved = localStorage.getItem('ann_labels');
    return saved ? JSON.parse(saved) : ['א', 'ב', 'ט'];
  });
  const [newLabelName, setNewLabelName] = useState('');
  const [nn, setNn] = useState(() => {
    const network = new NeuralNetwork([INPUT_SIZE, 16, labels.length]);
    const savedWeights = localStorage.getItem('ann_weights');
    if (savedWeights) {
      try {
        const state = JSON.parse(savedWeights);
        // Migration: check if input size matches
        if (state.weights && state.weights[0][0].length === INPUT_SIZE) {
          network.importState(state);
        } else {
          localStorage.removeItem('ann_weights');
        }
      } catch {
        localStorage.removeItem('ann_weights');
      }
    }
    return network;
  });
  const [currentInput, setCurrentInput] = useState<{ grid: number[], metadata: { width: number, height: number } }>({
    grid: new Array(GRID_SIZE * GRID_SIZE).fill(0),
    metadata: { width: 0, height: 0 }
  });
  const [loss, setLoss] = useState<number>(() => {
    const saved = localStorage.getItem('ann_loss');
    return saved ? parseFloat(saved) : 0;
  });
  const [lossHistory, setLossHistory] = useState<number[]>([]);
  const [trainingData, setTrainingData] = useState<{input: number[], metadata: {width: number, height: number}, label: number}[]>(() => {
    const saved = localStorage.getItem('ann_data');
    if (!saved) return [];
    try {
      const parsed = JSON.parse(saved);
      // Migration: Check if data is from old format (no metadata)
      if (parsed.length > 0 && !parsed[0].metadata) {
        localStorage.removeItem('ann_data');
        localStorage.removeItem('ann_weights');
        localStorage.removeItem('ann_iterations');
        localStorage.removeItem('ann_loss');
        return [];
      }
      return parsed;
    } catch {
      return [];
    }
  });
  const [iterations, setIterations] = useState<number>(() => {
    const saved = localStorage.getItem('ann_iterations');
    return saved ? parseInt(saved, 10) : 0;
  });
  const [isTraining, setIsTraining] = useState(false);
  const [isDetailedViewOpen, setIsDetailedViewOpen] = useState(false);
  const canvasRef = useRef<DrawingCanvasHandle>(null);

  // Persistence: Save on change
  useEffect(() => {
    localStorage.setItem('ann_lang', lang);
  }, [lang]);

  useEffect(() => {
    localStorage.setItem('ann_labels', JSON.stringify(labels));
  }, [labels]);

  useEffect(() => {
    localStorage.setItem('ann_data', JSON.stringify(trainingData));
  }, [trainingData]);

  useEffect(() => {
    localStorage.setItem('ann_iterations', iterations.toString());
  }, [iterations]);

  useEffect(() => {
    localStorage.setItem('ann_loss', loss.toString());
  }, [loss]);

  // Save weights when training is paused or active
  useEffect(() => {
    if (isTraining || iterations > 0) {
      localStorage.setItem('ann_weights', JSON.stringify(nn.exportState()));
    }
  }, [isTraining, iterations, nn]);

  const handleDraw = (grid: number[], metadata: { width: number, height: number }) => {
    setCurrentInput({ grid, metadata });
    nn.feedForward(getFeatures(grid, metadata));
  };

  const resetWeights = () => {
    nn.resetWeights();
    localStorage.removeItem('ann_weights');
    localStorage.removeItem('ann_iterations');
    localStorage.removeItem('ann_loss');
    setIterations(0);
    setLoss(0);
    setLossHistory([]);
    // Force re-render for visualizer
    nn.feedForward(getFeatures(currentInput.grid, currentInput.metadata));
  };

  const downloadState = () => {
    const state = {
      weights: nn.weights,
      biases: nn.biases,
      labels,
      iterations,
      loss
    };
    const blob = new Blob([JSON.stringify(state, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `ann-brain-${new Date().toISOString().slice(0, 10)}.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const uploadState = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const state = JSON.parse(event.target?.result as string);
        if (state.weights && state.biases) {
          // Verify input size compatibility
          if (state.weights[0][0].length !== INPUT_SIZE) {
            alert(t.errorLoading + " (Input size mismatch)");
            return;
          }
          nn.importState(state);
          if (state.labels) setLabels(state.labels);
          if (state.iterations) setIterations(state.iterations);
          if (state.loss) setLoss(state.loss);
          // Save to local storage
          localStorage.setItem('ann_weights', JSON.stringify(nn.exportState()));
          localStorage.setItem('ann_labels', JSON.stringify(state.labels));
          localStorage.setItem('ann_iterations', state.iterations.toString());
          localStorage.setItem('ann_loss', state.loss.toString());
          nn.feedForward(getFeatures(currentInput.grid, currentInput.metadata));
          alert(t.brainLoaded);
        }
      } catch (err) {
        console.error(err);
        alert(t.errorLoading);
      }
    };
    reader.readAsText(file);
  };

  const samplesPerLabel = labels.map((_, idx) => 
    trainingData.filter(d => d.label === idx).length
  );
  const canTrain = trainingData.length > 0 && samplesPerLabel.every(count => count >= 3);

  const removeSample = (idx: number) => {
    const newData = trainingData.filter((_, i) => i !== idx);
    setTrainingData(newData);
  };

  const addLabel = () => {
    if (newLabelName && labels.length < 10 && !labels.includes(newLabelName)) {
      const updatedLabels = [...labels, newLabelName];
      setLabels(updatedLabels);
      setNewLabelName('');
      setNn(new NeuralNetwork([INPUT_SIZE, 16, updatedLabels.length]));
      localStorage.removeItem('ann_weights');
      localStorage.removeItem('ann_iterations');
      localStorage.removeItem('ann_loss');
      setIsTraining(false);
      setIterations(0);
      setLoss(0);
    }
  };

  const removeLabel = (index: number) => {
    if (labels.length > 1) {
      const updatedLabels = labels.filter((_, i) => i !== index);
      const updatedData = trainingData
        .filter(sample => sample.label !== index)
        .map(sample => ({
          ...sample,
          label: sample.label > index ? sample.label - 1 : sample.label
        }));
      
      setLabels(updatedLabels);
      setTrainingData(updatedData);
      setNn(new NeuralNetwork([INPUT_SIZE, 16, updatedLabels.length]));
      localStorage.removeItem('ann_weights');
      localStorage.removeItem('ann_iterations');
      localStorage.removeItem('ann_loss');
      setIsTraining(false);
      setIterations(0);
      setLoss(0);
    }
  };

  const addTrainingSample = (labelIdx: number) => {
    setTrainingData([...trainingData, { 
      input: currentInput.grid, 
      metadata: currentInput.metadata, 
      label: labelIdx 
    }]);
    canvasRef.current?.clear();
  };

  const trainOnce = useCallback(() => {
    if (trainingData.length === 0) return;
    
    let totalLoss = 0;
    const negativeSamplesCount = Math.max(1, Math.floor(trainingData.length / labels.length));
    
    // Normalizing negative samples to 0 size metadata
    const emptyFeatures = getFeatures(new Array(GRID_SIZE * GRID_SIZE).fill(0), { width: 0, height: 0 });
    const fullFeatures = getFeatures(new Array(GRID_SIZE * GRID_SIZE).fill(1), { width: CANVAS_SIZE, height: CANVAS_SIZE });
    const zeroTarget = new Array(labels.length).fill(0);

    const batch = [
      ...trainingData.map(sample => ({
        features: getFeatures(sample.input, sample.metadata),
        target: labels.map((_, i) => i === sample.label ? 1 : 0)
      })),
      ...Array.from({ length: negativeSamplesCount }, () => ({
        features: emptyFeatures,
        target: zeroTarget
      })),
      ...Array.from({ length: negativeSamplesCount }, () => ({
        features: fullFeatures,
        target: zeroTarget
      }))
    ];

    batch.sort(() => Math.random() - 0.5);
    
    batch.forEach(sample => {
      totalLoss += nn.train(sample.features, sample.target);
    });
    
    const avgLoss = totalLoss / batch.length;
    setLoss(avgLoss);
    setLossHistory(prev => [...prev.slice(-99), avgLoss]);
    setIterations(prev => prev + 1);
    nn.feedForward(getFeatures(currentInput.grid, currentInput.metadata));
  }, [trainingData, nn, currentInput, labels]);

  useEffect(() => {
    let interval: number;
    if (isTraining && trainingData.length > 0) {
      interval = setInterval(trainOnce, 50) as unknown as number;
    }
    return () => clearInterval(interval);
  }, [isTraining, trainingData, trainOnce]);

  return (
    <div className="min-h-screen bg-slate-100 p-4 md:p-8 font-sans text-slate-900" dir={lang === 'he' ? 'rtl' : 'ltr'}>
      <header className="max-w-6xl mx-auto mb-8 md:mb-12 text-center relative">
        <div className="flex justify-end mb-4">
          <div className="bg-white p-1 rounded-lg shadow-md border border-slate-200 inline-flex">
            <button
              onClick={() => setLang('he')}
              className={`px-3 py-1 rounded-md text-sm font-bold transition-all ${lang === 'he' ? 'bg-blue-600 text-white shadow-sm' : 'text-slate-500 hover:bg-slate-50'}`}
            >
              עברית
            </button>
            <button
              onClick={() => setLang('en')}
              className={`px-3 py-1 rounded-md text-sm font-bold transition-all ${lang === 'en' ? 'bg-blue-600 text-white shadow-sm' : 'text-slate-500 hover:bg-slate-50'}`}
            >
              English
            </button>
          </div>
        </div>
        <h1 className="text-3xl md:text-4xl font-extrabold mb-4 text-slate-800">{t.title}</h1>
        <p className="text-lg md:text-xl text-slate-600">{t.subtitle}</p>
      </header>

      <LearningGuide />
      <main className="max-w-6xl mx-auto grid grid-cols-1 lg:grid-cols-2 gap-8">
        {/* Left Column: Interactive Drawing */}
        <section className="space-y-6">
          <div className="bg-white p-6 rounded-2xl shadow-xl border border-slate-200">
            <div className="flex justify-between items-center mb-4">
              <h2 className="text-2xl font-bold flex items-center gap-2">
                <span className="w-8 h-8 bg-blue-500 text-white rounded-full flex items-center justify-center text-sm">1</span>
                {t.drawAndTag}
              </h2>
              <div className="flex flex-col items-end gap-1">
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={newLabelName}
                    disabled={labels.length >= 10}
                    onChange={(e) => setNewLabelName(e.target.value)}
                    placeholder={labels.length >= 10 ? t.full : t.newName}
                    className="w-24 px-3 py-1 border rounded bg-slate-50 text-slate-800 disabled:bg-slate-200 disabled:cursor-not-allowed"
                  />
                  <button
                    onClick={addLabel}
                    disabled={labels.length >= 10 || !newLabelName}
                    className="px-3 py-1 bg-blue-600 text-white rounded disabled:opacity-50 font-bold"
                  >
                    {t.add}
                  </button>
                </div>
                {labels.length >= 10 && (
                  <span className="text-[10px] text-amber-600 font-bold">{t.maxReached}</span>
                )}
              </div>
            </div>
            
            <div className="flex flex-col md:flex-row gap-8 items-center">
              <DrawingCanvas ref={canvasRef} onDraw={handleDraw} gridSize={GRID_SIZE} lang={lang} />
              
              <div className="flex flex-col gap-3 w-full max-w-[200px]">
                <div className="mb-2 p-3 bg-slate-50 rounded-xl border border-slate-100">
                  <p className="text-xs font-bold text-slate-500 mb-2">{t.recognitionResults}</p>
                  <div className="space-y-1">
                    {labels.map((label, idx) => {
                      const activation = nn.activations[nn.layers.length - 1]?.[idx] || 0;
                      return (
                        <div key={`result-${idx}`} className="flex items-center justify-between text-sm">
                          <span className="font-bold">{label}:</span>
                          <div className="flex items-center gap-2 flex-1 mx-2">
                            <div className="h-1.5 bg-slate-200 rounded-full flex-1 overflow-hidden">
                              <div 
                                className="h-full bg-blue-500 transition-all duration-300" 
                                style={{ width: `${activation * 100}%` }}
                              />
                            </div>
                          </div>
                          <span className="text-[10px] font-mono w-8 text-left">{(activation * 100).toFixed(0)}%</span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <p className="text-sm font-medium text-slate-500">{t.collectSamples}</p>
                {labels.map((label, idx) => (
                  <div key={`${label}-${idx}`} className="flex flex-col gap-1">
                    <div className="flex gap-1 animate-slide-in-right" style={{ animationDelay: `${idx * 50}ms` }}>
                      <button
                        onClick={() => addTrainingSample(idx)}
                        className="flex-1 py-2 px-4 bg-slate-800 text-white rounded-lg hover:bg-slate-700 transition-all font-semibold active-pop hover-pop shadow-sm"
                      >
                        {t.addAs.replace('{label}', label)}
                      </button>
                      <button 
                        onClick={() => removeLabel(idx)}
                        className="px-2 text-slate-400 hover:text-red-500 transition-colors active-pop"
                        title={t.delete}
                      >
                        ×
                      </button>
                    </div>
                    <div className="flex justify-between px-1">
                      <span className={`text-[10px] font-bold ${samplesPerLabel[idx] < 3 ? 'text-red-500' : 'text-green-600'}`}>
                        {t.categorySamples.replace('{count}', samplesPerLabel[idx].toString())}
                        {samplesPerLabel[idx] < 3 && t.minSamples}
                      </span>
                    </div>
                  </div>
                ))}
                <div className="mt-4 p-3 bg-blue-50 rounded-lg border border-blue-100">
                  <p className="text-xs text-blue-700">{t.totalSamples.replace('{count}', trainingData.length.toString())}</p>
                </div>
              </div>
            </div>
          </div>

          <div className="bg-white p-6 rounded-2xl shadow-xl border border-slate-200">
            <h2 className="text-2xl font-bold mb-4 flex items-center gap-2">
              <span className="w-8 h-8 bg-green-500 text-white rounded-full flex items-center justify-center text-sm">2</span>
              {t.trainingControl}
            </h2>
            <div className="space-y-4">
              <div className="flex flex-col gap-2">
                <div className="flex gap-4">
                  <button
                    disabled={!canTrain}
                    onClick={() => setIsTraining(!isTraining)}
                    className={`flex-1 py-3 rounded-xl font-bold text-lg transition-all active-pop hover-pop shadow-lg ${
                      isTraining 
                      ? 'bg-amber-500 hover:bg-amber-600 text-white animate-pulse-glow' 
                      : 'bg-green-600 hover:bg-green-700 text-white disabled:opacity-50 disabled:cursor-not-allowed'
                    }`}
                  >
                    {isTraining ? t.pauseTraining : iterations > 0 ? t.continueTraining : t.startTraining}
                  </button>
                  <button
                    onClick={() => {
                      setTrainingData([]);
                      setIsTraining(false);
                      setIterations(0);
                      setLoss(0);
                      localStorage.removeItem('ann_weights');
                      localStorage.removeItem('ann_iterations');
                      localStorage.removeItem('ann_loss');
                      setNn(new NeuralNetwork([INPUT_SIZE, 16, labels.length]));
                    }}
                    className="px-6 py-3 bg-slate-200 text-slate-700 rounded-xl hover:bg-slate-300 font-bold active-pop transition-all shadow-sm"
                  >
                    {t.clearAll}
                  </button>
                </div>
                {!canTrain && trainingData.length > 0 && (
                  <p className="text-xs text-red-500 font-bold text-center">{t.minSamplesWarning}</p>
                )}
              </div>
              <div className="flex gap-4">
                <button
                  onClick={resetWeights}
                  className="flex-1 py-2 bg-amber-100 text-amber-700 rounded-lg hover:bg-amber-200 font-bold border border-amber-200 transition-colors"
                >
                  {t.resetWeights}
                </button>
              </div>
              <div className="flex gap-4 pt-2 border-t border-slate-100">
                <button
                  onClick={downloadState}
                  className="flex-1 py-2 bg-slate-100 text-slate-600 rounded-lg hover:bg-slate-200 text-xs font-bold border border-slate-200"
                >
                  {t.downloadBrain}
                </button>
                <div className="flex-1 relative">
                  <input
                    type="file"
                    accept=".json"
                    onChange={uploadState}
                    className="absolute inset-0 opacity-0 cursor-pointer"
                  />
                  <button
                    className="w-full py-2 bg-slate-100 text-slate-600 rounded-lg hover:bg-slate-200 text-xs font-bold border border-slate-200 pointer-events-none"
                  >
                    {t.uploadBrain}
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-4">
                <div className="p-4 bg-slate-50 rounded-xl border border-slate-100">
                  <p className="text-xs text-slate-500 uppercase tracking-wider font-bold">{t.iterations}</p>
                  <p className="text-2xl font-mono font-bold text-slate-800">{iterations}</p>
                </div>
                <div className="p-4 bg-slate-50 rounded-xl border border-slate-100">
                  <p className="text-xs text-slate-500 uppercase tracking-wider font-bold">{t.loss}</p>
                  <p className="text-2xl font-mono font-bold text-slate-800">{loss.toFixed(6)}</p>
                  <LossHistory history={lossHistory} />
                </div>
              </div>
            </div>
          </div>

          <div className="bg-white p-6 rounded-2xl shadow-xl border border-slate-200">
            <h2 className="text-xl font-bold mb-4">{t.howItWorks}</h2>
            <div className="space-y-3 text-sm text-slate-600 leading-relaxed">
              <p>
                <strong>{t.step1Title}</strong> {t.step1Desc}
              </p>
              <p>
                <strong>{t.step2Title}</strong> {t.step2Desc}
              </p>
              <p>
                <strong>{t.step3Title}</strong> {t.step3Desc}
              </p>
              <div className="pt-3 border-t border-slate-100">
                <p className="font-bold text-slate-800 mb-1">{t.mseTitle}</p>
                <p>{t.mseDesc}</p>
              </div>
              <div className="pt-3 border-t border-slate-100">
                <p className="font-bold text-slate-800 mb-1">{t.negativeSamplingTitle}</p>
                <p>{t.negativeSamplingDesc}</p>
              </div>
            </div>
          </div>

          {/* New Training Tips Section */}
          <div className="bg-gradient-to-br from-blue-50 to-indigo-50 p-6 rounded-2xl shadow-lg border border-blue-100">
            <h2 className="text-xl font-bold mb-4 text-blue-900 flex items-center gap-2">
              <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
              {t.trainingTipsTitle}
            </h2>
            <ul className="space-y-3 text-sm text-blue-800 list-disc list-inside">
              <li><strong>{t.tipMinSamples}</strong></li>
              <li>{t.tipBalance}</li>
              <li>{t.tipReset}</li>
              <li>{t.tipOverfitting}</li>
              <li>{t.tipDiversity}</li>
            </ul>
          </div>
        </section>

        {/* Right Column: Visualization */}
        <section className="space-y-6">
          <NetworkVisualizer 
            nn={nn} 
            labels={labels} 
            onOpenDetails={() => setIsDetailedViewOpen(true)}
            lang={lang}
          />
          
          <div className="bg-white p-6 rounded-2xl shadow-xl border border-slate-200">
            <h2 className="text-xl font-bold mb-4 flex items-center gap-2">
              <span className="w-6 h-6 bg-slate-200 text-slate-600 rounded-full flex items-center justify-center text-xs">3</span>
              {t.samplesGallery}
            </h2>
            <div className="grid grid-cols-2 md:grid-cols-3 gap-4" dir="ltr">
              {[...trainingData].reverse().map((sample, i) => {
                const originalIdx = trainingData.length - 1 - i;
                return (
                  <div key={`sample-${originalIdx}`} className="relative group bg-slate-50 p-2 rounded-lg border border-slate-100 animate-pop-in hover-pop transition-all">
                    <div className="aspect-square flex items-center justify-center">
                      <SamplePreview input={sample.input} size={150} />
                    </div>
                    <div className="flex justify-between items-center mt-2">
                      <span className="text-xs font-bold bg-blue-100 text-blue-700 px-2 py-0.5 rounded">
                        {labels[sample.label]}
                      </span>
                      <button 
                        onClick={() => removeSample(originalIdx)}
                        className="text-slate-400 hover:text-red-500 text-xs font-bold active-pop transition-all"
                      >
                        {t.delete}
                      </button>
                    </div>
                  </div>
                );
              })}
              {trainingData.length === 0 && (
                <p className="col-span-full text-center py-8 text-slate-400 text-sm italic">
                  {t.noSamples}
                </p>
              )}
            </div>
          </div>
        </section>
      </main>

      <Modal 
        isOpen={isDetailedViewOpen} 
        onClose={() => setIsDetailedViewOpen(false)} 
        title={t.deepLook}
      >
        <div className="mb-4 text-slate-300 text-sm">
          <p>{t.deepLookDesc}</p>
        </div>
        <DetailedVisualizer nn={nn} labels={labels} lang={lang} />
      </Modal>
    </div>
  );
};

export default App;
