# Resource-Adaptive Dynamic CNN for Edge AI

A research-oriented prototype for the PhD topic:

**Design, Optimization, and Deployment of Dynamic Neural Networks for Edge AI**

## Objective

The project studies whether a neural network can adapt its computational effort to input difficulty.

The model contains:

- a convolutional backbone,
- two early exits,
- confidence-based dynamic routing,
- threshold sweeps,
- latency benchmarking,
- a quantization baseline.

Easy samples can terminate early while difficult samples use deeper computation.

## Architecture

```text
Input
  |
Block 1
  |
Block 2
  |
Exit 1 ---- confident? ----> prediction
  |
Block 3
  |
Exit 2 ---- confident? ----> prediction
  |
Block 4
  |
Final classifier
```

## Installation

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Training

```bash
python -m src.train --epochs 30
```

For a faster experiment:

```bash
python -m src.train --epochs 10 --batch-size 64
```

The best model is saved to:

```text
checkpoints/dynamic_cnn_fp32.pth
```

## Evaluation

```bash
python -m src.evaluate
```

## Dynamic inference

```bash
python -m src.dynamic_eval
```

## Threshold sweep and plots

```bash
python -m src.sweep
```

Outputs:

```text
results/threshold_sweep.csv
results/accuracy_vs_compute.png
results/exit_distribution.png
```

## CPU latency

```bash
python -m src.benchmark
```

## Quantization baseline

```bash
python -m src.quantization
```

Then:

```bash
python -m src.compare
```

## Profiling

```bash
python -m src.profile
```

## Research extensions

The current implementation is a baseline. Natural next steps are:

1. learned routing/gating instead of a fixed confidence threshold;
2. resource-aware routing under latency or energy budgets;
3. dynamic width;
4. dynamic depth;
5. conditional computation;
6. pruning + dynamic inference;
7. QAT or static PTQ for convolutional layers;
8. deployment on an ARM/Raspberry Pi/Jetson-class edge device;
9. multi-objective optimization of accuracy, latency, memory and energy.

## Research objective

A useful formulation is:

\[
\min_\theta
L_{\mathrm{task}}
+
\lambda C(x)
\]

where `C(x)` represents computation consumed by sample `x`.

The main experimental question is:

> Can adaptive computation preserve predictive performance while reducing average resource usage?
