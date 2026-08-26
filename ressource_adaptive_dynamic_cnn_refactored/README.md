# Resource-Adaptive Dynamic CNN

A refactored PyTorch project for **resource-adaptive Edge AI** based on a CNN with **confidence-based early exits** and **INT8 weight quantization**.

The objective is to study the trade-off between:

* **Accuracy**
* **Inference computation**
* **Latency / throughput**
* **Model size**
* **Early-exit behavior**
* **Quantization**

The same trained CNN is evaluated under three configurations:

1. `fp32` — no quantization
2. `int8_linear` — INT8 quantization of `Linear` layers only
3. `int8_conv_linear` — INT8 quantization of `Conv2d` and `Linear` layers

---

## 1. Project idea

The network does not necessarily have to execute all CNN blocks for every input.

Instead, it contains **early exits**:

```text
Input
  │
  ▼
Block 1 ─────► Exit 1 ──► prediction
  │                │
  │ low confidence │
  ▼                ▼
Block 2 ─────► Exit 2 ──► prediction
  │                │
  │ low confidence │
  ▼                ▼
Block 3
  │
  ▼
Block 4 ─────► Final classifier ──► prediction
```

For each input, the model computes the confidence of the current exit.

If the confidence is greater than a selected threshold, inference stops.

Otherwise, the sample continues to the next blocks.

This creates a **dynamic computation path**: easy samples can be processed cheaply, while difficult samples use the complete network.

---

## 2. Project structure

```text
ressource_adaptive_dynamic_cnn/
│
├── README.md
├── requirements.txt
├── run_all.py
│
├── checkpoints/
│   └── dynamic_cnn_fp32.pth
│
├── results/
│   ├── threshold_sweep_fp32.csv
│   ├── threshold_sweep_int8_linear.csv
│   ├── threshold_sweep_int8_conv_linear.csv
│   ├── accuracy_vs_compute.png
│   └── exit_distribution.png
│
└── src/
    ├── model.py
    ├── data.py
    ├── losses.py
    ├── utils.py
    ├── compute.py
    ├── evaluation.py
    ├── quantization.py
    ├── train.py
    ├── evaluate.py
    ├── benchmark.py
    ├── sweep.py
    └── plot_results.py
```

### Main modules

| File              | Purpose                                  |
| ----------------- | ---------------------------------------- |
| `model.py`        | Dynamic CNN architecture and early exits |
| `data.py`         | CIFAR-10 loading                         |
| `losses.py`       | Training loss for the different exits    |
| `compute.py`      | MAC/FLOP estimation                      |
| `evaluation.py`   | Early-exit evaluation                    |
| `quantization.py` | FP32 / INT8 configurations               |
| `train.py`        | Model training                           |
| `evaluate.py`     | Model accuracy evaluation                |
| `benchmark.py`    | Latency and throughput measurement       |
| `sweep.py`        | Threshold + quantization experiments     |
| `plot_results.py` | Result visualization                     |
| `utils.py`        | Checkpoints and common utilities         |
| `run_all.py`      | Complete evaluation pipeline             |

The refactoring keeps computation, evaluation, benchmarking and quantization centralized instead of duplicating them in individual experiments.

---

## 3. CNN architecture

The model contains four convolutional blocks:

```text
Input
  │
  ▼
Block 1
  │
  ├── Exit 1
  │
  ▼
Block 2
  │
  ├── Exit 2
  │
  ▼
Block 3
  │
  ▼
Block 4
  │
  ▼
Final classifier
```

The model therefore has:

* **4 × `Conv2d` layers**
* **3 × `Linear` classifier layers**

  * Exit 1 classifier
  * Exit 2 classifier
  * Final classifier

The convolutional layers contain most of the model parameters:

```text
Conv2d parameters : 314,208
Linear parameters :   3,840

Conv2d share      : 98.79%
Linear share      :  1.21%
```

This is important when comparing the two INT8 configurations.

---

## 4. Confidence and threshold mechanism

Each early exit produces class logits.

The logits are converted to probabilities using softmax:

```text
p = softmax(logits)
```

The confidence of the prediction is:

```text
confidence = max(p)
```

For a threshold `T`:

```text
if confidence >= T:
    exit
else:
    continue
```

For example, with:

```text
threshold = 0.90
```

a sample exits at Exit 1 if its maximum class probability is at least `0.90`.

Otherwise, it continues to Exit 2.

If Exit 2 also does not reach `0.90`, the sample is processed by the final classifier.

### Threshold trade-off

A low threshold:

```text
T = 0.50
```

allows many samples to exit early.

Therefore:

```text
↓ computation
↓ latency potentially
↑ early exits
```

but potentially with lower accuracy.

A high threshold:

```text
T = 0.99
```

requires much higher confidence.

Therefore:

```text
↑ computation
↓ early exits
↑ final-exit usage
↑ accuracy
```

The threshold therefore controls the **accuracy/computation trade-off**.

---

## 5. Loss function

The model contains multiple classifiers, so training supervises the early exits as well as the final classifier.

The general idea is:

```text
L = w1 L_exit1 + w2 L_exit2 + w3 L_final
```

where each `L_exit` is a classification loss, typically cross-entropy.

This allows the intermediate exits to learn useful predictions rather than only relying on the final classifier.

The exact weighting is implemented in:

```text
src/losses.py
```

---

## 6. MAC and FLOP calculation

The project estimates computation using **MACs (Multiply-Accumulate operations)**.

For a convolution, the MAC count is approximated by:

```text
MACs =
H_out × W_out × C_out ×
(K_h × K_w × C_in)
```

For a linear layer:

```text
MACs =
input_features × output_features
```

Bias operations are ignored in the MAC estimation.

The project then uses the common approximation:

```text
FLOPs ≈ 2 × MACs
```

because one MAC is approximated as:

```text
1 multiplication + 1 addition = 2 FLOPs
```

Therefore:

```text
Expected FLOPs = 2 × Expected MACs
```

These are **theoretical operation counts**, not measured CPU instructions.

---

## 7. Early-exit expected computation

The complete model computation is approximately:

```text
Total MACs = 321,750,912
```

The computation associated with each path is represented by:

```text
MACs_exit1
MACs_exit2
MACs_final
```

If:

```text
P1 = fraction exiting at Exit 1
P2 = fraction exiting at Exit 2
P3 = fraction reaching the final classifier
```

and:

```text
P1 + P2 + P3 = 1
```

then:

```text
E[MACs] =
P1 × MACs_exit1
+
P2 × MACs_exit2
+
P3 × MACs_final
```

The compute ratio is:

```text
Compute ratio =
E[MACs] / Total MACs
```

and the computation reduction is:

```text
Compute reduction =
1 - Compute ratio
```

This allows the project to quantify how much computation is saved by early exiting.

---

## 8. Quantization

Quantization is implemented in:

```text
src/quantization.py
```

Three configurations are evaluated.

### FP32

```text
fp32
```

No quantization:

```text
Conv2d → FP32
Linear → FP32
```

### INT8 Linear

```text
int8_linear
```

Only the `Linear` layers are quantized:

```text
Conv2d → FP32
Linear → INT8
```

This quantizes:

```text
exit1.classifier
exit2.classifier
final_classifier
```

The convolutional layers remain FP32.

### INT8 Conv + Linear

```text
int8_conv_linear
```

Both convolutional and linear layers are quantized:

```text
Conv2d → INT8
Linear → INT8
```

The implementation uses TorchAO:

```text
IntxWeightOnlyConfig(weight_dtype=torch.int8)
```

with a filter selecting:

```text
(nn.Conv2d, nn.Linear)
```

### Quantization verification

The experiment confirms that the convolutional layers are actually selected for INT8 quantization:

```text
Conv2d block1.conv → IntxUnpackedToInt8Tensor
Conv2d block2.conv → IntxUnpackedToInt8Tensor
Conv2d block3.conv → IntxUnpackedToInt8Tensor
Conv2d block4.conv → IntxUnpackedToInt8Tensor
```

The inspection also shows the three linear layers being quantized.

The displayed `dtype=torch.float32` for the module does **not** necessarily mean that the weight was not quantized. TorchAO can represent quantized weights using its own tensor representation, such as:

```text
IntxUnpackedToInt8Tensor
```

The project therefore checks the **weight representation**, rather than relying only on `module.weight.dtype`.

---

## 9. Model-size results

Measured serialized model sizes:

| Configuration      |    Model size |
| ------------------ | ------------: |
| FP32               |     1.2296 MB |
| INT8 Linear        |     1.2209 MB |
| INT8 Conv + Linear | **0.3423 MB** |

The major reduction comes from quantizing the convolutional layers, which contain approximately **98.79% of the model parameters**.

Therefore:

```text
INT8 Linear
```

does not significantly reduce the serialized model size.

In contrast:

```text
INT8 Conv + Linear
```

produces a much smaller model.

---

## 10. Experimental setup

```text
Dataset : CIFAR-10
Samples : 10,000 test samples
Device  : CPU
```

The same trained FP32 checkpoint is used as the starting point for the three evaluation configurations.

Thresholds tested:

```text
0.50
0.60
0.70
0.80
0.90
0.95
0.99
```

---

## 11. FP32 results

| Threshold |   Accuracy | Exit 1 | Exit 2 |  Final | Compute reduction |
| --------: | ---------: | -----: | -----: | -----: | ----------------: |
|      0.50 |     74.98% | 43.48% | 41.88% | 14.64% |            70.29% |
|      0.60 |     80.44% | 27.53% | 45.72% | 26.75% |            58.02% |
|      0.70 |     83.24% | 15.85% | 45.03% | 39.12% |            46.57% |
|      0.80 |     84.48% |  7.39% | 40.74% | 51.87% |            35.61% |
|      0.90 |     85.05% |  2.25% | 30.65% | 67.10% |            23.69% |
|      0.95 |     85.16% |  0.99% | 21.35% | 77.66% |            15.96% |
|      0.99 | **85.20%** |  0.21% |  7.54% | 92.25% |             5.50% |

Main trend:

```text
Threshold ↑
     ↓
Early exits ↓
Final execution ↑
Computation ↑
Accuracy ↑
```

---

## 12. INT8 Linear results

| Threshold |   Accuracy | Exit 1 | Exit 2 |  Final | Compute reduction |
| --------: | ---------: | -----: | -----: | -----: | ----------------: |
|      0.50 |     75.04% | 43.69% | 41.71% | 14.60% |            70.37% |
|      0.60 |     80.37% | 27.74% | 45.46% | 26.80% |            58.04% |
|      0.70 |     83.12% | 15.85% | 45.08% | 39.07% |            46.61% |
|      0.80 |     84.51% |  7.35% | 40.73% | 51.92% |            35.57% |
|      0.90 |     85.07% |  2.21% | 30.69% | 67.10% |            23.68% |
|      0.95 |     85.19% |  0.96% | 21.34% | 77.70% |            15.92% |
|      0.99 | **85.22%** |  0.20% |  7.61% | 92.19% |             5.54% |

INT8 quantization of only the linear layers produces results very close to FP32.

This is expected because the linear layers represent only:

```text
1.21%
```

of the model parameters.

---

## 13. INT8 Conv + Linear results

| Threshold |   Accuracy | Exit 1 | Exit 2 |  Final | Compute reduction |
| --------: | ---------: | -----: | -----: | -----: | ----------------: |
|      0.50 |     74.90% | 43.61% | 42.11% | 14.28% |        **70.57%** |
|      0.60 |     80.23% | 27.87% | 45.66% | 26.47% |            58.30% |
|      0.70 |     82.98% | 15.86% | 45.13% | 39.01% |            46.65% |
|      0.80 |     84.42% |  7.41% | 40.66% | 51.93% |            35.58% |
|      0.90 |     84.96% |  2.22% | 30.74% | 67.04% |            23.72% |
|      0.95 |     85.07% |  1.01% | 21.30% | 77.69% |            15.94% |
|      0.99 | **85.10%** |  0.20% |  7.56% | 92.24% |             5.51% |

The accuracy difference compared with FP32 is small.

At `threshold=0.90`:

```text
FP32              : 85.05%
INT8 Linear       : 85.07%
INT8 Conv+Linear  : 84.96%
```

This suggests that the model is relatively robust to the applied INT8 weight quantization.

---

## 14. Accuracy vs computation

The most important result is the trade-off between accuracy and computation.

At a threshold of `0.50`:

```text
Accuracy          ≈ 75%
Compute reduction ≈ 70%
```

At a threshold of `0.90`:

```text
Accuracy          ≈ 85%
Compute reduction ≈ 24%
```

At a threshold of `0.99`:

```text
Accuracy          ≈ 85.1–85.2%
Compute reduction ≈ 5.5%
```

Thus, the dynamic CNN provides a controllable trade-off:

```text
Lower threshold
      ↓
More early exits
      ↓
Less computation
      ↓
Lower accuracy


Higher threshold
      ↓
Fewer early exits
      ↓
More computation
      ↓
Higher accuracy
```

The generated plot:

```text
results/accuracy_vs_compute.png
```

visualizes this relationship.

---

## 15. Exit-distribution analysis

The second important visualization is:

```text
results/exit_distribution.png
```

It shows how samples are distributed between:

```text
Exit 1
Exit 2
Final
```

For example, at `threshold=0.50` in FP32:

```text
Exit 1 : 43.48%
Exit 2 : 41.88%
Final  : 14.64%
```

Most samples therefore avoid the complete network.

At `threshold=0.99`:

```text
Exit 1 : 0.21%
Exit 2 : 7.54%
Final  : 92.25%
```

Almost all samples reach the final classifier.

This directly explains the increase in expected computation.

---

## 16. Latency and throughput

The benchmark also measures actual CPU inference performance.

For example, for FP32:

```text
Threshold 0.50
Latency    ≈ 0.420 ms/sample
Throughput ≈ 2383 samples/s
```

At threshold `0.90`:

```text
Latency    ≈ 0.837 ms/sample
Throughput ≈ 1194 samples/s
```

Theoretical MAC reduction does **not necessarily translate linearly into measured latency reduction**.

This is important for Edge AI evaluation.

MACs measure computational workload, while latency also depends on:

* CPU implementation
* Memory access
* PyTorch/TorchAO kernels
* Tensor conversions
* Branching
* Framework overhead
* Hardware optimization

Therefore, the project reports both:

```text
Theoretical:
MACs / FLOPs

Measured:
Latency / throughput
```

rather than treating them as equivalent.

---

## 17. Main conclusions

### Early exits

Early exits provide a strong computation/accuracy trade-off.

A threshold around:

```text
0.80–0.90
```

provides a useful operating region where accuracy is already close to the maximum while still obtaining meaningful computation reduction.

### Linear-only INT8

Quantizing only the linear layers has little effect on model size because they represent only `1.21%` of the parameters.

### Conv + Linear INT8

Quantizing both convolutional and linear layers reduces the serialized model from:

```text
1.2296 MB
```

to approximately:

```text
0.3423 MB
```

while maintaining approximately:

```text
85%
```

accuracy at high thresholds.

### Overall

The combination of:

```text
Early Exit
+
INT8 quantization
```

provides two complementary mechanisms for Edge AI:

```text
Early Exit
→ reduces computation dynamically

Quantization
→ reduces model storage and weight precision
```

The best configuration depends on the target hardware and the desired balance between accuracy, latency, memory and computation.

---

## 18. Installation

Create a virtual environment:

```bash
python -m venv .venv
```

### Linux/macOS

```bash
source .venv/bin/activate
```

### Windows

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 19. Training

Train the model:

```bash
python -m src.train
```

Quick CPU test:

```bash
python -m src.train --epochs 1 --batch-size 64
```

The checkpoint is saved as:

```text
checkpoints/dynamic_cnn_fp32.pth
```

The evaluation and sweep experiments use this checkpoint and do not retrain the model.

---

## 20. Evaluation

Run standard evaluation:

```bash
python -m src.evaluate
```

---

## 21. Benchmark

Benchmark one threshold:

```bash
python -m src.benchmark --threshold 0.90
```

The benchmark reports:

```text
accuracy
latency
throughput
exit distribution
expected MACs
expected FLOPs
compute ratio
compute reduction
model size
```

Results are saved under:

```text
results/
```

---

## 22. Threshold sweep

Run the complete FP32 sweep:

```bash
python -m src.sweep \
    --thresholds 0.5 0.6 0.7 0.8 0.9 0.95 0.99
```

Equivalent explicit command:

```bash
python -m src.sweep \
    --thresholds 0.5 0.6 0.7 0.8 0.9 0.95 0.99 \
    --quant-mode fp32
```

---

## 23. INT8 Linear experiment

Run:

```bash
python -m src.sweep \
    --thresholds 0.5 0.6 0.7 0.8 0.9 0.95 0.99 \
    --quant-mode int8_linear
```

Output:

```text
results/threshold_sweep_int8_linear.csv
```

---

## 24. INT8 Conv + Linear experiment

Run:

```bash
python -m src.sweep \
    --thresholds 0.5 0.6 0.7 0.8 0.9 0.95 0.99 \
    --quant-mode int8_conv_linear
```

Output:

```text
results/threshold_sweep_int8_conv_linear.csv
```

---

## 25. Available quantization options

```text
--quant-mode fp32
--quant-mode int8_linear
--quant-mode int8_conv_linear
```

Meaning:

```text
fp32
    Conv2d → FP32
    Linear → FP32

int8_linear
    Conv2d → FP32
    Linear → INT8

int8_conv_linear
    Conv2d → INT8
    Linear → INT8
```

---

## 26. Run all experiments

After creating the checkpoint:

```bash
python run_all.py
```

`run_all.py` does not retrain the model.

The intended workflow is:

```text
1. Train
      ↓
2. Save checkpoint
      ↓
3. Evaluate
      ↓
4. Benchmark
      ↓
5. FP32 sweep
      ↓
6. INT8 Linear sweep
      ↓
7. INT8 Conv + Linear sweep
      ↓
8. Generate plots
```

---

## 27. Results files

The main CSV files are:

```text
results/threshold_sweep_fp32.csv
results/threshold_sweep_int8_linear.csv
results/threshold_sweep_int8_conv_linear.csv
```

Each row corresponds to one threshold and contains:

```text
accuracy
latency_ms
throughput
samples
exit1
exit2
exit3
threshold
expected_macs
expected_flops
compute_ratio
compute_reduction
block1_macs
block2_macs
block3_macs
block4_macs
exit1_macs
exit2_macs
final_macs
total_macs
model
model_size_MB
```

This makes the experiments reproducible and easy to analyze with Pandas, Excel or other visualization tools.

---

## 28. Plotting

Generate the result plots with:

```bash
python -m src.plot_results
```

Main visualizations:

```text
results/accuracy_vs_compute.png
results/exit_distribution.png
```

The first plot evaluates the **accuracy/computation trade-off**.

The second evaluates how the **routing of samples between early exits and the final classifier** changes with the threshold.

---

## 29. Recommended experiment

For a compact Edge AI comparison, run:

```bash
python -m src.sweep \
    --thresholds 0.5 0.6 0.7 0.8 0.9 0.95 0.99 \
    --quant-mode fp32
```

```bash
python -m src.sweep \
    --thresholds 0.5 0.6 0.7 0.8 0.9 0.95 0.99 \
    --quant-mode int8_linear
```

```bash
python -m src.sweep \
    --thresholds 0.5 0.6 0.7 0.8 0.9 0.95 0.99 \
    --quant-mode int8_conv_linear
```

Then compare:

```text
Accuracy
    vs
Expected MACs
```

and:

```text
Accuracy
    vs
Model Size
```

This provides the main experimental evaluation of the project.

---

## 30. Future work

Possible extensions include:

```text
- Learned routing
- Energy-aware routing
- Post-training quantization (PTQ)
- Quantization-aware training (QAT)
- INT4 quantization
- Hardware-specific MAC/energy models
- ARM/Raspberry Pi deployment
- Jetson deployment
- Accelerator-aware benchmarking
- Real energy measurements
```

The current project provides a baseline framework for studying **dynamic computation + quantization for resource-constrained Edge AI**.
