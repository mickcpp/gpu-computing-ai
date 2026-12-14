# GPU Computing and AI

An educational and experimental project exploring why GPUs are particularly effective at accelerating deep learning, from the mathematical foundations of neural networks to the parallel execution of Transformer workloads.

Developed as part of the **Numerical Methods for Computer Science** (*Metodi Numerici per l'Informatica*) course at the University of Salerno (UNISA).

## Overview

The project combines three complementary components:

- **Seminar presentation:** mathematical analysis of neural networks, backpropagation, Transformer attention, and GPU parallelism.
- **Interactive Mini Transformer:** a browser-based visualization of a trained encoder–decoder Transformer, allowing users to inspect intermediate calculations and modify model parameters.
- **CPU vs GPU benchmark:** an experimental comparison of Transformer training performance on CPU and GPU using PyTorch and CUDA.

## Mathematical foundations

The seminar examines how forward propagation, backpropagation, and attention can be expressed in terms of matrix multiplications, element-wise operations, and reductions.

It also discusses CPU and GPU architectures, CUDA execution, memory reuse through tiling, Tensor Cores, and the distinction between parallel training with teacher forcing and sequential autoregressive generation.

## Interactive Mini Transformer

The interactive application provides a step-by-step visualization of a simplified Transformer for Italian-to-English translation.

### Model architecture

| Component | Configuration |
| --- | --- |
| Architecture | Encoder–decoder Transformer |
| Embedding dimension | 2 |
| Attention heads | 1 |
| Trainable parameters | 74 |
| Training examples | 4 sentence pairs |
| Optimizer | Adam |
| Learning rate | 0.025 |
| Training | 1,000 full-batch updates |
| Loss function | Cross-entropy |
| Random seed | 7 |

The application exposes token embeddings, positional encodings, query/key/value projections, attention scores and weights, residual connections, output logits, and next-token probabilities.

The model omits feed-forward networks, layer normalization, and separate attention output projections to make the calculations easier to inspect. Exported parameters are rounded to two decimal places, while the browser performs intermediate calculations using JavaScript double-precision arithmetic.

Open the HTML file in a web browser to explore the model. No server or additional dependencies are required.

## CPU vs GPU benchmark

The benchmark measures the time required for a complete training step: forward pass, loss computation, backward pass, and Adam parameter update. The embedding dimension and batch size are progressively increased to study the effect of computational workload on GPU speedup.

### Experimental setup

| Component | Configuration |
| --- | --- |
| Environment | Google Colab |
| CPU | Intel Xeon @ 2.20 GHz |
| CPU threads | 1 and 6 |
| GPU | NVIDIA A100-SXM4 (40 GB) |
| Framework | PyTorch with CUDA |
| Precision | FP32; additional GPU TF32 experiment |
| CPU denormal handling | FTZ/DAZ enabled |
| Optimizer | Adam (learning rate 0.001) |
| Warm-up | 10 steps per trial |
| Measurement | 30 steps per trial, 5 trials |
| Reported time | Median of mean training-step times |

Data are already resident on the corresponding device before timing, and CUDA synchronization is used around the timed region. The FP32 experiment disables TF32 on the GPU; the additional experiment allows TF32 for GPU matrix multiplications, enabling Tensor Core acceleration where applicable.

### Experimental results

Speedup is defined as the CPU training-step time divided by the GPU training-step time.

| GPU precision mode | Maximum speedup vs CPU (1 thread) | Maximum speedup vs CPU (6 threads) |
| --- | ---: | ---: |
| FP32 (TF32 disabled) | 109.5× | 24.5× |
| TF32 enabled | 238.1× | 51.9× |

For small workloads, GPU execution can be slower because of overhead. As the workload increases, the advantages of parallel GPU execution become more evident. Enabling TF32 provides additional acceleration for the largest configurations tested, at the cost of reduced precision in eligible matrix multiplications.

## Getting started

- **Presentation:** open the seminar slides for the theoretical background and experimental analysis.
- **Interactive application:** open the Mini Transformer HTML file in a browser.
- **Benchmark:** open the Jupyter notebook in Google Colab, select a GPU runtime, and follow the notebook instructions to run either the FP32 or TF32 experiment.

The benchmark exports timing measurements, speedup charts, and experimental metadata for subsequent analysis. The notebook and the interactive application are independent and can be used separately.

## Limitations

- The Mini Transformer is a didactic model trained and evaluated on the same four sentence pairs; it is not intended to demonstrate generalization to unseen sentences.
- The benchmark uses a simplified, scaled Transformer rather than a production-scale architecture.
- The reported speedups are specific to the tested hardware, software environment, and workload configurations.
- Measurements concern time per training step, not time to convergence or end-to-end performance including host-to-device transfers.
- TF32 uses reduced precision for eligible GPU matrix multiplications, so the additional experiment is not a strict equal-precision comparison with CPU FP32.

## References

- Goodfellow, I., Bengio, Y., and Courville, A. (2016). [Deep Learning](https://www.deeplearningbook.org/). MIT Press, Chapters 6 and 8.
- Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- NVIDIA. [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/).
- NVIDIA. [cuBLAS Documentation](https://docs.nvidia.com/cuda/cublas/).
- PyTorch. [CUDA Semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html).
- StatQuest. [Video Index](https://statquest.org/video-index/).

## Author

**Marco Renella** — University of Salerno (UNISA)
