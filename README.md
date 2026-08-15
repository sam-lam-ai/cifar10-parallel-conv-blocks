# CIFAR-10 with Parallel Convolution Blocks

A convolutional network built from an unusual block: instead of stacking convolutions, $L$ of them
sit **side by side**, all reading the same input, and the block decides for itself how much weight to
give each one — **per image**.

$$x' = a_1 C_1(x) + a_2 C_2(x) + \dots + a_L C_L(x)$$

The coefficients $\mathbf{a}$ come from averaging each channel of $x$ into a vector and passing it
through one fully connected layer, so every image in a batch gets its own mixing weights.

**74.61% → 94.95%** test accuracy, from a plain three-block model to an eight-block one, with no
change to what the block is or how it merges its convolutions.

📄 **[Full report](REPORT.md)** · 📓 **[Notebook](cifar10_parallel_conv_blocks.ipynb)** (runs
top-to-bottom on Colab with a T4 GPU)

## Two results worth more than the accuracy

**The deep version will not train at all without care over the scale of $\mathbf{a}$.** A block's
output scale is set by its coefficients; the next block computes *its* coefficients from that output,
so scales **multiply** down the stack:

| Block | B1 | B2 | B3 | B4 | B5–B8 |
|---|---|---|---|---|---|
| mean $\|a\|$ | 1.0 | 21.4 | 115.0 | 21,856.5 | `nan` |

Fixed by initialising each fully connected layer at bias $1/L$ with std-0.01 weights — so a block
starts as roughly a plain *average* of its branches, which preserves scale — plus gradient clipping,
a float32 reduction, and a long enough warm-up. Three blocks are harmless; eight reach infinity.

**Once it trains, most blocks stop using their input-dependence.** Measuring how much $\mathbf{a}$
varies across images, relative to its own size:

| Block | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| variation | 11% | 2% | 1% | 0.3% | **44%** | 0.6% | 0.1% | 3% |

B7's coefficients vary by one part in a thousand — it has settled on a fixed weighted sum and is
mathematically equivalent to an ordinary convolutional layer with more filters. The accuracy comes
mainly from depth and regularisation, not from the adaptive mechanism. This matches the
dynamic-convolution literature, where routing collapses unless it is constrained.

## Results

| | Basic | Improved |
|---|---:|---:|
| Blocks | 3 | 8 |
| Channels | 32, 64, 128 | 64…512 across four stages |
| Test accuracy | 74.61% | **94.95%** (best 95.07%) |
| Train accuracy | 86.13% | 99.60% |
| Epochs / wall clock | 15 / 2.7 min | 100 / 52.0 min |

![Improved model training curves](figures/fig_improved_curves.png)

The improved model adds batch normalisation inside every branch, random crop / flip / erasing,
label smoothing 0.1, dropout 0.2, weight decay 5e-4, SGD with Nesterov momentum, a one-cycle
schedule peaking at 0.1, gradient clipping and mixed precision.

### Where it still fails

![Confusion matrix](figures/fig_confusion_matrix.png)

**63 cats predicted as dogs and 52 dogs as cats** — 115 mistakes, **23% of all 505 errors**. Cat
(88.3%) and dog (92.3%) are the weakest classes by a clear margin; car (97.9%) is the strongest.
Every large error cluster is a pair of semantically similar classes: trucks/cars, ships/planes. At
32×32 pixels the detail that separates them often occupies a handful of pixels.

## A caveat the report states plainly

The test set was used as a validation set — architecture and hyperparameters were chosen by looking
at test accuracy, so the headline number is optimistic. A clean protocol would hold out training
images for validation and touch the test set once.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook cifar10_parallel_conv_blocks.ipynb
```

CIFAR-10 downloads automatically on first run. The notebook also runs unchanged on Google Colab with
a T4 GPU and needs no Drive access. The full 100-epoch run takes about 52 minutes on a T4.

## Repository contents

```
cifar10_parallel_conv_blocks.ipynb   The full project, executed with outputs saved
REPORT.md                            Standalone write-up
figures/                             Figures exported from the notebook
requirements.txt                     Python dependencies
```

## Note

This began as university coursework and is published here as a portfolio piece. Institutional
identifiers have been removed.
