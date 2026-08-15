# Image Classification on CIFAR-10 with a Block of Parallel Convolutions

**Wing Sum Lam**

---

## Abstract

This project builds a convolutional network for CIFAR-10 out of a specified block in which $L$
convolutional layers sit **in parallel** rather than in a stack: every branch reads the same input,
and their outputs are merged by a weighted sum whose coefficients the block computes from the channel
averages of that same input. Because the coefficients depend on the input, every image in a batch
receives its own mixing weights.

A plain three-block network reaches **74.61%** test accuracy. Scaling to eight blocks and adding
batch normalisation, data augmentation, label smoothing and a one-cycle learning-rate schedule takes
it to **94.95%** (best epoch 95.07%), a gain of **+20.34 points**, without altering the definition of
the block.

Two findings are worth more than the headline number. First, the deep version of this architecture
**will not train at all** without care over the scale of the coefficients — the failure follows
directly from letting one block's output scale determine the next block's coefficients. Second, once
it does train, **most blocks abandon their input-dependence** and settle on near-constant mixing
weights, meaning the accuracy comes from depth and regularisation rather than from the adaptive
mechanism that makes the architecture distinctive.

---

## 1. The block

The network is a sequence of intermediate blocks $B_1, \dots, B_K$ followed by an output block $O$.

An intermediate block takes an image $x$ and returns an image $x'$. It holds $L$ **independent**
convolutional layers — every $C_l$ receives the same input $x$, not the output of the previous
convolution. Their outputs are merged into one image by a weighted sum:

$$x' = a_1 C_1(x) + a_2 C_2(x) + \dots + a_L C_L(x)$$

The weights $\mathbf{a} = [a_1, \dots, a_L]^{\top}$ are produced by the block itself:

1. average each channel of $x$ over height and width, giving a $c$-dimensional vector $\mathbf{m}$;
2. pass $\mathbf{m}$ through a single fully connected layer with $L$ units, giving $\mathbf{a}$.

Each $C_l$ is implemented as convolution → batch normalisation → ReLU, with batch normalisation
switchable so the plain variant is one argument away. All branches in a block share output channel
count, kernel size and padding, since otherwise the weighted sum would be undefined.

The output block averages the channels of the final image and maps the resulting vector to 10 logits
through a linear layer.

### Where the block comes from

The design is a simplified member of the *dynamic* or *attention-weighted* convolution family:

- **Squeeze-and-Excitation** (Hu et al., 2018) uses the identical "channel-average → FC → weights"
  mechanism, but rescales *channels* rather than *branches*.
- **Selective Kernel Networks** (Li et al., 2019) are the closest relative — parallel branches of
  differing kernel size, fused by weights computed from the globally pooled input.
- **CondConv** (Yang et al., 2019) and **Dynamic Convolution** (Chen et al., 2020) mix several
  kernels with input-dependent coefficients, raising capacity without raising convolution count.

That literature consistently finds the gain from $L=1$ to $L=2$ or $3$ is large and then flattens,
which is why the parameter budget here went to channels and depth rather than to more branches.

## 2. Two models

| | Basic | Improved |
|---|---|---|
| Intermediate blocks | 3 | 8 (two per resolution stage) |
| Channels | 32, 64, 128 | 64, 64, 128, 128, 256, 256, 512, 512 |
| Branches per block ($L$) | 2 | 2 in the first two stages, 3 in the last two |
| Kernel | 3×3, padding 1 | 3×3, padding 1 |
| Batch normalisation | no | yes, inside every branch |
| Output block | one linear layer | dropout 0.2 → one linear layer |
| Augmentation | none | random crop (pad 4), horizontal flip, random erasing |
| Loss | cross entropy | cross entropy, label smoothing 0.1 |
| Optimiser | Adam, lr 1e-3 | SGD, Nesterov momentum 0.9, weight decay 5e-4 |
| Learning rate | constant 1e-3 | one-cycle, peak 0.1, 15% warm-up |
| Gradient clipping | none | global norm 1.0 |
| Batch size | 128 | 128 |
| Epochs | 15 | 100 |
| Precision | float32 | mixed (float16 / float32) |
| Parameters | 187,990 | — |
| Wall clock | 2.7 min | 52.0 min |

The improved model addresses three separate weaknesses. The optimisation was fragile — without batch
normalisation the activations drift, forcing a small learning rate; this matters more here than in an
ordinary network because the block *adds* $L$ branch outputs together, so the sum grows with $L$. The
model was too small and too shallow — and since convolutions inside a block are parallel by
definition, stacking blocks is the only way to gain depth. And it overfit — 50,000 images is not many
for a model of this size, addressed by augmentation, weight decay, label smoothing and dropout.

![Learning-rate schedule](figures/fig_lr_schedule.png)

*The one-cycle schedule, stepped after every batch. The large mid-training rate acts as a
regulariser; the long low-rate tail lets the model settle into a flat minimum.*

## 3. The coefficients explode

The first attempt at the deep model did not train: the loss became `nan` within the first epoch and
accuracy sat at 10%, which is chance on ten classes. Printing the mean size of $\mathbf{a}$ per block
showed the mechanism directly:

| Block | B1 | B2 | B3 | B4 | B5–B8 |
|---|---|---|---|---|---|
| mean $\|a\|$ | 1.0 | 21.4 | 115.0 | 21,856.5 | `nan` |

The cause is specific to this architecture. A block's output scale is set by $\mathbf{a}$. The next
block computes *its* coefficients from the channel averages of that output, so a large output
produces a large $\mathbf{m}$, which produces a still larger $\mathbf{a}$. The scales **multiply**
from block to block. With three blocks this is harmless; with eight it reaches infinity, and in
16-bit arithmetic anything above 65,504 becomes `inf` and then `nan`. This is exactly why the shallow
basic model trains happily on the same code.

Two changes fix it, neither touching the definition of the block:

- **Initialise the fully connected layer around $1/L$** — weights at standard deviation 0.01, bias at
  $1/L$ — so the block begins as approximately a plain *average* of its branches, an operation that
  preserves scale instead of multiplying it. The coefficients remain input-dependent and free to move;
  they simply start somewhere sensible. This is the reasoning behind zero-initialised residual
  scalings in ReZero and in He et al. (2019).
- **Clip the gradient norm at 1.0**, as a safety net for the same feedback loop appearing through the
  gradients.

Two further details show the problem is contained rather than solved. The weighted sum is computed in
**float32**: instrumenting a diverging run showed activations growing from about 5 at block 1 to
1.2 × 10⁵ at block 8, which overflows float16. And the **warm-up has to be long enough** — what
destroys the model is coefficients growing *during* training, not at initialisation (the largest
coefficient in the final block reached about 4,000 in a diverging run). Gradient clipping bounds each
step, not the weights' eventual size. The 100-epoch schedule warms up over roughly 5,900 batches and
is stable; compressing it into 5 epochs, reaching peak rate in under 300 batches, still diverges. The
long warm-up is load-bearing.

## 4. Results

![Per-batch training loss](figures/fig_batch_loss.png)

![Basic model curves](figures/fig_basic_curves.png)

![Improved model curves](figures/fig_improved_curves.png)

| | Basic | Improved |
|---|---:|---:|
| Final test accuracy | 74.61% | **94.95%** |
| Best test accuracy | 75.82% | 95.07% |
| Final train accuracy | 86.13% | 99.60% |

Most of the gap comes from **regularisation rather than raw capacity**. The basic model could already
fit the training set; its problem was fitting it too literally. Augmentation and label smoothing
address that, and the one-cycle schedule then makes the larger model trainable in a reasonable number
of epochs.

### Where the errors are

| Class | cat | dog | bird | deer | truck | plane | frog | horse | ship | car |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Accuracy | 88.3% | 92.3% | 94.9% | 95.3% | 95.8% | 95.9% | 96.1% | 96.3% | 96.7% | 97.9% |

![Confusion matrix](figures/fig_confusion_matrix.png)

The errors are not spread evenly and are not random. The two largest off-diagonal entries by a wide
margin are **63 cats predicted as dogs and 52 dogs predicted as cats** — those 115 mistakes are
**23% of the model's 505 errors**. Cat and dog are correspondingly the two weakest classes, with a
large gap to the third weakest. The next clusters are the same story on a smaller scale: trucks and
cars (21 and 15), then ships and planes (17 and 15).

Every one of those pairs is semantically similar, sharing shape, pose and typical background. At
32×32 pixels the detail separating a cat from a dog — muzzle shape, set of the ears — often occupies
a handful of pixels or is not in frame. This is a limit of the data rather than of the architecture,
and it is where most of the remaining 5.05% error lives.

## 5. Did the block use its input-dependence?

Only in places, and this is the most interesting negative result of the run. Comparing the spread of
$\mathbf{a}$ across images against its average size, block by block:

| Block | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| variation relative to mean $\|a\|$ | 11% | 2% | 1% | 0.3% | **44%** | 0.6% | 0.1% | 3% |

Three blocks — B5 above all, then B1 and B8 — genuinely re-weight their branches from image to image.
The rest have converged to coefficients that are very nearly constant: B7's vary by one part in a
thousand, meaning it has settled on a *fixed* weighted sum and effectively discarded the adaptive
mechanism. A block in that state is mathematically equivalent to an ordinary convolutional layer with
more filters.

This matches what the dynamic-convolution literature reports: the routing collapses unless it is
encouraged to stay diverse, which is why CondConv and Dynamic Convolution both constrain their
coefficients with a sigmoid or a temperature-annealed softmax rather than leaving them free. It also
explains why the branches never became strongly differentiated — they are identical in kernel size
and differ only by random initialisation, so in most blocks there is little for the coefficients to
choose between.

## 6. Methodological caveat

This project uses the test set as if it were a validation set: architecture and hyperparameters were
chosen by looking at test accuracy. **The reported number is therefore optimistic** — it measures how
well the model fits the 10,000 test images given that those images guided the design, not how it
would perform on genuinely unseen data. A clean protocol would hold out around 5,000 training images
for validation, choose everything on those, and touch the test set exactly once at the end.

## 7. What I would try next

Ranked by what the results suggest would actually help:

1. **Mixed kernel sizes within a block.** The clearest lead from section 5. The branches currently
   differ only by random initialisation, so the coefficients have nothing meaningful to choose
   between and collapse to constants. Giving each branch a different receptive field — 3×3, 5×5, a
   dilated 3×3 — is what Selective Kernel Networks do, and would give $\mathbf{a}$ a real decision:
   how much fine detail versus context this particular image needs.
2. **Constrain the coefficients.** A softmax or sigmoid would make $\mathbf{a}$ a genuine attention
   mechanism and bound the scale by construction, removing the need for the initialisation fix in
   section 3. Avoided here because the specification uses the fully connected layer's output directly.
3. **Stronger regularisation rather than longer training.** Training accuracy ends at 99.60% and test
   accuracy has plateaued, so the model is capacity-limited, not time-limited. Mixup or RandAugment
   would attack the remaining gap where it actually is.
4. **Test-time augmentation.** Averaging over an image and its mirror typically adds a few tenths of
   a percent for no training cost — cheap, but cosmetic next to the above.

## 8. Conclusion

Starting from a block of $L$ parallel convolutions merged by coefficients the block computes from the
channel averages of its own input, a plain three-block network reaches 74.61% on CIFAR-10. Scaling to
eight blocks with batch normalisation, augmentation, label smoothing and a one-cycle schedule takes
it to 94.95%, without changing what the block is or how it combines its convolutions.

Two things stand out. The deep version will not train without care over the scale of $\mathbf{a}$ — a
failure that follows directly from letting a block's output scale set the next block's coefficients.
And once it does train, most blocks quietly give up the input-dependence that makes the architecture
interesting. The accuracy is good, but it comes mainly from depth, normalisation and regularisation
rather than from the adaptive mechanism itself. Making that mechanism earn its keep would mean giving
the branches genuinely different receptive fields.

## References

1. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images.* Technical report,
   University of Toronto.
2. Ioffe, S. & Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by
   Reducing Internal Covariate Shift. *ICML*.
3. Lin, M., Chen, Q. & Yan, S. (2014). Network In Network. *ICLR*.
4. Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J. & Wojna, Z. (2016). Rethinking the Inception
   Architecture for Computer Vision. *CVPR*.
5. He, K., Zhang, X., Ren, S. & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
6. DeVries, T. & Taylor, G. W. (2017). Improved Regularization of Convolutional Neural Networks with
   Cutout. *arXiv:1708.04552*.
7. Hu, J., Shen, L. & Sun, G. (2018). Squeeze-and-Excitation Networks. *CVPR*.
8. Li, X., Wang, W., Hu, X. & Yang, J. (2019). Selective Kernel Networks. *CVPR*.
9. Yang, B., Bender, G., Le, Q. V. & Ngiam, J. (2019). CondConv: Conditionally Parameterized
   Convolutions for Efficient Inference. *NeurIPS*.
10. Chen, Y., Dai, X., Liu, M., Chen, D., Yuan, L. & Liu, Z. (2020). Dynamic Convolution: Attention
    over Convolution Kernels. *CVPR*.
11. Smith, L. N. (2018). A Disciplined Approach to Neural Network Hyper-Parameters.
    *arXiv:1803.09820*.
12. Micikevicius, P. et al. (2018). Mixed Precision Training. *ICLR*.
13. He, T., Zhang, Z., Zhang, H., Zhang, Z., Xie, J. & Li, M. (2019). Bag of Tricks for Image
    Classification with Convolutional Neural Networks. *CVPR*.
14. Bachlechner, T., Majumder, B. P., Mao, H. H., Cottrell, G. W. & McAuley, J. (2021). ReZero is All
    You Need: Fast Convergence at Large Depth. *UAI*.
