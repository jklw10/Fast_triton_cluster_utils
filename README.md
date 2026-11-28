K-means, cluster finding, cluster counting, cluster shape matching utilities written in triton.

Yes it's all vibes, but it does work based on results from my own machine learning garbage, i tried to be fair with the benchmarks but i only have so much effort in me this is mostly here so that it's fast to share, all in one place and discussable.

needed for genetics benches.
``pip install scanpy anndata leidenalg python-igraph scikit-learn scipy ``

pytorch and triton installation recommended to do manually (or spam your favorite llm till it works).

AI summary who those who do or don't care:

<img width="983" height="244" alt="image" src="https://github.com/user-attachments/assets/4e1d81ff-2c41-42f4-8fe7-64ad5d15bb5c" />



realdata benches:
```
Hardware: NVIDIA GeForce RTX 3060 | sub_n=16,382
GENETICS BENCHMARK: PANCREAS (N=16,382 | D=64 | K*=14)
Method                               | Type     |     Fit ms |  K_f |     ARI |     NMI | MacroF1 | RareRec
kmeans_v11 + polish(5)               | GPU-Fast |       10.9 |   14 |  0.4234 |  0.6251 |  0.3982 |  0.1188
kmeans_v11 (sph=True) + polish(5)    | GPU-Fast |       11.1 |   14 |  0.4376 |  0.6609 |  0.3662 |  0.0683
kfinder_v11 (AutoK) + polish(5)      | GPU-Auto |      192.5 |   29 |  0.3328 |  0.6346 |  0.4488 |  0.0638
kfinder_v11 (AutoK, sph=True)+pol    | GPU-Auto |      228.6 |   44 |  0.3272 |  0.6442 |  0.5443 |  0.2150
kvars_fit (AutoK) + polish(5)        | GPU-Auto |      109.7 |   29 |  0.2597 |  0.5827 |  0.4804 |  0.2188
K-Means++ + CuBLAS Lloyd (20 it)     | GPU-Base |       19.4 |   14 |  0.2867 |  0.5531 |  0.4308 |  0.0667
X-Means (BIC)                        | GPU-Base |      869.8 |   64 |  0.1621 |  0.5638 |  0.4183 |  0.4683
G-Means (Anderson-Darling)           | GPU-Base |     1040.2 |   64 |  0.1571 |  0.5797 |  0.5520 |  0.7054
Scanpy Cosine-kNN + Leiden(0.5)      | Slow-Std |    64096.7 |   31 |  0.3624 |  0.6772 |  0.5986 |  0.6146
Scanpy Leiden Sweep (oracle best)    | Slow-Std |    66648.3 |   21 |  0.4156 |  0.6613 |  0.5138 |  0.0104
CPU Full-Cov GMM (K=K*)              | Slow-Std |     6411.0 |   14 |  0.3892 |  0.5963 |  0.3691 |  0.0104
CPU Ward Hierarchical (K=K*)         | Slow-Std |     7956.2 |   14 |  0.4122 |  0.6246 |  0.4660 |  0.0000
CPU HDBSCAN (AutoK, all cores)       | Slow-Std |     7538.4 |    3 |  0.0116 |  0.0506 |  0.1584 |  0.0000

 CROSS-BATCH DRIFT TEST: Fit on 6 ref batches (13,437 cells) -> Unseen 3 batches (2,945 cells)
Method                               | Split    |     Fit ms |  K_f |     ARI |     NMI | MacroF1 | RareRec
  -> Frozen on Held-out              | Query    |        0.0 |   30 |  0.4218 |  0.6558 |  0.4635 |  0.1778
  -> kfinder_reproject_step          | Query    |       71.1 |   17 |  0.4627 |  0.6800 |  0.4406 |  0.2444
kvars_fit (Ref Fit)                  | Ref      |        0.0 |   30 |  0.2814 |  0.6192 |  0.5291 |  0.3563
  -> kvars_reproject_step            | Query    |       42.0 |   20 |  0.3391 |  0.6148 |  0.3699 |  0.0000


GENETICS BENCHMARK: IMMUNE (N=33,506 | D=64 | K*=16)
Method                               | Type     |     Fit ms |  K_f |     ARI |     NMI | MacroF1 | RareRec
kmeans_v11 (Graph, unpolished)       | GPU-Fast |       11.1 |   16 |  0.4175 |  0.5952 |  0.3441 |  0.0000
kmeans_v11 + polish(5)               | GPU-Fast |       12.0 |   16 |  0.4234 |  0.5909 |  0.3404 |  0.0818
kmeans_v11 (sph=True) + polish(5)    | GPU-Fast |       11.8 |   16 |  0.4150 |  0.6335 |  0.4754 |  0.0825
kfinder_v11 (AutoK) + polish(5)      | GPU-Auto |       80.0 |    3 |  0.1871 |  0.3745 |  0.0957 |  0.0000
kfinder_v11 (AutoK, sph=True)+pol    | GPU-Auto |      158.1 |   32 |  0.4176 |  0.6479 |  0.5361 |  0.5138
kvars_fit (AutoK) + polish(5)        | GPU-Auto |      124.5 |   17 |  0.3793 |  0.5933 |  0.3373 |  0.0134
K-Means++ + CuBLAS Lloyd (20 it)     | GPU-Base |       19.8 |   16 |  0.5352 |  0.6131 |  0.3042 |  0.0000
X-Means (BIC)                        | GPU-Base |      743.4 |   64 |  0.2180 |  0.5805 |  0.4825 |  0.5612
G-Means (Anderson-Darling)           | GPU-Base |      965.2 |   64 |  0.1867 |  0.5681 |  0.4880 |  0.5604
CPU Full-Cov GMM (K=K*)              | Slow-Std |    13282.7 |   16 |  0.3855 |  0.5797 |  0.2868 |  0.0000
CPU Ward Hierarchical (K=K*)         | Slow-Std |   104851.3 |   16 |  0.4600 |  0.6444 |  0.3662 |  0.0463
CPU HDBSCAN (AutoK, all cores)       | Slow-Std |    43777.0 |    3 |  0.0198 |  0.0722 |  0.0655 |  0.0000

==================================================================================================================
 CROSS-BATCH DRIFT TEST: Fit on 6 ref batches (26,075 cells) -> Unseen 4 batches (7,431 cells)
==================================================================================================================
Method                               | Split    |     Fit ms |  K_f |     ARI |     NMI | MacroF1 | RareRec
------------------------------------------------------------------------------------------------------------------
kfinder_v11 (Ref Fit)                | Ref      |        0.0 |   24 |  0.3983 |  0.6431 |  0.5912 |  0.5722
  -> Frozen on Held-out              | Query    |        0.0 |   18 |  0.7266 |  0.7367 |  0.3835 |  0.0000
  -> kfinder_reproject_step          | Query    |       95.6 |   12 |  0.7241 |  0.7550 |  0.3326 |  0.0000
kvars_fit (Ref Fit)                  | Ref      |        0.0 |   22 |  0.4381 |  0.6602 |  0.5383 |  0.3952
  -> kvars_reproject_step            | Query    |       24.7 |    9 |  0.7680 |  0.7829 |  0.3686 |  0.0000


```

artifical benches:
```
 ENGINE V11 MULTI-TASK DRIFT & REPROJECTION BENCHMARK (N=65,536 | D=128 | K=16 | sub_n=16,384)
 Hardware: NVIDIA GeForce RTX 3060 | Base Fitter: Engine v11 (nosync) | Seeds: 3 [42, 43, 44] | Stats: mean±std

>>> Task 1: Isolated Blobs + 20 Outliers
    Initial Fit (t=0): 11.7 ± 0.5 ms | Base MSE: 175.4299 ± 1.0042 | Base Sph-MSE: 0.0599 ± 0.0001
    Frozen Codebook on X_drift: MSE = 181.9833 ± 2.2612 | Sph-MSE = 0.0632 ± 0.0002 (No update)
Method                                 | Type | Fit ms           | MSE                  | Sph-MSE         | Raw Cos        | Raw Ovr%      | Hung Cos (ms)           | Greedy (ms)

Triton Lloyd Reproj (1 pass)           | Warm |    0.97 ±   0.26 |  174.6869 ±   2.2312 | 0.0597 ± 0.0001 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.40ms) | +0.998 ± 0.000 (0.44ms)
Triton Lloyd Reproj (2 passes)         | Warm |    1.12 ±   0.05 |  174.6869 ±   2.2312 | 0.0597 ± 0.0001 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.44ms) | +0.998 ± 0.000 (0.48ms)
Triton Engine Reproj (1 step)          | Warm |    1.69 ±   0.04 |  174.6337 ±   2.2419 | 0.0597 ± 0.0001 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.40ms) | +0.998 ± 0.000 (0.44ms)
Triton Engine Reproj (2 passes)        | Warm |    2.91 ±   0.04 |  174.6397 ±   2.2553 | 0.0597 ± 0.0001 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.41ms) | +0.998 ± 0.000 (0.45ms)
CuBLAS Lloyd Warm (1 pass, full)       | Warm |    1.30 ±   0.51 |  174.5251 ±   2.2751 | 0.0597 ± 0.0001 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.42ms) | +0.998 ± 0.000 (0.42ms)
Engine v11 Cold (CUDA Graph)           | Cold |   11.47 ±   0.53 |  174.6284 ±   2.2337 | 0.0597 ± 0.0001 | SCRAMBLED      |  24.9 ± 10.9% | +0.998 ± 0.000 (0.40ms) | +0.998 ± 0.000 (0.44ms)
kmeans_v11 Cold (CUDA Graph)           | Cold |   11.38 ±   0.23 |  174.6715 ±   2.2150 | 0.0597 ± 0.0001 | SCRAMBLED      |  10.5 ±  7.3% | +0.998 ± 0.000 (0.45ms) | +0.998 ± 0.000 (0.44ms)
kmeans_v11 Cold (eager)                | Cold |   72.67 ±   2.75 |  174.6712 ±   2.2144 | 0.0597 ± 0.0001 | SCRAMBLED      |  10.5 ±  7.3% | +0.998 ± 0.000 (0.38ms) | +0.998 ± 0.000 (0.45ms)
e-means Cold (1.0 ep)                  | Cold |   58.12 ±  19.13 |  367.4748 ±  64.9656 | 0.1755 ± 0.0429 | SCRAMBLED      |   1.1 ±  1.8% | +0.880 ± 0.034 (0.42ms) | +0.878 ± 0.031 (0.42ms)
CuBLAS Lloyd Cold (15 iters)           | Cold |   10.73 ±   0.70 |  486.5499 ±  72.0471 | 0.2473 ± 0.0425 | SCRAMBLED      |   8.4 ±  3.8% | +0.804 ± 0.047 (0.50ms) | +0.798 ± 0.051 (0.46ms)

>>> Task 2: L2-Normalized Manifold (Zipfian Hubs)
    Initial Fit (t=0): 12.4 ± 0.6 ms | Base MSE: 1.4991 ± 0.0039 | Base Sph-MSE: 1.4991 ± 0.0039
    Frozen Codebook on X_drift: MSE = 1.4992 ± 0.0039 | Sph-MSE = 1.4992 ± 0.0039 (No update)
Method                                 | Type | Fit ms           | MSE                  | Sph-MSE         | Raw Cos        | Raw Ovr%      | Hung Cos (ms)           | Greedy (ms)

Triton Lloyd Reproj (1 pass)           | Warm |    0.95 ±   0.16 |    0.9343 ±   0.0006 | 1.4890 ± 0.0022 | +0.981 ± 0.002 |  85.8 ±  1.3% | +0.981 ± 0.002 (0.45ms) | +0.981 ± 0.002 (0.47ms)
Triton Lloyd Reproj (2 passes)         | Warm |    1.12 ±   0.03 |    0.9332 ±   0.0003 | 1.4849 ± 0.0013 | +0.952 ± 0.005 |  76.8 ±  1.7% | +0.952 ± 0.005 (0.43ms) | +0.952 ± 0.005 (0.49ms)
Triton Engine Reproj (1 step)          | Warm |    2.00 ±   0.53 |    0.9344 ±   0.0006 | 1.4891 ± 0.0024 | +0.978 ± 0.002 |  85.0 ±  1.4% | +0.978 ± 0.002 (0.45ms) | +0.978 ± 0.002 (0.55ms)
Triton Engine Reproj (2 passes)        | Warm |    2.92 ±   0.08 |    0.9333 ±   0.0004 | 1.4855 ± 0.0016 | +0.949 ± 0.005 |  75.7 ±  1.7% | +0.949 ± 0.005 (0.40ms) | +0.949 ± 0.005 (0.43ms)
Triton Lloyd Reproj (sph=True, 2p)     | Warm |    1.50 ±   0.07 |    1.4851 ±   0.0013 | 1.4851 ± 0.0013 | +0.953 ± 0.005 |  77.5 ±  1.8% | +0.953 ± 0.005 (0.40ms) | +0.953 ± 0.005 (0.41ms)
Triton Engine Reproj (sph=True, 1s)    | Warm |    1.64 ±   0.01 |    1.4891 ±   0.0024 | 1.4891 ± 0.0024 | +0.978 ± 0.002 |  85.4 ±  1.2% | +0.978 ± 0.002 (0.36ms) | +0.978 ± 0.002 (0.41ms)
Triton Engine Reproj (sph=True, 2p)    | Warm |    2.73 ±   0.10 |    1.4856 ±   0.0016 | 1.4856 ± 0.0016 | +0.949 ± 0.005 |  76.3 ±  1.5% | +0.949 ± 0.005 (0.36ms) | +0.949 ± 0.005 (0.42ms)
kmeans_v11 Cold (sph=True, Graph)      | Cold |   11.87 ±   0.39 |    1.4993 ±   0.0032 | 1.4993 ± 0.0032 | +0.706 ± 0.043 |  59.2 ±  5.4% | +0.939 ± 0.026 (0.37ms) | +0.939 ± 0.026 (0.43ms)
CuBLAS Lloyd Warm (1 pass, full)       | Warm |    0.95 ±   0.14 |    0.9341 ±   0.0006 | 1.4882 ± 0.0023 | +0.986 ± 0.002 |  88.3 ±  1.2% | +0.986 ± 0.002 (0.39ms) | +0.986 ± 0.002 (0.45ms)
Engine v11 Cold (CUDA Graph)           | Cold |   11.22 ±   0.49 |    0.9377 ±   0.0012 | 1.5028 ± 0.0042 | SCRAMBLED      |  13.7 ±  5.9% | +0.593 ± 0.038 (0.41ms) | +0.586 ± 0.037 (0.41ms)
kmeans_v11 Cold (CUDA Graph)           | Cold |   11.06 ±   0.41 |    0.9366 ±   0.0007 | 1.4981 ± 0.0029 | SCRAMBLED      |   5.2 ±  1.5% | +0.528 ± 0.043 (0.36ms) | +0.487 ± 0.039 (0.44ms)
kmeans_v11 Cold (eager)                | Cold |   68.83 ±   4.19 |    0.9366 ±   0.0007 | 1.4981 ± 0.0029 | SCRAMBLED      |   5.2 ±  1.5% | +0.528 ± 0.043 (0.43ms) | +0.487 ± 0.039 (0.47ms)
e-means Cold (1.0 ep)                  | Cold |   43.96 ±   1.89 |    0.9281 ±   0.0008 | 1.4668 ± 0.0028 | SCRAMBLED      |   5.3 ±  1.6% | +0.471 ± 0.039 (0.37ms) | +0.451 ± 0.036 (0.39ms)
CuBLAS Lloyd Cold (15 iters)           | Cold |    6.97 ±   0.51 |    0.9286 ±   0.0004 | 1.4686 ± 0.0013 | SCRAMBLED      |   7.7 ±  2.3% | +0.487 ± 0.014 (0.43ms) | +0.474 ± 0.018 (0.50ms)

>>> Task 3: Rotated Anisotropic Subspace
    Initial Fit (t=0): 11.1 ± 0.5 ms | Base MSE: 216.4733 ± 0.1058 | Base Sph-MSE: 0.0608 ± 0.0017
    Frozen Codebook on X_drift: MSE = 229.2038 ± 0.8363 | Sph-MSE = 0.0644 ± 0.0016 (No update)
Method                                 | Type | Fit ms           | MSE                  | Sph-MSE         | Raw Cos        | Raw Ovr%      | Hung Cos (ms)           | Greedy (ms)

Triton Lloyd Reproj (1 pass)           | Warm |    0.83 ±   0.06 |  216.4125 ±   0.1272 | 0.0607 ± 0.0016 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.39ms) | +0.998 ± 0.000 (0.51ms)
Triton Lloyd Reproj (2 passes)         | Warm |    1.16 ±   0.02 |  216.4127 ±   0.1276 | 0.0607 ± 0.0016 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.43ms) | +0.998 ± 0.000 (0.45ms)
Triton Engine Reproj (1 step)          | Warm |    2.08 ±   0.59 |  216.4402 ±   0.0538 | 0.0607 ± 0.0016 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.37ms) | +0.998 ± 0.000 (0.45ms)
Triton Engine Reproj (2 passes)        | Warm |    2.79 ±   0.09 |  216.4516 ±   0.0087 | 0.0607 ± 0.0016 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.39ms) | +0.998 ± 0.000 (0.38ms)
CuBLAS Lloyd Warm (1 pass, full)       | Warm |    0.98 ±   0.14 |  216.2399 ±   0.0746 | 0.0607 ± 0.0016 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.48ms) | +0.998 ± 0.000 (0.45ms)
Engine v11 Cold (CUDA Graph)           | Cold |   10.86 ±   0.32 |  216.4770 ±   0.1054 | 0.0608 ± 0.0016 | +0.301 ± 0.088 |  27.2 ±  9.5% | +0.998 ± 0.000 (0.43ms) | +0.998 ± 0.000 (0.47ms)
kmeans_v11 Cold (CUDA Graph)           | Cold |   11.12 ±   0.57 |  216.4444 ±   0.0972 | 0.0607 ± 0.0016 | SCRAMBLED      |   8.3 ±  3.6% | +0.998 ± 0.000 (0.38ms) | +0.998 ± 0.000 (0.40ms)
kmeans_v11 Cold (eager)                | Cold |   66.92 ±   2.07 |  216.4444 ±   0.0973 | 0.0607 ± 0.0016 | SCRAMBLED      |   8.3 ±  3.6% | +0.998 ± 0.000 (0.38ms) | +0.998 ± 0.000 (0.44ms)
e-means Cold (1.0 ep)                  | Cold |   44.99 ±   1.39 |  779.5656 ± 133.7395 | 0.2563 ± 0.0430 | SCRAMBLED      |  10.4 ±  1.8% | +0.797 ± 0.062 (0.33ms) | +0.791 ± 0.063 (0.43ms)
CuBLAS Lloyd Cold (15 iters)           | Cold |    6.86 ±   0.20 |  719.0900 ± 145.3926 | 0.2288 ± 0.0483 | SCRAMBLED      |   7.6 ±  7.3% | +0.812 ± 0.041 (0.39ms) | +0.807 ± 0.035 (0.41ms)

>>> Task 4: 96% Core + 4% Heavy-Tail Clutter
    Initial Fit (t=0): 11.1 ± 0.3 ms | Base MSE: 633.9405 ± 1.5813 | Base Sph-MSE: 0.1655 ± 0.0002
    Frozen Codebook on X_drift: MSE = 637.2031 ± 0.6697 | Sph-MSE = 0.1684 ± 0.0003 (No update)
Method                                 | Type | Fit ms           | MSE                  | Sph-MSE         | Raw Cos        | Raw Ovr%      | Hung Cos (ms)           | Greedy (ms)

Triton Lloyd Reproj (1 pass)           | Warm |    0.91 ±   0.18 |  633.1811 ±   0.8028 | 0.1655 ± 0.0003 | +0.998 ± 0.000 |  99.8 ±  0.0% | +0.998 ± 0.000 (0.38ms) | +0.998 ± 0.000 (0.44ms)
Triton Lloyd Reproj (2 passes)         | Warm |    1.08 ±   0.06 |  633.1967 ±   0.8140 | 0.1655 ± 0.0003 | +0.998 ± 0.000 |  99.7 ±  0.0% | +0.998 ± 0.000 (0.39ms) | +0.998 ± 0.000 (0.47ms)
Triton Engine Reproj (1 step)          | Warm |    1.96 ±   0.40 |  633.4546 ±   0.8086 | 0.1652 ± 0.0003 | +0.998 ± 0.000 |  99.8 ±  0.0% | +0.998 ± 0.000 (0.43ms) | +0.998 ± 0.000 (0.47ms)
Triton Engine Reproj (2 passes)        | Warm |    2.75 ±   0.06 |  633.4353 ±   0.8041 | 0.1652 ± 0.0003 | +0.998 ± 0.000 |  99.8 ±  0.0% | +0.998 ± 0.000 (0.39ms) | +0.998 ± 0.000 (0.45ms)
CuBLAS Lloyd Warm (1 pass, full)       | Warm |    0.83 ±   0.06 |  632.7221 ±   0.8145 | 0.1651 ± 0.0003 | +0.998 ± 0.000 |  99.8 ±  0.0% | +0.998 ± 0.000 (0.37ms) | +0.998 ± 0.000 (0.40ms)
Engine v11 Cold (CUDA Graph)           | Cold |   10.80 ±   0.32 |  633.3512 ±   0.7770 | 0.1652 ± 0.0003 | +0.403 ± 0.180 |  39.4 ± 18.2% | +0.998 ± 0.000 (0.35ms) | +0.998 ± 0.000 (0.37ms)
kmeans_v11 Cold (CUDA Graph)           | Cold |   10.91 ±   0.33 |  633.8772 ±   0.7369 | 0.1656 ± 0.0003 | SCRAMBLED      |  12.4 ±  6.2% | +0.998 ± 0.000 (0.41ms) | +0.998 ± 0.000 (0.43ms)
kmeans_v11 Cold (eager)                | Cold |   62.54 ±   7.09 |  633.8772 ±   0.7369 | 0.1656 ± 0.0003 | SCRAMBLED      |  12.4 ±  6.2% | +0.998 ± 0.000 (0.35ms) | +0.998 ± 0.000 (0.36ms)
e-means Cold (1.0 ep)                  | Cold |   42.76 ±   3.68 |  705.9090 ±  35.7051 | 0.2429 ± 0.0349 | SCRAMBLED      |   2.1 ±  3.5% | +0.891 ± 0.040 (0.35ms) | +0.889 ± 0.039 (0.44ms)
CuBLAS Lloyd Cold (15 iters)           | Cold |    6.68 ±   0.32 |  788.3048 ±  25.6954 | 0.3223 ± 0.0290 | SCRAMBLED      |   6.2 ±  6.0% | +0.793 ± 0.036 (0.34ms) | +0.791 ± 0.038 (0.38ms)

>>> Task 5: Extreme Imbalance (2 Giants + Dwarfs)
    Initial Fit (t=0): 11.9 ± 0.5 ms | Base MSE: 994.5452 ± 0.5002 | Base Sph-MSE: 0.3447 ± 0.0245
    Frozen Codebook on X_drift: MSE = 1001.6039 ± 0.8329 | Sph-MSE = 0.3473 ± 0.0239 (No update)
Method                                 | Type | Fit ms           | MSE                  | Sph-MSE         | Raw Cos        | Raw Ovr%      | Hung Cos (ms)           | Greedy (ms)

Triton Lloyd Reproj (1 pass)           | Warm |    0.75 ±   0.02 |  994.4600 ±   0.4228 | 0.3443 ± 0.0239 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.33ms) | +0.998 ± 0.000 (0.37ms)
Triton Lloyd Reproj (2 passes)         | Warm |    1.01 ±   0.01 |  994.4760 ±   0.4486 | 0.3443 ± 0.0239 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.31ms) | +0.998 ± 0.000 (0.34ms)
Triton Engine Reproj (1 step)          | Warm |    1.74 ±   0.01 |  994.4707 ±   0.4464 | 0.3443 ± 0.0239 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.31ms) | +0.998 ± 0.000 (0.37ms)
Triton Engine Reproj (2 passes)        | Warm |    2.99 ±   0.02 |  994.4989 ±   0.4112 | 0.3443 ± 0.0239 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.34ms) | +0.998 ± 0.000 (0.38ms)
CuBLAS Lloyd Warm (1 pass, full)       | Warm |    0.82 ±   0.06 |  994.3410 ±   0.4217 | 0.3442 ± 0.0239 | +0.998 ± 0.000 | 100.0 ±  0.0% | +0.998 ± 0.000 (0.32ms) | +0.998 ± 0.000 (0.41ms)
Engine v11 Cold (CUDA Graph)           | Cold |   11.72 ±   0.42 |  994.4848 ±   0.4263 | 0.3443 ± 0.0239 | +0.606 ± 0.399 |  88.6 ± 11.7% | +0.998 ± 0.000 (0.38ms) | +0.998 ± 0.000 (0.39ms)
kmeans_v11 Cold (CUDA Graph)           | Cold |   11.28 ±   0.03 |  994.4696 ±   0.4655 | 0.3443 ± 0.0239 | SCRAMBLED      |   2.3 ±  2.0% | +0.998 ± 0.000 (0.34ms) | +0.998 ± 0.000 (0.36ms)
kmeans_v11 Cold (eager)                | Cold |   57.53 ±   4.24 |  994.4695 ±   0.4655 | 0.3443 ± 0.0239 | SCRAMBLED      |   2.3 ±  2.0% | +0.998 ± 0.000 (0.32ms) | +0.998 ± 0.000 (0.40ms)
e-means Cold (1.0 ep)                  | Cold |   35.90 ±   1.97 | 1317.3419 ±  35.9426 | 0.5647 ± 0.0349 | SCRAMBLED      |   0.6 ±  1.0% | +0.361 ± 0.062 (0.33ms) | +0.347 ± 0.068 (0.39ms)
CuBLAS Lloyd Cold (15 iters)           | Cold |    7.10 ±   1.12 | 1307.4604 ±  32.1806 | 0.5578 ± 0.0562 | SCRAMBLED      |   3.1 ±  5.4% | +0.389 ± 0.033 (0.33ms) | +0.384 ± 0.030 (0.36ms)
 FIXED-K CLUSTERING BENCHMARK (N=65,536 | D=128 | K=16 | sub_n=16,384)
 Hardware: NVIDIA GeForce RTX 3060 | Seeds: 3 [42, 43, 44] | Stats: mean±std

>>> Task 1: Isotropic Blobs (K*=16)
Method                                 | Fit ms           | Core/Full MSE        | Sph-MSE         | ARI             | NMI            

kmeans_v11 (CUDA Graph)                |   11.93 ±   0.69 |  128.0552 ±   0.0969 | 0.0765 ± 0.0001 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
run_engine_v11_triton (CUDA Graph)     |   11.17 ±   0.31 |  128.1266 ±   0.0544 | 0.0765 ± 0.0001 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
kmeans_v11 (graph, cap=0.95)           |   11.95 ±   0.46 |  128.0639 ±   0.0841 | 0.0765 ± 0.0001 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
kmeans_v11 (eager)                     |   63.78 ±   8.45 |  128.0552 ±   0.0969 | 0.0765 ± 0.0001 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
K-Means++ + CuBLAS Lloyd (15 it)       |   16.37 ±   1.04 |  182.2385 ±  47.0475 | 0.1188 ± 0.0369 | 0.9468 ± 0.0461 | 0.9843 ± 0.0136
CuBLAS Lloyd Random Init (15 it)       |    8.36 ±   2.28 |  358.4549 ±  38.4846 | 0.2422 ± 0.0302 | 0.7904 ± 0.0517 | 0.9350 ± 0.0151
e-means (1.0 ep)                       |   43.66 ±   3.55 |  314.1955 ±  49.3801 | 0.2151 ± 0.0291 | 0.8245 ± 0.0388 | 0.9444 ± 0.0140

>>> Task 2: Rotated Anisotropic Subspace (K*=16)
Method                                 | Fit ms           | Core/Full MSE        | Sph-MSE         | ARI             | NMI            

kmeans_v11 (CUDA Graph)                |   11.31 ±   0.07 |   74.4980 ±   0.0371 | 0.0612 ± 0.0037 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
run_engine_v11_triton (CUDA Graph)     |   11.59 ±   0.30 |   74.4862 ±   0.0213 | 0.0612 ± 0.0037 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
kmeans_v11 (graph, cap=0.95)           |   11.64 ±   0.08 |   74.4968 ±   0.0288 | 0.0612 ± 0.0037 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
kmeans_v11 (eager)                     |   73.68 ±   8.21 |   74.4981 ±   0.0372 | 0.0612 ± 0.0037 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
K-Means++ + CuBLAS Lloyd (15 it)       |   16.89 ±   0.41 |  129.6285 ±  60.2476 | 0.1143 ± 0.0556 | 0.9279 ± 0.0770 | 0.9788 ± 0.0242
CuBLAS Lloyd Random Init (15 it)       |    7.66 ±   0.30 |  222.4629 ±  47.9228 | 0.2056 ± 0.0469 | 0.8198 ± 0.0388 | 0.9422 ± 0.0156
e-means (1.0 ep)                       |   45.62 ±   4.43 |  250.5833 ±  63.2404 | 0.2407 ± 0.0611 | 0.7548 ± 0.1061 | 0.9234 ± 0.0316

>>> Task 3: Heteroscedastic Diag-Gaussians (K*=16)
Method                                 | Fit ms           | Core/Full MSE        | Sph-MSE         | ARI             | NMI            

kmeans_v11 (CUDA Graph)                |   11.52 ±   0.41 |  137.8690 ±   2.4673 | 0.1518 ± 0.0026 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
run_engine_v11_triton (CUDA Graph)     |   11.26 ±   0.49 |  137.9083 ±   2.4686 | 0.1519 ± 0.0026 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
kmeans_v11 (graph, cap=0.95)           |   11.67 ±   0.17 |  137.8609 ±   2.4634 | 0.1518 ± 0.0026 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
kmeans_v11 (eager)                     |   65.28 ±  12.39 |  137.8688 ±   2.4673 | 0.1518 ± 0.0026 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
K-Means++ + CuBLAS Lloyd (15 it)       |   15.54 ±   0.48 |  197.5276 ±  21.0024 | 0.2373 ± 0.0370 | 0.8789 ± 0.0715 | 0.9663 ± 0.0175
CuBLAS Lloyd Random Init (15 it)       |    6.95 ±   0.08 |  274.7734 ±   5.8378 | 0.3385 ± 0.0065 | 0.7488 ± 0.0261 | 0.9237 ± 0.0038
e-means (1.0 ep)                       |   37.90 ±   2.44 |  295.9556 ±  48.0515 | 0.3824 ± 0.0634 | 0.7153 ± 0.0747 | 0.9079 ± 0.0294

>>> Task 4: Extreme Imbalance (2 Giants + 14 Dwarfs, K*=16)
Method                                 | Fit ms           | Core/Full MSE        | Sph-MSE         | ARI             | NMI            

kmeans_v11 (CUDA Graph)                |   12.01 ±   0.28 |  492.8998 ±   0.1950 | 0.1986 ± 0.0157 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
run_engine_v11_triton (CUDA Graph)     |   11.58 ±   0.29 |  492.9048 ±   0.2887 | 0.1986 ± 0.0157 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
kmeans_v11 (graph, cap=0.95)           |   12.31 ±   0.51 |  492.8946 ±   0.1977 | 0.1985 ± 0.0157 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
kmeans_v11 (eager)                     |   59.08 ±   4.46 |  492.8998 ±   0.1951 | 0.1986 ± 0.0157 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
K-Means++ + CuBLAS Lloyd (15 it)       |   15.28 ±   0.58 |  796.2867 ± 101.6341 | 0.4046 ± 0.0796 | 0.3270 ± 0.1004 | 0.7330 ± 0.0684
CuBLAS Lloyd Random Init (15 it)       |    7.30 ±   0.21 |  871.0276 ±  32.1879 | 0.4486 ± 0.0361 | 0.2687 ± 0.0256 | 0.6941 ± 0.0187
e-means (1.0 ep)                       |   36.55 ±   3.96 |  815.4219 ±  15.1410 | 0.4112 ± 0.0416 | 0.3170 ± 0.0435 | 0.7241 ± 0.0228

>>> Task 6: L2-Normalized Spherical Manifold (K*=16)
Method                                 | Fit ms           | Core/Full MSE        | Sph-MSE         | ARI             | NMI            

kmeans_v11 (CUDA Graph)                |   12.25 ±   0.44 |    0.7597 ±   0.0050 | 1.0201 ± 0.0115 | 0.9652 ± 0.0600 | 0.9898 ± 0.0173
run_engine_v11_triton (CUDA Graph)     |   11.57 ±   0.74 |    0.7661 ±   0.0098 | 1.0367 ± 0.0246 | 0.9006 ± 0.0964 | 0.9679 ± 0.0331
kmeans_v11 (graph, sph=True)           |   11.81 ±   0.30 |    1.0332 ±   0.0140 | 1.0332 ± 0.0140 | 0.9830 ± 0.0154 | 0.9877 ± 0.0104
kmeans_v11 (graph, cap=0.95)           |   12.32 ±   0.32 |    0.7597 ±   0.0050 | 1.0202 ± 0.0115 | 0.9651 ± 0.0601 | 0.9897 ± 0.0175
kmeans_v11 (eager)                     |   53.71 ±   2.55 |    0.7597 ±   0.0050 | 1.0201 ± 0.0115 | 0.9652 ± 0.0600 | 0.9898 ± 0.0173
K-Means++ + CuBLAS Lloyd (15 it)       |   15.08 ±   0.31 |    0.7650 ±   0.0024 | 1.0325 ± 0.0049 | 0.9141 ± 0.0211 | 0.9704 ± 0.0031
CuBLAS Lloyd Random Init (15 it)       |    7.53 ±   1.08 |    0.7685 ±   0.0062 | 1.0417 ± 0.0146 | 0.9371 ± 0.0488 | 0.9714 ± 0.0172
e-means (1.0 ep)                       |   34.29 ±   1.76 |    0.7732 ±   0.0012 | 1.0520 ± 0.0024 | 0.8340 ± 0.0088 | 0.9463 ± 0.0023

>>> Task 7: 95% Core + 5% Heavy Outliers (25σ, K*=16)
Method                                 | Fit ms           | Core/Full MSE        | Sph-MSE         | ARI             | NMI            

kmeans_v11 (CUDA Graph)                |   11.65 ±   0.12 |  132.9574 ±   0.2486 | 0.0795 ± 0.0003 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
run_engine_v11_triton (CUDA Graph)     |   11.17 ±   0.86 |  130.0052 ±   1.7671 | 0.0777 ± 0.0010 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
kmeans_v11 (graph, cap=0.95)           |   11.87 ±   0.49 |  130.6701 ±   0.0593 | 0.0781 ± 0.0002 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
kmeans_v11 (eager)                     |   54.04 ±   3.92 |  132.9574 ±   0.2486 | 0.0795 ± 0.0003 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000
K-Means++ + CuBLAS Lloyd (15 it)       |   17.01 ±   1.79 | 1205.3911 ± 215.8002 | 0.9780 ± 0.2244 | 0.2730 ± 0.1373 | 0.6287 ± 0.1419
CuBLAS Lloyd Random Init (15 it)       |    6.94 ±   0.28 |  384.5007 ±  71.4965 | 0.2687 ± 0.0697 | 0.7930 ± 0.1107 | 0.9446 ± 0.0268
e-means (1.0 ep)                       |   41.88 ±   3.14 |  241.5284 ±  53.2721 | 0.1625 ± 0.0438 | 0.8964 ± 0.0704 | 0.9742 ± 0.0172

 K-VARS (DIAGONAL GAUSSIAN + COLLISION MERGE) BENCHMARK (N=65,536 | D=128 | K*=16 | k_init=32)
 Hardware: NVIDIA GeForce RTX 3060 | Seeds: 3 [42, 43, 44] | Stats: mean±std


>>> Task 1: Isotropic Blobs (K*=16)
Method (Base -> Drift)                       | Type   | Fit ms           | K_f         | ARI             | NMI             | Diag-NLL         | MSE                | Sph-MSE        

kvars_fit (auto_merge=True)                  | AutoK  |   91.36 ±  11.43 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 184.450 ±  0.047 |  128.055 ±   0.097 | 0.0765 ± 0.0001
kvars_fit (auto_merge=True, cap=0.95)        | AutoK  |   96.29 ±   8.27 | 16.3 ±  0.6 | 0.9944 ± 0.0097 | 0.9974 ± 0.0045 | 184.468 ±  0.037 |  128.046 ±   0.052 | 0.0765 ± 0.0001
kvars_fit (auto_merge=False, K=16)           | FixedK |   62.91 ±   4.84 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 184.449 ±  0.029 |  128.055 ±   0.097 | 0.0765 ± 0.0001
Diag-GMM Soft-EM (Fixed K=16)                | FixedK |   24.99 ±   2.26 |   16        | 0.9211 ± 0.0010 | 0.9767 ± 0.0003 | 194.527 ±  0.317 |  207.732 ±   3.530 | 0.1354 ± 0.0056
Diag-GMM + BIC Sweep (Auto-K)                | AutoK  |  130.65 ±   5.53 |   24        | 0.8765 ± 0.0089 | 0.9474 ± 0.0020 | 184.475 ±  0.046 |  127.713 ±   0.073 | 0.0763 ± 0.0001
  -> kvars_predict on X_drift (Frozen)       | Drift  |    1.18 ±   0.04 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 187.434 ±  0.038 |  134.019 ±   0.054 | 0.0797 ± 0.0002
  -> kvars_reproject_step on X_drift         | Warm   |   17.12 ±   1.74 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 184.624 ±  0.017 |  128.350 ±   0.070 | 0.0763 ± 0.0002

>>> Task 2: Rotated Anisotropic Subspace (K*=16)
Method (Base -> Drift)                       | Type   | Fit ms           | K_f         | ARI             | NMI             | Diag-NLL         | MSE                | Sph-MSE        

kvars_fit (auto_merge=True)                  | AutoK  |  102.59 ±  12.63 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 148.597 ±  0.275 |   74.498 ±   0.037 | 0.0612 ± 0.0037
kvars_fit (auto_merge=True, cap=0.95)        | AutoK  |   95.03 ±   2.05 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 148.597 ±  0.274 |   74.499 ±   0.049 | 0.0612 ± 0.0037
kvars_fit (auto_merge=False, K=16)           | FixedK |   78.14 ±   7.53 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 148.595 ±  0.273 |   74.500 ±   0.039 | 0.0612 ± 0.0037
Diag-GMM Soft-EM (Fixed K=16)                | FixedK |   28.44 ±   1.45 |   16        | 0.9468 ± 0.0460 | 0.9843 ± 0.0136 | 155.398 ±  5.737 |  104.602 ±  27.056 | 0.0925 ± 0.0319
Diag-GMM + BIC Sweep (Auto-K)                | AutoK  |  140.24 ±  16.00 | 29.3 ±  4.6 | 0.7691 ± 0.0832 | 0.9145 ± 0.0260 | 147.466 ±  0.425 |   72.628 ±   0.656 | 0.0596 ± 0.0040
  -> kvars_predict on X_drift (Frozen)       | Drift  |    1.34 ±   0.11 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 152.331 ±  0.433 |   78.840 ±   0.245 | 0.0648 ± 0.0036
  -> kvars_reproject_step on X_drift         | Warm   |   18.12 ±   2.03 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 148.605 ±  0.264 |   74.519 ±   0.038 | 0.0612 ± 0.0036

>>> Task 3: Heteroscedastic Diag-Gaussians (K*=16)
Method (Base -> Drift)                       | Type   | Fit ms           | K_f         | ARI             | NMI             | Diag-NLL         | MSE                | Sph-MSE        

kvars_fit (auto_merge=True)                  | AutoK  |  110.50 ±  15.63 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 157.903 ±  1.139 |  137.870 ±   2.467 | 0.1518 ± 0.0026
kvars_fit (auto_merge=True, cap=0.95)        | AutoK  |  120.68 ±  12.09 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 157.908 ±  1.167 |  137.864 ±   2.456 | 0.1518 ± 0.0026
kvars_fit (auto_merge=False, K=16)           | FixedK |   78.76 ±  16.44 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 157.857 ±  1.152 |  137.870 ±   2.467 | 0.1519 ± 0.0026
Diag-GMM Soft-EM (Fixed K=16)                | FixedK |   27.55 ±   3.34 |   16        | 0.8963 ± 0.0426 | 0.9686 ± 0.0139 | 171.933 ±  6.286 |  194.273 ±  26.875 | 0.2350 ± 0.0394
Diag-GMM + BIC Sweep (Auto-K)                | AutoK  |  140.23 ±  16.18 |   24        | 0.8716 ± 0.0072 | 0.9460 ± 0.0015 | 157.880 ±  1.156 |  136.970 ±   2.470 | 0.1508 ± 0.0026
  -> kvars_predict on X_drift (Frozen)       | Drift  |    1.85 ±   0.34 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 161.291 ±  1.082 |  140.751 ±   2.552 | 0.1544 ± 0.0028
  -> kvars_reproject_step on X_drift         | Warm   |   17.33 ±   2.93 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 157.842 ±  1.091 |  137.879 ±   2.478 | 0.1511 ± 0.0027

>>> Task 4: Extreme Imbalance (2 Giants + 14 Dwarfs, K*=16)
Method (Base -> Drift)                       | Type   | Fit ms           | K_f         | ARI             | NMI             | Diag-NLL         | MSE                | Sph-MSE        

kvars_fit (auto_merge=True)                  | AutoK  |  200.89 ±  19.12 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 229.748 ±  0.025 |  492.900 ±   0.195 | 0.1986 ± 0.0157
kvars_fit (auto_merge=True, cap=0.95)        | AutoK  |  209.91 ±  28.84 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 229.750 ±  0.053 |  492.918 ±   0.212 | 0.1986 ± 0.0157
kvars_fit (auto_merge=False, K=16)           | FixedK |   87.63 ±   8.67 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 229.731 ±  0.026 |  492.900 ±   0.196 | 0.1985 ± 0.0157
Diag-GMM Soft-EM (Fixed K=16)                | FixedK |   29.26 ±   2.64 |   16        | 0.4203 ± 0.0980 | 0.7789 ± 0.0645 | 267.578 ± 15.317 |  732.303 ± 111.087 | 0.3573 ± 0.0740
Diag-GMM + BIC Sweep (Auto-K)                | AutoK  |  132.21 ±   1.78 |   32        | 0.2114 ± 0.0105 | 0.7299 ± 0.0191 | 237.312 ± 13.051 |  523.734 ±  70.181 | 0.2186 ± 0.0282
  -> kvars_predict on X_drift (Frozen)       | Drift  |    1.68 ±   0.37 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 234.502 ±  0.100 |  500.036 ±   0.350 | 0.2015 ± 0.0155
  -> kvars_reproject_step on X_drift         | Warm   |   15.91 ±   0.58 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 229.763 ±  0.050 |  492.828 ±   0.260 | 0.1983 ± 0.0154

>>> Task 5: Dynamic-K Drift (K*=16 -> 17)
Method (Base -> Drift)                       | Type   | Fit ms           | K_f         | ARI             | NMI             | Diag-NLL         | MSE                | Sph-MSE        

kvars_fit (auto_merge=True)                  | AutoK  |  103.41 ±   5.57 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 170.994 ±  0.052 |  103.753 ±   0.053 | 0.0535 ± 0.0001
kvars_fit (auto_merge=True, cap=0.95)        | AutoK  |  109.29 ±   9.62 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 170.964 ±  0.049 |  103.757 ±   0.090 | 0.0535 ± 0.0000
kvars_fit (auto_merge=False, K=16)           | FixedK |   73.55 ±   3.82 |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 170.976 ±  0.031 |  103.753 ±   0.056 | 0.0535 ± 0.0001
Diag-GMM Soft-EM (Fixed K=16)                | FixedK |   29.18 ±   0.52 |   16        | 0.9524 ± 0.0420 | 0.9868 ± 0.0120 | 179.024 ±  6.996 |  167.417 ±  55.254 | 0.0921 ± 0.0337
Diag-GMM + BIC Sweep (Auto-K)                | AutoK  |  143.24 ±   6.73 | 21.3 ±  4.6 | 0.9232 ± 0.0669 | 0.9670 ± 0.0287 | 170.987 ±  0.050 |  103.593 ±   0.129 | 0.0534 ± 0.0001
  -> kvars_predict on X_drift (Frozen)       | Drift  |    1.50 ±   0.01 |   16        | 0.9693 ± 0.0000 | 0.9841 ± 0.0000 | 176.805 ±  0.075 |  113.122 ±   0.077 | 0.0586 ± 0.0009
  -> kvars_reproject_step on X_drift         | Warm   |   20.62 ±   0.89 |   17        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 170.981 ±  0.037 |  103.737 ±   0.058 | 0.0536 ± 0.0006

>>> Task 7: 95% Core + 5% Heavy Outliers (25σ, K*=16)
Method (Base -> Drift)                       | Type   | Fit ms           | K_f         | ARI             | NMI             | Diag-NLL         | MSE                | Sph-MSE        

kvars_fit (auto_merge=True)                  | AutoK  |  182.09 ±  19.16 |   18        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 184.511 ±  0.039 |  128.059 ±   0.080 | 0.0765 ± 0.0001
kvars_fit (auto_merge=True, cap=0.95)        | AutoK  |  167.47 ±  31.50 | 17.7 ±  0.6 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 184.511 ±  0.039 |  128.059 ±   0.080 | 0.0765 ± 0.0001
kvars_fit (auto_merge=False, K=16)           | FixedK |   80.00 ±   7.91 | 15.7 ±  0.6 | 0.9013 ± 0.0619 | 0.9766 ± 0.0131 | 199.304 ±  6.548 |  254.466 ±  64.808 | 0.1726 ± 0.0514
Diag-GMM Soft-EM (Fixed K=16)                | FixedK |   30.84 ±   1.31 |   16        | 0.2416 ± 0.1324 | 0.6316 ± 0.1538 | 304.271 ± 15.162 | 1153.911 ± 164.658 | 0.9724 ± 0.2072
Diag-GMM + BIC Sweep (Auto-K)                | AutoK  |  140.72 ±   2.27 | 24.0 ±  8.0 | 0.4005 ± 0.1784 | 0.7722 ± 0.0961 | 275.063 ± 23.926 |  879.458 ± 250.312 | 0.7096 ± 0.2040
  -> kvars_predict on X_drift (Frozen)       | Drift  |    1.81 ±   0.03 |   18        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 187.499 ±  0.017 |  134.028 ±   0.030 | 0.0797 ± 0.0002
  -> kvars_reproject_step on X_drift         | Warm   |   19.48 ±   0.35 |   17        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 184.672 ±  0.039 |  128.382 ±   0.081 | 0.0763 ± 0.0001

 K-FINDER (AUTO-K SPLIT-HALF KDE CONSENSUS) BENCHMARK (N=65,536 | D=128 | K*=16 | k_max=64)
 Hardware: NVIDIA GeForce RTX 3060 | Seeds: 3 [42, 43, 44] | Stats: mean±std

>>> Task 1: Isotropic Blobs (K*=16)
Method                                       | Fit ms           | K*   | K_f         | ARI             | NMI             | MSE                  | Sph-MSE        

kfinder_v11 (merge=True, sph=False)          |  117.18 ±  10.98 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  128.0582 ±   0.0845 | 0.0765 ± 0.0001
kfinder_v11 (merge=False, probes=1)          |   61.76 ±   8.64 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  128.0592 ±   0.0840 | 0.0765 ± 0.0001
kfinder_v11 (robust_cap_q=None)              |  105.00 ±   6.39 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  128.0555 ±   0.0973 | 0.0765 ± 0.0001
X-Means (BIC, Pelleg & Moore)                |  369.31 ±  40.57 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  128.0542 ±   0.1010 | 0.0765 ± 0.0001
G-Means (Anderson-Darling)                   |  935.23 ±  75.85 | 16   |   64        | 0.4412 ± 0.0050 | 0.8100 ± 0.0010 |  126.5769 ±   0.0559 | 0.0756 ± 0.0001
Silhouette Sweep (K-Means++)                 |  100.85 ±  10.33 | 16   |   16        | 0.9204 ± 0.0002 | 0.9765 ± 0.0001 |  207.7314 ±   3.5246 | 0.1354 ± 0.0056
  -> kfinder_reproject_step on X_drift       |   24.12 ±   3.39 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  128.3606 ±   0.0524 | 0.0763 ± 0.0001

>>> Task 2: Rotated Anisotropic Subspace (K*=16)
Method                                       | Fit ms           | K*   | K_f         | ARI             | NMI             | MSE                  | Sph-MSE        

kfinder_v11 (merge=True, sph=False)          |   91.55 ±  16.26 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |   74.4967 ±   0.0484 | 0.0612 ± 0.0037
kfinder_v11 (merge=False, probes=1)          |   55.23 ±   8.03 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |   74.4985 ±   0.0479 | 0.0612 ± 0.0037
kfinder_v11 (robust_cap_q=None)              |   93.77 ±  21.04 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |   74.4984 ±   0.0375 | 0.0612 ± 0.0037
X-Means (BIC, Pelleg & Moore)                |  458.71 ±  24.69 | 16   |   64        | 0.4611 ± 0.0155 | 0.8138 ± 0.0029 |   69.6490 ±   0.1548 | 0.0572 ± 0.0035
G-Means (Anderson-Darling)                   |  317.97 ±  31.34 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |   74.4984 ±   0.0343 | 0.0612 ± 0.0037
Silhouette Sweep (K-Means++)                 |   86.52 ±   6.12 | 16   |   16        | 0.9468 ± 0.0461 | 0.9843 ± 0.0136 |  104.6041 ±  27.0576 | 0.0925 ± 0.0319
  -> kfinder_reproject_step on X_drift       |   20.72 ±   2.32 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |   74.5003 ±   0.0040 | 0.0612 ± 0.0036

>>> Task 3: Heteroscedastic Diag-Gaussians (K*=16)
Method                                       | Fit ms           | K*   | K_f         | ARI             | NMI             | MSE                  | Sph-MSE        

kfinder_v11 (merge=True, sph=False)          |  117.94 ±  23.77 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  137.8746 ±   2.4621 | 0.1519 ± 0.0026
kfinder_v11 (merge=False, probes=1)          |   62.90 ±  13.72 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  137.8756 ±   2.4626 | 0.1519 ± 0.0026
kfinder_v11 (robust_cap_q=None)              |  104.73 ±  11.51 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  137.8699 ±   2.4674 | 0.1518 ± 0.0026
X-Means (BIC, Pelleg & Moore)                | 1921.77 ± 738.53 | 16   | 46.3 ±  4.5 | 0.5214 ± 0.0360 | 0.8433 ± 0.0121 |  134.1851 ±   2.6781 | 0.1476 ± 0.0028
G-Means (Anderson-Darling)                   | 1348.74 ± 1686.95 | 16   | 32.7 ± 27.1 | 0.9208 ± 0.1079 | 0.9559 ± 0.0629 |  136.9005 ±   2.8183 | 0.1507 ± 0.0030
Silhouette Sweep (K-Means++)                 |  131.95 ±  43.76 | 16   |   16        | 0.8958 ± 0.0425 | 0.9684 ± 0.0139 |  194.2392 ±  26.8588 | 0.2350 ± 0.0394
  -> kfinder_reproject_step on X_drift       |   24.91 ±   4.12 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  137.8709 ±   2.4735 | 0.1511 ± 0.0027

>>> Task 4: Extreme Imbalance (2 Giants + 14 Dwarfs, K*=16)
Method                                       | Fit ms           | K*   | K_f         | ARI             | NMI             | MSE                  | Sph-MSE        

kfinder_v11 (merge=True, sph=False)          |  158.53 ±   9.04 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  492.9256 ±   0.2094 | 0.1986 ± 0.0157
kfinder_v11 (merge=False, probes=1)          |   78.08 ±  19.49 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  492.9275 ±   0.2081 | 0.1986 ± 0.0157
kfinder_v11 (robust_cap_q=None)              |  145.93 ±  14.81 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  492.8997 ±   0.1957 | 0.1986 ± 0.0157
X-Means (BIC, Pelleg & Moore)                |  423.13 ±  58.69 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  492.9101 ±   0.1793 | 0.1986 ± 0.0157
G-Means (Anderson-Darling)                   |  796.10 ± 262.50 | 16   |   64        | 0.1204 ± 0.0042 | 0.6568 ± 0.0101 |  511.6371 ±  59.4210 | 0.2103 ± 0.0448
Silhouette Sweep (K-Means++)                 |   97.14 ±   9.93 | 16   | 16.0 ± 13.9 | 0.6407 ± 0.3774 | 0.8231 ± 0.0805 |  762.8835 ± 243.4378 | 0.3786 ± 0.1576
  -> kfinder_reproject_step on X_drift       |   22.93 ±   3.55 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  492.8747 ±   0.2429 | 0.1983 ± 0.0154

>>> Task 5: Dynamic-K Drift (K*=16 -> 17)
Method                                       | Fit ms           | K*   | K_f         | ARI             | NMI             | MSE                  | Sph-MSE        

kfinder_v11 (merge=True, sph=False)          |  100.89 ±  13.02 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  103.7481 ±   0.0884 | 0.0535 ± 0.0000
kfinder_v11 (merge=False, probes=1)          |   64.10 ±   9.13 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  103.7494 ±   0.0885 | 0.0535 ± 0.0000
kfinder_v11 (robust_cap_q=None)              |   94.99 ±  16.56 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  103.7541 ±   0.0573 | 0.0535 ± 0.0001
X-Means (BIC, Pelleg & Moore)                |  365.93 ±  21.15 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  103.7614 ±   0.0574 | 0.0535 ± 0.0000
G-Means (Anderson-Darling)                   |  736.55 ± 217.26 | 16   |   64        | 0.4423 ± 0.0043 | 0.8103 ± 0.0007 |  102.5250 ±   0.0678 | 0.0529 ± 0.0000
Silhouette Sweep (K-Means++)                 |   95.82 ±   6.48 | 16   |   16        | 0.9524 ± 0.0421 | 0.9868 ± 0.0120 |  167.4201 ±  55.2562 | 0.0921 ± 0.0337
  -> kfinder_reproject_step on X_drift       |   43.03 ±   3.09 | 17   |   17        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  103.7370 ±   0.0578 | 0.0536 ± 0.0006
  -> kfinder_v11 Cold on X_drift             |  111.45 ±   4.93 | 17   |   17        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  103.7370 ±   0.0578 | 0.0536 ± 0.0006

>>> Task 6: L2-Normalized Spherical Manifold (K*=16)
Method                                       | Fit ms           | K*   | K_f         | ARI             | NMI             | MSE                  | Sph-MSE        

kfinder_v11 (merge=True, sph=True)           |  101.86 ±  12.53 | 16   | 16.3 ±  0.6 | 0.9979 ± 0.0034 | 0.9980 ± 0.0029 |    1.0127 ±   0.0003 | 1.0127 ± 0.0003
kfinder_v11 (merge=False, probes=1)          |   60.74 ±   7.43 | 16   | 18.0 ±  2.0 | 0.9885 ± 0.0100 | 0.9904 ± 0.0085 |    1.0122 ±   0.0005 | 1.0122 ± 0.0005
kfinder_v11 (robust_cap_q=None)              |   92.14 ±  10.20 | 16   | 16.3 ±  0.6 | 0.9979 ± 0.0034 | 0.9980 ± 0.0029 |    1.0127 ±   0.0003 | 1.0127 ± 0.0003
X-Means (BIC, Pelleg & Moore)                |  494.65 ± 112.51 | 16   |   16        | 0.9999 ± 0.0001 | 0.9998 ± 0.0001 |    0.7564 ±   0.0001 | 1.0128 ± 0.0001
G-Means (Anderson-Darling)                   |  802.28 ± 304.54 | 16   |   64        | 0.4582 ± 0.0430 | 0.8081 ± 0.0132 |    0.7501 ±   0.0045 | 1.0012 ± 0.0106
Silhouette Sweep (K-Means++)                 |   85.64 ±   8.73 | 16   |   12        | 0.8467 ± 0.0082 | 0.9347 ± 0.0048 |    0.7983 ±   0.0045 | 1.1148 ± 0.0072
  -> kfinder_reproject_step on X_drift       |   25.13 ±   5.62 | 16   | 16.3 ±  0.6 | 0.9979 ± 0.0034 | 0.9980 ± 0.0029 |    1.0165 ±   0.0003 | 1.0165 ± 0.0003

>>> Task 7: 95% Core + 5% Heavy Outliers (25σ, K*=16)
Method                                       | Fit ms           | K*   | K_f         | ARI             | NMI             | MSE                  | Sph-MSE        

kfinder_v11 (merge=True, sph=False)          |  109.24 ±  19.09 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  130.3480 ±   0.0499 | 0.0779 ± 0.0001
kfinder_v11 (merge=False, probes=1)          |   61.98 ±   9.26 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  130.3028 ±   0.1063 | 0.0779 ± 0.0001
kfinder_v11 (robust_cap_q=None)              |  122.17 ±  36.63 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  132.4912 ±   0.1492 | 0.0792 ± 0.0002
X-Means (BIC, Pelleg & Moore)                |  865.71 ± 216.22 | 16   | 41.7 ±  1.5 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  128.9340 ±   0.0946 | 0.0770 ± 0.0002
G-Means (Anderson-Darling)                   | 1580.91 ± 162.02 | 16   |   64        | 0.9770 ± 0.0107 | 0.9881 ± 0.0053 |  128.5913 ±   0.0718 | 0.0768 ± 0.0001
Silhouette Sweep (K-Means++)                 |  148.12 ±  42.58 | 16   |   32        | 0.5459 ± 0.0943 | 0.8553 ± 0.0585 |  690.2321 ± 229.2774 | 0.5237 ± 0.1603
  -> kfinder_reproject_step on X_drift       |   24.59 ±   3.68 | 16   |   16        | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  130.6512 ±   0.0824 | 0.0777 ± 0.0002
```
