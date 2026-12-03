# GPU results, RTX PRO 6000 (97 GB)

Times in seconds, memory in GiB. "split" is split preprocessing; without it
every diagonal is encoded during evaluation. A Cyclops model is listed with
split preprocessing when that passed, otherwise with the rerun without it. The
second table reruns the models that only pass without split preprocessing under
a preprocessing memory budget.

| Model                      | Boots | scale-snu                    | mode     | prep | eval  | GPU  | max err / ref       | Cyclops                                                      | mode     | prep  | eval  | GPU  | max err / ref       |
| -------------------------- | ----- | ---------------------------- | -------- | ---- | ----- | ---- | ------------------- | ------------------------------------------------------------ | -------- | ----- | ----- | ---- | ------------------- |
| AConvNeXtAtto              | 88    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | pass (split: compile: preprocessing.load)                    | no split | 2.22  | 577   | 81.4 | 0.00115 / 0.452     |
| AConvNeXtAtto_32           | 60    | pass                         | no split | 0    | 1609  | 73.8 | 0.000598 / 0.419    | pass (split: out of GPU memory)                              | no split | 2.25  | 81.8  | 65.6 | 0.00906 / 0.419     |
| AEfficientNetB0            | 209   | fail: out of GPU memory      | no split | –    | –     | –    | –                   | runs (broken reference) (split: out of GPU memory)           | no split | 2.29  | 500   | 78.5 | 0.000463 / 1.75e-14 |
| AEfficientNetB0_32         | 73    | runs (broken reference)      | no split | 0    | 936   | 87.8 | 0.000604 / 3.81e-14 | runs (broken reference) (split: out of GPU memory)           | no split | 2.19  | 48.7  | 53.5 | 0.00228 / 3.81e-14  |
| AGhostNet_32_dom8          | 56    | pass                         | no split | 0    | 946   | 79.1 | 0.00017 / 0.252     | pass (split: out of GPU memory)                              | no split | 2.2   | 44.1  | 47.3 | 0.00096 / 0.252     |
| AGhostNet_dom8             | –     | fail: test driver generation | no split | –    | –     | –    | –                   | fail: out of GPU memory (split: compile: preprocessing.load) | no split | –     | –     | –    | –                   |
| AMNASNet                   | 17    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | pass (split: out of GPU memory)                              | no split | 2.27  | 276   | 36.6 | 7.72e-05 / 0.218    |
| AMNASNet_32                | 17    | pass                         | no split | 0    | 559   | 57.6 | 0.000796 / 1.51     | pass                                                         | split    | 28.5  | 0.411 | 75.8 | 0.00153 / 1.51      |
| AMobileNetV2               | 17    | pass                         | no split | 0    | 5351  | 77.1 | 1.23e-05 / 0.0661   | pass (split: out of GPU memory)                              | no split | 2.24  | 249   | 35.7 | 2.08e-05 / 0.0661   |
| AMobileNetV2_32            | 17    | pass                         | no split | 0    | 617   | 59.0 | 5.85e-05 / 0.0398   | pass                                                         | split    | 32.5  | 0.444 | 85.5 | 5.6e-05 / 0.0398    |
| AMobileNetV3Large_32_dom16 | 75    | pass                         | no split | 0    | 795   | 83.5 | 0.00181 / 2.31      | pass (split: out of GPU memory)                              | no split | 2.25  | 37.9  | 50.2 | 0.00107 / 2.31      |
| AMobileNetV3Large_dom16    | 130   | pass                         | no split | 0    | 5551  | 91.4 | 0.00844 / 3.5       | pass (split: compile: preprocessing.load)                    | no split | 2.27  | 277   | 72.8 | 0.00306 / 3.5       |
| AMobileNetV3Small_32_dom16 | 74    | pass                         | no split | 0    | 331   | 48.9 | 0.00104 / 1.24      | pass                                                         | split    | 20.4  | 1.23  | 81.3 | 0.00058 / 1.24      |
| AMobileNetV3Small_dom16    | 105   | pass                         | no split | 0    | 2332  | 88.4 | 0.013 / 2.24        | pass                                                         | no split | 2.24  | 105   | 56.2 | 0.000826 / 2.24     |
| AMobileNetV4ConvSmall      | 34    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | pass (split: compile: preprocessing.load)                    | no split | 2.41  | 229   | 52.3 | 0.000224 / 0.0769   |
| AMobileNetV4ConvSmall_32   | 27    | pass                         | no split | 0    | 472   | 53.7 | 0.00163 / 0.645     | pass (split: out of GPU memory)                              | no split | 2.19  | 25.9  | 37.3 | 0.0013 / 0.645      |
| ARegNetY400MF              | 101   | fail: out of GPU memory      | no split | –    | –     | –    | –                   | pass (split: out of GPU memory)                              | no split | 2.29  | 762   | 81.9 | 2.8e-05 / 0.0608    |
| ARegNetY400MF_32           | 64    | pass                         | no split | 0    | 1171  | 62.0 | 3.37e-05 / 0.042    | pass (split: out of GPU memory)                              | no split | 2.23  | 60    | 44.9 | 0.000114 / 0.042    |
| AResNet18_32               | 12    | pass                         | no split | 0    | 976   | 89.1 | 0.000132 / 0.169    | pass (split: out of GPU memory)                              | no split | 2.25  | 51    | 59.0 | 0.000255 / 0.169    |
| AResNet18_dom16            | 13    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | fail: out of GPU memory (split: compile: preprocessing.load) | no split | –     | –     | –    | –                   |
| BBCResNet8                 | 36    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | fail: out of GPU memory                                      | no split | –     | –     | –    | –                   |
| BCryptoNets                | 0     | pass                         | split    | 4.28 | 0.009 | 47.8 | 4.84e-08 / 0.0496   | pass                                                         | split    | 0.328 | 0.004 | 1.5  | 2.61e-08 / 0.0496   |
| BDSCNN                     | 5     | pass                         | split    | 66.6 | 0.337 | 47.8 | 5.7e-06 / 0.149     | pass                                                         | split    | 5.91  | 0.097 | 28.1 | 8.69e-06 / 0.149    |
| BHonkRes15                 | 78    | fail: error too large        | no split | 0    | 2173  | 47.8 | 0.116 / 0.326       | pass (split: compile: preprocessing.load)                    | no split | 2.4   | 148   | 17.9 | 5.9e-06 / 0.326     |
| BLeNet5                    | 2     | pass                         | split    | 43   | 0.15  | 47.8 | 2.96e-05 / 0.13     | pass                                                         | split    | 4.18  | 0.043 | 19.6 | 4.41e-05 / 0.13     |
| BMobileNetV1_025           | 16    | pass                         | split    | 162  | 1.16  | 77.9 | 1.7e-05 / 0.0594    | pass                                                         | split    | 10.1  | 0.352 | 34.0 | 2.31e-05 / 0.0594   |
| BResNet32                  | 15    | pass                         | no split | 0    | 689   | 48.1 | 2.42e-05 / 0.156    | pass (split: out of GPU memory)                              | no split | 2.22  | 37.7  | 35.3 | 4.13e-05 / 0.156    |
| BResNet8                   | 3     | pass                         | split    | 119  | 0.26  | 47.8 | 6.56e-06 / 0.154    | pass                                                         | split    | 10.1  | 0.085 | 36.6 | 1.49e-05 / 0.154    |
| BTestEfficientNet          | 16    | pass                         | split    | 79.9 | 0.948 | 49.1 | 3.26e-06 / 0.0863   | pass                                                         | split    | 6.9   | 0.304 | 34.7 | 2.01e-05 / 0.0863   |
| BWRN16_1                   | 6     | pass                         | split    | 255  | 0.521 | 83.2 | 8.87e-06 / 0.122    | pass                                                         | split    | 17.4  | 0.174 | 54.5 | 1.53e-05 / 0.122    |
| CLeNetRelu44K              | 2     | pass                         | split    | 48.6 | 0.151 | 48.1 | 2.48e-05 / 0.104    | pass                                                         | split    | 4.55  | 0.044 | 20.8 | 3.25e-05 / 0.104    |
| CLeNetRelu62K              | 2     | pass                         | split    | 40.7 | 0.146 | 47.8 | 2.73e-06 / 0.136    | pass                                                         | split    | 4.61  | 0.064 | 22.8 | 0.000273 / 0.136    |
| CLeNetTanh62K              | 2     | pass                         | split    | 40.3 | 0.147 | 47.8 | 9.8e-06 / 0.0788    | pass                                                         | split    | 4.66  | 0.064 | 22.3 | 0.000181 / 0.0788   |
| CMnistMLP269K              | 0     | pass                         | split    | 13.8 | 0.029 | 47.8 | 5.96e-08 / 0.209    | pass                                                         | split    | 0.72  | 0.006 | 2.9  | 7.45e-08 / 0.209    |
| CRepVGGA0                  | 10    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | fail: out of GPU memory (split: compile: preprocessing.load) | no split | –     | –     | –    | –                   |
| CRepVGGA1                  | 10    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | fail: out of GPU memory (split: compile: preprocessing.load) | no split | –     | –     | –    | –                   |
| CResNet18Cifar             | 8     | fail: out of GPU memory      | no split | –    | –     | –    | –                   | fail: out of GPU memory (split: out of GPU memory)           | no split | –     | –     | –    | –                   |
| CResNet20                  | 9     | pass                         | no split | 0    | 445   | 48.1 | 1.19e-05 / 0.233    | pass                                                         | split    | 27.6  | 0.252 | 86.5 | 2.07e-05 / 0.233    |

Passing: scale-snu 25 of 38, Cyclops 30 of 38.

## Cyclops with a preprocessing memory budget

The budget is 92% of what the GPU has left over the peak of the run without
split preprocessing. Encode sites are preprocessed in ascending limb count until
the budget is full; the rest are encoded during evaluation. "stored" is the
share of all encoded bytes that is preprocessed.

| Model                      | budget | sites preprocessed | stored | result | prep | eval | eval, no split | GPU  | GPU, no split | max err / ref     |
| -------------------------- | ------ | ------------------ | ------ | ------ | ---- | ---- | -------------- | ---- | ------------- | ----------------- |
| AConvNeXtAtto              | 14.4   | 644 of 3390        | 0.6%   | pass   | 6.61 | 584  | 577            | 88.5 | 81.4          | 0.00149 / 0.452   |
| AConvNeXtAtto_32           | 28.9   | 151 of 217         | 9.2%   | pass   | 10   | 73.2 | 81.8           | 82.0 | 65.6          | 0.00764 / 0.419   |
| AGhostNet_32_dom8          | 45.7   | 185 of 251         | 25.3%  | pass   | 15.6 | 32.5 | 44.1           | 79.4 | 47.3          | 0.00109 / 0.252   |
| AMNASNet                   | 55.5   | 615 of 2489        | 5.0%   | pass   | 15   | 265  | 276            | 61.3 | 36.6          | 7.2e-05 / 0.218   |
| AMobileNetV2               | 56.4   | 664 of 3255        | 5.6%   | pass   | 16.3 | 233  | 249            | 60.8 | 35.7          | 2.16e-05 / 0.0661 |
| AMobileNetV3Large_32_dom16 | 43.0   | 153 of 194         | 27.8%  | pass   | 15.1 | 27.7 | 37.9           | 77.7 | 50.2          | 0.000908 / 2.31   |
| AMobileNetV3Large_dom16    | 22.3   | 508 of 2787        | 2.0%   | pass   | 9.06 | 274  | 277            | 83.5 | 72.8          | 0.00254 / 3.5     |
| AMobileNetV3Small_dom16    | 37.5   | 394 of 931         | 8.9%   | pass   | 12.9 | 98.1 | 105            | 77.5 | 56.2          | 0.000941 / 2.24   |
| AMobileNetV4ConvSmall      | 41.1   | 455 of 1274        | 5.0%   | pass   | 13.6 | 203  | 229            | 74.7 | 52.3          | 0.00024 / 0.0769  |
| AMobileNetV4ConvSmall_32   | 54.9   | 152 of 167         | 54.6%  | pass   | 18   | 12.1 | 25.9           | 85.4 | 37.3          | 0.00135 / 0.645   |
| ARegNetY400MF              | 13.9   | 119 of 3194        | 0.5%   | pass   | 5.62 | 737  | 762            | 88.1 | 81.9          | 2.82e-05 / 0.0608 |
| ARegNetY400MF_32           | 47.9   | 114 of 182         | 20.6%  | pass   | 16   | 48   | 60             | 76.1 | 44.9          | 6.89e-05 / 0.042  |
| AResNet18_32               | 35.0   | 16 of 39           | 18.6%  | pass   | 12.7 | 43.8 | 51             | 80.1 | 59.0          | 0.000195 / 0.169  |
| BHonkRes15                 | 72.8   | 679 of 2233        | 15.7%  | pass   | 29   | 118  | 148            | 78.7 | 17.9          | 4.53e-06 / 0.326  |
| BResNet32                  | 56.8   | 24 of 37           | 41.1%  | pass   | 20.5 | 24.7 | 37.7           | 76.9 | 35.3          | 2.96e-05 / 0.156  |

Passing under a budget: 15 of 15.

<!-- mdformat global-off -->
