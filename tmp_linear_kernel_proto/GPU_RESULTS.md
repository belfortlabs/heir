# GPU results, RTX PRO 6000 (97 GB)

Times in seconds, memory in GiB. "split" is split preprocessing; without it
every diagonal is encoded during evaluation. A Cyclops model is listed with
split preprocessing when that passed, otherwise with the run without it.

The Cyclops columns are one run of all models in each mode at Cyclops 6e1ef9f
(main 2b5eb18 with "Encode linear transform diagonals on the device" and "Build
the lane inputs of EvalPoly with Clang"), with the runner built with Clang, on
the HEIR branch before its rebase onto e80042a83. "eval, before" is the
evaluation time of the same mode at Cyclops 68bd672 with host encoding and a GCC
build. The scale-snu columns are the earlier measurements.

| Model                      | Boots | scale-snu                    | mode     | prep | eval  | GPU  | max err / ref       | Cyclops                                            | mode     | prep  | eval  | eval, before | GPU  | max err / ref       |
| -------------------------- | ----- | ---------------------------- | -------- | ---- | ----- | ---- | ------------------- | -------------------------------------------------- | -------- | ----- | ----- | ------------ | ---- | ------------------- |
| AConvNeXtAtto              | 88    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | pass (split: out of GPU memory)                    | no split | 2.02  | 180   | 577          | 81.4 | 0.00127 / 0.452     |
| AConvNeXtAtto_32           | 60    | pass                         | no split | 0    | 1609  | 73.8 | 0.000598 / 0.419    | pass (split: out of GPU memory)                    | no split | 2.01  | 25.4  | 81.8         | 65.6 | 0.00808 / 0.419     |
| AEfficientNetB0            | 209   | fail: out of GPU memory      | no split | –    | –     | –    | –                   | runs (broken reference) (split: out of GPU memory) | no split | 2.2   | 166   | 500          | 78.5 | 0.000543 / 1.75e-14 |
| AEfficientNetB0_32         | 73    | runs (broken reference)      | no split | 0    | 936   | 87.8 | 0.000604 / 3.81e-14 | runs (broken reference) (split: out of GPU memory) | no split | 1.97  | 15.5  | 48.7         | 53.5 | 0.00175 / 3.81e-14  |
| AGhostNet_32_dom8          | 56    | pass                         | no split | 0    | 946   | 79.1 | 0.00017 / 0.252     | pass (split: out of GPU memory)                    | no split | 2.05  | 14.4  | 44.1         | 46.9 | 0.000954 / 0.252    |
| AGhostNet_dom8             | –     | fail: test driver generation | no split | –    | –     | –    | –                   | fail: out of GPU memory (split: out of GPU memory) | no split | –     | –     | –            | –    | –                   |
| AMNASNet                   | 17    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | pass (split: out of GPU memory)                    | no split | 2.02  | 131   | 276          | 36.6 | 5.45e-05 / 0.218    |
| AMNASNet_32                | 17    | pass                         | no split | 0    | 559   | 57.6 | 0.000796 / 1.51     | pass                                               | split    | 14.6  | 0.412 | 0.411        | 76.2 | 0.00313 / 1.51      |
| AMobileNetV2               | 17    | pass                         | no split | 0    | 5351  | 77.1 | 1.23e-05 / 0.0661   | pass (split: out of GPU memory)                    | no split | 2.08  | 116   | 249          | 35.7 | 2.1e-05 / 0.0661    |
| AMobileNetV2_32            | 17    | pass                         | no split | 0    | 617   | 59.0 | 5.85e-05 / 0.0398   | pass                                               | split    | 17.3  | 0.445 | 0.444        | 85.2 | 8.78e-05 / 0.0398   |
| AMobileNetV3Large_32_dom16 | 75    | pass                         | no split | 0    | 795   | 83.5 | 0.00181 / 2.31      | pass (split: out of GPU memory)                    | no split | 2.11  | 12.2  | 37.9         | 50.2 | 0.000807 / 2.31     |
| AMobileNetV3Large_dom16    | 130   | pass                         | no split | 0    | 5551  | 91.4 | 0.00844 / 3.5       | pass (split: out of GPU memory)                    | no split | 2     | 92.2  | 277          | 72.8 | 0.00351 / 3.5       |
| AMobileNetV3Small_32_dom16 | 74    | pass                         | no split | 0    | 331   | 48.9 | 0.00104 / 1.24      | pass                                               | split    | 7.52  | 1.23  | 1.23         | 81.3 | 0.000504 / 1.24     |
| AMobileNetV3Small_dom16    | 105   | pass                         | no split | 0    | 2332  | 88.4 | 0.013 / 2.24        | pass (split: out of GPU memory)                    | no split | 2.07  | 34.2  | 105          | 56.2 | 0.000928 / 2.24     |
| AMobileNetV4ConvSmall      | 34    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | pass (split: out of GPU memory)                    | no split | 2     | 70.1  | 229          | 52.3 | 0.000218 / 0.0769   |
| AMobileNetV4ConvSmall_32   | 27    | pass                         | no split | 0    | 472   | 53.7 | 0.00163 / 0.645     | pass (split: out of GPU memory)                    | no split | 2.03  | 8.76  | 25.9         | 37.3 | 0.002 / 0.645       |
| ARegNetY400MF              | 101   | fail: out of GPU memory      | no split | –    | –     | –    | –                   | pass (split: out of GPU memory)                    | no split | 2.04  | 246   | 762          | 81.9 | 3.34e-05 / 0.0608   |
| ARegNetY400MF_32           | 64    | pass                         | no split | 0    | 1171  | 62.0 | 3.37e-05 / 0.042    | pass (split: out of GPU memory)                    | no split | 2.01  | 18.1  | 60           | 44.9 | 9.33e-05 / 0.042    |
| AResNet18_32               | 12    | pass                         | no split | 0    | 976   | 89.1 | 0.000132 / 0.169    | pass (split: out of GPU memory)                    | no split | 2.04  | 18.9  | 51           | 59.0 | 0.000182 / 0.169    |
| AResNet18_dom16            | 13    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | fail: out of GPU memory (split: out of GPU memory) | no split | –     | –     | –            | –    | –                   |
| BBCResNet8                 | 36    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | fail: out of GPU memory (split: out of GPU memory) | no split | –     | –     | –            | –    | –                   |
| BCryptoNets                | 0     | pass                         | split    | 4.28 | 0.009 | 47.8 | 4.84e-08 / 0.0496   | pass                                               | split    | 0.164 | 0.004 | 0.004        | 0.0  | 2.98e-08 / 0.0496   |
| BDSCNN                     | 5     | pass                         | split    | 66.6 | 0.337 | 47.8 | 5.7e-06 / 0.149     | pass                                               | split    | 3.25  | 0.094 | 0.097        | 27.8 | 1.72e-05 / 0.149    |
| BHonkRes15                 | 78    | fail: error too large        | no split | 0    | 2173  | 47.8 | 0.116 / 0.326       | pass (split: out of GPU memory)                    | no split | 2.07  | 54.6  | 148          | 17.9 | 4.05e-06 / 0.326    |
| BLeNet5                    | 2     | pass                         | split    | 43   | 0.15  | 47.8 | 2.96e-05 / 0.13     | pass                                               | split    | 2.74  | 0.043 | 0.043        | 19.5 | 5.81e-05 / 0.13     |
| BMobileNetV1_025           | 16    | pass                         | split    | 162  | 1.16  | 77.9 | 1.7e-05 / 0.0594    | pass                                               | split    | 5.4   | 0.354 | 0.352        | 35.1 | 4.69e-05 / 0.0594   |
| BResNet32                  | 15    | pass                         | no split | 0    | 689   | 48.1 | 2.42e-05 / 0.156    | pass (split: out of GPU memory)                    | no split | 2.05  | 15    | 37.7         | 35.3 | 5.19e-05 / 0.156    |
| BResNet8                   | 3     | pass                         | split    | 119  | 0.26  | 47.8 | 6.56e-06 / 0.154    | pass                                               | split    | 5.17  | 0.085 | 0.085        | 37.7 | 1.47e-05 / 0.154    |
| BTestEfficientNet          | 16    | pass                         | split    | 79.9 | 0.948 | 49.1 | 3.26e-06 / 0.0863   | pass                                               | split    | 3.55  | 0.306 | 0.304        | 34.2 | 3.05e-05 / 0.0863   |
| BWRN16_1                   | 6     | pass                         | split    | 255  | 0.521 | 83.2 | 8.87e-06 / 0.122    | pass                                               | split    | 8.53  | 0.174 | 0.174        | 54.4 | 1.58e-05 / 0.122    |
| CLeNetRelu44K              | 2     | pass                         | split    | 48.6 | 0.151 | 48.1 | 2.48e-05 / 0.104    | pass                                               | split    | 2.95  | 0.044 | 0.044        | 20.0 | 3.72e-05 / 0.104    |
| CLeNetRelu62K              | 2     | pass                         | split    | 40.7 | 0.146 | 47.8 | 2.73e-06 / 0.136    | pass                                               | split    | 2.86  | 0.065 | 0.064        | 23.2 | 0.000253 / 0.136    |
| CLeNetTanh62K              | 2     | pass                         | split    | 40.3 | 0.147 | 47.8 | 9.8e-06 / 0.0788    | pass                                               | split    | 2.88  | 0.065 | 0.064        | 23.3 | 0.000164 / 0.0788   |
| CMnistMLP269K              | 0     | pass                         | split    | 13.8 | 0.029 | 47.8 | 5.96e-08 / 0.209    | pass                                               | split    | 0.333 | 0.006 | 0.006        | 3.4  | 7.45e-08 / 0.209    |
| CRepVGGA0                  | 10    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | fail: out of GPU memory (split: out of GPU memory) | no split | –     | –     | –            | –    | –                   |
| CRepVGGA1                  | 10    | fail: out of GPU memory      | no split | –    | –     | –    | –                   | fail: out of GPU memory (split: out of GPU memory) | no split | –     | –     | –            | –    | –                   |
| CResNet18Cifar             | 8     | fail: out of GPU memory      | no split | –    | –     | –    | –                   | fail: out of GPU memory (split: out of GPU memory) | no split | –     | –     | –            | –    | –                   |
| CResNet20                  | 9     | pass                         | no split | 0    | 445   | 48.1 | 1.19e-05 / 0.233    | pass                                               | split    | 12.1  | 0.253 | 0.252        | 87.0 | 1.7e-05 / 0.233     |

Passing: scale-snu 25 of 38, Cyclops 30 of 38 (15 with split preprocessing).

<!-- mdformat global-off -->
