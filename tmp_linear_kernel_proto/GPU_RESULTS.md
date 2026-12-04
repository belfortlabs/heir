# GPU results, RTX PRO 6000 (97 GB)

Times in seconds, memory in GiB. "split" is split preprocessing; without it
every diagonal is encoded during evaluation. A Cyclops model is listed with
split preprocessing when that passed, otherwise with the rerun without it.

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

## Cyclops with transform diagonals encoded on the device

Cyclops with the commit "Encode linear transform diagonals on the device"
(measured with that function applied to revision 68bd672), so that the diagonals
of a linear transform are encoded by its device encoder. All runs are without
split preprocessing. "before" is the best earlier Cyclops result of the model in
any mode, named in the next column.

| Model                      | result                  | eval  | GPU  | eval, host encode, no split | eval, before | mode     | GPU, before | max err / ref       |
| -------------------------- | ----------------------- | ----- | ---- | --------------------------- | ------------ | -------- | ----------- | ------------------- |
| AConvNeXtAtto              | pass                    | 149   | 81.4 | 577                         | 577          | no split | 81.4        | 0.00148 / 0.452     |
| AConvNeXtAtto_32           | pass                    | 20.8  | 65.6 | 81.8                        | 81.8         | no split | 65.6        | 0.00926 / 0.419     |
| AEfficientNetB0            | runs (broken reference) | 133   | 78.5 | 500                         | –            | –        | –           | 0.000484 / 1.75e-14 |
| AEfficientNetB0_32         | runs (broken reference) | 12.5  | 53.5 | 48.7                        | –            | –        | –           | 0.00441 / 3.81e-14  |
| AGhostNet_32_dom8          | pass                    | 11.5  | 46.9 | 44.1                        | 44.1         | no split | 47.3        | 0.000864 / 0.252    |
| AGhostNet_dom8             | fail: out of GPU memory | –     | –    | –                           | –            | –        | –           | –                   |
| AMNASNet                   | pass                    | 106   | 36.6 | 276                         | 276          | no split | 36.6        | 6.04e-05 / 0.218    |
| AMNASNet_32                | pass                    | 8.08  | 27.2 | –                           | 0.411        | split    | 75.8        | 0.00366 / 1.51      |
| AMobileNetV2               | pass                    | 98.8  | 35.7 | 249                         | 249          | no split | 35.7        | 1.95e-05 / 0.0661   |
| AMobileNetV2_32            | pass                    | 9.7   | 27.1 | –                           | 0.444        | split    | 85.5        | 7.71e-05 / 0.0398   |
| AMobileNetV3Large_32_dom16 | pass                    | 9.68  | 50.2 | 37.9                        | 37.9         | no split | 50.2        | 0.000708 / 2.31     |
| AMobileNetV3Large_dom16    | pass                    | 77.9  | 72.8 | 277                         | 277          | no split | 72.8        | 0.00314 / 3.5       |
| AMobileNetV3Small_32_dom16 | pass                    | 4.62  | 32.2 | –                           | 1.23         | split    | 81.3        | 0.000539 / 1.24     |
| AMobileNetV3Small_dom16    | pass                    | 28.9  | 56.2 | 105                         | 105          | no split | 56.2        | 0.000846 / 2.24     |
| AMobileNetV4ConvSmall      | pass                    | 58.9  | 52.3 | 229                         | 229          | no split | 52.3        | 0.000265 / 0.0769   |
| AMobileNetV4ConvSmall_32   | pass                    | 6.95  | 37.3 | 25.9                        | 25.9         | no split | 37.3        | 0.00104 / 0.645     |
| ARegNetY400MF              | pass                    | 194   | 81.9 | 762                         | 762          | no split | 81.9        | 3.02e-05 / 0.0608   |
| ARegNetY400MF_32           | pass                    | 14.5  | 44.9 | 60                          | 60           | no split | 44.9        | 0.000142 / 0.042    |
| AResNet18_32               | pass                    | 15    | 59.0 | 51                          | 51           | no split | 59.0        | 0.00024 / 0.169     |
| AResNet18_dom16            | fail: out of GPU memory | –     | –    | –                           | –            | –        | –           | –                   |
| BBCResNet8                 | fail: out of GPU memory | –     | –    | –                           | –            | –        | –           | –                   |
| BCryptoNets                | pass                    | 0.086 | 0.0  | –                           | 0.004        | split    | 1.5         | 3.35e-08 / 0.0496   |
| BDSCNN                     | pass                    | 0.958 | 24.8 | –                           | 0.097        | split    | 28.1        | 8.64e-06 / 0.149    |
| BHonkRes15                 | pass                    | 52.7  | 17.9 | 148                         | 148          | no split | 17.9        | 8.83e-06 / 0.326    |
| BLeNet5                    | pass                    | 0.571 | 19.1 | –                           | 0.043        | split    | 19.6        | 2.93e-05 / 0.13     |
| BMobileNetV1_025           | pass                    | 2.63  | 18.5 | –                           | 0.352        | split    | 34.0        | 1.38e-05 / 0.0594   |
| BResNet32                  | pass                    | 12.1  | 35.3 | 37.7                        | 37.7         | no split | 35.3        | 8.65e-05 / 0.156    |
| BResNet8                   | pass                    | 2.12  | 26.5 | –                           | 0.085        | split    | 36.6        | 9.68e-06 / 0.154    |
| BTestEfficientNet          | pass                    | 1.11  | 23.2 | –                           | 0.304        | split    | 34.7        | 1.71e-05 / 0.0863   |
| BWRN16_1                   | pass                    | 4.85  | 30.0 | –                           | 0.174        | split    | 54.5        | 2.46e-05 / 0.122    |
| CLeNetRelu44K              | pass                    | 0.658 | 18.4 | –                           | 0.044        | split    | 20.8        | 5.66e-05 / 0.104    |
| CLeNetRelu62K              | pass                    | 0.579 | 16.8 | –                           | 0.064        | split    | 22.8        | 0.000166 / 0.136    |
| CLeNetTanh62K              | pass                    | 0.589 | 18.5 | –                           | 0.064        | split    | 22.3        | 0.000256 / 0.0788   |
| CMnistMLP269K              | pass                    | 0.198 | 1.8  | –                           | 0.006        | split    | 2.9         | 7.45e-08 / 0.209    |
| CRepVGGA0                  | fail: out of GPU memory | –     | –    | –                           | –            | –        | –           | –                   |
| CRepVGGA1                  | fail: out of GPU memory | –     | –    | –                           | –            | –        | –           | –                   |
| CResNet18Cifar             | fail: out of GPU memory | –     | –    | –                           | –            | –        | –           | –                   |
| CResNet20                  | pass                    | 7.1   | 35.2 | –                           | 0.252        | split    | 86.5        | 1.77e-05 / 0.233    |

Passing with device encoding: 30 of 38.

<!-- mdformat global-off -->
