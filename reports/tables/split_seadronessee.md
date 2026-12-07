# Split report — seadronessee

**Method.** Official train and val are pooled (10,477 labelled images) and re-split 70/15/15 by `source`: every image of one group stays in one split. Groups are assigned by a 5000-trial search + local refinement that balances split sizes and per-class and per-size-bin instance shares (seed 0).

## Sizes

| split   |   images |
|:--------|---------:|
| train   |     7153 |
| val     |     1708 |
| test    |     1616 |

Groups: 39 (largest 1338 images, median 219).

## Leakage

|                               | held-out sources also in train   | held-out images affected   |
|:------------------------------|:---------------------------------|:---------------------------|
| official val vs train         | 34 of 34                         | 100.0%                     |
| this split: val vs train      | 0 of 9                           | 0.0%                       |
| this split: test vs train+val | 0 of 9                           | 0.0%                       |

## Images per drone

| drone   |   train |   val |   test |
|:--------|--------:|------:|-------:|
| m210    |    1722 |   208 |    675 |
| mavic   |    3618 |  1500 |    941 |
| trinity |    1813 |     0 |      0 |

## Class share of instances

| cls                    | train   | val   | test   | all   |
|:-----------------------|:--------|:------|:-------|:------|
| boat                   | 22.1%   | 21.8% | 25.8%  | 22.6% |
| buoy                   | 7.1%    | 7.6%  | 8.4%   | 7.3%  |
| jetski                 | 3.9%    | 3.8%  | 4.3%   | 3.9%  |
| life_saving_appliances | 1.6%    | 2.6%  | 2.1%   | 1.9%  |
| swimmer                | 65.3%   | 64.2% | 59.5%  | 64.3% |

## Size-bin share of instances (native-pixel √area)

| bin_native   | train   | val   | test   | all   |
|:-------------|:--------|:------|:-------|:------|
| tiny         | 5.9%    | 5.8%  | 5.6%   | 5.9%  |
| small        | 31.7%   | 32.2% | 30.7%  | 31.6% |
| medium       | 47.2%   | 42.0% | 46.5%  | 46.2% |
| large        | 15.2%   | 20.0% | 17.1%  | 16.4% |

## Groups (source → split)

| source                      |   images | split   | drone   |
|:----------------------------|---------:|:--------|:--------|
| rgb                         |     1338 | train   | trinity |
| NorthSea_Sat_Z30_DJI003.MP4 |     1268 | train   | m210    |
| NorthSea_Sat_Z30_DJI005.MP4 |      566 | test    | m210    |
| multispectral               |      475 | train   | trinity |
| NorthSea_Fri_DJI_0114.MP4   |      421 | train   | mavic   |
| NorthSea_Sat_DJI_0129.MP4   |      421 | train   | mavic   |
| NorthSea_Fri_DJI_0116.MP4   |      421 | val     | mavic   |
| NorthSea_Fri_DJI_0113.MP4   |      417 | train   | mavic   |
| NorthSea_Sat_DJI_0131.MP4   |      416 | test    | mavic   |
| NorthSea_Fri_DJI_0112.MP4   |      413 | val     | mavic   |
| DJI_0011_d3.mov             |      394 | train   | m210    |
| NorthSea_Thu_DJI_0107.MP4   |      363 | train   | mavic   |
| NorthSea_Sat_DJI_0126.MP4   |      347 | train   | mavic   |
| NorthSea_Fri_DJI_0115.MP4   |      339 | train   | mavic   |
| NorthSea_Sat_DJI_0122.MP4   |      336 | val     | mavic   |
| NorthSea_Thu_DJI_0109.MP4   |      307 | train   | mavic   |
| NorthSea_Fri_DJI_0110.MP4   |      297 | test    | mavic   |
| NorthSea_Thu_DJI_0108.MP4   |      292 | train   | mavic   |
| DJI_0069.MP4                |      243 | val     | mavic   |
| DJI_0063.MP4                |      219 | train   | mavic   |
| NorthSea_Fri_DJI_0117.MP4   |      138 | train   | mavic   |
| DJI_0032.MP4                |      136 | test    | mavic   |
| DJI_0010_d3.mov             |      113 | val     | m210    |
| DJI_0001_d3.mov             |       94 | test    | m210    |
| DJI_0006_d3.mov             |       94 | val     | m210    |
| NorthSea_Thu_DJI_0106.MP4   |       79 | train   | mavic   |
| DJI_0050.MP4                |       67 | train   | mavic   |
| DJI_0062.MP4                |       67 | train   | mavic   |
| DJI_0003.mov                |       60 | train   | m210    |
| DJI_0059.MP4                |       47 | train   | mavic   |
| DJI_0055.MP4                |       47 | train   | mavic   |
| DJI_0039.MP4                |       47 | test    | mavic   |
| DJI_0065.MP4                |       47 | train   | mavic   |
| DJI_0041.MP4                |       47 | val     | mavic   |
| DJI_0038.MP4                |       40 | val     | mavic   |
| DJI_0057.MP4                |       26 | test    | mavic   |
| DJI_0064.MP4                |       19 | test    | mavic   |
| DJI_0001.mov                |       15 | test    | m210    |
| DJI_0003_d3.mov             |        1 | val     | m210    |

