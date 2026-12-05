# EDA summary — seaships

Images: 7,000 · boxes: 9,221 · classes: 6 · resolution: 1920px long side

## Target size  √(w·h)

Quantiles at native resolution (px): p1 = 49, p5 = 76, p10 = 104, p25 = 166, p50 = 275, p75 = 418

Share of boxes per size bin (tiny < 16² ≤ small < 32² ≤ medium < 96² ≤ large):

| area   | native   | 640px input   | 1280px input   |
|:-------|:---------|:--------------|:---------------|
| tiny   | 0.0%     | 0.9%          | 0.0%           |
| small  | 0.2%     | 7.7%          | 0.9%           |
| medium | 8.5%     | 44.1%         | 17.9%          |
| large  | 91.3%    | 47.3%         | 81.2%          |

## Per class

| cls                |   instances |   median_size |   p10_size |   median_aspect |
|:-------------------|------------:|--------------:|-----------:|----------------:|
| ore carrier        |        2199 |         303.2 |      144.4 |             7.7 |
| fishing boat       |        2190 |         164.2 |       62.2 |             3.8 |
| bulk cargo carrier |        1952 |         333.5 |      141.1 |             5.5 |
| general cargo ship |        1505 |         371.6 |      181.1 |             4.6 |
| container ship     |         901 |         259.8 |      131.2 |             4   |
| passenger ship     |         474 |         228.4 |       92.9 |             3   |

## Position

Box-centre y (fraction of height): p5 = 0.31, median = 0.41, p95 = 0.54

## Scene

Objects per image: {1: 5254, 2: 1361, 3: 303, 4: 74, 5: 8}

Mean luminance: p1 = 87, median = 133, p99 = 147

## Provided split (ImageSets/Main) leakage

Split sizes: {'test': 3500, 'val': 1750, 'train': 1750}

Nearest perceptual-hash distance test → train/val: median = 4 bits; ≤4 bits: 77.2%; ≤8 bits: 93.0%

Random image pairs: median = 28 bits; p5 = 12 bits

## Artifacts

- `reports/figures/eda_seaships/eda_class_counts.png`
- `reports/figures/eda_seaships/eda_target_size.png`
- `reports/figures/eda_seaships/eda_size_by_class.png`
- `reports/figures/eda_seaships/eda_box_centers.png`
- `reports/figures/eda_seaships/eda_box_shape.png`
- `reports/figures/eda_seaships/eda_objects_per_image.png`
- `reports/figures/eda_seaships/eda_brightness.png`
- `reports/figures/eda_seaships/eda_split_leakage.png`
- `reports/samples/eda_seaships_smallest_targets.jpg`
