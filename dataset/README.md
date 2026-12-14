# Input data

## Example stream

The small [synthetic.csv](synthetic.csv) demonstrates the streaming interface. It has three columns, `timestamp,x,y`. Use consecutive integer batch indices in ascending order and finite coordinates inside the example's public bounds of [0, 10] on both axes. To feed empty batches, call `model.step(timestamp, [])` through the Python API.

```bash
python -m examples.csv_stream --input dataset/synthetic.csv
```

## Synthetic benchmark

The experiment runner generates its own stream of 25,056 events in 144 batches. A periodic bridge connects two persistent regions, and a third region appears temporarily. The runner can execute this benchmark without any external files.

```bash
python -m experiments.run_experiments --synthetic-only --seeds 10
```

## Foursquare check-ins

Obtain the **NYC and Tokyo Check-in Dataset** from [Dingqi Yang's dataset page](https://sites.google.com/site/yangdingqi/home/foursquare-dataset). Follow the provider's terms and extract the original tab-separated files under this directory.

```text
dataset/
  dataset_tsmc2014/
    dataset_TSMC2014_NYC.txt
    dataset_TSMC2014_TKY.txt
```

Keep the original UTC timestamps and column order. The benchmark uses 120 consecutive daily intervals starting at 00:00 UTC on April 4, 2012. It uses latitude as the first coordinate and longitude as the second. The initial intervals can be empty.

| Stream | Latitude | Longitude | Records after filtering |
| --- | --- | --- | ---: |
| NYC | 40.49 to 40.92 | −74.27 to −73.68 | 137,657 |
| TKY | 35.50 to 35.86 | 139.47 to 139.92 | 301,371 |

These are public benchmark settings. Keep the original files local. The repository includes only aggregate results and the small interface example.

Please cite the dataset authors when publishing results derived from these check-ins.

D. Yang, D. Zhang, V. W. Zheng, and Z. Yu, “Modeling User Activity Preference by Leveraging User Spatial Temporal Characteristics in LBSNs,” *IEEE Transactions on Systems, Man, and Cybernetics: Systems*, vol. 45, no. 1, pp. 129–142, 2015.
