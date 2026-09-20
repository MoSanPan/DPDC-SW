# Datasets

The included synthetic.csv is a hand-written interface example, not a paper
benchmark. Real GeoLife and Foursquare-NYC records are not redistributed here.
Obtain real data from their original providers and follow their access and
redistribution terms.

## CSV format

Use the header timestamp,x,y. Each row is one point; timestamp is an integer
batch index. Rows must be ordered by timestamp. Coordinates must be finite and
within the public spatial bounds configured for the method.

Rows sharing a timestamp form one arrival batch. For this CSV example, use
consecutive batch indices: missing timestamps are rejected rather than silently
changing the window semantics. To represent empty batches, use the Python API
and call model.step(timestamp, []).

## Preparation

For real data, choose a coordinate system and transform coordinates consistently.
Choose batch duration, spatial bounds, grid size, and clustering parameters
before processing private evaluation data. Do not infer public bounds from the
private input in this example.

The CSV example uses public bounds [0, 10] on both axes. Its parameter settings
are for demonstrating input/output only and are not the paper's benchmark settings.

Run from the repository root after installation:

```bash
python -m examples.csv_stream --input dataset/synthetic.csv
```

Each output line contains one serialized public release in JSON format.
