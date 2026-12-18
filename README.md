# Torso orientation estimation

Information regarding the orientation of players on the pitch is not available in tracking data, and attempting to determine it based on movement can lead to significant errors. Yet, knowing player orientation is crucial for tasks such as estimating a player's field of view or identifying potential passing lanes. This project aims to estimate players' orientation directly from tracking data, without need for additional body pose information. To this end, a Graph Neural Network model was trained that yields a smaller error than the baseline model.

## Dataset

Research has been conducted using [SkillCorner open dataset](https://github.com/SkillCorner/opendata).

## Results

Model outputs normalized, 2D orientation vectors, one per each player. Mean Absolute Angular Error has been reduced when compared to movement vector baseline.

![error](artifacts/evaluation/comparison-by_speed.png)

Model estimates torso orientation more accurately than baseline, especially at lower speeds, e.g. during walking backwards.

![demo](artifacts/animations/1996435-walking-backwards-comparison.gif)

Left panel shows model predictions, right movement vector baseline

## Setup

1. Fetch dependencies with `uv sync`.
2. Fetch data (SkillCorner [open dataset](https://github.com/SkillCorner/opendata) and [body pose data](https://huggingface.co/datasets/SkillCorner/opendata-bodypose)) with `uv run setup`. Desired structure is following:
```
data/raw
├── aggregates
│   ├── aus1league_obraggregates_20242025.csv
│   ├── aus1league_passingaggregates_20242025.csv
│   └── aus1league_physicalaggregates_20242025.csv
├── bodypose
│   ├── 1925299.jsonl.zip
│   ├── 1996435.jsonl.zip
│   ├── MANIFEST.json
│   ├── README.md
│   └── sample_1925299_phase406.jsonl.gz
├── matches
│   ├── 1874553
│   │   ├── 1874553_dynamic_events.csv
│   │   ├── 1874553_match.json
│   │   ├── 1874553_phases_of_play.csv
│   │   └── 1874553_tracking_extrapolated.jsonl
│   ├── 1886347
│   │   ├── 1886347_dynamic_events.csv
│   │   ├── 1886347_match.json
│   │   ├── 1886347_phases_of_play.csv
│   │   └── 1886347_tracking_extrapolated.jsonl
│   ├── 1899585
│   │   ├── 1899585_dynamic_events.csv
│   │   ├── 1899585_match.json
│   │   ├── 1899585_phases_of_play.csv
│   │   └── 1899585_tracking_extrapolated.jsonl
│   ├── 1925299
│   │   ├── 1925299_dynamic_events.csv
│   │   ├── 1925299_match.json
│   │   ├── 1925299_phases_of_play.csv
│   │   └── 1925299_tracking_extrapolated.jsonl
│   ├── 1927964
│   │   ├── 1927964_dynamic_events.csv
│   │   ├── 1927964_match.json
│   │   ├── 1927964_phases_of_play.csv
│   │   └── 1927964_tracking_extrapolated.jsonl
│   ├── 1953632
│   │   ├── 1953632_dynamic_events.csv
│   │   ├── 1953632_match.json
│   │   ├── 1953632_phases_of_play.csv
│   │   └── 1953632_tracking_extrapolated.jsonl
│   ├── 1959846
│   │   ├── 1959846_dynamic_events.csv
│   │   ├── 1959846_match.json
│   │   ├── 1959846_phases_of_play.csv
│   │   └── 1959846_tracking_extrapolated.jsonl
│   ├── 1986691
│   │   ├── 1986691_dynamic_events.csv
│   │   ├── 1986691_match.json
│   │   ├── 1986691_phases_of_play.csv
│   │   └── 1986691_tracking_extrapolated.jsonl
│   ├── 1996435
│   │   ├── 1996435_dynamic_events.csv
│   │   ├── 1996435_match.json
│   │   ├── 1996435_phases_of_play.csv
│   │   └── 1996435_tracking_extrapolated.jsonl
│   ├── 1996436
│   │   ├── 1996436_dynamic_events.csv
│   │   ├── 1996436_match.json
│   │   ├── 1996436_phases_of_play.csv
│   │   └── 1996436_tracking_extrapolated.jsonl
│   ├── 2006229
│   │   ├── 2006229_dynamic_events.csv
│   │   ├── 2006229_match.json
│   │   ├── 2006229_phases_of_play.csv
│   │   └── 2006229_tracking_extrapolated.jsonl
│   ├── 2006363
│   │   ├── 2006363_dynamic_events.csv
│   │   ├── 2006363_match.json
│   │   ├── 2006363_phases_of_play.csv
│   │   └── 2006363_tracking_extrapolated.jsonl
│   ├── 2007448
│   │   ├── 2007448_dynamic_events.csv
│   │   ├── 2007448_match.json
│   │   ├── 2007448_phases_of_play.csv
│   │   └── 2007448_tracking_extrapolated.jsonl
│   ├── 2007721
│   │   ├── 2007721_dynamic_events.csv
│   │   ├── 2007721_match.json
│   │   ├── 2007721_phases_of_play.csv
│   │   └── 2007721_tracking_extrapolated.jsonl
│   ├── 2010085
│   │   ├── 2010085_dynamic_events.csv
│   │   ├── 2010085_match.json
│   │   ├── 2010085_phases_of_play.csv
│   │   └── 2010085_tracking_extrapolated.jsonl
│   ├── 2011166
│   │   ├── 2011166_dynamic_events.csv
│   │   ├── 2011166_match.json
│   │   ├── 2011166_phases_of_play.csv
│   │   └── 2011166_tracking_extrapolated.jsonl
│   ├── 2013725
│   │   ├── 2013725_dynamic_events.csv
│   │   ├── 2013725_match.json
│   │   ├── 2013725_phases_of_play.csv
│   │   └── 2013725_tracking_extrapolated.jsonl
│   ├── 2015213
│   │   ├── 2015213_dynamic_events.csv
│   │   ├── 2015213_match.json
│   │   ├── 2015213_phases_of_play.csv
│   │   └── 2015213_tracking_extrapolated.jsonl
│   ├── 2016236
│   │   ├── 2016236_dynamic_events.csv
│   │   ├── 2016236_match.json
│   │   ├── 2016236_phases_of_play.csv
│   │   └── 2016236_tracking_extrapolated.jsonl
│   └── 2017461
│       ├── 2017461_dynamic_events.csv
│       ├── 2017461_match.json
│       ├── 2017461_phases_of_play.csv
│       └── 2017461_tracking_extrapolated.jsonl
└── matches.json
```
> **Important:** Make sure body pose data is present in `bodypose` directory.

3. Train model (optional, since all checkpoints are included in `runs` directory).
4. Follow notebooks in `notebooks` directory.
