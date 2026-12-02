# Published results

These CSVs reproduce the values printed in the paper and supplement.
Experiment commands write new runs into separate directories under `outputs/`.

| File | Source |
| --- | --- |
| [localization.csv](paper/localization.csv) | Table 3, dataset-level localization |
| [localization_per_flight.csv](paper/localization_per_flight.csv) | Table S1, per-flight causal OrthoSLAM with and without a DSM |
| [reconstruction.csv](paper/reconstruction.csv) | Table 4, height reconstruction |
| [sensors.csv](paper/sensors.csv) | Table 5, sensor inputs |
| [map_quality.csv](paper/map_quality.csv) | Table 6, MultiFly orthophoto date and resolution |
| [initialization.csv](paper/initialization.csv) | Table 7, initialization |
| [map_constraints.csv](paper/map_constraints.csv) | Table S2, map constraints |

In the sensor and map-constraint tables, `absolute` rows give the reference
scores. `change` rows give the reported changes in percentage points for
success rate and R@5 and in meters for XY.
