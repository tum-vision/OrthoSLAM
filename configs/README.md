# Benchmark settings

| File | Purpose |
| --- | --- |
| [flights.json](flights.json) | The 36 paper flights, scoring intervals, relative-altitude weights, and causal OrthoSLAM scores from Table S1. Frame ranges include `start` and exclude `end`. |
| [study_flights.json](study_flights.json) | The flights selected for the runtime and DSM/attitude sensitivity studies. The runtime study uses 12 UAVScenes, all 10 MovingDrone, and all 8 MultiFly flights. The sensitivity study uses two UAVScenes and two MovingDrone flights. |
| [orbslam3_camera_offsets.json](orbslam3_camera_offsets.json) | UAVScenes camera-to-IMU corrections in seconds, applied by the ORB-SLAM3 runner to the prepared camera timestamps. |
| [orbslam3_map_priors.json](orbslam3_map_priors.json) | The benchmark tilt cues for UAVScenes and MultiFly, plus the MultiFly starting prior and DOP origin for map alignment. |
| [multifly_alignment.json](multifly_alignment.json) | The fixed transforms that place the MultiFly INS reference in the orthophoto map frame during dataset preparation. |

Study selections are separate from estimator settings, which are in
[pose_estimator.py](../orthoslam/pose_estimator.py).
