# Recorded results

Three recordings of the CARLA agent. Times are simulated, and distances come from the car's own odometry, not ground truth.

| Run | Date (2026) | Time | Distance | Loop closures | Files |
| --- | --- | ---: | ---: | ---: | --- |
| 1. Longest drive, new map | 25 November | 150 s | 497 m | 0 | [video](run-1-150s/video.mp4), [last frame](run-1-150s/final-frame.jpg), [map](run-1-150s/map.db) |
| 2. Short drive, new map | 25 November | 60 s | 215 m | 0 | [video](run-2-60s/video.mp4), [last frame](run-2-60s/final-frame.jpg), [map](run-2-60s/map.db) |
| 3. Drive with a saved map | 16 November | 80 s | 225 m | 32 | [video](run-3-saved-map/video.mp4), [last frame](run-3-saved-map/final-frame.jpg) |

![Last frame of run 1](run-1-150s/final-frame.jpg)

## What each run shows

- **Runs 1 and 2:** lane following, junction turns, traffic-light stops and map building from an empty map.
- **Run 3:** the car starts with a map from an earlier run and recognises places along the same route, which gives the 32 loop closures. It also shows the car finding the road blocked and reversing to a safe point. This run used an earlier version of the code.

## Known issues visible in the videos

- Some signals look to be read as yellow for too long, and the car waits for them.
- The same landmark is often saved more than once.
- Some parked cars are labelled as moving.
- In run 1, the car does not get back to the junction it is heading for.

## Check the numbers

The map files are SQLite databases. This prints their totals using only the Python standard library:

```bash
python results/summarize.py
```

The script measures straight lines between waypoints, so its distances can be slightly lower than the table's.

The videos are compressed copies of the original recordings. A few on-screen labels use older component names.
