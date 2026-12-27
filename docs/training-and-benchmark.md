# Training and benchmark

How the driver gets its settings, and how two versions of it are compared.

## Training

The driver has almost 200 settings: how far ahead to look, how strongly to steer, how fast to drive in each kind of turn, and so on.
There are two ways to find good values for them.

### 1. A search in the simulator

```bash
python tune.py --workers 4                # hours; writes params/tuned.json and a report
python tune.py --workers 4 --resume       # go on after an interruption
```

`tune.py` searches the ranges in `params/search_space.json`. It first tries random candidates, then small changes around the best
ones. Each candidate races on 16 made-up tracks, with the camera a little off on purpose, so a candidate that only suits
one track or a perfect camera does not win. The score is the number of laps in a minute, less 0.25 for every time the car
leaves the road.

The full search tried 200 candidates (2026-12-09, about 3 hours with 4 workers). It was made before the penalty: a race ended when the
car first left the road. The mean went up from 2.73 to 4.46 laps ([report](../params/tuned_report.md)). On tracks that the search had not
seen the result drove 6.2 laps instead of 4.1 on random ones, and 4.7 instead of 3.2 on the white board. On the dark mat it finished a
lap in 8 races of 10, and the old settings in 9 ([table](../params/tuned_benchmark.md)).

### 2. Small steps on the real car

A search is only as good as the simulated car, and in a tight turn a centimeter decides. The result of the search was found before the
real car was measured: on the pink mat, simulated with the measured car, it leaves the road after 1.6 seconds. So the real car does not
drive with it. Its settings were found step by step:

1. **Measure** the car on recordings and on films from above: turning circles, speed, delays. The numbers go into
   `core/car_specs.py`, and the simulator uses them.
2. **Raise one thing**, for example the speed at the start of a turn, in a new settings file.
3. **Check** it in the simulator, and on the recordings of earlier drives.
4. **Drive** it, and film the drive. The next step comes only after clean laps.

Fourteen such steps brought a lap of the pink mat from 85-98 seconds (2026-12-24) to 15.6-16.2 (2026-12-26). They are the files
`params/classic_circle_step1.json` to `_step14.json`, and each one is explained [here](superpowers/specs/2026-12-25-speed-steps-design.md).

## Benchmark in the simulator

```bash
python benchmark.py --params params/classic_circle.json params/classic_circle_step9.json params/classic_circle_step14.json \
                    --groups real_mat narrow board random white_board dark_mat --per-group 8 --seconds 60
```

Races on tracks that the search never saw. When the car leaves the road it is put back and the race goes on, as a person would do with
the real car. An exit is counted as soon as one corner of the car is over the line.

Laps in a minute, and exits per lap (2026-12-27, eight races in each group):

| Settings | The real pink mat | Boards with a narrow road | Other boards |
|---|---|---|---|
| defaults, from before the car was measured | 0.6 laps, 15.4 exits | 1.7 laps, 4.0 exits | 1.8 laps, 4.3 exits |
| `classic_circle.json` | 0.7 laps, 0.2 exits | 0.9 laps, 1.0 exits | 0.8 laps, 0.2 exits |
| `classic_circle_step9.json` | 2.7 laps, 0.9 exits | 3.4 laps, 0.7 exits | 2.8 laps, 0.6 exits |
| **`classic_circle_step14.json`, in use** | **3.8 laps, 0.3 exits** | **5.0 laps, 0.6 exits** | **4.3 laps, 0.3 exits** |

The same on tracks that are larger and have a wider road:

| Settings | Made-up tracks | A white board | A dark mat, 9.5 m a lap |
|---|---|---|---|
| defaults, from before the car was measured | 2.9 laps, 1.4 exits | 3.0 laps, 1.2 exits | 1.5 laps, 1.0 exits |
| `classic_circle.json` | 0.7 laps, 0.0 exits | 0.6 laps, 0.0 exits | 0.2 laps, 1.2 exits |
| `classic_circle_step9.json` | 2.6 laps, 0.4 exits | 2.2 laps, 0.3 exits | 0.7 laps, 2.3 exits |
| **`classic_circle_step14.json`, in use** | **3.3 laps, 0.5 exits** | **3.0 laps, 0.3 exits** | **1.0 laps, 1.4 exits** |

The settings in use are made for dark lines on a light board, like all the boards that the real car drives on. The dark mat has white
lines and a road of 32 cm, and it is the one place where the defaults do better.

Two more programs look for weak spots: `python -m sim.pushes` pushes the car aside in the middle of a race, and
`python -m sim.floors` repeats the races on every kind of floor.

## Benchmark on real videos

```bash
python benchmark.py --params params/classic_circle_step14.json --videos <folder>
```

Every `.mp4` in the folder runs through the driver. The car in a video has already driven, so the steering cannot be scored. What can be
compared is how surely the driver sees the road. These four videos show other cars, driven by hand (share of the frames, 2026-12-27):

| Video | Frames | Road lost: defaults | Road lost: in use | What the settings in use follow |
|---|---|---|---|---|
| `2026110811243200.mp4`, dark mat | 893 | 8 % | 0 % | one edge line in 93 %, the dashes or both edges in 7 % |
| `2026110811251900.mp4`, dark mat | 712 | 7 % | 0 % | one edge line in 89 %, the dashes or both edges in 11 % |
| `2026110811270800.mp4`, dark mat | 736 | 4 % | 0 % | one edge line in 92 %, the dashes or both edges in 8 % |
| `4.mp4`, white board | 818 | 0 % | 0 % | one edge line in 47 %, the dashes or both edges in 53 % |

The numbers say how sure the driver is, not whether it is right. For that, `python drive.py --video <file>` draws the lane center, the wheel
and the speed on the video, to be looked at. The videos themselves are not in the repository.

A recording of this car shows more, because its commands are known too. `tools/replay_stats.py` runs the driver on it again, and says in
how many frames two versions of the driver give another command ([how it is used](testing-strategy.md#4-replays)).
