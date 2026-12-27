# Testing strategy

A change of the driver can look right on one picture and still put the car off the road three turns later. So a change is
tested on five levels. Each one is slower than the one before, and closer to the real car.

| Level | What runs | What it finds | Time |
|---|---|---|---|
| 1. Unit tests | one function or class on numbers or a small drawn road | wrong logic, wrong units, edge cases | seconds |
| 2. Picture tests | the lane finder and the driver on camera frames that a test draws itself (`tests/synth.py`), and on two real frames | a line taken for another, a side mixed up, a lost road | about a minute |
| 3. Races | the whole driver in the simulator, on traced real boards and on made-up ones that nobody tuned for | faults that only show while driving: a turn begun too late, a lock that does not end | minutes |
| 4. Replays | the driver on recordings of the real car | a change that moves commands where it should not; a rule that never acts, or acts too often | minutes |
| 5. Drives | the real car, filmed from above | everything the simulator does not know | the car and a person |

## 1-3: the automatic suite

```bash
python -m pytest                    # everything, about 5-10 minutes
python -m pytest -m "not slow"      # without the full races
```

- 103 files, about 1400 test functions, 2092 tests with their parameters. None fails.
- Tests draw their own roads, so they need no video files, and the expected answer is known exactly: the lane center, the angle
  of a corner, the distance to a line.
- A test is written before its fix, and must fail without it. For a fault from a real drive the test rebuilds that moment.
- Races use fixed seeds, so a failure can be repeated. They include disturbances: a video delay, a shaking picture, ceiling
  lamps mirrored in the marker, and a car that is pushed aside by hand.
- Six tests are expected to fail (`xfail`), and are told apart from the others: known limits, such as a push of 60 degrees or chevrons painted
  across the road.
- The parts that touch the car are tested against a stand-in for it: lost video, a frozen window and a closed
  program must all end with a stop.
- A track from a photo is tested on phone pictures that the simulator takes of its own boards, tilted, turned and unevenly lit
  (`tests/sim/phone.py`): there the board's corners and its lines are known exactly.

## 4: replays

```bash
# before a change of the driver
python -m tools.replay_stats --video output/car_X_original.mp4 --params params/<file>.json --commands output/car_X.csv --csv before.csv
# after it
python -m tools.replay_stats --video output/car_X_original.mp4 --params params/<file>.json --commands output/car_X.csv --compare before.csv
```

The recorded frames go through the driver, with the commands that the car really had. Two questions:

- **Did anything change that should not?** `--compare` says in how many frames the command is another one. For a settings file that was
  already driven the answer has to be: in none.
- **Does the new rule act where it should?** It is counted over all recordings. One rule of 2026-12-25, for example, had to leave
  all 658 full locks of 70 recordings as they were, and to end the one lock that went wrong in the simulator.

A replay cannot show where the car would have gone with other commands. That is what the races are for.

## 5: drives

- Speed goes up in small steps, each with a settings file of its own. The next step is driven only after clean laps with this one.
- Every drive is recorded, and filmed by a phone from above. `tools/phone_path.py` works out the car's true path on
  the mat from the film, in cm, so "over the line by 1.2 cm at the second U-turn" is a measurement and not an impression.
- A fault is first explained from the recording and then rebuilt in the simulator. Then it is fixed, and the fix goes through levels 1 to 4.
- The first run on the car was with the wheels in the air. The steps are in the [user guide](user-guide.md#before-the-first-drive), for the next car or a changed
  packet.

## When a change is accepted

1. The whole suite passes.
2. Files that were already driven give the same commands as before.
3. Races on the traced boards, several seeds each: not more exits, and not more laps with a wheel over the line.
4. A second person, or a fresh reviewer, has read the change.
5. The car drove it, or the documents say that it did not.

## What the tests do not cover

- The simulated mat is flat. The real one has slopes and bulges: on 2026-12-26 one bulge slowed the car to a crawl in the middle of a turn.
- The simulated right turning circle does not grow with the speed, the real one does (11.3 to 12.6 cm). A second simulated
  car that has both was used for the speed work; it is not in the repository.
- The fast settings leave the road of the second white board (`real_board2`) in the simulator. Its test runs with the slow ones.
- One race depends a lot on chance. Results are compared over several seeds, never by one race.
