# Summary of results

**The car drives by itself, laps the mats in 13 to 18 seconds, and gets three to four full laps into a minute.** The minimum was one lap in a
minute. It uses only its own camera and has no map of the track.

## Lap times on the real car

| Date | Settings | Board | Laps | Over the line |
|---|---|---|---|---|
| 2026-12-24 | `classic_circle` | first pink mat | 85, 92, 98 s | |
| 2026-12-25 | step 4 | first pink mat | 39.1, 41.6 s | |
| | step 9 | first pink mat | 20.9, 20.9, 22.3, 21.4 s | 1 cm at most |
| | step 9 | first white board | 19.8, 18.9, 18.7, 18.5 s | never |
| | step 10 | first pink mat | 17.0, 17.1, 18.7 s | 1.3 cm at most |
| | step 12 | first pink mat | 13.7-16.2 s, eight laps | 2.8 cm at most; then off the road (fixed since) |
| | step 12 | first white board | 14.6, 15.2, 16.7, 17.9 s | never; then off the road (fixed since) |
| | step 13 | first white board | 17.5, 16.6, 17.6, 16.0, 16.8 s | never |
| | step 13 | a pink mat it had never seen | 16.1, 16.6, 16.4 s | once, 5 cm, in the first lap |
| 2026-12-26 | step 13 | first pink mat, now with a bulge in the second U-turn | 17.2, 16.7, 15.4 s | 0.8 cm at most |
| | step 14 (the default) | the same mat, an hour later | 15.6, 16.2, 16.2 s | never |
| 2026-12-27 | step 15 | the same mat | 13.2, 13.3, 14.2, 14.6, 14.3 s | 1.8 cm in the first of these laps, else at most a touch |

The laps were timed from the recordings, and the distances to the line were measured on films from above.

## What made it faster

1. **Turning by the car's own circle.** The car cannot follow a tight corner, only turn on its full-lock circle. The driver works
   out where that circle has to begin (2026-12-24).
2. **Knowing the speed.** The same throttle gives anything from 7 to 17 cm/s, depending on the battery. The driver measures the speed from its
   own pictures and holds it (2026-12-25).
3. **Allowing for the delay.** A quarter of a second passes from a picture to the turn it asks for. The driver steers for the place where
   the car will be by then.
4. **Not slowing down for nothing.** At the end of each turn the car used to crawl. That alone cost 2.4 s of a lap.
5. **More throttle where the ground asks for it.** A bulge of about 1 cm in the mat nearly stopped the car in the middle of a U-turn. The driver now
   sees that it became slower than its throttle explains, and helps at that place only (2026-12-26).

## What limits it now

- **The U-turns.** The car's circle just fits: the second U-turn of the first pink mat leaves 0.9 cm of room at best. More speed makes
  the circle wider.
- **The delay.** At 28 cm/s the car drives 7 cm before a decision reaches its wheels.
- **The low camera.** It sees about 14 cm to each side, so in a U-turn the road after the turn is out of view.

## The simulator against the car

| Settings | Board | Simulator, best lap | Car, best lap |
|---|---|---|---|
| step 10 | `real_mat` | 18.6 s | 17.0 s |
| step 12 | `real_mat` | 16.7 s | 13.7 s |
| step 12 | `real_board` | 16.4 s | 14.6 s |
| step 13 | `real_mat` | 16.6 s | 15.4 s |
| step 13 | `real_board` | 16.0 s | 16.0 s |
| step 14 | `real_mat` | 15.5 s | 15.6 s |
| step 15 | `real_mat` | 14.2 s | 13.2 s |

The simulator orders the versions correctly, but the car's laps spread more: slopes, slow places of the mat and the battery are missing in it.

## On boards it has never seen

The simulated car raced for a minute on each of 48 made-up boards. "Off the road" means 3 cm or more outside its edge line.

| Settings | Off the road | Laps |
|---|---|---|
| step 9 | 75 times | 150 |
| step 13 | 65 times | 199 |
| step 15 | 79 times | 204 |

The faults are not spread evenly. Step 13 never left the road on 32 of these boards. Of its 65 faults 22 are on one road that is 16 to
20 cm wide (the real ones are 9 to 13), and 31 in a U-turn or just after it.

## Tests

2105 tests, none fails. How they are built: [testing strategy](testing-strategy.md).

## What is open

- On the second white board (`real_board2`) the fast settings leave the road in the simulator. The slow ones (`classic_circle`)
  lap it in about 87 s, with a wheel over the line in places.
- Step 15 (fast out of the turns) was corrected after its drive: two of its turns began or ended a tenth of a second late. The corrected file was
  only simulated so far.
- A bulge in the mat still costs about 1 s a lap.
