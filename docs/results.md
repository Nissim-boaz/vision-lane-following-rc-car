# Summary of results

**The car drives by itself. On the hard pink mat it drove four laps in a row in 63.8 seconds without crossing a line
([film](https://drive.google.com/file/d/1rDTf67cNGVDBvmIA9KaOXbvBd09cHFPU/view?usp=sharing)), and on the easier one it gets five laps
into a minute.** The minimum was one. It uses only its own camera and has no map of the track.

## Lap times on the real car

The speed was raised in small steps, each with a settings file of its own. Step 14 is the one in use.

| Date | Settings | Track | Laps | Over the line |
|---|---|---|---|---|
| 2026-12-24 | `classic_circle` | pink mat | 85, 92, 98 s | |
| 2026-12-25 | step 4 | pink mat | 39.1, 41.6 s | |
| | step 9 | pink mat | 20.9, 20.9, 22.3, 21.4 s | 1 cm at most |
| | step 9 | white board | 19.8, 18.9, 18.7, 18.5 s | never |
| | step 10 | pink mat | 17.0, 17.1, 18.7 s | 1.3 cm at most |
| | step 12 | pink mat | 13.7-16.2 s, eight laps | 2.8 cm at most; then off the road (fixed since) |
| | step 12 | white board | 14.6, 15.2, 16.7, 17.9 s | never; then off the road (fixed since) |
| | step 13 | white board | 17.5, 16.6, 17.6, 16.0, 16.8 s | never |
| | step 13 | a pink mat it had never seen | 16.1, 16.6, 16.4 s | once, 5 cm, in the first lap |
| 2026-12-26 | step 13 | pink mat, now with a bulge in the second U-turn | 17.2, 16.7, 15.4 s | 0.8 cm at most |
| | **step 14** | the same mat | **15.8, 15.6, 16.2, 16.2 s** | **never** |
| 2026-12-27 | step 14 | the same mat, glued flat to the floor | 16.0, 15.1, 14.9, 15.0 s | 3 cm at most, at the second U-turn |
| | step 14 | another mat of the same shape | 14.8-15.7 s, five laps | never off the road |
| | step 14 | the easier pink mat, without U-turns | 10.8-12.0 s, seven laps | never off the road |
| | step 14 | pink mat, in a dark corridor | none | off the road at the first U-turn |
| | step 14 | pink mat, with a weak battery | 17.7, 15.9, 16.3, 17.3, 18.4 s | 2.5 cm at most, in four of five laps |

The laps were timed from the recordings. The distances to the line were measured on films from above, or, for the first drive of
2026-12-27, by the car's own camera, which is less exact.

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

- **The U-turns.** The car's circle just fits: the second U-turn of the pink mat leaves 0.9 cm of room at best. More speed makes
  the circle wider.
- **The delay.** At 28 cm/s the car drives 7 cm before a decision reaches its wheels.
- **The low camera.** It sees about 14 cm to each side, so in a U-turn the road after the turn is out of view.
- **The light.** In little light the camera's pictures smear while the car turns, and the lines get lost in them.

## The simulator against the car

| Settings | Track | Simulator, best lap | Car, best lap |
|---|---|---|---|
| step 10 | `real_mat` | 18.6 s | 17.0 s |
| step 12 | `real_mat` | 16.7 s | 13.7 s |
| step 12 | `real_board` | 16.4 s | 14.6 s |
| step 13 | `real_mat` | 16.6 s | 15.4 s |
| step 13 | `real_board` | 16.0 s | 16.0 s |
| step 14 | `real_mat` | 15.5 s | 14.9 s |
| step 14 | `real_mat2` | 12.0 s | 10.8 s |

The simulator's best laps are up to 3 s slower than the car's. It shows a large step forward, but not which of two neighboring steps is
faster on the car: there the laps with one and the same file differ by up to 2.5 s (step 12), because slopes, slow places of the mat and
the battery are missing in the simulator.

## On boards it has never seen

The simulated car raced for a minute on each of 48 made-up boards. "Off the road" means 3 cm or more outside its edge line.

| Settings | Off the road | Laps |
|---|---|---|
| step 9 | 75 times | 150 |
| step 13 | 65 times | 199 |

The faults are not spread evenly. Step 13 never left the road on 32 of these boards. Of its 65 faults 22 are on one road that is 16 to
20 cm wide (the real ones are 9 to 13), and 31 in a U-turn or just after it.

## Tests

2092 tests, none fails. How they are built: [testing strategy](testing-strategy.md).

## What is open

- No settings drive the second white board (`real_board2`) reliably. In the simulator the fast ones leave its road, and so do the slow
  ones (`classic_circle`). With those the real car drove three laps in a row there, 77-86 s each, and left the road in the
  fourth (2026-12-24).
- The settings in use are for dark lines on a light board. On the simulated dark mat (`dark_mat`: white lines, a road of 32 cm) they
  leave the road in the first lap. The real car has never driven such a mat.
- In little light the car can lose the road in a U-turn. It needs a room that is lit normally.
- A bulge in the mat still costs about 1 s a lap.
