# Raising the speed step by step

Issue #55 (faster laps). Status, 2026-12-27: all steps but 11 were driven on the real car. Steps 12 to 15 drive the pink mats
in 13.2-17.2 s a lap, where three laps with `classic_circle.json` took 85, 92 and 98 s on 2026-12-24. Step 11
was only simulated. The settings are in `params/classic_circle_step1.json` to `_step15.json`; `CAR_PARAMS` names `_step14.json`,
the fastest one that touched no line: 16.0 s a lap instead of 16.4 with step 13 on the same mat. Step 15 took 13.9 s. It was
corrected after that drive and not driven again.

This continues [turning by the car's own circle](2026-12-24-lock-by-the-cars-circle-design.md), which explains the locks,
the U-turns and the island's tip.

## Problem

The car drove clean laps, but slowly: 5-7 % of throttle. More throttle alone does not work, for three reasons:

- **One throttle is not one speed.** On the pink mat 7.45 % drove the straights at 15-17 cm/s in the first lap and at 7 in the
  third. Just under 8 % the motor only just turns, and the battery gives less the longer it works. The laps of one drive
  took 62, 73 and 78 s.
- **The driver did not know its speed.** It worked out from its commands how far it had come. Simulated at 15 cm/s it began the
  corners' locks up to 9 cm late and left the road 8 times in six races. Told its true speed, it did not leave it once.
- **The car answers late.** From a picture to half the turn it asks for is 0.25 s. That is 3.8 cm at 15 cm/s, and every
  distance and angle in the driver was found at a lower speed.

## What was measured

| What | Result | Where it is kept |
|---|---|---|
| Speed straight on, 10 % | 22 cm/s | `MAT_SPEED_SHARES` |
| Speed at full lock, 8 % | 4.9 cm/s right, 9.4 left, uneven | `MAT_LOCK_TABLE` |
| Speed at full lock, 10 % | 12.8 cm/s right, 17.1 left | `MAT_LOCK_TABLE` |
| Steering bytes the car does not hear | `0x7B` to `0x86` all turn it as `0x7A` | `STEERING_ANSWER` |
| One step of the throttle byte | 0.84 % of speed, near 8 % that is 5-9 cm/s | `byte_to_speed` |
| A new throttle in the pictures | after 0.2 s, then with a time constant of 0.5 s | `ANSWER_S`, `MOTOR_S` |
| The full-lock circle to the right | 11.3 cm at 3-9 cm/s, 12.6 cm at 15-17 | not in the code |
| The room in the pink mat's second U-turn | 0.9 cm at best | not in the code |

The two `MAT_` tables are in `core/car_specs.py`, the bytes in `core/controls.py`, and the motor's answer in
`driver/speed.py`, each with the drives it comes from.

The steering bytes explain an old fault. A wheel of 54-62 turned the car as 53.5 does, so driven clockwise it lost every
gentle correction to the right, and came out of its turns 1-2.5 cm over the outer line. `wheel_to_byte` now sends the byte that
turns the car as the wheel says.

## The rules

With the defaults of `Params` none of these changes how the car drives; the step files turn them on.

### The measured speed (`speed_hold`, step 4)

`driver/speed.py` and `driver/floor_speed.py`.

- `CarSpeed` measures the speed in each frame. At full lock it is the camera's yaw on the car's own circle. Otherwise it is
  how far the floor came nearer: `FloorSpeed` compares strips of the bird's-eye view with a frame a little way back, and
  uses only what crosses the way (the ends of dashes, a corner's line). In a frame that shows neither, the last speed
  goes on.
- `SpeedHold` learns how much more or less throttle the battery is worth than the average one the speed table stands for, and
  moves the throttle by that much, at most 2.5 % down and 2 % up. One number is shared, and the road and each full lock
  have a small one of their own. Between two throttle bytes the car gets each in turn.
- The driver counts its way by the measured speed. For what is decided now and happens 0.25 s later it uses the speed the car
  will have by then (`soon_cm_s`): while speeding up the car drove 17 cm/s where the measured speed still said 10 to 12.

### Steering from where the car will be (`steer_ahead_s`, step 6)

The wheel is chosen for the place the car reaches when it answers, 0.25 s after the picture, moved there by the commands it
already has. The steering point moves as much farther ahead. Without this a fast car weaves around the line. The angle
at which the turn before a U-turn ends allows for the same delay: at 45 degrees a second the car turns 15 to 20 degrees more
after it is told to stop.

### U-turns and left corners at speed (steps 7 and 8)

| Parameter | Step | Effect |
|---|---|---|
| `uturn_center_cm` | 7 | the U-turn's circle is aimed 2 cm to the car's side of the island's axis. In eight filmed laps the driver took the car to be 1.2 cm farther from the axis than it was, and the car came out 1-3.5 cm over the outer line |
| `uturn_past_deg` | 7 | the turn before a U-turn may go on up to 18 degrees past straight ahead, instead of 12 |
| `pair_keep_frac` | 7 | of two lines too close together to be the road's two sides, the one where the road's side was in the last frame stays |
| `path_rest_s` | 8 | a left lock may begin by the path 0.2 s after the last turn, not 0.6 s. The second left lock used to begin up to 4 cm late |
| `uturn_turn_at_cm_s` | 8 | a U-turn's lock begins earlier for a car faster than 9 cm/s, by the way it drives until it answers |

### Fast to the end of a turn (step 10)

The placed recordings showed where the time went. At the end of every right lock the throttle fell to `corner_speed`, and
the car crept on at 4-6 cm/s: 2.4 s of a lap. The slow end was there so that the turn would end at the right angle. Step 10 stays
fast and allows for the delay instead.

| Parameter | Effect |
|---|---|
| `turn_fast_to_deg`, `uturn_fast_to_deg` | the fast part lasts for the whole turn |
| `corner_end_deg` | a turn is told to end as much earlier as the car still turns until it answers |
| `corner_min_deg` | a turn may end after 45 degrees, even before `corner_min_s` (1 s) |
| `corner_done_first_sure` | the road has to be seen well only in the first of the frames that end a turn, or just before them; the others may show one edge of it. Without this a lock was held for 150 degrees when the inner line left the view too soon |
| `corner_turn_at_cm_s` | a corner's lock begins earlier for a car faster than 12 cm/s |
| `uturn_turn_by_nose` | a U-turn's lock begins earlier when the car's nose points away from the island |
| `uturn_turn_cm`, `uturn_center_cm` | 15.5 cm instead of 14, and 4 cm instead of 2 |
| `wide_margin_cm` | 1.5 cm instead of 1 to the outer line: on the long straight the car drifts toward it |

Step 11 changes the speeds, and has the first three of the corrections below. Step 12 comes to the corners faster still, and slows down more before them (`corner_speed` 9.5
instead of 10.08). Its left turn before a U-turn also ends a little earlier (`uturn_center_cm` 6 instead of 4, `uturn_past_deg`
14 instead of 18): in 112 simulated passes of the pink mat's second U-turn the car was over the line in 16 instead of 32, by the
same laps. The same change did nothing for steps 10 and 11.

Step 13 is faster between the turns only (12.6 % instead of 11.76). In 20 simulated laps that saved 0.4 s a lap, and the car was
over the line as often as with step 12. A faster full lock (12.1 % instead of 11.3) saved 1 s, but the car then came out of the
second U-turn up to 1.6 cm over the line.

### What the drives of steps 10 and 12 asked for

Five drives of 2026-12-25, filmed from above. The faults on the pink mat were found by laying the film on the car's own
recording, the one on the white board (`uturn_tip_seen_cm`) from the recording alone. Each fix is a parameter that only the later
files turn on: steps 1 to 10 give the same commands as before.

| Parameter | Steps | What happened | What it does |
|---|---|---|---|
| `corner_exit_hold_s` 1 s, `wide_margin_cm` 2.5 cm | 11-15 | after a corner the car kept to the outer side for 2 s. At 22 cm/s that is the whole long straight: 1.2-1.3 cm over the line in two of three passes (step 10) | half as long, and 1 cm farther from the line |
| `uturn_margin_cm` 1.5 cm | 11-15 | the wider margin also kept the car nearer to the island before the first U-turn, and it touched the line on the way out | before a U-turn the old margin |
| `uturn_tip_seen_cm` 2 cm | 11-15 | on the first white board something looked like an island's tip as a right corner began, for 1 cm of driving. The car took the corner for a U-turn, turned 190 degrees and left the road | a tip counts once it was in view for 2 cm. True islands were for 4.3 cm at least at these speeds (277 right locks of two days) |
| `uturn_wait_deg` 85 degrees | 12-15 | the turn before the second U-turn ended after 70 and 74 degrees, before the driver knew where the island is: 1.1-1.5 cm over the line | once the island was seen in the turn, the end waits for its place, 85 degrees at most |
| `path_lock_again` | 12-15 | the second of the two left locks before that U-turn began 0.37 s late, because the path was believed 0.2 cm too late: 2.8 cm over the line after the U-turn | a line across that shows the same corner confirms the path: three frames are enough, however late |
| `path_open_cm` -3 cm | 12-15 | the wheels had not come back from the first left corner when the second one's lock began: a tight circle, 5 cm too far in, and the car left the road before the second U-turn | in the first part of a left turn the path shows where the lock will end. When five readings say that it is more than 1.5 cm too far in, the newest one among them, the wheels go straight once, for as far as is missing |

`path_open_cm` was tried in the simulator with the second left lock begun too early on purpose. Without it the car came 1.0-1.6 cm
over the line before the second U-turn, and once left the road. With it, it came over the line after that U-turn in half of the
passes, by 1.2 cm at most. On the pink mat where it is needed the real car has driven six laps with it, on 2026-12-26, and stayed on
the road.

### Step 14: an even speed

The film of `20261225_134705` (step 13) shows the car at 3 to 35 cm/s within one lap, while the driver asked for 20 to 28 cm/s
on the road, and for 14 (right) or 19 (left) at full lock. Step 14 has the speeds and the turns of step 13, and three new rules:

| Parameter | What happened | What it does |
|---|---|---|
| `corner_slow_ends` | a line across limits the speed for 2 s after it was last seen. A turn is over sooner, so after both right corners of a lap the car went on at the corner's speed for 1.0-1.5 s, on a free road | a corner that was turned no longer counts |
| `speed_hold_gain` 0.1 | the throttle made up for the battery only, and learned that over seconds. The same 8.4 % drove the long straight at 17 cm/s and nearly stopped the car between the two left corners (3 to 9 cm/s in every filmed lap) | 0.1 % more throttle for each cm/s that the car will be too slow, up to 1.5 %, and as much less when it is too fast, up to 2 %. On the road only: at full lock the right circle grows with the speed, and the U-turns have no room for that |
| `path_again_frames` 4 | in the first lap four frames in a row showed where the second left lock begins, the fifth one was wrong, and then the path was out of sight for 0.4 s. The lock began 4 cm late, and the car came out of the U-turn after it 5 cm over the line | right after another left turn four frames that agree are enough instead of five, and one after them may be wrong or missing (also after the three frames of `path_lock_again`) |

The push needs a speed that is measured well. On the road of `20261225_134705` the driver's own number was within 2.4 cm/s (rms)
of the speed that the film shows, and 0.2 cm/s too low on average. Worked out for that drive, the push never went the wrong way.

Played through the recordings of the seven drives of steps 10 to 13, step 14 takes the same 159 turns as step 13. In two laps of
`20261225_134705` the second left lock begins 0.5 and 0.9 s earlier; six other locks move by one or two frames. On the road it
asks for 0.8 to 1.7 % more throttle on average.

In the simulator (below) step 14 is 0.6 to 1.2 s a lap faster than step 13. It crosses the line of the first pink mat more often,
by 0.7 cm at most. A gain of 0.15 saved only 0.1 s a lap more.

### A bulge in the mat (`speed_hold_climb`, steps 12 to 15)

On 2026-12-26 (`20261226_205202`, step 13) the pink mat had a bulge in its second U-turn, about 1 cm high: the camera's view
tilts by 5 degrees there. In each of the four laps the car crept over it at 3 to 5 cm/s, for 2 to 3.5 s, where 14 cm/s were asked
for. The bulge takes 4 to 5 % of throttle. `SpeedHold` took it for the battery. It gave 1 % more throttle in those seconds, and
then drove 31 instead of 26 cm/s on the straights.

A battery does not lose 4 % within a second. In each frame `SpeedHold` now compares the throttle that the measured speed is worth
with the throttle it sent, less what it knows of the battery:

- When more than 2.5 % are missing, and the car has not even half of the speed it should show by now, it climbs. It gets the
  missing throttle at once, 4 % at most, and less the nearer it comes to the speed asked for.
- The battery learns nothing meanwhile, and forgets what it learned on the first centimeters.
- The rule ends when the ground takes less than 1.5 %, and with the lock (or the road) on which it began. What lasts longer than
  3 s is no bulge: the extra throttle ends, and the battery learns as before. It also ends when the camera has not seen the speed
  for 0.3 s (0.22 s at most in 510 s of driving), because nobody knows then when the bulge is over.

Worked out for six recorded drives of steps 10 to 13, the rule acts in the four passes over the bulge, in four of the slow
passes between the pink mat's two left corners (0 to 6 cm/s), and three times elsewhere, for 0.1 to 0.5 s on slow places of the
road. In the simulator with such a bulge the first pass through that U-turn takes 3.7 to 4.3 s instead of 5.2 to 6.1. On the
straights the throttle is then 0 to 1.2 % above the one asked for, instead of 1.4 to 1.9. Without a bulge every simulated race of
steps 13 to 15 is the same with the rule and without it.

One hour later the real car drove over the same bulge with the rule (`20261226_215040`, step 14). It was below half of its speed for
0.8 to 1.0 s a lap there instead of 1.9 to 3.5, and the full lock of that U-turn took 3.0 to 3.5 s instead of 3.9 to 5.3. What
`SpeedHold` knew of the battery stayed the same over the bulge.

### Step 15: fast out of the turns

With step 14 the simulated car comes out of its right corners at 16 cm/s and out of its U-turns at 13, onto a road that it
drives at 23 to 30. The motor hears a new throttle after 0.24 s and then follows slowly. So step 15 gives it the road's
throttle before the turn is over, and half a second after a lock the car is 2 cm/s faster. On the straights it gets 14.12 %
instead of 12.6 (by the dashes alone still 12.6). All else is as in step 14.

| Parameter | Value | What it does |
|---|---|---|
| `turn_leave_speed` | 14.12 % | the throttle in the last part of a full lock, instead of `turn_fast_speed` (11.3 %) |
| `turn_leave_deg` | 45 degrees | the last part of a corner begins here |
| `uturn_leave_deg` | 105 degrees | the last part of a U-turn begins here |

A faster car turns on a wider circle to the right (11.3 cm at 3-9 cm/s, 12.6 at 15-17). That is why a whole lock at 12.1 % was
rejected (step 13, above). In the last part of a turn it costs little, because the car already points along the new road: over the last
30 degrees, 1 cm more of radius moves it 0.13 cm to the side.

Played through the recordings of the seven drives of steps 10 to 13, step 15 takes the same 159 turns as step 14; three of them
begin one frame earlier or later. Then both were raced on the first pink mat with the second simulated car (see Results), whose
circle grows with the speed: 62 s from standing, with a full and with a tired battery. The other rows make one thing worse at a
time. Laps are the way driven, divided by the length of the lap.

| `real_mat` | Step 14 | Step 15 |
|---|---|---|
| as it is | 15.3 s, over the line 13 times in 48 laps, 1.2 cm at most | 14.5 s, 11 in 51, 1.5 cm |
| up to 17 % more speed at full lock above 11.8 % of throttle, where it was never measured | 15.3 s, 5 in 24, 1.2 cm | 14.3 s, 10 in 26, 1.1 cm |
| a car that nearly stands with the wheels partly to the left, as on the films | 15.4 s, 9 in 24, 0.8 cm | 14.5 s, 6 in 25, 0.8 cm |
| the camera's angle 2 degrees off, one way | 15.4 s, 14 in 24, 1.8 cm | 14.4 s, 8 in 26, 1.1 cm |
| ... the other way | 15.4 s, 9 in 24, 0.8 cm | 14.7 s, 11 in 25, 1.4 cm |
| a video that stops 12 times a minute | 15.6 s, 8 in 23, 2.9 cm | 14.9 s, 12 in 25, 3.1 cm |
| every U-turn taken for a plain corner (one of the 61 recorded ones was), so fast from 45 degrees on | 15.2 s, 8 in 24, 1.4 cm | 14.4 s, 16 in 26, 1.5 cm |

Step 15 is 0.7 to 1 s a lap faster in every row. Without the last row each step was over the line 58 times, step 14 in 167 laps
and step 15 in 179: they touch the line about equally often. On `real_mat2` and `real_board` it takes 10.9 and 14.1 s a lap. In 199
laps there, as it is and with the faster lock, the camera's angle off and the video gaps, a wheel was over the line 8 times, all on
`real_mat2`, by 0.8 cm at most.

More speed did not help on `real_mat`: with 15 % on the straights and in the last part of a turn a lap took 14.7 s, and the car came
up to 2.6 cm over the line; with 16 % in the last part of a turn only, 14.5 s and 1.6 cm. On `real_board` they saved 0.4 and 0.6 s.

### The drive of step 15, and its two corrections

On 2026-12-27 (`20261227_001657`) step 15 took 13.2, 13.3, 14.2, 14.6 and 14.3 s on the first pink mat and never left the road. In the lap
of 13.2 s a wheel was 1.6 cm over the line between the two left corners and 1.8 cm over the outer line after the second U-turn. In the
others it touched a line at most. Both had a cause that is not the speed itself:

- **The first U-turn ended 0.12 s too late**, 17 degrees past the road instead of 3 to 11 before it. When only one edge of the road is in view, a
  U-turn ends on it from 150 degrees on. That limit is from cars that turned at 25-45 degrees a second, where 5 to 15 were still to come after the
  decision. This one turned at 130, where it is 40. With `uturn_done_one_edge_then_deg` (180) such a turn may also end once the
  car *will have turned* that far when its wheels answer.
- **The second left lock began 0.17 and 0.10 s late** in two of the six laps. The driver follows from frame to frame where such a lock would end, and
  begins it when enough frames agree. It moved that place by the car's way alone. But for 0.2 s after the first lock the car still turns, 3 degrees a
  frame, and each takes the place 0.8 cm back. So the frames seemed to disagree and were begun anew. With `path_again_by_yaw` the place moves with the
  camera's yaw too: over 146 frames of seven drives it is then 0.0 cm a frame off on average instead of 0.5.

Of 69 locks in ten recordings the first rule changes one other, by 40 ms. Raced again with the second simulated car:

| | Step 15 as driven | With both rules |
|---|---|---|
| `real_mat`, 54 laps | 14.6 s, over the line 6 times, 1.4 cm at most | 14.6 s, 9 times, 0.8 cm |
| ... a fifth of the pictures missing, 36 laps | over the line 6 times | 7 times |
| ... a mat with slopes, 24 laps | over the line 22 times, 2.8 cm at most | 21 times, 3.7 cm (one race) |
| `real_mat2`, 24 laps | | 11.3 s, never over the line |
| `real_board`, 18 laps | | 14.3 s, never over the line |

Where the car comes out of the second U-turn it now varies less (0.43 cm instead of 0.52). One thing got worse: in the first lap of
`20261225_134705`, where the car only crept between the two left corners (9 cm/s), the second lock begins 0.5 s later again than with step 14.

### After the last drives

Five corrections to the rules of steps 12 and 13 were made after the drives of 2026-12-25. They were tested on the recordings and in
the simulator, and were in the files of both drives of 2026-12-26:

- A line across that still rests from the last corner no longer keeps the path from beginning the second left lock.
- Such a line confirms the path only if it showed its own side since that corner. Before, the side could be a leftover.
- A left lock is opened on five readings of the path, not three. In 59 recorded left locks three readings opened it six times,
  three of them for a misread first frame.
- A turn whose end waited for the island (`uturn_wait_deg`) goes straight on when the road is lost, not on with the lock.
- A line across the road farther than 25 cm no longer keeps a right lock from ending on one edge (`corner_done_clear_cm`, steps 11
  to 15). In the simulator, with the camera turned by 1.2° and more from where the driver took it to look, the car saw one edge
  and the next bend's line 30-38 cm ahead. Its lock went on to 150 degrees, off the first white board.

They change little: played through the driver, the recording of `20261225_132601` gives the same commands as before, in
`20261225_134705` one lock opens 0.1 s later, and in `20261225_132323` (step 12) one lock begins a frame earlier. The last one
changes none of the 658 locks in 70 recordings of 2026-12-22 to 25.

### An S-bend on a board never seen

The rules above were made on the boards of the drives. To see what the files do elsewhere, the measured car (`real_car_params`)
raced for 60 s on each of 48 made-up boards: `board:1` to `board:8` and `random:1` to `random:8`, as they are, driven the other
way round, and mirrored.

On `board:1`, `3` and `5` a left bend of 50 to 70 degrees goes straight into a right one, and the left lock did not end. One edge
of the road was in view. It may end a lock only after 60 degrees, and only if it lies nearly straight ahead; by then it lay 30 to
50 degrees to the other side. So the lock went on to its cap of 150 degrees, off the road.

With `corner_other_way_deg` (25 degrees, steps 13 to 15) a lock that has turned 40 degrees also ends when three frames in a row show
the road going at least 25 degrees to the other side, with the steering point at least 2 cm there. The rule is off in a U-turn, before
a U-turn whose place is known, and while a line across the road goes on to the lock's own side.

| 48 boards, 60 s on each | Off the road by 3 cm or more | Laps |
|---|---|---|
| step 9 | 75 times | 150 |
| step 13 without the rule | 88 | 188 |
| step 13 | 65 | 199 |
| step 15 without the rule | 84 | 199 |
| step 15 | 79 | 204 |

On 29 of the 48 boards step 13 drives exactly as before. On 13 the rule first acted with the car still on the road: the road did go the
other way there each time, and in the next 3 seconds the car left it less far than without the rule, or not at all. Of the 65 times
that are left, 31 are in a U-turn or just after it, and 22 on `random:3`, whose road is 16 to 20 cm wide.

On the boards of the drives the rule does nothing. It changes none of the 253 locks in the 14 recordings of 2026-12-25, and 84 races of
42 s on `real_mat`, `real_mat2` and `real_board`, with most of the disturbances of the table above, are the same frame by
frame. Of the 503 locks recorded before that day it changes nine: in five the car was moved by hand, stood before a bottle or came back
from beside the mat, two end 3 and 10 degrees sooner on a white board, and two follow from one of these. It was on in the drives of 2026-12-26 and
changed none of their commands.

### One angle of the camera for every drive

Key `C` used to measure the camera's angle before each drive, from one look at a straight road. To check it, 21 drives of
2026-12-24/25 were laid on the traced boards along their whole way (`sim/place.py`): the tilt that the lines need to fit the map
gives the horizon's row, and the way the car moves on a straight gives the yaw.

| | Over whole drives | What `C` gave | `C` was off by |
|---|---|---|---|
| Horizon | row 192.2 ± 0.7 | 193.6 ± 1.8 | 2.0 rows (rms), 4.5 at most |
| Yaw | -0.7 ± 0.8° | +0.4 ± 1.2° | 1.7° (rms), 3.9° at most |

What `C` gave had nothing to do with where the camera looked (correlation 0.1): a car put down 2 degrees askew looks like a camera
turned by 2 degrees. The yaw of the first and of the second half of one drive differ by 1.2° (rms), more than two drives do,
so the camera itself stayed as it was. Six drives of 2026-12-22/23 gave row 194.0 and -0.1°.

So the car's window now drives with one mount for every drive (`CAR_MOUNT` in `driver/camera.py`). Only with `--measure-camera`, for a
camera mounted anew, `C` measures the mount as before. Then no horizon is the usual one, so a road that narrows ahead is not noticed.

This matters at speed. The second simulated car (below) drove with the errors `C` had made in 17 of those drives, and with what is
left of them with the one mount, 17 races of 40 s each (42 to 45 laps, 53 on `real_mat2`), before `corner_done_clear_cm` (on the first
pink mat that changes nothing):

| Step | Board | With `C` | With one mount |
|---|---|---|---|
| 13 | `real_mat` | 16.2 s, over the line 26 times, 2.8 cm at most | 15.7 s, 10 times, 1.3 cm |
| 13 | `real_board` | 15.2 s, off the road 9 times | 14.9 s, once |
| 13 | `real_mat2` | 12.7 s, never over the line | 12.7 s, never |
| 14 | `real_mat` | 15.8 s, 20 times, 2.5 cm | 15.2 s, 9 times, 1.2 cm |

With `corner_done_clear_cm` steps 13 and 14 no longer left `real_board`, with either. Step 13 also kept to the road on all three
boards with the camera turned by up to 4° to one side or the other. So a camera that was touched lightly does no harm.

### Changes without a switch

These act with every file:

- The steering bytes the car does not hear are skipped (`STEERING_SKIP_DEAD` in `core/controls.py`, on).
- The speed table for the mat has its measured values above 7 %.
- With `path_wait`, no left lock begins by a path that lies beside the road when only one edge of the road is in view. In a
  simulated race on `real_board` such a path led the car off the board.

## Laps and battery in the car's window

**Laps** (`sim/place.py`, `sim/laps.py`). The boards the car drives on are traced, so the lines in a picture fit on the map in one
place only. `Placer` finds that place and follows it from frame to frame. On five filmed drives it was 0-0.3 cm off across the
road, and 0.8-0.9 cm in all, from the place the phone saw from above. `LapCounter` counts a lap when the car has come once around
from where it began. On a board it does not know, it counts 360 degrees of turning.

It runs in a process of its own (`LapWatch`) with a lower priority. A picture takes about 5 ms, and up to 170 where the whole
board is searched; in a thread of the window that could hold the driver back. The window never waits for it.

Each board has its own best time. A stopped car that is found more than 30 cm from where it stood was carried by hand:
its count goes on from the new place, and the way in between is no part of a lap.

**Battery.** The icon shows the shared number of `SpeedHold`, as a mean of about 10 s. Worked out for 12 recorded drives of
2026-12-24 and 25, it fell from 3 bars to 0 before the car was charged, and then from 4 (+0.6 to +0.9 %) to 1 (-0.9 %). It is
not a voltage, and the limits between its bars (`BATTERY_BARS` in `sim/broadcast.py`) were chosen from the same drives.

## Results

On the real car, pink mat:

| Step | Laps | |
|---|---|---|
| 1-3 | 71 s or less | clean |
| 4 | 39.1, 41.6 s | |
| 5 | 38.9, 43.4 s | then off the road at the second U-turn: not to be used |
| 6 | 24-26 s | up to 2.5 cm over the line |
| 7 | 22.5, 24.3 s | |
| 8 | 24.2, 24.3, 23.5 s | judged good by eye |
| 9 | 20.9, 20.9, 22.3, 21.4 s | at most 1 cm over the line, out of the second U-turn |
| 10 | 17.0, 17.1, 18.7 s | up to 1.3 cm over the line on the long straight |
| 12 | 14.0, 15.9, 15.4 s | up to 1.5 cm over the line at the second U-turn |
| 12 | 13.7, 15.0, 16.2 s | with `uturn_wait_deg`: two clean laps, then 2.8 cm over the line after the second U-turn |
| 12 | 14.9, 14.3 s | with `path_lock_again`, `uturn_margin_cm` and `uturn_tip_seen_cm`: two clean laps, then off the road before the second U-turn |
| 13 | 16.1, 16.6, 16.4 s | with `path_open_cm`, on another pink mat of the same kind that the driver had never seen: no line crossed on the film. In the first lap, before the film began, 5 cm over the outer line after the second U-turn: the path along the road was out of sight for 0.4 s, and the second left lock began 4 cm late |
| 13 | 17.2, 16.7, 15.4 s | 2026-12-26, over a bulge in the second U-turn (above): up to 0.8 cm over the line where the bulge begins, no line crossed elsewhere. `speed_hold_climb` came after this drive |
| 14 | 15.6, 16.2, 16.2 s | 2026-12-26, over the same bulge, which costs about 1 s a lap: four laps, no line touched on the film. The least room was 0.1 cm, between the two left corners |
| 15 | 13.2, 13.3, 14.2, 14.6, 14.3 s | 2026-12-27, before its two corrections (above): in the first of these laps up to 1.8 cm over the line, in the others a touch at most. The film ends in the third lap; the last two are judged by the car's own place on the board (about 1 cm exact) |

Step 9 on the first white board: 19.8, 18.9, 18.7 and 18.5 s, no line crossed. Step 12: 14.6, 15.2, 16.7 and 17.9 s, no line
crossed, then off the road at a right corner (above). Step 13: 17.5, 16.6, 17.6, 16.0 and 16.8 s, no line crossed. The two
drives of step 9 are `20261225_013334` and `20261225_013529`, the one of step 10 `20261225_120503`, those of step 12
`20261225_121916`, `20261225_123822`, `20261225_132323` and, on the white board, `20261225_130138`, and those of step 13
`20261225_134705`, `20261226_205202` and, on the white board, `20261225_132601`. The drive of step 14 is `20261226_215040`, the one of step 15 `20261227_001657`.

In the simulator, best lap and how often a wheel was over the line (three races of 60 s on each board, 9 to 16 laps):

| Step | `real_mat` | `real_mat2` | `real_board` |
|---|---|---|---|
| 10 | 18.6 s, 7 times, 1.5 cm at most | 14.9 s, never | 18.7 s, never |
| 12 | 16.7 s, 2 times, 0.6 cm | 13.5 s, never | 16.4 s, never |
| 13 | 16.6 s, once, 0.1 cm | 13.2 s, never | 16.0 s, never |
| 14 | 15.5 s, 4 times, 0.7 cm | 12.0 s, never | 15.2 s, never |
| 15 | 14.2 s, 6 times, 0.9 cm | 10.8 s, never | 14.1 s, never |

These are predictions, not results of the real car. The simulated car was changed for them (`real_car_params` in
`sim/params.py`). It had the 15 pictures a second of the drives of 2026-12-22/23 and a slower motor, and with those step 13
left `real_board`, where the real car drove five laps of it without touching a line. Now it has what the drives of
2026-12-24/25 show: 24 pictures a second, wheels that answer 0.16 s after a picture, and a motor that hears a new throttle
after 0.24 s and follows with a time constant of 0.45 s (0.3 s when it slows down).

A second simulated car, not in the repository, also has the right circle that grows with the speed and the slow places of the
mat. With it, 48 whole laps of each step on two pink mats took 15.6 s (step 13) and 15.0 s (step 14) on average. A wheel was over
the line in 7 and in 8 of them, by 0.8 and 1.4 cm at most.

The car's video stops for a moment now and then: in 38 recordings of 2026-12-24/25 the next picture came after more than 0.1 s,
up to 24 times a minute, and after 0.24 s at most. With 12 such gaps a minute, of 0.12 to 0.24 s, a lap of steps 13 to 15 took at
most 0.4 s longer than without them. On `real_mat` a wheel was then over the line 10 times in 23 laps with step 13 (7 times without
gaps), 8 in 23 with step 14 and 12 in 25 with step 15, by 1.4, 2.9 and 3.1 cm at most. Most of these places are at the second
U-turn and just before it. The car always came back to the road by itself.

## What is open

- **The second left lock is late when the path goes out of sight just before it** (first lap of `20261225_134705`). Step 14 begins
  that lock in time, with 0.3 cm to spare. Had the path gone a frame sooner, it would be as late as with step 13, and with step 15 it
  is (`path_again_by_yaw`). Going on from
  memory for 3 to 11 frames would have changed none of the 23 recorded corners, so the rule is no wider.
- **The second U-turn of the pink mat** leaves 0.9 cm of room at best, so a touch of the line by a few millimeters there is
  chance. Slowing down only there cost 2-5 s a lap and gained nothing.
- **A false tip in a flat corner.** `uturn_wait_deg` holds the lock up to 85 degrees once a tip was seen, also when it was gone again a
  frame later, because true tips flicker. In a corner of 45 to 75 degrees a false one would turn the car up to 40 degrees too far. That
  is worked out from made-up readings; no drive and no race has shown it.
- **The delay.** The newest drives show the wheel answering 0.16 s after a frame, while the driver assumes 0.25. A
  `steer_ahead_s` of 0.16 was no better in the simulator, so it stays.
- **The speed after a slope.** To begin a lock in time the driver foresees its speed for the next 0.25 s. What the car is faster than
  its throttle explains is taken to last. On 2026-12-26 a slope made it fast at the end of the first U-turn, and the first left
  lock began up to 2.4 cm too early. On the films of seven drives (139 locks) this way was foreseen with an error of 1.1 cm (rms),
  and with 0.7 cm when only half of that difference counts. It is not used: in the simulator the second U-turn was then
  over the line in 24 of 72 passes (steps 14 and 15) instead of 11.
- **The full-lock circle grows with speed**, and the driver uses one circle for all speeds.
- **The simulated car** still turns on the same right circle at every speed, and its mat has no slopes and no slow places. The
  real car nearly stops between the two left corners (3 to 9 cm/s), the simulated one slows down to 8 to 17.
- **U-turns to the left.** The car's full-lock circle is wider to the left (15.5 cm) than to the right (11). In the recordings of
  2026-12-24/25 101 of 103 U-turns went to the right. Driven the other way round, the first pink mat has them to the left: in the
  simulator all 32 ended 3 cm or more over the line, with steps 9, 13, 15 and with the slow `classic_circle.json`. On the made-up
  boards 26 of 116 left U-turns did (step 13, without `random:3`), and 2 of 66 right ones. `real_mat2` and `real_board` have no left
  U-turn the other way round, and no file left the road there by 3 cm, in 52 laps.
- **The second white board** (`real_board2`) was not part of the speed work. In the simulator the fast files leave the road there.
