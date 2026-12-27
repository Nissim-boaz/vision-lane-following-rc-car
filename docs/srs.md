# Software requirements

What the system has to do, how well, and how each requirement is checked. The design is in
[superpowers/specs/](superpowers/specs/), the user's manual in the [user guide](user-guide.md).

## 1. Purpose and scope

A computer watches the live video of a small FPV RC car (WLtoys 6401, 1:64) and drives it around a track that is
drawn on a mat or a board. The goal is as many laps as possible in one minute without leaving the lane.

In scope: the driver, a simulator that runs the same driver, the window that connects it to the real car, recording, and the
tools that measure and tune. Out of scope: racing in reverse, avoiding obstacles, other cars on the track, and a map of
the track (the driver has to manage a track it has never seen).

**Users:** the operator, who starts and stops the car and watches it; the developer, who changes the driver and checks it.

## 2. Terms

| Term | Meaning |
|---|---|
| Frame | one picture of the car's camera |
| Lane center | the line in the middle of the road, between its two edge lines |
| `wheel` | steering, 0-100: 0 full left, 50 straight, 100 full right |
| `speed` | -30 to 100 % of the calibrated top speed, 0 = stopped |
| Auto / Manual | the driver steers / the operator steers |
| Exit | a corner of the car is outside the road's line |
| Lap | once around the track from where the car began to drive |

## 3. Functional requirements

| ID | Requirement | Checked by |
|---|---|---|
| F1 | Read the car's video (RTSP over its WiFi) and always work on the newest frame; older ones are dropped | `tests/test_stream.py`, `tests/test_car_link.py` |
| F2 | Find the lane center in every frame from the edge lines and the dashes, and say how sure it is: both edges, dashes, one edge, lost | `tests/test_lane*.py`, `tests/simple/` |
| F3 | Give one `wheel` and one `speed` for every frame | `tests/test_controller.py`, `tests/test_driver.py` |
| F4 | Send the command to the car over UDP, about 20 times a second | `tests/test_packet.py`, `tests/test_car_link.py` |
| F5 | Turn 90 degree corners and U-turns that are as tight as the car's own turning circle | `tests/test_corner.py`, `tests/test_uturn.py`, `tests/test_turn_plan.py` |
| F6 | After the road was lost: back up along the way it came, search, and stop when nothing is found | `tests/test_recovery.py`, `tests/sim/test_pushes.py` |
| F7 | Hold the speed that is asked for, whatever the battery gives (step files 4 and later) | `tests/test_speed.py`, `tests/test_floor_speed.py` |
| F8 | Start in Manual at speed 0. One key switches between Auto and Manual, one key stops the car at once | `tests/sim/test_car_session.py` |
| F9 | Show the video with the lane center in yellow and `Wheel: 55%  Speed: 60%` | `tests/test_overlay.py` |
| F10 | Record a drive: the original video, the video with the overlay, and a CSV with one row per frame (`time, frame, wheel, speed, center_offset`). The videos play as fast as the car drove | `tests/test_recording.py`, `tests/test_mp4.py`, `tests/sim/test_car_session.py` |
| F11 | Count the laps and their times on the real car | `tests/sim/test_laps.py` |
| F12 | Run the same driver on a recorded video, without the car | `tests/test_drive_cli.py` |
| F13 | Run the same driver on a simulated car and track, with laps, exits and best lap, in a window and without one | `tests/sim/` |
| F14 | Search the driver's parameters automatically, and compare sets of them on tracks the search did not see | `tests/sim/test_search.py`, `tests/sim/test_benchmark.py` |
| F15 | One opening screen leads to the real car (LIVE) and to the simulated tracks (TRACKS) | `tests/sim/test_title.py`, `tests/sim/test_simulate_cli.py` |
| F16 | Make a track of the simulator from a photo of a real board, taken from above | `tests/sim/test_photo_track.py`, `tests/sim/test_photo_import.py`, `tests/sim/test_photo_view.py` |
| F17 | A page for a phone's browser with the program's screens: the title, the tracks, and the drive with its live picture, Auto and Manual, driving by hand and STOP. In the simulator and on the real car. A car that the phone drives by hand stops when the phone goes silent | `tests/sim/test_phone.py` |

## 4. Safety requirements

The car stops by itself when

| ID | | Checked by |
|---|---|---|
| S1 | the newest frame is older than 0.5 s. After more than 2 s without video it waits in Manual | `tests/sim/test_car_session.py` |
| S2 | the window has sent no command for 0.3 s (a frozen program) | `tests/test_car_link.py` |
| S3 | the window is closed, the program ends or crashes, or Ctrl+C is pressed | `tests/test_car_link.py`, and by hand with the wheels in the air ([user guide](user-guide.md#before-the-first-drive)) |

## 5. Quality requirements

| ID | Requirement | Measured |
|---|---|---|
| Q1 | One full lap in under a minute, staying in the lane | four laps of the hard pink mat in a row at 15.6-16.2 s (2026-12-26, the settings in use), and five of the white board at 16.0-17.6 s (2026-12-25, the step before), no line crossed |
| Q2 | As many laps as possible in a minute | the four laps of the hard pink mat took 63.8 s. The easier pink mat takes 10.8-12.0 s a lap, so five laps in a minute (2026-12-27) |
| Q3 | The command leaves within one frame (40 ms) of the frame's arrival | 22 ms, 90 % within 30 ms (laptop plugged in) |
| Q4 | The driver keeps up with the camera's frame rate (up to 25 a second) | about 20 ms of work per frame |
| Q5 | The same driver code and the same settings file in the simulator and on the car | `CAR_PARAMS`, read by both |
| Q6 | The same recording gives the same commands, and the same seed the same race | replays compared frame by frame |
| Q7 | Easy to install and start: one `pip install -r requirements.txt`, one command | Windows 11, Python 3.13. Driving the real car fast also takes GStreamer or FFmpeg ([user guide](user-guide.md#the-real-car)) |

## 6. Interfaces

- **Car:** video by RTSP (1280x720), commands by UDP. The packet's format is in the [user guide](user-guide.md#how-the-computer-talks-to-the-car).
- **Files:** MP4 and CSV for recordings, JSON for the driver's parameters and for tracks, JPG or PNG for a photo of a board (its track keeps a PNG).
- **Operator:** a window with the live picture and the keyboard. The keys are listed in the [user guide](user-guide.md#the-simulator).
- **Phone:** a web page over HTTP on the local network, port 8000, at an address with a code that is new each time ([user guide](user-guide.md#on-the-phone)).

## 7. Assumptions and limits

- The track is a road with two dark edge lines on a flat, light surface, 9 to 22 cm wide, with or without a dashed center line.
- The camera stays as it is mounted. For a camera that was mounted anew, its angle has to be measured once (`--measure-camera`).
- The car turns on a circle of about 11 cm to the right and 15.5 cm to the left. A bend that is tighter than that cannot be driven
  without touching a line.
- The settings in use were made on three boards, with dark lines on a light surface. In the simulator they leave the road of a fourth
  one (`real_board2`), and of a dark mat with white lines. On the fourth board the real car drove three laps with the slow settings
  (`params/classic_circle.json`) before it left the road ([what is open](results.md#what-is-open)).
