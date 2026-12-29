# The Amazing Race

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue.svg)](requirements.txt)
[![CI](https://github.com/Nissim-boaz/vision-lane-following-rc-car/actions/workflows/ci.yml/badge.svg)](https://github.com/Nissim-boaz/vision-lane-following-rc-car/actions/workflows/ci.yml)

**A small RC car that drives itself around a track. All it has is the camera on its roof.**

A computer watches the car's live video, finds the middle of the lane, and steers. Nobody touches the controls.

<p align="center">
  <img src="docs/images/demo.gif" alt="The real car drives a lap by itself, filmed from above, beside what its camera sees; then another board; then the simulator" width="720">
</p>

<p align="center">
  ▶ <a href="https://drive.google.com/file/d/1rDTf67cNGVDBvmIA9KaOXbvBd09cHFPU/view?usp=sharing"><b>Watch four laps in a row</b></a>:
  the car from above, beside what its camera sees at that moment
</p>

[The problem](#the-problem) ·
[Results](#results) ·
[Quick start](#quick-start) ·
[The simulator](#the-simulator) ·
[The real car](#the-real-car) ·
[On the phone](#on-the-phone) ·
[How it works](#how-it-works) ·
[Testing](#training-benchmark-and-tests) ·
[Documents](#documents)

## The problem

A toy car has to drive laps on a hand-drawn road by itself, from its own video and in real time.

- **In:** the live video of a 1:64 car, from a WiFi camera 3 cm above the floor.
- **Out:** a steering value and a speed for every frame, sent to the car.
- **Goal:** as many laps as possible in one minute, without leaving the lane. The minimum is one.

What makes it hard: the camera is so low that it sees only about 14 cm to each side. A quarter of a second passes from a picture to the
turn it asks for. And the tightest turns are hardly wider than the car's own turning circle.

### Scope

- a driver that turns each camera frame into a steering value and a speed
- a simulator, as close as possible to the real car and its video, that runs the same driver
- a window that connects the driver to the real car, shows what it sees, and records the drive
- a web page that shows all of it on a phone and controls it from there
- tools that tune the driver, compare versions of it, and measure the real car

**Out of scope:** racing in reverse (the car backs up only to find a lost road), obstacles, other cars on the track, and a map of
the track. The driver has to manage a track it has never seen.

## Results

On the real car, with the settings that the program uses:

| Track | Laps in a row | Time per lap |
|---|---|---|
| Pink mat with two U-turns | 4, no line crossed ([film](https://drive.google.com/file/d/1rDTf67cNGVDBvmIA9KaOXbvBd09cHFPU/view?usp=sharing)) | 15.6-16.2 s, so almost four laps in a minute |
| Pink mat without U-turns | 7, never off the road | 10.8-12.0 s, so five laps in a minute |

On 2026-12-24 a lap of the first mat still took 85 to 98 seconds. What made the car faster, more drives, and what limits it now:
[results](docs/results.md).

## Quick start

You need Python 3 (tested with 3.13). The simulator needs no car.

1. Download the project: the green **Code** button above, then **Download ZIP**, and unzip it. Or
   `git clone https://github.com/Nissim-boaz/vision-lane-following-rc-car.git`.
2. **On Windows, double-click `start.bat`.** The first time it installs what the program needs, which takes a few minutes. After that it
   opens right away, with a code to scan for [the phone](#on-the-phone). If Windows warns about a file from the internet, choose *More info* and *Run anyway*.

On macOS and Linux, or without `start.bat`, open a terminal in the project's folder:

```bash
python3 -m venv .venv            # macOS and Linux only, and the next line too
source .venv/bin/activate        # again in each new terminal
pip install -r requirements.txt
python simulate.py
```

It was tested on Windows 11. It is written to run on macOS and Linux too, but was not tried there yet.

On the opening screen **TRACKS** races in the simulator, and **LIVE** drives the real car. The same keys work in both:

| Key | What it does |
|---|---|
| `M` | the computer drives, or you do |
| `W` `A` `S` `D` | drive by hand |
| `SPACE` | stop at once |
| `V` | start or stop recording |
| `ESC` | menu, with all the keys |

More ways to run it:

```bash
# straight to a race on the mat of the film
python simulate.py --track real_mat

# draw the lane center, the wheel and the speed on a recorded video
python drive.py --video my_drive.mp4 --params params/classic_circle_step14.json

# the real car, and record everything
python simulate.py --car --record

# with a page for the phone
python simulate.py --phone
```

## The simulator

<p align="center">
  <img src="docs/images/broadcast.png" alt="The race window: the simulated camera's picture with the lane that the driver found, the laps, the speed, the wheel and a map" width="720">
</p>

The yellow line is the lane center that the driver found, and the red point is what it steers toward. The simulated car has the
measured turning circles, motor and delays of the real one, and the same code drives both, with the same settings.

The simulated camera looks through the measured lens of the real one. Above, what the real car saw at three places; below, what
the simulated car sees there:

<p align="center">
  <img src="docs/images/sim_vs_real.jpg" alt="Three pictures of the real camera, and what the simulated camera sees from the same places" width="720">
</p>

There are tracks traced from the real boards, tracks made up at random, and **your own**: photograph a board from above, and the
program [makes a track of the picture](docs/user-guide.md#your-own-track).

## The real car

A WLtoys 6401 with a WiFi camera.

1. Once: install [GStreamer](https://gstreamer.freedesktop.org/), or at least FFmpeg. Without them the picture comes too late to drive fast.
2. Connect the computer to the car's WiFi, and to its charger.
3. Put the car on the road, so that the U-turns go to the right. That is its tighter side.
4. Run `python simulate.py --car --record`. The car stands still until you press `M`.

The window shows the live picture with the lane center, the wheel and the speed, the laps with their times, and how full the
car's battery seems to be.

**It stops by itself** when the video stops, when the window freezes or is closed, and when the program ends. `SPACE` stops it at
any time. Before the very first drive, follow [this short check](docs/user-guide.md#before-the-first-drive) with the wheels in the air.

**Every recorded drive** is saved in `output/`: the original video, the video with the overlay, and a CSV with
`time, frame, wheel, speed, center_offset` for each frame.

## On the phone

<p align="center">
  <img src="docs/images/phone.png" alt="The page on a phone held sideways: the title with LIVE and TRACKS, and a drive on the whole screen" width="820">
</p>

Run `python simulate.py --phone` and scan the code on the title screen. There is nothing to install: it is a web page that the program
serves itself. It opens with the same start lights, and everything can be done from it: choose LIVE or a track, watch the drive on the
whole screen, switch between Auto and Manual, steer with two thumbs, and stop. The phone has to be on the same network as the computer; the
simulator needs no car.
The car's WiFi takes one device only, so with the real car the phone joins the computer's own hotspot ([more](docs/user-guide.md#on-the-phone)).

## How it works

```
camera frame ──► view from above ──► lines and dashes ──► path along the road ──► wheel, speed ──► car
```

1. **View from above.** The measured lens and camera angle turn each frame into a map of the floor, in centimeters.
2. **Lane.** In it the driver finds the edge lines and the dashes, the center line between them, and the turns ahead.
3. **Steering.** On a bend it steers toward a point on the center line. A tight corner or a U-turn takes the car's full lock, so
   there the driver works out where the lock has to begin, and ends it by the angle the car has turned.
4. **Speed.** The driver measures how fast the car really goes, and moves the throttle to hold the speed it wants.
5. **Lost road.** The car backs up along the way it came, looks for the road, and stops when it finds none.

`wheel` goes from 0 (full left) over 50 (straight) to 100 (full right), and `speed` is a percentage of the top speed. A frame's
command leaves about 22 ms after the frame came in.

| Where | What is there |
|---|---|
| `simulate.py`, `drive.py` | the window (simulator and real car), and the driver on a recorded video |
| `driver/` | the driver: a frame in, wheel and speed out |
| `sim/` | the simulator, the window and the phone's page |
| `core/` | the controls, the car's measurements, and the connection to the car |
| `tune.py`, `benchmark.py`, `params/` | the parameter search, the comparison, and the settings files |
| `tests/`, `tools/` | the tests, and helpers for measuring the real car |

## Training, benchmark and tests

```bash
# search the driver's parameters in the simulator (takes hours)
python tune.py

# compare settings on tracks that the search never saw, or with --videos on recorded videos
python benchmark.py --params params/classic_circle_step14.json

# the tests (without -m also the full races)
python -m pytest -m "not slow"
```

A new version is raced in the simulator, replayed on recordings of the real car, and only then driven. The drives are filmed
from above, so the distance to the line is measured and not guessed.

## Documents

| Document | What is in it |
|---|---|
| [User guide](docs/user-guide.md) | all the keys, the tracks, your own track, the real car |
| [Software requirements (SRS)](docs/srs.md) | what the system has to do, and how each requirement is checked |
| [Review of simulators](docs/technical-review-simulators.md) | which ones there are, and why the project has its own |
| [Training and benchmark](docs/training-and-benchmark.md) | how the driver is tuned, and how versions are compared |
| [Testing strategy](docs/testing-strategy.md) | five levels, from a unit test to a filmed drive |
| [Results](docs/results.md) | the drives, what made the car faster, and what is open |
| [Design documents](docs/superpowers/specs/) | one for each part, with the measurements behind it |

## Origin

The project started as a university software-engineering project and was then extended: a phone interface, tuning tools,
and drives on the real car.

## Authors

Nissim Boaz and Bnaya Amitay, joint work.

## License

Apache 2.0, see [LICENSE](LICENSE).
