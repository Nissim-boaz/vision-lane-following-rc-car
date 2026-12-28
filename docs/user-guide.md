# User guide

- [The simulator](#the-simulator)
- [Your own track](#your-own-track)
- [A recorded video](#a-recorded-video)
- [The real car](#the-real-car)
- [On the phone](#on-the-phone)
- [Settings files](#settings-files)

Install once, with Python 3 (tested with 3.13): `pip install -r requirements.txt`.

## The simulator

`python simulate.py` opens the title screen. Choose with the arrow keys or the mouse, and open with `Enter` or a click.

<p align="center">
  <img src="images/title_screen.png" alt="The title screen" width="420">
  <img src="images/track_screen.png" alt="The track screen" width="420">
</p>

**TRACKS** shows a card for each track: the four boards the real car drives on, some made-up ones, and your own. `New` on the
card `Random` draws another track, and `Save...` keeps it. Click a card and press `Race >`. `Main menu` goes back to the
title screen, and `ESC` to the race that waits, if there is one.

In a race the simulated camera fills the window, with the lane center in yellow. Above it are the laps, the best lap and how
often the car left the road. Leaving it costs 0.25 laps. The driver has 5 seconds to come back, then the car is put back on
the center line.

| Key | |
|---|---|
| `M` | the computer drives (Auto), or you do (Manual) |
| `W` / `S` | by hand: faster / slower while held, below 0 backward |
| `A` / `D` | by hand: left / right while held |
| `SPACE` | stop at once: Manual, speed 0, wheel straight |
| `V` | start or stop recording |
| `R` | restart the race |
| `T` | back to the track screen |
| `P` | pause |
| `I` | show what the driver sees from above |
| `B` | push the car: turn it by 40 to 120 degrees |
| `ESC` | menu, with this list |

A track can also be named on the command line:

```bash
python simulate.py --track real_mat          # also real_mat2, real_board, real_board2, dark_mat, white_board, oval, wide_oval
python simulate.py --track random:7          # a made-up track. The same number is always the same track
python simulate.py --track "My board"        # a saved one, by its name
python -m sim.run --track board:2001         # one race without a window, prints laps, best lap and exits
```

`board:N` is a 70 x 100 cm board with tight turns, `narrow:N` one with a narrower road, `random:N` a larger sheet, and `long:N` a
long winding track. `@` puts a track on another floor, for example `narrow:3@light_wood`.

## Your own track

**From a photo.** Photograph the whole board from as straight above as you can, and choose the picture (JPG or PNG) on the card
`From a photo`.

<p align="center">
  <img src="images/photo_track.png" alt="The photo screen: the corners of the board, and the road that was found" width="560">
</p>

1. The program finds the board's four corners and the road. If a corner is off, drag it onto the board's corner.
2. Choose how large the board is.
3. The arrows show the way the car will drive. `Turn around` changes it.
4. Type a name, and press `Add track`.

The road needs two closed lines, or a color of its own.

**From a file.** Saved tracks are in `tracks/`, one JSON file each. To share one, send the file (and the `.png` with the same
name, if there is one). The other person opens it with the card `+`. A track can be written by hand too, from points measured
along the middle of the road:

```json
{
 "name": "My first track",
 "style": "white_paper",
 "floor": "tiles",
 "sheet_cm": [70, 100],
 "width_cm": 14,
 "line_cm": 1.0,
 "center_line": true,
 "control_points": [[35, 12], [50, 14], [58, 30], [58, 70], [50, 86], [35, 88], [20, 86], [12, 70], [12, 30], [20, 14]]
}
```

`style` is `white_paper`, `pink_paper` or `dark_mat`. `width_cm` is one number, or one for each point.

## A recorded video

```bash
python drive.py --video my_drive.mp4 --params params/classic_circle_step14.json
```

This writes two files to `output/`:

| File | |
|---|---|
| `<name>_overlay.mp4` | the video with the lane center in yellow, and `Wheel: 55%  Speed: 60%` |
| `<name>.csv` | one row for each frame: `time, frame, wheel, speed, center_offset` |

`wheel` goes from 0 (full left) over 50 (straight) to 100 (full right). `speed` is a percentage of the top speed, below 0 is
backward. `center_offset` is where the lane center was seen: -1 at the left edge of the picture, 1 at the right edge, empty
when no lane was found.

At the end the program says how surely it saw the lane: `BOTH_EDGES`, `DASHES` (it follows the dashed line), `ONE_EDGE`, or
`LOST`. For a video of another car, `--camera` chooses another camera angle (`dark_mat` or `white_board`), and `--show` plays
the result while it is made.

## The real car

A WLtoys 6401 (1:64) with a WiFi camera.

1. Lay the track flat, and put the car down so that the U-turns go to the right: its turning circle is 11 cm to the right and
   15.5 cm to the left.
2. Connect the computer to the car's WiFi, and to its charger. On battery it takes almost twice as long for a frame.
3. Run `python simulate.py --car --record`, or choose **LIVE** on the title screen.
4. The window opens in Manual at speed 0, so the car stands still. Press `M`, and the driver takes over.

With [GStreamer](https://gstreamer.freedesktop.org/) installed the picture arrives 0.1 s after it was taken, with FFmpeg 0.2 s, and
with neither 0.8 s. The program takes the fastest one it finds. The car needs one of the first two to drive fast.

The keys are those of the simulator. `SPACE` always stops the car at once, and so do `P` and `ESC`. `R` counts the laps from 0 again.

**On the screen:** the age of the newest picture (`VIDEO 0.05 s`), the laps with the last and the best time, and the car's battery.
The battery is an estimate, from how fast the car drives for the throttle it gets. At 0 or 1 bars, charge the car.

**The car stops by itself** when

- no new picture came for 0.5 s. After more than 2 s it waits in Manual;
- the window has sent nothing for 0.3 s;
- the window is closed, or the program ends or crashes.

When the driver loses the road, it backs up along the way it came, looks for the road, and stops when it finds none.

**Recordings** go to `output/`: `car_<date>_<time>_original.mp4`, `_overlay.mp4` and `.csv`. The CSV has one row for each frame, with
the command that was really sent.

### Before the first drive

Put the car on a box, with its wheels in the air, and run `python simulate.py --car`.

1. The picture is live, and `VIDEO` stays below 0.1 s.
2. `A` and `D` turn the wheels left and right. If they turn the wrong way, set `STEERING_REVERSED = True` in `core/controls.py`.
3. `W` spins the wheels, and `SPACE` stops them.
4. Close the window while they spin: they stop.
5. While they spin, switch the car off and on: they stay stopped.

If the camera was mounted anew, put the car in the middle of a long straight road, run `python simulate.py --car --measure-camera`, and
press `C`.

### How the computer talks to the car

| | |
|---|---|
| Video | RTSP, `rtsp://172.16.11.1/live/ch00_1`, 1280x720, 25 pictures a second |
| Control | UDP to `172.16.11.1:23458`, a packet of 16 bytes, about 20 times a second |
| Steering | byte 9: `0x40` left, `0x80` straight, `0xC0` right |
| Throttle | byte 10: `0x80` stopped, above forward, below backward |
| Checksum | byte 14: XOR of bytes 9, 10 and 11 |

`starter/beginner_car_control.py`, from [another repository](https://github.com/naomital/my-car-control) and unchanged, drives the car with the keyboard, without a driver.

## On the phone

```bash
python simulate.py --phone                   # also with --car or --track
```

1. Bring the phone and the computer to one network.
   - **The simulator:** any WiFi that both are on, or the computer's own `Mobile hotspot`. The car is not needed: the simulator runs on
     the computer, and the phone shows and controls it.
   - **The real car:** its WiFi takes one device only, and that is the computer. So connect the computer to the car, turn on
     `Mobile hotspot` in the settings of Windows, and connect the phone to that. If Windows refuses, connect the phone with a cable and
     turn on its USB tethering.
2. Scan the code on the title screen, or type the address under it. With `--car` it is in the menu (`ESC`), and
   with `--track` the address is printed in the terminal. It ends with a number that is new each time, so only someone who sees the window can drive. While a phone is
   connected the code is not shown.
3. Choose **LIVE** or **TRACKS** and a track, on the phone or on the computer: both show the same screen.

Hold the phone sideways, and the picture fills the screen (`Full` hides the browser's bars, on phones that allow it).

| Button | |
|---|---|
| `Auto` / `Manual` | the computer drives, or you do (like `M`). Auto does not begin without the car's video |
| the arrows, in Manual | left and right steer, up and down change the speed, which **stays** when released (like `W` `A` `S` `D`) |
| `STOP` | stop at once (like `SPACE`) |
| `Pause`, `Restart`, `Record`, `View`, `Bump` | like `P`, `R`, `V`, `I` and `B` |
| the three lines | the menu (like `ESC`): the car stands while it is open |

Saving and deleting tracks, and making one from a photo, are done on the computer.

The keyboard works at the same time. When the phone loses the connection, or is put away, a car that it drives in Manual stops within
about a second. In Auto the car **drives on**, because it is the computer that drives it: keep someone near the keyboard.

If the page does not open: Windows asks once whether Python may use the network, so allow it, for public networks too. A network
without internet can make the phone use its mobile data instead: turn that off. Some public WiFi networks do not let two devices talk to
each other; there the hotspot helps too.

## Settings files

The driver's settings are JSON files in `params/`. The simulator and the real car use the same one, `classic_circle_step14.json`
(`CAR_PARAMS` in `driver/params.py`). Another one is chosen with `--params`:

| File | |
|---|---|
| `classic_circle_step14.json` | the one in use: about 16 s a lap of the pink mat |
| `classic_circle_step1.json` to `_step13.json` | the way there, a little faster in each step ([how](superpowers/specs/2026-12-25-speed-steps-design.md)). Step 5 left the road: do not use it |
| `classic_circle.json` | slow, about 90 s a lap: for a board that the car has never driven |
