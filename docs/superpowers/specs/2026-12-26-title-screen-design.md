# The title screen

**Goal.** `python simulate.py` opens like a racing game, and both ways to drive start there.

**Approaches.** (a) Choose between LIVE (the real car) and TRACKS (the simulator) on the title itself; (b) a title that is
only a picture, with LIVE as a card among the tracks. (a) was chosen: one step less to the car, and the track screen keeps
to tracks.

**Behavior.**
- Five start lights go on while the scene is built in the background (about 2 s), then go out. Any key or click skips them.
- LIVE opens the camera and waits up to 5 s for a picture while the scene goes on; ESC stops waiting. Commands to the car
  start only with the session, which begins in Manual at rest. It always drives with `CAR_PARAMS`, and says so.
- "Main menu" in a window's menu closes the race (or stops the car and closes its camera) and returns to the title.
- `--track` and `--car` go straight to the race and to the car.

**Parts.** `sim/title.py` holds the state and opens the car, without drawing, so it is tested without a screen.
`sim/title_view.py` draws it, `sim/title_scene.py` the scene and `sim/car_model.py` the car. A scene that fails or is slow
costs only the picture: the menu stands on plain night, or the scene is drawn smaller. `broadcast._drive` is the loop of the
real car's window, for `--car` and for LIVE alike.
