# A track from a photo

A photo of a real board, taken from above, becomes a track of the simulator. Until now the real boards were traced by hand
(`sim/tracks/real_*.json`). Now it takes a picture and a few clicks on the track screen ([user guide](../../user-guide.md#your-own-track)).

## Approaches

| | For | Against |
|---|---|---|
| **The program finds the board and the road, the user corrects the corners** (chosen) | a few clicks, and as exact as tracing | the reader has to cope with light, shadows, tiles and things on the board |
| The user clicks along the road | simple code | many clicks for every board, and only as exact as the hand |
| Only the picture on the floor, without a road | very simple | no laps, no exits, no map: nothing to compare drives by |

No new library was needed: OpenCV and numpy do all of it. No trained model is used, so there is nothing to download, and the result is the same
every time.

## How it works

`sim/photo_track.py` reads the picture. `sim/photo_import.py` holds the state of the screen, `sim/photo_view.py` draws it.

1. **The board** (`find_board`). Drawn lines and tile joints are wiped out of a small copy of the picture. Of the straight edges that are left,
   the four with a change of color all along the sides between them are the board. Each side is then moved onto the paper's edge in the full picture.
2. **Straight from above** (`straighten`). The picture shows a rectangle in perspective. Its true ratio of width to height follows from the four corners
   and from the focal length of a phone's camera.
3. **The road** (`find_road`). Lines are what is darker (or lighter) than the paper on both sides, so no color of a pen or a paper is written down
   in the code. Every closed way between lines is a candidate. Its two lines are followed all around, and the way whose lines are
   surest is the road. Behind a toy car or in a small gap a line is carried on in a curve.
4. **The track** (`to_track`). The center line is equally far from both lines. The start is in the middle of the longest straight. The car drives so
   that the tightest turns go to the right.
5. **The floor** (`floor_picture`). The straightened picture, in even light and in the colors that the real car's camera sees, is what the simulated camera
   films. The road's lines are drawn over once more, at least 0.45 cm wide.

Corners can be dragged anywhere and a picture can show anything. What cannot be read becomes a message on the screen, and the corners stay there to
be put right.

The last of the five steps came from the first races. In four photos of the real boards the lines came out 0.32 to 0.50 cm wide and pale, because a phone blurs
a thin line. On that floor the driver saw no road in 60 to 68 % of the frames.

## Files

A track from a photo is saved like any other, `tracks/<name>.json`, with the lines as they were found. `picture` in it names the
straightened picture beside it, `tracks/<name>.png`. If that is missing the track is drawn as before, and the card says so. The name must be a plain
file name, so that a track file from someone else cannot lead to other places on the disk. With a track its own picture is deleted, and no other one.

## How exact it is

- **Simulated photos** of the four traced boards, tilted, turned, with light from one side and noise (`tests/sim/phone.py`): the corners are found within 0.12 cm
  and the lines within 0.05 to 0.07 cm (median), 0.24 cm at most. A picture takes 0.6 to 1.4 s.
- **Photos of four real boards**, two pink mats and two white boards: the road was found on each without moving a corner. Three of them are also traced
  by hand (`real_mat`, `real_mat2`, `real_board2`). There the two are 0.26, 0.14 and 0.19 cm apart (median of both lines), 0.9 cm at most.
- **Races.** Step 14 on two pink mats, two races of 40 s each, on the floor from the photo and on the traced board:

| Mat | From the photo | Traced |
|---|---|---|
| `real_mat` | 17.8 and 16.5 s; 16.7 and 15.4 s | 17.3 and 15.5 s; 16.7 and 15.7 s |
| `real_mat2` | 12.2 to 13.8 s | 12.0 to 13.5 s |

The road was in view in every frame.

## Limits

- The road needs two closed lines, or a color of its own. A gap longer than 1.6 road widths is not guessed: the screen asks for another picture.
- A picture does not say how large the board is. The program guesses it from the shape and from the width that a road usually has, and the user sets it.
- The board is taken to be flat and rectangular.
