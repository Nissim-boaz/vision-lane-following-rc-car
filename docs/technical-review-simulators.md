# Simulators for a small FPV car: a short review

**Question:** in which simulator can the driver of a 1:64 car with a camera 3 cm above the floor be developed and tuned, so that
what works there also works on the car?

**Answer:** none of the existing ones fits without much work, so the project has its own ([design](superpowers/specs/2026-12-06-simulator-design.md)).
It is small, because the driver sees little more than a flat floor.

## What the simulator has to do

1. **Show what the car's camera sees:** a low, wide view of a hand-drawn road, 9 to 22 cm wide, with this lens.
2. **Move like the car:** a turning circle of 11 cm to the right and 15.5 cm to the left, a slow motor, and a delay of about
   0.25 s from a picture to the wheels.
3. **Run many races quickly,** without a window. A search over the driver's parameters needs thousands of them.
4. **Be easy to install** on a student's laptop, without a strong graphics card.
5. **Call the driver directly** in Python, so that the car and the simulator run the same code.

## The candidates

| Simulator | What it is | Why not here |
|---|---|---|
| [CARLA](https://carla.readthedocs.io/en/latest/start_quickstart/) | full-size cars in towns, on Unreal Engine | its documentation recommends a graphics card with 8 GB of memory and about 20 GB of disk; its roads, cars and camera heights are those of real traffic |
| [AirSim](https://www.microsoft.com/en-us/research/project/airsim) | drones and cars, on Unreal Engine | archived by Microsoft, no further updates; a fork, [Colosseum](https://github.com/CodexLabsLLC/Colosseum), goes on. As heavy as CARLA |
| [Donkey Car simulator](https://docs.donkeycar.com/guide/deep_learning/simulator/) | a small RC car with a front camera, on Unity, with a Python (Gym) interface | the closest in spirit. Its car, camera and tracks are not ours, it is a separate program that the driver would talk to over a socket, with a delay of its own, and it does not run many races quickly |
| [Duckietown Gym](https://docs.duckietown.com/ente/duckietown-manual/70-developer-manual/simulation/gym-simulation-in-duckietown.html) | small robots that follow lanes, in Python with OpenGL; it can change light, colors and camera at random | its own documentation calls it obsolete, replaced by another simulator. The robot steers with two driven wheels and can turn on the spot, ours cannot |
| [AWS DeepRacer](https://aws.amazon.com/deepracer/faqs/) | a 1/18 car with a camera, in Gazebo, for training by reinforcement learning | the service in the AWS console ended in December 2025; what is left has to be run in an AWS account of one's own |
| [CarRacing (Gymnasium)](https://gymnasium.farama.org/environments/box2d/car_racing/) | a racing game in Python, a new random track each time | easy to install and quick, but seen from above in 96x96 pixels, not from the car |

## What was built instead

The floor is flat, so one picture of the whole mat is enough. The simulated camera looks at it through the same camera model as the
driver, with the measured lens. The car is a simple moving model with the measured steering, motor and delays. It installs with
`pip`, needs no graphics card, and calls the driver as a function.

| Requirement | How it is met |
|---|---|
| Looks like the car's view | the four boards the car drives on are traced from photos and films, in the colors its camera sees, with its lens, its lean and its shaking |
| Moves like the car | steering, speed table, motor and delays were measured on recordings and on films from above |
| Many races | no window needed, several races in parallel |
| The same driver | `sim/race.py` calls the class that also drives the car, with the same settings file |

## What this costs

- Everything had to be written and tested here, and measured again when the real car behaved differently. Twice the simulated car
  hid or invented faults of the driver: until its speed was measured (2026-12-13), and then its frame rate and motor (2026-12-25).
- The world is flat. Slopes of the mat, slipping wheels and reflections are missing or only imitated (ceiling lamps).
- So it is good for comparing two versions of the driver, and less good for promising a lap time: step 12 took 16.7 s in the
  simulator at best, and 13.7 s on the car.

Sources: the linked pages, as they were on 2026-12-25.
