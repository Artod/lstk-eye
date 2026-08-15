"""Robot arm subsystem: a camera-carrying arm aimed by visual servoing.

Layers, each swappable and independently testable:

- ``bus``     - joint I/O in degrees (Feetech STS3215 bus, or a simulator)
- ``camera``  - the arm camera as a latest-frame source
- ``aim``     - pure pan/tilt servo math (pixel error -> joint goals)
- ``targets`` - where to aim: a person, the wearer's gaze point, ...
- ``service`` - the background loop tying them together, plus status/overlay
  for the HUD and the debug video stream

Modes (``lstk_eye.modes``) never touch joints; they only pick a target source.
"""
