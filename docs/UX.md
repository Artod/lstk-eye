# Interaction spec

The single source of truth for what the wearer sees and what every gesture
does in every state. Code follows this document; when they disagree, one of
them is a bug. Principles:

1. **Every screen names the next action.** No dead ends.
2. **A gesture always does something defined** - nothing falls through into
   another flow.
3. **Transient messages never destroy context**: prompts hold ~4 s, then the
   previous content returns on its own.
4. **Commands are intercepted locally** (server-side keyword match, before
   STT output ever reaches the LLM): "calibrate", "next", "back", "repeat",
   "cancel" and their Russian forms never spend an API call. Only real
   questions go to the model.

## Gestures

| Gesture | Meaning everywhere |
|---|---|
| single click | take a photo (in calibration: capture the aligned point) |
| double click | reset - end whatever is happening, clean slate |
| long press | talk; release sends |

## States and screens

### Boot
`lstk-eye fw x.y.z` -> `WiFi connecting...` -> `server ok` / `server
unreachable`. WiFi drop later: `WiFi down / retrying in bg` once, reconnect
is silent, buttons keep working offline (photos count locally).

### Idle (no chat)
Screen: `ready` (or last `done`). Inputs:
- click -> `[N] / photo saved`
- question -> pipeline -> answer (below)
- voice command (next/back/...) -> `no session / hold btn + ask`
- "calibrate" -> calibration
- double click -> `done`

### Chat answer
The pipeline returns either:
- **find-answer** (single anchored step): object label on top + bracket
  frame around the object; brackets follow the object 1-2 Hz; target lost ->
  `look back` on the status row; target outside the visible window ->
  compass chevron at the border pointing where to turn.
- **steps answer** (several steps): instruction text + arrow + `i/N`
  counter. "next"/"back"/"repeat" by voice; past the last step -> `done`.
- **text answer** (nothing to point at): text only.

While a chat is active: click -> badge `[N]` on the status row (scene kept);
follow-up question with a fresh photo -> new answer, history retained (the
model sees previous turns); follow-up without a photo -> `no photo / click,
then ask` for 4 s, then the answer returns; double click -> `done`, history
cleared.

### Calibration
Enter: say "calibrate" from anywhere (a live chat ends: first status line
says `chat ended`).

Screen: bracket crosshair + `point i/3 - click` + live feedback line
(~2 Hz):

| Feedback | Meaning -> action |
|---|---|
| `marker OK - click` | click counts now |
| `no marker seen` | camera does not see it -> turn head toward it / closer |
| `closer to marker` / `further from marker` | resize/move until OK |
| `marker near edge` | about to leave the camera frame -> re-center |
| `didn't catch that` | you spoke, transcript was empty |
| `busy: 2click exits` | you asked a question mid-calibration |

Clicks on a non-OK line do not count and do not advance. Points: center ->
right -> top, all brackets fully on screen. After the 3rd accepted click:

- success -> **`calibrated / hold btn + ask`** - mapping applied instantly,
  saved to the TOML, ready to use, no restart, no extra step.
- impossible solution -> `calib failed-redo 1` - flow restarts at point 1.

Exits: double click (`calibration off`) or voice "cancel"; "calibrate"
again restarts from point 1. Mirrored solutions (camera rotation config off
by 180) are accepted - calibration still works, a warning lands in the log.

### Modes (arm)
Enter: say a cue. The phrase lists live in `[modes]` (config) and are matched by word
stems, so inflections and the usual mis-transcriptions of English said with a Russian
accent still hit:

| Mode | Cues (defaults) |
|---|---|
| person-follow | `protect me`, `protect`, `guard me`, `guard mode`; «защити», «защищай», «защита», «охраняй», «охрана»; transliterations «протект ми», «протект», «протэкт», «протекшн», «гард» |
| head-aim | `manual mode`, `manual`, `head aim`, `follow my head`, `follow me`; «ручной режим», «ручной», «за головой», «следи за взглядом»; transliterations «мануал мод», «мануал», «мэнуал», «менуал» |
| stop (any mode) | `stop`, `stand down`, `at ease`, `release`; «стоп», «отбой», «хватит», «вольно» |

Any running chat or calibration ends; a mode owns the screen until it is stopped.

**Person-follow** shows one centered line plus the exit hint, refreshed on the preview
heartbeat (the line only redraws when it actually changes):

| Screen | Meaning |
|---|---|
| `PROTECT: scanning` + `say stop / 2click` | just started, nothing evaluated yet |
| `PROTECT: no target` | detector sees nobody |
| `PROTECT: 1 target` / `PROTECT: N targets` | how many people are in the arm's view |
| `PROTECT: holding` | the tracked person dropped out for a moment; the arm holds the last aim instead of jumping to someone else |

**Head-aim** replaces the status line with an instrument panel, because here the wearer
needs to know what the machine is doing right now:

- a **triangle reticle** (Predator, 1987) at the center of the visible area: wide while
  the arm slews, contracting as the residual closes, and collapsing to three dots plus a
  center pixel on lock. The device tweens the radius between scenes, so it reads as one
  continuous motion rather than a slideshow.
- one **word** centered on top, the arm's phase: `slewing` (head or arm still moving),
  `locking` (anchored, closing the last degrees), `locked`, and `searching` - which is
  also what shows right after the cue, before any preview frame has been registered.
- the **elevation bar** down the left edge, drawn by the device itself from its own gyro
  at ~25 Hz - a tick showing head pitch relative to the attitude at mode start (the
  server's first scene carries the zero flag, so the bar always starts centered).
- `delta 1.4` bottom-left: the remaining aim error in degrees while converging;
  `delta --` while slewing or searching, so the row never flickers in and out.

| Screen | Meaning |
|---|---|
| `no arm` + `enable [arm] in config` | cue heard, arm not configured or unavailable; nothing else changes |
| `protect off` / `headaim off` | mode ended (voice stop phrase, voice "cancel", or double click) |

While a mode runs: a single click is ignored (nothing is buffered, the mode's screen
stays), next/prev/repeat do nothing, another mode's cue switches modes directly - the arm
hands over in place instead of parking and rising again - and any other speech re-shows
the mode's screen. After `<mode> off` the glasses are idle: click + ask as usual, and the
arm parks itself.

### Errors
Any error screen: `! error` + reason + `2click = reset` - on both server
scenes and firmware-local screens.

## Message vocabulary

All wearer-facing strings live in `SceneComposer` and this table; keep them
<= 14 chars/line (visible width at default pads), ASCII only.

| Screen | Line(s) |
|---|---|
| ready | `ready` |
| photo (idle) | `[N]` + `photo saved` |
| photo (in chat) | badge `[N]` on status row |
| bad photo | `bad photo` + `click again` (badge `[!photo]` in chat) |
| thinking | `thinking...` |
| no photo | `no photo` + `click, then ask` |
| photos expired | `photos expired` + `click, then ask` |
| empty speech | `didn't catch that` + `try again` |
| idle command | `no session` + `hold btn + ask` |
| done | `done` |
| calibration end | `calibrated` + `hold btn + ask` |
| calibration abort | `calibration off` |
| mode running (person-follow) | `PROTECT: <status>` + `say stop / 2click` |
| mode running (head-aim) | phase word + reticle + elevation bar + `delta <deg>` |
| mode ended | `<mode> off` |
| mode without arm | `no arm` + `enable [arm] in config` |
| error | `! <reason>` + `2click = reset` |
