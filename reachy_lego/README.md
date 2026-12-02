# Disco Moo

Students stack blocks. Each block has an ArUco marker. Press **Scan** once and Reachy Mini plays those moves from top to bottom. A reward dance plays only when the stack matches the dance on screen. An intro scan, before a mission is selected, plays the stack and stops.

This package does not change the guidance study and does not call a model. The syntax on screen comes from `block_library.py` and is never executed. `game.py` compares a scanned stack with the dance on screen.

## What you need

- The Reachy Mini on the same network as your computer. Its daemon is already running on the robot. Do not start a daemon on your laptop.
- Python 3.10 or newer. This pyenv 3.11.9 has no Tk, so the window is drawn with OpenCV. Every Python opens this drawn window; set `DISCO_MOO_TK=1` for the plain Tk window instead.
- One OpenCV install that includes ArUco. Do not install both `opencv-python` and `opencv-contrib-python`.

## 1. Install

From the repository root, with `.venv` **not** active:

```bash
python -c "import tkinter; print(tkinter.TkVersion)"
python -m pip install -r reachy_lego/requirements.txt
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'aruco'))"
```

The OpenCV check must print `True`. If the Tk check prints an import error, Disco Moo still opens, using the OpenCV window.

`reachy-mini` 1.12 matches the robot and requires Python 3.11 or newer. On Python 3.10, pip installs 1.8.4 instead. The program still runs. The terminal will warn that the SDK and daemon versions differ.

If `hasattr(cv2, 'aruco')` is `False` and you do not already have `opencv-python` installed, install `opencv-contrib-python`. If `opencv-python` is already installed, do not add the second wheel.

## 2. Point at the robot

`guidance_study/.env` is gitignored. Add the robot’s address there, or pass it on the command line. Do not commit that file.

```bash
REACHY_IP=192.168.8.199
```

`192.168.8.199` is the lab Reachy used with the guidance study. If your robot is different, use its address. Confirm the daemon before opening the scanner:

```bash
curl http://192.168.8.199:8000/api/daemon/status
```

You can also skip the env file and run `python -m reachy_lego --robot-ip 192.168.8.199`.

## 3. Run

From the repository root, not from inside `reachy_lego/`:

```bash
python -m reachy_lego
```

The terminal prints `Connecting to Reachy at ...` first. The window opens after that connection finishes. It is titled **Disco Moo** and shows the robot’s camera.

Facilitator keys, once the window is focused:

| Key | What it does |
| --- | --- |
| S | Scan the stack |
| 0 | Task 0, freestyle. Any order. The top block plays first. |
| 1 | Task 1, reverse programming. Watch the five-move dance, then rebuild it. |
| 2 | Bonus, programming. Build the program shown on screen. |
| ] or N | Next task |
| [ or B | Previous task |
| R | Replay the target dance slowly, step numbers only, up to 3 times |
| V | Play or pause the selected move preview. The clip stays muted. |
| , or . | Previous or next move preview |
| D | Show or hide the official move ID and marker numbers |
| L | Open or close the Move Library sidebar |
| H | Switch encouraging hints and neutral notices |
| I | Opening dance, then the intro movement |
| F | Final reward dance |

1. Stack the printed markers so Reachy’s camera can see every square. A covered marker is not read.
2. Press **Scan**, or the **S** key. Holding a marker in view does not start a scan.
3. The window says **SCANNING**, then lists the actions from top to bottom and Reachy plays them.
4. Click **Task 0**, **Task 1**, or **Bonus** (or press 0, 1, or 2). Each task plays one minute of its song on Reachy’s speaker. Task 0 is freestyle. Task 1 and Bonus compare the stack with the five-move target, say whether the order is right, and leave Scan ready so the group can try again. A mismatch droops the antennas and marks the step.
5. Press **L**, or click **Take a look at Reachy move library** under Your Task, to open the Reachy Move Library. Click the ≡ icon, press L, or click outside it to close it.
6. Press **Esc** or **Q**, or close the window, to quit. **Ctrl+C** in the terminal also stops it.

Only one computer should connect at a time.

These lines are normal and do not mean the scan failed:

- `No Reachy Mini Audio USB device found` — this scanner does not use the microphone.
- `SDK=1.8.4, daemon=1.12.0` — expected when the interpreter is Python 3.10.

## Actions

Dictionary `DICT_6X6_250`.

| IDs | Label | On screen | Move ID |
| ---: | --- | --- | --- |
| 10, 11 | Ear to shoulder | `head.move(roll=15)` | `head_tilt_roll` |
| 12, 13 | Grid snap | `head.move(pitch=20, yaw=20)` | `grid_snap` |
| 14, 15 | Rectangle | `head.move(roll=-6.9, y=0.035, z=0.015)` | `jackson_square` |
| 16, 17 | Pendulum | `head.move(roll=-25)` | `pendulum_swing` |
| 18, 19 | Peekaboo | `head.move(pitch=20, y=0.015, z=-0.020)` | `side_peekaboo` |

Each pair is the same official dance, so either marker plays that move. The on-screen line is the first line of a sample taken from the recording. The window also shows the antennas and body values from that same sample. Press **D** for the official move ID. Nothing on screen is run as code.

Task 1 and Bonus ask for Ear to shoulder, Grid snap, Rectangle, Pendulum, then Peekaboo.

Task music is read from `reachy_lego/music` and is not modified. Each task plays the first minute on the Reachy Mini speaker: Task 0 is Stayin' Alive, Task 1 is I'm Every Woman, and Bonus is Funkytown. The player shows the title, the waveform, and how far the minute has gone. A missing file is named on screen and the moves still run. Move previews stream from `tfrere/reachy-mini-move-previews` and are not stored here, because that dataset does not publish a reuse license.

Session rows are appended to `reachy_lego/logs/disco_moo.csv`. A scan that cannot be read is logged as `scan_fail`. A stack that runs and does not match is logged as `mismatch`.

Two blocks may use the same ID. Each visible copy is kept, ordered from top to bottom. An empty view or an unknown marker does not move the robot.

## Print the markers

Sheets are already in `reachy_lego/markers/` (`10_head_tilt_roll.png` through `19_side_peekaboo.png`). Each card is 7 cm wide and 3.5 cm tall. The marker is on the left and the name is left-aligned on the right. Print at actual size, 100% scale, 300 DPI. Do not fit the page, crop the black border, or crop the white margin, and do not stretch the square. Tape each card flat on the side that faces the camera. Each dance has two marker IDs. A second printed copy of a block is how a repeated move gets into a stack.

Regenerate them from the repository root:

```bash
python tools/generate_markers.py
```

## Without the robot

```bash
python -m reachy_lego --check
python -m unittest reachy_lego.test_lego
python -m reachy_lego --dry-run --image reachy_lego/markers/12_grid_snap.png
```

`--check` prints the registry and exits. `--dry-run` does not connect and does not move Reachy. Add `--image` or `--webcam` so Scan has a picture. `--webcam` is this computer’s camera, not Reachy’s.
