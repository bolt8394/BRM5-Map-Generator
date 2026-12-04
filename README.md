# 3D Shape Builder and Studio Console Command Generator

Desktop tool (Python, CustomTkinter + tkinter + matplotlib) that builds models from cuboids and wedges, previews
them in a Y-up 3D viewport, and generates `create / size / color / move` console commands. It can
optionally paste them into the console one at a time. **Nothing here has been tested against your
real Studio console.** See section 12 for everything that is still an assumption.

## 1. Install and launch

```bash
cd shape_builder
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pythonw main.pyw
```

Needs Python 3.10+ with tkinter (included with the Windows/macOS installers; on Debian/Ubuntu
`sudo apt install python3-tk`). Install the packages in `requirements.txt` for the CustomTkinter GUI
and keyboard automation. The application starts in **Light** appearance; Dark and System remain
available from the appearance selector. The keyboard backend is the fast default; `pyautogui` and
`pydirectinput` remain available as alternate input backends. Linux automation needs an X11 session.

## 2. Creating and editing a model

* **Add cuboid / Add wedge** (left panel) places a 4x4x4 shape. Select it in the list or by clicking it
  in the viewport; its values appear on the **Shape** tab.
* Type size, position, rotation (degrees) and RGB, then press Enter or **Apply**. Invalid or non-finite
  input is rejected and nothing changes. **Duplicate** copies the selected shape 1 unit along X.
* Viewport: left-drag orbit, middle-drag pan, right-drag or wheel zoom, left-click select. The
  coloured arrows at the origin are X (red), Y (green, up), Z (blue). The grey grid is the XZ ground plane.
  The dashed purple box is the bounding box of the whole transformed model (View menu toggles).
* File > Save/Open model stores the **original** model as JSON.

### Importing an STL (File > Import STL...)

1. Pick a `.stl` file (binary or ASCII). The dialog shows its triangle count.
2. Set **voxels along the longest side** (more = finer = more parts), **longest side in model units**, and the
   **mesh up axis**. Most CAD and slicer files are Z-up (choose `z`); choose `y` if yours is already Y-up. Z-up
   is converted with (x, y, z) -> (x, z, -y), a pure rotation, so the model is not mirrored.
3. **Existing shapes**: `append` keeps what you have, `replace` swaps it for the import.
4. **Part cap**: if the result would exceed it, the import stops with an error (4 commands per part). Nothing is
   silently dropped. Lower the voxel count or raise the cap.

How it works: the mesh is filled by casting a vertical ray through every voxel column, then the filled voxels
are merged into as few cuboids as a greedy sweep finds. The result is placed with its minimum corner at the model
origin, then behaves like any other shapes (edit, scale, start coordinates, commands).

Limits: cuboids only, so slopes become staircases (no wedges are generated); the mesh should be closed
(an open mesh gives ragged results and the status bar warns about it); very thin features smaller than one voxel
can vanish. Colour is not read from the STL.

### Terrain and procedural generators

* The **Terrain** tab builds deterministic low-poly terrain. Choose a landform profile (**rolling**,
  **mountains**, **plateau** or **island**) and a height-colour biome palette (**temperate**, **desert**,
  **alpine**, **volcanic** or **tropical**). The seed keeps a given configuration reproducible. Its
  **Origin / bottom centre X,Y,Z** field places the terrain volume in the world.
* The **Procedural** tab contains separate **Roads** and **Buildings** tools. Road waypoints are local
  X,Z coordinates (one pair per line); the separate **Origin offset X,Y,Z** translates the entire route.
  Collinear waypoints are collapsed, so one straight road run creates exactly one road-surface part,
  regardless of route length or the number of intermediate straight waypoints. A bend creates one slab
  per straight leg plus a corner join. The waypoint path can describe the centreline, left outer edge or
  right outer edge. Singapore-style markings include broken white lane dividers and continuous white
  edge lines; optional double-yellow kerbside lines can also be added. The local Y field is the top road
  surface height, and the Y origin offset is added to it.
* Buildings use five architecture choices: **Modern institutional**, **Older / rundown**,
  **Industrial / warehouse**, **Generic configurable**, and **Random combination**. Random combination
  blends elevation treatments from the style family, while all choices remain seed-reproducible. The
  maximum X/Z footprint can be **Rectangular**, **L-shaped**, **U-shaped**, or **Random**. Width and
  depth are maximum bounding dimensions rather than guaranteed occupied dimensions.
* The generator supports a fixed user-selected floor count and adjustable floor-to-floor height. Walls
  default to 1 stud thick; the floor/ceiling slab thicknesses default to 1 stud. Interior walls reach the
  underside of each slab. Each floor gets a ceiling slab, including the top floor. Corridors default to
  **15 studs clear width** (measured between the inside faces of the corridor walls). The ground floor
  gets a distinct lobby/public entry zone, while upper floors reuse a seed-selected corridor layout with
  variations in room types and bay sizes.
* Room categories are sampled with weighted distributions: residential, institutional, industrial, or
  custom weights. Eligible categories are style-dependent: small, standard, large, office, classroom,
  storage, kitchen, bathroom, hall and lobby. Density is randomized between the configured minimum and
  maximum. Rooms can be rectangular, L-shaped or irregular, with mostly right-angle wall geometry and
  occasional angled sections. Larger room categories receive larger typical spans.
* Main entrances are open **5 × 8-stud** gaps. Their count and placement are determined by the seed, with
  entrances spread across different exterior wall sections where the footprint allows. Internal room
  openings are also left open; no door panels, frames, furniture or decorative interior props are added.
  Exterior walls are plain concrete by default. Windows can be disabled, randomly placed, or evenly spaced;
  they are cut into exterior walls only, vertically centred on each floor and kept clear of corners and
  doorways. Window width and height each have editable minimum/maximum limits.
* Roof selection supports **Flat**, **Sloped**, **Flat with parapet**, or **Random**. Sloped roofs can use
  a single-direction pitch, a two-sided pitched roof, or a multi-section roof with varying slopes. Facade
  proportions and window arrangements vary with the selected architectural style and seed.
* Multi-storey stairs are randomly positioned within the corridor network and can be **Straight**,
  **L-shaped**, or **U-shaped**. Their clear width defaults to 4.2 studs, tread depth to 1.6 studs, and
  maximum riser height to 0.8 studs. The generator validates the 6.6-stud player headroom envelope and
  repeats the stair system across each floor transition. The building options are scrollable, while
  **Generate building** stays pinned at the bottom of the tab. Generated parts are ordinary editable cuboids.
* Each road or building generator can replace its own previous output. Generated sets are capped at
  5,000 parts to avoid unexpectedly creating enormous command lists. All generated pieces use the
  normal four-command export pipeline.

## 3. Reading the dimension preview (under the viewport)

| Row | Meaning |
|---|---|
| Width X / Height Y / Depth Z | Size of the axis-aligned box around the **transformed** geometry (rotation, scale and start included). Never a sum of part sizes. |
| World min / max | Corners of that box in console coordinates. |
| Start coordinates | Where the model anchor is placed. |
| Original anchor | Min corner of the unrotated bounding boxes of your typed data (scale 1). |
| Scale factor | Global multiplier. |
| Cuboids / Wedges / Total, Generated commands | Live counters. The command count is `len()` of the actual list. |

A shape's own size (Shape tab) is not the model size (this panel). A rotated part can poke past the start
coordinate, so "World min" can be lower than "Start".

## 4. World ID and starting coordinates (Model tab)

* **World ID** is a string inserted into every command. Whitespace is not allowed. Change the rule in
  `config.ConsoleConfig.world_id_pattern` if the console is stricter.
* **Start coordinates** place the model. Anchor convention: the minimum corner of the union of all
  shapes' *unrotated* bounding boxes is moved to the start. Every shape is exported at
  `start + (position - anchor) x scale`. Relative distances, sizes, rotations and colours never change
  when you move the start.
* **Start = current anchor** makes exported coordinates equal the numbers you typed.

## 5. Resizing

* **Scale factor** multiplies sizes and offsets from the anchor. World ID, colours and rotations are unchanged.
  Values are always recomputed from the original data, so repeated changes never accumulate error.
* **Target dimension**: choose X/Y/Z and a size; the scale is set so the overall *transformed* size on
  that axis equals it. Proportions are preserved.
* **Independent-axis scaling is intentionally not offered**: scaling axes separately would shear any rotated
  shape, and `size` cannot express shear. Resize individual shapes instead.

## 6. Generating and copying commands (Commands tab)

Per shape, in this order: `create`, `size`, `color`, `move` (final position and rotation).

```
create {world_id} part {x} {y} {z}        # cuboid
create {world_id} wedge {x} {y} {z}       # wedge
size {world_id} % {sx} {sy} {sz}
color {world_id} % {r} {g} {b}
move {world_id} % {x} {y} {z} {rx} {ry} {rz}
```

Numbers use three decimals, never scientific notation, never `-0.000`. Every command is a separate
stripped string; empty, multi-line or non-finite commands are rejected. Output is deterministic.
Buttons: Generate/refresh, Copy all, Copy line (line under the cursor), Export (.txt, LF endings),
Clear. Exporting works with automation disabled. The command templates live in `config.py`
(`DEFAULT_TEMPLATES`) or `config.json`, so wedge syntax can change without code edits.

## 7. Terminal automation (Automation tab)

Workflow per command in the default fast mode: copy one command to the clipboard, clear the console input
with Ctrl+A / Delete, Ctrl+V, Enter, then wait the configured inter-command delay. This mirrors the
`type_to_console()` sequence from the user's Image-to-Model helper. The whole command list is never pasted
at once. Fast mode intentionally skips clipboard/input read-back, so each item is reported as submitted,
not confirmed.

The **Verify paste** checkbox switches to the slower verified path: clipboard read-back, Ctrl+V, console
input read-back (Ctrl+A / Ctrl+C), and retry when the pasted text differs. Use that mode if a console drops
or duplicates fast pastes.

Safe use:
1. Test manually first: does the console accept a pasted line and Enter? Does Ctrl+A / Delete only
affect the input box? Fast mode uses Ctrl+A / Delete before each line by default, so leave its safety
confirmation enabled only after checking that behaviour in the target console.
2. `backspace_count` can be selected instead; it clears the previous command's character count between
   fast-mode submissions. `none` leaves the input untouched and may append later commands on consoles
   that retain submitted text.
3. Optionally fill in the console window title (Windows/macOS, needs `pygetwindow`): focus is checked before
   each command. If focus is lost the run **stops**. Without a title the app relies on the start countdown.
4. Click **Start**, then click the console input during the countdown. Do not touch mouse/keyboard while it
   runs. F1 starts the run and F2 stops it globally, matching the uploaded helper. The pyautogui fail-safe
   is available when either pyautogui-based backend is selected.
5. Status words: *pasted* (text has been sent to the input), *submitted* (Enter pressed, result unknown),
   *confirmed* (only when a verifier is plugged into `Executor(verifier=...)`; the console's output cannot
   be read by default).
6. After an error, nothing restarts. Choose **Retry current** (warns if it was already submitted, because it
   could run twice) or **Continue from next**, then **Resume**.
7. The command list is fixed when you press Start; later edits do not affect a running job.

### Optional save-world command (Settings tab)

The **Save-world command** field is optional and **blank by default**. When populated, its value is
appended after all generated shape commands during Automation runs. Leave it empty to prevent the
application from issuing any world-save command. The preference is stored in `save_command.json`.
Older installations that stored the previous built-in `file save Art` default automatically migrate
to an empty value, preventing accidental saves to that world.

## 8. Rotation convention and coordinate transforms

* World is **Y-up, right-handed**: X right, Y up, Z toward the viewer. matplotlib's 3D axes are Z-up, so
  `coordinate_system.world_to_render` maps (x, y, z) to (x, -z, y), a proper rotation (det +1, no mirroring).
  Tick labels and axis names are mapped back, so the viewport shows world values.
* Each shape stores the Euler triple you typed. Internally it becomes a rotation matrix; Euler angles are only
  produced again at export. Default convention (**assumed, configurable on the Settings tab**): angles in degrees,
  about **fixed world axes**, applied in the order **Z, then X, then Y** (`R = Ry . Rx . Rz`), positive = counter-clockwise
  looking down the axis toward the origin (right-hand rule). Order, fixed/moving axes and per-axis sign can be changed.
* Rotation pivot is the **bounding-box centre** of each shape (its position).
* Wedge: right triangular prism filling its bounding box, vertical face on **+Z**, slope falling toward -Z
  (configurable: `+x -x +z -z`). The position is the bounding-box centre, not the centroid.
* The spec notes the console changes all three angles when the third axis changes. By default this tool exports the
  triple you typed (wrapped to (-180, 180]). Tick *"Export canonical Euler angles"* to export a triple recomputed from
  the orientation (middle angle limited to +-90). Both describe the same orientation; which one the console
  needs is unknown until tested.
* **Calibrating rotation:** in the console, `move` an object with a few known triples (e.g. 0 90 0, 90 0 0,
  0 0 90, 30 40 50) and note where its local X/Y/Z axes end up. Add them to `tests/console_samples.json`
  (format inside the file). The test `test_matches_recorded_console_orientation` then checks the app's
  convention against your results; adjust order/frame/signs until it passes.

## 9. Tests

```bash
pip install -r requirements.txt
python -m pytest -q
```

The suite covers geometry, coordinates, rotations, dimensions, scaling, command output, validation, STL import,
automation and the procedural generators. The console-comparison test is skipped until you supply samples.
The existing terminal-automation tests currently have clipboard read-back mock failures; the real console has
not been tested.

## 10. Code layout

`model.py` (data + the single `resolve_model` pipeline), `geometry.py`, `coordinate_system.py`, `rotation.py`,
`dimension_calculator.py`, `command_generator.py`, `stl_import.py`, `terrain_generator.py` / `terrain_tab.py`,
`procedural_generators.py` / `procedural_tab.py`, `terminal_automation.py`, `preview.py`, `validation.py`, `config.py`,
`main.pyw`. Preview, dimensions and commands all call `resolve_model`, so they cannot disagree.
Only `main.pyw` and the widget class in `preview.py` need tkinter.

## 11. Verified here

Automated tests pass on Python 3.12 and 3.13. STL import was run through the GUI with a 38,000-triangle sphere (0.75 s, 179 parts). The GUI was launched and exercised (add/edit/scale/generate/clear,
bad input) under a virtual display, and the viewport render was inspected for Y-up. Real keystroke automation
and the real console were **not** exercised.

## 12. Unverified assumptions

1. Y-up right-handed world and the `%` selector referring to the most recently created object.
2. Rotation order Z, X, Y about fixed axes, axis directions, and pivot at the bounding-box centre.
3. Wedge slope orientation (vertical face +Z).
4. Wedge `size`, `color`, `move` reuse the cuboid syntax; only `create ... wedge` was documented.
5. Position means bounding-box centre for both `create` and `move`.
6. RGB exported as integers 0-255.
7. Pasting with Ctrl+V and Enter works in the console; clearing behaviour untested; no way to read console output.
