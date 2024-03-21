# How to use `stratify`

Add `stratify` to your `$PATH`:

```sh
PATH="/lmb/home/jhooker/bin/stratify/:$PATH"
```

To load a set of tomograms from a directory:

```bash
stratify.py <your tomogram directory>
```

You will be met with a GUI displaying the first of your tomograms:

![Screenshot #1](Images/screenshot.png)

To quit, type `q`-`q`.
A single `q` will prime the quit action, which you can cancel by performing any other keyboard/mouse interaction.

# Keys

- `PgUp`/`PgDn`/`↑`/`↓`/scroll to move through slices
- `0` to go to the first slice
- `$` to go to the last slice
- `1` to load the previous tomogram
- `2` to load the next tomogram
- `x` to view the active tomogram down a different axis
- `e` to go to "ellipse view" (XY).
- `<SPC>` (spacebar) to print a summary of your models to the terminal
- `=`/`+` to grow the window
- `-`/`_` to shrink the window

In **lamella view**:

- `LMB` to add a control point to the upper model
- `RMB` to add a control point to the lower model
- `u` to remove the most recently added control point from the upper model
- `U` to remove the most recently added control point from the upper model

In **ellipse view**:

- `LMB` to add a control point
