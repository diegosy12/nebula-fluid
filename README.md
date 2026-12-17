# Nebula Fluid

Real-time fluid simulation that runs entirely on the GPU with WebGL2 fragment shaders. Move the mouse and the fluid reacts; leave it alone for a few seconds and it keeps dancing on its own.

There is no video, no CSS trickery: every frame the page solves the incompressible Navier-Stokes equations on the GPU using semi-Lagrangian advection, vorticity confinement and a Jacobi-iterated pressure projection, ping-ponging between half-float framebuffers.

**Live demo:** [diegosy12.github.io/nebula-fluid](https://diegosy12.github.io/nebula-fluid/)

![screenshot](screenshot.png)

## Running it

No build step and no dependencies. Clone the repo and open `index.html` in a browser, or serve the folder with any static server if your browser is strict about `file://` pages:

```
python -m http.server
```

Requirements: a browser with WebGL2 and a GPU/driver that supports rendering to half-float textures (`EXT_color_buffer_float`). Anything from the last decade works.

## Controls

| Action | Input |
| --- | --- |
| Stir the fluid | move / drag the mouse |
| Color burst | `Space` |
| Cycle palette | `P` |
| Clear | `C` |

The toolbar also has buttons for all of these, plus a toggle for the idle animation.

## How it works

The whole state of the simulation lives in two textures: a velocity field (`RG16F`) and a dye field (`RGBA16F`). Every frame runs these passes, in order:

1. **Curl / vorticity** — measure the curl of the velocity field and re-inject it (vorticity confinement), so small whirls survive instead of getting numerically smeared away.
2. **Divergence** — measure how much the field is compressing.
3. **Pressure solve** — 22 Jacobi iterations against the divergence field.
4. **Gradient subtract** — remove the pressure gradient so the velocity field is divergence-free (incompressibility).
5. **Advection** — semi-Lagrangian step that carries velocity and dye along the field itself.
6. **Display** — normal-based shading over the dye plus a vignette.

Pointer interaction is just a Gaussian impulse: moving the mouse injects velocity and a bit of colored dye at that spot. The idle mode drives two virtual pointers along Lissajous curves so the page never looks dead.

All the interesting knobs (simulation resolution, dissipation rates, curl strength, splat radius, pressure iterations) are in the `config` object at the top of `main.js`.

## Files

```
index.html   markup + UI
style.css    layout, glass toolbar
main.js      shaders, simulation, interaction (~700 lines, vanilla JS)
```

Inspired by the classic GPU fluid demos by Pavel Dobryakov and Philip Rideout, reimplemented from scratch for WebGL2.
