# C-130J Super Hercules (standard length)

Film model: exterior and cargo-bay set dressing. `c130j.sculta` is the source; rebuild the rest from this folder:

```
sculta eval --strict --critique --profile visual --scene --out c130j.glb --render preview.png --view quad --size 1600 --aa c130j.sculta
```

Metres, Z up, nose +X, left wing +Y. Origin: centre of the circular fuselage section at the wing quarter chord.
Gear up, ramp and door closed. With gear down the ground would be at z = -2.52.

## Rig

Angles follow the right-hand rule about the model's +Y (or +X) axis, from the modelled pose.
Sculta writes the GLB Y-up: model (x, y, z) becomes glTF (x, z, -y), so model +Y is glTF -Z. Importers that
convert back to Z-up (Blender) give the coordinates below.

| Part | Pivot (x, y, z) | Axis | Motion |
|---|---|---|---|
| `prop_1` (outer left) | 3.51, 10.16, 1.68 | X | spins positive (clockwise seen from behind) |
| `prop_2` (inner left) | 3.51, 5.13, 1.47 | X | positive |
| `prop_3` (inner right) | 3.51, -5.13, 1.47 | X | positive |
| `prop_4` (outer right) | 3.51, -10.16, 1.68 | X | positive |
| `ramp` | -5.27, 0, -1.25 | Y | **-17.41 deg** = level with the floor |
| `aft_door` | -12.40, 0, 1.35 | Y | **-22 deg** = fully up; do not go past it |
| `ramp_strut_l` / `_r` | -6.60, ±1.47, 0.90 | Y | -9.42 deg with the ramp level |
| `ramp_rod_l` / `_r` | -7.7509, ±1.47, -0.4722 | Y | -9.42 deg, and move the node to (-7.87, ±1.47, -1.25) |

The strut and rod telescope, so they need their own keys. For any other ramp angle, carry the rod pivot round
with the ramp and aim both parts along the line between the two pivots.

Lamps, each its own part and material: `jump_light_green` (-5.30, 0, 1.455), `jump_light_red` (-5.30, 0, 1.27),
`bay_lamp_l1..l6` and `bay_lamp_r1..r6` (1 = forward), `nav_left` (0.50, 20.06, 2.47), `nav_right` (0.50, -20.06, 2.47),
`nav_tail` (-17.20, 0, 2.14), `beacon` (5.60, 0, 2.18). All are emissive in the file; the scene must switch them.

## Dimensions

| Item | Value | Basis |
|---|---|---|
| Length / span | 29.79 / 40.41 m | published [1][2]; model matches |
| Height, gear down | 11.84 m | published [1]; fin tip at z = 9.32. The 3-view draws the fin 0.3 m shorter |
| Tailplane span | 16.05 m | published [1] |
| Propeller | 4.11 m diameter, six blades | published [1] |
| Cargo bay | 12.5 x 3.05 x 2.74 m (L x W x H) | published [2][3] |
| Cargo bay, model | 12.27 m floor; 3.24 m floor plate; 2.63 m under the wing box | wing box lowers the ceiling |
| Fuselage | 4.28 m wide, 4.01 m deep | measured on the 3-view [4] |
| Hull, wing, fin, nacelle, sponson, window and door outlines | see source | measured on the 3-view [4] |
| Ramp 3.2 m long, aft door 4.5 m long | | measured on [4]; split line estimated |
| Blade shape and pitch, aerofoils, wing-root fairing | | estimated from photos |
| Interior fittings, seats, struts, door lift angle | | estimated from photos and the film design sheet |
| Camouflage, insignia placement, ceiling lamps, wide jump-light panels | | film design sheet, not a real aircraft |

## Sources

1. https://simviation.com/rinfolocc130.htm
2. https://en.wikipedia.org/wiki/Lockheed_Martin_C-130J_Super_Hercules
3. https://www.af.mil/About-Us/Fact-Sheets/Display/Article/1555054/c-130-hercules/
4. https://commons.wikimedia.org/wiki/File:Lockheed_C-130J_Hercules_3-view_drawing.svg
