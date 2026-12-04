# Rubik's Cube Solver: Embedding + ResNet Q-Network with Beam Search

A 3x3 Rubik's cube solver built on a learned Q-network (embedding + residual network, ~4M parameters), with a real-time 3D viewer written in C++ (raylib + ONNX Runtime).

The model is not perfect. Greedy play degrades quickly as scramble depth grows, and beam search recovers most of that. See [Results](#results) and [Limitations](#limitations).

## How it works

- **State encoding:** corner and edge piece IDs and orientations, plus the previous action, are fed to the network as integer inputs and embedded.
- **Network:** embedding layers followed by a residual stack (~4M parameters, most of them in the residual blocks). It outputs a Q-value for each of the 12 moves (U, D, R, L, F, B and their inverses).
- **Training:** Q-learning with a scramble-depth curriculum. A depth advances when a beam-search evaluation (width 100) reaches the solve-rate threshold.
- **Inference:** beam search (width 500 by default) ranks successor states by Q-value and stops as soon as any successor is solved. A closed set of visited states means a state is admitted at most once, so no search path can contain a cycle.

## Results

Solve rate by scramble depth (fresh random scrambles, 100 per depth):

| Scramble depth | Greedy | Beam 100 | Beam 500 |
|---|---|---|---|
| 6  | 91.0% | 100.0% | 100.0% |
| 8  | 58.0% | 99.9%  | 100.0% |
| 10 | 29.0% | 96.2%  | 99.4%  |
| 14 | 2.0%  | 69.0%  | 85.7%  |
| 18 | 0.0%  | 62.4%  | 82.2%  |

Notes:

- "Scramble depth" is the number of random moves applied, not the optimal solution length. A random scramble often has a shorter true distance because moves cancel or commute, so depths 14 and 18 are not as far apart in difficulty as the numbers suggest.
- Greedy decoding picks the top Q-value move every step. It degrades steadily with depth, with no sharp cliff, which is expected for a learned heuristic.
- Beam 100 matches the width used as the training gate. Beam 500 is extra margin at inference.
- With 100 samples per depth, rates in the middle of the range carry roughly ±5 points of uncertainty.
- Solutions are not guaranteed to be shortest.

## Limitations

- Solutions are **not guaranteed to be shortest**.
- Solve rate drops past depth ~10: about 86% at depth 14 and 82% at depth 18 with beam 500.
- Plain greedy decoding fails at moderate depth (29% at depth 10), so the viewer uses beam search with a closed set.
- Beam search runs on the CPU in the viewer, so wide beams cause a short pause per search.
- The model is much smaller than research systems such as DeepCubeA and has no optimality guarantees.

## Viewer controls

| Key / action | Effect |
|---|---|
| `U D R L F B` | Turn a face (hold `Shift` for the inverse) |
| `Space` | Scramble (length from the text box, default 20) |
| `Enter` | Reset the cube |
| SOLVE / STOP button | Start or stop the solver |
| Speed slider | Animation speed |
| Mouse drag / wheel | Orbit / zoom the camera |

## Build (Windows, MinGW g++)

Requirements:

- [raylib](https://www.raylib.com/)
- [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) (CPU `win-x64` package)
- `cube_model.onnx` (included, or in the releases)

Place ONNX Runtime in `third_party/onnxruntime/` (with `include/` and `lib/`), then:

```powershell
g++ -std=gnu++17 -O2 main.cpp -o main.exe `
  -I third_party/onnxruntime/include -I C:/raylib/include `
  -L third_party/onnxruntime/lib -L C:/raylib/lib `
  -lraylib -lonnxruntime -lopengl32 -lgdi32 -lwinmm
```

Copy `onnxruntime.dll` and `cube_model.onnx` next to `main.exe`, then run `.\main.exe`.

**Important:** use `-std=gnu++17`, not `-std=c++17`. In strict mode MinGW omits `_stdcall`, which the ONNX Runtime headers need, and the build fails with `expected ')' before '*' token`.

On Linux or macOS, link with `-lonnxruntime`, set an rpath or `LD_LIBRARY_PATH`, and change `L"cube_model.onnx"` to `ORT_TEXT("cube_model.onnx")`.

## Settings

In `main.cpp`:

| Constant | Meaning |
|---|---|
| `BEAM_WIDTH` | Beam width at inference (the training gate used 100) |
| `BEAM_MOVE_CAP` | Search horizon per call |
| `PLAY_ON_FAIL` | Moves of the best beam to play when no solution is found |
| `MAX_SOLVE_STEPS` | Total moves before giving up |

## Project layout

```
main.cpp          viewer, animation, UI
cubeSolver.cpp    ONNX inference + beam search
rubik.hpp         cube model (state, moves, scramble)
cube_model.onnx   trained network
```

## Acknowledgements

- [raylib](https://www.raylib.com/) for rendering
- [ONNX Runtime](https://onnxruntime.ai/) for inference
- The C++ inference port and viewer glue were written with help from Claude (Anthropic), translated from the author's Python beam-search evaluation.
- Inspired by DeepCubeA (McAleer, Agostinelli et al.)
