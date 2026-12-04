# Rubik's Cube Solver: Embedding + ResNet Q-Network with Beam Search

A 3x3 Rubik's cube solver built on a learned Q-network (embedding + residual network, ~4M parameters). The repo has the training code, a native C++ viewer (raylib + ONNX Runtime), and a browser viewer (WebGPU + onnxruntime-web).

The model is not perfect. Greedy play degrades quickly as scramble depth grows, and beam search recovers most of that. See [Results](#results) and [Limitations](#limitations).

## Repository layout

```
assets/     results plot and demo
training/   Python training, evaluation, ONNX export, C++ cube module
viewer/     C++ desktop viewer (raylib + ONNX Runtime)
web/        browser viewer (WebGPU + onnxruntime-web)
```

## How it works

- **State encoding:** corner and edge piece IDs and orientations are fed to the network as integer inputs and embedded. The network also has a previous-action input, but it is always set to a "none" token in training and inference, so it carries no information.
- **Network:** embedding layers followed by a residual stack (~4M parameters, most of them in the residual blocks). It outputs one Q-value per move (12 quarter turns: U, D, R, L, F, B and their inverses).
- **Cube simulator:** a C++ cube model (`rubik.hpp`) exposed to Python as `rubik_cpp`. Training also uses a GPU tensor version of the cube, checked against the C++ model at startup, so all 12 successors of a whole batch are computed at once.
- **Training targets:** double-DQN-style value iteration with exact one-step lookahead. For every state, all 12 successors are expanded, and the target for each move is `-1 + γ · Q_target(best successor)`, with no further cost once solved. So Q(s, a) approximates the negative number of moves remaining. A depth clamp enforces that a state produced by k scramble moves is at most k moves from solved. The target network is refreshed when the smoothed loss converges, or after a maximum interval.
- **Curriculum:** every 1000 steps, beam search (width 100, 400 scrambles per depth) is run at every depth up to the current maximum. Depths solved less than 65% of the time become the focus, and 60% of each batch is drawn from the two shallowest focus depths. The maximum depth advances when the deepest depth passes its threshold (51% below depth 20, 90% at depth 20).
- **Inference:** beam search (width 500 by default in the desktop viewer) ranks successor states by Q-value and stops as soon as any successor is solved. A closed set of visited states means no search path can contain a cycle.

## Results

Solve rate by scramble depth (fresh random scrambles, 100 per depth):

| Scramble depth | Greedy | Beam 100 | Beam 500 |
|---|---|---|---|
| 6  | 91.0% | 100.0% | 100.0% |
| 8  | 58.0% | 99.9%  | 100.0% |
| 10 | 29.0% | 96.2%  | 99.4%  |
| 14 | 2.0%  | 69.0%  | 85.7%  |
| 18 | 0.0%  | 62.4%  | 82.2%  |

![Solve rate by scramble depth](assets/eval_depth_curves.png)

Notes:

- "Scramble depth" is the number of random scramble moves, not the optimal solution length. A random scramble often has a shorter true distance because moves cancel or commute.
- Greedy decoding picks the top Q-value move every step. It degrades steadily with depth, with no sharp cliff.
- Beam 100 is the width used by the curriculum's evaluation. Beam 500 is extra margin at inference.
- With 100 samples per depth, rates in the middle of the range carry roughly ±5 points of uncertainty.
- The released checkpoint was stopped manually at maximum depth 20, before it reached the 90% bar for advancing.
- Solutions are not guaranteed to be shortest.

## Limitations

- Solutions are **not guaranteed to be shortest**.
- Solve rate drops past depth ~10: about 86% at depth 14 and 82% at depth 18 with beam 500.
- Plain greedy decoding fails at moderate depth (29% at depth 10), so the viewers use beam search with a closed set.
- Wide beams cost compute, especially on CPU or in the browser.
- The model is much smaller than research systems such as DeepCubeA and has no optimality guarantees.

## Training

Requirements:

- Python with PyTorch (a CUDA GPU is strongly recommended), NumPy, `pybind11`, `setuptools`, and `onnx` for export
- A C++ compiler for the cube module: MSVC Build Tools on Windows (`setup.py` uses `/std:c++17`), or g++/clang on Linux and macOS

```powershell
cd training
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1. build the C++ cube module (rubik_cpp)
python setup.py build_ext --inplace

# 2. train from scratch (add --resume path\to\checkpoint.pt to continue a run)
python training_gpu.py

# 3. export the trained network to ONNX
python ExportModel.py
```

Press Ctrl+C at any time: the current state is saved to `checkpoints/model_stopped_k<depth>_scramble.pt`. At startup the script checks the GPU cube against the C++ simulator, and it aborts if they disagree.

`ExportModel.py` writes `cube_model.onnx` and `cube_model.onnx.data`. Copy both into `viewer/` and `web/`. The `.onnx` file holds only the graph, and the weights are in the `.data` file, so keep them together. The exported model needs a dynamic batch dimension, because beam search sends hundreds of states per call.

Move order matters. The viewers' move list must match `rubik_cpp.Rubik().action_names` exactly:

```powershell
python -c "import rubik_cpp; print(rubik_cpp.Rubik().action_names)"
```

A trained checkpoint is available in the Releases tab.

## Desktop viewer (C++)

Requirements: [raylib](https://www.raylib.com/) and the CPU `win-x64` package of [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases). Place ONNX Runtime in `viewer/third_party/onnxruntime/` (with `include/` and `lib/`), then:

```powershell
cd viewer
g++ -std=gnu++17 -O2 main.cpp -o main.exe `
  -I third_party/onnxruntime/include -I C:/raylib/include `
  -L third_party/onnxruntime/lib -L C:/raylib/lib `
  -lraylib -lonnxruntime -lopengl32 -lgdi32 -lwinmm
```

Copy `onnxruntime.dll` next to `main.exe` and run it from `viewer/` so it finds `cube_model.onnx`.

**Important:** use `-std=gnu++17`, not `-std=c++17`. In strict mode MinGW omits `_stdcall`, which the ONNX Runtime headers need, and the build fails with `expected ')' before '*' token`.

On Linux or macOS, link with `-lonnxruntime`, set an rpath or `LD_LIBRARY_PATH`, and change `L"cube_model.onnx"` to `ORT_TEXT("cube_model.onnx")`.

| Key / action | Effect |
|---|---|
| `U D R L F B` | Turn a face (hold `Shift` for the inverse) |
| `Space` | Scramble (length from the text box, default 20) |
| `Enter` | Reset the cube |
| SOLVE / STOP button | Start or stop the solver |
| Speed slider | Animation speed |
| Mouse drag / wheel | Orbit / zoom the camera |

Settings in `main.cpp`:

| Constant | Meaning |
|---|---|
| `BEAM_WIDTH` | Beam width at inference (the curriculum evaluation uses 100) |
| `BEAM_MOVE_CAP` | Search horizon per call |
| `PLAY_ON_FAIL` | Moves of the best beam to play when no solution is found |
| `MAX_SOLVE_STEPS` | Total moves before giving up |

## Web viewer (WebGPU)

`web/index.html` is a single file. WebGPU draws the cube, and onnxruntime-web runs the model in the browser (WebGPU backend, WASM fallback). It uses the same closed-set beam search as the desktop viewer.

Browsers block model loading from `file://`, so serve the folder:

```powershell
cd web
python -m http.server 8000
```

Then open `http://localhost:8000`. You need a browser with WebGPU (recent Chrome or Edge, or Safari 26+). If the model files aren't beside the page, use the file picker to select both `.onnx` and `.onnx.data`.

The `ACTIONS` order and `CW` turn direction at the top of the script must match `rubik_cpp` (see the Training section).

## Acknowledgements

- [raylib](https://www.raylib.com/) for rendering
- [ONNX Runtime](https://onnxruntime.ai/) for inference
- The inference port, beam-search closed set, viewer glue and web viewer were written with help from Claude (Anthropic), translated from the author's Python beam-search evaluation.
- Inspired by DeepCubeA (McAleer, Agostinelli et al.)

## License

MIT (see `LICENSE`)
