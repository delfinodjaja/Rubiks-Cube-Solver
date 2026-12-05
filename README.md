# Rubik's Cube Solver: Embedding + ResNet Q-Network with Beam Search

A 3x3 Rubik's cube solver built on a learned Q-network (embedding + residual network). Two models are provided: a **9M-parameter** model trained with value iteration, and a **4M-parameter model distilled from it** that solves nearly every scramble with a beam of 32-100 instead of 500. The repo has the training code, the three trained models, and a native C++ viewer (raylib + ONNX Runtime).

Greedy play (no search) is still imperfect, and the distilled model's greedy rate is about 75-80% at depths 14-18. See [Results](#results) and [Limitations](#limitations).

## Repository layout

```
training/   Python training, evaluation, ONNX export, C++ cube module
models/     trained models, one folder each
              rubiks_4M/            4M model before distillation (baseline)
              rubiks_4M_Distilled/  4M model distilled from the 9M model
              rubiks_9M/            9M model
viewer/     C++ desktop viewer (raylib + ONNX Runtime)
```

## How it works

- **State encoding:** corner and edge piece IDs and orientations are fed to the network as integer inputs and embedded. The network also has a previous-action input, but it is always set to a "none" token in training and inference, so it carries no information.
- **Network:** embedding layers followed by a residual stack (most parameters are in the residual blocks). It outputs one Q-value per move (12 quarter turns: U, D, R, L, F, B and their inverses). The 9M and 4M models share this design at different sizes.
- **Cube simulator:** a C++ cube model (`rubik.hpp`) exposed to Python as `rubik_cpp`. Training also uses a GPU tensor version of the cube, checked against the C++ model at startup, so all 12 successors of a whole batch are computed at once.
- **Training targets:** double-DQN-style value iteration with exact one-step lookahead. For every state, all 12 successors are expanded, and the target for each move is `-1 + γ · Q_target(best successor)`, with no further cost once solved. So Q(s, a) approximates the negative number of moves remaining. A depth clamp enforces that a state produced by k scramble moves is at most k moves from solved. The target network is refreshed when the smoothed loss converges, or after a maximum interval.
- **Curriculum:** every 1000 steps, beam search (width 100, 400 scrambles per depth) is run at every depth up to the current maximum. Depths solved less than 65% of the time become the focus, and 60% of each batch is drawn from the two shallowest focus depths. The maximum depth advances when the deepest depth passes its threshold (51% below depth 20, 90% at depth 20).
- **Inference:** beam search ranks successor states by Q-value and stops as soon as any successor is solved. A closed set of visited states means no search path can contain a cycle. The distilled model needs a much narrower beam than the 9M model (see Results), so lower `BEAM_WIDTH` in the viewer when using it.

## Distillation

The distilled 4M model is trained from the 9M model plus beam search, rather than from the 9M model's raw outputs alone. The distillation scripts are not part of this repo; this section describes the method.

1. **Scrambles:** about 83k random scrambles of depth 1-20, weighted toward deep ones (300 per depth for depths 1-8, 2,000 for 9-11, 5,000 for 12-14, 10,000 for 15-20).
2. **Search labels:** the 9M model runs beam search (width 500) on each scramble. Scrambles it fails to solve are dropped.
3. **Path states:** every state along each winning path becomes a training row, labeled with the next move on that path. This gives about 1.24M rows from the 83k searches. The 9M model's 12 Q-values for each state are stored alongside.
4. **Student training:** the 4M model is trained on these rows with `0.9 · CE(path move) + 0.1 · T² · KL(teacher ‖ student) + 0.5 · Huber(student Q, teacher Q)` (T = 2), AdamW, batch 2048, peak learning rate 2e-5 with warmup and cosine decay, 10k steps (about 16 passes over the data), uniform sampling. It was initialized from an earlier distillation round on a smaller dataset. The Huber term keeps the Q-values on the same scale as the teacher's, which beam search needs to rank states against each other.

The distilled model ends up stronger than the 9M model it learned from, because the labels come from the teacher *with* a 500-wide search, which finds solutions the teacher's raw policy would not. The student learns to produce search-quality moves directly.

## Results

Solve rate by scramble depth on fresh random scrambles, 800 per depth. Models: the 4M model before distillation (baseline), the 9M model, and the distilled 4M model.

**Distilled 4M**

| Scramble depth | Greedy | Beam 32 | Beam 100 | Beam 500 |
|---|---|---|---|---|
| 6  | 99.9% | 100.0% | 100.0% | 100.0% |
| 8  | 96.5% | 99.8%  | 100.0% | 100.0% |
| 10 | 85.4% | 98.4%  | 99.9%  | 100.0% |
| 14 | 74.4% | 96.2%  | 99.9%  | 100.0% |
| 18 | 78.9% | 97.9%  | 100.0% | 100.0% |

**9M**

| Scramble depth | Greedy | Beam 100 | Beam 500 |
|---|---|---|---|
| 6  | 99.0% | 100.0% | 100.0% |
| 8  | 87.4% | 99.5%  | 100.0% |
| 10 | 52.2% | 93.1%  | 99.5%  |
| 14 | 5.7%  | 60.9%  | 94.9%  |
| 18 | 3.1%  | 64.1%  | 95.0%  |

**4M before distillation (baseline)**

| Scramble depth | Greedy | Beam 100 | Beam 500 |
|---|---|---|---|
| 6  | 99.0% | 100.0% | 100.0% |
| 8  | 91.0% | 100.0% | 100.0% |
| 10 | 59.0% | 95.9%  | 99.1%  |
| 14 | 9.9%  | 69.7%  | 87.9%  |
| 18 | 6.6%  | 63.7%  | 80.8%  |

Notes:

- "Scramble depth" is the number of random scramble moves, not the optimal solution length. A random scramble often has a shorter true distance because moves cancel or commute. This is also why depth 18 is not harder than depth 14 in some columns.
- With 800 scrambles per depth, rates in the middle of the range carry roughly ±3 points of uncertainty, so differences of 1-2 points are noise. The Beam 32 column comes from a separate run of 800 scrambles from the other columns of the distilled table.
- Beam 100 is the width used by the curriculum's evaluation.
- The distilled 4M model at beam 32 (97.9% at depth 18) beats both other models at beam 100, and matches or beats them at beam 500 with about 15x fewer states searched.
- The 9M model's greedy and small-beam rates are low even though its beam 500 is strong. Its raw policy is rough, and its strength comes from wide search. That is why it works well as a label generator but is not the model to run.
- The released 9M checkpoint was stopped manually at maximum depth 20, before it reached the 90% bar for advancing.
- Solutions are not guaranteed to be shortest.

## Limitations

- Solutions are **not guaranteed to be shortest**.
- The distilled model's greedy rate is 74-79% at depths 14-18. Narrow beams recover most of the rest (about 96-98% at beam 32), and a beam of 100 solves essentially all test scrambles, but this is measured on random scrambles of depth up to 18 and has not been tested on harder inputs such as scrambles without redundant moves.
- The original 4M and 9M models without distillation fail often at moderate depth with narrow beams (greedy 59% and 52% at depth 10), so use the distilled model unless you need the 9M model for generating search labels.
- Wide beams cost compute, especially on CPU. The distilled model reduces this, but a beam of 32-100 is still much slower than greedy.
- The models are much smaller than research systems such as DeepCubeA and have no optimality guarantees.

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

`ExportModel.py` writes `cube_model.onnx` and `cube_model.onnx.data`. Copy both into `viewer/`. The `.onnx` file holds only the graph, and the weights are in the `.data` file, so keep them together. The exported model needs a dynamic batch dimension, because beam search sends hundreds of states per call.

Move order matters. The viewer's move list must match `rubik_cpp.Rubik().action_names` exactly:

```powershell
python -c "import rubik_cpp; print(rubik_cpp.Rubik().action_names)"
```

The trained models are in `models/`, one folder per model: `rubiks_4M`, `rubiks_4M_Distilled` and `rubiks_9M`.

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
| `BEAM_WIDTH` | Beam width at inference. 32-100 is enough for the distilled model; the 9M model needs about 500 |
| `BEAM_MOVE_CAP` | Search horizon per call |
| `PLAY_ON_FAIL` | Moves of the best beam to play when no solution is found |
| `MAX_SOLVE_STEPS` | Total moves before giving up |

## Acknowledgements

- [raylib](https://www.raylib.com/) for rendering
- [ONNX Runtime](https://onnxruntime.ai/) for inference
- The inference port, beam-search closed set, and viewer glue were written with help from Claude (Anthropic), translated from the author's Python beam-search evaluation.
- Inspired by DeepCubeA (McAleer, Agostinelli et al.)

## License

MIT (see `LICENSE`)
