#include <raylib.h>
#include "rlgl.h"
#include "rubik.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <deque>
#include <string>
#include <unordered_set>
#include "cubeSolver.cpp"

enum Face { F_U, F_R, F_F, F_D, F_L, F_B };

static const Vector3 FACE_NORMAL[6] = {
    {0, 1, 0}, {1, 0, 0}, {0, 0, 1}, {0, -1, 0}, {-1, 0, 0}, {0, 0, -1}
};
static const Color FACE_COLOR[6] = { WHITE, RED, GREEN, YELLOW, ORANGE, BLUE };

static const Face CORNER_FACES[8][3] = {
    {F_U, F_R, F_F}, {F_U, F_F, F_L}, {F_U, F_L, F_B}, {F_U, F_B, F_R},
    {F_D, F_F, F_R}, {F_D, F_L, F_F}, {F_D, F_B, F_L}, {F_D, F_R, F_B}
};
static const Face EDGE_FACES[12][2] = {
    {F_U, F_R}, {F_U, F_F}, {F_U, F_L}, {F_U, F_B},
    {F_D, F_R}, {F_D, F_F}, {F_D, F_L}, {F_D, F_B},
    {F_F, F_R}, {F_F, F_L}, {F_B, F_L}, {F_B, F_R}
};

static Vector3 v3add(Vector3 a, Vector3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static float   v3dot(Vector3 a, Vector3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

struct Sticker {
    Vector3 cubie;
    Vector3 normal;
    Color   color;
};

static vector<Sticker> buildStickers(const Rubik& cube) {
    vector<Sticker> out;

    for (int slot = 0; slot < 8; slot++) {
        Vector3 pos = {0, 0, 0};
        for (int p = 0; p < 3; p++) pos = v3add(pos, FACE_NORMAL[CORNER_FACES[slot][p]]);

        const CornerCubie& c = cube.corners[slot];
        for (int p = 0; p < 3; p++) {
            int n = (p - c.orientation + 3) % 3;
            out.push_back({pos, FACE_NORMAL[CORNER_FACES[slot][p]],
                           FACE_COLOR[CORNER_FACES[c.id][n]]});
        }
    }

    for (int slot = 0; slot < 12; slot++) {
        Vector3 pos = {0, 0, 0};
        for (int p = 0; p < 2; p++) pos = v3add(pos, FACE_NORMAL[EDGE_FACES[slot][p]]);

        const EdgeCubie& e = cube.edges[slot];
        for (int p = 0; p < 2; p++) {
            int n = (p + e.orientation) % 2;
            out.push_back({pos, FACE_NORMAL[EDGE_FACES[slot][p]],
                           FACE_COLOR[EDGE_FACES[e.id][n]]});
        }
    }

    for (int f = 0; f < 6; f++) out.push_back({FACE_NORMAL[f], FACE_NORMAL[f], FACE_COLOR[f]});
    return out;
}

static void drawRubik(const Rubik& cube, int layerFace, float angle) {
    auto inLayer = [&](Vector3 cubie) {
        return layerFace >= 0 && v3dot(cubie, FACE_NORMAL[layerFace]) > 0.5f;
    };
    auto begin = [&](Vector3 cubie) {
        if (inLayer(cubie)) {
            Vector3 n = FACE_NORMAL[layerFace];
            rlPushMatrix();
            rlRotatef(angle, n.x, n.y, n.z);
        }
    };
    auto end = [&](Vector3 cubie) { if (inLayer(cubie)) rlPopMatrix(); };

    const Color body = {25, 25, 25, 255};

    for (int x = -1; x <= 1; x++)
        for (int y = -1; y <= 1; y++)
            for (int z = -1; z <= 1; z++) {
                if (x == 0 && y == 0 && z == 0) continue;
                Vector3 p = {(float)x, (float)y, (float)z};
                begin(p);
                DrawCube(p, 0.98f, 0.98f, 0.98f, body);
                end(p);
            }

    for (const Sticker& s : buildStickers(cube)) {
        begin(s.cubie);
        Vector3 c = {s.cubie.x + s.normal.x * 0.5f,
                     s.cubie.y + s.normal.y * 0.5f,
                     s.cubie.z + s.normal.z * 0.5f};
        float w = (s.normal.x != 0) ? 0.04f : 0.86f;
        float h = (s.normal.y != 0) ? 0.04f : 0.86f;
        float l = (s.normal.z != 0) ? 0.04f : 0.86f;
        DrawCube(c, w, h, l, s.color);
        end(s.cubie);
    }
}

static const vector<string>& ACTION_NAMES = Rubik::actionNames();

static const int BEAM_WIDTH    = 500;   // training gate was 100; 500 is inference margin
static const int BEAM_MOVE_CAP = 40;
static const int PLAY_ON_FAIL  = 8;     // moves of best beam committed when no solution found

struct Anim {
    bool   active = false;
    string name;
    int    face = 0;
    float  dir = 1, turns = 1, t = 0;
};

int main() {
    CubeSolverNet net(L"cube_model.onnx");
    string status;
    bool solving = false;
    int  solveSteps = 0;
    const int MAX_SOLVE_STEPS = 100;
    std::unordered_set<uint64_t> realVisited;   // states the real cube has been in this solve
    srand((unsigned)time(nullptr));

    InitWindow(900, 700, "Rubik's cube viewer");
    SetTargetFPS(60);

    Rubik cube;
    deque<string> queue;
    Anim anim;

    Camera3D camera = {0};
    camera.target = {0, 0, 0};
    camera.up = {0, 1, 0};
    camera.fovy = 45.0f;
    camera.projection = CAMERA_PERSPECTIVE;
    float yaw = 0.8f, pitch = 0.5f, dist = 9.0f;

    string name;
    Rectangle textBox     = {10, 90, 80, 40};
    Rectangle solveButton = {10, 145, 120, 40};
    bool mouseOnText = false;
    int framesCounter = 0;

    const float SPEED_MIN = 0.25f, SPEED_MAX = 5.0f;
    float speed = 1.0f;
    bool draggingSlider = false;
    Rectangle slider    = {10, 222, 160, 8};
    Rectangle sliderHit = {4, 212, 172, 28};

    while (!WindowShouldClose()) {
        Vector2 mouse = GetMousePosition();
        mouseOnText = CheckCollisionPointRec(mouse, textBox);
        bool overSolve = CheckCollisionPointRec(mouse, solveButton);
        bool overSlider = CheckCollisionPointRec(mouse, sliderHit);

        if (overSlider && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) draggingSlider = true;
        if (!IsMouseButtonDown(MOUSE_BUTTON_LEFT)) draggingSlider = false;
        if (draggingSlider) {
            float f = (mouse.x - slider.x) / slider.width;
            if (f < 0) f = 0;
            if (f > 1) f = 1;
            speed = SPEED_MIN + f * (SPEED_MAX - SPEED_MIN);
        }

        if (mouseOnText) {
            SetMouseCursor(MOUSE_CURSOR_IBEAM);
            int key = GetCharPressed();
            while (key > 0) {
                if (key >= '0' && key <= '9' && name.size() < 2)
                    name.push_back((char)key);
                key = GetCharPressed();
            }
            if (IsKeyPressed(KEY_BACKSPACE) && !name.empty())
                name.pop_back();
            framesCounter++;
        } else {
            framesCounter = 0;
            SetMouseCursor((overSolve || overSlider || draggingSlider) ? MOUSE_CURSOR_POINTING_HAND
                                                                       : MOUSE_CURSOR_DEFAULT);
        }

        // ---- solve button ----
        if (overSolve && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
            if (solving) { solving = false; queue.clear(); status = "stopped"; }
            else if (cube.isSolved()) status = "already solved";
            else {
                solving = true; solveSteps = 0;
                realVisited.clear();
                status = "solving...";
            }
        }

        if (IsMouseButtonDown(MOUSE_BUTTON_LEFT) && !mouseOnText && !overSolve
            && !overSlider && !draggingSlider) {
            Vector2 d = GetMouseDelta();
            yaw -= d.x * 0.01f;
            pitch += d.y * 0.01f;
            if (pitch > 1.5f) pitch = 1.5f;
            if (pitch < -1.5f) pitch = -1.5f;
        }
        dist -= GetMouseWheelMove() * 0.5f;
        if (dist < 5) dist = 5;
        if (dist > 20) dist = 20;
        camera.position = {dist * cosf(pitch) * sinf(yaw),
                           dist * sinf(pitch),
                           dist * cosf(pitch) * cosf(yaw)};

        bool shift = IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT);
        for (const char* p = "UDRLFB"; *p; p++)
            if (IsKeyPressed(*p)) queue.push_back(string(1, *p) + (shift ? "'" : ""));

        if (IsKeyPressed(KEY_SPACE)) {
            int count = name.empty() ? 20 : stoi(name);
            Rubik tmp;
            solving = false;
            realVisited.clear();
            status.clear();
            for (auto& m : tmp.scramble(count)) queue.push_back(m);
        }
        if (IsKeyPressed(KEY_ENTER)) {
            cube.reset(); queue.clear(); anim.active = false;
            status.clear(); solving = false;
            realVisited.clear();
        }

        // ---- beam-search agent with closed set ----
        if (solving && !anim.active && queue.empty()) {
            if (cube.isSolved()) {
                solving = false;
                status = "solved in " + to_string(solveSteps) + " moves";
            } else if (solveSteps >= MAX_SOLVE_STEPS) {
                solving = false;
                status = "gave up after " + to_string(MAX_SOLVE_STEPS) + " moves";
            } else {
                realVisited.insert(CubeSolverNet::hash_state(cube.getStateVector()));
                CubeSolverNet::Result r =
                    net.beam_search(cube, BEAM_WIDTH, BEAM_MOVE_CAP, &realVisited);

                if (r.solved) {
                    for (int a : r.path) queue.push_back(ACTION_NAMES[a]);
                    solveSteps += (int)r.path.size();
                    status = "solution found (" + to_string(r.path.size()) + " moves)";
                } else if (r.path.empty()) {
                    // boxed in: every neighbour already visited -> random kick
                    int a = rand() % 12;
                    queue.push_back(ACTION_NAMES[a]);
                    Rubik sim = cube;
                    sim.applyMoveName(ACTION_NAMES[a]);
                    realVisited.insert(CubeSolverNet::hash_state(sim.getStateVector()));
                    solveSteps++;
                    status = "stuck, random kick";
                } else {
                    Rubik sim = cube;
                    int n = std::min((int)r.path.size(), PLAY_ON_FAIL);
                    for (int i = 0; i < n; ++i) {
                        queue.push_back(ACTION_NAMES[r.path[i]]);
                        sim.applyMoveName(ACTION_NAMES[r.path[i]]);
                        realVisited.insert(CubeSolverNet::hash_state(sim.getStateVector()));
                    }
                    solveSteps += n;
                    status = "searching... (" + to_string(solveSteps) + " moves)";
                }
            }
        }

        if (!anim.active && !queue.empty()) {
            anim.name = queue.front();
            queue.pop_front();
            anim.face = (int)string("URFDLB").find(anim.name[0]);
            char mod = anim.name.size() > 1 ? anim.name[1] : ' ';
            anim.dir = (mod == '\'') ? -1.0f : 1.0f;
            anim.turns = (mod == '2') ? 2.0f : 1.0f;
            anim.t = 0;
            anim.active = true;
        }

        float angle = 0;
        if (anim.active) {
            anim.t += GetFrameTime() * (3.0f + (float)queue.size()) * speed;
            if (anim.t >= 1.0f) {
                cube.applyMoveName(anim.name);
                anim.active = false;
            } else {
                float e = anim.t * anim.t * (3 - 2 * anim.t);
                angle = e * 90.0f * anim.turns * anim.dir;
            }
        }

        BeginDrawing();
            ClearBackground({40, 44, 52, 255});
            BeginMode3D(camera);
                drawRubik(cube, anim.active ? anim.face : -1, angle);
            EndMode3D();

            DrawText(cube.isSolved() ? "SOLVED" : "not solved", 10, 10, 24,
                     cube.isSolved() ? GREEN : LIGHTGRAY);
            DrawText(TextFormat("queued: %d", (int)queue.size()), 10, 40, 18, LIGHTGRAY);
            DrawText("U D R L F B (+SHIFT = prime)   SPACE scramble   ENTER reset",
                     10, 670, 18, LIGHTGRAY);

            DrawText("scramble length (default 20)", 10, 70, 14, LIGHTGRAY);
            DrawRectangleRec(textBox, LIGHTGRAY);
            DrawRectangleLines((int)textBox.x, (int)textBox.y, (int)textBox.width,
                               (int)textBox.height, mouseOnText ? RED : DARKGRAY);
            DrawText(name.c_str(), (int)textBox.x + 8, (int)textBox.y + 6, 28, MAROON);
            if (mouseOnText && name.size() < 2 && ((framesCounter / 20) % 2) == 0)
                DrawText("_", (int)textBox.x + 10 + MeasureText(name.c_str(), 28),
                         (int)textBox.y + 8, 28, MAROON);

            Color btn = overSolve ? (IsMouseButtonDown(MOUSE_BUTTON_LEFT) ? DARKGREEN : GREEN)
                                  : (solving ? ORANGE : LIME);
            DrawRectangleRec(solveButton, btn);
            DrawRectangleLines((int)solveButton.x, (int)solveButton.y,
                               (int)solveButton.width, (int)solveButton.height, DARKGRAY);
            const char* label = solving ? "STOP" : "SOLVE";
            int tw = MeasureText(label, 24);
            DrawText(label,
                     (int)(solveButton.x + (solveButton.width - tw) / 2),
                     (int)(solveButton.y + (solveButton.height - 24) / 2), 24, BLACK);

            float sf = (speed - SPEED_MIN) / (SPEED_MAX - SPEED_MIN);
            DrawText(TextFormat("speed: %.2fx", speed), 10, 198, 14, LIGHTGRAY);
            DrawRectangleRec(slider, DARKGRAY);
            DrawRectangle((int)slider.x, (int)slider.y, (int)(slider.width * sf),
                          (int)slider.height, LIME);
            DrawCircle((int)(slider.x + slider.width * sf), (int)(slider.y + slider.height / 2),
                       9, (overSlider || draggingSlider) ? WHITE : LIGHTGRAY);

            DrawText(status.c_str(), 10, 250, 16, ORANGE);
            DrawText(TextFormat("beam %d", BEAM_WIDTH), 10, 270, 14, LIGHTGRAY);
        EndDrawing();
    }

    CloseWindow();
    return 0;
}
