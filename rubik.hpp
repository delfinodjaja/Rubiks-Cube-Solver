#pragma once
#include <vector>
#include <string>
#include <cstdlib>

using namespace std;

enum CornerSlot {
    URF = 0, UFL = 1, ULB = 2, UBR = 3,
    DFR = 4, DLF = 5, DBL = 6, DRB = 7
};

enum EdgeSlot {
    UR = 0, UF = 1, UL = 2, UB = 3,
    DR = 4, DF = 5, DL = 6, DB = 7,
    FR = 8, FL = 9, BL = 10, BR = 11
};

struct CornerCubie {
    int id;          // which physical piece this is (0-7)
    int orientation; // 0 = correct, 1 = clockwise twist, 2 = counter-clockwise
};

struct EdgeCubie {
    int id;          // which physical piece this is (0-11)
    int orientation; // 0 = correct, 1 = flipped
};

class Rubik {
public:
    vector<CornerCubie> corners; // size 8 — corners[i] = what's sitting in slot i
    vector<EdgeCubie> edges;     // size 12 — edges[i] = what's sitting in slot i

    Rubik() : corners{
        {0,0}, {1,0}, {2,0}, {3,0}, {4,0}, {5,0}, {6,0}, {7,0}
    }, edges{
        {0,0}, {1,0}, {2,0}, {3,0}, {4,0}, {5,0}, {6,0}, {7,0}, {8,0}, {9,0}, {10,0}, {11,0}
    } {}

    bool isSolved() const {
        for (int i = 0; i < (int)corners.size(); i++) {
            if (corners[i].id == i && corners[i].orientation == 0) continue;
            else return false;
        }
        for (int i = 0; i < (int)edges.size(); i++) {
            if (edges[i].id == i && edges[i].orientation == 0) continue;
            else return false;
        }
        return true;
    }

    // --- generic cycle helpers ---
    void cycleCorners(int a, int b, int c, int d, int twist) {
        CornerCubie temp = corners[d];
        corners[d] = corners[c];
        corners[c] = corners[b];
        corners[b] = corners[a];
        corners[a] = temp;

        corners[a].orientation = (corners[a].orientation + twist) % 3;
        corners[b].orientation = (corners[b].orientation + twist) % 3;
        corners[c].orientation = (corners[c].orientation + twist) % 3;
        corners[d].orientation = (corners[d].orientation + twist) % 3;
    }

    void cycleEdges(int a, int b, int c, int d, int flip) {
        EdgeCubie temp = edges[d];
        edges[d] = edges[c];
        edges[c] = edges[b];
        edges[b] = edges[a];
        edges[a] = temp;

        edges[a].orientation = (edges[a].orientation + flip) % 2;
        edges[b].orientation = (edges[b].orientation + flip) % 2;
        edges[c].orientation = (edges[c].orientation + flip) % 2;
        edges[d].orientation = (edges[d].orientation + flip) % 2;
    }

    // --- base moves ---
    void moveU() {
        cycleCorners(URF, UBR, ULB, UFL, 0);
        cycleEdges(UR, UB, UL, UF, 0);
    }

    void moveD() {
        cycleCorners(DFR, DLF, DBL, DRB, 0);
        cycleEdges(DR, DF, DL, DB, 0);
    }

    void moveR() {
        cycleCorners(URF, DFR, DRB, UBR, 0);
        corners[URF].orientation = (corners[URF].orientation + 2) % 3;
        corners[DFR].orientation = (corners[DFR].orientation + 1) % 3;
        corners[DRB].orientation = (corners[DRB].orientation + 2) % 3;
        corners[UBR].orientation = (corners[UBR].orientation + 1) % 3;
        cycleEdges(UR, FR, DR, BR, 0);
    }

    void moveL() {
        cycleCorners(UFL, ULB, DBL, DLF, 0);
        corners[UFL].orientation = (corners[UFL].orientation + 1) % 3;
        corners[ULB].orientation = (corners[ULB].orientation + 2) % 3;
        corners[DBL].orientation = (corners[DBL].orientation + 1) % 3;
        corners[DLF].orientation = (corners[DLF].orientation + 2) % 3;
        cycleEdges(UL, BL, DL, FL, 0);
    }

    void moveF() {
        cycleCorners(URF, UFL, DLF, DFR, 0);
        corners[URF].orientation = (corners[URF].orientation + 1) % 3;
        corners[UFL].orientation = (corners[UFL].orientation + 2) % 3;
        corners[DLF].orientation = (corners[DLF].orientation + 1) % 3;
        corners[DFR].orientation = (corners[DFR].orientation + 2) % 3;
        cycleEdges(UF, FL, DF, FR, 1);
    }

    void moveB() {
        cycleCorners(ULB, UBR, DRB, DBL, 0);
        corners[ULB].orientation = (corners[ULB].orientation + 1) % 3;
        corners[UBR].orientation = (corners[UBR].orientation + 2) % 3;
        corners[DRB].orientation = (corners[DRB].orientation + 1) % 3;
        corners[DBL].orientation = (corners[DBL].orientation + 2) % 3;
        cycleEdges(UB, BR, DB, BL, 1);
    }

    // --- primes and doubles ---
    void moveUPrime() { moveU(); moveU(); moveU(); }
    void moveU2()     { moveU(); moveU(); }
    void moveDPrime() { moveD(); moveD(); moveD(); }
    void moveD2()     { moveD(); moveD(); }
    void moveRPrime() { moveR(); moveR(); moveR(); }
    void moveR2()     { moveR(); moveR(); }
    void moveLPrime() { moveL(); moveL(); moveL(); }
    void moveL2()     { moveL(); moveL(); }
    void moveFPrime() { moveF(); moveF(); moveF(); }
    void moveF2()     { moveF(); moveF(); }
    void moveBPrime() { moveB(); moveB(); moveB(); }
    void moveB2()     { moveB(); moveB(); }

    // Applies one move by name, e.g. "U", "U'", "U2", "R", "R'", "R2", ...
    void applyMoveName(const string& name) {
        char face = name[0];
        char modifier = name.size() > 1 ? name[1] : ' ';

        switch (face) {
            case 'U':
                if (modifier == '\'') moveUPrime();
                else if (modifier == '2') moveU2();
                else moveU();
                break;
            case 'D':
                if (modifier == '\'') moveDPrime();
                else if (modifier == '2') moveD2();
                else moveD();
                break;
            case 'R':
                if (modifier == '\'') moveRPrime();
                else if (modifier == '2') moveR2();
                else moveR();
                break;
            case 'L':
                if (modifier == '\'') moveLPrime();
                else if (modifier == '2') moveL2();
                else moveL();
                break;
            case 'F':
                if (modifier == '\'') moveFPrime();
                else if (modifier == '2') moveF2();
                else moveF();
                break;
            case 'B':
                if (modifier == '\'') moveBPrime();
                else if (modifier == '2') moveB2();
                else moveB();
                break;
            default:
                break; // silently ignore unknown moves
        }
    }

    // --- RL-facing helpers ---

    // Fixed list of the 12 single-turn actions (no doubles), for a DQN action space.
    // Index in this list == the action index your network should output.
    static const vector<string>& actionNames() {
        static const vector<string> names = {
            "U", "U'", "D", "D'", "R", "R'", "L", "L'", "F", "F'", "B", "B'"
        };
        return names;
    }

    // Apply an action by its index into actionNames(). This is what your DQN
    // step function will call after argmax-ing (or epsilon-greedy sampling) the Q-values.
    void applyActionIndex(int actionIndex) {
        applyMoveName(actionNames()[actionIndex]);
    }

    // Flat integer state: [corner0_id, corner0_orient, corner1_id, corner1_orient, ...,
    //                       edge0_id, edge0_orient, ...]
    // Length = 8*2 + 12*2 = 40. One-hot encode this on the Python side before feeding a network.
    vector<int> getStateVector() const {
        vector<int> state;
        state.reserve(40);
        for (const auto& c : corners) {
            state.push_back(c.id);
            state.push_back(c.orientation);
        }
        for (const auto& e : edges) {
            state.push_back(e.id);
            state.push_back(e.orientation);
        }
        return state;
    }

    // Scrambles the cube with exactly `count` random moves, using the FULL move set
    // (all 6 faces × {normal, prime, double} = 18 possible moves per step).
    // This is independent from actionNames()/applyActionIndex(), which stays
    // restricted to the 12 single-turn moves for the DQN action space.
    // Returns the move sequence used, so it can be printed/replayed/reversed.
    vector<string> scramble(int count) {
        static const string faces[6] = {"U", "D", "R", "L", "F", "B"};
        static const string modifiers[3] = {"", "'", "2"};

        vector<string> sequence;
        string lastFace = ""; // avoid immediately repeating the same face twice in a row

        for (int i = 0; i < count; i++) {
            string face;
            do {
                face = faces[rand() % 6];
            } while (face == lastFace);
            lastFace = face;

            string mod = modifiers[rand() % 3];
            string move = face + mod;

            sequence.push_back(move);
            applyMoveName(move);
        }
        return sequence;
    }

    void reset() {
        for (int i = 0; i < 8; i++) {
            corners[i].id = i;
            corners[i].orientation = 0;
        }
        for (int i = 0; i < 12; i++) {
            edges[i].id = i;
            edges[i].orientation = 0;
        }
    }
};
