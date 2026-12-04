#include <iostream>
#include <ctime>
#include "rubik.hpp"

using namespace std;

int main(){
    srand(time(0));
    Rubik cube;

    cout << "Initially solved? " << cube.isSolved() << endl;

    cube.moveU(); cube.moveU(); cube.moveU(); cube.moveU();
    cout << "U x4: " << (cube.isSolved() ? "PASS" : "FAIL") << endl;

    cout << "\n--- Scrambling at various depths ---" << endl;
    for (int k = 1; k <= 5; k++) {
        cube.reset();
        vector<string> seq = cube.scramble(k);
        cout << "k=" << k << " | moves: ";
        for (const string& m : seq) cout << m << " ";
        cout << "| solved? " << cube.isSolved() << endl;
    }

    cout << "\nState vector (solved cube after reset): ";
    cube.reset();
    for (int v : cube.getStateVector()) cout << v << " ";
    cout << endl;

    return 0;
}
