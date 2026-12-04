#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "rubik.hpp"

namespace py = pybind11;

PYBIND11_MODULE(rubik_cpp, m) {
    m.doc() = "C++ Rubik's Cube cubie-model engine, exposed to Python";

    py::class_<Rubik>(m, "Rubik")
        .def(py::init<>())
        .def("reset", &Rubik::reset)
        .def("is_solved", &Rubik::isSolved)
        .def("get_state_vector", &Rubik::getStateVector)
        .def("apply_move_name", &Rubik::applyMoveName)
        .def("apply_action_index", &Rubik::applyActionIndex)
        .def("scramble", &Rubik::scramble)
        .def_static("action_names", &Rubik::actionNames)
        // individual moves, exposed directly in case you want fine-grained control
        .def("move_U", &Rubik::moveU)
        .def("move_Uprime", &Rubik::moveUPrime)
        .def("move_U2", &Rubik::moveU2)
        .def("move_D", &Rubik::moveD)
        .def("move_Dprime", &Rubik::moveDPrime)
        .def("move_D2", &Rubik::moveD2)
        .def("move_R", &Rubik::moveR)
        .def("move_Rprime", &Rubik::moveRPrime)
        .def("move_R2", &Rubik::moveR2)
        .def("move_L", &Rubik::moveL)
        .def("move_Lprime", &Rubik::moveLPrime)
        .def("move_L2", &Rubik::moveL2)
        .def("move_F", &Rubik::moveF)
        .def("move_Fprime", &Rubik::moveFPrime)
        .def("move_F2", &Rubik::moveF2)
        .def("move_B", &Rubik::moveB)
        .def("move_Bprime", &Rubik::moveBPrime)
        .def("move_B2", &Rubik::moveB2);
}
