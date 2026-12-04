from setuptools import setup, Extension
import pybind11

ext_modules = [
    Extension(
        "rubik_cpp",
        ["bindings.cpp"],
        include_dirs=[pybind11.get_include()],
        language="c++",
        extra_compile_args=["-std=c++17"] if not __import__("sys").platform.startswith("win") else ["/std:c++17"],
    ),
]

setup(
    name="rubik_cpp",
    version="0.1",
    ext_modules=ext_modules,
)