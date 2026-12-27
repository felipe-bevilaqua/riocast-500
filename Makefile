CXX := g++
CXXFLAGS := -O3 -march=native -ffast-math -fopenmp -Wall -Wextra -shared -fPIC -std=c++20

.PHONY: all build run clean

all: build

build: physics/librio_nh_core.so

physics/librio_nh_core.so: physics/rio_nh_core.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

run: build
	PYTHONPATH=. python3 -u run_pipeline.py

clean:
	rm -f physics/librio_nh_core.so
