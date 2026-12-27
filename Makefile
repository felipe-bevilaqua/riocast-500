CXX := g++
CXXFLAGS := -O3 -march=native -ffast-math -fopenmp -Wall -Wextra -shared -fPIC -std=c++20

.PHONY: all build rain nowcast forecast14d run figures clean

all: build

build: physics/librio_nh_core.so

physics/librio_nh_core.so: physics/rio_nh_core.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

rain:
	PYTHONPATH=. python3 -u data/fetch_rain.py

nowcast:
	PYTHONPATH=. python3 -u nowcast/goes_nowcast.py

forecast14d:
	PYTHONPATH=. python3 -u forecast_14d.py

run: build
	PYTHONPATH=. python3 -u run_pipeline.py

figures:
	PYTHONPATH=. python3 -u render_v2_figures.py

clean:
	rm -f physics/librio_nh_core.so
