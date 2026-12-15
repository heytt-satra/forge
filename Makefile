ARCH ?= 89
NVCC ?= nvcc
FLAGS = -O3 -std=c++17 -lineinfo -arch=sm_$(ARCH)
RUN ?= runs/tiny

build/forge: training/main.cu $(wildcard */*.cuh)
	mkdir -p build
	$(NVCC) $(FLAGS) $< -o $@

prepare:
	python3 training/prepare.py training/corpus.txt $(RUN)
	cp models/tiny.config $(RUN)/config

train: build/forge prepare
	./build/forge train $(RUN)

check: build/forge prepare
	python3 tests/reference.py $(RUN)

sanitize: build/forge prepare
	compute-sanitizer --tool memcheck --error-exitcode 9 ./build/forge dump $(RUN)

.PHONY: prepare train check sanitize
