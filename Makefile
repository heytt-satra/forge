ARCH ?= 89
NVCC ?= nvcc
FLAGS = -O3 -std=c++17 -lineinfo -arch=sm_$(ARCH)
RUN ?= runs/tiny

build/forge: training/main.cu $(wildcard */*.cuh)
	mkdir -p build
	$(NVCC) $(FLAGS) --default-stream per-thread $< -o $@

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

primitives:
	mkdir -p build
	$(NVCC) $(FLAGS) tests/primitives.cu -o build/primitives
	./build/primitives

bench:
	mkdir -p build
	$(NVCC) $(FLAGS) benchmarks/gemm.cu -lcublas -o build/bench
	./build/bench > build/timing.csv
	python3 benchmarks/compare.py build/timing.csv $(BASELINE)

.PHONY: primitives bench

gateway: build/forge
	go build -o build/gateway ./control-plane
ui:
	cd dashboard && npm ci && npm run build
serve: gateway ui
	./build/gateway
.PHONY: gateway ui serve
