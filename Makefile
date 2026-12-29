BUILD_REL  ?= build_release
BUILD_TSAN ?= build_tsan
OUT_DIR    ?= results
TRIALS     ?= 5
JOBS       ?= $(shell nproc 2>/dev/null || echo 4)

.PHONY: all build build-tsan test tsan bench gbench plots clean

all: build

build:
	cmake -B $(BUILD_REL) -DCMAKE_BUILD_TYPE=Release -DENABLE_TSAN=OFF -DENABLE_GBENCH=ON
	cmake --build $(BUILD_REL) -j$(JOBS)

build-tsan:
	cmake -B $(BUILD_TSAN) -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_TSAN=ON -DENABLE_GBENCH=OFF
	cmake --build $(BUILD_TSAN) --target test_correctness -j$(JOBS)

test: build
	mkdir -p $(OUT_DIR)
	./$(BUILD_REL)/test_correctness $(OUT_DIR)/correctness_report.csv

tsan: build-tsan
	TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" ./$(BUILD_TSAN)/test_correctness

bench: build
	mkdir -p $(OUT_DIR)
	./$(BUILD_REL)/bench_suite --exp all --trials $(TRIALS) --out $(OUT_DIR)

gbench: build
	@if [ -x "./$(BUILD_REL)/bench_google" ]; then \
		mkdir -p $(OUT_DIR); \
		./$(BUILD_REL)/bench_google --benchmark_min_time=0.05s --benchmark_out=$(OUT_DIR)/gbench_results.json --benchmark_out_format=json; \
	else \
		echo "bench_google target was not built (reconfigure with -DFETCH_GBENCH=ON if needed)."; \
	fi

plots:
	python3 scripts/generate_plots.py $(OUT_DIR)

clean:
	rm -rf $(BUILD_REL) $(BUILD_TSAN)
