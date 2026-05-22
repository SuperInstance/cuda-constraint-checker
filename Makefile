# CUDA Constraint Checker — Production Build System
#
# Targets:
#   make            — build the CUDA benchmark binary
#   make test       — build + run Python differential tests
#   make bench      — build + run benchmarks (1M, 10M, 50M)
#   make profile    — build + run with nvprof (if available)
#   make clean      — remove build artifacts

NVCC        := nvcc
SRC_DIR     := src
INC_DIR     := include
TARGET      := constraint_checker

# Detect best architecture or fall back to common ones
# Try to detect from nvcc, otherwise use sm_75 as safe default
ARCH_FLAGS  := -gencode arch=compute_75,code=sm_75

# CUDA 11.5+ supports sm_80, sm_86
CUDA_MAJOR  := $(shell nvcc --version | grep "release" | sed 's/.*release \([0-9]*\).*/\1/')
CUDA_MINOR  := $(shell nvcc --version | grep "release" | sed 's/.*release [0-9]*\.\([0-9]*\).*/\1/')

ifeq ($(shell [ $(CUDA_MAJOR) -ge 11 ] && echo 1),1)
  ARCH_FLAGS := -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80
endif

# Optimization & warnings
OPT         := -O3 -std=c++14
WARN        := -Xcompiler "-Wall -Wextra"
INCLUDES    := -I$(INC_DIR)

# Source files
CU_SRCS     := $(wildcard $(SRC_DIR)/*.cu)
OBJS        := $(CU_SRCS:$(SRC_DIR)/%.cu=%.o)

# ---------------------------------------------------------------------------
# Build rules
# ---------------------------------------------------------------------------

.PHONY: all test bench profile clean

all: $(TARGET)

$(TARGET): $(CU_SRCS)
	$(NVCC) $(OPT) $(ARCH_FLAGS) $(INCLUDES) -o $@ $^ $(WARN)
	@echo "Built: $@"

%.o: $(SRC_DIR)/%.cu
	$(NVCC) $(OPT) $(ARCH_FLAGS) $(INCLUDES) -dc -o $@ $< $(WARN)

# ---------------------------------------------------------------------------
# Test & benchmark targets
# ---------------------------------------------------------------------------

test: $(TARGET)
	@echo "Running Python differential tests..."
	cd tests && PYTHONPATH=/home/phoenix/.openclaw/workspace/constraint-theory-core python3 test_correctness.py

bench: $(TARGET)
	@echo "Running GPU benchmarks..."
	./$(TARGET) --graphs

profile: $(TARGET)
	@if which nvprof >/dev/null 2>&1; then \
		nvprof ./$(TARGET) constraints --sizes 1000000; \
	else \
		echo "nvprof not available, running standard benchmark..."; \
		./$(TARGET) constraints --sizes 1000000; \
	fi

# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

clean:
	rm -f $(TARGET) *.o *.ptx
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
