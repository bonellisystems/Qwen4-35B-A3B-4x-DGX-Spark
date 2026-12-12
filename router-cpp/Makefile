CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++20 -mcpu=native -Wall -Wextra -Wpedantic -pthread
TARGET   := qwen4_router_cpp
BENCH    := bench_sse_256
SRC      := qwen4_router_cpp.cpp

.PHONY: all clean test bench

all: $(TARGET) $(BENCH)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BENCH): bench_sse_256.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f $(TARGET) $(BENCH)

test: $(TARGET)
	python3 test_router_cpp.py --binary ./$(TARGET)
