CXX       ?= g++
CXXFLAGS  ?= -O3 -std=c++20 -mcpu=native -Wall -Wextra -Wpedantic -pthread
LDFLAGS   ?= -libverbs
CUDA_ROOT ?= /usr/local/cuda

TARGETS   := kv_rdma_transfer kv_rdma_daemon test_1p3d_policy
CUDA_BINS := kv_rdma_daemon_cuda gb10_mr_probe

.PHONY: all cuda test clean

all: $(TARGETS)

kv_rdma_transfer: kv_rdma_transfer.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

kv_rdma_daemon: kv_rdma_daemon.cpp kv_wire_protocol.hpp
	$(CXX) $(CXXFLAGS) -o $@ kv_rdma_daemon.cpp $(LDFLAGS)

test_1p3d_policy: test_1p3d_policy.cpp kv_wire_protocol.hpp router_1p3d_policy.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_1p3d_policy.cpp

cuda: $(CUDA_BINS)

kv_rdma_daemon_cuda: kv_rdma_daemon.cpp kv_wire_protocol.hpp
	$(CXX) $(CXXFLAGS) -DRDMA_WITH_CUDA -I$(CUDA_ROOT)/include -L$(CUDA_ROOT)/lib64 \
		-Wl,-rpath,$(CUDA_ROOT)/lib64 -o $@ kv_rdma_daemon.cpp $(LDFLAGS) -lcudart

gb10_mr_probe: gb10_mr_probe.cpp
	$(CXX) $(CXXFLAGS) -I$(CUDA_ROOT)/include -L$(CUDA_ROOT)/lib64 \
		-Wl,-rpath,$(CUDA_ROOT)/lib64 -o $@ $< $(LDFLAGS) -lcudart -lcuda

test: kv_rdma_daemon test_1p3d_policy
	./test_1p3d_policy
	python3 test_1p3d_handoff.py

clean:
	rm -f $(TARGETS) $(CUDA_BINS)
