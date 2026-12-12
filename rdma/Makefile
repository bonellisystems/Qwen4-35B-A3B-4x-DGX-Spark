CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++20 -mcpu=native -Wall -Wextra -Wpedantic -pthread
LDFLAGS  ?= -libverbs
TARGET   := kv_rdma_transfer
SRC      := kv_rdma_transfer.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f $(TARGET)
