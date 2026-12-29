CC      ?= gcc
ARCH    := $(shell uname -m)
SIMD_FLAGS := $(if $(filter x86_64,$(ARCH)),-mavx2,)
CFLAGS  ?= -std=c11 -O3 $(SIMD_FLAGS) -Wall -Wextra -Isrc
LDFLAGS ?= -lm

CORE_SRCS := src/ternary_matvec.c src/ternary_simd.c src/tiny_transformer.c src/tlm_io.c
CORE_HDRS := src/ternary_matvec.h src/ternary_simd.h src/tiny_transformer.h src/tlm_io.h

TRAIN := build/nano_ternary_train
CLI   := build/nano_ternary_cli

.PHONY: all train clean

all: $(TRAIN) $(CLI)

$(TRAIN): $(CORE_SRCS) src/train_bitnet.c $(CORE_HDRS)
	@mkdir -p build
	$(CC) $(CFLAGS) $(CORE_SRCS) src/train_bitnet.c -o $(TRAIN) $(LDFLAGS)

$(CLI): $(CORE_SRCS) src/cli_main.c $(CORE_HDRS)
	@mkdir -p build
	$(CC) $(CFLAGS) $(CORE_SRCS) src/cli_main.c -o $(CLI) $(LDFLAGS)

train: $(TRAIN) $(CLI)
	@mkdir -p models
	./$(TRAIN) --vocab data/vocab.txt --train data/train.txt --val data/val.txt \
	           --epochs 35 --lr 0.008 --dim 64 --hidden 128 --layers 2 --heads 4 --kv-heads 1 --seq 32 \
	           --fmt base3 --out models/hound_planner_base3.tlm

clean:
	rm -rf build
