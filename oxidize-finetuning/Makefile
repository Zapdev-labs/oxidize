# Native C build. Cargo remains independent.
CC ?= cc
CFLAGS ?= -O3 -march=native -fopenmp -Wall -Wextra
TRAIN := ../oxidize-training
CORE := ../oxidize-c
OPENBLAS ?= $(HOME)/opt/openblas
ifneq ($(wildcard $(OPENBLAS)/lib/libopenblas.a),)
BLAS := -I$(OPENBLAS)/include $(OPENBLAS)/lib/libopenblas.a
else
BLAS := $(shell pkg-config --cflags --libs openblas 2>/dev/null || echo -lopenblas)
endif
-include config.local.mk

.PHONY: all test core
all: bin/oxidize-finetuning bin/bpe

core:
	$(MAKE) -C $(CORE) lib

bin:
	mkdir -p bin

bin/oxidize-finetuning: src/native.c $(TRAIN)/src/train_gpt.c $(CORE)/liboxidize-c.a | bin
	$(CC) $(CFLAGS) -std=c11 -DOX_TRAIN_LIBRARY -I$(CORE)/include -o $@ $^ $(BLAS) -lm -lpthread

$(CORE)/liboxidize-c.a: core
	@:

bin/bpe: $(TRAIN)/tools/bpe.c | bin
	$(CC) $(CFLAGS) -std=c11 -o $@ $<

bin/test-train: $(TRAIN)/tests/test_train.c | bin
	$(CC) $(CFLAGS) -std=c11 -o $@ $<

test: all bin/test-train
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./bin/test-train ./bin/oxidize-finetuning --native
