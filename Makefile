CC       = clang
CPUFLAGS ?= -mcpu=native
CFLAGS   = -std=c11 -O3 $(CPUFLAGS) \
           -fno-math-errno -fno-trapping-math -Wall -Wextra -Wno-unused-function -Iinclude
LDFLAGS  = -pthread -lm

CORE_SRCS = src/q4_quant_tables.c \
            src/q4_quant_neon.c \
            src/q4_thread.c \
            src/q4_engram.c \
            src/q4_tokenizer.c \
            src/q4_model.c

CORE_OBJS = $(CORE_SRCS:.c=.o)

.PHONY: all test clean

all: qwen4

qwen4: $(CORE_OBJS) src/main.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_suite: $(CORE_OBJS) tests/test_suite.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test: test_suite
	./test_suite

%.o: %.c include/q4_format.h include/q4_quant.h include/q4_thread.h include/q4_engram.h include/q4_tokenizer.h include/q4_model.h
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f $(CORE_OBJS) src/main.o tests/test_suite.o qwen4 test_suite
