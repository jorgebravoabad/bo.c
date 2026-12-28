CFLAGS ?= -std=c99 -O2 -Wall -Wextra -pedantic

bo: bo.c
	$(CC) $(CFLAGS) -o $@ bo.c -lm

sanitize: bo.c
	$(CC) -std=c99 -O1 -g -fsanitize=address,undefined -o bo_san bo.c -lm

clean:
	rm -f bo bo_san

.PHONY: clean sanitize
