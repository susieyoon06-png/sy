MJ = ../mujoco-4.1.0
ugv: main.c
	$(CC) -Wall -Wextra -O2 -I$(MJ)/include $< -L$(MJ)/lib -Wl,-rpath,'$$ORIGIN/$(MJ)/lib' -lmujoco -lSDL2 -lm -o $@
test: ugv
	./ugv --test
.PHONY: test
