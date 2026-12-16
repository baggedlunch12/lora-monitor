kernel.so: kernel.c
	gcc -O3 -march=native -ffast-math -Wall -shared -fPIC -o $@ $< -lfftw3f -lm

test: kernel.so
	python3 test_dsp.py

.PHONY: test
