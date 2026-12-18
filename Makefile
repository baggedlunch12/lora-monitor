kernel.so: kernel.c
	gcc -O3 -march=native -ffast-math -Wall -shared -fPIC -o $@ $< -lfftw3f -lm

test: kernel.so
	python3 test_dsp.py
	python3 test_decode.py
	python3 test_protocols.py
	python3 test_sdr.py
	python3 test_survey.py
	python3 test_df.py
	python3 test_web.py
	python3 test_pages.py
	python3 test_kraken.py
	python3 test_doa.py

.PHONY: test
