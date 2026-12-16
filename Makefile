.PHONY: test lint check simulate lib compile nccl clean

test:
	python3 -m unittest discover -s tests

lint:
	ruff check sparknet tests benchmarks examples

check: lint test
	git diff --check

simulate:
	mkdir -p build && $(CC) -O1 -g -std=gnu11 -Wall -Wextra -Werror -fsanitize=address,undefined -pthread \
	  -Itests/oneshot_sim tests/oneshot_sim/simulate.c -o build/simulate && build/simulate

lib:
	mkdir -p build
	$(CC) -O2 -std=gnu11 -Wall -Wextra -Werror -fPIC -c sparknet/oneshot/_roce_proxy.c -o build/sparknet_roce_proxy.o
	$(CC) -shared build/sparknet_roce_proxy.o -o build/libsparknet_roce.so -libverbs -lpthread
	$(AR) rcs build/libsparknet_roce.a build/sparknet_roce_proxy.o

compile:
	python3 -m compileall -q sparknet tests benchmarks examples

nccl:
	scripts/build-nccl.sh build/nccl

clean:
	rm -rf build .work
