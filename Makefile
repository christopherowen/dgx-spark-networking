.PHONY: test test-c lint check simulate lib install compile nccl clean

PREFIX ?= /usr/local
VERSION := $(shell python3 -c "import sparknet; print(sparknet.__version__)" 2>/dev/null || echo 0.8.0)

test:
	python3 -m unittest discover -s tests

test-c:
	mkdir -p build
	$(CC) -O1 -g -std=gnu11 -Wall -Wextra -Werror -fsanitize=address,undefined -Iinclude \
	  -c sparknet/oneshot/_roce_config.c -o build/test_roce_config.o
	$(CXX) -O1 -g -std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined -DSPARKNET_TEST_STUBS -Iinclude \
	  tests/test_c_api.cpp build/test_roce_config.o -o build/test_c_api
	build/test_c_api

lint:
	ruff check sparknet tests benchmarks examples

check: lint test test-c
	git diff --check

simulate:
	mkdir -p build && $(CC) -O1 -g -std=gnu11 -Wall -Wextra -Werror -fsanitize=address,undefined -pthread \
	  -Iinclude -Itests/oneshot_sim tests/oneshot_sim/simulate.c sparknet/oneshot/_roce_config.c -o build/simulate
	build/simulate mesh & mesh=$$!; \
	  build/simulate oneshot || { failed=$$?; kill $$mesh; wait $$mesh; exit $$failed; }; wait $$mesh

lib:
	mkdir -p build
	$(CC) -O2 -std=gnu11 -Wall -Wextra -Werror -fPIC -Iinclude -c sparknet/oneshot/_roce_proxy.c -o build/sparknet_roce_proxy.o
	$(CC) -O2 -std=gnu11 -Wall -Wextra -Werror -fPIC -Iinclude -c sparknet/oneshot/_roce_config.c -o build/sparknet_roce_config.o
	$(CC) -shared build/sparknet_roce_proxy.o build/sparknet_roce_config.o -o build/libsparknet_roce.so -libverbs -lpthread
	$(AR) rcs build/libsparknet_roce.a build/sparknet_roce_proxy.o build/sparknet_roce_config.o
	printf 'prefix=%s\nexec_prefix=$${prefix}\nlibdir=$${exec_prefix}/lib\nincludedir=$${prefix}/include\n\nName: sparknet-roce\nDescription: dgx-spark-networking switchless RoCE collectives and Direct-MR mesh library\nVersion: %s\nLibs: -L$${libdir} -lsparknet_roce -libverbs -lpthread\nCflags: -I$${includedir}\n' '$(PREFIX)' '$(VERSION)' > build/sparknet-roce.pc

install: lib
	install -d $(DESTDIR)$(PREFIX)/include $(DESTDIR)$(PREFIX)/lib/pkgconfig
	install -m 644 include/sparknet.h include/sparknet.hpp include/sparknet_version.h \
	  include/sparknet_config.h include/sparknet_roce_proxy.h include/sparknet_roce_mesh.h \
	  include/sparknet_roce_device.cuh $(DESTDIR)$(PREFIX)/include/
	install -m 755 build/libsparknet_roce.so $(DESTDIR)$(PREFIX)/lib/
	install -m 644 build/libsparknet_roce.a $(DESTDIR)$(PREFIX)/lib/
	install -m 644 build/sparknet-roce.pc $(DESTDIR)$(PREFIX)/lib/pkgconfig/

compile:
	python3 -m compileall -q sparknet tests benchmarks examples

nccl:
	scripts/build-nccl.sh build/nccl

clean:
	rm -rf build .work
