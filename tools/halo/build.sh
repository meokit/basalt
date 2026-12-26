#!/usr/bin/env bash
set -eu
llama=${LLAMA_DIR:-$HOME/llama.cpp}
case "$1" in
latency) "${CXX:-c++}" -std=c++17 -O3 latency.cpp -o latency ;;
resident-test) /opt/rocm/bin/hipcc -O3 -std=c++17 -Wl,-rpath,/opt/rocm/lib --offload-arch=gfx1151 -I"$llama/ggml/src" resident_test.hip -o resident-test ;;
worker-dma)
    /opt/rocm/bin/hipcc -O3 -std=c++17 -Wl,-rpath,/opt/rocm/lib --offload-arch=gfx1151 -DHALO_ZC -I"${STRIX_RDMA_DIR:-$HOME/repos/dsx-usb4/strix-rdma}/tools/pingpong" -I"$llama/ggml/src" worker.hip -o halo-worker ;;
worker)
    /opt/rocm/bin/hipcc -O3 -std=c++17 -Wl,-rpath,/opt/rocm/lib --offload-arch=gfx1151 -I"$llama/ggml/src" worker.hip -o halo-worker ;;
balance-test)
    "${CXX:-c++}" -O2 -std=c++17 balance_test.cpp -o halo-balance-test && ./halo-balance-test ;;
profile)
    /opt/rocm/bin/hipcc -O3 -std=c++17 -Wl,-rpath,/opt/rocm/lib --offload-arch=gfx1151 -I"$llama/ggml/src" profile.hip -o halo-profile ;;
io-test)
    /opt/rocm/bin/hipcc -O3 -std=c++17 -Wl,-rpath,/opt/rocm/lib --offload-arch=gfx1151 -I"$llama/ggml/src" io_test.hip -o halo-io-test ;;
check)
    lib="$llama/build/bin"
    g++ -O3 -std=c++17 -I"$llama/ggml/include" check.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml-base -o halo-check ;;
*) exit 2 ;;
esac
