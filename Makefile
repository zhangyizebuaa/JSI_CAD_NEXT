CUDA_PATH       ?= /usr/local/cuda-12.5
CUDA_INC_PATH   ?= $(CUDA_PATH)/include
CUDA_BIN_PATH   ?= $(CUDA_PATH)/bin

NVCC_CXXFLAGS ?= -I include/ -I src/

NVCC            ?= $(CUDA_BIN_PATH)/nvcc $(NVCC_CXXFLAGS)

all: build/test_eval build/test_intersect build/test_dist

prepare:
	@mkdir -p build

build/data_i11.o: include/nurbs_data.hpp examples/data/inter_case1-1_data.cu | prepare
	$(NVCC) -c examples/data/inter_case1-1_data.cu -o build/data_i11.o

build/data_i12.o: include/nurbs_data.hpp examples/data/inter_case1-2_data.cu | prepare
	$(NVCC) -c examples/data/inter_case1-2_data.cu -o build/data_i12.o

build/data_i21.o: include/nurbs_data.hpp examples/data/inter_case2-1_data.cu | prepare
	$(NVCC) -c examples/data/inter_case2-1_data.cu -o build/data_i21.o

build/data_i22.o: include/nurbs_data.hpp examples/data/inter_case2-2_data.cu | prepare
	$(NVCC) -c examples/data/inter_case2-2_data.cu -o build/data_i22.o

build/data_d1.o: include/nurbs_data.hpp examples/data/dist_case1.cu | prepare
	$(NVCC) -c examples/data/dist_case1.cu -o build/data_d1.o

build/data_d2.o: include/nurbs_data.hpp examples/data/dist_case2.cu | prepare
	$(NVCC) -c examples/data/dist_case2.cu -o build/data_d2.o

build/common.o: src/common/common.cu src/common/common.cuh | prepare
	$(NVCC) -c src/common/common.cu -o build/common.o

build/evaluation.o: src/evaluation/evaluation.cu src/evaluation/evaluation.cuh src/common/common.cuh | prepare
	$(NVCC) -c src/evaluation/evaluation.cu -o build/evaluation.o

build/distance_analysis.o: src/distance_analysis/distance_analysis.cu src/distance_analysis/distance_analysis.cuh src/evaluation/evaluation.cuh src/common/common.cuh | prepare
	$(NVCC) -c src/distance_analysis/distance_analysis.cu -o build/distance_analysis.o

build/intersection.o: src/intersection/intersection.cu src/intersection/intersection.cuh src/evaluation/evaluation.cuh src/common/common.cuh | prepare
	$(NVCC) -c src/intersection/intersection.cu -o build/intersection.o

lib: build/common.o build/evaluation.o build/distance_analysis.o build/intersection.o

data: build/data_i11.o build/data_i12.o build/data_i21.o build/data_i22.o build/data_d1.o build/data_d2.o

build/test_dist: lib data examples/distance_analysis_example.cu include/nurbs_data.hpp include/jsi_cad.hpp
	$(NVCC) examples/distance_analysis_example.cu build/common.o build/evaluation.o build/distance_analysis.o build/intersection.o build/data_d1.o build/data_d2.o -o build/test_dist

run_dist: build/test_dist
	CUDA_MODULE_LOADING=EAGER CUDA_FORCE_PRELOAD_LIBRARIES=1 ./build/test_dist

build/test_intersect: lib data examples/intersection_example.cu include/nurbs_data.hpp include/jsi_cad.hpp
	$(NVCC) examples/intersection_example.cu build/common.o build/evaluation.o build/distance_analysis.o build/intersection.o build/data_i11.o build/data_i12.o build/data_i21.o build/data_i22.o -o build/test_intersect

run_intersect: build/test_intersect
	CUDA_MODULE_LOADING=EAGER CUDA_FORCE_PRELOAD_LIBRARIES=1 ./build/test_intersect

build/test_eval: lib data examples/evaluation_example.cu include/nurbs_data.hpp include/jsi_cad.hpp
	$(NVCC) examples/evaluation_example.cu build/common.o build/evaluation.o build/distance_analysis.o build/intersection.o build/data_d1.o -o build/test_eval

run_eval: build/test_eval
	CUDA_MODULE_LOADING=EAGER CUDA_FORCE_PRELOAD_LIBRARIES=1 ./build/test_eval

clean:
	rm -rf build/