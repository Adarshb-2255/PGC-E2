NVCC ?= nvcc
NVCC_FLAGS ?= -O3
LIBS = -lcusparse
TARGET = spmv_csr

all: $(TARGET)

$(TARGET): spmv_csr.cu
	$(NVCC) $(NVCC_FLAGS) spmv_csr.cu $(LIBS) -o $(TARGET)

no_cusparse: spmv_csr.cu
	$(NVCC) $(NVCC_FLAGS) -DNO_CUSPARSE spmv_csr.cu -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) results.csv
