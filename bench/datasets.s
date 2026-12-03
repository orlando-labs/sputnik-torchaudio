package torchaudio.datasets_benchmark
from torchaudio.datasets_test import benchmark
export main

def main(): benchmark("build/dataset-fixtures", 300, 7)
