#!/bin/bash

conda activate stratify
# Export documentation to pdf
pandoc -i docs.md -o docs.pdf
