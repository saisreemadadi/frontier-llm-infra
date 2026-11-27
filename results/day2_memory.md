# Day 2: GPU memory accounting

Hardware: Google Colab, NVIDIA T4 (16 GB), torch <your version>

| Stage | Predicted B/param | Measured B/param |
|---|---|---|
| after_weights | 4 | 4.031 |
| after_backward | 8 | 8.207 |
| after_first_step | 16 | 16.218 |
| steady_state | 16 | 16.218 |

Peak max_allocated: 1549.1 MiB (steady state 1546.7 MiB)

Gap explained: Per-parameter cost matches exactly (16 B/param). The measured total
is about 21 MiB above the ideal 1525.9 MiB at every stage after the first, a fixed
overhead from the input tensor, small intermediates, and the cuBLAS workspace, not
from the parameters. Peak exceeds steady state by only 2.4 MiB because fused AdamW
allocates few temporaries; foreach or non-fused optimizers would show a larger spike.
