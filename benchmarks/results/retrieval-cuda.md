# Retrieval benchmark on CUDA

30 queries over 0.927 hours of video. Minimum temporal IoU is 0.3.

| Mode | Recall@1 | Recall@5 | MRR@100 | Mean query (s) | Median query (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| visual | 0.300 | 0.500 | 0.400 | 2.988 | 3.014 |
| speech | 0.033 | 0.067 | 0.050 | 0.275 | 0.274 |
| both | 0.000 | 0.133 | 0.102 | 3.430 | 3.458 |

Index bytes per video hour: 1648892.

| Indexing stage | Seconds per video hour | Peak RAM (bytes) | Peak device VRAM (bytes) |
| --- | ---: | ---: | ---: |
| scenes | 54.153 | 1874579456 | 1166540800 |
| visual | 103.481 | 2355359744 | 1883766784 |
| speech | 43.878 | 2173575168 | 1409810432 |
| text | 3.403 | 1905639424 | 1166540800 |
| store | 0.258 | None | None |
