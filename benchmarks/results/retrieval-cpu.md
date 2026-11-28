# Retrieval benchmark on CPU

30 queries over 0.927 hours of video. Minimum temporal IoU is 0.3.

| Mode | Recall@1 | Recall@5 | MRR@100 | Mean query (s) | Median query (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| visual | 0.300 | 0.500 | 0.400 | 1.002 | 0.987 |
| speech | 0.033 | 0.067 | 0.052 | 0.164 | 0.161 |
| both | 0.033 | 0.200 | 0.136 | 2.355 | 2.345 |

Index bytes per video hour: 1657178.

| Indexing stage | Seconds per video hour | Peak RAM (bytes) | Peak device VRAM (bytes) |
| --- | ---: | ---: | ---: |
| scenes | 53.001 | 1564532736 | None |
| visual | 183.617 | 2058211328 | None |
| speech | 71.891 | 2227634176 | None |
| text | 2.864 | 1502605312 | None |
| store | 0.268 | None | None |
