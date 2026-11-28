# Video search evaluation set

Use 5–10 self-made or Creative Commons videos and write 30–50 natural-language
queries. Include visual, speech, and combined queries. For each query, give the
video ID and the start and end times in seconds for every acceptable answer.
If a moment occurs more than once, include each occurrence.

Save your annotations as `manifest.json`. Video paths can be absolute or relative
to the manifest. The entries below only show the format.

```json
{
  "videos": {
    "demo": "videos/demo.mp4"
  },
  "queries": [
    {
      "query": "<your search query>",
      "answers": [
        {"video": "demo", "start": 12.5, "end": 17.0}
      ]
    }
  ]
}
```

Keep large video files outside Git and point the manifest to their local paths.
Keep each video's source and license with the dataset so another person can
assemble the same evaluation set.

With VideoSDK installed, validate the manifest from the repository root:

```powershell
python benchmarks/run_benchmark.py benchmarks/eval_set/manifest.json
```

Supply `--index-dir` to build or reopen an index through the public VideoIndex
API. Use an empty directory for each device when measuring fresh indexing. The
runner evaluates visual, speech, and hybrid search, saves JSON and Markdown,
and defaults to MRR@100 and a minimum temporal intersection-over-union of 0.3.
`--depth` and `--min-iou` let you set the ranking depth and overlap threshold.
Use the same values for CPU and CUDA comparisons.

The starter set contains 30 queries over five films. Visual ranges were chosen
from sampled frames of these encodes. Spoken ranges use the published English
subtitles. Each query has an annotated reference occurrence. Treat the scores
as a small exploratory benchmark until the time ranges receive an independent
review.

| Local file | Film source | Attribution and license |
| --- | --- | --- |
| `BigBuckBunny.mp4` | [720p archive copy](https://archive.org/download/BigBuckBunny_124/Content/big_buck_bunny_720p_surround.mp4) | Blender Foundation, [CC BY 3.0](https://peach.blender.org/about/) |
| `ElephantsDream.mov` | [720p studio copy](https://download.blender.org/ED/elephantsdream-720-h264-st-aac.mov) | Blender Foundation and Netherlands Media Art Institute, [CC BY 2.5](https://orange.blender.org/download/) |
| `Sintel.webm` | [720p Wikimedia transcode](https://commons.wikimedia.org/wiki/File:Sintel_movie_4K.webm) | Blender Foundation, [CC BY 3.0](https://durian.blender.org/sharing/) |
| `TearsOfSteel.mov` | [720p studio copy](https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov) | Blender Foundation, [CC BY 3.0](https://mango.blender.org/about/) |
| `Spring.webm` | [720p Wikimedia transcode](https://commons.wikimedia.org/wiki/File:Spring_-_Blender_Open_Movie.webm) | Blender Animation Studio, [CC BY 4.0](https://studio.blender.org/blog/spring-spring-open-content-overview/) |

Subtitle references are [Elephants Dream](https://commons.wikimedia.org/wiki/TimedText:Elephants_Dream.ogv.en.srt),
[Sintel](https://media.xiph.org/sintel/subtitles/sintel_en.srt), and
[Tears of Steel](https://download.blender.org/demo/movies/ToS/subtitles/TOS-en.srt).
