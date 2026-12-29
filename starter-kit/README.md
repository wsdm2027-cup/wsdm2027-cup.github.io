# Agentic Search

Use historical trajectories to help a fixed agent solve new tasks. Your algorithm returns guidance; the official agent chooses actions and the environment scores the result.

| Dataset | Public trajectories | Development tasks |
| --- | ---: | ---: |
| ALFWorld | 1,000 | 50 |
| WebShop | 1,000 | 50 |
| HotpotQA | 1,000 | 50 |

## 1. Get the code

Use **Linux x86_64**, Docker Engine, Docker Compose v2, Git, Python 3.10+, and unzip. Docker installs the project dependencies, including Java and third-party environment code. No GPU is needed.

```bash
git clone https://github.com/wsdm2027-cup/wsdm2027-cup.github.io.git
cd wsdm2027-cup.github.io/starter-kit
```

## 2. Download the data

Download the data bundle from [Hugging Face](https://huggingface.co/datasets/agentic-search-review-team/agentic-search).

Move `data/` and `resources/` into `starter-kit/`, beside `run.py`. Allow about 18 GB for the extracted bundle, plus space for Docker images. The supplied indexes are ready to use.

After the move, the directory looks like this:

```text
starter-kit/
├── run.py  config.yaml  requirements.txt
├── algorithms/      baselines/, methods/, service on port 8765
├── environments/    one adapter per dataset
├── docker/          launch.py, compose.yaml, Dockerfile.official, Dockerfile.algorithm
├── data/            20 MB   task lists and the trajectory library you retrieve from
│   ├── alfworld/    tasks.jsonl  trajectories.jsonl
│   ├── hotpotqa/    tasks.jsonl  trajectories.jsonl
│   └── webshop/     tasks.jsonl  trajectories.jsonl
└── resources/       18 GB   world files, catalog and document database the environments load
    ├── alfworld/    json_2.1.1/{train,valid_seen,valid_train,valid_unseen}/, logic/, detectors/
    ├── hotpotqa/    documents.sqlite, tasks.jsonl, raw/*.parquet
    └── webshop/     resources/full-v1/{catalog.sqlite,index/}, raw/*.json, tasks.jsonl
```

Both directories are mounted read-only into the official container at `/app/data` and `/app/resources`, so keep the layout exactly as extracted and keep them side by side.

On Windows, extract with `tar -xf` or 7-Zip. Explorer silently drops files whose paths exceed 260 characters (some ALFWorld games ship such paths), and an episode using one of those games fails at run time.

## 3. Run a baseline

From `starter-kit/`:

```bash
python3 docker/launch.py build
python3 docker/launch.py check
```

The launcher manages both containers: one for the official agent and environments, one for your algorithm. Builds need Internet access; `check` checks the data without calling the model.

The default benchmark model is **Qwen3.5-9B**. Fill in `model.base_url` and your provider's exact model ID in `model.name`; examples are in `config.yaml`. Use an OpenAI-compatible Chat Completions API with tool calling and non-streaming support; keep `provider: OpenAI`. Organizers use their own configuration for evaluation.

Official evaluation uses the model with thinking mode disabled. Disable it for comparable local runs using your provider's documented settings.

Set your key in Bash, then run BM25 on the 50 ALFWorld development tasks:

```bash
read -rsp 'Model API key: ' MODEL_API_KEY
export MODEL_API_KEY
python3 docker/launch.py run --dataset alfworld --method algorithms/baselines/bm25.py
```

Configuration changes take effect on the next run without rebuilding the images. Never include API keys in your submission.

Choose `alfworld`, `webshop`, `hotpotqa` or `all` (all 150 development tasks). Other baselines in `algorithms/baselines/` are `no_retrieval.py`, `random.py` and `dense_static.py`.

Results are under `results/containers_*/`; see each dataset's `summary.json` for its score. To use data stored elsewhere, add `--data /path/to/data --resources /path/to/resources` to check and run commands.

## 4. Develop your algorithm

Start with [algorithms/methods/example.py](algorithms/methods/example.py). Implement `create_algorithm(config)` and the `prepare`, `reset` and `get_guidance` methods described in [base.py](algorithms/base.py). Your method receives the task and observations and returns `Guidance(text, retrieved_ids)`.

- Place all custom code, model files and supporting assets under `algorithms/`, with your method entry point under `algorithms/methods/`. Keep the supplied interface and service files unchanged.
- Add Python dependencies to `docker/requirements.algorithm.txt`, and system dependencies to `docker/Dockerfile.algorithm`.
- Extra models must support CPU and be included during the build. Runtime is offline.
- Keep the template's container settings. Write runtime caches and indexes to `/cache` or `/tmp`; the application directory is read-only.

Rebuild after changing code, dependencies or models, then run your image:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.algorithm -t my-algorithm:cpu .
python3 docker/launch.py run --dataset hotpotqa --algorithm-image my-algorithm:cpu --method algorithms/methods/example.py
```

Replace the example path with your own method path.

## 5. Submit your method

A submission is **one zip file**, `submission.zip`. It holds the exported image and the files needed to
rebuild it. The image is what gets evaluated; the source is what makes the result reproducible and
auditable.

Export the image first, for the `linux/amd64` platform:

```bash
mkdir -p submission
docker save my-algorithm:cpu -o submission/algorithm-image.tar
```

Put exactly these five items in `submission/`:

```text
submission/
├── algorithm-image.tar          # the exported image, linux/amd64
├── algorithms/                  # your method, plus any model or index files it ships
├── docker/
│   ├── Dockerfile.algorithm
│   └── requirements.algorithm.txt
├── .dockerignore                # decides what enters the build context
└── README.md                    # image tag, method path, build command, extra models or data
```

Archive them from inside `submission/`, naming each item so the dotfile is not skipped:

```bash
cd submission
rm -f ../submission.zip         # zip updates an existing archive and would keep deleted entries
zip -r ../submission.zip algorithm-image.tar algorithms docker .dockerignore README.md
cd ..
unzip -l submission.zip         # five items at the top level, nothing else
sha256sum submission.zip > submission.zip.sha256
```

A correct `unzip -l` looks like this:

```text
  algorithm-image.tar
  algorithms/__init__.py
  algorithms/base.py
  algorithms/protocol.py
  algorithms/service.py
  algorithms/methods/my_method.py
  docker/Dockerfile.algorithm
  docker/requirements.algorithm.txt
  .dockerignore
  README.md
```

For an original method, keep these four supplied interface and service files
(`algorithms/__init__.py`, `algorithms/base.py`, `algorithms/protocol.py` and `algorithms/service.py`)
byte-for-byte identical to the official versions in both the rebuild source and the exported
algorithm image. Put custom implementation under `algorithms/methods/`. See the [organizer
clarification in #16](https://github.com/wsdm2027-cup/wsdm2027-cup.github.io/issues/16#issuecomment-7942471079).

Do not wrap the five items in a second `submission/` directory, and do not add `data/`, `resources/`,
`results/` or `.git/`.

`README.md` in the archive should state the image tag, the method path (for example
`algorithms/methods/my_method.py`), the exact build command, and any extra model or training data with
its source. Do not include API keys or any other credentials, the official agent image, or benchmark,
development or test data. Keep the supplied interface and service files and the template's container
settings. 

**Size limit.** The total uncompressed size of all files in a submission, as reported by `unzip -l`,
must not exceed **20 GiB (21,474,836,480 bytes)**, including `algorithm-image.tar`, due to the
evaluation resource limits.
*Because of when this rule was announced, the limit applies only to submissions made after 10:00
Hong Kong time (UTC+8) on Dec 29, 2026.*

**Submission link.** The download link must be publicly accessible without login, allow direct
download, and its contents must not change after submission. The submission time is the time the link
is submitted.

**Preliminary validation and renewal.** After downloading the complete submission, the organizers
verify file integrity, the size limit, the folder layout and the four supplied interface and service
files, then run a smoke test with one task per dataset (three tasks in total).

A submission fails preliminary validation if:
- the link cannot be opened, is not publicly accessible, or the download times out;
- the downloaded files fail integrity verification, exceed the size limit, or do not match the
  required folder layout;
- the archive contains encrypted files or symbolic links;
- any of these four supplied files differs from the official version in the rebuild source or the
  exported image;
- `docker load` fails, the image fails to start, or the method entry point is missing;
- any smoke test returns an error, including an individual task timing out, running out of memory or
  returning output in an invalid format; or
- the smoke test exceeds 2400 seconds (40 minutes), measured from the start of image loading and
  including container startup.

A submission that fails preliminary validation is given one renewal opportunity: renewals are granted
per submission, not per team, and each submission can be renewed only once. A renewal may replace any
part of the submission, including the method and the algorithm image. The renewal must be submitted
within 48 hours of the time stated on the renewal letter, which is the formal notification of the
failure; check your email for it. The renewal letter contains a new submission link: open it,
regenerate the output of `preflight.py`, and enter the new sharing link. The renewal must be submitted
before the final submission deadline of Feb 5, 2027. A renewal does not count toward the
five-submission limit and keeps the original submission time; a submission made before the mid-term
cutoff remains eligible for the mid-term leaderboard after renewal, provided the renewal is completed
before the final deadline.

Submitting a supplied baseline from `algorithms/baselines/` or the supplied
`algorithms/methods/example.py` as the final method fails preliminary validation, whether unchanged,
copied or only cosmetically modified. Using baselines as references or combining them within a custom
method is allowed.

## 6. Scores and limits

ALFWorld uses task success (0/1), WebShop its official reward (0–1), and HotpotQA normalized answer exact match (0/1). The final score is the average of the three dataset means.

Each task attempt allows **300 seconds, 50 actions and 50 model calls**. Local defaults are **4 CPUs and 8 GB RAM**.

## Third-party sources

This project builds on ALFWorld, WebShop, and HotpotQA. See [third-party sources and licenses](licenses/README.md) for attribution and processing details.

