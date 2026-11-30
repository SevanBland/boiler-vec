# BoilerVec

A vector database built from scratch in Python, powering a semantic search over Purdue's Spring 2027 courses.

**Live site: [boilervec.dev](https://boilervec.dev)** · Video walkthrough: [Demo](https://youtu.be/YbmY3wv-U_0)

![BoilerVec search results for "learn how computers talk over networks"](docs/screenshot.jpg)

## The Problem

Purdue's course search matches keywords and course numbers, so a class that fits what a student wants can stay hidden when its title uses different words. Searching by meaning needs a vector database that finds the closest matches quickly and keeps its data safe through crashes.

**Why it matters to me:**

- I've found courses I would have loved only after it was too late to take them, because their titles didn't use the words I searched for.
- Picking electives and Gen Eds means scrolling through hundreds of titles by hand.
- Vector databases are what power semantic search and AI tools, and I wanted to understand one by building it myself instead of calling a library.
- My friends and classmates have the same problem, so I wanted to build something they'd actually use.

BoilerVec is the result. You describe what you want to learn in plain words, and it returns the Purdue courses closest in meaning. Under the hood is a vector database I wrote from scratch: HNSW graph search for speed and a write-ahead log so no data is lost in a crash. The engine depends only on NumPy and the Python standard library, and a test enforces that rule.

## How It Works

![BoilerVec system diagram](docs/architecture.png)

Start at the green START marker and follow the numbered steps:

1. **Build the index (steps 1–5).** The ingest job downloads every Spring 2027 course from Purdue.io. It turns each course's code, title, subject, level and credits into a vector with an embedding model, and upserts the vectors into the API in batches of 100.
2. **Store it safely (steps 5–6).** The engine writes each batch to a write-ahead log and fsyncs it before changing anything in memory, then adds the vectors to an HNSW graph. Snapshots save the whole graph in a binary file. On restart, the engine loads the latest snapshot and replays only the newer log records.
3. **Search (steps 7–12).** The React page sends your query through Caddy (HTTPS) to FastAPI. FastAPI embeds the query, asks the HNSW graph for the nearest course vectors, and returns the matching courses with a match score.

### The engine (`src/boilervec`)

| File | What it does | Key decision |
| --- | --- | --- |
| `distance.py` | Cosine and L2 distance | Smaller always means closer; cosine vectors are normalized once on insert |
| `brute.py` | Exact search over every vector | The ground truth that HNSW is tested and benchmarked against |
| `hnsw.py` | The HNSW graph (paper Algorithms 1, 2, 4, 5) | Links are chosen for diversity, not just closeness, so searches escape clusters |
| `wal.py` | Write-ahead log | Length + CRC32 per record; one fsync per batch; a half-written final record is detected and cut off |
| `snapshot.py` | Binary snapshot files | Written to a temp file, then atomically renamed, so a crash never leaves half a snapshot |
| `index.py` | The durable `Index` that ties it together | Log first, then apply; compaction folds the log into a snapshot (the scheduled feature) |

### Results

Benchmarked against [hnswlib](https://github.com/nmslib/hnswlib) (C++) and exact brute force on the SIFT-128 dataset from ann-benchmarks: 1,000 queries, one thread, on an Apple M3. Raw numbers are in [`bench/results/sift-128.json`](bench/results/sift-128.json).

![Recall versus queries per second for BoilerVec, hnswlib, and brute force](docs/charts/recall-vs-speed.png)

At 100,000 vectors with `ef = 80`:

- BoilerVec finds **99.2% of the true 10 nearest neighbors**, the same recall as hnswlib.
- It answers 1,535 queries per second, about **6× faster than brute force** (252 per second).
- hnswlib is about 4.4× faster per query and 7.5× faster to build. That's the price of pure Python, and beating it was never a goal.

## Tech Stack

| Category | Tools |
| --- | --- |
| Language | Python 3.12 (engine, API, tools), TypeScript (web page) |
| Engine libraries | NumPy, Python standard library (`heapq`, `struct`, `zlib`, `os`, `fcntl`) |
| App libraries | FastAPI, Uvicorn, httpx, openai, model2vec, slowapi, Pydantic |
| Frontend | React, Vite, plain CSS |
| External services | OpenAI embeddings (`text-embedding-3-small`, live site), Purdue.io course API, Hugging Face (local model download) |
| Data storage | BoilerVec's own files: write-ahead log (`wal.log`) and binary snapshot (`index.snap`); course catalog cached as JSON |
| Testing and benchmarks | pytest, Hypothesis, hnswlib, h5py, matplotlib, ann-benchmarks SIFT-128 |
| Tooling | uv, Ruff, mypy (strict), oxlint, GitHub Actions |
| Deployment | Docker Compose, Caddy (automatic HTTPS), Azure Ubuntu VM, Name.com domain |

## Running It Yourself

This takes about 3 minutes and **needs no API key or account**. Without an OpenAI key, BoilerVec uses a small open-source embedding model that runs on your CPU, so searches are still semantic. The live site uses OpenAI, so its results are a little better. These steps are tested on macOS and Ubuntu Linux.

**1. Install uv** (Python's package manager; it also installs Python 3.12 for you). Skip this if `uv --version` already works.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows, use PowerShell instead: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`. Open a new terminal afterwards so `uv` is on your PATH.

**2. Clone the repository.**

```bash
git clone https://github.com/SevanBland/boiler-vec.git
cd boiler-vec
```

**3. Start the API** and leave it running. The first run installs dependencies, which takes about 30 seconds.

```bash
uv run uvicorn --factory app.main:create_app
```

**4. Load the courses.** Open a second terminal in the same `boiler-vec` folder. This downloads the Spring 2027 catalog from Purdue.io (or uses the copy bundled in the repo if Purdue.io is unreachable), downloads the 30 MB embedding model once, and indexes all 4,815 courses.

```bash
uv run python -m app.ingest
```

```
Loaded 4815 Spring 2027 courses downloaded from Purdue.io
Embedding with the local model and upserting...
  100/4815 courses
  ...
  4815/4815 courses
Done: 4815 inserted, 0 updated, 0 unchanged
```

**5. Search.** Describe what you want to learn:

```bash
uv run python -m app.search "learn how computers talk over networks"
```

```
Top 5 courses for "learn how computers talk over networks":

  1. CS 53600    0.55  Data Communication And Computer Networks  (3 cr, Computer Sciences)
  2. CNIT 34600  0.54  Wireless Networks  (3 cr, Computer & Info Tech)
  3. CNIT 49900  0.54  Topics In Computer And Information Technology  (3 cr, Computer & Info Tech)
  4. CNIT 48101  0.54  Network Virtualization  (3 cr, Computer & Info Tech)
  5. CNIT 44500  0.54  Advanced Internetwork Routing And Switching  (3 cr, Computer & Info Tech)
```

More to try: `"the ethics of artificial intelligence"`, `"how to start a small business"` or `"statistics for biologists"`. Add `-k 10` for more results. The number after each course code is the match score (cosine similarity, where 1.0 is a perfect match).

**6. Optional: the web page.** This needs [Node.js 24](https://nodejs.org/). With the API still running, open a third terminal:

```bash
cd web
npm install
npm run dev
```

Then open http://localhost:5173.

**7. Optional: run the tests.** All 74 run offline in about 15 seconds, including the crash tests that kill a writer process mid-write.

```bash
uv run pytest
```

<details>
<summary>More: OpenAI embeddings, benchmarks, and deployment</summary>

**OpenAI embeddings (what the live site uses).** Put your key in a `.env` file at the repository root as `OPENAI_API_KEY=sk-...` (Git ignores this file). Restart the API with `uv run uvicorn --factory app.main:create_app --env-file .env`, then run ingest again. Each embedder keeps its own index under `data/index/`.

**Benchmarks.** Download the dataset (about 500 MB), then run the benchmark (about 5 minutes):

```bash
curl -fLo data/sift-128-euclidean.hdf5 http://ann-benchmarks.com/sift-128-euclidean.hdf5
uv run --group bench python bench/recall.py
```

**Deploying.** On an Ubuntu server with Docker, and a domain whose DNS points at it:

```bash
git clone https://github.com/SevanBland/boiler-vec.git && cd boiler-vec
echo "OPENAI_API_KEY=sk-..." > .env
docker compose -f deploy/compose.yaml up -d --build
docker compose -f deploy/compose.yaml exec api python -m app.ingest --courses /data/courses.json
```

To ship an update later, run `git pull`, then the `up -d --build` command again. Caddy gets HTTPS certificates automatically, and the index lives in a Docker volume, so it survives restarts.

</details>

## Roadmap

### MVP (complete)

- [x] Set up the repo with uv, Ruff, mypy, pytest, and GitHub Actions CI
- [x] Cosine and L2 distance functions
- [x] Brute-force index as ground truth
- [x] HNSW insert and search
- [x] Neighbor-selection heuristic
- [x] Property tests comparing HNSW with brute-force search
- [x] Recall@k benchmark harness
- [x] Benchmarks against hnswlib, with charts
- [x] Write-ahead log with CRC32 checksums and group commit
- [x] Binary snapshot format with atomic saves
- [x] Durable index with crash recovery
- [x] Fault-injection crash tests (SIGKILL and log truncation)
- [x] Purdue course data ingestion
- [x] Upsert and search API endpoints with rate limiting
- [x] React course search page
- [x] Live deployment with HTTPS at boilervec.dev
- [x] README with benchmark charts

### Scheduled features

- [x] Write-ahead log compaction
- [x] Local embedding model, so the project runs without an API key
- [ ] Metadata filters, such as showing only 300-level CS courses
- [ ] Deletes using tombstones
- [ ] Course descriptions from the Purdue catalog, for richer search text
- [ ] Concurrent reads during writes
- [ ] Vector compression through quantization
- [ ] A compiled hot path with Numba or C
- [ ] Benchmarks at 1 million vectors
- [ ] Automatic catalog refresh each semester

## Demo

Video walkthrough: **link coming soon**

## Author

Built by Sevan Bland. Find me on LinkedIn at www.linkedin.com/in/sevbland.
