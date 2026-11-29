# BoilerVec

A vector database built from scratch in Python, powering a semantic course search for Purdue students.

**Live at [boilervec.dev](https://boilervec.dev).** Describe what you want to learn in plain words, and it returns matching Spring 2027 Purdue courses.

**Status.** The MVP is complete, along with one scheduled feature, write-ahead log compaction.

## Project goal

Purdue's course search matches keywords and course numbers, so a class that fits what a student wants can stay hidden when its title uses different words. Searching by meaning needs a vector database that finds the closest matches quickly and keeps its data safe through crashes.

BoilerVec is a vector database written from scratch in Python, using HNSW graph search to find nearest neighbors and a write-ahead log to recover from crashes. Its recall and speed are benchmarked against hnswlib and brute-force search. It powers a live course search where Purdue students describe what they want in plain words and get matching courses.

The engine depends only on NumPy and the Python standard library, so all of its search and storage logic is written by hand. A test enforces that rule by reading every engine file's imports.

## Results

Benchmarked on SIFT-128 from ann-benchmarks with 1,000 queries, `k = 10`, `M = 16` and `ef_construction = 100`. Everything runs on one thread of an Apple M3. Ground truth comes from BoilerVec's exact brute-force index. Raw numbers are in [`bench/results/sift-128.json`](bench/results/sift-128.json).

![Recall versus queries per second for BoilerVec, hnswlib, and brute force](docs/charts/recall-vs-speed.png)

At 100,000 vectors:

| `ef` | BoilerVec recall@10 | BoilerVec queries/s | hnswlib recall@10 | hnswlib queries/s |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.783 | 6,717 | 0.777 | 28,190 |
| 20 | 0.893 | 4,356 | 0.890 | 18,279 |
| 40 | 0.960 | 2,721 | 0.958 | 11,396 |
| 80 | 0.992 | 1,535 | 0.990 | 6,826 |
| 160 | 0.998 | 795 | 0.997 | 3,956 |
| 320 | 1.000 | 443 | 0.999 | 2,176 |

Exact brute-force search answers 252 queries per second at this size. Building the index takes 110.5 s for BoilerVec and 14.7 s for hnswlib.

- **Recall matches hnswlib** at every `ef`, which is good evidence that the graph construction and the neighbor-selection heuristic follow the paper.
- **99.2% recall at about 6× the speed of brute force** (`ef = 80`). The gap widens as the dataset grows, because brute force does work proportional to the number of vectors and HNSW does not.
- **hnswlib is about 4.4× faster per query and 7.5× faster to build.** That's the cost of pure Python against C++. Beating hnswlib on raw speed was never a goal.

To reproduce:

```bash
curl -fLo data/sift-128-euclidean.hdf5 http://ann-benchmarks.com/sift-128-euclidean.hdf5
uv run --group bench python bench/recall.py
```

## How it works

### Engine (`src/boilervec`)

- **Distances.** Cosine and L2, both following the rule that smaller means closer. For cosine, vectors are normalized once on insert, so cosine distance is `1 - dot product`. L2 uses squared distance, which ranks neighbors the same way without a square root.
- **`BruteForceIndex`.** Exact search over one contiguous float32 matrix. It is the ground truth for tests and benchmarks.
- **`HNSWIndex`.** Implements Algorithms 1, 2, 4 and 5 from Malkov and Yashunin (2018): layered insert, beam search per layer, the neighbor-selection heuristic, and k-NN search.
  - Defaults are `M = 16`, `2M` links on layer 0, and `mL = 1/ln(M)`.
  - A node's level depends only on a seed and its slot number, so inserting the same vectors in the same order always builds the identical graph.
- **`Index`, the durable store.** It maps string keys to vectors and JSON metadata.
  - Every upsert is written to the write-ahead log first.
  - The log uses length-prefixed records with CRC32 checksums and sequence numbers.
  - Each batch of up to 100 records gets one `fsync` (group commit).
  - On restart, the index loads the latest snapshot and replays only the newer log records. A half-written final record, the torn tail, is detected by its checksum and cut off.
- **Snapshots.** A binary format with a magic number, version, header, float32 vectors, adjacency lists, keys and metadata, followed by a CRC32 trailer. They are written to a temporary file, fsynced, and swapped in with `os.replace`, so a crash leaves either the old snapshot or the new one, never a mix.
- **WAL compaction** (the scheduled feature).
  - `Index.compact()` writes a snapshot covering every logged change, then empties the log.
  - It runs automatically once the log passes a size limit, and the API compacts on shutdown.
  - A crash between the two steps is safe, because leftover records are older than the snapshot. The next open finishes the job.

### Tests (`tests/`)

- **Property tests** (Hypothesis) check that HNSW returns exactly what brute force returns when the beam covers the whole index, and that graph invariants hold after any sequence of inserts.
- **Fault-injection tests** kill a writing process with `SIGKILL` at random moments, including during snapshots and compactions. Every write it acknowledged must survive. Other tests truncate the log at random byte offsets and flip bits, and recovery must keep exactly the intact prefix.
- **API tests** use a fake embedder and recorded Purdue.io data, so the suite never touches the network.
- **CI** runs Ruff, mypy in strict mode and pytest on every push, and lints and builds the web page.

### App (`src/app`, `web/`)

- `app.ingest` downloads all 4,815 Spring 2027 courses from Purdue.io. It embeds each course's code, title, subject, level and credits with OpenAI `text-embedding-3-small` at 512 dimensions, and upserts them through the API in batches of 100.
- `GET /api/search?q=...` embeds the query and returns the closest courses with their match scores. It's rate-limited per visitor with slowapi.
- The React page and Caddy run in one container, and the FastAPI service runs in another. Caddy handles HTTPS and exposes only `/api/search` and `/api/health`. Upserts and snapshots are reachable only from inside the server.

## MVP scope

### Engine

- [x] Brute-force index as ground truth
- [x] HNSW insert and search
- [x] Neighbor-selection heuristic
- [x] Cosine and L2 distance

### Persistence

- [x] Binary snapshot format
- [x] Write-ahead log with crash recovery

### Testing and benchmarks

- [x] Recall@k benchmark harness
- [x] Benchmarks against hnswlib
- [x] Fault-injection crash tests
- [x] Property tests comparing HNSW with brute-force search

### App and deployment

- [x] Purdue course data ingestion
- [x] Upsert and query API endpoints
- [x] React course search page
- [x] Live deployment with HTTPS
- [x] README with benchmark charts

## Future plans

Done after the MVP:

- [x] Write-ahead log compaction

Still planned:

- Metadata filters, such as showing only 300-level CS courses
- Deletes using tombstones
- Vector compression through quantization
- A pip-installable package
- A compiled hot path with Numba or C
- Benchmarks at 1 million vectors
- Concurrent reads during writes
- Automatic catalog refresh each semester

## Architecture

![BoilerVec system diagram](docs/architecture.png)

Start at the green START marker and follow the numbered steps. The ingest job builds the index first, and the API then answers searches through Caddy. On every restart, the engine rebuilds its index from the latest snapshot and replays the write-ahead log.

## Running it locally

You need [uv](https://docs.astral.sh/uv/) and Node.js 24. Put your OpenAI key in a `.env` file at the repository root as `OPENAI_API_KEY=...`. Git ignores that file.

```bash
uv sync
uv run pytest
uv run --env-file .env uvicorn --factory app.main:create_app --reload
```

In a second terminal, load the courses into the running API, then start the page at http://localhost:5173:

```bash
uv run --env-file .env python -m app.ingest
cd web && npm install && npm run dev
```

## Deploying

The server is an Ubuntu 24.04 VM with Docker, with the domain's DNS pointing at it. From a copy of the repository on the server, with `.env` at its root:

```bash
docker compose -f deploy/compose.yaml up -d --build
docker compose -f deploy/compose.yaml exec api python -m app.ingest --courses /data/courses.json
```

Caddy gets HTTPS certificates automatically. The index lives in a Docker volume, so it survives restarts and redeploys.

## Tech stack

| Category | Tools |
| --- | --- |
| Languages | Python, TypeScript |
| Libraries | NumPy, Python standard library (heapq, struct, zlib, os, fcntl), FastAPI, Uvicorn, httpx, openai, slowapi |
| Frontend | React, Vite, npm, CSS |
| Testing and benchmarks | pytest, Hypothesis, hnswlib, h5py, ann-benchmarks, matplotlib |
| Commands | curl, jq, ssh, rsync |
| Data storage | JSON file, BoilerVec snapshot and write-ahead log files |
| Data sources | Purdue.io OData API, OpenAI Embeddings API |
| Tooling | uv, Git, GitHub Actions, Ruff, mypy, oxlint |
| Deployment | Docker Compose, Caddy, Azure Ubuntu VM, Name.com domain |

## Folder structure

The engine and the API live in separate packages under `src`, which keeps the engine free of web dependencies.

```
boilervec/
├── .github/
│   └── workflows/      CI: Ruff, mypy, pytest, web build
├── bench/              recall@k and speed benchmark vs. hnswlib
│   └── results/
├── data/               downloaded datasets and local indexes (not committed)
├── deploy/             Dockerfiles, Compose file, Caddyfile
├── docs/
│   └── charts/
├── src/
│   ├── app/            FastAPI service, Purdue.io client, embeddings, ingest
│   └── boilervec/      the engine: distances, brute force, HNSW, WAL, snapshots
├── tests/
│   ├── app/
│   └── boilervec/
└── web/                React + Vite search page
    ├── public/
    └── src/
```

## Milestones and status

Each milestone maps to roughly one commit.

- [x] Set up the Git repo with uv and GitHub Actions CI
- [x] Build the brute-force index and recall@k harness
- [x] Pull Purdue courses into JSON and embed them with OpenAI
- [x] Serve course search through FastAPI and a React page
- [x] Deploy to Azure behind Caddy at the custom domain
- [x] Implement HNSW insert and search
- [x] Add the neighbor-selection heuristic and benchmark against hnswlib
- [x] Save and load binary snapshots
- [x] Add the write-ahead log with crash-recovery tests
- [x] Switch the live site to HNSW and publish benchmark results
- [x] Compact the write-ahead log into snapshots

## Author

Built by Sevan Bland. Find me on LinkedIn at www.linkedin.com/in/sevbland.
