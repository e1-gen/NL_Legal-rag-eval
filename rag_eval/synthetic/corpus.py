"""Synthetic technical knowledge base for offline benchmarks and tests."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CorpusDocument:
    doc_id: str
    title: str
    content: str


SYNTHETIC_CORPUS: list[CorpusDocument] = [
    CorpusDocument(
        doc_id="doc_raft_01",
        title="Raft Consensus Protocol",
        content="Raft is a consensus algorithm designed for manageability and fault tolerance in distributed state machines. Raft elects a leader using randomized election timers and propagates log entries via AppendEntries RPCs. A leader requires a majority quorum of node votes to commit a log entry.",
    ),
    CorpusDocument(
        doc_id="doc_paxos_02",
        title="Paxos Consensus Protocol",
        content="Classic Paxos consensus reaches agreement through prepare-promise and accept-accepted two-phase voting rounds. Proposers suggest proposal numbers and acceptors reject proposals with lower sequence numbers than their promised values.",
    ),
    CorpusDocument(
        doc_id="doc_hnsw_03",
        title="HNSW Vector Indexing",
        content="Hierarchical Navigable Small World (HNSW) is a graph-based approximate nearest neighbor search algorithm. It builds multi-layer graphs where upper layers have long-range skip edges and the bottom layer contains all vectors for high recall and logarithmic search latency.",
    ),
    CorpusDocument(
        doc_id="doc_ivf_04",
        title="IVF-PQ Vector Quantization",
        content="Inverted File with Product Quantization (IVF-PQ) partitions high-dimensional vector spaces into Voronoi cells using k-means clustering. Vectors within cells are compressed into compact byte codes using sub-vector codebooks, trading recall for massive memory savings.",
    ),
    CorpusDocument(
        doc_id="doc_cache_05",
        title="Distributed Cache Replication",
        content="Distributed caching systems like Redis and Memcached utilize cache-aside, write-through, and write-back policies. In write-through caching, database writes and cache writes are synchronous. In write-back caching, writes are queued in memory and flushed asynchronously to disk.",
    ),
    CorpusDocument(
        doc_id="doc_lsm_06",
        title="LSM Tree Storage Architecture",
        content="Log-Structured Merge-trees (LSM trees) optimize write-heavy database workloads by appending writes sequentially to an in-memory memtable and Write-Ahead Log (WAL). When full, memtables flush to immutable SSTables organized into tiered or leveled compaction hierarchies.",
    ),
    CorpusDocument(
        doc_id="doc_b_tree_07",
        title="B-Tree Database Indexing",
        content="B+ Trees are balanced search trees storing key-pointer pairs in internal routing nodes and actual data records or row pointers exclusively in leaf pages. All leaf pages are linked sequentially in a doubly-linked list for fast range scan queries.",
    ),
    CorpusDocument(
        doc_id="doc_breaker_08",
        title="Circuit Breaker Pattern",
        content="The circuit breaker pattern stops cascading failures in microservice networks. It operates in three states: Closed (normal traffic), Open (failing fast without remote calls after threshold errors), and Half-Open (admitting trial requests to test downstream health).",
    ),
    CorpusDocument(
        doc_id="doc_hash_09",
        title="Consistent Hashing Rings",
        content="Consistent hashing maps keys and nodes onto a circular 32-bit or 64-bit integer ring. When a server node joins or leaves the ring, only k/n keys need reassignment on average. Virtual nodes distribute load uniformly across heterogeneous hardware.",
    ),
    CorpusDocument(
        doc_id="doc_rate_10",
        title="Token Bucket Rate Limiting",
        content="Token bucket algorithms regulate network request rates by filling a bucket with tokens at a constant rate r up to capacity b. Each request consumes one token. If the bucket is empty, requests are rejected with HTTP 429 Too Many Requests.",
    ),
    CorpusDocument(
        doc_id="doc_wal_11",
        title="Write-Ahead Logging (WAL)",
        content="Write-ahead logging ensures durability and atomicity by requiring transactional changes to be flushed to persistent append-only log files before dirty data pages are modified in shared buffer memory.",
    ),
    CorpusDocument(
        doc_id="doc_bloom_12",
        title="Bloom Filter Probabilistic Sets",
        content="Bloom filters are space-efficient probabilistic data structures using multiple independent hash functions to test set membership. They yield zero false negatives but can produce false positives. Element deletion requires counting Bloom filters.",
    ),
    CorpusDocument(
        doc_id="doc_rrf_13",
        title="Reciprocal Rank Fusion",
        content="Reciprocal Rank Fusion (RRF) combines ranked lists from disparate retrieval engines (e.g. lexical BM25 and dense embeddings) by calculating score sum 1 / (k + rank) where constant k is typically 60.",
    ),
    CorpusDocument(
        doc_id="doc_epoll_14",
        title="Epoll Event Notification",
        content="Linux epoll monitors multiple file descriptors in O(1) time complexity using red-black trees in kernel space and a ready list populated via device interrupt callbacks, avoiding O(n) polling overhead seen in select and poll.",
    ),
    CorpusDocument(
        doc_id="doc_zerocopy_15",
        title="Zero-Copy Network I/O",
        content="Zero-copy data transfer uses the sendfile system call or DMA engine to stream data directly from filesystem page cache to network socket buffers, eliminating redundant context switches and CPU kernel-to-user memory copies.",
    ),
]
