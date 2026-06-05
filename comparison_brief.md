# Comparison Brief — Module 8 Lab

## Metrics Table

| Retriever | recall@5 | recall@10 | MRR | factoid recall@5 | paraphrastic recall@5 |
|---|---|---|---|---|---|
| BM25 | 0.5667 | 0.6500 | 0.550 | 1.0000 | 0.1333 |
| Dense | 0.9000 | 0.9333 | 0.670 | 0.8333 | 0.9667 |
| Hybrid (α=0.5) | 0.8333 | 0.9833 | 0.690 | 1.0000 | 0.6667 |

The per-type split reveals the core divergence: BM25 is near-perfect on factoid queries
(recall@5 = 1.0) but collapses on paraphrastic ones (0.13). Dense is the mirror image —
dominant on paraphrastic (0.97) but weaker on factoid (0.83). Hybrid inherits BM25's
factoid strength while recovering most of the paraphrastic ground.

## Where BM25 Wins

1. **Query:** "What is the FollowSymLinks RewriteEngine .htaccess pattern for redirecting
   yoursite.com?" (gold: `webmasters:20302`, BM25 rank: 1, dense missed top 10).
   The query is packed with rare exact tokens (`FollowSymLinks`, `RewriteEngine`,
   `.htaccess`) that appear verbatim in the gold document. BM25's IDF scoring assigns
   them very high weight because they are uncommon across the corpus, so the gold
   document floats immediately to rank 1. The dense model averages over the full query
   embedding and loses the sharp signal from these highly specific identifiers.

2. **Query:** "How do I install Cyanogenmod 10.1-20130714-NIGHTLY-i9300 .apk files on
   the Galaxy S3?" (gold: `android:49114`, BM25 rank: 1, dense missed top 10).
   The build string `10.1-20130714-NIGHTLY-i9300` is a unique exact identifier that
   exists in only one document in the corpus. Semantic similarity is irrelevant here —
   the gold document is correct precisely because it contains that string, and BM25
   finds it through pure token overlap.

## Where Dense Wins

1. **Query:** "What kind of programming languages have the highest pedagogical value?"
   (gold: `programmers:10675`, dense rank: 2, BM25 missed top 10).
   The gold document likely discusses teaching-oriented languages using vocabulary such
   as "learning", "education", or "students" — none of which appear in the query. Dense
   retrieval maps both query and document into a shared semantic space and finds the
   match despite the surface vocabulary gap, while BM25 finds no token overlap and
   scores the document near zero.

2. **Query:** "Should organizations penalize developers for the amount of defect reports
   filed against code they worked on?" (gold: `programmers:154733`, dense rank: 2,
   BM25 missed top 10).
   This is a conceptual question about developer accountability where the gold document
   likely uses different framing — "blame", "responsibility", "incentives", "metrics".
   Dense handles the vocabulary mismatch naturally by encoding the underlying concept;
   BM25 sees no shared tokens between query and document and ranks it out of the top 10.

## Alpha Recommendation

I recommend **alpha = 0.6** (slight lean toward dense) as the default for this corpus,
with an acceptable range of 0.55–0.65.

The labeled set is split evenly between factoid and paraphrastic queries, but the
performance gap between the two modes is highly asymmetric: BM25 scores 1.0 factoid
recall@5 but only 0.13 paraphrastic, while dense scores 0.97 paraphrastic but 0.83
factoid. The paraphrastic deficit is far larger and affects more real-world queries —
users rarely paste exact build strings or config directives, but they very often
rephrase concepts. Nudging alpha above 0.5 to 0.6 recovers paraphrastic coverage while
preserving the hybrid's factoid ceiling (factoid recall@5 = 1.0 holds at α=0.5 and is
unlikely to degrade at 0.6). Going above 0.7 risks diluting BM25's sharp exact-match
signal on factoid queries. The current hybrid MRR of 0.69 already outperforms both pure
modes, so the goal is to protect that balance without over-rotating toward dense.

## Schema Choice — Cosine vs Dot Product

The schema uses `vectorIndexConfig: {"distance": "cosine"}`.

The all-MiniLM-L6-v2 model outputs L2-normalized vectors (confirmed empirically:
norm = 1.000000). On unit-normalized vectors, cosine similarity and dot product produce
identical rankings — both reduce to the dot product when all magnitudes equal 1, so
there is no practical difference on this corpus. The schema chooses cosine anyway
because it generalizes more safely: if a future embedder is swapped in that does not
normalize its outputs (many general-purpose models do not normalize by default), cosine
still measures directional similarity correctly while dot product would silently bias
toward high-magnitude vectors regardless of direction, degrading retrieval quality
without any obvious error signal.