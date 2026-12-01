<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">Local Text Embeddings for RAG in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-embed/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-embed/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-embed/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-embed?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/embed/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-embed</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

Local **text embeddings** as DuckDB SQL functions — for semantic search and
retrieval-augmented generation (RAG) with [DuckDB VSS](https://duckdb.org/docs/extensions/vss).

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/embed/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'embed' AS embed (
  TYPE vgi,
  LOCATION 'uvx --from git+https://github.com/Query-farm/vgi-embed@v0.6.0 vgi-embed-worker'
);

-- Embed text into a FLOAT[] vector and check its length.
SELECT len(embed.main.embed('hello world')) AS dim;

-- Embed text with an explicitly chosen model.
SELECT len(embed.main.embed('hello world', 'BAAI/bge-base-en-v1.5')) AS dim;

-- Score how related two short texts are (rounded for stable output).
SELECT ROUND(
  embed.main.similarity(
    embed.main.embed('cat'),
    embed.main.embed('kitten')
  ),
  3
) AS score;
```

## Documentation

- **[Orchard: Local Text Embeddings for RAG](https://query.farm/products/orchard/connectors/embed/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/embed/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```bash
make check     # everything CI runs
make models    # pre-warm the fastembed cache (downloads the default model)
make test      # unit tests + SQL tests
make test-sql  # haybarn-unittest SQL E2E
```

## License

MIT, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm
