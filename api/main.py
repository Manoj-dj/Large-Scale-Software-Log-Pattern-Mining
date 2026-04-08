"""
api/main.py
-----------
FastAPI backend for the LogSense AI dashboard.

Endpoints:
    GET  /health                    Service health check
    GET  /metrics                   Latest evaluation metrics (F1, P, R, MCC)
    GET  /anomalies                 Recent anomaly feed (paginated)
    GET  /anomalies/{block_id}      Single block detail
    GET  /blocks/search?q=          Search blocks by ID prefix
    GET  /patterns/frequent         Top FP-Growth itemsets
    GET  /patterns/sequential       Top PrefixSpan sequences
    GET  /clusters/summary          Cluster sizes + anomaly ratios
    GET  /batch/history             Batch run history
    POST /score                     Score a raw log line on-demand
    GET  /stream/events             SSE endpoint — real-time alert stream

CORS: Kibana (5601) + React dev server (3000) are allowed by default.

Run:
    python -m api.main
    # or
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

import pandas as pd
from elasticsearch import Elasticsearch, NotFoundError
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config.settings import APIConfig, ESConfig
from utils.logger import get_logger

logger = get_logger(__name__)

# ─── App setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="LogSense AI",
    description="Real-time HDFS Log Anomaly Detection API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=APIConfig.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Local file paths ─────────────────────────────────────────────────────────
METRICS_JSON      = Path("data/output/evaluation_metrics.json")
SCORES_CSV        = Path("data/output/block_anomaly_scores.csv")
BATCH_HISTORY     = Path("data/output/batch_run_history.jsonl")
FP_PATTERNS_CSV   = Path("data/output/fp_growth/freq_itemsets_sample.csv")
SEQ_PATTERNS_CSV  = Path("data/output/prefixspan/all_patterns_sample.csv")
CLUSTER_SUMMARY   = Path("data/output/clustering/cluster_summary.csv")


# ─── ES client ────────────────────────────────────────────────────────────────

def _get_es() -> Elasticsearch:
    return Elasticsearch(
        ESConfig.url(),
        http_auth=(ESConfig.USERNAME, ESConfig.PASSWORD)
        if ESConfig.PASSWORD else None,
        request_timeout=5,
    )


# ─── Pydantic models ──────────────────────────────────────────────────────────

class AnomalyRecord(BaseModel):
    block_id:    str
    if_score:    float
    is_anomaly:  int
    detected_at: str | None = None
    source:      str | None = None


class ScoreRequest(BaseModel):
    raw_log_line: str


class ScoreResponse(BaseModel):
    block_id:    str | None
    event_id:    str | None
    if_score:    float | None
    is_anomaly:  int
    message:     str


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """Service health check — returns status of all sub-systems."""
    status = {"api": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}

    # Check ES connectivity
    try:
        es = _get_es()
        es.ping()
        status["elasticsearch"] = "ok"
    except Exception:
        status["elasticsearch"] = "unreachable"

    # Check model files
    status["model_ready"]     = Path("data/models/isolation_forest.pkl").exists()
    status["features_ready"]  = SCORES_CSV.exists()
    status["metrics_ready"]   = METRICS_JSON.exists()

    return status


@app.get("/metrics")
async def get_metrics():
    """
    Return the latest evaluation metrics from evaluation/metrics.py.
    Used by the Kibana/React dashboard summary panel.
    """
    if not METRICS_JSON.exists():
        raise HTTPException(
            status_code=404,
            detail="Metrics not found. Run evaluation/metrics.py first.",
        )
    return json.loads(METRICS_JSON.read_text())


@app.get("/anomalies")
async def list_anomalies(
    page:     int = Query(default=1,   ge=1),
    per_page: int = Query(default=20,  ge=1, le=100),
    min_score:float = Query(default=0.0, ge=0.0, le=1.0),
):
    """
    Paginated list of anomaly blocks, sorted by IF score descending.

    Sources (in priority):
        1. Elasticsearch 'logsense-anomalies' index (real-time)
        2. Local CSV fallback (if ES unavailable)
    """
    try:
        es = _get_es()
        result = es.search(
            index=ESConfig.INDEX_ANOMALIES,
            body={
                "from":  (page - 1) * per_page,
                "size":  per_page,
                "query": {
                    "bool": {
                        "must": [
                            {"term":  {"is_anomaly": 1}},
                            {"range": {"if_score": {"gte": min_score}}},
                        ]
                    }
                },
                "sort": [{"if_score": {"order": "desc"}}],
            },
        )
        hits = result["hits"]["hits"]
        total = result["hits"]["total"]["value"]
        records = [h["_source"] for h in hits]

        return {
            "total":    total,
            "page":     page,
            "per_page": per_page,
            "results":  records,
        }

    except Exception as exc:
        logger.warning("ES query failed: {}. Using CSV fallback.", exc)

    # CSV fallback
    if not SCORES_CSV.exists():
        raise HTTPException(status_code=404, detail="Scores not available.")

    df = pd.read_csv(SCORES_CSV)
    df = df[df["is_anomaly"] == 1]
    df = df[df["if_score"] >= min_score]
    df = df.sort_values("if_score", ascending=False)

    total = len(df)
    slice_df = df.iloc[(page - 1) * per_page: page * per_page]

    return {
        "total":    total,
        "page":     page,
        "per_page": per_page,
        "results":  slice_df.to_dict(orient="records"),
    }


@app.get("/anomalies/{block_id}")
async def get_block_detail(block_id: str):
    """
    Single block detail: IF score + event trace from Elasticsearch.
    """
    try:
        es = _get_es()

        # Try anomaly index first
        try:
            doc = es.get(index=ESConfig.INDEX_ANOMALIES, id=block_id)
            return {"source": "anomaly_index", "data": doc["_source"]}
        except NotFoundError:
            pass

        # Try main logs index
        result = es.search(
            index=ESConfig.INDEX_LOGS,
            body={
                "query": {"term": {"block_id": block_id}},
                "sort":  [{"log_time": {"order": "asc"}}],
                "size":  50,   # Max 50 events per block (HDFS avg = 7)
            },
        )
        hits = result["hits"]["hits"]
        if not hits:
            raise HTTPException(
                status_code=404,
                detail=f"Block {block_id} not found.",
            )

        events = [h["_source"] for h in hits]
        return {
            "block_id":     block_id,
            "event_count":  len(events),
            "events":       events,
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/blocks/search")
async def search_blocks(
    q: str = Query(..., min_length=3, description="Block ID prefix"),
    limit: int = Query(default=10, ge=1, le=50),
):
    """
    Search blocks by ID prefix.
    Used by the dashboard search bar.
    """
    try:
        es = _get_es()
        result = es.search(
            index=ESConfig.INDEX_ANOMALIES,
            body={
                "query": {"prefix": {"block_id": q}},
                "size":  limit,
            },
        )
        return [h["_source"] for h in result["hits"]["hits"]]
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Search unavailable: {exc}")


@app.get("/patterns/frequent")
async def get_frequent_patterns(
    top_n: int = Query(default=20, ge=1, le=100),
):
    """
    Return top-N FP-Growth frequent itemsets.
    Sorted by frequency descending.
    """
    if not FP_PATTERNS_CSV.exists():
        raise HTTPException(
            status_code=404,
            detail="FP-Growth results not found. Run mining/fp_growth.py first.",
        )
    df = pd.read_csv(FP_PATTERNS_CSV).nlargest(top_n, "freq")
    return df.to_dict(orient="records")


@app.get("/patterns/sequential")
async def get_sequential_patterns(
    top_n: int = Query(default=20, ge=1, le=100),
):
    """
    Return top-N PrefixSpan sequential patterns.
    """
    if not SEQ_PATTERNS_CSV.exists():
        raise HTTPException(
            status_code=404,
            detail="PrefixSpan results not found. Run mining/prefixspan.py first.",
        )
    df = pd.read_csv(SEQ_PATTERNS_CSV).nlargest(top_n, "freq")
    return df.to_dict(orient="records")


@app.get("/clusters/summary")
async def get_cluster_summary():
    """Return BisectingKMeans cluster summary (sizes, anomaly ratios)."""
    if not CLUSTER_SUMMARY.exists():
        raise HTTPException(
            status_code=404,
            detail="Cluster summary not found. Run mining/clustering.py first.",
        )
    df = pd.read_csv(CLUSTER_SUMMARY)
    return df.to_dict(orient="records")


@app.get("/batch/history")
async def get_batch_history(last_n: int = Query(default=24, ge=1, le=168)):
    """
    Return the last N batch run records.
    Each record: {run_at, elapsed_secs, new_blocks, anomalies_detected, ...}
    """
    if not BATCH_HISTORY.exists():
        return []

    lines = BATCH_HISTORY.read_text().strip().split("\n")
    records = [json.loads(l) for l in lines if l.strip()]
    return records[-last_n:]


@app.post("/score", response_model=ScoreResponse)
async def score_log_line(request: ScoreRequest):
    """
    On-demand scoring of a single raw log line.

    Pipeline (lightweight, no Spark):
        1. Parse raw line → fields + block_id + event_id
        2. Look up block in feature matrix
        3. Score with pre-loaded IF model
        4. Return score + prediction

    Used by: dashboard "test a log line" input.
    """
    import re
    from parsing.template_mapper import get_mapper
    from anomaly.isolation_forest import IsolationForestModel, DynamicThreshold

    raw = request.raw_log_line.strip()

    # Parse
    match = re.match(
        r"^(?P<date>\d{6})\s+(?P<time>\d{6})\s+(?P<pid>\d+)\s+"
        r"(?P<level>\w+)\s+(?P<component>\S+):\s+(?P<content>.+)$",
        raw,
    )
    if not match:
        return ScoreResponse(
            block_id=None,
            event_id=None,
            if_score=None,
            is_anomaly=0,
            message="Could not parse log line. Check HDFS log format.",
        )

    content = match.group("content")

    # Extract block_id
    block_match = re.search(r"(blk_-?\d+)", content)
    block_id = block_match.group(1) if block_match else None

    # Map to EventID
    mapper = get_mapper()
    event_id = mapper.match(content)

    # Look up in feature matrix
    scores_csv = Path("data/output/block_anomaly_scores.csv")
    if block_id and scores_csv.exists():
        df = pd.read_csv(scores_csv)
        row = df[df["block_id"] == block_id]
        if not row.empty:
            score = float(row.iloc[0]["if_score"])
            label = int(row.iloc[0]["is_anomaly"])
            return ScoreResponse(
                block_id=block_id,
                event_id=event_id,
                if_score=round(score, 4),
                is_anomaly=label,
                message=f"Block found in scores. EventID={event_id}",
            )

    # Block not scored yet → return event_id only
    return ScoreResponse(
        block_id=block_id,
        event_id=event_id,
        if_score=None,
        is_anomaly=0,
        message=(
            f"Block {block_id} not yet scored. "
            f"EventID={event_id}. Run batch job to score."
        ),
    )


@app.get("/stream/events")
async def stream_anomaly_events():
    """
    Server-Sent Events (SSE) endpoint for real-time anomaly feed.

    Polls the Kafka 'hdfs-anomaly-alerts' topic via consumer,
    pushes new events to the dashboard every 2 seconds.

    Frontend usage:
        const es = new EventSource('http://localhost:8000/stream/events');
        es.onmessage = (e) => console.log(JSON.parse(e.data));
    """
    async def _event_generator() -> AsyncIterator[str]:
        from kafka import KafkaConsumer

        consumer = KafkaConsumer(
            KafkaConfig.TOPIC_ALERTS,
            bootstrap_servers=KafkaConfig.BOOTSTRAP_SERVERS,
            auto_offset_reset="latest",
            enable_auto_commit=True,
            group_id="logsense-sse-consumer",
            value_deserializer=lambda v: json.loads(v.decode("utf-8")),
            consumer_timeout_ms=1000,
        )

        from config.settings import KafkaConfig

        try:
            while True:
                for message in consumer:
                    payload = json.dumps(message.value)
                    yield f"data: {payload}\n\n"
                # Send keepalive if no messages
                yield ": keepalive\n\n"
                await asyncio.sleep(2)
        except Exception as exc:
            logger.error("SSE stream error: {}", exc)
        finally:
            consumer.close()

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=APIConfig.HOST,
        port=APIConfig.PORT,
        reload=APIConfig.RELOAD,
        log_level=APIConfig.LOG_LEVEL,
    )