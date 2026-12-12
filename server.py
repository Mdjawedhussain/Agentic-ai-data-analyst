"""Backend API server for the Interactive Dashboard and 6-Agent Pipeline.

Run:  python server.py
Serves the dashboard HTML at http://localhost:8502 and exposes live /api/* endpoints
backed by SQLite (db.py), the 6-agent pipeline (graph.py), eval results, and logs.
"""

import csv
import glob
import json
import math
import os
from pathlib import Path

from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route
import uvicorn

from db import DB_PATH, ensure_table, run_query, validate_sql
from graph import create_plan, execute_plan, save_log
from llm import get_llm

BASE_DIR = Path(__file__).resolve().parent
DASHBOARD_HTML = BASE_DIR / "dashboard" / "index.html"
EVAL_CSV = BASE_DIR / "eval" / "results.csv"
LOGS_DIR = BASE_DIR / "logs"

PLACEHOLDER_KEYS = {"", "your_groq_api_key_here", "your_google_api_key_here"}


def _llm_status() -> dict:
    load_dotenv(override=True)
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    if provider == "groq":
        key = os.getenv("GROQ_API_KEY", "").strip()
        return {
            "provider": provider,
            "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            "configured": key not in PLACEHOLDER_KEYS,
            "missing_hint": "Set a valid GROQ_API_KEY in .env (or switch LLM_PROVIDER to gemini/ollama).",
        }
    if provider == "gemini":
        key = os.getenv("GOOGLE_API_KEY", "").strip()
        return {
            "provider": provider,
            "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            "configured": key not in PLACEHOLDER_KEYS,
            "missing_hint": "Set a valid GOOGLE_API_KEY in .env (or switch LLM_PROVIDER to groq/ollama).",
        }
    if provider == "ollama":
        return {
            "provider": provider,
            "model": os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
            "configured": True,
            "missing_hint": "",
        }
    return {
        "provider": provider,
        "model": "",
        "configured": False,
        "missing_hint": f"Unsupported LLM_PROVIDER: {provider}",
    }


def _compute_eda() -> dict:
    ensure_table(DB_PATH)

    meta_df = run_query(
        "SELECT COUNT(*) AS total_rows, MIN(order_date) AS min_date, MAX(order_date) AS max_date FROM sales"
    )
    meta = meta_df.iloc[0].to_dict()

    reg_df = run_query(
        """
        SELECT region,
               COUNT(*) AS orders,
               ROUND(SUM(sales), 2) AS sales,
               ROUND(SUM(profit), 2) AS profit,
               ROUND(AVG(sales), 2) AS avg_sales,
               ROUND(SUM(profit) * 100.0 / NULLIF(SUM(sales), 0), 2) AS margin,
               SUM(CASE WHEN profit < 0 THEN 1 ELSE 0 END) AS neg_orders
        FROM sales
        GROUP BY region
        ORDER BY profit DESC
        """
    )

    total_orders = int(reg_df["orders"].sum())
    total_sales = round(float(reg_df["sales"].sum()), 2)
    total_profit = round(float(reg_df["profit"].sum()), 2)
    total_neg = int(reg_df["neg_orders"].sum())
    neg_pct = round(total_neg * 100.0 / total_orders, 1) if total_orders else 0.0

    regions = {
        "All": {
            "orders": total_orders,
            "sales": total_sales,
            "profit": total_profit,
            "avgSales": round(total_sales / total_orders, 2) if total_orders else 0.0,
            "margin": round(total_profit * 100.0 / total_sales, 2) if total_sales else 0.0,
            "note": f"{total_neg:,} negative-profit orders ({neg_pct}%)",
        }
    }

    for _, row in reg_df.iterrows():
        r = str(row["region"])
        p_share = round(float(row["profit"]) * 100.0 / total_profit, 1) if total_profit else 0.0
        s_share = round(float(row["sales"]) * 100.0 / total_sales, 1) if total_sales else 0.0
        regions[r] = {
            "orders": int(row["orders"]),
            "sales": float(row["sales"]),
            "profit": float(row["profit"]),
            "avgSales": float(row["avg_sales"]),
            "margin": float(row["margin"]),
            "note": f"{p_share}% of profit | {s_share}% of sales",
        }

    cat_df = run_query(
        """
        SELECT category,
               ROUND(SUM(sales), 2) AS sales,
               ROUND(SUM(profit), 2) AS profit
        FROM sales
        GROUP BY category
        ORDER BY category
        """
    )

    yearly_df = run_query(
        """
        SELECT strftime('%Y', order_date) AS year,
               ROUND(SUM(sales), 2) AS sales,
               ROUND(SUM(profit), 2) AS profit
        FROM sales
        GROUP BY year
        ORDER BY year
        """
    )

    disc_df = run_query(
        """
        SELECT CAST(ROUND(discount * 100) AS INTEGER) AS disc_pct,
               ROUND(AVG(profit), 2) AS avg_profit
        FROM sales
        GROUP BY disc_pct
        ORDER BY disc_pct
        """
    )

    sub_df = run_query(
        """
        SELECT sub_category AS sub,
               category AS cat,
               COUNT(*) AS orders,
               SUM(quantity) AS qty,
               ROUND(SUM(sales), 2) AS sales,
               ROUND(SUM(profit), 2) AS profit
        FROM sales
        GROUP BY sub_category, category
        ORDER BY profit DESC
        """
    )

    return {
        "dataset": {
            "db_path": DB_PATH,
            "total_rows": int(meta["total_rows"]),
            "min_date": str(meta["min_date"]),
            "max_date": str(meta["max_date"]),
        },
        "llm": _llm_status(),
        "regions": regions,
        "regionProfit": {
            "labels": reg_df["region"].astype(str).tolist(),
            "values": [float(v) for v in reg_df["profit"].tolist()],
        },
        "categories": {
            "labels": cat_df["category"].astype(str).tolist(),
            "salesM": [round(float(v) / 1e6, 2) for v in cat_df["sales"].tolist()],
            "profitM": [round(float(v) / 1e6, 2) for v in cat_df["profit"].tolist()],
            "sales": [float(v) for v in cat_df["sales"].tolist()],
            "profit": [float(v) for v in cat_df["profit"].tolist()],
        },
        "yearly": {
            "labels": yearly_df["year"].astype(str).tolist(),
            "salesM": [round(float(v) / 1e6, 2) for v in yearly_df["sales"].tolist()],
            "profitM": [round(float(v) / 1e6, 2) for v in yearly_df["profit"].tolist()],
            "sales": [float(v) for v in yearly_df["sales"].tolist()],
            "profit": [float(v) for v in yearly_df["profit"].tolist()],
        },
        "discounts": {
            "labels": [f"{int(v)}%" for v in disc_df["disc_pct"].tolist()],
            "avgProfit": [float(v) for v in disc_df["avg_profit"].tolist()],
        },
        "subcats": [
            {
                "sub": str(r["sub"]),
                "cat": str(r["cat"]),
                "orders": int(r["orders"]),
                "qty": int(r["qty"]),
                "sales": float(r["sales"]),
                "profit": float(r["profit"]),
            }
            for _, r in sub_df.iterrows()
        ],
    }


def _compute_benchmark() -> dict:
    if not EVAL_CSV.is_file():
        return {"summary": {}, "rows": []}

    grouped = {}
    with EVAL_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            qid = int(row["id"])
            entry = grouped.setdefault(
                qid,
                {
                    "id": qid,
                    "q": row["question"],
                    "exp": row["expected"],
                    "fault": row["fault_mode"],
                    "ma": False,
                    "sa": False,
                    "calls": 0,
                    "sa_calls": 0,
                    "replans": 0,
                    "critic_rejections": 0,
                    "ma_status": "",
                },
            )
            correct = str(row["correct"]).strip().lower() == "true"
            if row["system"] == "multi-agent":
                entry["ma"] = correct
                entry["calls"] = int(row["llm_calls"])
                entry["replans"] = int(row["replans"])
                entry["critic_rejections"] = int(row["critic_rejections"])
                entry["ma_status"] = row["status"]
            elif row["system"] == "single-agent":
                entry["sa"] = correct
                entry["sa_calls"] = int(row["llm_calls"])

    rows = []
    for qid in sorted(grouped):
        e = grouped[qid]
        if e["fault"] == "sql_typo" and e["ma"]:
            loops = "SQL Retry"
        elif e["replans"] > 0:
            loops = f"{e['replans']} Re-Plan"
        elif e["critic_rejections"] > 0:
            loops = f"{e['critic_rejections']} Critic Fix"
        else:
            loops = "0R / 0C"
        e["loops"] = loops
        rows.append(e)

    total = len(rows) or 1
    ma_pass = sum(1 for r in rows if r["ma"])
    sa_pass = sum(1 for r in rows if r["sa"])
    sql_faults = [r for r in rows if r["fault"] == "sql_typo"]
    hal_faults = [r for r in rows if r["fault"] == "hallucinate_report"]

    summary = {
        "total": len(rows),
        "ma_pass": ma_pass,
        "sa_pass": sa_pass,
        "ma_acc_pct": round(ma_pass * 100.0 / total, 1),
        "sa_acc_pct": round(sa_pass * 100.0 / total, 1),
        "ma_avg_calls": round(sum(r["calls"] for r in rows) / total, 2),
        "sa_avg_calls": round(sum(r["sa_calls"] for r in rows) / total, 2),
        "ma_sql_recovery_pct": round(
            sum(1 for r in sql_faults if r["ma"]) * 100.0 / len(sql_faults), 1
        )
        if sql_faults
        else 100.0,
        "sa_sql_recovery_pct": round(
            sum(1 for r in sql_faults if r["sa"]) * 100.0 / len(sql_faults), 1
        )
        if sql_faults
        else 0.0,
        "ma_hal_catch_pct": round(
            sum(1 for r in hal_faults if r["ma"]) * 100.0 / len(hal_faults), 1
        )
        if hal_faults
        else 100.0,
        "sa_hal_catch_pct": round(
            sum(1 for r in hal_faults if r["sa"]) * 100.0 / len(hal_faults), 1
        )
        if hal_faults
        else 0.0,
    }
    return {"summary": summary, "rows": rows}


def _load_artifacts() -> dict:
    artifacts = {}
    source_map = {
        "graph.py": BASE_DIR / "graph.py",
        "db.py": BASE_DIR / "db.py",
        "agents/critic_agent.py": BASE_DIR / "agents" / "critic_agent.py",
        "server.py": BASE_DIR / "server.py",
    }
    for label, path in source_map.items():
        if path.is_file():
            artifacts[label] = path.read_text(encoding="utf-8")

    log_files = sorted(
        glob.glob(str(LOGS_DIR / "*.json")),
        key=os.path.getmtime,
        reverse=True,
    )[:8]
    for lp in log_files:
        p = Path(lp)
        artifacts[f"logs/{p.name}"] = p.read_text(encoding="utf-8")

    return {"artifacts": artifacts}


async def home(request):
    return FileResponse(DASHBOARD_HTML)


async def api_health(request):
    return JSONResponse({"ok": True, "llm": _llm_status(), "db_path": DB_PATH})


async def api_eda(request):
    try:
        data = await run_in_threadpool(_compute_eda)
        return JSONResponse(data)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


async def api_benchmark(request):
    try:
        data = await run_in_threadpool(_compute_benchmark)
        return JSONResponse(data)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


async def api_artifacts(request):
    try:
        data = await run_in_threadpool(_load_artifacts)
        return JSONResponse(data)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


async def api_validate_sql(request):
    try:
        body = await request.json()
        sql = body.get("sql", "")
        cleaned = validate_sql(sql)
        return JSONResponse({"ok": True, "cleaned_sql": cleaned})
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


async def api_plan(request):
    try:
        body = await request.json()
        question = (body.get("question") or "").strip()
        if not question:
            return JSONResponse({"error": "Question is required."}, status_code=400)

        status = _llm_status()
        if not status["configured"]:
            return JSONResponse(
                {
                    "error": f"LLM provider '{status['provider']}' is not configured with a real API key. {status['missing_hint']}",
                    "llm": status,
                },
                status_code=400,
            )

        def _run():
            llm = get_llm()
            plan, trace = create_plan(question, llm, DB_PATH)
            return {"plan": plan, "trace": trace, "llm_calls": llm.calls}

        result = await run_in_threadpool(_run)
        return JSONResponse(result)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


async def api_execute(request):
    try:
        body = await request.json()
        question = (body.get("question") or "").strip()
        plan = body.get("plan")
        use_critic = bool(body.get("use_critic", True))
        trace = body.get("trace") or []

        if not question or not isinstance(plan, dict):
            return JSONResponse(
                {"error": "Both 'question' and 'plan' are required."}, status_code=400
            )

        status = _llm_status()
        if not status["configured"]:
            return JSONResponse(
                {
                    "error": f"LLM provider '{status['provider']}' is not configured with a real API key. {status['missing_hint']}",
                    "llm": status,
                },
                status_code=400,
            )

        def _run():
            llm = get_llm()
            res = execute_plan(
                question,
                plan,
                llm,
                db_path=DB_PATH,
                use_critic=use_critic,
                trace=trace,
                log_dir=str(LOGS_DIR),
            )
            log_path = save_log(res, log_dir=str(LOGS_DIR))
            raw_rows = (
                []
                if res.get("df") is None
                else res["df"].head(100).to_dict(orient="records")
            )
            rows = [
                {
                    k: (None if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v)
                    for k, v in r.items()
                }
                for r in raw_rows
            ]
            return {
                "question": res.get("question"),
                "status": res.get("status"),
                "sql": res.get("sql"),
                "rows": rows,
                "stats": res.get("stats"),
                "viz_spec": (res.get("viz") or {}).get("spec"),
                "report": res.get("report"),
                "critic": res.get("critic"),
                "trace": res.get("trace"),
                "replans": res.get("replans", 0),
                "revisions": res.get("revisions", 0),
                "llm_calls": res.get("llm_calls", 0) + 1,  # +1 for planner step
                "seconds": res.get("seconds", 0),
                "log_file": os.path.basename(log_path),
            }

        result = await run_in_threadpool(_run)
        return JSONResponse(result)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


routes = [
    Route("/", home, methods=["GET"]),
    Route("/index.html", home, methods=["GET"]),
    Route("/Agentic_Data_Analyst_Dashboard.html", home, methods=["GET"]),
    Route("/api/health", api_health, methods=["GET"]),
    Route("/api/eda", api_eda, methods=["GET"]),
    Route("/api/benchmark", api_benchmark, methods=["GET"]),
    Route("/api/artifacts", api_artifacts, methods=["GET"]),
    Route("/api/validate-sql", api_validate_sql, methods=["POST"]),
    Route("/api/plan", api_plan, methods=["POST"]),
    Route("/api/execute", api_execute, methods=["POST"]),
]

app = Starlette(routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8502)
