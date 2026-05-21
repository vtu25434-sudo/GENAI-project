"""
FastAPI Backend — Multi-Agent Research Platform
================================================
Endpoints:
  GET  /              → Serves the frontend
  GET  /stream        → SSE streaming of agent activity (topic, page_min, page_max)
  GET  /history       → List all past reports
  GET  /history/{id}  → Retrieve a specific past report
  DELETE /history/{id}→ Delete a past report
  POST /download/docx → Generate Word document from markdown
"""

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse
from langchain_core.messages import HumanMessage
from workflow import app as agent_workflow
import agents
import json
import asyncio
import os
import uuid
from datetime import datetime
from docx import Document
import httpx

app = FastAPI()

os.makedirs("public", exist_ok=True)
os.makedirs("history", exist_ok=True)
os.makedirs("downloads", exist_ok=True)

app.mount("/static", StaticFiles(directory="public"), name="static")


# ── History helpers ─────────────────────────────────────────────────────
def save_to_history(topic: str, content: str, page_min: int, page_max: int):
    rid = str(uuid.uuid4())[:8]
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    record = {
        "id": rid,
        "topic": topic,
        "date": stamp,
        "page_range": f"{page_min}-{page_max}",
        "content": content,
    }
    with open(f"history/{rid}.json", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False)
    return record


# ── Routes ──────────────────────────────────────────────────────────────
@app.get("/")
async def index():
    with open("public/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/models")
async def get_models():
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get("http://localhost:11434/api/tags")
            if response.status_code == 200:
                data = response.json()
                models = [m["name"] for m in data.get("models", [])]
                return JSONResponse(sorted(models))
    except Exception as e:
        print(f"Error fetching Ollama models: {e}")
    # Fallback if ollama isn't responding
    return JSONResponse(["mistral", "llama3", "phi3", "qwen2"])


@app.get("/history")
async def get_history():
    files = [f for f in os.listdir("history") if f.endswith(".json")]
    records = []
    for f in files:
        with open(os.path.join("history", f), "r", encoding="utf-8") as fh:
            data = json.load(fh)
            records.append({
                "id": data["id"],
                "topic": data["topic"],
                "date": data["date"],
                "page_range": data.get("page_range", ""),
            })
    return JSONResponse(sorted(records, key=lambda x: x["date"], reverse=True))


@app.get("/history/{rid}")
async def get_history_item(rid: str):
    path = f"history/{rid}.json"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return JSONResponse(json.load(f))
    return JSONResponse({"error": "Not found"}, status_code=404)


@app.delete("/history/{rid}")
async def delete_history_item(rid: str):
    path = f"history/{rid}.json"
    if os.path.exists(path):
        os.remove(path)
        return JSONResponse({"status": "deleted"})
    return JSONResponse({"error": "Not found"}, status_code=404)


@app.post("/download/docx")
async def download_docx(request: Request):
    data = await request.json()
    md_content = data.get("content", "")

    doc = Document()
    doc.add_heading("AI Research Report", 0)
    for line in md_content.split("\n"):
        cleaned = line.strip()
        if not cleaned:
            continue
        if cleaned.startswith("# "):
            doc.add_heading(cleaned[2:], 1)
        elif cleaned.startswith("## "):
            doc.add_heading(cleaned[3:], 2)
        elif cleaned.startswith("### "):
            doc.add_heading(cleaned[4:], 3)
        elif cleaned.startswith("- ") or cleaned.startswith("* "):
            doc.add_paragraph(cleaned[2:].strip(), style="List Bullet")
        elif len(cleaned) > 2 and cleaned[0].isdigit() and ". " in cleaned[:5]:
            doc.add_paragraph(cleaned.split(". ", 1)[1], style="List Number")
        else:
            doc.add_paragraph(cleaned)

    filepath = f"downloads/report_{uuid.uuid4().hex[:6]}.docx"
    doc.save(filepath)
    return FileResponse(
        path=filepath,
        filename="Research_Report.docx",
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


# ── SSE Stream ──────────────────────────────────────────────────────────
_current_workflow_task = None

@app.get("/stream")
async def stream_agents(topic: str, model: str = "mistral", page_min: int = 5, page_max: int = 10):
    global _current_workflow_task

    # Kill any orphaned ghost tasks running in the background from older sessions
    if _current_workflow_task and not _current_workflow_task.done():
        _current_workflow_task.cancel()

    async def event_generator():
        # Setup the global queue for this run
        queue = asyncio.Queue()
        agents.set_event_queue(queue)

        initial_state = {
            "messages": [HumanMessage(content=f"Research pipeline for: {topic} (using {model})")],
            "topic": topic,
            "model": model,
            "page_min": page_min,
            "page_max": page_max,
            "research": "",
            "sections": [],
            "shared_context": "",
            "section_assignment": {},
            "section_outputs": [],
            "final_report": "",
            "sender": "User",
            "next": "",
        }

        async def run_workflow():
            try:
                final_report = ""
                async for update in agent_workflow.astream(
                    initial_state, stream_mode="updates"
                ):
                    for node_name, node_output in update.items():
                        if node_name.startswith("__"):
                            continue

                        if node_name == "Planner" and "sections" in node_output:
                            await queue.put({
                                "event": "plan",
                                "data": json.dumps({
                                    "sections": node_output["sections"],
                                    "shared_context": node_output.get("shared_context", ""),
                                })
                            })

                        if node_name == "Assembler" and "final_report" in node_output:
                            final_report = node_output["final_report"]

                        if "messages" in node_output:
                            for msg in node_output["messages"]:
                                if hasattr(msg, "content") and msg.content:
                                    agent_label = (
                                        msg.name if hasattr(msg, "name") and msg.name else node_name
                                    )
                                    # Don't double-report writers (they report themselves via queue directly)
                                    if agent_label != "Writers":
                                        await queue.put({
                                            "event": "agent_output",
                                            "data": json.dumps({
                                                "agent": agent_label,
                                                "node": node_name,
                                                "content": msg.content,
                                            })
                                        })

                if final_report:
                    save_to_history(topic, final_report, page_min, page_max)

                await queue.put({
                    "event": "report",
                    "data": json.dumps({"content": final_report})
                })
                await queue.put({
                    "event": "done",
                    "data": json.dumps({"status": "completed"})
                })
            except Exception as e:
                await queue.put({
                    "event": "error",
                    "data": json.dumps({"error": str(e)})
                })

        # Start the graph execution in the background
        global _current_workflow_task
        _current_workflow_task = asyncio.create_task(run_workflow())

        # Yield the starting event
        yield {
            "event": "system",
            "data": json.dumps({
                "message": f"Pipeline started: '{topic}' ({page_min}-{page_max} pages)"
            }),
        }

        # Pull events from the queue and yield to SSE client
        while True:
            item = await queue.get()
            
            # Map raw queue items to SSE format
            if "event" in item:
                yield item
                if item["event"] in ["done", "error"]:
                    break
            elif "type" in item:
                if item["type"] == "stage":
                    yield {
                        "event": "agent_output",
                        "data": json.dumps({
                            "agent": item["agent"],
                            "node": item["agent"],
                            "content": item["status"],
                        })
                    }
                elif item["type"] == "writer_start":
                    yield {
                        "event": "writer_start",
                        "data": json.dumps({"agent": item["agent"]})
                    }
                elif item["type"] == "writer_done":
                    yield {
                        "event": "agent_output",
                        "data": json.dumps({
                            "agent": item["agent"],
                            "node": "Writers",
                            "content": item["content"],
                        })
                    }
            
            queue.task_done()

    return EventSourceResponse(event_generator())


if __name__ == "__main__":
    import uvicorn
    print("=" * 55)
    print("  Multi-Agent Research Platform")
    print("  http://localhost:8000")
    print("=" * 55)
    uvicorn.run(app, host="127.0.0.1", port=8000)
