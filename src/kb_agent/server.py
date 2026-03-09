from __future__ import annotations

import json
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from fastapi import FastAPI
from fastapi import File
from fastapi import Form
from fastapi import HTTPException
from fastapi import UploadFile
from fastapi.responses import FileResponse
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pydantic import Field

from .config_loader import load_schema_configs, load_settings
from .dynamic_provider import MCPDynamicProvider
from .indexer import IncrementalIndexer
from .llm_client import LLMClient
from .output_validator import OutputValidator
from .planner_agent import ActivityPlannerAgent
from .planner_context import PlannerContextBuilder
from .prompt_builder import PromptBuilder
from .slot_manager import SlotManager
from .vector_store import ChromaStore


class SearchRequest(BaseModel):
    collection: str
    query: str
    top_k: int = 5


class IndexRequest(BaseModel):
    schema_name: str | None = None


class AnalyzeRequest(BaseModel):
    filename: str
    sheet_name: str | None = None


class RegisterSchemaRequest(BaseModel):
    filename: str
    sheet_name: str
    schema_name: str
    collection: str
    id_field: str
    text_fields: list[str]
    metadata_fields: list[str] = []


class UpdateSchemaRequest(BaseModel):
    schema_name: str
    text_fields: list[str]
    metadata_fields: list[str] = []
    id_field: str | None = None


class PlannerContextRequest(BaseModel):
    user_goal: str
    platform: str
    store_no: str | None = None
    collections: list[str] | None = None
    top_k: int = 5


class PlannerPlanRequest(BaseModel):
    user_goal: str
    platform: str
    store_no: str | None = None
    collections: list[str] | None = None
    top_k: int = 5
    user_profile: dict[str, Any] = Field(default_factory=dict)
    force_activity_type: str | None = None
    force_depth_level: str | None = None
    conversation_history: list[dict[str, str]] = Field(default_factory=list)


def _extract_template_fields(text_template: str) -> list[str]:
    return sorted(set(re.findall(r"\{([^{}]+)\}", text_template or "")))


def _update_template_fields(text_template: str, schema_name: str, text_fields: list[str]) -> str:
    old_lines = (text_template or "").splitlines()
    old_map: dict[str, str] = {}
    for line in old_lines:
        found = re.findall(r"\{([^{}]+)\}", line)
        if found:
            old_map[found[0]] = line

    lines = [f"[{schema_name}]"]
    for field in text_fields:
        if field in old_map:
            lines.append(old_map[field])
        else:
            lines.append(f"{field}: {{{field}}}")
    return "\n".join(lines)


def _safe_name(raw: str) -> str:
    s = raw.strip().lower()
    s = re.sub(r"[^a-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "table"


def _resolve_source_file(source_dir: Path, file_pattern: str) -> Path:
    # Explicit file name is preferred; wildcard pattern falls back to latest matched file.
    direct = source_dir / file_pattern
    if direct.exists():
        return direct
    matches = sorted(source_dir.glob(file_pattern))
    if not matches:
        raise FileNotFoundError(f"No source file matched pattern={file_pattern}")
    return matches[-1]


def create_app(root_dir: Path | None = None) -> FastAPI:
    root = (root_dir or Path(".")).resolve()
    config_dir = root / "config"
    settings = load_settings(config_dir)

    chroma_dir = Path(settings["paths"]["chroma_dir"])
    if not chroma_dir.is_absolute():
        chroma_dir = root / chroma_dir

    model_name = settings["embedding"]["model_name"]
    store: ChromaStore | None = None

    def get_store() -> ChromaStore:
        nonlocal store
        if store is None:
            store = ChromaStore(chroma_dir, model_name)
        return store

    app = FastAPI(title="KB Agent API", version="1.0.0")

    static_dir = root / "web"
    source_dir = root / "source"
    schema_dir = config_dir / "schemas"
    source_dir.mkdir(parents=True, exist_ok=True)
    schema_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/api/collections")
    def collections() -> dict[str, Any]:
        schemas = load_schema_configs(config_dir / "schemas")
        data = [
            {
                "schema": s["name"],
                "collection": s["collection"],
                "sheet": s["sheet_name"],
                "file_pattern": s["file_pattern"],
            }
            for s in schemas
        ]
        return {"items": data}

    @app.get("/api/schema/{schema_name}")
    def get_schema(schema_name: str) -> dict[str, Any]:
        path = schema_dir / f"{schema_name}.yaml"
        if not path.exists():
            available = [p.stem for p in sorted(schema_dir.glob("*.yaml"))]
            raise HTTPException(
                status_code=404,
                detail={
                    "message": "Schema not found",
                    "schema": schema_name,
                    "available": available,
                },
            )
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return {
            "name": data.get("name", schema_name),
            "collection": data.get("collection", ""),
            "file_pattern": data.get("file_pattern", ""),
            "sheet_name": data.get("sheet_name", ""),
            "id_field": data.get("id_field", ""),
            "text_fields": _extract_template_fields(data.get("text_template", "")),
            "metadata_fields": data.get("metadata_fields", []),
        }

    @app.get("/api/files")
    def files() -> dict[str, Any]:
        items = []
        for p in sorted(source_dir.glob("*.xlsx")):
            items.append({"filename": p.name, "size": p.stat().st_size})
        return {"items": items}

    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...)) -> dict[str, Any]:
        name = Path(file.filename or "uploaded.xlsx").name
        if not name.lower().endswith(".xlsx"):
            raise HTTPException(status_code=400, detail="Only .xlsx is supported")

        target = source_dir / name
        data = await file.read()
        target.write_bytes(data)
        return {"ok": True, "filename": name, "size": len(data)}

    @app.post("/api/analyze")
    def analyze(req: AnalyzeRequest) -> dict[str, Any]:
        target = source_dir / req.filename
        if not target.exists():
            raise HTTPException(status_code=404, detail="File not found")

        xls = pd.ExcelFile(target)
        sheet = req.sheet_name or xls.sheet_names[0]
        if sheet not in xls.sheet_names:
            raise HTTPException(status_code=400, detail="Invalid sheet_name")

        df = pd.read_excel(target, sheet_name=sheet)
        columns = []
        for c in df.columns:
            columns.append(
                {
                    "name": str(c),
                    "null_ratio": float(df[c].isna().mean()),
                    "dtype": str(df[c].dtype),
                }
            )

        sample = []
        for _, row in df.head(2).iterrows():
            one = {}
            for k, v in row.to_dict().items():
                one[str(k)] = "" if pd.isna(v) else str(v)
            sample.append(one)

        return {
            "filename": req.filename,
            "sheets": xls.sheet_names,
            "selected_sheet": sheet,
            "rows": int(len(df)),
            "columns": columns,
            "sample": sample,
        }

    @app.post("/api/register_schema")
    def register_schema(req: RegisterSchemaRequest) -> dict[str, Any]:
        if not req.text_fields:
            raise HTTPException(status_code=400, detail="text_fields can not be empty")

        target = source_dir / req.filename
        if not target.exists():
            raise HTTPException(status_code=404, detail="File not found")

        schema_name = _safe_name(req.schema_name)
        collection = _safe_name(req.collection)

        lines = [f"[{schema_name}]"]
        for field in req.text_fields:
            lines.append(f"{field}: {{{field}}}")
        text_template = "\n".join(lines)

        schema_data = {
            "name": schema_name,
            "collection": collection,
            "file_pattern": req.filename,
            "sheet_name": req.sheet_name,
            "id_field": req.id_field,
            "text_template": text_template,
            "metadata_fields": req.metadata_fields,
            "drop_if_null_ratio_above": 0.98,
        }

        out = schema_dir / f"{schema_name}.yaml"
        with out.open("w", encoding="utf-8") as f:
            yaml.safe_dump(schema_data, f, allow_unicode=True, sort_keys=False)

        return {
            "ok": True,
            "schema_file": out.name,
            "schema": schema_name,
            "collection": collection,
        }

    @app.post("/api/update_schema")
    def update_schema(req: UpdateSchemaRequest) -> dict[str, Any]:
        if not req.text_fields:
            raise HTTPException(status_code=400, detail="text_fields can not be empty")

        path = schema_dir / f"{req.schema_name}.yaml"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Schema not found")

        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        data["text_template"] = _update_template_fields(
            data.get("text_template", ""),
            data.get("name", req.schema_name),
            req.text_fields,
        )
        data["metadata_fields"] = req.metadata_fields
        if req.id_field:
            data["id_field"] = req.id_field

        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

        return {"ok": True, "schema": req.schema_name}

    @app.post("/api/append_data")
    async def append_data(
        schema_name: str = Form(...),
        file: UploadFile = File(...),
        auto_index: bool = Form(True),
    ) -> dict[str, Any]:
        schema_path = schema_dir / f"{schema_name}.yaml"
        if not schema_path.exists():
            raise HTTPException(status_code=404, detail=f"Schema not found: {schema_name}")

        with schema_path.open("r", encoding="utf-8") as f:
            schema = yaml.safe_load(f) or {}

        file_pattern = str(schema.get("file_pattern", "")).strip()
        sheet_name = str(schema.get("sheet_name", "")).strip()
        id_field = str(schema.get("id_field", "")).strip()
        if not file_pattern or not sheet_name:
            raise HTTPException(status_code=400, detail="Schema missing file_pattern or sheet_name")

        try:
            target_file = _resolve_source_file(source_dir, file_pattern)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        incoming_df = pd.read_excel(BytesIO(raw), sheet_name=0)
        target_df = pd.read_excel(target_file, sheet_name=sheet_name)

        before_rows = len(target_df)

        all_cols = list(dict.fromkeys(list(target_df.columns) + list(incoming_df.columns)))
        target_df = target_df.reindex(columns=all_cols)
        incoming_df = incoming_df.reindex(columns=all_cols)
        merged = pd.concat([target_df, incoming_df], ignore_index=True)

        deduped = False
        if id_field and id_field in merged.columns:
            deduped = True
            merged = merged.drop_duplicates(subset=[id_field], keep="last")

        after_rows = len(merged)

        with pd.ExcelWriter(target_file, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
            merged.to_excel(writer, sheet_name=sheet_name, index=False)

        result: dict[str, Any] = {
            "ok": True,
            "schema": schema_name,
            "target_file": target_file.name,
            "before_rows": before_rows,
            "incoming_rows": len(incoming_df),
            "after_rows": after_rows,
            "deduped_by_id": deduped,
            "id_field": id_field,
        }

        if auto_index:
            indexer = IncrementalIndexer(root)
            stats = indexer.run(only_schema=schema_name)
            result["index"] = [
                {
                    "schema": s.schema,
                    "total_rows": s.total_rows,
                    "upserted": s.inserted_or_updated,
                    "deleted": s.deleted,
                    "unchanged": s.unchanged,
                }
                for s in stats
            ]

        return result

    @app.post("/api/index")
    def index(req: IndexRequest) -> dict[str, Any]:
        try:
            indexer = IncrementalIndexer(root)
            stats = indexer.run(only_schema=req.schema_name)
            return {
                "items": [
                    {
                        "schema": s.schema,
                        "total_rows": s.total_rows,
                        "upserted": s.inserted_or_updated,
                        "deleted": s.deleted,
                        "unchanged": s.unchanged,
                    }
                    for s in stats
                ]
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"index_error: {exc}")

    @app.post("/api/search")
    def search(req: SearchRequest) -> dict[str, Any]:
        store_obj = get_store()
        result = store_obj.query(
            collection_name=req.collection,
            query_text=req.query,
            top_k=req.top_k,
        )
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]

        items = []
        for i, doc in enumerate(docs):
            items.append(
                {
                    "rank": i + 1,
                    "distance": dists[i] if i < len(dists) else None,
                    "metadata": metas[i] if i < len(metas) else {},
                    "document": doc,
                }
            )
        return {"items": items}

    @app.post("/api/planner/context")
    def planner_context(req: PlannerContextRequest) -> dict[str, Any]:
        schemas = load_schema_configs(config_dir / "schemas")
        provider = MCPDynamicProvider(settings)
        builder = PlannerContextBuilder(
            store=get_store(),
            dynamic_provider=provider,
            schema_configs=schemas,
            top_k=req.top_k,
        )
        return builder.build(
            user_goal=req.user_goal,
            platform=req.platform,
            store_no=req.store_no,
            collections=req.collections,
        )

    @app.post("/api/planner/plan")
    def planner_plan(req: PlannerPlanRequest) -> dict[str, Any]:
        schemas = load_schema_configs(config_dir / "schemas")
        provider = MCPDynamicProvider(settings)
        builder = PlannerContextBuilder(
            store=get_store(),
            dynamic_provider=provider,
            schema_configs=schemas,
            top_k=req.top_k,
        )

        slot_manager = SlotManager(config_dir)
        llm_client = LLMClient(settings)
        prompt_builder = PromptBuilder(slot_manager)
        output_validator = OutputValidator()

        agent = ActivityPlannerAgent(
            llm_client=llm_client,
            slot_manager=slot_manager,
            context_builder=builder,
            prompt_builder=prompt_builder,
            output_validator=output_validator,
        )
        result = agent.plan(
            user_goal=req.user_goal,
            platform=req.platform,
            store_no=req.store_no,
            collections=req.collections,
            top_k=req.top_k,
            user_profile=req.user_profile,
            force_activity_type=req.force_activity_type,
            force_depth_level=req.force_depth_level,
            conversation_history=req.conversation_history,
        )
        return {
            "ok": result.ok,
            "activity_type": result.activity_type,
            "depth_level": result.depth_level,
            "missing_slots": result.missing_slots,
            "follow_up_questions": result.follow_up_questions,
            "plan": result.plan,
            "validation": result.validation,
            "context": result.context,
            "model_error": result.model_error,
        }

    @app.post("/api/planner/plan_stream")
    def planner_plan_stream(req: PlannerPlanRequest) -> StreamingResponse:
        schemas = load_schema_configs(config_dir / "schemas")
        provider = MCPDynamicProvider(settings)
        builder = PlannerContextBuilder(
            store=get_store(),
            dynamic_provider=provider,
            schema_configs=schemas,
            top_k=req.top_k,
        )

        slot_manager = SlotManager(config_dir)
        llm_client = LLMClient(settings)
        prompt_builder = PromptBuilder(slot_manager)
        output_validator = OutputValidator()

        agent = ActivityPlannerAgent(
            llm_client=llm_client,
            slot_manager=slot_manager,
            context_builder=builder,
            prompt_builder=prompt_builder,
            output_validator=output_validator,
        )

        def event_stream() -> Any:
            for event in agent.plan_stream(
                user_goal=req.user_goal,
                platform=req.platform,
                store_no=req.store_no,
                collections=req.collections,
                top_k=req.top_k,
                user_profile=req.user_profile,
                force_activity_type=req.force_activity_type,
                force_depth_level=req.force_depth_level,
                conversation_history=req.conversation_history,
            ):
                payload = json.dumps(event, ensure_ascii=False)
                yield f"data: {payload}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    return app


app = create_app()
