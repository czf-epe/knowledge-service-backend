# -*- coding: utf-8 -*-
"""
知识可视化生成服务（FastAPI + RAG）

业务流程：
    前端提交【学历 + 输出形式 + 搜索内容】
      -> 后端创建异步任务，立刻返回 task_id
      -> 后台任务第一步：调用知乎搜索 API 拿到真实资料
      -> 后台任务第二步：资料 + 学历 + 格式要求拼成 Prompt，调用知乎直答大模型
      -> 前端轮询 /look/{task_id} 获取结果

接口清单：
    POST   /generate                 创建生成任务
    GET    /look/{task_id}           轮询任务状态 / 获取结果
    GET    /history                  历史搜索记录列表
    DELETE /delete/history/{task_id} 删除指定历史记录

启动方式：
    set ZHIHU-API-KEY=你的密钥        (Windows CMD)
    $env:"ZHIHU-API-KEY"="你的密钥"   (PowerShell)
    export ZHIHU-API-KEY=你的密钥     (Linux / macOS)
    uvicorn main:app --reload --port 8000
"""

import os
import re
import json
import time
import uuid
import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# 一、基础配置
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("knowledge-service")

# 知乎开放平台接口地址
ZHIHU_SEARCH_URL = "https://developer.zhihu.com/api/v1/content/zhihu_search"
ZHIHU_CHAT_URL = "https://developer.zhihu.com/v1/chat/completions"
ZHIHU_MODEL = "zhida-fast-1p5"

# 网络超时（秒）：搜索较快，大模型生成留足时间
SEARCH_TIMEOUT = 20.0
CHAT_TIMEOUT = 120.0



# 历史记录条数上限，防止长期运行内存无限增长
HISTORY_MAX_SIZE = 200

# 环境变量读取 API Key（注意 key 名带中划线，必须用 os.getenv 读取）
api_key = os.getenv("ZHIHU-API-KEY")


def get_api_key() -> str:
    """获取密钥，缺失时直接抛错，避免带着空密钥去请求接口。"""
    if not api_key:
        raise ValueError("未找到 ZHIHU-API-KEY")
    return api_key


def build_headers(with_json: bool = False) -> Dict[str, str]:
    """构造知乎开放接口通用请求头（含秒级时间戳）。"""
    headers = {
        "Authorization": f"Bearer {get_api_key()}",
        "X-Request-Timestamp": str(int(time.time())),  # 当前秒级时间戳
    }
    if with_json:
        headers["Content-Type"] = "application/json"
    return headers


# ---------------------------------------------------------------------------
# 二、内存存储（任务状态 + 历史记录）
# ---------------------------------------------------------------------------

# 任务表：task_id -> 任务详情（status: pending / completed / failed）
TASKS: Dict[str, Dict[str, Any]] = {}

# 历史记录表：按时间倒序保存用户的每一次搜索
HISTORY: List[Dict[str, Any]] = []

# 内存读写锁，防止后台任务与接口并发修改字典/列表
STORE_LOCK = asyncio.Lock()

# 后台任务强引用集合：
# asyncio 事件循环只持有 Task 的弱引用，create_task 的返回值若不保存，
# 任务可能在执行途中被垃圾回收，表现为前端一直轮询到 pending。
BACKGROUND_TASKS: set = set()


# ---------------------------------------------------------------------------
# 三、统一响应格式
# ---------------------------------------------------------------------------

def make_response(code: int, message: str, data: Any = None) -> JSONResponse:
    """所有接口统一返回 {"code": ..., "message": ..., "data": ...}"""
    return JSONResponse(
        status_code=200,  # HTTP 层固定 200，业务状态由 code 字段表达，方便前端统一处理
        content={"code": code, "message": message, "data": data},
    )


# ---------------------------------------------------------------------------
# 四、请求参数模型（Pydantic 校验）
# ---------------------------------------------------------------------------

# 输出形式映射：把前端传来的中文叫法转成后端内部代号
# key = 前端实际传来的值（与前端约定：只有这三种中文叫法）
# value = 后端内部代号，供 FORMAT_SPEC 查表取 Prompt 模板，不可改动
OUTPUT_FORMAT_MAP = {
    "思维导图": "mindmap",
    "知识卡片": "card",
    "金字塔图": "pyramid",
}
# 学历 -> 讲解深度，让同一个知识点对不同用户呈现不同难度
EDUCATION_STYLE_MAP = {
    "初中及以下": "用通俗语言和贴近日常的例子，出现术语时必须立刻解释。",
    "高中": "可使用基础学科术语，结合课本常见例子，适当说明原理推导。",
    "大学": "可使用专业术语和标准定义，兼顾原理与应用，适度引入学科框架。可适当深入原理、方法论与研究脉络，可提及关键模型、流派与局限。",
}

class GenerateRequest(BaseModel):
    """POST /generate 的请求体，三个字段均不允许为空。"""

    education_level: str = Field(..., description="学历，如：初中及以下 / 高中 / 大学")
    output_format: str = Field(..., description="输出形式：思维导图 / 知识卡片 / 金字塔图")
    search_query: str = Field(..., description="用户想了解的知识内容")

    @field_validator("education_level", "output_format", "search_query")
    @classmethod
    def not_blank(cls, v: str, info) -> str:
        """去掉首尾空格后不能为空字符串。"""
        if v is None or not str(v).strip():
            raise ValueError(f"{info.field_name} 不能为空")
        return str(v).strip()

    @field_validator("output_format")
    @classmethod
    def check_format(cls, v: str) -> str:
        """校验并归一化输出形式：中文叫法 -> 内部代号。"""
        normalized = OUTPUT_FORMAT_MAP.get(v.strip())
        if not normalized:
            raise ValueError("output_format 仅支持 思维导图 / 知识卡片 / 金字塔图")
        return normalized

    @field_validator("education_level")
    @classmethod
    def check_education(cls, v: str) -> str:
        """校验并归一化输出形式：中文叫法 -> 内部代号。"""
        if v.strip() not in EDUCATION_STYLE_MAP.keys():
            raise ValueError("education_level 仅支持 初中及以下 / 高中 / 大学")
        return v.strip()

# ---------------------------------------------------------------------------
# 五、Prompt 构造（按输出形式约定不同的 JSON 结构）
# ---------------------------------------------------------------------------

# 每种输出形式对应的结构说明与示例，强约束模型输出
FORMAT_SPEC: Dict[str, str] = {
    "mindmap": (
        "输出形式为【思维导图】，必须返回树形 JSON，结构如下：\n"
        '{"type":"mindmap","title":"中心主题",'
        '"root":{"name":"中心主题","children":['
        '{"name":"一级分支","children":[{"name":"二级分支","children":[]}]}'
        "]}}\n"
        "要求：根节点为核心概念；一级分支 4-6 个，覆盖定义、原理、应用、易错点等维度；"
        "每个一级分支下 2-4 个二级分支；叶子节点的 children 必须是空数组 []；"
        "节点 name 控制在 20 字以内，短语化表达。"
    ),
    "card": (
        "输出形式为【小卡片】，必须返回数组 JSON，结构如下：\n"
        '{"type":"card","title":"知识点总标题","cards":['
        '{"id":1,"front":"卡片正面-一个问题或概念名","back":"卡片背面-简明解释",'
        '"tag":"分类标签","key_points":["要点1","要点2"]}'
        "]}\n"
        "要求：cards 数组包含 5-8 张卡片；id 从 1 递增；front 不超过 30 字；"
        "back 为 60-150 字的完整解释；key_points 为 2-4 条短要点。"
    ),
    "pyramid": (
        "输出形式为【金字塔】，必须返回层级 JSON，结构如下：\n"
        '{"type":"pyramid","title":"金字塔主题","levels":['
        '{"level":1,"name":"顶层-核心结论","desc":"该层说明","items":["要点1","要点2"]}'
        "]}\n"
        "要求：levels 自顶向下 3-5 层，level 从 1 递增；顶层是最核心的结论或总纲，"
        "越往下越具体（支撑论据、方法细节、实例）；每层 items 为 2-5 条短要点；"
        "desc 为 30-80 字的层级说明。"
    ),
}



def build_prompt(education_level: str, output_format: str, search_query: str, reference: str) -> str:
    """把检索到的资料 + 学历 + 输出格式要求拼成最终 Prompt。"""
    # 学历风格：已用白名单校验,兜底仅仅作为以防万一
    education_prompt=EDUCATION_STYLE_MAP.get(education_level,f"面向学历为「{education_level}」的学习者，语言难度与示例贴合其认知水平。",)
    spec = FORMAT_SPEC[output_format]
    reference_text = reference.strip() if reference.strip() else "（本次未检索到外部资料，请基于你自身的可靠知识作答，不要编造来源。）"

    prompt = f"""你是一位擅长把复杂知识结构化的教学专家。

【用户想了解的知识】
{search_query}

【用户学历】
{education_level}

【讲解要求】
{education_prompt}

【可参考的检索资料】
{reference_text}

【输出结构要求】
{spec}

【严格约束】
1. 请严格以 JSON 格式返回数据，不要包含任何 Markdown 标记或额外解释。
2. 不要输出 ```json 代码块围栏，不要在 JSON 前后添加任何文字。
3. 所有字段名必须与上面给定的结构完全一致，字符串使用中文。
4. 内容必须紧扣用户的搜索主题，优先采用检索资料中的事实；资料不足时用通识知识补全，但不得编造数据和出处。
5. 直接输出 JSON 对象本身。"""
    return prompt


# ---------------------------------------------------------------------------
# 六、第一步：调用知乎搜索 API（RAG 的检索环节）
# ---------------------------------------------------------------------------

async def zhihu_search(search_query: str, count: int = 5) -> str:
    """
    调用知乎搜索接口，返回拼好的资料摘要文本。
    检索失败不中断主流程（降级为纯模型生成），只返回空字符串。
    """
    try:
        async with httpx.AsyncClient(timeout=SEARCH_TIMEOUT) as client:
            resp = await client.get(
                ZHIHU_SEARCH_URL,
                headers=build_headers(),
                params={"Query": search_query, "count": count},
            )
            resp.raise_for_status()
            result = resp.json()
    except Exception as exc:  # 超时、网络错误、非 2xx、JSON 解析失败都在这里兜住
        logger.warning("知乎搜索失败，降级为纯模型生成：%s", exc)
        return ""

    # 兼容多种返回层级：data / results / items
    items: List[Any] = []
    if isinstance(result, dict):
        for key in ("data", "results", "items", "search_result"):
            value = result.get(key)
            if isinstance(value, list):
                items = value
                break
            if isinstance(value, dict):
                for sub_key in ("items", "results", "list"):
                    if isinstance(value.get(sub_key), list):
                        items = value[sub_key]
                        break
                if items:
                    break
    elif isinstance(result, list):
        items = result

    # 逐条抽取标题与正文摘要
    pieces: List[str] = []
    for idx, item in enumerate(items[:count], start=1):
        if not isinstance(item, dict):
            pieces.append(f"[资料{idx}] {str(item)[:500]}")
            continue
        title = item.get("title") or item.get("question") or item.get("name") or ""
        content = (
            item.get("content")
            or item.get("excerpt")
            or item.get("summary")
            or item.get("description")
            or item.get("text")
            or ""
        )
        # 去掉可能存在的 HTML 标签，压缩空白
        content = re.sub(r"<[^>]+>", "", str(content))
        content = re.sub(r"\s+", " ", content).strip()[:800]
        url = item.get("url") or item.get("link") or ""
        if title or content:
            pieces.append(f"[资料{idx}] 标题：{title}\n摘要：{content}\n来源：{url}".strip())

    if not pieces:
        logger.info("知乎搜索无有效结果：%s", search_query)
        return ""
    return "\n\n".join(pieces)


# ---------------------------------------------------------------------------
# 七、第二步：调用知乎直答大模型（RAG 的生成环节）
# ---------------------------------------------------------------------------

async def zhihu_chat(prompt: str) -> str:
    """调用直答大模型，返回模型输出的原始文本。异常向上抛出，由任务层统一处理。"""
    payload = {
        "model": ZHIHU_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        # 字段名必须小写（OpenAI 兼容规范）；本场景要求严格输出 JSON，
    }
    async with httpx.AsyncClient(timeout=CHAT_TIMEOUT) as client:
        resp = await client.post(
            ZHIHU_CHAT_URL,
            headers=build_headers(with_json=True),
            json=payload,
        )
        resp.raise_for_status()
        result = resp.json()

    # 标准 OpenAI 兼容结构：choices[0].message.content
    try:
        return result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        # 兼容个别返回结构差异
        if isinstance(result, dict):
            for key in ("content", "answer", "result", "data"):
                value = result.get(key)
                if isinstance(value, str) and value.strip():
                    return value
        raise ValueError(f"大模型返回结构无法解析：{str(result)[:300]}")


def parse_model_json(raw_text: str) -> Optional[Dict[str, Any]]:
    """
    把模型返回的文本解析成 JSON 对象。
    模型偶尔会带 ```json 围栏或前后说明文字，这里做容错清洗。
    """
    if not raw_text:
        return None
    text = raw_text.strip()

    # 去掉 Markdown 代码围栏
    fence = re.search(r"```(?:json)?\s*(.+?)\s*```", text, flags=re.S)
    if fence:
        text = fence.group(1).strip()

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"content": parsed}
    except json.JSONDecodeError:
        pass

    # 兜底：截取第一个 { 到最后一个 } 之间的内容再试一次
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start:end + 1])
            return parsed if isinstance(parsed, dict) else {"content": parsed}
        except json.JSONDecodeError:
            return None
    return None


# ---------------------------------------------------------------------------
# 八、后台异步任务：搜索 -> 生成 -> 写回任务状态与历史记录
# ---------------------------------------------------------------------------

async def run_generate_task(task_id: str, req: GenerateRequest) -> None:
    """后台执行的完整 RAG 流程，结果写入 TASKS 与 HISTORY。"""
    logger.info("任务 %s 开始执行：%s", task_id, req.search_query)
    try:
        # 第一步：检索真实资料
        reference = await zhihu_search(req.search_query, count=5)

        # 第二步：拼 Prompt 调用大模型
        prompt = build_prompt(
            education_level=req.education_level,
            output_format=req.output_format,
            search_query=req.search_query,
            reference=reference,
        )
        raw_text = await zhihu_chat(prompt)

        # 解析模型返回的 JSON
        content = parse_model_json(raw_text)
        if content is None:
            # 解析失败也不丢数据，原文回传给前端兜底展示
            content = {"type": req.output_format, "title": req.search_query, "raw_text": raw_text}
            parse_ok = False
        else:
            content.setdefault("type", req.output_format)
            content.setdefault("title", req.search_query)
            parse_ok = True

        finished_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        async with STORE_LOCK:
            task = TASKS.get(task_id)
            if task is None:  # 任务可能已被删除
                return
            task["status"] = "completed"
            task["finished_at"] = finished_at
            task["has_reference"] = bool(reference)
            task["parse_ok"] = parse_ok
            task["result"] = {
                "task_id": task_id,
                "education_level": req.education_level,
                "output_format": req.output_format,
                "search_query": req.search_query,
                "content": content,
            }
            # 同步更新历史记录中的状态
            for record in HISTORY:
                if record["task_id"] == task_id:
                    record["status"] = "completed"
                    record["finished_at"] = finished_at
                    break
        logger.info("任务 %s 执行完成", task_id)

    except Exception as exc:
        # 网络超时、接口报错、密钥缺失等统一落到失败状态
        logger.error("任务 %s 执行失败：%s", task_id, exc)
        async with STORE_LOCK:
            task = TASKS.get(task_id)
            if task is None:
                return
            task["status"] = "failed"
            task["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            task["error"] = str(exc)
            task["result"] = None
            for record in HISTORY:
                if record["task_id"] == task_id:
                    record["status"] = "failed"
                    break


# ---------------------------------------------------------------------------
# 九、FastAPI 应用与跨域配置
# ---------------------------------------------------------------------------

app = FastAPI(
    title="知识可视化生成服务",
    description="根据学历与输出形式（思维导图 / 小卡片 / 金字塔）生成结构化知识内容",
    version="1.0.0",
)

# 允许所有跨域请求，方便前端本地联调
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    # 注意：allow_origins=["*"] 与 allow_credentials=True 并存违反 CORS 规范，
    # 本服务靠 Header 里的密钥鉴权、不依赖 Cookie，所以关掉凭证
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    """Pydantic 校验失败时，转成统一格式的 400 响应。"""
    details = []
    for err in exc.errors():
        field = ".".join(str(loc) for loc in err.get("loc", []) if loc != "body")
        details.append(f"{field}: {err.get('msg', '参数错误')}")
    return make_response(400, "参数校验失败：" + "；".join(details), None)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    """兜底异常处理，保证任何情况下都返回统一格式。"""
    logger.error("未捕获异常：%s", exc)
    return make_response(500, f"服务器内部错误：{exc}", None)


@app.get("/")
async def root():
    """根路径：服务健康检查与接口索引。"""
    return make_response(200, "操作成功", {
        "service": "知识可视化生成服务",
        "status": "running",
        "api_key_loaded": bool(api_key),
        "endpoints": {
            "POST /generate": "创建生成任务",
            "GET /look/{task_id}": "轮询任务状态",
            "GET /history": "历史搜索记录",
            "DELETE /delete/history/{task_id}": "删除历史记录",
        },
    })


# ---------------------------------------------------------------------------
# 功能一：创建生成任务
# ---------------------------------------------------------------------------

@app.post("/generate")
async def generate(req: GenerateRequest):
    """接收前端三个参数，创建异步任务并立即返回 task_id。"""
    # 提前校验密钥，避免创建一个注定失败的任务
    try:
        get_api_key()
    except ValueError as exc:
        return make_response(500, str(exc), None)

    task_id = uuid.uuid4().hex
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    async with STORE_LOCK:
        TASKS[task_id] = {
            "task_id": task_id,
            "status": "pending",          # pending / completed / failed
            "education_level": req.education_level,
            "output_format": req.output_format,
            "search_query": req.search_query,
            "created_at": created_at,
            "finished_at": None,
            "result": None,
            "error": None,
        }
        # 新记录插到最前面，保证历史列表按时间倒序
        HISTORY.insert(0, {
            "task_id": task_id,
            "education_level": req.education_level,
            "output_format": req.output_format,
            "search_query": req.search_query,
            "status": "pending",
            "created_at": created_at,
            "finished_at": None,
        })
        # 超出上限时淘汰最旧的记录，连同其任务数据一起清理，避免内存无限增长
        while len(HISTORY) > HISTORY_MAX_SIZE:
            oldest = HISTORY.pop()
            TASKS.pop(oldest["task_id"], None)

    # 丢到后台跑，不阻塞本次响应。
    # 必须保存强引用并在结束后移除，否则任务可能被 GC 回收导致永远 pending
    background = asyncio.create_task(run_generate_task(task_id, req))
    BACKGROUND_TASKS.add(background)
    background.add_done_callback(BACKGROUND_TASKS.discard)

    return make_response(200, "任务已创建，请轮询查询结果", {
        "task_id": task_id,
        "status": "pending",
        "output_format": req.output_format,
        "created_at": created_at,
    })


# ---------------------------------------------------------------------------
# 功能二：轮询任务状态
# ---------------------------------------------------------------------------

@app.get("/look/{task_id}")
async def look(task_id: str):
    """前端定时轮询：pending 继续展示加载界面，completed 直接渲染内容。"""
    async with STORE_LOCK:
        task = TASKS.get(task_id)
        if task is None:
            return make_response(400, "任务不存在或已被删除", None)
        status = task["status"]
        snapshot = dict(task)

    if status == "pending":
        return make_response(200, "任务处理中，请稍后重试", {
            "task_id": task_id,
            "status": "pending",
            "search_query": snapshot["search_query"],
            "output_format": snapshot["output_format"],
            "created_at": snapshot["created_at"],
        })

    if status == "failed":
        # 生成环节出错，按约定返回 500
        return make_response(500, "AI 生成失败，请稍后重试", None)

    # completed
    data = dict(snapshot["result"])
    data["status"] = "completed"
    data["created_at"] = snapshot["created_at"]
    data["finished_at"] = snapshot["finished_at"]
    return make_response(200, "操作成功", data)


# ---------------------------------------------------------------------------
# 功能三：历史搜索记录
# ---------------------------------------------------------------------------

@app.get("/history")
async def history():
    """返回全部历史搜索记录（按创建时间倒序）。"""
    async with STORE_LOCK:
        records = [dict(item) for item in HISTORY]
    return make_response(200, "操作成功", {
        "total": len(records),
        "list": records,
    })


# ---------------------------------------------------------------------------
# 功能四：删除历史记录
# ---------------------------------------------------------------------------

@app.delete("/delete/history/{task_id}")
async def delete_history(task_id: str):
    """按 task_id 删除历史记录，同时清理对应的任务数据。"""
    async with STORE_LOCK:
        target = next((item for item in HISTORY if item["task_id"] == task_id), None)
        if target is None:
            return make_response(400, "历史记录不存在", None)
        HISTORY.remove(target)
        TASKS.pop(task_id, None)
        remaining = len(HISTORY)

    return make_response(200, "删除成功", {
        "task_id": task_id,
        "remaining": remaining,
    })


# ---------------------------------------------------------------------------
# 十、本地启动入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if not api_key:
        logger.warning("环境变量 ZHIHU-API-KEY 未配置，/generate 将直接返回错误提示")
    uvicorn.run("main2:app", host="0.0.0.0", port=8000, reload=True)
