#!/usr/bin/env python3
"""
五种任务分解范式 × Ollama 本地模型 TaskBench 推理脚本
放置路径：JARVIS-main/taskbench/inference_5paradigms_ollama.py

用法：
  python inference_5paradigms_ollama.py \
      --paradigm chain \
      --model qwen3:32b \
      --data_dir data_huggingface \
      --data_type chain \
      --n_samples 200 \
      --use_demos 2
"""
import os
import json
import re
import asyncio
import aiohttp
import logging
import click

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
#  五种范式 System Prompts（T1–T5，来自提示词模板集）
# ═══════════════════════════════════════════════════════════════
SYSTEM_PROMPTS = {
    "chain": """/no_think
You are a task decomposition agent in CHAIN-BASED mode.
RULES:
- Decompose into a LINEAR sequence: Step1→Step2→...→StepN (1≤N≤15)
- Each step calls exactly ONE tool from the TOOL LIST
- Step i+1 input = Step i output (strict sequential dependency)
- Use <node-j> (0-indexed) to reference a prior step's output
- Output STRICT JSON only — no text outside the JSON block""",

    "hierarchical": """/no_think
You are a task decomposition agent in HIERARCHICAL mode.
RULES:
- Decompose into a TREE: root_goal → subtask_groups → leaf_tool_calls (depth 2-4)
- Internal nodes group semantically related leaf tool calls
- Sibling subtasks must share compatible data assumptions
- Each leaf = exactly one atomic tool call
- task_links reflect both group→leaf and leaf→leaf data flow
- Output STRICT JSON only — no text outside the JSON block""",

    "graph": """/no_think
You are a task decomposition agent in GRAPH-BASED (DAG) mode.
RULES:
- Represent decomposition as a Directed Acyclic Graph (DAG)
- Nodes = tool calls; Edges = data-dependency relationships
- Parallel branches allowed when tools are mutually independent
- Fan-out: one tool's output can feed multiple downstream tools
- Fan-in: a tool may require outputs from multiple upstream tools
- task_links must enumerate ALL dependency edges explicitly
- Output STRICT JSON only — no text outside the JSON block""",

    "multi_agent": """/no_think
You are the COORDINATOR in a Multi-Agent task decomposition system.
Specialist agents: vision_agent (image/video tools), audio_agent (audio tools),
                   nlp_agent (text/NLP tools), general_agent (others)
RULES:
- Assign each task_node to exactly one specialist agent
- Agents execute in parallel where data dependencies allow
- After all agents complete, coordinator aggregates results
- task_links show both intra-agent and cross-agent data flow
- Include agent assignment as a comment field: "agent": "vision_agent"
- Output STRICT JSON only — no text outside the JSON block""",

    "dynamic": """/no_think
You are a task decomposition agent in DYNAMIC (adaptive replanning) mode.
RULES:
- Emit an initial plan (iteration=1) covering all steps
- Mark steps that may need replanning with "checkpoint": true
- If a step's output type does not match the next step's input type,
  insert a corrective step before proceeding
- The root goal is IMMUTABLE; only execution steps can change
- task_links represent the planned execution order (may be updated)
- Output STRICT JSON only — no text outside the JSON block""",
}

# ═══════════════════════════════════════════════════════════════
#  Prompt 构造（保留 inference.py 的格式 + 注入范式指令）
# ═══════════════════════════════════════════════════════════════
PARADIGM_DESC = {
    "chain": (
        "Decompose as a CHAIN (strict linear sequence). "
        "task_nodes ordered step-by-step; task_links connect consecutive nodes."
    ),
    "hierarchical": (
        "Decompose HIERARCHICALLY (tree structure). "
        "Group related tool calls into subtask branches; "
        "task_links capture both branch structure and sequential flow."
    ),
    "graph": (
        "Decompose as a DAG. "
        "task_nodes may have multiple predecessors/successors. "
        "task_links enumerate ALL data-dependency edges including parallel branches."
    ),
    "multi_agent": (
        "Decompose for MULTI-AGENT execution. "
        "Add 'agent' field to each task_node indicating assigned specialist agent. "
        "task_links include cross-agent handoff edges."
    ),
    "dynamic": (
        "Decompose DYNAMICALLY with adaptive checkpoints. "
        "Add 'checkpoint': true to steps that may require replanning. "
        "task_links show the initial planned execution order."
    ),
}


def build_prompt(paradigm: str, user_request: str,
                 tool_string: str, demos: list, dependency_type: str) -> str:
    desc = PARADIGM_DESC[paradigm]

    if dependency_type == "resource":
        goal = (
            "\n# GOAL #: Based on the above tools, generate task steps and task nodes "
            "to solve the # USER REQUEST #."
            f"\n# DECOMPOSITION PARADIGM #: {desc}"
            '\nOutput strict JSON: {"task_steps": ["step description ..."], '
            '"task_nodes": [{"task": "<tool from TASK LIST>", '
            '"arguments": ["<value or <node-j>>", ...]}]}'
        )
        req = (
            "\n\n# REQUIREMENTS #:"
            "\n1. tool names MUST come from # TASK LIST #"
            "\n2. len(task_steps) == len(task_nodes)"
            "\n3. tool arguments must match the tool's input-type"
            "\n4. use <node-j> (0-indexed) to reference output of j-th node"
        )
    else:
        goal = (
            "\n# GOAL #: Based on the above tools, generate task steps, task nodes "
            "and task links to solve the # USER REQUEST #."
            f"\n# DECOMPOSITION PARADIGM #: {desc}"
            '\nOutput strict JSON: {"task_steps": ["Step x: Call xxx with k: \'v\'"], '
            '"task_nodes": [{"task": "<tool>", "arguments": [{"name": "k","value":"v"}]}], '
            '"task_links": [{"source": "<tool_i>", "target": "<tool_j>"}]}'
        )
        req = (
            "\n\n# REQUIREMENTS #:"
            "\n1. tool names MUST come from # TASK LIST #"
            "\n2. len(task_steps) == len(task_nodes)"
            "\n3. task_links reflect temporal/data dependencies"
        )

    demo_str = ""
    for d in demos:
        demo_str += (f'\n\n# EXAMPLE #:\n# USER REQUEST #: {d["user_request"]}\n'
                     f'# RESULT #: {json.dumps(d["result"])}')

    return (tool_string + goal + req + demo_str
            + f"\n\n# USER REQUEST #: {user_request}"
            "\nnow please generate your result in strict JSON:\n# RESULT #:")


# ═══════════════════════════════════════════════════════════════
#  HTTP 请求 + 输出解析
# ═══════════════════════════════════════════════════════════════
class RateLimitError(Exception):
    pass

class ContentFormatError(Exception):
    pass


def normalize_result(raw: dict, dependency_type: str) -> dict:
    """
    规范化模型输出，确保字段名与 evaluate.py 完全一致：
      task_steps : list[str]
      task_nodes : list[{"task": str, "arguments": list}]
      task_links : list[{"source": str, "target": str}]

    evaluate.py 关键读取点：
      line 322: predcition["result"]["task_steps"]
      line 345: predcition["result"]["task_nodes"]
      line 409: predcition["result"]["task_links"]
    """
    out: dict = {}

    # ── task_steps ──────────────────────────────────────────────
    steps = raw.get("task_steps", raw.get("steps", []))
    if isinstance(steps, str):
        steps = [steps]
    out["task_steps"] = steps if isinstance(steps, list) else []

    # ── task_nodes (tool_nodes / nodes → task_nodes) ────────────
    nodes_raw = raw.get("task_nodes", raw.get("tool_nodes", raw.get("nodes", [])))
    nodes = []
    for n in (nodes_raw if isinstance(nodes_raw, list) else []):
        if isinstance(n, str):
            nodes.append({"task": n, "arguments": []})
        elif isinstance(n, dict):
            task_name = (n.get("task") or n.get("tool") or
                         n.get("name") or n.get("id") or "")
            args = n.get("arguments", n.get("args", n.get("parameters", [])))
            if isinstance(args, dict):
                args = [f"{k}={v}" for k, v in args.items()]
            if not isinstance(args, list):
                args = []
            nodes.append({"task": str(task_name), "arguments": args})
    out["task_nodes"] = nodes

    # ── task_links (tool_links / links → task_links) ────────────
    links_raw = raw.get("task_links", raw.get("tool_links", raw.get("links", [])))
    links = []
    for lk in (links_raw if isinstance(links_raw, list) else []):
        if isinstance(lk, dict) and "source" in lk and "target" in lk:
            links.append({"source": str(lk["source"]), "target": str(lk["target"])})
    out["task_links"] = links

    return out


def clean_response(text: str) -> str:
    """Strip thinking blocks and normalize."""
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    text = re.sub(r'<\|think\|>.*?<\|/think\|>', '', text, flags=re.DOTALL)
    text = text.replace("\n", "").replace("\\_", "_").replace("\\\\", "")
    start = text.find("RESULT #:")
    if start != -1:
        text = text[start + len("RESULT #:"):]
    left = text.find("{")
    right = text.rfind("}")
    if left == -1 or right == -1:
        return ""
    return text[left:right+1]


async def post_json(session: aiohttp.ClientSession, url: str, header: dict,
                    payload: dict, timeout: int = 600) -> dict:
    async with session.post(
        url, headers=header, data=json.dumps(payload),
        timeout=aiohttp.ClientTimeout(total=timeout)
    ) as resp:
        if resp.status == 429:
            raise RateLimitError(await resp.text())
        if resp.status != 200:
            raise Exception(f"HTTP {resp.status}: {(await resp.text())[:200]}")
        return await resp.json()


async def get_result(session, url, header, payload, reformat=True,
                     dependency_type="resource"):
    data = await post_json(session, url, header, payload)
    raw = data["choices"][0]["message"]["content"]
    cleaned = clean_response(raw)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        if not reformat:
            raise ContentFormatError(cleaned)

        # Reformat pass with smaller prompt
        if dependency_type == "resource":
            schema = ('{"task_steps":["desc"],'
                      '"task_nodes":[{"task":"tool","arguments":["arg"]}]}')
        else:
            schema = ('{"task_steps":["Step x: ..."],'
                      '"task_nodes":[{"task":"tool","arguments":[{"name":"k","value":"v"}]}],'
                      '"task_links":[{"source":"a","target":"b"}]}')

        reformat_payload = {
            **payload,
            "messages": [{
                "role": "user",
                "content": (f"/no_think\nReformat to valid JSON matching schema: {schema}\n"
                            f"Input:\n{cleaned}\n\nOutput only the JSON:")
            }],
            "max_tokens": 1500,
        }
        data2 = await post_json(session, url, header, reformat_payload, timeout=120)
        raw2 = data2["choices"][0]["message"]["content"]
        cleaned2 = clean_response(raw2)
        try:
            return json.loads(cleaned2)
        except json.JSONDecodeError:
            raise ContentFormatError(cleaned2)


# ═══════════════════════════════════════════════════════════════
#  Per-sample async worker
# ═══════════════════════════════════════════════════════════════
async def infer_one(sem, session, url, header, sample, tool_string,
                    paradigm, demos, model, temperature, top_p,
                    dependency_type, wf, lock):
    async with sem:
        uid  = sample["id"]
        user = sample.get("user_request", "")
        prompt = build_prompt(paradigm, user, tool_string, demos, dependency_type)
        system = SYSTEM_PROMPTS[paradigm]

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": prompt},
            ],
            "temperature": temperature,
            "top_p":       top_p,
            "max_tokens":  2000,
            "stream":      False,
        }

        try:
            raw = await get_result(session, url, header, payload,
                                   reformat=True,
                                   dependency_type=dependency_type)
            # Normalize to evaluate.py's expected field names
            result = normalize_result(raw, dependency_type)
            sample["result"] = result
            n = len(result["task_nodes"])
            e = len(result["task_links"])
            logger.info(f"✓ {uid} | nodes={n}, links={e}")
        except Exception as exc:
            logger.warning(f"✗ {uid}: {type(exc).__name__}: {str(exc)[:120]}")
            sample["result"] = {
                "task_steps": [], "task_nodes": [], "task_links": [],
                "error": str(exc)[:300]
            }

        async with lock:
            wf.write(json.dumps(sample, ensure_ascii=False) + "\n")
            wf.flush()


# ═══════════════════════════════════════════════════════════════
#  CLI Entry Point
# ═══════════════════════════════════════════════════════════════
@click.command()
@click.option("--data_dir",        default="data_huggingface",
              help="Dataset: data_huggingface / data_multimedia / data_dailylifeapis")
@click.option("--paradigm",        default="chain",
              type=click.Choice(["chain","hierarchical","graph","multi_agent","dynamic"]),
              help="Task decomposition paradigm (T1–T5)")
@click.option("--model",           default="qwen3:32b",
              help="Ollama model name, e.g. qwen3:32b, llama3.3:70b")
@click.option("--ollama_host",     default="localhost")
@click.option("--ollama_port",     default=11434, type=int)
@click.option("--n_samples",       default=200, type=int,
              help="Max samples to evaluate. -1 = all")
@click.option("--data_type",       default="all",
              type=click.Choice(["single","chain","dag","all"]),
              help="Filter by TaskBench structure type")
@click.option("--dependency_type", default="resource",
              type=click.Choice(["resource","temporal"]),
              help="Tool dependency type (temporal only for dailylifeapis)")
@click.option("--temperature",     default=0.2,  type=float)
@click.option("--top_p",           default=0.1,  type=float)
@click.option("--multiworker",     default=3,    type=int,
              help="Concurrent requests (recommend 2–4 for Ollama)")
@click.option("--use_demos",       default=2,    type=int,
              help="Number of few-shot examples (0/1/2/3)")
@click.option("--tag",             default=True, is_flag=False, type=bool,
              help="Append config info to prediction directory name")
def main(data_dir, paradigm, model, ollama_host, ollama_port, n_samples,
         data_type, dependency_type, temperature, top_p, multiworker,
         use_demos, tag):

    # ── Validation ────────────────────────────────────────────
    if dependency_type == "resource" and data_dir == "data_dailylifeapis":
        raise click.UsageError(
            "data_dailylifeapis requires --dependency_type temporal"
        )

    url    = f"http://{ollama_host}:{ollama_port}/v1/chat/completions"
    header = {"Content-Type": "application/json",
              "Authorization": "Bearer ollama"}  # Ollama ignores the key value

    safe_model = model.replace(":", "-").replace("/", "-")

    # Prediction directory
    pred_dir = f"{data_dir}/predictions_{paradigm}"
    if tag:
        pred_dir += f"_demos{use_demos}"
    os.makedirs(pred_dir, exist_ok=True)
    out_file = f"{pred_dir}/{safe_model}.json"

    # File logger
    fh = logging.FileHandler(f"{pred_dir}/{safe_model}.log")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)

    logger.info("=" * 60)
    logger.info(f"  范式={paradigm.upper()} | 模型={model}")
    logger.info(f"  数据集={data_dir} | 类型={data_type}")
    logger.info(f"  样本数={n_samples} | 并发={multiworker} | demos={use_demos}")
    logger.info(f"  输出={out_file}")
    logger.info("=" * 60)

    # ── Load data ─────────────────────────────────────────────
    all_data  = [json.loads(l) for l in open(f"{data_dir}/data.json")]
    req_map   = {json.loads(l)["id"]: json.loads(l)
                 for l in open(f"{data_dir}/user_requests.json")}
    tool_list = json.load(open(f"{data_dir}/tool_desc.json"))["nodes"]

    if dependency_type == "temporal":
        for t in tool_list:
            t["parameters"] = [p["name"] for p in t.get("parameters", [])]

    tool_string = "# TASK LIST #:\n" + "".join(
        json.dumps(t) + "\n" for t in tool_list
    )

    # ── Filter ───────────────────────────────────────────────
    if data_type != "all":
        all_data = [d for d in all_data if d["type"] == data_type]
    if n_samples > 0:
        all_data = all_data[:n_samples]

    # Attach user_request to each sample
    for d in all_data:
        d["user_request"] = req_map.get(d["id"], {}).get(
            "user_request", d.get("instruction", "")
        )

    # ── Resume ───────────────────────────────────────────────
    done_ids = set()
    if os.path.exists(out_file):
        done_ids = {json.loads(l)["id"]
                    for l in open(out_file) if l.strip()}
    pending = [d for d in all_data if d["id"] not in done_ids]

    logger.info(f"总计={len(all_data)} | 已完成={len(done_ids)} | 待处理={len(pending)}")

    if not pending:
        logger.info("All done! (断点续跑：无待处理样本)")
        _print_eval_cmd(data_dir, pred_dir, safe_model, dependency_type)
        return

    # ── Load few-shot demos ───────────────────────────────────
    demos = []
    if use_demos > 0:
        _id_map = {
            "huggingface": ["10523150", "14611002", "22067492"],
            "multimedia":  ["30934207", "20566230", "19003517"],
            "dailylife":   ["38563456", "27267145", "91005535"],
        }
        key = ("huggingface" if "huggingface" in data_dir
               else "multimedia" if "multimedia" in data_dir
               else "dailylife")
        demo_ids = set(_id_map[key][:use_demos])
        for line in open(f"{data_dir}/data.json"):
            d = json.loads(line)
            if d["id"] in demo_ids:
                r = {"task_steps": d.get("task_steps", ""),
                     "task_nodes": d.get("task_nodes", "")}
                if dependency_type == "temporal":
                    r["task_links"] = d.get("task_links", "")
                demos.append({
                    "user_request": req_map[d["id"]]["user_request"],
                    "result": r
                })
        logger.info(f"加载 {len(demos)} 条 few-shot 示例")

    # ── Async inference ───────────────────────────────────────
    async def run_all():
        sem  = asyncio.Semaphore(multiworker)
        lock = asyncio.Lock()
        conn = aiohttp.TCPConnector(limit=multiworker + 2)

        async with aiohttp.ClientSession(connector=conn) as session:
            with open(out_file, "a", encoding="utf-8") as wf:
                tasks = [
                    infer_one(sem, session, url, header, s,
                              tool_string, paradigm, demos,
                              model, temperature, top_p,
                              dependency_type, wf, lock)
                    for s in pending
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)

        errors = [r for r in results if isinstance(r, Exception)]
        if errors:
            logger.warning(f"未捕获异常: {len(errors)} 条")

    asyncio.run(run_all())
    logger.info("推理完成")
    _print_eval_cmd(data_dir, pred_dir, safe_model, dependency_type)


def _print_eval_cmd(data_dir, pred_dir, safe_model, dep_type):
    splits = "all"
    print(f"\n{'─'*55}")
    print("  下一步运行评测：")
    print(f"{'─'*55}")
    print(f"python evaluate.py \\")
    print(f"    --data_dir        {data_dir} \\")
    print(f"    --prediction_dir  {pred_dir} \\")
    print(f"    --llm             {safe_model} \\")
    print(f"    --splits          {splits} \\")
    print(f"    --n_tools         all \\")
    print(f"    --mode            add \\")
    print(f"    --dependency_type {dep_type} \\")
    print(f"    -m                all")
    print()


if __name__ == "__main__":
    main()