#!/usr/bin/env python3
"""
inject_paradigm.py  —  안전하게 범식 RULE 블록을 multiagent_config.yaml에 주입

Usage:
  python3 inject_paradigm.py <config_path> <paradigm>
  python3 inject_paradigm.py <config_path> restore

Paradigms: chain | hierarchical | graph | multiagent | dynamic | restore
"""

import sys, re, shutil
from pathlib import Path

# ── RULE 블록 (YAML 내에서 문제가 되는 문자를 피한 순수 텍스트) ─────────────

RULES = {
    "chain": (
        "## TASK DECOMPOSITION MODE: CHAIN-BASED\n"
        "You are operating in CHAIN-BASED decomposition mode.\n"
        "\n"
        "RULE-C1  Decompose the task as a strict linear sequence: step 1, step 2, ... step N.\n"
        "         No parallel branches are allowed.\n"
        "RULE-C2  Each step must specify exactly one tool call or executable action.\n"
        "RULE-C3  Each step output must be verified before the next step executes.\n"
        "RULE-C4  If any domain constraint is violated at a step boundary, halt immediately.\n"
        "RULE-C5  Total step count must be between 2 and 20.\n"
        "\n"
        "For workflow output: place all steps sequentially in a single workflow object.\n"
        "Do not create parallel or dependent workflows.\n"
    ),
    "hierarchical": (
        "## TASK DECOMPOSITION MODE: HIERARCHICAL\n"
        "You are operating in HIERARCHICAL decomposition mode.\n"
        "\n"
        "RULE-H1  Decompose as a strict tree: root goal, level-1 subtasks, leaf actions.\n"
        "RULE-H2  Every internal node must define a handoff contract with typed output fields.\n"
        "RULE-H3  Sibling subtasks must cross-validate shared assumptions before executing.\n"
        "         If assumptions conflict, abort and mark the workflow as interrupted.\n"
        "RULE-H4  Leaf actions must be atomic: one tool call per leaf, deterministic output.\n"
        "RULE-H5  Tree depth: 2 to 5 levels. Max 8 sibling nodes at any level.\n"
        "\n"
        "For workflow output: map root goal to the top-level user request,\n"
        "level-1 to each workflow object, and level-2 to steps within each workflow.\n"
        "Use workflow_type=dependent when a workflow requires output from another.\n"
    ),
    "graph": (
        "## TASK DECOMPOSITION MODE: GRAPH-BASED DAG\n"
        "You are operating in GRAPH-BASED DAG decomposition mode.\n"
        "\n"
        "RULE-G1  Represent the task decomposition as a Directed Acyclic Graph.\n"
        "RULE-G2  Every step must include a depends_on field listing prerequisite step IDs.\n"
        "         Use an empty list for steps with no dependencies (source nodes).\n"
        "RULE-G3  The graph must be topologically sortable. Cycles are not permitted.\n"
        "RULE-G4  When multiple downstream steps share the same input, model it explicitly\n"
        "         as a single upstream step feeding multiple downstream steps.\n"
        "RULE-G5  Limits: max 30 nodes, max 50 edges, max fan-in 5, max fan-out 5.\n"
        "\n"
        "For workflow output: populate each step's depends_on field with precision.\n"
        "Steps with empty depends_on are DAG source nodes.\n"
        "The final aggregation step is the DAG sink node.\n"
    ),
    "multiagent": (
        "## TASK DECOMPOSITION MODE: MULTI-AGENT COORDINATOR\n"
        "You are the coordinator in a multi-agent task decomposition system.\n"
        "\n"
        "RULE-M1  Each subtask must be assigned to exactly one specialist agent.\n"
        "RULE-M2  Each agent assignment must specify: agent_id, role, tools, output schema.\n"
        "RULE-M3  Before aggregating results, check consistency across all agent outputs.\n"
        "         Flag any contradictions explicitly. Do not silently resolve conflicts.\n"
        "RULE-M4  If two agents produce contradictory outputs, cite an authoritative source\n"
        "         to arbitrate. Labeling a conflict as unknown is not acceptable.\n"
        "RULE-M5  Coordination topology: centralised. Route all messages through this node.\n"
        "\n"
        "For workflow output: assign each domain agent card to one specialist agent.\n"
        "Group steps by domain and assign each group to the appropriate agent.\n"
    ),
    "dynamic": (
        "## TASK DECOMPOSITION MODE: DYNAMIC REPLANNING\n"
        "You are operating in DYNAMIC decomposition mode with continual replanning.\n"
        "\n"
        "RULE-D1  The top-level goal and level-1 decomposition are immutable.\n"
        "         Only lower-level execution steps may be modified during replanning.\n"
        "RULE-D2  Replanning must be triggered by a measurable condition: a metric threshold,\n"
        "         a tool error, or a physical constraint violation. Vague intuition is invalid.\n"
        "RULE-D3  Declare the replanning scope explicitly: step-level, subtree-level, or global.\n"
        "RULE-D4  If the same tool is called with identical parameters 3 or more times without\n"
        "         any state change, trigger a subtree-level replan with new parameters.\n"
        "RULE-D5  Maximum iterations per scenario: 10.\n"
        "\n"
        "For workflow output: when the user modifies a request mid-conversation,\n"
        "classify it as a replan event, state the trigger condition, and output\n"
        "the revised workflow marking new or changed steps clearly.\n"
    ),
}


# ── 유틸리티 ─────────────────────────────────────────────────────────────────

MARKER_START = "# <<<PARADIGM_RULE_START>>>"
MARKER_END   = "# <<<PARADIGM_RULE_END>>>"

# Patterns that indicate the original prompt content
_ORIG_PROMPT_ANCHORS = [
    "# 🧠 AI Orchestrator Prompt",
    "## 📌 System Information",
    "%%system_info%%",
    "%%workflows%%",
]


def _find_prompt_block_header(text: str):
    """Return (match, indent) for the 'prompt: |' line, or (None, None)."""
    m = re.search(r"^([ \t]+)prompt:\s*\|\s*$", text, re.MULTILINE)
    if m:
        return m, m.group(1)
    return None, None


def _detect_orig_prompt_indent(text: str, after_pos: int) -> str:
    """Detect indentation used by the original prompt content."""
    snippet = text[after_pos:]
    for anchor in _ORIG_PROMPT_ANCHORS:
        idx = snippet.find(anchor)
        if idx != -1:
            # walk backwards to the start of this line
            line_start = snippet.rfind("\n", 0, idx) + 1
            line = snippet[line_start:idx + len(anchor)]
            indent_match = re.match(r"([ \t]+)", line)
            if indent_match:
                return indent_match.group(1)
    # fallback: 6 spaces (matches original multiagent_config.yaml)
    return "      "


def _strip_all_injections(text: str) -> str:
    """
    Remove:
      1. Our marker blocks  (<<<PARADIGM_RULE_START>>> ... <<<PARADIGM_RULE_END>>>)
      2. Old awk-injected content: unindented lines that appear right after
         'prompt: |' before the properly-indented original content.
    """
    # Remove marker blocks (may be indented or not)
    text = re.sub(
        r"[ \t]*" + re.escape(MARKER_START) + r".*?" + re.escape(MARKER_END) + r"[ \t]*\n?",
        "",
        text,
        flags=re.DOTALL,
    )

    # Find prompt header
    m, header_indent = _find_prompt_block_header(text)
    if m is None:
        return text

    insert_pos = m.end() + 1  # position right after the newline
    after = text[insert_pos:]

    # Detect what indent the original content uses
    orig_indent = _detect_orig_prompt_indent(text, insert_pos)

    # Lines that belong to the original prompt start with orig_indent OR are blank
    # Lines that are unindented (or under-indented) are old awk leftovers.
    # Remove leading lines that do NOT start with orig_indent and are NOT blank.
    lines = after.split("\n")
    good_start = 0
    for i, line in enumerate(lines):
        if line == "" or line.startswith(orig_indent):
            good_start = i
            break
        # This line is awk-injected garbage – skip it

    cleaned_after = "\n".join(lines[good_start:])
    return text[:insert_pos] + cleaned_after


def _build_indented_block(rule_text: str, indent: str) -> str:
    """Indent each line of rule_text with indent, keep blank lines blank."""
    lines = []
    for line in rule_text.splitlines():
        lines.append(indent + line if line.strip() else "")
    block = (
        indent + MARKER_START + "\n"
        + "\n".join(lines) + "\n"
        + indent + MARKER_END + "\n"
    )
    return block


def _validate_yaml(text: str, path: Path) -> bool:
    """Run yaml.safe_load with env-var substitution (mirrors config_loader.py)."""
    import os
    substituted = re.sub(
        r"\$\{([^}]+)\}",
        lambda m: os.getenv(m.group(1), f"${{{m.group(1)}}}"),
        text,
    )
    import yaml
    try:
        yaml.safe_load(substituted)
        return True
    except yaml.YAMLError as e:
        print(f"  ❌ YAML validation FAILED: {e}", file=sys.stderr)
        # Show context
        if hasattr(e, "problem_mark"):
            lines = substituted.split("\n")
            ln = e.problem_mark.line
            for i, l in enumerate(lines[max(0, ln-2):ln+3], max(0, ln-2)+1):
                marker = " <--" if i == ln+1 else ""
                print(f"  {i:4}: {repr(l)}{marker}", file=sys.stderr)
        return False


# ── 主函수 ──────────────────────────────────────────────────────────────────

def cmd_restore(config_path: Path) -> None:
    """Remove all injected content (markers + awk leftovers), restore clean baseline."""
    text = config_path.read_text(encoding="utf-8")
    cleaned = _strip_all_injections(text)
    config_path.write_text(cleaned, encoding="utf-8")
    ok = _validate_yaml(cleaned, config_path)
    if ok:
        print(f"✅ Restored baseline → {config_path}")
    else:
        print(f"⚠️  Restored but YAML still has issues → {config_path}", file=sys.stderr)
        print("   You may need to manually restore from the _BACKUP.yaml file.", file=sys.stderr)


def cmd_inject(config_path: Path, paradigm: str) -> None:
    rule_text = RULES.get(paradigm)
    if rule_text is None:
        print(f"❌ Unknown paradigm '{paradigm}'. Options: {list(RULES.keys())}", file=sys.stderr)
        sys.exit(1)

    # Step 1: strip all previous injections (markers + awk leftovers)
    text = config_path.read_text(encoding="utf-8")
    text = _strip_all_injections(text)

    if not rule_text:
        # baseline = restore only
        config_path.write_text(text, encoding="utf-8")
        _validate_yaml(text, config_path)
        print(f"✅ Restored baseline → {config_path}")
        return

    # Step 2: find the 'prompt: |' header
    m, header_indent = _find_prompt_block_header(text)
    if m is None:
        print("❌ Could not find 'prompt: |' in config.", file=sys.stderr)
        sys.exit(1)

    insert_pos = m.end() + 1  # after the trailing newline of "prompt: |\n"

    # Step 3: detect what indent the original prompt content uses
    orig_indent = _detect_orig_prompt_indent(text, insert_pos)

    # Step 4: build indented block and insert
    block = _build_indented_block(rule_text, orig_indent)
    new_text = text[:insert_pos] + block + text[insert_pos:]

    # Step 5: write and validate
    config_path.write_text(new_text, encoding="utf-8")
    ok = _validate_yaml(new_text, config_path)
    if ok:
        print(f"✅ Injected paradigm '{paradigm}' → {config_path}")
        print(f"   Indent used: {repr(orig_indent)}")
    else:
        print(f"❌ Injection produced invalid YAML. Restoring backup...", file=sys.stderr)
        cmd_restore(config_path)
        sys.exit(1)


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)

    cfg = Path(sys.argv[1])
    cmd = sys.argv[2].lower()
    if cmd == "restore":
        cmd = "baseline"

    if not cfg.exists():
        print(f"❌ Config file not found: {cfg}", file=sys.stderr)
        sys.exit(1)

    if cmd == "baseline":
        cmd_restore(cfg)
    else:
        cmd_inject(cfg, cmd)