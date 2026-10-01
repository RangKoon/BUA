"""
성공 에피소드 상세 분석
1. 1스텝 성공 에피소드 - 쿼리 + done 답변 확인
2. 20스텝 이상 성공 에피소드 - 액션 시퀀스 출력
"""
import json
import re

PATH = "/NHNHOME/WORKSPACE/26moe002_H/mhjin/BUA/data/homepage/ft_homepage_extended.jsonl"

with open(PATH) as f:
    lines = [json.loads(l) for l in f if l.strip()]

# 에피소드 분리
episodes, current = [], []
for line in lines:
    for msg in line.get("messages", []):
        if msg["role"] == "user" and re.search(r"Step\s*1\b", msg["content"]):
            if current:
                episodes.append(current)
            current = []
    current.append(line)
if current:
    episodes.append(current)


def get_query(ep):
    """첫 스텝 user 메시지에서 [질문] 추출"""
    for msg in ep[0].get("messages", []):
        if msg["role"] == "user":
            m = re.search(r"\[질문\]\s*(.+?)(?:\[|$)", msg["content"], re.DOTALL)
            if m:
                return m.group(1).strip()
    return "(쿼리 추출 실패)"


def get_done_text(ep):
    last = ep[-1]
    for msg in last.get("messages", []):
        if msg["role"] == "assistant":
            try:
                parsed = json.loads(msg["content"])
                for a in parsed.get("action", []):
                    if "done" in a and a["done"].get("success") is True:
                        return a["done"].get("text", "")
            except Exception:
                pass
    return None


def get_action_sequence(ep):
    """각 스텝의 액션 타입 + 주요 파라미터 추출"""
    sequence = []
    for i, step in enumerate(ep):
        for msg in step.get("messages", []):
            if msg["role"] == "assistant":
                try:
                    parsed = json.loads(msg["content"])
                    next_goal = parsed.get("next_goal", "")
                    actions = parsed.get("action", [])
                    action_names = []
                    for a in actions:
                        for k, v in a.items():
                            if k == "navigate":
                                action_names.append(f"navigate({v.get('url', '')[:60]})")
                            elif k == "click":
                                action_names.append(f"click(idx={v.get('index', '?')})")
                            elif k == "scroll":
                                action_names.append(f"scroll({v.get('direction', '?')})")
                            elif k == "extract":
                                action_names.append("extract")
                            elif k == "done":
                                action_names.append(f"done(success={v.get('success')})")
                            else:
                                action_names.append(k)
                    sequence.append({
                        "step": i + 1,
                        "goal": next_goal[:80] if next_goal else "",
                        "actions": action_names,
                    })
                except Exception:
                    pass
    return sequence


def is_success(ep):
    return get_done_text(ep) is not None


success_eps = [ep for ep in episodes if is_success(ep)]

# ── 1. 1스텝 성공 에피소드 ──────────────────────────────
print("=" * 70)
print(" 1스텝 성공 에피소드")
print("=" * 70)
one_step = [ep for ep in success_eps if len(ep) == 1]
for ep in one_step:
    query = get_query(ep)
    done = get_done_text(ep)
    seq = get_action_sequence(ep)
    print(f"\nQ: {query[:80]}")
    print(f"A: {done[:100] if done else '(없음)'}{'...' if done and len(done) > 100 else ''}")
    for s in seq:
        print(f"   Step{s['step']}: {s['actions']}")
        if s['goal']:
            print(f"   Goal: {s['goal']}")

# ── 2. 20스텝 이상 성공 에피소드 ───────────────────────
print("\n\n" + "=" * 70)
print(" 20스텝 이상 성공 에피소드 (액션 시퀀스)")
print("=" * 70)
long_eps = [ep for ep in success_eps if len(ep) >= 20]
for ep in long_eps:
    query = get_query(ep)
    done = get_done_text(ep)
    seq = get_action_sequence(ep)
    print(f"\n[{len(ep)}스텝] Q: {query[:80]}")
    print(f"A: {done[:100] if done else '(없음)'}{'...' if done and len(done) > 100 else ''}")
    print("액션 시퀀스:")
    for s in seq:
        print(f"  Step{s['step']:2d}: {', '.join(s['actions'])}")
        if s['goal']:
            print(f"         → {s['goal']}")
    print()