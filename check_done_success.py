"""
done 액션의 success 필드 분포 확인
"""
import json
import re
from collections import Counter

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

results = Counter()
for ep in episodes:
    last = ep[-1]
    found_done = False
    for msg in last.get("messages", []):
        if msg["role"] == "assistant":
            try:
                parsed = json.loads(msg["content"])
                for a in parsed.get("action", []):
                    if "done" in a:
                        success = a["done"].get("success", None)
                        results[f"done(success={success})"] += 1
                        found_done = True
            except Exception:
                pass
    if not found_done:
        results["done 없음"] += 1

print(f"전체 에피소드: {len(episodes)}개")
for k, v in sorted(results.items()):
    print(f"  {k}: {v}개")