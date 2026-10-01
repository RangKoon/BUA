"""
수집 결과 분석 스크립트
- 성공한 에피소드: 쿼리 vs done 액션 비교
- 실패한 에피소드: 실패 원인 카운팅
"""

import json
import re
from pathlib import Path
from collections import Counter

DATA_DIR = Path("/NHNHOME/WORKSPACE/26moe002_H/mhjin/BUA/data/homepage")
JSONL_PATH = DATA_DIR / "training_data_gemini-2.5-flash_extended.jsonl"
FINAL_JSON = DATA_DIR / "results" / "gemini-2.5-flash_extended_final.json"


# ── 1. 궤적 파일에서 에피소드 분리 ──────────────────────────
def load_episodes(jsonl_path: Path) -> list[list[dict]]:
    if not jsonl_path.exists():
        print(f"파일 없음: {jsonl_path}")
        return []
    with open(jsonl_path, encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]

    episodes, current = [], []
    for line in lines:
        for msg in line.get("messages", []):
            if msg["role"] == "user":
                content = msg["content"]
                if isinstance(content, list):
                    content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
                if re.search(r"Step\s*1\b", str(content)):
                    if current:
                        episodes.append(current)
                    current = []
        current.append(line)
    if current:
        episodes.append(current)
    return episodes


def get_done_text(episode: list[dict]) -> str | None:
    """에피소드 마지막 스텝에서 done 액션 텍스트 추출"""
    last = episode[-1]
    for msg in last.get("messages", []):
        if msg["role"] == "assistant":
            content = msg["content"]
            if isinstance(content, list):
                content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
            try:
                parsed = json.loads(str(content))
                for action in parsed.get("action", []):
                    if "done" in action:
                        return action["done"].get("text", "")
            except Exception:
                pass
    return None


def is_success(episode: list[dict]) -> bool:
    return get_done_text(episode) is not None


# ── 2. progress/final JSON에서 실패 원인 분석 ──────────────
def analyze_failures(final_json: Path) -> dict:
    if not final_json.exists():
        print(f"파일 없음: {final_json}")
        return {}
    with open(final_json, encoding="utf-8") as f:
        records = json.load(f)

    failed = [r for r in records if not r["success"]]
    reasons = Counter()

    for r in failed:
        errors = r.get("errors", [])
        steps = r.get("steps", 0)

        if steps == 0:
            reasons["실행 자체 실패 (Exception)"] += 1
        elif steps >= 25:
            reasons["max_steps 초과 (25스텝 소진)"] += 1
        elif errors:
            for e in errors:
                e_str = str(e)
                if "timeout" in e_str.lower():
                    reasons["타임아웃"] += 1
                elif "navigation" in e_str.lower():
                    reasons["네비게이션 오류"] += 1
                elif "element" in e_str.lower() or "click" in e_str.lower():
                    reasons["엘리먼트 클릭 실패"] += 1
                else:
                    reasons[f"기타 오류: {e_str[:60]}"] += 1
        else:
            reasons["done 없이 종료"] += 1

    return {"failed_records": failed, "reasons": reasons}


# ── 3. 메인 분석 ──────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print(" 수집 결과 분석")
    print("="*60)

    # ── final.json 요약 ──
    if FINAL_JSON.exists():
        with open(FINAL_JSON, encoding="utf-8") as f:
            records = json.load(f)
        success_records = [r for r in records if r["success"]]
        failed_records  = [r for r in records if not r["success"]]
        print(f"\n[전체 요약]")
        print(f"  총 쿼리    : {len(records)}개")
        print(f"  성공       : {len(success_records)}개 ({len(success_records)/len(records)*100:.1f}%)")
        print(f"  실패       : {len(failed_records)}개 ({len(failed_records)/len(records)*100:.1f}%)")
        avg_time = sum(r["duration_seconds"] for r in records) / len(records)
        avg_steps = sum(r["steps"] for r in records) / len(records)
        print(f"  평균 시간  : {avg_time:.1f}초")
        print(f"  평균 스텝  : {avg_steps:.1f}개")

    # ── 성공 에피소드: 쿼리 vs done 텍스트 ──
    episodes = load_episodes(JSONL_PATH)
    success_eps = [ep for ep in episodes if is_success(ep)]

    print(f"\n[성공 에피소드 쿼리 vs done 답변 샘플 (최대 10개)]")
    print("-"*60)
    shown = 0
    for ep in success_eps:
        if shown >= len(success_eps):
            break
        # 쿼리 추출 (첫 번째 user 메시지에서 [질문] 부분)
        query = None
        for msg in ep[0].get("messages", []):
            if msg["role"] == "user":
                content = msg["content"]
                if isinstance(content, list):
                    content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
                content = str(content)
                m = re.search(r"\[질문\]\s*(.+?)(?:\[|$)", content, re.DOTALL)
                if m:
                    query = m.group(1).strip()[:80]
                break

        done_text = get_done_text(ep)
        if query and done_text:
            print(f"Q: {query}")
            print(f"A: {done_text[:120]}{'...' if len(done_text)>120 else ''}")
            print(f"   ({len(ep)}스텝)")
            print()
            shown += 1

    # ── 실패 원인 분석 ──
    print(f"\n[실패 원인 분석]")
    print("-"*60)
    failure_data = analyze_failures(FINAL_JSON)
    reasons = failure_data.get("reasons", {})
    if reasons:
        for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
            print(f"  {reason}: {count}개")
    else:
        print("  실패 기록 없음")

    # ── 실패 쿼리 목록 ──
    if FINAL_JSON.exists():
        print(f"\n[실패한 쿼리 목록]")
        print("-"*60)
        for r in failed_records:
            steps = r.get("steps", 0)
            errors = r.get("errors", [])
            err_str = str(errors[0])[:50] if errors else "done 없이 종료"
            print(f"  [{r['index']:3d}] {r['query'][:60]}")
            print(f"        → {steps}스텝, {err_str}")

    print("\n" + "="*60)


if __name__ == "__main__":
    main()