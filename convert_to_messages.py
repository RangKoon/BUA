"""
input/output 포맷 JSONL → messages 포맷 JSONL 변환
LoggedAgent가 저장한 training_data_*.jsonl을 파인튜닝용 포맷으로 변환
"""

import json
import re
from pathlib import Path

INPUT_PATH  = "/NHNHOME/WORKSPACE/26moe002_H/mhjin/BUA/data/homepage/training_data_gemini-2.5-flash_extended.jsonl"
OUTPUT_PATH = "/NHNHOME/WORKSPACE/26moe002_H/mhjin/BUA/data/homepage/ft_homepage_extended.jsonl"


def get_text(content) -> str:
    """content가 str이든 list든 텍스트로 변환"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(c.get("text", "") for c in content if isinstance(c, dict))
    return str(content)


def convert_line(raw: dict) -> dict | None:
    """input/output 한 줄 → messages 한 줄"""
    input_msgs = raw.get("input", [])
    output = raw.get("output", {})

    if not input_msgs or not output:
        return None

    # system 메시지 (첫 번째)
    system_msg = None
    last_user_msg = None

    for msg in input_msgs:
        role = msg.get("role", "")
        content = get_text(msg.get("content", ""))
        if role == "system" and system_msg is None:
            system_msg = {"role": "system", "content": content}
        elif role == "user":
            last_user_msg = {"role": "user", "content": content}

    if last_user_msg is None:
        return None

    # assistant 메시지: output을 JSON 문자열로
    # thinking 필드는 학습에 포함시키지 않는 경우도 있으나 일단 포함
    assistant_content = json.dumps(output, ensure_ascii=False)
    assistant_msg = {"role": "assistant", "content": assistant_content}

    messages = []
    if system_msg:
        messages.append(system_msg)
    messages.append(last_user_msg)
    messages.append(assistant_msg)

    return {"messages": messages}


def main():
    with open(INPUT_PATH, encoding="utf-8") as f:
        lines = [l for l in f if l.strip()]

    print(f"입력 라인 수: {len(lines)}개")

    converted, skipped = [], 0
    for line in lines:
        try:
            raw = json.loads(line)
            result = convert_line(raw)
            if result:
                converted.append(result)
            else:
                skipped += 1
        except Exception as e:
            skipped += 1

    print(f"변환 성공: {len(converted)}개 / 스킵: {skipped}개")

    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for item in converted:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"저장 완료: {OUTPUT_PATH}")

    # 포맷 검증
    sample = converted[0] if converted else None
    if sample:
        roles = [m["role"] for m in sample["messages"]]
        print(f"샘플 roles: {roles}")
        print(f"user content 앞 100자: {sample['messages'][-2]['content'][:100]}")


if __name__ == "__main__":
    main()