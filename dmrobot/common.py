"""Shared prompt construction / parsing for all model runners."""
import json
import re

LETTERS = "ABCDEFGHIJKLMNOP"
SYSTEM = ("You are the high-level decision module of a robot arm working on a tabletop. A low-level controller executes "
          "pick and place primitives. Given the scene and the task instruction, choose the single best next action.")


def load(path, n=None):
    items = [json.loads(l) for l in open(path)]
    return items[:n] if n else items


def letter_prompt(item, think=False):
    opts = "\n".join(f"{LETTERS[i]}. {o['desc']}" for i, o in enumerate(item["options"]))
    tail = ("Think it through, then end your reply with a final line of the form 'Answer: <letter>'." if think
            else "Reply with the letter of the best option only.")
    return f"{item['state']}\n\nQuestion: {item['instructions']}\nOptions:\n{opts}\n\n{tail}"


def messages(item, think=False):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": letter_prompt(item, think)}]


def parse_letter(text, k):
    text = text.split("</think>")[-1]
    m = re.findall(r"Answer\s*[:\-]?\s*\**\s*([A-P])\b", text)
    if m: c = m[-1]
    else:
        m = re.findall(r"\b([A-P])\b", text.strip()[:20])
        c = m[0] if m else None
    if c is None or LETTERS.index(c) >= k: return None
    return LETTERS.index(c)


def kev_request(item):
    """System One request: state + one choice question whose options are the action descriptions."""
    crit = {o["desc"]: None for o in item["options"]}
    return {"state": item["state"], "questions": {"next": {"type": "choice", "instructions": item["instructions"], "criteria": crit}}}
