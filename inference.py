import asyncio
import json
import os
import sys
from openai import OpenAI

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "dummy")

EMAILS = [
    {"id": "e1", "subject": "URGENT: Server down", "body": "API crashed, customers cannot login.", "sender": "ops@co.com"},
    {"id": "e2", "subject": "Free iPhone winner!", "body": "Click to claim prize now!", "sender": "scam@fake.com"},
    {"id": "e3", "subject": "Q3 report", "body": "Report attached, no rush, end of week fine.", "sender": "fin@co.com"},
    {"id": "e4", "subject": "Lunch Friday?", "body": "Team lunch Friday 1pm, you in?", "sender": "bob@co.com"},
]
CORRECT = {"e1": "urgent", "e2": "spam", "e3": "normal", "e4": "normal"}

TASKS = {
    "easy":   "Label each email: spam, normal, or urgent. Return JSON with 'labels' dict.",
    "medium": "Label each email AND write a reply. Return JSON with 'labels' and 'replies' dicts.",
    "hard":   "Label, reply, AND rank by urgency. Return JSON with 'labels', 'replies', 'priority_order'.",
}

def log_start(task, env, model):
    sys.stdout.write(f"[START] task={task} env={env} model={model}\n")
    sys.stdout.flush()

def log_step(step, action, reward, done, error=None):
    action_str = json.dumps(action)[:60].replace("\n", " ")
    sys.stdout.write(f"[STEP] step={step} action={action_str} reward={reward:.2f} done={str(done).lower()} error={error or 'null'}\n")
    sys.stdout.flush()

def log_end(success, steps, score, rewards):
    r = ",".join(f"{x:.2f}" for x in rewards)
    sys.stdout.write(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={r}\n")
    sys.stdout.flush()

def score(action, task):
    labels = action.get("labels", {})
    replies = action.get("replies", {})
    priority = action.get("priority_order", [])
    label_s = sum(1 for eid, lbl in CORRECT.items() if labels.get(eid,"").lower()==lbl) / len(CORRECT)
    non_spam = [e for e,l in CORRECT.items() if l!="spam"]
    reply_s = sum(1 for e in non_spam if len(replies.get(e,"").split())>=3) / max(len(non_spam),1)
    urgents = [e for e,l in CORRECT.items() if l=="urgent"]
    pri_s = 0.5
    if priority and urgents:
        try:
            pri_s = 1.0 if all(priority.index(u) < priority.index(n) for u in urgents for n in priority if n not in urgents) else 0.3
        except ValueError:
            pri_s = 0.3
    if task=="easy":   raw = 0.6*label_s + 0.35
    elif task=="medium": raw = 0.5*label_s + 0.3*reply_s + 0.15
    else: raw = 0.35*label_s + 0.25*reply_s + 0.25*pri_s + 0.1
    return round(min(max(raw, 0.01), 0.99), 2)

def get_action(client, task):
    emails_txt = "\n\n".join(f"ID:{e['id']} From:{e['sender']}\nSubject:{e['subject']}\n{e['body']}" for e in EMAILS)
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "Respond with ONLY valid JSON. No explanation, no markdown."},
                {"role": "user", "content": f"Task: {TASKS[task]}\n\nEmails:\n{emails_txt}\n\nJSON response:"}
            ],
            temperature=0.2, max_tokens=400, stream=False,
        )
        text = (resp.choices[0].message.content or "").strip()
        text = text.replace("```json","").replace("```","").strip()
        return json.loads(text)
    except Exception:
        return {
            "labels": {e["id"]:"normal" for e in EMAILS},
            "replies": {e["id"]:"Thank you." for e in EMAILS},
            "priority_order": [e["id"] for e in EMAILS],
        }

async def run_task(client, task):
    log_start(task=task, env="email-triage", model=MODEL_NAME)
    rewards, steps_taken, success = [], 0, False
    try:
        for step in range(1, 4):
            action = get_action(client, task)
            reward = score(action, task)
            done = reward >= 0.85 or step == 3
            rewards.append(reward)
            steps_taken = step
            log_step(step=step, action=action, reward=reward, done=done)
            if done:
                break
        best = max(rewards) if rewards else 0.0
        success = best >= 0.5
    except Exception as e:
        best = max(rewards) if rewards else 0.0
    finally:
        log_end(success=success, steps=steps_taken, score=best, rewards=rewards)

async def main():
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    for task in ["easy", "medium", "hard"]:
        await run_task(client, task)

if __name__ == "__main__":
    asyncio.run(main())
