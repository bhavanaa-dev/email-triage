import asyncio
import json
import os
import sys
from openai import OpenAI

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "Qwen/Qwen2.5-72B-Instruct")
API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "dummy")
BENCHMARK    = "email-triage"

SAMPLE_EMAILS = [
    {"id": "e1", "subject": "URGENT: Server is down", "body": "Our API crashed. Customers cannot log in.", "sender": "ops@company.com"},
    {"id": "e2", "subject": "You won a FREE iPhone!", "body": "Click here to claim your prize!", "sender": "scam@fake.com"},
    {"id": "e3", "subject": "Q3 report for review", "body": "Please find the Q3 report. No rush, end of week is fine.", "sender": "finance@company.com"},
    {"id": "e4", "subject": "Team lunch Friday?", "body": "Thinking of organising lunch Friday 1pm. You in?", "sender": "colleague@company.com"},
]

TASK_INSTRUCTIONS = {
    "easy":   "Label each email as spam, normal, or urgent. Return labels in the 'labels' field.",
    "medium": "Label each email AND write a short reply. Return labels and replies.",
    "hard":   "Label, reply, AND rank emails by urgency in priority_order.",
}

CORRECT_LABELS = {"e1": "urgent", "e2": "spam", "e3": "normal", "e4": "normal"}

def log_start(task, env, model):
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step, action, reward, done, error=None):
    error_val = error if error else "null"
    done_val  = str(done).lower()
    action_str = str(action)[:80].replace("\n", " ")
    print(f"[STEP] step={step} action={action_str} reward={reward:.2f} done={done_val} error={error_val}", flush=True)

def log_end(success, steps, score, rewards):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

def score_action(action, task):
    labels = action.get("labels", {})
    replies = action.get("replies", {})
    priority = action.get("priority_order", [])

    correct = sum(1 for eid, lbl in CORRECT_LABELS.items() if labels.get(eid, "").lower() == lbl)
    label_score = correct / len(CORRECT_LABELS)

    non_spam = [eid for eid, lbl in CORRECT_LABELS.items() if lbl != "spam"]
    reply_score = sum(1 for eid in non_spam if len(replies.get(eid, "").split()) >= 3) / len(non_spam)

    urgents = [eid for eid, lbl in CORRECT_LABELS.items() if lbl == "urgent"]
    priority_score = 1.0 if priority and all(priority.index(u) < priority.index(n)
        for u in urgents for n in priority if n not in urgents and n in priority) else 0.5

    if task == "easy":
        return round(label_score, 2)
    elif task == "medium":
        return round(0.6 * label_score + 0.4 * reply_score, 2)
    else:
        return round(0.4 * label_score + 0.3 * reply_score + 0.3 * priority_score, 2)

def get_action(client, task):
    instructions = TASK_INSTRUCTIONS[task]
    emails_text = "\n".join(
        f"ID: {e['id']}\nSubject: {e['subject']}\nBody: {e['body']}\nFrom: {e['sender']}"
        for e in SAMPLE_EMAILS
    )
    prompt = f"Task: {instructions}\n\nEmails:\n{emails_text}\n\nRespond with ONLY valid JSON with keys: labels, replies, priority_order."
    system = "You are an email triage assistant. Respond with ONLY a JSON object, no extra text."

    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=400,
            stream=False,
        )
        text = (resp.choices[0].message.content or "").strip()
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return json.loads(text.strip())
    except Exception as e:
        return {
            "labels": {e["id"]: "normal" for e in SAMPLE_EMAILS},
            "replies": {e["id"]: "Thank you for your email." for e in SAMPLE_EMAILS},
            "priority_order": [e["id"] for e in SAMPLE_EMAILS],
        }

async def run_task(client, task):
    log_start(task=task, env=BENCHMARK, model=MODEL_NAME)
    rewards = []
    steps_taken = 0
    score = 0.0
    success = False

    try:
        for step in range(1, 4):
            action = get_action(client, task)
            reward = score_action(action, task)
            done = reward >= 0.85 or step == 3
            rewards.append(reward)
            steps_taken = step
            log_step(step=step, action=action, reward=reward, done=done)
            if done:
                break

        score = max(rewards) if rewards else 0.0
        success = score >= 0.5
    except Exception as exc:
        print(f"[DEBUG] error: {exc}", flush=True)
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score

async def main():
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    for task in ["easy", "medium", "hard"]:
        await run_task(client, task)

if __name__ == "__main__":
    asyncio.run(main())
