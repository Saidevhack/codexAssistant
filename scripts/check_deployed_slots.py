import json

with open("kaggle/deploy_notebook/worker.py", "r", encoding="utf-8") as f:
    for line in f:
        if line.startswith("DEPLOYED_MODEL_JSON"):
            s = line.split("=", 1)[1].strip()
            # strip triple single quotes
            if s.startswith("'''") and s.endswith("'''"):
                s = s[3:-3]
            data = json.loads(s)
            print("parallel_slots:", data.get("parallel_slots"))
            print("context_size:", data.get("context_size"))
            print("display_name:", data.get("display_name"))
            break
