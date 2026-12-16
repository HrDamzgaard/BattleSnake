import json
from pathlib import Path

state = json.loads(Path("sample_move.json").read_text())

head = state["you"]["head"]
board = state["board"]

print("Head:", head)
print("Board:", board["width"], board["height"])
print("Food:", board["food"])