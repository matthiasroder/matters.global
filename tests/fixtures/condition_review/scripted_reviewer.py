"""Offline Codex transport double. Uses the real review tools against the exact checkout."""
import importlib.util
import json
from pathlib import Path
import sys

req = json.load(sys.stdin)
argv = sys.argv[1:]
packet_arg = next(s for s in argv if s.startswith("mcp_servers.review.args="))
_, tool, packet = json.loads(packet_arg.split("=", 1)[1])
spec = importlib.util.spec_from_file_location("review_tools", tool)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
tools = module.ReviewTools(json.loads(Path(packet).read_text()))
obs = tools.experiment("feature")
verdict = "met" if "Exit 0" in obs["observation"] else "failed"
if Path(sys.argv[0]).with_name("hold").exists():
    verdict = "unproven"
report = {k: req[k] for k in ("commit", "key", "review_id")}
report["bead"] = dict(verdict=verdict, finding="Experiment result: " + obs["observation"],
                      observations=[obs["id"]], next_check="" if verdict == "met" else "Repeat independent observation.")
report["conditions"] = [dict(target=t["target"], verdict="unproven", finding="No deployment evidence.",
                        observations=[], next_check="Check the deployed version.") for t in req["targets"]]
Path(argv[argv.index("-o")+1]).write_text(json.dumps(report))
