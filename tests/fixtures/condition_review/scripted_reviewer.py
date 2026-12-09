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
if "phase" in req:
    t = module.DocsTools(json.loads(Path(packet).read_text()))
    phase = req["phase"]
    report = {k: req[k] for k in ("key", "commit", "docs_commit", "session_id")}
    inventory = t.files("docs")
    controls = Path(sys.argv[0]).parent
    if phase == "write":
        report.update(reason="Update the example", edits=[dict(path="README.md", old="before", new="after")])
    else:
        files = ["README.md"] if "README.md" in req["docs_files"] else []
        evidence = [inventory["id"]]
        text = ""
        if files:
            obs = t.read("docs", files[0])
            evidence.append(obs["id"])
            text = obs["text"]
        decision = (
            "cannot_decide"
            if (controls / "docs-hold").exists()
            else ("edit_needed" if "before" in text else "no_edit")
        )
        report.update(
            decision=decision,
            reason="Inspected the project guide and implementation evidence.",
            reader="Operator",
            task="Use the new output",
            files=files,
            evidence=evidence,
            next_step="Ask the owner for the supported environment" if decision == "cannot_decide" else "",
        )
    Path(argv[argv.index("-o") + 1]).write_text(json.dumps(report))
    sys.exit(0)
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
if Path(sys.argv[0]).with_name("malformed-observation").exists():
    report["bead"]["observations"] = [obs["id"] + " — the experiment passed"]
Path(argv[argv.index("-o")+1]).write_text(json.dumps(report))
