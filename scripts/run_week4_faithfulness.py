import json, subprocess, sys, time
from pathlib import Path
from urllib.request import urlopen
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from citecheck.qasper import load_qasper_json
from citecheck.llama_client import LlamaCppClient
from citecheck.verification import build_faithfulness_prompt, parse_support, gate_with_probe
def main():
 src=json.loads((ROOT/"reports/week-03-verification.json").read_text(encoding="utf-8")); w2=json.loads((ROOT/"reports/week-02-generation-citations.json").read_text(encoding="utf-8")); papers={p.paper_id:p for p in load_qasper_json(ROOT/"data/raw/qasper-dev-v0.3.json")}; rows={r["question_id"]:r for r in w2["results"]}; server=ROOT/"tools/llama-cpp/bin/llama-server.exe"; model=ROOT/"data/models/Qwen3-8B-Q4_K_M.gguf"; log=(ROOT/"data/cache/week04-server.log").open("w",encoding="utf-8"); proc=subprocess.Popen([str(server),"-m",str(model),"-ngl","99","-c","8192","--host","127.0.0.1","--port","18082","--no-webui"],stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)); results=[]
 try:
  deadline=time.monotonic()+180
  while time.monotonic()<deadline:
   if proc.poll() is not None: raise RuntimeError("llama-server exited")
   try:
    with urlopen("http://127.0.0.1:18082/health",timeout=2) as r:
     if r.status==200: break
   except Exception: time.sleep(1)
  else: raise TimeoutError("server did not start")
  client=LlamaCppClient("http://127.0.0.1:18082")
  for v in src["results"]:
   row=rows[v["question_id"]]; paper=papers[row["paper_id"]]; ps={p.chunk_id:p.text for p in paper.paragraphs}; cites=row["cited_ids"]; claim=v["claim"]; evidence="\n".join(ps[c] for c in cites if c in ps); distractor=next((ps[c] for c in row["retrieved_ids"] if c not in cites),"")
   raw,_=client.complete(build_faithfulness_prompt(claim,evidence,"evidence"),max_tokens=100); support,reason=parse_support(raw)
   raw,_=client.complete(build_faithfulness_prompt(claim,distractor,"counterfactual"),max_tokens=100); control,control_reason=parse_support(raw)
   passed,gate=gate_with_probe(v["citation_ids_exist"],support,not control)
   results.append({"question_id":v["question_id"],"evidence_supported":support,"support_reason":reason,"unrelated_passage_supported":control,"control_reason":control_reason,"answer_released":passed,"gate_reason":gate})
 finally:
  proc.terminate()
  try: proc.wait(timeout=15)
  except subprocess.TimeoutExpired: proc.kill();proc.wait(timeout=5)
  log.close()
 n=len(results); report={"experiment":"Week 4 faithfulness probe and answer gates","claims":n,"evidence_support_rate":sum(x["evidence_supported"] for x in results)/n,"counterfactual_rejection_rate":sum(not x["unrelated_passage_supported"] for x in results)/n,"released_answers":sum(x["answer_released"] for x in results),"results":results,"notes":"Same local Qwen model generates and judges; counterfactual uses an unrelated retrieved passage and is a screening probe, not independent proof."}; out=ROOT/"reports/week-04-faithfulness.json";out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8");print(json.dumps({k:v for k,v in report.items() if k!="results"},indent=2));print(out)
if __name__=="__main__":main()
