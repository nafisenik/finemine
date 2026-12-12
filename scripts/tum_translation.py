#!/usr/bin/env python3
"""Transfer this experiment, launch one idle TUM GPU, inspect status and pull reports."""

import argparse
import base64
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

from translation_common import save_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ["translation_common.py", "nllb_translation.py", "train_translation.py", "evaluate_translation.py",
           "run_translation_pipeline.py", "download_translation_model.py", "check_translation_runtime.py",
           "translate_text.py"]


def remote(command, capture=False, timeout=220):
    environment = dict(os.environ, HCC_TIMEOUT=str(timeout))
    result = subprocess.run(["expect", "-f", str(ROOT / "remote/hcc.exp"), "ssh", command],
                            check=True, text=True, capture_output=capture, env=environment)
    return result.stdout if capture else None


def remote_json(code):
    payload = base64.b64encode(code.encode()).decode()
    command = "python3 -c " + shlex.quote("import base64;exec(base64.b64decode(" + repr(payload) + "))")
    output = remote(command, capture=True)
    marker = "GILAKI_REMOTE_JSON:"
    if marker not in output:
        raise RuntimeError("Remote command returned no structured result: " + output[-3000:])
    return json.loads(output.split(marker, 1)[1].strip())


def transfer(mode, source, target):
    subprocess.run(["expect", "-f", str(ROOT / "remote/hcc.exp"), mode, str(source), str(target)], check=True)


def sync(state):
    local_result = ROOT / state["results_dir"]
    local_result.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": state["run_id"], "code_sha256": {}, "data_manifest_sha256":
                sha256_file(ROOT / state["data_dir"] / "manifest.json")}
    archive = local_result / "experiment_inputs.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for name in SCRIPTS:
            path = ROOT / "scripts" / name
            stream.add(path, arcname="code/" + name)
            manifest["code_sha256"][name] = sha256_file(path)
        config = ROOT / "configs/translation_nllb600m.json"
        stream.add(config, arcname="code/translation_nllb600m.json")
        manifest["code_sha256"][config.name] = sha256_file(config)
        stream.add(ROOT / "requirements-translation.txt", arcname="code/requirements-translation.txt")
        stream.add(ROOT / state["data_dir"], arcname="inputs")
    save_json(local_result / "transfer_manifest.json", manifest)
    remote("mkdir -p " + shlex.quote(state["host_run"]))
    transfer("upload", archive, state["host_run"] + "/experiment_inputs.tar.gz")
    transfer("upload", local_result / "transfer_manifest.json", state["host_run"] + "/transfer_manifest.json")
    remote("tar -xzf " + shlex.quote(state["host_run"] + "/experiment_inputs.tar.gz")
           + " -C " + shlex.quote(state["host_run"]))


def launch(state):
    code = '''import csv,fcntl,json,subprocess,shlex
from pathlib import Path
root=Path(HOST_RUN)
with (root/'launch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 status=root/'pipeline_status.json'
 if status.exists() or (root/'launch.json').exists():
  raise RuntimeError('An earlier pipeline/launch status exists; inspect it before relaunching')
 if not (root/'model_source.json').exists():
  raise RuntimeError('Model download is not complete')
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
 occupied={value.strip() for value in apps.splitlines() if value.strip()}
 available=[]
 for row in csv.reader(raw.splitlines()):
  index,uuid,name,memory,utilization=[v.strip() for v in row]
  if uuid not in occupied and float(memory)<=100 and float(utilization)==0:
   available.append({'index':int(index),'uuid':uuid,'name':name,'memory_used_mib':float(memory)})
 if not available: raise RuntimeError('No idle TUM GPU; no workload was preempted')
 gpu=available[0]
 inner='cd '+shlex.quote(CONTAINER_RUN)+' && exec /mnt/nikeghbal/poem/gilaki_mt/.venv/bin/python code/run_translation_pipeline.py --run-dir '+shlex.quote(CONTAINER_RUN)+' >> pipeline.log 2>&1 </dev/null'
 command=['podman','exec','-d','--env','CUDA_VISIBLE_DEVICES='+gpu['uuid'],'--env','HF_HOME=/mnt/nikeghbal/hf','--env','HF_HUB_DISABLE_TELEMETRY=1','--env','HF_HUB_DISABLE_IMPLICIT_TOKEN=1','--env','DO_NOT_TRACK=1','--env','WANDB_DISABLED=true','--env','TOKENIZERS_PARALLELISM=false','--env','OMP_NUM_THREADS=4','poem','bash','-lc',inner]
 result=subprocess.run(command,check=True,capture_output=True,text=True)
 record={'gpu':gpu,'podman_exec_id':result.stdout.strip(),'host_run':HOST_RUN,'container_run':CONTAINER_RUN}
 (root/'launch.json').write_text(json.dumps(record,indent=2)+'\\n')
 print('GILAKI_REMOTE_JSON:'+json.dumps(record))
'''.replace("HOST_RUN", repr(state["host_run"])).replace("CONTAINER_RUN", repr(state["container_run"]))
    result = remote_json(code)
    save_json(ROOT / state["results_dir"] / "launch.json", result)
    return result


def status(state):
    code = '''from pathlib import Path
import json,subprocess
root=Path(HOST_RUN)
result={}
for name in ['pipeline_status.json','training_complete.json','evaluation_complete.json','training_failed.json','evaluation_failed.json','smoke_test.json']:
 p=root/name
 if p.exists():result[name]=json.loads(p.read_text())
p=root/'pipeline.log'
result['log_end']=p.read_text(errors='replace')[-6000:] if p.exists() else 'not started'
result['gpu_status']=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
print('GILAKI_REMOTE_JSON:'+json.dumps(result))
'''.replace("HOST_RUN", repr(state["host_run"]))
    result = remote_json(code)
    save_json(ROOT / state["results_dir"] / "latest_status.json", result)
    return result


def collect(state):
    code = '''from pathlib import Path
import json,tarfile
root=Path(HOST_RUN)
if not (root/'evaluation_complete.json').exists():raise RuntimeError('Evaluation is not complete')
archive=root/'reports.tar.gz'
with tarfile.open(archive,'w:gz') as stream:
 for p in root.glob('*.json'):stream.add(p,arcname=p.name)
 for p in (root/'code').iterdir():
  if p.is_file() and p.suffix in ['.py','.json','.txt']:stream.add(p,arcname='code/'+p.name)
 state=root/'checkpoints/trainer_state.json'
 if state.exists():stream.add(state,arcname='checkpoints/trainer_state.json')
 for attempt in root.glob('failed_attempt_*'):
  for p in attempt.glob('*'):
   if p.is_file() and (p.suffix=='.json' or p.name=='pipeline.log'):stream.add(p,arcname=attempt.name+'/'+p.name)
  for p in (attempt/'code').glob('*'):
   if p.is_file() and p.suffix in ['.py','.json','.txt']:stream.add(p,arcname=attempt.name+'/code/'+p.name)
 if (root/'results').exists():stream.add(root/'results',arcname='results')
 stream.add(root/'pipeline.log',arcname='pipeline.log')
print('GILAKI_REMOTE_JSON:'+json.dumps({'archive':str(archive)}))
'''.replace("HOST_RUN", repr(state["host_run"]))
    result = remote_json(code)
    local = ROOT / state["results_dir"]
    archive = local / "reports.tar.gz"
    transfer("download", result["archive"], archive)
    with tarfile.open(archive, "r:gz") as stream:
        destination = local / "reports"
        for member in stream.getmembers():
            if member.issym() or member.islnk() or not (destination / member.name).resolve().is_relative_to(destination.resolve()):
                raise ValueError("Unsafe report archive member")
            if not (member.isfile() or member.isdir()):
                raise ValueError("Unsupported archive member")
        stream.extractall(destination, filter="data")
    return {"reports": str(local / "reports"), "model_on_tum": state["host_run"] + "/model"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sync", "launch", "status", "collect"])
    parser.add_argument("--state", type=Path, default=ROOT / "results/translation/current_run.json")
    args = parser.parse_args()
    state = json.loads(args.state.read_text())
    result = globals()[args.action](state)
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
