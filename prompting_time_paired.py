"""Paired edits on three frozen Prompting Time revisions. Python 3.11+."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import time

CASES = [
    dict(id="frame", base="18c0890bf4e86bcaa712d32a5c2e300c7b159a8a", ref="99390838ec3af3a44a09cc773aa17db4ad9cd9bf",
         task="The embedded plugin page shows a distracting tooltip over its contents. Remove it while keeping the frame accessible by name.",
         files=["src/features/plugins/PluginPage.tsx"], start=("src/features/plugins/PluginPage.tsx", "iframe"),
         tests=["src/app/App.test.tsx"], support=[], names=["opens a plugin's page from its row"]),
    dict(id="bounds", base="87f1d51c17d9bc3822e774aa23e189a214aa64c1", ref="73ce071c631fc1a3c10152e40992021c6c05638a",
         task="Plugin settings should explain when a number is outside its declared range and prevent saving until the form is valid.",
         files=["src/features/agents/PluginSettings.tsx","packages/ui/src/settingsForm.ts","packages/ui/src/index.ts"],
         start=("src/features/agents/PluginSettings.tsx","function save("),
         tests=["src/features/agents/PluginSettings.test.tsx"], support=["src/test/plugins.ts"],
         names=["says beside a number outside its schema's range"]),
    dict(id="dialog", base="c09fe9920081bfa473c396280fcb93c3d9c8801a", ref="527cd4938a1ce42ea20d44ad627669d924352e8a",
         task="A bulk confirmation can outlive a plugin-list refresh. Preserve the active confirmation through a temporary disappearance and stop dispatch once the dialog is gone.",
         files=["src/features/agents/BulkConfirmDialog.tsx","src/app/App.tsx"],
         start=("src/features/agents/BulkConfirmDialog.tsx","async function confirm("),
         tests=["src/app/App.test.tsx","src/features/agents/BulkConfirmDialog.test.tsx"], support=[],
         names=["keeps the bulk confirmation as it is","sends nothing more once it is gone"]),
]
MODEL_SHA = "cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046"
SYSTEM = """You are editing an isolated copy of a coding project. You have six calls total. Reply with exactly one JSON object per call. Tools: {"action":"read","file":"path","find":"substring"} reads surrounding source (empty substring starts at the top). {"action":"edit","file":"path","old":"unique exact text","new":"replacement"} applies one edit. JSON string escapes represent newlines. You may edit repeatedly. {"action":"done"} submits the current files. Only the listed production files are available. No shell, network or grading tests. Make the requested change in the working files."""
WRAP = "Identify the observable outcome, implement it, and check the resulting edit against the user's request before submitting."
ARMS = {"plain":"", "verify":WRAP}
IMAGE = "node:24.12.0-bookworm-slim"

def git(repo, *args):
    return subprocess.check_output(["git","-C",str(repo),*args])

def gitfile(repo, rev, name):
    return git(repo, "show", f"{rev}:{name}").decode()

def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()

def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")

def excerpt(text, term):
    lines = text.splitlines()
    index = next((i for i, line in enumerate(lines) if term in line), None)
    if index is None:
        return "Search text absent. Try a different substring."
    start = max(0, index-5)
    return "\n".join(lines[start:index+20])[:3200]

def apply_action(files, act):
    if not isinstance(act, dict):
        return False, "Expected a JSON object."
    kind = act.get("action")
    if kind == "done":
        return True, "Submitted."
    path = act.get("file")
    if not isinstance(path,str) or path not in files:
        return False, "Choose one of the listed file paths."
    if kind == "read" and isinstance(act.get("find"),str):
        return False, excerpt(files[path], act["find"])
    if kind == "edit":
        old, new = act.get("old"), act.get("new")
        if not isinstance(old,str) or not old or not isinstance(new,str) or files[path].count(old) != 1:
            return False, "Edit rejected. The old text must match exactly once."
        files[path] = files[path].replace(old,new,1)
        return False, "Edit applied to " + path
    return False, "Unknown action or missing arguments."

def collect(repo, model, out):
    from llama_cpp import Llama, LlamaGrammar
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_SHA:
            raise ValueError("Model digest mismatch")
    llm = Llama(model_path=str(model), n_threads=2, n_threads_batch=2, n_ctx=4096, n_batch=256,
                seed=103, verbose=False, chat_format="chatml")
    schema = {"type":"object","properties":{"action":{"enum":["read","edit","done"]},
              **{k:{"type":"string"} for k in ["file","find","old","new"]}},"required":["action"],"additionalProperties":False}
    for i, case in enumerate(CASES):
        initial = {name:gitfile(repo,case["base"],name) for name in case["files"]}
        for arm in (("plain","verify") if i%2 == 0 else ("verify","plain")):
            # Every arm has its own in-memory files, generation state and tool history.
            files, history, calls = initial.copy(), [], []
            file, hint = case["start"]
            brief = case["task"] + ("\n" + ARMS[arm] if ARMS[arm] else "")
            lead = brief + "\nAvailable files:\n" + "\n".join(files) + "\nStarting source from " + file + ":\n" + excerpt(files[file],hint)
            started = time.monotonic()
            for step in range(6):
                llm.reset()
                user = lead + "\nCalls remaining: " + str(6-step) + "\n" + "\n".join(history[-3:])
                messages = [{"role":"system","content":SYSTEM},{"role":"user","content":user}]
                before = time.monotonic()
                reply = llm.create_chat_completion(messages=messages,max_tokens=384,temperature=0,seed=103,
                             grammar=LlamaGrammar.from_json_schema(json.dumps(schema),verbose=False))
                raw = reply["choices"][0]["message"]["content"] or ""
                try:
                    action = json.loads(raw)
                except (ValueError,TypeError):
                    action = None
                done, note = apply_action(files, action)
                elapsed = time.monotonic()-before
                calls.append(dict(messages=messages, reply=raw, usage=reply["usage"],
                                  finish=reply["choices"][0]["finish_reason"], tool_result=note, seconds=elapsed))
                if done:
                    break
                history.append("Previous action: " + raw[:1400] + "\nTool result: " + note[:2300])
            record = dict(task=case["id"],base=case["base"],arm=arm,model_sha256=MODEL_SHA,calls=calls,
                          base_hashes={k:digest(v) for k,v in initial.items()},
                          final_hashes={k:digest(v) for k,v in files.items()},
                          elapsed_seconds=time.monotonic()-started)
            save(out / f"{case['id']}-{arm}.json",record)
            print(case['id'],arm,len(calls),"calls",flush=True)

def replay(repo,case,record):
    files = {k:gitfile(repo,case["base"],k) for k in case["files"]}
    assert record["base_hashes"] == {k:digest(v) for k,v in files.items()}
    for c in record["calls"]:
        try:
            action = json.loads(c["reply"])
        except ValueError:
            action = None
        _,note=apply_action(files,action)
        assert note == c["tool_result"]
    assert record["final_hashes"] == {k:digest(v) for k,v in files.items()}
    return files

def execute(args, timeout):
    return subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)

def grade_case(repo, root, out, case):
    # Install only the trusted, unmodified lockfile, before any generated code is present.
    tree = root / case['id']
    tree.mkdir()
    archive = git(repo,"archive",case['base'])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(tree,filter="data")
    docker = ["docker","run","--rm","-v",f"{tree}:/work","-w","/work"]
    pm = json.loads((tree/"package.json").read_text())["packageManager"]
    if not pm.startswith("pnpm@") or not pm[5:].replace(".","").isdigit():
        raise ValueError("Unexpected package manager")
    install = execute(docker+["--user",f"{os.getuid()}:{os.getgid()}","-e","HOME=/tmp","-e","npm_config_prefix=/tmp/pnpm-tools",
                     IMAGE,"sh","-ec",'npm install -g "$1"; /tmp/pnpm-tools/bin/pnpm install --frozen-lockfile',"_",pm],600)
    if install.returncode:
        raise RuntimeError("Dependency setup failed: "+install.stdout[-1800:])
    testpaths = case["tests"]+case["support"]
    for name in testpaths:
        contents = gitfile(repo,case["ref"],name)
        if case["id"]=="frame" and name==case["tests"][0]:
            anchor='expect(frame).not.toHaveAttribute("title");'
            assert contents.count(anchor)==1
            contents=contents.replace(anchor,anchor+'\n    expect(frame).toHaveAttribute("sandbox", "allow-scripts");')
        (tree/name).write_text(contents)
    production = [n.decode() for n in git(repo,"diff","--name-only","-z",case['base'],case['ref']).split(b'\0') if n]
    # Only production files within this task's edit scope differ between the controls.
    baseline = {k:gitfile(repo,case["base"],k) for k in case["files"]}
    records = {}
    for arm in ["base","reference","plain","verify"]:
        if arm=="reference":
            files={k:gitfile(repo,case["ref"],k) if k in production else v for k,v in baseline.items()}
        elif arm=="base":
            files=baseline
        else:
            files=replay(repo,case,json.loads((out/f"{case['id']}-{arm}.json").read_text()))
        # Each execution gets private, disposable writable state; the prepared source/deps are read-only.
        with tempfile.TemporaryDirectory() as tmp:
            staging=Path(tmp)
            for name,contents in files.items():
                f=staging/name; f.parent.mkdir(parents=True,exist_ok=True); f.write_text(contents)
            mounts=["-v",f"{tree}:/seed:ro","-v",f"{staging}:/edits:ro"]
            cmd=["docker","run","--rm","--network","none","--cap-drop","ALL","--security-opt","no-new-privileges",
                 "--memory","4g","--pids-limit","256",*mounts,IMAGE,"sh","-c",
                 'cp -a /seed /tmp/repo && cp -R /edits/. /tmp/repo/ && cd /tmp/repo || exit 7; '
                 'node node_modules/vitest/vitest.mjs run "$@" --maxWorkers=1 --reporter=json --outputFile=/tmp/grade.json >&2; '
                 'if test -s /tmp/grade.json; then echo __PILOT_JSON__; cat /tmp/grade.json; fi',
                 "_",*case["tests"],"-t","|".join(case["names"])]
            run=execute(cmd,240)
            if "__PILOT_JSON__\n" not in run.stdout:
                raise RuntimeError(f"{arm} did not produce a test report: "+run.stdout[-1200:])
            result=json.loads(run.stdout.rsplit("__PILOT_JSON__\n",1)[1])
            picked=[(r["fullName"],r["status"]) for suite in result["testResults"] for r in suite["assertionResults"]
                    if r["status"] in ("passed","failed") and any(n in r["fullName"] for n in case["names"])]
            if len(picked)!=len(case['names']):
                if arm in ('plain','verify') and any(s.get("status")=="failed" for s in result["testResults"]):
                    records[arm]={"pass":False,"tests":picked,"reason":"candidate failed to load or run the selected tests"}
                    continue
                raise RuntimeError(f"{arm} expected {len(case['names'])} selected tests, got {picked}")
            records[arm]={"pass":all(s=="passed" for _,s in picked),"tests":picked}
    if records["base"]["pass"] or not records["reference"]["pass"]:
        raise RuntimeError("Control mismatch: "+json.dumps(records))
    return records

def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["collect","grade"])
    p.add_argument("repo",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--model",type=Path)
    a=p.parse_args(); a.out.mkdir(exist_ok=True,parents=True)
    if a.phase=="collect":
        collect(a.repo,a.model,a.out)
        return
    scores={}
    for case in CASES:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                scores[case['id']]={"status":"graded","arms":grade_case(a.repo,Path(tmp),a.out,case)}
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError,AssertionError) as e:
            scores[case["id"]]={"status":"ungraded","reason":str(e)}
        save(a.out/"grades.json",scores)
        print(case['id'], scores[case['id']]['status'], flush=True)
    print(json.dumps(scores,indent=2))
if __name__=="__main__":
    main()
