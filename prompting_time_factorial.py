"""Pass 12: test model size and visible development feedback on the same three real changes."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
import urllib.request

import prompting_time_paired as previous

MODELS = {
    "1.5b": ("1.5B", "f86cb2c1fa58255f8052cc32aeede1b7482d4361", previous.MODEL_SHA),
    "7b": ("7B", "13fb94bfda8c8cf22497dc57b78f391a9acb426a", "509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c"),
}
CONDITIONS = ("without", "with")
MODEL_CALLS = 6
MODEL_SEED = 103
COMMON = previous.SYSTEM.replace("No shell, network or grading tests.", "No shell or network. Acceptance tests are withheld.")
WITH = (' A separate development test is available. Its result appears at the start and after changed edits. '
        'You may also run it with {"action":"test"}.')
WITHOUT = " No development test is available."
DEV_PATH = "src/test/feedback-example.test.tsx"
DEV = {
    "frame": ("""import { expect, it, vi } from 'vitest';
import { render } from './render';
import { fixturePlugin } from './plugins';
import { PluginPage } from '../features/plugins/PluginPage';
it('development example', () => {
  const {container} = render(() => <PluginPage plugin={fixturePlugin({title:'Weather'})}
    target={null} actions={{pluginRequest:vi.fn(),savePluginSettings:vi.fn()}} onPluginFilesChange={() => () => {}} />);
  const frame = container.querySelector('iframe');
  expect(frame).not.toBeNull();
  expect(frame!.getAttribute('title') || '', 'DEV behavior: the frame still shows a hover title').toBe('');
});
""", "hovering the Weather plugin frame should show no tooltip"),
    "bounds": ("""import { fireEvent, screen, waitFor } from '@testing-library/dom';
import { flush } from 'solid-js';
import { expect, it, vi } from 'vitest';
import { render } from './render';
import { actionResult, fixturePlugin } from './plugins';
import { PluginSettings } from '../features/agents/PluginSettings';
it('development example', async () => {
  const settingsSchema=JSON.stringify({type:'object',properties:{limit:{type:'number',title:'Limit',maximum:17}}});
  render(() => <PluginSettings plugin={fixturePlugin({settingsSchema})} status={undefined}
    actions={{pluginRequest:async () => actionResult({stdout:'{"limit":12}'}),savePluginSettings:vi.fn()}} />);
  const input=await screen.findByRole('spinbutton',{name:'Limit'});
  const save=screen.getByRole('button',{name:'Save'});
  fireEvent.input(input,{target:{value:'16'}}); flush();
  await waitFor(() => expect(save).toBeEnabled());
  fireEvent.input(input,{target:{value:'18'}}); flush();
  expect(save,'DEV behavior: Save is still enabled at 18 with maximum 17').toBeDisabled();
});
""", "Save should become disabled when Limit changes from 16 to 18 and its maximum is 17"),
    "dialog": ("""import { fireEvent, screen, waitFor, within } from '@testing-library/dom';
import { expect, it, vi } from 'vitest';
import { render, settle } from './render';
import { actionResult, fixtureV2Plugin } from './plugins';
import { BulkConfirmDialog } from '../features/agents/BulkConfirmDialog';
it('development example', async () => {
  const onClose=vi.fn();
  let inFlight=false, release=() => {};
  const blocked=new Promise<void>(resolve => {release=resolve;});
  const {unmount}=render(() => <BulkConfirmDialog plugin={fixtureV2Plugin()} action="delete"
    items={[{title:'Only item',args:['--item','solo']}]} onClose={onClose}
    actions={{savePluginSettings:vi.fn(),pluginRequest:async request => {
      if (!request.confirmedFingerprint) return actionResult({fingerprint:'d'.repeat(64),preview:'preview solo'});
      inFlight=true; await blocked; return actionResult({stdout:'finished'});
    }}} />);
  const button=within(await screen.findByRole('alertdialog')).getByRole('button',{name:'Delete run'});
  await waitFor(() => expect(button).toBeEnabled()); fireEvent.click(button);
  await waitFor(() => expect(inFlight).toBe(true)); unmount(); release(); await settle();
  expect(onClose,'DEV behavior: disposed dialog still calls onClose after the last request finishes').not.toHaveBeenCalled();
});
""", "an unmounted single-item confirmation should not call onClose when its pending action finishes"),
}

def save(path, data):
    temp = path.with_suffix(".writing")
    previous.save(temp, data)
    temp.replace(path)

def model_info(key):
    size, revision, digest = MODELS[key]
    file = f"qwen2.5-coder-{key}-instruct-q4_k_m.gguf"
    return f"https://huggingface.co/Qwen/Qwen2.5-Coder-{size}-Instruct-GGUF/resolve/{revision}/{file}", digest

def file_sums(files):
    return {name: previous.digest(value) for name, value in files.items()}

def prepare(repo, case, tree):
    tree.mkdir()
    with tarfile.open(fileobj=io.BytesIO(previous.git(repo, "archive", case["base"]))) as tar:
        tar.extractall(tree, filter="data")
    pm = json.loads((tree / "package.json").read_text())["packageManager"]
    if not (pm.startswith("pnpm@") and pm[5:].replace(".", "").isdigit()):
        raise RuntimeError("Unexpected package manager")
    command = ["docker","run","--rm","--user",f"{os.getuid()}:{os.getgid()}","-e","HOME=/tmp","-e",
               "npm_config_prefix=/tmp/pnpm-tools","-v",f"{tree}:/work","-w","/work",previous.IMAGE,
               "sh","-ec",'npm install -g "$1"; /tmp/pnpm-tools/bin/pnpm install --frozen-lockfile',"_",pm]
    r = previous.execute(command, 600)
    if r.returncode:
        raise RuntimeError("Dependency setup failed: " + r.stdout[-1600:])

def suite_files(repo, case, kind):
    if kind == "dev":
        return {DEV_PATH: DEV[case["id"]][0]}, [DEV_PATH], ["development example"]
    overlay = {name:previous.gitfile(repo, case["ref"], name) for name in case["tests"] + case["support"]}
    if case["id"] == "frame":
        path = case["tests"][0]
        anchor = 'expect(frame).not.toHaveAttribute("title");'
        assert overlay[path].count(anchor) == 1
        overlay[path] = overlay[path].replace(anchor, anchor+'\n    expect(frame).toHaveAttribute("sandbox", "allow-scripts");')
    return overlay, case["tests"], case["names"]

def run_test(seed, files, suite):
    overlay, tests, names = suite
    with tempfile.TemporaryDirectory() as folder:
        for name, content in {**files, **overlay}.items():
            f = Path(folder)/name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(content)
        command = ["docker","run","--rm","--user",f"{os.getuid()}:{os.getgid()}","-e","HOME=/tmp",
                   "--network","none","--cap-drop","ALL","--security-opt","no-new-privileges","--memory","4g","--pids-limit","256",
                   "-v",f"{seed}:/seed:ro","-v",f"{folder}:/edits:ro",previous.IMAGE,"sh","-c",
                   'cp -R /seed /tmp/repo && cp -R /edits/. /tmp/repo/ && cd /tmp/repo || exit 7; '
                   'node node_modules/vitest/vitest.mjs run "$@" --maxWorkers=1 --reporter=json --outputFile=/tmp/grade.json >&2; echo __PILOT_EXIT__:$?; '
                   'test -s /tmp/grade.json || exit 8; echo __PILOT_JSON__; cat /tmp/grade.json',"_",*tests,"-t","|".join(names)]
        started = time.monotonic()
        proc = previous.execute(command, 210)
        if proc.returncode or "__PILOT_JSON__\n" not in proc.stdout:
            raise RuntimeError("Vitest produced no usable report: "+proc.stdout[-1600:])
        report = json.loads(proc.stdout.rsplit("__PILOT_JSON__\n",1)[1])
        assertions = [a for group in report["testResults"] for a in group["assertionResults"]
                      if a["status"] in ("passed","failed") and any(n in a["fullName"] for n in names)]
        if len(assertions) != len(names) and not any(group["status"]=="failed" for group in report["testResults"]):
            raise RuntimeError("Unexpected Vitest discovery result")
        ok = len(assertions)==len(names) and all(a["status"]=="passed" for a in assertions)
        messages = [m for a in assertions for m in a.get("failureMessages",[]) if m]
        if not messages:
            messages = [group["message"] for group in report["testResults"] if group.get("message")]
        reason = next((s.strip() for m in messages for s in m.splitlines() if s.strip()), "")[:350]
        exit_code = int(proc.stdout.rsplit("__PILOT_EXIT__:",1)[1].splitlines()[0])
        clean = ok and exit_code == 0 and report.get("success") is not False
        if ok and not clean and not reason:
            reason = f"Vitest did not finish cleanly (exit {exit_code}) although the selected assertion passed."
        return dict(passed=clean, assertion_passed=ok, exit_code=exit_code, json_success=report.get("success"), tests=[[a["fullName"],a["status"]] for a in assertions],error=reason,
                    target_failure=any("DEV behavior:" in m for m in messages),seconds=time.monotonic()-started,
                    state=file_sums(files))

def feedback_text(check, case):
    status = "PASS" if check["passed"] else "FAIL"
    reason = "" if check["passed"] else " | " + check["error"][:250]
    return "Development test " + status + ": " + DEV[case["id"]][1] + reason

def run_arm(llm, case, size, condition, initial, seed, devsuite, first_dev):
    from llama_cpp import LlamaGrammar
    feedback = condition=="with"
    actions = ["read","edit","done"] + (["test"] if feedback else [])
    schema = {"type":"object","properties":{"action":{"enum":actions},
              **{k:{"type":"string"} for k in ["file","find","old","new"]}},"required":["action"],"additionalProperties":False}
    files = initial.copy()
    startpath, hint = case["start"]
    lead = case["task"]+"\n"+previous.WRAP+"\nAvailable files:\n"+"\n".join(files)+"\nStarting source from "+startpath+":\n"+previous.excerpt(files[startpath],hint)
    history, calls = [], []
    current = feedback_text(first_dev, case) if feedback else ""
    started = time.monotonic()
    for step in range(MODEL_CALLS):
        user = lead+"\nCalls remaining: "+str(MODEL_CALLS-step)+"\n"+"\n".join(history[-3:])
        if feedback:
            user += "\nCurrent check: "+current
        messages = [{"role":"system","content":COMMON+(WITH if feedback else WITHOUT)},{"role":"user","content":user}]
        llm.reset()
        before = time.monotonic()
        result = llm.create_chat_completion(messages=messages, max_tokens=384, temperature=0, seed=MODEL_SEED,
                             grammar=LlamaGrammar.from_json_schema(json.dumps(schema), verbose=False))
        inference_seconds = time.monotonic()-before
        choice = result["choices"][0]
        raw = choice["message"]["content"] or ""
        try: action = json.loads(raw)
        except ValueError: action = None
        orig = file_sums(files)
        explicit = isinstance(action, dict) and action.get("action")=="test" and feedback
        if explicit: done, note = False, "Test requested."
        else: done, note = previous.apply_action(files, action)
        changed = orig != file_sums(files)
        check = None
        if feedback and (explicit or changed):
            check = run_test(seed,files,devsuite)
            current = feedback_text(check,case)
        calls.append(dict(messages=messages,reply=raw,finish=choice["finish_reason"],usage=result["usage"],
                          tool_result=note,changed=changed,check=check,inference_seconds=inference_seconds))
        if done: break
        history.append("Previous action: "+raw[:1400]+"\nTool result: "+note[:2300])
    return dict(case=case["id"],size=size,condition=condition,base=case["base"],model_sha256=MODELS[size][2],
                initial_dev=first_dev if feedback else None,base_hashes=file_sums(initial),final_hashes=file_sums(files),
                elapsed_seconds=time.monotonic()-started,calls=calls), files

def run(repo, case, size, model, out):
    from llama_cpp import Llama
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODELS[size][2]: raise ValueError("Model bytes differ from freeze")
    prefix = f"{case['id']}-{size}"
    out.mkdir(parents=True, exist_ok=True)
    base = {p:previous.gitfile(repo,case["base"],p) for p in case["files"]}
    ref = {p:previous.gitfile(repo,case["ref"],p) for p in case["files"]}
    with tempfile.TemporaryDirectory() as folder:
        tree = Path(folder)/"project"
        prepare(repo,case,tree)
        suites = {kind:suite_files(repo,case,kind) for kind in ("dev","hidden")}
        controls = {kind:{label:run_test(tree,files,suite) for label,files in [("base",base),("reference",ref)]}
                    for kind,suite in suites.items()}
        save(out/(prefix+"-controls.json"),controls)
        for kind,pair in controls.items():
            if pair["base"]["passed"] or not pair["reference"]["passed"] or not pair["base"]["tests"]:
                raise RuntimeError("Uncalibrated "+kind+" controls: "+json.dumps(pair))
        if not controls["dev"]["base"]["target_failure"]: raise RuntimeError("Development test failed for an unexpected reason")
        llm = Llama(model_path=str(model),n_threads=2,n_threads_batch=2,n_ctx=4096,n_batch=256,
                    seed=MODEL_SEED,verbose=False,chat_format="chatml")
        index = previous.CASES.index(case) + list(MODELS).index(size)
        order = CONDITIONS if index%2==0 else CONDITIONS[::-1]
        for cond in order:
            record, files = run_arm(llm,case,size,cond,base,tree,suites["dev"],controls["dev"]["base"])
            path = out/(prefix+"-"+cond+".json")
            save(path,record)
            record["acceptance"] = run_test(tree,files,suites["hidden"])
            record["final_dev"] = run_test(tree,files,suites["dev"])
            save(path,record)
            print(prefix,cond,"acceptance:",record["acceptance"]["passed"],"calls:",len(record["calls"]),flush=True)

def summarize(repo, out):
    groups = {}
    for size in MODELS:
        for cond in CONDITIONS:
            total = {"passed":0,"calls":0,"prompt_tokens":0,"completion_tokens":0,"inference_seconds":0,"editing_seconds":0,"tasks":{}}
            for case in previous.CASES:
                prefix=f"{case['id']}-{size}"
                record=json.loads((out/(prefix+"-"+cond+".json")).read_text())
                assert (record["condition"],record["size"],record["case"],record["base"],record["model_sha256"])==(cond,size,case["id"],case["base"],MODELS[size][2])
                files={p:previous.gitfile(repo,case["base"],p) for p in case["files"]}
                assert file_sums(files)==record["base_hashes"] and 1<=len(record["calls"])<=MODEL_CALLS
                controls=json.loads((out/(prefix+"-controls.json")).read_text())
                assert all(not c["base"]["passed"] and c["reference"]["passed"] for c in controls.values())
                assert record["initial_dev"]==(controls["dev"]["base"] if cond=="with" else None)
                for step,c in enumerate(record["calls"]):
                    try: action=json.loads(c["reply"])
                    except ValueError: action=None
                    explicit=isinstance(action,dict) and action.get("action")=="test" and cond=="with"
                    before=file_sums(files)
                    done,note=(False,"Test requested.") if explicit else previous.apply_action(files,action)
                    assert note==c["tool_result"] and (not done or step==len(record["calls"])-1)
                    assert (before!=file_sums(files))==c["changed"]
                    assert bool(c["check"])==(cond=="with" and (explicit or c["changed"]))
                    if c["check"]: assert c["check"]["state"]==file_sums(files)
                    total["calls"]+=1
                    for stat in ("prompt_tokens","completion_tokens"): total[stat]+=c["usage"][stat]
                    total["inference_seconds"]+=c["inference_seconds"]
                assert file_sums(files)==record["final_hashes"]==record["acceptance"]["state"]==record["final_dev"]["state"]
                passed=record["acceptance"]["passed"]
                total["passed"]+=passed
                total["editing_seconds"]+=record["elapsed_seconds"]
                total["tasks"][case["id"]]={"accepted":passed,"development":record["final_dev"]["passed"]}
            groups[size+"-"+cond]=total
    save(out/"summary.json",{"external_inference_usd":0,"groups":groups})
    print(json.dumps(groups,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["model","run","summarize"])
    parser.add_argument("--size",choices=MODELS)
    parser.add_argument("--case",choices=[c["id"] for c in previous.CASES])
    parser.add_argument("--repo",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--model",type=Path)
    args=parser.parse_args()
    if args.command=="model": print(*model_info(args.size),sep="\n")
    elif args.command=="summarize": summarize(args.repo,args.out)
    else: run(args.repo,next(c for c in previous.CASES if c["id"]==args.case),args.size,args.model,args.out)
