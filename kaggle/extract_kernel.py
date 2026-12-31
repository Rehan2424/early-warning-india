# The Kaggle side of the LLM extraction: read auditor's reports, ask an open-weight model for the
# red flags in the annotation guide, and write one JSON line per report.
#
# Runs on Kaggle's free GPUs (two T4s). scripts/llm_extract.py pushes it with a CONFIG dict written
# above this line, and the reports and prompt come from a private Kaggle dataset. Nothing here is paid for.
#
# Everything runs from the __main__ block at the bottom. vLLM may start its GPU workers by spawning
# fresh Pythons that import this file again, and they must not redo the work when they do.
import glob
import json
import os
import subprocess
import sys
import time

T0 = time.time()
VENV = "/tmp/iew-venv"  # not /kaggle/working: that folder becomes the run's output


def say(*parts):
    print(f"[{time.time() - T0:7.0f}s]", *parts, flush=True)


def relaunch() -> int:
    """Build a Python 3.12 environment with vLLM in it and run this file again there.

    vLLM isn't in Kaggle's image. The version we want still has the older engine, which runs on T4s,
    but it only installs on Python 3.12 or older, and Kaggle's image moved to 3.13. uv brings its own
    Python when the machine has none.
    """
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    subprocess.run([sys.executable, "-m", "uv", "venv", "-q", "--python", "3.12", VENV], check=True)
    subprocess.run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", f"{VENV}/bin/python",
                    *CONFIG["vllm"].split()], check=True)  # noqa: F821  (vllm and the pins it needs)
    say("vllm installed in a Python 3.12 environment")
    here = os.path.abspath(__file__) if "__file__" in globals() else "/kaggle/src/script.py"
    return subprocess.run([f"{VENV}/bin/python", here], env=dict(os.environ, IEW_INNER="1", VLLM_USE_V1="0")).returncode


def main() -> None:
    os.environ["VLLM_USE_V1"] = "0"
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

    log = {"config": CONFIG}  # noqa: F821  (CONFIG is written in at push time)

    # the dataset's folder name has changed over Kaggle's versions, so find the files rather than guess
    root = os.path.dirname(glob.glob("/kaggle/input/**/reports.jsonl", recursive=True)[0])
    system = open(f"{root}/prompt.md", encoding="utf-8").read()
    schema = json.load(open(f"{root}/schema.json", encoding="utf-8"))
    reports = [json.loads(line) for line in open(f"{root}/reports.jsonl", encoding="utf-8")]
    if CONFIG["ids"]:  # noqa: F821
        wanted = set(CONFIG["ids"])  # noqa: F821
        reports = [r for r in reports if r["report_id"] in wanted]
    say(len(reports), "reports to read")

    # device_count doesn't start CUDA; asking for device names would, and then vLLM has to spawn its
    # workers instead of forking them, so the names are only read once the model is up
    tok = AutoTokenizer.from_pretrained(CONFIG["model"])  # noqa: F821
    # prefix caching is off: reusing the cached system prompt goes through a Triton kernel that won't
    # compile for the T4 ("Unsupported conversion from f16 to f16"), and re-reading ~1,700 prompt
    # tokens per report costs little next to the reports themselves
    # 85% of each GPU, not more: at 92% a batch of long reports in the full run needed 0.5 GB of
    # working memory that wasn't left (the dev batches never got that big)
    llm = LLM(model=CONFIG["model"], tensor_parallel_size=torch.cuda.device_count(), dtype="float16",  # noqa: F821
              max_model_len=CONFIG["max_model_len"], gpu_memory_utilization=CONFIG.get("gpu_memory", 0.85),  # noqa: F821
              enable_prefix_caching=False, seed=0,
              # in thinking mode the parser holds the JSON constraint back until the model has finished
              # thinking; without it, the constraint would force JSON from the first token
              **({"reasoning_parser": "qwen3"} if CONFIG.get("thinking") else {}))  # noqa: F821
    log["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    say("model loaded on", log["gpus"])

    # greedy decoding for plain answers; thinking mode uses the sampling Qwen recommends for it
    # (greedy can loop while thinking), with a fixed seed so a rerun gives the same answers
    sampling = (dict(temperature=0.6, top_p=0.95, top_k=20, seed=0) if CONFIG.get("thinking")  # noqa: F821
                else dict(temperature=0.0))
    params = SamplingParams(max_tokens=CONFIG["max_tokens"], **sampling,  # noqa: F821
                            guided_decoding=GuidedDecodingParams(json=schema) if CONFIG["guided"] else None)  # noqa: F821

    def prompt_for(r):
        user = (f"Report: {r['report_id']}\nFinancial year ended: {r['fy_end']}\n\n"
                f"Text of the auditor's report:\n<<<\n{r['text']}\n>>>\n\nReturn the JSON object now.")
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=bool(CONFIG.get("thinking")))  # noqa: F821

    # a prompt too long to leave room for the answer would stop its whole batch, so it is skipped and
    # written down as too long instead (at most a report or two: the longest is about 17,700 words)
    room = CONFIG["max_model_len"] - 2048  # noqa: F821
    prompts = {r["report_id"]: prompt_for(r) for r in reports}
    too_long = [r for r in reports if len(tok(prompts[r["report_id"]]).input_ids) > room]
    reports = [r for r in reports if r not in too_long]
    say(len(too_long), "reports too long to read:", [r["report_id"] for r in too_long])

    # in chunks, writing as we go, so a crash late in the run keeps what was done
    tokens_in = tokens_out = 0
    with open("/kaggle/working/outputs.jsonl", "w", encoding="utf-8") as out:
        for r in too_long:
            out.write(json.dumps({"report_id": r["report_id"], "raw": "", "finish": "too_long",
                                  "prompt_tokens": len(tok(prompts[r["report_id"]]).input_ids), "output_tokens": 0}) + "\n")
        for start in range(0, len(reports), CONFIG["chunk"]):  # noqa: F821
            chunk = reports[start:start + CONFIG["chunk"]]  # noqa: F821
            results = llm.generate([prompts[r["report_id"]] for r in chunk], params)
            for r, res in zip(chunk, results):
                gen = res.outputs[0]
                tokens_in += len(res.prompt_token_ids)
                tokens_out += len(gen.token_ids)
                out.write(json.dumps({"report_id": r["report_id"], "raw": gen.text, "finish": gen.finish_reason,
                                      "prompt_tokens": len(res.prompt_token_ids), "output_tokens": len(gen.token_ids)},
                                     ensure_ascii=False) + "\n")
            out.flush()
            say(f"{start + len(chunk)} of {len(reports)} done")

    log.update({"reports": len(reports), "too_long": [r["report_id"] for r in too_long], "tokens_in": tokens_in, "tokens_out": tokens_out,
                "seconds_total": round(time.time() - T0), "finished": True})
    json.dump(log, open("/kaggle/working/run_log.json", "w"), indent=1)
    say("finished", log)


if __name__ == "__main__":
    if not os.environ.get("IEW_INNER"):
        sys.exit(relaunch())
    main()
