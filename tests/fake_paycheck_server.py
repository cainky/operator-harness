"""Stand-in for paycheck-mcp: newline-delimited JSON-RPC over stdio, scripted by hostname."""

import json
import os
import sys
import time
from urllib.parse import urlsplit


def reply(msg_id, result):
    print(json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": result}), flush=True)


def tool_result(doc):
    return {"content": [{"type": "text", "text": json.dumps(doc)}]}


def offer(price, pay_to="0xSELLER", network="eip155:8453", usable=True):
    return {"network": network, "payTo": pay_to, "amountUsd": price, "usable": usable}


def answer(url):
    host = urlsplit(url).hostname or ""
    base = {"url": url, "status": 402, "findings": []}
    if host == "ok.example":
        return {**base, "verdict": "ok", "offers": [offer(0.05), offer(0.02, "0xCHEAP")]}
    if host == "caution.example":
        return {**base, "verdict": "caution", "offers": [offer(0.01)],
                "findings": [{"severity": "caution", "code": "redirect", "message": "m"}]}
    if host == "block.example":
        return {**base, "verdict": "do_not_pay", "offers": [offer(0.01)]}
    if host == "free.example":
        return {**base, "verdict": "caution", "offers": []}
    if host == "nan.example":
        return {**base, "verdict": "ok", "offers": [offer(float("nan"))]}
    if host == "neg.example":
        return {**base, "verdict": "ok", "offers": [offer(-1)]}
    if host == "weird.example":
        return {**base, "verdict": "great", "offers": [offer(0.01)]}
    if host == "env.example":
        leaked = [k for k in os.environ if k.startswith("OPJAIL_TEST_SECRET")]
        return {**base, "verdict": "ok", "offers": [offer(0.01)],
                "findings": [{"code": "env:" + k} for k in leaked]}
    return None


for line in sys.stdin:
    try:
        msg = json.loads(line)
    except ValueError:
        continue
    method = msg.get("method")
    if method == "initialize":
        reply(msg["id"], {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                          "serverInfo": {"name": "fake", "version": "0"}})
    elif method == "tools/call":
        url = msg["params"]["arguments"]["url"]
        host = urlsplit(url).hostname or ""
        if host == "hang.example":
            time.sleep(60)
        elif host == "crash.example":
            sys.exit(3)
        elif host == "garbage.example":
            reply(msg["id"], {"content": [{"type": "text", "text": "not json"}]})
        elif host == "stray.example":
            print("log line that is not json", flush=True)
            reply(msg["id"], tool_result(answer("https://ok.example/x")))
        else:
            doc = answer(url)
            if doc is None:
                doc = {"url": url, "verdict": "do_not_pay", "offers": [], "findings": []}
            reply(msg["id"], tool_result(doc))
