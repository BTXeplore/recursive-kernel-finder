"""Synchronous MCP tools over stdin/stdout. No network listeners or model credentials required."""
import json
import sys

from .agent import invoke, SCHEMAS
from .catalog import MCP_TOOL_MANIFEST

VERSIONS = ("2025-11-25","2025-06-18","2025-03-26","2024-11-05")
LIMIT = 2*1024*1024


def unique(pairs):
    result = {}
    for k,v in pairs:
        if k in result:
            raise ValueError("duplicate field")
        result[k] = v
    return result


def invalid_number(_):
    raise ValueError("invalid JSON number")


def decode(data):
    return json.loads(data,object_pairs_hook=unique,parse_constant=invalid_number)


def error(key,code,message):
    return dict(jsonrpc="2.0",id=key,error=dict(code=code,message=message))


class Session:
    def __init__(self):
        self.version = None
        self.ready = False

    def handle(self, msg):
        if (not isinstance(msg,dict) or msg.get("jsonrpc")!="2.0" or
                not isinstance(msg.get("method"),str) or ("id" in msg and type(msg["id"]) not in (str,int))):
            return error(None,-32600,"Invalid request")
        method,params = msg["method"],msg.get("params",{})
        if "id" not in msg:
            if method=="notifications/initialized" and self.version:
                self.ready = True
            return None
        key = msg["id"]
        if not isinstance(params,dict):
            return error(key,-32602,"Expected an object")
        if method=="initialize":
            requested = params.get("protocolVersion")
            if self.version or not isinstance(requested,str):
                return error(key,-32602,"Invalid initialization")
            self.version = requested if requested in VERSIONS else VERSIONS[0]
            result = dict(protocolVersion=self.version,capabilities={"tools":{"listChanged":False}},
                          serverInfo=dict(name=MCP_TOOL_MANIFEST["server_name"],version=MCP_TOOL_MANIFEST["version"]),
                          instructions="Begin with rkf_guide to find entry points, examples and evidence limits. Static observations never select a runtime.")
        elif method=="ping":
            result = {}
        elif not self.ready:
            return error(key,-32002,"Initialize the session before calling tools")
        elif method=="tools/list":
            result = {"tools":MCP_TOOL_MANIFEST["tools"]}
        elif method=="tools/call":
            name = params.get("name")
            if not isinstance(name,str) or name not in SCHEMAS:
                return error(key,-32602,"Unknown tool")
            try:
                data = invoke(name,params.get("arguments",{}))
                result = dict(content=[dict(type="text",text=json.dumps(data,allow_nan=False))],isError=False)
                if self.version in VERSIONS[:2]:
                    result["structuredContent"] = data
            except ImportError:
                result = self.failure("This tool needs NumPy in the server interpreter")
            except (ValueError,TypeError,KeyError,IndexError,ArithmeticError,RecursionError,AttributeError) as exc:
                result = self.failure(f"Invalid request or evidence: {str(exc)[:280]}")
            except Exception:
                result = self.failure("Internal check failed. Verify the local installation and evidence.")
        else:
            return error(key,-32601,"Method not found")
        return dict(jsonrpc="2.0",id=key,result=result)

    @staticmethod
    def failure(text):
        return dict(content=[dict(type="text",text=text)],isError=True)


def serve():
    session = Session()
    reader = sys.stdin.buffer
    while line := reader.readline(LIMIT+1):
        if len(line)>LIMIT:
            while line and not line.endswith(b"\n"):
                line = reader.readline(LIMIT+1)
            response = error(None,-32600,"Frame exceeds 2 MiB")
        else:
            try:
                response = session.handle(decode(line.decode("utf-8")))
            except (ValueError,RecursionError):
                response = error(None,-32700,"Parse error")
        if response is not None:
            data = json.dumps(response,allow_nan=False,separators=(",",":")).encode()
            sys.stdout.buffer.write(data+b"\n")
            sys.stdout.buffer.flush()
    return 0
