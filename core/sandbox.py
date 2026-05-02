import pandas as pd
import traceback
from typing import Any, Dict, Tuple
import ast


BLOCKED_MODULES = {
    "os", "sys", "subprocess", "shutil", "pathlib",
    "socket", "http", "urllib", "requests", "ftplib",
    "pickle", "shelve", "importlib",
}

BLOCKED_BUILTINS = {
    "__import__", "open", "exec", "eval", "compile",
    "breakpoint", "input", "memoryview",
}


def _is_safe_ast(code: str) -> Tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"Syntax error: {str(e)}"

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = ""
            if isinstance(node, ast.Import):
                module = node.names[0].name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.module:
                module = node.module.split(".")[0]
            if module in BLOCKED_MODULES:
                return False, f"Blocked module: '{module}'"

        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in BLOCKED_BUILTINS:
                    return False, f"Blocked function: '{node.func.id}'"

    return True, ""


def execute_code(code: str, df: pd.DataFrame) -> Tuple[bool, Any, str]:
    is_safe, reason = _is_safe_ast(code)
    if not is_safe:
        return False, None, f"Code blocked for safety: {reason}"

    safe_globals = {
        "__builtins__": {
            "print": print,
            "len": len,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
            "list": list,
            "dict": dict,
            "set": set,
            "tuple": tuple,
            "str": str,
            "int": int,
            "float": float,
            "bool": bool,
            "round": round,
            "abs": abs,
            "min": min,
            "max": max,
            "sum": sum,
            "sorted": sorted,
            "isinstance": isinstance,
            "type": type,
        },
        "pd": pd,
        "df": df.copy(),
    }

    local_vars = {}

    try:
        exec(code, safe_globals, local_vars)
    except Exception as e:
        return False, None, f"Execution error: {traceback.format_exc(limit=3)}"

    result = local_vars.get("result", None)
    if result is None and local_vars:
        result = list(local_vars.values())[-1]

    return True, result, ""


def format_result(result: Any) -> Dict:
    if result is None:
        return {"type": "error", "data": "No result was returned."}

    if isinstance(result, pd.DataFrame):
        return {"type": "dataframe", "data": result, "shape": result.shape}

    elif isinstance(result, pd.Series):
        return {"type": "dataframe", "data": result.reset_index(), "shape": result.shape}

    elif isinstance(result, (int, float, str, bool)):
        return {"type": "scalar", "data": result}

    elif isinstance(result, dict):
        try:
            df_result = pd.DataFrame([result])
            return {"type": "dataframe", "data": df_result, "shape": df_result.shape}
        except Exception:
            return {"type": "scalar", "data": str(result)}

    else:
        return {"type": "scalar", "data": str(result)}