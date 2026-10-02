TOOLS = {}

# Tool schemas with required arguments
TOOL_SCHEMAS = {
    "open_app": {"required": ["app_name"]},
    "list_processes": {"required": []},
    "read_file": {"required": ["path"]},
    "web_search": {"required": ["query"]},
    "kill_process": {"required": ["process_name"]},
    "delete_file": {"required": ["path"]},
    "run_script": {"required": ["script_path"]},
}


def register_tool(name, risk="safe", required_args=None):
    def wrapper(fn):
        TOOLS[name] = {"fn": fn, "risk": risk}
        if required_args is not None:
            TOOL_SCHEMAS[name] = {"required": required_args}
        return fn
    return wrapper


def get_tool(name):
    return TOOLS.get(name)


def get_tool_schema(name):
    return TOOL_SCHEMAS.get(name, {"required": []})


def list_tools():
    return {name: info["risk"] for name, info in TOOLS.items()}
