TOOLS = {}


def register_tool(name, risk="safe"):
    def wrapper(fn):
        TOOLS[name] = {"fn": fn, "risk": risk}
        return fn
    return wrapper


def get_tool(name):
    return TOOLS.get(name)


def list_tools():
    return {name: info["risk"] for name, info in TOOLS.items()}
