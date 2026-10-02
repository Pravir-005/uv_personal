import subprocess
import os
from src.tools.registry import register_tool


@register_tool("open_app", risk="safe")
def open_app(app_name: str) -> str:
    """Launch an application on Hyprland."""
    try:
        # Use subprocess.Popen with start_new_session to detach from parent
        subprocess.Popen(
            [app_name],
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return f"Opened {app_name}"
    except FileNotFoundError:
        return f"Application not found: {app_name}"
    except Exception as e:
        return f"Failed to open {app_name}: {e}"


@register_tool("list_processes", risk="safe")
def list_processes() -> str:
    result = subprocess.run(
        ["ps", "aux", "--sort=-pcpu"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        return f"Failed to list processes: {result.stderr.strip()}"
    lines = result.stdout.strip().split("\n")
    # Header + top 15 processes
    header = lines[0]
    top = lines[1:16]
    return "\n".join([header] + top)
    

@register_tool("kill_process", risk="destructive")
def kill_process(process_name: str) -> str:
    """Kill all processes matching the given name."""
    result = subprocess.run(
        ["pkill", "-f", process_name],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        return f"No processes found matching: {process_name}"
    return f"Killed processes matching: {process_name}"


@register_tool("delete_file", risk="destructive")
def delete_file(path: str) -> str:
    """Delete a file permanently."""
    path = os.path.expanduser(path)
    path = os.path.realpath(path)

    # Safety checks
    if path in ["/", "/home", "/home/pravir", "/etc", "/bin", "/usr", "/var", "/root"]:
        return f"Access denied: cannot delete system directory {path}"

    if not os.path.exists(path):
        return f"File not found: {path}"

    if os.path.isdir(path):
        return f"Cannot delete directory: {path} (only files supported)"

    try:
        os.remove(path)
        return f"Deleted: {path}"
    except Exception as e:
        return f"Failed to delete {path}: {e}"


@register_tool("run_script", risk="destructive")
def run_script(script_path: str, args: str = "") -> str:
    """Execute a script file with optional arguments."""
    script_path = os.path.expanduser(script_path)
    script_path = os.path.realpath(script_path)

    # Safety checks
    if not os.path.exists(script_path):
        return f"Script not found: {script_path}"

    if not os.path.isfile(script_path):
        return f"Not a file: {script_path}"

    if not os.access(script_path, os.X_OK):
        return f"Script is not executable: {script_path}"

    try:
        cmd = [script_path] + args.split() if args else [script_path]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        output = result.stdout.strip()
        if result.stderr:
            output += "\n[stderr] " + result.stderr.strip()
        if result.returncode != 0:
            return f"Script exited with code {result.returncode}: {output}"
        return output or "Script completed successfully (no output)"
    except subprocess.TimeoutExpired:
        return "Script timed out after 30 seconds"
    except Exception as e:
        return f"Failed to run script: {e}"
