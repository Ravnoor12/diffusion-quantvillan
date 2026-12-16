"""Make upstream checkpoint names agree with its resume implementation.

Only complete checkpoints are considered for automatic resume. Existing source
is preserved in a sibling .osc-original file. This does not change the loss.
"""
import ast
from pathlib import Path
import sys

path = Path(sys.argv[1]).resolve()
source = path.read_text(encoding="utf-8")
marker = "# OSC checkpoint compatibility patch v1"
if marker in source:
    print("Checkpoint patch already applied")
    sys.exit(0)

old_save = '''                            save_path = os.path.join(args.output_dir, f"checkpoint")
                            accelerator.save_state(save_path)'''
new_save = '''                            save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                            accelerator.save_state(save_path)
                            Path(save_path, "osc-complete").touch()'''
old_select = '''            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1]'''
new_select = '''            dirs = [d for d in dirs if d.startswith("checkpoint-")
                    and d.split("-")[-1].isdigit()
                    and Path(args.output_dir, d, "osc-complete").is_file()]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            if not dirs:
                raise ValueError("No complete numbered checkpoint available to resume")
            path = dirs[-1]'''
for old, new in [(old_save, new_save), (old_select, new_select)]:
    if source.count(old) != 1:
        raise RuntimeError("Unexpected source layout; no file was changed")
    source = source.replace(old, new, 1)
source = marker + "\n" + source
ast.parse(source)
backup = path.with_name(path.name + ".osc-original")
if backup.exists():
    raise RuntimeError("Backup already exists; inspect source before retrying")
backup.write_bytes(path.read_bytes())
with path.open("w", encoding="utf-8", newline="\n") as stream:
    stream.write(source)
print("Applied numbered-checkpoint and completed-checkpoint selection fixes")
