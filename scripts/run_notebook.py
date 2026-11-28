"""Execute a Jupyter notebook in-process (no TCP ZMQ sockets required) and save rich outputs."""

from __future__ import annotations

import base64
import contextlib
import io
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
import pandas as pd


def execute_notebook(nb_path: Path) -> None:
    nb = nbf.read(nb_path, as_version=4)
    ns: dict = {"__name__": "__main__"}
    exec_count = 0

    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        exec_count += 1
        cell.execution_count = exec_count
        outputs: list = []

        def _display(*objs):
            for obj in objs:
                data: dict[str, str] = {"text/plain": repr(obj)}
                if isinstance(obj, pd.DataFrame):
                    data["text/plain"] = obj.to_string()
                    data["text/html"] = obj.to_html(border=0)
                elif hasattr(obj, "_repr_html_"):
                    html = obj._repr_html_()
                    if html:
                        data["text/html"] = html
                outputs.append(nbf.v4.new_output("display_data", data=data))

        def _show(*args, **kwargs):
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                outputs.append(
                    nbf.v4.new_output(
                        "display_data",
                        data={"image/png": b64, "text/plain": "<Figure>"},
                    )
                )
            plt.close("all")

        ns["display"] = _display
        orig_show = plt.show
        plt.show = _show

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                exec(compile(cell.source, f"{nb_path.name}#cell-{idx}", "exec"), ns)
            # Capture any open matplotlib figures even if plt.show wasn't called
            if plt.get_fignums():
                _show()
        except Exception as exc:
            tb = traceback.format_exc()
            outputs.append(
                nbf.v4.new_output(
                    "error",
                    ename=type(exc).__name__,
                    evalue=str(exc),
                    traceback=tb.splitlines(),
                )
            )
            if stdout_buf.getvalue():
                outputs.insert(0, nbf.v4.new_output("stream", name="stdout", text=stdout_buf.getvalue()))
            cell.outputs = outputs
            nbf.write(nb, nb_path)
            plt.show = orig_show
            raise
        finally:
            plt.show = orig_show

        out_text = stdout_buf.getvalue()
        if out_text:
            outputs.insert(0, nbf.v4.new_output("stream", name="stdout", text=out_text))
        cell.outputs = outputs
        print(f"[{nb_path.name}] Executed cell {exec_count} ({len(outputs)} outputs)", flush=True)

    nbf.write(nb, nb_path)
    print(f"[{nb_path.name}] Saved executed notebook successfully.", flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        execute_notebook(Path(arg))
