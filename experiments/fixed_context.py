"""Run the left-padding intervention with the control's cached edit prompts."""
import ast
import os
from pathlib import Path
import sys

from mistral_more import main
from fastedit.methods.pmet import pmet_main

if __name__ == "__main__":
    os.environ["PMET_CHECK"] = "left"
    log = Path(sys.argv[2] if len(sys.argv) > 2 else "diag-3135268.log")
    prefix = "Cached context templates "
    with log.open(encoding="utf8") as f:
        line = next(x for x in f if x.startswith(prefix))
    pmet_main.CONTEXT_TEMPLATES_CACHE = ast.literal_eval(line[len(prefix):])
    print(line.strip())
    main("PMET", Path(sys.argv[1]))
