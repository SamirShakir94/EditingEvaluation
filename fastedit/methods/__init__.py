import os as _os

# Skip optional trainer and algorithm dependencies for isolated ROME runs.
if _os.getenv("FASTEDIT_ROME_ONLY") != "1":
    from .ft import *
    from .ike import *
    from .kn import *
    from .memit import *
    from .mend import *
    from .rome import *
    from .serac import *
    from .pmet import *
    from .melo import *
    from .grace import *
    from .malmen import *
    from .dinm import *
