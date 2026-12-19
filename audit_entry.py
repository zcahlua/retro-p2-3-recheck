#!/usr/bin/env python3
"""No actions by default. Never import the local study or a server project from sys.path."""
from pathlib import Path
import sys

def main(args):
    root=Path(__file__).resolve().parent
    if Path.cwd()!=root or not sys.flags.isolated or not sys.dont_write_bytecode:
        raise SystemExit("Use the isolated launcher from the extracted audit directory")
    sys.path.insert(0,str(root))
    from audit.guard import MODES,session,encode
    from audit import policy
    if args==["--synthetic"] and sys.flags.no_site:
        import unittest
        policy.verify_package()
        sys.path.insert(0,str(root/"tests"))
        names=["test_"+m for m in policy.TESTS]
        cases=unittest.defaultTestLoader.loadTestsFromNames(names)
        result=unittest.TextTestRunner(verbosity=2).run(cases)
        if not result.wasSuccessful() or result.skipped or not result.testsRun:
            raise SystemExit("Synthetic checks failed or incomplete")
        if set(sys.modules) & {"torch","rdkit","numpy","p3","p2_analyze","retroexp","models","utils"}:
            raise SystemExit("Unexpected import in data-free suite")
        return
    if len(args)!=1 or args[0] not in MODES or sys.flags.no_site:
        raise SystemExit("Use bash run_audit.sh check|pilot|run|resume|verify")
    with session(args[0]):
        from audit.workflow import execute
        print("AUDIT_RESULT "+encode(execute(args[0])),flush=True)


if __name__=="__main__":
    main(sys.argv[1:])
