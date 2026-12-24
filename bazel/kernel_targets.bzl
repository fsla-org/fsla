"""Action-first names for the kernel-local targets. See docs/rules/kernels/checklist.md."""

def check_kernel_target(name, action, arm = "", package = ""):
    """Derive the variant from the measured subject, relative to the kernel's package."""
    base = action
    if arm:
        family = package.split("/")[-1]
        scope, _, subject = arm.partition("_")
        if scope not in ("kernel", "prepared") or (subject != family and not subject.startswith(family + "_")):
            fail("%s:%s cannot measure %s" % (package, name, arm))
        base += subject[len(family):]
        if scope == "prepared":
            if action != "time":
                fail("%s requires an isolated kernel" % action)
            base += "_prepared"

    if name == base:
        return
    if action == "time":
        if name in [base + "_" + suffix for suffix in ("climb", "sparse", "dense", "breakdown")]:
            return
        prefix = base + "_sweep_"
        if name.startswith(prefix) and name[len(prefix):].isalnum():
            return
    if action == "oracle" and name.startswith("oracle_") and name[len("oracle_"):].isalnum():
        return
    fail("invalid kernel target %r for %s (expected %s, see docs/rules/kernels/checklist.md)" % (name, arm or action, base))
