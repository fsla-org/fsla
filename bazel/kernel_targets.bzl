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
        if name == base + "_breakdown":
            return
        prefix = base + "_sweep_"
        if name.startswith(prefix) and name[len(prefix):].isalnum():
            return
    if action == "oracle" and name.startswith("oracle_") and name[len("oracle_"):].isalnum():
        return
    fail("invalid kernel target %r for %s (expected %s, see docs/rules/kernels/checklist.md)" % (name, arm or action, base))

def timing_suites(name, arm, package, cells, climb_cells):
    """A climb is a separate, smaller session over the canonical subject's own cells."""
    check_kernel_target(name, "time", arm, package)
    suites = {name: cells}
    if climb_cells:
        if "_sweep_" in name or name.endswith("_breakdown"):
            fail("%s: only a canonical suite can declare climb_cells" % name)
        outside = [cell for cell in climb_cells if cell not in cells]
        if outside:
            fail("%s: climb cells outside its canonical suite: %s" % (name, outside))
        if len(climb_cells) >= len(cells):
            fail("%s: a climb must be smaller than its canonical suite" % name)
        suites[name + "_climb"] = climb_cells
    return suites
