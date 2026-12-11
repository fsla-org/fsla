# The build graph

The build graph is Bazel, run through bazelisk and the graph's front door. Its workspace is `MODULE.bazel` (the rule
sets and the hermetic CUDA toolkit), `.bazelrc` (the graph's settings), `.bazelversion` and `.bazeliskrc` (Bazel's
release and its digest), `bazel/` (the graph's machinery: its rules, the environment, the platform and the scripts its
actions run) and `bazel/bazel` (the front door); each `BUILD.bazel` sits beside what it describes. The graph builds the
extension (`//:library`, [below](#compile)), checks it with tests of its own ([below](#gates)) and runs the tree's checks ([below](#checks)).
The gate is the whole graph less what needs a device (`bazel test --config=gate //...`, CI's on each push to master), and the
test tiers are the graph's targets too (each test tagged with its tier, [below](#checks)), and so are the two wheels (`bazel run //:wheels`,
[`docs/guides/building.md#wheels`](building.md#wheels)); the census reads the graph's compiles and compiles nothing
([below](#census)). Nothing builds outside the graph: `pip install .` refuses (`tools/no_source_build.py`). CI runs the gate, `bazel test --config=gate //...` (the whole graph less what needs a device, built for sm_90a), through the graph, on each push to master (`.github/workflows/gate.yml`, fsla-devtools' reusable gate, on a fresh runner as its `.github/actions/graph` sets one up). A timing session is a device
action (`bazel build --gpu_work //measure:session_entmax`, [`measurement.md`](measurement.md#sessions)): the graph builds every
entry's bundle and the session's manifest, and its worker holds what the session's needs name -- the card to itself,
the quiet lock, a clock where one is declared -- for the program it runs, which takes no lock. An instrument's record is a build target (`bazel build --gpu_work //measure:store_oracle_tier`,
[`measurement.md`](measurement.md#instruments)): an instrument on the device is a device action, routed by its needs,
and so is a diff over a side on the device ([`measurement.md#the-diffs`](measurement.md#the-diffs)); its store step
is the one action that writes into the store, in this machine's sandbox, the store's `records/` mounted there (the
results mount) the one host directory it writes.

- <a id="stamp"></a>THE BUILD IS STAMPED: the front door names fsla-devtools' status script as the workspace status command, which
  writes the commit, the branch, the checkout's directory name and the sha256 of the uncommitted tracked diff (`git diff
  HEAD`, none when clean) as stable status keys. A timing entry's bundle manifest is the one action that reads them, so
  a new stamp rebuilds only the manifests; a git that fails fails the build, so no bundle names code it cannot name.

## <a id="environment"></a>The environment's layers

| layer | made by | stored |
|---|---|---|
| the host's NVIDIA driver and GPU | the host | -- |
| the machine (the base OS libraries a binary loads at run time, `/bin/bash` and the coreutils Bazel's actions run in, git, the `python3` the front door starts on) | the host | -- |
| bazelisk, Bazel's launcher | fsla-devtools' `pins/bazelisk_pin.json`, installed by `python3 bazel/bazel --bootstrap` (fsla-devtools' `fsla_devtools.pinned`) under `machine.tools_dir` by its pin (never a machine key), which links `bazel` on PATH to it (`front_door.bazel`; `check` has the row) | `machine.tools_dir` |
| Bazel | `.bazelversion`, verified against `.bazeliskrc`'s digest | bazelisk's cache |
| the Python environment | `requirements.lock`'s wheels, one repository each (rules_python's `pip.parse`, `@fsla_pypi`, the FSLA workspaces' shared hub name -- fsla-devtools' `SHARED_HUB`, so a wheel the bench's and fsla-devtools' locks also hold is one extracted repository on the machine: Bazel's downloader against the lock's hashes, torch and its CUDA wheels from the toolkit pin's index), the pinned CPython (rules_python's 3.11) and fsla-devtools' source, composed in the graph by fsla-devtools' `py_environment` (`MODULE.bazel`'s `environment.python` tag, `@fsla_env//:venv`): runfiles, one link a file in a tree of real directories; uv (fsla-devtools' `pins/uv_pin.json`, `@uv`) compiles the lock (`//:lock_update`) and writes `//:dev_env`'s venv | the shared repository cache, the wheels once; the composed tree is each output base's links into it; `@fsla_env//:flags.bzl`'s `VENV` is the environment BY LABEL: a test or a run takes its runfiles, an action runs its launcher as a tool (its runfiles staged beside it, in a sandbox or on an executor), its key (the lock's digest, the wheel repositories, fsla-devtools' files) an input of every record made on it |
| the linker | mold at fsla-devtools' `pins/mold_pin.json`'s release (`@mold`) | the shared repository cache |
| the lints' analyzer | clang-tidy at fsla-devtools' `pins/clang_tidy_pin.json`'s wheel, by the wheel's digest (`@clang_tidy`) | the shared repository cache |
| the profiler | Nsight Compute at fsla-devtools' `pins/nsight_compute_pin.json`'s archive, by its digest, declared by warpline (its `@nsight_compute`, resolved from warpline's repository), which every profiled session (a kernel's `:inspect`) runs by default; fsla declares none | the shared repository cache |
| the pinned toolkit, the one CUDA toolkit (the graph's compile takes nvcc, its headers and the runtime from it) | fsla-devtools' `pins/cuda_toolkit_pin.json`: NVIDIA's redistributable manifest by its digest, every component it names unpacked into one tree, `@cuda_tools` -- what the compile reads and every tool too, through `FSLA_CUDA_HOME` (`tests/integration/test_cuda_toolkit_pin.py` holds the manifest and the declared toolchain to the pin): the disassemblers a kernel's `:check` reads with (cuobjdump, nvdisasm), compute-sanitizer (the sanitizer lane's) and the whole toolkit the test tiers hand their tests (`FSLA_CUDA_HOME`); beside it cuRAND's headers, the graph's alone (clang's CUDA front end includes one) | the shared repository cache |
| the host C++ toolchain, the one C++ toolchain (every rules_cc action's, and nvcc's host compiler, `-ccbin`) | PyTorch's own: the gcc-toolset of its CUDA 13 manylinux_2_28 builder (GCC 13.3.1 and binutils 2.40) on that builder's AlmaLinux 8 sysroot (glibc 2.28, the floor torch's wheels are built to; the toolset's libstdc++ links the system's GCC 8 `libstdc++.so.6` and the newer symbols statically), fsla-devtools' `host_toolchain` tag over `pins/host_toolchain_pin.json`'s RPMs by digest (`MODULE.bazel`), registered as the C++ toolchain; rules_cc never detects the machine's compiler (`.bazelrc`'s `BAZEL_DO_NOT_DETECT_CPP_TOOLCHAIN=1`); its files key every compile whole; `//tests:host_toolchain` (fsla-devtools' `host_toolchain_test`) holds the version and sysroot a probe it compiled names to the pin's, and `//tests:host_abi` holds every symbol version `_C.abi3.so` needs to its floor (torch's `manylinux_2_28`: glibc 2.28, `GLIBCXX_3.4.25`) | the shared repository cache |
| the devices' identity | each device's name, UUID, driver and compute capability from the dev config's `machine.devices` (never detected; `bazel --machine check` holds the config to nvidia-smi, [`setup.md`](setup.md#the-devices); a machine that names no device refuses), an input of no target: a device tier, an instrument on the device and a timing session are keyed on their execution platform, this machine's (`local`) carrying the devices as its `gpu_devices` | the output base | the output base |

## <a id="front-door"></a>The front door

bazelisk runs `bazel/bazel` (`bazel/front_door.py`; the wrapper directory `.bazeliskrc` names, in place of
bazelisk's default `tools/`) in place of the Bazel it downloaded, so every Bazel command
in a checkout -- typed, or run by a tool -- goes through it. It runs under the machine's `python3` before any venv
exists: fsla-devtools' stub (every FSLA repository's `bazel/bazel` is fsla-devtools' own, byte for byte, which `//:checks.stub`,
fsla-devtools' `stub_test`, holds this copy to), a stub of the standard library that runs fsla-devtools' front door (`fsla_devtools.graph.front_door`, every FSLA repository's) from
THE COMMIT `MODULE.bazel` PINS (its `git_override` of `fsla_devtools`, checked out once under the build cache's
`devtools/<commit>`), so this checkout runs the devtools its lock was written against -- the dev config's
`workspace.devtools` the explicit override, for developing fsla-devtools -- and, run by `python3` before `bazel`
exists, its bootstrap (`python3 bazel/bazel --bootstrap`).

- THE IN-KERNEL STAMP, THE CHECKER AND THE HARDWARE FACTS ARE WARPLINE'S MODULE: `MODULE.bazel` pins it at a public commit
  (`git_override`, the one pin of warpline). Each kernel's `:check` runs its checker (`warpline.checker`) for every hazard one of
  its rules computes, and what else reads compiled code is warpline's too (its census of the static manifests, a kernel's `code`
  for the same-code check, `warpline_listing` for the library's line listing and SASS, `//:listing`): no tool of this tree reads
  it. The stamp's headers
  (`@warpline//:stamp`) are a stamped arm's compile dependencies, compile-time only: an unstamped arm, and so the distributed
  library, carries nothing of warpline. The front door
  overrides only fsla-devtools' pin with a local checkout; warpline is always the pinned commit.
- THE SHARED MACHINERY IS FSLA-DEVTOOLS' MODULE: its environment extension and generic rules (`tree_test`,
  `checkout_test`, `tool_test`, `tool_run`, `tree_part`, `pytest_tier`, `device_lane`, from its one public file
  `@fsla_devtools//bazel:defs.bzl`; `bazel/private/wrappers.bzl` hands each fsla's environment). fsla's own Starlark
  keeps the module's standard layout, held by the gate's `//:checks.starlark_layout`: `bazel/defs.bzl` only re-exports, each
  rule family a file of `bazel/private/` (`headers`, `extension`, `wheels`, `committed`, `dev`, `lints`,
  `contract`, `wrappers`, and `common` for what they share); the CUDA rule, the arm families, the floor and a kernel's measurements
  are `bazel/cuda.bzl`, `arms.bzl`, `floor.bzl` and `measurements.bzl`. `MODULE.bazel` pins the module at a public commit (`git_override`), the one pin of
  fsla-devtools; the front door overrides that pin with the checkout it found, in an rc file of this workspace's own
  (`--override_module`), so a change made there is the one the graph runs. A machine with no checkout fetches one at
  the pin (the stub, `bazel/front_door.py`; CI's runner too), so every graph runs on an override and `MODULE.bazel.lock` is
  the overridden resolution's (Bazel records one extension digest differently under the bare pin).

- THE MACHINE'S SETTINGS come from the dev config: the shared disk and repository caches under `machine.build_cache`
  (`bazel/disk`, `bazel/repository`), in an rc file it regenerates on every run and hands Bazel after the workspace's
  (`--bazelrc`). Nothing in the checkout names a machine.
- EVERY BUILD RUNS WITHIN THE BUILD'S LIMIT (fsla-devtools' `build_limit`, [`setup.md`](setup.md#the-build-limit)):
  each server is told the machine's budget (`--local_resources` cpu, memory and the GPU's shared slots), every compile
  declares its size (`bazel/cuda.bzl`, [`docs/guides/building.md#compile-ledger`](building.md#compile-ledger)) and a device test the GPU
  (`resources:gpu:1`); under `machine.build_limit` "machine" every server runs in the systemd slice `fsla-build.slice`,
  started there by the front door, and under "server" a command is refused while another server builds.
- NO ACTION TAKES A LOCK, AND THE FRONT DOOR TAKES NONE: every action's worker takes, on its own machine, every lock
  its declared needs name (fsla-devtools' README.md#the-one-worker) -- the quiet lock shared by every action and
  exclusive under `host_quiet`, a card's GPU lock, the clock lock under `gpu_clock_lock` -- so nothing locks a machine
  an action does not run on.
- IT HOLDS THE MACHINE'S DISK (`fsla_devtools.disk`, fsla-devtools' README, "The machine's disk"): a `build`, `test`
  or `run` is refused before Bazel starts while the root or, under WSL, the Windows drive WSL's virtual disk lives on
  has less free than `front_door.free_floor_gb` (30 GiB) -- the refusal names each filesystem, its free space, the floor and
  what removing the clean, merged worktrees would free; the override says why, `DISK_FLOOR_OVERRIDE="<why>"`. Every
  command first deletes the repository cache's downloads unused for `front_door.downloads_max_age_days` (30), at most once a
  day: each is pinned by its sha256 and refetched when a fetch needs it. `bazel --worktree add|remove|list` is the
  worktree tool: the machine's cap on live worktrees and a removal that expunges the output base first.
- Run directly, without bazelisk, it refuses; so does `bazel coverage`, whose instrumented build would differ from the
  budgeted one and run outside the budget (the graph has no coverage target).

## <a id="compile"></a>The extension's compile

`//:library` is `fsla_cu13/_C.abi3.so` and its build record `fsla_cu13/_build_config.py`; `bazel run //:library` leaves
both where the build wrote them (`.bazel/bin/fsla_cu13/`: a build output is never written into the source tree, and the
checkout's venv imports it from there, `docs/guides/building.md#wheels`), and copies the build's generated headers into `build/generated`. `common/hardware.cuh` is one of the graph's generated headers and is checked in nowhere:
the rule `//csrc/fsla:hardware_header` writes it from the registry's device parts (`hardware/emit.py --arch-header`) into
the include path every unit reads (`//csrc/fsla:headers`), whatever the build's parameters
([`docs/specs/platform/hardware-facts.md`](../specs/platform/hardware-facts.md)).

- THE BUILD'S PARAMETERS are the root package's settings: `--//:archs` (default the committed `bazel/flags.bzl`'s
  `BUILT_ARCHS`, the registry's built architectures: those a device part of `hardware/parts/device` states,
  [`docs/specs/kernels/families.md`](../specs/kernels/families.md)), and `--//:contract` (default `full`: the contract the build compiles against, or a declared narrowed contract of
  `hardware/kernels/<kernel>/descriptors/dev/`, [`docs/guides/building.md#narrowed`](building.md#narrowed)). Any value but a default makes an iteration build, which its record says; the gate
  (`full_contract`) refuses a non-default `--//:contract`.
- A CUDA UNIT'S OBJECTS ARE BOTH FORMS: nvcc's object is position-independent, and `cuda_unit` names it as the unit's
  PIC and non-PIC object alike, so a binary links it in every compilation mode -- under `-c opt`, the exec
  configuration's mode a binary built for a tool is in, Bazel links a binary's non-PIC objects.
- THE FLAGS ARE `tools/build_flags.py`'S: the committed `bazel/flags.bzl` holds them (`bazel/flags.py`, which the
  graph's `//:flags_generated` runs on the environment's interpreter; `//:flags` fails when the file differs, `bazel run
  //:flags_update` writes it) -- the nvcc codegen flags and torch's extension defines, the host C++ flags, the built
  architectures and the lock's torch -- so a review reads them, no repository rule imports torch, and the graph states
  none of its own. The compile adds no flag of its own that changes the code (no extended lambdas, compilation-mode
  flags or host toolchain flags): nvcc's command line is the build flags, the `-gencode` targets, `--threads` (their
  count), `-x cu`, `-ccbin` (the pinned C++ toolchain's driver), the include roots, and the three that make the object a
  function of the unit's inputs alone ([below](#compile): the source's execution-root path for cudafe++, the object's
  path as the module id's seed, the intermediates named after the object).
- EACH UNIT IS ONE ACTION OF THE GRAPH'S OWN RULE (`bazel/cuda.bzl`'s `cuda_unit`, which runs
  `bazel/cuda_compile.py`): nvcc is the pinned toolkit's (`@cuda_tools`, the one CUDA toolkit: no second declaration), its command line written by the rule, one
  position-independent object a unit, always linked. nvcc writes a dependency file (`-MD -MF`), and every declared
  header the unit did not read becomes the action's `unused_inputs_list`, so the unit's cache key holds what it read:
  a header edit recompiles the units that include it and no other. The file
  lists what every pass read, the host's and each architecture's device pass (nvcc 13.5.37: a header included only
  under `__CUDA_ARCH__ == 900` is listed when sm_90a compiles). Only this repository's declared headers are
  prunable: the toolkit, torch's and Python's headers (every `external/` header, a pin moves them all at once: listing them made each unit's list 1.7 MB, now 54 kB) and the pinned C++ toolchain (rule 4) key every compile whole. The action keeps nvcc's
  diagnostics, ptxas's `-v` report among them but its `Compile time =` lines (milliseconds that differ run to run), as
  `<unit>.ptxas.txt` (the `ptxas_reports` output group); a compile that succeeds prints nothing -- the report is read against the notice ledger by the unit's checks, which refuse a notice with no row -- and one that fails shows nvcc's whole stderr. The
  compile's `PWD` is `/proc/self/cwd`, so nvcc's line table names one directory in every sandbox and executor; cudafe++
  is handed the source's execution-root path (`-Xcudafe --orig_src_path_name=`) in place of the resolved absolute one
  nvcc passes, which it hashes into every internal-linkage name (`_INTERNAL_<hash>_`, `_GLOBAL__N__<hash>_`, host stub
  and device code alike); the module id's second part, which cudafe++ derives from the source file's identity (its path
  and modification time: a generated source's differ every build), comes from `-frandom-seed=<the object's path>`, one
  seed a unit; and nvcc's intermediates are named after the object (`--objdir-as-tempdir`), never by its
  process id (`tmpxft_<pid>_`), which the host compile records as the object's file symbol. The same source makes the
  same objects and listings in every checkout, output base and executor.
- ONE ARCHITECTURE SPEC A CARD: the library's transition writes `//bazel:cuda_archs` as
  `compute_90a:sm_90a`, one spec an architecture; a comma list is one spec, which compiles every card from the
  lowest virtual architecture. A unit built on its own, outside the library (`bazel build //...`, the gate),
  has no transition's value and compiles for the build's architectures (`//:archs`) instead.
- THE INCLUDE ORDER IS SETUP.PY'S: the repository's headers, then CUTLASS's, then the generated headers (and the stamp,
  for the one unit that reads it), then torch's, Python's and the toolkit's, so a repository header wins any name
  collision (`bazel/defs.bzl`'s `include_root`).
- THE GENERATED HEADERS are actions over their generators: the arm families' selection headers and Python tables
  (`bazel/arms.bzl`, [below](#arms)), the carried builds (`fsla_headers`, `bazel/headers.py`, from the settings) and the
  device stamp (`tools/csrc_stamp.py` over the files the units compile from, `//csrc/fsla:stamped_sources`, handed as a list). Only `build_stamp.cu`'s unit reads the stamp
  and depends on it (`stamp_unit`): a digest of every source, as any unit's input it would recompile every unit on
  any edit.
- THE UNIT LIST: every `.cu` under `csrc/fsla/src` is a hand unit, each directory's own target (`//csrc/fsla/src/common:units`; a built
  family's dispatch unit its directory's `:units`), the runtime's among them (`csrc/fsla/units.bzl`'s `RUNTIME_UNITS`, `//csrc/fsla/src/common:runtime` and `//csrc/fsla/src/common/plan:runtime`, held to
  `tools/kernels.py`'s `runtime_units` by `tests/integration/test_units_list.py`, as `HAND_UNITS`, which names each unit's SASS target, is held to the sources); a family's arm
  units are the next section's.
- <a id="arms"></a>A KERNEL'S ARMS are compiled by the graph, an action an arm: `csrc/fsla/src/<kernel>/arms.bzl` holds the arm
  key (`<FAMILY>_KEY`), the kernel's name and its declarations, and no arm. THE ARMS COME FROM THE DESCRIPTORS THROUGH THE MATCHER: for a family of
  `CONTRACT_FAMILIES` (`bazel/arms.bzl`: decode, carry_plan, carry, intra, readout and produce, each with the kernel registries it reads,
  decode's, the prefill's, or the producer's forward and backward profiles') `arms_gen` (`//csrc/fsla:<family>_arm_plan`) evaluates the family's matcher -- its launch function's arm half, `decode_launch.h`'s,
  `prefill_arms.h`'s or `produce_arms.h`'s -- over those kernels' active descriptors (`hardware/kernels/<kernel>/descriptors`) and fails the build on a descriptor
  no arm covers ([`docs/specs/interface/descriptors.md`](../specs/interface/descriptors.md)). EVERY FAMILY READS THE ROWS FILE ITS PLAN WRITES
  (`arms_file`, `//csrc/fsla:<family>_arm_plan`'s `<family>_arm_rows.json`): no arm is written in the tree. A built family's units are
  compiled from that file BY DYNAMIC ACTIONS (`bazel/cuda.bzl`'s `cuda_arm_units`): one action writes a directory of arm sources, a
  file an arm (`bazel/arm_sources.py`), and the graph then declares one compile and one SASS listing a file of it
  (`ctx.actions.map_directory`), so how many arms there are is read from the matcher's output when the build runs, each arm its own
  cached, remotely run action. An arm family's units are therefore DIRECTORIES (its sources, objects, ptxas reports, SASS listings:
  `CudaUnitInfo.directories`), and whatever reads a unit reads a directory's files: the library's checks, warpline's manifests
  (`binary_directories`) and the unit lints (`CudaArmUnitsInfo`, [below](#checks)). A tool that reads a target's planned actions
  finds no arm compile among them: it is given the directory. A key's field that is a type in the kernel's name is an integer code, and `arm_family`'s `spellings` (`{field: [the type's name for value 0, for value 1, ...]}`) says which type each code spells in the pattern a kernel's `:check` holds its units to. <a id="not-built"></a>A FAMILY WHOSE KERNEL IS
  NOT BUILT is `arm_family`'d with `built = False`: its rows and its table stand, its
  selection header names no arm, and it has no unit, no kernel pattern and no declaration; its directory holds its `arms.bzl`
  alone (`csrc/fsla/src.bzl`'s `HEADER_DIRS` does not name it), and its op refuses by name (`fsla.ops._ext.not_built`).
  `bazel/arms.bzl`'s `arm_family` reads
  that one list and makes the family's pieces (the selection header, table and declarations written by `bazel/arm_emit.py` over the rows file): one target a built architecture (`<family>_arms_sm_<arch>`) holding a unit per arm (`<family>_arm_<i>`, from
  a generated source that defines the arm under its own selection guard) when the family is built; the selection
  header of the build (`<family>_selection.inc`: every row of the list, which is the arms the build's contract reaches); and the Python table (`<family>_arms.py`: the key and the rows) that the record, the arm gate and
  `bazel run //:library`'s copy into `build/generated` give the measurement. `<family>_arm_set` hands the link only the
  units the build's architectures name, so an unwanted architecture is never compiled (the arms are the contract's). A malformed
  declaration is refused at analysis, naming the field: a row of the wrong width, a value outside its domain, a duplicate,
  or rows out of canonical order (an arm's index is what the header and the unit names say, so it is the
  declaration's, not where a row was typed). `tests/BUILD.bazel`'s `fixture` family exercises the macro on three rows,
  `bazel/tests/test_arm_family.py` reading what it made. `ARM_FAMILIES` is the one list of shipped families (the planning launch's alone: no other kernel is built): the build's
  parameters, record and gates are made for each name in it, so a family joins by being named there and declared beside its
  kernel with `built` left true.
- <a id="two-libraries"></a>TWO LIBRARIES, ONE BUILD OF EVERY ARM. `//:library` is THE TREE'S OWN: its contract holds every
  descriptor, the INTERNAL ones among them (`hardware/kernels/<kernel>/descriptors/internal/`: the calls the tree builds for its own
  measurements, [`contract.md`](../specs/platform/contract.md)), so it links every arm, a kernel's stamped arm among them
  ([`stamps.md`](../specs/measurement/stamps.md)); the tests, the lints and the measurements use it. `//:library_distributed` is
  THE DISTRIBUTED LIBRARY, what the wheels package: `//:library` under `--//:distributed` (`bazel/private/contract.bzl`'s
  `distributed_library`), whose contract is the built descriptors alone. Nothing is compiled twice that need not be. The library
  names its units on two lists: `deps`, the units that read neither the contract (`plan/<kernel>/contract.h`) nor a selection
  header, taken through a transition that resets the flag (`bazel/private/common.bzl`'s `tree_transition`), so both libraries
  link the one action's object; and `scoped_deps`, the units that read one -- a family's dispatch unit, the planner's environment
  unit (`csrc/fsla/units.bzl`'s `SCOPED_UNITS`) -- with each family's arm set, made once a scope, and the
  stamped arms' operators (`//csrc/fsla:trace_registration`), which the tree's own library alone links. An arm is compiled once,
  from every descriptor's rows; under the flag `<family>_arm_set` hands the link THE PART of each directory its own rows name
  (`bazel/cuda.bzl`'s `arm_subset`, `bazel/arm_subset.py`: the files of those arms, under the names the tree's library gave
  them). An arm reaches its dispatch unit by its template arguments, never by its index, so the distributed selection header
  numbers its own rows. `tests/integration/test_scoped_units.py` derives the scoped units from the sources and holds the two lists to
  them: a unit on the wrong list is a distributed library that carries the tree's contract or names an arm it does not link.
  Each library has its own checks (`library_checks`), and its build record says which it is (`distributed`); a kernel's compiled
  code is checked once, its arms as the tree's own library links them (`kernel_checks`), the distributed library linking a part of the same objects.
- `--threads` IS THE UNIT'S ARCHITECTURE COUNT (`bazel/cuda.bzl`): nvcc runs one cicc a `-gencode` target, so more buys
  nothing; it is the build's and never the machine's, so no compile is keyed by a machine. The machine's
  `host.nvcc_threads` is read only for an older commit a bundle builds by its own pins; a compile's CPUs are its
  architectures (its declared size, [above](#front-door)).
- THE LINK is the pinned mold's, of every unit's objects (each target `alwayslink`, so every object is linked)
  and, by path, torch's `libc10.so` and `libtorch_cpu.so`, the CUDA runtime and the driver's stub: each NEEDED by its
  soname, no search path written (no unit carries a dynamic library; the units' CUDA runtime is its headers,
  `//bazel:cuda_headers`, the pinned toolkit's `include/` and `include/cccl`).
- <a id="declarations"></a>DECLARATIONS BESIDE THE KERNELS: a kernel states what its SASS and the toolkit's notices may keep as the
  arguments of its `kernel_checks` (`bazel/checks.bzl`, in the kernel's BUILD.bazel): `allow(rule, count, why, where = ...)` over its
  arms (`<FAMILY>_KERNEL` in its `arms.bzl`, the arm's demangled name with `@field@` for its template arguments: `arm_family`
  generates each arm's exact pattern for each built arm and architecture) or `allow(..., kernel = ...)` over a hand unit's kernel,
  and `bound(...)` on a figure. The kernel's check writes them, with each arm and each kernel its sources define as a presence,
  fsla's notes and strict on, as its declarations file (`bazel/kernel_declarations.py`, `check.txt.declarations.json`), which its
  comparison reads with its units' ptxas reports and the checker's notice ledger: [`docs/guides/ptxas-signatures.md`](ptxas-signatures.md).
- THE LIBRARY'S SASS AS TEXT: `bazel build //:listing --output_groups=+sass` (warpline's `warpline_listing`: `listing.sass`, and the
  line listing `listing.lines`).

## <a id="gates"></a>The checks

NONE OF THE CHECKS IS AN ACTION OF THE LIBRARY'S BUILD (Blake, 2026-12-07): `//:library`, the distributed library and each measurement
switch's build whenever their code compiles, so a kernel's `:time` and `:inspect` run while a check is red; what a red check stops is
a stored time (`:time.store` requires the kernel's own `check.passed`, below). Each check is an ordinary test, a refusal a test's
failure, and `bazel test --config=gate //...`, which the merge queue runs, holds every one: nothing lands on a red check. The census
is not among them: it is a report, on demand ([below](#census)).

- A KERNEL'S CHECKS ARE DECLARED NEXT TO IT (Blake, 2026-12-08: "a kernel checks macro that you declare next to the rest of the
  kernel that expands to all the checks needed ... and also prints our result summaries"): `kernel_checks` in the kernel's
  BUILD.bazel (`bazel/checks.bzl`), so `bazel test //csrc/fsla/src/<kernel>/...` runs them, and a filter selects them by tag
  (`--test_tag_filters=check`, `lint`). It makes:
  - `:check` (tag `check`): WARPLINE'S COMPARISON (`docs/guides/ptxas-signatures.md`) of THE KERNEL'S OWN UNITS -- its arm
    family's arm units as the library links them (an arm family's directory a manifest a file) and its package's hand units --
    once a built architecture, against the declarations its arguments generate ([above](#declarations)): every arm present
    once (the units carry exactly the declared arms), every kernel its sources define present, the allowances and the bounds.
    The manifests are `bazel/private/checks.bzl`'s `kernel_check` (`warpline_check_actions`), read a unit at a time with the
    graph's `cuobjdump`, `nvdisasm` and `cu++filt` (`@cuda_tools`, the pinned toolkit), each unit's object an action of its own,
    an edit to one unit re-reading that unit alone. THE CLOCK RULE is one of the checker's (`clock_read`,
    [`measurement/stamps.md`](../specs/measurement/stamps.md)): an unstamped arm reads no clock (none but the instrument's,
    allowed beside it), and a kernel's checks allow its stamps' reads on its arms at a stamp level (`where = {"stamp": [...]}`),
    which the comparison, strict, requires in the stamped arm. There is no list of stamped kernels.
  - `:check.txt`: THE SUMMARY, a line an arm -- its registers, its stack bytes, each rule's count of what is allowed, each bound --
    written and printed by its action whatever the comparison refused (warpline's `compare --summary`: Bazel prints an action's
    output whenever it runs, where a test's log is shown on a failure alone), the file kept for a cached build; `:check`'s log opens
    with it.
  - `:check.passed`: warpline's comparison's report, which exists only where nothing was refused: what the kernel's
    `:time.store` and the wheels require.
  - `:lint` (`kernel_lint`, tag `lint`): the source lints that are about a kernel, on the package's files (`bazel/checks.bzl`'s `KERNEL_LINTS`:
    inline PTX, launch bounds, warp primitives, named tiles, indices at the entry; the step's width; the C++ layout). A lint of the
    tree stays a root test, and so does a kernel lint held to a whole-tree baseline (a ratchet).
- THE LIBRARY'S OWN CHECKS (`bazel/checks.bzl`'s `library_checks`, once a library and variant, each in the variant's own
  configuration), named for their rule. The library's static manifest (`bazel/private/extension.bzl`'s `_static_manifests`,
  `//:static_manifest`) is its figures, judged by nothing: its kernels are judged beside them.
- THREE CAPTURED VERDICTS, each a test that reads it from the library's output group (`bazel/verdicts.py`,
  `library_verdict_test`): the library's rule runs the check as an action whose one output is its text and its exit status
  (`_captured`), built only for its test and cached with the library.
  - `//:library_checks.closed_world`: closed-world rule 2, a PTX image refused in any unit
    ([`docs/guides/ptxas-signatures.md`](ptxas-signatures.md)).
  - `//:library_checks.arms` (`bazel/gates.py`, `bazel/arms.py`), one family at a time, the families in parallel: the family's built arm
    table against its declared arms, and the coverage sweep -- the binary asked what it carries, loaded by the environment's
    interpreter against the toolkit's driver stub, so the answer is the binary's on any machine. It runs on the environment's
    launcher, a tool of the action (its runfiles staged beside it, in the sandbox or on an executor), the environment's key an input.
  - `//:library_checks.build_rules` (`bazel/record.py --rules`): rule 1 (`tools/toolchains.py`'s `rule1`) -- the graph's ptxas, cuobjdump
    and nvdisasm are fsla-devtools' toolkit pin's `version_texts` byte for byte (the tie between the tools `@cuda_tools` unpacked
    and the pin that names them, an input of the action), and the environment's torch is the toolchain's CUDA major --; rule 3,
    every architecture a built one (`tools/build_record.py`'s `rule3`); rule 5, the vendored tree its `PIN.json`'s
    (`tools/build_record.py`'s `vendored_pin`).
- THE RECORD (`bazel/record.py --out`, `tools/build_record.py`'s writer) is the library's output beside the binary: it states what
  the build used, whatever the rules find.
- WHAT SHIPS ASKS FOR EVERY CHECK: the library's `passed` output exists only where each captured verdict held, and a kernel's
  `check.passed` only where its comparison refused nothing. Nothing the library hands a measurement's run asks for them;
  `//:wheels` asks for both, so no wheel is written from a library or a kernel a check refuses, and a kernel's `:time.store` asks
  for its own `check.passed` (`requires`, the store step's inputs), so no time is stored of a kernel its check refuses.

## <a id="census"></a>The census

warpline's census (`warpline census`, [`census.md`](census.md)) reports every shipped instantiation's registers and spills,
read from the graph's static manifests (`//:static_manifest`: each unit's object and ptxas report, read by warpline); the
scope is the build's parameters. `bazel test //csrc/fsla:unused_instantiations` reads the same manifests for the template
kernels no unit instantiates.

THE CLOSED WORLD IS THE DECLARED TARGETS AND THE CHECKS THE GATE RUNS: a kernel's arms (its matcher's over its descriptors), the built
architectures (`BUILT_ARCHS`) and the pinned toolchain are the set; rules 1, 3 and 5, warpline's comparison and the arm sweep
are what refuses a landing outside it. No committed record stands beside them, and a wheel is a clean commit's build
whose record is no iteration build.

## <a id="checks"></a>The checks

`bazel test --config=gate //...` runs every check the graph holds -- the lints, the checks over files (the repo's own and
the kernel tree's), each lint firing on its own fixture, the CPU tier and the checks of the commit. It runs them and every
other target the CPU workers can serve (`--keep_going` among its options)
with no device need served (a unit built on its own compiling for the build's architectures, `//:archs`; a device
target skipped, since it runs in a GPU session), and CI runs it on each push to master (`.github/workflows/gate.yml`).
A target says what it is by its tags (fsla-devtools' docs/guides/gate.md#the-tags, the one vocabulary), set where it is made, and a
run filters the whole graph by them; no target groups tests (`//:checks.aggregates`):

```bash
bazel test //... --build_tests_only --test_tag_filters=lint          # every lint (`lint_test`, `ratchet_test`, `unit_lint_test`, the standard checks)
bazel test //... --build_tests_only --test_tag_filters=commit        # what the commit hook runs
bazel test //... --build_tests_only --test_tag_filters=check         # each kernel's compiled-code check (`kernel_checks`)
bazel test //... --build_tests_only --test_tag_filters=unit,-gpu     # the CPU tier
bazel test //... --build_tests_only --test_tag_filters=integration,-gpu   # the integration files' CPU rows
bazel test --gpu_work //... --build_tests_only --test_tag_filters=oracle        # a tier: `unit`, `oracle`, `integration` (tests/tier.bzl's `TIERS`)
```

At a commit, `tools/git-hooks/pre-commit` runs fsla-devtools' commit hook (`bazel/bazel --pre-commit`): the content checks
over the staged diff (the tree the commit's index, `GIT_INDEX_FILE`), then the checks tagged `commit` -- the Bazel release,
the stub, the declarations, the rules, the Starlark layout, the aggregates, the baselines never grown, the named tiles and
the ratchets of the facts in the template, the uniform switch (R9), the gate's gaps and the obligations' coverage -- and it
refuses the commit where either fails, naming each failing check and its rerun command; `tools/git-hooks/pre-push` runs the
content checks over every commit pushed, `-- --range`: the full history is public, so a home path, another person's email,
an IPv4 address, a credential format, a provider id or a ledger event id is refused before it is history.

<a id="nightly-repro"></a>THE NIGHTLY REPRODUCIBILITY BUILD (`.github/workflows/nightly-repro.yml`, fsla-devtools' reusable `repro.yml` on the public repository's
free runners): the gate's targets (`bazel build --config=gate //...`, the whole CPU graph), built twice, each on a fresh output base with no disk or
remote cache, and every executed spawn's outputs compared by path and digest (fsla-devtools'
`bazel --repro digests` reads one build's JSON execution log, `bazel --repro compare` the two); a difference names the
mnemonic and the path and fails the run. The first output base and its log go once their outputs are read, so the
runner holds one build's disk. It needs no secret. It guards a compile's reproducibility fixes (one line-table
directory a compile, `PWD=/proc/self/cwd`; the source's execution-root path for cudafe++'s internal-linkage hash; the
object's path as the module id's seed; the intermediates named after the object: [above](#compile); no ptxas timing in a compile's report) and finds the next. It
compares one executor with itself; the fixes that make a compile independent of its place also make a local object
and a remote executor's one equal, which a local and a remote build's logs compared by the same module show.

- THE TREE is `//:tree`: every tracked file (`git ls-files`, read by the environment extension's `@fsla_tree`, which
  reads again when git's index moves), each package's part its `tracked` filegroup (`bazel/defs.bzl`'s `tree_part`,
  which names its Python files `tracked.python` and the parts a check reads); `//:tree_python` is every Python file.
  A file is in the tree once git tracks it.
- A CHECK OVER FILES IS A TEST OVER THE PART OF THE TREE IT READS (`bazel/defs.bzl`'s `tree_test`): its `data` names
  the parts it reads -- a package's tracked files, the Python files, a named directory, a configuration file -- or the
  whole tree for a check of every tracked file, so an edit reruns only the checks that read the edited file. Its
  inputs are copied into a real tree in the test's own temporary directory, the environment's tools on
  PATH and no machine's dev config; a check that asks git what is tracked gets the copy as a git index of exactly
  those files. Cached on what it reads, it reruns only when one of those files changes.
- THE LINTS live beside what they check, and the linters in `tools/lint` (its package: the scripts, their
  configuration, the modes a person runs by hand and each linter's self-test on its fixtures), each tagged `lint`. The kernel
  tree's own (`//csrc/fsla`): clang-format (the declared `//bazel:clang_format`; `bazel run //tools:format` applies it), ast-grep (`tools/lint/ast_grep_gate.py`), the template kernels no unit instantiates and the
  unit lints below. The root's are the repo's policies over the whole tree: ruff (one run: the rules, the line length and the blank-line spacing), the
  standards lint (`tools/lint/lint_standards.py`), the readability spacing, the path declarations and the agent files' portability
  (`fsla_devtools.mirror --check`), and each ratchet (fsla-devtools' `ratchet_test`: the lint's findings against its baseline, a new finding and a fixed one each red).
- THE UNIT LINTS (`//csrc/fsla:clang_tidy_device`, `clang_tidy_host`, `host_warnings`; `bazel/defs.bzl`'s `unit_lints`
  aspect and `unit_lint_test`): clang-tidy's two profiles and the host warnings, each run on one unit's own compile
  action -- its command line and its inputs -- so a lint reads what the build compiled
  ([`docs/guides/tools/lint.md#unit-lints`](tools/lint.md#unit-lints)). The units are the library's own (the aspect follows
  its deps; an arm family's compiles are declared when the build runs, so the aspect declares each arm's lint from the directory
  of its sources, `_lint_each_arm`), read in one configuration a built architecture (a split transition), whose generated headers are that architecture's build set; each verdict is
  cached on its unit's compile and carries no clock (Bazel's profile holds the time it took); clang reads the C and C++
  libraries of the pinned C++ toolchain the unit compiled with (`tools/lint/unit_lints.py`'s `toolchain_flags`: its GCC
  installation and sysroot), never the machine's. `bazel build //:compile_commands` makes the editor's
  compile database (`.bazel/bin/compile_commands.json`, which `.clangd` names) from the same commands, for the first built architecture.
- THE TEST TIERS (`unit`, `oracle`, `integration`: each a tag, `tests/tier.bzl`'s `TIERS`; a device test `gpu` beside it;
  `bazel/defs.bzl`'s `pytest_tier`; the CPU rows of the unit tier are in the gate, its checker the `@warpline` module's): each
  tier the tests carrying its tag, one target a test file (`tests/tier.bzl`), as pytest runs it ([`testing.md`](testing.md#running-it)), over the files the test reads (and the built library where it calls a kernel) copied into a real tree, every tier on the router's workers (a CPU tier on a CPU worker, a device tier
  on a card's, each under linux-sandbox in the one image's container: fsla-devtools' README.md#the-one-worker). The CPU tier is
  sharded by Bazel's protocol (`fsla_devtools.graph.pytest_shards`), each shard holding the quiet lock shared, and sees no device; a
  device tier takes the server's GPU (`resources:gpu:1`), its worker holding the card's GPU lock; it declares its needs (`sm_90a`),
  which route it to an execution platform that has them and key its pass on that platform ([`testing.md`](testing.md#running-it)).
  `--test_filter` is pytest's `-k`, `--test_arg` passes pytest an argument. A CPU tier reads the machine's dev
  config, an input (the locks' keys of its config, fsla-devtools' `//platforms:dev_config`), never a path of the checkout
  or of its environment; a device tier reads its platform's backend's, an input (on this machine the same file, on a
  remote pool's the defaults) and no path of the checkout. A device tier's JIT (Triton compiles its driver's C when a kernel first runs) uses the graph's tools too: `CC` is the registered C toolchain's compiler, `CPATH` the pinned CPython's headers (`//bazel:python_headers`), `TRITON_LIBCUDA_PATH` its backend's driver directory, all inputs or environment of the tier, no compiler, header or `ldconfig` of the machine. Every tier hands its tests the graph's copy of the pinned toolkit (`@cuda_tools`, an input of the tier, so a
  new toolkit reruns it) as `FSLA_CUDA_HOME`. A kernel's sanitizer lane (`//csrc/fsla/src/<kernel>:sanitize`,
  `bazel/defs.bzl`'s `device_sanitize`, `manual`) runs as a device tier does, passing the toolkit's own compute-sanitizer
  and the toolkit pin by their paths, both inputs ([`testing.md`](testing.md#the-sanitizer-lane)).
- THE CHECKS OF THE COMMIT (`bazel/defs.bzl`'s `checkout_test` and `docrefs_test`): what git
  knows rather than a file set -- no ratchet's baseline grown against HEAD's (`fsla_devtools.ratchet --grown`), every
  doc reference pinned, read, current and resolving (`//:checks.docrefs`, fsla-devtools' `fsla_devtools.docrefs`: nothing
  pending, unread or broken). Each runs in the
  checkout, outside the sandbox and never cached, its input the repository's state.

## <a id="committed-files"></a>Committed files the graph writes

A file the repository commits that a tool writes (a generated block, a record of a measurement the graph's own build makes, a name) is ONE
pattern, fsla-devtools' `committed_file(name, committed, generated)` (`bazel/defs.bzl`): the file is the output of a graph action (`generated`), and the
pattern makes two targets from it. `bazel run //:<name>_update` writes the committed file from that output; the test
`//:<name>` (fsla-devtools' `committed_file`, in the gate) fails when the committed file differs from what the graph would
write, showing the difference and the update command. No tool writes a committed file by a mode of its own, and the file carries no
date or host, so the same tree writes the same bytes.

| committed file | the graph writes it | the test | the update |
|---|---|---|---|
| `README.md`'s generated block (the support summary) | `//:readme_generated`: `tools/supported.py --readme` over the README, the contract and the device parts (`hardware/`), fsla-devtools' toolkit pin (`--pin`) | `//:readme` | `//:readme_update` |
| `docs/specs/platform/support.md`'s generated block (the contract, every fact) | `//:support_generated`: `tools/supported.py --readme` over the page, the contract and the device parts (`hardware/`), fsla-devtools' toolkit pin (`--pin`) | `//:support` | `//:support_update` |

`common/hardware.cuh` is not a committed file: it is a graph output the units include, and nothing checks a copy in.

## <a id="packages"></a>The packages

The tree keeps the layout of a Python package with a native extension, as FlashAttention and PyTorch do (ruled
2026-11-08): `fsla/` beside `csrc/`, and the tests that drive the kernels through the op against the oracle in `tests/`,
since the kernels serve the op alone and those tests grade the two as one. A BUILD file sits beside what it describes,
its lints among it, and `bazel/` holds only the graph's own machinery:
- the root package: the build's parameters, the extension, the
  repo-wide checks and the gate;
- `csrc/fsla`: the kernel tree's units and its own lints, the include roots and the arm families; each directory of `csrc/fsla/src`
  (`carry`, `carry_plan`, `common`, `common/atoms`, `common/plan`, `decode`, `intra`, `produce`, `readout`) has a BUILD file of its own
  (`csrc/fsla/src.bzl`): its files as targets (`:sources`, `:headers`), its hand units (`:units`, `:runtime`, `:stamp_unit`) and a self-check
  unit for each of its headers (a directory of `HEADER_DIRS`; a family whose kernel is not built holds its `arms.bzl` alone), so a test
  names the directory it reads (`//csrc/fsla/src/common:sources`) and an edit reruns only the tests that read it;
  the device stamp digests the directories' sources, never their BUILD files; `csrc/third_party`: the vendored trees;
- `tools`: the pins and records the graph reads, the generators it runs, and each tool's run target; `tools/lint`: the
  linters, the modes a person runs by hand and each linter's self-test;
- `tests`: the tiers.

A C++ API of the kernels' own would make a split by language right.

### <a id="python"></a>The Python's libraries

Each directory of `fsla/` has its own BUILD file, and each module a target in it (`//fsla/ops:carry`: the module's file and
the targets of the modules it imports, direct imports only), so a test names the modules it imports and an edit reruns the tests
that import the module, itself or through another. A package's `__init__.py` is a target too (`:init`, its package's files
run first): a module depends on its package's, and a cycle of modules through the `__init__` is one target, `:core`. `fsla/__init__.py`
imports nothing when it loads and gives each public name when it is first asked for (PEP 562: asking for `prefill` imports `fsla/interface.py`), which
keeps the package's root out of every module's imports; the table is its `_EXPORTS`, and the imports under `TYPE_CHECKING` are the type
checkers' view and what a doc's citation of a public name follows to its definition. The BUILD files are written from the imports
(fsla-devtools' `py_targets`: `bazel run //tools:py_targets_check.write`) and `//tools:py_targets_check` (its `py_targets_test`) fails when one differs. `//fsla:package` is every module, for what carries or
reads the whole package (a timing entry's bundle, `//:package`; a test that walks the source). No target globs recursively and no test's `data` is
the umbrella unless it reads the whole.

## <a id="rules"></a>The rules

Each is a trap a setup like this falls into, and what avoids it (checked against Bazel 9.3.1's own options where it
names one).

1. BZLMOD ONLY, PINNED: `MODULE.bazel` and its `MODULE.bazel.lock` are committed with `.bazelversion`; the gate
   runs with `--lockfile_mode=error` (the gate config's), so a dependency resolved differently from the
   lock refuses the gate rather than drifts. The lock is a fixed point of its own extensions only if each computes
   the same facts read back from it: rules_python's pip searches the indexes in parallel by default, and then ranks
   an index whose root page the lock's facts already hold (pypi.org) ahead of one it must fetch (the toolkit pin's
   torch index), so a new Bazel server, reading the lock, would look for torch on pypi.org, find no `+cu130` wheel and
   compute other facts than the ones written -- refused on every fresh server, passing only on the server that wrote
   the lock. `MODULE.bazel`'s `pip.parse` searches them one at a time in their stated order (`parallel_download =
   False`, the torch index first), so the facts it computes from the lock are the ones it computes from none: the
   lock's.
2. NO MACHINE IN THE CHECKOUT: `.bazelrc` holds the graph's settings and names no path; the machine's come from the dev
   config through the front door. Startup options are never inside a `--config`.
3. THE DISK CACHE IS BOUNDED, AND ITS BOUND RUNS: `--experimental_disk_cache_gc_max_size` caps the shared cache at
   the front door's `front_door.disk_cache_gc_max_size` (8 GiB by default) and the extracted repositories'
   `--repo_contents_cache_gc_max_age` at `front_door.repo_contents_cache_gc_max_age` (3 days), both in the machine rc file:
   a full build of `//:library` puts 34 MB in it (measured 2026-11-08), and the collector runs only after the server has
   idled `--experimental_disk_cache_gc_idle_delay`, which the rc sets to a third of `front_door.server_idle_secs` (180 s), so
   a server that exits when idle still lets it run -- a collector that never runs lets the cache grow without bound
   (fsla-devtools' docs/specs/machine/disk.md).
   The repository cache's path never moves: Bazel 9 keeps every fetched repository's contents inside it
   (`contents/`), and each output base links into them, so a moved cache breaks every output base until it is
   expunged.
4. <a id="hermetic"></a>EVERY TOOL AN ACTION RUNS IS PINNED, and the machine gives only what an allowlist names with its
   reason: the CUDA toolkit, the C++ toolchain (compiler, binutils and sysroot, nvcc's host compiler too), the linker,
   the analyzer, the Python and its packages are each a release by its digest, and no action, script or output names a
   machine path (the environment by label, never the store's path). What the machine gives by design: git for the tree
   and the stamp, the devices and their driver for a device test, mounted into the sandbox on this machine, each
   mount a `host:` entry of fsla-devtools' allowlist with why (no test tier takes a lock: its worker's entrypoint holds
   the ones its needs name, rule 10), and the dev
   config a check of the commit reads through the checkout's `.bazel/dev-config` (never a test's
   environment; a test tier's is an input); `/bin/bash`, `/bin/sh`, `env`,
   the coreutils (plumbing: redirection, copies, literals) and the C and C++ runtimes a binary loads are the action
   environment's image's (the pinned devbox_base every worker runs an action in), not the machine's (rule 4's router's
   workers, below). A
   toolchain is never a header: a compile drops a declared header it did not read from its key (by its dependency
   file), so a toolchain's files are never prunable -- every compile takes them whole. THE MECHANISM is `//:checks.hermetic`
   (fsla-devtools' `hermetic_test`, in the gate): every action under the gate's targets, the library, the test lane and
   the measurements read through an aspect, refusing a machine path in a command line, environment or written file, a
   machine tool and an input from a repository Bazel detected on the machine outside the allowlists (fsla-devtools'
   default, then `tools/hermetic.json`); `MODULE.bazel.lock`'s recorded inputs of every module extension; the
   repository rules' Starlark for a machine tool they run; and `.bazelrc`'s `BAZEL_DO_NOT_DETECT_CPP_TOOLCHAIN=1`.
   A py_binary starts on its own hermetic runtime (`.bazelrc`'s rules_python script bootstrap), never the machine's
   `python3`, and no package's `__init__.py` is made implicitly (`--incompatible_default_to_explicit_init_py`: an empty
   one in one test's runfiles beside every other test's link to the real file was the suspect when the checkout's
   `measure/__init__.py` was found emptied after a test phase). EVERY ACTION RUNS ON THE ROUTER'S WORKERS (Blake,
   2026-11-29: one development path; fsla-devtools' README.md#the-one-worker): the rc's `--spawn_strategy=remote,local`,
   which the hermetic check reads with every opt-out tag (`hermetic_test(sandbox = True)`); each action in a long-lived
   container of the pinned action environment (`devbox_base` here, fsla-devtools' `pins/devbox_base_pin.json`), under
   linux-sandbox with its provider's features (only its declared inputs and the image's /bin and /usr visible, no
   network), so an action runs on one shell and one glibc (2.35) on any host OS, and its key names that image's digest.
   The named opt-outs -- the checks of the commit, the doc references, the editor's
   compile database (`tools/hermetic.json`'s `file:bazel/private/lints.bzl`, whose why holds the finding that no hermetic
   `compile_commands.json` resolves in clangd: [`docs/guides/tools/lint.md#compile-commands`](tools/lint.md#compile-commands)) -- and a `bazel
   run` keep the machine's own `/bin` and `/usr`: their one host dependency.
5. A GPU TEST'S RESULT IS ITS PLATFORM'S: its key carries the exec properties of the execution platform it ran on (its
   architecture and grants; this machine's also its devices, each one's name, UUID, driver and compute capability, the
   dev config's `machine.devices`; a remote pool's its pool), so a pass is never replayed for another device; its worker holds the card's GPU lock, since Bazel serializes tests only within one invocation
   and every worktree runs its own server.
6. NO VOLATILE STAMP IN A COMPILE: the commit and other status reach only the final records (the build record, the
   wheels' metadata), never an action whose output is reused.
7. A TEST IS ONE TARGET A FILE, DEPENDING ON WHAT IT READS: a test process imports torch (seconds), so a target a file costs
   that once a file and an edit reruns only the files that read it; a file's `data` is the trace of what it opened,
   listed or imported (`tests/tier.bzl`), the libraries it imports among them ([the Python's](#python)), never the whole
   tree or the whole of the kernel sources or of the package unless the check walks them (the docrefs, the lints, a test
   that reads every source); a device test's data was traced on a device, and its library is `//:library` beside the
   modules it imports. Each target states its timeout; a tier is the tag its tests carry.
8. A RUN TARGET READS `$BUILD_WORKSPACE_DIRECTORY`: `bazel run` starts in the runfiles tree, not the checkout.
9. WORKSPACES AND OUTPUT BASES LIVE ON THE LINUX DISK, never under `/mnt` (WSL's Windows mounts: slow, and file
   watching is undefined there).
10. THE SANDBOX STAYS ON: every action runs on a router's worker under linux-sandbox, a fresh TMPDIR its own, which
    keeps nvcc's temporary files apart, so nothing runs `--spawn_strategy=local` to dodge it. One kind of work leaves
    it: the checks of the commit, whose input is the checkout itself (rule 15). The test tiers stay on the workers: each
    step's entrypoint holds every lock the tier's needs name -- the host agent's quiet lock and a device tier's card lock
    -- and the tier takes none itself (fsla-devtools' README.md#the-one-worker).
11. CUDA THROUGH THE RULE'S OWN SETTINGS: the architectures through `//bazel:cuda_archs`, one spec a card
    (cubins only, no PTX); an external repository's headers through the target's include options.
12. AN ACTION'S SCRIPT FINDS ITS SIBLINGS UNRESOLVED (`Path(__file__).absolute()`): in the sandbox it is a link, and
    resolving it imports the checkout's files instead of the action's declared inputs.
13. EVERY SERVER SHARES ONE MACHINE through the build's limit, never a pool of slots: each server schedules its own
    actions by their declared sizes, and the machine's slice ("machine") holds the sum; the front door takes no lock
    (each action's worker holds the ones its needs name, rule 10).
14. A CHECK OVER FILES READS A COPY: the runfiles are links into the checkout, so a tool that resolves a path, walks
    a directory or asks git reads the checkout instead of the check's inputs; `tree_test` copies them into a real tree
    (a git index of exactly them where the check asks git), and the test's own script is not among them.
15. A CHECK OF THE COMMIT IS NEVER CACHED: its input is the repository's state (HEAD, the index, the commits a doc
    pins), which no file set names, so it runs in the checkout tagged `external` -- never as a cached test that
    passes on a stale verdict.
16. <a id="remote"></a>AN ACTION RUNS WHERE ITS DECLARED INPUTS ARE, a sandbox or a remote executor: every Python action
    runs the environment repository's `:python`, rules_python's hermetic CPython at the environment's version, and declares
    its files (fsla-devtools' `python_inputs`, a genrule's `@fsla_env//:python_stdlib`); a compile states its size to an
    executor as it does to the local scheduler -- an exec group a size (`bazel/cuda.bzl`'s `_EXEC_PROPERTIES`), whose
    `EstimatedCPU` and `EstimatedMemory` (a CPU count, and megabytes as `<n>MB`, the properties a BuildBuddy executor sizes
    an action by) come from `compile_size`. The actions on the environment (the arm gate, the README's and support.md's
    generated blocks, devtools' Instrument) run it as a tool, its runfiles an executor's inputs like any other.

## <a id="use"></a>Using it

    python3 bazel/bazel --bootstrap                                 # the pinned bazelisk, `bazel` linked to it
    bazel --machine init                                               # the machine's dev config and hooks
    bazel run //:dev_env                                            # this checkout's venv, which its hooks run from
    bazel test --config=gate //...                                  # every check the graph holds (the gate)
    bazel build //:compile_commands                                 # the editor's .bazel/bin/compile_commands.json
    bazel test --gpu_work //... --build_tests_only --test_tag_filters=unit,oracle,integration   # every test tier
    bazel run //:library                                            # the shipped build, in .bazel/bin/fsla_cu13/
    bazel run //:library --//:archs=90a --//:contract=decode_d32_l2   # an iteration build
    bazel run //tools:<tool> -- <its arguments>                     # a tree tool, in the checkout (on the graph's environment, but `wheels` and `supported`)
    bazel run //:ratchet_<lint>_baseline -- --shrink                # a ratchet's baseline, shrunk with its fixes
    bazel run //:checks.docrefs -- accept <doc>                            # a doc's citations pinned, read against their targets
    bazel build --gpu_work //measure:session_entmax                              # a timing session, measured and stored
    bazel build --gpu_work //measure:store_oracle_tier                         # an instrument on the device, run and recorded
    bazel build //measure:store_static_manifest                     # a build output recorded, unless the store holds it
    bazel run //:checks.results -- show|history|latest|verdict|commit      # the measurements store
    bazel/bazel --tripwire --tree                                  # the content checks over every tracked file of HEAD

Never pass `--jobs` or a cache path: the front door sets both. Nothing the graph builds lands in the checkout but what a
run target writes there -- the library `bazel run //:library` copies in, with the build's generated headers into
`build/generated` (where the tools that compile the tree's units read them;
a header only when its text changed), and nothing else: the editor's compile database is a build output (`bazel build //:compile_commands`, `.bazel/bin/compile_commands.json`), reached through Bazel's output links, all under one ignored directory (`--symlink_prefix=.bazel/`: `.bazel/bin`, `.bazel/out`, `.bazel/testlogs`; `/.bazel/` ignored), so the root holds no `bazel-*`; a committed generated file is a `committed_file()`. The tools' caches (`.ruff_cache`, `.pytest_cache`, `.hypothesis`, `__pycache__`) are never written there either: `.bazelrc` sets `PYTHONDONTWRITEBYTECODE` and `RUFF_NO_CACHE` for every run and test, pyproject's `addopts` turns pytest's cache provider off, and the tests' conftest turns hypothesis's example database off.
