"""Single source of truth for matters state mutation rules.

Both ``matters.cli`` and ``matters.web`` route every write through this
module. A copy of any rule here in either caller fails AC-13.

Import direction, enforced: this module imports ``.engine``,
``.graph_index``, ``.storage`` and ``.extraction`` only. It must never
import ``.cli`` or ``.web``.

Three index bases coexist in this codebase. Do not infer one from another:

===========  ==================================================================
Base         Where
===========  ==================================================================
1-based      CLI ``condition-ref``, ``show`` text output, the ``index``
             argument of :func:`normalize_condition` (fallback label only)
0-based      stored list position, web API ``index`` payload field,
             :func:`require_condition_index`, ``show --json`` ``index`` field
===========  ==================================================================

:func:`resolve_condition_ref` is the only 1-based to 0-based converter in
the codebase. An all-digit label is therefore unaddressable by label, which
is why ``show`` prints a number for every condition; and a reference
captured before a delete may point at a different condition afterwards,
because deleting renumbers everything after it.

POSIX only. ``fcntl`` is imported at module scope, exactly as ``terminal.py``
already does, so the package does not import on Windows. That is accepted
and explicit: a silently disabled advisory lock is worse than no lock.
"""

import copy
import fcntl
import json
import os
import re
import threading
from contextlib import contextmanager

from .engine import dependents as matter_dependents
from .engine import prerequisites as matter_prerequisites
from .engine import truth as condition_truth
from .extraction import slugify
from .graph_index import DependencyCycleError, GraphIndex
from .storage import load_state, resolve_state_path, save_state, state_revision


MATTER_ID_PATTERN = re.compile(r"[a-z0-9_]+")
CONDITION_INDEX_PATTERN = re.compile(r"[0-9]+")
STATE_CYCLE_MESSAGE = "state dependency graph contains a cycle"

UNSET = object()


class RuleError(ValueError):
    """A rejected state mutation, carrying a semantic code.

    The code is deliberately not an ``HTTPStatus``: HTTP is ``web.py``'s
    concern. ``RuleError`` subclasses ``ValueError`` so ``parser.error``
    funnelling keeps working and nothing catching ``ValueError`` regresses.

    ``cycle`` is empty for every code except ``state_cycle``, where it
    carries the offending cycle as structured data so a caller does not have
    to parse it back out of the message. It is a keyword with a default
    because every existing raise site is positional ``(message, code)``.
    """

    def __init__(self, message, code="invalid", cycle=()):
        super().__init__(message)
        self.code = code
        self.cycle = tuple(cycle)


# ---------------------------------------------------------------------------
# Locking
# ---------------------------------------------------------------------------


class StateMutationLocks:
    def __init__(self):
        self._locks = {}
        self._guard = threading.Lock()

    @contextmanager
    def lock(self, state_path):
        lock_key = str(resolve_state_path(state_path))
        with self._guard:
            lock = self._locks.setdefault(lock_key, threading.RLock())
        with lock:
            yield


state_mutation_locks = StateMutationLocks()


def state_lock_path(state_path):
    """Return the sidecar lock path for ``state_path``. Pure, no I/O.

    The state file itself cannot be the lock target: ``save_state`` writes
    via ``mkstemp`` + ``os.replace``, which swaps the inode. A writer holding
    ``flock`` on the old inode releases nothing when the path starts pointing
    at a new one, so mutual exclusion would silently not exist. The sidecar's
    inode is stable because nothing ever replaces or unlinks it.
    """

    path = resolve_state_path(state_path)
    return path.parent / f".{path.name}.lock"


@contextmanager
def state_lock(state_path):
    """Hold the process-local lock and then the advisory file lock.

    Order matters and is not negotiable: process-local ``RLock`` first, then
    ``flock``. ``flock`` is owned by the open file description, so two
    threads in one process holding two descriptors do exclude each other.
    Taking the file lock outside the ``RLock`` makes same-process writers
    collide instead of serialising.

    The file lock is not reentrant across two descriptors, therefore exactly
    one :func:`state_transaction` per command, never nested. Compose by
    mutating one draft, never by calling another rules op inside a
    transaction.

    Non-blocking, single attempt, no retry, no timeout. Cleanup is automatic:
    the kernel drops the lock when the descriptor closes or the process dies,
    including on SIGKILL. The lock file stays empty and is never unlinked
    (unlink-while-locked is itself a race).
    """

    lock_path = state_lock_path(state_path)
    with state_mutation_locks.lock(state_path):
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        except OSError as error:
            raise RuleError(
                f"cannot lock state directory: {lock_path.parent}: {error.strerror}"
            ) from error
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuleError(
                    f"state file is locked by another matters process: "
                    f"{lock_path} (is 'matters web' running?)",
                    "locked",
                ) from error
            yield lock_path
        finally:
            os.close(fd)


# ---------------------------------------------------------------------------
# Transaction
# ---------------------------------------------------------------------------


class StateDraft:
    """The mutable state a :func:`state_transaction` hands to its caller.

    Callers mutate ``matters``, ``conditions`` and ``dependencies`` in place.
    Database transaction owners may construct a draft with ``path=None``
    and use :func:`apply_graph_operation` without opening a file.
    ``index`` is the :class:`GraphIndex` built from the state as loaded, or
    ``None`` when the transaction was opened with ``require_acyclic=False``
    -- in which case the caller must not read it, because no index of a
    cyclic graph exists to hand over. See :func:`state_transaction`.
    """

    def __init__(self, path, matters, conditions, dependencies):
        self.path = path
        self.matters = matters
        self.conditions = conditions
        self.dependencies = dependencies
        self.index = None

    def as_tuple(self):
        return self.matters, self.conditions, self.dependencies


def initialize_state(state_path):
    """Create one canonical empty state without overwriting an existing file."""

    path = resolve_state_path(state_path)
    with state_lock(path):
        if path.exists():
            raise RuleError(f"state file already exists: {path}", "already_exists")
        try:
            save_state(set(), {}, set(), path=path)
        except (OSError, ValueError) as error:
            raise RuleError(str(error)) from error
    return path


def load_state_or_rule_error(path, load=None):
    """Load state, translating every failure mode into a ``RuleError``."""

    loader = load or load_state
    try:
        return loader(path)
    except json.JSONDecodeError as error:
        raise RuleError(f"state file is not valid JSON: {path}: {error.msg}") from error
    except OSError as error:
        raise RuleError(
            f"state file is not readable: {path}: {error.strerror}"
        ) from error
    except (KeyError, TypeError, ValueError) as error:
        # Valid JSON, invalid graph. The catch set matches the one
        # ``web.validate_switch_state_path`` already uses against the same
        # ``load_state`` call, and for the same reason: a structurally wrong
        # file reaches the engine, which raises whatever its own traversal
        # raises. A scalar ``conditions[<matter>]`` value surfaces as
        # ``TypeError`` ('int' object is not iterable), a missing top-level
        # key as ``KeyError``; neither is a caller bug, both are bad input.
        raise RuleError(
            f"state file is not a valid matters graph: {path}: {error}"
        ) from error


@contextmanager
def state_transaction(
    state_path, *, require_exists=False, require_acyclic=True, load=None,
    expected_revision=None,
):
    """Own one whole read-modify-write against ``state_path``.

    Saves on clean exit **only if the draft differs from the loaded
    snapshot**. That is load-bearing, not an optimisation: ``save_state``
    rewrites the file in canonical form, so an unconditional save would
    change the bytes of a file that a no-op command touched.

    Reads take no lock at all. ``os.replace`` makes every write atomic, so a
    reader always sees a complete file; locking reads would add contention
    for nothing and would create a lock file for read-only commands.

    ``require_acyclic`` decides two things at once, and they are the same
    decision: whether a state file that already contains a cycle is refused
    before the caller is yielded to, and whether ``draft.index`` exists.

    ================  ======================================================
    Value             Contract
    ================  ======================================================
    ``True``          Default. A pre-existing cycle raises ``state_cycle``
                      naming the cycle, before the caller sees the draft and
                      before anything is written. ``draft.index`` is the
                      index of the state **as loaded** -- valid to read, and
                      stale the moment the caller mutates the draft.
    ``False``         Nothing is refused for shape, and ``draft.index`` is
                      ``None``, never a partial or stale index, so a caller
                      that opts out must not read it. Only a mutation that
                      cannot create a cycle may opt out: ``create`` (AC-21)
                      and the two edge-removal verbs, which are how a cyclic
                      file gets repaired.
    ================  ======================================================
    """

    path = resolve_state_path(state_path)
    if require_exists and not path.exists():
        raise RuleError(f"state file does not exist: {path}", "not_found")

    with state_lock(path):
        if require_exists and not path.exists():
            raise RuleError(f"state file does not exist: {path}", "not_found")

        matters, conditions, dependencies = load_state_or_rule_error(path, load)
        if expected_revision is not None and expected_revision != state_revision(
            matters, conditions, dependencies
        ):
            raise RuleError(
                "The graph changed since it was displayed. Refresh the graph "
                "and review your edit before trying again.",
                "conflict",
            )
        draft = StateDraft(path, matters, conditions, dependencies)
        if require_acyclic:
            draft.index = require_acyclic_index(matters, conditions, dependencies)
        snapshot = copy.deepcopy((matters, conditions, dependencies))

        yield draft

        if draft.as_tuple() == snapshot:
            return
        try:
            save_state(
                draft.matters, draft.conditions, draft.dependencies, path=path
            )
        except ValueError as error:
            raise RuleError(str(error)) from error

    # Queue after releasing the graph lock. GitHub never runs on the mutation path.
    from .matter_pr import after_change
    after_change(path)


# ---------------------------------------------------------------------------
# Validation primitives
# ---------------------------------------------------------------------------


def require_matter_id_syntax(matter_id):
    if not MATTER_ID_PATTERN.fullmatch(matter_id):
        raise RuleError(
            "matter id must contain lowercase letters, numbers, and underscores only"
        )
    return matter_id


def normalized_matter_id(payload):
    raw_id = str(payload.get("id") or "").strip()
    title = str(payload.get("title") or payload.get("name") or "").strip()
    matter_id = raw_id or slugify(title)
    if not matter_id:
        raise RuleError("matter id or title is required")
    return require_matter_id_syntax(matter_id)


def require_condition_truth(value):
    """Validate new writes; legacy file coercion remains in engine/storage."""

    if not isinstance(value, bool):
        raise RuleError(
            "condition truth must be true or false, not "
            f"{type(value).__name__}: {value!r}"
        )
    return value


def normalize_condition(condition, index):
    """Normalise and validate one incoming condition payload.

    ``index`` is **1-based** and is used only to build the fallback label.
    """

    if isinstance(condition, str):
        label = condition.strip()
        truth_value = False
    elif isinstance(condition, dict):
        label = str(condition.get("label") or "").strip()
        truth_value = require_condition_truth(condition.get("truth", False))
    else:
        raise RuleError("condition must be text or an object")
    if not label:
        label = f"Unlabeled condition {index}"
    return {"label": label, "truth": truth_value}


def require_condition_index(payload, conditions):
    """Validate the **0-based** ``index`` field of a web API payload."""

    index = payload.get("index")
    if not isinstance(index, int) or isinstance(index, bool):
        raise RuleError("valid condition index is required")
    if index < 0 or index >= len(conditions):
        raise RuleError("condition index is out of range", "not_found")
    return index


def dependency_endpoints(payload, matters):
    source = str(payload.get("source") or payload.get("prerequisite") or "").strip()
    target = str(payload.get("target") or payload.get("dependent") or "").strip()
    if not source or not target:
        raise RuleError("dependency source and target are required")
    if source not in matters:
        raise RuleError(f"unknown dependency source: {source}", "not_found")
    if target not in matters:
        raise RuleError(f"unknown dependency target: {target}", "not_found")
    return source, target


def require_matter(matter_id, matters):
    if not matter_id:
        raise RuleError("matter id is required")
    if matter_id not in matters:
        raise RuleError(f"unknown matter: {matter_id}", "not_found")


# ---------------------------------------------------------------------------
# Cycle rules -- one implementation (GraphIndex), no fourth copy
# ---------------------------------------------------------------------------


def format_cycle(cycle):
    """Render one cycle as ``a -> b -> c -> a``, closing the loop.

    The only renderer of a cycle in the codebase. ASCII ``->`` on purpose:
    this string reaches a terminal under an arbitrary locale, where a unicode
    arrow can come out as mojibake or raise on encode, and it matches the
    arrow ``create`` already prints for a dependency.

    A self-loop renders as ``a -> a``, because :attr:`DependencyCycleError`
    stores each id once and this is where the closing edge is made visible.
    """

    if not cycle:
        return ""
    cycle = tuple(cycle)
    return " -> ".join(cycle + (cycle[0],))


def state_cycle_message(cycle):
    """Extend the pinned cycle sentence with the cycle itself.

    :data:`STATE_CYCLE_MESSAGE` stays intact and leading. It is a wire
    contract -- the web API answers it verbatim in the body of a 422 for a
    graph read -- so naming the cycle may only ever append to it.
    """

    named = format_cycle(cycle)
    return f"{STATE_CYCLE_MESSAGE}: {named}" if named else STATE_CYCLE_MESSAGE


def build_index(matters, conditions, dependencies):
    """Build a graph index, refusing a cyclic graph with the pinned message.

    The message is the bare sentence, and the cycle rides along as structured
    data on the error. Rendering it into the text is
    :func:`require_acyclic_index`'s job, on the refusal-to-write path where
    a person needs to know which edge to remove; a graph *read* keeps
    answering the stable sentence it has always answered.
    """

    try:
        return GraphIndex(matters, conditions, dependencies)
    except DependencyCycleError as error:
        raise RuleError(
            STATE_CYCLE_MESSAGE, "state_cycle", cycle=error.cycle
        ) from error


def require_acyclic_index(matters, conditions, dependencies):
    """Build the index a write needs, naming the cycle when it refuses.

    Goes through :func:`build_index` by name, so a caller that replaces that
    rule replaces it here too (AC-13), and re-raises anything it did not
    recognise untouched.
    """

    try:
        return build_index(matters, conditions, dependencies)
    except RuleError as error:
        if error.code != "state_cycle" or not error.cycle:
            raise
        raise RuleError(
            state_cycle_message(error.cycle), "state_cycle", cycle=error.cycle
        ) from error


def has_cycle(matters, conditions, dependencies):
    try:
        GraphIndex(matters, conditions, dependencies)
    except DependencyCycleError:
        return True
    return False


def would_create_cycle(matters, conditions, dependencies, edge):
    return has_cycle(matters, conditions, set(dependencies) | {edge})


def unblocked_matters(before, after):
    """Matters that were blocked before a mutation and are not blocked after.

    Not just direct dependents: the visible consequence of a mutation is the
    whole set that stopped being blocked. Matters that no longer exist after
    the mutation are excluded rather than raising.
    """

    return sorted(
        matter
        for matter in before.blocked
        if matter in after.universe or after.resolved.get(matter, False)
    )


def format_matter_list(matter_ids):
    return ", ".join(matter_ids) if matter_ids else "none"


def format_dependency_count(count):
    """Render a dependency count with a noun that agrees with it.

    Lives here rather than in a caller because both surfaces need it: the
    refusal message below is built in this module, and the CLI prints the
    same phrase on success.
    """

    if not count:
        return "no dependencies"
    return f"{count} dependency" if count == 1 else f"{count} dependencies"


# ---------------------------------------------------------------------------
# Condition editing primitives
# ---------------------------------------------------------------------------


def append_condition(current, condition):
    """Return ``current`` plus one normalised condition.

    The fallback-label index is ``len(current) + 1`` -- 1-based (AC-14).
    """

    return current + [normalize_condition(condition, len(current) + 1)]


def apply_condition_patch(current, index, *, label=UNSET, truth=UNSET):
    """Return the condition at 0-based ``index`` with the given fields set.

    Unset fields are preserved, which is what keeps ``edit-condition`` from
    clearing a truth value and ``mark`` from clearing a label.
    """

    updated = dict(current[index])
    if label is not UNSET:
        updated["label"] = str(label).strip()
    if truth is not UNSET:
        updated["truth"] = require_condition_truth(truth)
    return normalize_condition(updated, index + 1)


def delete_condition_at(current, index):
    """Delete the condition at 0-based ``index`` in place, returning it.

    Renumbering of later conditions is inherent to list deletion (E-11).
    """

    removed = current[index]
    del current[index]
    return removed


def resolve_condition_ref(matter_id, current, ref):
    """Resolve a CLI ``condition-ref`` to a **0-based** list position.

    This is the single owner of condition addressing and the only 1-based to
    0-based conversion in the codebase.

    An argument that is entirely ASCII digits is an index, so ``"0"`` is
    always out of range and never means the first condition. Anything else
    (including ``"-1"``, ``"1.0"`` and ``"1 "``) is a label, matched exactly
    and case-sensitively; two conditions sharing a label raise rather than
    silently resolving to the first.
    """

    ref_text = str(ref)
    if CONDITION_INDEX_PATTERN.fullmatch(ref_text):
        number = int(ref_text)
        if number < 1 or number > len(current):
            raise RuleError(
                f"matter {matter_id} has no condition {number} "
                f"(it has {len(current)})",
                "not_found",
            )
        return number - 1

    needle = ref_text.strip()
    positions = [
        position
        for position, condition in enumerate(current)
        if condition.get("label") == needle
    ]
    if not positions:
        raise RuleError(
            f"matter {matter_id} has no condition matching {ref_text!r}; "
            f"run `matters show {matter_id}` to see condition numbers",
            "not_found",
        )
    if len(positions) > 1:
        listed = ", ".join(str(position + 1) for position in positions)
        raise RuleError(
            f"matter {matter_id} has {len(positions)} conditions labelled "
            f"{ref_text!r} (positions {listed}); address it by number"
        )
    return positions[0]


# ---------------------------------------------------------------------------
# Create-expression parsing (moved from cli.py, byte-identical in behavior)
# ---------------------------------------------------------------------------


def create_matters_from_expression(expression, matters, conditions, dependencies):
    """Create one dependency chain from ``expression``.

    The leftmost matter is the head. When that head already exists it is
    reused unchanged, so a goal can gain another prerequisite without being
    created again. A matter that already exists anywhere else in the chain
    is still an error. A chain of one matter that already exists is an error
    too: reuse is only how an existing head picks up a new prerequisite.

    Returns the matters this call actually created, head first when it is new.
    """

    parsed_matters = parse_create_expression(expression)
    ids = [matter["id"] for matter in parsed_matters]
    duplicate_ids = sorted({matter_id for matter_id in ids if ids.count(matter_id) > 1})
    if duplicate_ids:
        raise ValueError("duplicate matter ids in expression: " + ", ".join(duplicate_ids))

    head, rest = parsed_matters[0], parsed_matters[1:]
    existing_ids = sorted(matter["id"] for matter in rest if matter["id"] in matters)
    if existing_ids:
        raise ValueError("matter already exists: " + ", ".join(existing_ids))
    if not rest and head["id"] in matters:
        raise ValueError("matter already exists: " + head["id"])

    created = []
    if head["id"] not in matters:
        _store_created_matter(head, matters, conditions)
        created.append(head)
    for parsed_matter in rest:
        _store_created_matter(parsed_matter, matters, conditions)
        created.append(parsed_matter)

    for prerequisite, dependent in zip(parsed_matters[1:], parsed_matters):
        dependencies.add((prerequisite["id"], dependent["id"]))

    return created


def _store_created_matter(parsed_matter, matters, conditions):
    matter_id = parsed_matter["id"]
    matters.add(matter_id)
    conditions[matter_id] = [{"label": parsed_matter["condition"], "truth": False}]


def parse_create_expression(expression):
    segments = [segment.strip() for segment in expression.split(">")]
    segments = [segment for segment in segments if segment]
    if not segments:
        raise ValueError("matter expression is empty")

    return [parse_create_segment(segment) for segment in segments]


def parse_create_segment(segment):
    name = segment
    condition = None

    if segment.endswith(")"):
        start = segment.rfind("(")
        if start > 0:
            name = segment[:start].strip()
            condition = segment[start + 1 : -1].strip()

    if not name:
        raise ValueError("matter name cannot be empty")

    if not condition:
        condition = f"Resolved: {name}"

    return {"id": slugify(name), "name": name, "condition": condition}


# ---------------------------------------------------------------------------
# Pure graph operations
#
# These helpers operate on a draft only. File transactions and database
# transactions supply their own atomicity, persistence, revisions and access
# checks, and call the same graph mutation rules below.
# ---------------------------------------------------------------------------


def _create_matter_in_draft(draft, payload):
    matter_id = normalized_matter_id(payload)
    if matter_id in draft.matters:
        raise RuleError(f"matter already exists: {matter_id}", "conflict")

    condition_payloads = payload.get("conditions") or [
        {"label": f"Resolved: {matter_id.replace('_', ' ')}", "truth": False}
    ]
    if not isinstance(condition_payloads, list):
        raise RuleError("conditions must be a list")
    normalized_conditions = [
        normalize_condition(condition, index)
        for index, condition in enumerate(condition_payloads, start=1)
    ]

    draft.matters.add(matter_id)
    draft.conditions[matter_id] = normalized_conditions
    return {"matter": matter_id}


def _update_conditions_in_draft(draft, matter_id, payload):
    if matter_id not in draft.matters:
        raise RuleError(f"unknown matter: {matter_id}", "not_found")

    action = payload.get("action")
    current = list(draft.conditions.get(matter_id, []))

    if "conditions" in payload:
        if not isinstance(payload["conditions"], list):
            raise RuleError("conditions must be a list")
        current = [
            normalize_condition(condition, index)
            for index, condition in enumerate(payload["conditions"], start=1)
        ]
    elif action == "toggle":
        index = require_condition_index(payload, current)
        current[index]["truth"] = not condition_truth(current[index])
    elif action == "delete":
        index = require_condition_index(payload, current)
        delete_condition_at(current, index)
    else:
        index = payload.get("index")
        if index is None:
            current = append_condition(current, payload)
        else:
            index = require_condition_index(payload, current)
            patch = {}
            if "label" in payload:
                patch["label"] = payload["label"]
            if "truth" in payload:
                patch["truth"] = payload["truth"]
            current[index] = apply_condition_patch(current, index, **patch)

    draft.conditions[matter_id] = current
    return {"matter": matter_id}


def _add_dependency_in_draft(draft, payload):
    source, target = dependency_endpoints(payload, draft.matters)
    if would_create_cycle(
        draft.matters, draft.conditions, draft.dependencies, (source, target)
    ):
        raise RuleError("dependency would create a cycle")
    draft.dependencies.add((source, target))
    return {"source": source, "target": target}


def _remove_dependency_in_draft(draft, payload):
    source, target = dependency_endpoints(payload, draft.matters)
    draft.dependencies.discard((source, target))
    return {"source": source, "target": target}


# ---------------------------------------------------------------------------
# File-backed web-shaped operations
#
# Keep the historical payloads and None returns. The pure helpers above also
# serve the strict public dispatcher below.
# ---------------------------------------------------------------------------


def create_matter(state_path, payload, *, load=None, expected_revision=None):
    with state_transaction(state_path, load=load, expected_revision=expected_revision) as draft:
        _create_matter_in_draft(draft, payload)


def update_conditions(state_path, matter_id, payload, *, load=None, expected_revision=None):
    with state_transaction(state_path, load=load, expected_revision=expected_revision) as draft:
        _update_conditions_in_draft(draft, matter_id, payload)


def add_dependency(state_path, payload, *, load=None, expected_revision=None):
    with state_transaction(state_path, load=load, expected_revision=expected_revision) as draft:
        _add_dependency_in_draft(draft, payload)


def remove_dependency(state_path, payload, *, load=None, expected_revision=None):
    """Remove one edge, and do so even on an already cyclic file.

    ``require_acyclic=False`` for the same reason as :func:`unlink`, which is
    this operation's CLI twin: removing an edge cannot create a cycle, and
    refusing here would leave the web with no way at all to repair a state
    file that acquired one. Touches no derived value, so ``draft.index``
    being ``None`` costs it nothing.
    """

    with state_transaction(
        state_path, require_acyclic=False, load=load, expected_revision=expected_revision
    ) as draft:
        _remove_dependency_in_draft(draft, payload)


# ---------------------------------------------------------------------------
# CLI-shaped operations
#
# These return a result dict so cli.py can print its one-line confirmation
# without recomputing anything.
# ---------------------------------------------------------------------------


def set_condition_truth(
    state_path, matter_id, ref, truth_value, *, expected_revision=None
):
    """Set one condition's truth. ``truth_value`` must be a real ``bool``.

    Deliberately *not* funnelled through :func:`engine.truth`, which
    truthy-coerces: ``truth("false")`` is ``True``, so a caller handing over
    an unconverted CLI word would silently write the opposite of what the
    user asked for. Callers must convert first; a non-bool is a caller bug
    and is rejected before any file is opened or locked.

    Web writes use the same strict validation. ``engine.truth`` retains its
    legacy coercion when interpreting conditions already stored on disk.
    When supplied, ``expected_revision`` is checked against the loaded graph
    under the transaction lock, before resolving a possibly stale position.
    """

    require_condition_truth(truth_value)

    with state_transaction(
        state_path, require_exists=True, expected_revision=expected_revision
    ) as draft:
        require_matter(matter_id, draft.matters)
        current = list(draft.conditions.get(matter_id, []))
        position = resolve_condition_ref(matter_id, current, ref)
        desired = truth_value
        changed = condition_truth(current[position]) != desired
        current[position] = apply_condition_patch(current, position, truth=desired)
        draft.conditions[matter_id] = current
        return {
            "matter": matter_id,
            "position": position + 1,
            "label": current[position]["label"],
            "truth": desired,
            "changed": changed,
        }


def add_condition(state_path, matter_id, label):
    with state_transaction(state_path, require_exists=True) as draft:
        require_matter(matter_id, draft.matters)
        current = append_condition(
            list(draft.conditions.get(matter_id, [])), label
        )
        draft.conditions[matter_id] = current
        return {
            "matter": matter_id,
            "position": len(current),
            "label": current[-1]["label"],
            "truth": current[-1]["truth"],
            "changed": True,
        }


def edit_condition_label(state_path, matter_id, ref, label):
    with state_transaction(state_path, require_exists=True) as draft:
        require_matter(matter_id, draft.matters)
        current = list(draft.conditions.get(matter_id, []))
        position = resolve_condition_ref(matter_id, current, ref)
        previous_label = current[position]["label"]
        current[position] = apply_condition_patch(current, position, label=label)
        draft.conditions[matter_id] = current
        return {
            "matter": matter_id,
            "position": position + 1,
            "label": current[position]["label"],
            "previous_label": previous_label,
            "truth": current[position]["truth"],
            "changed": current[position]["label"] != previous_label,
        }


def _delete_condition_in_draft(draft, matter_id, ref, *, confirmed=False):
    require_matter(matter_id, draft.matters)
    current = list(draft.conditions.get(matter_id, []))
    position = resolve_condition_ref(matter_id, current, ref)
    removed = delete_condition_at(current, position)
    draft.conditions[matter_id] = current

    emptied = not current
    after = build_index(draft.matters, draft.conditions, draft.dependencies)
    unblocked = unblocked_matters(draft.index, after)

    if emptied and not confirmed:
        raise RuleError(
            f"deleting the last condition of {matter_id} will make it "
            f"resolved, unblocking: {format_matter_list(unblocked)} "
            f"— rerun with --yes",
            "conflict",
        )

    return {
        "matter": matter_id,
        "position": position + 1,
        "label": removed["label"],
        "truth": removed["truth"],
        "emptied": emptied,
        "unblocked": unblocked,
        "changed": True,
    }


def delete_condition(
    state_path, matter_id, ref, *, confirmed=False, load=None,
    expected_revision=None,
):
    with state_transaction(
        state_path, require_exists=True, load=load,
        expected_revision=expected_revision,
    ) as draft:
        return _delete_condition_in_draft(draft, matter_id, ref, confirmed=confirmed)


def link(state_path, dependent, prerequisite):
    """Add the edge for "``dependent`` needs ``prerequisite``".

    Stored as ``(prerequisite, dependent)`` -- source first -- matching
    engine semantics and the order ``create`` already writes.
    """

    with state_transaction(state_path, require_exists=True) as draft:
        source, target = dependency_endpoints(
            {"source": prerequisite, "target": dependent}, draft.matters
        )
        changed = (source, target) not in draft.dependencies
        if changed:
            if would_create_cycle(
                draft.matters, draft.conditions, draft.dependencies, (source, target)
            ):
                raise RuleError(
                    f"{target} cannot require {source}: "
                    f"the dependency would create a cycle"
                )
            draft.dependencies.add((source, target))
        return {
            "dependent": target,
            "prerequisite": source,
            "changed": changed,
        }


def unlink(state_path, dependent, prerequisite):
    """Remove the edge for "``dependent`` needs ``prerequisite``".

    The one write verb that runs against a state file which already contains
    a cycle. Removing an edge cannot create one, so the guard has nothing to
    protect here, and it is the only repair a person has: with it refused,
    a file that acquired a cycle -- by hand, by an older tool, by an agent
    writing JSON directly -- could be fixed only by editing JSON by hand.
    Every other write verb still refuses.

    A repair is not guaranteed to be finished by one call: a graph can hold
    several cycles, and the next write refusal names the next one.

    ``draft.index`` is ``None`` on this path. This function reads no derived
    value, and must not start to.
    """

    with state_transaction(
        state_path, require_exists=True, require_acyclic=False
    ) as draft:
        source, target = dependency_endpoints(
            {"source": prerequisite, "target": dependent}, draft.matters
        )
        changed = (source, target) in draft.dependencies
        draft.dependencies.discard((source, target))
        return {
            "dependent": target,
            "prerequisite": source,
            "changed": changed,
        }


def _delete_matter_in_draft(draft, matter_id, *, cascade=False, confirmed=False):
    require_matter(matter_id, draft.matters)
    blocking_dependents = sorted(draft.index.dependents[matter_id])
    if blocking_dependents and not cascade:
        raise RuleError(
            f"matter {matter_id} is required by: "
            f"{format_matter_list(blocking_dependents)} — rerun with "
            f"--cascade to delete it and those dependencies, or unlink "
            f"them first",
            "conflict",
        )

    removed_edges = sorted(
        edge for edge in draft.dependencies if matter_id in edge
    )
    draft.matters.discard(matter_id)
    draft.conditions.pop(matter_id, None)
    for edge in removed_edges:
        draft.dependencies.discard(edge)

    after = build_index(draft.matters, draft.conditions, draft.dependencies)
    unblocked = unblocked_matters(draft.index, after)

    if not confirmed:
        raise RuleError(
            f"deleting matter {matter_id} removes "
            f"{format_dependency_count(len(removed_edges))}; "
            f"unblocked: {format_matter_list(unblocked)} "
            f"— rerun with --yes",
            "conflict",
        )

    return {
        "matter": matter_id,
        "removed_edges": [list(edge) for edge in removed_edges],
        "unblocked": unblocked,
        "changed": True,
    }


def delete_matter(
    state_path, matter_id, *, cascade=False, confirmed=False, load=None,
    expected_revision=None,
):
    with state_transaction(
        state_path, require_exists=True, load=load,
        expected_revision=expected_revision,
    ) as draft:
        return _delete_matter_in_draft(
            draft, matter_id, cascade=cascade, confirmed=confirmed
        )


_GRAPH_OPERATION_FIELDS = {
    "create_matter": ({"id"}, {"id", "conditions"}),
    "set_condition": ({"matter_id", "index", "truth"}, {"matter_id", "index", "truth"}),
    "add_condition": ({"matter_id", "label"}, {"matter_id", "label", "truth"}),
    "edit_condition": ({"matter_id", "index", "label"}, {"matter_id", "index", "label"}),
    "delete_condition": ({"matter_id", "index"}, {"matter_id", "index", "confirmed"}),
    "delete_matter": ({"matter_id"}, {"matter_id", "cascade", "confirmed"}),
    "add_dependency": ({"source", "target"}, {"source", "target"}),
    "remove_dependency": ({"source", "target"}, {"source", "target"}),
}


def _require_graph_operation_payload(operation, payload):
    """Validate the strict public operation shape, before graph mutation.

    Legacy web and CLI entry points retain their existing coercions and
    aliases. This contract accepts only the explicitly named typed fields;
    all actual graph rules remain in the helpers shared by both routes.
    """

    if not isinstance(operation, str) or operation not in _GRAPH_OPERATION_FIELDS:
        raise RuleError("unknown graph operation")
    if not isinstance(payload, dict):
        raise RuleError("graph operation payload must be an object")
    required, allowed = _GRAPH_OPERATION_FIELDS[operation]
    if set(payload) - allowed:
        raise RuleError("graph operation payload contains unsupported fields")
    if required - set(payload):
        raise RuleError("graph operation payload is missing required fields")
    for field in ("id", "matter_id", "source", "target"):
        if field in payload:
            if not isinstance(payload[field], str):
                raise RuleError(f"{field} must be a string")
            require_matter_id_syntax(payload[field])
    if "index" in payload:
        if type(payload["index"]) is not int or payload["index"] < 0:
            raise RuleError("index must be a nonnegative integer")
    for field in ("truth", "cascade", "confirmed"):
        if field in payload and type(payload[field]) is not bool:
            raise RuleError(f"{field} must be a boolean")
    if "label" in payload and not isinstance(payload["label"], str):
        raise RuleError("label must be a string")
    if "conditions" in payload:
        if not isinstance(payload["conditions"], list):
            raise RuleError("conditions must be a list")
        for condition in payload["conditions"]:
            if not isinstance(condition, dict) or set(condition) - {"label", "truth"}:
                raise RuleError("conditions must be objects containing only label and truth")
            if not isinstance(condition.get("label"), str):
                raise RuleError("condition label must be a string")
            require_condition_truth(condition.get("truth", False))


def apply_graph_operation(draft, operation, payload):
    """Apply a validated operation in memory, using the file-backed rules.

    This function performs no I/O and knows nothing about accounts or SQL.
    The caller owns the enclosing persistence transaction and its permission
    and expected-revision checks. The supplied draft is left unchanged when
    a rule rejects the operation, including a refused destructive change.

    Input and returned condition indexes are 0-based. A fresh index is built
    for each operation; edge removal alone may repair a pre-existing cycle
    without trying to derive values from the still-broken graph.
    """

    if not isinstance(draft, StateDraft):
        raise RuleError("a StateDraft is required")
    _require_graph_operation_payload(operation, payload)
    before = copy.deepcopy(draft.as_tuple())
    staged = StateDraft(None, *copy.deepcopy(before))
    if operation != "remove_dependency":
        staged.index = require_acyclic_index(*staged.as_tuple())

    if operation == "create_matter":
        result = _create_matter_in_draft(staged, payload)
    elif operation == "add_dependency":
        result = _add_dependency_in_draft(staged, payload)
    elif operation == "remove_dependency":
        result = _remove_dependency_in_draft(staged, payload)
    else:
        matter_id = payload["matter_id"]
        if operation == "delete_matter":
            result = _delete_matter_in_draft(
                staged, matter_id, cascade=payload.get("cascade", False),
                confirmed=payload.get("confirmed", False),
            )
        elif operation == "delete_condition":
            result = _delete_condition_in_draft(
                staged, matter_id, str(payload["index"] + 1),
                confirmed=payload.get("confirmed", False),
            )
            result["index"] = result.pop("position") - 1
        else:
            update = {key: value for key, value in payload.items() if key != "matter_id"}
            result = _update_conditions_in_draft(staged, matter_id, update)
            result["index"] = (
                len(staged.conditions[matter_id]) - 1
                if operation == "add_condition" else payload["index"]
            )

    changed = staged.as_tuple() != before
    # Preserve the identity of the primitive containers, as file loader
    # callbacks and other transaction owners can retain references to them.
    draft.matters.clear()
    draft.matters.update(staged.matters)
    draft.conditions.clear()
    draft.conditions.update(staged.conditions)
    draft.dependencies.clear()
    draft.dependencies.update(staged.dependencies)
    draft.index = None  # An index of the old snapshot must never survive a write.
    return {"operation": operation, **result, "changed": changed}


# ---------------------------------------------------------------------------
# Read helpers -- no lock, no index, no writes
# ---------------------------------------------------------------------------


def describe_matter(state_path, matter_id):
    """Stored facts about one matter. No derived resolved/actionable status.

    ``index`` is **0-based**, matching the stored list position and the web
    API payload field. The CLI ``condition-ref`` and the ``show`` text output
    are 1-based; that split is deliberate (machine versus human) and must not
    be papered over.
    """

    path = resolve_state_path(state_path)
    matters, conditions, dependencies = load_state_or_rule_error(path)
    require_matter(matter_id, matters)
    return {
        "id": matter_id,
        "revision": state_revision(matters, conditions, dependencies),
        "conditions": [
            {
                "index": position,
                "label": condition["label"],
                "truth": condition_truth(condition),
            }
            for position, condition in enumerate(conditions.get(matter_id, []))
        ],
        "prerequisites": sorted(matter_prerequisites(matter_id, dependencies)),
        "dependents": sorted(matter_dependents(matter_id, dependencies)),
    }


def list_matters(state_path):
    path = resolve_state_path(state_path)
    matters, _conditions, _dependencies = load_state_or_rule_error(path)
    return sorted(matters)
