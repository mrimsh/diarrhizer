"""Explicit participant and voice-profile edits within one results library."""

from contextlib import ExitStack
from pathlib import Path

from diarrhizer.artifacts import job_write_lock
from diarrhizer.projects import (
    PROJECT_FILE,
    TEAM_FILE,
    list_scopes,
    read_config,
    save_scope,
    scope_file,
)
from diarrhizer.utils import write_json_atomic


# [SEMANTIC-BEGIN] LIBRARY:MEMBERS
# @purpose: Manage names with their complete voice profiles independently of historical job names
# @description: Use the current library, marked projects and teams only. Check snapshots under
#   shared locks. Conflicting profiles block the whole batch. Copy before removing, and restore
#   destination settings if the second write fails. Each individual scope write is atomic.
# @inputs: library, source, selected names, destination or requested profile change
# @outputs: scope menu, editable roster snapshot or completed edit
# @sideEffects: Explicit actions write scope markers and lock files only
# @errors: ValueError for conflicts/stale selections, RuntimeError if busy, OSError for I/O
# @see: LIBRARY:SCOPES, VOICE:PROFILES, ARTIFACTS:WRITE_LOCK
def library_root(scope: Path) -> Path:
    marker = scope_file(scope).name
    if marker == TEAM_FILE:
        return scope.parent.parent
    return scope.parent if marker == PROJECT_FILE else scope


def member_scopes(root: Path) -> dict[Path, str]:
    scopes = {root: "Без проекта"}
    for name in list_scopes(root):
        project = root / name
        scopes[project] = f"Проект · {name}"
        for team in list_scopes(project, teams=True):
            scopes[project / team] = f"{name}  /  {team}"
    return scopes


def roster(scope: Path) -> tuple[list[str], dict]:
    data = read_config(scope_file(scope))
    names = data.get("participants", [])
    profiles = data.get("voice_profiles", {})
    if (not isinstance(names, list) or not isinstance(profiles, dict)
            or any(not isinstance(n, str) or not n.strip() for n in [*names, *profiles])):
        raise ValueError("Повреждён список участников или голосовых профилей.")
    return sorted(set(names).union(profiles), key=str.casefold), profiles


def _checked(scope, expected):
    names, profiles = roster(scope)
    if expected is not None and expected != (names, profiles):
        raise ValueError("Список участников изменился. Обновите его и повторите действие.")
    return names, profiles


def edit_member(scope: Path, name: str, *, rename: str | None = None, sample: str | None = None,
                clear: bool = False, remove: bool = False, expected=None) -> None:
    """Add a member by default. Otherwise perform a single explicit edit."""
    name = name.strip()
    with job_write_lock(scope):
        names, profiles = _checked(scope, expected)
        if not scope.is_dir() or not name:
            raise ValueError("Проверьте папку и имя участника.")
        if (rename is not None or sample is not None or clear or remove) and name not in names:
            raise ValueError("Участник больше не существует.")
        if remove or clear:
            profiles.pop(name, None)
            if remove:
                names.remove(name)
        elif sample is not None:
            profile = profiles.get(name)
            if not isinstance(profile, dict) or not isinstance(profile.get("samples"), dict) or sample not in profile["samples"]:
                raise ValueError("Образец больше недоступен.")
            del profile["samples"][sample]
            if isinstance(profile.get("details"), dict):
                profile["details"].pop(sample, None)
            if not profile["samples"]:
                del profiles[name]
        else:
            new = name if rename is None else rename.strip()
            if not new or any(p.casefold() == new.casefold() and (rename is None or p != name) for p in names):
                raise ValueError("Введите непустое имя, которого ещё нет в этом списке.")
            if rename is not None:
                names.remove(name)
                if name in profiles:
                    profiles[new] = profiles.pop(name)
            names.append(new)
        save_scope(scope, {"participants": names, "voice_profiles": profiles})


def transfer_members(root: Path, source: Path, destination: Path, names: list[str], *,
                     move: bool = False, expected=None) -> None:
    selected = set(names)
    if not selected or source.resolve() == destination.resolve():
        raise ValueError("Выберите участников и другую папку назначения.")
    if not {source, destination}.issubset(member_scopes(root)):
        raise ValueError("Выберите существующий проект или команду этой библиотеки.")
    with ExitStack() as stack:
        for path in sorted((source, destination)):
            stack.enter_context(job_write_lock(path))
        if not {source, destination}.issubset(member_scopes(root)):
            raise ValueError("Проект или команда больше не доступны.")
        people, profiles = _checked(source, expected)
        if not selected.issubset(people):
            raise ValueError("Один из выбранных участников больше не существует.")
        target, receiving = roster(destination)
        marker = scope_file(destination)
        original = read_config(marker) if marker.exists() else None
        taken = {p.casefold(): p for p in target}
        for name in sorted(selected):
            other = taken.get(name.casefold())
            if other and (other != name or (name in profiles and name in receiving
                                            and profiles[name] != receiving[name])):
                raise ValueError(f"В месте назначения уже есть «{other}». Переименуйте участника "
                                 "или исключите его из выбора. Список не изменён.")
            taken[name.casefold()] = name
            if name in profiles:
                receiving[name] = profiles[name]
        save_scope(destination, {"participants": sorted(set(target) | selected, key=str.casefold),
                                 "voice_profiles": receiving})
        if not move:
            return
        try:
            save_scope(source, {"participants": [p for p in people if p not in selected],
                                "voice_profiles": {p: v for p, v in profiles.items() if p not in selected}})
        except Exception:
            if original is None:
                marker.unlink(missing_ok=True)
            else:
                write_json_atomic(marker, original)
            raise
# [SEMANTIC-END] LIBRARY:MEMBERS
