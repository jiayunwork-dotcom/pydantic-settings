from __future__ import annotations as _annotations

import asyncio
import inspect
import threading
import warnings
from argparse import Namespace
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, ClassVar, Literal, TypeVar

from pydantic import ConfigDict, SecretStr, ValidationError
from pydantic._internal._config import config_keys
from pydantic._internal._signature import _field_name_for_signature
from pydantic._internal._utils import deep_update, is_model_class
from pydantic.dataclasses import is_pydantic_dataclass
from pydantic.main import BaseModel

from .exceptions import SettingsError
from .sources import (
    ENV_FILE_SENTINEL,
    CliSettingsSource,
    DefaultSettingsSource,
    DotEnvSettingsSource,
    DotenvType,
    EnvSettingsSource,
    InitSettingsSource,
    JsonConfigSettingsSource,
    PathType,
    PydanticBaseSettingsSource,
    PydanticModel,
    PyprojectTomlConfigSettingsSource,
    SecretsSettingsSource,
    TomlConfigSettingsSource,
    YamlConfigSettingsSource,
    get_subcommand,
)
from .sources.utils import (
    _get_alias_names,
    _strip_annotated,
    _validate_private_diagnostics,
)
from .utils import _lenient_issubclass

T = TypeVar('T')

#: Config value that disables atomic same-source grouping.
SAME_SOURCE_FIELDS_DISABLED: tuple[str, ...] = ()


def _validate_same_source_fields(settings_cls: type[BaseSettings]) -> tuple[str, ...] | None:
    """
    Validate the ``same_source_fields`` config for a settings class.

    Returns the tuple of group field names when the feature is enabled, or ``None``
    when it is omitted or set to an empty tuple. Raises ``SettingsError`` for any
    invalid configuration.
    """
    raw = settings_cls.model_config.get('same_source_fields')
    if raw is None or raw == SAME_SOURCE_FIELDS_DISABLED:
        return None

    if not isinstance(raw, tuple):
        raise SettingsError(
            f'Invalid `same_source_fields` for {settings_cls.__name__}: expected a tuple of '
            f'field names containing at least two distinct entries, got {type(raw).__name__!r}.'
        )

    group_fields = raw
    if len(group_fields) < 2 or len(set(group_fields)) < 2:
        raise SettingsError(
            f'Invalid `same_source_fields` for {settings_cls.__name__}: the tuple must contain '
            f'at least two distinct field names, got {group_fields!r}.'
        )

    for field_name in group_fields:
        if not isinstance(field_name, str):
            raise SettingsError(
                f'Invalid `same_source_fields` for {settings_cls.__name__}: every entry must be a '
                f'field name string, got {field_name!r} ({type(field_name).__name__}).'
            )

        field_info = settings_cls.model_fields.get(field_name)
        if field_info is None:
            raise SettingsError(
                f'Invalid `same_source_fields` for {settings_cls.__name__}: {field_name!r} is not '
                f'a top-level field of the settings model.'
            )

        if field_info.alias is not None or field_info.validation_alias is not None:
            raise SettingsError(
                f'Invalid `same_source_fields` for {settings_cls.__name__}: field {field_name!r} '
                f'must not define an alias (alias={field_info.alias!r}, '
                f'validation_alias={field_info.validation_alias!r}).'
            )

        if not field_info.is_required():
            raise SettingsError(
                f'Invalid `same_source_fields` for {settings_cls.__name__}: field {field_name!r} '
                f'must not have a default value.'
            )

        annotation = _strip_annotated(field_info.annotation)
        if annotation is not str and not _lenient_issubclass(annotation, SecretStr):
            raise SettingsError(
                f'Invalid `same_source_fields` for {settings_cls.__name__}: field {field_name!r} '
                f'must be annotated as `str` or `SecretStr`, got {field_info.annotation!r}.'
            )

    return group_fields


def _usable_same_source_group(candidate: Mapping[str, Any], group_fields: tuple[str, ...]) -> dict[str, str] | None:
    """
    Return the group values from an input mapping when the input supplies every group
    field as a non-empty string, otherwise ``None``.
    """
    group_values: dict[str, str] = {}
    for field_name in group_fields:
        value = candidate.get(field_name)
        if not isinstance(value, str) or value == '':
            return None
        group_values[field_name] = value
    return group_values


def _iter_same_source_group_candidates(
    source: object, source_state: dict[str, Any], group_fields: tuple[str, ...]
) -> list[dict[str, Any]]:
    """
    Return the group mappings of every independent input contributed by ``source``,
    ordered from highest priority to lowest.

    Ordinary sources (init, environment, CLI and custom sources) contribute their
    single ``__call__`` return value. Multi-file / multi-directory built-in sources
    split their inputs via ``_same_source_group_inputs``.
    """
    if isinstance(source, PydanticBaseSettingsSource):
        return source._same_source_group_inputs(group_fields, source_state)
    return [source_state]


def _merge_settings_sources(
    sources: tuple[Any, ...],
    same_source_group: tuple[str, ...] | None,
    settings_cls_name: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Walk the configured sources in priority order, merge their field values and
    resolve the atomic same-source group.

    Returns the merged state (with the winning group injected) and the defaults
    contributed by ``DefaultSettingsSource``. When grouping is enabled and no input
    supplies the whole group as non-empty strings, raises ``SettingsError``.
    """
    state: dict[str, Any] = {}
    defaults: dict[str, Any] = {}
    states: dict[str, dict[str, Any]] = {}
    # The single winning group, resolved atomically from the highest-priority usable
    # input encountered while walking sources in priority order.
    selected_group: dict[str, str] | None = None
    group_fields = same_source_group

    for source in sources:
        if isinstance(source, PydanticBaseSettingsSource):
            source._set_current_state(state)
            source._set_settings_sources_data(states)

        source_name = source.__name__ if hasattr(source, '__name__') else type(source).__name__
        source_state = source()

        if isinstance(source, DefaultSettingsSource):
            defaults = source_state

        if group_fields is None:
            states[source_name] = source_state
            state = deep_update(source_state, state)
            continue

        # Group fields never appear in the per-source data exposed to custom sources
        # (`settings_sources_data`); they are resolved as one unit below.
        states[source_name] = {key: value for key, value in source_state.items() if key not in group_fields}

        if selected_group is None:
            for candidate in _iter_same_source_group_candidates(source, source_state, group_fields):
                group_values = _usable_same_source_group(candidate, group_fields)
                if group_values is not None:
                    selected_group = group_values
                    break

        # Merge all non-group fields with the usual per-field precedence. Group keys
        # are excluded so the group fields can never be mixed across inputs.
        source_merge_state = {key: value for key, value in source_state.items() if key not in group_fields}
        state = deep_update(source_merge_state, state)
        if selected_group is not None:
            # The winning group is present in the aggregated state seen by the model
            # and by every later source via `current_state`.
            state.update(selected_group)

    if group_fields is not None and selected_group is None:
        raise SettingsError(
            f'`same_source_fields={group_fields!r}` could not be resolved for {settings_cls_name}: '
            f'no settings input provided all of the group fields with non-empty string values. Each of '
            f'the constructor arguments, the process environment, the CLI arguments, every custom '
            f'source return value, every `.env` file and every secrets directory is considered as a '
            f'separate input, and the whole group must come from one input.'
        )

    return state, defaults


class SettingsConfigDict(ConfigDict, total=False):
    case_sensitive: bool
    nested_model_default_partial_update: bool | None
    env_prefix: str
    env_file: DotenvType | None
    env_file_encoding: str | None
    env_ignore_empty: bool
    env_nested_delimiter: str | None
    env_nested_max_split: int | None
    env_parse_none_str: str | None
    env_parse_enums: bool | None
    cli_prog_name: str | None
    cli_parse_args: bool | list[str] | tuple[str, ...] | None
    cli_parse_none_str: str | None
    cli_hide_none_type: bool
    cli_avoid_json: bool
    cli_enforce_required: bool
    cli_use_class_docs_for_groups: bool
    cli_exit_on_error: bool
    cli_prefix: str
    cli_flag_prefix_char: str
    cli_implicit_flags: bool | None
    cli_ignore_unknown_args: bool | None
    cli_kebab_case: bool | Literal['all', 'no_enums'] | None
    cli_shortcuts: Mapping[str, str | list[str]] | None
    secrets_dir: PathType | None
    json_file: PathType | None
    json_file_encoding: str | None
    yaml_file: PathType | None
    yaml_file_encoding: str | None
    yaml_config_section: str | None
    """
    Specifies the top-level key in a YAML file from which to load the settings.
    If provided, the settings will be loaded from the nested section under this key.
    This is useful when the YAML file contains multiple configuration sections
    and you only want to load a specific subset into your settings model.
    """

    pyproject_toml_depth: int
    """
    Number of levels **up** from the current working directory to attempt to find a pyproject.toml
    file.

    This is only used when a pyproject.toml file is not found in the current working directory.
    """

    pyproject_toml_table_header: tuple[str, ...]
    """
    Header of the TOML table within a pyproject.toml file to use when filling variables.
    This is supplied as a `tuple[str, ...]` instead of a `str` to accommodate for headers
    containing a `.`.

    For example, `toml_table_header = ("tool", "my.tool", "foo")` can be used to fill variable
    values from a table with header `[tool."my.tool".foo]`.

    To use the root table, exclude this config setting or provide an empty tuple.
    """

    toml_file: PathType | None
    enable_decoding: bool
    same_source_fields: tuple[str, ...]
    """
    Names of top-level fields that must be read together as one atomic group from a
    single settings input.

    For example, ``same_source_fields=('account', 'token')`` makes every construction
    take ``account`` and ``token`` from the same input (one ``__init__`` kwargs mapping,
    the process environment, one ``.env`` file, one secrets directory, the CLI arguments,
    or one custom source return value). An input is usable only when it provides every
    group field with a non-empty string value; the group is then taken wholesale from the
    highest-priority usable input and the fields are never merged across inputs.

    Omit the setting or pass an empty tuple (``()``) to keep the default per-field
    merging behaviour. Every configured name must be a distinct top-level ``str`` or
    ``SecretStr`` field without an alias and without a default value; otherwise
    construction raises ``SettingsError``.
    """
    private_diagnostics: tuple[str, ...]
    """
    Names of top-level fields whose values must never appear in CLI help text, parser
    error output or validation error diagnostics.

    For example, ``private_diagnostics=('token',)`` keeps the field's argument name,
    alias, original description and required state in the ``--help`` output, but shows
    ``VALUE`` as its metavar and omits generated default values and literal choices.
    Built-in CLI parser failures are reported with a static message and the usage line
    only, never echoing ``argv``. Model ``ValidationError`` failures are converted into a
    ``SettingsError`` whose ``issues`` attribute only carries ``(field, kind)`` pairs.

    Omit the setting or pass an empty tuple (``()``) to keep the default behaviour.
    Every configured name must be a distinct top-level ``str``, ``SecretStr`` or
    string-only ``Literal`` field without an alias or with a single string validation
    alias. When enabled, only the built-in CLI source is supported: passing a custom
    ``CliSettingsSource`` raises ``SettingsError``.
    """


# Extend `config_keys` by pydantic settings config keys to
# support setting config through class kwargs.
# Pydantic uses `config_keys` in `pydantic._internal._config.ConfigWrapper.for_model`
# to extract config keys from model kwargs, So, by adding pydantic settings keys to
# `config_keys`, they will be considered as valid config keys and will be collected
# by Pydantic.
config_keys |= set(SettingsConfigDict.__annotations__.keys())


class BaseSettings(BaseModel):
    """
    Base class for settings, allowing values to be overridden by environment variables.

    This is useful in production for secrets you do not wish to save in code, it plays nicely with docker(-compose),
    Heroku and any 12 factor app design.

    All the below attributes can be set via `model_config`.

    Args:
        _case_sensitive: Whether environment and CLI variable names should be read with case-sensitivity.
            Defaults to `None`.
        _nested_model_default_partial_update: Whether to allow partial updates on nested model default object fields.
            Defaults to `False`.
        _env_prefix: Prefix for all environment variables. Defaults to `None`.
        _env_file: The env file(s) to load settings values from. Defaults to `Path('')`, which
            means that the value from `model_config['env_file']` should be used. You can also pass
            `None` to indicate that environment variables should not be loaded from an env file.
        _env_file_encoding: The env file encoding, e.g. `'latin-1'`. Defaults to `None`.
        _env_ignore_empty: Ignore environment variables where the value is an empty string. Default to `False`.
        _env_nested_delimiter: The nested env values delimiter. Defaults to `None`.
        _env_nested_max_split: The nested env values maximum nesting. Defaults to `None`, which means no limit.
        _env_parse_none_str: The env string value that should be parsed (e.g. "null", "void", "None", etc.)
            into `None` type(None). Defaults to `None` type(None), which means no parsing should occur.
        _env_parse_enums: Parse enum field names to values. Defaults to `None.`, which means no parsing should occur.
        _cli_prog_name: The CLI program name to display in help text. Defaults to `None` if _cli_parse_args is `None`.
            Otherwise, defaults to sys.argv[0].
        _cli_parse_args: The list of CLI arguments to parse. Defaults to None.
            If set to `True`, defaults to sys.argv[1:].
        _cli_settings_source: Override the default CLI settings source with a user defined instance. Defaults to None.
        _cli_parse_none_str: The CLI string value that should be parsed (e.g. "null", "void", "None", etc.) into
            `None` type(None). Defaults to _env_parse_none_str value if set. Otherwise, defaults to "null" if
            _cli_avoid_json is `False`, and "None" if _cli_avoid_json is `True`.
        _cli_hide_none_type: Hide `None` values in CLI help text. Defaults to `False`.
        _cli_avoid_json: Avoid complex JSON objects in CLI help text. Defaults to `False`.
        _cli_enforce_required: Enforce required fields at the CLI. Defaults to `False`.
        _cli_use_class_docs_for_groups: Use class docstrings in CLI group help text instead of field descriptions.
            Defaults to `False`.
        _cli_exit_on_error: Determines whether or not the internal parser exits with error info when an error occurs.
            Defaults to `True`.
        _cli_prefix: The root parser command line arguments prefix. Defaults to "".
        _cli_flag_prefix_char: The flag prefix character to use for CLI optional arguments. Defaults to '-'.
        _cli_implicit_flags: Whether `bool` fields should be implicitly converted into CLI boolean flags.
            (e.g. --flag, --no-flag). Defaults to `False`.
        _cli_ignore_unknown_args: Whether to ignore unknown CLI args and parse only known ones. Defaults to `False`.
        _cli_kebab_case: CLI args use kebab case. Defaults to `False`.
        _cli_shortcuts: Mapping of target field name to alias names. Defaults to `None`.
        _secrets_dir: The secret files directory or a sequence of directories. Defaults to `None`.
    """

    def __init__(
        __pydantic_self__,
        _case_sensitive: bool | None = None,
        _nested_model_default_partial_update: bool | None = None,
        _env_prefix: str | None = None,
        _env_file: DotenvType | None = ENV_FILE_SENTINEL,
        _env_file_encoding: str | None = None,
        _env_ignore_empty: bool | None = None,
        _env_nested_delimiter: str | None = None,
        _env_nested_max_split: int | None = None,
        _env_parse_none_str: str | None = None,
        _env_parse_enums: bool | None = None,
        _cli_prog_name: str | None = None,
        _cli_parse_args: bool | list[str] | tuple[str, ...] | None = None,
        _cli_settings_source: CliSettingsSource[Any] | None = None,
        _cli_parse_none_str: str | None = None,
        _cli_hide_none_type: bool | None = None,
        _cli_avoid_json: bool | None = None,
        _cli_enforce_required: bool | None = None,
        _cli_use_class_docs_for_groups: bool | None = None,
        _cli_exit_on_error: bool | None = None,
        _cli_prefix: str | None = None,
        _cli_flag_prefix_char: str | None = None,
        _cli_implicit_flags: bool | None = None,
        _cli_ignore_unknown_args: bool | None = None,
        _cli_kebab_case: bool | Literal['all', 'no_enums'] | None = None,
        _cli_shortcuts: Mapping[str, str | list[str]] | None = None,
        _secrets_dir: PathType | None = None,
        **values: Any,
    ) -> None:
        private_diagnostics_enabled = bool(__pydantic_self__.model_config.get('private_diagnostics'))
        try:
            super().__init__(
                **__pydantic_self__._settings_build_values(
                    values,
                    _case_sensitive=_case_sensitive,
                    _nested_model_default_partial_update=_nested_model_default_partial_update,
                    _env_prefix=_env_prefix,
                    _env_file=_env_file,
                    _env_file_encoding=_env_file_encoding,
                    _env_ignore_empty=_env_ignore_empty,
                    _env_nested_delimiter=_env_nested_delimiter,
                    _env_nested_max_split=_env_nested_max_split,
                    _env_parse_none_str=_env_parse_none_str,
                    _env_parse_enums=_env_parse_enums,
                    _cli_prog_name=_cli_prog_name,
                    _cli_parse_args=_cli_parse_args,
                    _cli_settings_source=_cli_settings_source,
                    _cli_parse_none_str=_cli_parse_none_str,
                    _cli_hide_none_type=_cli_hide_none_type,
                    _cli_avoid_json=_cli_avoid_json,
                    _cli_enforce_required=_cli_enforce_required,
                    _cli_use_class_docs_for_groups=_cli_use_class_docs_for_groups,
                    _cli_exit_on_error=_cli_exit_on_error,
                    _cli_prefix=_cli_prefix,
                    _cli_flag_prefix_char=_cli_flag_prefix_char,
                    _cli_implicit_flags=_cli_implicit_flags,
                    _cli_ignore_unknown_args=_cli_ignore_unknown_args,
                    _cli_kebab_case=_cli_kebab_case,
                    _cli_shortcuts=_cli_shortcuts,
                    _secrets_dir=_secrets_dir,
                )
            )
        except ValidationError as error:
            if not private_diagnostics_enabled:
                raise
            # Convert the validation error into a redacted SettingsError without
            # keeping the original exception (and its input values) in the chain.
            settings_error = __pydantic_self__._settings_private_validation_error(__pydantic_self__.__class__, error)
            settings_error.__suppress_context__ = True
            raise settings_error from None

    @staticmethod
    def _settings_private_validation_error(settings_cls: type[BaseSettings], error: ValidationError) -> SettingsError:
        """
        Convert a model ``ValidationError`` into a ``SettingsError`` that only exposes
        ``(field, kind)`` diagnostics, never the input values or validator messages.
        """
        # Resolve the first loc entry back to a top-level field name: first by field
        # name, then by the unique string validation aliases; anything unresolvable
        # (alias paths, nested model names, etc.) becomes ``None``. String validation
        # aliases are guaranteed unique by the configuration validation.
        alias_to_field: dict[str, str] = {
            field_info.validation_alias: field_name
            for field_name, field_info in settings_cls.model_fields.items()
            if isinstance(field_info.validation_alias, str)
        }

        issues: list[tuple[str | None, str]] = []
        for entry in error.errors():
            loc = entry.get('loc') or ()
            first = loc[0] if loc else None
            if isinstance(first, str):
                field = first if first in settings_cls.model_fields else alias_to_field.get(first)
            else:
                field = None
            kind = 'missing' if entry.get('type') == 'missing' else 'invalid'
            issues.append((field, kind))

        return SettingsError(
            f'Settings validation failed for {settings_cls.__name__} with {len(issues)} issue(s).',
            issues=issues,
        )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """
        Define the sources and their order for loading the settings values.

        Args:
            settings_cls: The Settings class.
            init_settings: The `InitSettingsSource` instance.
            env_settings: The `EnvSettingsSource` instance.
            dotenv_settings: The `DotEnvSettingsSource` instance.
            file_secret_settings: The `SecretsSettingsSource` instance.

        Returns:
            A tuple containing the sources and their order for loading the settings values.
        """
        return init_settings, env_settings, dotenv_settings, file_secret_settings

    def _settings_build_values(
        self,
        init_kwargs: dict[str, Any],
        _case_sensitive: bool | None = None,
        _nested_model_default_partial_update: bool | None = None,
        _env_prefix: str | None = None,
        _env_file: DotenvType | None = None,
        _env_file_encoding: str | None = None,
        _env_ignore_empty: bool | None = None,
        _env_nested_delimiter: str | None = None,
        _env_nested_max_split: int | None = None,
        _env_parse_none_str: str | None = None,
        _env_parse_enums: bool | None = None,
        _cli_prog_name: str | None = None,
        _cli_parse_args: bool | list[str] | tuple[str, ...] | None = None,
        _cli_settings_source: CliSettingsSource[Any] | None = None,
        _cli_parse_none_str: str | None = None,
        _cli_hide_none_type: bool | None = None,
        _cli_avoid_json: bool | None = None,
        _cli_enforce_required: bool | None = None,
        _cli_use_class_docs_for_groups: bool | None = None,
        _cli_exit_on_error: bool | None = None,
        _cli_prefix: str | None = None,
        _cli_flag_prefix_char: str | None = None,
        _cli_implicit_flags: bool | None = None,
        _cli_ignore_unknown_args: bool | None = None,
        _cli_kebab_case: bool | Literal['all', 'no_enums'] | None = None,
        _cli_shortcuts: Mapping[str, str | list[str]] | None = None,
        _secrets_dir: PathType | None = None,
    ) -> dict[str, Any]:
        # Determine settings config values
        case_sensitive = _case_sensitive if _case_sensitive is not None else self.model_config.get('case_sensitive')
        env_prefix = _env_prefix if _env_prefix is not None else self.model_config.get('env_prefix')
        nested_model_default_partial_update = (
            _nested_model_default_partial_update
            if _nested_model_default_partial_update is not None
            else self.model_config.get('nested_model_default_partial_update')
        )
        env_file = _env_file if _env_file != ENV_FILE_SENTINEL else self.model_config.get('env_file')
        env_file_encoding = (
            _env_file_encoding if _env_file_encoding is not None else self.model_config.get('env_file_encoding')
        )
        env_ignore_empty = (
            _env_ignore_empty if _env_ignore_empty is not None else self.model_config.get('env_ignore_empty')
        )
        env_nested_delimiter = (
            _env_nested_delimiter
            if _env_nested_delimiter is not None
            else self.model_config.get('env_nested_delimiter')
        )
        env_nested_max_split = (
            _env_nested_max_split
            if _env_nested_max_split is not None
            else self.model_config.get('env_nested_max_split')
        )
        env_parse_none_str = (
            _env_parse_none_str if _env_parse_none_str is not None else self.model_config.get('env_parse_none_str')
        )
        env_parse_enums = _env_parse_enums if _env_parse_enums is not None else self.model_config.get('env_parse_enums')

        cli_prog_name = _cli_prog_name if _cli_prog_name is not None else self.model_config.get('cli_prog_name')
        cli_parse_args = _cli_parse_args if _cli_parse_args is not None else self.model_config.get('cli_parse_args')
        cli_settings_source = (
            _cli_settings_source if _cli_settings_source is not None else self.model_config.get('cli_settings_source')
        )
        cli_parse_none_str = (
            _cli_parse_none_str if _cli_parse_none_str is not None else self.model_config.get('cli_parse_none_str')
        )
        cli_parse_none_str = cli_parse_none_str if not env_parse_none_str else env_parse_none_str
        cli_hide_none_type = (
            _cli_hide_none_type if _cli_hide_none_type is not None else self.model_config.get('cli_hide_none_type')
        )
        cli_avoid_json = _cli_avoid_json if _cli_avoid_json is not None else self.model_config.get('cli_avoid_json')
        cli_enforce_required = (
            _cli_enforce_required
            if _cli_enforce_required is not None
            else self.model_config.get('cli_enforce_required')
        )
        cli_use_class_docs_for_groups = (
            _cli_use_class_docs_for_groups
            if _cli_use_class_docs_for_groups is not None
            else self.model_config.get('cli_use_class_docs_for_groups')
        )
        cli_exit_on_error = (
            _cli_exit_on_error if _cli_exit_on_error is not None else self.model_config.get('cli_exit_on_error')
        )
        cli_prefix = _cli_prefix if _cli_prefix is not None else self.model_config.get('cli_prefix')
        cli_flag_prefix_char = (
            _cli_flag_prefix_char
            if _cli_flag_prefix_char is not None
            else self.model_config.get('cli_flag_prefix_char')
        )
        cli_implicit_flags = (
            _cli_implicit_flags if _cli_implicit_flags is not None else self.model_config.get('cli_implicit_flags')
        )
        cli_ignore_unknown_args = (
            _cli_ignore_unknown_args
            if _cli_ignore_unknown_args is not None
            else self.model_config.get('cli_ignore_unknown_args')
        )
        cli_kebab_case = _cli_kebab_case if _cli_kebab_case is not None else self.model_config.get('cli_kebab_case')
        cli_shortcuts = _cli_shortcuts if _cli_shortcuts is not None else self.model_config.get('cli_shortcuts')

        secrets_dir = _secrets_dir if _secrets_dir is not None else self.model_config.get('secrets_dir')

        # Validate the private diagnostics configuration before any source is built.
        private_diagnostics_fields = _validate_private_diagnostics(self.__class__)
        private_diagnostics_enabled = private_diagnostics_fields is not None

        # Configure built-in sources
        default_settings = DefaultSettingsSource(
            self.__class__, nested_model_default_partial_update=nested_model_default_partial_update
        )
        init_settings = InitSettingsSource(
            self.__class__,
            init_kwargs=init_kwargs,
            nested_model_default_partial_update=nested_model_default_partial_update,
        )
        env_settings = EnvSettingsSource(
            self.__class__,
            case_sensitive=case_sensitive,
            env_prefix=env_prefix,
            env_nested_delimiter=env_nested_delimiter,
            env_nested_max_split=env_nested_max_split,
            env_ignore_empty=env_ignore_empty,
            env_parse_none_str=env_parse_none_str,
            env_parse_enums=env_parse_enums,
        )
        dotenv_settings = DotEnvSettingsSource(
            self.__class__,
            env_file=env_file,
            env_file_encoding=env_file_encoding,
            case_sensitive=case_sensitive,
            env_prefix=env_prefix,
            env_nested_delimiter=env_nested_delimiter,
            env_nested_max_split=env_nested_max_split,
            env_ignore_empty=env_ignore_empty,
            env_parse_none_str=env_parse_none_str,
            env_parse_enums=env_parse_enums,
        )

        file_secret_settings = SecretsSettingsSource(
            self.__class__, secrets_dir=secrets_dir, case_sensitive=case_sensitive, env_prefix=env_prefix
        )
        # Provide a hook to set built-in sources priority and add / remove sources
        sources = self.settings_customise_sources(
            self.__class__,
            init_settings=init_settings,
            env_settings=env_settings,
            dotenv_settings=dotenv_settings,
            file_secret_settings=file_secret_settings,
        ) + (default_settings,)
        custom_cli_sources = [source for source in sources if isinstance(source, CliSettingsSource)]
        if not any(custom_cli_sources):
            if isinstance(cli_settings_source, CliSettingsSource):
                if private_diagnostics_enabled:
                    raise SettingsError(
                        '`private_diagnostics` is enabled, which only supports the built-in CLI source: pass '
                        'the CLI arguments through `cli_parse_args` / `CliApp.run` instead of supplying a '
                        'custom `CliSettingsSource`.'
                    )
                sources = (cli_settings_source,) + sources
            elif cli_parse_args is not None:
                cli_settings = CliSettingsSource[Any](
                    self.__class__,
                    cli_prog_name=cli_prog_name,
                    cli_parse_args=cli_parse_args,
                    cli_parse_none_str=cli_parse_none_str,
                    cli_hide_none_type=cli_hide_none_type,
                    cli_avoid_json=cli_avoid_json,
                    cli_enforce_required=cli_enforce_required,
                    cli_use_class_docs_for_groups=cli_use_class_docs_for_groups,
                    cli_exit_on_error=cli_exit_on_error,
                    cli_prefix=cli_prefix,
                    cli_flag_prefix_char=cli_flag_prefix_char,
                    cli_implicit_flags=cli_implicit_flags,
                    cli_ignore_unknown_args=cli_ignore_unknown_args,
                    cli_kebab_case=cli_kebab_case,
                    cli_shortcuts=cli_shortcuts,
                    case_sensitive=case_sensitive,
                )
                sources = (cli_settings,) + sources
        # We ensure that if command line arguments haven't been parsed yet, we do so.
        elif cli_parse_args not in (None, False) and not custom_cli_sources[0].env_vars:
            custom_cli_sources[0](args=cli_parse_args)  # type: ignore

        if private_diagnostics_enabled and custom_cli_sources:
            # A CliSettingsSource reached the sources through the customise-sources
            # hook; the built-in source is created below and never lands here.
            raise SettingsError(
                '`private_diagnostics` is enabled, which only supports the built-in CLI source: remove the '
                'custom `CliSettingsSource` from `settings_customise_sources` and pass the CLI arguments '
                'through `cli_parse_args` / `CliApp.run` instead.'
            )

        self._settings_warn_unused_config_keys(sources, self.model_config)

        same_source_group = _validate_same_source_fields(self.__class__)
        state, defaults = _merge_settings_sources(sources, same_source_group, self.__class__.__name__)

        # Strip any default values not explicity set before returning final state
        state = {key: val for key, val in state.items() if key not in defaults or defaults[key] != val}
        self._settings_restore_init_kwarg_names(self.__class__, init_kwargs, state)

        return state

    @staticmethod
    def _settings_restore_init_kwarg_names(
        settings_cls: type[BaseSettings], init_kwargs: dict[str, Any], state: dict[str, Any]
    ) -> None:
        """
        Restore the init_kwarg key names to the final merged state dictionary.
        """
        if init_kwargs and state:
            state_kwarg_names = set(state.keys())
            init_kwarg_names = set(init_kwargs.keys())
            for field_name, field_info in settings_cls.model_fields.items():
                alias_names, *_ = _get_alias_names(field_name, field_info)
                matchable_names = set(alias_names)
                include_name = settings_cls.model_config.get('populate_by_name', False)
                if include_name:
                    matchable_names.add(field_name)
                init_kwarg_name = init_kwarg_names & matchable_names
                state_kwarg_name = state_kwarg_names & matchable_names
                if init_kwarg_name and state_kwarg_name:
                    state[init_kwarg_name.pop()] = state.pop(state_kwarg_name.pop())

    @staticmethod
    def _settings_warn_unused_config_keys(sources: tuple[object, ...], model_config: SettingsConfigDict) -> None:
        """
        Warns if any values in model_config were set but the corresponding settings source has not been initialised.

        The list alternative sources and their config keys can be found here:
        https://docs.pydantic.dev/latest/concepts/pydantic_settings/#other-settings-source

        Args:
            sources: The tuple of configured sources
            model_config: The model config to check for unused config keys
        """

        def warn_if_not_used(source_type: type[PydanticBaseSettingsSource], keys: tuple[str, ...]) -> None:
            if not any(isinstance(source, source_type) for source in sources):
                for key in keys:
                    if model_config.get(key) is not None:
                        warnings.warn(
                            f'Config key `{key}` is set in model_config but will be ignored because no '
                            f'{source_type.__name__} source is configured. To use this config key, add a '
                            f'{source_type.__name__} source to the settings sources via the '
                            'settings_customise_sources hook.',
                            UserWarning,
                            stacklevel=3,
                        )

        warn_if_not_used(JsonConfigSettingsSource, ('json_file', 'json_file_encoding'))
        warn_if_not_used(PyprojectTomlConfigSettingsSource, ('pyproject_toml_depth', 'pyproject_toml_table_header'))
        warn_if_not_used(TomlConfigSettingsSource, ('toml_file',))
        warn_if_not_used(YamlConfigSettingsSource, ('yaml_file', 'yaml_file_encoding', 'yaml_config_section'))

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        extra='forbid',
        arbitrary_types_allowed=True,
        validate_default=True,
        case_sensitive=False,
        env_prefix='',
        nested_model_default_partial_update=False,
        env_file=None,
        env_file_encoding=None,
        env_ignore_empty=False,
        env_nested_delimiter=None,
        env_nested_max_split=None,
        env_parse_none_str=None,
        env_parse_enums=None,
        cli_prog_name=None,
        cli_parse_args=None,
        cli_parse_none_str=None,
        cli_hide_none_type=False,
        cli_avoid_json=False,
        cli_enforce_required=False,
        cli_use_class_docs_for_groups=False,
        cli_exit_on_error=True,
        cli_prefix='',
        cli_flag_prefix_char='-',
        cli_implicit_flags=False,
        cli_ignore_unknown_args=False,
        cli_kebab_case=False,
        cli_shortcuts=None,
        json_file=None,
        json_file_encoding=None,
        yaml_file=None,
        yaml_file_encoding=None,
        yaml_config_section=None,
        toml_file=None,
        secrets_dir=None,
        protected_namespaces=('model_validate', 'model_dump', 'settings_customise_sources'),
        enable_decoding=True,
        same_source_fields=(),
        private_diagnostics=(),
    )


class CliApp:
    """
    A utility class for running Pydantic `BaseSettings`, `BaseModel`, or `pydantic.dataclasses.dataclass` as
    CLI applications.
    """

    @staticmethod
    def _get_base_settings_cls(model_cls: type[Any]) -> type[BaseSettings]:
        if issubclass(model_cls, BaseSettings):
            return model_cls

        class CliAppBaseSettings(BaseSettings, model_cls):  # type: ignore
            __doc__ = model_cls.__doc__
            model_config = SettingsConfigDict(
                nested_model_default_partial_update=True,
                case_sensitive=True,
                cli_hide_none_type=True,
                cli_avoid_json=True,
                cli_enforce_required=True,
                cli_implicit_flags=True,
                cli_kebab_case=True,
            )

        return CliAppBaseSettings

    @staticmethod
    def _run_cli_cmd(model: Any, cli_cmd_method_name: str, is_required: bool) -> Any:
        command = getattr(type(model), cli_cmd_method_name, None)
        if command is None:
            if is_required:
                raise SettingsError(f'Error: {type(model).__name__} class is missing {cli_cmd_method_name} entrypoint')
            return model

        # If the method is asynchronous, we handle its execution based on the current event loop status.
        if inspect.iscoroutinefunction(command):
            # For asynchronous methods, we have two execution scenarios:
            # 1. If no event loop is running in the current thread, run the coroutine directly with asyncio.run().
            # 2. If an event loop is already running in the current thread, run the coroutine in a separate thread to avoid conflicts.
            try:
                # Check if an event loop is currently running in this thread.
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop and loop.is_running():
                # We're in a context with an active event loop (e.g., Jupyter Notebook).
                # Running asyncio.run() here would cause conflicts, so we use a separate thread.
                exception_container = []

                def run_coro() -> None:
                    try:
                        # Execute the coroutine in a new event loop in this separate thread.
                        asyncio.run(command(model))
                    except Exception as e:
                        exception_container.append(e)

                thread = threading.Thread(target=run_coro)
                thread.start()
                thread.join()
                if exception_container:
                    # Propagate exceptions from the separate thread.
                    raise exception_container[0]
            else:
                # No event loop is running; safe to run the coroutine directly.
                asyncio.run(command(model))
        else:
            # For synchronous methods, call them directly.
            command(model)

        return model

    @staticmethod
    def run(
        model_cls: type[T],
        cli_args: list[str] | Namespace | SimpleNamespace | dict[str, Any] | None = None,
        cli_settings_source: CliSettingsSource[Any] | None = None,
        cli_exit_on_error: bool | None = None,
        cli_cmd_method_name: str = 'cli_cmd',
        **model_init_data: Any,
    ) -> T:
        """
        Runs a Pydantic `BaseSettings`, `BaseModel`, or `pydantic.dataclasses.dataclass` as a CLI application.
        Running a model as a CLI application requires the `cli_cmd` method to be defined in the model class.

        Args:
            model_cls: The model class to run as a CLI application.
            cli_args: The list of CLI arguments to parse. If `cli_settings_source` is specified, this may
                also be a namespace or dictionary of pre-parsed CLI arguments. Defaults to `sys.argv[1:]`.
            cli_settings_source: Override the default CLI settings source with a user defined instance.
                Defaults to `None`.
            cli_exit_on_error: Determines whether this function exits on error. If model is subclass of
                `BaseSettings`, defaults to BaseSettings `cli_exit_on_error` value. Otherwise, defaults to
                `True`.
            cli_cmd_method_name: The CLI command method name to run. Defaults to "cli_cmd".
            model_init_data: The model init data.

        Returns:
            The ran instance of model.

        Raises:
            SettingsError: If model_cls is not subclass of `BaseModel` or `pydantic.dataclasses.dataclass`.
            SettingsError: If model_cls does not have a `cli_cmd` entrypoint defined.
        """

        if not (is_pydantic_dataclass(model_cls) or is_model_class(model_cls)):
            raise SettingsError(
                f'Error: {model_cls.__name__} is not subclass of BaseModel or pydantic.dataclasses.dataclass'
            )

        cli_settings = None
        cli_parse_args = True if cli_args is None else cli_args
        if cli_settings_source is not None:
            if isinstance(cli_parse_args, (Namespace, SimpleNamespace, dict)):
                cli_settings = cli_settings_source(parsed_args=cli_parse_args)
            else:
                cli_settings = cli_settings_source(args=cli_parse_args)
        elif isinstance(cli_parse_args, (Namespace, SimpleNamespace, dict)):
            raise SettingsError('Error: `cli_args` must be list[str] or None when `cli_settings_source` is not used')

        model_init_data['_cli_parse_args'] = cli_parse_args
        model_init_data['_cli_exit_on_error'] = cli_exit_on_error
        model_init_data['_cli_settings_source'] = cli_settings
        if not issubclass(model_cls, BaseSettings):
            base_settings_cls = CliApp._get_base_settings_cls(model_cls)
            model = base_settings_cls(**model_init_data)
            model_init_data = {}
            for field_name, field_info in base_settings_cls.model_fields.items():
                model_init_data[_field_name_for_signature(field_name, field_info)] = getattr(model, field_name)

        return CliApp._run_cli_cmd(model_cls(**model_init_data), cli_cmd_method_name, is_required=False)

    @staticmethod
    def run_subcommand(
        model: PydanticModel, cli_exit_on_error: bool | None = None, cli_cmd_method_name: str = 'cli_cmd'
    ) -> PydanticModel:
        """
        Runs the model subcommand. Running a model subcommand requires the `cli_cmd` method to be defined in
        the nested model subcommand class.

        Args:
            model: The model to run the subcommand from.
            cli_exit_on_error: Determines whether this function exits with error if no subcommand is found.
                Defaults to model_config `cli_exit_on_error` value if set. Otherwise, defaults to `True`.
            cli_cmd_method_name: The CLI command method name to run. Defaults to "cli_cmd".

        Returns:
            The ran subcommand model.

        Raises:
            SystemExit: When no subcommand is found and cli_exit_on_error=`True` (the default).
            SettingsError: When no subcommand is found and cli_exit_on_error=`False`.
        """

        subcommand = get_subcommand(model, is_required=True, cli_exit_on_error=cli_exit_on_error)
        return CliApp._run_cli_cmd(subcommand, cli_cmd_method_name, is_required=True)

    @staticmethod
    def serialize(model: PydanticModel) -> list[str]:
        """
        Serializes the CLI arguments for a Pydantic data model.

        Args:
            model: The data model to serialize.

        Returns:
            The serialized CLI arguments for the data model.
        """

        base_settings_cls = CliApp._get_base_settings_cls(type(model))
        return CliSettingsSource[Any](base_settings_cls)._serialized_args(model)
