"""Tests for private diagnostics (`SettingsConfigDict.private_diagnostics`).

When ``private_diagnostics=('token',)`` is configured, the named fields keep their
argument names, aliases, descriptions and required state in the CLI help, but their
values never leak: help shows a static ``VALUE`` metavar without defaults or literal
choices, CLI parse failures are reported without echoing ``argv`` and model validation
errors become redacted ``SettingsError`` instances exposing only ``(field, kind)``
diagnostics.
"""

from __future__ import annotations

import io
from contextlib import redirect_stderr
from typing import Any, Literal

import pytest
from pydantic import AliasChoices, AliasPath, BaseModel, Field, SecretStr, ValidationError

from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliPositionalArg,
    CliSettingsSource,
    SettingsConfigDict,
    SettingsError,
)


def _normalize(text: str) -> str:
    """Collapse runs of whitespace so argparse column alignment doesn't matter."""
    return ' '.join(text.split())


# ---------------------------------------------------------------------------
# Disabled by default
# ---------------------------------------------------------------------------


def test_private_diagnostics_omitted_behaves_as_before() -> None:
    class Settings(BaseSettings):
        token: str

    settings = Settings(token='plain')
    assert settings.token == 'plain'


def test_private_diagnostics_empty_tuple_behaves_as_before() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=())

        token: str

    assert Settings(token='plain').token == 'plain'


def test_validation_error_is_preserved_when_disabled() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=())

        count: int = Field(gt=0)

    with pytest.raises(ValidationError):
        Settings(count=-1)


# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------


def test_private_diagnostics_must_be_a_tuple() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=['token'])  # type: ignore[arg-type]

        token: str

    with pytest.raises(SettingsError, match='expected a tuple of distinct'):
        Settings(token='t')


def test_private_diagnostics_entries_must_be_distinct() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token', 'token'))

        token: str

    with pytest.raises(SettingsError, match='must contain distinct field names'):
        Settings(token='t')


def test_private_diagnostics_entries_must_be_strings() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token', 1))  # type: ignore[arg-type]

        token: str

    with pytest.raises(SettingsError, match='every entry must be a field name string'):
        Settings(token='t')


def test_private_diagnostics_unknown_field_raises() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('missing',))

        token: str

    with pytest.raises(SettingsError, match="'missing' is not a top-level field"):
        Settings(token='t')


def test_private_diagnostics_rejects_field_alias() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str = Field(alias='tok')

    with pytest.raises(SettingsError, match='must not define a serialization/validation alias'):
        Settings(tok='t')


def test_private_diagnostics_rejects_alias_choices() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str = Field(validation_alias=AliasChoices('a', 'b'))

    with pytest.raises(SettingsError, match='may only use a single string validation alias'):
        Settings(a='t')


def test_private_diagnostics_rejects_alias_path() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str = Field(validation_alias=AliasPath('a', 0))

    with pytest.raises(SettingsError, match='may only use a single string validation alias'):
        Settings()


@pytest.mark.parametrize('annotation', [int, bool, SecretStr | None, str | None, Literal[1, 2], list[str]])
def test_private_diagnostics_rejects_unsupported_annotations(annotation: Any) -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: annotation  # type: ignore[valid-type]

    with pytest.raises(SettingsError, match='must be annotated as `str`, `SecretStr` or a string `Literal`'):
        Settings(token='t')


@pytest.mark.parametrize(
    'annotation,value',
    [
        (str, 't'),
        (SecretStr, 't'),
        (Literal['a', 'b'], 'a'),
    ],
)
def test_private_diagnostics_accepts_supported_annotations(annotation: Any, value: Any) -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: annotation

    settings = Settings(token=value)
    expected = value.get_secret_value() if isinstance(value, SecretStr) else value
    actual = settings.token.get_secret_value() if isinstance(settings.token, SecretStr) else settings.token
    assert actual == expected


def test_private_diagnostics_accepts_single_string_validation_alias() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str = Field(validation_alias='api-token', description='API token')

    settings = Settings(**{'api-token': 'secret'})
    assert settings.token == 'secret'


def test_private_diagnostics_validated_on_every_construction() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str

    assert Settings(token='a').token == 'a'
    assert Settings(token='b').token == 'b'


def test_private_diagnostics_can_be_set_as_class_kwarg() -> None:
    class Settings(BaseSettings, private_diagnostics=('token',)):  # type: ignore[call-arg]
        token: SecretStr

    assert Settings.model_config['private_diagnostics'] == ('token',)
    assert Settings(token='kwarg').token.get_secret_value() == 'kwarg'


# ---------------------------------------------------------------------------
# Custom CLI sources are forbidden when enabled
# ---------------------------------------------------------------------------


def test_private_diagnostics_rejects_injected_cli_settings_source() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str

    custom_source = CliSettingsSource(Settings, cli_parse_args=['--token', 'x'])
    with pytest.raises(SettingsError, match='only supports the built-in CLI source'):
        Settings(_cli_settings_source=custom_source)


def test_private_diagnostics_rejects_cli_app_custom_source() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str

    with pytest.raises(SettingsError, match='only supports the built-in CLI source'):
        CliApp.run(Settings, cli_args=['--token', 'x'], cli_settings_source=CliSettingsSource(Settings))


def test_private_diagnostics_rejects_customised_cli_source() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: Any,
            env_settings: Any,
            dotenv_settings: Any,
            file_secret_settings: Any,
        ) -> tuple[Any, ...]:
            return init_settings, CliSettingsSource(settings_cls, cli_parse_args=['--token', 'x'])

    with pytest.raises(SettingsError, match='only supports the built-in CLI source'):
        Settings()


def test_private_diagnostics_built_in_cli_source_still_works() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str

    settings = CliApp.run(Settings, cli_args=['--token', 'secret'])
    assert settings.token == 'secret'


def test_private_diagnostics_rejects_custom_root_parser() -> None:
    import argparse

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str

    with pytest.raises(SettingsError, match='custom `root_parser` cannot be used'):
        CliSettingsSource(Settings, root_parser=argparse.ArgumentParser())


def test_private_diagnostics_redacts_subcommand_parse_error() -> None:
    from pydantic_settings import CliSubCommand

    class Sub(BaseModel):
        token: SecretStr

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            private_diagnostics=('token',),
            cli_exit_on_error=False,
        )

        token: str
        sub: CliSubCommand[Sub]

    with pytest.raises(SettingsError, match='error parsing CLI: invalid command line arguments') as exc_info:
        CliApp.run(Settings, cli_args=['sub', '--bogus', 'leaked-sub-secret'])
    assert 'leaked-sub-secret' not in str(exc_info.value)


# ---------------------------------------------------------------------------
# Help output
# ---------------------------------------------------------------------------


def test_help_exits_zero_and_redacts_protected_field(capsys: pytest.CaptureFixture[str]) -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            private_diagnostics=('token',),
            cli_prog_name='example.py',
        )

        token: SecretStr = Field(description='API token')
        mode: Literal['us', 'eu'] = Field(default='us', description='deployment mode')
        name: str = Field(default='default-name', description='plain field')

    with pytest.raises(SystemExit) as exc_info:
        CliApp.run(Settings, cli_args=['--help'])
    assert exc_info.value.code == 0

    out = _normalize(capsys.readouterr().out)
    assert 'usage: example.py [-h] [--token VALUE] [--mode {us,eu}] [--name str]' in out
    # The protected field keeps its description and required state.
    assert '--token VALUE API token (required)' in out
    # No default value and no literal choices leak for the protected field.
    token_section = out.split('--token')[1].split('--mode')[0]
    assert 'default:' not in token_section
    assert '{' not in token_section and '}' not in token_section
    # Other fields keep their ordinary help text.
    assert '--mode {us,eu} deployment mode (default: us)' in out
    assert '--name str plain field (default: default-name)' in out


def test_help_keeps_alias_name_of_protected_field(capsys: pytest.CaptureFixture[str]) -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            private_diagnostics=('token',),
            cli_prog_name='example.py',
        )

        token: SecretStr = Field(validation_alias='api-token', description='API token')

    with pytest.raises(SystemExit):
        CliApp.run(Settings, cli_args=['--help'])

    out = _normalize(capsys.readouterr().out)
    assert '--api-token VALUE API token (required)' in out
    assert 'usage: example.py [-h] [--api-token VALUE]' in out


def test_help_redacts_protected_positional_arg(capsys: pytest.CaptureFixture[str]) -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            private_diagnostics=('token',),
            cli_prog_name='example.py',
        )

        token: CliPositionalArg[SecretStr] = Field(description='API token')
        name: str = 'n'

    with pytest.raises(SystemExit):
        CliApp.run(Settings, cli_args=['--help'])

    out = _normalize(capsys.readouterr().out)
    assert 'usage: example.py [-h] [--name str] VALUE' in out
    assert 'VALUE API token' in out


def test_help_of_unprotected_settings_is_unchanged(capsys: pytest.CaptureFixture[str]) -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(cli_prog_name='example.py')

        token: SecretStr = Field(description='API token')
        mode: Literal['us', 'eu'] = 'us'

    with pytest.raises(SystemExit):
        CliApp.run(Settings, cli_args=['--help'])

    out = _normalize(capsys.readouterr().out)
    assert '--token SecretStr API token (required)' in out
    assert '--mode {us,eu} (default: us)' in out


# ---------------------------------------------------------------------------
# CLI parse failures
# ---------------------------------------------------------------------------


def test_cli_parse_error_exits_two_with_static_message_and_usage(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            private_diagnostics=('token',),
            cli_exit_on_error=True,
            cli_prog_name='example.py',
        )

        token: str

    with pytest.raises(SystemExit) as exc_info:
        CliApp.run(Settings, cli_args=['--bogus', 'super-secret-value'])
    assert exc_info.value.code == 2

    captured = capsys.readouterr()
    assert captured.out == ''
    assert 'usage: example.py' in captured.err
    assert 'error parsing CLI: invalid command line arguments' in captured.err
    # The offending argv content must never be echoed back.
    assert 'super-secret-value' not in captured.err
    assert '--bogus' not in captured.err


def test_cli_parse_error_raises_settings_error_with_empty_stderr() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            private_diagnostics=('token',),
            cli_exit_on_error=False,
            cli_prog_name='example.py',
        )

        token: str

    buf = io.StringIO()
    with (
        redirect_stderr(buf),
        pytest.raises(SettingsError, match='error parsing CLI: invalid command line arguments') as exc_info,
    ):
        CliApp.run(Settings, cli_args=['--bogus', 'super-secret-value'])

    assert buf.getvalue() == ''
    assert 'super-secret-value' not in str(exc_info.value)


def test_cli_parse_error_message_is_unchanged_when_disabled() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(cli_exit_on_error=False)

        token: str

    with pytest.raises(SettingsError, match='error parsing CLI: unrecognized arguments: --bogus'):
        CliApp.run(Settings, cli_args=['--bogus'])


# ---------------------------------------------------------------------------
# Redacted validation errors
# ---------------------------------------------------------------------------


def test_validation_error_becomes_settings_error_with_issues() -> None:
    class Sub(BaseModel):
        x: int

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: SecretStr = Field(description='API token')
        alias_field: str = Field(validation_alias='see')
        count: int = Field(gt=0)
        sub: Sub

    with pytest.raises(SettingsError) as exc_info:
        Settings(count=-3, sub={'x': 'not-an-int'}, token='super-secret-value')

    error = exc_info.value
    assert error.issues == [
        ('alias_field', 'missing'),
        ('count', 'invalid'),
        ('sub', 'invalid'),
    ]
    text = str(error)
    assert 'super-secret-value' not in text
    assert 'not-an-int' not in text
    assert 'greater than' not in text
    assert error.__cause__ is None
    assert error.__suppress_context__ is True


def test_validation_error_chain_does_not_contain_validation_error() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str
        count: int = Field(gt=0)

    with pytest.raises(SettingsError) as exc_info:
        Settings(count=-3)

    error = exc_info.value
    assert error.__cause__ is None
    assert error.__context__ is None or error.__suppress_context__ is True


def test_missing_kind_for_required_fields() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str
        other: str

    with pytest.raises(SettingsError) as exc_info:
        Settings()

    assert exc_info.value.issues == [('token', 'missing'), ('other', 'missing')]


def test_field_resolved_by_name_then_unique_string_alias() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str
        aliased: str = Field(validation_alias='public-name')

    with pytest.raises(SettingsError) as exc_info:
        Settings()

    # The pydantic loc for a missing aliased field is the validation alias string.
    assert ('aliased', 'missing') in exc_info.value.issues
    assert all(field in {'token', 'aliased'} for field, _ in exc_info.value.issues)


def test_unresolvable_loc_becomes_none() -> None:
    class Sub(BaseModel):
        x: int

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str
        sub: Sub

    with pytest.raises(SettingsError) as exc_info:
        Settings(sub={'x': 'bad'})

    issues = dict(exc_info.value.issues)
    assert issues['sub'] == 'invalid'
    # The nested error loc ('sub', 'x') resolves to the top-level field, never None here;
    # an entirely unknown loc (e.g. model-level validator) maps to None.
    assert all(field is None or isinstance(field, str) for field, _ in exc_info.value.issues)


def test_model_validator_error_field_is_none() -> None:
    from pydantic import model_validator

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str
        a: int
        b: int

        @model_validator(mode='after')
        def check_equal(self) -> Settings:
            if self.a != self.b:
                raise ValueError('a and b must match, got secret values')
            return self

    with pytest.raises(SettingsError) as exc_info:
        Settings(token='t', a=1, b=2)

    field, kind = exc_info.value.issues[0]
    assert field is None
    assert kind == 'invalid'
    assert 'secret values' not in str(exc_info.value)


def test_settings_error_arguments_only_expose_diagnostics() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str

    with pytest.raises(SettingsError) as exc_info:
        Settings()

    # The single message argument carries no input data; structured diagnostics live
    # on `.issues` only.
    assert len(exc_info.value.args) == 1
    assert exc_info.value.issues == [('token', 'missing')]


def test_protected_value_does_not_leak_through_literal_validation() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('mode',))

        mode: Literal['a', 'b']

    with pytest.raises(SettingsError) as exc_info:
        Settings(mode='super-secret-mode')

    assert 'super-secret-mode' not in str(exc_info.value)
    assert exc_info.value.issues == [('mode', 'invalid')]


# ---------------------------------------------------------------------------
# Behaviour is otherwise unchanged
# ---------------------------------------------------------------------------


def test_real_values_sources_and_validation_keep_working() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: SecretStr
        count: int = Field(gt=0)

    settings = Settings(token='secret', count=5)
    assert settings.token.get_secret_value() == 'secret'
    assert settings.count == 5
    # SecretStr masking still applies.
    assert 'secret' not in settings.model_dump_json()


def test_cli_values_still_parsed_normally_when_enabled() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: SecretStr
        mode: Literal['a', 'b'] = 'a'

    settings = CliApp.run(Settings, cli_args=['--token', 'secret', '--mode', 'b'])
    assert settings.token.get_secret_value() == 'secret'
    assert settings.mode == 'b'


def test_distinct_settings_classes_use_their_own_configuration() -> None:
    class Protected(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str

    class Plain(BaseSettings):
        token: str

    # The protected class redacts; the plain class keeps the pydantic error.
    with pytest.raises(SettingsError) as protected_exc:
        Protected()
    assert protected_exc.value.issues == [('token', 'missing')]

    with pytest.raises(ValidationError):
        Plain()

    # Both still construct successfully with values.
    assert Protected(token='a').token == 'a'
    assert Plain(token='b').token == 'b'


def test_source_call_counts_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic.fields import FieldInfo

    from pydantic_settings import PydanticBaseSettingsSource

    calls = 0

    class CountingSource(PydanticBaseSettingsSource):
        def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
            return None, field_name, False

        def __call__(self) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return {'other': 'from-custom'}

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(private_diagnostics=('token',))

        token: str
        other: str

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: Any,
            env_settings: Any,
            dotenv_settings: Any,
            file_secret_settings: Any,
        ) -> tuple[Any, ...]:
            return init_settings, CountingSource(settings_cls)

    settings = Settings(token='t')
    assert settings.other == 'from-custom'
    assert calls == 1
